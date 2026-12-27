"""Low-concurrency cooperative preemptive LLM pool with sliding token-budget backpressure."""

from __future__ import annotations

import asyncio
import logging
import math
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from types import TracebackType
from typing import Self

from pydantic import BaseModel, Field

from cool_breeze.core.clock import Clock
from cool_breeze.core.schemas import (
    LLMRequest,
    LLMResult,
    Priority,
    SlotEvent,
    SlotEventKind,
)
from cool_breeze.llm.base import LLMProvider
from cool_breeze.scheduler.priority_queue import (
    COALESCE_PROMPT_SEPARATOR,
    AdaptivePriorityQueue,
    ScheduledItem,
)

logger = logging.getLogger(__name__)

DEGRADED_SHED_CONTENT = (
    '{"action":"defer_digest","urgency":2,'
    '"title":"Deferred due to token budget",'
    '"summary":"Deferred under backpressure",'
    '"reasoning":"budget_exhausted"}'
)

COMPACT_TRUNCATION_SUFFIX = " ...[truncated]"
COMPACT_SHORT_ELLIPSIS = "..."
COMPACT_JOIN_SEPARATOR = "\n---\n"
MIN_CONSTITUENT_SLICE_CHARS = 18


class PoolLifecycleState(StrEnum):
    """Explicit serialized lifecycle state of `PreemptivePool`."""

    IDLE = "idle"
    STARTING = "starting"
    RUNNING = "running"
    STOPPING = "stopping"


class SchedulerConfig(BaseModel):
    """Configuration parameters for `PreemptivePool`."""

    max_concurrency: int = Field(default=1, ge=1)
    enable_preemption: bool = True
    max_preemptions_before_promote: int = Field(default=2, ge=1)
    coalesce_high_watermark: int = Field(default=6, ge=2)
    token_budget_per_minute: int = Field(default=6000, ge=1)
    degrade_budget_ratio: float = Field(default=0.2, ge=0.0, le=1.0)
    enable_backpressure: bool = True
    compact_prompt_char_limit: int = Field(default=360, ge=32)


class SlidingTokenBudget:
    """60-second sliding-window token budget driven by an injected `Clock`."""

    def __init__(
        self,
        clock: Clock,
        budget_per_minute: int = 6000,
        degrade_ratio: float = 0.2,
        window_ms: int = 60_000,
    ) -> None:
        if budget_per_minute < 1:
            raise ValueError("budget_per_minute must be >= 1")
        if not 0.0 <= degrade_ratio <= 1.0:
            raise ValueError("degrade_ratio must be in [0.0, 1.0]")
        if window_ms < 1:
            raise ValueError("window_ms must be >= 1")

        self._clock = clock
        self._budget_per_minute = budget_per_minute
        self._degrade_ratio = degrade_ratio
        self._window_ms = window_ms
        self._entries: deque[list[int]] = deque()
        self._used_tokens = 0

    @property
    def budget_per_minute(self) -> int:
        return self._budget_per_minute

    @property
    def degrade_ratio(self) -> float:
        return self._degrade_ratio

    def record(self, tokens: int, now_ms: int | None = None) -> None:
        """Record positive token spend at `now_ms` (defaults to `clock.now_ms()`)."""
        ts_ms = self._clock.now_ms() if now_ms is None else now_ms
        self._evict_expired(ts_ms)
        if tokens > 0:
            self._entries.append([ts_ms, tokens])
            self._used_tokens += tokens

    def reconcile(self, delta_tokens: int, now_ms: int | None = None) -> None:
        """Adjust recorded spend by `delta_tokens` (positive charges, negative refunds)."""
        ts_ms = self._clock.now_ms() if now_ms is None else now_ms
        self._evict_expired(ts_ms)
        if delta_tokens > 0:
            self._entries.append([ts_ms, delta_tokens])
            self._used_tokens += delta_tokens
        elif delta_tokens < 0 and self._used_tokens > 0:
            refund = min(-delta_tokens, self._used_tokens)
            self._used_tokens -= refund
            while refund > 0 and self._entries:
                newest = self._entries[-1]
                if newest[1] <= refund:
                    refund -= newest[1]
                    self._entries.pop()
                else:
                    newest[1] -= refund
                    refund = 0

    def used_tokens(self, now_ms: int | None = None) -> int:
        """Return total tokens consumed within the active 60-second window."""
        ts_ms = self._clock.now_ms() if now_ms is None else now_ms
        self._evict_expired(ts_ms)
        return self._used_tokens

    def remaining_tokens(self, now_ms: int | None = None) -> int:
        """Return remaining token allowance in the current 60-second window."""
        return max(0, self._budget_per_minute - self.used_tokens(now_ms))

    def remaining_ratio(self, now_ms: int | None = None) -> float:
        """Return fraction `[0.0, 1.0]` of the 60-second budget still remaining."""
        used = self.used_tokens(now_ms)
        remaining = self._budget_per_minute - used
        return max(0.0, min(1.0, remaining / self._budget_per_minute))

    def is_pressured(self, now_ms: int | None = None) -> bool:
        """Return `True` when remaining budget ratio is at or below `degrade_ratio`."""
        return self.remaining_ratio(now_ms) <= self._degrade_ratio

    def _evict_expired(self, now_ms: int) -> None:
        cutoff = now_ms - self._window_ms
        while self._entries and self._entries[0][0] <= cutoff:
            _, expired_tokens = self._entries.popleft()
            self._used_tokens = max(0, self._used_tokens - expired_tokens)


@dataclass(slots=True)
class _ActiveSlot:
    """Runtime metadata for an occupied inference slot."""

    slot_id: int
    generation: int
    item: ScheduledItem
    worker_task: asyncio.Task[None]
    started_ms: int
    preempted: bool = False
    abandoned: bool = False
    preempted_by_priority: Priority | None = None

    @property
    def is_reclaiming(self) -> bool:
        return self.preempted or self.abandoned


class PreemptivePool:
    """Cooperative preemptive execution pool for scarce local LLM concurrency slots."""

    def __init__(
        self,
        provider: LLMProvider,
        clock: Clock,
        config: SchedulerConfig | None = None,
        on_slot_event: Callable[[SlotEvent], None] | None = None,
    ) -> None:
        self._provider = provider
        self._clock = clock
        self._config = config or SchedulerConfig()
        self._user_on_slot_event = on_slot_event

        self._telemetry: deque[SlotEvent] = deque(maxlen=4000)
        self._token_budget = SlidingTokenBudget(
            clock=clock,
            budget_per_minute=self._config.token_budget_per_minute,
            degrade_ratio=self._config.degrade_budget_ratio,
        )
        self._queue = AdaptivePriorityQueue(
            max_preemptions_before_promote=self._config.max_preemptions_before_promote,
            coalesce_high_watermark=self._config.coalesce_high_watermark,
            on_slot_event=self._record_event,
        )

        self._lifecycle_lock = asyncio.Lock()
        self._state = PoolLifecycleState.IDLE
        self._has_stopped = False
        self._generation = 0

        self._active_slots: dict[int, _ActiveSlot] = {}
        self._worker_tasks: list[asyncio.Task[None]] = []

        # Aggregated metrics
        self._enqueued_count = 0
        self._completed_count = 0
        self._preempted_count = 0
        self._requeued_count = 0
        self._promoted_count = 0
        self._coalesced_count = 0
        self._shed_count = 0
        self._failed_count = 0
        self._compacted_count = 0
        self._telemetry_errors = 0
        self._total_prompt_tokens = 0
        self._total_completion_tokens = 0
        self._wasted_tokens = 0
        self._queue_waits_ms: deque[float] = deque(maxlen=4000)
        self._max_observed_active_slots = 0

    @property
    def state(self) -> PoolLifecycleState:
        return self._state

    @property
    def config(self) -> SchedulerConfig:
        return self._config

    @property
    def token_budget(self) -> SlidingTokenBudget:
        return self._token_budget

    @property
    def queue(self) -> AdaptivePriorityQueue:
        return self._queue

    @property
    def telemetry(self) -> list[SlotEvent]:
        """Chronological log of all `SlotEvent`s emitted by this pool."""
        return list(self._telemetry)

    @property
    def active_slots(self) -> int:
        """Number of currently occupied execution slots."""
        return len(self._active_slots)

    @property
    def max_observed_active_slots(self) -> int:
        """High-water mark of simultaneously active slots observed over pool lifetime."""
        return self._max_observed_active_slots

    async def __aenter__(self) -> Self:
        await self.start()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.stop()

    async def start(self) -> None:
        """Start background slot worker tasks, serialized against concurrent `stop()`."""
        async with self._lifecycle_lock:
            if self._state == PoolLifecycleState.RUNNING:
                return

            self._state = PoolLifecycleState.STARTING
            self._has_stopped = False
            self._generation += 1
            gen = self._generation

            await self._queue.reopen()
            self._worker_tasks = [
                asyncio.create_task(
                    self._slot_worker(slot_id, gen),
                    name=f"cool-breeze-slot-{gen}-{slot_id}",
                )
                for slot_id in range(self._config.max_concurrency)
            ]
            self._state = PoolLifecycleState.RUNNING
            self._reconcile_preemption()

    async def stop(self) -> None:
        """Gracefully cancel in-flight streams, drain pending futures, and stop workers."""
        async with self._lifecycle_lock:
            if self._state == PoolLifecycleState.IDLE:
                self._has_stopped = True
                leftover = await self._queue.drain_all()
                for item in leftover:
                    item.cancel_waiters()
                return

            self._state = PoolLifecycleState.STOPPING
            await self._queue.close()

            workers_to_stop = list(self._worker_tasks)
            self._worker_tasks = []

            for task in workers_to_stop:
                if not task.done():
                    task.cancel()

            if workers_to_stop:
                await asyncio.gather(*workers_to_stop, return_exceptions=True)

            for slot in list(self._active_slots.values()):
                slot.item.cancel_waiters()
            self._active_slots.clear()

            leftover_items = await self._queue.drain_all()
            for item in leftover_items:
                item.cancel_waiters()

            self._has_stopped = True
            self._state = PoolLifecycleState.IDLE

    async def submit(self, request: LLMRequest) -> LLMResult:
        """Submit `request` to the preemptive scheduler and await its `LLMResult`."""
        if self._state == PoolLifecycleState.STOPPING or (
            self._state == PoolLifecycleState.IDLE and self._has_stopped
        ):
            raise RuntimeError("PreemptivePool is stopped; call await pool.start() first")

        if self._state != PoolLifecycleState.RUNNING:
            await self.start()

        if self._state != PoolLifecycleState.RUNNING:
            raise RuntimeError("PreemptivePool is stopped; call await pool.start() first")

        now_ms = self._clock.now_ms()

        # Fast-path backpressure shedding for P3_DIGEST when budget is exhausted
        if (
            self._config.enable_backpressure
            and request.priority == Priority.P3_DIGEST
            and self._token_budget.remaining_ratio(now_ms) <= 0.0
        ):
            self._emit(
                kind=SlotEventKind.ENQUEUED,
                request_id=request.request_id,
                priority=request.priority,
                slot_id=None,
                timestamp_ms=now_ms,
                detail="fast_shed_check",
            )
            return self._build_shed_result(
                request_id=request.request_id,
                priority=request.priority,
                now_ms=now_ms,
                queue_wait_ms=0.0,
                total_latency_ms=0.0,
                preempted_count=0,
                coalesced_request_ids=[],
            )

        loop = asyncio.get_running_loop()
        fut: asyncio.Future[LLMResult] = loop.create_future()

        item, constituent = await self._queue.enqueue_with_constituent(
            request,
            future=fut,
            now_ms=now_ms,
        )

        def _on_future_done(done_fut: asyncio.Future[LLMResult]) -> None:
            if done_fut.cancelled():
                constituent.withdrawn = True
                self._on_caller_withdrawn(item)

        fut.add_done_callback(_on_future_done)

        self._emit(
            kind=SlotEventKind.ENQUEUED,
            request_id=request.request_id,
            priority=item.effective_priority,
            slot_id=None,
            timestamp_ms=now_ms,
        )

        await self._queue.coalesce_pending(
            self._config.coalesce_high_watermark,
            now_ms=now_ms,
        )
        self._reconcile_preemption()

        try:
            return await fut
        except asyncio.CancelledError:
            constituent.withdrawn = True
            self._on_caller_withdrawn(item)
            raise

    def stats(self) -> dict[str, int | float]:
        """Return summary dictionary of scheduler lifecycle counts, latencies, and tokens."""
        waits = self._queue_waits_ms
        if waits:
            avg_wait = sum(waits) / len(waits)
            sorted_waits = sorted(waits)
            p95_idx = min(
                len(sorted_waits) - 1,
                max(0, math.ceil(0.95 * len(sorted_waits)) - 1),
            )
            p95_wait = sorted_waits[p95_idx]
        else:
            avg_wait = 0.0
            p95_wait = 0.0

        return {
            "enqueued": self._enqueued_count,
            "completed": self._completed_count,
            "preempted": self._preempted_count,
            "requeued": self._requeued_count,
            "promoted": self._promoted_count,
            "coalesced": self._coalesced_count,
            "shed": self._shed_count,
            "failed": self._failed_count,
            "compacted": self._compacted_count,
            "telemetry_errors": self._telemetry_errors,
            "active_slots": len(self._active_slots),
            "queue_depth": self._queue.size(),
            "avg_queue_wait_ms": avg_wait,
            "p95_queue_wait_ms": p95_wait,
            "prompt_tokens": self._total_prompt_tokens,
            "completion_tokens": self._total_completion_tokens,
            "wasted_tokens": self._wasted_tokens,
            "total_tokens": (
                self._total_prompt_tokens
                + self._total_completion_tokens
                + self._wasted_tokens
            ),
            "budget_remaining_ratio": self._token_budget.remaining_ratio(),
        }

    def _on_caller_withdrawn(self, item: ScheduledItem) -> None:
        """Cancel any executing slot whose last live caller withdrew (merge/split-safe)."""
        del item
        for slot in list(self._active_slots.values()):
            if not slot.is_reclaiming and not slot.item.has_live_waiters():
                if not slot.worker_task.done() and slot.worker_task.cancel():
                    slot.abandoned = True

        self._reconcile_preemption()

    def _can_preempt(self, incoming_priority: Priority, victim: _ActiveSlot) -> bool:
        """Return `True` if `incoming_priority` can profitably preempt `victim`."""
        victim_prio = victim.item.effective_priority
        if victim_prio <= Priority.P0_FOREGROUND:
            return False
        if incoming_priority >= victim_prio:
            return False
        # P2-04: Prevent promotion thrashing where victim would promote to <= incoming
        # and immediately jump back ahead of incoming by older FIFO sequence ID.
        projected = self._queue.projected_priority_after_preemption(victim.item)
        if projected <= incoming_priority:
            return False
        return True

    def _local_only_capacity(self) -> int | None:
        raw_cap = getattr(self._provider, "local_capacity", None)
        if isinstance(raw_cap, int) and 0 < raw_cap < self._config.max_concurrency:
            return raw_cap
        return None

    def _all_local_slots_busy(self, local_cap: int) -> bool:
        return (
            sum(
                1
                for sid, slot in self._active_slots.items()
                if sid < local_cap and slot.generation == self._generation
            )
            >= local_cap
        )

    def _reconcile_preemption(self) -> None:
        """Reconcile waiting high-priority items against occupied slots across all lanes."""
        if not self._config.enable_preemption:
            return
        if self._state != PoolLifecycleState.RUNNING:
            return

        active_this_gen = [
            s for s in self._active_slots.values() if s.generation == self._generation
        ]
        local_cap = self._local_only_capacity()

        # 1. Local-capacity preemption: when a hybrid provider separates local slots
        #    (`slot_id < local_cap`) from cloud overflow slots, waiting privacy-sensitive
        #    requests can only occupy local slots and must ONLY preempt local jobs (never
        #    cloud overflow slots that cannot execute private requests).
        if local_cap is not None:
            active_local = [s for s in active_this_gen if s.slot_id < local_cap]
            free_local = max(0, local_cap - len(active_local))
            reclaiming_local = sum(1 for s in active_local if s.is_reclaiming)
            avail_local = free_local + reclaiming_local
            non_reclaiming_local = [s for s in active_local if not s.is_reclaiming]
            waiting_priv = self._queue.peek_top_private_priorities(
                avail_local + len(non_reclaiming_local)
            )
            if non_reclaiming_local and len(waiting_priv) > avail_local:
                priv_overflow = waiting_priv[avail_local:]
                local_candidates = sorted(
                    non_reclaiming_local,
                    key=lambda s: (int(s.item.effective_priority), s.started_ms),
                    reverse=True,
                )
                for incoming_prio in priv_overflow:
                    if not local_candidates:
                        break
                    chosen_idx: int | None = None
                    for idx, candidate in enumerate(local_candidates):
                        if self._can_preempt(incoming_prio, candidate):
                            chosen_idx = idx
                            break
                    if chosen_idx is None:
                        continue
                    victim = local_candidates.pop(chosen_idx)
                    if not victim.worker_task.done() and victim.worker_task.cancel():
                        victim.preempted = True
                        victim.preempted_by_priority = incoming_prio

            # 2. Eligible overflow/global pass: ONLY public waiting requests may preempt
            #    cloud slots (or remaining local slots not already reserved for private waiters).
            free_slots = max(0, self._config.max_concurrency - len(active_this_gen))
            reclaiming_slots = sum(1 for s in active_this_gen if s.is_reclaiming)
            reclaiming_local_after = sum(1 for s in active_local if s.is_reclaiming)
            local_reserved = min(len(waiting_priv), free_local + reclaiming_local_after)
            available_for_public = max(0, (free_slots + reclaiming_slots) - local_reserved)

            non_reclaiming = [s for s in active_this_gen if not s.is_reclaiming]
            if not non_reclaiming:
                return

            waiting_public = self._queue.peek_top_public_priorities(
                available_for_public + len(non_reclaiming)
            )
            if len(waiting_public) <= available_for_public:
                return

            overflow_priorities = waiting_public[available_for_public:]
            candidates = sorted(
                non_reclaiming,
                key=lambda s: (int(s.item.effective_priority), s.started_ms),
                reverse=True,
            )
            for incoming_prio in overflow_priorities:
                if not candidates:
                    break
                chosen_idx = None
                for idx, candidate in enumerate(candidates):
                    if self._can_preempt(incoming_prio, candidate):
                        chosen_idx = idx
                        break
                if chosen_idx is None:
                    continue
                victim = candidates.pop(chosen_idx)
                if not victim.worker_task.done() and victim.worker_task.cancel():
                    victim.preempted = True
                    victim.preempted_by_priority = incoming_prio
            return

        # 2. Homogeneous global slot preemption across all slots.
        free_slots = max(0, self._config.max_concurrency - len(active_this_gen))
        reclaiming_slots = sum(1 for s in active_this_gen if s.is_reclaiming)
        available_for_waiting = free_slots + reclaiming_slots

        non_reclaiming = [s for s in active_this_gen if not s.is_reclaiming]
        if not non_reclaiming:
            return

        peek_count = available_for_waiting + len(non_reclaiming)
        waiting_priorities = self._queue.peek_top_priorities(peek_count)
        if len(waiting_priorities) <= available_for_waiting:
            return

        overflow_priorities = waiting_priorities[available_for_waiting:]
        # Order candidate victims from worst priority (largest int) and latest started first
        candidates = sorted(
            non_reclaiming,
            key=lambda s: (int(s.item.effective_priority), s.started_ms),
            reverse=True,
        )

        for incoming_prio in overflow_priorities:
            if not candidates:
                break
            chosen_idx = None
            for idx, candidate in enumerate(candidates):
                if self._can_preempt(incoming_prio, candidate):
                    chosen_idx = idx
                    break
            if chosen_idx is None:
                continue

            victim = candidates.pop(chosen_idx)
            if not victim.worker_task.done() and victim.worker_task.cancel():
                victim.preempted = True
                victim.preempted_by_priority = incoming_prio

    async def _slot_worker(self, slot_id: int, generation: int) -> None:
        """Long-lived execution loop owning a single concurrency slot for `generation`."""
        current_task = asyncio.current_task()
        assert current_task is not None
        local_cap = self._local_only_capacity()
        overflow_only = local_cap is not None and slot_id >= local_cap
        slot_predicate = (
            (
                lambda queued_item: not queued_item.is_privacy_sensitive()
                and self._all_local_slots_busy(local_cap)
            )
            if overflow_only and local_cap is not None
            else None
        )

        while self._state == PoolLifecycleState.RUNNING and self._generation == generation:
            item = await self._queue.wait_for_item(
                now_ms_fn=self._clock.now_ms,
                predicate=slot_predicate,
            )
            if (
                item is None
                or self._state != PoolLifecycleState.RUNNING
                or self._generation != generation
            ):
                if item is not None:
                    item.cancel_waiters()
                break

            item_requeued = False
            try:
                if not item.purge_withdrawn():
                    continue

                now_ms = self._clock.now_ms()

                # Re-check backpressure shedding when popped
                if (
                    self._config.enable_backpressure
                    and item.effective_priority == Priority.P3_DIGEST
                    and self._token_budget.remaining_ratio(now_ms) <= 0.0
                ):
                    item.materialize_request()
                    total_latency = float(max(0, now_ms - item.initial_enqueued_at_ms))
                    shed_result = self._build_shed_result(
                        request_id=item.request.request_id,
                        priority=item.effective_priority,
                        now_ms=now_ms,
                        queue_wait_ms=item.accumulated_queue_wait_ms,
                        total_latency_ms=total_latency,
                        preempted_count=item.preempted_count,
                        coalesced_request_ids=list(item.coalesced_request_ids),
                    )
                    item.resolve(shed_result)
                    continue

                overflow_item: ScheduledItem | None = None
                exec_request, degraded, overflow_item = self._prepare_execution_request(
                    item,
                    now_ms,
                )
                if overflow_item is not None:
                    pending_overflow = overflow_item
                    overflow_item = None
                    try:
                        await self._queue.requeue_without_promotion(pending_overflow, now_ms=now_ms)
                        pending_overflow = None
                        await self._queue.coalesce_pending(
                            self._config.coalesce_high_watermark,
                            now_ms=now_ms,
                        )
                    finally:
                        if pending_overflow is not None and pending_overflow.has_live_waiters():
                            pending_overflow.cancel_waiters()

                # Re-verify caller is still waiting right before occupying the slot
                if not item.has_live_waiters():
                    continue

                active_slot = _ActiveSlot(
                    slot_id=slot_id,
                    generation=generation,
                    item=item,
                    worker_task=current_task,
                    started_ms=now_ms,
                )
                self._active_slots[slot_id] = active_slot
                if len(self._active_slots) > self._max_observed_active_slots:
                    self._max_observed_active_slots = len(self._active_slots)

                # Reconcile immediately after slot occupation in case simultaneous arrivals queued
                self._reconcile_preemption()

                self._emit(
                    kind=SlotEventKind.STARTED,
                    request_id=exec_request.request_id,
                    priority=item.effective_priority,
                    slot_id=slot_id,
                    timestamp_ms=now_ms,
                    detail="compacted" if degraded else "",
                )

                try:
                    if (
                        local_cap is not None
                        and slot_id < local_cap
                        and self._all_local_slots_busy(local_cap)
                    ):
                        await self._queue.notify_waiters()
                    dispatch_request = (
                        exec_request.model_copy(
                            update={"metadata": {**exec_request.metadata, "_overflow_slot": True}}
                        )
                        if overflow_only
                        else exec_request
                    )
                    (
                        content,
                        prompt_tokens,
                        completion_tokens,
                        first_chunk_ms,
                    ) = await self._consume_stream_with_budget(dispatch_request, now_ms)
                except asyncio.CancelledError:
                    self._active_slots.pop(slot_id, None)
                    pool_alive = (
                        self._state == PoolLifecycleState.RUNNING
                        and self._generation == generation
                    )

                    if active_slot.abandoned and pool_alive:
                        while current_task.cancelling() > 0:
                            current_task.uncancel()
                        self._reconcile_preemption()
                        continue

                    if active_slot.preempted and pool_alive:
                        while current_task.cancelling() > 0:
                            current_task.uncancel()

                        if not item.purge_withdrawn():
                            self._reconcile_preemption()
                            continue

                        preempt_ms = self._clock.now_ms()
                        item.preempted_count += 1
                        self._emit(
                            kind=SlotEventKind.PREEMPTED,
                            request_id=item.request.request_id,
                            priority=item.effective_priority,
                            slot_id=slot_id,
                            timestamp_ms=preempt_ms,
                            detail=f"preempted_count={item.preempted_count}",
                        )
                        await self._queue.requeue(item, now_ms=preempt_ms)
                        item_requeued = True
                        self._emit(
                            kind=SlotEventKind.REQUEUED,
                            request_id=item.request.request_id,
                            priority=item.effective_priority,
                            slot_id=None,
                            timestamp_ms=preempt_ms,
                            detail=f"effective_priority={item.effective_priority.name}",
                        )
                        await self._queue.coalesce_pending(
                            self._config.coalesce_high_watermark,
                            now_ms=preempt_ms,
                        )
                        self._reconcile_preemption()
                        continue

                    item.cancel_waiters()
                    raise
                except Exception as exc:
                    self._active_slots.pop(slot_id, None)
                    fail_ms = self._clock.now_ms()
                    self._emit(
                        kind=SlotEventKind.FAILED,
                        request_id=item.request.request_id,
                        priority=item.effective_priority,
                        slot_id=slot_id,
                        timestamp_ms=fail_ms,
                        detail=str(exc),
                    )
                    item.fail(exc)
                    self._reconcile_preemption()
                    continue

                self._active_slots.pop(slot_id, None)
                finished_ms = self._clock.now_ms()
                queue_wait_ms = item.accumulated_queue_wait_ms
                total_latency_ms = float(max(0, finished_ms - item.initial_enqueued_at_ms))
                if first_chunk_ms is not None:
                    ttft_ms = float(max(0, first_chunk_ms - active_slot.started_ms))
                else:
                    ttft_ms = float(max(0, finished_ms - active_slot.started_ms))

                self._total_prompt_tokens += prompt_tokens
                self._total_completion_tokens += completion_tokens
                self._queue_waits_ms.append(queue_wait_ms)

                result = LLMResult(
                    request_id=item.request.request_id,
                    content=content,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    ttft_ms=ttft_ms,
                    total_latency_ms=total_latency_ms,
                    queue_wait_ms=queue_wait_ms,
                    preempted_count=item.preempted_count,
                    coalesced_request_ids=list(item.coalesced_request_ids),
                    degraded=degraded,
                    shed=False,
                    provider_name=self._provider.name,
                )

                self._emit(
                    kind=SlotEventKind.COMPLETED,
                    request_id=item.request.request_id,
                    priority=item.effective_priority,
                    slot_id=slot_id,
                    timestamp_ms=finished_ms,
                    detail=f"tokens={prompt_tokens + completion_tokens}",
                )
                item.resolve(result)
                self._reconcile_preemption()
            finally:
                # Guarantee zero stranded caller futures under any unexpected control path
                if not item_requeued and item.has_live_waiters():
                    for c in item.constituents:
                        if c.future is not None and not c.future.done():
                            if self._state != PoolLifecycleState.RUNNING:
                                c.future.cancel()
                            else:
                                c.future.set_exception(
                                    RuntimeError("ScheduledItem exited worker unsettled")
                                )

    async def _consume_stream_with_budget(
        self,
        request: LLMRequest,
        started_ms: int,
    ) -> tuple[str, int, int, int | None]:
        """Consume `provider.stream_generate` with real-time token budget accounting."""
        est_prompt = request.estimate_prompt_tokens()
        self._token_budget.record(est_prompt, started_ms)
        recorded_to_budget = est_prompt

        parts: list[str] = []
        prompt_tokens = est_prompt
        completion_tokens = 0
        first_chunk_ms: int | None = None
        completed_cleanly = False

        stream = self._provider.stream_generate(request)
        try:
            async for chunk in stream:
                if first_chunk_ms is None:
                    first_chunk_ms = chunk.timestamp_ms
                if chunk.delta:
                    parts.append(chunk.delta)
                if chunk.prompt_tokens > 0:
                    prompt_tokens = chunk.prompt_tokens
                if chunk.completion_tokens > 0:
                    completion_tokens = max(completion_tokens, chunk.completion_tokens)
                elif chunk.delta:
                    completion_tokens += 1

                running_total = prompt_tokens + completion_tokens
                if running_total > recorded_to_budget:
                    delta = running_total - recorded_to_budget
                    self._token_budget.record(delta, chunk.timestamp_ms)
                    recorded_to_budget += delta

            completed_cleanly = True
        finally:
            try:
                aclose = getattr(stream, "aclose", None)
                if callable(aclose):
                    await aclose()
            finally:
                now_ms = self._clock.now_ms()
                if completed_cleanly:
                    actual_total = prompt_tokens + completion_tokens
                    if actual_total != recorded_to_budget:
                        self._token_budget.reconcile(
                            actual_total - recorded_to_budget,
                            now_ms,
                        )
                else:
                    # Partial tokens spent before preemption / cancellation / error count as waste
                    self._wasted_tokens += recorded_to_budget

        return "".join(parts), prompt_tokens, completion_tokens, first_chunk_ms

    def _prepare_execution_request(
        self,
        item: ScheduledItem,
        now_ms: int,
    ) -> tuple[LLMRequest, bool, ScheduledItem | None]:
        """Materialize `item` and apply fair multi-constituent backpressure compaction."""
        req = item.materialize_request()
        if not self._config.enable_backpressure:
            return req, False, None
        if item.effective_priority not in (Priority.P2_NORMAL, Priority.P3_DIGEST):
            return req, False, None
        if not self._token_budget.is_pressured(now_ms):
            return req, False, None

        limit = self._config.compact_prompt_char_limit
        live = item.live_constituents()
        overflow_item: ScheduledItem | None = None

        if len(live) <= 1:
            compacted_prompt = self._truncate_cleanly(req.user_prompt, limit)
        else:
            sep = (
                COALESCE_PROMPT_SEPARATOR
                if (limit - len(COALESCE_PROMPT_SEPARATOR) * (len(live) - 1)) // len(live)
                >= MIN_CONSTITUENT_SLICE_CHARS
                else COMPACT_JOIN_SEPARATOR
            )
            max_fit = max(
                1,
                (limit + len(sep)) // (MIN_CONSTITUENT_SLICE_CHARS + len(sep)),
            )
            if len(live) > max_fit:
                overflow_item = item.split_constituents(
                    keep_count=max_fit,
                    next_seq=self._queue.next_sequence_id(),
                    now_ms=now_ms,
                )
                req = item.request
                live = item.live_constituents()
                if len(live) == 1:
                    compacted_prompt = self._truncate_cleanly(req.user_prompt, limit)
                else:
                    compacted_prompt = self._compact_constituent_prompts(
                        [c.request.user_prompt for c in live],
                        limit=limit,
                        sep=sep,
                    )
            else:
                compacted_prompt = self._compact_constituent_prompts(
                    [c.request.user_prompt for c in live],
                    limit=limit,
                    sep=sep,
                )

        compacted_max_tokens = min(req.max_tokens, 96)
        est_tokens = req.estimated_prompt_tokens
        if est_tokens is not None and len(compacted_prompt) < len(req.user_prompt):
            total_chars = len(req.system_prompt) + len(compacted_prompt)
            est_tokens = min(est_tokens, max(1, (total_chars + 2) // 3))

        compacted_req = req.model_copy(
            update={
                "user_prompt": compacted_prompt,
                "max_tokens": compacted_max_tokens,
                "estimated_prompt_tokens": est_tokens,
            }
        )
        self._compacted_count += 1
        return compacted_req, True, overflow_item

    @classmethod
    def _compact_constituent_prompts(
        cls,
        prompts: list[str],
        *,
        limit: int,
        sep: str,
    ) -> str:
        """Distribute `limit` fairly across `prompts` via water-filling so none are lost."""
        count = len(prompts)
        if count == 0:
            return ""
        if count == 1:
            return cls._truncate_cleanly(prompts[0], limit)

        avail = max(count, limit - len(sep) * (count - 1))
        allocations = [0] * count
        remaining_indices = list(range(count))
        remaining_budget = avail

        while remaining_indices:
            share = max(1, remaining_budget // len(remaining_indices))
            progressed = False
            still_long: list[int] = []
            for idx in remaining_indices:
                if len(prompts[idx]) <= share:
                    allocations[idx] = len(prompts[idx])
                    remaining_budget = max(0, remaining_budget - len(prompts[idx]))
                    progressed = True
                else:
                    still_long.append(idx)

            if not progressed:
                base = max(1, remaining_budget // len(still_long))
                extra = max(0, remaining_budget - base * len(still_long))
                for pos, idx in enumerate(still_long):
                    allocations[idx] = base + (1 if pos < extra else 0)
                break
            remaining_indices = still_long

        slices = [
            cls._truncate_cleanly(prompt, alloc)
            for prompt, alloc in zip(prompts, allocations, strict=True)
        ]
        joined = sep.join(slices)
        if len(joined) > limit:
            return joined[:limit]
        return joined

    def _build_shed_result(
        self,
        *,
        request_id: str,
        priority: Priority,
        now_ms: int,
        queue_wait_ms: float,
        total_latency_ms: float,
        preempted_count: int,
        coalesced_request_ids: list[str],
    ) -> LLMResult:
        self._queue_waits_ms.append(queue_wait_ms)
        self._emit(
            kind=SlotEventKind.SHED,
            request_id=request_id,
            priority=priority,
            slot_id=None,
            timestamp_ms=now_ms,
            detail="budget_exhausted",
        )
        return LLMResult(
            request_id=request_id,
            content=DEGRADED_SHED_CONTENT,
            prompt_tokens=0,
            completion_tokens=0,
            ttft_ms=0.0,
            total_latency_ms=total_latency_ms,
            queue_wait_ms=queue_wait_ms,
            preempted_count=preempted_count,
            coalesced_request_ids=coalesced_request_ids,
            degraded=True,
            shed=True,
            provider_name=self._provider.name,
        )

    @classmethod
    def _truncate_plain(cls, text: str, limit: int) -> str:
        if len(text) <= limit:
            return text
        if limit <= len(COMPACT_TRUNCATION_SUFFIX) + 8:
            if limit <= len(COMPACT_SHORT_ELLIPSIS):
                return text[: max(1, limit)]
            short_target = limit - len(COMPACT_SHORT_ELLIPSIS)
            return text[:short_target].rstrip() + COMPACT_SHORT_ELLIPSIS

        target_len = max(1, limit - len(COMPACT_TRUNCATION_SUFFIX))
        candidate = text[:target_len]
        split_at = max(candidate.rfind("\n"), candidate.rfind(" "))
        if split_at >= target_len // 2:
            candidate = candidate[:split_at]
        return candidate.rstrip() + COMPACT_TRUNCATION_SUFFIX

    @classmethod
    def _truncate_cleanly(cls, text: str, limit: int) -> str:
        if len(text) <= limit:
            return text

        # Structured L2 prompts contain `[EVENT]\n`: shed optional `[CROSS-SOURCE MEMORY]`
        # first and always keep the current event payload (preserving its urgent tail).
        marker = "\n\n[EVENT]\n"
        if marker in text or text.startswith("[EVENT]\n"):
            if marker in text:
                prefix, event_body = text.split(marker, 1)
                context_only = prefix.split("\n\n[CROSS-SOURCE MEMORY]", 1)[0]
            else:
                context_only = ""
                event_body = text[len("[EVENT]\n") :]

            bare_marker = "[EVENT]\n"
            if context_only and len(context_only) + len(marker) + len(event_body) <= limit:
                return f"{context_only}{marker}{event_body}"

            if len(bare_marker) + len(event_body) <= limit:
                hdr_budget = limit - len(marker) - len(event_body)
                if context_only and hdr_budget >= 16:
                    compact_ctx = cls._truncate_plain(context_only, hdr_budget)
                    return f"{compact_ctx}{marker}{event_body}"
                return f"{bare_marker}{event_body}"

            body_budget = max(1, limit - len(bare_marker))
            if body_budget <= len(COMPACT_SHORT_ELLIPSIS):
                return f"{bare_marker}{event_body[-body_budget:]}"[:limit]
            tail_chars = body_budget - len(COMPACT_SHORT_ELLIPSIS)
            return f"{bare_marker}{COMPACT_SHORT_ELLIPSIS}{event_body[-tail_chars:]}"

        return cls._truncate_plain(text, limit)

    def _emit(
        self,
        *,
        kind: SlotEventKind,
        request_id: str,
        priority: Priority,
        slot_id: int | None,
        timestamp_ms: int,
        detail: str = "",
    ) -> None:
        event = SlotEvent(
            timestamp_ms=timestamp_ms,
            kind=kind,
            request_id=request_id,
            priority=priority,
            slot_id=slot_id,
            queue_depth=self._queue.size(),
            detail=detail,
        )
        self._record_event(event)

    def _record_event(self, event: SlotEvent) -> None:
        self._telemetry.append(event)
        if event.kind == SlotEventKind.ENQUEUED:
            self._enqueued_count += 1
        elif event.kind == SlotEventKind.COMPLETED:
            self._completed_count += 1
        elif event.kind == SlotEventKind.PREEMPTED:
            self._preempted_count += 1
        elif event.kind == SlotEventKind.REQUEUED:
            self._requeued_count += 1
        elif event.kind == SlotEventKind.PROMOTED:
            self._promoted_count += 1
        elif event.kind == SlotEventKind.COALESCED:
            self._coalesced_count += 1
        elif event.kind == SlotEventKind.SHED:
            self._shed_count += 1
        elif event.kind == SlotEventKind.FAILED:
            self._failed_count += 1

        if self._user_on_slot_event is not None:
            try:
                self._user_on_slot_event(event)
            except Exception:
                self._telemetry_errors += 1
                logger.warning(
                    "Telemetry on_slot_event callback raised an exception for %s (%s)",
                    event.request_id,
                    event.kind,
                    exc_info=True,
                )
