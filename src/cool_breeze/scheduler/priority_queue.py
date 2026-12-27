"""Four-lane priority queue with anti-starvation promotion and O(N) burst coalescing."""

from __future__ import annotations

import asyncio
from bisect import bisect_right
from collections.abc import Callable
from dataclasses import dataclass, field

from cool_breeze.core.schemas import (
    EventSource,
    LLMRequest,
    LLMResult,
    Priority,
    SlotEvent,
    SlotEventKind,
)

COALESCE_PROMPT_SEPARATOR = "\n\n---\n\n"

CoalesceKey = tuple[Priority, EventSource, str | None, str, float]


@dataclass(slots=True)
class RequestConstituent:
    """Single caller submission (request + waiter future) inside a `ScheduledItem`."""

    request: LLMRequest
    enqueued_at_ms: int
    future: asyncio.Future[LLMResult] | None = None
    withdrawn: bool = False

    def is_withdrawn(self) -> bool:
        """Return `True` if this caller cancelled or withdrew its submission."""
        if self.withdrawn:
            return True
        if self.future is not None and self.future.cancelled():
            self.withdrawn = True
            return True
        return False


@dataclass(slots=True)
class ScheduledItem:
    """Internal scheduling envelope tracking priority, constituents, and queue residency."""

    request: LLMRequest
    seq: int
    enqueued_at_ms: int
    effective_priority: Priority = field(init=False)
    preempted_count: int = 0
    promoted_levels: int = 0
    constituents: list[RequestConstituent] = field(default_factory=list)
    coalesced_request_ids: list[str] = field(default_factory=list)
    initial_enqueued_at_ms: int = field(init=False)
    last_queued_at_ms: int | None = field(init=False)
    accumulated_queue_wait_ms: float = 0.0
    _dirty_assembly: bool = False

    def __post_init__(self) -> None:
        self.effective_priority = self.request.priority
        self.initial_enqueued_at_ms = self.enqueued_at_ms
        self.last_queued_at_ms = self.enqueued_at_ms
        if not self.constituents:
            self.constituents.append(
                RequestConstituent(
                    request=self.request,
                    enqueued_at_ms=self.enqueued_at_ms,
                    future=None,
                )
            )

    @property
    def futures(self) -> list[asyncio.Future[LLMResult]]:
        """Active non-None futures attached to live constituents."""
        return [
            c.future
            for c in self.constituents
            if c.future is not None and not c.is_withdrawn()
        ]

    @property
    def waiter_count(self) -> int:
        """Number of live constituents awaiting completion of this item."""
        live = sum(1 for c in self.constituents if not c.is_withdrawn())
        return live

    def live_constituents(self) -> list[RequestConstituent]:
        """Return non-withdrawn constituents in FIFO order."""
        return [c for c in self.constituents if not c.is_withdrawn()]

    def has_live_waiters(self) -> bool:
        """Return `True` if at least one constituent has not withdrawn."""
        return any(not c.is_withdrawn() for c in self.constituents)

    def purge_withdrawn(self) -> bool:
        """Drop withdrawn constituents in-place; return `True` if any live constituent remains."""
        before = len(self.constituents)
        self.constituents = [c for c in self.constituents if not c.is_withdrawn()]
        if not self.constituents:
            self.coalesced_request_ids = []
            return False
        if len(self.constituents) != before:
            self._dirty_assembly = True
        return True

    def mark_enqueued(self, now_ms: int) -> None:
        """Start or resume tracking queue residency from `now_ms`."""
        if self.last_queued_at_ms is None:
            self.last_queued_at_ms = now_ms

    def mark_dequeued(self, now_ms: int) -> float:
        """Stop queue residency timer at `now_ms` and return cumulative `queue_wait_ms`."""
        if self.last_queued_at_ms is not None:
            self.accumulated_queue_wait_ms += float(max(0, now_ms - self.last_queued_at_ms))
            self.last_queued_at_ms = None
        return self.accumulated_queue_wait_ms

    def materialize_request(self) -> LLMRequest:
        """Assemble `self.request` and `self.coalesced_request_ids` once at dispatch time."""
        live = self.live_constituents()
        if not live:
            return self.request

        if not self._dirty_assembly and len(live) == 1:
            only = live[0].request
            if only.priority != self.effective_priority:
                only = only.model_copy(update={"priority": self.effective_priority})
            self.request = only
            self.coalesced_request_ids = []
            return self.request

        if len(live) == 1:
            only = live[0].request
            self.initial_enqueued_at_ms = live[0].enqueued_at_ms
            self.enqueued_at_ms = live[0].enqueued_at_ms
            if only.priority != self.effective_priority:
                only = only.model_copy(update={"priority": self.effective_priority})
            self.request = only
            self.coalesced_request_ids = []
            self._dirty_assembly = False
            return self.request

        lead_req = live[0].request
        merged_ids = [c.request.request_id for c in live]
        combined_prompt = COALESCE_PROMPT_SEPARATOR.join(c.request.user_prompt for c in live)
        combined_max_tokens = max(c.request.max_tokens for c in live)
        has_explicit_estimate = any(
            c.request.estimated_prompt_tokens is not None for c in live
        )
        combined_est_tokens = (
            sum(c.request.estimate_prompt_tokens() for c in live)
            if has_explicit_estimate
            else None
        )

        merged_metadata = {
            **lead_req.metadata,
            "coalesced_count": len(merged_ids),
            "coalesced_request_ids": list(merged_ids),
        }
        if any(bool(c.request.metadata.get("privacy_sensitive", False)) for c in live):
            merged_metadata["privacy_sensitive"] = True

        self.request = lead_req.model_copy(
            update={
                "priority": self.effective_priority,
                "user_prompt": combined_prompt,
                "max_tokens": combined_max_tokens,
                "estimated_prompt_tokens": combined_est_tokens,
                "metadata": merged_metadata,
            }
        )
        self.coalesced_request_ids = merged_ids
        self.initial_enqueued_at_ms = min(c.enqueued_at_ms for c in live)
        self.enqueued_at_ms = self.initial_enqueued_at_ms
        self._dirty_assembly = False
        return self.request

    def split_constituents(
        self,
        keep_count: int,
        next_seq: int,
        now_ms: int,
    ) -> ScheduledItem | None:
        """Split overflow constituents beyond `keep_count` into a separate `ScheduledItem`."""
        live = self.live_constituents()
        if keep_count <= 0 or len(live) <= keep_count:
            return None

        kept = live[:keep_count]
        overflow = live[keep_count:]

        self.constituents = kept
        self._dirty_assembly = True
        self.materialize_request()

        overflow_lead = overflow[0]
        overflow_item = ScheduledItem(
            request=overflow_lead.request,
            seq=next_seq,
            enqueued_at_ms=min(c.enqueued_at_ms for c in overflow),
            preempted_count=self.preempted_count,
            promoted_levels=self.promoted_levels,
            constituents=list(overflow),
            accumulated_queue_wait_ms=self.accumulated_queue_wait_ms,
        )
        overflow_item.effective_priority = self.effective_priority
        overflow_item.last_queued_at_ms = now_ms
        overflow_item._dirty_assembly = True
        overflow_item.materialize_request()
        return overflow_item

    def all_request_ids(self) -> list[str]:
        """Return all live constituent request IDs represented by this item."""
        live = self.live_constituents()
        if not live:
            return [self.request.request_id]
        return [c.request.request_id for c in live]

    def is_privacy_sensitive(self) -> bool:
        """Return `True` if any live constituent (or materialized request) is privacy-sensitive."""
        live = self.live_constituents()
        if live:
            return any(bool(c.request.metadata.get("privacy_sensitive", False)) for c in live)
        return bool(self.request.metadata.get("privacy_sensitive", False))

    def resolve(self, result: LLMResult) -> None:
        """Deliver `result` to all non-withdrawn caller futures."""
        for c in self.constituents:
            if c.future is not None and not c.future.done():
                c.future.set_result(result)

    def fail(self, exc: BaseException) -> None:
        """Propagate `exc` to all non-withdrawn caller futures."""
        for c in self.constituents:
            if c.future is not None and not c.future.done():
                c.future.set_exception(exc)

    def cancel_waiters(self) -> None:
        """Cancel all unresolved caller futures during pool shutdown."""
        for c in self.constituents:
            c.withdrawn = True
            if c.future is not None and not c.future.done():
                c.future.cancel()


class AdaptivePriorityQueue:
    """Async-safe 4-lane priority queue with anti-starvation and O(N) burst coalescing.

    Priority invariants:
    - Four strict priority lanes (`P0_FOREGROUND=0` .. `P3_DIGEST=3`), FIFO within
      each effective priority lane (tie-broken by monotonic `seq`).
    - Anti-starvation promotion elevates repeatedly preempted `P2`/`P3` items by
      1 level per `max_preemptions_before_promote` preemptions, capped at `P1_URGENT`
      so `P0_FOREGROUND` remains strictly supreme.
    - When queue pressure reaches `high_watermark`, waiting `P2_NORMAL` or
      `P3_DIGEST` requests sharing compatible
      `(effective_priority, source, channel_id, system_prompt, temperature)` (with
      `source is not None`) coalesce in O(N) by combining live `RequestConstituent`s
      and materializing the merged `LLMRequest` once at dispatch time.
    """

    def __init__(
        self,
        *,
        max_preemptions_before_promote: int = 2,
        coalesce_high_watermark: int = 6,
        on_slot_event: Callable[[SlotEvent], None] | None = None,
    ) -> None:
        if max_preemptions_before_promote < 1:
            raise ValueError("max_preemptions_before_promote must be >= 1")
        if coalesce_high_watermark < 2:
            raise ValueError("coalesce_high_watermark must be >= 2")

        self._max_preemptions_before_promote = max_preemptions_before_promote
        self._coalesce_high_watermark = coalesce_high_watermark
        self._on_slot_event = on_slot_event

        self._lanes: dict[Priority, list[ScheduledItem]] = {prio: [] for prio in Priority}
        self._seq_counter = 0
        self._closed = False
        self._cond = asyncio.Condition()

    @property
    def max_preemptions_before_promote(self) -> int:
        return self._max_preemptions_before_promote

    def __len__(self) -> int:
        return self.size()

    def next_sequence_id(self) -> int:
        """Allocate next monotonic sequence ID."""
        self._seq_counter += 1
        return self._seq_counter

    def projected_priority_after_preemption(self, item: ScheduledItem) -> Priority:
        """Compute what `item.effective_priority` would become if preempted once more."""
        next_preempted = item.preempted_count + 1
        threshold = (item.promoted_levels + 1) * self._max_preemptions_before_promote
        if next_preempted >= threshold and item.effective_priority > Priority.P1_URGENT:
            return Priority(int(item.effective_priority) - 1)
        return item.effective_priority

    def size(self) -> int:
        """Return total number of live queued `ScheduledItem`s."""
        self._purge_withdrawn_all_lanes()
        return sum(len(lane) for lane in self._lanes.values())

    def pending_waiters(self) -> int:
        """Return total live waiting callers across all queued items."""
        self._purge_withdrawn_all_lanes()
        return sum(item.waiter_count for lane in self._lanes.values() for item in lane)

    def peek_priority(self) -> Priority | None:
        """Return highest urgency (lowest numeric value) `Priority` waiting, or `None`."""
        self._purge_withdrawn_all_lanes()
        for prio in Priority:
            if self._lanes[prio]:
                return prio
        return None

    def peek_top_priorities(self, limit: int) -> list[Priority]:
        """Return up to `limit` highest-urgency effective priorities in dispatch order."""
        if limit <= 0:
            return []
        self._purge_withdrawn_all_lanes()
        result: list[Priority] = []
        for prio in Priority:
            lane = self._lanes[prio]
            if not lane:
                continue
            take = min(len(lane), limit - len(result))
            result.extend([prio] * take)
            if len(result) >= limit:
                break
        return result

    def peek_top_private_priorities(self, limit: int) -> list[Priority]:
        """Return up to `limit` highest-urgency priorities among privacy-sensitive waiting items."""
        if limit <= 0:
            return []
        self._purge_withdrawn_all_lanes()
        result: list[Priority] = []
        for prio in Priority:
            for item in self._lanes[prio]:
                if item.is_privacy_sensitive():
                    result.append(prio)
                    if len(result) >= limit:
                        return result
        return result

    def peek_top_public_priorities(self, limit: int) -> list[Priority]:
        """Return up to `limit` highest-urgency priorities among non-sensitive waiting items."""
        if limit <= 0:
            return []
        self._purge_withdrawn_all_lanes()
        result: list[Priority] = []
        for prio in Priority:
            for item in self._lanes[prio]:
                if not item.is_privacy_sensitive():
                    result.append(prio)
                    if len(result) >= limit:
                        return result
        return result

    async def enqueue(
        self,
        request_or_item: LLMRequest | ScheduledItem,
        *,
        future: asyncio.Future[LLMResult] | None = None,
        now_ms: int = 0,
    ) -> ScheduledItem:
        """Insert a new request or item into its effective priority lane in FIFO order."""
        item, _ = await self.enqueue_with_constituent(
            request_or_item,
            future=future,
            now_ms=now_ms,
        )
        return item

    async def enqueue_with_constituent(
        self,
        request_or_item: LLMRequest | ScheduledItem,
        *,
        future: asyncio.Future[LLMResult] | None = None,
        now_ms: int = 0,
    ) -> tuple[ScheduledItem, RequestConstituent]:
        """Insert a request or item and return `(ScheduledItem, RequestConstituent)`."""
        async with self._cond:
            if self._closed:
                raise RuntimeError("AdaptivePriorityQueue is closed")
            if isinstance(request_or_item, ScheduledItem):
                item = request_or_item
                item.mark_enqueued(now_ms)
                if future is not None:
                    existing = next(
                        (c for c in item.constituents if c.future is future),
                        None,
                    )
                    if existing is None:
                        if (
                            len(item.constituents) == 1
                            and item.constituents[0].future is None
                        ):
                            item.constituents[0].future = future
                            constituent = item.constituents[0]
                        else:
                            constituent = RequestConstituent(
                                request=item.request,
                                enqueued_at_ms=now_ms,
                                future=future,
                            )
                            item.constituents.append(constituent)
                            item._dirty_assembly = True
                    else:
                        constituent = existing
                else:
                    constituent = item.constituents[0]
            else:
                self._seq_counter += 1
                constituent = RequestConstituent(
                    request=request_or_item,
                    enqueued_at_ms=now_ms,
                    future=future,
                )
                item = ScheduledItem(
                    request=request_or_item,
                    seq=self._seq_counter,
                    enqueued_at_ms=now_ms,
                    constituents=[constituent],
                )

            self._insert_sorted_locked(item)
            self._cond.notify_all()
            return item, constituent

    async def requeue(
        self,
        item: ScheduledItem,
        *,
        now_ms: int = 0,
    ) -> bool:
        """Requeue a preempted item, applying anti-starvation promotion if eligible.

        Returns `True` if the item's `effective_priority` was promoted by 1 level.
        """
        promoted_event: SlotEvent | None = None
        promoted = False

        async with self._cond:
            if not item.purge_withdrawn():
                return False

            item.mark_enqueued(now_ms)
            threshold = (item.promoted_levels + 1) * self._max_preemptions_before_promote
            if (
                item.preempted_count >= threshold
                and item.effective_priority > Priority.P1_URGENT
            ):
                old_prio = item.effective_priority
                new_prio = Priority(int(old_prio) - 1)
                item.effective_priority = new_prio
                item.promoted_levels += 1
                item._dirty_assembly = True
                promoted = True
                promoted_event = SlotEvent(
                    timestamp_ms=now_ms,
                    kind=SlotEventKind.PROMOTED,
                    request_id=item.request.request_id,
                    priority=new_prio,
                    slot_id=None,
                    queue_depth=self._raw_size_locked() + 1,
                    detail=(
                        f"promoted {old_prio.name}->{new_prio.name} "
                        f"after {item.preempted_count} preemptions"
                    ),
                )

            self._insert_sorted_locked(item)
            self._cond.notify_all()

        if promoted_event is not None and self._on_slot_event is not None:
            self._on_slot_event(promoted_event)

        return promoted

    async def requeue_without_promotion(
        self,
        item: ScheduledItem,
        *,
        now_ms: int = 0,
    ) -> None:
        """Insert a split overflow item back into its lane without promotion checks."""
        async with self._cond:
            if not item.purge_withdrawn():
                return
            item.mark_enqueued(now_ms)
            self._insert_sorted_locked(item)
            self._cond.notify_all()

    async def coalesce_pending(
        self,
        high_watermark: int | None = None,
        *,
        now_ms: int = 0,
    ) -> list[SlotEvent]:
        """Coalesce compatible waiting `P2_NORMAL` / `P3_DIGEST` items when pressured.

        Only merges waiting requests sharing compatible
        `(effective_priority, source, channel_id, system_prompt, temperature)`
        (with `source is not None`), storing constituent `(request, future)` pairs
        in O(N) and deferring prompt string assembly until dispatch. A live
        constituent with `allow_coalesce=False` keeps its item independent.
        """
        watermark = self._coalesce_high_watermark if high_watermark is None else high_watermark
        emitted: list[SlotEvent] = []

        async with self._cond:
            self._purge_withdrawn_all_lanes()
            raw_size = self._raw_size_locked()
            raw_waiters = sum(
                item.waiter_count for lane in self._lanes.values() for item in lane
            )
            if raw_size < watermark and raw_waiters < watermark:
                return []

            for lane_prio in (Priority.P2_NORMAL, Priority.P3_DIGEST):
                lane = self._lanes[lane_prio]
                if len(lane) < 2:
                    continue

                groups: dict[CoalesceKey, list[ScheduledItem]] = {}
                new_lane: list[ScheduledItem] = []

                for item in lane:
                    live = item.live_constituents()
                    if not live:
                        continue
                    lead_req = live[0].request
                    src = lead_req.source
                    if src is None or any(
                        c.request.metadata.get("allow_coalesce", True) is False for c in live
                    ):
                        new_lane.append(item)
                        continue

                    key: CoalesceKey = (
                        lane_prio,
                        src,
                        lead_req.channel_id,
                        lead_req.system_prompt,
                        lead_req.temperature,
                    )
                    bucket = groups.get(key)
                    if bucket is None:
                        groups[key] = [item]
                        new_lane.append(item)
                    else:
                        bucket.append(item)

                if not any(len(group) > 1 for group in groups.values()):
                    self._lanes[lane_prio] = new_lane
                    continue

                self._lanes[lane_prio] = new_lane
                current_depth = self._raw_size_locked()

                for group in groups.values():
                    if len(group) < 2:
                        continue
                    lead = group[0]
                    lead_id = lead.live_constituents()[0].request.request_id
                    absorbed = group[1:]

                    for victim in absorbed:
                        victim_live = victim.live_constituents()
                        lead.constituents.extend(victim_live)
                        lead.preempted_count = max(
                            lead.preempted_count,
                            victim.preempted_count,
                        )
                        lead.accumulated_queue_wait_ms = max(
                            lead.accumulated_queue_wait_ms,
                            victim.accumulated_queue_wait_ms,
                        )
                        if victim.last_queued_at_ms is not None:
                            if lead.last_queued_at_ms is None:
                                lead.last_queued_at_ms = victim.last_queued_at_ms
                            else:
                                lead.last_queued_at_ms = min(
                                    lead.last_queued_at_ms,
                                    victim.last_queued_at_ms,
                                )

                        for c in victim_live:
                            emitted.append(
                                SlotEvent(
                                    timestamp_ms=now_ms,
                                    kind=SlotEventKind.COALESCED,
                                    request_id=c.request.request_id,
                                    priority=lane_prio,
                                    slot_id=None,
                                    queue_depth=current_depth,
                                    detail=f"merged_into={lead_id}",
                                )
                            )

                    lead._dirty_assembly = True

        if emitted and self._on_slot_event is not None:
            for event in emitted:
                self._on_slot_event(event)

        return emitted

    async def pop_next(self, *, now_ms: int | None = None) -> ScheduledItem | None:
        """Pop, materialize, and return the highest-priority live FIFO item, or `None`."""
        async with self._cond:
            return self._pop_next_locked(now_ms=now_ms)

    async def wait_for_item(
        self,
        *,
        now_ms_fn: Callable[[], int] | None = None,
        predicate: Callable[[ScheduledItem], bool] | None = None,
    ) -> ScheduledItem | None:
        """Block until a matching live item is available and pop it, or return `None` when closed."""
        async with self._cond:
            while True:
                self._purge_withdrawn_all_lanes()
                if self._raw_size_locked() > 0:
                    now_ms = now_ms_fn() if now_ms_fn is not None else None
                    item = self._pop_next_locked(now_ms=now_ms, predicate=predicate)
                    if item is not None:
                        return item
                if self._closed:
                    return None
                await self._cond.wait()

    def _pop_next_locked(
        self,
        *,
        now_ms: int | None = None,
        predicate: Callable[[ScheduledItem], bool] | None = None,
    ) -> ScheduledItem | None:
        for prio in Priority:
            lane = self._lanes[prio]
            idx = 0
            while idx < len(lane):
                item = lane[idx]
                if not item.purge_withdrawn():
                    lane.pop(idx)
                    continue
                if predicate is not None and not predicate(item):
                    idx += 1
                    continue
                lane.pop(idx)
                if now_ms is not None:
                    item.mark_dequeued(now_ms)
                item.materialize_request()
                return item
        return None

    async def close(self) -> None:
        """Mark queue closed and wake all waiting slot workers."""
        async with self._cond:
            self._closed = True
            self._cond.notify_all()

    async def notify_waiters(self) -> None:
        """Wake sleeping slot workers to re-evaluate dispatch predicates."""
        async with self._cond:
            self._cond.notify_all()

    async def reopen(self) -> None:
        """Reopen queue for a restarted pool generation."""
        async with self._cond:
            self._closed = False

    async def drain_all(self) -> list[ScheduledItem]:
        """Remove and return all remaining queued items in priority-FIFO order."""
        async with self._cond:
            drained: list[ScheduledItem] = []
            for prio in Priority:
                drained.extend(self._lanes[prio])
                self._lanes[prio].clear()
            return drained

    def _raw_size_locked(self) -> int:
        return sum(len(lane) for lane in self._lanes.values())

    def _purge_withdrawn_all_lanes(self) -> None:
        for prio in Priority:
            lane = self._lanes[prio]
            if not lane:
                continue
            self._lanes[prio] = [item for item in lane if item.purge_withdrawn()]

    def _insert_sorted_locked(self, item: ScheduledItem) -> None:
        lane = self._lanes[item.effective_priority]
        if not lane or lane[-1].seq <= item.seq:
            lane.append(item)
            return
        seqs = [existing.seq for existing in lane]
        idx = bisect_right(seqs, item.seq)
        lane.insert(idx, item)
