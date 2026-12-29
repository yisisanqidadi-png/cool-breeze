"""Core runtime orchestration and deterministic replay benchmark runner for Cool Breeze v0.2."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import math
from collections.abc import Awaitable, Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from enum import StrEnum
from functools import partial
from pathlib import Path
from typing import Any, Literal, TypeVar
from uuid import uuid4

import yaml
from pydantic import BaseModel, Field

from cool_breeze.core.bus import EventBus
from cool_breeze.core.clock import Clock, ManualClock
from cool_breeze.core.memory_types import DeferredAlert, PreferenceSignal
from cool_breeze.core.rules import DynamicRuleStore
from cool_breeze.core.schemas import (
    EventEpisode,
    EventSource,
    FocusState,
    LLMRequest,
    LLMResult,
    Priority,
    RawEvent,
    ReminderAction,
    SlotEvent,
    SlotEventKind,
    UserFeedback,
)
from cool_breeze.funnel.l0_coalescer import L0Coalescer, L0Config
from cool_breeze.funnel.l1_scorer import EmbeddingBackend, L1Config, L1Evaluation, L1Scorer
from cool_breeze.funnel.l2_decider import L2Config, L2Decider, L2Outcome
from cool_breeze.llm.base import LLMProvider
from cool_breeze.llm.sim_provider import ThrottledSimProvider
from cool_breeze.memory.preference import PreferenceConfig, PreferenceEngine
from cool_breeze.memory.store import MemoryStore
from cool_breeze.memory.working_memory import WorkingMemory, WorkingMemoryConfig
from cool_breeze.scheduler.preemptive_pool import PreemptivePool, SchedulerConfig

DEFAULT_SYSTEM_PROMPT = (
    "You are Cool Breeze, a calm local-first Personal Agent. "
    "Analyze the event episode concisely and reply ONLY with a valid compact JSON object "
    'having keys: "action" ("interrupt"|"defer_digest"|"silent_log"), '
    '"urgency" (integer 1-5), "title" (string), "summary" (string), "reasoning" (string).'
)
FOREGROUND_SYSTEM_PROMPT = (
    "You are Cool Breeze, a fast local Personal Agent responding to an interactive user query."
)

ReplayMode = Literal["naive", "no_preemption", "cool_breeze", "full_cascade"]
T = TypeVar("T")


class RuntimeLifecycleState(StrEnum):
    """Explicit lifecycle states for `CoolBreezeRuntime`."""

    IDLE = "idle"
    RUNNING = "running"
    DRAINING = "draining"
    STOPPED = "stopped"


class ReplayConfig(BaseModel):
    """Configuration for deterministic replay evaluation."""

    l0: L0Config = Field(default_factory=L0Config)
    l1: L1Config = Field(default_factory=L1Config)
    l2: L2Config = Field(default_factory=L2Config)
    scheduler: SchedulerConfig = Field(default_factory=SchedulerConfig)
    working_memory: WorkingMemoryConfig = Field(default_factory=WorkingMemoryConfig)
    preference: PreferenceConfig = Field(default_factory=PreferenceConfig)
    provider_name: str = "sim-arc130t-qwen3-4b"
    ttft_ms: float = Field(default=378.0, ge=0.0)
    prefill_tokens_per_sec: float = Field(default=350.0, gt=0.0)
    decode_tokens_per_sec: float = Field(default=21.6, gt=0.0)
    bg_output_tokens: int = Field(default=64, ge=1)
    fg_output_tokens: int = Field(default=48, ge=1)


class ReplaySummary(BaseModel):
    """Aggregated quantitative metrics from a single matched-cohort replay run."""

    mode_name: str
    provider_name: str
    max_concurrency_configured: int
    total_raw_events: int
    focus_updates: int
    l0_dropped_noise: int
    l0_dropped_duplicates: int
    l1_dropped: int = 0
    l1_dropped_suppressed: int = 0
    l1_promoted: int = 0
    episodes_submitted: int
    llm_calls_started: int
    llm_calls_completed: int
    llm_calls_cancelled: int
    preemptions: int
    coalesced_requests: int
    shed_requests: int
    l2_interrupts: int = 0
    l2_deferred: int = 0
    l2_silent: int = 0
    cooldown_suppressed: int = 0
    deferred_flushed: int = 0
    total_prompt_tokens: int
    total_completion_tokens: int
    total_tokens: int
    wasted_tokens_from_cancelled: int
    compression_ratio: float
    max_observed_concurrency: int
    # Foreground P0 cohort (matched across all modes by raw source == fg_chat)
    p0_total: int
    p0_served: int
    p0_p50_ms: float
    p0_p95_ms: float
    p0_max_ms: float
    # Ground-truth urgent cohort (matched across all modes by raw metadata ground_truth_action == interrupt)
    gt_urgent_total: int
    gt_urgent_served: int
    gt_urgent_missed: int
    gt_urgent_p50_ms: float
    gt_urgent_p95_ms: float
    gt_urgent_max_ms: float
    # Explicit + L1-promoted P1 lane cohort
    p1_lane_count: int
    p1_lane_p95_ms: float
    # Queue residency (excluding prior execution time before preemption)
    avg_queue_wait_ms: float
    all_p95_ms: float
    simulated_duration_ms: int
    final_focus_state: FocusState


def load_jsonl_events(path: str | Path, *, validate_monotonic: bool = True) -> list[RawEvent]:
    """Load and validate a JSONL trace file of `RawEvent`s."""
    file_path = Path(path)
    events: list[RawEvent] = []
    prev_ts: int | None = None
    with file_path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                event = RawEvent.model_validate_json(stripped)
            except Exception as exc:
                raise ValueError(f"Invalid RawEvent at {file_path}:{line_no}") from exc
            if validate_monotonic and prev_ts is not None and event.timestamp_ms < prev_ts:
                raise ValueError(
                    f"Non-monotonic timestamp at {file_path}:{line_no}: "
                    f"{event.timestamp_ms} < {prev_ts}"
                )
            prev_ts = event.timestamp_ms
            events.append(event)
    return events


def load_replay_config(path: str | Path) -> tuple[ReplayConfig, Path | None]:
    """Load and validate a YAML replay configuration file."""
    cfg_path = Path(path)
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Replay config must be a YAML mapping: {cfg_path}")

    l0_raw = raw.get("l0") or {}
    l1_raw = raw.get("l1") or {}
    l2_raw = raw.get("l2") or {}
    sched_raw = raw.get("scheduler") or {}
    mem_raw = raw.get("memory") or {}
    prov_raw = raw.get("provider") or {}
    replay_raw = raw.get("replay") or {}

    wm_fields = {
        k: v
        for k, v in mem_raw.items()
        if k in WorkingMemoryConfig.model_fields
    }
    pref_fields = {
        k: v
        for k, v in mem_raw.items()
        if k in PreferenceConfig.model_fields
    }

    replay_cfg = ReplayConfig(
        l0=L0Config.model_validate(l0_raw),
        l1=L1Config.model_validate(l1_raw),
        l2=L2Config.model_validate(l2_raw),
        scheduler=SchedulerConfig.model_validate(sched_raw),
        working_memory=WorkingMemoryConfig.model_validate(wm_fields),
        preference=PreferenceConfig.model_validate(pref_fields),
        provider_name=str(prov_raw.get("name", "sim-arc130t-qwen3-4b")),
        ttft_ms=float(prov_raw.get("ttft_ms", 378.0)),
        prefill_tokens_per_sec=float(prov_raw.get("prefill_tokens_per_sec", 350.0)),
        decode_tokens_per_sec=float(prov_raw.get("decode_tokens_per_sec", 21.6)),
        bg_output_tokens=int(prov_raw.get("bg_output_tokens", 64)),
        fg_output_tokens=int(prov_raw.get("fg_output_tokens", 48)),
    )

    dataset_rel = replay_raw.get("dataset")
    dataset_path: Path | None = None
    if isinstance(dataset_rel, str) and dataset_rel.strip():
        candidate = Path(dataset_rel)
        if not candidate.is_absolute():
            repo_candidate = cfg_path.resolve().parent.parent / candidate
            dataset_path = repo_candidate if repo_candidate.exists() else candidate
        else:
            dataset_path = candidate

    return replay_cfg, dataset_path


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(ordered[idx], 2)


def _episode_priority(episode: EventEpisode) -> Priority:
    """Assign lane priority: fast-tracked/promoted P0/P1 stay high; ambient defaults to P3."""
    if episode.priority in (Priority.P0_FOREGROUND, Priority.P1_URGENT):
        return episode.priority
    if episode.source in (EventSource.IM_GROUP, EventSource.WEBHOOK, EventSource.WORKSPACE):
        return Priority.P3_DIGEST
    return Priority.P2_NORMAL


def _format_foreground_prompt(raw_text: str) -> str:
    """Shared foreground prompt formatter ensuring B0/B2/B3 service-time parity."""
    return raw_text.strip()


def build_llm_request_for_episode(
    episode: EventEpisode,
    *,
    focus_state: FocusState,
    bg_output_tokens: int = 64,
    fg_output_tokens: int = 48,
) -> LLMRequest:
    """Convert an `EventEpisode` into an `LLMRequest` for `PreemptivePool`."""
    priority = _episode_priority(episode)
    is_fg = priority == Priority.P0_FOREGROUND or episode.source == EventSource.FOREGROUND_CHAT
    system_prompt = FOREGROUND_SYSTEM_PROMPT if is_fg else DEFAULT_SYSTEM_PROMPT
    if is_fg:
        user_prompt = _format_foreground_prompt(episode.merged_text)
        max_tokens = max(64, fg_output_tokens)
        sim_tokens = fg_output_tokens
    else:
        user_prompt = (
            f"[focus={focus_state.value} | source={episode.source.value} "
            f"| channel={episode.channel_id} | raw_count={episode.raw_count}]\n"
            f"{episode.merged_text}"
        )
        max_tokens = max(256, bg_output_tokens)
        sim_tokens = bg_output_tokens

    privacy = episode.metadata.get("privacy_sensitive")
    is_private = bool(privacy) or (is_fg and privacy is not False)
    return LLMRequest(
        request_id=f"req-{episode.episode_id}",
        priority=priority,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        max_tokens=max_tokens,
        episode_id=episode.episode_id,
        source=episode.source,
        channel_id=episode.channel_id,
        metadata={
            "semantic_mode": "foreground" if is_fg else "background",
            "sim_output_tokens": sim_tokens,
            "fast_tracked": episode.fast_tracked,
            "raw_count": episode.raw_count,
            "window_end_ms": episode.window_end_ms,
            "privacy_sensitive": is_private,
            **({"allow_coalesce": False} if is_private else {}),
        },
    )


class CoolBreezeRuntime:
    """End-to-end async runtime wiring EventBus -> L0 [-> L1 -> L2 + SQLite Memory] -> Pool."""

    def __init__(
        self,
        provider: LLMProvider,
        clock: Clock,
        *,
        l0_config: L0Config | None = None,
        l1_config: L1Config | None = None,
        l1_backend: EmbeddingBackend | None = None,
        l2_config: L2Config | None = None,
        scheduler_config: SchedulerConfig | None = None,
        working_memory_config: WorkingMemoryConfig | None = None,
        preference_config: PreferenceConfig | None = None,
        memory_db_path: str | Path | None = None,
        memory_wal_mode: bool = True,
        enable_sprint1: bool = False,
        bus_maxsize: int = 1024,
        max_history: int | None = 2000,
        offload_blocking: bool | None = None,
        on_result: Callable[[EventEpisode, LLMResult], Awaitable[None] | None] | None = None,
        on_decision: Callable[[L2Outcome], Awaitable[None] | None] | None = None,
        on_deferred_flush: Callable[[list[DeferredAlert]], Awaitable[None] | None] | None = None,
        on_slot_event: Callable[[SlotEvent], None] | None = None,
        on_l1_eval: Callable[[L1Evaluation], Awaitable[None] | None] | None = None,
        on_focus_change: Callable[[FocusState, RawEvent], None] | None = None,
    ) -> None:
        self.clock = clock
        self.provider = provider
        if max_history is not None and max_history < 0:
            raise ValueError("max_history must be non-negative or None")
        self._max_history = max_history
        self._offload_blocking = (
            not isinstance(clock, ManualClock) if offload_blocking is None else offload_blocking
        )
        self._funnel_executor: ThreadPoolExecutor | None = None
        self.bus = EventBus(default_maxsize=bus_maxsize)
        self.focus_state: FocusState = FocusState.IDLE
        self.pool = PreemptivePool(
            provider=provider,
            clock=clock,
            config=scheduler_config,
            on_slot_event=on_slot_event,
        )

        self._sprint1_enabled = (
            enable_sprint1
            or l1_config is not None
            or l2_config is not None
            or memory_db_path is not None
            or working_memory_config is not None
            or preference_config is not None
        )
        self.memory_store: MemoryStore | None = None
        self.working_memory: WorkingMemory | None = None
        self.preference_engine: PreferenceEngine | None = None
        self.rule_store: DynamicRuleStore = DynamicRuleStore(store=None, clock=clock)
        self.l1_scorer: L1Scorer | None = None
        self.l2_decider: L2Decider | None = None

        if self._sprint1_enabled:
            self.memory_store = MemoryStore(
                memory_db_path or ":memory:",
                wal_mode=memory_wal_mode,
            )
            self.working_memory = WorkingMemory(
                self.memory_store,
                config=working_memory_config,
                clock=clock,
            )
            self.preference_engine = PreferenceEngine(
                self.memory_store,
                config=preference_config,
                clock=clock,
            )
            self.rule_store = DynamicRuleStore(store=self.memory_store, clock=clock)
            self.l1_scorer = L1Scorer(
                config=l1_config,
                backend=l1_backend,
                working_memory=self.working_memory,
                preference_engine=self.preference_engine,
                rule_store=self.rule_store,
            )
            self.l2_decider = L2Decider(
                pool=self.pool,
                clock=clock,
                config=l2_config,
                working_memory=self.working_memory,
                preference_engine=self.preference_engine,
                focus_state_getter=lambda: self.focus_state,
                offload_db=self._offload_blocking,
            )

        effective_l0_config = l0_config
        if (
            self._sprint1_enabled
            and memory_db_path is not None
            and str(memory_db_path) != ":memory:"
        ):
            session_prefix = f"ep-{uuid4().hex[:8]}"
            if effective_l0_config is None:
                effective_l0_config = L0Config(episode_id_prefix=session_prefix)
            elif "episode_id_prefix" not in effective_l0_config.model_fields_set:
                effective_l0_config = effective_l0_config.model_copy(
                    update={"episode_id_prefix": session_prefix}
                )

        self.coalescer = L0Coalescer(
            clock=clock,
            config=effective_l0_config,
            on_focus_change=self._handle_focus_change,
            early_urgent_check=(
                self.l1_scorer.is_subtle_urgent_event
                if self.l1_scorer is not None
                else None
            ),
            rule_store=self.rule_store,
        )

        self._on_result = on_result
        self._on_decision = on_decision
        self._on_deferred_flush = on_deferred_flush
        self._on_l1_eval = on_l1_eval
        self._on_focus_change = on_focus_change
        self._lifecycle_lock = asyncio.Lock()
        self._state = RuntimeLifecycleState.IDLE
        self._drain_task: asyncio.Task[None] | None = None
        self._funnel_task: asyncio.Task[None] | None = None
        self._deferred_timer_task: asyncio.Task[None] | None = None
        self._deferred_wakeup = asyncio.Event()
        self._deferred_retry_after_ms: int | None = None
        self._deferred_retry_attempts = 0
        self._inflight: set[asyncio.Task[object]] = set()
        self._delivery_tasks: set[asyncio.Task[object]] = set()
        self.results: list[tuple[EventEpisode, LLMResult]] = []
        self.decisions: list[L2Outcome] = []
        self.l1_evaluations: list[L1Evaluation] = []
        self.flushed_digests: list[DeferredAlert] = []
        self.errors: list[BaseException] = []
        self.total_decisions: int = 0
        self.total_errors: int = 0

    @property
    def state(self) -> RuntimeLifecycleState:
        return self._state

    def _append_bounded(self, buf: list[T], item: T) -> None:
        self._extend_bounded(buf, (item,))

    def _extend_bounded(self, buf: list[T], items: Iterable[T]) -> None:
        batch = list(items)
        if not batch:
            return
        if buf is self.decisions:
            self.total_decisions += len(batch)
        elif buf is self.errors:
            self.total_errors += len(batch)
        buf.extend(batch)
        if self._max_history is not None and len(buf) > self._max_history:
            del buf[: len(buf) - self._max_history]

    async def _run_funnel(self, fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        if self._funnel_executor is None:
            self._funnel_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cb-funnel")
        return await asyncio.get_running_loop().run_in_executor(
            self._funnel_executor, partial(fn, *args, **kwargs)
        )

    async def _run_db(self, fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        if self._offload_blocking and self.memory_store is not None:
            return await self.memory_store.run(fn, *args, **kwargs)
        return fn(*args, **kwargs)

    def _track_task(self, task: asyncio.Task[object], *, delivery: bool = False) -> None:
        self._inflight.add(task)
        if delivery:
            self._delivery_tasks.add(task)
        task.add_done_callback(self._on_task_done)

    def _schedule_deferred_backoff(self, *, wake: bool = True) -> None:
        self._deferred_retry_attempts += 1
        base_ms = 500
        if self.preference_engine is not None:
            max_defer = self.preference_engine.config.default_max_defer_ms
            if max_defer > 0:
                base_ms = min(500, max(50, max_defer // 2))
        backoff_ms = min(30_000, base_ms * (2 ** min(self._deferred_retry_attempts - 1, 6)))
        self._deferred_retry_after_ms = self.clock.now_ms() + backoff_ms
        if wake:
            self._deferred_wakeup.set()

    def _reset_deferred_backoff(self) -> None:
        self._deferred_retry_after_ms = None
        self._deferred_retry_attempts = 0

    def _finish_deferred_delivery(self, flushed: list[DeferredAlert]) -> None:
        self._reset_deferred_backoff()
        self._extend_bounded(self.flushed_digests, flushed)
        memory = self.working_memory
        if memory is None:
            return
        now = self.clock.now_ms()

        def record_cooldowns() -> list[Exception]:
            errors = []
            for alert in flushed:
                try:
                    memory.record_alert_sent(
                        alert.topic_key,
                        episode_id=alert.episode_id,
                        urgency=alert.decision.urgency,
                        now_ms=now,
                    )
                except Exception as exc:
                    errors.append(exc)
            return errors

        if self._offload_blocking and self.memory_store is not None:
            # Submit onto the FIFO single-thread SQLite executor immediately so cooldown
            # persistence executes ahead of any subsequent L2 check_cooldown submission.
            fut = self.memory_store.submit(record_cooldowns)

            async def collect_errors() -> None:
                self._extend_bounded(self.errors, await fut)

            self._track_task(
                asyncio.create_task(collect_errors(), name="cb-digest-cooldowns"),
                delivery=True,
            )
        else:
            self._extend_bounded(self.errors, record_cooldowns())

    def _rollback_deferred(self, flushed: list[DeferredAlert]) -> None:
        engine = self.preference_engine
        ids = [alert.defer_id for alert in flushed if alert.defer_id is not None]
        if engine is None or not ids:
            return

        engine.queue_failed_claims(ids)
        if self.l2_decider is not None:
            self.l2_decider.record_deferred_rollback(len(ids))
        self._schedule_deferred_backoff()
        if self._offload_blocking:
            rollback = self._run_db(engine.restore_failed_claims)
            self._track_task(asyncio.create_task(rollback, name="cb-digest-rollback"), delivery=True)
        else:
            try:
                engine.restore_failed_claims()
            except Exception as exc:
                self._append_bounded(self.errors, exc)

    def _deliver_deferred_flush(self, flushed: list[DeferredAlert]) -> bool:
        """Deliver callbacks on the loop, rolling back DB claims on failure."""
        if not flushed:
            return True
        try:
            maybe = self._on_deferred_flush(flushed) if self._on_deferred_flush is not None else None
        except BaseException as exc:
            self._rollback_deferred(flushed)
            if not isinstance(exc, Exception):
                raise
            self._append_bounded(self.errors, exc)
            return False

        if inspect.isawaitable(maybe):

            async def _deliver() -> None:
                try:
                    await maybe
                except BaseException:
                    self._rollback_deferred(flushed)
                    raise
                self._finish_deferred_delivery(flushed)

            self._track_task(asyncio.create_task(_deliver(), name="cb-deferred-flush"), delivery=True)
        else:
            self._finish_deferred_delivery(flushed)
        return True

    async def flush_aged_deferred_now(self) -> bool:
        """Flush any deferred alerts that have already reached their max-age deadline."""
        if self.l2_decider is None:
            return False
        now = self.clock.now_ms()
        if self._offload_blocking:
            claim = asyncio.create_task(self._flush_aged(now), name="cb-aged-claim-now")
            try:
                return await asyncio.shield(claim)
            except asyncio.CancelledError:
                self._track_task(claim, delivery=True)
                raise
        return await self._flush_aged(now)

    async def _flush_aged(self, now: int) -> bool:
        assert self.l2_decider is not None
        flushed = await self._run_db(self.l2_decider.flush_aged_deferred, now_ms=now)
        if flushed:
            self._deliver_deferred_flush(flushed)
        return bool(flushed)

    async def _deferred_flush_loop(self) -> None:
        """Background timer waking at `next_deferred_deadline_ms()` to flush aged alerts."""
        while True:
            self._deferred_wakeup.clear()
            if self.preference_engine is None or self.l2_decider is None:
                return
            deadline_failed = False
            try:
                deadline = await self._run_db(self.preference_engine.next_deferred_deadline_ms)
            except Exception as exc:
                self._append_bounded(self.errors, exc)
                self._schedule_deferred_backoff(wake=False)
                deadline = None
                deadline_failed = True

            if deadline is None:
                if not deadline_failed:
                    if self._deferred_wakeup.is_set():
                        # A rollback or enqueue superseded this read while SQLite was busy.
                        continue
                    self._reset_deferred_backoff()
                    await self._deferred_wakeup.wait()
                    continue
                assert self._deferred_retry_after_ms is not None
                effective_deadline = self._deferred_retry_after_ms
            else:
                effective_deadline = max(deadline, self._deferred_retry_after_ms or 0)

            now = self.clock.now_ms()
            if deadline is not None and effective_deadline <= now:
                try:
                    if self._offload_blocking:
                        # A worker can commit a claim after timer cancellation. Finish delivery
                        # before shutdown so that such a claim is never lost.
                        claim = asyncio.create_task(self._flush_aged(now), name="cb-aged-claim")
                        try:
                            delivered = await asyncio.shield(claim)
                        except asyncio.CancelledError:
                            self._track_task(claim, delivery=True)
                            raise
                    else:
                        delivered = await self._flush_aged(now)
                except Exception as exc:
                    self._append_bounded(self.errors, exc)
                    self._schedule_deferred_backoff(wake=False)
                    assert self._deferred_retry_after_ms is not None
                    effective_deadline = self._deferred_retry_after_ms
                    now = self.clock.now_ms()
                else:
                    if delivered:
                        await asyncio.sleep(0)
                    else:
                        # Recompute next deadline after an empty competing claim so a newer
                        # pending alert is never stranded waiting for another enqueue.
                        try:
                            recheck = await self._run_db(
                                self.preference_engine.next_deferred_deadline_ms
                            )
                        except Exception as exc:
                            self._append_bounded(self.errors, exc)
                            self._schedule_deferred_backoff(wake=False)
                        else:
                            if recheck is None:
                                if not self._deferred_wakeup.is_set():
                                    self._reset_deferred_backoff()
                                    await self._deferred_wakeup.wait()
                            elif recheck > self.clock.now_ms():
                                self._reset_deferred_backoff()
                            elif not self._deferred_wakeup.is_set():
                                self._reset_deferred_backoff()
                                await self._deferred_wakeup.wait()
                    continue

            delay_ms = max(1, effective_deadline - now)
            delay_sec = delay_ms / 1000.0
            sleep_task = asyncio.create_task(
                self.clock.sleep(delay_sec), name="cb-defer-sleep"
            )
            wake_task = asyncio.create_task(
                self._deferred_wakeup.wait(), name="cb-defer-wake"
            )
            try:
                await asyncio.wait(
                    {sleep_task, wake_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
            finally:
                for sub in (sleep_task, wake_task):
                    if not sub.done():
                        sub.cancel()
                await asyncio.gather(sleep_task, wake_task, return_exceptions=True)

    def _handle_focus_change(self, state: FocusState, event: RawEvent) -> None:
        self.focus_state = state
        if self._on_focus_change is not None:
            try:
                self._on_focus_change(state, event)
            except Exception as exc:
                self._append_bounded(self.errors, exc)
        if self.l2_decider is not None and state == FocusState.IDLE:
            self._reset_deferred_backoff()
            flush = self.l2_decider.flush_deferred_on_focus_change
            now = self.clock.now_ms()
            if self._offload_blocking:

                async def flush_idle() -> None:
                    try:
                        alerts = await self._run_db(flush, state, now_ms=now)
                    except Exception:
                        self._schedule_deferred_backoff()
                        raise
                    self._deliver_deferred_flush(alerts)

                self._track_task(asyncio.create_task(flush_idle(), name="cb-idle-flush"), delivery=True)
                return
            try:
                flushed = flush(state, now_ms=now)
            except Exception as exc:
                self._append_bounded(self.errors, exc)
                self._schedule_deferred_backoff()
                return
            if flushed:
                self._deliver_deferred_flush(flushed)

    def _on_task_done(self, done_task: asyncio.Task[object]) -> None:
        self._inflight.discard(done_task)
        self._delivery_tasks.discard(done_task)
        if not done_task.cancelled():
            exc = done_task.exception()
            if exc is not None:
                self._append_bounded(self.errors, exc)

    def apply_feedback(
        self,
        feedback: UserFeedback,
        *,
        source: EventSource,
        channel_id: str,
        topic_key: str,
    ) -> PreferenceSignal:
        """Record closed-loop user feedback into SQLite preference memory."""
        if self.preference_engine is None:
            raise RuntimeError("PreferenceEngine is only available when Sprint 1 memory is enabled")
        return self.preference_engine.apply_feedback(
            feedback,
            source=source,
            channel_id=channel_id,
            topic_key=topic_key,
        )

    async def start(self) -> None:
        """Idempotently start the pool and L0 event runner."""
        async with self._lifecycle_lock:
            if self._state == RuntimeLifecycleState.RUNNING:
                return
            if self._state != RuntimeLifecycleState.IDLE:
                raise RuntimeError(f"Cannot start runtime from state {self._state.value}")

            await self.pool.start()
            ready = asyncio.Event()
            self._funnel_task = asyncio.create_task(
                self.coalescer.run(
                    self.bus,
                    self._dispatch_episode,
                    ready_event=ready,
                    backpressure="block",
                    offload_fn=self._run_funnel if self._offload_blocking else None,
                ),
                name="cool-breeze-l0-runner",
            )
            # A runner that exits before subscribing must also unblock startup.
            self._funnel_task.add_done_callback(lambda _: ready.set())
            try:
                await ready.wait()
                if self._funnel_task.done():
                    self._funnel_task.result()
                    raise RuntimeError("L0 runner exited during startup")
            except BaseException:
                self._funnel_task.cancel()
                await asyncio.gather(self._funnel_task, return_exceptions=True)
                self._funnel_task = None
                await self.pool.stop()
                raise
            if self.preference_engine is not None and self.l2_decider is not None:
                self._deferred_timer_task = asyncio.create_task(
                    self._deferred_flush_loop(),
                    name="cool-breeze-deferred-timer",
                )
            self._state = RuntimeLifecycleState.RUNNING

    async def publish(self, event: RawEvent) -> None:
        if self._state != RuntimeLifecycleState.RUNNING:
            raise RuntimeError(f"Runtime is not accepting events (state={self._state.value})")
        await self.bus.publish(event)

    async def submit_foreground(
        self,
        content: str,
        request_id: str | None = None,
        *,
        system_prompt: str | None = None,
        user_prompt: str | None = None,
        max_tokens: int = 192,
        temperature: float = 0.2,
        metadata: dict[str, Any] | None = None,
    ) -> LLMResult:
        """Submit a P0 interactive foreground query tracked under runtime lifecycle."""
        if self._state != RuntimeLifecycleState.RUNNING:
            raise RuntimeError(
                f"Runtime is not accepting foreground queries (state={self._state.value})"
            )
        now_ms = self.clock.now_ms()
        req_meta: dict[str, Any] = {"semantic_mode": "foreground", "sim_output_tokens": 48}
        if metadata:
            req_meta.update(metadata)
        req = LLMRequest(
            request_id=request_id or f"fg-{now_ms}",
            priority=Priority.P0_FOREGROUND,
            system_prompt=system_prompt if system_prompt is not None else FOREGROUND_SYSTEM_PROMPT,
            user_prompt=(
                user_prompt if user_prompt is not None else _format_foreground_prompt(content)
            ),
            max_tokens=max_tokens,
            temperature=temperature,
            source=EventSource.FOREGROUND_CHAT,
            channel_id="foreground",
            metadata=req_meta,
        )
        task: asyncio.Task[LLMResult] = asyncio.create_task(
            self.pool.submit(req),
            name=f"cb-fg-{req.request_id}",
        )
        self._inflight.add(task)
        task.add_done_callback(self._inflight.discard)
        try:
            return await task
        except asyncio.CancelledError:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            raise

    async def _dispatch_episode(self, episode: EventEpisode) -> None:
        is_fg = (
            episode.priority == Priority.P0_FOREGROUND
            or episode.source == EventSource.FOREGROUND_CHAT
        )

        if self._sprint1_enabled and self.l1_scorer is not None and self.l2_decider is not None:
            try:
                if self._offload_blocking:
                    l1_eval = await self._run_funnel(
                        self.l1_scorer.score, episode, now_ms=self.clock.now_ms()
                    )
                else:
                    l1_eval = self.l1_scorer.score(episode, now_ms=self.clock.now_ms())
            except Exception as exc:
                self._append_bounded(self.errors, exc)
                return
            self._append_bounded(self.l1_evaluations, l1_eval)
            if self._on_l1_eval is not None:
                try:
                    maybe_l1 = self._on_l1_eval(l1_eval)
                    if inspect.isawaitable(maybe_l1):
                        await maybe_l1
                except Exception as exc:
                    self._append_bounded(self.errors, exc)
            if not l1_eval.should_escalate:
                return
            scored_ep = l1_eval.episode

            if not is_fg:
                decider = self.l2_decider

                async def _run_l2() -> None:
                    outcome = await decider.decide(
                        scored_ep,
                        focus_state=self.focus_state,
                        related_hits=l1_eval.related_hits,
                        topic_fingerprint=l1_eval.topic_key,
                    )
                    self._append_bounded(self.decisions, outcome)
                    self._append_bounded(self.results, (outcome.episode, outcome.llm_result))
                    if outcome.deferred is not None:
                        self._reset_deferred_backoff()
                        self._deferred_wakeup.set()
                    if self._on_decision is not None:
                        maybe_d = self._on_decision(outcome)
                        if inspect.isawaitable(maybe_d):
                            await maybe_d
                    if self._on_result is not None:
                        maybe_r = self._on_result(outcome.episode, outcome.llm_result)
                        if inspect.isawaitable(maybe_r):
                            await maybe_r

                task: asyncio.Task[object] = asyncio.create_task(
                    _run_l2(), name=f"cb-l2-{scored_ep.episode_id}"
                )
                self._track_task(task)
                return

            episode = scored_ep

        req = build_llm_request_for_episode(episode, focus_state=self.focus_state)

        async def _run_one() -> None:
            result = await self.pool.submit(req)
            self._append_bounded(self.results, (episode, result))
            if self._on_result is not None:
                maybe = self._on_result(episode, result)
                if inspect.isawaitable(maybe):
                    await maybe

        task_v1: asyncio.Task[object] = asyncio.create_task(
            _run_one(), name=f"cb-ep-{episode.episode_id}"
        )
        self._track_task(task_v1)

    async def _close_resources(self) -> None:
        if self._funnel_executor is not None:
            await asyncio.to_thread(self._funnel_executor.shutdown, wait=True)
            self._funnel_executor = None
        if self.memory_store is not None:
            if self._offload_blocking:
                await asyncio.to_thread(self.memory_store.close)
            else:
                self.memory_store.close()

    async def drain_and_stop(self) -> None:
        """Close EventBus, wait for L0 flush and all in-flight jobs, and always stop pool & DB."""
        async with self._lifecycle_lock:
            if self._state == RuntimeLifecycleState.STOPPED:
                return
            if self._state == RuntimeLifecycleState.IDLE:
                await self._close_resources()
                self._state = RuntimeLifecycleState.STOPPED
                return
            if self._drain_task is None:
                self._state = RuntimeLifecycleState.DRAINING
                self._drain_task = asyncio.create_task(
                    self._drain_and_stop_impl(), name="cb-runtime-drain"
                )
            drain_task = self._drain_task

        await asyncio.shield(drain_task)

    async def _drain_and_stop_impl(self) -> None:
        funnel_task = self._funnel_task
        self._funnel_task = None
        deferred_timer = self._deferred_timer_task
        self._deferred_timer_task = None
        try:
            self.bus.close()
            if funnel_task is not None:
                await funnel_task
            while self._inflight:
                batch = list(self._inflight)
                await asyncio.gather(*batch, return_exceptions=True)
        except BaseException:
            if deferred_timer is not None and not deferred_timer.done():
                deferred_timer.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await deferred_timer
            if funnel_task is not None and not funnel_task.done():
                funnel_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await funnel_task
            # SQLite claims may have committed even if the funnel failed. Let their
            # delivery or rollback finish before closing the database.
            for task in self._inflight - self._delivery_tasks:
                if not task.done():
                    task.cancel()
            if self._inflight:
                await asyncio.gather(*list(self._inflight), return_exceptions=True)
            raise
        finally:
            if deferred_timer is not None and not deferred_timer.done():
                deferred_timer.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await deferred_timer
            while self._inflight:
                batch = list(self._inflight)
                await asyncio.gather(*batch, return_exceptions=True)
            stop_task = asyncio.create_task(self.pool.stop())
            pending_cancel: asyncio.CancelledError | None = None
            while not stop_task.done():
                try:
                    await asyncio.shield(stop_task)
                except asyncio.CancelledError as exc:
                    pending_cancel = exc
                except Exception:
                    # Retrieve and propagate the stop failure after leaving the shield.
                    break
            try:
                stop_task.result()
            finally:
                await self._close_resources()
                self._state = RuntimeLifecycleState.STOPPED
                self._drain_task = None
            if pending_cancel is not None:
                raise pending_cancel


def _validate_monotonic_events(events: list[RawEvent]) -> None:
    for idx in range(1, len(events)):
        if events[idx].timestamp_ms < events[idx - 1].timestamp_ms:
            raise ValueError(
                f"events must have non-decreasing timestamps: "
                f"index {idx} ({events[idx].timestamp_ms}) < index {idx - 1} ({events[idx - 1].timestamp_ms})"
            )


async def run_replay_benchmark(
    events: list[RawEvent],
    *,
    mode: ReplayMode,
    config: ReplayConfig | None = None,
) -> ReplaySummary:
    """Run a deterministic matched-cohort discrete-event replay on `events`."""
    cfg = config or ReplayConfig()
    if not events:
        raise ValueError("events must not be empty")
    _validate_monotonic_events(events)

    raw_by_id: dict[str, RawEvent] = {e.event_id: e for e in events}
    p0_ids: set[str] = {e.event_id for e in events if e.source == EventSource.FOREGROUND_CHAT}
    gt_urgent_ids: set[str] = {
        e.event_id
        for e in events
        if e.metadata.get("ground_truth_action") == "interrupt"
    }

    start_ms = events[0].timestamp_ms
    clock = ManualClock(start_ms=start_ms)
    provider = ThrottledSimProvider(
        clock=clock,
        name=cfg.provider_name,
        ttft_ms=cfg.ttft_ms,
        prefill_tokens_per_sec=cfg.prefill_tokens_per_sec,
        decode_tokens_per_sec=cfg.decode_tokens_per_sec,
        default_output_tokens=cfg.bg_output_tokens,
    )

    if mode == "naive":
        sched_cfg = SchedulerConfig(
            max_concurrency=cfg.scheduler.max_concurrency,
            enable_preemption=False,
            enable_backpressure=False,
            coalesce_high_watermark=10_000_000,
            token_budget_per_minute=10_000_000,
        )
        mode_name = "B0 Naive FIFO (No L0 / No Preempt)"
    elif mode == "no_preemption":
        sched_cfg = cfg.scheduler.model_copy(deep=True)
        sched_cfg.enable_preemption = False
        mode_name = "B2 L0 + Priority (No Preempt)"
    elif mode == "cool_breeze":
        sched_cfg = cfg.scheduler.model_copy(deep=True)
        sched_cfg.enable_preemption = True
        mode_name = "B3-v0.1 L0 + Preemptive"
    else:
        sched_cfg = cfg.scheduler.model_copy(deep=True)
        sched_cfg.enable_preemption = True
        mode_name = "B3-v0.2 Full Cascade (L0+L1+L2+Mem)"

    use_l0 = mode != "naive"
    use_sprint1 = mode == "full_cascade"

    store: MemoryStore | None = MemoryStore(":memory:") if use_sprint1 else None
    wm: WorkingMemory | None = (
        WorkingMemory(store, config=cfg.working_memory, clock=clock)
        if store is not None
        else None
    )
    pref: PreferenceEngine | None = (
        PreferenceEngine(store, config=cfg.preference, clock=clock)
        if store is not None
        else None
    )
    l1_cfg = cfg.l1.model_copy()
    l1_scorer: L1Scorer | None = (
        L1Scorer(config=l1_cfg, working_memory=wm, preference_engine=pref)
        if use_sprint1
        else None
    )

    pool = PreemptivePool(provider=provider, clock=clock, config=sched_cfg)
    l2_cfg = cfg.l2.model_copy(
        update={
            "bg_sim_output_tokens": cfg.bg_output_tokens,
            "fg_sim_output_tokens": cfg.fg_output_tokens,
        }
    )
    current_focus = FocusState.IDLE

    l2_decider: L2Decider | None = (
        L2Decider(
            pool=pool,
            clock=clock,
            config=l2_cfg,
            working_memory=wm,
            preference_engine=pref,
            focus_state_getter=lambda: current_focus,
        )
        if use_sprint1
        else None
    )

    def _record_replay_digest_cooldowns(flushed_alerts: list[DeferredAlert]) -> None:
        if wm is None:
            return
        now = clock.now_ms()
        for alert in flushed_alerts:
            wm.record_alert_sent(
                alert.topic_key,
                episode_id=alert.episode_id,
                urgency=alert.decision.urgency,
                now_ms=now,
            )

    def _on_focus(state: FocusState, _event: RawEvent) -> None:
        nonlocal current_focus
        current_focus = state
        if l2_decider is not None and state == FocusState.IDLE:
            flushed_alerts = l2_decider.flush_deferred_on_focus_change(
                state, now_ms=clock.now_ms()
            )
            if flushed_alerts:
                _record_replay_digest_cooldowns(flushed_alerts)

    coalescer = L0Coalescer(
        clock=clock,
        config=cfg.l0,
        on_focus_change=_on_focus,
        early_urgent_check=(
            l1_scorer.is_subtle_urgent_event if l1_scorer is not None else None
        ),
    )
    await pool.start()

    pending_tasks: list[asyncio.Task[None]] = []
    p0_latencies: dict[str, float] = {}
    gt_urgent_latencies: dict[str, float] = {}
    p1_lane_latencies: list[float] = []
    all_latencies: list[float] = []
    queue_waits: list[float] = []
    episodes_submitted = 0
    naive_focus_updates = 0

    def _record_completion(
        member_event_ids: list[str],
        origin_ms: int,
        lane_priority: Priority,
        result: LLMResult,
        *,
        decision_action: ReminderAction | None = None,
    ) -> None:
        completed_ms = clock.now_ms()
        queue_waits.append(result.queue_wait_ms)
        ep_latency = float(max(0, completed_ms - origin_ms))
        all_latencies.append(ep_latency)
        if lane_priority == Priority.P1_URGENT and mode != "naive":
            p1_lane_latencies.append(ep_latency)
        if not result.shed:
            for eid in member_event_ids:
                raw_ev = raw_by_id[eid]
                raw_latency = float(max(0, completed_ms - raw_ev.timestamp_ms))
                if eid in p0_ids and eid not in p0_latencies:
                    p0_latencies[eid] = raw_latency
                if eid in gt_urgent_ids and eid not in gt_urgent_latencies:
                    if decision_action is None or decision_action == ReminderAction.INTERRUPT:
                        gt_urgent_latencies[eid] = raw_latency

    def _submit_request(
        req: LLMRequest,
        member_event_ids: list[str],
        origin_ms: int,
        lane_priority: Priority,
    ) -> None:
        nonlocal episodes_submitted
        episodes_submitted += 1

        async def _exec() -> None:
            result = await pool.submit(req)
            _record_completion(member_event_ids, origin_ms, lane_priority, result)

        pending_tasks.append(asyncio.create_task(_exec(), name=f"replay-{req.request_id}"))

    def _submit_episodes(episodes: list[EventEpisode]) -> None:
        nonlocal episodes_submitted
        for ep in episodes:
            is_fg = (
                ep.priority == Priority.P0_FOREGROUND
                or ep.source == EventSource.FOREGROUND_CHAT
            )
            if use_sprint1 and l1_scorer is not None and l2_decider is not None:
                l1_eval = l1_scorer.score(ep, now_ms=clock.now_ms())
                if not l1_eval.should_escalate:
                    continue
                scored_ep = l1_eval.episode
                if not is_fg:
                    episodes_submitted += 1
                    decider = l2_decider
                    member_ids = list(scored_ep.event_ids)
                    origin_ms = scored_ep.window_end_ms
                    lane_prio = scored_ep.priority

                    async def _exec_l2(
                        _decider: L2Decider = decider,
                        _ep: EventEpisode = scored_ep,
                        _eval: L1Evaluation = l1_eval,
                        _mids: list[str] = member_ids,
                        _orig: int = origin_ms,
                        _prio: Priority = lane_prio,
                    ) -> None:
                        outcome = await _decider.decide(
                            _ep,
                            focus_state=current_focus,
                            related_hits=_eval.related_hits,
                            topic_fingerprint=_eval.topic_key,
                        )
                        _record_completion(
                            _mids,
                            _orig,
                            _prio,
                            outcome.llm_result,
                            decision_action=outcome.decision.action,
                        )

                    pending_tasks.append(
                        asyncio.create_task(_exec_l2(), name=f"replay-l2-{scored_ep.episode_id}")
                    )
                    continue
                ep = scored_ep

            req = build_llm_request_for_episode(
                ep,
                focus_state=current_focus,
                bg_output_tokens=cfg.bg_output_tokens,
                fg_output_tokens=cfg.fg_output_tokens,
            )
            _submit_request(
                req,
                member_event_ids=list(ep.event_ids),
                origin_ms=ep.window_end_ms,
                lane_priority=req.priority,
            )

    async def _settle(turns: int = 8) -> None:
        for _ in range(turns):
            await asyncio.sleep(0)

    async def _advance_until(target_ms: int) -> None:
        await _settle()
        while True:
            due_l0 = coalescer.next_flush_deadline_ms() if use_l0 else None
            due_clk = clock.next_waiter_ms()
            due_def = pref.next_deferred_deadline_ms() if pref is not None else None
            candidates = [
                ts for ts in (due_l0, due_clk, due_def) if ts is not None and ts <= target_ms
            ]
            if not candidates:
                break
            next_ts = max(clock.now_ms(), min(candidates))
            if next_ts > clock.now_ms():
                await clock.advance_to(next_ts)
            await _settle()
            if use_l0 and due_l0 is not None and clock.now_ms() >= due_l0:
                flushed = coalescer.flush_due(clock.now_ms())
                if flushed:
                    _submit_episodes(flushed)
                    await _settle()
            if l2_decider is not None and due_def is not None and clock.now_ms() >= due_def:
                flushed_aged = l2_decider.flush_aged_deferred(now_ms=clock.now_ms())
                if flushed_aged:
                    _record_replay_digest_cooldowns(flushed_aged)
                await _settle()
        await clock.advance_to(target_ms)
        await _settle()
        if use_l0:
            flushed = coalescer.flush_due(clock.now_ms())
            if flushed:
                _submit_episodes(flushed)
                await _settle()
        if l2_decider is not None and pref is not None:
            due_def_end = pref.next_deferred_deadline_ms()
            if due_def_end is not None and clock.now_ms() >= due_def_end:
                flushed_aged_end = l2_decider.flush_aged_deferred(now_ms=clock.now_ms())
                if flushed_aged_end:
                    _record_replay_digest_cooldowns(flushed_aged_end)
                await _settle()

    try:
        idx = 0
        total = len(events)
        while idx < total:
            batch_ts = events[idx].timestamp_ms
            if batch_ts > clock.now_ms():
                await _advance_until(batch_ts)

            batch: list[RawEvent] = []
            while idx < total and events[idx].timestamp_ms == batch_ts:
                batch.append(events[idx])
                idx += 1

            for event in batch:
                if mode == "naive":
                    if event.source == EventSource.FOCUS_STATE:
                        naive_focus_updates += 1
                        raw_focus = str(event.metadata.get("focus_state", "idle")).lower()
                        with contextlib.suppress(ValueError):
                            current_focus = FocusState(raw_focus)
                        continue
                    is_fg = event.source == EventSource.FOREGROUND_CHAT
                    user_prompt = (
                        _format_foreground_prompt(event.content)
                        if is_fg
                        else (
                            f"[focus={current_focus.value} | source={event.source.value} "
                            f"| channel={event.channel_id} | raw_count=1]\n"
                            f"[{event.sender}] {event.content}"
                        )
                    )
                    req = LLMRequest(
                        request_id=f"naive-{event.event_id}",
                        priority=Priority.P2_NORMAL,
                        system_prompt=FOREGROUND_SYSTEM_PROMPT if is_fg else DEFAULT_SYSTEM_PROMPT,
                        user_prompt=user_prompt,
                        max_tokens=(
                            max(64, cfg.fg_output_tokens)
                            if is_fg
                            else max(256, cfg.bg_output_tokens)
                        ),
                        source=event.source,
                        channel_id=event.channel_id,
                        metadata={
                            "semantic_mode": "foreground" if is_fg else "background",
                            "sim_output_tokens": (
                                cfg.fg_output_tokens if is_fg else cfg.bg_output_tokens
                            ),
                        },
                    )
                    _submit_request(
                        req,
                        member_event_ids=[event.event_id],
                        origin_ms=event.timestamp_ms,
                        lane_priority=Priority.P2_NORMAL,
                    )
                else:
                    emitted = coalescer.ingest(event)
                    if emitted:
                        _submit_episodes(emitted)

            await _settle()

        if use_l0:
            remaining_eps = coalescer.flush_all()
            if remaining_eps:
                _submit_episodes(remaining_eps)
                await _settle()

        safety_steps = 0
        while any(not t.done() for t in pending_tasks):
            safety_steps += 1
            if safety_steps > 500_000:
                raise RuntimeError("Replay simulation exceeded maximum safety steps")
            stepped = await clock.step_next()
            await _settle()
            if l2_decider is not None and pref is not None:
                due_def_drain = pref.next_deferred_deadline_ms()
                if due_def_drain is not None and clock.now_ms() >= due_def_drain:
                    flushed_aged_drain = l2_decider.flush_aged_deferred(now_ms=clock.now_ms())
                    if flushed_aged_drain:
                        _record_replay_digest_cooldowns(flushed_aged_drain)
                    await _settle()
            if (
                stepped is None
                and clock.next_waiter_ms() is None
                and any(not t.done() for t in pending_tasks)
            ):
                raise RuntimeError("Replay deadlocked with pending tasks and no waiters")

        await asyncio.gather(*pending_tasks)
    finally:
        await pool.stop()
        if store is not None:
            store.close()

    pool_stats = pool.stats()
    telemetry = pool.telemetry
    preemptions = sum(1 for ev in telemetry if ev.kind == SlotEventKind.PREEMPTED)
    coalesced = sum(1 for ev in telemetry if ev.kind == SlotEventKind.COALESCED)
    shed = sum(1 for ev in telemetry if ev.kind == SlotEventKind.SHED)

    l0_stats = coalescer.stats
    l1_stats = l1_scorer.stats if l1_scorer is not None else None
    l2_stats = l2_decider.stats if l2_decider is not None else None
    total_prompt = provider.total_prompt_tokens
    total_completion = provider.total_completion_tokens_generated
    p0_vals = list(p0_latencies.values())
    gt_vals = list(gt_urgent_latencies.values())

    return ReplaySummary(
        mode_name=mode_name,
        provider_name=provider.name,
        max_concurrency_configured=sched_cfg.max_concurrency,
        total_raw_events=len(events),
        focus_updates=naive_focus_updates if mode == "naive" else l0_stats.focus_updates,
        l0_dropped_noise=0 if mode == "naive" else l0_stats.dropped_noise,
        l0_dropped_duplicates=0 if mode == "naive" else l0_stats.dropped_duplicates,
        l1_dropped=(
            (l1_stats.dropped_low_score + l1_stats.dropped_suppressed)
            if l1_stats is not None
            else 0
        ),
        l1_dropped_suppressed=l1_stats.dropped_suppressed if l1_stats is not None else 0,
        l1_promoted=l1_stats.promoted_urgent if l1_stats is not None else 0,
        episodes_submitted=episodes_submitted,
        llm_calls_started=provider.started_requests,
        llm_calls_completed=provider.completed_requests,
        llm_calls_cancelled=provider.cancelled_requests,
        preemptions=preemptions,
        coalesced_requests=coalesced,
        shed_requests=shed,
        l2_interrupts=l2_stats.interrupt_count if l2_stats is not None else 0,
        l2_deferred=l2_stats.defer_digest_count if l2_stats is not None else 0,
        l2_silent=l2_stats.silent_log_count if l2_stats is not None else 0,
        cooldown_suppressed=l2_stats.cooldown_suppressed_count if l2_stats is not None else 0,
        deferred_flushed=l2_stats.deferred_flushed_count if l2_stats is not None else 0,
        total_prompt_tokens=total_prompt,
        total_completion_tokens=total_completion,
        total_tokens=total_prompt + total_completion,
        wasted_tokens_from_cancelled=provider.wasted_tokens_from_cancelled,
        compression_ratio=round(len(events) / max(1, provider.started_requests), 2),
        max_observed_concurrency=max(
            provider.max_observed_concurrency,
            pool.max_observed_active_slots,
            int(pool_stats.get("max_observed_active_slots", 0)),
        ),
        p0_total=len(p0_ids),
        p0_served=len(p0_vals),
        p0_p50_ms=_percentile(p0_vals, 50),
        p0_p95_ms=_percentile(p0_vals, 95),
        p0_max_ms=round(max(p0_vals), 2) if p0_vals else 0.0,
        gt_urgent_total=len(gt_urgent_ids),
        gt_urgent_served=len(gt_vals),
        gt_urgent_missed=len(gt_urgent_ids) - len(gt_vals),
        gt_urgent_p50_ms=_percentile(gt_vals, 50),
        gt_urgent_p95_ms=_percentile(gt_vals, 95),
        gt_urgent_max_ms=round(max(gt_vals), 2) if gt_vals else 0.0,
        p1_lane_count=len(p1_lane_latencies),
        p1_lane_p95_ms=_percentile(p1_lane_latencies, 95),
        avg_queue_wait_ms=round(sum(queue_waits) / len(queue_waits), 2) if queue_waits else 0.0,
        all_p95_ms=_percentile(all_latencies, 95),
        simulated_duration_ms=clock.now_ms() - start_ms,
        final_focus_state=current_focus,
    )


__all__ = [
    "CoolBreezeRuntime",
    "DEFAULT_SYSTEM_PROMPT",
    "FOREGROUND_SYSTEM_PROMPT",
    "ReminderAction",
    "ReplayConfig",
    "ReplayMode",
    "ReplaySummary",
    "RuntimeLifecycleState",
    "build_llm_request_for_episode",
    "load_jsonl_events",
    "load_replay_config",
    "run_replay_benchmark",
]
