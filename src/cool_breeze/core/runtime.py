"""Core runtime orchestration and deterministic replay benchmark runner for Cool Breeze v0.1."""

from __future__ import annotations

import asyncio
import contextlib
import math
from collections.abc import Awaitable, Callable
from enum import StrEnum
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

from cool_breeze.core.bus import EventBus
from cool_breeze.core.clock import Clock, ManualClock
from cool_breeze.core.schemas import (
    EventEpisode,
    EventSource,
    FocusState,
    LLMRequest,
    LLMResult,
    Priority,
    RawEvent,
    SlotEvent,
    SlotEventKind,
)
from cool_breeze.funnel.l0_coalescer import L0Coalescer, L0Config
from cool_breeze.llm.base import LLMProvider
from cool_breeze.llm.sim_provider import ThrottledSimProvider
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

ReplayMode = Literal["naive", "no_preemption", "cool_breeze"]


class RuntimeLifecycleState(StrEnum):
    """Explicit lifecycle states for `CoolBreezeRuntime`."""

    IDLE = "idle"
    RUNNING = "running"
    DRAINING = "draining"
    STOPPED = "stopped"


class ReplayConfig(BaseModel):
    """Configuration for deterministic replay evaluation."""

    l0: L0Config = Field(default_factory=L0Config)
    scheduler: SchedulerConfig = Field(default_factory=SchedulerConfig)
    provider_name: str = "sim-arc130t-qwen3-4b"
    ttft_ms: float = Field(default=280.0, ge=0.0)
    prefill_tokens_per_sec: float = Field(default=350.0, gt=0.0)
    decode_tokens_per_sec: float = Field(default=26.0, gt=0.0)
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
    episodes_submitted: int
    llm_calls_started: int
    llm_calls_completed: int
    llm_calls_cancelled: int
    preemptions: int
    coalesced_requests: int
    shed_requests: int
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
    # Explicit L0 fast-tracked P1 lane cohort (distinct from matched ground-truth cohort)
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
    sched_raw = raw.get("scheduler") or {}
    prov_raw = raw.get("provider") or {}
    replay_raw = raw.get("replay") or {}

    replay_cfg = ReplayConfig(
        l0=L0Config.model_validate(l0_raw),
        scheduler=SchedulerConfig.model_validate(sched_raw),
        provider_name=str(prov_raw.get("name", "sim-arc130t-qwen3-4b")),
        ttft_ms=float(prov_raw.get("ttft_ms", 280.0)),
        prefill_tokens_per_sec=float(prov_raw.get("prefill_tokens_per_sec", 350.0)),
        decode_tokens_per_sec=float(prov_raw.get("decode_tokens_per_sec", 26.0)),
        bg_output_tokens=int(prov_raw.get("bg_output_tokens", 64)),
        fg_output_tokens=int(prov_raw.get("fg_output_tokens", 48)),
    )

    dataset_rel = replay_raw.get("dataset")
    dataset_path: Path | None = None
    if isinstance(dataset_rel, str) and dataset_rel.strip():
        candidate = Path(dataset_rel)
        if not candidate.is_absolute():
            # Resolve relative to repo root (parent of configs/) if present, else CWD.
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
    """Assign lane priority: fast-tracked P0/P1 stay high, noisy ambient streams default to P3."""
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
        },
    )


class CoolBreezeRuntime:
    """End-to-end async runtime wiring EventBus -> L0Coalescer -> PreemptivePool -> LLMProvider."""

    def __init__(
        self,
        provider: LLMProvider,
        clock: Clock,
        *,
        l0_config: L0Config | None = None,
        scheduler_config: SchedulerConfig | None = None,
        bus_maxsize: int = 1024,
        on_result: Callable[[EventEpisode, LLMResult], Awaitable[None] | None] | None = None,
        on_slot_event: Callable[[SlotEvent], None] | None = None,
    ) -> None:
        self.clock = clock
        self.provider = provider
        self.bus = EventBus(default_maxsize=bus_maxsize)
        self.focus_state: FocusState = FocusState.IDLE
        self.coalescer = L0Coalescer(
            clock=clock,
            config=l0_config,
            on_focus_change=self._handle_focus_change,
        )
        self.pool = PreemptivePool(
            provider=provider,
            clock=clock,
            config=scheduler_config,
            on_slot_event=on_slot_event,
        )
        self._on_result = on_result
        self._lifecycle_lock = asyncio.Lock()
        self._state = RuntimeLifecycleState.IDLE
        self._funnel_task: asyncio.Task[None] | None = None
        self._inflight: set[asyncio.Task[object]] = set()
        self.results: list[tuple[EventEpisode, LLMResult]] = []
        self.errors: list[BaseException] = []

    @property
    def state(self) -> RuntimeLifecycleState:
        return self._state

    def _handle_focus_change(self, state: FocusState, _event: RawEvent) -> None:
        self.focus_state = state

    async def start(self) -> None:
        """Idempotently start the pool and L0 event runner."""
        async with self._lifecycle_lock:
            if self._state == RuntimeLifecycleState.RUNNING:
                return
            if self._state != RuntimeLifecycleState.IDLE:
                raise RuntimeError(f"Cannot start runtime from state {self._state.value}")

            await self.pool.start()
            ready = asyncio.Event()
            # Use blocking backpressure for essential runtime subscriber so bursts never drop events.
            self._funnel_task = asyncio.create_task(
                self.coalescer.run(
                    self.bus,
                    self._dispatch_episode,
                    ready_event=ready,
                    backpressure="block",
                ),
                name="cool-breeze-l0-runner",
            )
            await ready.wait()
            self._state = RuntimeLifecycleState.RUNNING

    async def publish(self, event: RawEvent) -> None:
        if self._state != RuntimeLifecycleState.RUNNING:
            raise RuntimeError(f"Runtime is not accepting events (state={self._state.value})")
        await self.bus.publish(event)

    async def submit_foreground(self, content: str, request_id: str | None = None) -> LLMResult:
        """Submit a P0 interactive foreground query tracked under runtime lifecycle."""
        if self._state != RuntimeLifecycleState.RUNNING:
            raise RuntimeError(
                f"Runtime is not accepting foreground queries (state={self._state.value})"
            )
        now_ms = self.clock.now_ms()
        req = LLMRequest(
            request_id=request_id or f"fg-{now_ms}",
            priority=Priority.P0_FOREGROUND,
            system_prompt=FOREGROUND_SYSTEM_PROMPT,
            user_prompt=_format_foreground_prompt(content),
            max_tokens=192,
            source=EventSource.FOREGROUND_CHAT,
            channel_id="foreground",
            metadata={"semantic_mode": "foreground", "sim_output_tokens": 48},
        )
        task: asyncio.Task[LLMResult] = asyncio.create_task(
            self.pool.submit(req),
            name=f"cb-fg-{req.request_id}",
        )
        self._inflight.add(task)
        task.add_done_callback(self._inflight.discard)
        return await task

    async def _dispatch_episode(self, episode: EventEpisode) -> None:
        req = build_llm_request_for_episode(episode, focus_state=self.focus_state)

        async def _run_one() -> None:
            result = await self.pool.submit(req)
            self.results.append((episode, result))
            if self._on_result is not None:
                maybe = self._on_result(episode, result)
                if asyncio.iscoroutine(maybe):
                    await maybe

        task: asyncio.Task[None] = asyncio.create_task(_run_one(), name=f"cb-ep-{episode.episode_id}")
        self._inflight.add(task)

        def _on_done(done_task: asyncio.Task[object]) -> None:
            self._inflight.discard(done_task)
            if not done_task.cancelled():
                exc = done_task.exception()
                if exc is not None:
                    self.errors.append(exc)

        task.add_done_callback(_on_done)

    async def drain_and_stop(self) -> None:
        """Close EventBus, wait for L0 flush and all in-flight jobs, and always stop the pool."""
        async with self._lifecycle_lock:
            if self._state in (RuntimeLifecycleState.IDLE, RuntimeLifecycleState.STOPPED):
                return
            self._state = RuntimeLifecycleState.DRAINING

        funnel_task = self._funnel_task
        self._funnel_task = None
        try:
            self.bus.close()
            if funnel_task is not None:
                await funnel_task
            while self._inflight:
                batch = list(self._inflight)
                await asyncio.gather(*batch, return_exceptions=True)
        except asyncio.CancelledError:
            if funnel_task is not None and not funnel_task.done():
                funnel_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await funnel_task
            for task in list(self._inflight):
                if not task.done():
                    task.cancel()
            if self._inflight:
                await asyncio.gather(*list(self._inflight), return_exceptions=True)
            raise
        finally:
            # Always stop pool cleanly even if drain_and_stop() was cancelled.
            stop_task = asyncio.create_task(self.pool.stop())
            pending_cancel: asyncio.CancelledError | None = None
            while not stop_task.done():
                try:
                    await asyncio.shield(stop_task)
                except asyncio.CancelledError as exc:
                    pending_cancel = exc
            self._state = RuntimeLifecycleState.STOPPED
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

    # Establish immutable raw-event evaluation cohorts BEFORE running any mode.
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
        mode_name = "B2 Cool Breeze v0.1 (L0 + Priority, No Preempt)"
    else:
        sched_cfg = cfg.scheduler.model_copy(deep=True)
        sched_cfg.enable_preemption = True
        mode_name = "B3-v0.1 Cool Breeze (L0 + Priority + Preempt)"

    current_focus = FocusState.IDLE

    def _on_focus(state: FocusState, _event: RawEvent) -> None:
        nonlocal current_focus
        current_focus = state

    coalescer = L0Coalescer(clock=clock, config=cfg.l0, on_focus_change=_on_focus)
    pool = PreemptivePool(provider=provider, clock=clock, config=sched_cfg)
    await pool.start()

    pending_tasks: list[asyncio.Task[None]] = []
    # Track exact raw-event completion latencies (origin raw timestamp -> completion timestamp).
    p0_latencies: dict[str, float] = {}
    gt_urgent_latencies: dict[str, float] = {}
    p1_lane_latencies: list[float] = []
    all_latencies: list[float] = []
    queue_waits: list[float] = []
    episodes_submitted = 0
    naive_focus_updates = 0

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
            completed_ms = clock.now_ms()
            queue_waits.append(result.queue_wait_ms)
            ep_latency = float(max(0, completed_ms - origin_ms))
            all_latencies.append(ep_latency)
            if lane_priority == Priority.P1_URGENT and mode != "naive":
                p1_lane_latencies.append(ep_latency)
            if not result.degraded:
                for eid in member_event_ids:
                    raw_ev = raw_by_id[eid]
                    raw_latency = float(max(0, completed_ms - raw_ev.timestamp_ms))
                    if eid in p0_ids and eid not in p0_latencies:
                        p0_latencies[eid] = raw_latency
                    if eid in gt_urgent_ids and eid not in gt_urgent_latencies:
                        gt_urgent_latencies[eid] = raw_latency

        pending_tasks.append(asyncio.create_task(_exec(), name=f"replay-{req.request_id}"))

    def _submit_episodes(episodes: list[EventEpisode]) -> None:
        for ep in episodes:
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
        """Yield enough event-loop turns for cancel -> requeue -> dispatch -> clock.sleep."""
        for _ in range(turns):
            await asyncio.sleep(0)

    use_l0 = mode != "naive"

    async def _advance_until(target_ms: int) -> None:
        """Advance ManualClock to target_ms while flushing L0 windows at exact due deadlines."""
        await _settle()
        while True:
            due_l0 = coalescer.next_flush_deadline_ms() if use_l0 else None
            due_clk = clock.next_waiter_ms()
            candidates = [ts for ts in (due_l0, due_clk) if ts is not None and ts <= target_ms]
            if not candidates:
                break
            next_ts = min(candidates)
            await clock.advance_to(next_ts)
            await _settle()
            if use_l0 and due_l0 is not None and clock.now_ms() >= due_l0:
                flushed = coalescer.flush_due(clock.now_ms())
                if flushed:
                    _submit_episodes(flushed)
                    await _settle()
        await clock.advance_to(target_ms)
        await _settle()
        if use_l0:
            flushed = coalescer.flush_due(clock.now_ms())
            if flushed:
                _submit_episodes(flushed)
                await _settle()

    try:
        # Batch equal-timestamp arrivals before settling so ordering is arrival-order invariant.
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
                    # Preserve semantic foreground format & reply parity while scheduling FIFO (P2).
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
                        max_tokens=max(64, cfg.fg_output_tokens) if is_fg else max(128, cfg.bg_output_tokens),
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

        # Drain all remaining simulated LLM sleeps deterministically.
        safety_steps = 0
        while any(not t.done() for t in pending_tasks):
            safety_steps += 1
            if safety_steps > 500_000:
                raise RuntimeError("Replay simulation exceeded maximum safety steps")
            stepped = await clock.step_next()
            await _settle()
            if stepped is None and clock.next_waiter_ms() is None and any(not t.done() for t in pending_tasks):
                raise RuntimeError("Replay deadlocked with pending tasks and no waiters")

        await asyncio.gather(*pending_tasks)
    finally:
        await pool.stop()

    pool_stats = pool.stats()
    telemetry = pool.telemetry
    preemptions = sum(1 for ev in telemetry if ev.kind == SlotEventKind.PREEMPTED)
    coalesced = sum(1 for ev in telemetry if ev.kind == SlotEventKind.COALESCED)
    shed = sum(1 for ev in telemetry if ev.kind == SlotEventKind.SHED)

    l0_stats = coalescer.stats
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
        episodes_submitted=episodes_submitted,
        llm_calls_started=provider.started_requests,
        llm_calls_completed=provider.completed_requests,
        llm_calls_cancelled=provider.cancelled_requests,
        preemptions=preemptions,
        coalesced_requests=coalesced,
        shed_requests=shed,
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
