"""End-to-end Sprint 1 (Cool Breeze v0.2) integration tests: L0 -> L1 -> L2 + SQLite Memory."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from cool_breeze.core import (
    CoolBreezeRuntime,
    DeferredAlert,
    EventSource,
    FocusState,
    LLMChunk,
    LLMRequest,
    RawEvent,
    ReminderAction,
    ReplayConfig,
    ScaledClock,
    UserFeedback,
    load_jsonl_events,
    load_replay_config,
    run_replay_benchmark,
)
from cool_breeze.funnel import L0Config, L1Config, L2Config, L2Outcome
from cool_breeze.llm import ThrottledSimProvider
from cool_breeze.memory import MemoryStore, PreferenceConfig, WorkingMemoryConfig
from cool_breeze.scheduler import SchedulerConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
REPLAY_CFG_PATH = REPO_ROOT / "configs" / "replay_sim.yaml"


@pytest.mark.asyncio
async def test_sprint1_full_cascade_beats_v01_on_tokens_and_subtle_urgent_latency() -> None:
    """Verify B3-v0.2 (L0+L1+L2+Memory) slashes tokens further and catches all 6/6 GT urgents."""
    cfg, dataset_path = load_replay_config(REPLAY_CFG_PATH)
    assert dataset_path is not None and dataset_path.exists()
    events = load_jsonl_events(dataset_path)

    naive = await run_replay_benchmark(events, mode="naive", config=cfg)
    v01 = await run_replay_benchmark(events, mode="cool_breeze", config=cfg)
    v02 = await run_replay_benchmark(events, mode="full_cascade", config=cfg)

    assert v02.max_observed_concurrency == 1
    assert v02.p0_served == v02.p0_total == 8
    assert v02.gt_urgent_served == v02.gt_urgent_total == 6
    assert v02.gt_urgent_missed == 0

    # L1 drops significant noisy episodes on top of L0 -> huge additional token reduction.
    assert v02.l1_dropped > 20
    assert v02.total_tokens < v01.total_tokens
    assert v02.total_tokens < naive.total_tokens * 0.25

    # L1 promotes the subtle urgent alerts -> matched GT Urgent P95 improves dramatically vs v01!
    assert v02.l1_promoted >= 2
    assert v02.gt_urgent_p95_ms < v01.gt_urgent_p95_ms * 0.70

    # Foreground P0 remains sub-3s on calibrated Intel Arc 130T throughput.
    assert v02.p0_p95_ms < 3_000.0


@pytest.mark.asyncio
async def test_sprint1_runtime_closed_loop_focus_deferral_and_feedback_suppression(
    tmp_path: Path,
) -> None:
    """Verify full live runtime closed loop: DeepWork defer -> Idle flush + 2x suppress -> L1 drop."""
    db_path = tmp_path / "breeze_test.db"
    clock = ScaledClock(start_ms=0, speedup=80.0)
    provider = ThrottledSimProvider(
        clock=clock,
        ttft_ms=100.0,
        decode_tokens_per_sec=40.0,
        default_output_tokens=32,
    )
    decision_ready = asyncio.Event()
    flush_ready = asyncio.Event()

    def _on_dec(_outcome: object) -> None:
        decision_ready.set()

    def _on_flush(_alerts: object) -> None:
        flush_ready.set()

    runtime = CoolBreezeRuntime(
        provider=provider,
        clock=clock,
        enable_sprint1=True,
        memory_db_path=db_path,
        l0_config=L0Config(window_idle_ms=80, window_max_ms=160, window_max_events=1),
        l1_config=L1Config(enabled=True, drop_threshold=0.20),
        l2_config=L2Config(bg_sim_output_tokens=16),
        scheduler_config=SchedulerConfig(max_concurrency=1, enable_preemption=True),
        working_memory_config=WorkingMemoryConfig(alert_cooldown_ms=1_200_000),
        preference_config=PreferenceConfig(suppress_threshold_count=2),
        on_decision=_on_dec,
        on_deferred_flush=_on_flush,
    )

    await runtime.start()
    try:
        # 1. Enter DEEP_WORK focus mode.
        await runtime.publish(
            RawEvent(
                event_id="f-deep",
                timestamp_ms=clock.now_ms(),
                source=EventSource.FOCUS_STATE,
                channel_id="desktop",
                sender="win_focus",
                content="deep_work",
                metadata={"focus_state": "deep_work"},
            )
        )
        await asyncio.sleep(0.02)

        # 2. Send a follow-up meeting/demo email (urgency=3) during DEEP_WORK -> should DEFER_DIGEST!
        await runtime.publish(
            RawEvent(
                event_id="em-1",
                timestamp_ms=clock.now_ms(),
                source=EventSource.EMAIL,
                channel_id="work-inbox",
                sender="pm@company.local",
                content="周报汇报与客户演示日程确认，请明天前回复确认时间。",
            )
        )
        await asyncio.wait_for(decision_ready.wait(), timeout=5.0)
        assert len(runtime.decisions) == 1
        first_decision = runtime.decisions[0]
        assert first_decision.decision.action == ReminderAction.DEFER_DIGEST
        assert first_decision.deferred is not None

        # 3. Transition back to IDLE -> deferred alert automatically flushes!
        await runtime.publish(
            RawEvent(
                event_id="f-idle",
                timestamp_ms=clock.now_ms(),
                source=EventSource.FOCUS_STATE,
                channel_id="desktop",
                sender="win_focus",
                content="idle",
                metadata={"focus_state": "idle"},
            )
        )
        await asyncio.wait_for(flush_ready.wait(), timeout=5.0)
        assert len(runtime.flushed_digests) == 1
        assert runtime.flushed_digests[0].episode_id == first_decision.episode.episode_id

        # 4. Apply 2 consecutive "suppress" feedbacks on this topic -> auto_suppressed=True!
        topic_fp = first_decision.topic_fingerprint
        for n in range(2):
            sig = runtime.apply_feedback(
                UserFeedback(
                    feedback_id=f"fb-{n}",
                    episode_id=first_decision.episode.episode_id,
                    timestamp_ms=clock.now_ms(),
                    kind="suppress",
                ),
                source=EventSource.EMAIL,
                channel_id="work-inbox",
                topic_key=topic_fp,
            )
        assert sig.auto_suppressed is True

        # 5. A subsequent non-fast-tracked email on the same topic is dropped at L1 (0 new LLM calls!).
        calls_before = provider.started_requests
        await runtime.publish(
            RawEvent(
                event_id="em-2",
                timestamp_ms=clock.now_ms() + 120_000,
                source=EventSource.EMAIL,
                channel_id="work-inbox",
                sender="pm2@company.local",
                content="继续跟进周报汇报与客户演示日程确认，补充一下会议室信息。",
            )
        )
        await runtime.drain_and_stop()
        assert provider.started_requests == calls_before
        assert runtime.l1_scorer is not None
        assert runtime.l1_scorer.stats.dropped_suppressed >= 1
        assert runtime.focus_state == FocusState.IDLE
    finally:
        if runtime.pool.active_slots > 0:
            await runtime.pool.stop()

    assert db_path.exists()
    assert not runtime.errors
    assert provider.active_streams == 0


@pytest.mark.asyncio
async def test_sprint1_runtime_focus_change_mid_inference_reroutes_live() -> None:
    """Regression test for P1-9: runtime L2Decider re-reads live focus_state after inference."""

    class GatedDecisionProvider:
        def __init__(self, clock: ScaledClock) -> None:
            self._clock = clock
            self.name = "gated-focus-provider"
            self.started = asyncio.Event()
            self.release = asyncio.Event()

        async def stream_generate(self, request: LLMRequest) -> AsyncIterator[LLMChunk]:
            self.started.set()
            await self.release.wait()
            payload = json.dumps(
                {
                    "action": "interrupt",
                    "urgency": 3,
                    "title": "Follow-up Review",
                    "summary": "Review deployment checklist before release",
                    "reasoning": "Urgency 3 routing depends on live focus state",
                }
            )
            yield LLMChunk(
                request_id=request.request_id,
                delta=payload,
                token_index=0,
                timestamp_ms=self._clock.now_ms(),
                is_final=True,
                prompt_tokens=16,
                completion_tokens=20,
            )

    # Case 1: DEEP_WORK -> IDLE while L2 is in-flight -> routes directly to INTERRUPT (not stranded)
    clock1 = ScaledClock(start_ms=0, speedup=50.0)
    prov1 = GatedDecisionProvider(clock1)
    rt1 = CoolBreezeRuntime(
        provider=prov1,
        clock=clock1,
        enable_sprint1=True,
        l0_config=L0Config(window_idle_ms=40, window_max_ms=80, window_max_events=1),
        l1_config=L1Config(enabled=True, drop_threshold=0.10),
        scheduler_config=SchedulerConfig(max_concurrency=1),
    )
    idle_applied = asyncio.Event()
    orig_focus_1 = rt1.coalescer._on_focus_change

    def _watch_idle(state: FocusState, ev: RawEvent) -> None:
        assert orig_focus_1 is not None
        orig_focus_1(state, ev)
        if state == FocusState.IDLE:
            idle_applied.set()

    rt1.coalescer._on_focus_change = _watch_idle
    await rt1.start()
    try:
        await rt1.publish(
            RawEvent(
                event_id="f-deep-1",
                timestamp_ms=clock1.now_ms(),
                source=EventSource.FOCUS_STATE,
                channel_id="desktop",
                sender="win_focus",
                content="deep_work",
                metadata={"focus_state": "deep_work"},
            )
        )
        await rt1.publish(
            RawEvent(
                event_id="em-mid-1",
                timestamp_ms=clock1.now_ms(),
                source=EventSource.EMAIL,
                channel_id="work-inbox",
                sender="pm@company.local",
                content="周报汇报与客户演示日程确认，请明天前回复。",
            )
        )
        await asyncio.wait_for(prov1.started.wait(), timeout=3.0)
        # User returns to IDLE while LLM is still generating
        await rt1.publish(
            RawEvent(
                event_id="f-idle-1",
                timestamp_ms=clock1.now_ms(),
                source=EventSource.FOCUS_STATE,
                channel_id="desktop",
                sender="win_focus",
                content="idle",
                metadata={"focus_state": "idle"},
            )
        )
        await asyncio.wait_for(idle_applied.wait(), timeout=3.0)
        prov1.release.set()
        await rt1.drain_and_stop()
    finally:
        if rt1.pool.active_slots > 0:
            await rt1.pool.stop()

    assert len(rt1.decisions) == 1
    assert rt1.decisions[0].decision.action == ReminderAction.INTERRUPT
    assert rt1.decisions[0].deferred is None
    assert not rt1.errors

    # Case 2: IDLE -> IN_MEETING while L2 is in-flight -> routes to DEFER_DIGEST cleanly
    clock2 = ScaledClock(start_ms=0, speedup=50.0)
    prov2 = GatedDecisionProvider(clock2)
    rt2 = CoolBreezeRuntime(
        provider=prov2,
        clock=clock2,
        enable_sprint1=True,
        l0_config=L0Config(window_idle_ms=40, window_max_ms=80, window_max_events=1),
        l1_config=L1Config(enabled=True, drop_threshold=0.10),
        scheduler_config=SchedulerConfig(max_concurrency=1),
    )
    meeting_applied = asyncio.Event()
    orig_focus_2 = rt2.coalescer._on_focus_change

    def _watch_meeting(state: FocusState, ev: RawEvent) -> None:
        assert orig_focus_2 is not None
        orig_focus_2(state, ev)
        if state == FocusState.IN_MEETING:
            meeting_applied.set()

    rt2.coalescer._on_focus_change = _watch_meeting
    await rt2.start()
    try:
        await rt2.publish(
            RawEvent(
                event_id="em-mid-2",
                timestamp_ms=clock2.now_ms(),
                source=EventSource.EMAIL,
                channel_id="work-inbox",
                sender="pm@company.local",
                content="周报汇报与客户演示日程确认，请明天前回复。",
            )
        )
        await asyncio.wait_for(prov2.started.wait(), timeout=3.0)
        await rt2.publish(
            RawEvent(
                event_id="f-meet-2",
                timestamp_ms=clock2.now_ms(),
                source=EventSource.FOCUS_STATE,
                channel_id="desktop",
                sender="win_focus",
                content="in_meeting",
                metadata={"focus_state": "in_meeting"},
            )
        )
        await asyncio.wait_for(meeting_applied.wait(), timeout=3.0)
        prov2.release.set()
        await rt2.drain_and_stop()
    finally:
        if rt2.pool.active_slots > 0:
            await rt2.pool.stop()

    assert len(rt2.decisions) == 1
    assert rt2.decisions[0].decision.action == ReminderAction.DEFER_DIGEST
    assert rt2.decisions[0].deferred is not None
    assert not rt2.errors


@pytest.mark.asyncio
async def test_sprint1_persistent_db_restart_isolates_episode_ids_and_preserves_memory(
    tmp_path: Path,
) -> None:
    """Restarting CoolBreezeRuntime on the same SQLite DB avoids episode_id collision and recalls prior memory."""
    db_path = tmp_path / "nested" / "breeze_persistent.db"

    # Session 1: record an email incident on payment-gateway
    clock1 = ScaledClock(start_ms=10_000, speedup=80.0)
    prov1 = ThrottledSimProvider(clock=clock1, ttft_ms=40.0, decode_tokens_per_sec=100.0)
    rt1 = CoolBreezeRuntime(
        provider=prov1,
        clock=clock1,
        enable_sprint1=True,
        memory_db_path=db_path,
        l0_config=L0Config(window_idle_ms=60, window_max_ms=120, window_max_events=1),
        l1_config=L1Config(enabled=True, drop_threshold=0.15),
        l2_config=L2Config(bg_sim_output_tokens=16),
    )
    await rt1.start()
    await rt1.publish(
        RawEvent(
            event_id="sess1-em",
            timestamp_ms=clock1.now_ms(),
            source=EventSource.EMAIL,
            channel_id="ci-alerts",
            sender="ci@company.local",
            content="payment-gateway staging build failed with 503 timeout",
        )
    )
    await rt1.drain_and_stop()

    assert db_path.exists()
    assert len(rt1.decisions) == 1
    ep1_id = rt1.decisions[0].episode.episode_id
    assert ep1_id.endswith("-000001")
    assert ep1_id != "ep-000001"

    # Session 2: restart against the same persistent DB; cross-source IM event recalls Session 1!
    clock2 = ScaledClock(start_ms=clock1.now_ms() + 1_000, speedup=80.0)
    prov2 = ThrottledSimProvider(clock=clock2, ttft_ms=40.0, decode_tokens_per_sec=100.0)
    rt2 = CoolBreezeRuntime(
        provider=prov2,
        clock=clock2,
        enable_sprint1=True,
        memory_db_path=db_path,
        l0_config=L0Config(window_idle_ms=60, window_max_ms=120, window_max_events=1),
        l1_config=L1Config(enabled=True, drop_threshold=0.15),
        l2_config=L2Config(bg_sim_output_tokens=16),
    )
    await rt2.start()
    await rt2.publish(
        RawEvent(
            event_id="sess2-im",
            timestamp_ms=clock2.now_ms(),
            source=EventSource.IM_GROUP,
            channel_id="#ops-alerts",
            sender="sre-alice",
            content="payment-gateway latency spike reported by customer",
        )
    )
    await rt2.drain_and_stop()

    assert len(rt2.decisions) == 1
    ep2_id = rt2.decisions[0].episode.episode_id
    assert ep2_id.endswith("-000001")
    assert ep2_id != ep1_id
    assert ep1_id in rt2.decisions[0].decision.related_memory_ids

    with MemoryStore(db_path) as verify_store:
        rows = verify_store.connection.execute(
            "SELECT episode_id FROM working_episodes ORDER BY episode_id"
        ).fetchall()
        stored_ids = {row["episode_id"] for row in rows}
    assert {ep1_id, ep2_id}.issubset(stored_ids)


@pytest.mark.asyncio
@pytest.mark.parametrize("callback_mode", ["sync", "async"])
async def test_sprint1_deferred_flush_failure_rolls_back_and_retries(
    tmp_path: Path,
    callback_mode: str,
) -> None:
    """Failed on_deferred_flush callbacks (sync or async) unflush claims so next IDLE retries cleanly."""
    db_path = tmp_path / f"rollback_{callback_mode}.db"
    clock = ScaledClock(start_ms=0, speedup=80.0)
    provider = ThrottledSimProvider(clock=clock, ttft_ms=40.0, decode_tokens_per_sec=100.0)

    decision_ready = asyncio.Event()
    first_failed = asyncio.Event()
    retry_succeeded = asyncio.Event()
    attempts = 0

    def _sync_cb(alerts: list[object]) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            first_failed.set()
            raise RuntimeError("transient toast delivery failure")
        assert len(alerts) == 1
        retry_succeeded.set()

    async def _async_cb(alerts: list[object]) -> None:
        nonlocal attempts
        await asyncio.sleep(0)
        attempts += 1
        if attempts == 1:
            first_failed.set()
            raise RuntimeError("transient async webhook failure")
        assert len(alerts) == 1
        retry_succeeded.set()

    runtime = CoolBreezeRuntime(
        provider=provider,
        clock=clock,
        enable_sprint1=True,
        memory_db_path=db_path,
        l0_config=L0Config(window_idle_ms=60, window_max_ms=120, window_max_events=1),
        l1_config=L1Config(enabled=True, drop_threshold=0.15),
        l2_config=L2Config(bg_sim_output_tokens=16),
        preference_config=PreferenceConfig(default_max_defer_ms=600_000),
        on_decision=lambda _o: decision_ready.set(),
        on_deferred_flush=_sync_cb if callback_mode == "sync" else _async_cb,
    )

    await runtime.start()
    try:
        await runtime.publish(
            RawEvent(
                event_id="rb-deep-1",
                timestamp_ms=clock.now_ms(),
                source=EventSource.FOCUS_STATE,
                channel_id="desktop",
                sender="win",
                content="deep_work",
                metadata={"focus_state": "deep_work"},
            )
        )
        await runtime.publish(
            RawEvent(
                event_id="rb-em-1",
                timestamp_ms=clock.now_ms(),
                source=EventSource.EMAIL,
                channel_id="work-inbox",
                sender="pm@company.local",
                content="周报汇报与客户演示日程确认，请明天前回复。",
            )
        )
        await asyncio.wait_for(decision_ready.wait(), timeout=5.0)
        assert runtime.decisions[0].deferred is not None

        # First IDLE attempt fails -> rolled back to flushed=0 in SQLite!
        await runtime.publish(
            RawEvent(
                event_id="rb-idle-1",
                timestamp_ms=clock.now_ms(),
                source=EventSource.FOCUS_STATE,
                channel_id="desktop",
                sender="win",
                content="idle",
                metadata={"focus_state": "idle"},
            )
        )
        await asyncio.wait_for(first_failed.wait(), timeout=3.0)
        for _ in range(4):
            await asyncio.sleep(0)

        assert len(runtime.errors) == 1
        assert runtime.flushed_digests == []
        assert runtime.l2_decider is not None
        assert runtime.l2_decider.stats.deferred_flushed_count == 0
        assert runtime.preference_engine is not None
        assert runtime.preference_engine.next_deferred_deadline_ms() is not None

        # Second IDLE attempt retries the restored alert and succeeds!
        await runtime.publish(
            RawEvent(
                event_id="rb-deep-2",
                timestamp_ms=clock.now_ms(),
                source=EventSource.FOCUS_STATE,
                channel_id="desktop",
                sender="win",
                content="deep_work",
                metadata={"focus_state": "deep_work"},
            )
        )
        await runtime.publish(
            RawEvent(
                event_id="rb-idle-2",
                timestamp_ms=clock.now_ms(),
                source=EventSource.FOCUS_STATE,
                channel_id="desktop",
                sender="win",
                content="idle",
                metadata={"focus_state": "idle"},
            )
        )
        await asyncio.wait_for(retry_succeeded.wait(), timeout=5.0)
        await runtime.drain_and_stop()
    finally:
        if runtime.pool.active_slots > 0:
            await runtime.pool.stop()

    assert attempts == 2
    assert len(runtime.flushed_digests) == 1
    assert runtime.l2_decider is not None
    assert runtime.l2_decider.stats.deferred_flushed_count == 1


@pytest.mark.asyncio
async def test_sprint1_runtime_aged_deferred_flush_without_returning_to_idle(
    tmp_path: Path,
) -> None:
    """Aged deferred alerts auto-flush via next_deferred_deadline_ms even if focus never returns to IDLE."""
    db_path = tmp_path / "aged_live.db"
    clock = ScaledClock(start_ms=0, speedup=100.0)
    provider = ThrottledSimProvider(clock=clock, ttft_ms=30.0, decode_tokens_per_sec=120.0)
    flush_ready = asyncio.Event()

    runtime = CoolBreezeRuntime(
        provider=provider,
        clock=clock,
        enable_sprint1=True,
        memory_db_path=db_path,
        l0_config=L0Config(window_idle_ms=40, window_max_ms=80, window_max_events=1),
        l1_config=L1Config(enabled=True, drop_threshold=0.15),
        l2_config=L2Config(bg_sim_output_tokens=16),
        preference_config=PreferenceConfig(default_max_defer_ms=400),
        on_deferred_flush=lambda _alerts: flush_ready.set(),
    )

    await runtime.start()
    try:
        await runtime.publish(
            RawEvent(
                event_id="age-deep",
                timestamp_ms=clock.now_ms(),
                source=EventSource.FOCUS_STATE,
                channel_id="desktop",
                sender="win",
                content="deep_work",
                metadata={"focus_state": "deep_work"},
            )
        )
        await runtime.publish(
            RawEvent(
                event_id="age-em",
                timestamp_ms=clock.now_ms(),
                source=EventSource.EMAIL,
                channel_id="work-inbox",
                sender="pm@company.local",
                content="周报汇报与客户演示日程确认，请明天前回复。",
            )
        )
        # Never send IDLE — aged timer must wake and flush automatically!
        await asyncio.wait_for(flush_ready.wait(), timeout=5.0)
        await runtime.drain_and_stop()
    finally:
        if runtime.pool.active_slots > 0:
            await runtime.pool.stop()

    assert runtime.focus_state == FocusState.DEEP_WORK
    assert len(runtime.flushed_digests) == 1
    assert not runtime.errors
    leaked = [
        t
        for t in asyncio.all_tasks()
        if t is not asyncio.current_task()
        and t.get_name().startswith(("cool-breeze-", "cb-defer", "cb-l2-", "cb-ep-", "cb-fg-"))
    ]
    assert not leaked


@pytest.mark.asyncio
async def test_sprint1_replay_flushes_aged_deferred_alerts_during_extended_focus() -> None:
    """Replay runner wakes at next_deferred_deadline_ms() to flush aged deferred alerts."""
    events = [
        RawEvent(
            event_id="rep-f1",
            timestamp_ms=0,
            source=EventSource.FOCUS_STATE,
            channel_id="desktop",
            sender="win",
            content="deep_work",
            metadata={"focus_state": "deep_work"},
        ),
        RawEvent(
            event_id="rep-em1",
            timestamp_ms=1_000,
            source=EventSource.EMAIL,
            channel_id="work-inbox",
            sender="pm@company.local",
            content="周报汇报与客户演示日程确认，请明天前回复。",
        ),
        # Later ambient event keeps focus in DEEP_WORK past default_max_defer_ms=15_000
        RawEvent(
            event_id="rep-noise",
            timestamp_ms=45_000,
            source=EventSource.IM_GROUP,
            channel_id="#watercooler",
            sender="bob",
            content="收到",
        ),
    ]
    cfg = ReplayConfig(
        l0=L0Config(window_idle_ms=1_000, window_max_ms=2_000, window_max_events=1),
        l1=L1Config(enabled=True, drop_threshold=0.15),
        preference=PreferenceConfig(default_max_defer_ms=15_000),
    )
    summary = await run_replay_benchmark(events, mode="full_cascade", config=cfg)

    assert summary.final_focus_state == FocusState.DEEP_WORK
    assert summary.l2_deferred == 1
    assert summary.deferred_flushed == 1


@pytest.mark.asyncio
async def test_sprint1_replay_shed_vs_compacted_degraded_served_accounting() -> None:
    """Compacted (degraded=True, shed=False) requests count as served; shed=True requests count as missed."""
    events = [
        RawEvent(
            event_id="acct-warmup",
            timestamp_ms=0,
            source=EventSource.IM_GROUP,
            channel_id="#ops-a",
            sender="bot",
            content="服务巡检报告：订单接口常规统计数据完成归档",
        ),
        RawEvent(
            event_id="acct-gt",
            timestamp_ms=20_000,
            source=EventSource.IM_GROUP,
            channel_id="#ops-b",
            sender="alice",
            content="刚发现订单回调接口状态异常需要确认",
            metadata={"ground_truth_action": "interrupt"},
        ),
    ]

    # 1. Low budget triggers compaction (degraded=True, shed=False) on P3 -> still counted as served!
    compact_cfg = ReplayConfig(
        l0=L0Config(window_idle_ms=500, window_max_ms=1_000, window_max_events=1),
        scheduler=SchedulerConfig(
            max_concurrency=1,
            token_budget_per_minute=250,
            degrade_budget_ratio=0.95,
            enable_backpressure=True,
        ),
        bg_output_tokens=40,
    )
    compacted = await run_replay_benchmark(events, mode="cool_breeze", config=compact_cfg)
    assert compacted.shed_requests == 0
    assert compacted.gt_urgent_served == 1
    assert compacted.gt_urgent_missed == 0

    # 2. Exhausted budget triggers shed (degraded=True, shed=True) on P3 -> counted as missed!
    shed_cfg = ReplayConfig(
        l0=L0Config(window_idle_ms=500, window_max_ms=1_000, window_max_events=1),
        scheduler=SchedulerConfig(
            max_concurrency=1,
            token_budget_per_minute=10,
            degrade_budget_ratio=0.2,
            enable_backpressure=True,
        ),
        bg_output_tokens=40,
    )
    shed = await run_replay_benchmark(events, mode="cool_breeze", config=shed_cfg)
    assert shed.shed_requests >= 1
    assert shed.gt_urgent_served == 0
    assert shed.gt_urgent_missed == 1


@pytest.mark.asyncio
async def test_sprint1_sqlite_flush_error_isolated_and_task_callbacks_awaited(
    tmp_path: Path,
) -> None:
    """Codex P1-A & P2-8: corrupt DB flush error keeps L0 runner alive; Task callbacks are awaited."""
    db_path = tmp_path / "corrupt_flush.db"
    clock = ScaledClock(start_ms=0, speedup=100.0)
    provider = ThrottledSimProvider(clock=clock, ttft_ms=30.0, decode_tokens_per_sec=120.0)
    task_finished = asyncio.Event()
    second_done = asyncio.Event()

    def _on_decision_returning_task(outcome: L2Outcome) -> asyncio.Task[None]:
        async def _bg() -> None:
            await asyncio.sleep(0.01)
            task_finished.set()
            if "post-corrupt" in outcome.episode.merged_text:
                second_done.set()

        return asyncio.create_task(_bg())

    runtime = CoolBreezeRuntime(
        provider=provider,
        clock=clock,
        enable_sprint1=True,
        memory_db_path=db_path,
        l0_config=L0Config(window_idle_ms=40, window_max_ms=80, window_max_events=1),
        l1_config=L1Config(enabled=True, drop_threshold=0.10),
        l2_config=L2Config(bg_sim_output_tokens=16),
        on_decision=_on_decision_returning_task,
    )
    await runtime.start()
    try:
        # Inject a malformed deferred_alerts row directly into SQLite
        assert runtime.memory_store is not None
        with runtime.memory_store.connection as db:
            db.execute(
                """INSERT INTO deferred_alerts
                   (episode_id, source, channel_id, topic_key, deferred_at_ms, decision_json)
                   VALUES ('bad-ep', 'email', 'inbox', 'bad', 0, '{}')"""
            )
        # IDLE flush hits ValidationError, must NOT detach L0 subscriber!
        await runtime.publish(
            RawEvent(
                event_id="f-idle-bad",
                timestamp_ms=clock.now_ms(),
                source=EventSource.FOCUS_STATE,
                channel_id="desktop",
                sender="win",
                content="idle",
                metadata={"focus_state": "idle"},
            )
        )
        # Subsequent event MUST still be processed cleanly!
        await runtime.publish(
            RawEvent(
                event_id="after-bad",
                timestamp_ms=clock.now_ms(),
                source=EventSource.EMAIL,
                channel_id="inbox",
                sender="ops@company.local",
                content="post-corrupt payment-gateway 503 outage",
            )
        )
        await asyncio.wait_for(second_done.wait(), timeout=5.0)
        await runtime.drain_and_stop()
    finally:
        if runtime.state.value != "stopped":
            await runtime.drain_and_stop()

    assert task_finished.is_set()
    assert len(runtime.decisions) == 1
    assert len(runtime.errors) >= 1


@pytest.mark.asyncio
async def test_sprint1_aged_backoff_resumes_and_digest_sets_cooldown(tmp_path: Path) -> None:
    """Codex P1-B & P2-11: transient callback error retries via backoff; successful digest sets cooldown."""
    db_path = tmp_path / "backoff_cooldown.db"
    clock = ScaledClock(start_ms=0, speedup=100.0)
    provider = ThrottledSimProvider(clock=clock, ttft_ms=30.0, decode_tokens_per_sec=120.0)

    attempts = 0
    delivered_ids: list[str] = []
    all_delivered = asyncio.Event()

    def _flaky_flush(alerts: list[DeferredAlert]) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("transient notification outage")
        for alert in alerts:
            delivered_ids.append(alert.episode_id)
        if len(delivered_ids) >= 2:
            all_delivered.set()

    runtime = CoolBreezeRuntime(
        provider=provider,
        clock=clock,
        enable_sprint1=True,
        memory_db_path=db_path,
        l0_config=L0Config(window_idle_ms=40, window_max_ms=80, window_max_events=1),
        l1_config=L1Config(enabled=True, drop_threshold=0.15),
        l2_config=L2Config(bg_sim_output_tokens=16),
        working_memory_config=WorkingMemoryConfig(alert_cooldown_ms=1_200_000),
        preference_config=PreferenceConfig(default_max_defer_ms=300),
        on_deferred_flush=_flaky_flush,
    )
    await runtime.start()
    try:
        await runtime.publish(
            RawEvent(
                event_id="bk-deep",
                timestamp_ms=clock.now_ms(),
                source=EventSource.FOCUS_STATE,
                channel_id="desktop",
                sender="win",
                content="deep_work",
                metadata={"focus_state": "deep_work"},
            )
        )
        await runtime.publish(
            RawEvent(
                event_id="bk-em-1",
                timestamp_ms=clock.now_ms(),
                source=EventSource.EMAIL,
                channel_id="inbox-a",
                sender="pm@company.local",
                content="周报汇报与客户演示日程确认，请回复。",
            )
        )
        await runtime.publish(
            RawEvent(
                event_id="bk-em-2",
                timestamp_ms=clock.now_ms() + 10,
                source=EventSource.EMAIL,
                channel_id="inbox-b",
                sender="pm@company.local",
                content="架构评审会议材料确认，请回复。",
            )
        )
        # Stay in DEEP_WORK: first aged flush fails -> backoff retries & delivers BOTH alerts!
        await asyncio.wait_for(all_delivered.wait(), timeout=5.0)
        assert attempts >= 2
        assert len(runtime.flushed_digests) == 2

        # Switch to IDLE and send another urgency-3 message on the SAME topic as bk-em-1:
        # cooldown recorded on successful digest delivery must suppress immediate re-interrupt!
        await runtime.publish(
            RawEvent(
                event_id="bk-idle",
                timestamp_ms=clock.now_ms(),
                source=EventSource.FOCUS_STATE,
                channel_id="desktop",
                sender="win",
                content="idle",
                metadata={"focus_state": "idle"},
            )
        )
        await runtime.publish(
            RawEvent(
                event_id="bk-em-1-dup",
                timestamp_ms=clock.now_ms() + 120_000,
                source=EventSource.EMAIL,
                channel_id="inbox-a",
                sender="pm2@company.local",
                content="再次跟进客户演示日程确认，补充议程。",
            )
        )
        await runtime.drain_and_stop()
    finally:
        if runtime.state.value != "stopped":
            await runtime.drain_and_stop()

    assert len(runtime.decisions) == 3
    repeat_outcome = runtime.decisions[-1]
    assert repeat_outcome.cooldown is not None
    assert repeat_outcome.cooldown.suppressed is True
    assert repeat_outcome.decision.action == ReminderAction.SILENT_LOG


@pytest.mark.asyncio
async def test_sprint1_replay_gt_recall_checks_action_and_honors_l1_disabled() -> None:
    """Codex P2-6 & P2-9: full_cascade GT served requires INTERRUPT; l1.enabled=False is honored."""
    events = [
        RawEvent(
            event_id="sil-gt",
            timestamp_ms=0,
            source=EventSource.EMAIL,
            channel_id="inbox",
            sender="someone@company.local",
            content="常规项目状态周报已更新，欢迎随时查看。",
            metadata={"ground_truth_action": "interrupt"},
        ),
        RawEvent(
            event_id="cas-1",
            timestamp_ms=5_000,
            source=EventSource.IM_GROUP,
            channel_id="#watercooler",
            sender="bob",
            content="今天午饭点沙拉还是拿铁咖啡外卖？",
        ),
    ]
    cfg_disabled_l1 = ReplayConfig(
        l0=L0Config(window_idle_ms=500, window_max_ms=1_000, window_max_events=1),
        l1=L1Config(enabled=False),
    )
    summary = await run_replay_benchmark(events, mode="full_cascade", config=cfg_disabled_l1)
    # P2-9: L1 disabled -> casual lunch chatter is NOT dropped at L1!
    assert summary.l1_dropped == 0
    assert summary.l1_promoted == 0
    assert summary.llm_calls_started == 2
    # P2-6: sil-gt was silently archived by L2 -> MUST count as missed, not served!
    assert summary.l2_silent == 2
    assert summary.l2_interrupts == 0
    assert summary.gt_urgent_served == 0
    assert summary.gt_urgent_missed == 1
