"""Unit and suite regression tests for BreezeBench-v1 (Sprint 2 v0.3)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from cool_breeze.core import (
    EventSource,
    LLMRequest,
    ManualClock,
    Priority,
    RawEvent,
    load_jsonl_events,
    load_replay_config,
)
from cool_breeze.eval import (
    DEFAULT_BASELINES,
    DEFAULT_SCENARIOS,
    BaselineId,
    FixedWindowBatcher,
    FixedWindowConfig,
    HybridSpilloverProvider,
    ScenarioDataset,
    ScenarioId,
    build_all_scenarios,
    build_s1_burst_noise,
    build_s3_preemption,
    compute_latency_quantiles,
    format_suite_markdown,
    percentile_nearest_rank,
    run_breezebench_suite,
    run_scenario_baseline,
    safe_f1,
    save_breezebench_suite,
    save_suite_report,
)
from cool_breeze.llm import ThrottledSimProvider, collect_stream

REPO_ROOT = Path(__file__).resolve().parents[1]
REPLAY_CFG_PATH = REPO_ROOT / "configs" / "replay_sim.yaml"


def test_metrics_helpers_quantiles_and_f1() -> None:
    assert percentile_nearest_rank([], 95.0) == 0.0
    assert percentile_nearest_rank([10.0, 20.0, 30.0, 40.0], 0.0) == 10.0
    assert percentile_nearest_rank([10.0, 20.0, 30.0, 40.0], 50.0) == 20.0
    assert percentile_nearest_rank([10.0, 20.0, 30.0, 40.0], 95.0) == 40.0
    assert percentile_nearest_rank([10.0, 20.0, 30.0, 40.0], 100.0) == 40.0
    assert safe_f1(0.0, 0.0) == 0.0
    assert safe_f1(1.0, 0.5) == pytest.approx(0.6667)

    q = compute_latency_quantiles([100.0, 200.0, 300.0, 400.0], total_expected=5)
    assert q.count == 4
    assert q.total_expected == 5
    assert q.mean_ms == 250.0
    assert q.p50_ms == 200.0
    assert q.p95_ms == 400.0
    assert q.p99_ms == 400.0


def test_all_five_scenarios_are_monotonic_and_export_cleanly(tmp_path: Path) -> None:
    datasets = build_all_scenarios()
    assert [ds.scenario_id for ds in datasets] == list(DEFAULT_SCENARIOS)

    exported = save_breezebench_suite(tmp_path, scenarios=datasets)
    assert len(exported) == 5

    for ds, trace_path in zip(datasets, exported, strict=True):
        assert trace_path.exists()
        reloaded = load_jsonl_events(trace_path, validate_monotonic=True)
        assert len(reloaded) == len(ds.events)
        assert any(e.source == EventSource.FOREGROUND_CHAT for e in reloaded)
        assert any(e.metadata.get("ground_truth_action") == "interrupt" for e in reloaded)
        assert any(e.metadata.get("privacy_sensitive") is True for e in reloaded)

    s5_fb = tmp_path / f"{ScenarioId.S5_FEEDBACK_ADAPTATION.value}.feedback.json"
    assert s5_fb.exists()
    fb_payload = json.loads(s5_fb.read_text(encoding="utf-8"))
    assert len(fb_payload["feedback_hooks"]) >= 4


def test_fixed_window_batcher_propagates_privacy_and_flushes_on_window() -> None:
    batcher = FixedWindowBatcher(FixedWindowConfig(window_ms=10_000, max_events_per_batch=3))
    e1 = RawEvent(
        event_id="b1-1",
        timestamp_ms=1_000,
        source=EventSource.IM_GROUP,
        channel_id="#c",
        sender="a",
        content="first",
    )
    e2 = RawEvent(
        event_id="b1-2",
        timestamp_ms=5_000,
        source=EventSource.IM_GROUP,
        channel_id="#c",
        sender="b",
        content="secret salary note",
        metadata={"privacy_sensitive": True},
    )
    assert batcher.ingest(e1) == []
    assert batcher.next_flush_deadline_ms() == 11_000
    assert batcher.ingest(e2) == []
    flushed = batcher.flush_due(11_000)
    assert len(flushed) == 1
    assert flushed[0].event_ids == ["b1-1", "b1-2"]
    assert flushed[0].metadata.get("privacy_sensitive") is True
    assert batcher.next_flush_deadline_ms() is None


@pytest.mark.asyncio
async def test_hybrid_spillover_pins_privacy_sensitive_requests_strictly_locally() -> None:
    clock = ManualClock(start_ms=0)
    local = ThrottledSimProvider(
        clock=clock,
        name="local-arc130t",
        ttft_ms=200.0,
        decode_tokens_per_sec=20.0,
        default_output_tokens=10,
    )
    cloud = ThrottledSimProvider(
        clock=clock,
        name="cloud-spill",
        ttft_ms=50.0,
        decode_tokens_per_sec=100.0,
        default_output_tokens=10,
    )
    hybrid = HybridSpilloverProvider(local, cloud, local_max_concurrency=1)

    req_local = LLMRequest(
        request_id="r-local",
        priority=Priority.P2_NORMAL,
        system_prompt="sys",
        user_prompt="first background task",
        max_tokens=32,
        metadata={"sim_output_tokens": 10},
    )
    req_public_spill = LLMRequest(
        request_id="r-public",
        priority=Priority.P2_NORMAL,
        system_prompt="sys",
        user_prompt="public non-sensitive overflow",
        max_tokens=32,
        metadata={"sim_output_tokens": 10, "privacy_sensitive": False},
    )
    req_private_pin = LLMRequest(
        request_id="r-private",
        priority=Priority.P2_NORMAL,
        system_prompt="sys",
        user_prompt="private HR confidential memo",
        max_tokens=32,
        metadata={"sim_output_tokens": 10, "privacy_sensitive": True},
    )

    t1 = asyncio.create_task(collect_stream(hybrid, req_local))
    await asyncio.sleep(0)
    t2 = asyncio.create_task(collect_stream(hybrid, req_public_spill))
    t3 = asyncio.create_task(collect_stream(hybrid, req_private_pin))
    await asyncio.sleep(0)

    while not (t1.done() and t2.done() and t3.done()):
        await clock.step_next()
        await asyncio.sleep(0)

    await asyncio.gather(t1, t2, t3)
    assert hybrid.local_calls == 2
    assert hybrid.cloud_spillover_calls == 1
    assert hybrid.privacy_leaked_calls == 0
    assert hybrid.max_observed_local_concurrency == 1
    assert hybrid.max_observed_total_concurrency == 2
    assert hybrid.active_streams == 0


@pytest.mark.asyncio
async def test_breezebench_v1_full_suite_ablation_invariants_and_report_export(
    tmp_path: Path,
) -> None:
    """Verify full 5-scenario x 6-baseline BreezeBench-v1 ablation dominance & reporting."""
    cfg, _ = load_replay_config(REPLAY_CFG_PATH)
    report = await run_breezebench_suite(config=cfg)

    assert report.scenarios == list(DEFAULT_SCENARIOS)
    assert report.baselines == list(DEFAULT_BASELINES)
    assert len(report.runs) == 30
    assert len(report.baseline_summaries) == 6

    summary_by_bl = {s.baseline: s for s in report.baseline_summaries}
    b0 = summary_by_bl[BaselineId.B0_NAIVE]
    b1 = summary_by_bl[BaselineId.B1_FIXED_WINDOW]
    b2a = summary_by_bl[BaselineId.B2A_NO_PREEMPT]
    b2b = summary_by_bl[BaselineId.B2B_NO_L1]
    b3 = summary_by_bl[BaselineId.B3_COOL_BREEZE]
    b4 = summary_by_bl[BaselineId.B4_HYBRID_SPILLOVER]

    # Suite-wide B3 Cool Breeze (Full Local) dominance
    assert b3.efficiency.max_observed_local_concurrency == 1
    assert b3.efficiency.cloud_spillover_calls == 0
    assert b3.efficiency.privacy_leaked_calls == 0
    assert b3.efficiency.call_reduction_pct_vs_b0 >= 70.0
    assert b3.efficiency.token_savings_pct_vs_b0 >= 60.0
    assert b3.efficiency.total_tokens < b2b.efficiency.total_tokens * 0.55
    assert b3.quality.interrupt_f1 >= 0.95
    assert b3.quality.interrupt_f1 > b0.quality.interrupt_f1
    assert b3.quality.interrupt_f1 > b1.quality.interrupt_f1
    assert b3.quality.false_interruption_rate == 0.0
    assert b3.p0_e2e.p95_ms < b2a.p0_e2e.p95_ms
    assert b3.gt_urgent_e2e.p95_ms < b2b.gt_urgent_e2e.p95_ms * 0.25

    # Optional B4 Hybrid Spillover strictly preserves local cap=1 & 0 privacy leaks
    assert b4.efficiency.cloud_spillover_calls > 0
    assert b4.efficiency.privacy_leaked_calls == 0
    assert b4.efficiency.max_observed_local_concurrency == 1

    # Scenario-specific ablation checks
    by_pair = {(r.scenario_id, r.baseline): r for r in report.runs}

    # S1: Burst noise compression (50-80 msgs/min rolling peak) + subtle urgent recall
    s1_ds = build_s1_burst_noise()
    s1_bg_ts = [
        e.timestamp_ms
        for e in s1_ds.events
        if e.source not in (EventSource.FOREGROUND_CHAT, EventSource.FOCUS_STATE)
    ]
    s1_peak_per_min = max(sum(1 for t2 in s1_bg_ts if t <= t2 < t + 60_000) for t in s1_bg_ts)
    assert s1_peak_per_min >= 50
    s1_b3 = by_pair[(ScenarioId.S1_BURST_NOISE, BaselineId.B3_COOL_BREEZE)]
    assert s1_b3.quality.interrupt_recall == 1.0
    assert s1_b3.efficiency.l1_dropped_low_score >= 15
    assert (s1_b3.efficiency.call_reduction_pct_vs_b0 or 0.0) >= 90.0
    assert s1_b3.efficiency.l1_promoted_urgent >= 3

    # S2: Cross-source causal escalation beats B0/B1 dramatically
    s2_b0 = by_pair[(ScenarioId.S2_CROSS_SOURCE, BaselineId.B0_NAIVE)]
    s2_b3 = by_pair[(ScenarioId.S2_CROSS_SOURCE, BaselineId.B3_COOL_BREEZE)]
    assert s2_b3.quality.interrupt_recall == 1.0
    assert s2_b3.quality.interrupt_precision == 1.0
    assert s2_b3.quality.interrupt_recall > s2_b0.quality.interrupt_recall
    assert s2_b3.cross_source_linked_decisions >= 4

    # S3: Pure preemption gain (B3 vs B2a)
    s3_b2a = by_pair[(ScenarioId.S3_PREEMPTION, BaselineId.B2A_NO_PREEMPT)]
    s3_b3 = by_pair[(ScenarioId.S3_PREEMPTION, BaselineId.B3_COOL_BREEZE)]
    assert s3_b3.p0_e2e.p95_ms < s3_b2a.p0_e2e.p95_ms * 0.60
    assert s3_b3.efficiency.preemptions >= 5

    # S4: Focus etiquette (0 FIR, 0 spam, 100% defer recall & flush)
    s4_b0 = by_pair[(ScenarioId.S4_FOCUS_ETIQUETTE, BaselineId.B0_NAIVE)]
    s4_b3 = by_pair[(ScenarioId.S4_FOCUS_ETIQUETTE, BaselineId.B3_COOL_BREEZE)]
    assert s4_b0.quality.duplicate_spam_interrupts >= 4
    assert s4_b3.quality.duplicate_spam_interrupts == 0
    assert s4_b3.quality.false_interruption_rate == 0.0
    assert s4_b3.quality.defer_recall == 1.0
    assert s4_b3.deferred_flushed >= 6

    # S5: Closed-loop 2x suppress -> L1 auto-drop with 0 LLM tokens
    s5_b2b = by_pair[(ScenarioId.S5_FEEDBACK_ADAPTATION, BaselineId.B2B_NO_L1)]
    s5_b3 = by_pair[(ScenarioId.S5_FEEDBACK_ADAPTATION, BaselineId.B3_COOL_BREEZE)]
    assert s5_b3.feedback_applied >= 5
    assert s5_b3.auto_suppressed_topics >= 2
    assert s5_b3.efficiency.l1_dropped_suppressed >= 20
    assert s5_b3.efficiency.total_tokens < s5_b2b.efficiency.total_tokens * 0.25
    assert s5_b3.quality.interrupt_recall == 1.0

    # Report rendering and persistence
    md_path = tmp_path / "breezebench_report.md"
    json_path = tmp_path / "breezebench_report.json"
    save_suite_report(report, json_path=json_path, md_path=md_path)
    md_text = md_path.read_text(encoding="utf-8")
    assert "BreezeBench-v1" in md_text
    assert "B3 Cool Breeze (Full Local)" in md_text
    assert "S5_feedback_adaptation" in md_text
    assert format_suite_markdown(report) == md_text
    assert json.loads(json_path.read_text(encoding="utf-8"))["benchmark_version"] == "BreezeBench-v1"


@pytest.mark.asyncio
async def test_codex_sprint2_p1_1_b4_s3_zero_private_text_reaches_cloud(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Codex Sprint 2 P1-1: verify zero private episode/memory content ever reaches B4 cloud."""
    from cool_breeze.eval import runner as runner_mod

    orig_cls = runner_mod.HybridSpilloverProvider
    local_prompts: list[tuple[str, bool, str]] = []
    cloud_prompts: list[tuple[str, bool, str]] = []

    class AuditingHybrid(orig_cls):  # type: ignore[misc,valid-type]
        def __init__(self, local_provider, cloud_provider, **kwargs):
            orig_local_stream = local_provider.stream_generate
            orig_cloud_stream = cloud_provider.stream_generate

            async def _checked_local_stream(req):
                local_prompts.append(
                    (
                        req.request_id,
                        bool(req.metadata.get("privacy_sensitive", False)),
                        req.user_prompt,
                    )
                )
                async for chunk in orig_local_stream(req):
                    yield chunk

            async def _checked_cloud_stream(req):
                cloud_prompts.append(
                    (
                        req.request_id,
                        bool(req.metadata.get("privacy_sensitive", False)),
                        req.user_prompt,
                    )
                )
                async for chunk in orig_cloud_stream(req):
                    yield chunk

            local_provider.stream_generate = _checked_local_stream
            cloud_provider.stream_generate = _checked_cloud_stream
            super().__init__(local_provider, cloud_provider, **kwargs)

    monkeypatch.setattr(runner_mod, "HybridSpilloverProvider", AuditingHybrid)
    cfg, _ = load_replay_config(REPLAY_CFG_PATH)
    res = await run_scenario_baseline(
        build_s3_preemption(),
        BaselineId.B4_HYBRID_SPILLOVER,
        config=cfg,
    )
    assert res.efficiency.cloud_spillover_calls > 0
    assert res.efficiency.privacy_leaked_calls == 0

    # Non-vacuous check: identifiable S3 private markers MUST have been processed locally!
    local_blob = "\n".join(prompt for _, _, prompt in local_prompts)
    assert "PRIV-S3-HR-" in local_blob
    assert "PRIV-S3-FG-" in local_blob

    private_markers = ("PRIV-S3-", "保密", "薪酬", "股权", "薪资", "期权", "法务")
    for req_id, is_priv, prompt in cloud_prompts:
        assert is_priv is False, f"Private request {req_id} reached cloud!"
        assert not any(m in prompt for m in private_markers), (
            f"Private memory/text leaked to cloud in {req_id}: {prompt[:160]}"
        )


@pytest.mark.asyncio
async def test_codex_sprint2_p1_3_feedback_triggers_only_after_actual_delivery() -> None:
    """Codex Sprint 2 P1-3: deferred/silent feedback must not fire prior to actual delivery."""
    cfg, _ = load_replay_config(REPLAY_CFG_PATH)

    # Case 1: User stays in DEEP_WORK the whole short trace (no IDLE flush) + 1 silent_log item
    never_flushed_ds = ScenarioDataset(
        scenario_id=ScenarioId.S5_FEEDBACK_ADAPTATION,
        title="deferred-unflushed",
        description="No idle break -> deferred item never delivered",
        events=[
            RawEvent(
                event_id="f0",
                timestamp_ms=0,
                source=EventSource.FOCUS_STATE,
                channel_id="desktop",
                sender="win",
                content="deep_work",
                metadata={"focus_state": "deep_work"},
            ),
            RawEvent(
                event_id="e-defer",
                timestamp_ms=5_000,
                source=EventSource.EMAIL,
                channel_id="bot",
                sender="bot@co.local",
                content="ops-bot staging 延迟超过 220ms 阻塞发布 review 审批汇报",
                metadata={"topic": "ops-bot", "ground_truth_action": "defer_digest"},
            ),
            RawEvent(
                event_id="e-silent",
                timestamp_ms=10_000,
                source=EventSource.IM_GROUP,
                channel_id="#chat",
                sender="bob",
                content="中午吃什么",
                metadata={"ground_truth_action": "silent_log"},
            ),
        ],
        feedback_hooks={"e-defer": ["suppress"], "e-silent": ["suppress"]},
    )
    res_unflushed = await run_scenario_baseline(
        never_flushed_ds,
        BaselineId.B3_COOL_BREEZE,
        config=cfg,
    )
    assert res_unflushed.deferred_flushed == 0
    assert res_unflushed.feedback_applied == 0

    # Case 2: Adding an IDLE break at 40s flushes e-defer and applies its feedback (not e-silent)
    flushed_ds = ScenarioDataset(
        scenario_id=ScenarioId.S5_FEEDBACK_ADAPTATION,
        title="deferred-flushed",
        description="Idle break flushes deferred item -> feedback fires",
        events=[
            *never_flushed_ds.events,
            RawEvent(
                event_id="f1",
                timestamp_ms=40_000,
                source=EventSource.FOCUS_STATE,
                channel_id="desktop",
                sender="win",
                content="idle",
                metadata={"focus_state": "idle"},
            ),
        ],
        feedback_hooks=never_flushed_ds.feedback_hooks,
    )
    res_flushed = await run_scenario_baseline(
        flushed_ds,
        BaselineId.B3_COOL_BREEZE,
        config=cfg,
    )
    assert res_flushed.deferred_flushed == 1
    assert res_flushed.feedback_applied == 1


@pytest.mark.asyncio
async def test_codex_sprint2_p2_3_b4_private_p0_preempts_local_slot_immediately() -> None:
    """Codex Sprint 2 P2-3: B4 private P0 preempts busy local P2 instead of blocking on semaphore."""
    cfg, _ = load_replay_config(REPLAY_CFG_PATH)
    ds = ScenarioDataset(
        scenario_id=ScenarioId.S3_PREEMPTION,
        title="b4-private-p0-preempt",
        description="Two-event local preemption probe under B4 hybrid spillover",
        events=[
            RawEvent(
                event_id="bg-1",
                timestamp_ms=0,
                source=EventSource.EMAIL,
                channel_id="inbox",
                sender="pm@co.local",
                content="Q2 发布计划 review 评审材料确认，请尽快审阅。",
                metadata={"ground_truth_action": "defer_digest"},
            ),
            RawEvent(
                event_id="fg-priv",
                timestamp_ms=13_500,
                source=EventSource.FOREGROUND_CHAT,
                channel_id="foreground",
                sender="me",
                content="帮我总结一下今天的告警和会议安排",
                metadata={"privacy_sensitive": True},
            ),
        ],
    )
    b3_res = await run_scenario_baseline(ds, BaselineId.B3_COOL_BREEZE, config=cfg)
    b4_res = await run_scenario_baseline(ds, BaselineId.B4_HYBRID_SPILLOVER, config=cfg)

    assert b3_res.efficiency.preemptions >= 1
    assert b4_res.efficiency.preemptions >= 1
    assert b4_res.efficiency.privacy_leaked_calls == 0
    assert b4_res.p0_e2e.p95_ms <= b3_res.p0_e2e.p95_ms + 50.0


@pytest.mark.asyncio
async def test_codex_sprint2_p2_7_hybrid_releases_capacity_on_sync_and_aclose_errors() -> None:
    """Codex Sprint 2 P2-7: HybridSpilloverProvider always releases local capacity on failures."""
    clock = ManualClock(start_ms=0)
    ok_local = ThrottledSimProvider(
        clock=clock,
        name="ok-local",
        ttft_ms=50.0,
        decode_tokens_per_sec=100.0,
        default_output_tokens=4,
    )
    ok_cloud = ThrottledSimProvider(
        clock=clock,
        name="ok-cloud",
        ttft_ms=50.0,
        decode_tokens_per_sec=100.0,
        default_output_tokens=4,
    )

    class FlakyLocalProvider:
        def __init__(self) -> None:
            self.calls = 0

        @property
        def name(self) -> str:
            return "flaky-local"

        def stream_generate(self, request: LLMRequest):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("sync iterator setup boom")
            if self.calls == 2:
                class _BadCloseStream:
                    def __aiter__(self):
                        return self

                    async def __anext__(self):
                        raise RuntimeError("mid-stream boom")

                    async def aclose(self) -> None:
                        raise RuntimeError("aclose boom")

                return _BadCloseStream()
            return ok_local.stream_generate(request)

    hybrid = HybridSpilloverProvider(FlakyLocalProvider(), ok_cloud, local_max_concurrency=1)
    priv_req = LLMRequest(
        request_id="priv-1",
        priority=Priority.P0_FOREGROUND,
        system_prompt="sys",
        user_prompt="private note",
        max_tokens=16,
        metadata={"privacy_sensitive": True, "sim_output_tokens": 4},
    )

    with pytest.raises(RuntimeError, match="sync iterator setup boom"):
        await collect_stream(hybrid, priv_req)
    assert hybrid.active_streams == 0

    with pytest.raises(RuntimeError, match="aclose boom"):
        await collect_stream(hybrid, priv_req.model_copy(update={"request_id": "priv-2"}))
    assert hybrid.active_streams == 0

    # Subsequent private request must acquire local capacity cleanly without hanging!
    t = asyncio.create_task(
        collect_stream(hybrid, priv_req.model_copy(update={"request_id": "priv-3"}))
    )
    await asyncio.sleep(0)
    while not t.done():
        await clock.step_next()
        await asyncio.sleep(0)
    text, *_ = await t
    assert text != ""
    assert hybrid.active_streams == 0
    assert hybrid.privacy_leaked_calls == 0


@pytest.mark.asyncio
async def test_codex_sprint2_p2_4_p2_8_p2_9_p2_10_and_p3_2_comparability_invariants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Codex Sprint 2 P2-4, P2-8, P2-9, P2-10, P3-2: fair prompt/focus/spam/cross-source accounting."""
    cfg, _ = load_replay_config(REPLAY_CFG_PATH)

    # P2-4: B1 channel name `design-reviews` must not pollute event classification
    b1_ds = ScenarioDataset(
        scenario_id=ScenarioId.S3_PREEMPTION,
        title="b1-delimiter",
        description="Benign update on design-reviews channel",
        events=[
            RawEvent(
                event_id="b1-ev-1",
                timestamp_ms=1_000,
                source=EventSource.WORKSPACE,
                channel_id="design-reviews",
                sender="ci",
                content="routine build cache cleanup finished",
                metadata={"ground_truth_action": "silent_log"},
            )
        ],
    )
    b1_res = await run_scenario_baseline(b1_ds, BaselineId.B1_FIXED_WINDOW, config=cfg)
    assert b1_res.quality.defer_alerts_enqueued == 0

    # P2-8: Content-only focus update ("in_meeting") parsed consistently across B0 & B3
    focus_ds = ScenarioDataset(
        scenario_id=ScenarioId.S4_FOCUS_ETIQUETTE,
        title="content-only-focus",
        description="Content-only in_meeting focus state",
        events=[
            RawEvent(
                event_id="foc-1",
                timestamp_ms=0,
                source=EventSource.FOCUS_STATE,
                channel_id="desktop",
                sender="win",
                content="in_meeting",
                metadata={},
            ),
            RawEvent(
                event_id="bg-u",
                timestamp_ms=5_000,
                source=EventSource.IM_GROUP,
                channel_id="#ops",
                sender="bot",
                content="@我 生产故障演练测试",
                metadata={"mention_me": True, "ground_truth_action": "silent_log"},
            ),
        ],
    )
    b0_foc = await run_scenario_baseline(focus_ds, BaselineId.B0_NAIVE, config=cfg)
    b3_foc = await run_scenario_baseline(focus_ds, BaselineId.B3_COOL_BREEZE, config=cfg)
    assert b0_foc.quality.busy_non_urgent_events == 1
    assert b3_foc.quality.busy_non_urgent_events == 1

    # P2-10: Same-channel unrelated outages are NOT duplicate spam on B0; repeat within cooldown IS
    spam_ds = ScenarioDataset(
        scenario_id=ScenarioId.S4_FOCUS_ETIQUETTE,
        title="spam-entity-identity",
        description="Distinguish unrelated channel reuse from true repeat spam",
        events=[
            RawEvent(
                event_id="sp-1",
                timestamp_ms=1_000,
                source=EventSource.EMAIL,
                channel_id="ops-inbox",
                sender="sre@co.local",
                content="【紧急】redis-node-01 生产连接池耗尽 503",
                metadata={"urgent": True, "ground_truth_action": "interrupt"},
            ),
            RawEvent(
                event_id="sp-2",
                timestamp_ms=10_000,
                source=EventSource.EMAIL,
                channel_id="ops-inbox",
                sender="sre@co.local",
                content="【紧急】billing-api-02 生产证书过期报错 503",
                metadata={"urgent": True, "ground_truth_action": "interrupt"},
            ),
            RawEvent(
                event_id="sp-3",
                timestamp_ms=30_000,
                source=EventSource.EMAIL,
                channel_id="ops-inbox",
                sender="sre@co.local",
                content="【紧急】redis-node-01 生产连接池耗尽复报 503",
                metadata={"urgent": True, "ground_truth_action": "silent_log"},
            ),
        ],
    )
    b0_spam = await run_scenario_baseline(spam_ds, BaselineId.B0_NAIVE, config=cfg)
    assert b0_spam.quality.duplicate_spam_interrupts == 1

    # P3-2: Isolated foreground prompt has identical tokens and E2E latency across B0, B1, B3
    fg_ds = ScenarioDataset(
        scenario_id=ScenarioId.S3_PREEMPTION,
        title="fg-parity",
        description="Single isolated foreground query parity check",
        events=[
            RawEvent(
                event_id="fg-only",
                timestamp_ms=1_000,
                source=EventSource.FOREGROUND_CHAT,
                channel_id="foreground",
                sender="me",
                content="hi!",
            )
        ],
    )
    r_b0 = await run_scenario_baseline(fg_ds, BaselineId.B0_NAIVE, config=cfg)
    r_b1 = await run_scenario_baseline(fg_ds, BaselineId.B1_FIXED_WINDOW, config=cfg)
    r_b3 = await run_scenario_baseline(fg_ds, BaselineId.B3_COOL_BREEZE, config=cfg)
    assert r_b0.efficiency.total_prompt_tokens == r_b1.efficiency.total_prompt_tokens
    assert r_b0.efficiency.total_prompt_tokens == r_b3.efficiency.total_prompt_tokens
    assert r_b0.p0_e2e.p95_ms == pytest.approx(r_b3.p0_e2e.p95_ms)

    # P2-9: cross_source_linked_decisions counts only cross-source hits retained in related_memory_ids
    from cool_breeze.eval import runner as runner_mod

    orig_l2_cls = runner_mod.L2Decider

    class OneHitL2(orig_l2_cls):  # type: ignore[misc,valid-type]
        def __init__(self, *args, **kwargs):
            from cool_breeze.funnel.l2_decider import L2Config

            kwargs["config"] = L2Config(max_memory_hits=1)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(runner_mod, "L2Decider", OneHitL2)
    cs_ds = ScenarioDataset(
        scenario_id=ScenarioId.S2_CROSS_SOURCE,
        title="cross-hit-truncation",
        description="Same-source hit outranks cross-source hit under max_memory_hits=1",
        events=[
            RawEvent(
                event_id="cs-1",
                timestamp_ms=1_000,
                source=EventSource.EMAIL,
                channel_id="inbox",
                sender="a@co.local",
                content="hk-node-09 review 确认",
                metadata={"ground_truth_action": "defer_digest"},
            ),
            RawEvent(
                event_id="cs-2",
                timestamp_ms=25_000,
                source=EventSource.IM_GROUP,
                channel_id="#ops",
                sender="bob",
                content=(
                    "hk-node-09 cluster-alpha gateway-west shard-42 pipeline-sync "
                    "mesh-router cache-tier review 审批确认"
                ),
                metadata={"ground_truth_action": "defer_digest"},
            ),
            RawEvent(
                event_id="cs-3",
                timestamp_ms=55_000,
                source=EventSource.IM_GROUP,
                channel_id="#ops",
                sender="carol",
                content=(
                    "hk-node-09 cluster-alpha gateway-west shard-42 pipeline-sync "
                    "mesh-router cache-tier review 审批确认跟进"
                ),
                metadata={"ground_truth_action": "defer_digest"},
            ),
        ],
    )
    cs_res = await run_scenario_baseline(cs_ds, BaselineId.B3_COOL_BREEZE, config=cfg)
    assert cs_res.cross_source_linked_decisions == 1


@pytest.mark.asyncio
async def test_codex_sprint2_p3_1_p3_3_report_deltas_and_provenance() -> None:
    """Codex Sprint 2 P3-1 & P3-3: signed deltas, N/A without B0, and custom config labels."""
    cfg, _ = load_replay_config(REPLAY_CFG_PATH)
    tiny_ds = ScenarioDataset(
        scenario_id=ScenarioId.S1_BURST_NOISE,
        title="tiny-report-check",
        description="Tiny report formatting check",
        events=[
            RawEvent(
                event_id="t-1",
                timestamp_ms=1_000,
                source=EventSource.FOREGROUND_CHAT,
                channel_id="foreground",
                sender="me",
                content="hi!",
            )
        ],
    )
    # Without B0 -> N/A (never -0.0%) and custom FixedWindowConfig(window_ms=5000) -> "(5s)"
    report_no_b0 = await run_breezebench_suite(
        scenarios=[tiny_ds],
        baselines=(BaselineId.B1_FIXED_WINDOW, BaselineId.B3_COOL_BREEZE),
        config=cfg,
        fixed_window_config=FixedWindowConfig(window_ms=5_000),
    )
    assert report_no_b0.fixed_window_ms == 5_000
    for s in report_no_b0.baseline_summaries:
        assert s.efficiency.call_reduction_pct_vs_b0 is None
        assert s.efficiency.token_savings_pct_vs_b0 is None
    md_no_b0 = format_suite_markdown(report_no_b0)
    assert "B1 Fixed-Window (5s)" in md_no_b0
    assert "(N/A)" in md_no_b0
    assert "-0.0%" not in md_no_b0

    # Negative reduction (token increase) must format as `+0.8%`, NEVER `--0.8%`
    b3_summary = report_no_b0.baseline_summaries[1]
    updated_b3 = b3_summary.model_copy(
        update={
            "efficiency": b3_summary.efficiency.model_copy(
                update={
                    "token_savings_pct_vs_b0": -0.8,
                    "call_reduction_pct_vs_b0": 0.0,
                }
            )
        }
    )
    report_inc = report_no_b0.model_copy(
        update={"baseline_summaries": [report_no_b0.baseline_summaries[0], updated_b3]}
    )
    md_inc = format_suite_markdown(report_inc)
    assert "(+0.8%)" in md_inc
    assert "--0.8%" not in md_inc
    assert "(0.0%)" in md_inc


def test_codex_sprint2_p3_4_missing_config_fails_loudly(tmp_path: Path) -> None:
    """Codex Sprint 2 P3-4: missing --config path fails loudly with non-zero exit code."""
    import subprocess
    import sys

    missing_cfg = tmp_path / "does_not_exist.yaml"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_breezebench.py"),
            "--config",
            str(missing_cfg),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "not found" in (proc.stderr + proc.stdout).lower()


@pytest.mark.asyncio
async def test_codex_sprint2_r2_no_cloud_preemption_livelock_metadata_spam_and_distinct_l1() -> None:
    """Codex Sprint 2 R2 P1-A, P2-4, P2-5: zero cloud livelock, metadata spam parity, distinct L1."""
    from cool_breeze.scheduler import PreemptivePool, SchedulerConfig

    # R2 P1-A: Private P0 waiting behind private P0 on slot 0 MUST NOT preempt public P2 on slot 1!
    clock = ManualClock(start_ms=0)
    local_sim = ThrottledSimProvider(
        clock=clock,
        name="local-1",
        ttft_ms=200.0,
        decode_tokens_per_sec=20.0,
        default_output_tokens=10,
    )
    cloud_sim = ThrottledSimProvider(
        clock=clock,
        name="cloud-1",
        ttft_ms=100.0,
        decode_tokens_per_sec=40.0,
        default_output_tokens=10,
    )
    hybrid = HybridSpilloverProvider(local_sim, cloud_sim, local_max_concurrency=1)
    sched_cfg = SchedulerConfig(max_concurrency=2, enable_preemption=True)

    async with PreemptivePool(provider=hybrid, clock=clock, config=sched_cfg) as pool:
        t_priv1 = asyncio.create_task(
            pool.submit(
                LLMRequest(
                    request_id="priv-p0-1",
                    priority=Priority.P0_FOREGROUND,
                    system_prompt="sys",
                    user_prompt="first private foreground",
                    max_tokens=32,
                    metadata={"privacy_sensitive": True, "sim_output_tokens": 10},
                )
            )
        )
        await asyncio.sleep(0)
        await asyncio.sleep(0)

        t_pub_p2 = asyncio.create_task(
            pool.submit(
                LLMRequest(
                    request_id="pub-p2-cloud",
                    priority=Priority.P2_NORMAL,
                    system_prompt="sys",
                    user_prompt="public background cloud spillover",
                    max_tokens=32,
                    metadata={"privacy_sensitive": False, "sim_output_tokens": 10},
                )
            )
        )
        await asyncio.sleep(0)
        await asyncio.sleep(0)

        t_priv2 = asyncio.create_task(
            pool.submit(
                LLMRequest(
                    request_id="priv-p0-2",
                    priority=Priority.P0_FOREGROUND,
                    system_prompt="sys",
                    user_prompt="second private foreground waiting on local slot",
                    max_tokens=32,
                    metadata={"privacy_sensitive": True, "sim_output_tokens": 10},
                )
            )
        )
        # Spin 60 event-loop turns with zero clock advancement -> MUST NOT livelock-preempt cloud!
        for _ in range(60):
            await asyncio.sleep(0)
        assert pool.stats()["preempted"] == 0

        while not (t_priv1.done() and t_pub_p2.done() and t_priv2.done()):
            await clock.step_next()
            await asyncio.sleep(0)
        r1, r2, r3 = await asyncio.gather(t_priv1, t_pub_p2, t_priv2)
        assert r1.preempted_count == 0
        assert r2.preempted_count == 0
        assert r3.preempted_count == 0
        assert hybrid.privacy_leaked_calls == 0
        assert hybrid.cloud_spillover_calls == 1
        assert hybrid.local_calls == 2

    # R2 P2-4: Metadata-keyed (`service=prod-01`) repeat outages counted as duplicate spam in B0 & B1
    cfg, _ = load_replay_config(REPLAY_CFG_PATH)
    meta_spam_ds = ScenarioDataset(
        scenario_id=ScenarioId.S4_FOCUS_ETIQUETTE,
        title="meta-spam-parity",
        description="Differently worded alerts sharing metadata service=prod-01",
        events=[
            RawEvent(
                event_id="ms-1",
                timestamp_ms=1_000,
                source=EventSource.WEBHOOK,
                channel_id="alerts",
                sender="mon",
                content="【紧急】节点异常报错 503",
                metadata={"service": "prod-01", "ground_truth_action": "interrupt"},
            ),
            RawEvent(
                event_id="ms-2",
                timestamp_ms=30_000,
                source=EventSource.WEBHOOK,
                channel_id="alerts",
                sender="mon",
                content="【紧急】服务持续不可用超时",
                metadata={"service": "prod-01", "ground_truth_action": "silent_log"},
            ),
        ],
    )
    b0_ms = await run_scenario_baseline(meta_spam_ds, BaselineId.B0_NAIVE, config=cfg)
    b1_ms = await run_scenario_baseline(meta_spam_ds, BaselineId.B1_FIXED_WINDOW, config=cfg)
    assert b0_ms.quality.duplicate_spam_interrupts == 1
    assert b1_ms.quality.duplicate_spam_interrupts == 1

    # R2 P2-5: Setting cfg.l1.enabled=False MUST NOT silently collapse B3 into B2b
    cfg_l1_off = cfg.model_copy(update={"l1": cfg.l1.model_copy(update={"enabled": False})})
    s1_ds = build_s1_burst_noise()
    b3_res = await run_scenario_baseline(s1_ds, BaselineId.B3_COOL_BREEZE, config=cfg_l1_off)
    b2b_res = await run_scenario_baseline(s1_ds, BaselineId.B2B_NO_L1, config=cfg_l1_off)
    assert b3_res.efficiency.l1_dropped_low_score >= 15
    assert b2b_res.efficiency.l1_dropped_low_score == 0
