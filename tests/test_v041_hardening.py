"""Regression tests for v0.4.1 multi-auditor security, concurrency & correctness hardening."""

from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path

import httpx
import pytest

from cool_breeze.adapters.privacy import AnonymizerConfig, TraceAnonymizer
from cool_breeze.adapters.system_telemetry import (
    SystemTelemetryAdapter,
    SystemTelemetryConfig,
    TelemetrySnapshot,
)
from cool_breeze.adapters.webhook_ingress import LocalWebhookAdapter, WebhookAdapterConfig
from cool_breeze.cli import build_parser, run_daemon_session
from cool_breeze.core.bus import EventBus
from cool_breeze.core.clock import ManualClock, RealClock
from cool_breeze.core.rules import (
    DynamicRuleStore,
    RuleAction,
    RuleActionType,
    RuleKind,
    parse_chat_rule_actions,
)
from cool_breeze.core.runtime import CoolBreezeRuntime
from cool_breeze.core.schemas import (
    EventEpisode,
    EventSource,
    FocusState,
    Priority,
    RawEvent,
    ReminderAction,
)
from cool_breeze.funnel.l0_coalescer import L0Coalescer, L0Config
from cool_breeze.funnel.l1_scorer import L1Config, L1Scorer, _clamp01
from cool_breeze.funnel.l2_decider import L2Decider
from cool_breeze.funnel.neural_backend import NeuralEmbeddingBackend, NeuralEmbeddingConfig
from cool_breeze.llm.sim_provider import ThrottledSimProvider
from cool_breeze.memory.preference import PreferenceEngine
from cool_breeze.memory.store import MemoryStore
from cool_breeze.memory.working_memory import WorkingMemory
from cool_breeze.scheduler.preemptive_pool import PreemptivePool, SchedulerConfig
from cool_breeze.scheduler.priority_queue import AdaptivePriorityQueue

_HAS_FASTAPI = importlib.util.find_spec("fastapi") is not None


@pytest.mark.asyncio
async def test_p0_1_cli_run_daemon_delivers_live_alert_zero_errors(tmp_path: Path) -> None:
    """Verify `cool-breeze run` uses valid ConsoleNotifierSink methods with 0 runtime errors."""
    import socket

    # Reserve a free loopback port briefly to hand to daemon webhook
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    parser = build_parser()
    args = parser.parse_args(
        [
            "run",
            "--sim",
            "--no-focus",
            "--no-workspace",
            "--webhook-port",
            str(port),
            "--webhook-token",
            "daemon-tok",
            "--db",
            str(tmp_path / "daemon_live.db"),
            "--duration-sec",
            "1.2",
            "--quiet",
        ]
    )
    daemon_task = asyncio.create_task(run_daemon_session(args))
    await asyncio.sleep(0.25)

    async with httpx.AsyncClient(trust_env=False) as client:
        resp = await client.post(
            f"http://127.0.0.1:{port}/events",
            headers={
                "Authorization": "Bearer daemon-tok",
                "Content-Type": "application/json",
            },
            json={
                "source": "im_group",
                "channel_id": "#ops-alerts",
                "sender": "oncall-bot",
                "content": "【紧急】生产故障：网关 503 报错请立刻排查",
                "metadata": {"urgent": True},
            },
        )
        assert resp.status_code == 202

    stats = await daemon_task
    assert stats["l0_events_in"] >= 1
    assert stats["decisions"] >= 1
    assert stats["errors"] == 0


@pytest.mark.skipif(not _HAS_FASTAPI, reason="fastapi optional [live] extra not installed")
def test_p0_2_studio_iframe_header_session_stateless_health_and_nl_api_rules(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from cool_breeze.web import DashboardConfig, create_app

    app = create_app(DashboardConfig(mode="demo_replay", repo_root=Path(__file__).resolve().parents[1]))
    with TestClient(app) as client:
        # 1. Cookie-less /api/health calls must NEVER allocate or evict visitor sessions
        for _ in range(36):
            h = client.get("/api/health")
            assert h.status_code == 200
            assert h.json()["active_sessions"] == 0

        # 2. Cross-site iframe mode: strip cookies and rely purely on X-Cool-Breeze-Session + ?session_id=
        st_resp = client.get("/api/state")
        assert st_resp.status_code == 200
        sid = st_resp.headers.get("X-Cool-Breeze-Session")
        assert sid and st_resp.json()["session_id"] == sid

        client.cookies.clear()
        rule_resp = client.post(
            "/api/rules",
            headers={"X-Cool-Breeze-Session": sid},
            json={"command": "静默 #ops-bot 60分钟"},
        )
        assert rule_resp.status_code == 200
        assert any(r["target"] == "#ops-bot" for r in rule_resp.json()["rules"])

        client.cookies.clear()
        with client.websocket_connect(f"/ws?session_id={sid}") as ws:
            snap = ws.receive_json()
            assert snap["type"] == "snapshot"
            assert any(r["target"] == "#ops-bot" for r in snap["data"]["dynamic_rules"])

    # 3. local_live Host header guard blocks DNS rebinding
    live_cfg = DashboardConfig(
        mode="local_live",
        repo_root=Path(__file__).resolve().parents[1],
        local_base_url="http://127.0.0.1:19999/v1",
        local_memory_db=tmp_path / "live_host.db",
        enable_focus_adapter=False,
        enable_trace_recorder=False,
    )
    with TestClient(create_app(live_cfg)) as live_client:
        bad_host = live_client.get("/api/state", headers={"Host": "evil-rebind.example"})
        assert bad_host.status_code == 403


def test_p0_3_and_p1_1_rules_interrogative_guard_clause_force_and_l1_safety_rail() -> None:
    # 1. Benign interrogative questions must NOT mutate dynamic rules
    for q in (
        "刚才群里提到支付网关了吗？",
        "刚才谁找我了？",
        "为什么系统忽略了那条告警？",
        "怎么恢复昨天的构建？",
    ):
        assert parse_chat_rule_actions(q) == [], f"False-positive mutation on question: {q}"

    # 2. `force_mute` stays strictly scoped to its own clause
    actions = parse_chat_rule_actions("彻底静音 #ads，另外把 #ops-alerts 静默 30 分钟")
    by_target = {a.target: a for a in actions}
    assert by_target["#ads"].force_mute is True
    assert by_target["#ops-alerts"].force_mute is False

    # 3. `match_mute` prefers `force_mute=True` over earlier soft mute
    clock = ManualClock(start_ms=10_000)
    rs = DynamicRuleStore(clock=clock)
    rs.apply_actions(
        [
            RuleAction(action=RuleActionType.ADD_RULE, rule_kind=RuleKind.MUTE_CHANNEL, target="#ops", force_mute=False),
            RuleAction(action=RuleActionType.ADD_RULE, rule_kind=RuleKind.MUTE_CHANNEL, target="#ops", force_mute=True),
        ],
        now_ms=10_000,
    )
    ev = RawEvent(
        event_id="e-crit",
        timestamp_ms=11_000,
        source=EventSource.IM_GROUP,
        channel_id="#ops",
        sender="oncall",
        content="生产故障",
    )
    matched = rs.match_mute(ev, is_critical_urgent=True, now_ms=11_000)
    assert matched is not None and matched.force_mute is True

    # 4. Future-skewed event timestamp cannot expire a 5-min TTL rule in L0 (uses trusted clock!)
    rs2 = DynamicRuleStore(clock=clock)
    rs2.apply_actions(
        [
            RuleAction(
                action=RuleActionType.ADD_RULE,
                rule_kind=RuleKind.MUTE_CHANNEL,
                target="#noisy",
                ttl_minutes=5,
            )
        ],
        now_ms=10_000,
    )
    l0 = L0Coalescer(clock=clock, config=L0Config(), rule_store=rs2)
    skewed = RawEvent(
        event_id="e-skew",
        timestamp_ms=10_000 + 600_000,  # +10 min skewed payload
        source=EventSource.IM_GROUP,
        channel_id="#noisy",
        sender="bot",
        content="普通广告推送消息",
    )
    assert l0.ingest(skewed) == []
    assert len(rs2.list_active(now_ms=10_000)) == 1


@pytest.mark.asyncio
async def test_p0_4_webhook_csrf_content_type_and_privacy_pinning() -> None:
    clock = ManualClock(start_ms=1_000)
    bus = EventBus()
    adapter = LocalWebhookAdapter(WebhookAdapterConfig(host="127.0.0.1", port=0), clock=clock)
    async with bus.subscribe() as sub:
        await adapter.start(bus)
        url = f"http://127.0.0.1:{adapter.bound_port}/events"
        async with httpx.AsyncClient(trust_env=False) as client:
            # text/plain simple CSRF POST rejected with 415
            r_ct = await client.post(url, headers={"Content-Type": "text/plain"}, content='{"content":"hi"}')
            assert r_ct.status_code == 415
            # Cross-origin rejected with 403
            r_orig = await client.post(
                url,
                headers={"Origin": "https://evil.example", "Content-Type": "application/json"},
                json={"content": "hi"},
            )
            assert r_orig.status_code == 403
            # Unauthenticated fg_chat rejected with 400
            r_fg = await client.post(url, json={"source": "fg_chat", "content": "hijack"})
            assert r_fg.status_code == 400
            # Valid audio_voice strips raw_audio/trigger_text & defaults privacy_sensitive=True
            r_ok = await client.post(
                url,
                json={
                    "source": "audio_voice",
                    "content": "语音告警测试",
                    "metadata": {"raw_audio": "AAAA", "trigger_text": "spoof", "urgent": True},
                },
            )
            assert r_ok.status_code == 202
        await adapter.stop()
        ev = sub.get_nowait()
        assert ev is not None
        assert ev.metadata.get("privacy_sensitive") is True
        assert "raw_audio" not in ev.metadata
        assert "trigger_text" not in ev.metadata
        assert "urgent" not in ev.metadata


@pytest.mark.asyncio
async def test_p0_5_queue_closed_rejects_enqueue_and_concurrent_runtime_drain(tmp_path: Path) -> None:
    q = AdaptivePriorityQueue()
    await q.close()
    from cool_breeze.core.schemas import LLMRequest

    req = LLMRequest(
        request_id="r-1",
        priority=Priority.P2_NORMAL,
        system_prompt="sys",
        user_prompt="hi",
    )
    with pytest.raises(RuntimeError, match="closed"):
        await q.enqueue_with_constituent(req)

    # Concurrent drain_and_stop calls must not crash SQLite mid-drain
    clock = ManualClock(start_ms=0)
    provider = ThrottledSimProvider(clock=clock)
    rt = CoolBreezeRuntime(
        provider=provider,
        clock=clock,
        memory_db_path=tmp_path / "conc.db",
        enable_sprint1=True,
    )
    await rt.start()
    await asyncio.gather(rt.drain_and_stop(), rt.drain_and_stop())
    assert rt.state.value == "stopped"

    # Stopping from IDLE also closes SQLite DB cleanly
    rt_idle = CoolBreezeRuntime(
        provider=provider,
        clock=clock,
        memory_db_path=tmp_path / "idle.db",
        enable_sprint1=True,
    )
    await rt_idle.drain_and_stop()
    assert rt_idle.state.value == "stopped"


def test_p0_6_neural_nan_clamp_and_runtime_fallback(tmp_path: Path) -> None:
    assert _clamp01(float("nan")) == 0.0
    assert _clamp01(float("inf")) == 0.0

    # Inject a runtime-failing neural inference runner -> must degrade cleanly to Tier 3
    model_dir = tmp_path / "m"
    model_dir.mkdir()
    (model_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (model_dir / "model.xml").write_text("<net/>", encoding="utf-8")
    (model_dir / "model.bin").write_bytes(b"00")
    probe = {
        "packages": {"openvino": True, "onnxruntime": False, "tokenizers": True, "numpy": True},
        "openvino_devices": ["NPU"],
        "has_intel_npu": True,
        "onnx_providers": [],
        "has_onnx_cpu_ep": False,
        "artifacts": {
            "model_dir": str(model_dir),
            "tokenizer": str(model_dir / "tokenizer.json"),
            "openvino_ir": str(model_dir / "model.xml"),
            "onnx_model": None,
        },
        "recommended_tier": "openvino_npu",
        "zero_igpu_contention": True,
    }

    def _crash_loader(_m: Path, _t: Path, _l: int):
        def _tok(_s: str, _lim: int):
            return [1], [1], [0]

        def _infer(_i: list[int], _m2: list[int], _t2: list[int]):
            raise RuntimeError("NPU shape mismatch")

        return _tok, _infer

    be = NeuralEmbeddingBackend(
        config=NeuralEmbeddingConfig(),
        _openvino_loader=_crash_loader,
        _probe_override=probe,
    )
    assert be.info.active_tier == "openvino_npu"
    # First similarity call triggers runtime fallback instead of crashing
    score = be.similarity("线上故障", "线上故障")
    assert score == pytest.approx(1.0)
    assert be.info.active_tier == "lexical_fallback"
    assert be.info.is_neural_active is False


def test_p1_3_privacy_prefixed_secrets_uri_pem_and_app_process() -> None:
    anon = TraceAnonymizer(AnonymizerConfig(salt="test-salt"))
    text = (
        "auth_token=supersecret999 client_secret=abc123456 "
        "redis://:mysecretpw@redis-prod:6379/0 "
        "身份证 11010519900101123X "
        "-----BEGIN PRIVATE KEY-----\nMIIBVQIBADAN\n-----END PRIVATE KEY-----"
    )
    cleaned, count, sensitive = anon.scrub_text(text)
    assert sensitive is True and count >= 5
    for leaked in ("supersecret999", "abc123456", "mysecretpw", "11010519900101123X", "MIIBVQIBADAN"):
        assert leaked not in cleaned

    ev = RawEvent(
        event_id="f-1",
        timestamp_ms=100,
        source=EventSource.FOCUS_STATE,
        channel_id="desktop",
        sender="win_focus",
        content="focus_state=deep_work | app=1password.exe",
        metadata={"app_process": "1password.exe", "privacy_sensitive": True},
    )
    clean_ev = anon.anonymize_event(ev)
    assert "1password.exe" not in clean_ev.content
    assert clean_ev.metadata["app_process"] != "1password.exe"


def test_p1_4_telemetry_hysteresis_no_false_crit_below_warn() -> None:
    adapter = SystemTelemetryAdapter(
        SystemTelemetryConfig(ram_warn_percent=82.0, ram_crit_percent=90.0, hysteresis_margin=5.0, alert_cooldown_ms=10_000)
    )
    # 92% triggers CRIT
    ev1 = adapter.evaluate_snapshot(
        TelemetrySnapshot(cpu_percent=10.0, ram_percent=92.0, ram_available_mb=2000),
        now_ms=1_000,
    )
    assert len(ev1) == 1 and ev1[0].metadata.get("urgent") is True

    # Drops to 79% (below warn=82%, inside hysteresis band 77..82%) -> NO re-alert even after cooldown!
    ev2 = adapter.evaluate_snapshot(
        TelemetrySnapshot(cpu_percent=10.0, ram_percent=79.0, ram_available_mb=6000),
        now_ms=5_000,
    )
    ev3 = adapter.evaluate_snapshot(
        TelemetrySnapshot(cpu_percent=10.0, ram_percent=79.0, ram_available_mb=6000),
        now_ms=70_000,
    )
    assert ev2 == []
    assert ev3 == []


@pytest.mark.asyncio
async def test_p1_6_l2_shed_preserves_defer_and_skips_working_memory() -> None:
    clock = ManualClock(start_ms=10_000)
    store = MemoryStore(":memory:")
    wm = WorkingMemory(store, clock=clock)
    pref = PreferenceEngine(store, clock=clock)
    provider = ThrottledSimProvider(clock=clock)
    # Exhaust token budget immediately so P3_DIGEST sheds
    pool = PreemptivePool(
        provider=provider,
        clock=clock,
        config=SchedulerConfig(enable_backpressure=True, token_budget_per_minute=1),
    )
    pool.token_budget.record(100, clock.now_ms())
    async with pool:
        decider = L2Decider(pool=pool, clock=clock, working_memory=wm, preference_engine=pref)
        ep = EventEpisode(
            episode_id="shed-ep-1",
            source=EventSource.EMAIL,
            channel_id="work",
            window_start_ms=10_000,
            window_end_ms=10_000,
            event_ids=["e-1"],
            merged_text="季度项目规划评审纪要待查阅",
            raw_count=1,
            priority=Priority.P3_DIGEST,
        )
        outcome = await decider.decide(ep, focus_state=FocusState.DEEP_WORK)
        assert outcome.llm_result.shed is True
        assert outcome.decision.action == ReminderAction.DEFER_DIGEST
        assert outcome.deferred is not None
        assert "季度项目规划评审纪要" in outcome.decision.summary
        # Working memory MUST NOT contain the shed placeholder
        assert wm.recent_episodes(limit=10, now_ms=clock.now_ms()) == []
    store.close()


def test_p2_working_memory_large_entities_and_l1_all_suppressed_bucket() -> None:
    clock = RealClock()
    assert clock.now_ms() > 0

    store = MemoryStore(":memory:")
    wm = WorkingMemory(store, clock=ManualClock(start_ms=1_000))
    pref = PreferenceEngine(store, clock=ManualClock(start_ms=1_000))

    # 1. WorkingMemory handles >500 unique entities & tokens cleanly without SQLite variable error
    huge_text = " ".join(f"svc-{i:04d} node-{i:04d} 异常排查记录" for i in range(400))
    big_ep = EventEpisode(
        episode_id="big-ep",
        source=EventSource.IM_GROUP,
        channel_id="#ops",
        window_start_ms=1_000,
        window_end_ms=1_000,
        event_ids=["b-1"],
        merged_text=huge_text,
        raw_count=1,
        priority=Priority.P2_NORMAL,
    )
    hits = wm.retrieve_related(big_ep, now_ms=1_000, limit=5)
    assert isinstance(hits, list)

    # 2. L1 drops a coalesced bucket where ALL distinct constituent topics are auto_suppressed
    from cool_breeze.core.schemas import UserFeedback

    l1 = L1Scorer(config=L1Config(enabled=True), working_memory=wm, preference_engine=pref)
    ep_a = EventEpisode(
        episode_id="a",
        source=EventSource.WEBHOOK,
        channel_id="bots",
        window_start_ms=1_000,
        window_end_ms=1_000,
        event_ids=["ea"],
        merged_text="redis-bot routine review digest",
        raw_count=1,
        metadata={"topic": "redis-bot"},
    )
    ep_b = EventEpisode(
        episode_id="b",
        source=EventSource.WEBHOOK,
        channel_id="bots",
        window_start_ms=1_100,
        window_end_ms=1_100,
        event_ids=["eb"],
        merged_text="kafka-bot routine review digest",
        raw_count=1,
        metadata={"topic": "kafka-bot"},
    )
    fp_a = wm.topic_fingerprint(ep_a)
    fp_b = wm.topic_fingerprint(ep_b)
    for idx, topic in enumerate((fp_a, fp_a, fp_b, fp_b)):
        pref.apply_feedback(
            UserFeedback(feedback_id=f"fb-{idx}", episode_id=f"e-{idx}", timestamp_ms=500 + idx, kind="suppress"),
            source=EventSource.WEBHOOK,
            channel_id="bots",
            topic_key=topic,
        )
    merged_ep = EventEpisode(
        episode_id="merged-sup",
        source=EventSource.WEBHOOK,
        channel_id="bots",
        window_start_ms=1_000,
        window_end_ms=1_100,
        event_ids=["ea", "eb"],
        merged_text=f"{ep_a.merged_text}\n{ep_b.merged_text}",
        raw_count=2,
        metadata={
            "event_entries": [
                {"event_id": "ea", "text": ep_a.merged_text, "sender": "bot", "timestamp_ms": 1_000, "metadata": {"topic": "redis-bot"}},
                {"event_id": "eb", "text": ep_b.merged_text, "sender": "bot", "timestamp_ms": 1_100, "metadata": {"topic": "kafka-bot"}},
            ]
        },
    )
    res = l1.score(merged_ep, now_ms=1_200)
    assert res.should_escalate is False
    assert res.dropped_reason == "auto_suppressed"
    store.close()
