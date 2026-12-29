"""Regression tests for v0.5.1 live YAML config wiring, dashboard hardening & CLI overrides."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from cool_breeze import __version__
from cool_breeze.cli import build_parser, run_daemon_session
from cool_breeze.core.config import (
    LiveConfig,
    load_live_config,
    resolve_default_config_path,
)
from cool_breeze.core.schemas import FocusState

REPO_ROOT = Path(__file__).resolve().parents[1]
_HAS_FASTAPI = importlib.util.find_spec("fastapi") is not None


def test_load_live_config_parses_all_sections_of_local_ai_pc_225h_yaml() -> None:
    cfg_path = REPO_ROOT / "configs" / "local_ai_pc_225h.yaml"
    cfg = load_live_config(cfg_path)

    assert cfg.mode == "live"
    assert cfg.source_path == cfg_path.resolve()
    assert cfg.provider.kind == "openai_compat"
    assert cfg.provider.base_url == "http://127.0.0.1:8080/v1"
    assert cfg.provider.model == "Qwen3-4B-Instruct-2507-Q4_K_M"
    assert cfg.provider.timeout_sec == pytest.approx(120.0)
    assert cfg.provider.stream_include_usage is True
    assert cfg.provider.trust_env is False

    assert cfg.l0.vip_senders == ["boss@company.local", "oncall-bot"]
    assert cfg.l0.busy_window_idle_ms == 20_000
    assert cfg.l0.busy_window_max_ms == 38_000
    assert cfg.l1.drop_threshold == pytest.approx(0.34)
    assert cfg.l1.normal_threshold == pytest.approx(0.45)
    assert cfg.l1.promote_threshold == pytest.approx(0.62)
    assert cfg.l1_embedding_model == "bge-small-zh-v1.5-onnx"
    assert cfg.l2_model == "Qwen3-4B-Instruct-2507-Q4_K_M"

    assert cfg.memory.db_path == "data/breeze_memory.db"
    assert cfg.memory.wal_mode is True
    assert cfg.memory.working_memory.working_window_ms == 1_800_000
    assert cfg.memory.working_memory.alert_cooldown_ms == 300_000
    assert cfg.memory.preference.suppress_threshold_count == 2
    assert cfg.memory.preference.default_max_defer_ms == 1_800_000

    assert cfg.focus.initial_state == FocusState.IDLE
    assert cfg.adapters.windows_focus.enabled is True
    assert cfg.adapters.windows_focus.config.poll_interval_ms == 2_000
    assert cfg.adapters.windows_focus.config.debounce_polls == 2
    assert cfg.adapters.workspace_watch.enabled is True
    assert cfg.adapters.workspace_watch.config.watch_git_state is True
    assert cfg.adapters.local_webhook.enabled is False
    assert cfg.adapters.local_webhook.config.port == 8765
    assert cfg.adapters.device_telemetry.enabled is True
    assert cfg.adapters.device_telemetry.config.ram_crit_percent == pytest.approx(90.0)
    assert cfg.adapters.audio_voice.enabled is False
    assert cfg.adapters.camera_vision.enabled is False
    assert cfg.adapters.recorder.enabled is True
    assert cfg.adapters.recorder.output_dir == Path("data/captures")
    assert cfg.adapters.recorder.anonymize is True
    assert cfg.adapters.recorder.rotate_daily is True


def test_resolve_default_config_path_and_wheel_safe_fallback(tmp_path: Path) -> None:
    assert resolve_default_config_path(REPO_ROOT, mode="live") == (
        REPO_ROOT / "configs" / "local_ai_pc_225h.yaml"
    )
    assert resolve_default_config_path(REPO_ROOT, mode="replay") == (
        REPO_ROOT / "configs" / "replay_sim.yaml"
    )
    # Outside repo (e.g. non-editable wheel install), returns None instead of crashing
    assert resolve_default_config_path(tmp_path, mode="live") is None
    assert resolve_default_config_path(tmp_path, mode="replay") is None
    assert isinstance(LiveConfig(), LiveConfig)


@pytest.mark.asyncio
async def test_cli_run_honors_live_yaml_and_cli_overrides(tmp_path: Path) -> None:
    yaml_db = tmp_path / "yaml_live.db"
    yaml_out = tmp_path / "yaml_captures"
    custom_yaml = tmp_path / "custom_live.yaml"
    custom_yaml.write_text(
        f"""
mode: live
provider:
  kind: openai_compat
  base_url: "http://127.0.0.1:18080/v1"
  model: "Custom-Live-Model"
  timeout_sec: 95.0
  trust_env: false
memory:
  db_path: "{yaml_db.as_posix()}"
  working_window_ms: 900000
  alert_cooldown_ms: 120000
adapters:
  windows_focus:
    enabled: false
  workspace_watch:
    enabled: false
  local_webhook:
    enabled: true
    host: "127.0.0.1"
    port: 0
  device_telemetry:
    enabled: true
    poll_interval_ms: 1000
  recorder:
    enabled: true
    output_dir: "{yaml_out.as_posix()}"
    anonymize: true
    rotate_daily: false
""".strip(),
        encoding="utf-8",
    )

    parser = build_parser()
    # 1. YAML values take effect automatically (model, db_path, webhook, telemetry, recorder)
    args = parser.parse_args(
        [
            "run",
            "--config",
            str(custom_yaml),
            "--duration-sec",
            "0.12",
            "--quiet",
        ]
    )
    summary = await run_daemon_session(args)
    assert summary["config_source"] == str(custom_yaml.resolve())
    assert summary["provider"] == "openai-compat:Custom-Live-Model"
    assert summary["db_path"] == str(yaml_db)
    assert summary["webhook_url"] is not None
    assert "system_telemetry" in summary["adapters"]
    assert "local_webhook" in summary["adapters"]
    assert yaml_db.exists()

    # 2. Explicit CLI overrides disable YAML-enabled telemetry/recorder and override model/db
    override_db = tmp_path / "override.db"
    args_ovr = parser.parse_args(
        [
            "run",
            "--config",
            str(custom_yaml),
            "--model",
            "Override-Model",
            "--db",
            str(override_db),
            "--no-telemetry",
            "--no-record",
            "--duration-sec",
            "0.08",
            "--quiet",
        ]
    )
    summary_ovr = await run_daemon_session(args_ovr)
    assert summary_ovr["provider"] == "openai-compat:Override-Model"
    assert summary_ovr["db_path"] == str(override_db)
    assert "system_telemetry" not in summary_ovr["adapters"]
    assert override_db.exists()


@pytest.mark.skipif(not _HAS_FASTAPI, reason="fastapi optional [live] extra not installed")
def test_dashboard_live_yaml_loading_stateless_root_and_non_loopback_opt_in(
    tmp_path: Path,
) -> None:
    from fastapi.testclient import TestClient

    from cool_breeze.web import DashboardConfig, DashboardController, create_app

    # 1. GET / in demo_replay must remain stateless (0 orphaned sessions on iframe loads/probes)
    demo_app = create_app(DashboardConfig(mode="demo_replay", repo_root=REPO_ROOT))
    with TestClient(demo_app) as client:
        for _ in range(5):
            r = client.get("/")
            assert r.status_code == 200
        health = client.get("/api/health").json()
        assert health["active_sessions"] == 0
        assert health["version"] == __version__

    # 2. local_live auto-loads configs/local_ai_pc_225h.yaml and honors neural L1 option
    live_cfg = DashboardConfig(
        mode="local_live",
        repo_root=REPO_ROOT,
        local_memory_db=tmp_path / "dash_live.db",
        enable_focus_adapter=False,
        enable_telemetry_adapter=False,
        enable_trace_recorder=False,
        l1_backend="neural",
        allow_non_loopback=True,
    )
    ctrl = DashboardController(config=live_cfg)
    assert ctrl._live_cfg.source_path == (REPO_ROOT / "configs" / "local_ai_pc_225h.yaml").resolve()
    assert ctrl._replay_cfg.working_memory.working_window_ms == 1_800_000
    assert ctrl._replay_cfg.working_memory.alert_cooldown_ms == 300_000
    assert ctrl._live_cfg.provider.timeout_sec == pytest.approx(120.0)

    # 3. allow_non_loopback=True allows matching LAN Host/Origin while blocking cross-origin
    with TestClient(create_app(live_cfg)) as live_client:
        lan_ok = live_client.get(
            "/api/state",
            headers={"Host": "192.168.1.42:7860", "Origin": "http://192.168.1.42:7860"},
        )
        assert lan_ok.status_code == 200
        cross_bad = live_client.get(
            "/api/state",
            headers={"Host": "192.168.1.42:7860", "Origin": "http://evil.example"},
        )
        assert cross_bad.status_code == 403
        # Arbitrary external domain (DNS rebinding) is STILL rejected even with allow_non_loopback=True
        rebind_bad = live_client.get(
            "/api/state",
            headers={"Host": "evil-rebind.example:7860", "Origin": "http://evil-rebind.example:7860"},
        )
        assert rebind_bad.status_code == 403


@pytest.mark.asyncio
async def test_codex_review_yaml_string_booleans_focus_routing_wal_and_oversized_recorder(
    tmp_path: Path,
) -> None:
    import asyncio
    import json

    from cool_breeze.adapters.recorder import TraceRecorder, TraceRecorderConfig
    from cool_breeze.core.bus import EventBus
    from cool_breeze.core.clock import ManualClock
    from cool_breeze.core.runtime import CoolBreezeRuntime
    from cool_breeze.core.schemas import DecisionRecord, EventSource, RawEvent, ReminderAction
    from cool_breeze.funnel.l0_coalescer import L0Coalescer, L0Config
    from cool_breeze.llm.sim_provider import ThrottledSimProvider
    from cool_breeze.mcp_server import CoolBreezeMCPServer, MCPServerConfig, _Rules
    from cool_breeze.memory.preference import PreferenceEngine
    from cool_breeze.memory.store import MemoryStore

    # 1. String "false" / "0" YAML flags MUST parse as False (not truthy via Python bool())
    yaml_p = tmp_path / "str_bools.yaml"
    yaml_p.write_text(
        """
mode: live
memory:
  wal_mode: "false"
focus:
  always_interrupt_urgency: 4
  defer_urgencies_during_focus: [3]
adapters:
  audio_voice:
    enabled: "false"
  camera_vision:
    enabled: "false"
  recorder:
    enabled: "0"
    anonymize: "false"
    rotate_daily: "0"
  workspace_watch:
    enabled: true
    exclude_paths: ["secrets_dir"]
""".strip(),
        encoding="utf-8",
    )
    cfg = load_live_config(yaml_p)
    assert cfg.memory.wal_mode is False
    assert cfg.adapters.audio_voice.enabled is False
    assert cfg.adapters.camera_vision.enabled is False
    assert cfg.adapters.recorder.enabled is False
    assert cfg.adapters.recorder.anonymize is False
    assert cfg.adapters.recorder.rotate_daily is False
    assert cfg.adapters.workspace_watch.config.exclude_paths == [Path("secrets_dir")]

    # 2. Configured focus urgency thresholds + wal_mode=False honored end-to-end
    db_path = tmp_path / "nowal.db"
    store = MemoryStore(db_path, wal_mode=cfg.memory.wal_mode)
    try:
        jm = str(store.connection.execute("PRAGMA journal_mode").fetchone()[0]).lower()
        assert jm != "wal"
        pref = PreferenceEngine(store, config=cfg.memory.preference)
        assert (
            pref.route_action(urgency=4, focus_state=FocusState.DEEP_WORK)
            == ReminderAction.INTERRUPT
        )
        assert (
            pref.route_action(urgency=3, focus_state=FocusState.DEEP_WORK)
            == ReminderAction.DEFER_DIGEST
        )
    finally:
        store.close()

    # 3. Oversized >64 KiB valid JSONL trace line still recovers exact timestamp_ms
    cap_dir = tmp_path / "caps"
    cap_dir.mkdir()
    big_file = cap_dir / "cap_session.jsonl"
    big_row = {
        "event_id": "big-1",
        "timestamp_ms": 987_654,
        "source": "workspace",
        "channel_id": "repo",
        "sender": "watch",
        "content": "x" * (72 * 1024),
        "metadata": {},
    }
    big_file.write_text(json.dumps(big_row) + "\n", encoding="utf-8")
    rec = TraceRecorder(TraceRecorderConfig(output_dir=cap_dir, file_prefix="cap", rotate_daily=False))
    part, last_ts = rec._discover_latest_part(cap_dir, "session")
    assert part == 0 and last_ts == 987_654

    # 4. MCP timed focus receipt expires on injected clock
    mcp_clock = ManualClock(start_ms=10_000)
    async with CoolBreezeMCPServer(MCPServerConfig(db_path=":memory:"), clock=mcp_clock) as srv:
        res = srv._rules(_Rules(operation="apply_nl", command="进入深度专注1分钟"))
        assert res["focus_changed_to"] == FocusState.DEEP_WORK
        assert res["focus_ttl_minutes"] == 1
        assert srv._status()["current_focus_state"] == "deep_work"
        await mcp_clock.advance_by(61_000)
        assert srv._status()["current_focus_state"] == "idle"

    # 5. L0Coalescer.run flushes quiet bucket's due window under sustained traffic on another channel
    l0_clock = ManualClock(start_ms=0)
    bus = EventBus(default_maxsize=256)
    l0 = L0Coalescer(clock=l0_clock, config=L0Config(window_idle_ms=1_000, window_max_ms=2_000))
    emitted_channels: list[str] = []
    ready = asyncio.Event()

    async def _on_ep(ep) -> None:
        emitted_channels.append(ep.channel_id)

    runner = asyncio.create_task(
        l0.run(bus, _on_ep, ready_event=ready, max_drain_batch=4)
    )
    await ready.wait()
    await bus.publish(
        RawEvent(
            event_id="quiet-1",
            timestamp_ms=0,
            source=EventSource.IM_GROUP,
            channel_id="#quiet",
            sender="alice",
            content="review pending pull request alpha",
        )
    )
    await asyncio.sleep(0)
    await l0_clock.advance_to(1_500)
    for i in range(12):
        await bus.publish(
            RawEvent(
                event_id=f"busy-{i}",
                timestamp_ms=1_500 + i,
                source=EventSource.IM_GROUP,
                channel_id="#busy",
                sender="bob",
                content=f"status update line {i}",
            )
        )
    for _ in range(20):
        await asyncio.sleep(0)
        if "#quiet" in emitted_channels:
            break
    assert "#quiet" in emitted_channels
    bus.close()
    await runner

    # 6. Competing flush_aged_deferred_now() must NOT strand a newer pending alert in timer loop
    comp_clock = ManualClock(start_ms=2_000_000)
    rt = CoolBreezeRuntime(
        ThrottledSimProvider(comp_clock),
        comp_clock,
        enable_sprint1=True,
        max_history=2,
    )
    assert rt.preference_engine is not None
    rt.preference_engine.enqueue_deferred(
        DecisionRecord(
            episode_id="old-1",
            action=ReminderAction.DEFER_DIGEST,
            urgency=3,
            title="Old",
            summary="Expired",
        ),
        source=EventSource.EMAIL,
        channel_id="work",
        topic_key="t-old",
        now_ms=100_000,
    )
    rt.preference_engine.enqueue_deferred(
        DecisionRecord(
            episode_id="fresh-1",
            action=ReminderAction.DEFER_DIGEST,
            urgency=3,
            title="Fresh",
            summary="Pending",
        ),
        source=EventSource.EMAIL,
        channel_id="work",
        topic_key="t-fresh",
        now_ms=1_900_000,
    )
    await rt.start()
    try:
        # Flush the expired one explicitly, then advance past fresh-1's deadline (1_900_000 + 1_800_000)
        await rt.flush_aged_deferred_now()
        for _ in range(10):
            await asyncio.sleep(0)
        await comp_clock.advance_to(3_700_001)
        for _ in range(20):
            await asyncio.sleep(0)
            if any(a.episode_id == "fresh-1" for a in rt.flushed_digests):
                break
        assert any(a.episode_id == "fresh-1" for a in rt.flushed_digests)
        # Verify cumulative error counter stays accurate even when max_history=2 truncates list
        for i in range(5):
            rt._append_bounded(rt.errors, RuntimeError(f"e-{i}"))
        assert len(rt.errors) == 2
        assert rt.total_errors == 5
    finally:
        await rt.drain_and_stop()


@pytest.mark.skipif(not _HAS_FASTAPI, reason="fastapi optional [live] extra not installed")
@pytest.mark.asyncio
async def test_codex_review_dashboard_yaml_switches_and_focus_timer_invalidation(
    tmp_path: Path,
) -> None:
    import asyncio

    from cool_breeze.core.rules import RuleAction, RuleActionType
    from cool_breeze.core.schemas import EventSource, RawEvent
    from cool_breeze.web import DashboardConfig, DashboardController

    # 1. YAML l1.enabled=false and scheduler.enable_preemption=false honored when not overridden
    cfg_file = tmp_path / "switches.yaml"
    cfg_file.write_text(
        """
mode: replay
l1:
  enabled: false
scheduler:
  enable_preemption: false
""".strip(),
        encoding="utf-8",
    )
    ctrl_sw = DashboardController(
        DashboardConfig(mode="demo_replay", repo_root=REPO_ROOT, replay_config_path=cfg_file)
    )
    assert ctrl_sw._enable_l1 is False
    assert ctrl_sw._enable_preemption is False

    # 2. Adapter-published IN_MEETING invalidates an earlier timed DEEP_WORK timer
    dc = DashboardController(
        DashboardConfig(mode="demo_replay", repo_root=REPO_ROOT, default_speedup=60.0)
    )
    await dc.start()
    try:
        await dc.apply_rule_action(
            RuleAction(
                action=RuleActionType.SET_FOCUS,
                focus_state=FocusState.DEEP_WORK,
                ttl_minutes=1,
            )
        )
        await asyncio.sleep(0.05)
        assert dc._focus_state == FocusState.DEEP_WORK
        assert dc._runtime is not None and dc._clock is not None
        await dc._runtime.publish(
            RawEvent(
                event_id="adapter-meeting",
                timestamp_ms=dc._clock.now_ms(),
                source=EventSource.FOCUS_STATE,
                channel_id="desktop",
                sender="win_focus",
                content="in_meeting",
                metadata={"focus_state": "in_meeting"},
            )
        )
        await asyncio.sleep(0.05)
        assert dc._focus_state == FocusState.IN_MEETING
        # Wait past 1 scaled minute (1.0s at 60x) -> MUST remain IN_MEETING, NOT reset to IDLE!
        await asyncio.sleep(1.15)
        assert dc._focus_state == FocusState.IN_MEETING
    finally:
        await dc.stop()
