"""Unit, privacy, and end-to-end tests for Step 2 4-modality hardware & host adapters."""

from __future__ import annotations

import asyncio
import struct
from pathlib import Path

import pytest

from cool_breeze.adapters import (
    AdapterManager,
    AudioChunk,
    AudioVoiceAdapter,
    AudioVoiceConfig,
    CameraVisionAdapter,
    CameraVisionConfig,
    NativeTelemetryProbe,
    ReplayAudioProbe,
    SystemTelemetryAdapter,
    SystemTelemetryConfig,
    TelemetrySnapshot,
    TraceAnonymizer,
    VisionFrameSummary,
    WearableGlassesReplayProbe,
    build_multimodal_demo_events,
    compute_rms_dbfs,
)
from cool_breeze.core import (
    CoolBreezeRuntime,
    EventBus,
    EventSource,
    ManualClock,
    RawEvent,
    RuleKind,
    load_jsonl_events,
    parse_chat_rule_actions,
)
from cool_breeze.llm import ThrottledSimProvider

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_native_telemetry_probe_and_deadband_hysteresis() -> None:
    # 1. Zero-dependency live OS probe returns sane values on current host
    live_snap = NativeTelemetryProbe().sample()
    assert 0.0 <= live_snap.cpu_percent <= 100.0
    assert 0.0 <= live_snap.ram_percent <= 100.0
    assert live_snap.ram_available_mb >= 0

    # 2. Deadband suppresses calm high-frequency samples at 0 tokens
    clock = ManualClock(start_ms=1_000)
    adapter = SystemTelemetryAdapter(
        config=SystemTelemetryConfig(
            cpu_warn_percent=80.0,
            cpu_crit_percent=92.0,
            ram_warn_percent=82.0,
            ram_crit_percent=90.0,
            battery_warn_percent=25.0,
            battery_crit_percent=15.0,
            sustained_polls_for_cpu=2,
            alert_cooldown_ms=60_000,
        ),
        clock=clock,
    )
    for i in range(60):
        out = adapter.evaluate_snapshot(
            TelemetrySnapshot(
                cpu_percent=18.5,
                ram_percent=45.0,
                ram_available_mb=16_000,
                battery_percent=70.0,
                ac_plugged=True,
            ),
            now_ms=1_000 + i * 1_000,
        )
        assert out == []
    assert adapter.telemetry_stats.samples_dropped_deadband == 60
    assert adapter.telemetry_stats.alerts_emitted == 0

    # 3. Single CPU spike below sustained_polls_for_cpu does NOT fire
    assert (
        adapter.evaluate_snapshot(
            TelemetrySnapshot(cpu_percent=95.0, ram_percent=50.0, ram_available_mb=15_000),
            now_ms=70_000,
        )
        == []
    )
    # Second consecutive high CPU sample + critical RAM + unplugged low battery fire cleanly
    fired = adapter.evaluate_snapshot(
        TelemetrySnapshot(
            cpu_percent=95.0,
            ram_percent=92.5,
            ram_available_mb=2_100,
            battery_percent=12.0,
            ac_plugged=False,
        ),
        now_ms=71_000,
    )
    assert len(fired) == 3
    assert all(ev.source == EventSource.DEVICE_TELEMETRY for ev in fired)
    assert all(ev.metadata.get("urgent") is True for ev in fired)
    assert all(ev.metadata.get("modality") == "host_device" for ev in fired)

    # Anti-flap cooldown suppresses duplicate alert 2s later
    assert (
        adapter.evaluate_snapshot(
            TelemetrySnapshot(
                cpu_percent=94.0,
                ram_percent=92.0,
                ram_available_mb=2_200,
                battery_percent=12.0,
                ac_plugged=False,
            ),
            now_ms=73_000,
        )
        == []
    )

    # Clean recovery emits recovery events
    rec = adapter.evaluate_snapshot(
        TelemetrySnapshot(
            cpu_percent=20.0,
            ram_percent=50.0,
            ram_available_mb=15_000,
            battery_percent=50.0,
            ac_plugged=True,
        ),
        now_ms=80_000,
    )
    assert len(rec) == 3
    assert all(ev.metadata.get("event_kind") == "telemetry_recovery" for ev in rec)


@pytest.mark.asyncio
async def test_audio_voice_vad_silence_suppression_and_replay_bus() -> None:
    silent_pcm = struct.pack("<160h", *([0] * 160))
    loud_pcm = struct.pack("<160h", *([12000, -12000] * 80))
    assert compute_rms_dbfs(silent_pcm) <= -90.0
    assert compute_rms_dbfs(loud_pcm) > -15.0

    chunks: list[AudioChunk] = [
        AudioChunk(timestamp_ms=1000 + i * 200, duration_ms=200, rms_dbfs=-65.0)
        for i in range(25)
    ]
    # Sustained voiced utterance (4 x 200ms = 800ms >= min_speech_ms 600ms)
    chunks.extend(
        [
            AudioChunk(
                timestamp_ms=6000,
                duration_ms=200,
                rms_dbfs=-16.0,
                pcm_bytes=loud_pcm,
                transcript_hint="payment-gateway",
            ),
            AudioChunk(
                timestamp_ms=6200,
                duration_ms=200,
                rms_dbfs=-14.5,
                pcm_bytes=loud_pcm,
                transcript_hint="线上回调报错",
                urgent_hint=True,
            ),
            AudioChunk(timestamp_ms=6400, duration_ms=200, rms_dbfs=-18.0, pcm_bytes=loud_pcm),
            AudioChunk(timestamp_ms=6600, duration_ms=200, rms_dbfs=-20.0, pcm_bytes=loud_pcm),
        ]
    )
    # Trailing silence to trigger hangover flush (4 x 200ms = 800ms)
    chunks.extend(
        AudioChunk(timestamp_ms=6800 + i * 200, duration_ms=200, rms_dbfs=-70.0)
        for i in range(5)
    )

    clock = ManualClock(start_ms=1_000)
    bus = EventBus()
    sub = bus.subscribe()
    adapter = AudioVoiceAdapter(
        config=AudioVoiceConfig(
            vad_threshold_dbfs=-32.0,
            min_speech_ms=600,
            silence_hangover_ms=600,
        ),
        probe=ReplayAudioProbe(chunks, clock=None),
        clock=clock,
    )
    await adapter.start(bus)
    ev = await asyncio.wait_for(sub.get(), timeout=2.0)
    await adapter.stop()

    assert ev.source == EventSource.AUDIO_VOICE
    assert "payment-gateway" in ev.content
    assert ev.metadata["privacy_sensitive"] is True
    assert ev.metadata["urgent"] is True
    assert ev.metadata["modality"] == "audio"
    assert "pcm_bytes" not in ev.metadata
    assert "raw_audio" not in ev.metadata
    assert adapter.audio_stats.frames_dropped_silence >= 25
    assert adapter.audio_stats.utterances_emitted == 1


@pytest.mark.asyncio
async def test_camera_vision_static_suppression_presence_and_smart_glasses() -> None:
    frames: list[VisionFrameSummary] = [
        # 20 calm static frames while present (dropped at 0 tokens)
        *[
            VisionFrameSummary(timestamp_ms=1_000 + i * 300, motion_ratio=0.005, person_present=True)
            for i in range(20)
        ],
        # Sudden approach spike
        VisionFrameSummary(timestamp_ms=8_000, motion_ratio=0.36, person_present=True),
        # Cooldown suppresses immediate repeat spike
        VisionFrameSummary(timestamp_ms=9_000, motion_ratio=0.40, person_present=True),
        # Smart-glasses first-person scene caption
        VisionFrameSummary(
            timestamp_ms=10_000,
            motion_ratio=0.12,
            hardware_kind="smart_glasses",
            glasses_caption="白板截止时间：15:00 客户评审",
        ),
        # User steps away long enough to cross away_debounce_ms=5_000
        VisionFrameSummary(timestamp_ms=12_000, motion_ratio=0.001, person_present=False),
        VisionFrameSummary(timestamp_ms=18_000, motion_ratio=0.001, person_present=False),
        # User returns to desk
        VisionFrameSummary(timestamp_ms=25_000, motion_ratio=0.18, person_present=True),
    ]

    clock = ManualClock(start_ms=1_000)
    bus = EventBus()
    sub = bus.subscribe()
    adapter = CameraVisionAdapter(
        config=CameraVisionConfig(
            motion_threshold=0.08,
            approach_threshold=0.28,
            away_debounce_ms=5_000,
            motion_cooldown_ms=10_000,
        ),
        probe=WearableGlassesReplayProbe(frames, step_ms=0, clock=None),
        clock=clock,
    )
    mgr = AdapterManager(bus, [adapter])
    await mgr.start_all()
    received: list[RawEvent] = []
    for _ in range(4):
        received.append(await asyncio.wait_for(sub.get(), timeout=2.0))
    await mgr.stop_all()

    kinds = [ev.metadata["event_kind"] for ev in received]
    assert kinds == ["motion_approach", "glasses_scene", "presence_away", "presence_returned"]
    assert all(ev.source == EventSource.CAMERA_VISION for ev in received)
    assert all(ev.metadata["privacy_sensitive"] is True for ev in received)
    assert adapter.vision_stats.frames_dropped_static >= 21


def test_multimodal_privacy_stripping_and_chat_rule_aliases() -> None:
    anonymizer = TraceAnonymizer()
    raw_ev = RawEvent(
        event_id="vis-001",
        timestamp_ms=5_000,
        source=EventSource.CAMERA_VISION,
        channel_id="camera-vision",
        sender="camera_diff",
        content="[摄像头视觉] 检测到有人靠近，联系 alice@corp.com",
        metadata={
            "modality": "vision",
            "hardware_kind": "camera",
            "motion_ratio": 0.35,
            "raw_frame": "BASE64_SHOULD_BE_STRIPPED",
            "pcm_bytes": "RAW_PCM_SHOULD_BE_STRIPPED",
            "screenshot_bytes": "RAW_SCREENSHOT_STRIPPED",
        },
    )
    clean = anonymizer.anonymize_event(raw_ev)
    assert "raw_frame" not in clean.metadata
    assert "pcm_bytes" not in clean.metadata
    assert "screenshot_bytes" not in clean.metadata
    assert clean.metadata["privacy_sensitive"] is True
    assert clean.metadata["motion_ratio"] == 0.35
    assert "alice@corp.com" not in clean.content

    # Natural-language Chat customization supports all new multimodal sources
    a_cam = parse_chat_rule_actions("静默摄像头 30 分钟")
    assert len(a_cam) == 1
    assert a_cam[0].rule_kind == RuleKind.MUTE_SOURCE
    assert a_cam[0].source == EventSource.CAMERA_VISION
    assert a_cam[0].ttl_minutes == 30

    a_mic = parse_chat_rule_actions("彻底屏蔽麦克风")
    assert len(a_mic) == 1
    assert a_mic[0].source == EventSource.AUDIO_VOICE
    assert a_mic[0].force_mute is True

    a_tel = parse_chat_rule_actions("静默系统遥测")
    assert len(a_tel) == 1
    assert a_tel[0].source == EventSource.DEVICE_TELEMETRY


@pytest.mark.asyncio
async def test_multimodal_demo_dataset_end_to_end_and_dashboard_presets() -> None:
    mm_path = REPO_ROOT / "datasets" / "multimodal_demo_v1.jsonl"
    assert mm_path.exists()
    events = load_jsonl_events(mm_path, validate_monotonic=True)
    assert len(events) == len(build_multimodal_demo_events())

    # Verify all 4 distinct modalities are represented in the demo trace
    sources = {ev.source for ev in events}
    assert EventSource.IM_GROUP in sources  # Office text
    assert EventSource.DEVICE_TELEMETRY in sources  # Host device telemetry
    assert EventSource.FOCUS_STATE in sources  # Host device focus
    assert EventSource.AUDIO_VOICE in sources  # External hardware audio
    assert EventSource.CAMERA_VISION in sources  # External hardware camera / smart glasses

    # Run full cascade runtime on the 4-modality stream (drive ManualClock while draining)
    clock = ManualClock(start_ms=0)
    provider = ThrottledSimProvider(clock=clock, ttft_ms=10.0, decode_tokens_per_sec=1000.0)
    rt = CoolBreezeRuntime(provider=provider, clock=clock, enable_sprint1=True)
    await rt.start()
    try:
        for ev in events:
            if ev.timestamp_ms > clock.now_ms():
                await clock.advance_to(ev.timestamp_ms)
            await rt.publish(ev)
            await asyncio.sleep(0)
        drain_task = asyncio.create_task(rt.drain_and_stop())
        for _ in range(120):
            if drain_task.done():
                break
            await clock.advance_by(1_000)
            await asyncio.sleep(0)
        await asyncio.wait_for(drain_task, timeout=5.0)
    finally:
        if rt.state.value != "stopped":
            await rt.drain_and_stop()

    assert not rt.errors
    assert rt.coalescer.stats.dropped_noise >= 40
    assert any(d.episode.source == EventSource.AUDIO_VOICE for d in rt.decisions)
    assert any(d.episode.source == EventSource.DEVICE_TELEMETRY for d in rt.decisions)

    # Verify Dashboard exposes `multimodal_demo_v1` and multimodal inject presets
    fastapi = pytest.importorskip("fastapi")
    del fastapi
    from fastapi.testclient import TestClient

    from cool_breeze.web import DashboardConfig, create_app

    app = create_app(DashboardConfig(mode="demo_replay", repo_root=REPO_ROOT, default_speedup=40.0))
    with TestClient(app) as client:
        sc_ids = {s["id"] for s in client.get("/api/scenarios").json()["scenarios"]}
        assert "multimodal_demo_v1" in sc_ids
        for preset in ("telemetry_spike", "voice_urgent", "glasses_vision"):
            resp = client.post("/api/inject", json={"preset": preset})
            assert resp.status_code == 200
            assert resp.json()["injected"] == 1
