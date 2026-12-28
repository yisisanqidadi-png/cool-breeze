"""Step 4 tests: unified `cool-breeze` CLI/daemon, recorder full-series summary, and probe."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cool_breeze import __version__
from cool_breeze.adapters import (
    AnonymizerConfig,
    TraceRecorder,
    TraceRecorderConfig,
    load_jsonl_events_resilient,
)
from cool_breeze.cli import build_parser, demo_main, main, run_daemon_session
from cool_breeze.core.bus import EventBus
from cool_breeze.core.schemas import EventSource, RawEvent


@pytest.mark.asyncio
async def test_trace_recorder_summary_json_consistent_across_restarts(tmp_path: Path) -> None:
    out_dir = tmp_path / "captures"

    # Session 1 writes 3 events
    bus1 = EventBus()
    rec1 = TraceRecorder(
        TraceRecorderConfig(
            output_dir=out_dir,
            file_prefix="cap",
            rotate_daily=False,
            anonymizer=AnonymizerConfig(salt="restart-salt"),
        )
    )
    await rec1.start(bus1)
    await bus1.publish(
        RawEvent(
            event_id="s1-1",
            timestamp_ms=10_000,
            source=EventSource.FOCUS_STATE,
            channel_id="desktop",
            sender="win_focus",
            content="deep_work",
            metadata={"focus_state": "deep_work"},
        )
    )
    await bus1.publish(
        RawEvent(
            event_id="s1-2",
            timestamp_ms=12_000,
            source=EventSource.WORKSPACE,
            channel_id="repo",
            sender="watchdog",
            content="modified src/main.py by user@corp.io",
        )
    )
    await bus1.publish(
        RawEvent(
            event_id="s1-3",
            timestamp_ms=15_000,
            source=EventSource.EMAIL,
            channel_id="hr",
            sender="hr@corp.io",
            content="confidential review",
            metadata={"privacy_sensitive": True},
        )
    )
    bus1.close()
    sum1_path = await rec1.stop()
    assert sum1_path is not None and sum1_path.exists()
    sum1 = json.loads(sum1_path.read_text(encoding="utf-8"))
    assert sum1["summary_scope"] == "full_series"
    assert sum1["events_recorded"] == 3
    assert sum1["privacy_sensitive_events"] == 1
    assert sum1["last_session"]["events_recorded"] == 3
    first_redactions = sum1["redactions_applied"]

    # Session 2 restarts against the SAME out_dir & file_prefix and appends 2 events
    bus2 = EventBus()
    rec2 = TraceRecorder(
        TraceRecorderConfig(
            output_dir=out_dir,
            file_prefix="cap",
            rotate_daily=False,
            anonymizer=AnonymizerConfig(salt="restart-salt"),
        )
    )
    await rec2.start(bus2)
    await bus2.publish(
        RawEvent(
            event_id="s2-1",
            timestamp_ms=25_000,
            source=EventSource.DEVICE_TELEMETRY,
            channel_id="host",
            sender="telemetry",
            content="CPU 45%, RAM 50%",
        )
    )
    await bus2.publish(
        RawEvent(
            event_id="s2-2",
            timestamp_ms=30_000,
            source=EventSource.IM_GROUP,
            channel_id="#team",
            sender="alice",
            content="contact 13800138000 for help",
        )
    )
    bus2.close()
    sum2_path = await rec2.stop()
    assert sum2_path == sum1_path
    sum2 = json.loads(sum2_path.read_text(encoding="utf-8"))

    trace_file = out_dir / "cap_session.jsonl"
    assert sum2["summary_scope"] == "full_series"
    assert sum2["events_recorded"] == 5
    assert sum2["bytes_written"] == trace_file.stat().st_size
    # s1-3 (explicit privacy_sensitive) + s2-2 (auto-tagged PII phone redaction)
    assert sum2["privacy_sensitive_events"] == 2
    assert sum2["first_timestamp_ms"] == 10_000
    assert sum2["last_timestamp_ms"] == 30_000
    assert sum2["duration_ms"] == 20_000
    assert sum2["by_source"] == {
        "focus_state": 1,
        "workspace": 1,
        "email": 1,
        "device_telemetry": 1,
        "im_group": 1,
    }
    assert sum2["redactions_applied"] >= first_redactions + 1
    assert sum2["last_session"]["events_recorded"] == 2
    assert sum2["files_created"] == ["cap_session.jsonl"]


def test_unified_cli_parser_and_version(capsys: pytest.CaptureFixture[str]) -> None:
    parser = build_parser()
    for cmd in ("run", "replay", "bench", "dashboard", "record", "probe"):
        ns = parser.parse_args([cmd])
        assert ns.command == cmd

    with pytest.raises(SystemExit) as exc_info:
        main(["--version"])
    assert exc_info.value.code == 0
    captured = capsys.readouterr()
    assert __version__ in captured.out


def test_cli_probe_and_record_merge(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    main(["probe", "--skip-llm"])
    probe_out = json.loads(capsys.readouterr().out)
    assert probe_out["version"] == __version__
    assert probe_out["telemetry"]["backend"]
    assert probe_out["neural_l1_probe"]["zero_igpu_contention"] is True
    assert probe_out["local_llm_probe"]["error"] == "skipped"

    f1 = tmp_path / "d1.jsonl"
    f2 = tmp_path / "d2.jsonl"
    merged = tmp_path / "merged.jsonl"
    e1 = RawEvent(
        event_id="m-1",
        timestamp_ms=100_000,
        source=EventSource.FOCUS_STATE,
        channel_id="desktop",
        sender="win_focus",
        content="idle",
        metadata={"focus_state": "idle"},
    )
    e2 = RawEvent(
        event_id="m-2",
        timestamp_ms=500_000,
        source=EventSource.WORKSPACE,
        channel_id="repo",
        sender="watch",
        content="saved a.py",
    )
    f1.write_text(e1.model_dump_json() + "\n", encoding="utf-8")
    f2.write_text(e2.model_dump_json() + "\n", encoding="utf-8")

    main(
        [
            "record",
            "--merge",
            str(f1),
            str(f2),
            "--rebase-out",
            str(merged),
            "--max-gap-ms",
            "10000",
        ]
    )
    rec_out = json.loads(capsys.readouterr().out)
    assert rec_out["total_events"] == 2
    assert rec_out["duration_ms"] == 10_000
    evs, skipped, clamped = load_jsonl_events_resilient(merged)
    assert len(evs) == 2 and skipped == 0 and clamped == 0


@pytest.mark.asyncio
async def test_cli_run_headless_daemon_with_sim_and_neural_fallback(tmp_path: Path) -> None:
    db_file = tmp_path / "daemon.db"
    parser = build_parser()
    args = parser.parse_args(
        [
            "run",
            "--sim",
            "--no-focus",
            "--no-workspace",
            "--webhook-port",
            "0",
            "--l1-backend",
            "neural",
            "--db",
            str(db_file),
            "--duration-sec",
            "0.15",
            "--quiet",
        ]
    )
    stats = await run_daemon_session(args)
    assert stats["provider"] == "sim-daemon-local"
    assert "neural" in stats["l1_backend"]
    assert stats["webhook_url"] is not None
    assert stats["errors"] == 0
    assert db_file.exists()


def test_cli_bench_and_legacy_demo_main(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    md_path = tmp_path / "s6_report.md"
    main(
        [
            "bench",
            "--suite",
            "v2",
            "--scenarios",
            "S6_multimodal_chat_rules",
            "--baselines",
            "B0_naive",
            "B3_cool_breeze",
            "--output-md",
            str(md_path),
        ]
    )
    _ = capsys.readouterr()
    assert md_path.exists()
    content = md_path.read_text(encoding="utf-8")
    assert "S6_multimodal_chat_rules" in content
    assert "B3 Cool Breeze" in content

    # Verify legacy `cool-breeze-demo` entrypoint backward compatibility
    mini = tmp_path / "mini.jsonl"
    events = [
        RawEvent(
            event_id="d-1",
            timestamp_ms=0,
            source=EventSource.FOCUS_STATE,
            channel_id="desktop",
            sender="win",
            content="idle",
            metadata={"focus_state": "idle"},
        ),
        RawEvent(
            event_id="d-2",
            timestamp_ms=1_000,
            source=EventSource.IM_GROUP,
            channel_id="#ops",
            sender="oncall-bot",
            content="【紧急】生产故障 503",
            metadata={"urgent": True, "ground_truth_action": "interrupt"},
        ),
        RawEvent(
            event_id="d-3",
            timestamp_ms=2_000,
            source=EventSource.FOREGROUND_CHAT,
            channel_id="foreground",
            sender="me",
            content="当前有什么告警？",
        ),
    ]
    mini.write_text("\n".join(e.model_dump_json() for e in events) + "\n", encoding="utf-8")
    demo_main(["--dataset", str(mini)])
    demo_out = capsys.readouterr().out
    assert "B0 Naive FIFO" in demo_out
    assert "B3-v0.2 (Full)" in demo_out


def test_cli_mcp_subcommand_parses_options(tmp_path: Path) -> None:
    parser = build_parser()
    db_file = tmp_path / "mcp.db"
    args = parser.parse_args(
        [
            "mcp",
            "--db",
            str(db_file),
            "--webhook-url",
            "http://127.0.0.1:8765/events",
            "--webhook-token",
            "local-secret",
        ]
    )
    assert args.command == "mcp"
    assert args.db == str(db_file)
    assert args.webhook_url == "http://127.0.0.1:8765/events"
    assert args.webhook_token == "local-secret"
    assert args.no_anonymize is False
