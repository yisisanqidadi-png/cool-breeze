"""Unit and end-to-end tests for Sprint 3 Step 1 read-only adapters & anonymized trace recorder."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from cool_breeze.adapters import (
    AdapterManager,
    AnonymizerConfig,
    ConsoleNotifierSink,
    FocusAdapterConfig,
    ForegroundSnapshot,
    LocalWebhookAdapter,
    TraceAnonymizer,
    TraceRecorder,
    TraceRecorderConfig,
    WebhookAdapterConfig,
    WindowsFocusAdapter,
    WorkspaceWatchAdapter,
    WorkspaceWatchConfig,
    classify_focus_snapshot,
    rebase_trace_timestamps,
    summarize_trace_file,
)
from cool_breeze.core import (
    DecisionRecord,
    EventBus,
    EventSource,
    FocusState,
    ManualClock,
    RawEvent,
    ReminderAction,
    ReplayConfig,
    load_jsonl_events,
    run_replay_benchmark,
)


def test_trace_anonymizer_scrubs_secrets_pii_and_preserves_stable_pseudonyms() -> None:
    anon = TraceAnonymizer(AnonymizerConfig(salt="unit-test-salt-123"))

    ev1 = RawEvent(
        event_id="e1",
        timestamp_ms=10_000,
        source=EventSource.EMAIL,
        channel_id="work-inbox",
        sender="alice@company.com",
        content=(
            "Reach bob@partner.io or 13812345678 from 10.24.8.19; "
            "key=sk-1234567890abcdef12345678, token=ghp_1234567890abcdefghij1234, "
            "url=https://admin:pass@internal.corp.io/deploy?secret=xyz "
            r"local=http://127.0.0.1:8080/v1 path=C:\Users\mxy15\secret\notes.md"
        ),
        metadata={
            "focus_state": "deep_work",
            "raw_window_title": "Private Bank Statement - Edge",
            "extra_note": "Contact alice@company.com",
        },
    )
    ev2 = RawEvent(
        event_id="e2",
        timestamp_ms=20_000,
        source=EventSource.IM_GROUP,
        channel_id="#ops",
        sender="alice@company.com",
        content="Follow-up from bob@partner.io on localhost http://127.0.0.1:8080/v1",
        metadata={"privacy_sensitive": False},
    )

    clean1 = anon.anonymize_event(ev1)
    clean2 = anon.anonymize_event(ev2)

    # Secrets, PII, raw user home paths, and raw window titles are completely scrubbed
    for forbidden in (
        "alice@company.com",
        "bob@partner.io",
        "13812345678",
        "10.24.8.19",
        "sk-1234567890abcdef12345678",
        "ghp_1234567890abcdefghij1234",
        "internal.corp.io",
        "pass",
        "mxy15",
        "Private Bank Statement",
    ):
        assert forbidden not in clean1.content
        assert forbidden not in json.dumps(clean1.metadata, ensure_ascii=False)

    assert "http://127.0.0.1:8080/v1" in clean1.content
    assert "[SECRET_REDACTED]" in clean1.content
    assert "[PHONE]" in clean1.content
    assert "[IP]" in clean1.content
    assert "<USER_HOME>" in clean1.content
    assert "raw_window_title" not in clean1.metadata
    assert clean1.metadata["focus_state"] == "deep_work"
    assert clean1.metadata["privacy_sensitive"] is True
    assert clean1.metadata["redacted"] is True

    # Deterministic salted pseudonym preserves cross-event sender & entity correlation
    assert clean1.sender == clean2.sender
    assert clean1.sender.startswith("sender-")
    assert anon.stats.events_processed == 2
    assert anon.stats.redactions_applied > 0


@pytest.mark.asyncio
async def test_windows_focus_adapter_classification_debounce_and_privacy_isolation() -> None:
    # Direct classification coverage
    cfg = FocusAdapterConfig(idle_threshold_ms=120_000, debounce_polls=2, fast_enter_meeting=True)
    assert classify_focus_snapshot(ForegroundSnapshot("Antigravity.exe", "cool-breeze", 500), config=cfg) == (
        FocusState.DEEP_WORK,
        "ide_or_editor",
        False,
    )
    # Meeting app stays IN_MEETING even if user hasn't touched mouse for 5 minutes!
    assert classify_focus_snapshot(ForegroundSnapshot("wemeetapp.exe", "周会", 300_000), config=cfg) == (
        FocusState.IN_MEETING,
        "meeting",
        False,
    )
    # Browser meeting tab detected in memory without ever persisting raw title
    assert classify_focus_snapshot(
        ForegroundSnapshot("chrome.exe", "Google Meet - Q1 Architecture Review", 10_000),
        config=cfg,
    ) == (FocusState.IN_MEETING, "meeting", False)
    # Communication app -> IDLE (available), NOT deep work, never scrapes IM content
    assert classify_focus_snapshot(ForegroundSnapshot("QQ.exe", "某群聊", 1_000), config=cfg) == (
        FocusState.IDLE,
        "communication",
        False,
    )
    # Banking/password manager title sets privacy_sensitive=True
    st_bank, cat_bank, sens_bank = classify_focus_snapshot(
        ForegroundSnapshot("msedge.exe", "招商银行 网银工资条查询", 1_000),
        config=cfg,
    )
    assert st_bank == FocusState.IDLE
    assert cat_bank == "browser"
    assert sens_bank is True

    # Hysteresis debounce + fast meeting entry over ManualClock
    snapshots = iter(
        [
            ForegroundSnapshot("Code.exe", "main.py", 1_000),          # initial -> DEEP_WORK
            ForegroundSnapshot("chrome.exe", "Docs", 500),             # 1-poll Alt-Tab flap (ignored!)
            ForegroundSnapshot("Code.exe", "main.py", 500),            # back to DEEP_WORK
            ForegroundSnapshot("QQ.exe", "好友聊天", 500),             # 1st IDLE poll (pending)
            ForegroundSnapshot("QQ.exe", "好友聊天", 500),             # 2nd IDLE poll -> commits IDLE!
            ForegroundSnapshot("msedge.exe", "腾讯会议 - 评审", 500),  # fast_enter_meeting -> 1 poll!
        ]
    )

    class SequenceProbe:
        def sample(self) -> ForegroundSnapshot:
            return next(snapshots)

    clock = ManualClock(start_ms=10_000)
    bus = EventBus()
    adapter = WindowsFocusAdapter(config=cfg, probe=SequenceProbe(), clock=clock)
    received: list[RawEvent] = []

    async with bus.subscribe() as sub:
        adapter._bus = bus  # direct poll_once verification
        for _ in range(6):
            await adapter.poll_once()
            await clock.advance_by(2_000)
        while (item := sub.get_nowait()) is not None:
            received.append(item)

    assert [e.metadata["focus_state"] for e in received] == ["deep_work", "idle", "in_meeting"]
    # Raw titles NEVER appear in emitted events!
    for ev in received:
        assert "好友聊天" not in ev.content
        assert "腾讯会议 - 评审" not in ev.content
        assert "window_title" not in ev.metadata


@pytest.mark.asyncio
async def test_workspace_watch_adapter_polling_ignores_excluded_masks_secrets_and_tracks_git(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "demo-repo"
    repo.mkdir()
    capture_dir = repo / "captures_out"
    capture_dir.mkdir()
    ignored_dir = repo / "__pycache__"
    ignored_dir.mkdir()

    # Fake lightweight .git structure (no subprocess needed!)
    git_dir = repo / ".git"
    (git_dir / "refs" / "heads").mkdir(parents=True)
    (git_dir / "logs").mkdir(parents=True)
    (git_dir / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (git_dir / "refs" / "heads" / "main").write_text("11111111111111111111\n", encoding="utf-8")
    (git_dir / "logs" / "HEAD").write_text("init\n", encoding="utf-8")

    (repo / "app.py").write_text("print('v1')\n", encoding="utf-8")

    clock = ManualClock(start_ms=1_000)
    bus = EventBus()
    adapter = WorkspaceWatchAdapter(
        config=WorkspaceWatchConfig(
            paths=[repo],
            exclude_paths=[capture_dir],
            poll_interval_ms=60_000,
            debounce_ms=1_000,
            prefer_watchdog=False,
            watch_git_state=True,
        ),
        clock=clock,
    )

    events: list[RawEvent] = []
    async with bus.subscribe() as sub:
        await adapter.start(bus)
        assert adapter.backend_name == "polling"

        # Noise / excluded files must produce ZERO events
        (capture_dir / "capture_self.jsonl").write_text("{}\n", encoding="utf-8")
        (ignored_dir / "mod.pyc").write_bytes(b"pyc")
        await clock.advance_by(1_500)
        assert await adapter.poll_once() == []

        # Create normal file + sensitive `.env` + modify existing file
        (repo / "feature.py").write_text("x = 1\n", encoding="utf-8")
        (repo / ".env").write_text("API_KEY=supersecret\n", encoding="utf-8")
        (repo / "app.py").write_text("print('v2 - longer')\n", encoding="utf-8")
        await clock.advance_by(1_500)
        batch1 = await adapter.poll_once()
        assert len(batch1) == 3

        # Immediate duplicate modification within debounce window is suppressed
        (repo / "app.py").write_text("print('v3 - debounce')\n", encoding="utf-8")
        await clock.advance_by(200)
        assert await adapter.poll_once() == []

        # Switch Git branch + delete feature.py
        (git_dir / "refs" / "heads" / "feat-s3").write_text("22222222222222222222\n", encoding="utf-8")
        (git_dir / "HEAD").write_text("ref: refs/heads/feat-s3\n", encoding="utf-8")
        (repo / "feature.py").unlink()
        await clock.advance_by(2_000)
        batch2 = await adapter.poll_once()
        assert any(e.metadata.get("git_event") == "branch_switched" for e in batch2)
        assert any(e.metadata.get("event_kind") == "deleted" for e in batch2)

        await adapter.stop()
        while (item := sub.get_nowait()) is not None:
            events.append(item)

    assert all("capture_self.jsonl" not in e.content for e in events)
    assert all("mod.pyc" not in e.content for e in events)
    env_events = [e for e in events if e.metadata.get("privacy_sensitive") is True]
    assert len(env_events) == 1
    assert ".env" not in env_events[0].content
    assert "API_KEY" not in env_events[0].content


@pytest.mark.asyncio
async def test_local_webhook_adapter_auth_validation_and_batch_ingest() -> None:
    with pytest.raises(ValueError, match="non-loopback"):
        LocalWebhookAdapter(WebhookAdapterConfig(host="0.0.0.0", port=0))

    clock = ManualClock(start_ms=5_000)
    bus = EventBus()
    adapter = LocalWebhookAdapter(
        WebhookAdapterConfig(
            host="127.0.0.1",
            port=0,
            auth_token="s3-secret-tok",
            max_body_bytes=2048,
        ),
        clock=clock,
    )

    async with bus.subscribe() as sub:
        await adapter.start(bus)
        assert adapter.bound_port is not None and adapter.bound_port > 0
        base_url = f"http://127.0.0.1:{adapter.bound_port}"

        async with httpx.AsyncClient(trust_env=False) as client:
            # Health check
            h = await client.get(f"{base_url}/health")
            assert h.status_code == 200
            assert h.json()["status"] == "ok"

            # Unauthorized POST rejected
            unauth = await client.post(
                f"{base_url}/events",
                json={"content": "hello"},
            )
            assert unauth.status_code == 401

            # Oversized payload rejected with 413
            big = await client.post(
                f"{base_url}/events",
                headers={"X-Cool-Breeze-Token": "s3-secret-tok"},
                content=json.dumps({"content": "x" * 3000}).encode(),
            )
            assert big.status_code == 413

            # Invalid source rejected with 400
            bad = await client.post(
                f"{base_url}/events",
                headers={"Authorization": "Bearer s3-secret-tok"},
                json={"source": "invalid_src", "content": "test"},
            )
            assert bad.status_code == 400

            # Valid batch POST accepted with 202
            ok = await client.post(
                f"{base_url}/events",
                headers={"Authorization": "Bearer s3-secret-tok"},
                json=[
                    {
                        "source": "webhook",
                        "channel_id": "github-ci",
                        "sender": "actions-bot",
                        "content": "CI失败: main branch unit test failed",
                        "metadata": {"build_status": "failed"},
                    },
                    {
                        "source": "fg_chat",
                        "channel_id": "foreground",
                        "sender": "me",
                        "content": "帮我总结一下今天的告警",
                    },
                ],
            )
            assert ok.status_code == 202
            assert ok.json()["accepted"] == 2

        await adapter.stop()
        received: list[RawEvent] = []
        while (item := sub.get_nowait()) is not None:
            received.append(item)

    assert len(received) == 2
    assert received[0].source == EventSource.WEBHOOK
    assert received[1].source == EventSource.FOREGROUND_CHAT


def _merge_jsonl_files(paths: list[Path], out_path: Path) -> None:
    lines: list[str] = []
    for fpath in paths:
        lines.extend(fpath.read_text(encoding="utf-8").splitlines())
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.mark.asyncio
async def test_trace_recorder_monotonicity_rotation_rebase_and_full_replay_integration(
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "captures"
    bus = EventBus()
    recorder = TraceRecorder(
        TraceRecorderConfig(
            output_dir=out_dir,
            file_prefix="day1",
            max_file_bytes=1200,
            rotate_daily=False,
            anonymizer=AnonymizerConfig(salt="replay-test-salt"),
        )
    )
    await recorder.start(bus)

    # Publish events spanning a simulated multi-hour gap + an out-of-order timestamp + PII
    base_epoch = 1_766_700_000_000
    events_in = [
        RawEvent(
            event_id="c-1",
            timestamp_ms=base_epoch,
            source=EventSource.FOCUS_STATE,
            channel_id="desktop",
            sender="win_focus",
            content="focus_state=deep_work | category=ide_or_editor | app=code.exe",
            metadata={"focus_state": "deep_work"},
        ),
        RawEvent(
            event_id="c-2",
            timestamp_ms=base_epoch + 3_000,
            source=EventSource.WORKSPACE,
            channel_id="repo:cool-breeze",
            sender="workspace_watch",
            content="[workspace:cool-breeze] file modified: src/app.py by alice@corp.io",
            metadata={"event_kind": "modified"},
        ),
        # Deliberately out-of-order timestamp (earlier than c-2) -> recorder MUST clamp monotonically!
        RawEvent(
            event_id="c-3",
            timestamp_ms=base_epoch + 1_000,
            source=EventSource.IM_GROUP,
            channel_id="#ops-alerts",
            sender="oncall-bot",
            content="@我 生产故障：网关 hk-node-01 503 报错，请联系 13900001111",
            metadata={"mention_me": True, "ground_truth_action": "interrupt"},
        ),
        # 4-hour overnight gap
        RawEvent(
            event_id="c-4",
            timestamp_ms=base_epoch + 14_400_000,
            source=EventSource.FOCUS_STATE,
            channel_id="desktop",
            sender="win_focus",
            content="focus_state=idle | category=desktop | app=explorer.exe",
            metadata={"focus_state": "idle"},
        ),
        RawEvent(
            event_id="c-5",
            timestamp_ms=base_epoch + 14_402_000,
            source=EventSource.FOREGROUND_CHAT,
            channel_id="foreground",
            sender="me",
            content="帮我总结一下刚才的告警",
        ),
    ]
    for ev in events_in:
        await bus.publish(ev)

    bus.close()
    summary_path = await recorder.stop()

    assert summary_path is not None and summary_path.exists()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["events_recorded"] == 5
    assert summary["privacy_sensitive_events"] >= 1
    # Relative filenames only in shareable summary (no absolute local paths!)
    assert all(not Path(name).is_absolute() for name in summary["files_created"])
    assert len(recorder.created_file_paths) >= 2  # rotation triggered!

    # Merge rotated parts into one trace, verify monotonicity & scrub, then rebase + replay!
    combined_path = tmp_path / "combined.jsonl"
    _merge_jsonl_files(recorder.created_file_paths, combined_path)

    loaded = load_jsonl_events(combined_path, validate_monotonic=True)
    assert len(loaded) == 5
    assert all("alice@corp.io" not in e.content for e in loaded)
    assert all("13900001111" not in e.content for e in loaded)
    assert loaded[2].timestamp_ms == loaded[1].timestamp_ms  # clamped monotonically

    rebased_path = tmp_path / "rebased.jsonl"
    rebased = rebase_trace_timestamps(combined_path, rebased_path, max_gap_ms=10_000)
    assert rebased[0].timestamp_ms == 0
    assert rebased[-1].timestamp_ms <= 20_000  # 4-hour gap compressed cleanly to <=10s!

    stats = summarize_trace_file(rebased_path)
    assert stats["total_events"] == 5
    assert stats["privacy_sensitive_events"] >= 1

    # End-to-end verification: rebased real-world trace replays cleanly through CoolBreezeRuntime!
    replay_events = load_jsonl_events(rebased_path, validate_monotonic=True)
    replay_summary = await run_replay_benchmark(
        replay_events, mode="full_cascade", config=ReplayConfig()
    )
    assert replay_summary.total_raw_events == 5
    assert replay_summary.p0_served == 1
    assert replay_summary.gt_urgent_served == 1


@pytest.mark.asyncio
async def test_adapter_manager_rollback_on_partial_failure_and_console_sink() -> None:
    bus = EventBus()
    started_log: list[str] = []
    stopped_log: list[str] = []

    class GoodAdapter:
        name = "good"
        source = EventSource.WORKSPACE
        is_running = False

        async def start(self, b: EventBus) -> None:
            self.is_running = True
            started_log.append(self.name)

        async def stop(self) -> None:
            self.is_running = False
            stopped_log.append(self.name)

    class FailingAdapter:
        name = "bad"
        source = EventSource.WEBHOOK
        is_running = False

        async def start(self, b: EventBus) -> None:
            raise RuntimeError("bind failed")

        async def stop(self) -> None:
            stopped_log.append(self.name)

    mgr = AdapterManager(bus)
    mgr.add(GoodAdapter())
    with pytest.raises(ValueError, match="Duplicate"):
        mgr.add(GoodAdapter())
    mgr.add(FailingAdapter())

    with pytest.raises(RuntimeError, match="bind failed"):
        await mgr.start_all()

    # Already-started `good` adapter must be rolled back cleanly
    assert started_log == ["good"]
    assert stopped_log == ["good"]

    sink = ConsoleNotifierSink()
    dec = DecisionRecord(
        episode_id="ep-1",
        action=ReminderAction.INTERRUPT,
        urgency=5,
        title="Outage",
        summary="Gateway 503",
    )
    await sink.deliver_decision(dec)
    assert len(sink.delivered_decisions) == 1


@pytest.mark.asyncio
async def test_codex_sprint3_step1_privacy_chinese_quoted_nested_url_and_repo_pseudonym() -> None:
    """Codex S3-1 P1/P2: Chinese-adjacent PII, quoted secrets, nested metadata, malformed URL, repo pseudonym."""
    anon = TraceAnonymizer(
        AnonymizerConfig(salt="codex-s3-salt", pseudonymize_repo_names=True)
    )

    ev = RawEvent(
        event_id="alice@company.com",
        timestamp_ms=10_000,
        source=EventSource.WEBHOOK,
        channel_id="repo:secret-proj",
        sender="webhook",
        content=(
            '联系alice@example.com或查看10.1.2.3服务，'
            'password="plain-example" {"api_key": "tok-super-99"} '
            "bad=https://[broken [workspace:secret-proj] [git:secret-proj]"
        ),
        metadata={
            "password": "plain-example",
            "state": "alice@example.com",
            "repo": "secret-proj",
            "extra": {"window_title": "Private Title", "nested_token": "xyz987654"},
            "_caller_event_id": True,
        },
    )
    clean = anon.anonymize_event(ev)
    dumped = clean.model_dump_json()

    for forbidden in (
        "alice@company.com",
        "alice@example.com",
        "10.1.2.3",
        "plain-example",
        "tok-super-99",
        "Private Title",
        "xyz987654",
        "secret-proj",
        "https://[broken",
    ):
        assert forbidden not in dumped

    assert clean.event_id.startswith("evt-")
    assert "[MALFORMED_URL_REDACTED]" in clean.content
    assert clean.metadata["privacy_sensitive"] is True
    assert clean.metadata["password"] == "[REDACTED]"
    assert "window_title" not in clean.metadata["extra"]
    assert clean.metadata["extra"]["nested_token"] == "[REDACTED]"
    # Consistent repo pseudonym across metadata, channel_id, and content tags
    repo_p = clean.metadata["repo"]
    assert repo_p.startswith("repo-")
    assert clean.channel_id == f"repo:{repo_p}"
    assert f"[workspace:{repo_p}]" in clean.content
    assert f"[git:{repo_p}]" in clean.content


@pytest.mark.asyncio
async def test_codex_sprint3_step1_webhook_ts_bounds_unique_ids_and_recorder_resume(
    tmp_path: Path,
) -> None:
    """Codex S3-1 P1/P2: bound webhook timestamps atomically, unique session IDs, resume latest part."""
    clock = ManualClock(start_ms=1_766_700_000_000)
    bus = EventBus()
    wh1 = LocalWebhookAdapter(WebhookAdapterConfig(host="127.0.0.1", port=0), clock=clock)
    wh2 = LocalWebhookAdapter(WebhookAdapterConfig(host="127.0.0.1", port=0), clock=clock)

    async with bus.subscribe() as sub:
        await wh1.start(bus)
        await wh2.start(bus)
        async with httpx.AsyncClient(trust_env=False) as client:
            u1 = f"http://127.0.0.1:{wh1.bound_port}"
            u2 = f"http://127.0.0.1:{wh2.bound_port}"

            # Microsecond timestamp (1000x too large) rejected with 400 and does NOT poison clock!
            bad_batch = await client.post(
                f"{u1}/events",
                json=[
                    {"content": "ok item", "timestamp_ms": 1_766_700_010_000},
                    {"content": "microsecond item", "timestamp_ms": 1_766_700_010_000_000},
                ],
            )
            assert bad_batch.status_code == 400
            assert wh1._last_ts_ms == 0  # batch rollback kept watermark clean!

            # Restarted / distinct sessions generate globally distinct IDs
            r1 = await client.post(f"{u1}/events", json={"content": "session one"})
            r2 = await client.post(f"{u2}/events", json={"content": "session two"})
            assert r1.status_code == 202 and r2.status_code == 202
            id1 = r1.json()["event_ids"][0]
            id2 = r2.json()["event_ids"][0]
            assert id1 != id2
        await wh1.stop()
        await wh2.stop()
        _ = [sub.get_nowait(), sub.get_nowait()]

    # Recorder restart resumes from latest chronological part (`_part01`) and never backfills part0
    out_dir = tmp_path / "resume_cap"
    bus_a = EventBus()
    rec_a = TraceRecorder(
        TraceRecorderConfig(
            output_dir=out_dir,
            file_prefix="res",
            max_file_bytes=1024,
            rotate_daily=False,
        )
    )
    await rec_a.start(bus_a)
    # Write 4 medium events to force rotation into `_part01.jsonl`
    for i in range(4):
        await bus_a.publish(
            RawEvent(
                event_id=f"ra-{i}",
                timestamp_ms=10_000 + i * 1_000,
                source=EventSource.WORKSPACE,
                channel_id="repo:demo",
                sender="workspace_watch",
                content=f"payload-{i} " + ("a" * 240),
            )
        )
    bus_a.close()
    await rec_a.stop()
    assert len(rec_a.created_file_paths) >= 2
    part0_size_before = (out_dir / "res_session.jsonl").stat().st_size

    # Restart recorder with a tiny event having an earlier timestamp -> MUST append to latest part
    # AND clamp timestamp monotonically (never backfilling part0)!
    bus_b = EventBus()
    rec_b = TraceRecorder(
        TraceRecorderConfig(
            output_dir=out_dir,
            file_prefix="res",
            max_file_bytes=1024,
            rotate_daily=False,
        )
    )
    await rec_b.start(bus_b)
    await bus_b.publish(
        RawEvent(
            event_id="rb-0",
            timestamp_ms=5_000,
            source=EventSource.WORKSPACE,
            channel_id="repo:demo",
            sender="workspace_watch",
            content="tiny resumed event",
        )
    )
    bus_b.close()
    await rec_b.stop()
    assert (out_dir / "res_session.jsonl").stat().st_size == part0_size_before
    # Concatenating all parts in order MUST satisfy monotonic validation!
    all_parts = sorted(out_dir.glob("res_session*.jsonl"))
    merged = tmp_path / "merged_resumed.jsonl"
    _merge_jsonl_files(all_parts, merged)
    reloaded = load_jsonl_events(merged, validate_monotonic=True)
    assert len(reloaded) == 5
    assert reloaded[-1].timestamp_ms >= reloaded[-2].timestamp_ms


@pytest.mark.asyncio
async def test_codex_sprint3_step1_hierarchical_git_branch_and_truncated_scan_safety(
    tmp_path: Path,
) -> None:
    """Codex S3-1 P2: preserve hierarchical Git branches (`feature/login` vs `fix/login`) and avoid false deletions on truncated scan."""
    repo = tmp_path / "hier-repo"
    repo.mkdir()
    git_dir = repo / ".git"
    (git_dir / "refs" / "heads" / "feature").mkdir(parents=True)
    (git_dir / "refs" / "heads" / "fix").mkdir(parents=True)
    (git_dir / "logs").mkdir(parents=True)
    (git_dir / "HEAD").write_text("ref: refs/heads/feature/login\n", encoding="utf-8")
    (git_dir / "refs" / "heads" / "feature" / "login").write_text("aaaa1111\n", encoding="utf-8")
    (git_dir / "refs" / "heads" / "fix" / "login").write_text("bbbb2222\n", encoding="utf-8")
    (git_dir / "logs" / "HEAD").write_text("init\n", encoding="utf-8")

    # Create 105 files exceeding max_files_per_root=100
    for idx in range(105):
        (repo / f"f_{idx:03d}.py").write_text(f"v={idx}\n", encoding="utf-8")

    clock = ManualClock(start_ms=1_000)
    bus = EventBus()
    adapter = WorkspaceWatchAdapter(
        config=WorkspaceWatchConfig(
            paths=[repo],
            poll_interval_ms=60_000,
            debounce_ms=0,
            max_files_per_root=100,
            prefer_watchdog=False,
            watch_git_state=True,
        ),
        clock=clock,
    )
    await adapter.start(bus)
    assert adapter._snapshot_truncated[repo.resolve()] is True

    # Switch feature/login -> fix/login AND add a new file sorting early (`000_new.py`)
    (git_dir / "HEAD").write_text("ref: refs/heads/fix/login\n", encoding="utf-8")
    (repo / "000_new.py").write_text("new=1\n", encoding="utf-8")
    await clock.advance_by(2_000)
    emitted = await adapter.poll_once()
    await adapter.stop()

    git_events = [e for e in emitted if e.metadata.get("git_event") == "branch_switched"]
    assert len(git_events) == 1
    assert git_events[0].metadata["branch"] == "fix/login"
    assert "feature/login -> fix/login" in git_events[0].content

    # Must NOT emit any false deletion for existing files pushed past the 100-file cap!
    assert all(e.metadata.get("event_kind") != "deleted" for e in emitted)

