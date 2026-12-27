"""Live read-only Windows self-use signal recorder (Sprint 3 Step 1).

Captures real-world local workflow signals (Windows foreground focus state,
workspace/Git activity, and optional loopback webhook ingress) into anonymized,
monotonic JSONL traces ready for BreezeBench replay and 2B-Lite L1 calibration.

Zero IM client scraping or GUI hooking: strictly read-only OS focus category,
filesystem metadata, and opt-in loopback webhook ingress.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cool_breeze.adapters import (  # noqa: E402
    AdapterManager,
    AnonymizerConfig,
    AudioVoiceAdapter,
    AudioVoiceConfig,
    CameraVisionAdapter,
    CameraVisionConfig,
    FocusAdapterConfig,
    LocalWebhookAdapter,
    SystemTelemetryAdapter,
    SystemTelemetryConfig,
    TraceAnonymizer,
    TraceRecorder,
    TraceRecorderConfig,
    WebhookAdapterConfig,
    WindowsFocusAdapter,
    WorkspaceWatchAdapter,
    WorkspaceWatchConfig,
    rebase_trace_timestamps,
    summarize_trace_file,
)
from cool_breeze.core import Clock, EventBus, RealClock  # noqa: E402
from cool_breeze.funnel import L0Coalescer, L1Scorer  # noqa: E402


async def _run_l0_l1_preview(
    bus: EventBus,
    *,
    clock: Clock,
    anonymizer_cfg: AnonymizerConfig,
) -> None:
    """Optional zero-GPU CPU preview of L0+L1 cascade decisions with redaction & idle flush."""
    preview_anon = TraceAnonymizer(anonymizer_cfg)
    l1 = L1Scorer()
    l0 = L0Coalescer(early_urgent_check=l1.is_subtle_urgent_event)

    def _score_and_print(episodes: list) -> None:
        for ep in episodes:
            res = l1.score(ep)
            verdict = (
                f"DROP({res.dropped_reason})"
                if not res.should_escalate
                else f"PASS({res.episode.priority.name})"
            )
            first_line = ep.merged_text.splitlines()[0][:80] if ep.merged_text else ""
            print(
                f"[LIVE][L1] {verdict} score={res.score:.2f} "
                f"({res.scoring_ms:.2f}ms) | {ep.source.value}:{ep.channel_id} | {first_line}"
            )

    async with bus.subscribe(maxsize=1024) as sub:
        while True:
            deadline_ms = l0.next_flush_deadline_ms()
            wait_sec: float | None = None
            if deadline_ms is not None:
                wait_sec = max(0.05, (deadline_ms - clock.now_ms()) / 1000.0)
            try:
                ev = (
                    await asyncio.wait_for(sub.get(), timeout=wait_sec)
                    if wait_sec is not None
                    else await sub.get()
                )
            except TimeoutError:
                _score_and_print(l0.flush_due(clock.now_ms()))
                continue
            except StopAsyncIteration:
                _score_and_print(l0.flush_all())
                break

            safe_ev = preview_anon.anonymize_event(ev)
            if safe_ev.source.value == "focus_state":
                print(
                    f"[LIVE][FOCUS] state={safe_ev.metadata.get('focus_state')} "
                    f"cat={safe_ev.metadata.get('app_category')} app={safe_ev.metadata.get('app_process')}"
                )
                l0.ingest(safe_ev)
                continue
            emitted = l0.ingest(safe_ev)
            if not emitted:
                print(
                    f"[LIVE][L0-BUF] {safe_ev.source.value}:{safe_ev.channel_id} -> "
                    f"{safe_ev.content[:90]}"
                )
            else:
                _score_and_print(emitted)
            due = l0.flush_due(clock.now_ms())
            if due:
                _score_and_print(due)


async def _run_capture(args: argparse.Namespace) -> None:
    out_dir: Path = args.out_dir.resolve()
    watch_paths: list[Path] = [p.resolve() for p in (args.watch or [REPO_ROOT])]

    bus = EventBus(default_maxsize=4096)
    clock = RealClock()

    anonymizer_cfg = AnonymizerConfig(
        enabled=not args.no_anonymize,
        salt=args.salt if args.salt else AnonymizerConfig().salt,
    )
    recorder = TraceRecorder(
        TraceRecorderConfig(
            output_dir=out_dir,
            file_prefix=args.prefix,
            anonymizer=anonymizer_cfg,
        )
    )
    manager = AdapterManager(bus)

    if not args.no_focus:
        manager.add(
            WindowsFocusAdapter(
                config=FocusAdapterConfig(
                    poll_interval_ms=args.focus_poll_ms,
                    idle_threshold_ms=args.idle_threshold_ms,
                    debounce_polls=args.focus_debounce,
                    emit_category_changes=args.emit_category_changes,
                ),
                clock=clock,
            )
        )

    if not args.no_workspace:
        manager.add(
            WorkspaceWatchAdapter(
                config=WorkspaceWatchConfig(
                    paths=watch_paths,
                    exclude_paths=[out_dir],
                    poll_interval_ms=args.watch_poll_ms,
                    debounce_ms=args.watch_debounce_ms,
                ),
                clock=clock,
            )
        )

    webhook_adapter: LocalWebhookAdapter | None = None
    if args.webhook_port is not None:
        webhook_adapter = LocalWebhookAdapter(
            config=WebhookAdapterConfig(
                host="127.0.0.1",
                port=args.webhook_port,
                auth_token=args.webhook_token,
            ),
            clock=clock,
        )
        manager.add(webhook_adapter)

    if args.telemetry:
        manager.add(SystemTelemetryAdapter(config=SystemTelemetryConfig(), clock=clock))
    if args.audio:
        manager.add(AudioVoiceAdapter(config=AudioVoiceConfig(), clock=clock))
    if args.camera:
        manager.add(CameraVisionAdapter(config=CameraVisionConfig(), clock=clock))

    preview_task: asyncio.Task[None] | None = None
    if args.preview_l0_l1:
        preview_task = asyncio.create_task(
            _run_l0_l1_preview(bus, clock=clock, anonymizer_cfg=anonymizer_cfg),
            name="live-l0-l1-preview",
        )

    await recorder.start(bus)
    await manager.start_all()

    print("=" * 78)
    print("Cool Breeze — Read-Only Live Signal Recorder (Sprint 3 Step 1)")
    print(f"  Output Dir     : {out_dir}")
    print(f"  Anonymizer     : {'ENABLED (PII/secrets scrubbed)' if anonymizer_cfg.enabled else 'DISABLED'}")
    print(f"  Watched Roots  : {', '.join(str(p) for p in watch_paths) if not args.no_workspace else '(disabled)'}")
    print(f"  Focus Adapter  : {'Windows Win32 (read-only, no raw titles)' if not args.no_focus else '(disabled)'}")
    if webhook_adapter is not None:
        print(f"  Webhook Ingress: http://127.0.0.1:{webhook_adapter.bound_port}/events")
    if args.duration_sec is not None:
        print(f"  Capture Window : {args.duration_sec:.1f}s (auto-stop)")
    else:
        print("  Press Ctrl+C to stop recording and write session summary.")
    print("=" * 78)

    try:
        if args.duration_sec is not None:
            await asyncio.sleep(args.duration_sec)
        else:
            stop_ev = asyncio.Event()
            await stop_ev.wait()
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        await manager.stop_all()
        bus.close()
        summary_path = await recorder.stop()
        if preview_task is not None:
            with contextlib.suppress(asyncio.CancelledError):
                await preview_task

    print("\n[capture stopped]")
    print(json.dumps(recorder.stats.to_dict(), indent=2, ensure_ascii=False))
    if summary_path is not None:
        print(f"[summary saved] {summary_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Record real-world anonymized local workflow traces for Cool Breeze."
    )
    parser.add_argument(
        "--watch",
        type=Path,
        action="append",
        default=None,
        help="Workspace directory to monitor (repeatable; defaults to repo root).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "data" / "captures",
        help="Output directory for anonymized JSONL traces (ignored by git & watcher).",
    )
    parser.add_argument("--prefix", default="capture", help="Trace filename prefix.")
    parser.add_argument("--duration-sec", type=float, default=None, help="Auto-stop after N seconds.")
    parser.add_argument("--no-focus", action="store_true", help="Disable Windows foreground focus adapter.")
    parser.add_argument("--no-workspace", action="store_true", help="Disable workspace/Git watcher.")
    parser.add_argument("--focus-poll-ms", type=int, default=2000, help="Focus poll interval (ms).")
    parser.add_argument("--idle-threshold-ms", type=int, default=120000, help="OS idle threshold (ms).")
    parser.add_argument("--focus-debounce", type=int, default=2, help="Consecutive polls before state switch.")
    parser.add_argument(
        "--emit-category-changes",
        action="store_true",
        help="Also emit focus events when foreground app category changes within same FocusState.",
    )
    parser.add_argument("--watch-poll-ms", type=int, default=1500, help="Workspace poll interval (ms).")
    parser.add_argument("--watch-debounce-ms", type=int, default=1500, help="File change debounce (ms).")
    parser.add_argument(
        "--webhook-port",
        type=int,
        default=None,
        help="Optional loopback HTTP port (e.g. 8765) for POST /events ingress.",
    )
    parser.add_argument("--telemetry", action="store_true", help="Enable host CPU/RAM/battery telemetry adapter.")
    parser.add_argument("--audio", action="store_true", help="Enable live microphone VAD adapter (requires [multimodal]).")
    parser.add_argument("--camera", action="store_true", help="Enable live camera frame-diff adapter (requires [multimodal]).")
    parser.add_argument("--webhook-token", default=None, help="Optional shared secret token for webhook.")
    parser.add_argument("--salt", default=None, help="Optional deterministic anonymization salt.")
    parser.add_argument(
        "--no-anonymize",
        action="store_true",
        help="Disable PII/secret redaction (NOT recommended for shareable datasets).",
    )
    parser.add_argument(
        "--preview-l0-l1",
        action="store_true",
        help="Print live CPU-only L0+L1 cascade triage preview while recording.",
    )
    parser.add_argument(
        "--rebase",
        type=Path,
        default=None,
        help="Rebase an existing captured JSONL file to t=0 for replay instead of live recording.",
    )
    parser.add_argument(
        "--rebase-out",
        type=Path,
        default=None,
        help="Output path for --rebase (required with --rebase).",
    )
    parser.add_argument(
        "--max-gap-ms",
        type=int,
        default=None,
        help="Optional max idle gap cap (ms) when rebasing multi-day captures.",
    )
    parser.add_argument(
        "--summarize",
        type=Path,
        default=None,
        help="Print descriptive statistics for an existing JSONL trace file and exit.",
    )
    args = parser.parse_args()

    if args.summarize is not None:
        if not args.summarize.exists():
            raise SystemExit(f"Trace file not found: {args.summarize}")
        print(json.dumps(summarize_trace_file(args.summarize), indent=2, ensure_ascii=False))
        return

    if args.rebase is not None:
        if not args.rebase.exists():
            raise SystemExit(f"Input trace file not found: {args.rebase}")
        if args.rebase_out is None:
            raise SystemExit("--rebase-out is required when using --rebase")
        rebased = rebase_trace_timestamps(args.rebase, args.rebase_out, max_gap_ms=args.max_gap_ms)
        print(
            f"[rebased] {len(rebased)} events written to {args.rebase_out} "
            f"(duration_ms={rebased[-1].timestamp_ms if rebased else 0})"
        )
        return

    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(_run_capture(args))


if __name__ == "__main__":
    main()
