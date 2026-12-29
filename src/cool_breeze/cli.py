"""Unified `cool-breeze` CLI & headless daemon entrypoint (v0.5.0).

Subcommands:
  - `cool-breeze run`       : Headless local event-driven Personal Agent daemon (live or --sim)
  - `cool-breeze replay`    : 4-way matched-cohort replay benchmark comparison (`cool-breeze-demo`)
  - `cool-breeze bench`     : BreezeBench-v1 (S1-S5) / v2 (S1-S7 + neural + real-capture) runner
  - `cool-breeze dashboard` : Dual-mode FastAPI + WebSocket preemption Gantt dashboard
  - `cool-breeze record`    : Read-only anonymized trace recorder & resilient multi-day merge/rebase
  - `cool-breeze probe`     : Hardware, multimodal, Intel NPU/ONNX & local LLM endpoint readiness probe
  - `cool-breeze mcp`       : Standard MCP JSON-RPC 2.0 stdio server for external Agent bridging
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import importlib.util
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx

from cool_breeze import __version__
from cool_breeze.adapters import (
    AcousticOnlyTranscriber,
    AdapterManager,
    AnonymizerConfig,
    AudioVoiceAdapter,
    CameraVisionAdapter,
    ConsoleNotifierSink,
    FasterWhisperTranscriber,
    LocalWebhookAdapter,
    OpenCVCameraProbe,
    SystemTelemetryAdapter,
    TraceRecorder,
    TraceRecorderConfig,
    WindowsFocusAdapter,
    WorkspaceWatchAdapter,
    merge_and_rebase_traces,
    rebase_trace_timestamps,
    summarize_trace_file,
)
from cool_breeze.adapters.audio_voice import AudioTranscriber
from cool_breeze.adapters.system_telemetry import NativeTelemetryProbe
from cool_breeze.adapters.webhook_ingress import WebhookAdapterConfig
from cool_breeze.adapters.win_focus import FocusAdapterConfig
from cool_breeze.adapters.workspace_watch import WorkspaceWatchConfig
from cool_breeze.core.clock import RealClock
from cool_breeze.core.config import (
    LiveConfig,
    load_live_config,
    resolve_default_config_path,
)
from cool_breeze.core.runtime import (
    CoolBreezeRuntime,
    ReplayConfig,
    ReplaySummary,
    load_jsonl_events,
    load_replay_config,
    run_replay_benchmark,
)
from cool_breeze.core.schemas import EventSource, FocusState, RawEvent
from cool_breeze.eval import (
    DEFAULT_BASELINES,
    DEFAULT_SCENARIOS,
    V2_SCENARIOS,
    BaselineId,
    ScenarioId,
    build_all_scenarios,
    evaluate_real_capture_trace,
    format_neural_ablation_markdown,
    format_real_capture_markdown,
    format_suite_markdown,
    run_breezebench_suite,
    save_breezebench_suite,
    save_suite_report,
)
from cool_breeze.funnel.l1_scorer import BilingualLexicalBackend, EmbeddingBackend
from cool_breeze.funnel.neural_backend import (
    NeuralEmbeddingBackend,
    NeuralEmbeddingConfig,
    probe_npu_capabilities,
)
from cool_breeze.llm.base import LLMProvider
from cool_breeze.llm.openai_compat import OpenAICompatConfig, OpenAICompatProvider
from cool_breeze.llm.sim_provider import ThrottledSimProvider
from cool_breeze.mcp_server import CoolBreezeMCPServer, MCPServerConfig


def _format_signed_pct_delta(baseline: float, current: float) -> str:
    """Return signed percentage delta (e.g. '-82.0%', '+12.1%') or 'N/A' when baseline == 0."""
    if baseline <= 0:
        return "N/A"
    pct = ((current - baseline) / baseline) * 100.0
    if abs(pct) < 0.05:
        return "0.0%"
    return f"{pct:+.1f}%"


def _format_speedup(baseline_ms: float, current_ms: float, count: int) -> str:
    if count == 0 or baseline_ms <= 0 or current_ms <= 0:
        return "N/A"
    return f"{baseline_ms / current_ms:.1f}x faster"


def _format_ms(value: float, count: int) -> str:
    if count == 0:
        return "N/A"
    return f"{value:,.1f} ms"


def format_comparison_table(
    naive: ReplaySummary,
    no_preempt: ReplaySummary,
    breeze_v01: ReplaySummary,
    full_v02: ReplaySummary | None = None,
    *,
    config: ReplayConfig | None = None,
) -> str:
    """Format side-by-side 3-way or 4-way matched-cohort comparison."""
    cfg = config or ReplayConfig()
    focus = full_v02 if full_v02 is not None else breeze_v01

    p0_vs_naive = _format_speedup(naive.p0_p95_ms, focus.p0_p95_ms, focus.p0_served)
    p0_vs_nopreempt = _format_speedup(no_preempt.p0_p95_ms, focus.p0_p95_ms, focus.p0_served)
    gt_vs_naive = _format_speedup(
        naive.gt_urgent_p95_ms, focus.gt_urgent_p95_ms, focus.gt_urgent_served
    )
    token_delta = _format_signed_pct_delta(naive.total_tokens, focus.total_tokens)
    call_delta = _format_signed_pct_delta(naive.llm_calls_started, focus.llm_calls_started)

    summaries = [naive, no_preempt, breeze_v01]
    col_names = ["B0 Naive FIFO", "B2 No-Preempt", "B3-v0.1 (L0)"]
    if full_v02 is not None:
        summaries.append(full_v02)
        col_names.append("B3-v0.2 (Full)")

    rows: list[tuple[str, list[str], str]] = [
        (
            "Raw Events Ingested",
            [f"{s.total_raw_events}" for s in summaries],
            "Identical trace",
        ),
        (
            "L0 Dropped (Noise/Dup)",
            [
                "0" if i == 0 else f"{s.l0_dropped_noise}/{s.l0_dropped_duplicates}"
                for i, s in enumerate(summaries)
            ],
            "Pure CPU 0-Token",
        ),
        (
            "L1 Dropped / Promoted",
            [f"{s.l1_dropped}/{s.l1_promoted}" for s in summaries],
            "CPU semantic filter + subtle boost",
        ),
        (
            "LLM Calls Started",
            [f"{s.llm_calls_started}" for s in summaries],
            f"{call_delta} ({focus.compression_ratio:.1f}x)",
        ),
        (
            "Total Tokens (All Attempts)",
            [f"{s.total_tokens:,}" for s in summaries],
            f"{token_delta} vs B0",
        ),
        (
            "Cancelled / Wasted Tokens",
            [f"{s.wasted_tokens_from_cancelled:,}" for s in summaries],
            "Transparent preemption cost",
        ),
        (
            f"P0 Foreground P50 ({focus.p0_served}/{focus.p0_total})",
            [_format_ms(s.p0_p50_ms, s.p0_served) for s in summaries],
            _format_speedup(naive.p0_p50_ms, focus.p0_p50_ms, focus.p0_served),
        ),
        (
            f"P0 Foreground P95 ({focus.p0_served}/{focus.p0_total})",
            [_format_ms(s.p0_p95_ms, s.p0_served) for s in summaries],
            f"{p0_vs_naive} vs B0 | {p0_vs_nopreempt} vs B2",
        ),
        (
            f"GT Urgent P95 ({focus.gt_urgent_served}/{focus.gt_urgent_total}, miss={focus.gt_urgent_missed})",
            [_format_ms(s.gt_urgent_p95_ms, s.gt_urgent_served) for s in summaries],
            f"{gt_vs_naive} (all GT, incl. subtle)",
        ),
        (
            "L0+L1 P1 Lane P95 (count)",
            [
                "N/A"
                if i == 0
                else f"{_format_ms(s.p1_lane_p95_ms, s.p1_lane_count)} ({s.p1_lane_count})"
                for i, s in enumerate(summaries)
            ],
            "Hard-rule + L1 semantic fast-track",
        ),
        (
            "L2 Actions (Int/Def/Sil)",
            [
                "-"
                if s.l2_interrupts + s.l2_deferred + s.l2_silent == 0
                else f"{s.l2_interrupts}/{s.l2_deferred}/{s.l2_silent}"
                for s in summaries
            ],
            "Focus + cooldown etiquette",
        ),
        (
            "Cooperative Preemptions",
            [f"{s.preemptions}" for s in summaries],
            "Simulated stream cancel",
        ),
        (
            "Max Observed Concurrency",
            [f"{s.max_observed_concurrency}" for s in summaries],
            f"Configured slots={focus.max_concurrency_configured}",
        ),
    ]

    width = 36 + 17 * len(col_names) + 38
    header = (
        "=" * width
        + "\n"
        + f"  Cool Breeze v{__version__} — Matched-Cohort Low-Concurrency Replay (concurrency={focus.max_concurrency_configured})\n"
        + f"  Provider: {focus.provider_name} (TTFT={cfg.ttft_ms:.0f}ms, prefill={cfg.prefill_tokens_per_sec:.0f} tok/s, decode={cfg.decode_tokens_per_sec:.1f} tok/s)\n"
        + "=" * width
        + "\n"
    )
    cols = " | ".join(f"{c:>15}" for c in col_names)
    col_header = f"{'Metric':<34} | {cols} | {'Delta / Attribution'}"
    sep = "-" * width
    body_lines = []
    for metric, vals, note in rows:
        v_str = " | ".join(f"{v:>15}" for v in vals)
        body_lines.append(f"{metric:<34} | {v_str} | {note}")
    return f"{header}\n{col_header}\n{sep}\n" + "\n".join(body_lines) + f"\n{sep}"


async def run_demo(
    dataset_path: Path,
    config: ReplayConfig | None = None,
) -> tuple[ReplaySummary, ReplaySummary, ReplaySummary, ReplaySummary]:
    """Run the 4-way matched-cohort replay comparison on a JSONL trace."""
    events = load_jsonl_events(dataset_path)
    cfg = config or ReplayConfig()
    naive = await run_replay_benchmark(events, mode="naive", config=cfg)
    no_preempt = await run_replay_benchmark(events, mode="no_preemption", config=cfg)
    breeze_v01 = await run_replay_benchmark(events, mode="cool_breeze", config=cfg)
    full_v02 = await run_replay_benchmark(events, mode="full_cascade", config=cfg)
    return naive, no_preempt, breeze_v01, full_v02


def _default_repo_root() -> Path:
    cwd = Path.cwd()
    if (cwd / "configs").is_dir() and (cwd / "datasets").is_dir():
        return cwd
    pkg_root = Path(__file__).resolve().parents[2]
    if (pkg_root / "configs").is_dir():
        return pkg_root
    return cwd


def collect_probe_report(
    *,
    base_url: str = "http://127.0.0.1:8080/v1",
    neural_model_dir: Path | None = None,
    skip_llm: bool = False,
) -> dict[str, Any]:
    """Run a read-only hardware, multimodal, Intel NPU/ONNX, and local LLM readiness probe."""
    packages = {
        pkg: bool(importlib.util.find_spec(pkg))
        for pkg in (
            "fastapi",
            "uvicorn",
            "watchdog",
            "psutil",
            "numpy",
            "sounddevice",
            "cv2",
            "faster_whisper",
            "onnxruntime",
            "openvino",
            "tokenizers",
        )
    }

    probe = NativeTelemetryProbe()
    _ = probe.sample()
    time.sleep(0.15)
    snap = probe.sample()

    llm_probe: dict[str, Any] = {
        "base_url": base_url,
        "reachable": False,
        "models": [],
        "error": "skipped" if skip_llm else None,
    }
    if not skip_llm:
        try:
            url = f"{base_url.rstrip('/')}/models"
            resp = httpx.get(url, timeout=1.5, trust_env=False)
            llm_probe["status_code"] = resp.status_code
            if resp.status_code == 200:
                payload = resp.json()
                models = [
                    str(item.get("id", ""))
                    for item in payload.get("data", [])
                    if isinstance(item, dict) and item.get("id")
                ]
                llm_probe["reachable"] = True
                llm_probe["models"] = models
                llm_probe["error"] = None
            else:
                llm_probe["error"] = f"HTTP {resp.status_code}"
        except Exception as exc:
            llm_probe["error"] = f"{type(exc).__name__}: {exc}"

    return {
        "version": __version__,
        "platform": sys.platform,
        "telemetry": {
            "backend": snap.backend,
            "cpu_percent": snap.cpu_percent,
            "ram_percent": snap.ram_percent,
            "ram_available_mb": snap.ram_available_mb,
            "battery_percent": snap.battery_percent,
            "ac_plugged": snap.ac_plugged,
        },
        "optional_packages": packages,
        "neural_l1_probe": probe_npu_capabilities(neural_model_dir),
        "local_llm_probe": llm_probe,
        "install_hints": {
            "live_dashboard": 'pip install -e ".[live]"',
            "multimodal": 'pip install -e ".[multimodal]"',
            "neural_l1": 'pip install -e ".[neural]"',
        },
    }


def _format_http_host_port(host: str, port: int) -> str:
    clean = host.strip() or "127.0.0.1"
    if ":" in clean and not clean.startswith("["):
        return f"[{clean}]:{port}"
    return f"{clean}:{port}"


def _build_audio_transcriber(backend: str) -> AudioTranscriber:
    norm = backend.strip().lower()
    if norm in ("", "acoustic_only"):
        return AcousticOnlyTranscriber()
    if norm == "faster_whisper":
        if importlib.util.find_spec("faster_whisper") is None:
            raise SystemExit(
                "audio_voice.asr_backend='faster_whisper' requires optional `[asr]` extra "
                "(install `faster-whisper` or switch to 'acoustic_only')."
            )
        return FasterWhisperTranscriber()
    raise SystemExit(f"Unsupported audio_voice.asr_backend: {backend!r}")


def _resolve_path(raw: str | Path) -> Path:
    return Path(raw).resolve()


def _resolve_live_config_for_cli(
    config_path: Path | None,
    *,
    default_mode: str,
) -> LiveConfig:
    """Load explicit `--config` or auto-discover default YAML profile (wheel-safe fallback)."""
    if config_path is not None:
        if not config_path.exists():
            raise SystemExit(f"Config file not found: {config_path}")
        return load_live_config(config_path)
    mode_lit = "replay" if default_mode == "replay" else "live"
    discovered = resolve_default_config_path(_default_repo_root(), mode=mode_lit)
    if discovered is not None:
        return load_live_config(discovered)
    return LiveConfig(mode=mode_lit)


async def run_daemon_session(args: argparse.Namespace) -> dict[str, Any]:
    """Run Cool Breeze headless event-driven Personal Agent daemon until stopped or timed out."""
    live_cfg = _resolve_live_config_for_cli(
        args.config,
        default_mode="replay" if args.sim else "live",
    )
    cfg = live_cfg.to_replay_config()
    l2_cfg = cfg.l2.model_copy(
        update={
            "bg_sim_output_tokens": cfg.bg_output_tokens,
            "fg_sim_output_tokens": cfg.fg_output_tokens,
        }
    )

    clock = RealClock()
    l1_backend: EmbeddingBackend = (
        NeuralEmbeddingBackend(config=NeuralEmbeddingConfig(model_dir=args.neural_model_dir))
        if args.l1_backend == "neural"
        else BilingualLexicalBackend()
    )

    use_sim = bool(args.sim) or (
        live_cfg.provider.kind == "sim" and args.base_url is None
    )
    eff_base_url = args.base_url if args.base_url is not None else live_cfg.provider.base_url
    eff_model = args.model if args.model is not None else live_cfg.provider.model
    eff_api_key = args.api_key if args.api_key is not None else live_cfg.provider.api_key

    provider: LLMProvider
    if use_sim:
        provider = ThrottledSimProvider(
            clock=clock,
            name="sim-daemon-local",
            ttft_ms=cfg.ttft_ms,
            prefill_tokens_per_sec=cfg.prefill_tokens_per_sec,
            decode_tokens_per_sec=cfg.decode_tokens_per_sec,
            default_output_tokens=cfg.bg_output_tokens,
        )
    else:
        provider = OpenAICompatProvider(
            OpenAICompatConfig(
                base_url=eff_base_url,
                model=eff_model,
                api_key=eff_api_key,
                timeout_sec=live_cfg.provider.timeout_sec,
                stream_include_usage=live_cfg.provider.stream_include_usage,
                trust_env=live_cfg.provider.trust_env,
            ),
            clock=clock,
        )

    sink = ConsoleNotifierSink()

    async def _on_decision(outcome: Any) -> None:
        await sink.deliver_decision(
            outcome.decision,
            event_ids=list(outcome.episode.event_ids),
        )
        if len(sink.delivered_decisions) > 200:
            del sink.delivered_decisions[: len(sink.delivered_decisions) - 200]

    async def _on_deferred_flush(alerts: list[Any]) -> None:
        await sink.deliver_digest(alerts)
        if len(sink.delivered_digests) > 200:
            del sink.delivered_digests[: len(sink.delivered_digests) - 200]

    raw_db = args.db if args.db is not None else live_cfg.memory.db_path
    db_path: Path | str = ":memory:" if str(raw_db) == ":memory:" else Path(raw_db)
    runtime = CoolBreezeRuntime(
        provider=provider,
        clock=clock,
        l0_config=cfg.l0,
        l1_config=cfg.l1,
        l1_backend=l1_backend,
        l2_config=l2_cfg,
        scheduler_config=cfg.scheduler,
        working_memory_config=cfg.working_memory,
        preference_config=cfg.preference,
        memory_db_path=db_path,
        memory_wal_mode=live_cfg.memory.wal_mode,
        enable_sprint1=True,
        on_decision=_on_decision,
        on_deferred_flush=_on_deferred_flush,
    )

    manager = AdapterManager(runtime.bus)
    raw_out_dir = args.out_dir if args.out_dir is not None else live_cfg.adapters.recorder.output_dir
    out_dir = _resolve_path(raw_out_dir)

    focus_enabled = (not args.no_focus) and live_cfg.adapters.windows_focus.enabled
    if focus_enabled and sys.platform == "win32":
        manager.add(
            WindowsFocusAdapter(
                config=live_cfg.adapters.windows_focus.config,
                clock=clock,
            )
        )

    workspace_enabled = (not args.no_workspace) and (
        bool(args.watch) or live_cfg.adapters.workspace_watch.enabled
    )
    if workspace_enabled:
        yaml_paths = live_cfg.adapters.workspace_watch.config.paths
        watch_paths = [_resolve_path(p) for p in (args.watch or yaml_paths or [Path.cwd()])]
        merged_excludes = list(
            dict.fromkeys(
                [
                    *(_resolve_path(p) for p in live_cfg.adapters.workspace_watch.config.exclude_paths),
                    out_dir,
                ]
            )
        )
        ws_cfg = live_cfg.adapters.workspace_watch.config.model_copy(
            update={"paths": watch_paths, "exclude_paths": merged_excludes}
        )
        manager.add(WorkspaceWatchAdapter(config=ws_cfg, clock=clock))

    webhook_adapter: LocalWebhookAdapter | None = None
    webhook_host = live_cfg.adapters.local_webhook.config.host or "127.0.0.1"
    webhook_enabled = args.webhook_port is not None or live_cfg.adapters.local_webhook.enabled
    if webhook_enabled:
        wh_cfg = live_cfg.adapters.local_webhook.config.model_copy(
            update={
                "host": webhook_host,
                "port": (
                    args.webhook_port
                    if args.webhook_port is not None
                    else live_cfg.adapters.local_webhook.config.port
                ),
                "auth_token": (
                    args.webhook_token
                    if args.webhook_token is not None
                    else live_cfg.adapters.local_webhook.config.auth_token
                ),
            }
        )
        webhook_adapter = LocalWebhookAdapter(config=wh_cfg, clock=clock)
        manager.add(webhook_adapter)

    telemetry_enabled = (not args.no_telemetry) and (
        bool(args.telemetry) or live_cfg.adapters.device_telemetry.enabled
    )
    if telemetry_enabled:
        manager.add(
            SystemTelemetryAdapter(
                config=live_cfg.adapters.device_telemetry.config,
                clock=clock,
            )
        )

    audio_enabled = bool(args.audio) or live_cfg.adapters.audio_voice.enabled
    if audio_enabled:
        transcriber = _build_audio_transcriber(live_cfg.adapters.audio_voice.asr_backend)
        manager.add(
            AudioVoiceAdapter(
                config=live_cfg.adapters.audio_voice.config,
                transcriber=transcriber,
                clock=clock,
            )
        )

    camera_enabled = bool(args.camera) or live_cfg.adapters.camera_vision.enabled
    if camera_enabled:
        cam_sec = live_cfg.adapters.camera_vision
        manager.add(
            CameraVisionAdapter(
                config=cam_sec.config,
                probe=OpenCVCameraProbe(
                    camera_index=cam_sec.camera_index,
                    poll_interval_ms=cam_sec.poll_interval_ms,
                    clock=clock,
                ),
                clock=clock,
            )
        )

    recorder: TraceRecorder | None = None
    record_enabled = (not args.no_record) and (
        bool(args.record) or live_cfg.adapters.recorder.enabled
    )
    if record_enabled:
        recorder = TraceRecorder(
            TraceRecorderConfig(
                output_dir=out_dir,
                rotate_daily=live_cfg.adapters.recorder.rotate_daily,
                anonymizer=AnonymizerConfig(enabled=live_cfg.adapters.recorder.anonymize),
            )
        )

    webhook_url: str | None = None
    try:
        await runtime.start()
        if live_cfg.focus.initial_state != FocusState.IDLE:
            await runtime.publish(
                RawEvent(
                    event_id="init-focus",
                    timestamp_ms=clock.now_ms(),
                    source=EventSource.FOCUS_STATE,
                    channel_id="desktop",
                    sender="config",
                    content=f"focus_state={live_cfg.focus.initial_state.value}",
                    metadata={"focus_state": live_cfg.focus.initial_state.value},
                )
            )
        if recorder is not None:
            await recorder.start(runtime.bus)
        await manager.start_all()

        webhook_url = (
            f"http://{_format_http_host_port(webhook_host, webhook_adapter.bound_port)}/events"
            if webhook_adapter is not None and webhook_adapter.bound_port is not None
            else None
        )
        if not args.quiet:
            cfg_label = str(live_cfg.source_path) if live_cfg.source_path else "defaults"
            print(
                f"[Cool Breeze v{__version__}] Headless daemon started | "
                f"config={cfg_label} | provider={provider.name} | l1={l1_backend.name} | "
                f"adapters={[a.name for a in manager.adapters]}"
            )
            if webhook_url:
                print(f"[Cool Breeze] Local loopback webhook ingress: POST {webhook_url}")

        if args.duration_sec is not None:
            await asyncio.sleep(max(0.0, float(args.duration_sec)))
        else:
            stop_event = asyncio.Event()
            await stop_event.wait()
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        with contextlib.suppress(Exception):
            await manager.stop_all()
        if recorder is not None:
            with contextlib.suppress(Exception):
                await recorder.stop()
        with contextlib.suppress(Exception):
            await runtime.drain_and_stop()
        if isinstance(provider, OpenAICompatProvider):
            with contextlib.suppress(Exception):
                await provider.aclose()

    summary = {
        "config_source": str(live_cfg.source_path) if live_cfg.source_path else None,
        "provider": provider.name,
        "l1_backend": l1_backend.name,
        "adapters": [a.name for a in manager.adapters],
        "webhook_url": webhook_url,
        "db_path": str(db_path),
        "l0_events_in": runtime.coalescer.stats.total_in,
        "decisions": runtime.total_decisions,
        "errors": runtime.total_errors,
    }
    if not args.quiet:
        print(f"[Cool Breeze] Daemon stopped: {json.dumps(summary, ensure_ascii=False)}")
    return summary


async def _run_record_command(args: argparse.Namespace) -> dict[str, Any]:
    if args.merge:
        info = merge_and_rebase_traces(
            args.merge,
            args.rebase_out,
            max_gap_ms=args.max_gap_ms,
        )
        print(json.dumps(info, indent=2, ensure_ascii=False))
        return info

    if args.rebase is not None:
        rebased = rebase_trace_timestamps(
            args.rebase,
            args.rebase_out,
            max_gap_ms=args.max_gap_ms,
        )
        summary = summarize_trace_file(args.rebase_out)
        summary["rebased_events"] = len(rebased)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return summary

    from cool_breeze.core.bus import EventBus

    out_dir = args.out_dir.resolve()
    bus = EventBus(default_maxsize=4096)
    clock = RealClock()
    recorder = TraceRecorder(
        TraceRecorderConfig(
            output_dir=out_dir,
            file_prefix=args.prefix,
            anonymizer=AnonymizerConfig(enabled=not args.no_anonymize),
        )
    )
    manager = AdapterManager(bus)
    if not args.no_focus and sys.platform == "win32":
        manager.add(WindowsFocusAdapter(config=FocusAdapterConfig(), clock=clock))
    if not args.no_workspace:
        watch_paths = [p.resolve() for p in (args.watch or [Path.cwd()])]
        manager.add(
            WorkspaceWatchAdapter(
                config=WorkspaceWatchConfig(paths=watch_paths, exclude_paths=[out_dir]),
                clock=clock,
            )
        )
    if args.webhook_port is not None:
        manager.add(
            LocalWebhookAdapter(
                config=WebhookAdapterConfig(
                    host="127.0.0.1",
                    port=args.webhook_port,
                    auth_token=args.webhook_token,
                ),
                clock=clock,
            )
        )
    if args.telemetry:
        from cool_breeze.adapters.system_telemetry import SystemTelemetryConfig

        manager.add(SystemTelemetryAdapter(config=SystemTelemetryConfig(), clock=clock))
    if args.audio:
        from cool_breeze.adapters.audio_voice import AudioVoiceConfig

        manager.add(AudioVoiceAdapter(config=AudioVoiceConfig(), clock=clock))
    if args.camera:
        from cool_breeze.adapters.camera_vision import CameraVisionConfig

        manager.add(CameraVisionAdapter(config=CameraVisionConfig(), clock=clock))

    summary_path: Path | None = None
    try:
        await recorder.start(bus)
        await manager.start_all()
        if args.duration_sec is not None:
            await asyncio.sleep(max(0.0, float(args.duration_sec)))
        else:
            await asyncio.Event().wait()
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        with contextlib.suppress(Exception):
            await manager.stop_all()
        bus.close()
        with contextlib.suppress(Exception):
            summary_path = await recorder.stop()

    result = recorder.stats.to_dict()
    result["summary_path"] = str(summary_path) if summary_path is not None else None
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return result


def _cmd_replay(args: argparse.Namespace) -> None:
    cfg = ReplayConfig()
    dataset_path: Path | None = None
    if args.config is not None:
        cfg, dataset_path = load_replay_config(args.config)
    if args.dataset is not None:
        dataset_path = args.dataset
    if dataset_path is None:
        dataset_path = _default_repo_root() / "datasets" / "mini_burst_preemption.jsonl"
    if not dataset_path.exists():
        raise SystemExit(
            f"Dataset not found: {dataset_path}. Pass --dataset <path> or --config configs/replay_sim.yaml."
        )
    naive, no_preempt, breeze_v01, full_v02 = asyncio.run(run_demo(dataset_path, config=cfg))
    print(format_comparison_table(naive, no_preempt, breeze_v01, full_v02, config=cfg))


def _cmd_bench(args: argparse.Namespace) -> None:
    cfg = ReplayConfig()
    cfg_path = args.config or resolve_default_config_path(_default_repo_root(), mode="replay")
    if args.config is not None and not args.config.exists():
        raise SystemExit(f"Replay config file not found: {args.config}")
    if cfg_path is not None and cfg_path.exists():
        cfg, _ = load_replay_config(cfg_path)

    default_suite = V2_SCENARIOS if args.suite == "v2" else DEFAULT_SCENARIOS
    scenario_ids = (
        tuple(ScenarioId(s) for s in args.scenarios) if args.scenarios else default_suite
    )
    baselines = (
        tuple(BaselineId(b) for b in args.baselines) if args.baselines else DEFAULT_BASELINES
    )
    datasets = build_all_scenarios(scenario_ids)
    if args.export_datasets is not None:
        paths = save_breezebench_suite(args.export_datasets, scenarios=datasets)
        print(f"[exported] {len(paths)} {args.suite} traces written to {args.export_datasets}")

    neural_cfg = NeuralEmbeddingConfig(model_dir=args.neural_model_dir)
    primary_backend: EmbeddingBackend = (
        NeuralEmbeddingBackend(config=neural_cfg)
        if args.l1_backend == "neural"
        else BilingualLexicalBackend()
    )
    report = asyncio.run(
        run_breezebench_suite(
            scenarios=datasets,
            baselines=baselines,
            config=cfg,
            l1_backend=primary_backend,
        )
    )

    extra_md: list[str] = []
    extra_json: dict[str, Any] = {}
    if args.ablate_neural:
        lex_report = (
            report
            if args.l1_backend == "lexical"
            else asyncio.run(
                run_breezebench_suite(
                    scenarios=datasets,
                    baselines=baselines,
                    config=cfg,
                    l1_backend=BilingualLexicalBackend(),
                )
            )
        )
        neural_backend = (
            primary_backend
            if isinstance(primary_backend, NeuralEmbeddingBackend)
            else NeuralEmbeddingBackend(config=neural_cfg)
        )
        neu_report = (
            report
            if args.l1_backend == "neural"
            else asyncio.run(
                run_breezebench_suite(
                    scenarios=datasets,
                    baselines=baselines,
                    config=cfg,
                    l1_backend=neural_backend,
                )
            )
        )
        info_dict = neural_backend.info.model_dump(mode="json")
        extra_md.append(format_neural_ablation_markdown(lex_report, neu_report, info_dict))
        extra_json["neural_ablation"] = {
            "neural_backend_info": info_dict,
            "lexical_summaries": [s.model_dump(mode="json") for s in lex_report.baseline_summaries],
            "neural_summaries": [s.model_dump(mode="json") for s in neu_report.baseline_summaries],
        }

    real_path: Path | None = args.real_capture
    prior_skipped = 0
    prior_clamped = 0
    if args.merge_captures:
        merge_info = merge_and_rebase_traces(
            args.merge_captures,
            args.rebased_out,
            max_gap_ms=args.max_gap_ms,
        )
        prior_skipped = int(merge_info["skipped_corrupt_lines"])
        prior_clamped = int(merge_info["clamped_non_monotonic"])
        if real_path is None:
            real_path = args.rebased_out

    if real_path is not None:
        if not real_path.exists():
            raise SystemExit(f"Real capture file not found: {real_path}")
        real_report = asyncio.run(
            evaluate_real_capture_trace(
                real_path,
                config=cfg,
                l1_backend=primary_backend,
                prior_skipped_corrupt=prior_skipped,
                prior_clamped_non_monotonic=prior_clamped,
            )
        )
        extra_md.append(format_real_capture_markdown(real_report))
        extra_json["real_capture_eval"] = real_report.model_dump(mode="json")

    md = format_suite_markdown(report)
    if extra_md:
        md = md.rstrip() + "\n\n" + "\n\n".join(s.strip() for s in extra_md) + "\n"
    print(md)
    if args.output_md is not None or args.output_json is not None:
        save_suite_report(
            report,
            json_path=args.output_json,
            md_path=args.output_md,
            extra_markdown_sections=extra_md,
            extra_json_fields=extra_json or None,
        )


def _cmd_dashboard(args: argparse.Namespace) -> None:
    try:
        import uvicorn
    except ImportError as exc:
        raise SystemExit(
            'uvicorn/fastapi not installed. Run `pip install -e ".[live]"` first.'
        ) from exc

    from cool_breeze.web import DashboardConfig, create_app

    if (
        args.mode == "local_live"
        and not args.allow_non_loopback
        and args.host.strip().lower() not in {"127.0.0.1", "localhost", "::1"}
    ):
        raise SystemExit(
            f"Refusing to bind local_live mode to non-loopback host {args.host!r} "
            "without --allow-non-loopback"
        )

    repo_root = _default_repo_root()
    live_cfg = _resolve_live_config_for_cli(
        args.config,
        default_mode="live" if args.mode == "local_live" else "replay",
    )
    trusted_hosts: list[str] = []
    if args.allow_non_loopback:
        bind_h = args.host.strip()
        if bind_h and bind_h not in ("0.0.0.0", "::", "*"):
            trusted_hosts.append(bind_h)
    cfg_kwargs: dict[str, Any] = {
        "mode": args.mode,
        "repo_root": repo_root,
        "replay_config_path": live_cfg.source_path,
        "default_scenario": args.scenario,
        "default_speedup": args.speedup,
        "allow_local_captures": bool(args.allow_local_captures and args.mode == "demo_replay"),
        "allow_non_loopback": bool(args.allow_non_loopback),
        "trusted_hosts": trusted_hosts,
        "l1_backend": args.l1_backend,
        "neural_model_dir": args.neural_model_dir,
    }
    if args.mode == "local_live":
        cfg_kwargs["local_base_url"] = (
            args.base_url if args.base_url is not None else live_cfg.provider.base_url
        )
        cfg_kwargs["local_model"] = (
            args.model if args.model is not None else live_cfg.provider.model
        )
        cfg_kwargs["local_api_key"] = live_cfg.provider.api_key
        if args.db is not None:
            cfg_kwargs["local_memory_db"] = Path(args.db)
        else:
            raw_db = live_cfg.memory.db_path
            if raw_db and str(raw_db) != ":memory:":
                db_p = Path(raw_db)
                cfg_kwargs["local_memory_db"] = (
                    db_p if db_p.is_absolute() else (repo_root / db_p)
                )
        cfg_kwargs["enable_focus_adapter"] = (
            (not args.no_focus) and live_cfg.adapters.windows_focus.enabled
        )
        cfg_kwargs["enable_telemetry_adapter"] = (not args.no_telemetry) and (
            bool(args.telemetry) or live_cfg.adapters.device_telemetry.enabled
        )
        cfg_kwargs["enable_trace_recorder"] = (not args.no_record) and (
            bool(args.record) or live_cfg.adapters.recorder.enabled
        )
        if args.watch:
            cfg_kwargs["watch_paths"] = [p.resolve() for p in args.watch]
        elif live_cfg.adapters.workspace_watch.enabled and live_cfg.adapters.workspace_watch.config.paths:
            cfg_kwargs["watch_paths"] = [
                p.resolve() for p in live_cfg.adapters.workspace_watch.config.paths
            ]
    else:
        if args.base_url is not None:
            cfg_kwargs["local_base_url"] = args.base_url
        if args.model is not None:
            cfg_kwargs["local_model"] = args.model
        cfg_kwargs["enable_focus_adapter"] = not args.no_focus
        cfg_kwargs["enable_telemetry_adapter"] = bool(args.telemetry)
        cfg_kwargs["watch_paths"] = [p.resolve() for p in (args.watch or [])]
        cfg_kwargs["enable_trace_recorder"] = bool(args.record)

    cfg = DashboardConfig(**cfg_kwargs)
    app = create_app(cfg)
    print(f"[Cool Breeze v{__version__}] Starting {args.mode} dashboard at http://{args.host}:{args.port}/")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


def _cmd_probe(args: argparse.Namespace) -> None:
    report = collect_probe_report(
        base_url=args.base_url,
        neural_model_dir=args.neural_model_dir,
        skip_llm=args.skip_llm,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


async def _run_mcp_command(args: argparse.Namespace) -> None:
    cfg = MCPServerConfig(
        db_path=args.db,
        webhook_url=args.webhook_url,
        webhook_token=args.webhook_token,
        anonymize_ingested=not args.no_anonymize,
        neural_model_dir=args.neural_model_dir,
    )
    async with CoolBreezeMCPServer(cfg) as server:
        await server.serve_stdio()


def build_parser() -> argparse.ArgumentParser:
    """Build the unified `cool-breeze` multi-subcommand ArgumentParser."""
    parser = argparse.ArgumentParser(
        prog="cool-breeze",
        description="Cool Breeze — Event-driven Personal Agent framework for low-concurrency local LLMs.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"cool-breeze {__version__}",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. run (headless daemon)
    p_run = sub.add_parser("run", help="Run headless event-driven Personal Agent daemon.")
    p_run.add_argument(
        "--config",
        type=Path,
        default=None,
        help="YAML profile (auto-loads configs/local_ai_pc_225h.yaml for live or replay_sim.yaml for --sim).",
    )
    p_run.add_argument("--sim", action="store_true", help="Use offline ThrottledSimProvider (zero GPU).")
    p_run.add_argument("--base-url", default=None)
    p_run.add_argument("--model", default=None)
    p_run.add_argument("--api-key", default=None)
    p_run.add_argument("--db", default=None, help="SQLite WAL+FTS5 DB path or ':memory:' (overrides YAML).")
    p_run.add_argument("--l1-backend", choices=("lexical", "neural"), default="lexical")
    p_run.add_argument("--neural-model-dir", type=Path, default=None)
    p_run.add_argument("--watch", type=Path, action="append", default=None)
    p_run.add_argument("--no-focus", action="store_true")
    p_run.add_argument("--no-workspace", action="store_true")
    p_run.add_argument("--telemetry", action="store_true")
    p_run.add_argument("--no-telemetry", action="store_true")
    p_run.add_argument("--audio", action="store_true")
    p_run.add_argument("--camera", action="store_true")
    p_run.add_argument("--webhook-port", type=int, default=None)
    p_run.add_argument("--webhook-token", default=None)
    p_run.add_argument("--record", action="store_true")
    p_run.add_argument("--no-record", action="store_true")
    p_run.add_argument("--out-dir", type=Path, default=None)
    p_run.add_argument("--duration-sec", type=float, default=None)
    p_run.add_argument("--quiet", action="store_true")

    # 2. replay
    p_rep = sub.add_parser("replay", help="Run 4-way matched-cohort replay comparison.")
    p_rep.add_argument("--config", type=Path, default=None)
    p_rep.add_argument("--dataset", type=Path, default=None)

    # 3. bench
    p_bench = sub.add_parser("bench", help="Run BreezeBench-v1 / v2 ablation benchmark.")
    p_bench.add_argument("--suite", choices=("v1", "v2"), default="v2")
    p_bench.add_argument("--config", type=Path, default=None)
    p_bench.add_argument("--scenarios", nargs="+", choices=[s.value for s in V2_SCENARIOS], default=None)
    p_bench.add_argument("--baselines", nargs="+", choices=[b.value for b in DEFAULT_BASELINES], default=None)
    p_bench.add_argument("--l1-backend", choices=("lexical", "neural"), default="lexical")
    p_bench.add_argument("--neural-model-dir", type=Path, default=None)
    p_bench.add_argument("--ablate-neural", action="store_true")
    p_bench.add_argument("--merge-captures", nargs="+", type=Path, default=None)
    p_bench.add_argument("--rebased-out", type=Path, default=Path("data/captures/rebased_merged.jsonl"))
    p_bench.add_argument("--max-gap-ms", type=int, default=15_000)
    p_bench.add_argument("--real-capture", type=Path, default=None)
    p_bench.add_argument("--export-datasets", type=Path, default=None)
    p_bench.add_argument("--output-md", type=Path, default=None)
    p_bench.add_argument("--output-json", type=Path, default=None)

    # 4. dashboard
    p_dash = sub.add_parser("dashboard", help="Launch dual-mode FastAPI + WebSocket dashboard.")
    p_dash.add_argument("--mode", choices=("demo_replay", "local_live"), default="demo_replay")
    p_dash.add_argument("--host", default="127.0.0.1")
    p_dash.add_argument("--port", type=int, default=7860)
    p_dash.add_argument("--config", type=Path, default=None)
    p_dash.add_argument("--scenario", default="S3_fg_bg_preemption")
    p_dash.add_argument("--speedup", type=float, default=10.0)
    p_dash.add_argument("--allow-local-captures", action="store_true")
    p_dash.add_argument("--allow-non-loopback", action="store_true")
    p_dash.add_argument("--base-url", default=None)
    p_dash.add_argument("--model", default=None)
    p_dash.add_argument("--db", default=None)
    p_dash.add_argument("--l1-backend", choices=("lexical", "neural"), default="lexical")
    p_dash.add_argument("--neural-model-dir", type=Path, default=None)
    p_dash.add_argument("--watch", type=Path, action="append", default=None)
    p_dash.add_argument("--no-focus", action="store_true")
    p_dash.add_argument("--telemetry", action="store_true")
    p_dash.add_argument("--no-telemetry", action="store_true")
    p_dash.add_argument("--record", action="store_true")
    p_dash.add_argument("--no-record", action="store_true")

    # 5. record
    p_rec = sub.add_parser("record", help="Record read-only anonymized trace or merge/rebase captures.")
    p_rec.add_argument("--out-dir", type=Path, default=Path("data/captures"))
    p_rec.add_argument("--prefix", default="capture")
    p_rec.add_argument("--watch", type=Path, action="append", default=None)
    p_rec.add_argument("--no-focus", action="store_true")
    p_rec.add_argument("--no-workspace", action="store_true")
    p_rec.add_argument("--no-anonymize", action="store_true")
    p_rec.add_argument("--webhook-port", type=int, default=None)
    p_rec.add_argument("--webhook-token", default=None)
    p_rec.add_argument("--telemetry", action="store_true")
    p_rec.add_argument("--audio", action="store_true")
    p_rec.add_argument("--camera", action="store_true")
    p_rec.add_argument("--duration-sec", type=float, default=None)
    p_rec_mode = p_rec.add_mutually_exclusive_group()
    p_rec_mode.add_argument("--rebase", type=Path, default=None)
    p_rec_mode.add_argument("--merge", nargs="+", type=Path, default=None)
    p_rec.add_argument("--rebase-out", type=Path, default=Path("data/captures/rebased_merged.jsonl"))
    p_rec.add_argument("--max-gap-ms", type=int, default=15_000)

    # 6. probe
    p_probe = sub.add_parser("probe", help="Probe host telemetry, multimodal deps, NPU, and local LLM.")
    p_probe.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    p_probe.add_argument("--neural-model-dir", type=Path, default=None)
    p_probe.add_argument("--skip-llm", action="store_true")

    # 7. mcp (standard Model Context Protocol stdio bridge)
    p_mcp = sub.add_parser(
        "mcp",
        help="Run standard MCP JSON-RPC 2.0 stdio server for Linger / Claude / Codex / Antigravity.",
    )
    p_mcp.add_argument("--db", default="data/breeze_memory.db", help="SQLite WAL+FTS5 DB path or ':memory:'.")
    p_mcp.add_argument("--webhook-url", default=None, help="Optional loopback webhook URL for signal forwarding.")
    p_mcp.add_argument("--webhook-token", default=None, help="Optional Bearer token for loopback webhook.")
    p_mcp.add_argument("--no-anonymize", action="store_true", help="Disable TraceAnonymizer on ingested signals.")
    p_mcp.add_argument("--neural-model-dir", type=Path, default=None)

    return parser


def demo_main(argv: Sequence[str] | None = None) -> None:
    """Backward-compatible `cool-breeze-demo` entrypoint forwarding to `replay`."""
    parser = argparse.ArgumentParser(
        prog="cool-breeze-demo",
        description="Run Cool Breeze 4-way matched-cohort replay comparison.",
    )
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--dataset", type=Path, default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)
    _cmd_replay(args)


def main(argv: Sequence[str] | None = None) -> None:
    """Primary unified `cool-breeze` CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    cmd = args.command
    if cmd == "run":
        asyncio.run(run_daemon_session(args))
    elif cmd == "replay":
        _cmd_replay(args)
    elif cmd == "bench":
        _cmd_bench(args)
    elif cmd == "dashboard":
        _cmd_dashboard(args)
    elif cmd == "record":
        asyncio.run(_run_record_command(args))
    elif cmd == "probe":
        _cmd_probe(args)
    elif cmd == "mcp":
        asyncio.run(_run_mcp_command(args))
    else:  # pragma: no cover
        parser.error(f"Unknown command: {cmd}")


if __name__ == "__main__":
    main()
