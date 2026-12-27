"""Launch the Cool Breeze dual-mode FastAPI + WebSocket dashboard.

Examples:
  # 1. Zero-GPU interactive replay demo (ModelScope Studio / offline ablation showcase)
  python scripts/run_dashboard.py --mode demo_replay --port 7860

  # 2. Local Windows AI PC self-use mode (Arc 130T Qwen3-4B + Win32 focus + workspace watch)
  python scripts/run_dashboard.py --mode local_live --base-url http://127.0.0.1:8080/v1 --watch . --record
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Cool Breeze dual-mode real-time preemption Gantt & telemetry dashboard."
    )
    parser.add_argument(
        "--mode",
        choices=("demo_replay", "local_live"),
        default="demo_replay",
        help="demo_replay (ModelScope Studio / zero-GPU) or local_live (local LLM + adapters).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (use 0.0.0.0 on Studio).")
    parser.add_argument("--port", type=int, default=7860, help="HTTP/WebSocket port (default 7860).")
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "replay_sim.yaml",
        help="Path to replay YAML config.",
    )
    parser.add_argument(
        "--scenario",
        default="S3_fg_bg_preemption",
        help="Default BreezeBench scenario for demo_replay mode.",
    )
    parser.add_argument(
        "--speedup",
        type=float,
        default=10.0,
        help="Default ScaledClock speedup factor for demo_replay mode (0.5..60).",
    )
    parser.add_argument(
        "--allow-local-captures",
        action="store_true",
        help="Allow replaying local data/captures/*.jsonl files in demo_replay mode (local use only).",
    )
    parser.add_argument(
        "--allow-non-loopback",
        action="store_true",
        help="Explicitly allow binding local_live mode to a non-loopback network address.",
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8080/v1",
        help="Local OpenAI-compatible LLM endpoint (local_live mode).",
    )
    parser.add_argument(
        "--model",
        default="Qwen3-4B-Instruct-2507-Q4_K_M",
        help="Local LLM model name (local_live mode).",
    )
    parser.add_argument(
        "--watch",
        type=Path,
        action="append",
        default=None,
        help="Workspace directory to monitor in local_live mode (repeatable).",
    )
    parser.add_argument(
        "--no-focus",
        action="store_true",
        help="Disable Windows foreground focus adapter in local_live mode.",
    )
    parser.add_argument(
        "--telemetry",
        action="store_true",
        help="Enable live zero-dependency host CPU/RAM/battery telemetry adapter in local_live mode.",
    )
    parser.add_argument(
        "--record",
        action="store_true",
        help="Enable anonymized JSONL TraceRecorder in local_live mode.",
    )
    args = parser.parse_args()

    try:
        import uvicorn
    except ImportError as exc:
        raise SystemExit(
            "uvicorn/fastapi not installed. Run `uv sync --extra live` first."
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

    cfg = DashboardConfig(
        mode=args.mode,
        repo_root=REPO_ROOT,
        replay_config_path=args.config if args.config.exists() else None,
        default_scenario=args.scenario,
        default_speedup=args.speedup,
        allow_local_captures=bool(args.allow_local_captures and args.mode == "demo_replay"),
        local_base_url=args.base_url,
        local_model=args.model,
        enable_focus_adapter=not args.no_focus,
        enable_telemetry_adapter=args.telemetry,
        watch_paths=[p.resolve() for p in (args.watch or [])],
        enable_trace_recorder=args.record,
    )
    app = create_app(cfg)
    print(f"[Cool Breeze] Starting {args.mode} dashboard at http://{args.host}:{args.port}/")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
