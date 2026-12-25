"""CLI runner for BreezeBench-v1 (5 stress scenarios x 6 ablation baselines B0-B4)."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cool_breeze.core.runtime import ReplayConfig, load_replay_config  # noqa: E402
from cool_breeze.eval import (  # noqa: E402
    DEFAULT_BASELINES,
    DEFAULT_SCENARIOS,
    BaselineId,
    ScenarioId,
    build_all_scenarios,
    format_suite_markdown,
    run_breezebench_suite,
    save_breezebench_suite,
    save_suite_report,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run BreezeBench-v1 5-scenario x 6-baseline ablation benchmark."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "replay_sim.yaml",
        help="Path to YAML replay configuration.",
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        choices=[s.value for s in DEFAULT_SCENARIOS],
        default=None,
        help="Optional subset of ScenarioId values to evaluate.",
    )
    parser.add_argument(
        "--baselines",
        nargs="+",
        choices=[b.value for b in DEFAULT_BASELINES],
        default=None,
        help="Optional subset of BaselineId values to evaluate.",
    )
    parser.add_argument(
        "--export-datasets",
        type=Path,
        default=None,
        help="Optional directory to write reproducible JSONL traces & feedback sidecars.",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=None,
        help="Optional path to save Markdown ablation report.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to save full structured JSON report.",
    )
    args = parser.parse_args()

    cfg = ReplayConfig()
    if args.config is not None:
        if not args.config.exists():
            raise SystemExit(f"Replay config file not found: {args.config}")
        cfg, _ = load_replay_config(args.config)

    scenario_ids = (
        tuple(ScenarioId(s) for s in args.scenarios)
        if args.scenarios
        else DEFAULT_SCENARIOS
    )
    baselines = (
        tuple(BaselineId(b) for b in args.baselines)
        if args.baselines
        else DEFAULT_BASELINES
    )
    datasets = build_all_scenarios(scenario_ids)
    if args.export_datasets is not None:
        paths = save_breezebench_suite(args.export_datasets, scenarios=datasets)
        print(f"[exported] {len(paths)} BreezeBench-v1 traces written to {args.export_datasets}")

    report = asyncio.run(
        run_breezebench_suite(
            scenarios=datasets,
            baselines=baselines,
            config=cfg,
        )
    )
    md = format_suite_markdown(report)
    print(md)
    if args.output_md is not None or args.output_json is not None:
        save_suite_report(report, json_path=args.output_json, md_path=args.output_md)
        print(
            f"[saved] report written (md={args.output_md}, json={args.output_json})"
        )


if __name__ == "__main__":
    main()
