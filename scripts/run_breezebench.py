"""CLI runner for BreezeBench-v1 (S1–S5) and BreezeBench-v2 (S1–S7 + Neural Ablation + Real Capture)."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cool_breeze.adapters.recorder import merge_and_rebase_traces  # noqa: E402
from cool_breeze.core.runtime import ReplayConfig, load_replay_config  # noqa: E402
from cool_breeze.eval import (  # noqa: E402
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
from cool_breeze.funnel.l1_scorer import BilingualLexicalBackend, EmbeddingBackend  # noqa: E402
from cool_breeze.funnel.neural_backend import (  # noqa: E402
    NeuralEmbeddingBackend,
    NeuralEmbeddingConfig,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run BreezeBench-v1 (S1–S5) or BreezeBench-v2 (S1–S7 + Neural + Real Capture) benchmark."
    )
    parser.add_argument(
        "--suite",
        choices=["v1", "v2"],
        default="v1",
        help="Benchmark suite version: 'v1' (S1–S5) or 'v2' (S1–S7 + Failure Case Analysis).",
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
        choices=[s.value for s in V2_SCENARIOS],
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
        "--l1-backend",
        choices=["lexical", "neural"],
        default="lexical",
        help="L1 embedding backend ('lexical' default zero-dep, or 'neural' 3-tier NPU/ONNX/lexical).",
    )
    parser.add_argument(
        "--neural-model-dir",
        type=Path,
        default=None,
        help="Optional local directory containing bge-small-zh-v1.5 OpenVINO/ONNX weights + tokenizer.json.",
    )
    parser.add_argument(
        "--ablate-neural",
        action="store_true",
        help="Run both lexical and 2B-Lite neural L1 backend and append ablation + hardware probe section.",
    )
    parser.add_argument(
        "--merge-captures",
        nargs="+",
        type=Path,
        default=None,
        help="Optional raw daily capture JSONL files to resiliently merge & rebase before evaluation.",
    )
    parser.add_argument(
        "--rebased-out",
        type=Path,
        default=REPO_ROOT / "data" / "captures" / "rebased_merged.jsonl",
        help="Destination path for --merge-captures output.",
    )
    parser.add_argument(
        "--max-gap-ms",
        type=int,
        default=15_000,
        help="Max idle gap (ms) when rebasing multi-day captures via --merge-captures.",
    )
    parser.add_argument(
        "--real-capture",
        type=Path,
        default=None,
        help="Optional rebased real-world JSONL capture trace to evaluate alongside benchmark suite.",
    )
    parser.add_argument(
        "--export-datasets",
        type=Path,
        default=None,
        help="Optional directory to write reproducible JSONL traces & feedback/chat-rule sidecars.",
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

    default_suite = V2_SCENARIOS if args.suite == "v2" else DEFAULT_SCENARIOS
    scenario_ids = (
        tuple(ScenarioId(s) for s in args.scenarios)
        if args.scenarios
        else default_suite
    )
    baselines = (
        tuple(BaselineId(b) for b in args.baselines)
        if args.baselines
        else DEFAULT_BASELINES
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
        print(
            f"[merged] {merge_info['total_events']} events -> {merge_info['output_path']} "
            f"(skipped_corrupt={prior_skipped}, clamped={prior_clamped})"
        )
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
        print(f"[saved] report written (md={args.output_md}, json={args.output_json})")


if __name__ == "__main__":
    main()
