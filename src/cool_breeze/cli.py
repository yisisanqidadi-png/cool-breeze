"""CLI entrypoint for Cool Breeze v0.2 4-way matched-cohort replay comparison."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from cool_breeze.core.runtime import (
    ReplayConfig,
    ReplaySummary,
    load_jsonl_events,
    load_replay_config,
    run_replay_benchmark,
)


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
    gt_vs_naive = _format_speedup(naive.gt_urgent_p95_ms, focus.gt_urgent_p95_ms, focus.gt_urgent_served)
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
            ["0" if i == 0 else f"{s.l0_dropped_noise}/{s.l0_dropped_duplicates}" for i, s in enumerate(summaries)],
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
                "N/A" if i == 0 else f"{_format_ms(s.p1_lane_p95_ms, s.p1_lane_count)} ({s.p1_lane_count})"
                for i, s in enumerate(summaries)
            ],
            "Hard-rule + L1 semantic fast-track",
        ),
        (
            "L2 Actions (Int/Def/Sil)",
            [
                "-" if s.l2_interrupts + s.l2_deferred + s.l2_silent == 0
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
        + f"  Cool Breeze v0.2 (Sprint 1) — Matched-Cohort Low-Concurrency Replay (concurrency={focus.max_concurrency_configured})\n"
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
    events = load_jsonl_events(dataset_path)
    cfg = config or ReplayConfig()
    naive = await run_replay_benchmark(events, mode="naive", config=cfg)
    no_preempt = await run_replay_benchmark(events, mode="no_preemption", config=cfg)
    breeze_v01 = await run_replay_benchmark(events, mode="cool_breeze", config=cfg)
    full_v02 = await run_replay_benchmark(events, mode="full_cascade", config=cfg)
    return naive, no_preempt, breeze_v01, full_v02


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Cool Breeze v0.2 4-way matched-cohort replay comparison."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional YAML replay config file (e.g. configs/replay_sim.yaml).",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Path to RawEvent JSONL trace file (overrides config replay.dataset).",
    )
    args = parser.parse_args()

    cfg = ReplayConfig()
    dataset_path: Path | None = None
    if args.config is not None:
        cfg, dataset_path = load_replay_config(args.config)
    if args.dataset is not None:
        dataset_path = args.dataset
    if dataset_path is None:
        dataset_path = Path("datasets/mini_burst_preemption.jsonl")
    if not dataset_path.exists():
        raise SystemExit(
            f"Dataset not found: {dataset_path}. Pass --dataset <path> or --config configs/replay_sim.yaml."
        )

    naive, no_preempt, breeze_v01, full_v02 = asyncio.run(run_demo(dataset_path, config=cfg))
    print(format_comparison_table(naive, no_preempt, breeze_v01, full_v02, config=cfg))


if __name__ == "__main__":
    main()
