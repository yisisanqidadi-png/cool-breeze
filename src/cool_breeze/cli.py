"""CLI entrypoint for Cool Breeze v0.1 3-way matched-cohort replay comparison."""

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
    """Return signed percentage delta (e.g. '-68.0%', '+12.1%') or 'N/A' when baseline == 0."""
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
    breeze: ReplaySummary,
    *,
    config: ReplayConfig | None = None,
) -> str:
    """Format side-by-side 3-way matched-cohort comparison (B0 vs No-Preempt vs Preemptive)."""
    cfg = config or ReplayConfig()
    p0_vs_naive = _format_speedup(naive.p0_p95_ms, breeze.p0_p95_ms, breeze.p0_served)
    p0_vs_nopreempt = _format_speedup(no_preempt.p0_p95_ms, breeze.p0_p95_ms, breeze.p0_served)
    gt_vs_naive = _format_speedup(naive.gt_urgent_p95_ms, breeze.gt_urgent_p95_ms, breeze.gt_urgent_served)
    token_delta = _format_signed_pct_delta(naive.total_tokens, breeze.total_tokens)
    call_delta = _format_signed_pct_delta(naive.llm_calls_started, breeze.llm_calls_started)

    rows = [
        (
            "Raw Events Ingested",
            f"{naive.total_raw_events}",
            f"{no_preempt.total_raw_events}",
            f"{breeze.total_raw_events}",
            "Identical trace",
        ),
        (
            "L0 Dropped (Noise / Dup)",
            "0",
            f"{no_preempt.l0_dropped_noise}/{no_preempt.l0_dropped_duplicates}",
            f"{breeze.l0_dropped_noise}/{breeze.l0_dropped_duplicates}",
            "Pure CPU 0-Token",
        ),
        (
            "LLM Calls Started",
            f"{naive.llm_calls_started}",
            f"{no_preempt.llm_calls_started}",
            f"{breeze.llm_calls_started}",
            f"{call_delta} ({breeze.compression_ratio:.1f}x)",
        ),
        (
            "Total Tokens (All Attempts)",
            f"{naive.total_tokens:,}",
            f"{no_preempt.total_tokens:,}",
            f"{breeze.total_tokens:,}",
            f"{token_delta} vs B0",
        ),
        (
            "Cancelled / Wasted Tokens",
            f"{naive.wasted_tokens_from_cancelled:,}",
            f"{no_preempt.wasted_tokens_from_cancelled:,}",
            f"{breeze.wasted_tokens_from_cancelled:,}",
            "Transparent preemption cost",
        ),
        (
            f"P0 Foreground P50 ({breeze.p0_served}/{breeze.p0_total})",
            _format_ms(naive.p0_p50_ms, naive.p0_served),
            _format_ms(no_preempt.p0_p50_ms, no_preempt.p0_served),
            _format_ms(breeze.p0_p50_ms, breeze.p0_served),
            _format_speedup(naive.p0_p50_ms, breeze.p0_p50_ms, breeze.p0_served),
        ),
        (
            f"P0 Foreground P95 ({breeze.p0_served}/{breeze.p0_total})",
            _format_ms(naive.p0_p95_ms, naive.p0_served),
            _format_ms(no_preempt.p0_p95_ms, no_preempt.p0_served),
            _format_ms(breeze.p0_p95_ms, breeze.p0_served),
            f"{p0_vs_naive} vs B0 | {p0_vs_nopreempt} vs B2",
        ),
        (
            f"GT Urgent P95 ({breeze.gt_urgent_served}/{breeze.gt_urgent_total}, miss={breeze.gt_urgent_missed})",
            _format_ms(naive.gt_urgent_p95_ms, naive.gt_urgent_served),
            _format_ms(no_preempt.gt_urgent_p95_ms, no_preempt.gt_urgent_served),
            _format_ms(breeze.gt_urgent_p95_ms, breeze.gt_urgent_served),
            f"{gt_vs_naive} (all GT, incl. subtle)",
        ),
        (
            f"L0 Explicit P1 Lane P95 (n={breeze.p1_lane_count})",
            "N/A",
            _format_ms(no_preempt.p1_lane_p95_ms, no_preempt.p1_lane_count),
            _format_ms(breeze.p1_lane_p95_ms, breeze.p1_lane_count),
            "Hard-rule fast-track lane",
        ),
        (
            "Cooperative Preemptions",
            f"{naive.preemptions}",
            f"{no_preempt.preemptions}",
            f"{breeze.preemptions}",
            "Simulated stream cancel",
        ),
        (
            "In-Queue Coalesced / Shed",
            f"{naive.coalesced_requests}/{naive.shed_requests}",
            f"{no_preempt.coalesced_requests}/{no_preempt.shed_requests}",
            f"{breeze.coalesced_requests}/{breeze.shed_requests}",
            "Adaptive backpressure",
        ),
        (
            "Max Observed Concurrency",
            f"{naive.max_observed_concurrency}",
            f"{no_preempt.max_observed_concurrency}",
            f"{breeze.max_observed_concurrency}",
            f"Configured slots={breeze.max_concurrency_configured}",
        ),
    ]

    header = (
        "====================================================================================================================\n"
        f"  Cool Breeze v0.1 (Sprint 0) — Matched-Cohort Low-Concurrency Replay (concurrency={breeze.max_concurrency_configured})\n"
        f"  Provider: {breeze.provider_name} (TTFT={cfg.ttft_ms:.0f}ms, prefill={cfg.prefill_tokens_per_sec:.0f} tok/s, decode={cfg.decode_tokens_per_sec:.0f} tok/s)\n"
        "====================================================================================================================\n"
    )
    col_header = (
        f"{'Metric':<36} | {'B0 Naive FIFO':>14} | {'B2 No-Preempt':>14} | "
        f"{'B3-v0.1 Preempt':>15} | {'Delta / Attribution'}"
    )
    sep = "-" * 124
    body = "\n".join(
        f"{m:<36} | {a:>14} | {b:>14} | {c:>15} | {d}"
        for m, a, b, c, d in rows
    )
    return f"{header}\n{col_header}\n{sep}\n{body}\n{sep}"


async def run_demo(
    dataset_path: Path,
    config: ReplayConfig | None = None,
) -> tuple[ReplaySummary, ReplaySummary, ReplaySummary]:
    events = load_jsonl_events(dataset_path)
    cfg = config or ReplayConfig()
    naive = await run_replay_benchmark(events, mode="naive", config=cfg)
    no_preempt = await run_replay_benchmark(events, mode="no_preemption", config=cfg)
    breeze = await run_replay_benchmark(events, mode="cool_breeze", config=cfg)
    return naive, no_preempt, breeze


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Cool Breeze v0.1 3-way matched-cohort replay comparison."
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

    naive, no_preempt, breeze = asyncio.run(run_demo(dataset_path, config=cfg))
    print(format_comparison_table(naive, no_preempt, breeze, config=cfg))


if __name__ == "__main__":
    main()
