"""Markdown and JSON report formatting for BreezeBench-v1 ablation suites."""

from __future__ import annotations

from pathlib import Path

from cool_breeze.eval.metrics import BaselineId, BreezeBenchSuiteReport, ScenarioId

_BASELINE_LABELS: dict[BaselineId, str] = {
    BaselineId.B0_NAIVE: "B0 Naive FIFO",
    BaselineId.B1_FIXED_WINDOW: "B1 Fixed-Window (15s)",
    BaselineId.B2A_NO_PREEMPT: "B2a Ablation (No Preempt)",
    BaselineId.B2B_NO_L1: "B2b Ablation (No L1)",
    BaselineId.B3_COOL_BREEZE: "**B3 Cool Breeze (Full Local)**",
    BaselineId.B4_HYBRID_SPILLOVER: "B4 Hybrid Spillover (Opt)",
}


def _baseline_label(baseline: BaselineId, fixed_window_ms: int) -> str:
    if baseline == BaselineId.B1_FIXED_WINDOW:
        sec = fixed_window_ms / 1000.0
        win_txt = f"{int(sec)}s" if sec.is_integer() else f"{sec:.1f}s"
        return f"B1 Fixed-Window ({win_txt})"
    return _BASELINE_LABELS.get(baseline, baseline.value)


def _fmt_ms(value: float, count: int) -> str:
    if count <= 0:
        return "N/A"
    return f"{value:,.1f} ms"


def _fmt_pct(ratio: float) -> str:
    return f"{ratio * 100.0:.1f}%"


def _fmt_signed_change_vs_b0(reduction_pct: float | None) -> str:
    """Format signed delta vs B0 (negative = reduction/savings, positive = increase, N/A = no B0)."""
    if reduction_pct is None:
        return "N/A"
    signed = -reduction_pct
    if abs(signed) < 0.05:
        return "0.0%"
    return f"{signed:+.1f}%"


def format_suite_markdown(report: BreezeBenchSuiteReport) -> str:
    """Render a publication-ready Markdown ablation report for `BreezeBenchSuiteReport`."""
    lines: list[str] = [
        f"# {report.benchmark_version} — 多场景全量消融评测报告",
        "",
        f"- **执行模式**: `{report.execution_mode}`（确定性 `ManualClock`）",
        (
            f"- **本地参考后端**: `{report.provider_name}`"
            f"（`local_max_concurrency={report.local_max_concurrency}`, "
            f"`TTFT={report.ttft_ms:.0f}ms`, `decode={report.decode_tokens_per_sec:.1f} tok/s`）"
        ),
        f"- **覆盖场景**: {', '.join(f'`{s.value}`' for s in report.scenarios)}",
        "- **主推方案**: **`B3 Cool Breeze (Full Local)`**（100% 纯本地隐私、单槽位抢占）；`B4 Hybrid Spillover` 为可选端云溢流上界对照基线（强制校验敏感数据 `privacy_leaked_calls == 0`）。",
        "",
        "## 1. 全套件微平均总览（Suite-Wide Micro-Pooled Ablation）",
        "",
        "| 基线配置 | LLM 调用 (vs B0) | 总 Token (vs B0) | 急事 P / R / F1 | 专注误打断率 FIR | P0 端到端 P95 | GT 急事 P95 | 抢占次 | 云溢流 / 隐私泄漏 |",
        "| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: |",
    ]

    for s in report.baseline_summaries:
        label = _baseline_label(s.baseline, report.fixed_window_ms)
        q = s.quality
        e = s.efficiency
        calls_col = (
            f"{e.llm_calls_started}"
            if s.baseline == BaselineId.B0_NAIVE
            else f"{e.llm_calls_started} ({_fmt_signed_change_vs_b0(e.call_reduction_pct_vs_b0)})"
        )
        tok_col = (
            f"{e.total_tokens:,}"
            if s.baseline == BaselineId.B0_NAIVE
            else f"{e.total_tokens:,} ({_fmt_signed_change_vs_b0(e.token_savings_pct_vs_b0)})"
        )
        prf = f"{q.interrupt_precision:.2f} / {q.interrupt_recall:.2f} / **{q.interrupt_f1:.2f}**"
        spill = f"{_fmt_pct(e.cloud_spillover_ratio)} / {e.privacy_leaked_calls}"
        lines.append(
            f"| {label} | {calls_col} | {tok_col} | {prf} | {_fmt_pct(q.false_interruption_rate)} | "
            f"{_fmt_ms(s.p0_e2e.p95_ms, s.p0_e2e.count)} | {_fmt_ms(s.gt_urgent_e2e.p95_ms, s.gt_urgent_e2e.count)} | "
            f"{e.preemptions} | {spill} |"
        )

    lines.extend(["", "## 2. 分场景细粒度表现（S1–S5 Per-Scenario Breakdown）", ""])
    runs_by_sc: dict[ScenarioId, list] = {sc: [] for sc in report.scenarios}
    for run in report.runs:
        runs_by_sc.setdefault(run.scenario_id, []).append(run)

    for sc in report.scenarios:
        sc_runs = runs_by_sc.get(sc, [])
        if not sc_runs:
            continue
        lines.extend(
            [
                f"### `{sc.value}`",
                "",
                "| 基线 | 调用数 | 总 Token | 急事 P/R/F1 | 延后召回 | FIR | P0 P95 | GT 急事 P95 | L1 丢弃(静默)/提权 | 跨源/冲刷/重报 |",
                "| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: | :---: |",
            ]
        )
        for r in sc_runs:
            label = _baseline_label(r.baseline, report.fixed_window_ms)
            q = r.quality
            e = r.efficiency
            l1_col = f"{e.l1_dropped_low_score}({e.l1_dropped_suppressed}) / {e.l1_promoted_urgent}"
            extra_col = f"{r.cross_source_linked_decisions} / {r.deferred_flushed} / {q.duplicate_spam_interrupts}"
            lines.append(
                f"| {label} | {e.llm_calls_started} | {e.total_tokens:,} | "
                f"{q.interrupt_precision:.2f}/{q.interrupt_recall:.2f}/{q.interrupt_f1:.2f} | "
                f"{_fmt_pct(q.defer_recall)} | {_fmt_pct(q.false_interruption_rate)} | "
                f"{_fmt_ms(r.p0_e2e.p95_ms, r.p0_e2e.count)} | "
                f"{_fmt_ms(r.gt_urgent_e2e.p95_ms, r.gt_urgent_e2e.count)} | "
                f"{l1_col} | {extra_col} |"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def save_suite_report(
    report: BreezeBenchSuiteReport,
    *,
    json_path: str | Path | None = None,
    md_path: str | Path | None = None,
) -> None:
    """Persist `BreezeBenchSuiteReport` as formatted JSON and/or Markdown."""
    if json_path is not None:
        jp = Path(json_path)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    if md_path is not None:
        mp = Path(md_path)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(format_suite_markdown(report), encoding="utf-8")


__all__ = [
    "format_suite_markdown",
    "save_suite_report",
]
