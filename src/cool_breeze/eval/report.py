"""Markdown and JSON report formatting for BreezeBench-v1 / BreezeBench-v2 suites."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from cool_breeze.eval.metrics import (
    V2_SCENARIOS,
    BaselineId,
    BreezeBenchSuiteReport,
    FailureCaseRecord,
    RealCaptureEvalReport,
    ScenarioId,
)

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


def _escape_md_cell(text: str) -> str:
    return " ".join(text.replace("|", "\\|").splitlines()).strip()


def format_failure_cases_markdown(
    report: BreezeBenchSuiteReport,
    *,
    target_baseline: BaselineId = BaselineId.B3_COOL_BREEZE,
) -> str:
    """Render honest Failure Case Analysis section for Track 5.1 Deliverable 3."""
    target_runs = [r for r in report.runs if r.baseline == target_baseline]
    if target_runs:
        target_label = f"`{target_baseline.value}`"
    else:
        target_runs = list(report.runs)
        target_label = ", ".join(f"`{b.value}`" for b in report.baselines)
    cases: list[FailureCaseRecord] = [fc for r in target_runs for fc in r.failure_cases]
    if not cases:
        return ""

    by_type = Counter(fc.failure_type for fc in cases)
    by_stage = Counter(fc.stage for fc in cases)
    lines: list[str] = [
        "## 3. 失败案例分析（Failure Case Analysis — Track 5.1 Deliverable 3）",
        "",
        (
            f"- **分析对象**: {target_label}（L1 后端 `{report.l1_backend_name}`），"
            f"共检出 **{len(cases)}** 例失败样本"
            f"（`FN-interrupt={by_type['false_negative_interrupt']}`, "
            f"`FP-interrupt={by_type['false_positive_interrupt']}`, "
            f"`FN-defer={by_type['false_negative_defer']}`, "
            f"`dup-spam={by_type['duplicate_spam_interrupt']}`）"
        ),
        (
            "- **失败阶段分布**: "
            + ", ".join(f"`{stage}={cnt}`" for stage, cnt in sorted(by_stage.items()))
        ),
        "",
        "| 场景 | 事件 ID | 失败类型 | 发生阶段 | 预期 → 实际 | 事件内容摘要 | 根因诊断与演进方向 |",
        "| :--- | :--- | :--- | :--- | :---: | :--- | :--- |",
    ]
    for fc in cases:
        lines.append(
            f"| `{fc.scenario_id.value}` | `{fc.event_id}` | `{fc.failure_type}` | `{fc.stage}` | "
            f"`{fc.expected_action}` → `{fc.actual_action}` | "
            f"{_escape_md_cell(fc.content_preview[:72])} | {_escape_md_cell(fc.diagnosis)} |"
        )

    lines.extend(
        [
            "",
            "### 工程边界与改进路径总结",
            "1. **零词法重叠口语化急事漏报（FN）**：纯词法 `BilingualLexicalBackend` 无法匹配未出现显式故障词的口语表达（如“结算通道大面积卡单 / 主控盒灯全变红”）。这正是引入 **`2B-Lite` 可选 `[neural]` L1 后端（OpenVINO NPU / ONNX CPU INT8 + `bge-small-zh-v1.5`）** 的直接结构动机。",
            "2. **反讽与历史复盘误报（FP）**：规则快速通道与确定性仿真 L2 容易被句中出现的“线上故障 / 连接池耗尽”字面关键词误触发；在真机部署下由本地 `Qwen3-4B` L2 结合语用与时态判断可显著压低此类误报，并可在后续 L1 中补充复盘/归档过去时抑制特征。",
            "",
        ]
    )
    return "\n".join(lines)


def format_suite_markdown(report: BreezeBenchSuiteReport) -> str:
    """Render a publication-ready Markdown ablation report for `BreezeBenchSuiteReport`."""
    sc_range = (
        f"S1–S{len(report.scenarios)}"
        if report.scenarios and tuple(report.scenarios) == V2_SCENARIOS[: len(report.scenarios)]
        else f"{len(report.scenarios)} Scenarios"
    )
    lines: list[str] = [
        f"# {report.benchmark_version} — 多场景全量消融评测报告",
        "",
        f"- **执行模式**: `{report.execution_mode}`（确定性 `ManualClock`）",
        (
            f"- **本地参考后端**: `{report.provider_name}`"
            f"（`local_max_concurrency={report.local_max_concurrency}`, "
            f"`TTFT={report.ttft_ms:.0f}ms`, `decode={report.decode_tokens_per_sec:.1f} tok/s`）"
        ),
        f"- **L1 语义后端**: `{report.l1_backend_name}`",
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

    lines.extend(["", f"## 2. 分场景细粒度表现（{sc_range} Per-Scenario Breakdown）", ""])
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

    fc_md = format_failure_cases_markdown(report)
    if fc_md:
        lines.append(fc_md)

    return "\n".join(lines).rstrip() + "\n"


def format_neural_ablation_markdown(
    lexical_report: BreezeBenchSuiteReport,
    neural_report: BreezeBenchSuiteReport,
    neural_info: dict[str, Any],
) -> str:
    """Render honest 2B-Lite Lexical vs Neural L1 backend ablation & NPU probe section."""
    if not lexical_report.baseline_summaries or not neural_report.baseline_summaries:
        return ""
    lex_b3 = next(
        (s for s in lexical_report.baseline_summaries if s.baseline == BaselineId.B3_COOL_BREEZE),
        lexical_report.baseline_summaries[-1],
    )
    neu_b3 = next(
        (s for s in neural_report.baseline_summaries if s.baseline == BaselineId.B3_COOL_BREEZE),
        neural_report.baseline_summaries[-1],
    )
    bl_heading = lex_b3.baseline.value
    active_tier = neural_info.get("active_tier", "lexical_fallback")
    active_device = neural_info.get("active_device", "cpu_lexical")
    is_neural = bool(neural_info.get("is_neural_active", False))
    fallback_reason = neural_info.get("fallback_reason")

    lex_s7_l1_drops = sum(
        1
        for r in lexical_report.runs
        if r.baseline == lex_b3.baseline and r.scenario_id == ScenarioId.S7_ADVERSARIAL_HARD_CASES
        for fc in r.failure_cases
        if fc.stage == "l1_dropped" and fc.failure_type == "false_negative_interrupt"
    )
    neu_s7_l1_drops = sum(
        1
        for r in neural_report.runs
        if r.baseline == neu_b3.baseline and r.scenario_id == ScenarioId.S7_ADVERSARIAL_HARD_CASES
        for fc in r.failure_cases
        if fc.stage == "l1_dropped" and fc.failure_type == "false_negative_interrupt"
    )
    has_s7 = any(
        r.scenario_id == ScenarioId.S7_ADVERSARIAL_HARD_CASES for r in lexical_report.runs
    )

    lines = [
        "## 4. `2B-Lite` L1 后端消融与 Intel NPU / ONNX CPU 硬件探针",
        "",
        f"- **激活层级 (`active_tier`)**: `{active_tier}`（设备: `{active_device}`，零 Arc 130T iGPU 显存争抢: `{neural_info.get('zero_igpu_contention', True)}`）",
        f"- **神经模型就绪状态**: `{'已启用真实稠密向量模型 (' + str(neural_info.get('model_name', 'BAAI/bge-small-zh-v1.5')) + ')' if is_neural else '未安装可选 [neural] 依赖或本地 bge-small-zh-v1.5 权重，已自动降级为词法兜底（诚实回退）'}`",
    ]
    if has_s7 and is_neural:
        if neu_s7_l1_drops < lex_s7_l1_drops:
            delta_note = (
                "本次离线消融中，真实神经向量减少了 S7 紧急事件 L1 阶段漏报；"
                "端到端联合真机 LLM 的独立硬件验证另见 `docs/REAL_HARDWARE_V05_REPORT.md`"
            )
        elif neu_s7_l1_drops == lex_s7_l1_drops:
            delta_note = "本次离线消融中 S7 紧急事件 L1 漏报数未变化（需检查阈值或模型权重）"
        else:
            delta_note = "本次离线消融中 S7 紧急事件 L1 漏报数上升（需复核校准参数）"
        lines.append(
            f"- **S7 紧急事件 L1 漏报变化 (`l1_dropped` FN)**: `{lex_s7_l1_drops} → {neu_s7_l1_drops}`（{delta_note}）"
        )
    if fallback_reason:
        lines.append(f"- **降级诊断**: `{fallback_reason}`")
    lines.extend(
        [
            "- **启用真实 NPU / ONNX INT8 命令**: `pip install -e \".[neural]\"` 并放置 `BAAI/bge-small-zh-v1.5`（OpenVINO IR 或 FP32/INT8 ONNX + `tokenizer.json`）至 `models/bge-small-zh-v1.5`（或设置 `COOL_BREEZE_MODEL_DIR`）后执行 `cool-breeze bench --suite v2 --ablate-neural`。",
            "",
            f"| {bl_heading} L1 后端配置 | 激活模式 | LLM 调用 (vs B0) | 总 Token (vs B0) | 急事 P / R / F1 | FIR | L1 丢弃 / 提权 | S7 L1 漏报 |",
            "| :--- | :---: | ---: | ---: | :---: | ---: | :---: | :---: |",
            (
                f"| 默认零依赖词法 (`{lexical_report.l1_backend_name}`) | `lexical` | "
                f"{lex_b3.efficiency.llm_calls_started} ({_fmt_signed_change_vs_b0(lex_b3.efficiency.call_reduction_pct_vs_b0)}) | "
                f"{lex_b3.efficiency.total_tokens:,} ({_fmt_signed_change_vs_b0(lex_b3.efficiency.token_savings_pct_vs_b0)}) | "
                f"{lex_b3.quality.interrupt_precision:.2f} / {lex_b3.quality.interrupt_recall:.2f} / **{lex_b3.quality.interrupt_f1:.2f}** | "
                f"{_fmt_pct(lex_b3.quality.false_interruption_rate)} | "
                f"{lex_b3.efficiency.l1_dropped_low_score}({lex_b3.efficiency.l1_dropped_suppressed}) / {lex_b3.efficiency.l1_promoted_urgent} | "
                f"{lex_s7_l1_drops if has_s7 else '—'} |"
            ),
            (
                f"| `2B-Lite` 神经后端 (`{neural_report.l1_backend_name}`) | `{active_tier}` | "
                f"{neu_b3.efficiency.llm_calls_started} ({_fmt_signed_change_vs_b0(neu_b3.efficiency.call_reduction_pct_vs_b0)}) | "
                f"{neu_b3.efficiency.total_tokens:,} ({_fmt_signed_change_vs_b0(neu_b3.efficiency.token_savings_pct_vs_b0)}) | "
                f"{neu_b3.quality.interrupt_precision:.2f} / {neu_b3.quality.interrupt_recall:.2f} / **{neu_b3.quality.interrupt_f1:.2f}** | "
                f"{_fmt_pct(neu_b3.quality.false_interruption_rate)} | "
                f"{neu_b3.efficiency.l1_dropped_low_score}({neu_b3.efficiency.l1_dropped_suppressed}) / {neu_b3.efficiency.l1_promoted_urgent} | "
                f"**{neu_s7_l1_drops}** |" if has_s7 else
                f"| `2B-Lite` 神经后端 (`{neural_report.l1_backend_name}`) | `{active_tier}` | "
                f"{neu_b3.efficiency.llm_calls_started} ({_fmt_signed_change_vs_b0(neu_b3.efficiency.call_reduction_pct_vs_b0)}) | "
                f"{neu_b3.efficiency.total_tokens:,} ({_fmt_signed_change_vs_b0(neu_b3.efficiency.token_savings_pct_vs_b0)}) | "
                f"{neu_b3.quality.interrupt_precision:.2f} / {neu_b3.quality.interrupt_recall:.2f} / **{neu_b3.quality.interrupt_f1:.2f}** | "
                f"{_fmt_pct(neu_b3.quality.false_interruption_rate)} | "
                f"{neu_b3.efficiency.l1_dropped_low_score}({neu_b3.efficiency.l1_dropped_suppressed}) / {neu_b3.efficiency.l1_promoted_urgent} | — |"
            ),
            "",
        ]
    )
    return "\n".join(lines)


def format_real_capture_markdown(
    real_report: RealCaptureEvalReport,
    *,
    section_title: str = "## 5. 真实两日桌面采集轨迹回放评测（Real-World Capture Trace）",
) -> str:
    """Render anonymized real-capture replay evaluation metrics."""
    src_summary = ", ".join(f"`{k}={v}`" for k, v in sorted(real_report.by_source.items()))
    focus_summary = ", ".join(
        f"`{k}={v}`" for k, v in sorted(real_report.focus_state_counts.items())
    )
    dur_min = real_report.duration_ms / 60_000.0
    lines = [
        section_title,
        "",
        f"- **脱敏轨迹**: `{real_report.trace_path}`（共 **{real_report.total_events}** 条真实事件，压缩归零后仿真时长 `{dur_min:.1f} min`，峰值背景流 `{real_report.peak_bg_events_per_min} 条/分钟`）",
        f"- **事件来源分布**: {src_summary}",
        f"- **专注态采样分布**: {focus_summary or 'N/A'}",
        f"- **容错清洗统计**: 跳过截断损坏行 `{real_report.skipped_corrupt_lines}`，单调时间戳钳制 `{real_report.clamped_non_monotonic}`（原始文件仅存于本地 `.gitignore`，绝不上传）。",
        "",
        "| 基线配置 | 背景事件数 | L0 去噪/去重 | L0 合并片段 | L1 拦截 | LLM 调用 (vs B0) | 总 Token (vs B0) | L2 动作 (打断/延后/静默) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for b in real_report.baselines:
        label = _baseline_label(b.baseline, 15_000)
        calls_col = (
            f"{b.llm_calls_started}"
            if b.baseline == BaselineId.B0_NAIVE
            else f"{b.llm_calls_started} ({_fmt_signed_change_vs_b0(b.call_reduction_pct_vs_b0)})"
        )
        tok_col = (
            f"{b.total_tokens:,}"
            if b.baseline == BaselineId.B0_NAIVE
            else f"{b.total_tokens:,} ({_fmt_signed_change_vs_b0(b.token_savings_pct_vs_b0)})"
        )
        lines.append(
            f"| {label} | {b.background_events} | {b.l0_dropped_noise}/{b.l0_dropped_duplicates} | "
            f"{b.l0_episodes_emitted} | {b.l1_dropped_low_score + b.l1_dropped_suppressed} | "
            f"{calls_col} | {tok_col} | {b.l2_interrupts} / {b.l2_deferred} / {b.l2_silent} |"
        )
    lines.append("")
    return "\n".join(lines)


def save_suite_report(
    report: BreezeBenchSuiteReport,
    *,
    json_path: str | Path | None = None,
    md_path: str | Path | None = None,
    extra_markdown_sections: list[str] | None = None,
    extra_json_fields: dict[str, Any] | None = None,
) -> None:
    """Persist `BreezeBenchSuiteReport` as formatted JSON and/or Markdown."""
    if json_path is not None:
        jp = Path(json_path)
        jp.parent.mkdir(parents=True, exist_ok=True)
        if extra_json_fields:
            import json

            payload = report.model_dump(mode="json")
            payload.update(extra_json_fields)
            jp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        else:
            jp.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    if md_path is not None:
        mp = Path(md_path)
        mp.parent.mkdir(parents=True, exist_ok=True)
        md = format_suite_markdown(report)
        if extra_markdown_sections:
            md = md.rstrip() + "\n\n" + "\n\n".join(s.strip() for s in extra_markdown_sections if s.strip()) + "\n"
        mp.write_text(md, encoding="utf-8")


__all__ = [
    "format_failure_cases_markdown",
    "format_neural_ablation_markdown",
    "format_real_capture_markdown",
    "format_suite_markdown",
    "save_suite_report",
]
