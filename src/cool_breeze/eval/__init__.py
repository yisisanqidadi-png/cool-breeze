"""BreezeBench-v1 evaluation, multi-baseline ablation, and benchmark reporting."""

from __future__ import annotations

from cool_breeze.eval.baselines import (
    FixedWindowBatcher,
    FixedWindowConfig,
    HybridSpilloverProvider,
)
from cool_breeze.eval.metrics import (
    DEFAULT_BASELINES,
    DEFAULT_SCENARIOS,
    AlertQualityMetrics,
    BaselineId,
    BaselineSuiteSummary,
    BreezeBenchSuiteReport,
    EfficiencyMetrics,
    LatencyQuantiles,
    ScenarioId,
    ScenarioRunResult,
    compute_latency_quantiles,
    percentile_nearest_rank,
    safe_f1,
)
from cool_breeze.eval.report import format_suite_markdown, save_suite_report
from cool_breeze.eval.runner import run_breezebench_suite, run_scenario_baseline
from cool_breeze.eval.scenarios import (
    FeedbackKind,
    ScenarioDataset,
    build_all_scenarios,
    build_s1_burst_noise,
    build_s2_cross_source,
    build_s3_preemption,
    build_s4_focus_etiquette,
    build_s5_feedback_adaptation,
    build_scenario,
    save_breezebench_suite,
    save_scenario_jsonl,
)

__all__ = [
    "AlertQualityMetrics",
    "BaselineId",
    "BaselineSuiteSummary",
    "BreezeBenchSuiteReport",
    "DEFAULT_BASELINES",
    "DEFAULT_SCENARIOS",
    "EfficiencyMetrics",
    "FeedbackKind",
    "FixedWindowBatcher",
    "FixedWindowConfig",
    "HybridSpilloverProvider",
    "LatencyQuantiles",
    "ScenarioDataset",
    "ScenarioId",
    "ScenarioRunResult",
    "build_all_scenarios",
    "build_s1_burst_noise",
    "build_s2_cross_source",
    "build_s3_preemption",
    "build_s4_focus_etiquette",
    "build_s5_feedback_adaptation",
    "build_scenario",
    "compute_latency_quantiles",
    "format_suite_markdown",
    "percentile_nearest_rank",
    "run_breezebench_suite",
    "run_scenario_baseline",
    "safe_f1",
    "save_breezebench_suite",
    "save_scenario_jsonl",
    "save_suite_report",
]
