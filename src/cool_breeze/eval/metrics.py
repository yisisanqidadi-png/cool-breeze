"""Quantitative schemas and statistical aggregators for BreezeBench-v1 (Sprint 2 v0.3)."""

from __future__ import annotations

import math
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class BaselineId(StrEnum):
    """Canonical evaluation & ablation baselines for BreezeBench-v1."""

    B0_NAIVE = "B0_naive"
    B1_FIXED_WINDOW = "B1_fixed_window"
    B2A_NO_PREEMPT = "B2a_no_preempt"
    B2B_NO_L1 = "B2b_no_l1"
    B3_COOL_BREEZE = "B3_cool_breeze"
    B4_HYBRID_SPILLOVER = "B4_hybrid_spillover"


DEFAULT_BASELINES: tuple[BaselineId, ...] = (
    BaselineId.B0_NAIVE,
    BaselineId.B1_FIXED_WINDOW,
    BaselineId.B2A_NO_PREEMPT,
    BaselineId.B2B_NO_L1,
    BaselineId.B3_COOL_BREEZE,
    BaselineId.B4_HYBRID_SPILLOVER,
)


class ScenarioId(StrEnum):
    """Standard stress scenarios in BreezeBench-v1 (S1–S5) and BreezeBench-v2 (S1–S7)."""

    S1_BURST_NOISE = "S1_burst_noise"
    S2_CROSS_SOURCE = "S2_cross_source_escalation"
    S3_PREEMPTION = "S3_fg_bg_preemption"
    S4_FOCUS_ETIQUETTE = "S4_focus_etiquette_cooldown"
    S5_FEEDBACK_ADAPTATION = "S5_feedback_adaptation"
    S6_MULTIMODAL_CHAT_RULES = "S6_multimodal_chat_rules"
    S7_ADVERSARIAL_HARD_CASES = "S7_adversarial_hard_cases"


DEFAULT_SCENARIOS: tuple[ScenarioId, ...] = (
    ScenarioId.S1_BURST_NOISE,
    ScenarioId.S2_CROSS_SOURCE,
    ScenarioId.S3_PREEMPTION,
    ScenarioId.S4_FOCUS_ETIQUETTE,
    ScenarioId.S5_FEEDBACK_ADAPTATION,
)

V2_SCENARIOS: tuple[ScenarioId, ...] = (
    *DEFAULT_SCENARIOS,
    ScenarioId.S6_MULTIMODAL_CHAT_RULES,
    ScenarioId.S7_ADVERSARIAL_HARD_CASES,
)

FailureCaseType = Literal[
    "false_negative_interrupt",
    "false_positive_interrupt",
    "false_negative_defer",
    "duplicate_spam_interrupt",
]


class FailureCaseRecord(BaseModel):
    """Structured error analysis entry for honest Failure Case Analysis (Deliverable 3)."""

    model_config = ConfigDict(frozen=True)

    scenario_id: ScenarioId
    baseline: BaselineId
    event_id: str
    source: str
    channel_id: str
    failure_type: FailureCaseType
    expected_action: str
    actual_action: str
    stage: str
    adversarial_category: str = ""
    content_preview: str
    diagnosis: str


def percentile_nearest_rank(values: list[float], pct: float) -> float:
    """Compute deterministic nearest-rank percentile in [0, 100]."""
    if not values:
        return 0.0
    if pct <= 0.0:
        return round(min(values), 2)
    if pct >= 100.0:
        return round(max(values), 2)
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(ordered[idx], 2)


def safe_f1(precision: float, recall: float) -> float:
    """Harmonic mean of precision and recall, returning 0.0 when both are zero."""
    denom = precision + recall
    if denom <= 0.0:
        return 0.0
    return round((2.0 * precision * recall) / denom, 4)


class LatencyQuantiles(BaseModel):
    """Queue-wait or end-to-end latency summary including P50, P95, and P99."""

    model_config = ConfigDict(frozen=True)

    count: int = Field(default=0, ge=0)
    total_expected: int = Field(default=0, ge=0)
    mean_ms: float = Field(default=0.0, ge=0.0)
    p50_ms: float = Field(default=0.0, ge=0.0)
    p95_ms: float = Field(default=0.0, ge=0.0)
    p99_ms: float = Field(default=0.0, ge=0.0)
    max_ms: float = Field(default=0.0, ge=0.0)


def compute_latency_quantiles(
    samples_ms: list[float],
    *,
    total_expected: int | None = None,
) -> LatencyQuantiles:
    """Build `LatencyQuantiles` from observed millisecond samples."""
    expected = len(samples_ms) if total_expected is None else max(0, total_expected)
    if not samples_ms:
        return LatencyQuantiles(count=0, total_expected=expected)
    clean = [max(0.0, float(v)) for v in samples_ms]
    return LatencyQuantiles(
        count=len(clean),
        total_expected=expected,
        mean_ms=round(sum(clean) / len(clean), 2),
        p50_ms=percentile_nearest_rank(clean, 50.0),
        p95_ms=percentile_nearest_rank(clean, 95.0),
        p99_ms=percentile_nearest_rank(clean, 99.0),
        max_ms=round(max(clean), 2),
    )


class AlertQualityMetrics(BaseModel):
    """Notification accuracy, focus-state etiquette, and anti-harassment metrics.

    Methodology (immune to episode-bundling bias):
    - `interrupt_recall` uses the fixed matched-cohort ground-truth urgent raw events
      (`gt_interrupt_events`, identical across B0..B4) as denominator.
    - `interrupt_precision` uses actual delivered `INTERRUPT` notifications
      (`interrupt_alerts_delivered`) as denominator: an alert is true iff its episode
      covers at least one not-yet-alerted ground-truth `interrupt` event.
    - `defer_recall` tracks ground-truth `defer_digest` events properly routed to
      `DEFER_DIGEST` (neither dropped as `SILENT_LOG` nor falsely blasted as `INTERRUPT`).
    - `actionable_{precision,recall,f1}` aggregates exact-tier matches across both
      `INTERRUPT` and `DEFER_DIGEST` notifications vs ground-truth actionable events.
    - `false_interruption_rate` (FIR) divides unwarranted `INTERRUPT` notifications
      fired while `focus_state in {DEEP_WORK, IN_MEETING}` by the fixed matched-cohort
      count of busy-focus non-urgent raw events (`busy_non_urgent_events`), clamped to [0, 1].
    """

    model_config = ConfigDict(frozen=True)

    gt_interrupt_events: int = Field(default=0, ge=0)
    recalled_interrupt_events: int = Field(default=0, ge=0)
    interrupt_alerts_delivered: int = Field(default=0, ge=0)
    true_interrupt_alerts: int = Field(default=0, ge=0)
    false_interrupt_alerts: int = Field(default=0, ge=0)
    duplicate_spam_interrupts: int = Field(default=0, ge=0)
    interrupt_precision: float = Field(default=0.0, ge=0.0, le=1.0)
    interrupt_recall: float = Field(default=0.0, ge=0.0, le=1.0)
    interrupt_f1: float = Field(default=0.0, ge=0.0, le=1.0)

    gt_defer_events: int = Field(default=0, ge=0)
    recalled_defer_events: int = Field(default=0, ge=0)
    defer_alerts_enqueued: int = Field(default=0, ge=0)
    true_defer_alerts: int = Field(default=0, ge=0)
    defer_recall: float = Field(default=0.0, ge=0.0, le=1.0)

    gt_actionable_events: int = Field(default=0, ge=0)
    recalled_actionable_events: int = Field(default=0, ge=0)
    actionable_alerts_delivered: int = Field(default=0, ge=0)
    true_actionable_alerts: int = Field(default=0, ge=0)
    actionable_precision: float = Field(default=0.0, ge=0.0, le=1.0)
    actionable_recall: float = Field(default=0.0, ge=0.0, le=1.0)
    actionable_f1: float = Field(default=0.0, ge=0.0, le=1.0)

    busy_non_urgent_events: int = Field(default=0, ge=0)
    focus_interrupt_alerts: int = Field(default=0, ge=0)
    focus_false_interrupt_alerts: int = Field(default=0, ge=0)
    false_interruption_rate: float = Field(default=0.0, ge=0.0, le=1.0)


class EfficiencyMetrics(BaseModel):
    """Funnel filtering, token economy, scheduler preemption, and spillover telemetry."""

    model_config = ConfigDict(frozen=True)

    raw_events: int = Field(default=0, ge=0)
    evaluable_background_events: int = Field(default=0, ge=0)
    foreground_queries: int = Field(default=0, ge=0)
    focus_updates: int = Field(default=0, ge=0)

    l0_dropped_noise: int = Field(default=0, ge=0)
    l0_dropped_duplicates: int = Field(default=0, ge=0)
    l0_episodes_emitted: int = Field(default=0, ge=0)

    l1_dropped_low_score: int = Field(default=0, ge=0)
    l1_dropped_suppressed: int = Field(default=0, ge=0)
    l1_promoted_urgent: int = Field(default=0, ge=0)

    llm_calls_started: int = Field(default=0, ge=0)
    llm_calls_completed: int = Field(default=0, ge=0)
    llm_calls_cancelled: int = Field(default=0, ge=0)
    local_llm_calls: int = Field(default=0, ge=0)
    cloud_spillover_calls: int = Field(default=0, ge=0)
    cloud_spillover_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    privacy_leaked_calls: int = Field(default=0, ge=0)

    call_compression_ratio: float = Field(default=1.0, ge=0.0)
    call_reduction_pct_vs_b0: float | None = None

    total_prompt_tokens: int = Field(default=0, ge=0)
    total_completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    wasted_tokens_from_cancelled: int = Field(default=0, ge=0)
    token_savings_pct_vs_b0: float | None = None

    preemptions: int = Field(default=0, ge=0)
    promotions: int = Field(default=0, ge=0)
    coalesced_requests: int = Field(default=0, ge=0)
    shed_requests: int = Field(default=0, ge=0)
    max_observed_local_concurrency: int = Field(default=0, ge=0)
    max_observed_total_concurrency: int = Field(default=0, ge=0)


class ScenarioRunResult(BaseModel):
    """Complete evaluation outcome for one `(scenario_id, baseline)` pair."""

    model_config = ConfigDict(frozen=True)

    scenario_id: ScenarioId
    baseline: BaselineId
    provider_name: str
    quality: AlertQualityMetrics
    efficiency: EfficiencyMetrics
    p0_queue_wait: LatencyQuantiles
    p0_e2e: LatencyQuantiles
    p1_queue_wait: LatencyQuantiles
    p1_e2e: LatencyQuantiles
    gt_urgent_e2e: LatencyQuantiles
    deferred_flushed: int = Field(default=0, ge=0)
    feedback_applied: int = Field(default=0, ge=0)
    auto_suppressed_topics: int = Field(default=0, ge=0)
    cross_source_linked_decisions: int = Field(default=0, ge=0)
    chat_rules_applied: int = Field(default=0, ge=0)
    l1_backend_name: str = "bilingual_lexical_v1"
    failure_cases: list[FailureCaseRecord] = Field(default_factory=list)
    simulated_duration_ms: int = Field(default=0, ge=0)
    wall_elapsed_ms: float = Field(default=0.0, ge=0.0)

    # Raw sample vectors retained for exact micro-pooled suite quantile aggregation
    raw_p0_queue_waits_ms: list[float] = Field(default_factory=list)
    raw_p0_e2e_ms: list[float] = Field(default_factory=list)
    raw_p1_queue_waits_ms: list[float] = Field(default_factory=list)
    raw_p1_e2e_ms: list[float] = Field(default_factory=list)
    raw_gt_urgent_e2e_ms: list[float] = Field(default_factory=list)
    raw_bg_e2e_ms: list[float] = Field(default_factory=list)
    l2_silent_count: int = Field(default=0, ge=0)


class BaselineSuiteSummary(BaseModel):
    """Micro-pooled aggregate summary of a single baseline across all evaluated scenarios."""

    model_config = ConfigDict(frozen=True)

    baseline: BaselineId
    scenarios_evaluated: int = Field(ge=1)
    quality: AlertQualityMetrics
    efficiency: EfficiencyMetrics
    p0_queue_wait: LatencyQuantiles
    p0_e2e: LatencyQuantiles
    p1_queue_wait: LatencyQuantiles
    p1_e2e: LatencyQuantiles
    gt_urgent_e2e: LatencyQuantiles
    deferred_flushed: int = Field(default=0, ge=0)
    feedback_applied: int = Field(default=0, ge=0)
    auto_suppressed_topics: int = Field(default=0, ge=0)
    cross_source_linked_decisions: int = Field(default=0, ge=0)


class BreezeBenchSuiteReport(BaseModel):
    """Full BreezeBench-v1 / v2 multi-scenario x multi-baseline evaluation report."""

    model_config = ConfigDict(frozen=True)

    benchmark_version: str = "BreezeBench-v1"
    execution_mode: str = "deterministic_sim"
    provider_name: str
    l1_backend_name: str = "bilingual_lexical_v1"
    fixed_window_ms: int = Field(default=15_000, ge=1)
    local_max_concurrency: int = Field(default=1, ge=1)
    ttft_ms: float = Field(default=378.0, ge=0.0)
    decode_tokens_per_sec: float = Field(default=21.6, gt=0.0)
    scenarios: list[ScenarioId]
    baselines: list[BaselineId]
    runs: list[ScenarioRunResult]
    baseline_summaries: list[BaselineSuiteSummary]


class RealCaptureBaselineResult(BaseModel):
    """Evaluation telemetry of one baseline replayed on an unlabeled real captured trace."""

    model_config = ConfigDict(frozen=True)

    baseline: BaselineId
    l1_backend_name: str = "bilingual_lexical_v1"
    raw_events: int = Field(default=0, ge=0)
    background_events: int = Field(default=0, ge=0)
    focus_updates: int = Field(default=0, ge=0)
    l0_dropped_noise: int = Field(default=0, ge=0)
    l0_dropped_duplicates: int = Field(default=0, ge=0)
    l0_episodes_emitted: int = Field(default=0, ge=0)
    l1_dropped_low_score: int = Field(default=0, ge=0)
    l1_dropped_suppressed: int = Field(default=0, ge=0)
    l1_promoted_urgent: int = Field(default=0, ge=0)
    llm_calls_started: int = Field(default=0, ge=0)
    call_reduction_pct_vs_b0: float | None = None
    total_prompt_tokens: int = Field(default=0, ge=0)
    total_completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    token_savings_pct_vs_b0: float | None = None
    l2_interrupts: int = Field(default=0, ge=0)
    l2_deferred: int = Field(default=0, ge=0)
    l2_silent: int = Field(default=0, ge=0)
    deferred_flushed: int = Field(default=0, ge=0)
    p95_decision_latency_ms: float = Field(default=0.0, ge=0.0)
    simulated_duration_ms: int = Field(default=0, ge=0)


class RealCaptureEvalReport(BaseModel):
    """Anonymized real-world trace replay benchmark comparing B0..B3 on captured daily logs."""

    model_config = ConfigDict(frozen=True)

    trace_path: str
    provider_name: str
    total_events: int = Field(default=0, ge=0)
    background_events: int = Field(default=0, ge=0)
    focus_updates: int = Field(default=0, ge=0)
    duration_ms: int = Field(default=0, ge=0)
    peak_bg_events_per_min: int = Field(default=0, ge=0)
    skipped_corrupt_lines: int = Field(default=0, ge=0)
    clamped_non_monotonic: int = Field(default=0, ge=0)
    by_source: dict[str, int] = Field(default_factory=dict)
    focus_state_counts: dict[str, int] = Field(default_factory=dict)
    baselines: list[RealCaptureBaselineResult] = Field(default_factory=list)
