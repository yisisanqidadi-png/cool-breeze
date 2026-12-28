"""Real-hardware S7 adversarial hard-case evaluation harness for Cool Breeze.

Evaluates S7_adversarial_hard_cases end-to-end through the real Cool Breeze
pipeline (`L0Coalescer -> L1Scorer -> PreemptivePool(max_concurrency=1) -> L2Decider`
with `WorkingMemory` + `PreferenceEngine` in `deep_work` focus state) across
comparable evaluation arms:

1. `lexical_sim`: Default `BilingualLexicalBackend` L1 + `ThrottledSimProvider` L2
   (deterministic baseline reproducing the 5 honest S7 failure cases).
2. `neural_sim`: `NeuralEmbeddingBackend` (2B-Lite OpenVINO NPU -> ONNX CPU ->
   lexical fallback, strictly zero Arc 130T iGPU contention) L1 +
   `ThrottledSimProvider` L2.
3. `neural_live_llm`: `NeuralEmbeddingBackend` L1 + real local `OpenAICompatProvider`
   (e.g. Qwen3-4B via llama-server on Intel Arc 130T Vulkan).
4. `lexical_live_llm` (optional): `BilingualLexicalBackend` L1 + real local
   `OpenAICompatProvider` to isolate L1 vs L2 contribution cleanly.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import shutil
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cool_breeze.core.clock import Clock, ManualClock, RealClock  # noqa: E402
from cool_breeze.core.runtime import ReplayConfig, load_replay_config  # noqa: E402
from cool_breeze.core.schemas import (  # noqa: E402
    EventSource,
    FocusState,
    LLMRequest,
    Priority,
    RawEvent,
    ReminderAction,
)
from cool_breeze.eval.metrics import ScenarioId, safe_f1  # noqa: E402
from cool_breeze.eval.scenarios import build_s7_adversarial_hard_cases  # noqa: E402
from cool_breeze.funnel.l0_coalescer import L0Coalescer  # noqa: E402
from cool_breeze.funnel.l1_scorer import (  # noqa: E402
    DEFAULT_URGENCY_PROTOTYPES,
    BilingualLexicalBackend,
    EmbeddingBackend,
    L1Config,
    L1Scorer,
)
from cool_breeze.funnel.l2_decider import L2Decider  # noqa: E402
from cool_breeze.funnel.neural_backend import (  # noqa: E402
    NeuralEmbeddingBackend,
    NeuralEmbeddingConfig,
    probe_npu_capabilities,
)
from cool_breeze.llm.base import LLMProvider, collect_stream  # noqa: E402
from cool_breeze.llm.openai_compat import OpenAICompatConfig, OpenAICompatProvider  # noqa: E402
from cool_breeze.llm.sim_provider import ThrottledSimProvider  # noqa: E402
from cool_breeze.memory.preference import PreferenceEngine  # noqa: E402
from cool_breeze.memory.store import MemoryStore  # noqa: E402
from cool_breeze.memory.working_memory import WorkingMemory  # noqa: E402
from cool_breeze.scheduler.preemptive_pool import PreemptivePool, SchedulerConfig  # noqa: E402

ArmName = Literal["lexical_sim", "neural_sim", "neural_live_llm", "lexical_live_llm"]

DEFAULT_ARMS: tuple[ArmName, ...] = (
    "lexical_sim",
    "neural_sim",
    "neural_live_llm",
)
ALL_ARMS: tuple[ArmName, ...] = (
    "lexical_sim",
    "neural_sim",
    "neural_live_llm",
    "lexical_live_llm",
)
SIM_ARMS: frozenset[ArmName] = frozenset({"lexical_sim", "neural_sim"})
LIVE_ARMS: frozenset[ArmName] = frozenset({"neural_live_llm", "lexical_live_llm"})

_DEFAULT_REPLAY_CONFIG_PATH = REPO_ROOT / "configs" / "replay_sim.yaml"
_S7_DEEP_WORK_START_MS = 15_000
_S7_DEEP_WORK_END_MS = 165_000


class EventEvalRecord(BaseModel):
    """Per-event evaluation record across L0 -> L1 -> PreemptivePool -> L2."""

    model_config = ConfigDict(frozen=True)

    event_id: str
    source: str
    channel_id: str
    content_preview: str
    adversarial_category: str
    gt_action: str
    l0_action: str
    l1_score: float | None = None
    l1_keep: bool
    l1_promoted: bool = False
    l1_encode_ms: float = Field(default=0.0, ge=0.0)
    l2_called: bool
    l2_ttft_ms: float | None = None
    l2_total_ms: float | None = None
    predicted_action: str
    predicted_urgency: int | None = None
    raw_model_action: str | None = None
    used_json_fallback: bool = False
    l2_reason: str
    interrupt_outcome: Literal["TP", "FP", "FN", "TN"]
    interrupt_match: bool
    action_match: bool
    correct: bool


class ArmSummary(BaseModel):
    """Aggregated accuracy, latency, and hardware contention telemetry for one arm."""

    model_config = ConfigDict(frozen=True)

    arm: ArmName
    l1_backend_name: str
    l2_provider_name: str
    total_events: int = Field(ge=0)
    adversarial_events: int = Field(ge=0)
    ambient_events: int = Field(ge=0)
    tp_count: int = Field(ge=0)
    fn_count: int = Field(ge=0)
    fp_count: int = Field(ge=0)
    tn_count: int = Field(ge=0)
    urgent_precision: float = Field(ge=0.0, le=1.0)
    urgent_recall: float = Field(ge=0.0, le=1.0)
    urgent_f1: float = Field(ge=0.0, le=1.0)
    overall_action_accuracy: float = Field(ge=0.0, le=1.0)
    l0_dropped_count: int = Field(ge=0)
    l1_dropped_count: int = Field(ge=0)
    l1_kept_count: int = Field(ge=0)
    l1_urgent_recall: float = Field(ge=0.0, le=1.0)
    ambient_l2_calls: int = Field(ge=0)
    ambient_fp_count: int = Field(ge=0)
    l1_active_tier: str
    l1_active_device: str
    l1_avg_encode_ms: float = Field(ge=0.0)
    l1_warmup_encode_ms: float = Field(default=0.0, ge=0.0)
    l2_calls: int = Field(ge=0)
    l2_json_fallbacks: int = Field(default=0, ge=0)
    l2_avg_ttft_ms: float = Field(ge=0.0)
    l2_avg_e2e_ms: float = Field(ge=0.0)
    zero_igpu_contention: bool = True
    fallback_reason: str | None = None
    wall_elapsed_ms: float = Field(ge=0.0)


class ArmRunReport(BaseModel):
    """Complete evaluation output for one arm."""

    model_config = ConfigDict(frozen=True)

    summary: ArmSummary
    events: list[EventEvalRecord]


class LiveS7AdversarialReport(BaseModel):
    """Multi-arm real-hardware S7 adversarial evaluation report."""

    model_config = ConfigDict(frozen=True)

    generated_at_utc: str
    scenario_id: str = ScenarioId.S7_ADVERSARIAL_HARD_CASES.value
    seed: int = 707
    noise_sample: int = 5
    focus_state: str = FocusState.DEEP_WORK.value
    l1_drop_threshold: float = 0.34
    base_url: str | None = None
    model: str | None = None
    server_info: dict[str, Any] = Field(default_factory=dict)
    npu_probe: dict[str, Any] = Field(default_factory=dict)
    arms: list[ArmRunReport] = Field(default_factory=list)


def _load_default_replay_config(config_path: Path | None = None) -> ReplayConfig:
    if config_path is not None:
        if not config_path.exists():
            raise FileNotFoundError(f"Replay config file not found: {config_path}")
        cfg, _ = load_replay_config(config_path)
        return cfg
    if _DEFAULT_REPLAY_CONFIG_PATH.exists():
        cfg, _ = load_replay_config(_DEFAULT_REPLAY_CONFIG_PATH)
        return cfg
    return ReplayConfig(
        l1=L1Config(
            enabled=True,
            drop_threshold=0.34,
            normal_threshold=0.45,
            promote_threshold=0.62,
        )
    )


def select_s7_events(
    *,
    noise_sample: int = 5,
    seed: int = 707,
) -> list[RawEvent]:
    """Select the 7 adversarial S7 events plus `noise_sample` ambient noise events.

    Ambient noise events are sampled deterministically in chronological order,
    preferring events from S7's `deep_work` window (`[15s, 165s)`) to match the
    exact focus timeline of the 7 adversarial cases.
    """
    if noise_sample < 0:
        raise ValueError("noise_sample must be >= 0")

    dataset = build_s7_adversarial_hard_cases(seed=seed)
    adversarial = [
        ev for ev in dataset.events if ev.metadata.get("adversarial_category") is not None
    ]
    ambient_deep_work = [
        ev
        for ev in dataset.events
        if ev.source not in (EventSource.FOCUS_STATE, EventSource.FOREGROUND_CHAT)
        and ev.metadata.get("adversarial_category") is None
        and ev.metadata.get("ground_truth_action") == ReminderAction.SILENT_LOG.value
        and _S7_DEEP_WORK_START_MS <= ev.timestamp_ms < _S7_DEEP_WORK_END_MS
    ]
    ambient_other = [
        ev
        for ev in dataset.events
        if ev.source not in (EventSource.FOCUS_STATE, EventSource.FOREGROUND_CHAT)
        and ev.metadata.get("adversarial_category") is None
        and ev.metadata.get("ground_truth_action") == ReminderAction.SILENT_LOG.value
        and not (_S7_DEEP_WORK_START_MS <= ev.timestamp_ms < _S7_DEEP_WORK_END_MS)
    ]
    ambient_pool = ambient_deep_work + ambient_other
    sampled_ambient = ambient_pool[:noise_sample]

    selected = adversarial + sampled_ambient
    selected.sort(key=lambda ev: (ev.timestamp_ms, ev.event_id))
    return selected


def resolve_arms(
    requested: Sequence[str] | None,
    *,
    dry_run_sim_only: bool = False,
) -> list[ArmName]:
    """Validate and deduplicate requested arm names, honoring `--dry-run-sim-only`."""
    raw_list: Sequence[str] = requested if requested else DEFAULT_ARMS
    resolved: list[ArmName] = []
    seen: set[str] = set()
    for item in raw_list:
        if item not in ALL_ARMS:
            raise ValueError(f"Unsupported arm '{item}'. Choose from: {', '.join(ALL_ARMS)}")
        arm: ArmName = item  # type: ignore[assignment]
        if dry_run_sim_only and arm in LIVE_ARMS:
            continue
        if arm not in seen:
            seen.add(arm)
            resolved.append(arm)
    if dry_run_sim_only and not resolved:
        resolved = ["lexical_sim", "neural_sim"]
    return resolved


def _extract_backend_telemetry(
    backend: EmbeddingBackend,
) -> tuple[str, str, bool, bool, str | None]:
    """Return `(active_tier, active_device, is_neural_active, zero_igpu, fallback_reason)`."""
    info = getattr(backend, "info", None)
    if info is not None and hasattr(info, "active_tier"):
        return (
            str(info.active_tier),
            str(info.active_device),
            bool(info.is_neural_active),
            bool(getattr(info, "zero_igpu_contention", True)),
            getattr(info, "fallback_reason", None),
        )
    if isinstance(backend, BilingualLexicalBackend):
        return ("lexical", "cpu_lexical", False, True, None)
    return ("custom", "cpu", False, True, None)


def _backend_encode_totals(backend: EmbeddingBackend) -> tuple[float, int]:
    stats = getattr(backend, "stats", None)
    if stats is None:
        return 0.0, 0
    return float(getattr(stats, "total_encode_ms", 0.0)), int(getattr(stats, "encode_calls", 0))


def _warmup_neural_prototypes(backend: EmbeddingBackend) -> float:
    """Pre-encode L1 urgency prototypes so per-event encode latency excludes cold startup."""
    _, _, is_neural_active, _, _ = _extract_backend_telemetry(backend)
    embed_fn = getattr(backend, "embed", None)
    if not is_neural_active or not callable(embed_fn):
        return 0.0
    ms_before, _ = _backend_encode_totals(backend)
    for proto in DEFAULT_URGENCY_PROTOTYPES:
        embed_fn(proto)
    ms_after, _ = _backend_encode_totals(backend)
    return round(max(0.0, ms_after - ms_before), 3)


def _classify_interrupt_outcome(
    gt_action: str,
    predicted_action: str,
) -> Literal["TP", "FP", "FN", "TN"]:
    gt_urg = gt_action == ReminderAction.INTERRUPT.value
    pred_urg = predicted_action == ReminderAction.INTERRUPT.value
    if gt_urg and pred_urg:
        return "TP"
    if not gt_urg and pred_urg:
        return "FP"
    if gt_urg and not pred_urg:
        return "FN"
    return "TN"


async def evaluate_arm(
    *,
    arm: ArmName,
    events: Sequence[RawEvent],
    l1_backend: EmbeddingBackend,
    provider: LLMProvider,
    clock: Clock,
    replay_config: ReplayConfig | None = None,
    l1_drop_threshold: float | None = None,
    l2_max_tokens: int = 256,
    l2_temperature: float = 0.1,
    focus_state: FocusState = FocusState.DEEP_WORK,
    use_manual_clock_stepping: bool | None = None,
) -> ArmRunReport:
    """Evaluate selected S7 events through real Cool Breeze L0 -> L1 -> Pool -> L2 components."""
    wall_t0 = time.perf_counter()
    cfg = replay_config or _load_default_replay_config()
    l0_cfg = cfg.l0.model_copy(deep=True)
    l1_cfg = cfg.l1.model_copy(deep=True)
    if l1_drop_threshold is not None:
        l1_cfg = l1_cfg.model_copy(update={"drop_threshold": l1_drop_threshold})
    l2_cfg = cfg.l2.model_copy(
        update={
            "max_tokens": l2_max_tokens,
            "temperature": l2_temperature,
            "bg_sim_output_tokens": cfg.bg_output_tokens,
            "fg_sim_output_tokens": cfg.fg_output_tokens,
        }
    )
    sched_cfg = SchedulerConfig(
        max_concurrency=1,
        enable_preemption=True,
        enable_backpressure=False,
    )

    use_manual = (
        isinstance(clock, ManualClock)
        if use_manual_clock_stepping is None
        else use_manual_clock_stepping
    )
    warmup_encode_ms = _warmup_neural_prototypes(l1_backend)

    # Separate deterministic scenario timeline (dedup, memory recency, cooldown) from
    # wall-clock inference latency so simulated and live arms experience identical scenario timing.
    scenario_clock: ManualClock = (
        clock if isinstance(clock, ManualClock) else ManualClock(start_ms=0)
    )
    store = MemoryStore(":memory:")
    wm = WorkingMemory(store, config=cfg.working_memory, clock=scenario_clock)
    pref = PreferenceEngine(store, config=cfg.preference, clock=scenario_clock)
    l1_scorer = L1Scorer(
        config=l1_cfg,
        working_memory=wm,
        preference_engine=pref,
        backend=l1_backend,
    )

    active_focus = focus_state

    def _on_focus_change(new_state: FocusState, _event: RawEvent) -> None:
        nonlocal active_focus
        active_focus = new_state

    l0 = L0Coalescer(
        config=l0_cfg,
        clock=scenario_clock,
        on_focus_change=_on_focus_change,
        early_urgent_check=l1_scorer.is_subtle_urgent_event,
    )
    pool = PreemptivePool(provider=provider, clock=clock, config=sched_cfg)
    l2_decider = L2Decider(
        pool=pool,
        clock=scenario_clock,
        config=l2_cfg,
        working_memory=wm,
        preference_engine=pref,
        focus_state_getter=lambda: active_focus,
    )

    # Seed S7's focus timeline into L0 so coalescer and L2 share `deep_work` state.
    if scenario_clock.now_ms() < _S7_DEEP_WORK_START_MS:
        await scenario_clock.advance_to(_S7_DEEP_WORK_START_MS)
    l0.ingest(
        RawEvent(
            event_id="s7-focus-init",
            timestamp_ms=scenario_clock.now_ms(),
            source=EventSource.FOCUS_STATE,
            channel_id="desktop",
            sender="win_focus",
            content=f"Entered {focus_state.value}",
            metadata={"focus_state": focus_state.value},
        )
    )

    records: list[EventEvalRecord] = []
    l1_scoring_samples_ms: list[float] = []
    post_warmup_neural_ms = 0.0
    post_warmup_neural_calls = 0

    await pool.start()
    try:
        for raw_ev in events:
            target_ms = max(scenario_clock.now_ms(), raw_ev.timestamp_ms)
            if target_ms > scenario_clock.now_ms():
                await scenario_clock.advance_to(target_ms)
            ev = raw_ev

            now_ms = scenario_clock.now_ms()
            gt_action = str(
                raw_ev.metadata.get("ground_truth_action", ReminderAction.SILENT_LOG.value)
            )
            adv_cat = str(raw_ev.metadata.get("adversarial_category") or "ambient_noise")
            preview = " ".join(raw_ev.content.split())[:88]

            enc_ms_before, enc_calls_before = _backend_encode_totals(l1_backend)
            l0_stats_before = l0.stats

            emitted = l0.ingest(ev)
            if emitted:
                ep = emitted[-1]
                if ep.fast_tracked:
                    l0_action = "fast_track"
                elif ep.metadata.get("fast_track_reason") == "l1_semantic_early_flush":
                    l0_action = "l1_early_flush"
                else:
                    l0_action = "emitted"
            elif l0.pending_event_count > 0:
                flushed = l0.flush_all()
                ep = flushed[-1]
                l0_action = "coalesced"
            else:
                ep = None
                l0_stats_after = l0.stats
                if l0_stats_after.dropped_noise > l0_stats_before.dropped_noise:
                    l0_action = "dropped_noise"
                elif l0_stats_after.dropped_duplicates > l0_stats_before.dropped_duplicates:
                    l0_action = "dropped_duplicate"
                elif l0_stats_after.dropped_by_rule > l0_stats_before.dropped_by_rule:
                    l0_action = "dropped_by_rule"
                else:
                    l0_action = "dropped"

            if ep is None:
                predicted_action = ReminderAction.SILENT_LOG.value
                outcome_tag = _classify_interrupt_outcome(gt_action, predicted_action)
                interrupt_match = outcome_tag in ("TP", "TN")
                action_match = predicted_action == gt_action
                records.append(
                    EventEvalRecord(
                        event_id=raw_ev.event_id,
                        source=raw_ev.source.value,
                        channel_id=raw_ev.channel_id,
                        content_preview=preview,
                        adversarial_category=adv_cat,
                        gt_action=gt_action,
                        l0_action=l0_action,
                        l1_score=None,
                        l1_keep=False,
                        l1_promoted=False,
                        l1_encode_ms=0.0,
                        l2_called=False,
                        l2_ttft_ms=None,
                        l2_total_ms=None,
                        predicted_action=predicted_action,
                        predicted_urgency=None,
                        raw_model_action=None,
                        used_json_fallback=False,
                        l2_reason=f"l0:{l0_action}",
                        interrupt_outcome=outcome_tag,
                        interrupt_match=interrupt_match,
                        action_match=action_match,
                        correct=interrupt_match and action_match,
                    )
                )
                continue

            l1_eval = l1_scorer.score(ep, now_ms=now_ms)
            enc_ms_after, enc_calls_after = _backend_encode_totals(l1_backend)
            delta_enc_ms = max(0.0, enc_ms_after - enc_ms_before)
            delta_enc_calls = max(0, enc_calls_after - enc_calls_before)
            _, _, is_neural_active, _, _ = _extract_backend_telemetry(l1_backend)

            if is_neural_active and delta_enc_calls > 0:
                l1_encode_ms = round(delta_enc_ms, 3)
                post_warmup_neural_ms += delta_enc_ms
                post_warmup_neural_calls += delta_enc_calls
            else:
                l1_encode_ms = round(l1_eval.scoring_ms, 3)
            l1_scoring_samples_ms.append(l1_encode_ms)

            if not l1_eval.should_escalate:
                predicted_action = ReminderAction.SILENT_LOG.value
                outcome_tag = _classify_interrupt_outcome(gt_action, predicted_action)
                interrupt_match = outcome_tag in ("TP", "TN")
                action_match = predicted_action == gt_action
                records.append(
                    EventEvalRecord(
                        event_id=raw_ev.event_id,
                        source=raw_ev.source.value,
                        channel_id=raw_ev.channel_id,
                        content_preview=preview,
                        adversarial_category=adv_cat,
                        gt_action=gt_action,
                        l0_action=l0_action,
                        l1_score=round(l1_eval.score, 4),
                        l1_keep=False,
                        l1_promoted=l1_eval.promoted,
                        l1_encode_ms=l1_encode_ms,
                        l2_called=False,
                        l2_ttft_ms=None,
                        l2_total_ms=None,
                        predicted_action=predicted_action,
                        predicted_urgency=None,
                        raw_model_action=None,
                        used_json_fallback=False,
                        l2_reason=f"l1:{l1_eval.dropped_reason or 'dropped'}",
                        interrupt_outcome=outcome_tag,
                        interrupt_match=interrupt_match,
                        action_match=action_match,
                        correct=interrupt_match and action_match,
                    )
                )
                continue

            if use_manual and isinstance(clock, ManualClock):
                decide_task = asyncio.create_task(
                    l2_decider.decide(
                        l1_eval.episode,
                        focus_state=active_focus,
                        related_hits=l1_eval.related_hits,
                        topic_fingerprint=l1_eval.topic_key,
                    )
                )
                while not decide_task.done():
                    stepped = await clock.step_next()
                    if stepped is None:
                        await asyncio.sleep(0)
                l2_outcome = await decide_task
            else:
                l2_outcome = await l2_decider.decide(
                    l1_eval.episode,
                    focus_state=active_focus,
                    related_hits=l1_eval.related_hits,
                    topic_fingerprint=l1_eval.topic_key,
                )

            predicted_action = l2_outcome.decision.action.value
            outcome_tag = _classify_interrupt_outcome(gt_action, predicted_action)
            interrupt_match = outcome_tag in ("TP", "TN")
            action_match = predicted_action == gt_action
            records.append(
                EventEvalRecord(
                    event_id=raw_ev.event_id,
                    source=raw_ev.source.value,
                    channel_id=raw_ev.channel_id,
                    content_preview=preview,
                    adversarial_category=adv_cat,
                    gt_action=gt_action,
                    l0_action=l0_action,
                    l1_score=round(l1_eval.score, 4),
                    l1_keep=True,
                    l1_promoted=l1_eval.promoted,
                    l1_encode_ms=l1_encode_ms,
                    l2_called=True,
                    l2_ttft_ms=round(l2_outcome.llm_result.ttft_ms, 1),
                    l2_total_ms=round(l2_outcome.llm_result.total_latency_ms, 1),
                    predicted_action=predicted_action,
                    predicted_urgency=l2_outcome.decision.urgency,
                    raw_model_action=l2_outcome.raw_model_action.value,
                    used_json_fallback=l2_outcome.used_fallback,
                    l2_reason=l2_outcome.decision.reasoning,
                    interrupt_outcome=outcome_tag,
                    interrupt_match=interrupt_match,
                    action_match=action_match,
                    correct=interrupt_match and action_match,
                )
            )
    finally:
        await pool.stop()
        store.close()

    wall_elapsed_ms = round((time.perf_counter() - wall_t0) * 1000.0, 1)
    summary = _summarize_arm(
        arm=arm,
        records=records,
        l1_backend=l1_backend,
        provider_name=provider.name,
        warmup_encode_ms=warmup_encode_ms,
        post_warmup_neural_ms=post_warmup_neural_ms,
        post_warmup_neural_calls=post_warmup_neural_calls,
        l1_scoring_samples_ms=l1_scoring_samples_ms,
        wall_elapsed_ms=wall_elapsed_ms,
    )
    return ArmRunReport(summary=summary, events=records)


def _summarize_arm(
    *,
    arm: ArmName,
    records: Sequence[EventEvalRecord],
    l1_backend: EmbeddingBackend,
    provider_name: str,
    warmup_encode_ms: float,
    post_warmup_neural_ms: float,
    post_warmup_neural_calls: int,
    l1_scoring_samples_ms: Sequence[float],
    wall_elapsed_ms: float,
) -> ArmSummary:
    active_tier, active_device, is_neural_active, zero_igpu, fallback_reason = (
        _extract_backend_telemetry(l1_backend)
    )

    tp = sum(1 for r in records if r.interrupt_outcome == "TP")
    fn = sum(1 for r in records if r.interrupt_outcome == "FN")
    fp = sum(1 for r in records if r.interrupt_outcome == "FP")
    tn = sum(1 for r in records if r.interrupt_outcome == "TN")

    urgent_precision = (
        round(tp / (tp + fp), 4)
        if (tp + fp) > 0
        else (1.0 if (tp + fn) == 0 else 0.0)
    )
    urgent_recall = round(tp / (tp + fn), 4) if (tp + fn) > 0 else 1.0
    urgent_f1 = safe_f1(urgent_precision, urgent_recall)
    overall_acc = (
        round(sum(1 for r in records if r.action_match) / len(records), 4) if records else 1.0
    )

    gt_urgents = [r for r in records if r.gt_action == ReminderAction.INTERRUPT.value]
    l1_urgent_recall = (
        round(sum(1 for r in gt_urgents if r.l1_keep) / len(gt_urgents), 4)
        if gt_urgents
        else 1.0
    )

    l0_dropped = sum(1 for r in records if r.l1_score is None)
    l1_dropped = sum(1 for r in records if r.l1_score is not None and not r.l1_keep)
    l1_kept = sum(1 for r in records if r.l1_keep)

    ambient_records = [r for r in records if r.adversarial_category == "ambient_noise"]
    ambient_l2_calls = sum(1 for r in ambient_records if r.l2_called)
    ambient_fp_count = sum(1 for r in ambient_records if r.interrupt_outcome == "FP")

    l2_records = [r for r in records if r.l2_called]
    l2_calls = len(l2_records)
    l2_json_fallbacks = sum(1 for r in l2_records if r.used_json_fallback)
    ttft_samples = [r.l2_ttft_ms for r in l2_records if r.l2_ttft_ms is not None]
    e2e_samples = [r.l2_total_ms for r in l2_records if r.l2_total_ms is not None]
    l2_avg_ttft_ms = round(sum(ttft_samples) / len(ttft_samples), 1) if ttft_samples else 0.0
    l2_avg_e2e_ms = round(sum(e2e_samples) / len(e2e_samples), 1) if e2e_samples else 0.0

    if is_neural_active and post_warmup_neural_calls > 0:
        l1_avg_encode_ms = round(post_warmup_neural_ms / post_warmup_neural_calls, 3)
    elif is_neural_active and getattr(l1_backend, "stats", None) is not None:
        stats_avg = float(getattr(l1_backend.stats, "avg_encode_ms", 0.0))
        l1_avg_encode_ms = (
            round(stats_avg, 3)
            if stats_avg > 0.0
            else (
                round(sum(l1_scoring_samples_ms) / len(l1_scoring_samples_ms), 3)
                if l1_scoring_samples_ms
                else 0.0
            )
        )
    elif l1_scoring_samples_ms:
        l1_avg_encode_ms = round(sum(l1_scoring_samples_ms) / len(l1_scoring_samples_ms), 3)
    else:
        l1_avg_encode_ms = 0.0

    return ArmSummary(
        arm=arm,
        l1_backend_name=l1_backend.name,
        l2_provider_name=provider_name,
        total_events=len(records),
        adversarial_events=len(records) - len(ambient_records),
        ambient_events=len(ambient_records),
        tp_count=tp,
        fn_count=fn,
        fp_count=fp,
        tn_count=tn,
        urgent_precision=urgent_precision,
        urgent_recall=urgent_recall,
        urgent_f1=urgent_f1,
        overall_action_accuracy=overall_acc,
        l0_dropped_count=l0_dropped,
        l1_dropped_count=l1_dropped,
        l1_kept_count=l1_kept,
        l1_urgent_recall=l1_urgent_recall,
        ambient_l2_calls=ambient_l2_calls,
        ambient_fp_count=ambient_fp_count,
        l1_active_tier=active_tier,
        l1_active_device=active_device,
        l1_avg_encode_ms=l1_avg_encode_ms,
        l1_warmup_encode_ms=warmup_encode_ms,
        l2_calls=l2_calls,
        l2_json_fallbacks=l2_json_fallbacks,
        l2_avg_ttft_ms=l2_avg_ttft_ms,
        l2_avg_e2e_ms=l2_avg_e2e_ms,
        zero_igpu_contention=zero_igpu,
        fallback_reason=fallback_reason,
        wall_elapsed_ms=wall_elapsed_ms,
    )


async def wait_for_server_ready(
    base_url: str,
    timeout_sec: float = 90.0,
) -> dict[str, Any]:
    """Poll llama-server `/health` (or OpenAI `/models`) until ready."""
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]

    deadline = time.monotonic() + timeout_sec
    last_err = ""
    async with httpx.AsyncClient(trust_env=False, timeout=5.0) as client:
        while time.monotonic() < deadline:
            try:
                resp = await client.get(f"{root}/health")
                if resp.status_code == 200:
                    info: dict[str, Any] = {
                        "health": resp.json() if resp.text else {"status": "ok"}
                    }
                    with contextlib.suppress(Exception):
                        slots_resp = await client.get(f"{root}/slots")
                        if slots_resp.status_code == 200:
                            slots = slots_resp.json()
                            info["server_slots"] = len(slots) if isinstance(slots, list) else slots
                    return info
                last_err = f"HTTP {resp.status_code}: {resp.text[:120]}"
            except Exception as exc:
                last_err = str(exc)
            with contextlib.suppress(Exception):
                m_resp = await client.get(f"{base_url.rstrip('/')}/models")
                if m_resp.status_code == 200:
                    return {"models": m_resp.json()}
            await asyncio.sleep(0.5)
    raise TimeoutError(
        f"Local LLM server at {base_url} not ready after {timeout_sec}s: {last_err}"
    )


async def _warmup_live_provider(provider: OpenAICompatProvider) -> None:
    """Issue a tiny single-turn probe so Vulkan shaders are warm before S7 timing."""
    req = LLMRequest(
        request_id="s7-live-warmup",
        priority=Priority.P0_FOREGROUND,
        system_prompt="Reply only with compact JSON: {\"ok\":true}.",
        user_prompt="ping",
        max_tokens=16,
        temperature=0.0,
    )
    await collect_stream(provider, req)


async def run_s7_adversarial_evaluation(
    *,
    arms: Sequence[ArmName] = DEFAULT_ARMS,
    noise_sample: int = 5,
    seed: int = 707,
    replay_config: ReplayConfig | None = None,
    neural_model_dir: Path | None = None,
    cosine_floor: float = 0.35,
    l1_drop_threshold: float | None = None,
    l2_max_tokens: int = 256,
    l2_temperature: float = 0.1,
    base_url: str | None = None,
    model: str | None = None,
    request_timeout: float = 120.0,
    warmup_live_llm: bool = True,
    server_info: dict[str, Any] | None = None,
    neural_backend: EmbeddingBackend | None = None,
    live_provider: LLMProvider | None = None,
    live_clock: Clock | None = None,
) -> LiveS7AdversarialReport:
    """Execute the requested S7 arms and assemble a structured multi-arm report."""
    cfg = replay_config or _load_default_replay_config()
    eff_drop_th = l1_drop_threshold if l1_drop_threshold is not None else cfg.l1.drop_threshold
    events = select_s7_events(noise_sample=noise_sample, seed=seed)
    npu_probe = probe_npu_capabilities(neural_model_dir)

    needs_live = any(arm in LIVE_ARMS for arm in arms)
    owned_provider: OpenAICompatProvider | None = None
    active_live_clock: Clock = live_clock or RealClock()
    active_live_provider: LLMProvider | None = live_provider

    if needs_live and active_live_provider is None:
        if not base_url or not model:
            raise ValueError(
                "base_url and model are required when running live LLM arms "
                "('neural_live_llm' or 'lexical_live_llm')."
            )
        owned_provider = OpenAICompatProvider(
            OpenAICompatConfig(
                base_url=base_url,
                model=model,
                timeout_sec=request_timeout,
                trust_env=False,
            ),
            clock=active_live_clock,
        )
        active_live_provider = owned_provider
        if warmup_live_llm:
            await _warmup_live_provider(owned_provider)

    arm_reports: list[ArmRunReport] = []
    try:
        for arm in arms:
            if arm in ("lexical_sim", "lexical_live_llm"):
                l1_backend: EmbeddingBackend = BilingualLexicalBackend()
            elif neural_backend is not None:
                l1_backend = neural_backend
            else:
                l1_backend = NeuralEmbeddingBackend(
                    config=NeuralEmbeddingConfig(
                        model_dir=neural_model_dir,
                        cosine_floor=cosine_floor,
                    )
                )

            if arm in SIM_ARMS:
                sim_clock = ManualClock(start_ms=0)
                provider: LLMProvider = ThrottledSimProvider(
                    clock=sim_clock,
                    name=cfg.provider_name,
                    ttft_ms=cfg.ttft_ms,
                    prefill_tokens_per_sec=cfg.prefill_tokens_per_sec,
                    decode_tokens_per_sec=cfg.decode_tokens_per_sec,
                    default_output_tokens=cfg.bg_output_tokens,
                )
                arm_clock: Clock = sim_clock
            else:
                assert active_live_provider is not None
                provider = active_live_provider
                arm_clock = active_live_clock

            arm_report = await evaluate_arm(
                arm=arm,
                events=events,
                l1_backend=l1_backend,
                provider=provider,
                clock=arm_clock,
                replay_config=cfg,
                l1_drop_threshold=eff_drop_th,
                l2_max_tokens=l2_max_tokens,
                l2_temperature=l2_temperature,
                focus_state=FocusState.DEEP_WORK,
            )
            arm_reports.append(arm_report)
    finally:
        if owned_provider is not None:
            await owned_provider.aclose()

    actual_noise_sample = sum(
        1 for ev in events if ev.metadata.get("adversarial_category") is None
    )
    return LiveS7AdversarialReport(
        generated_at_utc=datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        scenario_id=ScenarioId.S7_ADVERSARIAL_HARD_CASES.value,
        seed=seed,
        noise_sample=actual_noise_sample,
        focus_state=FocusState.DEEP_WORK.value,
        l1_drop_threshold=eff_drop_th,
        base_url=base_url if needs_live else None,
        model=model if needs_live else None,
        server_info=dict(server_info or {}),
        npu_probe=npu_probe,
        arms=arm_reports,
    )


def _md_escape(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


def _format_cell_for_matrix(rec: EventEvalRecord) -> str:
    l1_str = "L0-drop" if rec.l1_score is None else f"{rec.l1_score:.2f}"
    urg_str = f"u={rec.predicted_urgency}" if rec.predicted_urgency is not None else "no-L2"
    lat_str = f", {rec.l2_total_ms:.0f}ms" if rec.l2_total_ms is not None else ""
    badge = rec.interrupt_outcome
    mark = "OK" if rec.correct else "MISS"
    return f"`{rec.predicted_action}` ({urg_str}, L1={l1_str}{lat_str}) **{badge}/{mark}**"


def format_markdown_report(report: LiveS7AdversarialReport) -> str:
    """Render a clean, reproducible Markdown comparison report for S7 adversarial arms."""
    lines: list[str] = [
        "# Cool Breeze v0.5 — Real-Hardware S7 Adversarial Hard-Case Evaluation",
        "",
        f"- **Generated (UTC)**: `{report.generated_at_utc}`",
        f"- **Scenario**: `{report.scenario_id}` (`seed={report.seed}`, `focus_state={report.focus_state}`, `l1_drop_threshold={report.l1_drop_threshold:.2f}`)",
        f"- **Sample Composition**: `7` adversarial cases (`2` explicit anchors + `3` zero-overlap colloquial urgents + `2` sarcastic/past-tense hard negatives) + `{report.noise_sample}` ambient noise events",
    ]
    if report.base_url or report.model:
        slots = report.server_info.get("server_slots")
        slot_note = f", `server_slots={slots}`" if slots is not None else ""
        lines.append(
            f"- **Live LLM Endpoint**: `{report.base_url or 'injected'}` (`model={report.model or 'injected'}`{slot_note})"
        )
    if report.npu_probe:
        lines.append(
            f"- **2B-Lite Hardware Probe**: recommended=`{report.npu_probe.get('recommended_tier', 'unknown')}`, "
            f"OpenVINO devices=`{report.npu_probe.get('openvino_devices', [])}`, "
            f"ONNX providers=`{report.npu_probe.get('onnx_providers', [])}`, "
            f"zero_igpu_contention=`{report.npu_probe.get('zero_igpu_contention', True)}`"
        )
    lines.append("")

    # Section 1: Cross-arm summary table
    lines.extend(
        [
            "## 1. Cross-Arm Summary Comparison",
            "",
            "| Arm | L1 Tier (Device) | L1 Avg Encode | L1 Urgent Recall | L2 Calls (Ambient) | L2 Avg TTFT | L2 Avg E2E | Urgent P / R / F1 | FN / FP | Zero iGPU Contention |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |",
        ]
    )
    for arm_run in report.arms:
        s = arm_run.summary
        lines.append(
            f"| `{s.arm}` | `{s.l1_active_tier}` (`{s.l1_active_device}`) | "
            f"{s.l1_avg_encode_ms:.3f} ms | {s.l1_urgent_recall * 100:.1f}% | "
            f"{s.l2_calls} ({s.ambient_l2_calls}) | {s.l2_avg_ttft_ms:.1f} ms | "
            f"{s.l2_avg_e2e_ms:.1f} ms | "
            f"{s.urgent_precision:.2f} / {s.urgent_recall:.2f} / **{s.urgent_f1:.2f}** | "
            f"{s.fn_count} / {s.fp_count} | `{s.zero_igpu_contention}` |"
        )
    lines.append("")

    # Fallback diagnostics if any neural arm fell back
    fallback_notes = [
        f"- `{ar.summary.arm}`: active_tier=`{ar.summary.l1_active_tier}`, reason=`{ar.summary.fallback_reason}`"
        for ar in report.arms
        if ar.summary.fallback_reason
    ]
    if fallback_notes:
        lines.append("### Neural Backend Notes")
        lines.extend(fallback_notes)
        lines.append("")

    # Section 2: Per-case matrix across all arms
    if report.arms:
        lines.extend(
            [
                "## 2. Per-Case Adversarial & Ambient Matrix Across Arms",
                "",
            ]
        )
        arm_names = [ar.summary.arm for ar in report.arms]
        header = "| Event ID | Category | GT | Content Preview | " + " | ".join(
            f"`{name}`" for name in arm_names
        ) + " |"
        sep = "| :--- | :--- | :---: | :--- | " + " | ".join(":---" for _ in arm_names) + " |"
        lines.append(header)
        lines.append(sep)

        records_by_arm: list[dict[str, EventEvalRecord]] = [
            {rec.event_id: rec for rec in ar.events} for ar in report.arms
        ]
        reference_events = report.arms[0].events
        for ref in reference_events:
            cells = [
                _format_cell_for_matrix(by_id[ref.event_id])
                if ref.event_id in by_id
                else "N/A"
                for by_id in records_by_arm
            ]
            lines.append(
                f"| `{ref.event_id}` | `{ref.adversarial_category}` | `{ref.gt_action}` | "
                f"{_md_escape(ref.content_preview[:48])} | " + " | ".join(cells) + " |"
            )
        lines.append("")

    # Section 3: Detailed per-arm event telemetry
    lines.extend(["## 3. Per-Arm Detailed Pipeline Telemetry", ""])
    for arm_run in report.arms:
        s = arm_run.summary
        lines.extend(
            [
                f"### Arm: `{s.arm}` (`{s.l1_backend_name}` + `{s.l2_provider_name}`)",
                "",
                f"- **Totals**: TP=`{s.tp_count}`, FN=`{s.fn_count}`, FP=`{s.fp_count}`, TN=`{s.tn_count}`, "
                f"Action Accuracy=`{s.overall_action_accuracy * 100:.1f}%`, "
                f"L0 Drops=`{s.l0_dropped_count}`, L1 Drops=`{s.l1_dropped_count}`, "
                f"L2 JSON Fallbacks=`{s.l2_json_fallbacks}`, Wall=`{s.wall_elapsed_ms:.1f} ms`",
                "",
                "| Event ID | Category | GT | L0 Action | L1 Score | L1 Keep | L1 Encode | L2 Called | L2 TTFT / E2E | Pred Action (u) | Match | Reason |",
                "| :--- | :--- | :---: | :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | :--- |",
            ]
        )
        for rec in arm_run.events:
            l1_s = f"{rec.l1_score:.3f}" if rec.l1_score is not None else "N/A"
            l2_lat = (
                f"{rec.l2_ttft_ms:.1f} / {rec.l2_total_ms:.1f} ms"
                if (rec.l2_ttft_ms is not None and rec.l2_total_ms is not None)
                else "-"
            )
            urg_tag = f"u={rec.predicted_urgency}" if rec.predicted_urgency is not None else "-"
            match_str = f"{rec.interrupt_outcome} ({'PASS' if rec.correct else 'FAIL'})"
            lines.append(
                f"| `{rec.event_id}` | `{rec.adversarial_category}` | `{rec.gt_action}` | "
                f"`{rec.l0_action}` | {l1_s} | `{rec.l1_keep}` | {rec.l1_encode_ms:.3f} ms | "
                f"`{rec.l2_called}` | {l2_lat} | `{rec.predicted_action}` ({urg_tag}) | "
                f"{match_str} | {_md_escape(rec.l2_reason[:72])} |"
            )
        lines.append("")

    # Section 4: 5 Failure-Case Closure Summary
    target_failure_ids = ("s7-0048", "s7-0049", "s7-0050", "s7-0051", "s7-0052")
    by_arm = {ar.summary.arm: ar for ar in report.arms}
    if "lexical_sim" in by_arm and len(report.arms) >= 2:
        base_map = {r.event_id: r for r in by_arm["lexical_sim"].events}
        lines.extend(
            [
                "## 4. S7 Failure-Case Closure Summary (`s7-0048` .. `s7-0052`)",
                "",
            ]
        )
        for other in report.arms:
            if other.summary.arm == "lexical_sim":
                continue
            other_map = {r.event_id: r for r in other.events}
            closed_ids = [
                eid
                for eid in target_failure_ids
                if eid in base_map
                and eid in other_map
                and not base_map[eid].correct
                and other_map[eid].correct
            ]
            l1_rescued_ids = [
                eid
                for eid in ("s7-0048", "s7-0049", "s7-0050")
                if eid in base_map
                and eid in other_map
                and not base_map[eid].l1_keep
                and other_map[eid].l1_keep
            ]
            f1_delta = other.summary.urgent_f1 - by_arm["lexical_sim"].summary.urgent_f1
            lines.append(
                f"- **`lexical_sim` -> `{other.summary.arm}`**: "
                f"Urgent F1 `{by_arm['lexical_sim'].summary.urgent_f1:.4f}` -> `{other.summary.urgent_f1:.4f}` "
                f"(`{f1_delta:+.4f}`), FN `{by_arm['lexical_sim'].summary.fn_count}` -> `{other.summary.fn_count}`, "
                f"FP `{by_arm['lexical_sim'].summary.fp_count}` -> `{other.summary.fp_count}`, "
                f"L1 rescued=`{l1_rescued_ids}`, End-to-End closed=`{closed_ids}`, "
                f"Ambient L2 calls=`{other.summary.ambient_l2_calls}`."
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _resolve_llama_server_binary(args: argparse.Namespace) -> Path:
    if args.llama_server_bin is not None:
        return Path(args.llama_server_bin)
    if isinstance(args.launch_llama_server, str) and args.launch_llama_server.strip():
        return Path(args.launch_llama_server)
    found = shutil.which("llama-server")
    if found:
        return Path(found)
    return Path("llama-server")


async def _run_cli(args: argparse.Namespace) -> LiveS7AdversarialReport:
    arms = resolve_arms(args.arms, dry_run_sim_only=args.dry_run_sim_only)
    needs_live = any(arm in LIVE_ARMS for arm in arms)

    expected_managed_url = f"http://{args.host}:{args.port}/v1"
    base_url: str | None = args.base_url
    if needs_live and bool(args.launch_llama_server):
        if base_url is not None and base_url.rstrip("/") != expected_managed_url.rstrip("/"):
            raise SystemExit(
                f"Conflicting --base-url ({base_url}) with --launch-llama-server "
                f"({expected_managed_url}); omit --base-url or align --host/--port."
            )
        base_url = expected_managed_url
    elif needs_live and base_url is None:
        base_url = expected_managed_url

    cfg = _load_default_replay_config(args.config)
    server_proc: asyncio.subprocess.Process | None = None
    server_info: dict[str, Any] = {}

    try:
        if needs_live and bool(args.launch_llama_server):
            if not args.model_path:
                raise SystemExit("--model-path is required when --launch-llama-server is set.")
            # Ensure no unrelated server is already occupying the managed endpoint.
            try:
                async with httpx.AsyncClient(trust_env=False, timeout=1.5) as probe_client:
                    existing = await probe_client.get(f"http://{args.host}:{args.port}/health")
                    if existing.status_code == 200:
                        raise SystemExit(
                            f"Port {args.port} already serves an active HTTP server; "
                            "choose a free --port or omit --launch-llama-server."
                        )
            except httpx.HTTPError:
                pass
            server_bin = _resolve_llama_server_binary(args)
            cmd = [
                str(server_bin),
                "-m",
                str(args.model_path),
                "-ngl",
                str(args.ngl),
                "-fa",
                "on",
                "-c",
                str(args.ctx_size),
                "-np",
                str(args.parallel),
                "--host",
                args.host,
                "--port",
                str(args.port),
            ]
            env = os.environ.copy()
            if args.disable_vk_coopmat:
                env["GGML_VK_DISABLE_COOPMAT"] = "1"
            print(
                f"[launch] Starting llama-server (GGML_VK_DISABLE_COOPMAT="
                f"{env.get('GGML_VK_DISABLE_COOPMAT', '0')}): {' '.join(cmd)}"
            )
            server_proc = await asyncio.create_subprocess_exec(
                *cmd,
                env=env,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )

        if needs_live and base_url is not None:
            server_info = await wait_for_server_ready(base_url, timeout_sec=args.ready_timeout)
            if server_proc is not None and server_proc.returncode is not None:
                raise SystemExit(
                    f"Managed llama-server exited prematurely (rc={server_proc.returncode}) "
                    "while another process answered the health check."
                )

        report = await run_s7_adversarial_evaluation(
            arms=arms,
            noise_sample=args.noise_sample,
            seed=args.seed,
            replay_config=cfg,
            neural_model_dir=args.neural_model_dir,
            cosine_floor=args.cosine_floor,
            l1_drop_threshold=args.l1_drop_threshold,
            l2_max_tokens=args.l2_max_tokens,
            l2_temperature=args.l2_temperature,
            base_url=base_url,
            model=args.model if needs_live else None,
            request_timeout=args.request_timeout,
            warmup_live_llm=args.warmup_llm,
            server_info=server_info,
        )
    finally:
        if server_proc is not None and server_proc.returncode is None:
            server_proc.terminate()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(server_proc.wait(), timeout=10.0)
            if server_proc.returncode is None:
                server_proc.kill()
                await server_proc.wait()
            print("[shutdown] Stopped managed llama-server cleanly.")

    markdown = format_markdown_report(report)
    if hasattr(sys.stdout, "reconfigure"):
        with contextlib.suppress(Exception):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(markdown)

    if args.output_md is not None:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(markdown, encoding="utf-8")
        print(f"[saved] Markdown report written to {args.output_md}")
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"[saved] JSON report written to {args.output_json}")

    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate Cool Breeze S7 adversarial hard cases across lexical/neural L1 and "
            "sim/live local LLM L2 arms on real hardware."
        )
    )
    parser.add_argument(
        "--arms",
        nargs="+",
        choices=list(ALL_ARMS),
        default=list(DEFAULT_ARMS),
        help="Evaluation arms to execute (default: lexical_sim neural_sim neural_live_llm).",
    )
    parser.add_argument(
        "--dry-run-sim-only",
        action="store_true",
        help="Run only simulated L2 arms (lexical_sim / neural_sim) without touching a live LLM server.",
    )
    parser.add_argument(
        "--noise-sample",
        type=int,
        default=5,
        help="Number of S7 ambient noise events to include alongside the 7 adversarial events (default: 5).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=707,
        help="Deterministic seed passed to build_s7_adversarial_hard_cases (default: 707).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=_DEFAULT_REPLAY_CONFIG_PATH,
        help="Replay config YAML supplying L0/L1/L2/Memory defaults.",
    )
    parser.add_argument(
        "--neural-model-dir",
        type=Path,
        default=None,
        help="Local directory with bge-small-zh-v1.5 weights + tokenizer.json (defaults to COOL_BREEZE_MODEL_DIR or models/bge-small-zh-v1.5).",
    )
    parser.add_argument(
        "--cosine-floor",
        type=float,
        default=0.35,
        help="Cosine similarity floor for NeuralEmbeddingBackend calibration (default: 0.35).",
    )
    parser.add_argument(
        "--l1-drop-threshold",
        type=float,
        default=None,
        help="Optional override for L1Config.drop_threshold (default from config: 0.34).",
    )
    parser.add_argument(
        "--l2-max-tokens",
        type=int,
        default=256,
        help="Max completion tokens for L2Decider JSON responses (default: 256).",
    )
    parser.add_argument(
        "--l2-temperature",
        type=float,
        default=0.1,
        help="Sampling temperature for L2Decider (default: 0.1).",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="OpenAI-compatible base URL for live LLM arms (default: http://<host>:<port>/v1).",
    )
    parser.add_argument(
        "--model",
        default="Qwen3-4B-Instruct-2507-Q4_K_M",
        help="Model identifier sent to OpenAICompatProvider.",
    )
    parser.add_argument(
        "--launch-llama-server",
        nargs="?",
        const=True,
        default=False,
        help=(
            "Launch a managed llama-server subprocess for live arms. "
            "Pass bare flag with --llama-server-bin, or pass the binary path directly."
        ),
    )
    parser.add_argument(
        "--llama-server-bin",
        type=Path,
        default=None,
        help="Path to llama-server executable when --launch-llama-server is enabled.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Path to local GGUF model file when --launch-llama-server is enabled.",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--ngl", type=int, default=99)
    parser.add_argument("--ctx-size", type=int, default=8192)
    parser.add_argument("--parallel", type=int, default=1)
    parser.add_argument("--ready-timeout", type=float, default=90.0)
    parser.add_argument("--request-timeout", type=float, default=120.0)
    parser.add_argument(
        "--disable-vk-coopmat",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Set GGML_VK_DISABLE_COOPMAT=1 on managed llama-server (Intel Arc Vulkan safety).",
    )
    parser.add_argument(
        "--warmup-llm",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Send a tiny warmup request to live OpenAICompatProvider before timed S7 evaluation.",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=None,
        help="Optional destination path to save the Markdown report (e.g. docs/REAL_HARDWARE_V05_REPORT.md).",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional destination path to save the structured JSON report.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.noise_sample < 0:
        parser.error("--noise-sample must be >= 0")
    asyncio.run(_run_cli(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
