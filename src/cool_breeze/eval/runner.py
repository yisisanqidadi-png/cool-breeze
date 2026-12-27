"""Unified multi-scenario x multi-baseline evaluation runner for BreezeBench-v1."""

from __future__ import annotations

import asyncio
import time
from collections import Counter
from pathlib import Path

from cool_breeze.adapters.recorder import load_jsonl_events_resilient
from cool_breeze.core.clock import ManualClock
from cool_breeze.core.memory_types import DeferredAlert
from cool_breeze.core.rules import DynamicRuleStore, parse_chat_rule_actions
from cool_breeze.core.runtime import (
    DEFAULT_SYSTEM_PROMPT,
    FOREGROUND_SYSTEM_PROMPT,
    ReplayConfig,
    _format_foreground_prompt,
    _validate_monotonic_events,
    build_llm_request_for_episode,
)
from cool_breeze.core.schemas import (
    EventEpisode,
    EventSource,
    FocusState,
    LLMRequest,
    LLMResult,
    Priority,
    RawEvent,
    ReminderAction,
    SlotEventKind,
    UserFeedback,
)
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
    FailureCaseRecord,
    RealCaptureBaselineResult,
    RealCaptureEvalReport,
    ScenarioId,
    ScenarioRunResult,
    compute_latency_quantiles,
    percentile_nearest_rank,
    safe_f1,
)
from cool_breeze.eval.scenarios import ScenarioDataset, build_all_scenarios
from cool_breeze.funnel.l0_coalescer import L0Coalescer, _parse_focus_state
from cool_breeze.funnel.l1_scorer import (
    BilingualLexicalBackend,
    EmbeddingBackend,
    L1Evaluation,
    L1Scorer,
)
from cool_breeze.funnel.l2_decider import L2Decider, parse_decision_json
from cool_breeze.llm.base import LLMProvider
from cool_breeze.llm.sim_provider import ThrottledSimProvider
from cool_breeze.memory.preference import PreferenceEngine
from cool_breeze.memory.store import MemoryStore
from cool_breeze.memory.working_memory import WorkingMemory
from cool_breeze.scheduler.preemptive_pool import PreemptivePool, SchedulerConfig


def _build_quality_metrics(
    *,
    gt_interrupt_events: int,
    recalled_interrupt_events: int,
    interrupt_alerts_delivered: int,
    true_interrupt_alerts: int,
    false_interrupt_alerts: int,
    duplicate_spam_interrupts: int,
    gt_defer_events: int,
    recalled_defer_events: int,
    defer_alerts_enqueued: int,
    true_defer_alerts: int,
    busy_non_urgent_events: int,
    focus_interrupt_alerts: int,
    focus_false_interrupt_alerts: int,
) -> AlertQualityMetrics:
    int_prec = (
        round(true_interrupt_alerts / interrupt_alerts_delivered, 4)
        if interrupt_alerts_delivered > 0
        else (1.0 if gt_interrupt_events == 0 else 0.0)
    )
    int_rec = (
        round(recalled_interrupt_events / gt_interrupt_events, 4)
        if gt_interrupt_events > 0
        else 1.0
    )
    int_f1 = safe_f1(int_prec, int_rec)
    def_rec = (
        round(recalled_defer_events / gt_defer_events, 4)
        if gt_defer_events > 0
        else 1.0
    )

    gt_act = gt_interrupt_events + gt_defer_events
    rec_act = recalled_interrupt_events + recalled_defer_events
    act_deliv = interrupt_alerts_delivered + defer_alerts_enqueued
    true_act = true_interrupt_alerts + true_defer_alerts
    act_prec = (
        round(true_act / act_deliv, 4)
        if act_deliv > 0
        else (1.0 if gt_act == 0 else 0.0)
    )
    act_rec = round(rec_act / gt_act, 4) if gt_act > 0 else 1.0
    act_f1 = safe_f1(act_prec, act_rec)

    fir = (
        round(min(1.0, focus_false_interrupt_alerts / busy_non_urgent_events), 4)
        if busy_non_urgent_events > 0
        else 0.0
    )
    return AlertQualityMetrics(
        gt_interrupt_events=gt_interrupt_events,
        recalled_interrupt_events=recalled_interrupt_events,
        interrupt_alerts_delivered=interrupt_alerts_delivered,
        true_interrupt_alerts=true_interrupt_alerts,
        false_interrupt_alerts=false_interrupt_alerts,
        duplicate_spam_interrupts=duplicate_spam_interrupts,
        interrupt_precision=int_prec,
        interrupt_recall=int_rec,
        interrupt_f1=int_f1,
        gt_defer_events=gt_defer_events,
        recalled_defer_events=recalled_defer_events,
        defer_alerts_enqueued=defer_alerts_enqueued,
        true_defer_alerts=true_defer_alerts,
        defer_recall=def_rec,
        gt_actionable_events=gt_act,
        recalled_actionable_events=rec_act,
        actionable_alerts_delivered=act_deliv,
        true_actionable_alerts=true_act,
        actionable_precision=act_prec,
        actionable_recall=act_rec,
        actionable_f1=act_f1,
        busy_non_urgent_events=busy_non_urgent_events,
        focus_interrupt_alerts=focus_interrupt_alerts,
        focus_false_interrupt_alerts=focus_false_interrupt_alerts,
        false_interruption_rate=fir,
    )


def _count_busy_non_urgent_events(events: list[RawEvent]) -> int:
    """Compute fixed matched-cohort denominator for False Interruption Rate (FIR)."""
    focus = FocusState.IDLE
    count = 0
    for ev in events:
        if ev.source == EventSource.FOCUS_STATE:
            focus = _parse_focus_state(ev)
            continue
        if ev.source == EventSource.FOREGROUND_CHAT:
            continue
        if focus in (FocusState.DEEP_WORK, FocusState.IN_MEETING):
            if ev.metadata.get("ground_truth_action") != "interrupt":
                count += 1
    return count


def _diagnose_failure(
    *,
    failure_type: str,
    stage: str,
    adversarial_category: str,
    baseline: BaselineId,
) -> str:
    """Produce a concise, honest engineering diagnosis for a recorded FailureCaseRecord."""
    if adversarial_category in (
        "paraphrase_zero_overlap",
        "paraphrase_colloquial_schedule",
        "paraphrase_multimodal_voice",
    ):
        return (
            "Zero-lexical-overlap colloquial phrasing missed by lexical/rule filter "
            "(primary motivation for 2B-Lite Neural L1 bge-small-zh-v1.5 + real LLM L2)."
        )
    if adversarial_category == "sarcastic_false_alarm":
        return (
            "Sarcastic comparison contains urgent keywords without explicit drill negation; "
            "requires pragmatic real-LLM L2 reasoning or negative-context cues."
        )
    if adversarial_category == "historical_past_tense":
        return (
            "Past-tense postmortem mentions historical outage keywords; "
            "requires temporal/tense grounding at L1/L2 to avoid false alerts."
        )
    if failure_type == "duplicate_spam_interrupt":
        return (
            f"{baseline.value} lacks WorkingMemory topic-fingerprint cooldown, "
            "causing repeated interrupts on the same ongoing incident."
        )
    if failure_type == "false_negative_interrupt":
        if stage == "l0_dropped":
            return "Filtered out at L0 (noise/dedup/rule gate) before L1/L2 inspection."
        if stage == "l1_dropped":
            return "Dropped below L1 threshold (insufficient lexical/semantic overlap with urgency prototypes)."
        return "Reached L2/model but was under-classified (missing cross-source escalation or semantic cues)."
    if failure_type == "false_positive_interrupt":
        return "Non-urgent event over-classified as INTERRUPT (keyword false trigger or missing focus/rule suppression)."
    return "Actionable defer_digest event was dropped or misrouted instead of entering deferred digest queue."


async def run_scenario_baseline(
    dataset: ScenarioDataset,
    baseline: BaselineId,
    *,
    config: ReplayConfig | None = None,
    fixed_window_config: FixedWindowConfig | None = None,
    l1_backend: EmbeddingBackend | None = None,
    cloud_ttft_ms: float = 220.0,
    cloud_decode_tokens_per_sec: float = 75.0,
) -> ScenarioRunResult:
    """Execute one `(ScenarioDataset, BaselineId)` pair deterministically on `ManualClock`."""
    wall_t0 = time.perf_counter()
    cfg = config or ReplayConfig()
    events = dataset.events
    if not events:
        raise ValueError(f"Scenario {dataset.scenario_id} has no events")
    _validate_monotonic_events(events)

    raw_by_id: dict[str, RawEvent] = {ev.event_id: ev for ev in events}
    fg_ids = {ev.event_id for ev in events if ev.source == EventSource.FOREGROUND_CHAT}
    bg_events = [
        ev
        for ev in events
        if ev.source not in (EventSource.FOCUS_STATE, EventSource.FOREGROUND_CHAT)
    ]
    gt_interrupt_ids = {
        ev.event_id
        for ev in bg_events
        if ev.metadata.get("ground_truth_action") == "interrupt"
    }
    gt_defer_ids = {
        ev.event_id
        for ev in bg_events
        if ev.metadata.get("ground_truth_action") == "defer_digest"
    }
    busy_non_urgent = _count_busy_non_urgent_events(events)

    start_ms = events[0].timestamp_ms
    clock = ManualClock(start_ms=start_ms)

    local_sim = ThrottledSimProvider(
        clock=clock,
        name=cfg.provider_name,
        ttft_ms=cfg.ttft_ms,
        prefill_tokens_per_sec=cfg.prefill_tokens_per_sec,
        decode_tokens_per_sec=cfg.decode_tokens_per_sec,
        default_output_tokens=cfg.bg_output_tokens,
    )
    hybrid_provider: HybridSpilloverProvider | None = None
    active_provider: LLMProvider
    if baseline == BaselineId.B4_HYBRID_SPILLOVER:
        cloud_sim = ThrottledSimProvider(
            clock=clock,
            name="sim-cloud-spillover",
            ttft_ms=cloud_ttft_ms,
            prefill_tokens_per_sec=1_200.0,
            decode_tokens_per_sec=cloud_decode_tokens_per_sec,
            default_output_tokens=cfg.bg_output_tokens,
        )
        hybrid_provider = HybridSpilloverProvider(
            local_provider=local_sim,
            cloud_provider=cloud_sim,
            local_max_concurrency=cfg.scheduler.max_concurrency,
        )
        active_provider = hybrid_provider
    else:
        active_provider = local_sim

    # Configure scheduler per baseline
    if baseline in (BaselineId.B0_NAIVE, BaselineId.B1_FIXED_WINDOW):
        sched_cfg = SchedulerConfig(
            max_concurrency=cfg.scheduler.max_concurrency,
            enable_preemption=False,
            enable_backpressure=False,
            coalesce_high_watermark=10_000_000,
            token_budget_per_minute=10_000_000,
        )
    elif baseline == BaselineId.B2A_NO_PREEMPT:
        sched_cfg = cfg.scheduler.model_copy(deep=True)
        sched_cfg.enable_preemption = False
    elif baseline == BaselineId.B4_HYBRID_SPILLOVER:
        sched_cfg = cfg.scheduler.model_copy(deep=True)
        sched_cfg.enable_preemption = True
        sched_cfg.max_concurrency = cfg.scheduler.max_concurrency + 1
    else:
        sched_cfg = cfg.scheduler.model_copy(deep=True)
        sched_cfg.enable_preemption = True

    use_cascade = baseline in (
        BaselineId.B2A_NO_PREEMPT,
        BaselineId.B2B_NO_L1,
        BaselineId.B3_COOL_BREEZE,
        BaselineId.B4_HYBRID_SPILLOVER,
    )
    # Enforce each named baseline's architectural L1 contract regardless of config defaults
    # so B3/B2a/B4 never silently collapse into B2b when a config sets l1.enabled=False.
    use_l1 = use_cascade and baseline != BaselineId.B2B_NO_L1

    store: MemoryStore | None = MemoryStore(":memory:") if use_cascade else None
    wm: WorkingMemory | None = (
        WorkingMemory(store, config=cfg.working_memory, clock=clock)
        if store is not None
        else None
    )
    pref: PreferenceEngine | None = (
        PreferenceEngine(store, config=cfg.preference, clock=clock)
        if store is not None
        else None
    )
    # Shared evaluation-only WorkingMemory for consistent duplicate-spam topic identity across B0..B4
    eval_store = MemoryStore(":memory:")
    eval_wm = WorkingMemory(eval_store, config=cfg.working_memory, clock=clock)
    rule_store: DynamicRuleStore | None = (
        DynamicRuleStore(store=store, clock=clock)
        if (use_cascade and dataset.chat_rule_hooks)
        else None
    )
    active_l1_backend: EmbeddingBackend = (
        l1_backend if l1_backend is not None else BilingualLexicalBackend()
    )
    l1_cfg = cfg.l1.model_copy(update={"enabled": use_l1})
    l1_scorer: L1Scorer | None = (
        L1Scorer(
            config=l1_cfg,
            backend=active_l1_backend,
            working_memory=wm,
            preference_engine=pref,
            rule_store=rule_store,
        )
        if use_cascade
        else None
    )

    pool = PreemptivePool(provider=active_provider, clock=clock, config=sched_cfg)
    l2_cfg = cfg.l2.model_copy(
        update={
            "bg_sim_output_tokens": cfg.bg_output_tokens,
            "fg_sim_output_tokens": cfg.fg_output_tokens,
        }
    )

    current_focus = FocusState.IDLE

    def _live_focus() -> FocusState:
        return current_focus

    l2_decider: L2Decider | None = (
        L2Decider(
            pool=pool,
            clock=clock,
            config=l2_cfg,
            working_memory=wm,
            preference_engine=pref,
            focus_state_getter=_live_focus,
        )
        if use_cascade
        else None
    )

    pending_deferred_feedback: dict[str, tuple[list[str], EventEpisode, str]] = {}

    def _on_deferred_alerts_delivered(alerts: list[DeferredAlert]) -> None:
        if wm is not None:
            now = clock.now_ms()
            for alert in alerts:
                wm.record_alert_sent(
                    alert.topic_key,
                    episode_id=alert.episode_id,
                    urgency=alert.decision.urgency,
                    now_ms=now,
                )
        for alert in alerts:
            pending_fb = pending_deferred_feedback.pop(alert.episode_id, None)
            if pending_fb is not None:
                mids, ep_ref, topic_fp = pending_fb
                _apply_feedback_hooks(mids, ep_ref, topic_fp)

    def _on_focus(state: FocusState, _event: RawEvent) -> None:
        nonlocal current_focus
        current_focus = state
        if l2_decider is not None and state == FocusState.IDLE:
            flushed_alerts = l2_decider.flush_deferred_on_focus_change(
                state, now_ms=clock.now_ms()
            )
            if flushed_alerts:
                _on_deferred_alerts_delivered(flushed_alerts)

    coalescer: L0Coalescer | None = (
        L0Coalescer(
            clock=clock,
            config=cfg.l0,
            on_focus_change=_on_focus,
            early_urgent_check=(
                l1_scorer.is_subtle_urgent_event
                if (l1_scorer is not None and use_l1)
                else None
            ),
            rule_store=rule_store,
        )
        if use_cascade
        else None
    )
    fixed_batcher: FixedWindowBatcher | None = (
        FixedWindowBatcher(config=fixed_window_config, on_focus_change=_on_focus)
        if baseline == BaselineId.B1_FIXED_WINDOW
        else None
    )

    await pool.start()

    # Tracking accumulators
    pending_tasks: list[asyncio.Task[None]] = []
    p0_queue_waits: list[float] = []
    p0_e2e: dict[str, float] = {}
    p1_queue_waits: list[float] = []
    p1_e2e: list[float] = []
    bg_e2e: list[float] = []
    gt_urgent_e2e: dict[str, float] = {}
    silent_decisions = 0

    recalled_interrupt_ids: set[str] = set()
    recalled_defer_ids: set[str] = set()
    last_alerted_at_ms: dict[str, int] = {}
    interrupt_alerts_delivered = 0
    true_interrupt_alerts = 0
    false_interrupt_alerts = 0
    duplicate_spam_interrupts = 0
    defer_alerts_enqueued = 0
    true_defer_alerts = 0
    focus_interrupt_alerts = 0
    focus_false_interrupt_alerts = 0

    feedback_applied = 0
    auto_suppressed_topics: set[tuple[str, str, str]] = set()
    triggered_feedback_eids: set[str] = set()
    cross_source_linked_decisions = 0
    chat_rules_applied = 0
    naive_focus_updates = 0
    fb_seq = 0
    pending_chat_rule_times = sorted(dataset.chat_rule_hooks.keys()) if rule_store is not None else []
    chat_rule_cursor = 0
    seen_in_l0_output: set[str] = set()
    l1_dropped_event_ids: set[str] = set()
    event_final_action: dict[str, str] = {}
    failure_cases: list[FailureCaseRecord] = []

    def _apply_due_chat_rules(up_to_ms: int) -> None:
        nonlocal chat_rule_cursor, chat_rules_applied, current_focus
        if rule_store is None:
            return
        while (
            chat_rule_cursor < len(pending_chat_rule_times)
            and pending_chat_rule_times[chat_rule_cursor] <= up_to_ms
        ):
            hook_ts = pending_chat_rule_times[chat_rule_cursor]
            chat_rule_cursor += 1
            for cmd in dataset.chat_rule_hooks.get(hook_ts, []):
                actions = parse_chat_rule_actions(cmd)
                if actions:
                    res = rule_store.apply_actions(actions, now_ms=clock.now_ms())
                    chat_rules_applied += len(res.applied)
                    if res.focus_changed_to is not None:
                        current_focus = res.focus_changed_to
                        if l2_decider is not None and current_focus == FocusState.IDLE:
                            flushed_alerts = l2_decider.flush_deferred_on_focus_change(
                                current_focus, now_ms=clock.now_ms()
                            )
                            if flushed_alerts:
                                _on_deferred_alerts_delivered(flushed_alerts)

    def _apply_feedback_hooks(
        member_event_ids: list[str],
        episode: EventEpisode,
        topic_fp: str,
    ) -> None:
        nonlocal feedback_applied, fb_seq
        if pref is None or not dataset.feedback_hooks:
            return
        for eid in member_event_ids:
            if eid in triggered_feedback_eids:
                continue
            kinds = dataset.feedback_hooks.get(eid)
            if not kinds:
                continue
            triggered_feedback_eids.add(eid)
            for kind in kinds:
                fb_seq += 1
                sig = pref.apply_feedback(
                    UserFeedback(
                        feedback_id=f"{dataset.scenario_id.value}-{baseline.value}-fb-{fb_seq}",
                        episode_id=episode.episode_id,
                        timestamp_ms=clock.now_ms(),
                        kind=kind,
                    ),
                    source=episode.source,
                    channel_id=episode.channel_id,
                    topic_key=topic_fp,
                )
                feedback_applied += 1
                if sig.auto_suppressed:
                    auto_suppressed_topics.add(
                        (episode.source.value, episode.channel_id, topic_fp)
                    )

    def _record_background_decision(
        member_event_ids: list[str],
        action: ReminderAction,
        result: LLMResult,
        *,
        lane_priority: Priority,
        origin_ms: int,
        topic_key: str,
        focus_at_delivery: FocusState,
        has_cross_source_link: bool = False,
    ) -> None:
        nonlocal interrupt_alerts_delivered, true_interrupt_alerts, false_interrupt_alerts
        nonlocal duplicate_spam_interrupts, defer_alerts_enqueued, true_defer_alerts
        nonlocal focus_interrupt_alerts, focus_false_interrupt_alerts
        nonlocal cross_source_linked_decisions, silent_decisions

        completed_ms = clock.now_ms()
        ep_lat = float(max(0, completed_ms - origin_ms))
        bg_e2e.append(ep_lat)
        if lane_priority == Priority.P1_URGENT and use_cascade:
            p1_queue_waits.append(result.queue_wait_ms)
            p1_e2e.append(ep_lat)
        if has_cross_source_link:
            cross_source_linked_decisions += 1
        if result.shed:
            return
        if action == ReminderAction.SILENT_LOG:
            silent_decisions += 1

        for eid in member_event_ids:
            prev_act = event_final_action.get(eid)
            if prev_act != ReminderAction.INTERRUPT.value:
                event_final_action[eid] = action.value

        if action == ReminderAction.INTERRUPT:
            interrupt_alerts_delivered += 1
            new_gt_hits = [
                eid
                for eid in member_event_ids
                if eid in gt_interrupt_ids and eid not in recalled_interrupt_ids
            ]
            already_gt_hits = [
                eid
                for eid in member_event_ids
                if eid in gt_interrupt_ids and eid in recalled_interrupt_ids
            ]
            if new_gt_hits:
                true_interrupt_alerts += 1
                recalled_interrupt_ids.update(new_gt_hits)
                for eid in new_gt_hits:
                    gt_urgent_e2e[eid] = float(max(0, completed_ms - raw_by_id[eid].timestamp_ms))
            else:
                false_interrupt_alerts += 1
                prev_alert_ms = last_alerted_at_ms.get(topic_key)
                within_cooldown = (
                    prev_alert_ms is not None
                    and (completed_ms - prev_alert_ms) < cfg.working_memory.alert_cooldown_ms
                )
                is_dup = bool(already_gt_hits or within_cooldown)
                if is_dup:
                    duplicate_spam_interrupts += 1
                rep_eid = member_event_ids[-1] if member_event_ids else "unknown"
                rep_ev = raw_by_id.get(rep_eid)
                adv_cat = str(rep_ev.metadata.get("adversarial_category", "")) if rep_ev else ""
                ft = "duplicate_spam_interrupt" if is_dup else "false_positive_interrupt"
                stage = "cooldown_missing" if is_dup else "l2_over_classified"
                failure_cases.append(
                    FailureCaseRecord(
                        scenario_id=dataset.scenario_id,
                        baseline=baseline,
                        event_id=rep_eid,
                        source=rep_ev.source.value if rep_ev else "unknown",
                        channel_id=rep_ev.channel_id if rep_ev else "",
                        failure_type=ft,
                        expected_action=str(rep_ev.metadata.get("ground_truth_action", "silent_log"))
                        if rep_ev
                        else "silent_log",
                        actual_action=ReminderAction.INTERRUPT.value,
                        stage=stage,
                        adversarial_category=adv_cat,
                        content_preview=(rep_ev.content[:100] if rep_ev else ""),
                        diagnosis=_diagnose_failure(
                            failure_type=ft,
                            stage=stage,
                            adversarial_category=adv_cat,
                            baseline=baseline,
                        ),
                    )
                )

            last_alerted_at_ms[topic_key] = completed_ms
            if focus_at_delivery in (FocusState.DEEP_WORK, FocusState.IN_MEETING):
                focus_interrupt_alerts += 1
                if not new_gt_hits:
                    focus_false_interrupt_alerts += 1
        elif action == ReminderAction.DEFER_DIGEST:
            defer_alerts_enqueued += 1
            new_defer_hits = [
                eid
                for eid in member_event_ids
                if eid in gt_defer_ids and eid not in recalled_defer_ids
            ]
            if new_defer_hits:
                true_defer_alerts += 1
                recalled_defer_ids.update(new_defer_hits)

    def _record_foreground(event_id: str, result: LLMResult) -> None:
        if result.shed:
            return
        completed_ms = clock.now_ms()
        p0_queue_waits.append(result.queue_wait_ms)
        if event_id not in p0_e2e:
            p0_e2e[event_id] = float(max(0, completed_ms - raw_by_id[event_id].timestamp_ms))

    def _submit_episode_list(episodes: list[EventEpisode]) -> None:
        for ep in episodes:
            seen_in_l0_output.update(ep.event_ids)
            is_fg = (
                ep.priority == Priority.P0_FOREGROUND
                or ep.source == EventSource.FOREGROUND_CHAT
            )
            if use_cascade and l1_scorer is not None and l2_decider is not None:
                l1_eval = l1_scorer.score(ep, now_ms=clock.now_ms())
                if not l1_eval.should_escalate:
                    l1_dropped_event_ids.update(ep.event_ids)
                    continue
                scored_ep = l1_eval.episode
                if not is_fg:
                    decider = l2_decider
                    member_ids = list(scored_ep.event_ids)
                    origin_ms = scored_ep.window_end_ms
                    lane_prio = scored_ep.priority

                    async def _exec_l2(
                        _decider: L2Decider = decider,
                        _ep: EventEpisode = scored_ep,
                        _eval: L1Evaluation = l1_eval,
                        _mids: list[str] = member_ids,
                        _orig: int = origin_ms,
                        _prio: Priority = lane_prio,
                    ) -> None:
                        outcome = await _decider.decide(
                            _ep,
                            focus_state=current_focus,
                            related_hits=_eval.related_hits,
                            topic_fingerprint=_eval.topic_key,
                        )
                        retained_ids = set(outcome.decision.related_memory_ids)
                        has_cross = any(
                            h.is_cross_source and h.episode_id in retained_ids
                            for h in _eval.related_hits
                        )
                        eval_topic = eval_wm.topic_fingerprint(_ep)
                        _record_background_decision(
                            _mids,
                            outcome.decision.action,
                            outcome.llm_result,
                            lane_priority=_prio,
                            origin_ms=_orig,
                            topic_key=eval_topic,
                            focus_at_delivery=_live_focus(),
                            has_cross_source_link=has_cross,
                        )
                        if not outcome.llm_result.shed:
                            if outcome.decision.action == ReminderAction.INTERRUPT:
                                _apply_feedback_hooks(_mids, _ep, outcome.topic_fingerprint)
                            elif (
                                outcome.decision.action == ReminderAction.DEFER_DIGEST
                                and outcome.deferred is not None
                            ):
                                pending_deferred_feedback[_ep.episode_id] = (
                                    list(_mids),
                                    _ep,
                                    outcome.topic_fingerprint,
                                )

                    pending_tasks.append(
                        asyncio.create_task(_exec_l2(), name=f"bench-l2-{scored_ep.episode_id}")
                    )
                    continue
                ep = scored_ep

            # Foreground P0 (all modes) OR B1 Fixed-Window background episode
            if is_fg:
                fg_eid = ep.event_ids[0]
                raw_fg = raw_by_id[fg_eid]
                # Normalize foreground prompt directly from raw event content for strict parity across B0..B4
                norm_fg_ep = ep.model_copy(
                    update={
                        "merged_text": raw_fg.content,
                        "metadata": {
                            **ep.metadata,
                            "privacy_sensitive": bool(
                                raw_fg.metadata.get("privacy_sensitive", False)
                            ),
                        },
                    }
                )
                req = build_llm_request_for_episode(
                    norm_fg_ep,
                    focus_state=current_focus,
                    bg_output_tokens=cfg.bg_output_tokens,
                    fg_output_tokens=cfg.fg_output_tokens,
                )
                if baseline == BaselineId.B1_FIXED_WINDOW:
                    req = req.model_copy(update={"priority": Priority.P2_NORMAL})

                async def _exec_fg(_req: LLMRequest = req, _eid: str = fg_eid) -> None:
                    res = await pool.submit(_req)
                    _record_foreground(_eid, res)

                pending_tasks.append(asyncio.create_task(_exec_fg(), name=f"bench-fg-{fg_eid}"))
            else:
                b1_prompt = (
                    f"[focus={current_focus.value} | source={ep.source.value} "
                    f"| channel={ep.channel_id} | raw_count={ep.raw_count}]\n\n"
                    f"[EVENT]\n{ep.merged_text}"
                )
                req = build_llm_request_for_episode(
                    ep,
                    focus_state=current_focus,
                    bg_output_tokens=cfg.bg_output_tokens,
                    fg_output_tokens=cfg.fg_output_tokens,
                ).model_copy(
                    update={
                        "priority": Priority.P2_NORMAL,
                        "user_prompt": b1_prompt,
                    }
                )
                member_ids = list(ep.event_ids)
                origin_ms = ep.window_end_ms
                topic_key = eval_wm.topic_fingerprint(ep)

                async def _exec_b1(
                    _req: LLMRequest = req,
                    _ep: EventEpisode = ep,
                    _mids: list[str] = member_ids,
                    _orig: int = origin_ms,
                    _tk: str = topic_key,
                ) -> None:
                    res = await pool.submit(_req)
                    parsed, _ = parse_decision_json(res.content, episode=_ep)
                    _record_background_decision(
                        _mids,
                        parsed.action,
                        res,
                        lane_priority=Priority.P2_NORMAL,
                        origin_ms=_orig,
                        topic_key=_tk,
                        focus_at_delivery=_live_focus(),
                    )

                pending_tasks.append(
                    asyncio.create_task(_exec_b1(), name=f"bench-b1-{ep.episode_id}")
                )

    async def _settle(turns: int = 8) -> None:
        for _ in range(turns):
            await asyncio.sleep(0)

    async def _advance_until(target_ms: int) -> None:
        await _settle()
        while True:
            due_batch: int | None = None
            if coalescer is not None:
                due_batch = coalescer.next_flush_deadline_ms()
            elif fixed_batcher is not None:
                due_batch = fixed_batcher.next_flush_deadline_ms()
            due_clk = clock.next_waiter_ms()
            due_def = pref.next_deferred_deadline_ms() if pref is not None else None
            due_rule = (
                pending_chat_rule_times[chat_rule_cursor]
                if chat_rule_cursor < len(pending_chat_rule_times)
                else None
            )
            candidates = [
                ts
                for ts in (due_batch, due_clk, due_def, due_rule)
                if ts is not None and ts <= target_ms
            ]
            if not candidates:
                break
            next_ts = max(clock.now_ms(), min(candidates))
            if next_ts > clock.now_ms():
                await clock.advance_to(next_ts)
            await _settle()
            if due_rule is not None and clock.now_ms() >= due_rule:
                _apply_due_chat_rules(clock.now_ms())
                await _settle()
            if due_batch is not None and clock.now_ms() >= due_batch:
                if coalescer is not None:
                    flushed = coalescer.flush_due(clock.now_ms())
                    if flushed:
                        _submit_episode_list(flushed)
                        await _settle()
                elif fixed_batcher is not None:
                    flushed = fixed_batcher.flush_due(clock.now_ms())
                    if flushed:
                        _submit_episode_list(flushed)
                        await _settle()
            if l2_decider is not None and due_def is not None and clock.now_ms() >= due_def:
                flushed_aged = l2_decider.flush_aged_deferred(now_ms=clock.now_ms())
                if flushed_aged:
                    _on_deferred_alerts_delivered(flushed_aged)
                await _settle()

        await clock.advance_to(target_ms)
        await _settle()
        if coalescer is not None:
            flushed = coalescer.flush_due(clock.now_ms())
            if flushed:
                _submit_episode_list(flushed)
                await _settle()
        elif fixed_batcher is not None:
            flushed = fixed_batcher.flush_due(clock.now_ms())
            if flushed:
                _submit_episode_list(flushed)
                await _settle()
        if l2_decider is not None and pref is not None:
            due_def_end = pref.next_deferred_deadline_ms()
            if due_def_end is not None and clock.now_ms() >= due_def_end:
                flushed_aged_end = l2_decider.flush_aged_deferred(now_ms=clock.now_ms())
                if flushed_aged_end:
                    _on_deferred_alerts_delivered(flushed_aged_end)
                await _settle()

    try:
        idx = 0
        total = len(events)
        while idx < total:
            batch_ts = events[idx].timestamp_ms
            if batch_ts > clock.now_ms():
                await _advance_until(batch_ts)
            _apply_due_chat_rules(batch_ts)

            batch: list[RawEvent] = []
            while idx < total and events[idx].timestamp_ms == batch_ts:
                batch.append(events[idx])
                idx += 1

            for event in batch:
                if baseline == BaselineId.B0_NAIVE:
                    if event.source == EventSource.FOCUS_STATE:
                        naive_focus_updates += 1
                        current_focus = _parse_focus_state(event)
                        continue
                    is_fg = event.source == EventSource.FOREGROUND_CHAT
                    user_prompt = (
                        _format_foreground_prompt(event.content)
                        if is_fg
                        else (
                            f"[focus={current_focus.value} | source={event.source.value} "
                            f"| channel={event.channel_id} | raw_count=1]\n\n"
                            f"[EVENT]\n[{event.sender}] {event.content}"
                        )
                    )
                    req = LLMRequest(
                        request_id=f"b0-{event.event_id}",
                        priority=Priority.P2_NORMAL,
                        system_prompt=FOREGROUND_SYSTEM_PROMPT if is_fg else DEFAULT_SYSTEM_PROMPT,
                        user_prompt=user_prompt,
                        max_tokens=(
                            max(64, cfg.fg_output_tokens)
                            if is_fg
                            else max(256, cfg.bg_output_tokens)
                        ),
                        source=event.source,
                        channel_id=event.channel_id,
                        metadata={
                            "semantic_mode": "foreground" if is_fg else "background",
                            "sim_output_tokens": (
                                cfg.fg_output_tokens if is_fg else cfg.bg_output_tokens
                            ),
                            "privacy_sensitive": bool(
                                event.metadata.get("privacy_sensitive", False)
                            ),
                        },
                    )
                    if is_fg:
                        async def _exec_b0_fg(
                            _req: LLMRequest = req, _eid: str = event.event_id
                        ) -> None:
                            res = await pool.submit(_req)
                            _record_foreground(_eid, res)

                        pending_tasks.append(
                            asyncio.create_task(_exec_b0_fg(), name=f"bench-b0-fg-{event.event_id}")
                        )
                    else:
                        ep_single = EventEpisode(
                            episode_id=f"b0-ep-{event.event_id}",
                            source=event.source,
                            channel_id=event.channel_id,
                            window_start_ms=event.timestamp_ms,
                            window_end_ms=event.timestamp_ms,
                            event_ids=[event.event_id],
                            merged_text=event.content,
                            raw_count=1,
                            priority=Priority.P2_NORMAL,
                            metadata=dict(event.metadata),
                        )
                        tk = eval_wm.topic_fingerprint(ep_single)

                        async def _exec_b0_bg(
                            _req: LLMRequest = req,
                            _ep: EventEpisode = ep_single,
                            _ev: RawEvent = event,
                            _tk: str = tk,
                        ) -> None:
                            res = await pool.submit(_req)
                            parsed, _ = parse_decision_json(res.content, episode=_ep)
                            _record_background_decision(
                                [_ev.event_id],
                                parsed.action,
                                res,
                                lane_priority=Priority.P2_NORMAL,
                                origin_ms=_ev.timestamp_ms,
                                topic_key=_tk,
                                focus_at_delivery=_live_focus(),
                            )

                        pending_tasks.append(
                            asyncio.create_task(_exec_b0_bg(), name=f"bench-b0-bg-{event.event_id}")
                        )
                elif coalescer is not None:
                    emitted = coalescer.ingest(event)
                    if emitted:
                        _submit_episode_list(emitted)
                elif fixed_batcher is not None:
                    emitted = fixed_batcher.ingest(event)
                    if emitted:
                        _submit_episode_list(emitted)

            await _settle()

        # Final flush of remaining buffered buckets
        if coalescer is not None:
            rem = coalescer.flush_all()
            if rem:
                _submit_episode_list(rem)
                await _settle()
        elif fixed_batcher is not None:
            rem = fixed_batcher.flush_all()
            if rem:
                _submit_episode_list(rem)
                await _settle()

        safety_steps = 0
        while any(not t.done() for t in pending_tasks):
            safety_steps += 1
            if safety_steps > 500_000:
                raise RuntimeError(
                    f"BreezeBench deadlock guard exceeded on {dataset.scenario_id}/{baseline}"
                )
            stepped = await clock.step_next()
            await _settle()
            if l2_decider is not None and pref is not None:
                due_def_drain = pref.next_deferred_deadline_ms()
                if due_def_drain is not None and clock.now_ms() >= due_def_drain:
                    flushed_aged_drain = l2_decider.flush_aged_deferred(now_ms=clock.now_ms())
                    if flushed_aged_drain:
                        _on_deferred_alerts_delivered(flushed_aged_drain)
                    await _settle()
            if (
                stepped is None
                and clock.next_waiter_ms() is None
                and any(not t.done() for t in pending_tasks)
            ):
                raise RuntimeError(
                    f"BreezeBench deadlocked with pending tasks on {dataset.scenario_id}/{baseline}"
                )

        await asyncio.gather(*pending_tasks)
    finally:
        await pool.stop()
        if store is not None:
            store.close()
        eval_store.close()

    telemetry = pool.telemetry
    preemptions = sum(1 for ev in telemetry if ev.kind == SlotEventKind.PREEMPTED)
    promotions = sum(1 for ev in telemetry if ev.kind == SlotEventKind.PROMOTED)
    coalesced = sum(1 for ev in telemetry if ev.kind == SlotEventKind.COALESCED)
    shed = sum(1 for ev in telemetry if ev.kind == SlotEventKind.SHED)

    l0_stats = coalescer.stats if coalescer is not None else None
    l1_stats = l1_scorer.stats if l1_scorer is not None else None
    l2_stats = l2_decider.stats if l2_decider is not None else None

    if hybrid_provider is not None:
        started_calls = hybrid_provider.started_requests
        completed_calls = hybrid_provider.completed_requests
        cancelled_calls = hybrid_provider.cancelled_requests
        local_calls = hybrid_provider.local_calls
        cloud_calls = hybrid_provider.cloud_spillover_calls
        privacy_leaks = hybrid_provider.privacy_leaked_calls
        prompt_tokens = hybrid_provider.total_prompt_tokens
        comp_tokens = hybrid_provider.total_completion_tokens_generated
        wasted_tokens = hybrid_provider.wasted_tokens_from_cancelled
        max_local_conc = hybrid_provider.max_observed_local_concurrency
        max_total_conc = max(
            hybrid_provider.max_observed_total_concurrency,
            pool.max_observed_active_slots,
        )
    else:
        started_calls = local_sim.started_requests
        completed_calls = local_sim.completed_requests
        cancelled_calls = local_sim.cancelled_requests
        local_calls = started_calls
        cloud_calls = 0
        privacy_leaks = 0
        prompt_tokens = local_sim.total_prompt_tokens
        comp_tokens = local_sim.total_completion_tokens_generated
        wasted_tokens = local_sim.wasted_tokens_from_cancelled
        max_local_conc = max(
            local_sim.max_observed_concurrency,
            pool.max_observed_active_slots,
        )
        max_total_conc = max_local_conc

    focus_updates = (
        naive_focus_updates
        if baseline == BaselineId.B0_NAIVE
        else (
            fixed_batcher.focus_updates
            if fixed_batcher is not None
            else (l0_stats.focus_updates if l0_stats is not None else 0)
        )
    )
    episodes_emitted = (
        len(bg_events) + len(fg_ids)
        if baseline == BaselineId.B0_NAIVE
        else (
            fixed_batcher.episodes_emitted
            if fixed_batcher is not None
            else (l0_stats.episodes_emitted if l0_stats is not None else 0)
        )
    )

    quality = _build_quality_metrics(
        gt_interrupt_events=len(gt_interrupt_ids),
        recalled_interrupt_events=len(recalled_interrupt_ids),
        interrupt_alerts_delivered=interrupt_alerts_delivered,
        true_interrupt_alerts=true_interrupt_alerts,
        false_interrupt_alerts=false_interrupt_alerts,
        duplicate_spam_interrupts=duplicate_spam_interrupts,
        gt_defer_events=len(gt_defer_ids),
        recalled_defer_events=len(recalled_defer_ids),
        defer_alerts_enqueued=defer_alerts_enqueued,
        true_defer_alerts=true_defer_alerts,
        busy_non_urgent_events=busy_non_urgent,
        focus_interrupt_alerts=focus_interrupt_alerts,
        focus_false_interrupt_alerts=focus_false_interrupt_alerts,
    )
    efficiency = EfficiencyMetrics(
        raw_events=len(events),
        evaluable_background_events=len(bg_events),
        foreground_queries=len(fg_ids),
        focus_updates=focus_updates,
        l0_dropped_noise=l0_stats.dropped_noise if l0_stats is not None else 0,
        l0_dropped_duplicates=l0_stats.dropped_duplicates if l0_stats is not None else 0,
        l0_episodes_emitted=episodes_emitted,
        l1_dropped_low_score=l1_stats.dropped_low_score if l1_stats is not None else 0,
        l1_dropped_suppressed=l1_stats.dropped_suppressed if l1_stats is not None else 0,
        l1_promoted_urgent=l1_stats.promoted_urgent if l1_stats is not None else 0,
        llm_calls_started=started_calls,
        llm_calls_completed=completed_calls,
        llm_calls_cancelled=cancelled_calls,
        local_llm_calls=local_calls,
        cloud_spillover_calls=cloud_calls,
        cloud_spillover_ratio=round(cloud_calls / max(1, started_calls), 4),
        privacy_leaked_calls=privacy_leaks,
        call_compression_ratio=round(len(events) / max(1, started_calls), 2),
        total_prompt_tokens=prompt_tokens,
        total_completion_tokens=comp_tokens,
        total_tokens=prompt_tokens + comp_tokens,
        wasted_tokens_from_cancelled=wasted_tokens,
        preemptions=preemptions,
        promotions=promotions,
        coalesced_requests=coalesced,
        shed_requests=shed,
        max_observed_local_concurrency=max_local_conc,
        max_observed_total_concurrency=max_total_conc,
    )

    p0_e2e_vals = list(p0_e2e.values())
    gt_e2e_vals = list(gt_urgent_e2e.values())
    wall_elapsed_ms = round((time.perf_counter() - wall_t0) * 1000.0, 2)

    # Record honest False Negative cases for missed GT interrupts and missed GT defers
    for missed_eid in sorted(gt_interrupt_ids - recalled_interrupt_ids):
        ev = raw_by_id[missed_eid]
        adv_cat = str(ev.metadata.get("adversarial_category", ""))
        if baseline == BaselineId.B0_NAIVE:
            stage = "l2_under_classified"
        elif missed_eid in l1_dropped_event_ids:
            stage = "l1_dropped"
        elif missed_eid not in seen_in_l0_output:
            stage = "l0_dropped"
        else:
            stage = "l2_under_classified"
        actual_act = event_final_action.get(missed_eid, stage)
        failure_cases.append(
            FailureCaseRecord(
                scenario_id=dataset.scenario_id,
                baseline=baseline,
                event_id=missed_eid,
                source=ev.source.value,
                channel_id=ev.channel_id,
                failure_type="false_negative_interrupt",
                expected_action="interrupt",
                actual_action=actual_act,
                stage=stage,
                adversarial_category=adv_cat,
                content_preview=ev.content[:100],
                diagnosis=_diagnose_failure(
                    failure_type="false_negative_interrupt",
                    stage=stage,
                    adversarial_category=adv_cat,
                    baseline=baseline,
                ),
            )
        )
    for missed_def_eid in sorted(gt_defer_ids - recalled_defer_ids):
        ev = raw_by_id[missed_def_eid]
        adv_cat = str(ev.metadata.get("adversarial_category", ""))
        if baseline == BaselineId.B0_NAIVE:
            stage = "l2_under_classified"
        elif missed_def_eid in l1_dropped_event_ids:
            stage = "l1_dropped"
        elif missed_def_eid not in seen_in_l0_output:
            stage = "l0_dropped"
        else:
            stage = "l2_under_classified"
        actual_act = event_final_action.get(missed_def_eid, stage)
        failure_cases.append(
            FailureCaseRecord(
                scenario_id=dataset.scenario_id,
                baseline=baseline,
                event_id=missed_def_eid,
                source=ev.source.value,
                channel_id=ev.channel_id,
                failure_type="false_negative_defer",
                expected_action="defer_digest",
                actual_action=actual_act,
                stage=stage,
                adversarial_category=adv_cat,
                content_preview=ev.content[:100],
                diagnosis=_diagnose_failure(
                    failure_type="false_negative_defer",
                    stage=stage,
                    adversarial_category=adv_cat,
                    baseline=baseline,
                ),
            )
        )

    return ScenarioRunResult(
        scenario_id=dataset.scenario_id,
        baseline=baseline,
        provider_name=active_provider.name,
        quality=quality,
        efficiency=efficiency,
        p0_queue_wait=compute_latency_quantiles(p0_queue_waits, total_expected=len(fg_ids)),
        p0_e2e=compute_latency_quantiles(p0_e2e_vals, total_expected=len(fg_ids)),
        p1_queue_wait=compute_latency_quantiles(p1_queue_waits),
        p1_e2e=compute_latency_quantiles(p1_e2e),
        gt_urgent_e2e=compute_latency_quantiles(gt_e2e_vals, total_expected=len(gt_interrupt_ids)),
        deferred_flushed=l2_stats.deferred_flushed_count if l2_stats is not None else 0,
        feedback_applied=feedback_applied,
        auto_suppressed_topics=len(auto_suppressed_topics),
        cross_source_linked_decisions=cross_source_linked_decisions,
        chat_rules_applied=chat_rules_applied,
        l1_backend_name=active_l1_backend.name,
        failure_cases=failure_cases,
        simulated_duration_ms=clock.now_ms() - start_ms,
        wall_elapsed_ms=wall_elapsed_ms,
        raw_p0_queue_waits_ms=p0_queue_waits,
        raw_p0_e2e_ms=p0_e2e_vals,
        raw_p1_queue_waits_ms=p1_queue_waits,
        raw_p1_e2e_ms=p1_e2e,
        raw_gt_urgent_e2e_ms=gt_e2e_vals,
        raw_bg_e2e_ms=bg_e2e,
        l2_silent_count=l2_stats.silent_log_count if l2_stats is not None else silent_decisions,
    )


def _attach_b0_deltas(runs: list[ScenarioRunResult]) -> list[ScenarioRunResult]:
    """Populate `call_reduction_pct_vs_b0` and `token_savings_pct_vs_b0` per scenario."""
    b0_by_scenario = {
        r.scenario_id: r for r in runs if r.baseline == BaselineId.B0_NAIVE
    }
    updated: list[ScenarioRunResult] = []
    for r in runs:
        ref = b0_by_scenario.get(r.scenario_id)
        if ref is None:
            updated.append(r)
            continue
        call_red = (
            round(((ref.efficiency.llm_calls_started - r.efficiency.llm_calls_started) / ref.efficiency.llm_calls_started) * 100.0, 2)
            if ref.efficiency.llm_calls_started > 0
            else 0.0
        )
        tok_sav = (
            round(((ref.efficiency.total_tokens - r.efficiency.total_tokens) / ref.efficiency.total_tokens) * 100.0, 2)
            if ref.efficiency.total_tokens > 0
            else 0.0
        )
        eff = r.efficiency.model_copy(
            update={
                "call_reduction_pct_vs_b0": call_red,
                "token_savings_pct_vs_b0": tok_sav,
            }
        )
        updated.append(r.model_copy(update={"efficiency": eff}))
    return updated


def _aggregate_baseline_summaries(
    runs: list[ScenarioRunResult],
    baselines: list[BaselineId],
) -> list[BaselineSuiteSummary]:
    """Compute micro-pooled suite-level aggregates across all scenarios per baseline."""
    b0_runs = [r for r in runs if r.baseline == BaselineId.B0_NAIVE]
    b0_calls = sum(r.efficiency.llm_calls_started for r in b0_runs)
    b0_tokens = sum(r.efficiency.total_tokens for r in b0_runs)

    summaries: list[BaselineSuiteSummary] = []
    for bl in baselines:
        bl_runs = [r for r in runs if r.baseline == bl]
        if not bl_runs:
            continue

        quality = _build_quality_metrics(
            gt_interrupt_events=sum(r.quality.gt_interrupt_events for r in bl_runs),
            recalled_interrupt_events=sum(r.quality.recalled_interrupt_events for r in bl_runs),
            interrupt_alerts_delivered=sum(r.quality.interrupt_alerts_delivered for r in bl_runs),
            true_interrupt_alerts=sum(r.quality.true_interrupt_alerts for r in bl_runs),
            false_interrupt_alerts=sum(r.quality.false_interrupt_alerts for r in bl_runs),
            duplicate_spam_interrupts=sum(r.quality.duplicate_spam_interrupts for r in bl_runs),
            gt_defer_events=sum(r.quality.gt_defer_events for r in bl_runs),
            recalled_defer_events=sum(r.quality.recalled_defer_events for r in bl_runs),
            defer_alerts_enqueued=sum(r.quality.defer_alerts_enqueued for r in bl_runs),
            true_defer_alerts=sum(r.quality.true_defer_alerts for r in bl_runs),
            busy_non_urgent_events=sum(r.quality.busy_non_urgent_events for r in bl_runs),
            focus_interrupt_alerts=sum(r.quality.focus_interrupt_alerts for r in bl_runs),
            focus_false_interrupt_alerts=sum(r.quality.focus_false_interrupt_alerts for r in bl_runs),
        )

        raw_events = sum(r.efficiency.raw_events for r in bl_runs)
        calls_started = sum(r.efficiency.llm_calls_started for r in bl_runs)
        cloud_calls = sum(r.efficiency.cloud_spillover_calls for r in bl_runs)
        total_tokens = sum(r.efficiency.total_tokens for r in bl_runs)
        call_red = (
            round(((b0_calls - calls_started) / b0_calls) * 100.0, 2) if b0_calls > 0 else None
        )
        tok_sav = (
            round(((b0_tokens - total_tokens) / b0_tokens) * 100.0, 2) if b0_tokens > 0 else None
        )

        efficiency = EfficiencyMetrics(
            raw_events=raw_events,
            evaluable_background_events=sum(r.efficiency.evaluable_background_events for r in bl_runs),
            foreground_queries=sum(r.efficiency.foreground_queries for r in bl_runs),
            focus_updates=sum(r.efficiency.focus_updates for r in bl_runs),
            l0_dropped_noise=sum(r.efficiency.l0_dropped_noise for r in bl_runs),
            l0_dropped_duplicates=sum(r.efficiency.l0_dropped_duplicates for r in bl_runs),
            l0_episodes_emitted=sum(r.efficiency.l0_episodes_emitted for r in bl_runs),
            l1_dropped_low_score=sum(r.efficiency.l1_dropped_low_score for r in bl_runs),
            l1_dropped_suppressed=sum(r.efficiency.l1_dropped_suppressed for r in bl_runs),
            l1_promoted_urgent=sum(r.efficiency.l1_promoted_urgent for r in bl_runs),
            llm_calls_started=calls_started,
            llm_calls_completed=sum(r.efficiency.llm_calls_completed for r in bl_runs),
            llm_calls_cancelled=sum(r.efficiency.llm_calls_cancelled for r in bl_runs),
            local_llm_calls=sum(r.efficiency.local_llm_calls for r in bl_runs),
            cloud_spillover_calls=cloud_calls,
            cloud_spillover_ratio=round(cloud_calls / max(1, calls_started), 4),
            privacy_leaked_calls=sum(r.efficiency.privacy_leaked_calls for r in bl_runs),
            call_compression_ratio=round(raw_events / max(1, calls_started), 2),
            call_reduction_pct_vs_b0=call_red,
            total_prompt_tokens=sum(r.efficiency.total_prompt_tokens for r in bl_runs),
            total_completion_tokens=sum(r.efficiency.total_completion_tokens for r in bl_runs),
            total_tokens=total_tokens,
            wasted_tokens_from_cancelled=sum(r.efficiency.wasted_tokens_from_cancelled for r in bl_runs),
            token_savings_pct_vs_b0=tok_sav,
            preemptions=sum(r.efficiency.preemptions for r in bl_runs),
            promotions=sum(r.efficiency.promotions for r in bl_runs),
            coalesced_requests=sum(r.efficiency.coalesced_requests for r in bl_runs),
            shed_requests=sum(r.efficiency.shed_requests for r in bl_runs),
            max_observed_local_concurrency=max(
                r.efficiency.max_observed_local_concurrency for r in bl_runs
            ),
            max_observed_total_concurrency=max(
                r.efficiency.max_observed_total_concurrency for r in bl_runs
            ),
        )

        all_p0_q = [v for r in bl_runs for v in r.raw_p0_queue_waits_ms]
        all_p0_e = [v for r in bl_runs for v in r.raw_p0_e2e_ms]
        all_p1_q = [v for r in bl_runs for v in r.raw_p1_queue_waits_ms]
        all_p1_e = [v for r in bl_runs for v in r.raw_p1_e2e_ms]
        all_gt_e = [v for r in bl_runs for v in r.raw_gt_urgent_e2e_ms]

        summaries.append(
            BaselineSuiteSummary(
                baseline=bl,
                scenarios_evaluated=len(bl_runs),
                quality=quality,
                efficiency=efficiency,
                p0_queue_wait=compute_latency_quantiles(
                    all_p0_q, total_expected=efficiency.foreground_queries
                ),
                p0_e2e=compute_latency_quantiles(
                    all_p0_e, total_expected=efficiency.foreground_queries
                ),
                p1_queue_wait=compute_latency_quantiles(all_p1_q),
                p1_e2e=compute_latency_quantiles(all_p1_e),
                gt_urgent_e2e=compute_latency_quantiles(
                    all_gt_e, total_expected=quality.gt_interrupt_events
                ),
                deferred_flushed=sum(r.deferred_flushed for r in bl_runs),
                feedback_applied=sum(r.feedback_applied for r in bl_runs),
                auto_suppressed_topics=sum(r.auto_suppressed_topics for r in bl_runs),
                cross_source_linked_decisions=sum(
                    r.cross_source_linked_decisions for r in bl_runs
                ),
            )
        )
    return summaries


async def run_breezebench_suite(
    *,
    scenarios: list[ScenarioDataset] | None = None,
    scenario_ids: tuple[ScenarioId, ...] = DEFAULT_SCENARIOS,
    baselines: tuple[BaselineId, ...] = DEFAULT_BASELINES,
    config: ReplayConfig | None = None,
    fixed_window_config: FixedWindowConfig | None = None,
    l1_backend: EmbeddingBackend | None = None,
) -> BreezeBenchSuiteReport:
    """Run the complete BreezeBench-v1/v2 suite across scenarios and baselines."""
    cfg = config or ReplayConfig()
    datasets = scenarios if scenarios is not None else build_all_scenarios(scenario_ids)
    bl_list = list(baselines)
    active_backend = l1_backend if l1_backend is not None else BilingualLexicalBackend()

    raw_runs: list[ScenarioRunResult] = []
    for ds in datasets:
        for bl in bl_list:
            res = await run_scenario_baseline(
                ds,
                bl,
                config=cfg,
                fixed_window_config=fixed_window_config,
                l1_backend=active_backend,
            )
            raw_runs.append(res)

    runs = _attach_b0_deltas(raw_runs)
    summaries = _aggregate_baseline_summaries(runs, bl_list)
    eff_fixed = fixed_window_config or FixedWindowConfig()
    is_v2 = any(
        ds.scenario_id in (ScenarioId.S6_MULTIMODAL_CHAT_RULES, ScenarioId.S7_ADVERSARIAL_HARD_CASES)
        for ds in datasets
    )
    return BreezeBenchSuiteReport(
        benchmark_version="BreezeBench-v2" if is_v2 else "BreezeBench-v1",
        provider_name=cfg.provider_name,
        l1_backend_name=active_backend.name,
        fixed_window_ms=eff_fixed.window_ms,
        local_max_concurrency=cfg.scheduler.max_concurrency,
        ttft_ms=cfg.ttft_ms,
        decode_tokens_per_sec=cfg.decode_tokens_per_sec,
        scenarios=[ds.scenario_id for ds in datasets],
        baselines=bl_list,
        runs=runs,
        baseline_summaries=summaries,
    )


async def evaluate_real_capture_trace(
    trace_path: str | Path,
    *,
    config: ReplayConfig | None = None,
    baselines: tuple[BaselineId, ...] = (
        BaselineId.B0_NAIVE,
        BaselineId.B1_FIXED_WINDOW,
        BaselineId.B2B_NO_L1,
        BaselineId.B3_COOL_BREEZE,
    ),
    fixed_window_config: FixedWindowConfig | None = None,
    l1_backend: EmbeddingBackend | None = None,
    prior_skipped_corrupt: int = 0,
    prior_clamped_non_monotonic: int = 0,
) -> RealCaptureEvalReport:
    """Replay an unlabeled anonymized real-world JSONL capture across B0..B3."""
    cfg = config or ReplayConfig()
    active_backend = l1_backend if l1_backend is not None else BilingualLexicalBackend()
    events, skipped_corrupt, clamped = load_jsonl_events_resilient(trace_path)
    if not events:
        raise ValueError(f"Real capture trace has no valid events: {trace_path}")

    by_source = Counter(ev.source.value for ev in events)
    focus_counts: Counter[str] = Counter()
    bg_ts: list[int] = []
    for ev in events:
        if ev.source == EventSource.FOCUS_STATE:
            focus_counts[_parse_focus_state(ev).value] += 1
        elif ev.source != EventSource.FOREGROUND_CHAT:
            bg_ts.append(ev.timestamp_ms)

    peak_per_min = 0
    if bg_ts:
        left = 0
        for right, t_r in enumerate(bg_ts):
            while bg_ts[left] <= t_r - 60_000:
                left += 1
            peak_per_min = max(peak_per_min, right - left + 1)

    duration_ms = events[-1].timestamp_ms - events[0].timestamp_ms if len(events) >= 2 else 0
    dataset = ScenarioDataset(
        scenario_id=ScenarioId.S1_BURST_NOISE,
        title=f"Real Capture ({Path(trace_path).name})",
        description="Anonymized live workstation capture replayed on deterministic ManualClock.",
        events=events,
    )

    # Also capture L2 action breakdown cleanly per baseline by inspecting RunResult + direct counts
    raw_results: list[RealCaptureBaselineResult] = []
    b0_calls = 0
    b0_tokens = 0
    for bl in baselines:
        run_res = await run_scenario_baseline(
            dataset,
            bl,
            config=cfg,
            fixed_window_config=fixed_window_config,
            l1_backend=active_backend,
        )
        eff = run_res.efficiency
        q = run_res.quality
        if bl == BaselineId.B0_NAIVE:
            b0_calls = eff.llm_calls_started
            b0_tokens = eff.total_tokens

        l2_int = q.interrupt_alerts_delivered
        l2_def = q.defer_alerts_enqueued
        l2_sil = run_res.l2_silent_count
        lat_samples = run_res.raw_bg_e2e_ms or run_res.raw_p1_e2e_ms or run_res.raw_p0_e2e_ms
        p95_lat = percentile_nearest_rank(lat_samples, 95.0) if lat_samples else 0.0

        raw_results.append(
            RealCaptureBaselineResult(
                baseline=bl,
                l1_backend_name=active_backend.name,
                raw_events=eff.raw_events,
                background_events=eff.evaluable_background_events,
                focus_updates=eff.focus_updates,
                l0_dropped_noise=eff.l0_dropped_noise,
                l0_dropped_duplicates=eff.l0_dropped_duplicates,
                l0_episodes_emitted=eff.l0_episodes_emitted,
                l1_dropped_low_score=eff.l1_dropped_low_score,
                l1_dropped_suppressed=eff.l1_dropped_suppressed,
                l1_promoted_urgent=eff.l1_promoted_urgent,
                llm_calls_started=eff.llm_calls_started,
                total_prompt_tokens=eff.total_prompt_tokens,
                total_completion_tokens=eff.total_completion_tokens,
                total_tokens=eff.total_tokens,
                l2_interrupts=l2_int,
                l2_deferred=l2_def,
                l2_silent=l2_sil,
                deferred_flushed=run_res.deferred_flushed,
                p95_decision_latency_ms=p95_lat,
                simulated_duration_ms=run_res.simulated_duration_ms,
            )
        )

    final_results: list[RealCaptureBaselineResult] = []
    for item in raw_results:
        call_red = (
            round(((b0_calls - item.llm_calls_started) / b0_calls) * 100.0, 2)
            if b0_calls > 0
            else None
        )
        tok_sav = (
            round(((b0_tokens - item.total_tokens) / b0_tokens) * 100.0, 2)
            if b0_tokens > 0
            else None
        )
        final_results.append(
            item.model_copy(
                update={
                    "call_reduction_pct_vs_b0": call_red,
                    "token_savings_pct_vs_b0": tok_sav,
                }
            )
        )

    return RealCaptureEvalReport(
        trace_path=Path(trace_path).name,
        provider_name=cfg.provider_name,
        total_events=len(events),
        background_events=len(bg_ts),
        focus_updates=by_source.get(EventSource.FOCUS_STATE.value, 0),
        duration_ms=duration_ms,
        peak_bg_events_per_min=peak_per_min,
        skipped_corrupt_lines=skipped_corrupt + max(0, prior_skipped_corrupt),
        clamped_non_monotonic=clamped + max(0, prior_clamped_non_monotonic),
        by_source=dict(by_source),
        focus_state_counts=dict(focus_counts),
        baselines=final_results,
    )


__all__ = [
    "evaluate_real_capture_trace",
    "run_breezebench_suite",
    "run_scenario_baseline",
]
