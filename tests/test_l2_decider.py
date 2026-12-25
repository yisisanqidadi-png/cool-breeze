"""Unit tests for the L2 cross-source decision engine and structured reminder router."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable

import pytest

from cool_breeze.core.clock import ManualClock
from cool_breeze.core.memory_types import (
    CooldownResult,
    DeferredAlert,
    MemoryHit,
    PreferenceEngineProtocol,
    PreferenceSignal,
    WorkingMemoryProtocol,
)
from cool_breeze.core.schemas import (
    DecisionRecord,
    EventEpisode,
    EventSource,
    FocusState,
    LLMChunk,
    LLMRequest,
    Priority,
    ReminderAction,
    UserFeedback,
)
from cool_breeze.funnel.l2_decider import (
    L2Config,
    L2Decider,
    parse_decision_json,
)
from cool_breeze.scheduler.preemptive_pool import PreemptivePool, SchedulerConfig


def _make_episode(
    *,
    episode_id: str = "ep-1",
    source: EventSource = EventSource.IM_GROUP,
    channel_id: str = "dev-ops",
    merged_text: str = "Build pipeline failed on payment-service",
    priority: Priority = Priority.P2_NORMAL,
    raw_count: int = 2,
    l1_score: float = 0.72,
    window_start_ms: int = 1_000,
    window_end_ms: int = 2_000,
    metadata: dict[str, object] | None = None,
) -> EventEpisode:
    return EventEpisode(
        episode_id=episode_id,
        source=source,
        channel_id=channel_id,
        window_start_ms=window_start_ms,
        window_end_ms=window_end_ms,
        event_ids=[f"{episode_id}-ev-1"],
        merged_text=merged_text,
        raw_count=raw_count,
        priority=priority,
        l1_score=l1_score,
        metadata=dict(metadata) if metadata else {},
    )


class DeterministicLLMProvider:
    """Zero-sleep deterministic streaming LLMProvider stub for unit tests."""

    def __init__(
        self,
        responder: Callable[[LLMRequest], str],
        *,
        clock: ManualClock,
        name: str = "stub-l2-llm",
        prompt_tokens: int = 120,
        completion_tokens: int = 36,
    ) -> None:
        self._responder = responder
        self._clock = clock
        self._name = name
        self._prompt_tokens = prompt_tokens
        self._completion_tokens = completion_tokens
        self.requests: list[LLMRequest] = []

    @property
    def name(self) -> str:
        return self._name

    async def stream_generate(self, request: LLMRequest) -> AsyncIterator[LLMChunk]:
        self.requests.append(request)
        text = self._responder(request)
        mid = max(1, len(text) // 2) if text else 0
        now_ms = self._clock.now_ms()
        if len(text) > 1:
            yield LLMChunk(
                request_id=request.request_id,
                delta=text[:mid],
                token_index=0,
                timestamp_ms=now_ms,
                is_final=False,
                prompt_tokens=self._prompt_tokens,
                completion_tokens=max(1, self._completion_tokens // 2),
            )
            yield LLMChunk(
                request_id=request.request_id,
                delta=text[mid:],
                token_index=1,
                timestamp_ms=now_ms,
                is_final=True,
                prompt_tokens=self._prompt_tokens,
                completion_tokens=self._completion_tokens,
            )
        else:
            yield LLMChunk(
                request_id=request.request_id,
                delta=text,
                token_index=0,
                timestamp_ms=now_ms,
                is_final=True,
                prompt_tokens=self._prompt_tokens,
                completion_tokens=self._completion_tokens,
            )


class StubWorkingMemory:
    """Self-contained `WorkingMemoryProtocol` stub with cooldown & escalation support."""

    def __init__(
        self,
        *,
        cooldown_ms: int = 300_000,
        escalation_delta: int = 2,
        preset_hits: list[MemoryHit] | None = None,
    ) -> None:
        self.cooldown_ms = cooldown_ms
        self.escalation_delta = escalation_delta
        self.preset_hits: list[MemoryHit] = list(preset_hits or [])
        self.recorded_episodes: list[tuple[str, str, int, int | None]] = []
        self.alerts_sent: dict[str, tuple[str, int, int]] = {}
        self.retrieve_calls: int = 0

    def extract_entities(
        self,
        text: str,
        metadata: dict[str, object] | None = None,
    ) -> list[str]:
        return [tok.lower() for tok in text.split() if len(tok) >= 4][:5]

    def topic_fingerprint(self, episode: EventEpisode) -> str:
        return f"fp:{episode.channel_id}"

    def record_episode(
        self,
        episode: EventEpisode,
        *,
        summary: str,
        urgency: int = 2,
        now_ms: int | None = None,
        entities: list[str] | None = None,
    ) -> None:
        self.recorded_episodes.append((episode.episode_id, summary, urgency, now_ms))

    def retrieve_related(
        self,
        episode: EventEpisode,
        *,
        now_ms: int | None = None,
        limit: int = 5,
    ) -> list[MemoryHit]:
        self.retrieve_calls += 1
        return self.preset_hits[:limit]

    def check_cooldown(
        self,
        topic_fingerprint: str,
        *,
        urgency: int,
        now_ms: int | None = None,
    ) -> CooldownResult:
        ts = now_ms or 0
        prev = self.alerts_sent.get(topic_fingerprint)
        if prev is None:
            return CooldownResult(
                topic_fingerprint=topic_fingerprint,
                suppressed=False,
                escalated=False,
                reason="first_alert",
            )
        _, last_urgency, last_sent_ms = prev
        if ts - last_sent_ms >= self.cooldown_ms:
            return CooldownResult(
                topic_fingerprint=topic_fingerprint,
                suppressed=False,
                escalated=False,
                last_sent_ms=last_sent_ms,
                last_urgency=last_urgency,
                reason="cooldown_expired",
            )
        if urgency >= last_urgency + self.escalation_delta or urgency >= 5 > last_urgency:
            return CooldownResult(
                topic_fingerprint=topic_fingerprint,
                suppressed=False,
                escalated=True,
                last_sent_ms=last_sent_ms,
                last_urgency=last_urgency,
                reason="urgency_escalated",
            )
        return CooldownResult(
            topic_fingerprint=topic_fingerprint,
            suppressed=True,
            escalated=False,
            last_sent_ms=last_sent_ms,
            last_urgency=last_urgency,
            reason="within_cooldown",
        )

    def record_alert_sent(
        self,
        topic_fingerprint: str,
        *,
        episode_id: str,
        urgency: int,
        now_ms: int | None = None,
    ) -> None:
        self.alerts_sent[topic_fingerprint] = (episode_id, urgency, now_ms or 0)


class StubPreferenceEngine:
    """Self-contained `PreferenceEngineProtocol` stub for focus routing & deferred queue."""

    def __init__(self, *, default_max_age_ms: int = 1_800_000) -> None:
        self.default_max_age_ms = default_max_age_ms
        self.auto_suppressed_keys: set[tuple[EventSource, str, str]] = set()
        self.deferred_queue: list[DeferredAlert] = []
        self._next_defer_id = 1

    def get_signal(
        self,
        source: EventSource,
        channel_id: str,
        topic_key: str,
    ) -> PreferenceSignal:
        suppressed = (source, channel_id, topic_key) in self.auto_suppressed_keys
        return PreferenceSignal(
            source=source,
            channel_id=channel_id,
            topic_key=topic_key,
            auto_suppressed=suppressed,
        )

    def apply_feedback(
        self,
        feedback: UserFeedback,
        *,
        source: EventSource,
        channel_id: str,
        topic_key: str,
    ) -> PreferenceSignal:
        return self.get_signal(source, channel_id, topic_key)

    def route_action(
        self,
        *,
        urgency: int,
        focus_state: FocusState,
        cooldown: CooldownResult | None = None,
        auto_suppressed: bool = False,
    ) -> ReminderAction:
        if cooldown is not None and cooldown.suppressed:
            return ReminderAction.SILENT_LOG
        if auto_suppressed and urgency < 5:
            return ReminderAction.SILENT_LOG
        if urgency <= 2:
            return ReminderAction.SILENT_LOG
        if urgency >= 5:
            return ReminderAction.INTERRUPT
        if focus_state == FocusState.IDLE:
            return ReminderAction.INTERRUPT
        return ReminderAction.DEFER_DIGEST

    def enqueue_deferred(
        self,
        decision: DecisionRecord,
        *,
        source: EventSource,
        channel_id: str,
        topic_key: str,
        now_ms: int | None = None,
    ) -> DeferredAlert:
        alert = DeferredAlert(
            defer_id=self._next_defer_id,
            episode_id=decision.episode_id,
            source=source,
            channel_id=channel_id,
            topic_key=topic_key,
            deferred_at_ms=now_ms or 0,
            decision=decision,
        )
        self._next_defer_id += 1
        self.deferred_queue.append(alert)
        return alert

    def flush_deferred(
        self,
        *,
        now_ms: int | None = None,
        max_age_ms: int | None = None,
        force: bool = False,
    ) -> list[DeferredAlert]:
        if force:
            flushed = list(self.deferred_queue)
            self.deferred_queue.clear()
            return flushed
        ts = now_ms or 0
        age_limit = self.default_max_age_ms if max_age_ms is None else max_age_ms
        flushed: list[DeferredAlert] = []
        remaining: list[DeferredAlert] = []
        for alert in self.deferred_queue:
            if ts - alert.deferred_at_ms >= age_limit:
                flushed.append(alert)
            else:
                remaining.append(alert)
        self.deferred_queue = remaining
        return flushed


# ---------------------------------------------------------------------------
# Protocol conformance sanity checks
# ---------------------------------------------------------------------------


def test_stubs_satisfy_frozen_protocols() -> None:
    assert isinstance(StubWorkingMemory(), WorkingMemoryProtocol)
    assert isinstance(StubPreferenceEngine(), PreferenceEngineProtocol)


# ---------------------------------------------------------------------------
# parse_decision_json tests
# ---------------------------------------------------------------------------


def test_parse_decision_json_clean() -> None:
    ep = _make_episode(episode_id="ep-clean")
    raw = json.dumps(
        {
            "action": "interrupt",
            "urgency": 5,
            "title": "Prod API Down",
            "summary": "5xx spike on payment-service.",
            "reasoning": "Customer-facing outage.",
        }
    )
    decision, used_fallback = parse_decision_json(raw, episode=ep)
    assert used_fallback is False
    assert decision.episode_id == "ep-clean"
    assert decision.action == ReminderAction.INTERRUPT
    assert decision.urgency == 5
    assert decision.title == "Prod API Down"
    assert decision.summary == "5xx spike on payment-service."
    assert decision.reasoning == "Customer-facing outage."


def test_parse_decision_json_fenced_blocks() -> None:
    ep = _make_episode(episode_id="ep-fence")
    raw_json_fence = (
        "```json\n"
        '{"action": "defer_digest", "urgency": 3, "title": "PR Review", '
        '"summary": "Needs review today", "reasoning": "Non-blocking"}\n'
        "```"
    )
    dec1, fb1 = parse_decision_json(raw_json_fence, episode=ep)
    assert fb1 is False
    assert dec1.action == ReminderAction.DEFER_DIGEST
    assert dec1.urgency == 3
    assert dec1.title == "PR Review"

    raw_plain_fence = (
        "```\n"
        '{"action": "silent_log", "urgency": 1, "title": "Chatter", '
        '"summary": "Lunch poll", "reasoning": "Low value"}\n'
        "```"
    )
    dec2, fb2 = parse_decision_json(raw_plain_fence, episode=ep)
    assert fb2 is False
    assert dec2.action == ReminderAction.SILENT_LOG
    assert dec2.urgency == 1


def test_parse_decision_json_extra_prose_and_stray_braces() -> None:
    ep = _make_episode(episode_id="ep-prose")
    raw = (
        "Sure! Here is my triage output (context {ignored}):\n"
        '{"action": "INTERRUPT", "urgency": 4, "title": "CI Red", '
        '"summary": "Main branch failed", "reasoning": "Blocks release"}\n'
        "Hope that helps!"
    )
    decision, used_fallback = parse_decision_json(raw, episode=ep)
    assert used_fallback is False
    assert decision.action == ReminderAction.INTERRUPT
    assert decision.urgency == 4
    assert decision.title == "CI Red"


def test_parse_decision_json_missing_fields_and_clamping() -> None:
    ep = _make_episode(
        episode_id="ep-missing",
        merged_text="Staging database disk usage reached 95%",
    )
    # Out-of-range urgency + missing action/title/summary/reasoning
    dec_high, fb_high = parse_decision_json('{"urgency": 99}', episode=ep)
    assert fb_high is False
    assert dec_high.urgency == 5
    assert dec_high.action == ReminderAction.INTERRUPT
    assert dec_high.title != ""
    assert "Staging database" in dec_high.summary
    assert dec_high.reasoning != ""

    dec_low, fb_low = parse_decision_json('{"urgency": -2, "action": "nonsense"}', episode=ep)
    assert fb_low is False
    assert dec_low.urgency == 1
    assert dec_low.action == ReminderAction.SILENT_LOG


@pytest.mark.parametrize(
    ("priority", "expected_urgency", "expected_action"),
    [
        (Priority.P1_URGENT, 4, ReminderAction.INTERRUPT),
        (Priority.P2_NORMAL, 3, ReminderAction.DEFER_DIGEST),
        (Priority.P3_DIGEST, 2, ReminderAction.SILENT_LOG),
    ],
)
def test_parse_decision_json_malformed_fallback(
    priority: Priority,
    expected_urgency: int,
    expected_action: ReminderAction,
) -> None:
    ep = _make_episode(episode_id="ep-broken", priority=priority)
    # Truncated small-model output
    raw = '{"action": "interrupt", "urgency": 4, "title": "Truncated...'
    decision, used_fallback = parse_decision_json(raw, episode=ep)
    assert used_fallback is True
    assert decision.episode_id == "ep-broken"
    assert decision.urgency == expected_urgency
    assert decision.action == expected_action
    assert decision.title != ""
    assert decision.summary != ""


# ---------------------------------------------------------------------------
# L2Decider end-to-end tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cross_source_memory_injection_and_urgency_escalation() -> None:
    clock = ManualClock(start_ms=10_000)
    provider = DeterministicLLMProvider(
        lambda req: json.dumps(
            {
                "action": "defer_digest",
                "urgency": 3,
                "title": "Build follow-up",
                "summary": "Teammate asking about payment-service deploy.",
                "reasoning": "Moderate priority question.",
            }
        ),
        clock=clock,
    )
    mem_hit = MemoryHit(
        episode_id="ep-email-ci-001",
        source=EventSource.EMAIL,
        channel_id="ci-alerts",
        timestamp_ms=8_000,
        summary="CI build failed on payment-service release branch",
        entities=["payment-service", "ci"],
        urgency=4,
        relevance_score=0.91,
        is_cross_source=True,
    )
    wm = StubWorkingMemory(preset_hits=[mem_hit])
    pref = StubPreferenceEngine()

    async with PreemptivePool(provider=provider, clock=clock) as pool:
        decider = L2Decider(
            pool=pool,
            clock=clock,
            config=L2Config(enable_cross_source_escalation_hint=True),
            working_memory=wm,
            preference_engine=pref,
        )
        ep = _make_episode(
            episode_id="ep-im-002",
            source=EventSource.IM_GROUP,
            channel_id="release-room",
            merged_text="Hey, is payment-service ready for the demo in 10 mins?",
        )
        outcome = await decider.decide(ep, focus_state=FocusState.IDLE)

    # Prompt includes cross-source memory highlight & hit summary
    assert len(provider.requests) == 1
    prompt = provider.requests[0].user_prompt
    assert "[CROSS-SOURCE MEMORY]" in prompt
    assert "Cross-source correlation detected" in prompt
    assert "ep-email-ci-001" in prompt
    assert "focus_state=idle" in prompt

    # Related memory IDs populated + urgency nudged from 3 -> 4
    assert outcome.decision.related_memory_ids == ["ep-email-ci-001"]
    assert outcome.raw_model_action == ReminderAction.DEFER_DIGEST
    assert outcome.decision.urgency == 4
    assert outcome.decision.action == ReminderAction.INTERRUPT
    assert outcome.decision.prompt_tokens == 120
    assert outcome.decision.completion_tokens == 36
    assert outcome.used_fallback is False

    # Working memory recorded both the episode and the delivered alert
    assert len(wm.recorded_episodes) == 1
    assert wm.recorded_episodes[0][0] == "ep-im-002"
    assert outcome.topic_fingerprint in wm.alerts_sent


@pytest.mark.asyncio
async def test_cooldown_suppression_and_escalation_breakthrough() -> None:
    clock = ManualClock(start_ms=50_000)
    urgencies = iter([3, 3, 5])

    def _responder(_req: LLMRequest) -> str:
        urg = next(urgencies)
        return json.dumps(
            {
                "action": "interrupt",
                "urgency": urg,
                "title": f"Alert u={urg}",
                "summary": f"Service issue urgency {urg}",
                "reasoning": "Test sequence",
            }
        )

    provider = DeterministicLLMProvider(_responder, clock=clock)
    wm = StubWorkingMemory(cooldown_ms=300_000, escalation_delta=2)
    pref = StubPreferenceEngine()

    async with PreemptivePool(provider=provider, clock=clock) as pool:
        decider = L2Decider(
            pool=pool,
            clock=clock,
            working_memory=wm,
            preference_engine=pref,
        )

        # 1st alert: urgency 3 in IDLE -> INTERRUPT
        out1 = await decider.decide(
            _make_episode(episode_id="ep-cd-1", channel_id="api-alerts"),
            focus_state=FocusState.IDLE,
        )
        assert out1.decision.action == ReminderAction.INTERRUPT
        assert out1.cooldown is not None and out1.cooldown.suppressed is False

        # 2nd alert 10s later on same topic at same urgency 3 -> suppressed to SILENT_LOG
        await clock.advance_by(10_000)
        out2 = await decider.decide(
            _make_episode(episode_id="ep-cd-2", channel_id="api-alerts"),
            focus_state=FocusState.IDLE,
        )
        assert out2.cooldown is not None
        assert out2.cooldown.suppressed is True
        assert out2.decision.action == ReminderAction.SILENT_LOG

        # 3rd alert 10s later escalated to urgency 5 -> breaks through cooldown as INTERRUPT
        await clock.advance_by(10_000)
        out3 = await decider.decide(
            _make_episode(episode_id="ep-cd-3", channel_id="api-alerts"),
            focus_state=FocusState.IDLE,
        )
        assert out3.cooldown is not None
        assert out3.cooldown.suppressed is False
        assert out3.cooldown.escalated is True
        assert out3.decision.action == ReminderAction.INTERRUPT

    stats = decider.stats
    assert stats.total_evaluated == 3
    assert stats.interrupt_count == 2
    assert stats.silent_log_count == 1
    assert stats.cooldown_suppressed_count == 1
    assert stats.cooldown_escalated_count == 1


@pytest.mark.asyncio
async def test_focus_etiquette_defer_flush_and_urgency5_breakthrough() -> None:
    clock = ManualClock(start_ms=100_000)
    responses = iter(
        [
            json.dumps(
                {
                    "action": "interrupt",
                    "urgency": 3,
                    "title": "Meeting Prep",
                    "summary": "Slides need review before 4pm",
                    "reasoning": "Actionable but not critical",
                }
            ),
            json.dumps(
                {
                    "action": "interrupt",
                    "urgency": 5,
                    "title": "P0 Prod Down",
                    "summary": "Checkout service returning 503",
                    "reasoning": "Immediate outage",
                }
            ),
            json.dumps(
                {
                    "action": "defer_digest",
                    "urgency": 3,
                    "title": "Aged Follow-up",
                    "summary": "Review doc before EOD",
                    "reasoning": "Needs follow-up",
                }
            ),
        ]
    )
    provider = DeterministicLLMProvider(lambda _req: next(responses), clock=clock)
    wm = StubWorkingMemory()
    pref = StubPreferenceEngine(default_max_age_ms=60_000)

    async with PreemptivePool(provider=provider, clock=clock) as pool:
        decider = L2Decider(
            pool=pool,
            clock=clock,
            working_memory=wm,
            preference_engine=pref,
        )

        # Urgency 3 during DEEP_WORK -> DEFER_DIGEST + enqueued
        out_defer = await decider.decide(
            _make_episode(episode_id="ep-focus-1", channel_id="slides"),
            focus_state=FocusState.DEEP_WORK,
        )
        assert out_defer.raw_model_action == ReminderAction.INTERRUPT
        assert out_defer.decision.action == ReminderAction.DEFER_DIGEST
        assert out_defer.deferred is not None
        assert out_defer.deferred.episode_id == "ep-focus-1"
        assert len(pref.deferred_queue) == 1

        # Urgency 5 during DEEP_WORK -> breaks through as INTERRUPT!
        out_p0 = await decider.decide(
            _make_episode(episode_id="ep-focus-2", channel_id="prod-outage"),
            focus_state=FocusState.DEEP_WORK,
        )
        assert out_p0.decision.action == ReminderAction.INTERRUPT
        assert out_p0.deferred is None

        # Non-IDLE focus transition does not flush
        assert decider.flush_deferred_on_focus_change(FocusState.IN_MEETING) == []
        assert len(pref.deferred_queue) == 1

        # Transitioning to IDLE flushes the deferred alert
        flushed = decider.flush_deferred_on_focus_change(FocusState.IDLE)
        assert len(flushed) == 1
        assert flushed[0].episode_id == "ep-focus-1"
        assert len(pref.deferred_queue) == 0
        assert decider.stats.deferred_flushed_count == 1

        # Test flush_aged_deferred during non-IDLE state
        await decider.decide(
            _make_episode(episode_id="ep-focus-3", channel_id="docs"),
            focus_state=FocusState.IN_MEETING,
        )
        assert decider.flush_aged_deferred() == []
        await clock.advance_by(65_000)
        aged = decider.flush_aged_deferred()
        assert len(aged) == 1
        assert aged[0].episode_id == "ep-focus-3"
        assert decider.stats.deferred_flushed_count == 2


@pytest.mark.asyncio
async def test_degraded_llm_result_tracked_cleanly() -> None:
    clock = ManualClock(start_ms=1_000)
    provider = DeterministicLLMProvider(
        lambda _req: json.dumps(
            {
                "action": "silent_log",
                "urgency": 1,
                "title": "Ignored",
                "summary": "Should be shed before hitting provider",
                "reasoning": "N/A",
            }
        ),
        clock=clock,
    )
    # Tiny token budget so exhausting it triggers PreemptivePool fast-path degraded shed for P3_DIGEST
    cfg = SchedulerConfig(
        max_concurrency=1,
        token_budget_per_minute=100,
        enable_backpressure=True,
    )
    async with PreemptivePool(provider=provider, clock=clock, config=cfg) as pool:
        pool.token_budget.record(100, clock.now_ms())
        decider = L2Decider(pool=pool, clock=clock)

        ep = _make_episode(
            episode_id="ep-shed-1",
            priority=Priority.P3_DIGEST,
            merged_text="Routine newsletter digest",
        )
        outcome = await decider.decide(ep, focus_state=FocusState.DEEP_WORK)

    assert outcome.llm_result.degraded is True
    assert outcome.used_fallback is False
    assert outcome.raw_model_action == ReminderAction.DEFER_DIGEST
    # Built-in fallback state machine routes urgency=2 to SILENT_LOG
    assert outcome.decision.urgency == 2
    assert outcome.decision.action == ReminderAction.SILENT_LOG
    assert decider.stats.degraded_count == 1
    assert decider.stats.total_evaluated == 1
    assert len(provider.requests) == 0


@pytest.mark.asyncio
async def test_context_prompt_is_strictly_bounded_and_unparseable_stats_tracked() -> None:
    clock = ManualClock(start_ms=5_000)
    provider = DeterministicLLMProvider(
        lambda _req: "NOT VALID JSON AT ALL {{{",
        clock=clock,
    )
    async with PreemptivePool(provider=provider, clock=clock) as pool:
        decider = L2Decider(
            pool=pool,
            clock=clock,
            config=L2Config(max_context_chars=260),
        )
        huge_ep = _make_episode(
            episode_id="ep-huge",
            priority=Priority.P1_URGENT,
            merged_text="A" * 2000,
        )
        outcome = await decider.decide(huge_ep, focus_state=FocusState.IDLE)

    assert len(provider.requests[0].user_prompt) <= 260
    assert outcome.used_fallback is True
    assert outcome.decision.urgency == 4
    assert outcome.decision.action == ReminderAction.INTERRUPT
    assert decider.stats.json_parse_fallbacks == 1
    assert decider.stats.interrupt_count == 1


@pytest.mark.asyncio
async def test_auto_suppressed_signal_and_same_source_no_escalation() -> None:
    clock = ManualClock(start_ms=20_000)
    provider = DeterministicLLMProvider(
        lambda _req: json.dumps(
            {
                "action": "interrupt",
                "urgency": 3,
                "title": "Routine status",
                "summary": "Weekly bot digest",
                "reasoning": "Same-source update",
            }
        ),
        clock=clock,
    )
    same_source_hit = MemoryHit(
        episode_id="ep-same-1",
        source=EventSource.IM_GROUP,
        channel_id="bot-updates",
        timestamp_ms=19_000,
        summary="Previous bot digest",
        urgency=4,
        is_cross_source=False,
    )
    wm = StubWorkingMemory(preset_hits=[same_source_hit])
    pref = StubPreferenceEngine()
    pref.auto_suppressed_keys.add((EventSource.IM_GROUP, "bot-updates", "fp:bot-updates"))

    async with PreemptivePool(provider=provider, clock=clock) as pool:
        decider = L2Decider(
            pool=pool,
            clock=clock,
            working_memory=wm,
            preference_engine=pref,
        )
        ep = _make_episode(
            episode_id="ep-bot-2",
            source=EventSource.IM_GROUP,
            channel_id="bot-updates",
            merged_text="Weekly status bot report",
        )
        outcome = await decider.decide(ep, focus_state=FocusState.IDLE)

    # Same-source hit does not trigger cross-source escalation or cross-source banner
    assert "Cross-source correlation detected" not in provider.requests[0].user_prompt
    assert outcome.decision.urgency == 3
    # Auto-suppressed preference signal routes urgency=3 to SILENT_LOG
    assert outcome.decision.action == ReminderAction.SILENT_LOG
    assert decider.stats.silent_log_count == 1


# ---------------------------------------------------------------------------
# Codex Plus P1 regression tests (P1-5, P1-6, P1-9, P1-11)
# ---------------------------------------------------------------------------


def test_p1_5_prompt_truncation_preserves_urgent_tail_trigger() -> None:
    clock = ManualClock(start_ms=1_000)
    provider = DeterministicLLMProvider(lambda _req: "{}", clock=clock)
    pool = PreemptivePool(provider=provider, clock=clock)

    decider = L2Decider(
        pool=pool,
        clock=clock,
        config=L2Config(max_context_chars=400),
    )
    buffered_report = "Buffered status report: " + ("x" * 2500)
    trigger_line = "[12:00:05 | ops] PRODUCTION outage on payment-api"
    ep = _make_episode(
        episode_id="ep-tail-1",
        priority=Priority.P1_URGENT,
        merged_text=f"{buffered_report}\n{trigger_line}",
    )

    heavy_hits = [
        MemoryHit(
            episode_id=f"ep-mem-{idx}",
            source=EventSource.EMAIL,
            channel_id="ci-alerts",
            timestamp_ms=900,
            summary="Very long memory context entry " + ("m" * 120),
            entities=["payment-api", "gateway", "prod"],
            urgency=4,
            is_cross_source=True,
        )
        for idx in range(3)
    ]

    req = decider.build_request(ep, focus_state=FocusState.DEEP_WORK, related_hits=heavy_hits)
    assert len(req.user_prompt) <= 400
    assert "PRODUCTION outage on payment-api" in req.user_prompt
    assert req.user_prompt.endswith(trigger_line)

    # Also verify explicit trigger_text metadata wins even when single-line + tight budget
    tight_decider = L2Decider(
        pool=pool,
        clock=clock,
        config=L2Config(max_context_chars=240),
    )
    ep_meta = _make_episode(
        episode_id="ep-tail-meta",
        priority=Priority.P1_URGENT,
        merged_text=("y" * 2500) + " PRODUCTION outage on payment-api",
        metadata={"trigger_text": "PRODUCTION outage on payment-api"},
    )
    req_meta = tight_decider.build_request(
        ep_meta,
        focus_state=FocusState.DEEP_WORK,
        related_hits=heavy_hits,
    )
    assert len(req_meta.user_prompt) <= 240
    assert "PRODUCTION outage on payment-api" in req_meta.user_prompt


def test_p1_6_build_request_disables_scheduler_coalescing() -> None:
    clock = ManualClock(start_ms=1_000)
    provider = DeterministicLLMProvider(lambda _req: "{}", clock=clock)
    pool = PreemptivePool(provider=provider, clock=clock)
    decider = L2Decider(pool=pool, clock=clock)

    req = decider.build_request(_make_episode(episode_id="ep-no-coalesce"), focus_state=FocusState.IDLE)
    assert req.metadata["allow_coalesce"] is False


@pytest.mark.asyncio
async def test_p1_9_focus_change_during_inference_reroutes_cleanly() -> None:
    clock = ManualClock(start_ms=10_000)
    current_focus = FocusState.DEEP_WORK

    class FocusFlippingProvider(DeterministicLLMProvider):
        def __init__(self, target_focus_after_start: FocusState) -> None:
            super().__init__(
                lambda _req: json.dumps(
                    {
                        "action": "interrupt",
                        "urgency": 3,
                        "title": "Follow-up",
                        "summary": "Review deployment checklist",
                        "reasoning": "Urgency 3 depends on focus state",
                    }
                ),
                clock=clock,
            )
            self._target_focus = target_focus_after_start

        async def stream_generate(self, request: LLMRequest) -> AsyncIterator[LLMChunk]:
            nonlocal current_focus
            # Simulate focus changing while waiting on LLM stream
            current_focus = self._target_focus
            async for chunk in super().stream_generate(request):
                yield chunk

    # Case 1: DEEP_WORK -> IDLE mid-inference: interrupts immediately instead of deferring
    pref1 = StubPreferenceEngine()
    prov1 = FocusFlippingProvider(FocusState.IDLE)
    async with PreemptivePool(provider=prov1, clock=clock) as pool1:
        decider1 = L2Decider(pool=pool1, clock=clock, preference_engine=pref1)
        out1 = await decider1.decide(
            _make_episode(episode_id="ep-flip-idle"),
            focus_state=FocusState.DEEP_WORK,
            focus_state_getter=lambda: current_focus,
        )

    assert "focus_state=deep_work" in prov1.requests[0].user_prompt
    assert out1.decision.action == ReminderAction.INTERRUPT
    assert out1.deferred is None
    assert len(pref1.deferred_queue) == 0

    # Case 2: IDLE -> IN_MEETING mid-inference: defers instead of interrupting meeting
    current_focus = FocusState.IDLE
    pref2 = StubPreferenceEngine()
    prov2 = FocusFlippingProvider(FocusState.IN_MEETING)
    async with PreemptivePool(provider=prov2, clock=clock) as pool2:
        decider2 = L2Decider(
            pool=pool2,
            clock=clock,
            preference_engine=pref2,
            focus_state_getter=lambda: current_focus,
        )
        out2 = await decider2.decide(
            _make_episode(episode_id="ep-flip-meeting"),
            focus_state=FocusState.IDLE,
        )

    assert "focus_state=idle" in prov2.requests[0].user_prompt
    assert out2.decision.action == ReminderAction.DEFER_DIGEST
    assert out2.deferred is not None
    assert len(pref2.deferred_queue) == 1


def test_p1_11_parse_decision_json_ignores_unrelated_metadata_objects() -> None:
    ep = _make_episode(episode_id="ep-multi-json", priority=Priority.P2_NORMAL)

    # Exact Codex reproduction: metadata JSON object before actual decision JSON
    raw_two_objects = (
        'Input metadata: {"service":"payment-api"}\n'
        'Decision: {"action":"interrupt","urgency":5}'
    )
    decision, used_fallback = parse_decision_json(raw_two_objects, episode=ep)
    assert used_fallback is False
    assert decision.action == ReminderAction.INTERRUPT
    assert decision.urgency == 5

    # Unrelated JSON object only -> must fall back (used_fallback=True), not accept metadata
    raw_unrelated_only = '{"service":"payment-api"}'
    fb_decision, fb_flag = parse_decision_json(raw_unrelated_only, episode=ep)
    assert fb_flag is True
    assert fb_decision.urgency == 3
    assert fb_decision.action == ReminderAction.DEFER_DIGEST

    # Self-correction with two decision dicts -> prefers last/best decision
    raw_revised = (
        'Initial: {"action":"defer_digest","urgency":3}\n'
        'Revised: {"action":"interrupt","urgency":5,"title":"Escalated"}'
    )
    rev_decision, rev_fb = parse_decision_json(raw_revised, episode=ep)
    assert rev_fb is False
    assert rev_decision.action == ReminderAction.INTERRUPT
    assert rev_decision.urgency == 5
    assert rev_decision.title == "Escalated"


def test_codex_l2_tight_budget_fallback_trigger_nested_json_and_oversized_int() -> None:
    """Regression tests for Codex P2-1, P2-2, P2-10, and P3-1 in L2Decider."""
    clock = ManualClock(start_ms=1_000)
    provider = DeterministicLLMProvider(lambda _req: "{}", clock=clock)
    pool = PreemptivePool(provider=provider, clock=clock)

    # P2-1: minimum supported max_context_chars=64 and huge channel_id still preserve `[EVENT]`
    tiny_decider = L2Decider(pool=pool, clock=clock, config=L2Config(max_context_chars=64))
    outage_ep = _make_episode(
        episode_id="ep-tiny",
        channel_id="ch-" + ("x" * 200),
        priority=Priority.P1_URGENT,
        merged_text="P0 payment outage 503",
    )
    req = tiny_decider.build_request(outage_ep, focus_state=FocusState.DEEP_WORK)
    assert len(req.user_prompt) <= 64
    assert "[EVENT]\n" in req.user_prompt
    assert "P0 payment outage 503" in req.user_prompt

    # P2-2: fallback title & summary prefer urgent trigger_text over unrelated buffered line
    buffered_ep = _make_episode(
        episode_id="ep-fb-trig",
        priority=Priority.P1_URGENT,
        merged_text=("unrelated casual chatter " * 20) + "\nP0 Redis connection pool exhausted",
        metadata={"trigger_text": "P0 Redis connection pool exhausted"},
    )
    fb_dec, used_fb = parse_decision_json("UNPARSEABLE_OUTPUT", episode=buffered_ep)
    assert used_fb is True
    assert "Redis connection pool exhausted" in fb_dec.title
    assert "Redis connection pool exhausted" in fb_dec.summary

    # P2-10: nested dict inside valid decision must not override the outer decision
    nested_raw = (
        '{"action":"interrupt","urgency":5,"title":"Prod Down",'
        '"previous":{"action":"ignore","urgency":1}}'
    )
    nested_dec, nested_fb = parse_decision_json(nested_raw, episode=outage_ep)
    assert nested_fb is False
    assert nested_dec.action == ReminderAction.INTERRUPT
    assert nested_dec.urgency == 5

    # P3-1: oversized JSON integer (10**309) clamps safely without OverflowError
    huge_int_raw = '{"action":"interrupt","urgency":' + ("1" + "0" * 309) + "}"
    huge_dec, huge_fb = parse_decision_json(huge_int_raw, episode=outage_ep)
    assert huge_fb is False
    assert huge_dec.urgency == 5
    assert huge_dec.action == ReminderAction.INTERRUPT


@pytest.mark.asyncio
async def test_multi_source_causal_escalation_plus_two_and_entity_isolation() -> None:
    """Verify >=2 distinct entity-linked external sources escalate +2, while unrelated hits do not."""
    clock = ManualClock(start_ms=10_000)
    provider = DeterministicLLMProvider(
        lambda _req: json.dumps(
            {
                "action": "defer_digest",
                "urgency": 3,
                "title": "Follow-up",
                "summary": "Review confirmation requested",
                "reasoning": "Routine follow-up",
            }
        ),
        clock=clock,
    )

    # 1. Two distinct external sources sharing `hk-node-02` with max urgency >= 4 -> +2 -> u=5 INTERRUPT!
    linked_hits = [
        MemoryHit(
            episode_id="ep-ws-1",
            source=EventSource.WORKSPACE,
            channel_id="ci-runner",
            timestamp_ms=8_000,
            summary="hk-node-02 regression check",
            entities=["hk-node-02"],
            urgency=3,
            relevance_score=1.4,
            is_cross_source=True,
        ),
        MemoryHit(
            episode_id="ep-em-2",
            source=EventSource.EMAIL,
            channel_id="ops-inbox",
            timestamp_ms=9_000,
            summary="hk-node-02 latency warning",
            entities=["hk-node-02"],
            urgency=4,
            relevance_score=1.8,
            is_cross_source=True,
        ),
    ]
    wm_linked = StubWorkingMemory(preset_hits=linked_hits)
    async with PreemptivePool(provider=provider, clock=clock) as pool:
        decider = L2Decider(pool=pool, clock=clock, working_memory=wm_linked)
        ep_linked = _make_episode(
            episode_id="ep-im-3",
            source=EventSource.IM_GROUP,
            channel_id="#release-room",
            merged_text="确认一下 hk-node-02 的发布审批",
        )
        out_linked = await decider.decide(ep_linked, focus_state=FocusState.DEEP_WORK)

    assert out_linked.decision.urgency == 5
    assert out_linked.decision.action == ReminderAction.INTERRUPT
    assert "multi-source causal escalation +2" in out_linked.decision.reasoning

    # 2. Unrelated UI design email sharing zero entities with `hk-node-02` hits -> NO escalation!
    wm_unrelated = StubWorkingMemory(preset_hits=linked_hits)
    async with PreemptivePool(provider=provider, clock=clock) as pool2:
        decider2 = L2Decider(pool=pool2, clock=clock, working_memory=wm_unrelated)
        ep_ui = _make_episode(
            episode_id="ep-ui-1",
            source=EventSource.EMAIL,
            channel_id="design-inbox",
            merged_text="下季度 UI 配色方案评审会议资料已发，请有空审阅回复。",
        )
        out_ui = await decider2.decide(ep_ui, focus_state=FocusState.DEEP_WORK)

    assert out_ui.decision.urgency == 3
    assert out_ui.decision.action == ReminderAction.DEFER_DIGEST
    assert "escalation" not in out_ui.decision.reasoning


@pytest.mark.asyncio
async def test_codex_sprint2_p1_1_and_p1_2_private_memory_pinning_and_entityless_guard() -> None:
    """Codex Sprint 2 P1-1 & P1-2: pin sensitive memory hits locally and block entity-less +2 escalation."""
    from cool_breeze.memory import MemoryStore, WorkingMemory

    clock = ManualClock(start_ms=10_000)
    provider = DeterministicLLMProvider(
        lambda _req: json.dumps(
            {
                "action": "defer_digest",
                "urgency": 3,
                "title": "Follow-up",
                "summary": "Review requested",
                "reasoning": "Routine",
            }
        ),
        clock=clock,
    )
    store = MemoryStore(":memory:")
    wm = WorkingMemory(store, clock=clock)
    try:
        # P1-1: Record a privacy-sensitive episode in SQLite WorkingMemory
        priv_ep = _make_episode(
            episode_id="ep-priv-hr",
            source=EventSource.EMAIL,
            channel_id="hr-private",
            merged_text="Confidential executive compensation review for alpha-ledger",
            metadata={"privacy_sensitive": True},
        )
        wm.record_episode(
            priv_ep,
            summary="Confidential compensation memo for alpha-ledger",
            urgency=3,
            now_ms=10_000,
        )
        await clock.advance_by(5_000)

        # Follow-up non-sensitive episode retrieves the private memory hit -> request MUST be pinned!
        pub_ep = _make_episode(
            episode_id="ep-pub-followup",
            source=EventSource.IM_GROUP,
            channel_id="#general",
            merged_text="Any status update on alpha-ledger timeline?",
            metadata={"privacy_sensitive": False},
        )
        hits = wm.retrieve_related(pub_ep, now_ms=clock.now_ms())
        assert any(h.episode_id == "ep-priv-hr" and h.privacy_sensitive for h in hits)

        async with PreemptivePool(provider=provider, clock=clock) as pool:
            decider = L2Decider(pool=pool, clock=clock, working_memory=wm)
            req = decider.build_request(pub_ep, focus_state=FocusState.IDLE, related_hits=hits)
            assert "Confidential compensation memo" in req.user_prompt
            assert req.metadata["privacy_sensitive"] is True

            # P1-2: Three unrelated entity-less "Review the ..." messages across 3 sources must NOT
            # escalate +2 to urgency 5 or interrupt DEEP_WORK.
            unrelated = [
                (EventSource.EMAIL, "inbox", "Review the lunch catering options before noon"),
                (EventSource.WORKSPACE, "notes", "Review the office seating arrangement draft"),
                (EventSource.IM_GROUP, "#team", "Review the holiday poster color palette"),
            ]
            urgencies: list[int] = []
            for idx, (src, ch, text) in enumerate(unrelated):
                await clock.advance_by(5_000)
                ep = _make_episode(
                    episode_id=f"ep-entless-{idx}",
                    source=src,
                    channel_id=ch,
                    merged_text=text,
                )
                out = await decider.decide(ep, focus_state=FocusState.DEEP_WORK)
                urgencies.append(out.decision.urgency)
                assert out.decision.action != ReminderAction.INTERRUPT

            assert max(urgencies) <= 3
    finally:
        store.close()


@pytest.mark.asyncio
async def test_codex_sprint2_r2_transitive_privacy_legacy_migration_and_entity_boundaries(
    tmp_path,
) -> None:
    """Codex Sprint 2 R2 P1-B, P2-1, P2-2: transitive privacy, legacy DB migration, entity boundaries."""
    import sqlite3

    from cool_breeze.memory import MemoryStore, WorkingMemory

    clock = ManualClock(start_ms=10_000)

    # R2 P2-1: Legacy DB without privacy_sensitive column migrates existing rows conservatively as private
    legacy_db = tmp_path / "legacy_memory.db"
    raw_conn = sqlite3.connect(legacy_db)
    raw_conn.execute(
        """CREATE TABLE working_episodes (
            episode_id TEXT PRIMARY KEY,
            source TEXT NOT NULL,
            channel_id TEXT NOT NULL,
            timestamp_ms INTEGER NOT NULL,
            summary TEXT NOT NULL,
            entities_json TEXT NOT NULL,
            search_tokens TEXT NOT NULL DEFAULT '',
            topic_fingerprint TEXT NOT NULL,
            urgency INTEGER NOT NULL
        )"""
    )
    raw_conn.execute(
        """INSERT INTO working_episodes
           (episode_id, source, channel_id, timestamp_ms, summary, entities_json, search_tokens, topic_fingerprint, urgency)
           VALUES ('ep-legacy-1', 'email', 'hr-old', 9000, 'Legacy alpha-vault salary summary', '["alpha-vault"]', 'alpha-vault', 'fp-legacy', 3)"""
    )
    raw_conn.commit()
    raw_conn.close()

    migrated_store = MemoryStore(legacy_db)
    try:
        migrated_wm = WorkingMemory(migrated_store, clock=clock)
        probe_ep = _make_episode(
            episode_id="ep-probe",
            source=EventSource.IM_GROUP,
            channel_id="#general",
            merged_text="Checking alpha-vault schedule",
        )
        migrated_hits = migrated_wm.retrieve_related(probe_ep, now_ms=10_000)
        assert any(h.episode_id == "ep-legacy-1" and h.privacy_sensitive is True for h in migrated_hits)
    finally:
        migrated_store.close()

    # R2 P1-B: 3-episode transitive privacy chain (A private -> B public retrieves A -> C retrieves ONLY B)
    store = MemoryStore(":memory:")
    wm = WorkingMemory(store, clock=clock)
    provider = DeterministicLLMProvider(
        lambda req: json.dumps(
            {
                "action": "defer_digest",
                "urgency": 3,
                "title": "Status",
                "summary": (
                    "Paraphrased beta-relay secret note from prior HR review"
                    if "ep-chain-b" in req.request_id
                    else "Routine update"
                ),
                "reasoning": "Routine",
            }
        ),
        clock=clock,
    )
    try:
        ep_a = _make_episode(
            episode_id="ep-chain-a",
            source=EventSource.EMAIL,
            channel_id="hr-private",
            merged_text="Confidential vault-x99 compensation clause",
            metadata={"privacy_sensitive": True},
        )
        wm.record_episode(
            ep_a,
            summary="Confidential vault-x99 compensation clause",
            urgency=3,
            now_ms=10_000,
        )
        await clock.advance_by(5_000)

        async with PreemptivePool(provider=provider, clock=clock) as pool:
            decider = L2Decider(pool=pool, clock=clock, working_memory=wm)
            ep_b = _make_episode(
                episode_id="ep-chain-b",
                source=EventSource.IM_GROUP,
                channel_id="#ops",
                merged_text="Summarize vault-x99 handoff for beta-relay team",
                metadata={"privacy_sensitive": False},
            )
            await decider.decide(ep_b, focus_state=FocusState.IDLE)
            assert provider.requests[-1].metadata["privacy_sensitive"] is True

            await clock.advance_by(5_000)
            ep_c = _make_episode(
                episode_id="ep-chain-c",
                source=EventSource.WORKSPACE,
                channel_id="notes",
                merged_text="Follow up on beta-relay status",
                metadata={"privacy_sensitive": False},
            )
            c_hits = wm.retrieve_related(ep_c, now_ms=clock.now_ms())
            assert any(h.episode_id == "ep-chain-b" and h.privacy_sensitive is True for h in c_hits)
            c_req = decider.build_request(ep_c, focus_state=FocusState.IDLE, related_hits=c_hits)
            assert c_req.metadata["privacy_sensitive"] is True

            # R2 P2-2: Substring "ci" inside "special" must NOT trigger causal escalation
            ci_hits = [
                MemoryHit(
                    episode_id="ep-ci-1",
                    source=EventSource.WORKSPACE,
                    channel_id="ci",
                    timestamp_ms=12_000,
                    summary="ci review failed",
                    entities=["ci"],
                    urgency=3,
                    relevance_score=1.5,
                    is_cross_source=True,
                ),
                MemoryHit(
                    episode_id="ep-ci-2",
                    source=EventSource.EMAIL,
                    channel_id="inbox",
                    timestamp_ms=14_000,
                    summary="ci review escalation",
                    entities=["ci"],
                    urgency=4,
                    relevance_score=1.8,
                    is_cross_source=True,
                ),
            ]
            wm_ci = StubWorkingMemory(preset_hits=ci_hits)
            decider_ci = L2Decider(pool=pool, clock=clock, working_memory=wm_ci)
            ep_special = _make_episode(
                episode_id="ep-special-catering",
                source=EventSource.IM_GROUP,
                channel_id="#team",
                merged_text="special review for catering menu",
            )
            out_special = await decider_ci.decide(ep_special, focus_state=FocusState.DEEP_WORK)
            assert out_special.decision.urgency == 3
            assert out_special.decision.action != ReminderAction.INTERRUPT
    finally:
        store.close()


