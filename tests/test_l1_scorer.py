"""Unit tests for the L1 zero-contention lightweight semantic scorer."""

from __future__ import annotations

import pytest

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
    Priority,
    RawEvent,
    ReminderAction,
    UserFeedback,
)
from cool_breeze.funnel.l0_coalescer import L0Coalescer, L0Config
from cool_breeze.funnel.l1_scorer import (
    BilingualLexicalBackend,
    EmbeddingBackend,
    L1Config,
    L1Scorer,
)


def _make_episode(
    text: str,
    *,
    episode_id: str = "ep-0001",
    source: EventSource = EventSource.IM_GROUP,
    channel_id: str = "#eng-general",
    priority: Priority = Priority.P2_NORMAL,
    fast_tracked: bool = False,
    sender: str = "alice",
    timestamp_ms: int = 10_000,
) -> EventEpisode:
    formatted = f"[00:00:10 | {sender}] {text}"
    return EventEpisode(
        episode_id=episode_id,
        source=source,
        channel_id=channel_id,
        window_start_ms=timestamp_ms,
        window_end_ms=timestamp_ms,
        event_ids=[f"evt-{episode_id}"],
        merged_text=formatted,
        raw_count=1,
        priority=priority,
        fast_tracked=fast_tracked,
        metadata={"senders": [sender]},
    )


class StubWorkingMemory:
    """Self-contained stub satisfying `WorkingMemoryProtocol` without `cool_breeze.memory`."""

    def __init__(
        self,
        hits: list[MemoryHit] | None = None,
        topic_prefix: str = "topic",
    ) -> None:
        self._hits = list(hits or [])
        self._topic_prefix = topic_prefix

    def extract_entities(
        self,
        text: str,
        metadata: dict[str, object] | None = None,
    ) -> list[str]:
        return []

    def topic_fingerprint(self, episode: EventEpisode) -> str:
        return f"{self._topic_prefix}:{episode.source.value}:{episode.channel_id}"

    def record_episode(
        self,
        episode: EventEpisode,
        *,
        summary: str,
        urgency: int = 2,
        now_ms: int | None = None,
        entities: list[str] | None = None,
    ) -> None:
        return None

    def retrieve_related(
        self,
        episode: EventEpisode,
        *,
        now_ms: int | None = None,
        limit: int = 5,
    ) -> list[MemoryHit]:
        return self._hits[:limit]

    def check_cooldown(
        self,
        topic_fingerprint: str,
        *,
        urgency: int,
        now_ms: int | None = None,
    ) -> CooldownResult:
        return CooldownResult(topic_fingerprint=topic_fingerprint, suppressed=False)

    def record_alert_sent(
        self,
        topic_fingerprint: str,
        *,
        episode_id: str,
        urgency: int,
        now_ms: int | None = None,
    ) -> None:
        return None


class StubPreferenceEngine:
    """Self-contained stub satisfying `PreferenceEngineProtocol` without `cool_breeze.memory`."""

    def __init__(self) -> None:
        self._signals: dict[tuple[EventSource, str, str], PreferenceSignal] = {}

    def set_signal(self, signal: PreferenceSignal) -> None:
        self._signals[(signal.source, signal.channel_id, signal.topic_key)] = signal

    def get_signal(
        self,
        source: EventSource,
        channel_id: str,
        topic_key: str,
    ) -> PreferenceSignal:
        return self._signals.get(
            (source, channel_id, topic_key),
            PreferenceSignal(source=source, channel_id=channel_id, topic_key=topic_key),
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
        if auto_suppressed:
            return ReminderAction.SILENT_LOG
        return ReminderAction.INTERRUPT if urgency >= 4 else ReminderAction.DEFER_DIGEST

    def enqueue_deferred(
        self,
        decision: DecisionRecord,
        *,
        source: EventSource,
        channel_id: str,
        topic_key: str,
        now_ms: int | None = None,
    ) -> DeferredAlert:
        return DeferredAlert(
            episode_id=decision.episode_id,
            source=source,
            channel_id=channel_id,
            topic_key=topic_key,
            deferred_at_ms=now_ms or 0,
            decision=decision,
        )

    def flush_deferred(
        self,
        *,
        now_ms: int | None = None,
        max_age_ms: int | None = None,
        force: bool = False,
    ) -> list[DeferredAlert]:
        return []


def test_protocol_conformance() -> None:
    assert isinstance(StubWorkingMemory(), WorkingMemoryProtocol)
    assert isinstance(StubPreferenceEngine(), PreferenceEngineProtocol)
    assert isinstance(BilingualLexicalBackend(), EmbeddingBackend)


@pytest.mark.parametrize(
    ("source", "channel_id", "sender", "text"),
    [
        (EventSource.IM_GROUP, "#lunch-chat", "alice", "中午午饭吃啥？我点了个轻食沙拉"),
        (EventSource.IM_GROUP, "#watercooler", "bob", "先这样，我去倒杯咖啡，下午拼单奶茶吗"),
        (EventSource.IM_GROUP, "#lunch-chat", "grace", "外卖到了记得去前台拿，今天外卖差点超时了"),
        (
            EventSource.EMAIL,
            "work-inbox",
            "newsletter@tech-weekly.io",
            "Weekly Cloud Newsletter #214: Top Python tips for this weekend",
        ),
        (
            EventSource.WEBHOOK,
            "infra-webhooks",
            "sentry-bot",
            "sentry: ignored known benign warning in dev-sandbox (non-blocking)",
        ),
    ],
)
def test_casual_chatter_and_benign_noise_dropped_below_threshold(
    source: EventSource,
    channel_id: str,
    sender: str,
    text: str,
) -> None:
    scorer = L1Scorer()
    ep = _make_episode(text, source=source, channel_id=channel_id, sender=sender)

    res = scorer.score(ep)

    assert res.score < scorer.config.drop_threshold
    assert res.should_escalate is False
    assert res.dropped_reason == "below_drop_threshold"
    assert res.promoted is False
    assert res.episode.priority == Priority.P3_DIGEST
    assert res.scoring_ms < 25.0
    assert scorer.stats.dropped_low_score == 1
    assert scorer.stats.passed_to_l2 == 0
    assert scorer.stats.drop_rate == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("source", "text"),
    [
        (
            EventSource.IM_GROUP,
            "对了刚发现订单回调成功率掉到 61% 了，看提交记录像是昨晚合入的那个",
        ),
        (
            EventSource.WEBHOOK,
            "Notice: staging-to-prod OAuth signing key rotation failed",
        ),
        (
            EventSource.IM_GROUP,
            "下午客户演示环境登录鉴权报错，阻塞发布演示，麻烦尽快看一下",
        ),
    ],
)
def test_subtle_operational_urgents_promoted_to_p1(
    source: EventSource,
    text: str,
) -> None:
    scorer = L1Scorer()
    ep = _make_episode(text, source=source, priority=Priority.P2_NORMAL)

    res = scorer.score(ep)

    assert res.score >= scorer.config.promote_threshold
    assert res.should_escalate is True
    assert res.promoted is True
    assert res.dropped_reason is None
    assert res.episode.priority == Priority.P1_URGENT
    assert res.episode.l1_score == pytest.approx(res.score)
    assert scorer.stats.promoted_urgent == 1
    assert scorer.stats.passed_to_l2 == 1


@pytest.mark.parametrize(
    "text",
    [
        "这条告警是演练压测脚本触发的，不用管",
        "CPU 使用率回落到 22%，一切正常",
        "线上网关压测演练已恢复，non-blocking false alarm，不用管",
    ],
)
def test_negation_guard_prevents_false_promotion(text: str) -> None:
    scorer = L1Scorer()
    ep = _make_episode(text, source=EventSource.IM_GROUP, channel_id="#ops-alerts")

    res = scorer.score(ep)

    assert res.promoted is False
    assert res.score < scorer.config.normal_threshold
    assert res.score < scorer.config.drop_threshold
    assert res.should_escalate is False
    assert res.episode.priority != Priority.P1_URGENT


def test_cross_source_memory_overlap_elevates_medium_episode() -> None:
    medium_text = "刚提交了 staging 接口配置变更，准备联调"
    ep_without_mem = _make_episode(
        medium_text,
        episode_id="ep-no-mem",
        source=EventSource.WORKSPACE,
        channel_id="repo-watcher",
    )

    baseline_scorer = L1Scorer(working_memory=StubWorkingMemory(hits=[]))
    base_res = baseline_scorer.score(ep_without_mem)

    assert base_res.should_escalate is True
    assert base_res.promoted is False
    assert base_res.score < baseline_scorer.config.promote_threshold
    assert base_res.components["memory_overlap"] == pytest.approx(0.0)

    cross_hits = [
        MemoryHit(
            episode_id="ep-prior-alert",
            source=EventSource.WEBHOOK,
            channel_id="prod-alerts",
            timestamp_ms=9_500,
            summary="staging API gateway 502 error spike on config reload",
            entities=["staging", "api"],
            urgency=4,
            relevance_score=0.88,
            is_cross_source=True,
        )
    ]
    boosted_scorer = L1Scorer(working_memory=StubWorkingMemory(hits=cross_hits))
    ep_with_mem = _make_episode(
        medium_text,
        episode_id="ep-with-mem",
        source=EventSource.WORKSPACE,
        channel_id="repo-watcher",
    )
    boosted_res = boosted_scorer.score(ep_with_mem)

    assert boosted_res.components["memory_overlap"] >= 0.85
    assert boosted_res.score > base_res.score + 0.20
    assert boosted_res.score >= boosted_scorer.config.promote_threshold
    assert boosted_res.promoted is True
    assert boosted_res.episode.priority == Priority.P1_URGENT
    assert len(boosted_res.related_hits) == 1
    assert boosted_res.related_hits[0].episode_id == "ep-prior-alert"


def test_repetitive_chatter_drops_novelty_across_repeats() -> None:
    scorer = L1Scorer(config=L1Config(novelty_window_size=8))

    ep1 = _make_episode(
        "staging-api pod-3 auto-scaled to 2 replicas",
        episode_id="ep-1",
        sender="bot-a",
        timestamp_ms=10_000,
    )
    ep2 = _make_episode(
        "staging-api pod-3 auto-scaled to 2 replicas (status update)",
        episode_id="ep-2",
        sender="bot-b",
        timestamp_ms=25_000,
    )
    ep3 = _make_episode(
        "staging-api pod-3 auto-scaled to 2 replicas (status update)",
        episode_id="ep-3",
        sender="bot-c",
        timestamp_ms=40_000,
    )

    res1 = scorer.score(ep1)
    res2 = scorer.score(ep2)
    res3 = scorer.score(ep3)

    assert res1.components["novelty"] == pytest.approx(1.0)
    assert res2.components["novelty"] < res1.components["novelty"]
    assert res3.components["novelty"] < res2.components["novelty"]
    assert res3.components["novelty"] == pytest.approx(0.0)
    assert res3.score < res1.score


def test_auto_suppressed_preference_immediately_drops_non_fast_tracked() -> None:
    wm = StubWorkingMemory(topic_prefix="fp")
    pref = StubPreferenceEngine()
    ep = _make_episode(
        "staging deployment pipeline finished step 2",
        source=EventSource.WEBHOOK,
        channel_id="ci-feed",
    )
    topic_key = wm.topic_fingerprint(ep)
    pref.set_signal(
        PreferenceSignal(
            source=EventSource.WEBHOOK,
            channel_id="ci-feed",
            topic_key=topic_key,
            weight_bias=-0.4,
            suppress_count=3,
            consecutive_suppress=3,
            auto_suppressed=True,
        )
    )

    scorer = L1Scorer(working_memory=wm, preference_engine=pref)
    res = scorer.score(ep)

    assert res.should_escalate is False
    assert res.dropped_reason == "auto_suppressed"
    assert res.score == pytest.approx(0.0)
    assert scorer.stats.dropped_suppressed == 1
    assert scorer.stats.dropped_low_score == 0
    assert scorer.stats.passed_to_l2 == 0
    assert scorer.stats.drop_rate == pytest.approx(1.0)


def test_p0_foreground_and_fast_tracked_bypass_drop_and_attach_hits() -> None:
    hit = MemoryHit(
        episode_id="ep-ctx-1",
        source=EventSource.EMAIL,
        channel_id="inbox",
        timestamp_ms=5_000,
        summary="Prod release notes v0.2",
        urgency=3,
        relevance_score=0.75,
        is_cross_source=True,
    )
    wm = StubWorkingMemory(hits=[hit], topic_prefix="fp")
    pref = StubPreferenceEngine()

    # Even if auto_suppressed=True is set for both topics, P0 and fast_tracked MUST bypass!
    p0_ep = _make_episode(
        "帮我总结一下刚才的告警",
        episode_id="ep-p0",
        source=EventSource.FOREGROUND_CHAT,
        channel_id="chat-ui",
        priority=Priority.P0_FOREGROUND,
        fast_tracked=True,
    )
    fast_ep = _make_episode(
        "@我 看一下这个通知",
        episode_id="ep-fast",
        source=EventSource.IM_GROUP,
        channel_id="#oncall",
        priority=Priority.P1_URGENT,
        fast_tracked=True,
    )
    for target_ep in (p0_ep, fast_ep):
        pref.set_signal(
            PreferenceSignal(
                source=target_ep.source,
                channel_id=target_ep.channel_id,
                topic_key=wm.topic_fingerprint(target_ep),
                auto_suppressed=True,
            )
        )

    scorer = L1Scorer(working_memory=wm, preference_engine=pref)

    p0_res = scorer.score(p0_ep)
    assert p0_res.should_escalate is True
    assert p0_res.dropped_reason is None
    assert p0_res.score == pytest.approx(1.0)
    assert p0_res.episode.priority == Priority.P0_FOREGROUND
    assert len(p0_res.related_hits) == 1
    assert p0_res.related_hits[0].episode_id == "ep-ctx-1"

    fast_res = scorer.score(fast_ep)
    assert fast_res.should_escalate is True
    assert fast_res.dropped_reason is None
    assert fast_res.score >= 0.85
    assert fast_res.episode.priority == Priority.P1_URGENT
    assert len(fast_res.related_hits) == 1
    assert fast_res.related_hits[0].episode_id == "ep-ctx-1"

    assert scorer.stats.passed_fast_track == 2
    assert scorer.stats.dropped_suppressed == 0
    assert scorer.stats.passed_to_l2 == 2


def test_custom_pluggable_embedding_backend() -> None:
    class MockNpuOnnxBackend:
        @property
        def name(self) -> str:
            return "mock_intel_npu_bge_small_zh"

        def similarity(self, text_a: str, text_b: str) -> float:
            if "secret-codename-nebula" in text_a.lower():
                return 0.96
            return 0.02

    backend = MockNpuOnnxBackend()
    assert isinstance(backend, EmbeddingBackend)

    scorer = L1Scorer(backend=backend)
    assert scorer.backend.name == "mock_intel_npu_bge_small_zh"

    # Text has zero hardcoded operational keywords, yet custom backend drives promotion
    high_ep = _make_episode("Project secret-codename-nebula status shift", episode_id="ep-npu-1")
    high_res = scorer.score(high_ep)
    assert high_res.should_escalate is True
    assert high_res.promoted is True
    assert high_res.episode.priority == Priority.P1_URGENT
    assert high_res.score >= scorer.config.promote_threshold

    # Low similarity from custom backend drops cleanly
    low_ep = _make_episode("Routine unclassified ambient ping", episode_id="ep-npu-2")
    low_res = scorer.score(low_ep)
    assert low_res.should_escalate is False
    assert low_res.dropped_reason == "below_drop_threshold"


def test_l1_config_nested_weights_and_latency_budget() -> None:
    cfg = L1Config.model_validate(
        {
            "enabled": True,
            "device": "intel_npu",
            "embedding_model": "bge-small-zh-v1.5-onnx",
            "weights": {
                "w_urgency": 0.55,
                "w_memory": 0.20,
                "w_novelty": 0.15,
                "w_source_prior": 0.10,
            },
        }
    )
    assert cfg.w_urgency == pytest.approx(0.55)
    assert cfg.w_memory == pytest.approx(0.20)
    assert cfg.weights["w_urgency"] == pytest.approx(0.55)

    scorer = L1Scorer(config=cfg)
    for idx in range(50):
        scorer.score(
            _make_episode(
                f"订单服务接口检查批次 {idx}: 延迟与连接池状态采样",
                episode_id=f"ep-bench-{idx}",
            )
        )

    assert scorer.stats.total_in == 50
    assert scorer.stats.avg_scoring_ms < 1.0


def test_not_a_drill_is_not_penalized_by_negation_guard() -> None:
    scorer = L1Scorer()
    ep = _make_episode(
        "注意这不是演练！线上支付网关接口持续报错超时",
        source=EventSource.IM_GROUP,
        channel_id="#ops-alerts",
    )
    res = scorer.score(ep)

    assert res.should_escalate is True
    assert res.promoted is True
    assert res.episode.priority == Priority.P1_URGENT
    assert res.score >= scorer.config.promote_threshold


def test_preference_weight_bias_and_disabled_ablation_mode() -> None:
    pref = StubPreferenceEngine()
    ep = _make_episode(
        "[INFO] staging-api pod-3 auto-scaled to 2 replicas",
        source=EventSource.IM_GROUP,
        channel_id="#ops-alerts",
    )
    fallback_topic = "im_group:#ops-alerts"

    # Negative weight_bias pushes a borderline P3_DIGEST episode below drop_threshold
    pref.set_signal(
        PreferenceSignal(
            source=EventSource.IM_GROUP,
            channel_id="#ops-alerts",
            topic_key=fallback_topic,
            weight_bias=-0.25,
            snooze_count=2,
        )
    )
    demoted_scorer = L1Scorer(preference_engine=pref)
    demoted_res = demoted_scorer.score(ep)
    assert demoted_res.topic_key == fallback_topic
    assert demoted_res.should_escalate is False
    assert demoted_res.dropped_reason == "below_drop_threshold"

    # When L1 is disabled (ablation B3_v01_l0_only), even casual chatter passes straight through
    disabled_scorer = L1Scorer(config=L1Config(enabled=False))
    casual_ep = _make_episode("今天午饭点沙拉还是咖啡外卖？", priority=Priority.P2_NORMAL)
    passthrough_res = disabled_scorer.score(casual_ep)
    assert passthrough_res.should_escalate is True
    assert passthrough_res.dropped_reason is None
    assert passthrough_res.promoted is False
    assert passthrough_res.episode.priority == Priority.P2_NORMAL


def test_novelty_window_eviction_and_lexical_backend_edge_cases() -> None:
    backend = BilingualLexicalBackend()
    assert backend.similarity("", "报错") == pytest.approx(0.0)
    assert backend.similarity("!!! ???", "...") == pytest.approx(0.0)
    assert backend.similarity("OAuth signing key", "oauth SIGNING key") == pytest.approx(1.0)
    assert backend.similarity("订单回调成功率", "订单回调成功率") == pytest.approx(1.0)

    scorer = L1Scorer(config=L1Config(novelty_window_size=2))
    first = scorer.score(_make_episode("staging gateway config update alpha", episode_id="ep-a1"))
    assert first.components["novelty"] == pytest.approx(1.0)

    # Immediate repeat has 0 novelty
    repeat = scorer.score(_make_episode("staging gateway config update alpha", episode_id="ep-a2"))
    assert repeat.components["novelty"] == pytest.approx(0.0)

    # Push 2 completely distinct episodes to evict "alpha" from window of size 2
    scorer.score(_make_episode("数据库备份归档任务执行完成", episode_id="ep-b1"))
    scorer.score(_make_episode("客户端版本灰度计划评审", episode_id="ep-c1"))

    after_evict = scorer.score(
        _make_episode("staging gateway config update alpha", episode_id="ep-a3")
    )
    assert after_evict.components["novelty"] == pytest.approx(1.0)


def test_suppressed_buffered_newsletter_does_not_swallow_unrelated_urgent_trigger() -> None:
    """Regression test for P1-4: buffered suppressed topic must never swallow an unrelated urgent."""
    import re as _re

    ident_re = _re.compile(r"(?<![a-z0-9])[a-z0-9]+-[a-z0-9]+")
    header_re = _re.compile(r"^\[\d{2}:\d{2}:\d{2} \| [^\]\n]*\]\s*", _re.MULTILINE)

    class EntityAwareWorkingMemory(StubWorkingMemory):
        def extract_entities(
            self,
            text: str,
            metadata: dict[str, object] | None = None,
        ) -> list[str]:
            cleaned = header_re.sub("", text).lower()
            found = list(ident_re.findall(cleaned))
            topic_val = (metadata or {}).get("topic")
            if isinstance(topic_val, str) and topic_val.strip():
                found.append(topic_val.strip().lower())
            return list(dict.fromkeys(found))

        def topic_fingerprint(self, episode: EventEpisode) -> str:
            ents = self.extract_entities(episode.merged_text, episode.metadata)
            if ents:
                return f"topic:{ents[0]}"
            return f"topic:{episode.source.value}:{episode.channel_id}"

    wm = EntityAwareWorkingMemory()
    pref = StubPreferenceEngine()
    scorer = L1Scorer(working_memory=wm, preference_engine=pref)
    coalescer = L0Coalescer(early_urgent_check=scorer.is_subtle_urgent_event)

    # 1. Suppress `news-feed` in channel `#shared-ops`
    pref.set_signal(
        PreferenceSignal(
            source=EventSource.IM_GROUP,
            channel_id="#shared-ops",
            topic_key="topic:news-feed",
            weight_bias=-0.5,
            suppress_count=3,
            consecutive_suppress=3,
            auto_suppressed=True,
        )
    )

    # Standalone `news-feed` episode IS dropped as auto_suppressed
    standalone_news = _make_episode(
        "news-feed: weekly digest of cloud blog posts",
        episode_id="ep-news-only",
        source=EventSource.IM_GROUP,
        channel_id="#shared-ops",
    )
    dropped_news = scorer.score(standalone_news)
    assert dropped_news.should_escalate is False
    assert dropped_news.dropped_reason == "auto_suppressed"
    assert scorer.stats.dropped_suppressed == 1

    # 2. Buffer a `news-feed` event in `#shared-ops` (including topic metadata)
    buffered = coalescer.ingest(
        RawEvent(
            event_id="evt-news-buf",
            timestamp_ms=10_000,
            source=EventSource.IM_GROUP,
            channel_id="#shared-ops",
            sender="newsletter-bot",
            content="news-feed: weekly digest issue #88",
            metadata={"topic": "news-feed"},
        )
    )
    assert buffered == []

    # 3. Unrelated urgent outage arrives in `#shared-ops` while newsletter is buffered
    emitted = coalescer.ingest(
        RawEvent(
            event_id="evt-pay-outage",
            timestamp_ms=12_000,
            source=EventSource.IM_GROUP,
            channel_id="#shared-ops",
            sender="monitor-bot",
            content="payment-api production gateway error rate spike to 90%",
        )
    )
    assert len(emitted) == 1
    merged_ep = emitted[0]
    assert merged_ep.event_ids == ["evt-news-buf", "evt-pay-outage"]
    assert (
        merged_ep.metadata["trigger_text"]
        == "payment-api production gateway error rate spike to 90%"
    )

    # 4. L1Scorer evaluates trigger's own topic (`topic:payment-api`) and promotes to P1_URGENT!
    res = scorer.score(merged_ep)
    assert res.topic_key == "topic:payment-api"
    assert res.should_escalate is True
    assert res.dropped_reason is None
    assert res.promoted is True
    assert res.episode.priority == Priority.P1_URGENT
    assert res.score >= scorer.config.promote_threshold
    assert scorer.stats.dropped_suppressed == 1  # unchanged!


def test_suppressed_metadata_topic_bucket_stays_suppressed_and_filters_suppressed_lines() -> None:
    """Codex P1-C: preserve per-event topic metadata during rescue and strip suppressed lines."""

    class TopicMetaWorkingMemory(StubWorkingMemory):
        def topic_fingerprint(self, episode: EventEpisode) -> str:
            topic = episode.metadata.get("topic")
            if isinstance(topic, str) and topic.strip():
                return f"topic:{topic.strip().lower()}"
            return f"topic:{episode.source.value}:{episode.channel_id}"

    wm = TopicMetaWorkingMemory()
    pref = StubPreferenceEngine()
    pref.set_signal(
        PreferenceSignal(
            source=EventSource.IM_GROUP,
            channel_id="#shared",
            topic_key="topic:atlas",
            weight_bias=-0.6,
            suppress_count=2,
            consecutive_suppress=2,
            auto_suppressed=True,
        )
    )
    scorer = L1Scorer(working_memory=wm, preference_engine=pref)
    coalescer = L0Coalescer(config=L0Config(window_max_events=2))

    # Two buffered non-fast-tracked messages BOTH carrying suppressed `topic: atlas`
    assert (
        coalescer.ingest(
            RawEvent(
                event_id="at-1",
                timestamp_ms=1_000,
                source=EventSource.IM_GROUP,
                channel_id="#shared",
                sender="bot",
                content="atlas build timeout notice",
                metadata={"topic": "atlas"},
            )
        )
        == []
    )
    eps = coalescer.ingest(
        RawEvent(
            event_id="at-2",
            timestamp_ms=2_000,
            source=EventSource.IM_GROUP,
            channel_id="#shared",
            sender="bot",
            content="atlas production latency spike 500ms",
            metadata={"topic": "atlas"},
        )
    )
    assert len(eps) == 1
    dropped = scorer.score(eps[0])
    assert dropped.should_escalate is False
    assert dropped.dropped_reason == "auto_suppressed"

    # Mixed bucket: suppressed urgent `atlas` + unsuppressed calm `billing` -> strips `atlas`!
    coalescer2 = L0Coalescer(config=L0Config(window_max_events=2))
    assert (
        coalescer2.ingest(
            RawEvent(
                event_id="mix-1",
                timestamp_ms=3_000,
                source=EventSource.IM_GROUP,
                channel_id="#shared",
                sender="bot",
                content="atlas production gateway 503 error rate spike",
                metadata={"topic": "atlas"},
            )
        )
        == []
    )
    mixed_eps = coalescer2.ingest(
        RawEvent(
            event_id="mix-2",
            timestamp_ms=4_000,
            source=EventSource.IM_GROUP,
            channel_id="#shared",
            sender="pm",
            content="billing quarterly review schedule update",
            metadata={"topic": "billing"},
        )
    )
    assert len(mixed_eps) == 1
    mixed_res = scorer.score(mixed_eps[0])
    assert mixed_res.topic_key == "topic:billing"
    assert "atlas" not in mixed_res.episode.merged_text
    assert mixed_res.episode.event_ids == ["mix-2"]
    assert mixed_res.promoted is False


def test_standalone_multiline_early_flush_retains_newlines_for_rescoring() -> None:
    """Codex P1-E: standalone multiline event keeps trigger_text so line 1 negation does not poison line 2."""
    scorer = L1Scorer()
    coalescer = L0Coalescer(early_urgent_check=scorer.is_subtle_urgent_event)
    multiline = "build failed (non-blocking)\nproduction API gateway error rate spike to 90%"
    emitted = coalescer.ingest(
        RawEvent(
            event_id="ml-1",
            timestamp_ms=10_000,
            source=EventSource.IM_GROUP,
            channel_id="#ops-alerts",
            sender="monitor",
            content=multiline,
        )
    )
    assert len(emitted) == 1
    assert emitted[0].metadata["trigger_text"] == multiline
    res = scorer.score(emitted[0])
    assert res.should_escalate is True
    assert res.promoted is True
    assert res.episode.priority == Priority.P1_URGENT


def test_codex_sprint2_p2_1_constituent_filtering_preserves_privacy_flag() -> None:
    """Codex Sprint 2 P2-1: stripping suppressed constituents must preserve privacy_sensitive=True."""

    class TopicMetaWorkingMemory(StubWorkingMemory):
        def topic_fingerprint(self, episode: EventEpisode) -> str:
            topic = episode.metadata.get("topic")
            if isinstance(topic, str) and topic.strip():
                return f"topic:{topic.strip().lower()}"
            return f"topic:{episode.source.value}:{episode.channel_id}"

    wm = TopicMetaWorkingMemory()
    pref = StubPreferenceEngine()
    pref.set_signal(
        PreferenceSignal(
            source=EventSource.IM_GROUP,
            channel_id="#shared",
            topic_key="topic:noisy",
            suppress_count=2,
            consecutive_suppress=2,
            auto_suppressed=True,
        )
    )
    scorer = L1Scorer(working_memory=wm, preference_engine=pref)
    coalescer = L0Coalescer(config=L0Config(window_max_events=3))

    assert coalescer.ingest(
        RawEvent(
            event_id="p-1",
            timestamp_ms=1_000,
            source=EventSource.IM_GROUP,
            channel_id="#shared",
            sender="bot",
            content="noisy bot update",
            metadata={"topic": "noisy"},
        )
    ) == []
    assert coalescer.ingest(
        RawEvent(
            event_id="p-2",
            timestamp_ms=2_000,
            source=EventSource.IM_GROUP,
            channel_id="#shared",
            sender="hr",
            content="confidential salary review memo",
            metadata={"topic": "hr-review", "privacy_sensitive": True},
        )
    ) == []
    eps = coalescer.ingest(
        RawEvent(
            event_id="p-3",
            timestamp_ms=3_000,
            source=EventSource.IM_GROUP,
            channel_id="#shared",
            sender="pm",
            content="public schedule note",
            metadata={"topic": "schedule", "privacy_sensitive": False},
        )
    )
    assert len(eps) == 1
    res = scorer.score(eps[0])
    assert res.episode.event_ids == ["p-2", "p-3"]
    assert "confidential salary review memo" in res.episode.merged_text
    assert res.episode.metadata.get("privacy_sensitive") is True


def test_codex_sprint2_p2_5_routine_collab_stays_below_urgent_promotion() -> None:
    """Codex Sprint 2 P2-5: routine collaboration retention floor never promotes to P1_URGENT."""
    cfg = L1Config(drop_threshold=0.34, normal_threshold=0.45, promote_threshold=0.62)
    scorer = L1Scorer(config=cfg)

    for text in (
        "发布审批：请本周内确认 v0.3 发布说明文档",
        "下季度 UI 配色方案评审会议资料已发，请有空审阅回复。",
    ):
        raw = RawEvent(
            event_id="collab-1",
            timestamp_ms=10_000,
            source=EventSource.EMAIL,
            channel_id="work-inbox",
            sender="pm@company.local",
            content=text,
        )
        assert scorer.is_subtle_urgent_event(raw) is False
        ep = _make_episode(text, source=EventSource.EMAIL, channel_id="work-inbox")
        res = scorer.score(ep)
        assert res.should_escalate is True
        assert res.promoted is False
        assert res.score < cfg.promote_threshold
        assert res.episode.priority != Priority.P1_URGENT

    # When negative preference bias is present, routine retention floor does not override drop.
    wm = StubWorkingMemory(topic_prefix="topic")
    pref = StubPreferenceEngine()
    neg_ep = _make_episode(
        "例行会议审阅提醒",
        source=EventSource.IM_GROUP,
        channel_id="#general",
    ).model_copy(update={"metadata": {"topic": "routine-review"}})
    pref.set_signal(
        PreferenceSignal(
            source=EventSource.IM_GROUP,
            channel_id="#general",
            topic_key=wm.topic_fingerprint(neg_ep),
            weight_bias=-0.30,
            suppress_count=1,
            consecutive_suppress=1,
            auto_suppressed=False,
        )
    )
    neg_scorer = L1Scorer(config=cfg, working_memory=wm, preference_engine=pref)
    neg_res = neg_scorer.score(neg_ep)
    assert neg_res.should_escalate is False
    assert neg_res.dropped_reason == "below_drop_threshold"


