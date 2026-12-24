"""Deterministic SQLite memory, feedback and reminder routing tests."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from typing import Literal

import pytest
from pydantic import ValidationError

from cool_breeze.core.clock import ManualClock
from cool_breeze.core.memory_types import (
    CooldownResult,
    DeferredAlert,
    PreferenceEngineProtocol,
    PreferenceSignal,
    WorkingMemoryProtocol,
)
from cool_breeze.core.schemas import (
    DecisionRecord,
    EventEpisode,
    EventSource,
    FocusState,
    ReminderAction,
    UserFeedback,
)
from cool_breeze.memory import (
    MemoryStore,
    PreferenceConfig,
    PreferenceEngine,
    WorkingMemory,
    WorkingMemoryConfig,
    tokenize_bilingual,
)


@pytest.fixture
def store() -> Iterator[MemoryStore]:
    with MemoryStore(":memory:") as db:
        yield db


def _episode(
    key: str,
    text: str,
    source: EventSource = EventSource.IM_GROUP,
    *,
    at: int = 0,
    channel: str = "#ops-alerts",
) -> EventEpisode:
    return EventEpisode(
        episode_id=key,
        source=source,
        channel_id=channel,
        window_start_ms=at,
        window_end_ms=at,
        event_ids=[key],
        merged_text=text,
        raw_count=1,
    )


def test_memory_protocols(store: MemoryStore) -> None:
    assert isinstance(WorkingMemory(store), WorkingMemoryProtocol)
    assert isinstance(PreferenceEngine(store), PreferenceEngineProtocol)
    assert store.connection.execute("PRAGMA journal_mode").fetchone()[0] == "memory"


def test_file_pragmas_and_persistence(tmp_path: Path) -> None:
    path = tmp_path / "breeze_memory.db"
    with MemoryStore(path) as db:
        conn = db.connection
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert conn.execute("PRAGMA synchronous").fetchone()[0] == 1
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 5000
        WorkingMemory(db).record_episode(_episode("a", "Redis"), summary="Redis 故障", now_ms=0)

    with pytest.raises(sqlite3.ProgrammingError):
        conn.execute("SELECT 1")
    db.open()
    try:
        hits = WorkingMemory(db).retrieve_related(_episode("b", "redis"), now_ms=1)
        assert [hit.summary for hit in hits] == ["Redis 故障"]
    finally:
        db.close()


def test_index_recovers_after_writes_without_fts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "portable.db"
    original = _episode("a", "orchard")
    updated = _episode("a", "蓝莓果园")
    with MemoryStore(path) as db:
        WorkingMemory(db).record_episode(original, summary="orchard", now_ms=0)
    with monkeypatch.context() as patch:
        patch.setattr("cool_breeze.memory.store._has_fts5", lambda db: False)
        with MemoryStore(path) as db:
            wm = WorkingMemory(db)
            wm.record_episode(updated, summary="蓝莓", now_ms=1)
            assert wm.retrieve_related(_episode("q", "果园"), now_ms=1)
    with MemoryStore(path) as db:
        wm = WorkingMemory(db)
        assert not wm.retrieve_related(_episode("q", "orchard"), now_ms=1)
        assert wm.retrieve_related(_episode("q", "果园"), now_ms=1)[0].episode_id == "a"


def test_bilingual_tokens_entities_and_fingerprints(store: MemoryStore) -> None:
    tokens = tokenize_bilingual("HK-node-02 payment-CALLBACK 支付网关，订单回调 Redis K8s")
    expected = "hk-node-02 payment-callback 支付 付网 网关 订单 单回 回调 redis k8s"
    assert set(expected.split()) <= set(tokens)
    assert "关订" not in tokens
    wm = WorkingMemory(store)
    text = "CI staging-to-prod feature/ui-experiment 支付网关连接池 架构评审 OAuth OOM"
    metadata = {"service": "billing", "branch": "main", "project": "atlas", "topic": "demo"}
    entities = wm.extract_entities(text, metadata)
    assert entities == wm.extract_entities(text, metadata)
    expected = "ci staging-to-prod feature/ui-experiment 支付网关 连接池 架构评审 oauth oom"
    assert set(expected.split()) | set(metadata.values()) <= set(entities)

    first = wm.topic_fingerprint(_episode("a", "[12:34:56 | ops-bot] HK-NODE-02 OOM"))
    assert first == wm.topic_fingerprint(_episode("b", "Bob: OOM hk-node-02"))
    mail = _episode("c", "Re: hk-node-02", EventSource.EMAIL, channel="inbox")
    assert first == wm.topic_fingerprint(mail)
    assert first != wm.topic_fingerprint(_episode("d", "hk-node-03 OOM"))


def test_cross_source_ranking_and_exclusions(store: MemoryStore) -> None:
    wm = WorkingMemory(store, clock=ManualClock())
    query = _episode("self", "支付网关 HK-node-02")
    for event in (
        query,
        _episode("im", "支付网关 hk-node-02 Redis"),
        _episode("mail", "支付网关 hk-node-02 Redis", EventSource.EMAIL),
        _episode("ci", "CI failed: hk-node-02", EventSource.WORKSPACE),
        _episode("other", "客户演示"),
    ):
        wm.record_episode(event, summary=event.merged_text, urgency=4)
    hits = wm.retrieve_related(query)
    by_id = {hit.episode_id: hit for hit in hits}
    assert set(by_id) == {"im", "mail", "ci"}
    assert by_id["mail"].is_cross_source and not by_id["im"].is_cross_source
    assert by_id["mail"].relevance_score > by_id["im"].relevance_score > 0
    assert by_id["ci"].urgency == 4
    assert hits == sorted(hits, key=lambda hit: hit.relevance_score, reverse=True)
    assert wm.retrieve_related(query, limit=1) == hits[:1]
    assert wm.retrieve_related(query, limit=0) == []


def test_fts_ranks_repeated_matches_above_incidental_mentions(store: MemoryStore) -> None:
    if not any(row[0] == "fts5" for row in store.connection.execute("PRAGMA module_list")):
        pytest.skip("SQLite has no FTS5 module")
    assert store.fts5_available
    wm = WorkingMemory(store, clock=ManualClock())
    for key, body in [("a", "orchard near town"), ("b", "orchard orchard orchard")]:
        wm.record_episode(_episode(key, body), summary="report")
    strong, weak = wm.retrieve_related(_episode("q", "orchard"))
    assert strong.episode_id == "b"
    assert strong.relevance_score > weak.relevance_score


@pytest.mark.parametrize("fallback", [False, True])
def test_text_and_entity_matches_are_independent(
    store: MemoryStore, monkeypatch: pytest.MonkeyPatch, fallback: bool
) -> None:
    if fallback:
        monkeypatch.setattr(store, "fts5_available", False)
    wm = WorkingMemory(store, clock=ManualClock())
    values = [("cn", "明天蓝莓果园开门"), ("en", "Orchard harvest")]
    for key, text in values:
        wm.record_episode(_episode(key, text), summary=text, entities=[])
    for key, query in [("cn", "蓝莓果园"), ("en", '"ORCHARD" * ()')]:
        assert [h.episode_id for h in wm.retrieve_related(_episode("q", query))] == [key]

    wm.record_episode(_episode("service", "offline"), summary="down", entities=["atlas"])
    for text in ("latency", ""):
        query = _episode("q", text)
        query.metadata["project"] = "atlas"
        assert [h.episode_id for h in wm.retrieve_related(query)] == ["service"]


async def test_window_boundaries_recency_and_pruning(store: MemoryStore) -> None:
    clock = ManualClock()
    wm = WorkingMemory(store, WorkingMemoryConfig(working_window_ms=100), clock=clock)
    query = _episode("q", "redis")
    wm.record_episode(_episode("old", "redis"), summary="redis")
    await clock.advance_by(100)
    wm.record_episode(_episode("new", "redis", at=100), summary="redis")
    recent, old = wm.retrieve_related(query)
    assert recent.episode_id == "new" and recent.relevance_score > old.relevance_score
    assert [hit.episode_id for hit in wm.retrieve_related(query, now_ms=99)] == ["old"]
    await clock.advance_by(1)
    assert [hit.episode_id for hit in wm.retrieve_related(query)] == ["new"]
    wm.record_episode(_episode("next", "CI", at=101), summary="CI")
    assert store.connection.execute("SELECT count(*) FROM working_episodes").fetchone()[0] == 2
    if store.fts5_available:
        assert (
            store.connection.execute("SELECT count(*) FROM working_episodes_fts").fetchone()[0] == 2
        )


def test_replacement_and_retention_keep_fts_in_sync(store: MemoryStore) -> None:
    wm = WorkingMemory(store, WorkingMemoryConfig(max_retained_episodes=2))
    for at, key, term in [(0, "a", "old"), (1, "a", "new"), (2, "b", "next"), (3, "c", "next")]:
        wm.record_episode(_episode(key, term, at=at), summary=term, now_ms=at)
        if at == 1:
            assert not wm.retrieve_related(_episode("q", "old"), now_ms=1)
            if store.fts5_available:
                rows = store.connection.execute("SELECT summary FROM working_episodes_fts")
                assert [row[0] for row in rows] == ["new"]

    rows = store.connection.execute("SELECT episode_id FROM working_episodes ORDER BY episode_id")
    assert [row[0] for row in rows] == ["b", "c"]
    if store.fts5_available:
        rows = store.connection.execute(
            "SELECT episode_id FROM working_episodes_fts ORDER BY episode_id"
        )
        assert [row[0] for row in rows] == ["b", "c"]


def test_invalid_urgency_cannot_corrupt_a_saved_hit(store: MemoryStore) -> None:
    wm = WorkingMemory(store)
    item = _episode("a", "hk-node-02")
    wm.record_episode(item, summary="original", now_ms=0)
    with pytest.raises(ValueError, match="urgency"):
        wm.record_episode(item, summary="invalid", urgency=0, now_ms=1)
    assert wm.retrieve_related(_episode("q", "hk-node-02"), now_ms=1)[0].summary == "original"


def test_cooldown_escalation_and_peak_reset(store: MemoryStore) -> None:
    wm = WorkingMemory(store, WorkingMemoryConfig(alert_cooldown_ms=100))
    assert not wm.check_cooldown("node", urgency=3, now_ms=0).suppressed
    wm.record_alert_sent("node", episode_id="a", urgency=3, now_ms=0)
    same = wm.check_cooldown("node", urgency=3, now_ms=99)
    assert same.suppressed and not same.escalated and same.reason == "cooldown_active"
    high = wm.check_cooldown("node", urgency=5, now_ms=99)
    assert not high.suppressed and high.escalated and high.reason == "urgency_escalated"
    wm.record_alert_sent("node", episode_id="b", urgency=5, now_ms=99)
    wm.record_alert_sent("node", episode_id="c", urgency=3, now_ms=100)
    assert wm.check_cooldown("node", urgency=4, now_ms=199).suppressed
    assert not wm.check_cooldown("node", urgency=3, now_ms=200).suppressed
    wm.record_alert_sent("node", episode_id="d", urgency=3, now_ms=200)
    assert wm.check_cooldown("node", urgency=4, now_ms=201).escalated


def _feedback(
    engine: PreferenceEngine,
    key: int,
    kind: Literal["useful", "suppress", "snooze"],
    topic: str = "ops",
) -> PreferenceSignal:
    item = UserFeedback(feedback_id=str(key), episode_id="e", timestamp_ms=key, kind=kind)
    return engine.apply_feedback(
        item, source=EventSource.EMAIL, channel_id="inbox", topic_key=topic
    )


def test_feedback_replay_suppression_and_recovery(store: MemoryStore) -> None:
    engine = PreferenceEngine(store)
    first = _feedback(engine, 1, "suppress")
    assert first.weight_bias == pytest.approx(-0.30)
    assert first.suppress_count == 1 and not first.auto_suppressed
    assert _feedback(engine, 1, "suppress") == first
    second = _feedback(engine, 2, "suppress")
    assert second.auto_suppressed and second.consecutive_suppress == 2
    assert _feedback(engine, 3, "suppress").weight_bias == pytest.approx(-0.80)
    recovered = _feedback(engine, 4, "useful")
    assert recovered.useful_count == 1 and recovered.suppress_count == 3
    assert not recovered.auto_suppressed and recovered.consecutive_suppress == 0
    assert recovered.weight_bias == pytest.approx(-0.65)
    _feedback(engine, 1, "suppress")
    assert engine.get_signal(EventSource.EMAIL, "inbox", "ops") == recovered
    assert store.connection.execute("SELECT count(*) FROM feedback_log").fetchone()[0] == 4


def test_snooze_breaks_streak_and_topic_overrides_wildcard(store: MemoryStore) -> None:
    engine = PreferenceEngine(store, PreferenceConfig(max_bias=0.10))
    _feedback(engine, 1, "useful", "*")
    assert engine.get_signal(EventSource.EMAIL, "inbox", "ops").weight_bias == pytest.approx(0.10)
    assert engine.get_signal(EventSource.EMAIL, "other", "ops").weight_bias == 0
    first = _feedback(engine, 2, "suppress")
    snoozed = _feedback(engine, 3, "snooze")
    assert snoozed.snooze_count == 1
    assert snoozed.weight_bias == pytest.approx(first.weight_bias - 0.05)
    after = _feedback(engine, 4, "suppress")
    assert not after.auto_suppressed and after.consecutive_suppress == 1
    assert engine.get_signal(EventSource.EMAIL, "inbox", "ops") == after
    assert engine.get_signal(EventSource.EMAIL, "inbox", "other").useful_count == 1


@pytest.mark.parametrize("focus", list(FocusState))
@pytest.mark.parametrize("auto_suppressed", [False, True])
@pytest.mark.parametrize("cooling", [None, False, True])
def test_route_all_urgencies(
    store: MemoryStore, focus: FocusState, auto_suppressed: bool, cooling: bool | None
) -> None:
    engine = PreferenceEngine(store)
    cooldown = (
        None if cooling is None else CooldownResult(topic_fingerprint="x", suppressed=cooling)
    )
    silent = ReminderAction.SILENT_LOG
    interrupt = ReminderAction.INTERRUPT
    middle = interrupt if focus == FocusState.IDLE else ReminderAction.DEFER_DIGEST
    if auto_suppressed:
        middle = silent
    expected = [silent] * 5 if cooling else [silent, silent, middle, middle, interrupt]
    for urgency, action in enumerate(expected, start=1):
        assert (
            engine.route_action(
                urgency=urgency,
                focus_state=focus,
                cooldown=cooldown,
                auto_suppressed=auto_suppressed,
            )
            == action
        )


def _defer(engine: PreferenceEngine, key: str, at: int) -> DeferredAlert:
    decision = DecisionRecord(
        episode_id=key,
        action=ReminderAction.DEFER_DIGEST,
        urgency=4,
        title="支付网关",
        summary="检查连接池",
        related_memory_ids=["redis"],
    )
    return engine.enqueue_deferred(
        decision, source=EventSource.EMAIL, channel_id="inbox", topic_key="gateway", now_ms=at
    )


def test_deferred_age_and_idle_flush_in_order(store: MemoryStore) -> None:
    engine = PreferenceEngine(store, PreferenceConfig(default_max_defer_ms=100))
    later = _defer(engine, "later", 30)
    older = _defer(engine, "older", 0)
    middle = _defer(engine, "middle", 20)
    tie = _defer(engine, "tie", 20)
    assert older.defer_id is not None
    assert engine.flush_deferred(now_ms=99) == []
    assert engine.flush_deferred(now_ms=100) == [older]
    assert engine.flush_deferred(now_ms=100, force=True) == [middle, tie, later]
    assert engine.flush_deferred(now_ms=100, force=True) == []
    immediate = _defer(engine, "now", 100)
    assert engine.flush_deferred(now_ms=100, max_age_ms=0) == [immediate]


def test_unflush_deferred_retries_only_failed_deliveries(store: MemoryStore) -> None:
    engine = PreferenceEngine(store)
    batch = [_defer(engine, str(i), i) for i in range(3)]
    assert engine.flush_deferred(force=True) == batch
    failed_ids = [alert.defer_id for alert in batch[1:] if alert.defer_id is not None]
    assert engine.unflush_deferred([]) == 0
    assert engine.unflush_deferred(failed_ids) == 2
    assert engine.unflush_deferred(failed_ids) == 0
    assert engine.flush_deferred(force=True) == batch[1:]
    assert engine.flush_deferred(force=True) == []


async def test_next_deferred_deadline_tracks_oldest_pending_alert(store: MemoryStore) -> None:
    clock = ManualClock(start_ms=30)
    engine = PreferenceEngine(store, PreferenceConfig(default_max_defer_ms=100), clock=clock)
    assert engine.next_deferred_deadline_ms() is None
    later = _defer(engine, "later", 30)
    older = _defer(engine, "older", 0)
    assert engine.next_deferred_deadline_ms() == 100
    assert engine.next_deferred_deadline_ms(max_age_ms=0) == 0
    await clock.advance_to(100)
    assert engine.flush_deferred() == [older]
    assert engine.next_deferred_deadline_ms() == 130
    assert engine.next_deferred_deadline_ms(max_age_ms=75) == 105
    await clock.advance_to(105)
    assert engine.flush_deferred(max_age_ms=75) == [later]
    assert engine.next_deferred_deadline_ms() is None


def test_deferred_flush_rolls_back_invalid_batch(store: MemoryStore) -> None:
    engine = PreferenceEngine(store)
    _defer(engine, "valid", 0)
    _defer(engine, "invalid", 1)
    with store.connection as db:
        db.execute("UPDATE deferred_alerts SET decision_json = '{}' WHERE episode_id = 'invalid'")
    with pytest.raises(ValidationError):
        engine.flush_deferred(now_ms=2, force=True)
    assert db.execute("SELECT sum(flushed) FROM deferred_alerts").fetchone()[0] == 0


def test_concurrent_consumers_claim_each_alert_once(tmp_path: Path) -> None:
    path = tmp_path / "queue.db"
    with MemoryStore(path) as db:
        engine = PreferenceEngine(db)
        expected = [_defer(engine, str(i), i) for i in range(5)]

    ready = Barrier(2, timeout=5)

    def consume() -> list[DeferredAlert]:
        with MemoryStore(path) as db:
            ready.wait()
            return PreferenceEngine(db).flush_deferred(now_ms=10, force=True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        workers = [pool.submit(consume) for _ in range(2)]
        batches = [worker.result() for worker in workers]
    assert sorted(batches, key=len) == [[], expected]


def test_stopword_only_cross_source_matches_are_rejected(store: MemoryStore) -> None:
    wm = WorkingMemory(store, clock=ManualClock())
    wm.record_episode(
        _episode("outage", "The payment gateway returned 503 for checkout", EventSource.IM_GROUP),
        summary="The payment gateway outage",
        urgency=5,
    )
    lunch = _episode("lunch", "The lunch menu for today", EventSource.EMAIL, channel="inbox")
    assert wm.retrieve_related(lunch) == []


def test_min_urgency_filters_before_limit_and_entity_index_cascades(store: MemoryStore) -> None:
    wm = WorkingMemory(store, WorkingMemoryConfig(max_retained_episodes=10), clock=ManualClock())
    wm.record_episode(
        _episode("old-p0", "hk-node-02 kernel panic", EventSource.EMAIL, at=10),
        summary="hk-node-02 outage",
        urgency=5,
        now_ms=10,
    )
    for idx in range(5):
        wm.record_episode(
            _episode(f"noise-{idx}", f"hk-node-02 ok heartbeat {idx}", EventSource.IM_GROUP, at=20 + idx),
            summary="routine ok",
            urgency=1,
            now_ms=20 + idx,
        )

    query = _episode("q", "hk-node-02 status check", EventSource.WORKSPACE, at=30)
    hits = wm.retrieve_related(query, now_ms=30, limit=5, min_urgency=2)
    assert [hit.episode_id for hit in hits] == ["old-p0"]

    # Entity index stays in sync when episodes are pruned
    wm_small = WorkingMemory(store, WorkingMemoryConfig(max_retained_episodes=1), clock=ManualClock())
    wm_small.record_episode(
        _episode("only-new", "redis-01 healthy", EventSource.IM_GROUP, at=40),
        summary="redis healthy",
        urgency=2,
        now_ms=40,
    )
    ent_rows = store.connection.execute(
        "SELECT episode_id, entity FROM working_episode_entities"
    ).fetchall()
    assert {row["episode_id"] for row in ent_rows} == {"only-new"}
