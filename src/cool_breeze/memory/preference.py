"""Persistent feedback adaptation, focus-aware routing and deferred reminders."""

from __future__ import annotations

from queue import Empty, SimpleQueue

from pydantic import BaseModel, Field

from cool_breeze.core.clock import Clock, RealClock
from cool_breeze.core.memory_types import CooldownResult, DeferredAlert, PreferenceSignal
from cool_breeze.core.schemas import (
    DecisionRecord,
    EventSource,
    FocusState,
    ReminderAction,
    UserFeedback,
)
from cool_breeze.memory.store import MemoryStore


class PreferenceConfig(BaseModel):
    useful_delta: float = 0.15
    snooze_delta: float = -0.05
    suppress_delta: float = -0.30
    suppress_threshold_count: int = Field(default=2, ge=1)
    min_bias: float = Field(default=-0.80, ge=-1, le=0)
    max_bias: float = Field(default=0.50, ge=0, le=1)
    default_max_defer_ms: int = Field(default=1_800_000, ge=0)
    defer_urgencies_during_focus: tuple[int, ...] = (3, 4)
    always_interrupt_urgency: int = Field(default=5, ge=1, le=5)


class PreferenceEngine:
    def __init__(
        self,
        store: MemoryStore,
        config: PreferenceConfig | None = None,
        *,
        clock: Clock | None = None,
    ) -> None:
        self.store = store
        self.config = config or PreferenceConfig()
        self.clock = clock or RealClock()
        self._failed_claims: SimpleQueue[list[int]] = SimpleQueue()

    def get_signal(self, source: EventSource, channel_id: str, topic_key: str) -> PreferenceSignal:
        with self.store.lock:
            row = self.store.connection.execute(
                """SELECT weight_bias, useful_count, snooze_count, suppress_count,
                          consecutive_suppress, auto_suppressed
                   FROM user_preferences
                   WHERE source=? AND channel_id=? AND topic_key IN (?, '*')
                   ORDER BY topic_key = ? DESC LIMIT 1""",
                (source, channel_id, topic_key, topic_key),
            ).fetchone()
        return PreferenceSignal(
            source=source,
            channel_id=channel_id,
            topic_key=topic_key,
            **(dict(row) if row else {}),
        )

    def apply_feedback(
        self,
        feedback: UserFeedback,
        *,
        source: EventSource,
        channel_id: str,
        topic_key: str,
    ) -> PreferenceSignal:
        """Claim the feedback ID and update only its exact topic in one transaction."""
        key = (source, channel_id, topic_key)
        with self.store.lock, self.store.connection as db:
            logged = db.execute(
                """INSERT INTO feedback_log
                   (feedback_id, episode_id, source, channel_id, topic_key, kind, note, timestamp_ms)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(feedback_id) DO NOTHING""",
                (
                    feedback.feedback_id,
                    feedback.episode_id,
                    *key,
                    feedback.kind,
                    feedback.note,
                    feedback.timestamp_ms,
                ),
            )
            if not logged.rowcount:
                return self.get_signal(*key)

            # Wildcard preferences are read-only defaults, not part of a topic's history.
            db.execute(
                """INSERT INTO user_preferences(source, channel_id, topic_key)
                   VALUES (?, ?, ?) ON CONFLICT DO NOTHING""",
                key,
            )
            current = self.get_signal(*key)
            config = self.config
            streak = 0
            suppressed = current.auto_suppressed
            if feedback.kind == "useful":
                delta = config.useful_delta
                suppressed = False
            elif feedback.kind == "snooze":
                delta = config.snooze_delta
            else:
                delta = config.suppress_delta
                streak = current.consecutive_suppress + 1
                suppressed = suppressed or streak >= config.suppress_threshold_count

            bias = min(config.max_bias, max(config.min_bias, current.weight_bias + delta))
            db.execute(
                """UPDATE user_preferences
                   SET weight_bias=?, useful_count=useful_count+?, snooze_count=snooze_count+?,
                       suppress_count=suppress_count+?, consecutive_suppress=?, auto_suppressed=?,
                       updated_at_ms=?
                   WHERE source=? AND channel_id=? AND topic_key=?""",
                (
                    bias,
                    feedback.kind == "useful",
                    feedback.kind == "snooze",
                    feedback.kind == "suppress",
                    streak,
                    suppressed,
                    feedback.timestamp_ms,
                    *key,
                ),
            )
            return self.get_signal(*key)

    def route_action(
        self,
        *,
        urgency: int,
        focus_state: FocusState,
        cooldown: CooldownResult | None = None,
        auto_suppressed: bool = False,
    ) -> ReminderAction:
        interrupt_floor = self.config.always_interrupt_urgency
        if auto_suppressed and urgency < interrupt_floor:
            return ReminderAction.SILENT_LOG
        if cooldown is not None and cooldown.suppressed:
            return ReminderAction.SILENT_LOG
        if urgency >= interrupt_floor:
            return ReminderAction.INTERRUPT
        if urgency <= 2:
            return ReminderAction.SILENT_LOG
        if focus_state == FocusState.IDLE:
            return ReminderAction.INTERRUPT
        if urgency in self.config.defer_urgencies_during_focus:
            return ReminderAction.DEFER_DIGEST
        return ReminderAction.SILENT_LOG

    def enqueue_deferred(
        self,
        decision: DecisionRecord,
        *,
        source: EventSource,
        channel_id: str,
        topic_key: str,
        now_ms: int | None = None,
    ) -> DeferredAlert:
        now = self.clock.now_ms() if now_ms is None else now_ms
        with self.store.lock, self.store.connection as db:
            cursor = db.execute(
                """INSERT INTO deferred_alerts
                   (episode_id, source, channel_id, topic_key, deferred_at_ms, decision_json)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    decision.episode_id,
                    source,
                    channel_id,
                    topic_key,
                    now,
                    decision.model_dump_json(),
                ),
            )
            return DeferredAlert(
                defer_id=cursor.lastrowid,
                episode_id=decision.episode_id,
                source=source,
                channel_id=channel_id,
                topic_key=topic_key,
                deferred_at_ms=now,
                decision=decision,
            )

    def flush_deferred(
        self,
        *,
        now_ms: int | None = None,
        max_age_ms: int | None = None,
        force: bool = False,
    ) -> list[DeferredAlert]:
        """Claim due rows atomically and validate every decision before committing."""
        now = self.clock.now_ms() if now_ms is None else now_ms
        age = self.config.default_max_defer_ms if max_age_ms is None else max_age_ms
        with self.store.lock, self.store.connection as db:
            self.restore_failed_claims()
            rows = db.execute(
                """UPDATE deferred_alerts SET flushed=1
                   WHERE flushed=0 AND (? OR deferred_at_ms <= ?)
                   RETURNING defer_id, episode_id, source, channel_id, topic_key,
                             deferred_at_ms, decision_json""",
                (force, now - age),
            ).fetchall()
            alerts = []
            for row in rows:
                values = dict(row)
                decision = DecisionRecord.model_validate_json(values.pop("decision_json"))
                alerts.append(DeferredAlert(**values, decision=decision))
            return sorted(alerts, key=lambda alert: (alert.deferred_at_ms, alert.defer_id))

    def queue_failed_claims(self, defer_ids: list[int]) -> None:
        """Make a failed delivery visible before the SQLite worker gets its next turn."""
        self._failed_claims.put(defer_ids)

    def restore_failed_claims(self) -> None:
        """Serialize queued rollbacks with both synchronous reads and worker claims."""
        with self.store.lock:
            while True:
                try:
                    ids = self._failed_claims.get_nowait()
                except Empty:
                    return
                try:
                    self.unflush_deferred(ids)
                except Exception:
                    self._failed_claims.put(ids)
                    raise

    def unflush_deferred(self, defer_ids: list[int]) -> int:
        """Release failed delivery claims for retry, returning the number restored."""
        if not defer_ids:
            return 0
        with self.store.lock, self.store.connection as db:
            return db.executemany(
                "UPDATE deferred_alerts SET flushed=0 WHERE defer_id=? AND flushed=1",
                ((defer_id,) for defer_id in defer_ids),
            ).rowcount

    def next_deferred_deadline_ms(self, *, max_age_ms: int | None = None) -> int | None:
        """Return the earliest pending alert's absolute expiry time."""
        age = self.config.default_max_defer_ms if max_age_ms is None else max_age_ms
        with self.store.lock:
            self.restore_failed_claims()
            oldest = self.store.connection.execute(
                "SELECT MIN(deferred_at_ms) FROM deferred_alerts WHERE flushed=0"
            ).fetchone()[0]
        return None if oldest is None else oldest + age
