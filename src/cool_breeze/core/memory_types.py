"""Frozen Sprint 1 shared memory/preference data models and protocols.

All Sprint 1 subsystems (SQLite MemoryStore/WorkingMemory/PreferenceEngine,
L1 semantic scorer, L2 cross-source decider, and CoolBreezeRuntime) share these
exact immutable contracts so parallel implementations compose with zero drift.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from cool_breeze.core.schemas import (
    DecisionRecord,
    EventEpisode,
    EventSource,
    FocusState,
    ReminderAction,
    UserFeedback,
)


class MemoryHit(BaseModel):
    """Single retrieved episode from short-term cross-source working memory."""

    model_config = ConfigDict(frozen=True)

    episode_id: str
    source: EventSource
    channel_id: str
    timestamp_ms: int = Field(ge=0)
    summary: str
    entities: list[str] = Field(default_factory=list)
    urgency: int = Field(default=2, ge=1, le=5)
    relevance_score: float = Field(default=0.0, ge=0.0)
    is_cross_source: bool = False
    privacy_sensitive: bool = False


class CooldownResult(BaseModel):
    """Outcome of checking alert anti-spam cooldown for a topic fingerprint."""

    model_config = ConfigDict(frozen=True)

    topic_fingerprint: str
    suppressed: bool
    escalated: bool = False
    last_sent_ms: int | None = None
    last_urgency: int | None = None
    reason: str = ""


class PreferenceSignal(BaseModel):
    """Learned per-(source, channel, topic) user preference weight and suppression state."""

    model_config = ConfigDict(frozen=True)

    source: EventSource
    channel_id: str
    topic_key: str
    weight_bias: float = Field(default=0.0, ge=-1.0, le=1.0)
    useful_count: int = Field(default=0, ge=0)
    snooze_count: int = Field(default=0, ge=0)
    suppress_count: int = Field(default=0, ge=0)
    consecutive_suppress: int = Field(default=0, ge=0)
    auto_suppressed: bool = False


class DeferredAlert(BaseModel):
    """Alert deferred during DeepWork/InMeeting waiting for next Idle flush."""

    model_config = ConfigDict(frozen=True)

    defer_id: int | None = None
    episode_id: str
    source: EventSource
    channel_id: str
    topic_key: str
    deferred_at_ms: int = Field(ge=0)
    decision: DecisionRecord


@runtime_checkable
class WorkingMemoryProtocol(Protocol):
    """Protocol for short-term cross-source working memory and alert cooldown tracking."""

    def extract_entities(self, text: str, metadata: dict[str, object] | None = None) -> list[str]:
        """Extract normalized entity tokens (services, nodes, branches, topics, @mentions)."""
        ...

    def topic_fingerprint(self, episode: EventEpisode) -> str:
        """Compute deterministic topic fingerprint for cooldown & preference tracking."""
        ...

    def record_episode(
        self,
        episode: EventEpisode,
        *,
        summary: str,
        urgency: int = 2,
        now_ms: int | None = None,
        entities: list[str] | None = None,
    ) -> None:
        """Persist an episode summary and extracted entities into the working window."""
        ...

    def retrieve_related(
        self,
        episode: EventEpisode,
        *,
        now_ms: int | None = None,
        limit: int = 5,
    ) -> list[MemoryHit]:
        """Retrieve recent related working-memory episodes, prioritizing cross-source matches."""
        ...

    def check_cooldown(
        self,
        topic_fingerprint: str,
        *,
        urgency: int,
        now_ms: int | None = None,
    ) -> CooldownResult:
        """Return whether an alert should be suppressed by cooldown or penetrate via escalation."""
        ...

    def record_alert_sent(
        self,
        topic_fingerprint: str,
        *,
        episode_id: str,
        urgency: int,
        now_ms: int | None = None,
    ) -> None:
        """Record a delivered alert in `alert_history` for subsequent cooldown checks."""
        ...


@runtime_checkable
class PreferenceEngineProtocol(Protocol):
    """Protocol for focus-state routing, feedback weight adaptation, and deferred digests."""

    def get_signal(
        self,
        source: EventSource,
        channel_id: str,
        topic_key: str,
    ) -> PreferenceSignal:
        """Fetch learned weight bias and suppression state for `(source, channel, topic)`."""
        ...

    def apply_feedback(
        self,
        feedback: UserFeedback,
        *,
        source: EventSource,
        channel_id: str,
        topic_key: str,
    ) -> PreferenceSignal:
        """Update preference weights from explicit `useful` / `snooze` / `suppress` feedback."""
        ...

    def route_action(
        self,
        *,
        urgency: int,
        focus_state: FocusState,
        cooldown: CooldownResult | None = None,
        auto_suppressed: bool = False,
    ) -> ReminderAction:
        """Map `(urgency, focus_state, cooldown, auto_suppressed)` to final `ReminderAction`."""
        ...

    def enqueue_deferred(
        self,
        decision: DecisionRecord,
        *,
        source: EventSource,
        channel_id: str,
        topic_key: str,
        now_ms: int | None = None,
    ) -> DeferredAlert:
        """Persist a deferred reminder to flush when the user returns to `IDLE`."""
        ...

    def flush_deferred(
        self,
        *,
        now_ms: int | None = None,
        max_age_ms: int | None = None,
        force: bool = False,
    ) -> list[DeferredAlert]:
        """Pop deferred reminders due for digest delivery (either forced on Idle or aged out)."""
        ...
