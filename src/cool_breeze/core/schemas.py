"""Frozen shared Pydantic v2 data schemas for Cool Breeze.

All subsystems (adapters, event bus, L0/L1/L2 funnel, preemptive scheduler,
LLM providers, memory, and replay evaluator) exchange instances of these models.
"""

from __future__ import annotations

from enum import IntEnum, StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class EventSource(StrEnum):
    """Supported asynchronous signal sources across text, host device, and external hardware."""

    IM_GROUP = "im_group"
    EMAIL = "email"
    CALENDAR = "calendar"
    WORKSPACE = "workspace"
    FOCUS_STATE = "focus_state"
    FOREGROUND_CHAT = "fg_chat"
    WEBHOOK = "webhook"
    # v0.4 Multimodal sources (Track 5.1: host telemetry + external audio/vision hardware)
    DEVICE_TELEMETRY = "device_telemetry"
    AUDIO_VOICE = "audio_voice"
    CAMERA_VISION = "camera_vision"


class FocusState(StrEnum):
    """Inferred or explicit user attention state."""

    DEEP_WORK = "deep_work"
    IN_MEETING = "in_meeting"
    IDLE = "idle"


class Priority(IntEnum):
    """Scheduling priority lanes (lower numeric value = higher urgency)."""

    P0_FOREGROUND = 0
    P1_URGENT = 1
    P2_NORMAL = 2
    P3_DIGEST = 3


class ReminderAction(StrEnum):
    """Output decision action produced by L2 or degraded L1 fallback."""

    INTERRUPT = "interrupt"
    DEFER_DIGEST = "defer_digest"
    SILENT_LOG = "silent_log"


class SlotEventKind(StrEnum):
    """Lifecycle telemetry events emitted by the low-concurrency scheduler."""

    ENQUEUED = "enqueued"
    STARTED = "started"
    PREEMPTED = "preempted"
    REQUEUED = "requeued"
    PROMOTED = "promoted"
    COALESCED = "coalesced"
    SHED = "shed"
    COMPLETED = "completed"
    FAILED = "failed"


class RawEvent(BaseModel):
    """Single raw event normalized at the EventSourceAdapter boundary."""

    model_config = ConfigDict(frozen=True)

    event_id: str
    timestamp_ms: int = Field(ge=0)
    source: EventSource
    channel_id: str
    sender: str
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class EventEpisode(BaseModel):
    """Window-coalesced bundle of events emitted by L0 and consumed by L1/L2."""

    episode_id: str
    source: EventSource
    channel_id: str
    window_start_ms: int = Field(ge=0)
    window_end_ms: int = Field(ge=0)
    event_ids: list[str] = Field(min_length=1)
    merged_text: str
    raw_count: int = Field(ge=1)
    priority: Priority = Priority.P2_NORMAL
    l1_score: float = Field(default=0.0, ge=0.0, le=1.0)
    fast_tracked: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class LLMRequest(BaseModel):
    """Unit of inference submitted to the low-concurrency scheduler and LLMProvider."""

    request_id: str
    priority: Priority
    system_prompt: str
    user_prompt: str
    max_tokens: int = Field(default=256, ge=1)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    episode_id: str | None = None
    source: EventSource | None = None
    channel_id: str | None = None
    estimated_prompt_tokens: int | None = Field(default=None, ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict)

    def estimate_prompt_tokens(self) -> int:
        """Return explicit token estimate or a fast deterministic heuristic (~3 chars/token)."""
        if self.estimated_prompt_tokens is not None:
            return self.estimated_prompt_tokens
        total_chars = len(self.system_prompt) + len(self.user_prompt)
        return max(1, (total_chars + 2) // 3)


class LLMChunk(BaseModel):
    """Single streaming token/text chunk yielded by an LLMProvider."""

    model_config = ConfigDict(frozen=True)

    request_id: str
    delta: str
    token_index: int = Field(ge=0)
    timestamp_ms: int = Field(ge=0)
    is_final: bool = False
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)


class LLMResult(BaseModel):
    """Completed (or degraded) inference result returned by PreemptivePool."""

    request_id: str
    content: str
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    ttft_ms: float = Field(default=0.0, ge=0.0)
    total_latency_ms: float = Field(default=0.0, ge=0.0)
    queue_wait_ms: float = Field(default=0.0, ge=0.0)
    preempted_count: int = Field(default=0, ge=0)
    coalesced_request_ids: list[str] = Field(default_factory=list)
    degraded: bool = False
    shed: bool = False
    provider_name: str = ""


class DecisionRecord(BaseModel):
    """Structured reminder decision produced for an EventEpisode."""

    episode_id: str
    action: ReminderAction
    urgency: int = Field(ge=1, le=5)
    title: str
    summary: str
    related_memory_ids: list[str] = Field(default_factory=list)
    reasoning: str = ""
    latency_ms: float = Field(default=0.0, ge=0.0)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)


class UserFeedback(BaseModel):
    """Explicit closed-loop feedback from the user on a delivered reminder."""

    model_config = ConfigDict(frozen=True)

    feedback_id: str
    episode_id: str
    timestamp_ms: int = Field(ge=0)
    kind: Literal["useful", "snooze", "suppress"]
    note: str = ""


class SlotEvent(BaseModel):
    """Structured scheduler telemetry event for latency metrics and Gantt visualization."""

    model_config = ConfigDict(frozen=True)

    timestamp_ms: int = Field(ge=0)
    kind: SlotEventKind
    request_id: str
    priority: Priority
    slot_id: int | None = None
    queue_depth: int = Field(default=0, ge=0)
    detail: str = ""
