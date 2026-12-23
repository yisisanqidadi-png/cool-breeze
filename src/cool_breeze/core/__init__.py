"""Core frozen contracts, virtual/real clocks, and event bus exports.

Note: `CoolBreezeRuntime` and replay helpers live in `cool_breeze.core.runtime`
and are exposed lazily via `__getattr__` so importing `cool_breeze.scheduler`,
`cool_breeze.funnel`, or `cool_breeze.llm` in a fresh interpreter never triggers
circular imports.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from cool_breeze.core.bus import (
    BackpressurePolicy,
    EventBus,
    EventBusStats,
    GenericEventBus,
    Subscription,
)
from cool_breeze.core.clock import Clock, ManualClock, RealClock, ScaledClock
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
    LLMResult,
    Priority,
    RawEvent,
    ReminderAction,
    SlotEvent,
    SlotEventKind,
    UserFeedback,
)

if TYPE_CHECKING:
    from cool_breeze.core.runtime import (
        CoolBreezeRuntime,
        ReplayConfig,
        ReplaySummary,
        build_llm_request_for_episode,
        load_jsonl_events,
        load_replay_config,
        run_replay_benchmark,
    )

_LAZY_RUNTIME_EXPORTS = frozenset(
    {
        "CoolBreezeRuntime",
        "ReplayConfig",
        "ReplaySummary",
        "build_llm_request_for_episode",
        "load_jsonl_events",
        "load_replay_config",
        "run_replay_benchmark",
    }
)


def __getattr__(name: str) -> Any:
    if name in _LAZY_RUNTIME_EXPORTS:
        from cool_breeze.core import runtime

        return getattr(runtime, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BackpressurePolicy",
    "Clock",
    "CoolBreezeRuntime",
    "CooldownResult",
    "DecisionRecord",
    "DeferredAlert",
    "EventBus",
    "EventBusStats",
    "EventEpisode",
    "EventSource",
    "FocusState",
    "GenericEventBus",
    "LLMChunk",
    "LLMRequest",
    "LLMResult",
    "ManualClock",
    "MemoryHit",
    "PreferenceEngineProtocol",
    "PreferenceSignal",
    "Priority",
    "RawEvent",
    "RealClock",
    "ReminderAction",
    "ReplayConfig",
    "ReplaySummary",
    "ScaledClock",
    "SlotEvent",
    "SlotEventKind",
    "Subscription",
    "UserFeedback",
    "WorkingMemoryProtocol",
    "build_llm_request_for_episode",
    "load_jsonl_events",
    "load_replay_config",
    "run_replay_benchmark",
]
