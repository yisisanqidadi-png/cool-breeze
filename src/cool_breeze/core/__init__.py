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
    from cool_breeze.core.config import (
        LiveConfig,
        load_live_config,
        resolve_default_config_path,
    )
    from cool_breeze.core.rules import (
        DynamicRule,
        DynamicRuleStore,
        RuleAction,
        RuleActionType,
        RuleExecutionResult,
        RuleKind,
        extract_llm_rule_actions,
        parse_chat_rule_actions,
    )
    from cool_breeze.core.runtime import (
        CoolBreezeRuntime,
        ReplayConfig,
        ReplaySummary,
        build_llm_request_for_episode,
        load_jsonl_events,
        load_replay_config,
        run_replay_benchmark,
    )

_LAZY_CONFIG_EXPORTS = frozenset(
    {
        "LiveConfig",
        "load_live_config",
        "resolve_default_config_path",
    }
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
_LAZY_RULES_EXPORTS = frozenset(
    {
        "DynamicRule",
        "DynamicRuleStore",
        "RuleAction",
        "RuleActionType",
        "RuleExecutionResult",
        "RuleKind",
        "extract_llm_rule_actions",
        "parse_chat_rule_actions",
    }
)


def __getattr__(name: str) -> Any:
    if name in _LAZY_CONFIG_EXPORTS:
        from cool_breeze.core import config

        return getattr(config, name)
    if name in _LAZY_RUNTIME_EXPORTS:
        from cool_breeze.core import runtime

        return getattr(runtime, name)
    if name in _LAZY_RULES_EXPORTS:
        from cool_breeze.core import rules

        return getattr(rules, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BackpressurePolicy",
    "Clock",
    "CoolBreezeRuntime",
    "CooldownResult",
    "DecisionRecord",
    "DeferredAlert",
    "DynamicRule",
    "DynamicRuleStore",
    "EventBus",
    "EventBusStats",
    "EventEpisode",
    "EventSource",
    "FocusState",
    "GenericEventBus",
    "LLMChunk",
    "LLMRequest",
    "LLMResult",
    "LiveConfig",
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
    "RuleAction",
    "RuleActionType",
    "RuleExecutionResult",
    "RuleKind",
    "ScaledClock",
    "SlotEvent",
    "SlotEventKind",
    "Subscription",
    "UserFeedback",
    "WorkingMemoryProtocol",
    "build_llm_request_for_episode",
    "extract_llm_rule_actions",
    "load_jsonl_events",
    "load_live_config",
    "load_replay_config",
    "parse_chat_rule_actions",
    "resolve_default_config_path",
    "run_replay_benchmark",
]
