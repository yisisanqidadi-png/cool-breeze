"""L2 cross-source decision engine and structured reminder router."""

from __future__ import annotations

import asyncio
import json
import math
import re
from collections.abc import Callable
from typing import Any, TypeVar

from pydantic import BaseModel, Field

from cool_breeze.core.clock import Clock
from cool_breeze.core.memory_types import (
    CooldownResult,
    DeferredAlert,
    MemoryHit,
    PreferenceEngineProtocol,
    WorkingMemoryProtocol,
)
from cool_breeze.core.schemas import (
    DecisionRecord,
    EventEpisode,
    EventSource,
    FocusState,
    LLMRequest,
    LLMResult,
    Priority,
    ReminderAction,
)
from cool_breeze.scheduler.preemptive_pool import PreemptivePool

T = TypeVar("T")

L2_SYSTEM_PROMPT = (
    "Cool Breeze L2 triage. Reply ONLY JSON: "
    '{"action":"interrupt|defer_digest|silent_log","urgency":1-5,"title":"","summary":"","reasoning":""}. '
    "Judge ONLY [EVENT]: 5=live outage/immediate now-action, 3-4=later, 1-2=FYI/joke/past postmortem(never escalate from memory)."
)

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_TRUNCATION_SUFFIX = " ...[truncated]"
_TRUNCATION_PREFIX = "...[truncated] "
_DECISION_KEYS: frozenset[str] = frozenset({"action", "urgency", "title", "summary", "reasoning"})
_PRIMARY_DECISION_KEYS: frozenset[str] = frozenset({"action", "urgency"})

_ACTION_ALIASES: dict[str, ReminderAction] = {
    "interrupt": ReminderAction.INTERRUPT,
    "alert": ReminderAction.INTERRUPT,
    "notify": ReminderAction.INTERRUPT,
    "immediate": ReminderAction.INTERRUPT,
    "urgent": ReminderAction.INTERRUPT,
    "defer_digest": ReminderAction.DEFER_DIGEST,
    "defer": ReminderAction.DEFER_DIGEST,
    "digest": ReminderAction.DEFER_DIGEST,
    "later": ReminderAction.DEFER_DIGEST,
    "snooze": ReminderAction.DEFER_DIGEST,
    "silent_log": ReminderAction.SILENT_LOG,
    "silent": ReminderAction.SILENT_LOG,
    "log": ReminderAction.SILENT_LOG,
    "archive": ReminderAction.SILENT_LOG,
    "ignore": ReminderAction.SILENT_LOG,
    "suppress": ReminderAction.SILENT_LOG,
}

_PRIORITY_FALLBACK_URGENCY: dict[Priority, int] = {
    Priority.P0_FOREGROUND: 5,
    Priority.P1_URGENT: 4,
    Priority.P2_NORMAL: 3,
    Priority.P3_DIGEST: 2,
}


class L2Config(BaseModel):
    """Configuration for the L2 cross-source decision engine."""

    max_tokens: int = Field(default=256, ge=1)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_memory_hits: int = Field(default=4, ge=0)
    max_context_chars: int = Field(default=1800, ge=64)
    bg_sim_output_tokens: int = Field(default=64, ge=1)
    fg_sim_output_tokens: int = Field(default=48, ge=1)
    enable_cross_source_escalation_hint: bool = True


class L2Stats(BaseModel):
    """Operational counters tracked by `L2Decider`."""

    total_evaluated: int = 0
    interrupt_count: int = 0
    defer_digest_count: int = 0
    silent_log_count: int = 0
    cooldown_suppressed_count: int = 0
    cooldown_escalated_count: int = 0
    json_parse_fallbacks: int = 0
    degraded_count: int = 0
    deferred_flushed_count: int = 0


class L2Outcome(BaseModel):
    """Complete decision outcome returned by `L2Decider.decide`."""

    episode: EventEpisode
    decision: DecisionRecord
    raw_model_action: ReminderAction
    llm_result: LLMResult
    cooldown: CooldownResult | None = None
    topic_fingerprint: str
    deferred: DeferredAlert | None = None
    used_fallback: bool = False


def _truncate_text(text: str, limit: int) -> str:
    """Truncate `text` cleanly to at most `limit` characters."""
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    if limit <= len(_TRUNCATION_SUFFIX):
        return text[:limit]
    return text[: limit - len(_TRUNCATION_SUFFIX)].rstrip() + _TRUNCATION_SUFFIX


def _truncate_tail_preserving(text: str, limit: int) -> str:
    """Truncate `text` from the start to preserve the trailing urgent payload."""
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    if limit <= len(_TRUNCATION_PREFIX):
        return text[-limit:]
    return _TRUNCATION_PREFIX + text[-(limit - len(_TRUNCATION_PREFIX)) :].lstrip()


def _iter_json_dicts(text: str) -> list[tuple[int, dict[str, Any]]]:
    """Scan `text` for top-level JSON objects, skipping internals of valid decision dicts."""
    found: list[tuple[int, dict[str, Any]]] = []
    decoder = json.JSONDecoder()
    search_pos = 0
    while True:
        brace_idx = text.find("{", search_pos)
        if brace_idx == -1:
            break
        try:
            parsed, end_idx = decoder.raw_decode(text, brace_idx)
            if isinstance(parsed, dict):
                found.append((brace_idx, parsed))
                # Skip nested dicts inside an already-valid decision object so nested metadata
                # (e.g. "previous": {"action": "ignore"}) cannot override the outer decision.
                if parsed.keys() & _DECISION_KEYS:
                    search_pos = end_idx
                    continue
        except json.JSONDecodeError:
            pass
        search_pos = brace_idx + 1
    return found


_THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?(?:</think>|$)", re.IGNORECASE)


def _strip_think_blocks(raw_text: str) -> str:
    """Strip Qwen3/reasoning `<think>...</think>` blocks before JSON extraction."""
    if "<think>" not in raw_text.lower():
        return raw_text
    return _THINK_BLOCK_RE.sub("", raw_text).strip()


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Extract the best/last decision-bearing JSON object from raw model output.

    Scans both markdown code fences and the full text via `raw_decode`, ignoring
    unrelated metadata objects that contain none of `_DECISION_KEYS`.
    """
    text = _strip_think_blocks(raw_text).strip()
    if not text:
        return None

    candidates: list[tuple[int, dict[str, Any]]] = []
    seen_positions: set[int] = set()

    # 1. Scan markdown code fences first, recording global text offsets
    for match in _CODE_FENCE_RE.finditer(text):
        block = match.group(1)
        block_offset = match.start(1)
        for rel_pos, obj in _iter_json_dicts(block):
            abs_pos = block_offset + rel_pos
            if abs_pos not in seen_positions:
                seen_positions.add(abs_pos)
                candidates.append((abs_pos, obj))

    # 2. Scan the full text via raw_decode to capture unfenced and multi-object outputs
    for abs_pos, obj in _iter_json_dicts(text):
        if abs_pos not in seen_positions:
            seen_positions.add(abs_pos)
            candidates.append((abs_pos, obj))

    # Keep only dicts that contain at least one recognizable decision key
    decision_candidates = [
        (pos, obj) for pos, obj in candidates if obj.keys() & _DECISION_KEYS
    ]
    if not decision_candidates:
        return None

    # Prefer dicts with primary decision keys ('action'/'urgency'), breaking ties by latest position
    best_pos, best_obj = max(
        decision_candidates,
        key=lambda item: (
            1 if (item[1].keys() & _PRIMARY_DECISION_KEYS) else 0,
            len(item[1].keys() & _PRIMARY_DECISION_KEYS),
            item[0],
        ),
    )
    del best_pos
    return best_obj


def _default_action_for_urgency(urgency: int) -> ReminderAction:
    if urgency >= 4:
        return ReminderAction.INTERRUPT
    if urgency == 3:
        return ReminderAction.DEFER_DIGEST
    return ReminderAction.SILENT_LOG


def _default_urgency_for_action(action: ReminderAction) -> int:
    if action == ReminderAction.INTERRUPT:
        return 4
    if action == ReminderAction.DEFER_DIGEST:
        return 3
    return 2


def _normalize_action(value: Any) -> ReminderAction | None:
    if isinstance(value, ReminderAction):
        return value
    if not isinstance(value, str):
        return None
    norm = re.sub(r"[\s\-]+", "_", value.strip().lower())
    return _ACTION_ALIASES.get(norm)


def _parse_urgency(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return max(1, min(5, value))
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return max(1, min(5, int(round(value))))
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        try:
            return max(1, min(5, int(stripped)))
        except ValueError:
            pass
        try:
            parsed = float(stripped)
        except (ValueError, OverflowError):
            return None
        if not math.isfinite(parsed):
            return None
        return max(1, min(5, int(round(parsed))))
    return None


def _fallback_title(episode: EventEpisode) -> str:
    trigger = episode.metadata.get("trigger_text")
    if isinstance(trigger, str) and trigger.strip():
        first_trigger_line = next((ln.strip() for ln in trigger.splitlines() if ln.strip()), "")
        if first_trigger_line:
            return _truncate_text(first_trigger_line, 60)
    lines = [line.strip() for line in episode.merged_text.splitlines() if line.strip()]
    if lines:
        chosen = lines[-1] if episode.priority <= Priority.P1_URGENT else lines[0]
        return _truncate_text(chosen, 60)
    return f"[{episode.source.value}] {episode.channel_id}"


def _fallback_summary(episode: EventEpisode) -> str:
    trigger = episode.metadata.get("trigger_text")
    if isinstance(trigger, str) and trigger.strip():
        cleaned_trigger = " ".join(trigger.split())
        if cleaned_trigger:
            return _truncate_tail_preserving(cleaned_trigger, 200)
    cleaned = " ".join(episode.merged_text.split())
    if cleaned:
        if episode.priority <= Priority.P1_URGENT:
            return _truncate_tail_preserving(cleaned, 200)
        return _truncate_text(cleaned, 200)
    return f"Event from {episode.source.value}:{episode.channel_id} ({episode.raw_count} msgs)"


def parse_decision_json(
    raw_text: str,
    *,
    episode: EventEpisode,
) -> tuple[DecisionRecord, bool]:
    """Parse raw LLM output into a `DecisionRecord` with guaranteed fallback safety.

    Returns `(decision, used_fallback)` where `used_fallback` is `True` only when
    no valid JSON object could be recovered from `raw_text`.
    """
    payload = _extract_json_object(raw_text)
    if payload is None:
        fallback_urgency = _PRIORITY_FALLBACK_URGENCY.get(episode.priority, 3)
        fallback_action = _default_action_for_urgency(fallback_urgency)
        decision = DecisionRecord(
            episode_id=episode.episode_id,
            action=fallback_action,
            urgency=fallback_urgency,
            title=_fallback_title(episode),
            summary=_fallback_summary(episode),
            reasoning=(
                f"fallback_unparseable_json(priority={episode.priority.name})"
            ),
        )
        return decision, True

    parsed_action = _normalize_action(payload.get("action"))
    parsed_urgency = _parse_urgency(payload.get("urgency"))

    if parsed_urgency is None:
        if parsed_action is not None:
            urgency = _default_urgency_for_action(parsed_action)
        else:
            urgency = _PRIORITY_FALLBACK_URGENCY.get(episode.priority, 3)
    else:
        urgency = parsed_urgency

    action = parsed_action if parsed_action is not None else _default_action_for_urgency(urgency)

    raw_title = payload.get("title")
    title = (
        raw_title.strip()
        if isinstance(raw_title, str) and raw_title.strip()
        else _fallback_title(episode)
    )

    raw_summary = payload.get("summary")
    summary = (
        raw_summary.strip()
        if isinstance(raw_summary, str) and raw_summary.strip()
        else _fallback_summary(episode)
    )

    raw_reasoning = payload.get("reasoning")
    reasoning = (
        raw_reasoning.strip()
        if isinstance(raw_reasoning, str) and raw_reasoning.strip()
        else "Parsed from model JSON output."
    )

    decision = DecisionRecord(
        episode_id=episode.episode_id,
        action=action,
        urgency=urgency,
        title=title,
        summary=summary,
        reasoning=reasoning,
    )
    return decision, False


def _route_action_fallback(
    *,
    urgency: int,
    focus_state: FocusState,
    cooldown: CooldownResult | None = None,
    auto_suppressed: bool = False,
) -> ReminderAction:
    """Built-in Blueprint etiquette state machine when no `PreferenceEngine` is attached."""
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


class L2Decider:
    """Cross-source L2 inference decider, cooldown guard, and focus-etiquette router."""

    def __init__(
        self,
        pool: PreemptivePool,
        clock: Clock,
        config: L2Config | None = None,
        working_memory: WorkingMemoryProtocol | None = None,
        preference_engine: PreferenceEngineProtocol | None = None,
        focus_state_getter: Callable[[], FocusState] | None = None,
        offload_db: bool = False,
    ) -> None:
        self._pool = pool
        self._clock = clock
        self._config = config or L2Config()
        self._working_memory = working_memory
        self._preference_engine = preference_engine
        self._focus_state_getter = focus_state_getter
        self._offload_db = offload_db
        self._decision_lock = asyncio.Lock()
        self._stats = L2Stats()
        self._request_seq = 0

    @property
    def config(self) -> L2Config:
        return self._config

    @property
    def stats(self) -> L2Stats:
        """Return a snapshot copy of current L2 statistics."""
        return self._stats.model_copy()

    async def _db_call(
        self,
        owner: WorkingMemoryProtocol | PreferenceEngineProtocol,
        fn: Callable[..., T],
        *args: Any,
        **kwargs: Any,
    ) -> T:
        if self._offload_db:
            run = getattr(getattr(owner, "store", None), "run", None)
            if callable(run):
                return await run(fn, *args, **kwargs)
        return fn(*args, **kwargs)

    def build_request(
        self,
        episode: EventEpisode,
        *,
        focus_state: FocusState,
        related_hits: list[MemoryHit] | None = None,
    ) -> LLMRequest:
        """Build a bounded, cross-source-aware `LLMRequest` for `episode`."""
        self._request_seq += 1
        raw_hits = (
            list(related_hits)
            if related_hits and self._config.max_memory_hits > 0
            else []
        )
        # Filter out urgency=1 pure-noise entries; cap same-source-only memory to 1 hit to stay compact.
        filtered_hits = [
            h
            for h in raw_hits
            if h.urgency >= 2 and (h.is_cross_source or h.urgency >= 3 or h.relevance_score >= 0.35)
        ]
        has_cross_source = any(hit.is_cross_source for hit in filtered_hits)
        effective_cap = self._config.max_memory_hits if has_cross_source else min(1, self._config.max_memory_hits)
        hits = filtered_hits[:effective_cap]

        max_chars = self._config.max_context_chars
        bounded_channel = _truncate_text(episode.channel_id, 36)
        raw_header = (
            f"[CTX] focus_state={focus_state.value} "
            f"{episode.source.value}:{bounded_channel} n={episode.raw_count} "
            f"l1={episode.l1_score:.2f} {episode.priority.name}"
        )

        # Always reserve at least half the budget (min 24 chars) for the current event payload
        # so tight `max_context_chars` or huge channel IDs never discard `[EVENT]`.
        min_event_section = max(24, max_chars // 2)
        if max_chars <= min_event_section + len("\n\n[EVENT]\n") + 16:
            header = ""
            event_prefix = "[EVENT]\n"
        else:
            event_prefix = "\n\n[EVENT]\n"
            max_header_chars = max(0, max_chars - min_event_section - len(event_prefix))
            header = (
                raw_header
                if len(raw_header) <= max_header_chars
                else _truncate_text(raw_header, max_header_chars)
            )

        remaining_after_header = max(0, max_chars - len(header) - len(event_prefix))

        # Split event text into older buffered lines + tail trigger so the urgent
        # triggering message is ALWAYS reserved first before prior context or memory.
        # Escape structural prompt markers inside untrusted event text to prevent delimiter smuggling.
        def _escape_markers(raw_s: str) -> str:
            return (
                raw_s.replace("[EVENT]", "(EVENT)")
                .replace("[CTX]", "(CTX)")
                .replace("[CROSS-SOURCE MEMORY]", "(CROSS-SOURCE MEMORY)")
            )

        raw_event_text = _escape_markers(episode.merged_text.strip())
        non_empty_lines = [ln.strip() for ln in raw_event_text.splitlines() if ln.strip()]
        meta_trigger = episode.metadata.get("trigger_text")
        trigger_str = (
            _escape_markers(meta_trigger.strip())
            if isinstance(meta_trigger, str) and meta_trigger.strip()
            else ""
        )

        prior_text = ""
        tail_text = ""
        if trigger_str:
            if (
                non_empty_lines
                and trigger_str in non_empty_lines[-1]
                and len(non_empty_lines[-1]) <= remaining_after_header
            ):
                tail_text = non_empty_lines[-1]
                prior_text = "\n".join(non_empty_lines[:-1])
            else:
                tail_text = trigger_str
                if raw_event_text and raw_event_text != trigger_str:
                    prior_text = raw_event_text
        elif len(non_empty_lines) >= 2:
            tail_text = non_empty_lines[-1]
            prior_text = "\n".join(non_empty_lines[:-1])
        elif len(non_empty_lines) == 1:
            tail_text = non_empty_lines[0]

        preserved_tail = (
            tail_text
            if len(tail_text) <= remaining_after_header
            else _truncate_tail_preserving(tail_text, remaining_after_header)
        )
        remaining_optional = max(0, remaining_after_header - len(preserved_tail))

        memory_section = ""
        if hits and remaining_optional > 0:
            mem_lines = [
                "[CROSS-SOURCE MEMORY]"
                + (" Cross-source correlation detected" if has_cross_source else "")
            ]
            for hit in hits:
                scope_tag = "XSRC" if hit.is_cross_source else "same"
                entity_tag = f" e={','.join(hit.entities[:2])}" if hit.entities else ""
                summary_text = _truncate_text(" ".join(hit.summary.split()), 64)
                mem_lines.append(
                    f"- [{scope_tag}] {hit.episode_id} {hit.source.value}:{hit.channel_id} "
                    f"(u={hit.urgency}{entity_tag}): {summary_text}"
                )
            raw_memory = "\n".join(mem_lines)
            usable_for_mem = max(0, remaining_optional - 2)
            mem_budget = int(usable_for_mem * 0.45) if prior_text else usable_for_mem
            min_useful_mem = len("[CROSS-SOURCE MEMORY]") + 8
            if mem_budget >= min_useful_mem:
                memory_section = "\n\n" + _truncate_text(raw_memory, mem_budget)

        remaining_for_prior = max(0, remaining_optional - len(memory_section))
        if prior_text and remaining_for_prior > 0:
            if not preserved_tail:
                bounded_event_text = _truncate_text(prior_text, remaining_for_prior)
            elif len(prior_text) + 1 <= remaining_for_prior:
                bounded_event_text = f"{prior_text}\n{preserved_tail}"
            else:
                prior_budget = remaining_for_prior - 1
                if prior_budget > len(_TRUNCATION_SUFFIX) + 12:
                    bounded_prior = _truncate_text(prior_text, prior_budget)
                    bounded_event_text = f"{bounded_prior}\n{preserved_tail}"
                else:
                    bounded_event_text = preserved_tail
        else:
            bounded_event_text = preserved_tail

        user_prompt = f"{header}{memory_section}{event_prefix}{bounded_event_text}"
        if len(user_prompt) > max_chars:
            user_prompt = _truncate_tail_preserving(user_prompt, max_chars)

        is_foreground = (
            episode.priority == Priority.P0_FOREGROUND
            or episode.source == EventSource.FOREGROUND_CHAT
        )
        sim_output_tokens = (
            self._config.fg_sim_output_tokens
            if is_foreground
            else self._config.bg_sim_output_tokens
        )

        has_sensitive_memory = bool(memory_section) and any(
            hit.privacy_sensitive for hit in hits
        )
        return LLMRequest(
            request_id=f"l2-{episode.episode_id}-{self._request_seq}",
            priority=episode.priority,
            system_prompt=L2_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            max_tokens=self._config.max_tokens,
            temperature=self._config.temperature,
            episode_id=episode.episode_id,
            source=episode.source,
            channel_id=episode.channel_id,
            metadata={
                "focus_state": focus_state.value,
                "l1_score": episode.l1_score,
                "has_cross_source_memory": has_cross_source,
                "sim_output_tokens": sim_output_tokens,
                "allow_coalesce": False,
                "privacy_sensitive": (
                    bool(episode.metadata.get("privacy_sensitive", False))
                    or has_sensitive_memory
                ),
            },
        )

    async def decide(
        self,
        episode: EventEpisode,
        *,
        focus_state: FocusState,
        related_hits: list[MemoryHit] | None = None,
        topic_fingerprint: str | None = None,
        focus_state_getter: Callable[[], FocusState] | None = None,
    ) -> L2Outcome:
        """Run L2 LLM triage, apply cross-source escalation, cooldown, and focus routing."""
        now_ms = self._clock.now_ms()

        if related_hits is not None:
            hits = (
                list(related_hits[: self._config.max_memory_hits])
                if self._config.max_memory_hits > 0
                else []
            )
        elif self._working_memory is not None and self._config.max_memory_hits > 0:
            hits = list(
                await self._db_call(
                    self._working_memory,
                    self._working_memory.retrieve_related,
                    episode,
                    now_ms=now_ms,
                    limit=self._config.max_memory_hits,
                )
            )
        else:
            hits = []

        if topic_fingerprint:
            topic_fp = topic_fingerprint
        elif self._working_memory is not None:
            topic_fp = self._working_memory.topic_fingerprint(episode)
        else:
            topic_fp = f"{episode.source.value}:{episode.channel_id}"

        request = self.build_request(
            episode,
            focus_state=focus_state,
            related_hits=hits,
        )
        llm_result = await self._pool.submit(request)
        # A second decision must not pass the same cooldown check while the
        # first awaits record_alert_sent. Keep retrieval and inference concurrent.
        async with self._decision_lock:
            return await self._finalize(
                episode, request, llm_result, hits, topic_fp, focus_state, focus_state_getter
            )

    async def _finalize(
        self,
        episode: EventEpisode,
        request: LLMRequest,
        llm_result: LLMResult,
        hits: list[MemoryHit],
        topic_fp: str,
        focus_state: FocusState,
        focus_state_getter: Callable[[], FocusState] | None,
    ) -> L2Outcome:
        now_ms = self._clock.now_ms()

        parsed_decision, used_fallback = parse_decision_json(
            llm_result.content,
            episode=episode,
        )
        raw_model_action = parsed_decision.action

        self._stats.total_evaluated += 1
        if used_fallback:
            self._stats.json_parse_fallbacks += 1
        if llm_result.degraded:
            self._stats.degraded_count += 1

        urgency = parsed_decision.urgency
        reasoning = parsed_decision.reasoning

        ep_entities: set[str] = set()
        if self._working_memory is not None:
            ep_entities = {
                e.strip().lower()
                for e in self._working_memory.extract_entities(
                    episode.merged_text,
                    episode.metadata,
                )
                if e.strip()
            }
        ep_text_folded = episode.merged_text.casefold()

        def _entity_matches_text(ent: str) -> bool:
            if any(ch.isascii() and (ch.isalnum() or ch == "_") for ch in ent):
                return (
                    re.search(
                        rf"(?<![a-z0-9_]){re.escape(ent)}(?![a-z0-9_])",
                        ep_text_folded,
                    )
                    is not None
                )
            return len(ent) >= 2 and ent in ep_text_folded

        def _is_causally_linked(hit: MemoryHit) -> bool:
            if not hit.is_cross_source or hit.urgency < 3:
                return False
            hit_entities = {e.strip().lower() for e in hit.entities if e.strip()}
            if not hit_entities:
                # Require positive entity evidence so ordinary lexical matches cannot escalate.
                return False
            if ep_entities:
                return bool(ep_entities & hit_entities)
            return any(_entity_matches_text(ent) for ent in hit_entities)

        cross_source_high_hits = [hit for hit in hits if _is_causally_linked(hit)]
        if (
            self._config.enable_cross_source_escalation_hint
            and cross_source_high_hits
            and 3 <= urgency < 5
        ):
            distinct_ext_sources = {hit.source for hit in cross_source_high_hits}
            max_hit_urgency = max(hit.urgency for hit in cross_source_high_hits)
            if len(distinct_ext_sources) >= 2 and max_hit_urgency >= 4:
                urgency = min(5, urgency + 2)
                reasoning = f"{reasoning} [multi-source causal escalation +2]".strip()
            else:
                urgency = min(5, urgency + 1)
                reasoning = f"{reasoning} [cross-source escalation +1]".strip()

        cooldown: CooldownResult | None = None
        if self._working_memory is not None:
            cooldown = await self._db_call(
                self._working_memory,
                self._working_memory.check_cooldown,
                topic_fp,
                urgency=urgency,
                now_ms=now_ms,
            )
            if cooldown.suppressed:
                self._stats.cooldown_suppressed_count += 1
            if cooldown.escalated:
                self._stats.cooldown_escalated_count += 1

        auto_suppressed = False
        if self._preference_engine is not None:
            signal = await self._db_call(
                self._preference_engine,
                self._preference_engine.get_signal,
                episode.source,
                episode.channel_id,
                topic_fp,
            )
            auto_suppressed = signal.auto_suppressed

        if llm_result.shed:
            # Budget-shed P3 episodes: when PreferenceEngine is attached, preserve as DEFER_DIGEST
            # (subject to cooldown/suppression) with a real episode summary; otherwise fall back to
            # SILENT_LOG. Never pollute WorkingMemory with placeholder text.
            if (
                self._preference_engine is None
                or (cooldown is not None and cooldown.suppressed)
                or auto_suppressed
            ):
                final_action = ReminderAction.SILENT_LOG
            else:
                final_action = ReminderAction.DEFER_DIGEST
            final_decision = DecisionRecord(
                episode_id=episode.episode_id,
                action=final_action,
                urgency=max(2, min(3, urgency)),
                title=_fallback_title(episode),
                summary=_fallback_summary(episode),
                related_memory_ids=list(dict.fromkeys(hit.episode_id for hit in hits)),
                reasoning="Budget backpressure shed; preserved as deferred digest without polluting working memory.",
                latency_ms=llm_result.total_latency_ms,
                prompt_tokens=llm_result.prompt_tokens,
                completion_tokens=llm_result.completion_tokens,
            )
            deferred: DeferredAlert | None = None
            if final_action == ReminderAction.DEFER_DIGEST and self._preference_engine is not None:
                deferred = await self._db_call(
                    self._preference_engine,
                    self._preference_engine.enqueue_deferred,
                    final_decision,
                    source=episode.source,
                    channel_id=episode.channel_id,
                    topic_key=topic_fp,
                    now_ms=now_ms,
                )
            if final_action == ReminderAction.DEFER_DIGEST:
                self._stats.defer_digest_count += 1
            else:
                self._stats.silent_log_count += 1
            return L2Outcome(
                episode=episode,
                decision=final_decision,
                raw_model_action=raw_model_action,
                llm_result=llm_result,
                cooldown=cooldown,
                topic_fingerprint=topic_fp,
                deferred=deferred,
                used_fallback=used_fallback,
            )

        if self._working_memory is not None:
            effective_private = bool(request.metadata.get("privacy_sensitive", False))
            recorded_episode = (
                episode.model_copy(
                    update={"metadata": {**episode.metadata, "privacy_sensitive": True}}
                )
                if effective_private
                and not bool(episode.metadata.get("privacy_sensitive", False))
                else episode
            )
            await self._db_call(
                self._working_memory,
                self._working_memory.record_episode,
                recorded_episode,
                summary=parsed_decision.summary,
                urgency=urgency,
                now_ms=now_ms,
            )

        # Re-read focus after asynchronous DB work, immediately before routing.
        getter = (
            focus_state_getter
            if focus_state_getter is not None
            else self._focus_state_getter
        )
        effective_focus = getter() if getter is not None else focus_state
        if self._preference_engine is not None:
            final_action = self._preference_engine.route_action(
                urgency=urgency,
                focus_state=effective_focus,
                cooldown=cooldown,
                auto_suppressed=auto_suppressed,
            )
        else:
            final_action = _route_action_fallback(
                urgency=urgency,
                focus_state=effective_focus,
                cooldown=cooldown,
                auto_suppressed=False,
            )

        related_ids = list(dict.fromkeys(hit.episode_id for hit in hits))
        final_decision = DecisionRecord(
            episode_id=episode.episode_id,
            action=final_action,
            urgency=urgency,
            title=parsed_decision.title,
            summary=parsed_decision.summary,
            related_memory_ids=related_ids,
            reasoning=reasoning,
            latency_ms=llm_result.total_latency_ms,
            prompt_tokens=llm_result.prompt_tokens,
            completion_tokens=llm_result.completion_tokens,
        )

        if self._working_memory is not None and final_action == ReminderAction.INTERRUPT:
            await self._db_call(
                self._working_memory,
                self._working_memory.record_alert_sent,
                topic_fp,
                episode_id=episode.episode_id,
                urgency=final_decision.urgency,
                now_ms=now_ms,
            )

        deferred: DeferredAlert | None = None
        if final_action == ReminderAction.DEFER_DIGEST and self._preference_engine is not None:
            deferred = await self._db_call(
                self._preference_engine,
                self._preference_engine.enqueue_deferred,
                final_decision,
                source=episode.source,
                channel_id=episode.channel_id,
                topic_key=topic_fp,
                now_ms=now_ms,
            )

        if final_action == ReminderAction.INTERRUPT:
            self._stats.interrupt_count += 1
        elif final_action == ReminderAction.DEFER_DIGEST:
            self._stats.defer_digest_count += 1
        else:
            self._stats.silent_log_count += 1

        return L2Outcome(
            episode=episode,
            decision=final_decision,
            raw_model_action=raw_model_action,
            llm_result=llm_result,
            cooldown=cooldown,
            topic_fingerprint=topic_fp,
            deferred=deferred,
            used_fallback=used_fallback,
        )

    def flush_deferred_on_focus_change(
        self,
        new_focus: FocusState,
        *,
        now_ms: int | None = None,
    ) -> list[DeferredAlert]:
        """Flush all deferred alerts when transitioning back into `FocusState.IDLE`."""
        if new_focus != FocusState.IDLE or self._preference_engine is None:
            return []
        ts_ms = self._clock.now_ms() if now_ms is None else now_ms
        flushed = list(self._preference_engine.flush_deferred(now_ms=ts_ms, force=True))
        self._stats.deferred_flushed_count += len(flushed)
        return flushed

    def flush_aged_deferred(
        self,
        now_ms: int | None = None,
        *,
        max_age_ms: int | None = None,
    ) -> list[DeferredAlert]:
        """Flush deferred alerts that have exceeded their maximum deferral age."""
        if self._preference_engine is None:
            return []
        ts_ms = self._clock.now_ms() if now_ms is None else now_ms
        if max_age_ms is None:
            flushed = list(self._preference_engine.flush_deferred(now_ms=ts_ms, force=False))
        else:
            flushed = list(
                self._preference_engine.flush_deferred(
                    now_ms=ts_ms,
                    max_age_ms=max_age_ms,
                    force=False,
                )
            )
        self._stats.deferred_flushed_count += len(flushed)
        return flushed

    def record_deferred_rollback(self, count: int) -> None:
        """Decrement flushed counter when downstream delivery fails and claims are restored."""
        if count > 0:
            self._stats.deferred_flushed_count = max(
                0,
                self._stats.deferred_flushed_count - count,
            )
