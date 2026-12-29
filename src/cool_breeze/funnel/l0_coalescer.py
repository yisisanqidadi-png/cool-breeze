"""L0 pure-CPU, zero-token deterministic preprocessor and window coalescer."""

from __future__ import annotations

import asyncio
import contextlib
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field, computed_field

from cool_breeze.core.bus import BackpressurePolicy, EventBus
from cool_breeze.core.clock import Clock, RealClock
from cool_breeze.core.schemas import EventEpisode, EventSource, FocusState, Priority, RawEvent

if TYPE_CHECKING:
    from cool_breeze.core.rules import DynamicRuleStore

DEFAULT_URGENT_KEYWORDS: list[str] = [
    "@我",
    "紧急",
    "告警",
    "宕机",
    "线上故障",
    "P0",
    "生产故障",
    "CI失败",
    "build failed",
    "outage",
    "urgent",
    "ASAP",
    "deadline",
]

DEFAULT_URGENT_NEGATION_KEYWORDS: list[str] = [
    "演练",
    "压测",
    "不用管",
    "误报",
    "忽略",
    "非紧急",
    "非阻塞",
    "non-blocking",
    "false alarm",
    "not urgent",
    "drill",
    "test alert",
]

DEFAULT_NOISE_PATTERNS: list[str] = [
    # Empty or whitespace-only messages
    r"^\s*$",
    # Pure emoji / pictographs / reaction punctuation (no letters, digits, or CJK)
    r"^[\s\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0000FE00-\U0000FE0F\U0000200D\U0001F1E6-\U0001F1FF!?.,~…·\-_=+！？。，～]+$",
    # "+1" reactions
    r"^\+\s*1+[!！。\s]*$",
    # Low-information Chinese/English acknowledgements
    r"^(?:收到|好的|好哒|好滴|好嘞|明白|了解|知道了|嗯+|哦+|噢+|ok+|okay|roger|copy|ack|got\s*it|noted|thx|thanks|谢谢|感谢|辛苦了)[!！。.~～\s]*$",
    # Laughter / filler noise
    r"^(?:哈+|呵+|嘻+|嘿+|笑死|lol+|lmao+|haha+|hehe+|233+|666+)[!！。.~～\s]*$",
    # Standalone heartbeat / keepalive pings with optional status or numeric tokens only
    r"^\[?(?:heartbeat|ping|pong|keepalive|healthcheck)\]?(?:[\s:_-]+(?:ok|alive|healthy|pass|passed|pong|ping|\d+(?:\.\d+)?(?:ms|s)?|#?\d+))*[!！。.\s]*$",
    # Editor / temp-file churn (.swp, .swo, ~tmp, ~$, .tmp, .DS_Store)
    r"(?:^|[\s/\\])(?:~tmp|~\$|\.#)[^\s]*",
    r"(?:\.sw[opn]|\.tmp|\.bak|\.crdownload|\.part|\.DS_Store)(?:\b|$|\s)",
]

_WHITESPACE_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"""[.,!?;:'"()\[\]{}~`\-_/\\|，。！？；：、（）【】《》“”‘’…·]""")


_STRIP_META_KEYS = frozenset(
    {
        "raw_audio",
        "audio_bytes",
        "pcm_bytes",
        "raw_frame",
        "image_bytes",
        "frame_bytes",
        "screenshot_bytes",
        "raw_window_title",
        "window_title",
        "urgent_reason",
        "fast_track_reason",
        "trigger_event_id",
        "trigger_timestamp_ms",
        "trigger_text",
        "trigger_sender",
        "trigger_metadata",
        "event_entries",
        "senders",
        "_caller_event_id",
    }
)


def _sanitize_event_metadata(meta: dict[str, Any], source: EventSource) -> dict[str, Any]:
    """Remove raw payloads and caller-supplied internal fields at every episode boundary."""
    clean = {k: v for k, v in meta.items() if str(k).strip().lower() not in _STRIP_META_KEYS}
    if meta.get("privacy_sensitive") or (
        source in (EventSource.AUDIO_VOICE, EventSource.CAMERA_VISION)
        and meta.get("privacy_sensitive") is not False
    ):
        clean["privacy_sensitive"] = True
    return clean


class L0Config(BaseModel):
    """Configuration for the L0 deterministic filter, deduplicator, and coalescer."""

    window_idle_ms: int = Field(default=12_000, ge=1)
    window_max_ms: int = Field(default=30_000, ge=1)
    # Optional extended coalescing window applied during DEEP_WORK / IN_MEETING
    # to batch non-urgent routine updates ("不急的攒着汇总"); urgent/VIP events still fast-track at 0ms.
    busy_window_idle_ms: int | None = Field(default=None, ge=1)
    busy_window_max_ms: int | None = Field(default=None, ge=1)
    window_max_events: int = Field(default=20, ge=1)
    dedup_ttl_ms: int = Field(default=60_000, ge=0)
    urgent_keywords: list[str] = Field(default_factory=lambda: list(DEFAULT_URGENT_KEYWORDS))
    urgent_negation_keywords: list[str] = Field(
        default_factory=lambda: list(DEFAULT_URGENT_NEGATION_KEYWORDS)
    )
    vip_senders: list[str] = Field(default_factory=list)
    noise_patterns: list[str] = Field(default_factory=lambda: list(DEFAULT_NOISE_PATTERNS))
    calendar_urgent_lead_ms: int = Field(default=900_000, ge=0)
    episode_id_prefix: str = Field(default="ep", min_length=1)


class L0Stats(BaseModel):
    """Cumulative L0 processing and signal compression statistics."""

    total_in: int = 0
    dropped_noise: int = 0
    dropped_duplicates: int = 0
    dropped_by_rule: int = 0
    focus_updates: int = 0
    episodes_emitted: int = 0
    fast_tracked_episodes: int = 0

    @computed_field  # type: ignore[prop-decorator]
    @property
    def compression_ratio(self) -> float:
        """Ratio of total incoming raw events to emitted episodes."""
        return self.total_in / max(1, self.episodes_emitted)


@dataclass(slots=True)
class _ChannelBucket:
    """In-flight coalescing window for a single `(source, channel_id)` stream."""

    source: EventSource
    channel_id: str
    window_start_ms: int
    window_end_ms: int
    last_event_ms: int
    events: list[RawEvent] = field(default_factory=list)

    def add(self, event: RawEvent) -> None:
        self.events.append(event)
        if event.timestamp_ms < self.window_start_ms:
            self.window_start_ms = event.timestamp_ms
        if event.timestamp_ms > self.window_end_ms:
            self.window_end_ms = event.timestamp_ms
        if event.timestamp_ms > self.last_event_ms:
            self.last_event_ms = event.timestamp_ms

    def due_ms(self, window_idle_ms: int, window_max_ms: int) -> int:
        return min(
            self.last_event_ms + window_idle_ms,
            self.window_start_ms + window_max_ms,
        )


def _normalize_for_dedup(content: str) -> str:
    """Normalize text for duplicate suppression (case, whitespace, punctuation)."""
    lowered = _WHITESPACE_RE.sub(" ", content).strip().lower()
    stripped = _WHITESPACE_RE.sub(" ", _PUNCT_RE.sub("", lowered)).strip()
    return stripped if stripped else lowered


def _format_hms(timestamp_ms: int) -> str:
    """Format millisecond timestamp deterministically in UTC as HH:MM:SS."""
    dt = datetime.fromtimestamp(timestamp_ms / 1000.0, tz=UTC)
    return dt.strftime("%H:%M:%S")


def _format_merged_text(events: list[RawEvent]) -> str:
    """Format events into compact lines, collapsing consecutive identical messages."""
    lines: list[str] = []
    prev_key: tuple[str, str] | None = None
    prev_ts_str = ""
    prev_sender = ""
    prev_clean = ""
    repeat_count = 0

    def _flush_prev() -> None:
        if prev_key is None:
            return
        suffix = f" (x{repeat_count})" if repeat_count > 1 else ""
        lines.append(f"[{prev_ts_str} | {prev_sender}] {prev_clean}{suffix}")

    for event in events:
        clean = _WHITESPACE_RE.sub(" ", event.content).strip()
        key = (event.sender, clean)
        if key == prev_key:
            repeat_count += 1
        else:
            _flush_prev()
            prev_key = key
            prev_ts_str = _format_hms(event.timestamp_ms)
            prev_sender = event.sender
            prev_clean = clean
            repeat_count = 1

    _flush_prev()
    return "\n".join(lines)


def _parse_focus_state(event: RawEvent) -> FocusState:
    """Extract a `FocusState` from event metadata or content, defaulting to IDLE."""
    candidates: list[Any] = [
        event.metadata.get("focus_state"),
        event.metadata.get("state"),
        event.content,
    ]
    for candidate in candidates:
        if isinstance(candidate, FocusState):
            return candidate
        if isinstance(candidate, str):
            norm = candidate.strip().lower()
            try:
                return FocusState(norm)
            except ValueError:
                for member in FocusState:
                    if member.value in norm:
                        return member
    return FocusState.IDLE


class L0Coalescer:
    """Pure-CPU, 0-token L0 signal filter, deduplicator, fast-tracker, and coalescer."""

    def __init__(
        self,
        config: L0Config | None = None,
        clock: Clock | None = None,
        on_focus_change: Callable[[FocusState, RawEvent], None] | None = None,
        early_urgent_check: Callable[[RawEvent], bool] | None = None,
        rule_store: DynamicRuleStore | None = None,
    ) -> None:
        self._config = config or L0Config()
        self._clock: Clock = clock or RealClock()
        self._on_focus_change = on_focus_change
        self._early_urgent_check = early_urgent_check
        self._rule_store = rule_store

        self._compiled_noise: list[re.Pattern[str]] = [
            re.compile(pattern, re.IGNORECASE) for pattern in self._config.noise_patterns
        ]
        self._urgent_keywords_lower: list[str] = [
            kw.lower() for kw in self._config.urgent_keywords if kw
        ]
        self._urgent_negation_lower: list[str] = [
            kw.lower() for kw in self._config.urgent_negation_keywords if kw
        ]
        self._vip_senders_lower: set[str] = {
            sender.strip().lower() for sender in self._config.vip_senders if sender.strip()
        }

        self._buckets: dict[tuple[EventSource, str], _ChannelBucket] = {}
        self._dedup_cache: dict[tuple[EventSource, str, str, str, bool], int] = {}
        self._episode_seq = 0
        self._current_focus_state = FocusState.IDLE
        self._stats = L0Stats()

    @property
    def config(self) -> L0Config:
        return self._config

    @property
    def clock(self) -> Clock:
        return self._clock

    @property
    def current_focus_state(self) -> FocusState:
        return self._current_focus_state

    @property
    def stats(self) -> L0Stats:
        """Return a snapshot copy of current L0 statistics."""
        return self._stats.model_copy()

    @property
    def pending_bucket_count(self) -> int:
        return len(self._buckets)

    @property
    def pending_event_count(self) -> int:
        return sum(len(bucket.events) for bucket in self._buckets.values())

    def _effective_window_ms(self) -> tuple[int, int]:
        """Return `(window_idle_ms, window_max_ms)` adapted to the active focus state."""
        if self._current_focus_state in (FocusState.DEEP_WORK, FocusState.IN_MEETING):
            idle_ms = self._config.busy_window_idle_ms or self._config.window_idle_ms
            max_ms = self._config.busy_window_max_ms or self._config.window_max_ms
            return idle_ms, max_ms
        return self._config.window_idle_ms, self._config.window_max_ms

    def _is_vip(self, sender: str) -> bool:
        return sender.strip().lower() in self._vip_senders_lower

    def _is_noise(self, event: RawEvent) -> bool:
        if (
            self._is_vip(event.sender)
            or event.metadata.get("mention_me") is True
            or event.metadata.get("urgent") is True
        ):
            return False

        stripped = event.content.strip()
        if not stripped:
            return True

        for pattern in self._compiled_noise:
            if pattern.search(stripped):
                return True

        # Also inspect workspace file path metadata for temp-file churn.
        for key in ("path", "file_path", "filename"):
            raw_path = event.metadata.get(key)
            if isinstance(raw_path, str) and raw_path.strip():
                for pattern in self._compiled_noise:
                    if pattern.search(raw_path):
                        return True

        return False

    def _is_duplicate(self, event: RawEvent, *, is_urgent: bool) -> bool:
        ttl_ms = self._config.dedup_ttl_ms
        if ttl_ms <= 0:
            return False

        now_ts = event.timestamp_ms
        # Opportunistically evict expired entries when the cache grows large.
        if len(self._dedup_cache) > 4096:
            expired = [k for k, ts in self._dedup_cache.items() if (now_ts - ts) >= ttl_ms]
            for k in expired:
                del self._dedup_cache[k]
            while len(self._dedup_cache) > 8192:
                self._dedup_cache.pop(next(iter(self._dedup_cache)))

        dedup_key = (
            event.source,
            event.channel_id,
            event.sender,
            _normalize_for_dedup(event.content),
            is_urgent,
        )
        prev_ts = self._dedup_cache.get(dedup_key)
        if prev_ts is not None and 0 <= (now_ts - prev_ts) < ttl_ms:
            return True

        self._dedup_cache[dedup_key] = now_ts
        return False

    def _urgent_reason(self, event: RawEvent) -> str | None:
        if event.metadata.get("mention_me") is True:
            return "mention_me"
        if event.metadata.get("urgent") is True:
            return "urgent_metadata"
        if self._is_vip(event.sender):
            return "vip_sender"

        lowered_content = event.content.lower()
        if not any(neg in lowered_content for neg in self._urgent_negation_lower):
            for kw in self._urgent_keywords_lower:
                if kw in lowered_content:
                    return f"keyword:{kw}"

        if event.source == EventSource.CALENDAR:
            starts_in_ms = event.metadata.get("starts_in_ms")
            if starts_in_ms is not None:
                try:
                    if int(starts_in_ms) <= self._config.calendar_urgent_lead_ms:
                        return "calendar_urgent_lead"
                except (TypeError, ValueError):
                    pass

        return None

    def _build_episode(
        self,
        events: list[RawEvent],
        *,
        priority: Priority,
        fast_tracked: bool,
        fast_track_reason: str | None = None,
        extra_metadata: dict[str, Any] | None = None,
    ) -> EventEpisode:
        self._episode_seq += 1
        first = events[0]
        window_start_ms = min(ev.timestamp_ms for ev in events)
        window_end_ms = max(ev.timestamp_ms for ev in events)

        merged_metadata: dict[str, Any] = {}
        senders: list[str] = []
        seen_senders: set[str] = set()
        entries: list[dict[str, Any]] = []
        any_private = False
        for ev in events:
            clean = _sanitize_event_metadata(ev.metadata, ev.source)
            merged_metadata.update(clean)
            any_private |= clean.get("privacy_sensitive") is True
            if len(events) > 1:
                entries.append(
                    {
                        "event_id": ev.event_id,
                        "text": ev.content,
                        "sender": ev.sender,
                        "timestamp_ms": ev.timestamp_ms,
                        "metadata": clean,
                    }
                )
            if ev.sender not in seen_senders:
                seen_senders.add(ev.sender)
                senders.append(ev.sender)

        merged_metadata["senders"] = senders
        if any_private:
            merged_metadata["privacy_sensitive"] = True
        if entries:
            merged_metadata["event_entries"] = entries
        if fast_track_reason is not None:
            merged_metadata["fast_track_reason"] = fast_track_reason
        if extra_metadata:
            merged_metadata.update(extra_metadata)

        prefix = self._config.episode_id_prefix.strip().rstrip("-") or "ep"
        episode = EventEpisode(
            episode_id=f"{prefix}-{self._episode_seq:06d}",
            source=first.source,
            channel_id=first.channel_id,
            window_start_ms=window_start_ms,
            window_end_ms=window_end_ms,
            event_ids=[ev.event_id for ev in events],
            merged_text=_format_merged_text(events),
            raw_count=len(events),
            priority=priority,
            fast_tracked=fast_tracked,
            metadata=merged_metadata,
        )
        self._stats.episodes_emitted += 1
        if fast_tracked:
            self._stats.fast_tracked_episodes += 1
        return episode

    def _emit_bucket(
        self,
        key: tuple[EventSource, str],
        *,
        priority: Priority = Priority.P2_NORMAL,
        fast_tracked: bool = False,
        fast_track_reason: str | None = None,
        extra_metadata: dict[str, Any] | None = None,
    ) -> EventEpisode:
        bucket = self._buckets.pop(key)
        return self._build_episode(
            bucket.events,
            priority=priority,
            fast_tracked=fast_tracked,
            fast_track_reason=fast_track_reason,
            extra_metadata=extra_metadata,
        )

    @staticmethod
    def _build_trigger_metadata(
        event: RawEvent,
        *,
        reason: str,
        include_trigger_fields: bool,
    ) -> dict[str, Any]:
        meta: dict[str, Any] = {"urgent_reason": reason}
        if include_trigger_fields:
            meta["trigger_event_id"] = event.event_id
            meta["trigger_text"] = event.content
            meta["trigger_sender"] = event.sender
            meta["trigger_timestamp_ms"] = event.timestamp_ms
            meta["trigger_metadata"] = _sanitize_event_metadata(event.metadata, event.source)
        return meta

    def ingest(self, event: RawEvent) -> list[EventEpisode]:
        """Synchronously ingest one `RawEvent` and return 0 or more emitted `EventEpisode`s."""
        self._stats.total_in += 1

        # 1. Foreground chat bypasses all filtering and coalescing immediately as P0.
        if event.source == EventSource.FOREGROUND_CHAT:
            return [
                self._build_episode(
                    [event],
                    priority=Priority.P0_FOREGROUND,
                    fast_tracked=True,
                    fast_track_reason="foreground_chat",
                )
            ]

        # 2. Focus state updates trigger callback directly without burning LLM tokens.
        if event.source == EventSource.FOCUS_STATE:
            self._stats.focus_updates += 1
            new_state = _parse_focus_state(event)
            self._current_focus_state = new_state
            if self._on_focus_change is not None:
                self._on_focus_change(new_state, event)
            return []

        # 3. Evaluate urgency & dynamic user rules BEFORE noise filtering and deduplication so
        #    urgency upgrades and watch/VIP rules are never suppressed by noise or prior dupes.
        #    Use trusted clock time (not untrusted event.timestamp_ms) for rule TTL expiry so
        #    future-skewed payloads can never prematurely expire SQLite rules.
        rule_now_ms = self._clock.now_ms()
        hard_urgent_reason = self._urgent_reason(event)
        dynamic_boost_reason = (
            self._rule_store.match_boost(event, now_ms=rule_now_ms)
            if self._rule_store is not None
            else None
        )
        if self._rule_store is not None:
            mute_rule = self._rule_store.match_mute(
                event,
                is_critical_urgent=(hard_urgent_reason is not None),
                is_boosted=(dynamic_boost_reason is not None),
                now_ms=rule_now_ms,
            )
            if mute_rule is not None:
                subtle_critical = (
                    not mute_rule.force_mute
                    and self._early_urgent_check is not None
                    and self._early_urgent_check(event)
                )
                if not subtle_critical:
                    self._stats.dropped_by_rule += 1
                    return []

        urgent_reason = hard_urgent_reason or dynamic_boost_reason
        is_urgent = urgent_reason is not None

        # 4. Noise filter (bypassed for any urgent event).
        if not is_urgent and self._is_noise(event):
            self._stats.dropped_noise += 1
            return []

        # 5. Normalized duplicate suppression within TTL (partitioned by urgency flag).
        if self._is_duplicate(event, is_urgent=is_urgent):
            self._stats.dropped_duplicates += 1
            return []

        emitted: list[EventEpisode] = []
        bucket_key = (event.source, event.channel_id)
        existing = self._buckets.get(bucket_key)

        # Flush existing bucket FIRST if it is already idle-expired OR if appending `event`
        # would reach/exceed `window_max_ms`, keeping episode spans strictly bounded.
        eff_idle_ms, eff_max_ms = self._effective_window_ms()
        if existing is not None:
            existing_due = existing.due_ms(eff_idle_ms, eff_max_ms)
            if event.timestamp_ms >= existing_due:
                emitted.append(self._emit_bucket(bucket_key))
                existing = None

        # 6. Hard-rule urgent fast-track: flush recent buffered context TOGETHER with this event.
        if urgent_reason is not None:
            is_multiline = ("\n" in event.content) or ("\r" in event.content)
            if existing is not None:
                had_buffered = len(existing.events) > 0
                existing.add(event)
                emitted.append(
                    self._emit_bucket(
                        bucket_key,
                        priority=Priority.P1_URGENT,
                        fast_tracked=True,
                        fast_track_reason=urgent_reason,
                        extra_metadata=self._build_trigger_metadata(
                            event,
                            reason=urgent_reason,
                            include_trigger_fields=had_buffered or is_multiline,
                        ),
                    )
                )
            else:
                emitted.append(
                    self._build_episode(
                        [event],
                        priority=Priority.P1_URGENT,
                        fast_tracked=True,
                        fast_track_reason=urgent_reason,
                        extra_metadata=self._build_trigger_metadata(
                            event,
                            reason=urgent_reason,
                            include_trigger_fields=is_multiline,
                        ),
                    )
                )
            return emitted

        # 7. Normal buffering into per-(source, channel_id) bucket.
        had_prior_buffered = existing is not None and len(existing.events) > 0
        if existing is None:
            existing = _ChannelBucket(
                source=event.source,
                channel_id=event.channel_id,
                window_start_ms=event.timestamp_ms,
                window_end_ms=event.timestamp_ms,
                last_event_ms=event.timestamp_ms,
            )
            self._buckets[bucket_key] = existing
        existing.add(event)

        if self._early_urgent_check is not None and self._early_urgent_check(event):
            is_multiline = ("\n" in event.content) or ("\r" in event.content)
            emitted.append(
                self._emit_bucket(
                    bucket_key,
                    priority=Priority.P1_URGENT,
                    fast_tracked=False,
                    fast_track_reason="l1_semantic_early_flush",
                    extra_metadata=self._build_trigger_metadata(
                        event,
                        reason="l1_semantic_early_flush",
                        include_trigger_fields=had_prior_buffered or is_multiline,
                    ),
                )
            )
            return emitted

        if len(existing.events) >= self._config.window_max_events:
            emitted.append(self._emit_bucket(bucket_key))

        return emitted

    def next_flush_deadline_ms(self) -> int | None:
        """Return the earliest clock timestamp (ms) when any buffered bucket becomes due."""
        if not self._buckets:
            return None
        eff_idle_ms, eff_max_ms = self._effective_window_ms()
        return min(
            bucket.due_ms(eff_idle_ms, eff_max_ms)
            for bucket in self._buckets.values()
        )

    def flush_due(self, now_ms: int | None = None) -> list[EventEpisode]:
        """Flush all buckets whose idle window or max window span has elapsed by `now_ms`."""
        current_ms = self._clock.now_ms() if now_ms is None else now_ms
        eff_idle_ms, eff_max_ms = self._effective_window_ms()
        due_items: list[tuple[int, tuple[EventSource, str]]] = []
        for key, bucket in self._buckets.items():
            due_at = bucket.due_ms(eff_idle_ms, eff_max_ms)
            if current_ms >= due_at:
                due_items.append((due_at, key))

        due_items.sort(key=lambda item: item[0])
        return [self._emit_bucket(key) for _, key in due_items]

    def flush_all(self) -> list[EventEpisode]:
        """Force-flush all buffered buckets in chronological `window_start_ms` order."""
        ordered_keys = sorted(
            self._buckets.keys(),
            key=lambda k: self._buckets[k].window_start_ms,
        )
        return [self._emit_bucket(key) for key in ordered_keys]

    async def run(
        self,
        bus: EventBus,
        on_episode: Callable[[EventEpisode], Awaitable[None]],
        *,
        flush_on_close: bool = True,
        backpressure: BackpressurePolicy | None = None,
        maxsize: int | None = None,
        ready_event: asyncio.Event | None = None,
        offload_fn: Callable[..., Awaitable[list[EventEpisode]]] | None = None,
        max_drain_batch: int = 8,
    ) -> None:
        """Consume `RawEvent`s from `bus`, flushing due windows via the injected `Clock`."""
        if max_drain_batch < 1:
            raise ValueError("max_drain_batch must be positive")

        async def _sleep_until(deadline_ms: int) -> None:
            remaining_ms = deadline_ms - self._clock.now_ms()
            if remaining_ms > 0:
                await self._clock.sleep(remaining_ms / 1000.0)

        sub = bus.subscribe(maxsize=maxsize, backpressure=backpressure)
        if ready_event is not None:
            ready_event.set()
        get_task: asyncio.Task[RawEvent] | None = None
        timer_task: asyncio.Task[None] | None = None
        scheduled_due_ms: int | None = None

        async def _cancel_timer() -> None:
            nonlocal timer_task, scheduled_due_ms
            if timer_task is None:
                scheduled_due_ms = None
                return
            task_to_cancel = timer_task
            timer_task = None
            scheduled_due_ms = None
            if not task_to_cancel.done():
                task_to_cancel.cancel()
                try:
                    await task_to_cancel
                except asyncio.CancelledError:
                    current = asyncio.current_task()
                    if current is not None and current.cancelling() > 0:
                        raise

        drained_this_pass = 0

        async def _emit_event(event: RawEvent) -> None:
            nonlocal drained_this_pass
            # Focus callbacks schedule asyncio tasks and must run on the loop.
            if offload_fn is None or event.source in (
                EventSource.FOREGROUND_CHAT, EventSource.FOCUS_STATE
            ):
                episodes = self.ingest(event)
            else:
                episodes = await offload_fn(self.ingest, event)
            for ep in episodes:
                await on_episode(ep)
            drained_this_pass += 1

        try:
            while True:
                # Bound each drain pass so sustained traffic on one channel never starves
                # flush deadlines on quieter buckets or foreground preemption.
                if get_task is None:
                    while (
                        drained_this_pass < max_drain_batch
                        and (immediate := sub.get_nowait()) is not None
                    ):
                        await _emit_event(immediate)

                # Emit any buckets already due at current clock time.
                next_due = self.next_flush_deadline_ms()
                if next_due is not None and next_due <= self._clock.now_ms():
                    await _cancel_timer()
                    for ep in self.flush_due(self._clock.now_ms()):
                        await on_episode(ep)
                    if drained_this_pass >= max_drain_batch:
                        drained_this_pass = 0
                        await asyncio.sleep(0)
                    continue

                if drained_this_pass >= max_drain_batch:
                    drained_this_pass = 0
                    await asyncio.sleep(0)
                    if get_task is None and sub.qsize > 0:
                        continue

                if get_task is None and sub.is_closed and sub.qsize == 0:
                    break

                # Synchronize timer_task only when the earliest deadline actually changed.
                if next_due != scheduled_due_ms:
                    await _cancel_timer()
                    if next_due is not None:
                        scheduled_due_ms = next_due
                        timer_task = asyncio.create_task(_sleep_until(next_due))

                if get_task is None:
                    get_task = asyncio.create_task(sub.get())

                wait_set: set[asyncio.Task[Any]] = {get_task}
                if timer_task is not None:
                    wait_set.add(timer_task)

                done, _ = await asyncio.wait(wait_set, return_when=asyncio.FIRST_COMPLETED)
                drained_this_pass = 0

                timer_fired = timer_task is not None and timer_task in done
                fired_due_ms = scheduled_due_ms
                if timer_fired and timer_task is not None:
                    with contextlib.suppress(asyncio.CancelledError):
                        timer_task.result()
                    timer_task = None
                    scheduled_due_ms = None

                bus_eof = False
                arrived: list[RawEvent] = []
                if get_task in done:
                    completed_get = get_task
                    get_task = None
                    try:
                        arrived.append(completed_get.result())
                    except StopAsyncIteration:
                        bus_eof = True

                # When both timer and input complete simultaneously, process events stamped
                # strictly before the fired deadline FIRST so they can extend/update buckets
                # before the timer flush runs.
                if timer_fired and arrived and fired_due_ms is not None:
                    # Only snapshot a burst for the simultaneous timer/input tie-break.
                    for _ in range(sub.qsize):
                        queued = sub.get_nowait()
                        if queued is None:
                            break
                        arrived.append(queued)
                        if len(arrived) % max_drain_batch == 0:
                            await asyncio.sleep(0)
                    before_deadline = [ev for ev in arrived if ev.timestamp_ms < fired_due_ms]
                    at_or_after = [ev for ev in arrived if ev.timestamp_ms >= fired_due_ms]
                    for ev in before_deadline:
                        await _emit_event(ev)
                    for ep in self.flush_due(self._clock.now_ms()):
                        await on_episode(ep)
                    for ev in at_or_after:
                        await _emit_event(ev)
                else:
                    if timer_fired:
                        for ep in self.flush_due(self._clock.now_ms()):
                            await on_episode(ep)
                    for ev in arrived:
                        await _emit_event(ev)

                if bus_eof:
                    break

            if flush_on_close:
                for ep in self.flush_all():
                    await on_episode(ep)
        finally:
            sub.close()
            parent_cancelled = False
            for pending in (get_task, timer_task):
                if pending is not None and not pending.done():
                    pending.cancel()
                    try:
                        await pending
                    except StopAsyncIteration:
                        pass
                    except asyncio.CancelledError:
                        current = asyncio.current_task()
                        if current is not None and current.cancelling() > 0:
                            parent_cancelled = True
            if parent_cancelled:
                raise asyncio.CancelledError


__all__ = [
    "DEFAULT_NOISE_PATTERNS",
    "DEFAULT_URGENT_KEYWORDS",
    "DEFAULT_URGENT_NEGATION_KEYWORDS",
    "L0Coalescer",
    "L0Config",
    "L0Stats",
]
