"""Reference baselines for BreezeBench-v1: B1 Fixed-Window Batcher & B4 Hybrid Spillover."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from cool_breeze.core.schemas import (
    EventEpisode,
    EventSource,
    FocusState,
    LLMChunk,
    LLMRequest,
    Priority,
    RawEvent,
)
from cool_breeze.funnel.l0_coalescer import _format_merged_text, _parse_focus_state
from cool_breeze.llm.base import LLMProvider


class FixedWindowConfig(BaseModel):
    """Configuration for the B1 Fixed-Window Batch baseline."""

    window_ms: int = Field(default=15_000, ge=1)
    max_events_per_batch: int = Field(default=50, ge=1)
    episode_id_prefix: str = Field(default="b1-ep", min_length=1)


@dataclass(slots=True)
class _FixedBucket:
    source: EventSource
    channel_id: str
    window_start_ms: int
    window_end_ms: int
    events: list[RawEvent] = field(default_factory=list)


class FixedWindowBatcher:
    """Blind fixed-time-window batcher (`B1` baseline).

    Concatenates events per `(source, channel_id)` every `window_ms` without L0
    regex noise filtering, duplicate suppression, or keyword fast-tracking.
    `focus_state` updates still propagate without LLM calls, and `fg_chat`
    passes through immediately (into the non-preemptive FIFO queue in B1).
    """

    def __init__(
        self,
        config: FixedWindowConfig | None = None,
        *,
        on_focus_change: Callable[[FocusState, RawEvent], None] | None = None,
    ) -> None:
        self.config = config or FixedWindowConfig()
        self._on_focus_change = on_focus_change
        self._buckets: dict[tuple[EventSource, str], _FixedBucket] = {}
        self._seq = 0
        self.total_in = 0
        self.focus_updates = 0
        self.episodes_emitted = 0

    def next_flush_deadline_ms(self) -> int | None:
        if not self._buckets:
            return None
        return min(
            b.window_start_ms + self.config.window_ms for b in self._buckets.values()
        )

    def _emit_bucket(self, bucket: _FixedBucket, flush_ms: int) -> EventEpisode:
        self._seq += 1
        self.episodes_emitted += 1
        end_ms = max(bucket.window_end_ms, flush_ms)
        merged_meta: dict[str, object] = {}
        any_private = False
        for ev in bucket.events:
            if bool(ev.metadata.get("privacy_sensitive", False)):
                any_private = True
            for k, v in ev.metadata.items():
                merged_meta[k] = v
        if any_private:
            merged_meta["privacy_sensitive"] = True
        return EventEpisode(
            episode_id=f"{self.config.episode_id_prefix}-{self._seq:06d}",
            source=bucket.source,
            channel_id=bucket.channel_id,
            window_start_ms=bucket.window_start_ms,
            window_end_ms=end_ms,
            event_ids=[ev.event_id for ev in bucket.events],
            merged_text=_format_merged_text(bucket.events),
            raw_count=len(bucket.events),
            priority=Priority.P2_NORMAL,
            fast_tracked=False,
            metadata=merged_meta,
        )

    def ingest(self, event: RawEvent) -> list[EventEpisode]:
        self.total_in += 1
        if event.source == EventSource.FOCUS_STATE:
            self.focus_updates += 1
            if self._on_focus_change is not None:
                self._on_focus_change(_parse_focus_state(event), event)
            return []

        if event.source == EventSource.FOREGROUND_CHAT:
            self._seq += 1
            self.episodes_emitted += 1
            return [
                EventEpisode(
                    episode_id=f"{self.config.episode_id_prefix}-{self._seq:06d}",
                    source=event.source,
                    channel_id=event.channel_id,
                    window_start_ms=event.timestamp_ms,
                    window_end_ms=event.timestamp_ms,
                    event_ids=[event.event_id],
                    merged_text=event.content,
                    raw_count=1,
                    priority=Priority.P2_NORMAL,
                    fast_tracked=False,
                    metadata=dict(event.metadata),
                )
            ]

        emitted: list[EventEpisode] = []
        key = (event.source, event.channel_id)
        bucket = self._buckets.get(key)
        if bucket is not None and event.timestamp_ms >= bucket.window_start_ms + self.config.window_ms:
            self._buckets.pop(key, None)
            emitted.append(
                self._emit_bucket(bucket, bucket.window_start_ms + self.config.window_ms)
            )
            bucket = None

        if bucket is None:
            bucket = _FixedBucket(
                source=event.source,
                channel_id=event.channel_id,
                window_start_ms=event.timestamp_ms,
                window_end_ms=event.timestamp_ms,
                events=[event],
            )
            self._buckets[key] = bucket
        else:
            bucket.events.append(event)
            if event.timestamp_ms > bucket.window_end_ms:
                bucket.window_end_ms = event.timestamp_ms

        if len(bucket.events) >= self.config.max_events_per_batch:
            self._buckets.pop(key, None)
            emitted.append(self._emit_bucket(bucket, bucket.window_end_ms))

        return emitted

    def flush_due(self, now_ms: int) -> list[EventEpisode]:
        due_keys = [
            key
            for key, b in self._buckets.items()
            if now_ms >= b.window_start_ms + self.config.window_ms
        ]
        due_keys.sort(key=lambda k: (self._buckets[k].window_start_ms, k[0].value, k[1]))
        emitted: list[EventEpisode] = []
        for key in due_keys:
            bucket = self._buckets.pop(key)
            emitted.append(
                self._emit_bucket(bucket, min(now_ms, bucket.window_start_ms + self.config.window_ms))
            )
        return emitted

    def flush_all(self) -> list[EventEpisode]:
        keys = sorted(
            self._buckets.keys(),
            key=lambda k: (self._buckets[k].window_start_ms, k[0].value, k[1]),
        )
        emitted: list[EventEpisode] = []
        for key in keys:
            bucket = self._buckets.pop(key)
            emitted.append(self._emit_bucket(bucket, bucket.window_end_ms))
        return emitted


class HybridSpilloverProvider:
    """Edge-cloud spillover `LLMProvider` (`B4` optional extension baseline).

    Enforces strict local slot capacity (`local_max_concurrency`, default `1` for
    Intel Arc 130T) while permitting non-sensitive overflow requests to spill over
    to a secondary cloud provider when all local slots are occupied.

    Privacy invariant:
    - Any request marked `metadata["privacy_sensitive"] == True` is pinned strictly
      to `local_provider` and NEVER spills over to `cloud_provider` (`privacy_leaked_calls == 0`).
    """

    def __init__(
        self,
        local_provider: LLMProvider,
        cloud_provider: LLMProvider,
        *,
        local_max_concurrency: int = 1,
        name: str | None = None,
    ) -> None:
        if local_max_concurrency < 1:
            raise ValueError("local_max_concurrency must be >= 1")
        self.local_provider = local_provider
        self.cloud_provider = cloud_provider
        self._local_capacity = local_max_concurrency
        self._local_sem = asyncio.Semaphore(local_max_concurrency)
        self._active_local = 0
        self._active_cloud = 0
        self._name = name or f"hybrid({local_provider.name}+{cloud_provider.name})"

        self.started_requests = 0
        self.completed_requests = 0
        self.cancelled_requests = 0
        self.local_calls = 0
        self.cloud_spillover_calls = 0
        self.privacy_leaked_calls = 0
        self.max_observed_local_concurrency = 0
        self.max_observed_total_concurrency = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens_generated = 0
        self.wasted_tokens_from_cancelled = 0

    @property
    def name(self) -> str:
        return self._name

    @property
    def local_capacity(self) -> int:
        return self._local_capacity

    @property
    def active_streams(self) -> int:
        return self._active_local + self._active_cloud

    async def stream_generate(self, request: LLMRequest) -> AsyncIterator[LLMChunk]:
        privacy_pinned = bool(request.metadata.get("privacy_sensitive", False))
        force_overflow = bool(request.metadata.get("_overflow_slot", False)) and not privacy_pinned
        use_local = False

        if privacy_pinned:
            # Privacy-pinned request must wait for local hardware rather than leaking to cloud.
            await self._local_sem.acquire()
            use_local = True
        elif not force_overflow and not self._local_sem.locked():
            await self._local_sem.acquire()
            use_local = True

        self.started_requests += 1
        prompt_est = request.estimate_prompt_tokens()
        emitted_tokens = 0
        saw_final = False
        final_prompt_tok = prompt_est
        final_comp_tok = 0

        if use_local:
            self.local_calls += 1
            self._active_local += 1
            self.max_observed_local_concurrency = max(
                self.max_observed_local_concurrency, self._active_local
            )
            target = self.local_provider
        else:
            self.cloud_spillover_calls += 1
            if privacy_pinned:
                self.privacy_leaked_calls += 1
            self._active_cloud += 1
            target = self.cloud_provider

        self.max_observed_total_concurrency = max(
            self.max_observed_total_concurrency,
            self._active_local + self._active_cloud,
        )

        stream = None
        try:
            stream = target.stream_generate(request)
            async for chunk in stream:
                if chunk.is_final:
                    saw_final = True
                    final_prompt_tok = chunk.prompt_tokens or prompt_est
                    final_comp_tok = chunk.completion_tokens or (
                        emitted_tokens + (1 if chunk.delta else 0)
                    )
                    self.completed_requests += 1
                    self.total_prompt_tokens += final_prompt_tok
                    self.total_completion_tokens_generated += final_comp_tok
                else:
                    emitted_tokens += 1
                yield chunk
        except (asyncio.CancelledError, GeneratorExit):
            if not saw_final:
                self.cancelled_requests += 1
                self.total_prompt_tokens += prompt_est
                self.total_completion_tokens_generated += emitted_tokens
                self.wasted_tokens_from_cancelled += prompt_est + emitted_tokens
            raise
        finally:
            pending_cancel: asyncio.CancelledError | None = None
            try:
                aclose = getattr(stream, "aclose", None) if stream is not None else None
                if callable(aclose):
                    close_task = asyncio.create_task(aclose())
                    while not close_task.done():
                        try:
                            await asyncio.shield(close_task)
                        except asyncio.CancelledError as exc:
                            pending_cancel = exc
            finally:
                if use_local:
                    self._active_local -= 1
                    self._local_sem.release()
                else:
                    self._active_cloud -= 1
            if pending_cancel is not None:
                raise pending_cancel
