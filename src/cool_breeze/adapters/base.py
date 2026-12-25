"""Base adapter protocols, notifier sinks, and lifecycle manager for Cool Breeze."""

from __future__ import annotations

import asyncio
import contextlib
import secrets
from dataclasses import dataclass
from typing import Protocol, Self, runtime_checkable

from cool_breeze.core.bus import EventBus
from cool_breeze.core.clock import Clock, RealClock
from cool_breeze.core.memory_types import DeferredAlert
from cool_breeze.core.schemas import DecisionRecord, EventSource, RawEvent


@runtime_checkable
class EventSourceAdapter(Protocol):
    """Protocol implemented by all read-only asynchronous signal adapters."""

    @property
    def name(self) -> str:
        """Human-readable adapter identifier."""

    @property
    def source(self) -> EventSource:
        """Primary `EventSource` emitted by this adapter."""

    @property
    def is_running(self) -> bool:
        """Return `True` while this adapter is actively publishing events."""

    async def start(self, bus: EventBus) -> None:
        """Start ingesting signals and publishing normalized `RawEvent`s onto `bus`."""

    async def stop(self) -> None:
        """Stop background polling/watchers cleanly and release OS handles."""


@runtime_checkable
class NotifierSink(Protocol):
    """Protocol implemented by output sinks delivering interrupts and deferred digests."""

    @property
    def name(self) -> str:
        """Human-readable notifier sink identifier."""

    async def deliver_decision(
        self,
        decision: DecisionRecord,
        *,
        event_ids: list[str] | None = None,
    ) -> None:
        """Deliver an immediate decision (typically `INTERRUPT`)."""

    async def deliver_digest(self, alerts: list[DeferredAlert]) -> None:
        """Deliver a batch of deferred alerts flushed at a focus transition or timeout."""


@dataclass(slots=True)
class AdapterStats:
    """Runtime emission counters for an `EventSourceAdapter`."""

    emitted: int = 0
    errors: int = 0
    last_event_ms: int | None = None


class BasePollingAdapter:
    """Shared async lifecycle helper for read-only polling/watching adapters."""

    def __init__(
        self,
        *,
        name: str,
        source: EventSource,
        clock: Clock | None = None,
    ) -> None:
        self._name = name
        self._source = source
        self._clock: Clock = clock or RealClock()
        self._bus: EventBus | None = None
        self._running = False
        self._task: asyncio.Task[None] | None = None
        self._session_tag = secrets.token_hex(3)
        self._seq = 0
        self._last_ts_ms = 0
        self._stats = AdapterStats()

    @property
    def name(self) -> str:
        return self._name

    @property
    def source(self) -> EventSource:
        return self._source

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def stats(self) -> AdapterStats:
        return self._stats

    def _next_event_id(self, prefix: str) -> str:
        self._seq += 1
        return f"{prefix}-{self._session_tag}-{self._seq:06d}"

    def _monotonic_now_ms(self) -> int:
        now = max(0, int(self._clock.now_ms()))
        if now < self._last_ts_ms:
            now = self._last_ts_ms
        self._last_ts_ms = now
        return now

    async def _publish(self, event: RawEvent) -> bool:
        bus = self._bus
        if bus is None or bus.is_closed:
            return False
        await bus.publish(event)
        self._stats.emitted += 1
        self._stats.last_event_ms = event.timestamp_ms
        return True

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        await self.stop()

    async def stop(self) -> None:
        self._running = False
        task = self._task
        self._task = None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        self._bus = None


class ConsoleNotifierSink:
    """Simple non-invasive console sink for live self-use preview and debugging."""

    def __init__(self, *, name: str = "console") -> None:
        self._name = name
        self.delivered_decisions: list[DecisionRecord] = []
        self.delivered_digests: list[list[DeferredAlert]] = []

    @property
    def name(self) -> str:
        return self._name

    async def deliver_decision(
        self,
        decision: DecisionRecord,
        *,
        event_ids: list[str] | None = None,
    ) -> None:
        self.delivered_decisions.append(decision)
        print(
            f"[CoolBreeze][{decision.action.value.upper()}][u={decision.urgency}] "
            f"{decision.title}: {decision.summary}"
        )

    async def deliver_digest(self, alerts: list[DeferredAlert]) -> None:
        if not alerts:
            return
        self.delivered_digests.append(list(alerts))
        print(f"[CoolBreeze][DIGEST] {len(alerts)} deferred item(s) flushed:")
        for item in alerts:
            dec = item.decision
            print(f"  - [u={dec.urgency}] {dec.title}: {dec.summary}")


class AdapterManager:
    """Coordinate startup, rollback, and shutdown of multiple `EventSourceAdapter`s."""

    def __init__(
        self,
        bus: EventBus,
        adapters: list[EventSourceAdapter] | None = None,
    ) -> None:
        self._bus = bus
        self._adapters: list[EventSourceAdapter] = list(adapters or [])
        self._started: list[EventSourceAdapter] = []

    @property
    def adapters(self) -> tuple[EventSourceAdapter, ...]:
        return tuple(self._adapters)

    def add(self, adapter: EventSourceAdapter) -> None:
        if any(existing.name == adapter.name for existing in self._adapters):
            raise ValueError(f"Duplicate adapter name: {adapter.name}")
        self._adapters.append(adapter)

    async def start_all(self) -> None:
        """Start all registered adapters; rolls back already-started adapters on failure."""
        started_now: list[EventSourceAdapter] = []
        try:
            for adapter in self._adapters:
                if adapter in self._started:
                    continue
                await adapter.start(self._bus)
                started_now.append(adapter)
                self._started.append(adapter)
        except Exception:
            for adapter in reversed(started_now):
                with contextlib.suppress(Exception):
                    await adapter.stop()
                if adapter in self._started:
                    self._started.remove(adapter)
            raise

    async def stop_all(self) -> None:
        """Stop all started adapters in reverse order, suppressing individual shutdown errors."""
        to_stop = list(reversed(self._started))
        self._started.clear()
        for adapter in to_stop:
            with contextlib.suppress(Exception):
                await adapter.stop()

    async def __aenter__(self) -> Self:
        await self.start_all()
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        await self.stop_all()


__all__ = [
    "AdapterManager",
    "AdapterStats",
    "BasePollingAdapter",
    "ConsoleNotifierSink",
    "EventSourceAdapter",
    "NotifierSink",
]
