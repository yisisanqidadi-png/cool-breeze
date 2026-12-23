"""Lightweight, backpressure-aware async pub-sub EventBus for Cool Breeze."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Generic, Literal, TypeVar

from cool_breeze.core.schemas import EventSource, RawEvent

T = TypeVar("T")
BackpressurePolicy = Literal["drop_oldest", "block"]

_UNSET: object = object()


def is_protected_raw_event(event: RawEvent) -> bool:
    """Protect foreground chat and focus state signals from drop-oldest eviction."""
    return event.source in (EventSource.FOREGROUND_CHAT, EventSource.FOCUS_STATE)


@dataclass(frozen=True, slots=True)
class EventBusStats:
    """Point-in-time telemetry snapshot for an EventBus."""

    published_count: int
    dropped_count: int
    subscriber_count: int
    is_closed: bool


class Subscription(Generic[T]):
    """Async iterator handle representing one subscriber's bounded queue.

    Supports both direct iteration (`async for event in sub:`) and async context
    management (`async with bus.subscribe() as sub:`). Drains all already-queued
    events before raising `StopAsyncIteration` after EOF is signaled.
    """

    def __init__(
        self,
        *,
        maxsize: int,
        backpressure: BackpressurePolicy,
        on_close: Callable[[Subscription[T]], None],
        is_protected: Callable[[T], bool] | None = None,
    ) -> None:
        if maxsize < 0:
            raise ValueError("maxsize must be non-negative (0 means unbounded)")
        self._maxsize = maxsize
        self._backpressure: BackpressurePolicy = backpressure
        self._on_close = on_close
        self._is_protected = is_protected
        self._buffer: deque[T] = deque()
        self._put_waiters: deque[tuple[T, asyncio.Future[bool]]] = deque()
        self._closed = False
        self._detached = False
        self._dropped_count = 0
        self._has_items_or_closed = asyncio.Event()

    @property
    def maxsize(self) -> int:
        return self._maxsize

    @property
    def backpressure(self) -> BackpressurePolicy:
        return self._backpressure

    @property
    def qsize(self) -> int:
        return len(self._buffer)

    @property
    def dropped_count(self) -> int:
        return self._dropped_count

    @property
    def is_closed(self) -> bool:
        return self._closed

    def _drain_put_waiters(self) -> None:
        """Promote blocked publishers strictly in FIFO order whenever buffer space opens."""
        while (
            not self._closed
            and self._put_waiters
            and (self._maxsize == 0 or len(self._buffer) < self._maxsize)
        ):
            item, waiter = self._put_waiters.popleft()
            if waiter.cancelled() or waiter.done():
                continue
            self._buffer.append(item)
            self._has_items_or_closed.set()
            waiter.set_result(True)

    def _push_drop_oldest(self, item: T) -> tuple[bool, bool]:
        """Insert item without blocking; returns (delivered, dropped_one).

        When `is_protected` is configured and the buffer is full, evicts the oldest
        non-protected item first so protected events survive high-frequency bursts.
        """
        if self._closed:
            return False, False
        dropped = False
        if self._maxsize > 0 and len(self._buffer) >= self._maxsize:
            if self._is_protected is None:
                self._buffer.popleft()
                self._dropped_count += 1
                dropped = True
            else:
                evict_idx: int | None = None
                for idx, existing in enumerate(self._buffer):
                    if not self._is_protected(existing):
                        evict_idx = idx
                        break
                if evict_idx is not None:
                    del self._buffer[evict_idx]
                    self._dropped_count += 1
                    dropped = True
                elif self._is_protected(item):
                    # Buffer is completely full of protected items and incoming is also protected.
                    self._buffer.popleft()
                    self._dropped_count += 1
                    dropped = True
                else:
                    # Preserve protected items already queued by dropping this non-protected item.
                    self._dropped_count += 1
                    return False, True
        self._buffer.append(item)
        self._has_items_or_closed.set()
        return True, dropped

    async def _push_block(self, item: T) -> bool:
        """Await buffer space in strict FIFO order; returns False if closed while waiting."""
        if self._closed:
            return False
        if not self._put_waiters and (self._maxsize == 0 or len(self._buffer) < self._maxsize):
            self._buffer.append(item)
            self._has_items_or_closed.set()
            return True

        loop = asyncio.get_running_loop()
        waiter: asyncio.Future[bool] = loop.create_future()
        entry = (item, waiter)
        self._put_waiters.append(entry)
        try:
            return await waiter
        except asyncio.CancelledError:
            if not waiter.done():
                waiter.cancel()
                try:
                    self._put_waiters.remove(entry)
                except ValueError:
                    pass
            raise

    def _mark_eof(self) -> None:
        """Signal EOF to consumer and unblock any waiting publishers without dropping queued data."""
        if not self._closed:
            self._closed = True
            self._has_items_or_closed.set()
            while self._put_waiters:
                _, waiter = self._put_waiters.popleft()
                if not waiter.done():
                    waiter.set_result(False)

    def close(self) -> None:
        """Unsubscribe from the bus and mark EOF."""
        self._mark_eof()
        if not self._detached:
            self._detached = True
            self._on_close(self)

    def get_nowait(self) -> T | None:
        """Pop the oldest buffered event immediately, or return None if empty."""
        if not self._buffer:
            return None
        item = self._buffer.popleft()
        self._drain_put_waiters()
        if not self._buffer and not self._closed:
            self._has_items_or_closed.clear()
        return item

    async def get(self) -> T:
        """Await the next event or raise `StopAsyncIteration` once closed and drained."""
        while not self._buffer:
            if self._closed:
                raise StopAsyncIteration
            self._has_items_or_closed.clear()
            await self._has_items_or_closed.wait()
        item = self._buffer.popleft()
        self._drain_put_waiters()
        if not self._buffer and not self._closed:
            self._has_items_or_closed.clear()
        return item

    def __aiter__(self) -> AsyncIterator[T]:
        return self

    async def __anext__(self) -> T:
        return await self.get()

    async def __aenter__(self) -> Subscription[T]:
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()


class GenericEventBus(Generic[T]):
    """Generic in-process async fan-out pub-sub bus with configurable backpressure."""

    def __init__(
        self,
        *,
        default_maxsize: int = 1024,
        backpressure: BackpressurePolicy = "drop_oldest",
        default_is_protected: Callable[[T], bool] | None = None,
    ) -> None:
        if default_maxsize < 0:
            raise ValueError("default_maxsize must be non-negative")
        self._default_maxsize = default_maxsize
        self._backpressure: BackpressurePolicy = backpressure
        self._default_is_protected = default_is_protected
        self._subscribers: set[Subscription[T]] = set()
        self._published_count = 0
        self._dropped_count = 0
        self._closed = False

    @property
    def published_count(self) -> int:
        return self._published_count

    @property
    def dropped_count(self) -> int:
        return self._dropped_count

    @property
    def subscriber_count(self) -> int:
        return len(self._subscribers)

    @property
    def is_closed(self) -> bool:
        return self._closed

    def stats(self) -> EventBusStats:
        """Return a snapshot of bus publish/drop/subscriber counters."""
        return EventBusStats(
            published_count=self._published_count,
            dropped_count=self._dropped_count,
            subscriber_count=len(self._subscribers),
            is_closed=self._closed,
        )

    def subscribe(
        self,
        maxsize: int | None = None,
        *,
        backpressure: BackpressurePolicy | None = None,
        is_protected: Callable[[T], bool] | None | object = _UNSET,
    ) -> Subscription[T]:
        """Create and register a new subscriber handle.

        If the bus is already closed, returns a pre-closed subscription that
        immediately terminates iteration without hanging.
        """
        effective_maxsize = self._default_maxsize if maxsize is None else maxsize
        effective_policy = self._backpressure if backpressure is None else backpressure
        effective_protected: Callable[[T], bool] | None = (
            self._default_is_protected if is_protected is _UNSET else is_protected  # type: ignore[assignment]
        )
        sub: Subscription[T] = Subscription(
            maxsize=effective_maxsize,
            backpressure=effective_policy,
            on_close=self._detach,
            is_protected=effective_protected,
        )
        if self._closed:
            sub._mark_eof()
            sub._detached = True
            return sub
        self._subscribers.add(sub)
        return sub

    def _detach(self, sub: Subscription[T]) -> None:
        self._subscribers.discard(sub)

    def publish_nowait(self, event: T) -> int:
        """Synchronously fan out `event` using drop-oldest backpressure."""
        if self._closed:
            raise RuntimeError("Cannot publish to a closed EventBus")
        self._published_count += 1
        delivered = 0
        for sub in list(self._subscribers):
            ok, dropped = sub._push_drop_oldest(event)
            if ok:
                delivered += 1
            if dropped:
                self._dropped_count += 1
        return delivered

    async def publish(
        self,
        event: T,
        *,
        backpressure: BackpressurePolicy | None = None,
    ) -> int:
        """Publish `event` to all active subscribers.

        Returns the number of subscribers that accepted the event.
        """
        if self._closed:
            raise RuntimeError("Cannot publish to a closed EventBus")
        self._published_count += 1
        delivered = 0
        for sub in list(self._subscribers):
            policy = backpressure if backpressure is not None else sub.backpressure
            if policy == "drop_oldest":
                ok, dropped = sub._push_drop_oldest(event)
                if ok:
                    delivered += 1
                if dropped:
                    self._dropped_count += 1
            else:
                ok = await sub._push_block(event)
                if ok:
                    delivered += 1
        return delivered

    def close(self) -> None:
        """Close the bus and signal EOF to all current subscribers without hanging."""
        if self._closed:
            return
        self._closed = True
        subscribers = list(self._subscribers)
        self._subscribers.clear()
        for sub in subscribers:
            sub._detached = True
            sub._mark_eof()

    async def aclose(self) -> None:
        """Async alias for `close()`."""
        self.close()

    async def __aenter__(self) -> GenericEventBus[T]:
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()


class EventBus(GenericEventBus[RawEvent]):
    """Concrete async EventBus specialized for Cool Breeze `RawEvent` streams.

    By default, protects `FOREGROUND_CHAT` and `FOCUS_STATE` events from being
    evicted under `drop_oldest` backpressure.
    """

    def __init__(
        self,
        *,
        default_maxsize: int = 1024,
        backpressure: BackpressurePolicy = "drop_oldest",
        default_is_protected: Callable[[RawEvent], bool] | None = is_protected_raw_event,
    ) -> None:
        super().__init__(
            default_maxsize=default_maxsize,
            backpressure=backpressure,
            default_is_protected=default_is_protected,
        )


__all__ = [
    "BackpressurePolicy",
    "EventBus",
    "EventBusStats",
    "GenericEventBus",
    "Subscription",
    "is_protected_raw_event",
]
