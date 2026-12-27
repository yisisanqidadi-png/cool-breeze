"""Injected Clock abstractions supporting real-time, scaled acceleration, and deterministic tests."""

from __future__ import annotations

import asyncio
import heapq
import time
from typing import Protocol, runtime_checkable


@runtime_checkable
class Clock(Protocol):
    """Unified millisecond clock protocol used across coalescers, schedulers, and providers."""

    def now_ms(self) -> int:
        """Return current timestamp in milliseconds."""
        ...

    async def sleep(self, seconds: float) -> None:
        """Sleep for `seconds` in this clock's time domain."""
        ...


class RealClock:
    """Monotonic epoch-millisecond clock anchored to `time.monotonic_ns()` (NTP-safe)."""

    def __init__(self) -> None:
        self._origin_epoch_ms = time.time_ns() // 1_000_000
        self._origin_mono_ns = time.monotonic_ns()

    def now_ms(self) -> int:
        elapsed_ms = (time.monotonic_ns() - self._origin_mono_ns) // 1_000_000
        return self._origin_epoch_ms + max(0, elapsed_ms)

    async def sleep(self, seconds: float) -> None:
        if seconds <= 0:
            await asyncio.sleep(0)
            return
        await asyncio.sleep(seconds)


class ScaledClock:
    """Accelerated virtual clock that scales real monotonic elapsed time by `speedup`.

    Ideal for accelerated replay demos (e.g., 20x-60x speedup) where concurrent
    asyncio tasks, timeouts, and cooperative cancellations operate naturally.
    """

    def __init__(self, start_ms: int = 0, speedup: float = 1.0) -> None:
        if speedup <= 0:
            raise ValueError("speedup must be positive")
        self._start_ms = start_ms
        self._speedup = speedup
        self._origin_mono = time.monotonic()

    @property
    def speedup(self) -> float:
        return self._speedup

    def now_ms(self) -> int:
        elapsed_real = time.monotonic() - self._origin_mono
        return self._start_ms + int(elapsed_real * self._speedup * 1000.0)

    async def sleep(self, seconds: float) -> None:
        if seconds <= 0:
            await asyncio.sleep(0)
            return
        await asyncio.sleep(seconds / self._speedup)


class ManualClock:
    """Fully deterministic discrete-event clock for zero-flakiness unit tests.

    Time only advances when `advance_by()` or `advance_to()` is explicitly called.
    Cancelled sleepers are cleanly ignored without leaking callbacks.
    """

    def __init__(self, start_ms: int = 0) -> None:
        self._now_ms = start_ms
        self._seq = 0
        self._waiters: list[tuple[int, int, asyncio.Future[None]]] = []
        self._advance_lock = asyncio.Lock()

    def now_ms(self) -> int:
        return self._now_ms

    async def sleep(self, seconds: float) -> None:
        if seconds <= 0:
            await asyncio.sleep(0)
            return
        loop = asyncio.get_running_loop()
        target_ms = self._now_ms + max(1, int(round(seconds * 1000.0)))
        fut: asyncio.Future[None] = loop.create_future()
        self._seq += 1
        heapq.heappush(self._waiters, (target_ms, self._seq, fut))
        try:
            await fut
        except asyncio.CancelledError:
            if not fut.done():
                fut.cancel()
            raise

    async def advance_by(self, delta_ms: int) -> int:
        """Advance clock by `delta_ms` milliseconds, waking due sleepers in order."""
        if delta_ms < 0:
            raise ValueError("delta_ms must be non-negative")
        async with self._advance_lock:
            return await self._advance_to_locked(self._now_ms + delta_ms)

    async def advance_to(self, target_ms: int) -> int:
        """Advance clock to `target_ms`, stepping through intermediate waiter deadlines."""
        async with self._advance_lock:
            return await self._advance_to_locked(target_ms)

    async def _advance_to_locked(self, target_ms: int) -> int:
        if target_ms < self._now_ms:
            raise ValueError(f"cannot move clock backward: {target_ms} < {self._now_ms}")

        while self._waiters and self._waiters[0][0] <= target_ms:
            due_ms, _, fut = heapq.heappop(self._waiters)
            if fut.cancelled() or fut.done():
                continue
            if due_ms > self._now_ms:
                self._now_ms = due_ms
            fut.set_result(None)
            # Yield control so woken coroutines can run and schedule follow-up work.
            await asyncio.sleep(0)

        if target_ms > self._now_ms:
            self._now_ms = target_ms
        await asyncio.sleep(0)
        return self._now_ms

    def next_waiter_ms(self) -> int | None:
        """Peek at the earliest active (non-cancelled, non-done) waiter deadline in ms."""
        while self._waiters and (self._waiters[0][2].cancelled() or self._waiters[0][2].done()):
            heapq.heappop(self._waiters)
        if not self._waiters:
            return None
        return self._waiters[0][0]

    async def step_next(self) -> int | None:
        """Advance directly to the next due waiter deadline, or return None if idle."""
        async with self._advance_lock:
            due_ms = self.next_waiter_ms()
            if due_ms is None:
                await asyncio.sleep(0)
                return None
            return await self._advance_to_locked(due_ms)
