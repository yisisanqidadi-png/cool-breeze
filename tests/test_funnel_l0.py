"""Deterministic tests for EventBus and L0Coalescer using ManualClock."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from cool_breeze.core.bus import EventBus
from cool_breeze.core.clock import ManualClock
from cool_breeze.core.schemas import (
    EventEpisode,
    EventSource,
    FocusState,
    Priority,
    RawEvent,
)
from cool_breeze.funnel import L0Coalescer, L0Config


def _make_event(
    event_id: str,
    timestamp_ms: int = 0,
    source: EventSource = EventSource.IM_GROUP,
    channel_id: str = "#dev",
    sender: str = "alice",
    content: str = "hello team",
    metadata: dict[str, Any] | None = None,
) -> RawEvent:
    return RawEvent(
        event_id=event_id,
        timestamp_ms=timestamp_ms,
        source=source,
        channel_id=channel_id,
        sender=sender,
        content=content,
        metadata=metadata or {},
    )


# ---------------------------------------------------------------------------
# EventBus tests
# ---------------------------------------------------------------------------


async def test_event_bus_multi_subscriber_fanout_and_clean_close() -> None:
    bus = EventBus(default_maxsize=8)
    sub1 = bus.subscribe()
    sub2 = bus.subscribe()
    assert bus.subscriber_count == 2

    received_1: list[str] = []
    received_2: list[str] = []

    async def consume(sub: Any, sink: list[str]) -> None:
        async for ev in sub:
            sink.append(ev.event_id)

    t1 = asyncio.create_task(consume(sub1, received_1))
    t2 = asyncio.create_task(consume(sub2, received_2))

    for idx in range(5):
        delivered = await bus.publish(_make_event(f"e-{idx}", timestamp_ms=idx * 100))
        assert delivered == 2

    bus.close()
    await asyncio.wait_for(asyncio.gather(t1, t2), timeout=2.0)

    expected = [f"e-{i}" for i in range(5)]
    assert received_1 == expected
    assert received_2 == expected
    assert bus.published_count == 5
    assert bus.dropped_count == 0
    assert bus.subscriber_count == 0
    assert bus.is_closed

    # Subscribing after close returns immediately without hanging.
    late_sub = bus.subscribe()
    late_items = [ev async for ev in late_sub]
    assert late_items == []

    # Publishing after close raises RuntimeError.
    with pytest.raises(RuntimeError):
        await bus.publish(_make_event("after-close"))


async def test_event_bus_drop_oldest_backpressure_and_drain_on_close() -> None:
    bus = EventBus(default_maxsize=3, backpressure="drop_oldest")
    sub = bus.subscribe(maxsize=3)

    for idx in range(5):
        await bus.publish(_make_event(f"e-{idx}", timestamp_ms=idx * 10))

    assert bus.published_count == 5
    assert bus.dropped_count == 2
    assert sub.dropped_count == 2
    assert sub.qsize == 3

    # Closing while queue is full must still drain all 3 buffered items before EOF.
    bus.close()
    drained = [ev.event_id async for ev in sub]
    assert drained == ["e-2", "e-3", "e-4"]


async def test_event_bus_block_backpressure_and_unsubscribe() -> None:
    bus = EventBus(default_maxsize=1, backpressure="block")

    async with bus.subscribe(maxsize=1) as sub:
        assert bus.subscriber_count == 1
        await bus.publish(_make_event("e-0"))

        pub_task = asyncio.create_task(bus.publish(_make_event("e-1")))
        await asyncio.sleep(0)
        assert not pub_task.done()

        first = await sub.get()
        assert first.event_id == "e-0"

        delivered = await asyncio.wait_for(pub_task, timeout=1.0)
        assert delivered == 1
        second = await sub.get()
        assert second.event_id == "e-1"

    assert bus.subscriber_count == 0
    bus.close()


async def test_event_bus_close_unblocks_waiting_publisher() -> None:
    bus = EventBus(default_maxsize=1, backpressure="block")
    sub = bus.subscribe(maxsize=1)
    await bus.publish(_make_event("e-0"))

    blocked_pub = asyncio.create_task(bus.publish(_make_event("e-1")))
    await asyncio.sleep(0)
    assert not blocked_pub.done()

    bus.close()
    delivered = await asyncio.wait_for(blocked_pub, timeout=1.0)
    assert delivered == 0
    assert [ev.event_id async for ev in sub] == ["e-0"]


# ---------------------------------------------------------------------------
# L0Coalescer noise & VIP tests
# ---------------------------------------------------------------------------


def test_l0_noise_filtering_and_vip_bypass() -> None:
    clock = ManualClock(start_ms=0)
    coalescer = L0Coalescer(
        config=L0Config(vip_senders=["boss"]),
        clock=clock,
    )

    noisy_samples = [
        _make_event("n1", 100, content="+1"),
        _make_event("n2", 200, content="哈哈哈"),
        _make_event("n3", 300, content="收到！"),
        _make_event("n4", 400, content="👍"),
        _make_event("n5", 500, content="❤️🎉"),
        _make_event("n6", 600, content="OK"),
        _make_event("n7", 700, content="heartbeat ok"),
        _make_event(
            "n8",
            800,
            source=EventSource.WORKSPACE,
            channel_id="repo",
            content="modified src/.main.py.swp",
        ),
        _make_event(
            "n9",
            900,
            source=EventSource.WORKSPACE,
            channel_id="repo",
            content="saved ~tmp_export.json",
        ),
        _make_event(
            "n10",
            950,
            source=EventSource.WORKSPACE,
            channel_id="repo",
            content="file saved",
            metadata={"path": "src/.config.yaml.swp"},
        ),
    ]

    for ev in noisy_samples:
        assert coalescer.ingest(ev) == []

    assert coalescer.stats.dropped_noise == len(noisy_samples)
    assert coalescer.pending_event_count == 0

    # Meaningful message starting with acknowledgement word is preserved.
    assert coalescer.ingest(_make_event("keep-1", 1000, content="好的，下午3点同步接口文档")) == []
    assert coalescer.pending_event_count == 1

    # VIP bypasses noise filter and fast-tracks immediately (carrying recent context).
    vip_eps = coalescer.ingest(_make_event("vip-1", 1100, sender="boss", content="+1"))
    assert len(vip_eps) == 1
    assert vip_eps[0].priority == Priority.P1_URGENT
    assert vip_eps[0].fast_tracked is True
    assert vip_eps[0].event_ids == ["keep-1", "vip-1"]

    # mention_me metadata also bypasses noise filter.
    mention_eps = coalescer.ingest(
        _make_event("m-1", 1200, sender="carol", content="👍", metadata={"mention_me": True})
    )
    assert len(mention_eps) == 1
    assert mention_eps[0].priority == Priority.P1_URGENT
    assert mention_eps[0].fast_tracked is True


# ---------------------------------------------------------------------------
# L0Coalescer deduplication tests
# ---------------------------------------------------------------------------


def test_l0_dedup_within_ttl_and_reaccept_after_expiry() -> None:
    clock = ManualClock(start_ms=0)
    coalescer = L0Coalescer(
        config=L0Config(dedup_ttl_ms=60_000, window_idle_ms=12_000),
        clock=clock,
    )

    # First occurrence accepted.
    assert coalescer.ingest(_make_event("d1", 1_000, content="Deploy  Started!")) == []
    # Normalized duplicate (case, spacing, punctuation) within TTL -> dropped.
    assert coalescer.ingest(_make_event("d2", 5_000, content="deploy started")) == []
    assert coalescer.ingest(_make_event("d3", 60_999, content="DEPLOY STARTED...")) == []
    assert coalescer.stats.dropped_duplicates == 2

    # Same text from a different sender is NOT deduplicated.
    assert coalescer.ingest(_make_event("d4", 6_000, sender="bob", content="deploy started")) == []
    assert coalescer.stats.dropped_duplicates == 2

    # Once TTL has elapsed (>= 60_000 ms after 1_000 -> at 61_000), re-accepted!
    emitted = coalescer.ingest(_make_event("d5", 61_000, content="deploy started"))
    # Stale bucket from t=6_000 was idle-expired and flushed before buffering d5.
    assert len(emitted) == 1
    assert emitted[0].event_ids == ["d1", "d4"]

    flushed = coalescer.flush_all()
    assert len(flushed) == 1
    assert flushed[0].event_ids == ["d5"]
    assert coalescer.stats.dropped_duplicates == 2


# ---------------------------------------------------------------------------
# High-frequency IM burst coalescing & formatting tests
# ---------------------------------------------------------------------------


def test_l0_high_frequency_burst_coalescing_and_compression_ratio() -> None:
    clock = ManualClock(start_ms=0)
    coalescer = L0Coalescer(
        config=L0Config(window_idle_ms=12_000, window_max_ms=30_000, window_max_events=20),
        clock=clock,
    )

    episodes: list[EventEpisode] = []
    # Inject 50 distinct messages + 20 noise + 10 duplicates across 10 seconds.
    for i in range(50):
        ts = i * 200
        episodes.extend(
            coalescer.ingest(
                _make_event(
                    f"msg-{i}",
                    timestamp_ms=ts,
                    sender=f"user-{i % 5}",
                    content=f"Progress update item #{i} on sprint task",
                )
            )
        )
        if i % 2 == 0 and i < 40:
            episodes.extend(coalescer.ingest(_make_event(f"noise-{i}", timestamp_ms=ts + 10, content="+1")))
        if i < 10:
            episodes.extend(
                coalescer.ingest(
                    _make_event(
                        f"dup-{i}",
                        timestamp_ms=ts + 20,
                        sender=f"user-{i % 5}",
                        content=f"progress update item #{i} on sprint task!",
                    )
                )
            )

    # 50 kept events with window_max_events=20 -> 2 auto-flushed episodes (20 + 20), 10 pending.
    assert len(episodes) == 2
    assert [ep.raw_count for ep in episodes] == [20, 20]
    assert coalescer.pending_event_count == 10

    episodes.extend(coalescer.flush_all())
    assert len(episodes) == 3
    assert episodes[2].raw_count == 10

    stats = coalescer.stats
    assert stats.total_in == 80
    assert stats.dropped_noise == 20
    assert stats.dropped_duplicates == 10
    assert stats.episodes_emitted == 3
    assert stats.compression_ratio == pytest.approx(80 / 3)
    assert stats.compression_ratio > 25.0

    # Verify compact [HH:MM:SS | sender] formatting.
    first_line = episodes[0].merged_text.splitlines()[0]
    assert first_line == "[00:00:00 | user-0] Progress update item #0 on sprint task"


def test_l0_merged_text_collapses_consecutive_identical_lines() -> None:
    coalescer = L0Coalescer(
        config=L0Config(dedup_ttl_ms=0, window_max_events=10),
        clock=ManualClock(start_ms=0),
    )

    coalescer.ingest(_make_event("r1", 65_000, sender="alice", content="retry job 42"))
    coalescer.ingest(_make_event("r2", 66_000, sender="alice", content="retry   job 42"))
    coalescer.ingest(_make_event("r3", 67_000, sender="alice", content="retry job 42"))
    coalescer.ingest(_make_event("r4", 68_000, sender="bob", content="job 42 succeeded"))

    episodes = coalescer.flush_all()
    assert len(episodes) == 1
    assert episodes[0].merged_text.splitlines() == [
        "[00:01:05 | alice] retry job 42 (x3)",
        "[00:01:08 | bob] job 42 succeeded",
    ]


def test_l0_window_max_ms_forced_flush() -> None:
    coalescer = L0Coalescer(
        config=L0Config(window_idle_ms=12_000, window_max_ms=30_000, window_max_events=100),
        clock=ManualClock(start_ms=0),
    )

    assert coalescer.ingest(_make_event("w1", 0, content="step 1")) == []
    assert coalescer.ingest(_make_event("w2", 10_000, content="step 2")) == []
    assert coalescer.ingest(_make_event("w3", 20_000, content="step 3")) == []

    # At t=31_000 (0s, 10s, 20s, 31s with 30s max), existing bucket must flush BEFORE
    # appending w4 so no emitted episode ever spans longer than window_max_ms.
    emitted = coalescer.ingest(_make_event("w4", 31_000, content="step 4"))
    assert len(emitted) == 1
    assert emitted[0].event_ids == ["w1", "w2", "w3"]
    assert emitted[0].window_start_ms == 0
    assert emitted[0].window_end_ms == 20_000
    assert (emitted[0].window_end_ms - emitted[0].window_start_ms) < 30_000

    # w4 starts a fresh bucket at t=31_000.
    assert coalescer.pending_bucket_count == 1
    remaining = coalescer.flush_all()
    assert len(remaining) == 1
    assert remaining[0].event_ids == ["w4"]
    assert remaining[0].window_start_ms == 31_000


# ---------------------------------------------------------------------------
# Urgent fast-track, FOREGROUND_CHAT, and FOCUS_STATE tests
# ---------------------------------------------------------------------------


def test_l0_urgent_keyword_and_calendar_fast_track_with_context() -> None:
    coalescer = L0Coalescer(
        config=L0Config(window_idle_ms=12_000, calendar_urgent_lead_ms=900_000),
        clock=ManualClock(start_ms=0),
    )

    # Buffer two normal context messages in #ops.
    assert coalescer.ingest(_make_event("ctx-1", 1_000, channel_id="#ops", content="API latency rising")) == []
    assert coalescer.ingest(_make_event("ctx-2", 3_000, channel_id="#ops", content="Checking gateway logs")) == []

    # Urgent @我 keyword triggers immediate P1_URGENT flush WITH buffered context.
    urgent_eps = coalescer.ingest(
        _make_event("urg-1", 5_000, channel_id="#ops", sender="oncall", content="@我 线上故障请立刻查看")
    )
    assert len(urgent_eps) == 1
    ep = urgent_eps[0]
    assert ep.priority == Priority.P1_URGENT
    assert ep.fast_tracked is True
    assert ep.event_ids == ["ctx-1", "ctx-2", "urg-1"]
    assert ep.raw_count == 3
    assert "API latency rising" in ep.merged_text
    assert "@我 线上故障请立刻查看" in ep.merged_text

    # Calendar meeting starting in 30 minutes -> normal buffering.
    far_cal = _make_event(
        "cal-far",
        10_000,
        source=EventSource.CALENDAR,
        channel_id="calendar",
        sender="cal-bot",
        content="Weekly sync",
        metadata={"starts_in_ms": 1_800_000},
    )
    assert coalescer.ingest(far_cal) == []

    # Calendar meeting starting in 10 minutes (<= 15m) -> immediate P1_URGENT fast-track.
    soon_cal = _make_event(
        "cal-soon",
        12_000,
        source=EventSource.CALENDAR,
        channel_id="calendar",
        sender="cal-bot",
        content="Architecture review starting soon",
        metadata={"starts_in_ms": 600_000},
    )
    cal_eps = coalescer.ingest(soon_cal)
    assert len(cal_eps) == 1
    assert cal_eps[0].priority == Priority.P1_URGENT
    assert cal_eps[0].fast_tracked is True
    assert cal_eps[0].event_ids == ["cal-far", "cal-soon"]
    assert coalescer.stats.fast_tracked_episodes == 2


def test_l0_foreground_chat_bypasses_windowing_immediately() -> None:
    coalescer = L0Coalescer(clock=ManualClock(start_ms=0))

    # Background message remains buffered.
    assert coalescer.ingest(_make_event("bg-1", 1_000, content="regular background chatter")) == []

    # Foreground query emits immediately as P0_FOREGROUND even if short/duplicate.
    fg_eps = coalescer.ingest(
        _make_event(
            "fg-1",
            1_500,
            source=EventSource.FOREGROUND_CHAT,
            channel_id="foreground",
            sender="me",
            content="ok",
        )
    )
    assert len(fg_eps) == 1
    assert fg_eps[0].priority == Priority.P0_FOREGROUND
    assert fg_eps[0].fast_tracked is True
    assert fg_eps[0].event_ids == ["fg-1"]
    assert coalescer.pending_event_count == 1


def test_l0_focus_state_invokes_callback_without_emitting_episode() -> None:
    transitions: list[tuple[FocusState, str]] = []

    def on_focus(state: FocusState, ev: RawEvent) -> None:
        transitions.append((state, ev.event_id))

    coalescer = L0Coalescer(clock=ManualClock(start_ms=0), on_focus_change=on_focus)

    ev1 = _make_event(
        "f-1",
        1_000,
        source=EventSource.FOCUS_STATE,
        channel_id="system",
        sender="os",
        content="entered deep work",
        metadata={"focus_state": "deep_work"},
    )
    ev2 = _make_event(
        "f-2",
        2_000,
        source=EventSource.FOCUS_STATE,
        channel_id="system",
        sender="os",
        content="in_meeting",
    )

    assert coalescer.ingest(ev1) == []
    assert coalescer.current_focus_state == FocusState.DEEP_WORK
    assert coalescer.ingest(ev2) == []
    assert coalescer.current_focus_state == FocusState.IN_MEETING

    assert transitions == [(FocusState.DEEP_WORK, "f-1"), (FocusState.IN_MEETING, "f-2")]
    assert coalescer.stats.focus_updates == 2
    assert coalescer.stats.episodes_emitted == 0
    assert coalescer.flush_all() == []


# ---------------------------------------------------------------------------
# Idle window expiration via flush_due() and async run() with ManualClock
# ---------------------------------------------------------------------------


def test_l0_flush_due_with_manual_clock() -> None:
    clock = ManualClock(start_ms=0)
    coalescer = L0Coalescer(config=L0Config(window_idle_ms=12_000), clock=clock)

    coalescer.ingest(_make_event("a1", 1_000, channel_id="#ch-a", content="alpha discussion"))
    coalescer.ingest(_make_event("b1", 5_000, channel_id="#ch-b", content="beta discussion"))

    # At t=12_999 neither bucket is idle-expired.
    assert coalescer.flush_due(now_ms=12_999) == []

    # At t=13_000 #ch-a is due (1_000 + 12_000), #ch-b is still active.
    due_1 = coalescer.flush_due(now_ms=13_000)
    assert len(due_1) == 1
    assert due_1[0].channel_id == "#ch-a"
    assert due_1[0].event_ids == ["a1"]
    assert coalescer.pending_bucket_count == 1

    # At t=17_000 #ch-b flushes.
    due_2 = coalescer.flush_due(now_ms=17_000)
    assert len(due_2) == 1
    assert due_2[0].channel_id == "#ch-b"
    assert due_2[0].event_ids == ["b1"]
    assert coalescer.pending_bucket_count == 0


async def _settle(ticks: int = 4) -> None:
    for _ in range(ticks):
        await asyncio.sleep(0)


async def test_l0_async_run_idle_flush_and_clean_shutdown() -> None:
    clock = ManualClock(start_ms=0)
    bus = EventBus()
    coalescer = L0Coalescer(
        config=L0Config(window_idle_ms=12_000, window_max_ms=30_000),
        clock=clock,
    )

    emitted: list[EventEpisode] = []

    async def on_episode(ep: EventEpisode) -> None:
        emitted.append(ep)

    runner = asyncio.create_task(coalescer.run(bus, on_episode))
    await _settle()

    # t=1_000: publish first message into #dev.
    await clock.advance_to(1_000)
    await bus.publish(_make_event("m1", 1_000, channel_id="#dev", content="first message"))
    await _settle()
    assert emitted == []

    # t=7_000: second message resets the 12s idle timer (now due at 19_000).
    await clock.advance_to(7_000)
    await bus.publish(_make_event("m2", 7_000, channel_id="#dev", content="second message"))
    await _settle()

    # Advance to t=15_000 (past original 13_000 deadline, before refreshed 19_000 deadline).
    await clock.advance_to(15_000)
    await _settle()
    assert emitted == []

    # Advance to t=19_000 -> idle window expires automatically and emits merged episode!
    await clock.advance_to(19_000)
    await _settle()
    assert len(emitted) == 1
    assert emitted[0].event_ids == ["m1", "m2"]
    assert emitted[0].priority == Priority.P2_NORMAL

    # Publish another message at t=20_000, then close bus -> flush_all() emits it on shutdown.
    await clock.advance_to(20_000)
    await bus.publish(_make_event("m3", 20_000, channel_id="#dev", content="trailing message"))
    await _settle()
    bus.close()

    await asyncio.wait_for(runner, timeout=2.0)
    assert len(emitted) == 2
    assert emitted[1].event_ids == ["m3"]
    assert coalescer.pending_bucket_count == 0


def test_l0_stale_bucket_flushes_separately_before_urgent_event() -> None:
    coalescer = L0Coalescer(
        config=L0Config(window_idle_ms=12_000),
        clock=ManualClock(start_ms=0),
    )

    assert coalescer.ingest(_make_event("old-1", 1_000, channel_id="#ops", content="morning status ok")) == []

    # 20 seconds later (> window_idle_ms), an urgent alert arrives.
    emitted = coalescer.ingest(
        _make_event("urg-1", 21_000, channel_id="#ops", content="生产故障: redis timeout")
    )
    assert len(emitted) == 2
    assert emitted[0].priority == Priority.P2_NORMAL
    assert emitted[0].fast_tracked is False
    assert emitted[0].event_ids == ["old-1"]
    assert emitted[1].priority == Priority.P1_URGENT
    assert emitted[1].fast_tracked is True
    assert emitted[1].event_ids == ["urg-1"]


async def test_l0_async_run_foreground_and_urgent_bypass_while_background_buffers() -> None:
    clock = ManualClock(start_ms=0)
    bus = EventBus()
    coalescer = L0Coalescer(config=L0Config(window_idle_ms=12_000), clock=clock)

    emitted: list[EventEpisode] = []

    async def on_episode(ep: EventEpisode) -> None:
        emitted.append(ep)

    runner = asyncio.create_task(coalescer.run(bus, on_episode))
    await _settle()

    await clock.advance_to(1_000)
    await bus.publish(_make_event("bg-1", 1_000, channel_id="#chat", content="lunch plans?"))
    await bus.publish(
        _make_event(
            "fg-1",
            1_000,
            source=EventSource.FOREGROUND_CHAT,
            channel_id="foreground",
            sender="me",
            content="Summarize my alerts",
        )
    )
    await bus.publish(
        _make_event("urg-1", 1_000, channel_id="#ops", content="build failed on main")
    )
    await _settle()

    # Foreground and urgent emitted immediately; #chat still buffered.
    assert [ep.priority for ep in emitted] == [Priority.P0_FOREGROUND, Priority.P1_URGENT]
    assert coalescer.pending_bucket_count == 1

    # Advance to t=13_000 -> #chat flushes on idle expiry.
    await clock.advance_to(13_000)
    await _settle()
    assert len(emitted) == 3
    assert emitted[2].event_ids == ["bg-1"]
    assert emitted[2].priority == Priority.P2_NORMAL

    bus.close()
    await asyncio.wait_for(runner, timeout=2.0)


# ---------------------------------------------------------------------------
# Blind-review P1/P2 regression tests
# ---------------------------------------------------------------------------


async def test_event_bus_block_backpressure_strict_fifo_order() -> None:
    bus = EventBus(default_maxsize=1, backpressure="block")
    sub = bus.subscribe(maxsize=1)

    await bus.publish(_make_event("zero"))

    # Queue three blocked publishers in deterministic order.
    p1 = asyncio.create_task(bus.publish(_make_event("one")))
    await asyncio.sleep(0)
    p2 = asyncio.create_task(bus.publish(_make_event("two")))
    await asyncio.sleep(0)
    p3 = asyncio.create_task(bus.publish(_make_event("three")))
    await asyncio.sleep(0)

    assert not p1.done() and not p2.done() and not p3.done()

    # Drain all 4 items and verify strict FIFO delivery order (zero, one, two, three).
    received: list[str] = []
    for _ in range(4):
        ev = await sub.get()
        received.append(ev.event_id)

    results = await asyncio.wait_for(asyncio.gather(p1, p2, p3), timeout=1.0)
    assert results == [1, 1, 1]
    assert received == ["zero", "one", "two", "three"]

    # Also verify cancelling a middle blocked publisher does not stall later waiters.
    await bus.publish(_make_event("head"))
    w1 = asyncio.create_task(bus.publish(_make_event("wait-1")))
    await asyncio.sleep(0)
    w2 = asyncio.create_task(bus.publish(_make_event("wait-2")))
    await asyncio.sleep(0)
    w1.cancel()
    with pytest.raises(asyncio.CancelledError):
        await w1

    assert (await sub.get()).event_id == "head"
    assert await asyncio.wait_for(w2, timeout=1.0) == 1
    assert (await sub.get()).event_id == "wait-2"
    bus.close()


async def test_event_bus_drop_oldest_protects_foreground_and_focus_under_burst() -> None:
    bus = EventBus(default_maxsize=8, backpressure="drop_oldest")
    sub = bus.subscribe(maxsize=8)

    # Enqueue protected foreground + focus events before a 1,024-message noise burst.
    await bus.publish(
        _make_event(
            "fg-vital",
            timestamp_ms=10,
            source=EventSource.FOREGROUND_CHAT,
            channel_id="foreground",
            sender="me",
            content="Urgent question",
        )
    )
    await bus.publish(
        _make_event(
            "focus-vital",
            timestamp_ms=20,
            source=EventSource.FOCUS_STATE,
            channel_id="system",
            sender="os",
            content="deep_work",
            metadata={"focus_state": "deep_work"},
        )
    )

    for i in range(1024):
        await bus.publish(_make_event(f"noise-{i}", timestamp_ms=100 + i, content=f"spam {i}"))

    bus.close()
    drained_ids = [ev.event_id async for ev in sub]
    assert len(drained_ids) == 8
    assert "fg-vital" in drained_ids
    assert "focus-vital" in drained_ids
    assert bus.dropped_count == 1024 + 2 - 8


async def test_l0_run_supports_blocking_backpressure_without_drops() -> None:
    clock = ManualClock(start_ms=0)
    bus = EventBus(default_maxsize=2, backpressure="drop_oldest")
    coalescer = L0Coalescer(
        config=L0Config(window_max_events=5, window_idle_ms=12_000),
        clock=clock,
    )
    emitted: list[EventEpisode] = []

    async def on_episode(ep: EventEpisode) -> None:
        await asyncio.sleep(0)
        emitted.append(ep)

    runner = asyncio.create_task(
        coalescer.run(bus, on_episode, backpressure="block", maxsize=2)
    )
    await _settle()

    for i in range(10):
        await bus.publish(_make_event(f"blk-{i}", timestamp_ms=i * 100, content=f"work item {i}"))
    bus.close()
    await asyncio.wait_for(runner, timeout=2.0)

    assert bus.dropped_count == 0
    assert sum(ep.raw_count for ep in emitted) == 10


def test_l0_urgency_upgrade_not_suppressed_by_prior_normal_duplicate() -> None:
    coalescer = L0Coalescer(
        config=L0Config(dedup_ttl_ms=60_000, calendar_urgent_lead_ms=900_000),
        clock=ManualClock(start_ms=0),
    )

    # Normal message arrives first.
    assert coalescer.ingest(_make_event("n-1", 1_000, content="Payment gateway timeout")) == []

    # 1s later, same text arrives with urgent=True -> MUST NOT be suppressed by normal dedup!
    urg_eps = coalescer.ingest(
        _make_event("u-1", 2_000, content="Payment gateway timeout", metadata={"urgent": True})
    )
    assert len(urg_eps) == 1
    assert urg_eps[0].priority == Priority.P1_URGENT
    assert urg_eps[0].fast_tracked is True
    assert urg_eps[0].event_ids == ["n-1", "u-1"]

    # Repeated identical urgent event within TTL IS still deduplicated to stop alert storms.
    assert (
        coalescer.ingest(
            _make_event("u-dup", 3_000, content="Payment gateway timeout", metadata={"urgent": True})
        )
        == []
    )
    assert coalescer.stats.dropped_duplicates == 1

    # Same text with mention_me upgrade after a normal event on another channel also fast-tracks.
    assert coalescer.ingest(_make_event("m-norm", 4_000, channel_id="#eng", content="check prod")) == []
    m_eps = coalescer.ingest(
        _make_event(
            "m-urg",
            5_000,
            channel_id="#eng",
            content="check prod",
            metadata={"mention_me": True},
        )
    )
    assert len(m_eps) == 1
    assert m_eps[0].priority == Priority.P1_URGENT
    assert m_eps[0].event_ids == ["m-norm", "m-urg"]

    # Calendar event with identical title crossing <= calendar_urgent_lead_ms also fast-tracks.
    assert (
        coalescer.ingest(
            _make_event(
                "cal-1",
                10_000,
                source=EventSource.CALENDAR,
                channel_id="calendar",
                sender="cal",
                content="Launch Readiness Review",
                metadata={"starts_in_ms": 1_200_000},
            )
        )
        == []
    )
    cal_eps = coalescer.ingest(
        _make_event(
            "cal-2",
            20_000,
            source=EventSource.CALENDAR,
            channel_id="calendar",
            sender="cal",
            content="Launch Readiness Review",
            metadata={"starts_in_ms": 600_000},
        )
    )
    assert len(cal_eps) == 1
    assert cal_eps[0].priority == Priority.P1_URGENT
    assert cal_eps[0].fast_tracked is True


def test_l0_heartbeat_regex_does_not_drop_urgent_ping_payload() -> None:
    coalescer = L0Coalescer(clock=ManualClock(start_ms=0))

    # Standalone pings / heartbeats are still dropped as noise.
    for idx, text in enumerate(["ping", "heartbeat ok", "[healthcheck] healthy 12ms", "keepalive #7"]):
        assert coalescer.ingest(_make_event(f"hb-{idx}", idx * 100, content=text)) == []
    assert coalescer.stats.dropped_noise == 4

    # "ping: urgent outage" must NEVER be dropped as heartbeat noise; it fast-tracks to P1!
    urg_eps = coalescer.ingest(_make_event("ping-urg", 500, content="ping: urgent outage"))
    assert len(urg_eps) == 1
    assert urg_eps[0].priority == Priority.P1_URGENT
    assert urg_eps[0].fast_tracked is True
    assert coalescer.stats.dropped_noise == 4

    # Non-urgent free-text message starting with "ping:" is also preserved, not dropped.
    assert coalescer.ingest(_make_event("ping-msg", 600, content="ping: database latency spiking")) == []
    assert coalescer.pending_event_count == 1
    assert coalescer.stats.dropped_noise == 4


async def test_l0_run_parent_cancellation_during_timer_replacement() -> None:
    """Cancelling `run()` while `_cancel_timer` awaits a child timer must not swallow CancelledError."""

    class _CancelParentOnTimerCancelClock(ManualClock):
        def __init__(self) -> None:
            super().__init__(start_ms=0)
            self.parent_to_cancel: asyncio.Task[None] | None = None
            self.triggered = False

        async def sleep(self, seconds: float) -> None:
            try:
                await super().sleep(seconds)
            except asyncio.CancelledError:
                if not self.triggered and self.parent_to_cancel is not None:
                    self.triggered = True
                    # Cancel parent runner right as `_cancel_timer` awaits this child task.
                    self.parent_to_cancel.cancel()
                    await asyncio.sleep(0)
                raise

    clock = _CancelParentOnTimerCancelClock()
    bus = EventBus()
    coalescer = L0Coalescer(config=L0Config(window_idle_ms=12_000), clock=clock)

    async def on_episode(_ep: EventEpisode) -> None:
        pass

    runner = asyncio.create_task(coalescer.run(bus, on_episode))
    clock.parent_to_cancel = runner
    await _settle()
    assert bus.subscriber_count == 1

    # First event schedules timer at t=13_000.
    await clock.advance_to(1_000)
    await bus.publish(_make_event("e1", 1_000, channel_id="#dev", content="first message"))
    await _settle()

    # Second event shifts deadline to t=19_000, entering `_cancel_timer()`, which cancels `runner`.
    await clock.advance_to(7_000)
    await bus.publish(_make_event("e2", 7_000, channel_id="#dev", content="second message"))

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(runner, timeout=2.0)

    assert clock.triggered is True
    assert runner.done() is True
    assert runner.cancelled() is True
    assert bus.subscriber_count == 0


async def test_l0_async_run_simultaneous_event_before_deadline_and_timer() -> None:
    """Event at 11,999ms arriving simultaneously with 12,000ms timer extends its bucket first."""
    clock = ManualClock(start_ms=0)
    bus = EventBus()
    coalescer = L0Coalescer(
        config=L0Config(window_idle_ms=12_000, window_max_ms=30_000),
        clock=clock,
    )

    emitted: list[EventEpisode] = []

    async def on_episode(ep: EventEpisode) -> None:
        emitted.append(ep)

    runner = asyncio.create_task(coalescer.run(bus, on_episode))
    await _settle()

    # t=0: both #dev and #other open buckets due at 12_000ms.
    await bus.publish(_make_event("dev-1", 0, channel_id="#dev", content="dev start"))
    await bus.publish(_make_event("other-1", 0, channel_id="#other", content="other start"))
    await _settle()
    assert emitted == []

    # Publish dev-2@11_999ms synchronously right before advancing clock to 12_000ms so both
    # get_task and timer_task complete in the same asyncio.wait() tick.
    bus.publish_nowait(_make_event("dev-2", 11_999, channel_id="#dev", content="dev follow-up"))
    await clock.advance_to(12_000)
    await _settle()

    # #other flushes at 12_000ms, while #dev extended to 23_999ms and MUST NOT flush yet!
    assert len(emitted) == 1
    assert emitted[0].channel_id == "#other"
    assert emitted[0].event_ids == ["other-1"]
    assert coalescer.pending_bucket_count == 1

    # Advance to 23_999ms -> #dev flushes both events together as one episode.
    await clock.advance_to(23_999)
    await _settle()
    assert len(emitted) == 2
    assert emitted[1].channel_id == "#dev"
    assert emitted[1].event_ids == ["dev-1", "dev-2"]

    bus.close()
    await asyncio.wait_for(runner, timeout=2.0)


def test_l0_urgent_negation_keywords_suppress_drill_alerts() -> None:
    coalescer = L0Coalescer(clock=ManualClock(start_ms=0))

    # Drill/non-blocking alerts stay buffered as P2_NORMAL instead of false P1 fast-track.
    assert (
        coalescer.ingest(_make_event("drill-1", 100, content="这条告警是演练压测脚本触发的，不用管"))
        == []
    )
    assert (
        coalescer.ingest(
            _make_event("nonblock-1", 200, content="Build failed on draft (non-blocking): lint warn")
        )
        == []
    )
    assert coalescer.pending_event_count == 2
    assert coalescer.stats.fast_tracked_episodes == 0


def test_l0_custom_episode_id_prefix_avoids_restart_collision() -> None:
    default_l0 = L0Coalescer(clock=ManualClock(start_ms=0))
    ep_default = default_l0.ingest(
        _make_event("e-def", 100, content="@我 check status")
    )[0]
    assert ep_default.episode_id == "ep-000001"

    scoped_l0 = L0Coalescer(
        config=L0Config(episode_id_prefix="s1a2b3c4-ep"),
        clock=ManualClock(start_ms=0),
    )
    ep1 = scoped_l0.ingest(_make_event("e-1", 100, content="@我 first urgent"))[0]
    ep2 = scoped_l0.ingest(_make_event("e-2", 200, content="@我 second urgent"))[0]
    assert ep1.episode_id == "s1a2b3c4-ep-000001"
    assert ep2.episode_id == "s1a2b3c4-ep-000002"
    assert ep1.episode_id != ep_default.episode_id


def test_l0_records_trigger_metadata_when_flushing_buffered_context() -> None:
    coalescer = L0Coalescer(
        clock=ManualClock(start_ms=0),
        early_urgent_check=lambda ev: "error rate spike" in ev.content.lower(),
    )

    # Buffer a newsletter message in #shared-feed
    assert (
        coalescer.ingest(
            _make_event(
                "news-1",
                1_000,
                channel_id="#shared-feed",
                sender="news-bot",
                content="news-feed: weekly cloud digest #42",
                metadata={"topic": "news-feed"},
            )
        )
        == []
    )

    # Early L1 semantic urgent arrives in same channel while newsletter is buffered
    early_eps = coalescer.ingest(
        _make_event(
            "urg-sem-1",
            2_500,
            channel_id="#shared-feed",
            sender="alert-bot",
            content="payment-api production gateway error rate spike to 90%",
        )
    )
    assert len(early_eps) == 1
    ep_sem = early_eps[0]
    assert ep_sem.event_ids == ["news-1", "urg-sem-1"]
    assert ep_sem.metadata["urgent_reason"] == "l1_semantic_early_flush"
    assert ep_sem.metadata["trigger_event_id"] == "urg-sem-1"
    assert (
        ep_sem.metadata["trigger_text"]
        == "payment-api production gateway error rate spike to 90%"
    )
    assert ep_sem.metadata["trigger_sender"] == "alert-bot"
    assert ep_sem.metadata["trigger_timestamp_ms"] == 2_500
    assert ep_sem.metadata["trigger_metadata"] == {}

    # Also verify hard-rule urgent fast-track records trigger_* when flushing buffered context
    assert (
        coalescer.ingest(
            _make_event(
                "news-2",
                5_000,
                channel_id="#shared-feed",
                sender="news-bot",
                content="news-feed: afternoon edition",
            )
        )
        == []
    )
    hard_eps = coalescer.ingest(
        _make_event(
            "urg-hard-1",
            6_000,
            channel_id="#shared-feed",
            sender="oncall",
            content="@我 生产故障立刻排查",
        )
    )
    assert len(hard_eps) == 1
    assert hard_eps[0].metadata["trigger_event_id"] == "urg-hard-1"
    assert hard_eps[0].metadata["trigger_text"] == "@我 生产故障立刻排查"
    assert hard_eps[0].metadata["trigger_sender"] == "oncall"
    assert hard_eps[0].metadata["trigger_timestamp_ms"] == 6_000




