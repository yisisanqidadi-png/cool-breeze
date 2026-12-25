"""Comprehensive deterministic and scaled-time tests for the preemptive scheduler."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator

import pytest

from cool_breeze.core.clock import Clock, ManualClock, ScaledClock
from cool_breeze.core.schemas import (
    EventSource,
    LLMChunk,
    LLMRequest,
    Priority,
    SlotEvent,
    SlotEventKind,
)
from cool_breeze.scheduler import (
    DEGRADED_SHED_CONTENT,
    AdaptivePriorityQueue,
    PoolLifecycleState,
    PreemptivePool,
    SchedulerConfig,
    SlidingTokenBudget,
)


class MockStreamingProvider:
    """Self-contained clock-driven streaming `LLMProvider` with concurrency tracking."""

    def __init__(
        self,
        clock: Clock,
        *,
        ttft_ms: int = 200,
        chunk_interval_ms: int = 100,
        default_chunks: int = 8,
    ) -> None:
        self._clock = clock
        self._ttft_ms = ttft_ms
        self._chunk_interval_ms = chunk_interval_ms
        self._default_chunks = default_chunks

        self.active_streams = 0
        self.max_active_streams = 0
        self.started_requests: list[LLMRequest] = []
        self.completed_request_ids: list[str] = []
        self.cancelled_request_ids: list[str] = []
        self.fail_request_ids: set[str] = set()

    @property
    def name(self) -> str:
        return "mock-streaming-local"

    @property
    def max_observed_concurrency(self) -> int:
        return self.max_active_streams

    async def stream_generate(self, request: LLMRequest) -> AsyncIterator[LLMChunk]:
        self.active_streams += 1
        if self.active_streams > self.max_active_streams:
            self.max_active_streams = self.active_streams
        self.started_requests.append(request)

        num_chunks = int(request.metadata.get("mock_chunks", self._default_chunks))
        ttft_ms = int(request.metadata.get("mock_ttft_ms", self._ttft_ms))
        chunk_ms = int(request.metadata.get("mock_chunk_ms", self._chunk_interval_ms))
        prompt_tokens = request.estimate_prompt_tokens()
        completed_cleanly = False

        try:
            await self._clock.sleep(ttft_ms / 1000.0)
            if request.request_id in self.fail_request_ids:
                raise RuntimeError(f"simulated provider error for {request.request_id}")

            for idx in range(num_chunks):
                if idx > 0:
                    await self._clock.sleep(chunk_ms / 1000.0)
                is_final = idx == num_chunks - 1
                yield LLMChunk(
                    request_id=request.request_id,
                    delta=f"{request.request_id}:tok{idx} ",
                    token_index=idx,
                    timestamp_ms=self._clock.now_ms(),
                    is_final=is_final,
                    prompt_tokens=prompt_tokens if is_final else 0,
                    completion_tokens=(idx + 1) if is_final else 0,
                )
            completed_cleanly = True
            self.completed_request_ids.append(request.request_id)
        except asyncio.CancelledError:
            self.cancelled_request_ids.append(request.request_id)
            raise
        finally:
            self.active_streams -= 1
            if not completed_cleanly and request.request_id not in self.cancelled_request_ids:
                if request.request_id not in self.fail_request_ids:
                    self.cancelled_request_ids.append(request.request_id)


def _make_req(
    request_id: str,
    priority: Priority,
    *,
    system_prompt: str = "You are Cool Breeze L2 decision engine.",
    user_prompt: str | None = None,
    temperature: float = 0.2,
    source: EventSource | None = EventSource.IM_GROUP,
    channel_id: str | None = "#general",
    max_tokens: int = 256,
    estimated_prompt_tokens: int | None = None,
    mock_chunks: int | None = None,
    mock_ttft_ms: int | None = None,
    mock_chunk_ms: int | None = None,
) -> LLMRequest:
    metadata: dict[str, int] = {}
    if mock_chunks is not None:
        metadata["mock_chunks"] = mock_chunks
    if mock_ttft_ms is not None:
        metadata["mock_ttft_ms"] = mock_ttft_ms
    if mock_chunk_ms is not None:
        metadata["mock_chunk_ms"] = mock_chunk_ms

    return LLMRequest(
        request_id=request_id,
        priority=priority,
        system_prompt=system_prompt,
        user_prompt=user_prompt or f"Payload for {request_id}",
        temperature=temperature,
        max_tokens=max_tokens,
        source=source,
        channel_id=channel_id,
        estimated_prompt_tokens=estimated_prompt_tokens,
        metadata=metadata,
    )


async def _flush_loop_turns(turns: int = 4) -> None:
    """Yield a fixed number of event-loop micro-turns without polling."""
    for _ in range(turns):
        await asyncio.sleep(0)


async def test_priority_queue_lanes_fifo_and_promotion_cap() -> None:
    events: list[SlotEvent] = []
    queue = AdaptivePriorityQueue(
        max_preemptions_before_promote=2,
        coalesce_high_watermark=6,
        on_slot_event=events.append,
    )

    await queue.enqueue(_make_req("p3-first", Priority.P3_DIGEST), now_ms=10)
    await queue.enqueue(_make_req("p2-first", Priority.P2_NORMAL), now_ms=20)
    await queue.enqueue(_make_req("p0-first", Priority.P0_FOREGROUND), now_ms=30)
    await queue.enqueue(_make_req("p2-second", Priority.P2_NORMAL), now_ms=40)
    await queue.enqueue(_make_req("p1-first", Priority.P1_URGENT), now_ms=50)
    await queue.enqueue(_make_req("p0-second", Priority.P0_FOREGROUND), now_ms=60)

    assert queue.size() == 6
    assert queue.peek_priority() == Priority.P0_FOREGROUND

    popped_order: list[str] = []
    while queue.size() > 0:
        item = await queue.pop_next()
        assert item is not None
        popped_order.append(item.request.request_id)

    assert popped_order == [
        "p0-first",
        "p0-second",
        "p1-first",
        "p2-first",
        "p2-second",
        "p3-first",
    ]
    assert queue.peek_priority() is None

    # Verify anti-starvation promotion caps strictly at P1_URGENT (never reaches P0)
    p3_item = await queue.enqueue(_make_req("starved-p3", Priority.P3_DIGEST), now_ms=100)
    popped = await queue.pop_next()
    assert popped is p3_item

    p3_item.preempted_count = 2
    assert await queue.requeue(p3_item, now_ms=200) is True
    assert p3_item.effective_priority == Priority.P2_NORMAL

    _ = await queue.pop_next()
    p3_item.preempted_count = 4
    assert await queue.requeue(p3_item, now_ms=300) is True
    assert p3_item.effective_priority == Priority.P1_URGENT

    _ = await queue.pop_next()
    p3_item.preempted_count = 10
    assert await queue.requeue(p3_item, now_ms=400) is False
    assert p3_item.effective_priority == Priority.P1_URGENT
    assert sum(1 for e in events if e.kind == SlotEventKind.PROMOTED) == 2


async def test_concurrency_one_strict_enforcement_manual_and_scaled() -> None:
    manual_clock = ManualClock(start_ms=0)
    manual_provider = MockStreamingProvider(
        manual_clock,
        ttft_ms=100,
        chunk_interval_ms=50,
        default_chunks=4,
    )
    cfg = SchedulerConfig(max_concurrency=1, coalesce_high_watermark=20)

    async with PreemptivePool(manual_provider, manual_clock, cfg) as pool:
        priorities = [
            Priority.P3_DIGEST,
            Priority.P2_NORMAL,
            Priority.P1_URGENT,
            Priority.P0_FOREGROUND,
            Priority.P3_DIGEST,
            Priority.P0_FOREGROUND,
        ]
        tasks = [
            asyncio.create_task(
                pool.submit(_make_req(f"m-{i}", prio, channel_id=f"#ch-{i}", mock_chunks=4))
            )
            for i, prio in enumerate(priorities)
        ]
        await _flush_loop_turns()
        await manual_clock.advance_by(10_000)
        results = await asyncio.gather(*tasks)

        assert len(results) == 6
        assert manual_provider.max_active_streams == 1
        assert manual_provider.active_streams == 0
        assert pool.max_observed_active_slots == 1

    scaled_clock = ScaledClock(start_ms=0, speedup=80.0)
    scaled_provider = MockStreamingProvider(
        scaled_clock,
        ttft_ms=120,
        chunk_interval_ms=40,
        default_chunks=4,
    )
    async with PreemptivePool(scaled_provider, scaled_clock, cfg) as scaled_pool:
        scaled_tasks: list[asyncio.Task[object]] = []
        for i in range(8):
            prio = Priority(i % 4)
            scaled_tasks.append(
                asyncio.create_task(
                    scaled_pool.submit(
                        _make_req(f"s-{i}", prio, channel_id=f"#s-{i}", mock_chunks=4)
                    )
                )
            )
            await scaled_clock.sleep(0.03)

        scaled_results = await asyncio.gather(*scaled_tasks)
        assert len(scaled_results) == 8
        assert scaled_provider.max_active_streams == 1
        assert scaled_provider.active_streams == 0
        assert scaled_pool.max_observed_active_slots == 1


async def test_p0_preempts_inflight_p3_and_p3_resumes_with_exact_queue_wait() -> None:
    """Verify P0 preemption AND P2-05 exact queue_wait_ms excluding prior execution."""
    clock = ManualClock(start_ms=1_000)
    provider = MockStreamingProvider(clock, ttft_ms=200, chunk_interval_ms=100, default_chunks=10)
    pool = PreemptivePool(provider, clock, SchedulerConfig(max_concurrency=1))
    await pool.start()

    try:
        p3_req = _make_req(
            "p3-long-digest",
            Priority.P3_DIGEST,
            mock_ttft_ms=200,
            mock_chunk_ms=100,
            mock_chunks=10,  # Full run takes 200 + 9*100 = 1100 ms
        )
        p3_task = asyncio.create_task(pool.submit(p3_req))
        await _flush_loop_turns()

        # Advance 450 ms: P3 executes for 450 ms (queue_wait so far == 0 ms)
        await clock.advance_by(450)
        assert provider.active_streams == 1
        assert not p3_task.done()

        # Submit foreground P0 query at t=1450 (needs 100 + 2*50 = 200 ms total -> finishes t=1650)
        p0_req = _make_req(
            "p0-fg-chat",
            Priority.P0_FOREGROUND,
            source=EventSource.FOREGROUND_CHAT,
            channel_id="foreground",
            mock_ttft_ms=100,
            mock_chunk_ms=50,
            mock_chunks=3,
        )
        p0_task = asyncio.create_task(pool.submit(p0_req))
        await _flush_loop_turns()

        assert provider.max_active_streams == 1
        assert provider.cancelled_request_ids == ["p3-long-digest"]
        assert not p3_task.done()

        # Advance 250 ms (to t=1700) -> P0 finished at t=1650, P3 resumed at t=1650
        await clock.advance_by(250)
        assert p0_task.done()
        p0_result = await p0_task
        assert p0_result.request_id == "p0-fg-chat"
        assert p0_result.preempted_count == 0
        assert p0_result.queue_wait_ms == 0.0
        assert p0_result.total_latency_ms == 200.0
        assert not p3_task.done()

        # Advance remaining time so P3 finishes at t = 1650 + 1100 = 2750
        await clock.advance_by(1_500)
        p3_result = await p3_task
        assert p3_result.request_id == "p3-long-digest"
        assert p3_result.preempted_count == 1
        # P2-05: P3 waited 0ms initially + 200ms (1450..1650) while P0 ran = 200ms (NOT 650ms!)
        assert p3_result.queue_wait_ms == 200.0
        assert p3_result.total_latency_ms == 1_750.0
        assert "p3-long-digest:tok9" in p3_result.content
        assert provider.max_active_streams == 1

        kinds = [e.kind for e in pool.telemetry]
        assert SlotEventKind.PREEMPTED in kinds
        assert SlotEventKind.REQUEUED in kinds
        assert pool.stats()["preempted"] == 1
        assert pool.stats()["completed"] == 2
    finally:
        await pool.stop()


async def test_p1_preempts_p2_but_never_p0_or_p1() -> None:
    clock = ManualClock(start_ms=0)
    provider = MockStreamingProvider(clock, ttft_ms=100, chunk_interval_ms=100, default_chunks=5)

    async with PreemptivePool(provider, clock, SchedulerConfig(max_concurrency=1)) as pool:
        # Case A: P1 DOES preempt in-flight P2
        p2_task = asyncio.create_task(pool.submit(_make_req("p2-victim", Priority.P2_NORMAL)))
        await _flush_loop_turns()
        await clock.advance_by(250)

        p1_task = asyncio.create_task(pool.submit(_make_req("p1-preemptor", Priority.P1_URGENT)))
        await _flush_loop_turns()
        await clock.advance_by(2_000)

        p1_res, p2_res = await asyncio.gather(p1_task, p2_task)
        assert p1_res.preempted_count == 0
        assert p2_res.preempted_count == 1

        # Case B: P1 does NOT preempt in-flight P0_FOREGROUND
        cancelled_before = len(provider.cancelled_request_ids)
        p0_task = asyncio.create_task(
            pool.submit(_make_req("p0-supreme", Priority.P0_FOREGROUND))
        )
        await _flush_loop_turns()
        await clock.advance_by(250)

        p1_waiter = asyncio.create_task(
            pool.submit(_make_req("p1-behind-p0", Priority.P1_URGENT))
        )
        await _flush_loop_turns()
        assert len(provider.cancelled_request_ids) == cancelled_before

        await clock.advance_by(2_000)
        p0_res, p1_behind_res = await asyncio.gather(p0_task, p1_waiter)
        assert p0_res.preempted_count == 0
        assert p1_behind_res.preempted_count == 0
        assert p1_behind_res.queue_wait_ms > 0.0

        # Case C: P1 does NOT preempt another in-flight P1_URGENT (no thrashing)
        p1_a_task = asyncio.create_task(pool.submit(_make_req("p1-peer-a", Priority.P1_URGENT)))
        await _flush_loop_turns()
        await clock.advance_by(250)

        p1_b_task = asyncio.create_task(pool.submit(_make_req("p1-peer-b", Priority.P1_URGENT)))
        await _flush_loop_turns()
        assert len(provider.cancelled_request_ids) == cancelled_before

        await clock.advance_by(2_000)
        p1_a_res, p1_b_res = await asyncio.gather(p1_a_task, p1_b_task)
        assert p1_a_res.preempted_count == 0
        assert p1_b_res.preempted_count == 0
        assert provider.max_active_streams == 1


async def test_anti_starvation_promotes_p3_to_p2_after_two_preemptions() -> None:
    clock = ManualClock(start_ms=0)
    provider = MockStreamingProvider(clock, ttft_ms=100, chunk_interval_ms=100, default_chunks=6)
    cfg = SchedulerConfig(max_concurrency=1, max_preemptions_before_promote=2)

    async with PreemptivePool(provider, clock, cfg) as pool:
        p3_victim = asyncio.create_task(
            pool.submit(_make_req("p3-starving", Priority.P3_DIGEST, channel_id="#alpha"))
        )
        await _flush_loop_turns()
        await clock.advance_by(150)

        # Preemption #1 by P0 -> preempted_count becomes 1 (stays P3)
        p0_first = asyncio.create_task(
            pool.submit(_make_req("p0-1", Priority.P0_FOREGROUND, mock_chunks=2))
        )
        await _flush_loop_turns()
        await clock.advance_by(250)
        await p0_first

        await clock.advance_by(150)
        assert not p3_victim.done()

        # Preemption #2 by P0 -> preempted_count becomes 2 -> promoted to P2_NORMAL!
        p0_second = asyncio.create_task(
            pool.submit(_make_req("p0-2", Priority.P0_FOREGROUND, mock_chunks=2))
        )
        await _flush_loop_turns()

        promoted_events = [e for e in pool.telemetry if e.kind == SlotEventKind.PROMOTED]
        assert len(promoted_events) == 1
        assert promoted_events[0].request_id == "p3-starving"
        assert promoted_events[0].priority == Priority.P2_NORMAL

        await clock.advance_by(250)
        await p0_second
        await clock.advance_by(150)

        # Incoming P2_NORMAL must NOT preempt p3-starving because p3-starving is now P2_NORMAL!
        p2_peer = asyncio.create_task(
            pool.submit(_make_req("p2-late-peer", Priority.P2_NORMAL, mock_chunks=2))
        )
        await _flush_loop_turns()
        await clock.advance_by(2_000)

        victim_res, p2_peer_res = await asyncio.gather(p3_victim, p2_peer)
        assert victim_res.preempted_count == 2
        assert p2_peer_res.preempted_count == 0
        assert pool.stats()["promoted"] == 1


async def test_in_queue_coalescing_merges_waiting_p3_into_single_call() -> None:
    clock = ManualClock(start_ms=0)
    provider = MockStreamingProvider(clock, ttft_ms=100, chunk_interval_ms=50, default_chunks=4)
    cfg = SchedulerConfig(max_concurrency=1, coalesce_high_watermark=6)

    async with PreemptivePool(provider, clock, cfg) as pool:
        blocker = asyncio.create_task(
            pool.submit(
                _make_req("p1-blocker", Priority.P1_URGENT, channel_id="#ops", mock_chunks=5)
            )
        )
        await _flush_loop_turns()
        await clock.advance_by(120)

        burst_ids = [f"p3-burst-{i}" for i in range(7)]
        burst_tasks = [
            asyncio.create_task(
                pool.submit(
                    _make_req(
                        req_id,
                        Priority.P3_DIGEST,
                        user_prompt=f"Message body #{idx}",
                        source=EventSource.IM_GROUP,
                        channel_id="#watercooler",
                        mock_chunks=3,
                    )
                )
            )
            for idx, req_id in enumerate(burst_ids)
        ]
        await _flush_loop_turns()

        await clock.advance_by(3_000)
        _ = await blocker
        burst_results = await asyncio.gather(*burst_tasks)

        assert len(provider.started_requests) == 2
        merged_llm_req = provider.started_requests[1]
        for idx in range(7):
            assert f"Message body #{idx}" in merged_llm_req.user_prompt

        for res in burst_results:
            assert res.coalesced_request_ids == burst_ids
            assert res.content != ""

        coalesced_events = [e for e in pool.telemetry if e.kind == SlotEventKind.COALESCED]
        assert len(coalesced_events) == 6
        assert pool.stats()["coalesced"] == 6


async def test_p2_coalescing_opt_out_preserves_independent_decisions() -> None:
    clock = ManualClock(start_ms=0)
    provider = MockStreamingProvider(clock, ttft_ms=50, default_chunks=1)
    cfg = SchedulerConfig(max_concurrency=1, coalesce_high_watermark=6)

    async with PreemptivePool(provider, clock, cfg) as pool:
        requests = [_make_req(f"decision-{i}", Priority.P2_NORMAL) for i in range(7)]
        for request in requests:
            request.metadata["allow_coalesce"] = False
        tasks = [asyncio.create_task(pool.submit(request)) for request in requests]
        await _flush_loop_turns()
        await clock.advance_by(1_000)
        results = await asyncio.gather(*tasks)

        assert provider.started_requests == requests
        for request, result in zip(requests, results, strict=True):
            assert result.request_id == request.request_id
            assert result.content.strip() == f"{request.request_id}:tok0"
            assert result.coalesced_request_ids == []


async def test_p3_shed_flag_distinguishes_compacted_inference_from_budget_exhaustion() -> None:
    clock = ManualClock(start_ms=0)
    provider = MockStreamingProvider(clock, ttft_ms=50, default_chunks=1)
    cfg = SchedulerConfig(token_budget_per_minute=500, degrade_budget_ratio=0.2)

    async with PreemptivePool(provider, clock, cfg) as pool:
        pool.token_budget.record(420)
        task = asyncio.create_task(pool.submit(_make_req("compacted", Priority.P3_DIGEST)))
        await _flush_loop_turns()
        await clock.advance_by(100)
        compacted = await task
        assert compacted.degraded is True
        assert compacted.shed is False
        assert "compacted:tok0" in compacted.content

        pool.token_budget.record(100)
        shed = await pool.submit(_make_req("shed", Priority.P3_DIGEST))
        assert shed.degraded is True
        assert shed.shed is True
        assert [req.request_id for req in provider.started_requests] == ["compacted"]


async def test_token_budget_backpressure_compaction_and_shedding() -> None:
    clock = ManualClock(start_ms=10_000)
    provider = MockStreamingProvider(clock, ttft_ms=50, chunk_interval_ms=25, default_chunks=3)
    cfg = SchedulerConfig(
        max_concurrency=1,
        token_budget_per_minute=500,
        degrade_budget_ratio=0.2,
        enable_backpressure=True,
        compact_prompt_char_limit=80,
    )

    budget = SlidingTokenBudget(clock, budget_per_minute=500, degrade_ratio=0.2)
    assert budget.remaining_ratio() == pytest.approx(1.0)
    assert not budget.is_pressured()
    budget.record(420)
    assert budget.is_pressured()
    budget.record(100)
    assert budget.remaining_ratio() == 0.0

    async with PreemptivePool(provider, clock, cfg) as pool:
        pool.token_budget.record(420, clock.now_ms())
        assert pool.token_budget.is_pressured()
        assert pool.token_budget.remaining_ratio() > 0.0

        long_text = "word " * 80
        p2_task = asyncio.create_task(
            pool.submit(
                _make_req(
                    "p2-pressured",
                    Priority.P2_NORMAL,
                    user_prompt=long_text,
                    max_tokens=256,
                    estimated_prompt_tokens=20,
                    mock_chunks=2,
                )
            )
        )
        await _flush_loop_turns()
        await clock.advance_by(500)
        p2_res = await p2_task

        assert p2_res.degraded is True
        assert p2_res.shed is False
        sent_p2_req = provider.started_requests[-1]
        assert len(sent_p2_req.user_prompt) <= 80
        assert sent_p2_req.max_tokens == 96

        pool.token_budget.record(200, clock.now_ms())
        assert pool.token_budget.remaining_ratio() == 0.0

        calls_before_shed = len(provider.started_requests)
        p3_shed_res = await pool.submit(_make_req("p3-shed", Priority.P3_DIGEST))
        assert len(provider.started_requests) == calls_before_shed
        assert p3_shed_res.degraded is True
        assert p3_shed_res.content == DEGRADED_SHED_CONTENT
        parsed = json.loads(p3_shed_res.content)
        assert parsed["action"] == "defer_digest"
        assert pool.stats()["shed"] == 1
        assert any(e.kind == SlotEventKind.SHED for e in pool.telemetry)

        p0_task = asyncio.create_task(
            pool.submit(
                _make_req(
                    "p0-unsheddable",
                    Priority.P0_FOREGROUND,
                    source=EventSource.FOREGROUND_CHAT,
                    mock_chunks=2,
                )
            )
        )
        p1_task = asyncio.create_task(
            pool.submit(_make_req("p1-unsheddable", Priority.P1_URGENT, mock_chunks=2))
        )
        await _flush_loop_turns()
        await clock.advance_by(1_000)
        p0_res, p1_res = await asyncio.gather(p0_task, p1_task)
        assert p0_res.degraded is False
        assert p1_res.degraded is False
        assert "p0-unsheddable:tok0" in p0_res.content
        assert "p1-unsheddable:tok0" in p1_res.content

        await clock.advance_by(61_000)
        assert pool.token_budget.remaining_ratio() == pytest.approx(1.0)
        p3_recovered_task = asyncio.create_task(
            pool.submit(_make_req("p3-recovered", Priority.P3_DIGEST, mock_chunks=2))
        )
        await _flush_loop_turns()
        await clock.advance_by(500)
        p3_recovered_res = await p3_recovered_task
        assert p3_recovered_res.degraded is False
        assert "p3-recovered:tok0" in p3_recovered_res.content


async def test_clean_shutdown_leaves_no_dangling_tasks_or_hung_futures() -> None:
    clock = ManualClock(start_ms=0)
    provider = MockStreamingProvider(clock, ttft_ms=500, chunk_interval_ms=200, default_chunks=10)
    baseline_tasks = set(asyncio.all_tasks())

    pool = PreemptivePool(provider, clock, SchedulerConfig(max_concurrency=1))
    await pool.start()

    inflight_task = asyncio.create_task(
        pool.submit(_make_req("inflight-on-stop", Priority.P2_NORMAL))
    )
    queued_task_1 = asyncio.create_task(
        pool.submit(_make_req("queued-on-stop-1", Priority.P3_DIGEST, channel_id="#c1"))
    )
    queued_task_2 = asyncio.create_task(
        pool.submit(_make_req("queued-on-stop-2", Priority.P3_DIGEST, channel_id="#c2"))
    )
    await _flush_loop_turns()
    await clock.advance_by(100)
    assert provider.active_streams == 1

    await pool.stop()
    await _flush_loop_turns()

    assert provider.active_streams == 0
    assert pool.active_slots == 0
    assert pool.state == PoolLifecycleState.IDLE

    for pending in (inflight_task, queued_task_1, queued_task_2):
        assert pending.done()
        with pytest.raises(asyncio.CancelledError):
            await pending

    remaining_tasks = set(asyncio.all_tasks()) - baseline_tasks
    dangling_scheduler_tasks = [
        t for t in remaining_tasks if not t.done() and t is not asyncio.current_task()
    ]
    assert dangling_scheduler_tasks == []


async def test_provider_exception_propagates_and_pool_recovers() -> None:
    clock = ManualClock(start_ms=0)
    provider = MockStreamingProvider(clock, ttft_ms=50, chunk_interval_ms=50, default_chunks=2)
    provider.fail_request_ids.add("bad-req")

    async with PreemptivePool(provider, clock, SchedulerConfig(max_concurrency=1)) as pool:
        bad_task = asyncio.create_task(pool.submit(_make_req("bad-req", Priority.P2_NORMAL)))
        await _flush_loop_turns()
        await clock.advance_by(200)

        with pytest.raises(RuntimeError, match="simulated provider error"):
            await bad_task

        assert pool.stats()["failed"] == 1

        good_task = asyncio.create_task(pool.submit(_make_req("good-req", Priority.P1_URGENT)))
        await _flush_loop_turns()
        await clock.advance_by(500)
        good_res = await good_task
        assert "good-req:tok0" in good_res.content


async def test_disable_preemption_ablation_mode_and_multi_slot_victim_selection() -> None:
    clock = ManualClock(start_ms=0)
    provider = MockStreamingProvider(clock, ttft_ms=100, chunk_interval_ms=100, default_chunks=4)
    no_preempt_cfg = SchedulerConfig(max_concurrency=1, enable_preemption=False)

    async with PreemptivePool(provider, clock, no_preempt_cfg) as pool:
        p3_task = asyncio.create_task(pool.submit(_make_req("p3-ablation", Priority.P3_DIGEST)))
        await _flush_loop_turns()
        await clock.advance_by(150)

        p0_task = asyncio.create_task(
            pool.submit(_make_req("p0-ablation", Priority.P0_FOREGROUND))
        )
        await _flush_loop_turns()
        assert provider.cancelled_request_ids == []

        await clock.advance_by(2_000)
        p3_res, p0_res = await asyncio.gather(p3_task, p0_task)
        assert p3_res.preempted_count == 0
        assert p0_res.preempted_count == 0
        assert p0_res.queue_wait_ms > 0.0
        assert pool.stats()["preempted"] == 0

    clock2 = ManualClock(start_ms=0)
    provider2 = MockStreamingProvider(clock2, ttft_ms=100, chunk_interval_ms=100, default_chunks=5)
    dual_cfg = SchedulerConfig(max_concurrency=2, enable_preemption=True)

    async with PreemptivePool(provider2, clock2, dual_cfg) as dual_pool:
        p1_t = asyncio.create_task(dual_pool.submit(_make_req("slot-p1", Priority.P1_URGENT)))
        p3_t = asyncio.create_task(dual_pool.submit(_make_req("slot-p3", Priority.P3_DIGEST)))
        await _flush_loop_turns()
        await clock2.advance_by(150)
        assert provider2.active_streams == 2

        p0_t = asyncio.create_task(dual_pool.submit(_make_req("slot-p0", Priority.P0_FOREGROUND)))
        await _flush_loop_turns()
        assert provider2.max_active_streams == 2
        assert provider2.cancelled_request_ids == ["slot-p3"]

        await clock2.advance_by(2_500)
        p1_r, p3_r, p0_r = await asyncio.gather(p1_t, p3_t, p0_t)
        assert p1_r.preempted_count == 0
        assert p3_r.preempted_count == 1
        assert p0_r.preempted_count == 0
        assert dual_pool.max_observed_active_slots == 2


async def test_direct_coalesce_pending_preserves_distinct_channels_and_none_source() -> None:
    events: list[SlotEvent] = []
    queue = AdaptivePriorityQueue(coalesce_high_watermark=4, on_slot_event=events.append)

    await queue.enqueue(
        _make_req("ch-a-1", Priority.P3_DIGEST, channel_id="#a", user_prompt="A1"),
        now_ms=10,
    )
    await queue.enqueue(
        _make_req("no-src", Priority.P3_DIGEST, source=None, channel_id="#a", user_prompt="NS"),
        now_ms=20,
    )
    await queue.enqueue(
        _make_req("ch-b-1", Priority.P3_DIGEST, channel_id="#b", user_prompt="B1"),
        now_ms=30,
    )
    await queue.enqueue(
        _make_req("ch-a-2", Priority.P3_DIGEST, channel_id="#a", user_prompt="A2"),
        now_ms=40,
    )

    assert queue.size() == 4
    emitted = await queue.coalesce_pending(high_watermark=4, now_ms=50)
    assert len(emitted) == 1
    assert emitted[0].kind == SlotEventKind.COALESCED
    assert emitted[0].request_id == "ch-a-2"
    assert queue.size() == 3

    first = await queue.pop_next()
    second = await queue.pop_next()
    third = await queue.pop_next()
    assert first is not None and first.coalesced_request_ids == ["ch-a-1", "ch-a-2"]
    assert "A1" in first.request.user_prompt and "A2" in first.request.user_prompt
    assert second is not None and second.request.request_id == "no-src"
    assert third is not None and third.request.request_id == "ch-b-1"


async def test_p0_01_concurrent_stop_and_start_serialization() -> None:
    """P0-01: Concurrent stop() and start() must never overlap two worker generations."""
    clock = ManualClock(start_ms=0)
    provider = MockStreamingProvider(clock, ttft_ms=100, chunk_interval_ms=100, default_chunks=5)
    pool = PreemptivePool(provider, clock, SchedulerConfig(max_concurrency=1))
    await pool.start()

    old_inflight = asyncio.create_task(pool.submit(_make_req("gen1-req", Priority.P2_NORMAL)))
    await _flush_loop_turns()
    await clock.advance_by(120)
    assert provider.active_streams == 1

    # Race stop() and start() simultaneously
    await asyncio.gather(pool.stop(), pool.start())
    await _flush_loop_turns()

    assert old_inflight.done()
    with pytest.raises(asyncio.CancelledError):
        await old_inflight

    # Pool is now cleanly RUNNING in generation 2; submit two concurrent tasks and verify max==1
    t1 = asyncio.create_task(pool.submit(_make_req("gen2-a", Priority.P1_URGENT, mock_chunks=3)))
    t2 = asyncio.create_task(pool.submit(_make_req("gen2-b", Priority.P0_FOREGROUND, mock_chunks=3)))
    await _flush_loop_turns()
    await clock.advance_by(1_500)
    r1, r2 = await asyncio.gather(t1, t2)
    assert r1.request_id == "gen2-a"
    assert r2.request_id == "gen2-b"
    assert provider.max_observed_concurrency == 1

    await pool.stop()
    assert provider.active_streams == 0


async def test_p1_02_caller_cancellation_queued_and_executing_releases_slot() -> None:
    """P1-02: Cancelled callers purge before coalescing and cancel active streams immediately."""
    clock = ManualClock(start_ms=0)
    provider = MockStreamingProvider(clock, ttft_ms=100, chunk_interval_ms=100, default_chunks=8)
    cfg = SchedulerConfig(max_concurrency=1, coalesce_high_watermark=4)

    async with PreemptivePool(provider, clock, cfg) as pool:
        # 1. Cancel an executing P0 request -> stream aborts without requeue, freeing slot for next P0
        p0_cancelled = asyncio.create_task(
            pool.submit(_make_req("p0-abandoned", Priority.P0_FOREGROUND, mock_chunks=10))
        )
        await _flush_loop_turns()
        await clock.advance_by(250)
        assert provider.active_streams == 1

        p0_cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await p0_cancelled
        await _flush_loop_turns()

        assert provider.active_streams == 0
        assert pool.stats()["requeued"] == 0

        # Subsequent P0 starts immediately with 0 queue wait
        p0_next = asyncio.create_task(
            pool.submit(_make_req("p0-next", Priority.P0_FOREGROUND, mock_chunks=2))
        )
        await _flush_loop_turns()

        # While p0-next occupies the slot, submit 3 P3 requests and cancel the middle one BEFORE coalescing
        q1 = asyncio.create_task(
            pool.submit(_make_req("q-1", Priority.P3_DIGEST, channel_id="#c", user_prompt="KEEP_ONE"))
        )
        q2_withdrawn = asyncio.create_task(
            pool.submit(_make_req("q-2", Priority.P3_DIGEST, channel_id="#c", user_prompt="WITHDRAWN_TWO"))
        )
        await _flush_loop_turns()
        q2_withdrawn.cancel()
        with pytest.raises(asyncio.CancelledError):
            await q2_withdrawn

        q3 = asyncio.create_task(
            pool.submit(_make_req("q-3", Priority.P3_DIGEST, channel_id="#c", user_prompt="KEEP_THREE"))
        )
        q4 = asyncio.create_task(
            pool.submit(_make_req("q-4", Priority.P3_DIGEST, channel_id="#c", user_prompt="KEEP_FOUR"))
        )
        q5 = asyncio.create_task(
            pool.submit(_make_req("q-5", Priority.P3_DIGEST, channel_id="#c", user_prompt="KEEP_FIVE"))
        )
        await _flush_loop_turns()

        await clock.advance_by(3_000)
        p0_next_res = await p0_next
        assert p0_next_res.queue_wait_ms == 0.0

        r1, r3, r4, r5 = await asyncio.gather(q1, q3, q4, q5)
        assert r1.coalesced_request_ids == ["q-1", "q-3", "q-4", "q-5"]
        assert "q-2" not in r3.coalesced_request_ids
        assert "WITHDRAWN_TWO" not in provider.started_requests[-1].user_prompt
        assert "KEEP_ONE" in provider.started_requests[-1].user_prompt
        assert "KEEP_FIVE" in provider.started_requests[-1].user_prompt


async def test_p1_03_simultaneous_p0_arrivals_with_partially_idle_multi_slot_pool() -> None:
    """P1-03: With max_concurrency=2 (1 running P3 + 1 idle), 2 simultaneous P0s must preempt P3."""
    clock = ManualClock(start_ms=0)
    provider = MockStreamingProvider(clock, ttft_ms=100, chunk_interval_ms=100, default_chunks=8)
    cfg = SchedulerConfig(max_concurrency=2, enable_preemption=True)

    async with PreemptivePool(provider, clock, cfg) as pool:
        p3_task = asyncio.create_task(
            pool.submit(_make_req("p3-sole-occupant", Priority.P3_DIGEST, mock_chunks=8))
        )
        await _flush_loop_turns()
        await clock.advance_by(250)
        assert provider.active_streams == 1  # Slot 0 runs P3; Slot 1 is idle!

        # Submit TWO P0 requests in the exact same tick
        p0_a = asyncio.create_task(
            pool.submit(_make_req("p0-simul-a", Priority.P0_FOREGROUND, mock_chunks=2))
        )
        p0_b = asyncio.create_task(
            pool.submit(_make_req("p0-simul-b", Priority.P0_FOREGROUND, mock_chunks=2))
        )
        await _flush_loop_turns()

        # P3 MUST have been preempted immediately so both P0s run concurrently!
        assert provider.cancelled_request_ids == ["p3-sole-occupant"]
        assert provider.max_observed_concurrency == 2

        await clock.advance_by(250)
        assert p0_a.done() and p0_b.done()
        res_a, res_b = await asyncio.gather(p0_a, p0_b)
        assert res_a.queue_wait_ms == 0.0
        assert res_b.queue_wait_ms == 0.0

        await clock.advance_by(1_500)
        p3_res = await p3_task
        assert p3_res.preempted_count == 1


async def test_p1_04_telemetry_callback_exception_isolated() -> None:
    """P1-04: Exceptions in user on_slot_event callback must never kill workers or strand futures."""
    clock = ManualClock(start_ms=0)
    provider = MockStreamingProvider(clock, ttft_ms=50, chunk_interval_ms=50, default_chunks=2)

    def flaky_callback(event: SlotEvent) -> None:
        if event.kind == SlotEventKind.COMPLETED:
            raise RuntimeError("boom inside telemetry sink")

    async with PreemptivePool(
        provider,
        clock,
        SchedulerConfig(max_concurrency=1),
        on_slot_event=flaky_callback,
    ) as pool:
        t1 = asyncio.create_task(pool.submit(_make_req("cb-1", Priority.P1_URGENT)))
        await _flush_loop_turns()
        await clock.advance_by(300)
        r1 = await t1
        assert "cb-1:tok0" in r1.content
        assert pool.stats()["telemetry_errors"] == 1

        # Slot worker must remain healthy for subsequent submissions
        t2 = asyncio.create_task(pool.submit(_make_req("cb-2", Priority.P0_FOREGROUND)))
        await _flush_loop_turns()
        await clock.advance_by(300)
        r2 = await t2
        assert "cb-2:tok0" in r2.content
        assert pool.stats()["telemetry_errors"] == 2


async def test_p1_06_interrupted_stream_tokens_counted_in_budget() -> None:
    """P1-06: Preempted/failed partial inference tokens count toward SlidingTokenBudget & wasted_tokens."""
    clock = ManualClock(start_ms=0)
    provider = MockStreamingProvider(clock, ttft_ms=100, chunk_interval_ms=100, default_chunks=6)
    cfg = SchedulerConfig(
        max_concurrency=1,
        token_budget_per_minute=300,
        degrade_budget_ratio=0.2,
        enable_backpressure=True,
    )

    async with PreemptivePool(provider, clock, cfg) as pool:
        # P3 has estimated_prompt_tokens=280; after 250ms it emits 2 chunks (282 tokens consumed)
        p3_big = asyncio.create_task(
            pool.submit(
                _make_req(
                    "p3-heavy",
                    Priority.P3_DIGEST,
                    estimated_prompt_tokens=280,
                    mock_chunks=6,
                )
            )
        )
        await _flush_loop_turns()
        await clock.advance_by(250)
        assert pool.token_budget.used_tokens() == 282

        # Preempt with a P0 task (estimated_prompt_tokens=30 -> pushes total spend > 300!)
        p0_interrupter = asyncio.create_task(
            pool.submit(
                _make_req(
                    "p0-push-over-budget",
                    Priority.P0_FOREGROUND,
                    estimated_prompt_tokens=30,
                    mock_chunks=2,
                )
            )
        )
        await _flush_loop_turns()
        assert pool.stats()["wasted_tokens"] == 282

        await clock.advance_by(300)
        _ = await p0_interrupter
        assert pool.token_budget.remaining_ratio() == 0.0

        # Because the interrupted P3 tokens counted against budget, requeued P3 now sheds cleanly!
        p3_res = await p3_big
        assert p3_res.degraded is True
        assert p3_res.shed is True
        assert p3_res.content == DEGRADED_SHED_CONTENT
        assert pool.stats()["shed"] == 1


async def test_p1_07_coalescing_compatibility_and_fair_compaction() -> None:
    """P1-07/P2-06: Incompatible system_prompts stay separate; compacted merged prompt keeps all parts."""
    clock = ManualClock(start_ms=0)
    provider = MockStreamingProvider(clock, ttft_ms=50, chunk_interval_ms=25, default_chunks=2)
    cfg = SchedulerConfig(
        max_concurrency=1,
        coalesce_high_watermark=3,
        token_budget_per_minute=500,
        degrade_budget_ratio=0.3,
        enable_backpressure=True,
        compact_prompt_char_limit=110,
    )

    async with PreemptivePool(provider, clock, cfg) as pool:
        # Put budget under pressure (remaining_ratio == 0.2 <= 0.3)
        pool.token_budget.record(400, clock.now_ms())

        blocker = asyncio.create_task(
            pool.submit(_make_req("p0-hold", Priority.P0_FOREGROUND, estimated_prompt_tokens=5))
        )
        await _flush_loop_turns()

        # Two compatible P2 requests + one P2 with a DIFFERENT system_prompt on the same channel
        part1_task = asyncio.create_task(
            pool.submit(
                _make_req(
                    "compat-1",
                    Priority.P2_NORMAL,
                    system_prompt="SYS_A",
                    channel_id="#team",
                    user_prompt="ALPHA_HEADER " + ("detail_a " * 20),
                    estimated_prompt_tokens=10,
                )
            )
        )
        part2_task = asyncio.create_task(
            pool.submit(
                _make_req(
                    "compat-2",
                    Priority.P2_NORMAL,
                    system_prompt="SYS_A",
                    channel_id="#team",
                    user_prompt="BETA_HEADER " + ("detail_b " * 20),
                    estimated_prompt_tokens=10,
                )
            )
        )
        incompat_task = asyncio.create_task(
            pool.submit(
                _make_req(
                    "incompat-sys",
                    Priority.P2_NORMAL,
                    system_prompt="SYS_DIFFERENT",
                    channel_id="#team",
                    user_prompt="GAMMA_STANDALONE",
                    estimated_prompt_tokens=10,
                )
            )
        )
        await _flush_loop_turns()
        await clock.advance_by(1_500)

        _ = await blocker
        r_c1, r_c2, r_inc = await asyncio.gather(part1_task, part2_task, incompat_task)

        # Incompatible system_prompt was NOT merged with SYS_A requests
        assert r_c1.coalesced_request_ids == ["compat-1", "compat-2"]
        assert r_c2.coalesced_request_ids == ["compat-1", "compat-2"]
        assert r_inc.coalesced_request_ids == []
        assert len(provider.started_requests) == 3

        compacted_merged_prompt = provider.started_requests[1].user_prompt
        assert len(compacted_merged_prompt) <= 110
        # BOTH constituents must be represented in the compacted merged prompt!
        assert "ALPHA_HEADER" in compacted_merged_prompt
        assert "BETA_HEADER" in compacted_merged_prompt

    # Also verify extreme compaction splits overflow constituents rather than dropping them
    tight_clock = ManualClock(start_ms=0)
    tight_provider = MockStreamingProvider(tight_clock, ttft_ms=40, chunk_interval_ms=20, default_chunks=2)
    tight_cfg = SchedulerConfig(
        max_concurrency=1,
        coalesce_high_watermark=3,
        token_budget_per_minute=500,
        degrade_budget_ratio=0.3,
        enable_backpressure=True,
        compact_prompt_char_limit=48,
    )
    async with PreemptivePool(tight_provider, tight_clock, tight_cfg) as tight_pool:
        tight_pool.token_budget.record(400, tight_clock.now_ms())
        hold = asyncio.create_task(
            tight_pool.submit(_make_req("hold", Priority.P0_FOREGROUND, estimated_prompt_tokens=5))
        )
        await _flush_loop_turns()

        overflow_tasks = [
            asyncio.create_task(
                tight_pool.submit(
                    _make_req(
                        f"ov-{idx}",
                        Priority.P2_NORMAL,
                        channel_id="#split",
                        user_prompt=f"PART{idx}_PAYLOAD_BODY_TEXT_LONG",
                        estimated_prompt_tokens=5,
                    )
                )
            )
            for idx in range(4)
        ]
        await _flush_loop_turns()
        await tight_clock.advance_by(2_000)
        _ = await hold
        ov_results = await asyncio.gather(*overflow_tasks)
        assert len(ov_results) == 4
        combined_sent = "\n".join(r.user_prompt for r in tight_provider.started_requests[1:])
        for idx in range(4):
            assert f"PART{idx}" in combined_sent


async def test_p2_04_no_promotion_thrashing_when_victim_would_promote_to_incoming() -> None:
    """P2-04: Do not preempt P3 for P2 when P3 would immediately promote to P2 and beat P2 by seq."""
    clock = ManualClock(start_ms=0)
    provider = MockStreamingProvider(clock, ttft_ms=100, chunk_interval_ms=100, default_chunks=4)
    cfg = SchedulerConfig(max_concurrency=1, max_preemptions_before_promote=1)

    async with PreemptivePool(provider, clock, cfg) as pool:
        p3_task = asyncio.create_task(pool.submit(_make_req("p3-early", Priority.P3_DIGEST)))
        await _flush_loop_turns()
        await clock.advance_by(150)

        # Incoming P2 would promote p3-early to P2 (with older seq), so pool must NOT preempt!
        p2_task = asyncio.create_task(pool.submit(_make_req("p2-arrives", Priority.P2_NORMAL)))
        await _flush_loop_turns()
        assert provider.cancelled_request_ids == []

        await clock.advance_by(1_500)
        p3_res, p2_res = await asyncio.gather(p3_task, p2_task)
        assert p3_res.preempted_count == 0
        assert p2_res.preempted_count == 0

        # By contrast, incoming P1_URGENT DOES preempt P3 (projected P2 > P1) and promotes it!
        p3_second = asyncio.create_task(pool.submit(_make_req("p3-promotable", Priority.P3_DIGEST)))
        await _flush_loop_turns()
        await clock.advance_by(150)

        p1_task = asyncio.create_task(pool.submit(_make_req("p1-arrives", Priority.P1_URGENT)))
        await _flush_loop_turns()
        assert provider.cancelled_request_ids == ["p3-promotable"]

        await clock.advance_by(1_500)
        p3_sec_res, p1_res = await asyncio.gather(p3_second, p1_task)
        assert p1_res.preempted_count == 0
        assert p3_sec_res.preempted_count == 1
        assert pool.stats()["promoted"] == 1


async def test_compaction_preserves_l2_event_section_over_historical_memory() -> None:
    """Codex P1-D: backpressure compaction drops optional memory before truncating `[EVENT]`."""
    clock = ManualClock(start_ms=0)
    provider = MockStreamingProvider(clock, ttft_ms=50, chunk_interval_ms=25, default_chunks=1)
    cfg = SchedulerConfig(
        max_concurrency=1,
        token_budget_per_minute=500,
        degrade_budget_ratio=0.5,
        enable_backpressure=True,
        compact_prompt_char_limit=220,
    )
    structured_prompt = (
        "[CONTEXT]\nfocus_state=deep_work | source=email | channel_id=inbox | priority=P2_NORMAL\n\n"
        "[CROSS-SOURCE MEMORY]\n"
        + ("- [CROSS-SOURCE] im_group:#ops (u=5): P0 production outage 503 rollback\n" * 6)
        + "\n\n[EVENT]\nPlease review the quarterly documentation checklist by Friday."
    )
    async with PreemptivePool(provider, clock, cfg) as pool:
        pool.token_budget.record(350, clock.now_ms())
        task = asyncio.create_task(
            pool.submit(
                _make_req(
                    "l2-compact",
                    Priority.P2_NORMAL,
                    user_prompt=structured_prompt,
                    estimated_prompt_tokens=20,
                )
            )
        )
        await _flush_loop_turns()
        await clock.advance_by(500)
        res = await task

    assert res.degraded is True
    assert res.shed is False
    sent_prompt = provider.started_requests[-1].user_prompt
    assert len(sent_prompt) <= 220
    assert "[EVENT]\n" in sent_prompt
    assert "quarterly documentation checklist" in sent_prompt
    assert "P0 production outage 503" not in sent_prompt


async def test_codex_sprint2_p2_2_coalescing_and_runtime_preserve_privacy_sensitivity() -> None:
    """Codex Sprint 2 P2-2: merged scheduler items keep privacy_sensitive=True and runtime opts out."""
    from cool_breeze.core import EventEpisode, build_llm_request_for_episode

    clock = ManualClock(start_ms=0)
    provider = MockStreamingProvider(clock, ttft_ms=100, chunk_interval_ms=50, default_chunks=3)
    cfg = SchedulerConfig(max_concurrency=1, coalesce_high_watermark=2)

    async with PreemptivePool(provider, clock, cfg) as pool:
        blocker = asyncio.create_task(
            pool.submit(_make_req("p1-hold", Priority.P1_URGENT, channel_id="#ops", mock_chunks=4))
        )
        await _flush_loop_turns()
        await clock.advance_by(120)

        pub_req = _make_req(
            "p3-pub",
            Priority.P3_DIGEST,
            user_prompt="public status ping",
            source=EventSource.IM_GROUP,
            channel_id="#mix",
        )
        pub_req.metadata["privacy_sensitive"] = False
        priv_req = _make_req(
            "p3-priv",
            Priority.P3_DIGEST,
            user_prompt="private HR confidential details",
            source=EventSource.IM_GROUP,
            channel_id="#mix",
        )
        priv_req.metadata["privacy_sensitive"] = True

        t_pub = asyncio.create_task(pool.submit(pub_req))
        t_priv = asyncio.create_task(pool.submit(priv_req))
        await _flush_loop_turns()
        await clock.advance_by(2_000)

        _ = await blocker
        await asyncio.gather(t_pub, t_priv)
        assert len(provider.started_requests) == 2
        merged_req = provider.started_requests[1]
        assert "private HR confidential details" in merged_req.user_prompt
        assert merged_req.metadata.get("privacy_sensitive") is True

    # Runtime helper disables scheduler coalescing on sensitive episodes
    from cool_breeze.core import FocusState

    priv_ep = EventEpisode(
        episode_id="ep-priv-rt",
        source=EventSource.EMAIL,
        channel_id="hr",
        window_start_ms=1_000,
        window_end_ms=1_000,
        event_ids=["ev-1"],
        merged_text="confidential payroll update",
        raw_count=1,
        priority=Priority.P2_NORMAL,
        metadata={"privacy_sensitive": True},
    )
    rt_req = build_llm_request_for_episode(priv_ep, focus_state=FocusState.IDLE)
    assert rt_req.metadata.get("privacy_sensitive") is True
    assert rt_req.metadata.get("allow_coalesce") is False
