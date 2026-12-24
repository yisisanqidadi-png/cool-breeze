"""End-to-end integration and regression tests for Cool Breeze v0.1."""

from __future__ import annotations

import asyncio
import subprocess
import sys
from pathlib import Path

import pytest

from cool_breeze.cli import _format_signed_pct_delta, format_comparison_table
from cool_breeze.core import (
    CoolBreezeRuntime,
    EventSource,
    FocusState,
    ManualClock,
    RawEvent,
    ScaledClock,
    load_jsonl_events,
    load_replay_config,
    run_replay_benchmark,
)
from cool_breeze.core.runtime import RuntimeLifecycleState
from cool_breeze.funnel import L0Config
from cool_breeze.llm import ThrottledSimProvider
from cool_breeze.scheduler import SchedulerConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = REPO_ROOT / "datasets" / "mini_burst_preemption.jsonl"
REPLAY_CFG_PATH = REPO_ROOT / "configs" / "replay_sim.yaml"


@pytest.mark.parametrize(
    "module_name",
    [
        "cool_breeze.scheduler",
        "cool_breeze.funnel",
        "cool_breeze.llm",
        "cool_breeze.memory",
        "cool_breeze.core",
        "cool_breeze.cli",
    ],
)
def test_fresh_interpreter_public_package_imports(module_name: str) -> None:
    """Regression test for P1-01: every public package must import cleanly in any order."""
    proc = subprocess.run(
        [sys.executable, "-c", f"import {module_name}"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Import {module_name} failed:\n{proc.stderr}"


@pytest.mark.asyncio
async def test_manual_clock_concurrent_advances_never_move_backward() -> None:
    """Regression test for P2-01: concurrent advance_to calls serialize monotonically."""
    clock = ManualClock(start_ms=0)
    woke_at: list[int] = []

    async def sleeper() -> None:
        await clock.sleep(0.01)
        woke_at.append(clock.now_ms())

    task = asyncio.create_task(sleeper())
    await asyncio.sleep(0)

    r1, r2 = await asyncio.gather(clock.advance_to(15), clock.advance_to(25))
    await task
    assert woke_at == [10]
    assert r1 == 15
    assert r2 == 25
    assert clock.now_ms() == 25


@pytest.mark.asyncio
async def test_replay_benchmark_three_way_matched_cohorts() -> None:
    """Verify matched-cohort B0 vs B2 (no preempt) vs B3-v0.1 (preemptive) from YAML config."""
    cfg, cfg_dataset = load_replay_config(REPLAY_CFG_PATH)
    assert cfg_dataset is not None and cfg_dataset.exists()
    events = load_jsonl_events(cfg_dataset)
    assert len(events) >= 500

    naive = await run_replay_benchmark(events, mode="naive", config=cfg)
    no_preempt = await run_replay_benchmark(events, mode="no_preemption", config=cfg)
    breeze = await run_replay_benchmark(events, mode="cool_breeze", config=cfg)

    # Strict concurrency=1 invariant across all three runs.
    assert naive.max_observed_concurrency == 1
    assert no_preempt.max_observed_concurrency == 1
    assert breeze.max_observed_concurrency == 1

    # Matched cohorts: all 8 foreground queries and all 6 ground-truth interrupts evaluated identically.
    assert naive.p0_total == no_preempt.p0_total == breeze.p0_total == 8
    assert naive.p0_served == no_preempt.p0_served == breeze.p0_served == 8
    assert naive.gt_urgent_total == no_preempt.gt_urgent_total == breeze.gt_urgent_total == 6
    assert naive.gt_urgent_served == no_preempt.gt_urgent_served == breeze.gt_urgent_served == 6
    assert breeze.gt_urgent_missed == 0

    # L0 noise/duplicate suppression & token savings (> 60% under calibrated Arc 130T speed).
    assert breeze.l0_dropped_noise > 50
    assert breeze.compression_ratio >= 3.8
    assert breeze.total_tokens < naive.total_tokens * 0.40

    # P0 foreground P95 beats BOTH B0 FIFO (>100x) AND B2 No-Preemption (pure preemption gain).
    assert breeze.p0_p95_ms < naive.p0_p95_ms * 0.05
    assert breeze.p0_p95_ms < no_preempt.p0_p95_ms
    assert breeze.p0_p95_ms < 3_000.0
    assert breeze.preemptions > 0
    assert no_preempt.preemptions == 0

    # Matched ground-truth urgent P95 (including the 2 subtle events) still dramatically beats B0.
    assert breeze.gt_urgent_p95_ms < naive.gt_urgent_p95_ms * 0.10
    # Explicit L0 fast-tracked P1 lane completes promptly.
    assert breeze.p1_lane_count >= 4
    assert breeze.p1_lane_p95_ms < 4_500.0

    # Focus state transitions tracked cleanly without burning LLM calls.
    assert breeze.focus_updates == 6
    assert breeze.final_focus_state == FocusState.IDLE


@pytest.mark.asyncio
async def test_replay_rejects_unsorted_timestamps_and_formats_zero_baselines_cleanly() -> None:
    """Regression tests for P2-08 (unsorted timestamps) and P2-12 (zero-baseline formatting)."""
    unsorted = [
        RawEvent(
            event_id="e1",
            timestamp_ms=30_000,
            source=EventSource.IM_GROUP,
            channel_id="#c",
            sender="a",
            content="first",
        ),
        RawEvent(
            event_id="e2",
            timestamp_ms=0,
            source=EventSource.IM_GROUP,
            channel_id="#c",
            sender="a",
            content="second",
        ),
    ]
    with pytest.raises(ValueError, match="non-decreasing"):
        await run_replay_benchmark(unsorted, mode="cool_breeze")

    focus_only = [
        RawEvent(
            event_id="f1",
            timestamp_ms=0,
            source=EventSource.FOCUS_STATE,
            channel_id="desktop",
            sender="win",
            content="idle",
            metadata={"focus_state": "idle"},
        )
    ]
    n = await run_replay_benchmark(focus_only, mode="naive")
    b2 = await run_replay_benchmark(focus_only, mode="no_preemption")
    b3 = await run_replay_benchmark(focus_only, mode="cool_breeze")
    table = format_comparison_table(n, b2, b3)
    assert "N/A" in table
    assert "--%" not in table
    assert _format_signed_pct_delta(0, 0) == "N/A"
    assert _format_signed_pct_delta(100, 112.1) == "+12.1%"
    assert _format_signed_pct_delta(100, 32.0) == "-68.0%"


@pytest.mark.asyncio
async def test_cool_breeze_runtime_lifecycle_idempotency_and_foreground_drain() -> None:
    """Regression tests for P1-09: idempotent start, foreground tracking, safe drain."""
    clock = ScaledClock(start_ms=0, speedup=50.0)
    provider = ThrottledSimProvider(
        clock=clock,
        ttft_ms=200.0,
        decode_tokens_per_sec=20.0,
        default_output_tokens=60,
    )
    runtime = CoolBreezeRuntime(
        provider=provider,
        clock=clock,
        l0_config=L0Config(window_idle_ms=100, window_max_ms=200, window_max_events=2),
        scheduler_config=SchedulerConfig(max_concurrency=1, enable_preemption=True),
    )

    await runtime.start()
    # Second start() must be idempotent (no duplicate subscriptions).
    await runtime.start()
    assert runtime.bus.subscriber_count == 1
    assert runtime.state == RuntimeLifecycleState.RUNNING

    try:
        await runtime.publish(
            RawEvent(
                event_id="f-1",
                timestamp_ms=clock.now_ms(),
                source=EventSource.FOCUS_STATE,
                channel_id="desktop",
                sender="win_focus",
                content="Entered deep work",
                metadata={"focus_state": "deep_work"},
            )
        )

        for i in range(2):
            await runtime.publish(
                RawEvent(
                    event_id=f"bg-{i}",
                    timestamp_ms=clock.now_ms(),
                    source=EventSource.IM_GROUP,
                    channel_id="#watercooler",
                    sender=f"user-{i}",
                    content=f"聊一下今天中午吃什么菜系比较划算 {i}",
                )
            )

        await clock.sleep(0.35)
        fg_task = asyncio.create_task(runtime.submit_foreground("帮我查一下有没有生产告警"))
        await asyncio.sleep(0)

        # drain_and_stop must wait for tracked foreground query instead of cancelling it!
        await runtime.drain_and_stop()
        fg_result = await fg_task
        assert fg_result.content
        assert runtime.focus_state == FocusState.DEEP_WORK
        assert runtime.state == RuntimeLifecycleState.STOPPED
    finally:
        if runtime.pool.active_slots > 0:
            await runtime.pool.stop()

    assert provider.active_streams == 0
    assert provider.max_observed_concurrency == 1
    assert not runtime.errors
    assert len(runtime.results) >= 1

    # Submissions after stop must be rejected cleanly.
    with pytest.raises(RuntimeError):
        await runtime.submit_foreground("after stop")

    pending = [
        t
        for t in asyncio.all_tasks()
        if t is not asyncio.current_task()
        and t.get_name().startswith(("cool-breeze-", "cb-ep-", "cb-fg-"))
    ]
    assert not pending
