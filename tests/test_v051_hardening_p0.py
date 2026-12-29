"""Regression coverage for v0.5.1 runtime, offloading, and privacy fixes."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path
from unittest.mock import Mock

import pytest

from cool_breeze.adapters.recorder import TraceRecorder, TraceRecorderConfig
from cool_breeze.core.bus import EventBus
from cool_breeze.core.clock import ManualClock, RealClock
from cool_breeze.core.runtime import (
    CoolBreezeRuntime,
    RuntimeLifecycleState,
    build_llm_request_for_episode,
)
from cool_breeze.core.schemas import (
    DecisionRecord,
    EventEpisode,
    EventSource,
    FocusState,
    RawEvent,
    ReminderAction,
    UserFeedback,
)
from cool_breeze.funnel.l0_coalescer import L0Coalescer, L0Config
from cool_breeze.funnel.l1_scorer import L1Config, L1Scorer
from cool_breeze.funnel.l2_decider import L2Config
from cool_breeze.funnel.neural_backend import NeuralEmbeddingBackend
from cool_breeze.llm.sim_provider import ThrottledSimProvider
from cool_breeze.memory.preference import PreferenceConfig, PreferenceEngine
from cool_breeze.memory.store import MemoryStore
from cool_breeze.memory.working_memory import WorkingMemory
from cool_breeze.scheduler.preemptive_pool import SchedulerConfig


def _episode(key: str, source: EventSource = EventSource.EMAIL) -> EventEpisode:
    return EventEpisode(
        episode_id=key,
        event_ids=[key],
        source=source,
        channel_id="work",
        window_start_ms=0,
        window_end_ms=0,
        raw_count=1,
        merged_text=f"Please review proposal {key}",
    )


async def _settle() -> None:
    for _ in range(32):
        await asyncio.sleep(0)


@pytest.mark.parametrize("failure", ["deadline", "flush"])
async def test_timer_sleeps_on_failure_then_stays_idle_without_polling(
    failure: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = ManualClock()
    runtime = CoolBreezeRuntime(ThrottledSimProvider(clock), clock, enable_sprint1=True)
    error = RuntimeError("database unavailable")
    deadline = Mock(side_effect=[error, error, None] if failure == "deadline" else [0, 0, None])
    flush = Mock(side_effect=error)
    monkeypatch.setattr(runtime.preference_engine, "next_deferred_deadline_ms", deadline)
    monkeypatch.setattr(runtime.l2_decider, "flush_aged_deferred", flush)
    await runtime.start()
    try:
        await _settle()
        assert deadline.call_count == 1
        assert clock.next_waiter_ms() == 500
        await clock.advance_to(499)
        await _settle()
        assert deadline.call_count == 1
        await clock.advance_to(500)
        await _settle()
        assert deadline.call_count == 2
        assert clock.next_waiter_ms() == 1500
        await clock.advance_to(1500)
        await _settle()
        assert runtime.errors == [error, error]
        assert runtime._deferred_retry_after_ms is None
        assert runtime._deferred_retry_attempts == 0
        assert clock.next_waiter_ms() is None
        await clock.advance_by(60_000)
        await _settle()
        assert deadline.call_count == 3
        assert flush.call_count == (2 if failure == "flush" else 0)
    finally:
        await runtime.drain_and_stop()


async def test_foreground_cancellation_releases_the_only_slot() -> None:
    clock = ManualClock()
    provider = ThrottledSimProvider(clock)
    runtime = CoolBreezeRuntime(
        provider, clock, scheduler_config=SchedulerConfig(max_concurrency=1)
    )
    await runtime.start()
    try:
        first = asyncio.create_task(runtime.submit_foreground("abandoned", "first"))
        await _settle()
        assert runtime.pool.active_slots == provider.active_streams == 1
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        await _settle()
        assert provider.cancelled_requests == 1
        assert runtime.pool.active_slots == provider.active_streams == 0
        assert not runtime._inflight
        second = asyncio.create_task(
            runtime.submit_foreground("next", "second", metadata={"sim_output_tokens": 1})
        )
        await _settle()
        assert provider.started_requests == 2
        await clock.step_next()
        assert (await asyncio.wait_for(second, 2)).request_id == "second"
    finally:
        await runtime.drain_and_stop()


@pytest.mark.parametrize("cancel", [True, False])
async def test_partial_start_stops_workers_and_allows_retry(
    cancel: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = ManualClock()
    runtime = CoolBreezeRuntime(ThrottledSimProvider(clock), clock)
    entered = asyncio.Event()

    async def fail_before_ready(*args, **kwargs) -> None:
        entered.set()
        if not cancel:
            raise RuntimeError("subscription failed")
        await asyncio.Event().wait()

    with monkeypatch.context() as patch:
        patch.setattr(runtime.coalescer, "run", fail_before_ready)
        starting = asyncio.create_task(runtime.start())
        await asyncio.wait_for(entered.wait(), 2)
        if cancel:
            starting.cancel()
        with pytest.raises(asyncio.CancelledError if cancel else RuntimeError):
            await asyncio.wait_for(starting, 2)
    assert runtime.state == RuntimeLifecycleState.IDLE
    assert runtime._funnel_task is None
    assert not runtime.pool._worker_tasks
    await runtime.start()
    await runtime.drain_and_stop()


async def test_pool_stop_failure_propagates_after_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = ManualClock()
    runtime = CoolBreezeRuntime(ThrottledSimProvider(clock), clock, enable_sprint1=True)
    stop = runtime.pool.stop

    async def failing_stop() -> None:
        await stop()
        raise RuntimeError("pool shutdown failed")

    monkeypatch.setattr(runtime.pool, "stop", failing_stop)
    await runtime.start()
    with pytest.raises(RuntimeError, match="pool shutdown failed"):
        await runtime.drain_and_stop()
    assert runtime.state == RuntimeLifecycleState.STOPPED
    assert runtime.memory_store._connection is None


@pytest.mark.parametrize("limit", [0, 2, None])
async def test_all_audit_lists_retain_only_the_newest_entries(limit: int | None) -> None:
    clock = ManualClock()

    def fail_eval(evaluation) -> None:
        raise ValueError(evaluation.episode.episode_id)

    runtime = CoolBreezeRuntime(
        ThrottledSimProvider(clock),
        clock,
        max_history=limit,
        l1_config=L1Config(enabled=False),
        l2_config=L2Config(bg_sim_output_tokens=1),
        on_l1_eval=fail_eval,
    )
    await runtime.start()
    try:
        runtime.focus_state = FocusState.DEEP_WORK
        keys = ["one", "two", "three", "four"]
        for key in keys:
            await runtime._dispatch_episode(_episode(key))
            await _settle()
            await clock.step_next()
            await _settle()
        alerts = runtime.l2_decider.flush_deferred_on_focus_change(FocusState.IDLE)
        assert len(alerts) == len(keys)
        runtime._deliver_deferred_flush(alerts)
        expected = keys if limit is None else keys[len(keys) - limit :]
        assert all(
            isinstance(buf, list)
            for buf in (
                runtime.results,
                runtime.decisions,
                runtime.l1_evaluations,
                runtime.flushed_digests,
                runtime.errors,
            )
        )
        assert [ep.episode_id for ep, _ in runtime.results] == expected
        assert [d.episode.episode_id for d in runtime.decisions] == expected
        assert [ev.episode.episode_id for ev in runtime.l1_evaluations] == expected
        assert [a.episode_id for a in runtime.flushed_digests] == expected
        assert [str(error) for error in runtime.errors] == expected
    finally:
        await runtime.drain_and_stop()


def test_recorder_resumes_from_last_valid_timestamp_in_bounded_tail(tmp_path: Path) -> None:
    recorder = TraceRecorder(TraceRecorderConfig(output_dir=tmp_path))
    path = tmp_path / "capture_session_part02.jsonl"
    path.write_bytes(
        b" " * 70_000
        + b'\n{"timestamp_ms":1234}\n\n[]\n{"timestamp_ms":true}\n'
        + b'{"timestamp_ms":"2000"}\n{"timestamp_ms":9999,"content":"\xff'
    )
    assert recorder._discover_latest_part(tmp_path, "session") == (2, 1234)

    # Even during recovery a corrupt tail larger than the 2 MiB ceiling must not scan the whole file.
    path.write_bytes(b'{"timestamp_ms":4321}\n' + b"x" * (2 * 1024 * 1024 + 1024))
    assert recorder._discover_latest_part(tmp_path, "session") == (2, 0)


@pytest.mark.asyncio
async def test_recorder_writes_and_summarizes_on_one_responsive_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder = TraceRecorder(TraceRecorderConfig(output_dir=tmp_path))
    loop = asyncio.get_running_loop()
    workers: list[threading.Thread] = []
    heartbeats: list[bool] = []

    def check_loop_progress() -> None:
        workers.append(threading.current_thread())
        tick = threading.Event()
        loop.call_soon_threadsafe(tick.set)
        heartbeats.append(tick.wait(timeout=2))

    record = recorder.record_event_sync
    summarize = recorder._build_full_series_summary

    def slow_record(event: RawEvent) -> RawEvent:
        check_loop_progress()
        return record(event)

    def slow_summary(path: Path) -> dict:
        check_loop_progress()
        return summarize(path)

    monkeypatch.setattr(recorder, "record_event_sync", slow_record)
    monkeypatch.setattr(recorder, "_build_full_series_summary", slow_summary)
    bus = EventBus()
    await recorder.start(bus)
    await bus.publish(
        RawEvent(
            event_id="rec-1",
            timestamp_ms=100,
            source=EventSource.WORKSPACE,
            channel_id="demo",
            sender="tester",
            content="changed",
        )
    )
    summary = await recorder.stop()
    assert summary is not None
    assert json.loads(summary.read_text(encoding="utf-8"))["events_recorded"] == 1
    assert heartbeats == [True, True]
    assert workers[0] is workers[1]
    assert workers[0].name.startswith("cb-recorder")
    assert not workers[0].is_alive()


@pytest.mark.parametrize("urgent", [False, True], ids=["l0-peek", "l1-score"])
async def test_real_clock_keeps_heartbeat_and_foreground_live_during_inference(
    urgent: bool,
) -> None:
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = threading.Event()
    finished = threading.Event()
    workers = set()

    class SlowBackend:
        name = "gated"

        def similarity(self, text_a: str, text_b: str) -> float:
            workers.add(threading.current_thread())
            if not finished.is_set():
                loop.call_soon_threadsafe(entered.set)
                release.wait(timeout=3)
                finished.set()
            return 0.0

    clock = RealClock()
    runtime = CoolBreezeRuntime(
        ThrottledSimProvider(clock, ttft_ms=0, prefill_tokens_per_sec=1e6),
        clock,
        l1_backend=SlowBackend(),
        l0_config=L0Config(window_max_events=1),
        l2_config=L2Config(bg_sim_output_tokens=1),
    )
    await runtime.start()
    try:
        await runtime.publish(
            RawEvent(
                event_id="bg",
                source=EventSource.EMAIL,
                timestamp_ms=clock.now_ms(),
                channel_id="inbox",
                sender="sender",
                content="Review the proposal",
                metadata={"urgent": urgent},
            )
        )
        await asyncio.wait_for(entered.wait(), 2)
        # The worker stays blocked until both a loop timer and a P0 request finish.
        result, _ = await asyncio.wait_for(
            asyncio.gather(
                runtime.submit_foreground("chat", "p0", metadata={"sim_output_tokens": 1}),
                asyncio.sleep(0.01),
            ),
            2,
        )
        assert result.request_id == "p0"
        assert not finished.is_set()
    finally:
        release.set()
        await runtime.drain_and_stop()
    assert not runtime.errors
    assert len(workers) == 1
    assert not workers.pop().is_alive()


async def test_sqlite_worker_serializes_with_synchronous_clients() -> None:
    clock = ManualClock()
    with MemoryStore() as store:
        memory = WorkingMemory(store, clock=clock)
        preferences = PreferenceEngine(store, clock=clock)

        def write(index: int, *, summary: str) -> threading.Thread:
            memory.record_episode(_episode(str(index)), summary=summary)
            preferences.apply_feedback(
                UserFeedback(
                    feedback_id=str(index), episode_id=str(index), timestamp_ms=index, kind="useful"
                ),
                source=EventSource.EMAIL,
                channel_id="inbox",
                topic_key="shared",
            )
            return threading.current_thread()

        threads = await asyncio.gather(
            *(
                store.run(write, i, summary="worker")
                if i % 2
                else asyncio.to_thread(write, i, summary="direct")
                for i in range(40)
            )
        )
        assert len(set(threads[1::2])) == 1
        assert threads[1].name.startswith("cb-sqlite")
        assert store.connection.execute("SELECT COUNT(*) FROM working_episodes").fetchone()[0] == 40
        assert preferences.get_signal(EventSource.EMAIL, "inbox", "shared").useful_count == 40
    assert not threads[1].is_alive()


async def test_shared_neural_request_and_cache_are_serialized() -> None:
    def loader(*args):
        def tokenize(text, limit):
            return [1], [1], [0]

        def infer(ids, mask, types):
            time.sleep(0.01)  # Release the GIL while the single inference request is in use.
            return [[[1.0, 0.0]]]

        return tokenize, infer

    backend = NeuralEmbeddingBackend(
        _openvino_loader=loader,
        _probe_override={"artifacts": {"openvino_ir": "mock.xml", "tokenizer": "mock.json"}},
    )
    results = await asyncio.gather(
        *(asyncio.to_thread(backend.similarity, "alpha", "beta") for _ in range(16))
    )
    assert results == [1.0] * 16
    assert backend.stats.encode_calls == 2
    assert backend.stats.similarity_calls == 16
    assert backend.stats.cache_hits == 30
    vector = backend.embed("alpha")
    vector[0] = 0.0
    assert backend.embed("alpha") == [1.0, 0.0]


async def test_l0_foreground_bursts_yield_and_keep_focus_on_loop() -> None:
    loop = asyncio.get_running_loop()
    counts = []
    seen = []
    bus = EventBus()
    ready = asyncio.Event()
    focus_loops = []
    coalescer = L0Coalescer(
        on_focus_change=lambda *_: focus_loops.append(asyncio.get_running_loop())
    )

    async def on_episode(episode: EventEpisode) -> None:
        seen.append(episode)
        if len(seen) == 1:
            loop.call_soon(lambda: counts.append(len(seen)))

    async def unexpected_offload(*args):
        raise AssertionError("focus and foreground must stay on the loop")

    runner = asyncio.create_task(
        coalescer.run(
            bus, on_episode, ready_event=ready, offload_fn=unexpected_offload, max_drain_batch=3
        )
    )
    await ready.wait()
    for i in range(12):
        await bus.publish(
            RawEvent(
                event_id=str(i),
                timestamp_ms=i,
                channel_id="chat",
                sender="user",
                content="idle",
                source=EventSource.FOREGROUND_CHAT if i < 11 else EventSource.FOCUS_STATE,
            )
        )
    bus.close()
    await runner
    assert counts == [3]
    assert len(seen) == 11
    assert focus_loops == [loop]


async def test_funnel_failure_does_not_abandon_committed_idle_claim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = RealClock()
    loop = asyncio.get_running_loop()
    claimed = asyncio.Event()
    release = threading.Event()
    deliveries = []
    runtime = CoolBreezeRuntime(
        ThrottledSimProvider(clock),
        clock,
        enable_sprint1=True,
        on_deferred_flush=lambda alerts: deliveries.append((asyncio.get_running_loop(), alerts)),
    )
    alert = runtime.preference_engine.enqueue_deferred(
        DecisionRecord(
            episode_id="deferred",
            action=ReminderAction.DEFER_DIGEST,
            urgency=3,
            title="review",
            summary="review",
        ),
        source=EventSource.EMAIL,
        channel_id="inbox",
        topic_key="work",
    )
    flush = runtime.l2_decider.flush_deferred_on_focus_change

    def blocked_claim(*args, **kwargs):
        alerts = flush(*args, **kwargs)
        loop.call_soon_threadsafe(claimed.set)
        release.wait(timeout=3)
        return alerts

    async def fail_after_claim(*args, ready_event, **kwargs):
        ready_event.set()
        await claimed.wait()
        raise RuntimeError("funnel failed")

    monkeypatch.setattr(runtime.l2_decider, "flush_deferred_on_focus_change", blocked_claim)
    monkeypatch.setattr(runtime.coalescer, "run", fail_after_claim)
    await runtime.start()
    try:
        runtime._handle_focus_change(
            FocusState.IDLE,
            RawEvent(
                event_id="focus",
                timestamp_ms=clock.now_ms(),
                source=EventSource.FOCUS_STATE,
                channel_id="desktop",
                sender="system",
                content="idle",
            ),
        )
        await asyncio.wait_for(claimed.wait(), 2)
        drain = asyncio.create_task(runtime.drain_and_stop())
        await _settle()
    finally:
        release.set()
    with pytest.raises(RuntimeError, match="funnel failed"):
        await drain
    assert deliveries == [(loop, [alert])]
    assert runtime.state == RuntimeLifecycleState.STOPPED
    assert not runtime.errors


async def test_stale_empty_deadline_does_not_erase_new_backoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = ManualClock()
    runtime = CoolBreezeRuntime(
        ThrottledSimProvider(clock), clock, enable_sprint1=True, offload_blocking=True
    )
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = threading.Event()
    sleeping = asyncio.Event()
    sleep = clock.sleep

    async def observe_sleep(seconds: float) -> None:
        sleeping.set()
        await sleep(seconds)

    def deadline() -> int | None:
        if not release.is_set():
            loop.call_soon_threadsafe(entered.set)
            release.wait(3)
            return None
        return 0

    monkeypatch.setattr(clock, "sleep", observe_sleep)
    monkeypatch.setattr(runtime.preference_engine, "next_deferred_deadline_ms", deadline)
    await runtime.start()
    try:
        await asyncio.wait_for(entered.wait(), 2)
        runtime._schedule_deferred_backoff()
        release.set()
        await asyncio.wait_for(sleeping.wait(), 2)
        assert clock.next_waiter_ms() == 500
    finally:
        release.set()
        await runtime.drain_and_stop()


@pytest.mark.parametrize("source", [EventSource.AUDIO_VOICE, EventSource.CAMERA_VISION])
@pytest.mark.parametrize("suppressed", ["first", "trigger"])
def test_private_constituents_are_sanitized_and_suppressed_trigger_is_removed(
    source: EventSource, suppressed: str
) -> None:
    raw = {
        "RAW_AUDIO": b"sound",
        "pcm_bytes": b"pcm",
        "raw_frame": b"frame",
        "raw_window_title": "secret",
        "Image_Bytes": b"image",
        "_caller_event_id": "forged",
    }
    coalescer = L0Coalescer(early_urgent_check=lambda ev: ev.event_id == "trigger")
    episodes = []
    for i, key in enumerate(["first", "second", "trigger"]):
        episodes.extend(
            coalescer.ingest(
                RawEvent(
                    event_id=key,
                    source=source,
                    timestamp_ms=i,
                    channel_id="work",
                    sender="speaker",
                    content=f"message about {key}",
                    metadata={**raw, "topic": key, "trigger_text": "forged"},
                )
            )
        )
    (episode,) = episodes

    def check_private(ep: EventEpisode) -> None:
        metadata = [ep.metadata, *(row["metadata"] for row in ep.metadata["event_entries"])]
        if "trigger_metadata" in ep.metadata:
            metadata.append(ep.metadata["trigger_metadata"])
        for meta in metadata:
            assert raw.keys().isdisjoint(meta)
            assert meta["privacy_sensitive"] is True
            assert meta.get("trigger_text") != "forged"

    check_private(episode)
    assert episode.metadata["trigger_metadata"]["topic"] == "trigger"
    # Model older episodes whose nested metadata was never sanitized by L0.
    for row in episode.metadata["event_entries"]:
        row["metadata"].pop("privacy_sensitive")
        row["metadata"].update(raw)
    episode.metadata["trigger_metadata"].update(raw)
    with MemoryStore() as store:
        memory = WorkingMemory(store)
        preferences = PreferenceEngine(store, PreferenceConfig(suppress_threshold_count=1))
        scorer = L1Scorer(working_memory=memory, preference_engine=preferences)
        items = scorer._extract_constituent_episodes(episode)
        target = next(item for item in items if item.event_ids == [suppressed])
        preferences.apply_feedback(
            UserFeedback(
                feedback_id="feedback",
                episode_id=episode.episode_id,
                timestamp_ms=5,
                kind="suppress",
            ),
            source=source,
            channel_id=episode.channel_id,
            topic_key=memory.topic_fingerprint(target),
        )
        status, filtered = scorer._filter_suppressed_constituents(episode)
        assert status == "filtered" and filtered is not None
        kept = filtered[0]
        check_private(kept)
        assert suppressed not in kept.event_ids
        assert f"message about {suppressed}" not in kept.merged_text
        if suppressed == "trigger":
            assert not any(key.startswith("trigger_") for key in kept.metadata)
            assert "trigger_text" not in scorer.score(episode).episode.metadata
        else:
            assert kept.metadata["trigger_text"] == "message about trigger"
            assert kept.metadata["trigger_metadata"]["topic"] == "trigger"


@pytest.mark.parametrize("source", [EventSource.AUDIO_VOICE, EventSource.CAMERA_VISION])
def test_memory_defaults_multimodal_to_private_unless_explicitly_public(
    source: EventSource,
) -> None:
    with MemoryStore() as store:
        memory = WorkingMemory(store)
        for key, meta in [("private", {}), ("public", {"privacy_sensitive": False})]:
            episode = _episode(key, source).model_copy(update={"metadata": meta})
            memory.record_episode(episode, summary="sample")
        flags = dict(
            store.connection.execute("SELECT episode_id, privacy_sensitive FROM working_episodes")
        )
        assert flags == {"private": 1, "public": 0}


def test_foreground_request_is_private_by_default() -> None:
    episode = _episode("chat", EventSource.FOREGROUND_CHAT)
    request = build_llm_request_for_episode(episode, focus_state=FocusState.IDLE)
    assert request.metadata["privacy_sensitive"] is True
    assert request.metadata["allow_coalesce"] is False
    public = episode.model_copy(update={"metadata": {"privacy_sensitive": False}})
    request = build_llm_request_for_episode(public, focus_state=FocusState.IDLE)
    assert request.metadata["privacy_sensitive"] is False
