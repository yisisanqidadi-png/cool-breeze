"""Deterministic provider tests with simulated time and in-memory HTTP streams."""

import asyncio
import json
from collections.abc import AsyncIterator
from unittest.mock import patch

import httpx
import pytest

from cool_breeze.core.clock import ManualClock
from cool_breeze.core.schemas import DecisionRecord, EventSource, LLMRequest, Priority
from cool_breeze.llm.base import LLMProvider, collect_stream
from cool_breeze.llm.openai_compat import (
    OpenAICompatConfig,
    OpenAICompatProvider,
    ProviderHTTPError,
    ProviderStreamError,
)
from cool_breeze.llm.sim_provider import ThrottledSimProvider, default_decision_response


def _request(
    prompt: str = "项目进展", *, priority: Priority = Priority.P2_NORMAL, **kwargs
) -> LLMRequest:
    return LLMRequest(
        request_id="req-1",
        priority=priority,
        system_prompt="请总结",
        user_prompt=prompt,
        **kwargs,
    )


@pytest.mark.parametrize(("max_tokens", "expected"), [(10, 4), (3, 3), (1, 1)])
async def test_sim_timing_and_accounting(max_tokens, expected):
    clock = ManualClock(start_ms=1000)
    text = " 进度 100% 🎉\n"
    provider = ThrottledSimProvider(
        clock,
        ttft_ms=80,
        prefill_tokens_per_sec=200,
        decode_tokens_per_sec=20,
        response_builder=lambda _: text,
    )
    assert isinstance(provider, LLMProvider)
    request = _request(
        estimated_prompt_tokens=30, max_tokens=max_tokens, metadata={"sim_output_tokens": 4}
    )
    chunks = []

    async def consume():
        async for chunk in provider.stream_generate(request):
            chunks.append(chunk)

    async with asyncio.TaskGroup() as tasks:
        task = tasks.create_task(consume())
        await asyncio.sleep(0)
        # 80 ms base + 150 ms prefill, then 50 ms between tokens.
        await clock.advance_to(1229)
        assert not chunks
        await clock.advance_to(1230 + (expected - 1) * 50)
        assert task.done()

    assert [c.timestamp_ms for c in chunks] == [1230 + i * 50 for i in range(expected)]
    assert [c.token_index for c in chunks] == list(range(expected))
    assert all(c.request_id == request.request_id and c.delta for c in chunks)
    assert "".join(c.delta for c in chunks) == text
    assert [c.is_final for c in chunks] == [False] * (expected - 1) + [True]
    assert chunks[-1].prompt_tokens == provider.total_prompt_tokens == 30
    assert chunks[-1].completion_tokens == provider.total_completion_tokens_generated == expected
    assert provider.started_requests == provider.completed_requests == 1
    assert provider.active_streams == provider.cancelled_requests == 0


@pytest.mark.parametrize(
    ("prompt", "action"),
    [
        ("P0 生产宕机", "interrupt"),
        ("明天演示", "defer_digest"),
        ("午餐合照", "silent_log"),
        ("请帮我安排今天的工作", None),
    ],
)
async def test_sim_default_responses(prompt, action):
    clock = ManualClock()
    provider = ThrottledSimProvider(clock)
    assert provider.name == "sim-local-arc130t"
    priority = Priority.P0_FOREGROUND if action is None else Priority.P2_NORMAL
    request = _request(prompt, priority=priority)
    async with asyncio.TaskGroup() as tasks:
        task = tasks.create_task(collect_stream(provider, request))
        await asyncio.sleep(0)
        await clock.advance_by(5000)
        assert task.done()
    text, prompt_tokens, completion_tokens, _, _ = task.result()
    assert text == default_decision_response(request)
    assert prompt_tokens == request.estimate_prompt_tokens()
    assert completion_tokens == min(len(text), 48)
    if action is None:
        assert text.strip() and not text.startswith("{")
    else:
        decision = DecisionRecord(episode_id="episode", **json.loads(text))
        assert decision.action == action
        assert decision.title and decision.summary and decision.reasoning


@pytest.mark.parametrize(
    ("event", "action", "urgency"),
    [
        ("订单回调成功率掉到 61%", "interrupt", 5),
        ("OAuth signing secret rotates tonight, requests returning 401", "interrupt", 5),
        ("网关返回 5xx", "interrupt", 5),
        ("连接池耗尽", "interrupt", 5),
        ("Worker OOMKilled", "interrupt", 5),
        ("CI failed", "interrupt", 5),
        ("会议 10 分钟后开始", "interrupt", 5),
        ("15分钟后截止", "interrupt", 5),
        ("Review in 15 minutes", "interrupt", 5),
        ("会议 16 分钟后开始", "defer_digest", 3),
        ("Zoom 会议室 1500", "defer_digest", 3),
        ("Review requested", "defer_digest", 3),
        ("Waiting for approval", "defer_digest", 3),
        ("这条告警是演练压测脚本触发的，不用管", "silent_log", 1),
        ("Build failed (non-blocking)\n503 已恢复\nbenign OOM", "silent_log", 1),
        ("这条告警是演练压测脚本触发的，不用管\n网关返回 503", "interrupt", 5),
        ("This is not urgent, review when free", "defer_digest", 3),
        ("Non-urgent FYI update", "silent_log", 1),
        ("注意这不是演练！线上支付网关接口持续报错", "interrupt", 5),
        ("午餐合照", "silent_log", 1),
    ],
)
def test_sim_decision_uses_only_event_and_negates_per_line(event, action, urgency):
    prompt = (
        "[CONTEXT]\npriority=P1_URGENT\n\n"
        "[CROSS-SOURCE MEMORY]\nP0 生产宕机，会议截止\n\n"
        f"[EVENT]\n{event}"
    )
    decision = json.loads(default_decision_response(_request(prompt)))
    assert (decision["action"], decision["urgency"]) == (action, urgency)
    assert decision["summary"] == event


@pytest.mark.parametrize(
    "foreground",
    [{"source": EventSource.FOREGROUND_CHAT}, {"metadata": {"semantic_mode": "foreground"}}],
)
async def test_sim_fifo_foreground_matches_priority_reply_and_timing(foreground):
    clock = ManualClock()
    provider = ThrottledSimProvider(clock)
    prompt = "今天的会议有冲突吗？"
    priority = _request(prompt, priority=Priority.P0_FOREGROUND)
    fifo = _request(prompt, priority=Priority.P2_NORMAL, **foreground)
    async with asyncio.TaskGroup() as tasks:
        baseline = tasks.create_task(collect_stream(provider, priority))
        comparison = tasks.create_task(collect_stream(provider, fifo))
        await asyncio.sleep(0)
        await clock.advance_by(5000)
        assert baseline.done() and comparison.done()
    # Compare text, token counts and both first and last chunk timestamps.
    assert comparison.result() == baseline.result()


@pytest.mark.parametrize(("elapsed_ms", "emitted"), [(379, 0), (480, 2)])
async def test_sim_cancel_during_prefill_or_decode(elapsed_ms, emitted):
    clock = ManualClock()
    provider = ThrottledSimProvider(clock, decode_tokens_per_sec=10)
    request = _request(estimated_prompt_tokens=35)
    task = asyncio.create_task(collect_stream(provider, request))
    await asyncio.sleep(0)
    await clock.advance_by(elapsed_ms)  # First token at 380 ms, second at 480 ms.
    assert provider.active_streams == 1
    task.cancel()
    async with asyncio.timeout(2):
        with pytest.raises(asyncio.CancelledError):
            await task
    assert task.cancelled()
    assert provider.active_streams == provider.completed_requests == 0
    assert provider.started_requests == provider.cancelled_requests == 1
    assert provider.total_completion_tokens_generated == emitted
    assert provider.wasted_tokens_from_cancelled == 35 + emitted


async def test_sim_aclose_only_releases_its_own_stream():
    clock = ManualClock()
    provider = ThrottledSimProvider(clock, default_output_tokens=2)
    stream = provider.stream_generate(_request(estimated_prompt_tokens=12))
    other = provider.stream_generate(_request("另一条消息"))
    async with asyncio.TaskGroup() as tasks:
        first = tasks.create_task(anext(stream))
        second = tasks.create_task(anext(other))
        await asyncio.sleep(0)
        assert provider.active_streams == provider.max_observed_concurrency == 2
        await clock.advance_by(1000)
        assert first.done() and second.done()
        await stream.aclose()
        assert provider.active_streams == provider.cancelled_requests == 1
        last = tasks.create_task(anext(other))
        await asyncio.sleep(0)
        await clock.advance_by(1000)
        assert last.done() and last.result().is_final
        assert provider.active_streams == 0
        await other.aclose()
    assert provider.active_streams == 0
    assert provider.completed_requests == provider.cancelled_requests == 1
    assert provider.total_completion_tokens_generated == 3
    assert provider.wasted_tokens_from_cancelled == 12 + 1


async def test_http_sse_request_and_usage():
    config = OpenAICompatConfig(
        base_url="https://test.invalid/v1/",
        model="test",
        api_key="key",
        extra_headers={"X-ID": "42"},
    )
    request = _request(max_tokens=19, temperature=0.7)

    def respond(req: httpx.Request) -> httpx.Response:
        assert req.method == "POST"
        assert str(req.url) == "https://test.invalid/v1/chat/completions"
        assert req.headers["Authorization"] == "Bearer key"
        assert req.headers["X-ID"] == "42"
        assert json.loads(req.content) == {
            "model": "test",
            "stream": True,
            "messages": [
                {"role": "system", "content": request.system_prompt},
                {"role": "user", "content": request.user_prompt},
            ],
            "max_tokens": 19,
            "temperature": 0.7,
            "stream_options": {"include_usage": True},
        }
        return httpx.Response(
            200,
            text=(
                ': keep-alive\r\n\r\ndata: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
                'data: {"choices":[{"delta":{"content":"你"}}],"usage":null}\n\n'
                'data: {"choices":[{"delta":{"content":" 好"}}]}\n\n'
                'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
                'data: {"choices":[],"usage":{"prompt_tokens":11,"completion_tokens":4}}\n\n'
                "data: [DONE]\n\ndata: ignored after DONE\n\n"
            ),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        provider = OpenAICompatProvider(config, clock=ManualClock(42), client=client)
        assert isinstance(provider, LLMProvider)
        chunks = [chunk async for chunk in provider.stream_generate(request)]
        await provider.aclose()
        assert not client.is_closed
    assert [c.delta for c in chunks] == ["你", " 好", ""]
    assert [c.token_index for c in chunks] == [0, 1, 2]
    assert [c.is_final for c in chunks] == [False, False, True]
    assert all(c.timestamp_ms == 42 and c.request_id == request.request_id for c in chunks)
    assert chunks[-1].prompt_tokens == provider.total_prompt_tokens == 11
    assert chunks[-1].completion_tokens == provider.total_completion_tokens_generated == 4
    assert provider.started_requests == provider.completed_requests == 1
    assert provider.active_streams == provider.cancelled_requests == 0


@pytest.mark.parametrize("include_usage", [True, False])
async def test_http_without_usage_at_eof(include_usage):
    def respond(req: httpx.Request) -> httpx.Response:
        assert ("stream_options" in json.loads(req.content)) == include_usage
        return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"abc"}}]}\n\n')

    config = OpenAICompatConfig(stream_include_usage=include_usage)
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        provider = OpenAICompatProvider(config, client=client)
        request = _request()
        chunks = [chunk async for chunk in provider.stream_generate(request)]
    assert chunks[-1].is_final
    assert chunks[-1].prompt_tokens == request.estimate_prompt_tokens()
    assert chunks[-1].completion_tokens == 1


class _BlockingStream(httpx.AsyncByteStream):
    def __init__(self, *blocks: bytes):
        self.blocks = blocks
        self.waiting = asyncio.Event()
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for block in self.blocks:
            yield block
        self.waiting.set()
        await asyncio.Event().wait()

    async def aclose(self):
        self.closed = True


async def test_http_done_releases_slot_before_final_yield_without_waiting_for_eof():
    body = _BlockingStream(
        b'data: {"usage":{"prompt_tokens":0,"completion_tokens":null}}\n\n',
        b"data: [DO",
        b"NE]\n\n",
    )
    transport = httpx.MockTransport(lambda _: httpx.Response(200, stream=body))
    async with httpx.AsyncClient(transport=transport) as client, asyncio.timeout(2):
        provider = OpenAICompatProvider(OpenAICompatConfig(), client=client)
        stream = provider.stream_generate(_request())
        final = await anext(stream)
        assert final.is_final and not final.delta
        assert final.prompt_tokens == final.completion_tokens == 0
        assert body.closed and not body.waiting.is_set()
        assert provider.active_streams == 0
        await stream.aclose()
        assert provider.completed_requests == 1
        assert provider.cancelled_requests == 0


@pytest.mark.parametrize("cancel_task", [True, False])
async def test_http_abort_closes_stream_immediately(cancel_task):
    body = _BlockingStream(b'data: {"choices":[{"delta":{"content":"first"}}]}\n\n')
    transport = httpx.MockTransport(lambda _: httpx.Response(200, stream=body))
    async with httpx.AsyncClient(transport=transport) as client, asyncio.timeout(2):
        provider = OpenAICompatProvider(OpenAICompatConfig(), client=client)
        stream = provider.stream_generate(_request())
        assert (await anext(stream)).delta == "first"
        assert provider.active_streams == 1
        assert not body.closed
        if cancel_task:
            task = asyncio.create_task(anext(stream))
            await body.waiting.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            await stream.aclose()
        assert body.closed
        assert provider.active_streams == provider.completed_requests == 0
        assert provider.cancelled_requests == provider.total_completion_tokens_generated == 1


@pytest.mark.parametrize("termination", ["done", "eof", "aclose"])
async def test_http_cancellation_mid_close_keeps_slot_until_transport_closed(termination):
    closing = asyncio.Event()
    release = asyncio.Event()

    class DelayedCloseStream(httpx.AsyncByteStream):
        closed = False

        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b'data: {"choices":[{"delta":{"content":"first"}}]}\n\n'
            if termination == "done":
                yield b"data: [DONE]\n\n"

        async def aclose(self):
            closing.set()
            await release.wait()
            self.closed = True

    body = DelayedCloseStream()
    transport = httpx.MockTransport(lambda _: httpx.Response(200, stream=body))
    async with httpx.AsyncClient(transport=transport) as client, asyncio.timeout(2):
        provider = OpenAICompatProvider(OpenAICompatConfig(), client=client)
        stream = provider.stream_generate(_request())
        assert (await anext(stream)).delta == "first"
        task = asyncio.create_task(stream.aclose() if termination == "aclose" else anext(stream))
        try:
            await closing.wait()
            for _ in range(2):
                task.cancel()
                await asyncio.sleep(0)
                assert not task.done() and not body.closed
                assert provider.active_streams == 1
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert body.closed
        assert provider.active_streams == provider.completed_requests == 0
        assert provider.cancelled_requests == 1


async def test_http_200_sse_error_is_not_a_completed_request():
    body = _BlockingStream(
        b'data: {"error": {"message": "context exceeded"}}\n\n',
        b"data: [DONE]\n\n",
    )
    transport = httpx.MockTransport(lambda _: httpx.Response(200, stream=body))
    async with httpx.AsyncClient(transport=transport) as client, asyncio.timeout(2):
        provider = OpenAICompatProvider(OpenAICompatConfig(), client=client)
        with pytest.raises(ProviderStreamError, match="context exceeded"):
            await collect_stream(provider, _request())
        assert body.closed
        assert provider.active_streams == provider.completed_requests == 0
        assert provider.cancelled_requests == 0


async def test_http_error_has_status_and_bounded_body():
    transport = httpx.MockTransport(lambda _: httpx.Response(503, text="busy " + "x" * 10000))
    async with httpx.AsyncClient(transport=transport) as client:
        provider = OpenAICompatProvider(OpenAICompatConfig(), client=client)
        with pytest.raises(ProviderHTTPError) as exc:
            await collect_stream(provider, _request())
        assert exc.value.status_code == 503
        message = str(exc.value)
        assert "503" in message and "busy" in message and len(message) < 10000
        assert provider.active_streams == 0
        assert provider.completed_requests == provider.cancelled_requests == 0


async def test_http_closes_internally_created_client():
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200)))
    with patch("cool_breeze.llm.openai_compat.httpx.AsyncClient", return_value=client):
        provider = OpenAICompatProvider(OpenAICompatConfig())
        await provider.aclose()
    assert client.is_closed


async def test_loopback_bypasses_ambient_windows_ipv6_no_proxy(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("NO_PROXY", "localhost,127.0.0.1,[::1]")
    provider = OpenAICompatProvider(OpenAICompatConfig(base_url="http://127.0.0.1:8080/v1"))
    try:
        assert provider.name == "openai-compat:qwen3:4b"
    finally:
        await provider.aclose()
