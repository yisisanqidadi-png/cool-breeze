"""Frozen streaming LLMProvider interface for Cool Breeze.

All providers MUST support streaming token generation (`stream_generate`) and
respond promptly to `asyncio.CancelledError` / async-generator `.aclose()` so
the PreemptivePool can release scarce local concurrency slots immediately.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Protocol, runtime_checkable

from cool_breeze.core.schemas import LLMChunk, LLMRequest


@runtime_checkable
class LLMProvider(Protocol):
    """Protocol implemented by local (Ollama/llama.cpp/vLLM) and simulated providers."""

    @property
    def name(self) -> str:
        """Human-readable provider identifier (e.g. 'sim-local', 'ollama:qwen3-4b')."""
        ...

    def stream_generate(self, request: LLMRequest) -> AsyncIterator[LLMChunk]:
        """Yield incremental `LLMChunk`s for `request`.

        Cancellation contract:
        - When the consumer cancels the task or closes the iterator, the provider
          MUST immediately terminate upstream HTTP streams / simulated decode loops
          inside a `finally` block without swallowing `asyncio.CancelledError`.
        """
        ...


async def collect_stream(
    provider: LLMProvider,
    request: LLMRequest,
) -> tuple[str, int, int, int | None, int | None]:
    """Consume a provider stream and return (text, prompt_tokens, completion_tokens, first_ms, last_ms)."""
    parts: list[str] = []
    prompt_tokens = request.estimate_prompt_tokens()
    completion_tokens = 0
    first_chunk_ms: int | None = None
    last_chunk_ms: int | None = None

    stream = provider.stream_generate(request)
    try:
        async for chunk in stream:
            if first_chunk_ms is None:
                first_chunk_ms = chunk.timestamp_ms
            last_chunk_ms = chunk.timestamp_ms
            if chunk.delta:
                parts.append(chunk.delta)
            if chunk.prompt_tokens > 0:
                prompt_tokens = chunk.prompt_tokens
            if chunk.completion_tokens > 0:
                completion_tokens = chunk.completion_tokens
            elif chunk.delta:
                completion_tokens += 1
    finally:
        aclose = getattr(stream, "aclose", None)
        if callable(aclose):
            await aclose()

    return "".join(parts), prompt_tokens, completion_tokens, first_chunk_ms, last_chunk_ms
