"""Streaming chat completions for OpenAI-compatible inference servers."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

import httpx

from cool_breeze.core.clock import Clock, RealClock
from cool_breeze.core.schemas import LLMChunk, LLMRequest


@dataclass
class OpenAICompatConfig:
    base_url: str = "http://127.0.0.1:11434/v1"
    model: str = "qwen3:4b"
    api_key: str = field(default="local-no-key", repr=False)
    timeout_sec: float = 60.0
    extra_headers: dict[str, str] = field(default_factory=dict, repr=False)
    extra_body: dict[str, Any] = field(default_factory=dict)
    stream_include_usage: bool = True
    trust_env: bool | None = None


def _resolve_trust_env(config: OpenAICompatConfig) -> bool:
    """Bypass ambient system proxies for loopback servers (avoids Windows NO_PROXY=[::1] errors)."""
    if config.trust_env is not None:
        return config.trust_env
    host = (urlparse(config.base_url).hostname or "").strip().lower()
    return host not in {"127.0.0.1", "localhost", "::1"}


class ProviderHTTPError(RuntimeError):
    """A non-success response with a bounded excerpt of the server's error."""

    def __init__(self, status_code: int, snippet: str) -> None:
        self.status_code = status_code
        super().__init__(f"Chat completions returned HTTP {status_code}: {snippet}")


class ProviderStreamError(RuntimeError):
    """An error reported in a successful HTTP response's event stream."""


class _ShieldedCloseStream(httpx.AsyncByteStream):
    """Protect transport teardown on both HTTPX's automatic EOF close and context exit."""

    def __init__(self, stream: httpx.AsyncByteStream) -> None:
        self._stream = stream

    def __aiter__(self) -> AsyncIterator[bytes]:
        return self._stream.__aiter__()

    async def aclose(self) -> None:
        close_task = asyncio.create_task(self._stream.aclose())
        pending_cancel = None
        while not close_task.done():
            try:
                await asyncio.shield(close_task)
            except asyncio.CancelledError as exc:
                pending_cancel = exc
        close_task.result()
        if pending_cancel is not None:
            raise pending_cancel


async def _error_snippet(
    response: httpx.Response, limit: int = 512, *, redact_secret: str | None = None
) -> str:
    body = bytearray()
    async for block in response.aiter_bytes():
        body.extend(block[: limit - len(body)])
        if len(body) == limit:
            break
    text = body.decode("utf-8", errors="replace").strip()
    if redact_secret and len(redact_secret) >= 6:
        text = text.replace(redact_secret, "[REDACTED]")
    return text


class OpenAICompatProvider:
    """Stream text immediately and report authoritative usage at the end of the response."""

    def __init__(
        self,
        config: OpenAICompatConfig,
        clock: Clock | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._config = config
        self._clock = clock if clock is not None else RealClock()
        self._owns_client = client is None
        self._client = (
            client
            if client is not None
            else httpx.AsyncClient(trust_env=_resolve_trust_env(config))
        )

        self.started_requests = 0
        self.completed_requests = 0
        self.cancelled_requests = 0
        self.active_streams = 0
        self.max_observed_concurrency = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens_generated = 0

    @property
    def name(self) -> str:
        return f"openai-compat:{self._config.model}"

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def stream_generate(self, request: LLMRequest) -> AsyncIterator[LLMChunk]:
        config = self._config
        payload = {
            "model": config.model,
            "stream": True,
            "messages": [
                {"role": "system", "content": request.system_prompt},
                {"role": "user", "content": request.user_prompt},
            ],
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
        }
        if config.stream_include_usage:
            payload["stream_options"] = {"include_usage": True}
        if config.extra_body:
            for key, val in config.extra_body.items():
                if key not in ("model", "stream", "messages"):
                    payload[key] = val
        headers = httpx.Headers({"Accept": "text/event-stream"})
        if config.api_key:
            headers["Authorization"] = f"Bearer {config.api_key}"
        headers.update(config.extra_headers)

        estimated = request.estimate_prompt_tokens()
        emitted = 0
        usage: dict[str, int] = {}
        self.started_requests += 1
        self.active_streams += 1
        self.max_observed_concurrency = max(self.max_observed_concurrency, self.active_streams)
        self.total_prompt_tokens += estimated
        try:
            async with self._client.stream(
                "POST",
                f"{config.base_url.rstrip('/')}/chat/completions",
                json=payload,
                headers=headers,
                timeout=config.timeout_sec,
            ) as response:
                # HTTPX marks the response closed before awaiting the transport, so a
                # second response.aclose() cannot resume an interrupted close.
                response.stream = _ShieldedCloseStream(response.stream)
                if not response.is_success:
                    raise ProviderHTTPError(
                        response.status_code,
                        await _error_snippet(response, redact_secret=config.api_key),
                    )

                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    if not data:
                        continue
                    event = json.loads(data)
                    if "error" in event and event["error"]:
                        err_text = str(event["error"])
                        if config.api_key and len(config.api_key) >= 6:
                            err_text = err_text.replace(config.api_key, "[REDACTED]")
                        raise ProviderStreamError(err_text)
                    for key, value in (event.get("usage") or {}).items():
                        if key in ("prompt_tokens", "completion_tokens") and value is not None:
                            usage[key] = value
                    choices = event.get("choices")
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    content = delta.get("content")
                    if not content:
                        continue
                    chunk = LLMChunk(
                        request_id=request.request_id,
                        delta=content,
                        token_index=emitted,
                        timestamp_ms=self._clock.now_ms(),
                    )
                    emitted += 1
                    self.total_completion_tokens_generated += 1
                    yield chunk

            final = LLMChunk(
                request_id=request.request_id,
                delta="",
                token_index=emitted,
                timestamp_ms=self._clock.now_ms(),
                is_final=True,
                prompt_tokens=usage.get("prompt_tokens", estimated),
                completion_tokens=usage.get("completion_tokens", emitted),
            )
            # Replace only this stream's provisional counts, preserving concurrent work.
            self.total_prompt_tokens += final.prompt_tokens - estimated
            self.total_completion_tokens_generated += final.completion_tokens - emitted
            self.completed_requests += 1
        except (asyncio.CancelledError, GeneratorExit):
            self.cancelled_requests += 1
            raise
        finally:
            self.active_streams -= 1

        yield final
