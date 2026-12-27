"""Zero-dependency local loopback HTTP webhook ingress adapter.

Listens strictly on `127.0.0.1` (by default) so external CI bridges, git hooks,
RSS/email forwarders, or quick CLI notes can POST normalized events to Cool Breeze
without exposing a network port or requiring FastAPI/uvicorn.
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
from typing import Any

from pydantic import BaseModel, Field

from cool_breeze.adapters.base import BasePollingAdapter
from cool_breeze.core.bus import EventBus
from cool_breeze.core.clock import Clock
from cool_breeze.core.schemas import EventSource, RawEvent

_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})
_MAX_SUPPORTED_TIMESTAMP_MS: int = 4_102_444_800_000  # 2100-01-01T00:00:00Z
_MAX_CONCURRENT_CLIENTS: int = 32
_UNAUTH_ALLOWED_SOURCES: frozenset[EventSource] = frozenset(
    {
        EventSource.WEBHOOK,
        EventSource.IM_GROUP,
        EventSource.EMAIL,
        EventSource.CALENDAR,
        EventSource.WORKSPACE,
        EventSource.DEVICE_TELEMETRY,
        EventSource.AUDIO_VOICE,
        EventSource.CAMERA_VISION,
    }
)
_RESERVED_META_KEYS: frozenset[str] = frozenset(
    {
        "urgent_reason",
        "fast_track_reason",
        "trigger_text",
        "trigger_sender",
        "trigger_metadata",
        "event_entries",
        "senders",
        "_caller_event_id",
        "raw_window_title",
        "window_title",
        "raw_audio",
        "audio_bytes",
        "pcm_bytes",
        "raw_frame",
        "image_bytes",
        "frame_bytes",
        "screenshot_bytes",
    }
)


def _strip_host_port(raw: str) -> str:
    val = raw.strip().lower()
    if not val:
        return ""
    if val.startswith("["):
        end = val.find("]")
        return val[1:end] if end > 0 else val
    return val.split(":", 1)[0]


class WebhookAdapterConfig(BaseModel):
    """Configuration for `LocalWebhookAdapter`."""

    host: str = "127.0.0.1"
    port: int = Field(default=8765, ge=0, le=65535)
    allow_non_loopback: bool = False
    auth_token: str | None = None
    max_body_bytes: int = Field(default=65_536, ge=256, le=1_048_576)
    max_batch_size: int = Field(default=50, ge=1, le=500)
    max_future_skew_ms: int = Field(default=300_000, ge=0)
    read_timeout_sec: float = Field(default=5.0, gt=0.0, le=60.0)


def _http_response(status: int, reason: str, payload: dict[str, Any]) -> bytes:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = (
        f"HTTP/1.1 {status} {reason}\r\n"
        "Content-Type: application/json; charset=utf-8\r\n"
        f"Content-Length: {len(body)}\r\n"
        "Connection: close\r\n"
        "\r\n"
    ).encode("ascii")
    return headers + body


class LocalWebhookAdapter(BasePollingAdapter):
    """Lightweight loopback-only HTTP/1.1 JSON ingress publishing `RawEvent`s to `EventBus`."""

    def __init__(
        self,
        config: WebhookAdapterConfig | None = None,
        *,
        clock: Clock | None = None,
        name: str = "local_webhook",
    ) -> None:
        super().__init__(name=name, source=EventSource.WEBHOOK, clock=clock)
        self._config = config or WebhookAdapterConfig()
        if (
            not self._config.allow_non_loopback
            and self._config.host.strip().lower() not in _LOOPBACK_HOSTS
        ):
            raise ValueError(
                f"LocalWebhookAdapter refuses non-loopback host {self._config.host!r} "
                "unless allow_non_loopback=True"
            )
        self._server: asyncio.AbstractServer | None = None
        self._bound_port: int | None = None
        self._active_handlers: set[asyncio.Task[None]] = set()
        self._client_sem = asyncio.Semaphore(_MAX_CONCURRENT_CLIENTS)

    @property
    def config(self) -> WebhookAdapterConfig:
        return self._config

    @property
    def bound_port(self) -> int | None:
        return self._bound_port

    def _is_authorized(self, headers: dict[str, str]) -> bool:
        expected = self._config.auth_token
        if not expected:
            return True
        direct = headers.get("x-cool-breeze-token", "").strip()
        if direct and hmac.compare_digest(direct, expected):
            return True
        auth = headers.get("authorization", "").strip()
        if auth.lower().startswith("bearer "):
            bearer = auth[7:].strip()
            if bearer and hmac.compare_digest(bearer, expected):
                return True
        return False

    def _parse_item(self, item: Any, *, base_now_ms: int) -> RawEvent:
        if not isinstance(item, dict):
            raise ValueError("Event payload must be a JSON object")

        raw_source = item.get("source", EventSource.WEBHOOK.value)
        try:
            source = EventSource(str(raw_source))
        except ValueError as exc:
            raise ValueError(f"Unsupported event source: {raw_source!r}") from exc
        if not self._config.auth_token and source not in _UNAUTH_ALLOWED_SOURCES:
            raise ValueError(
                f"Source {source.value!r} requires auth_token authentication on LocalWebhookAdapter"
            )

        content = item.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Field 'content' must be a non-empty string")

        channel_id = (str(item.get("channel_id") or "local-webhook").strip() or "local-webhook")[:128]
        sender = (str(item.get("sender") or "webhook").strip() or "webhook")[:128]

        raw_meta = item.get("metadata")
        if raw_meta is None:
            meta: dict[str, Any] = {}
        elif isinstance(raw_meta, dict):
            meta = {
                str(k): v
                for k, v in raw_meta.items()
                if str(k).strip().lower() not in _RESERVED_META_KEYS
            }
        else:
            raise ValueError("Field 'metadata' must be a JSON object")
        if not self._config.auth_token:
            meta.pop("urgent", None)
            meta.pop("mention_me", None)
        if source in (EventSource.AUDIO_VOICE, EventSource.CAMERA_VISION):
            meta.setdefault("privacy_sensitive", True)
        meta.setdefault("adapter", self._name)

        caller_id = item.get("event_id")
        if caller_id is not None and str(caller_id).strip():
            event_id = str(caller_id).strip()[:128]
            meta["_caller_event_id"] = True
        else:
            event_id = self._next_event_id("wh")

        raw_ts = item.get("timestamp_ms")
        if raw_ts is not None:
            if isinstance(raw_ts, bool):
                raise ValueError("Field 'timestamp_ms' must be a non-negative integer")
            try:
                ts_val = int(raw_ts)
            except (TypeError, ValueError) as exc:
                raise ValueError("Field 'timestamp_ms' must be a non-negative integer") from exc
            max_allowed = min(
                _MAX_SUPPORTED_TIMESTAMP_MS,
                base_now_ms + self._config.max_future_skew_ms,
            )
            if ts_val < 0 or ts_val > max_allowed:
                raise ValueError(
                    f"Field 'timestamp_ms' out of bounds [0, {max_allowed}] (expected milliseconds)"
                )
            ts = max(base_now_ms, ts_val)
        else:
            ts = base_now_ms

        return RawEvent(
            event_id=event_id,
            timestamp_ms=ts,
            source=source,
            channel_id=channel_id,
            sender=sender,
            content=content.strip(),
            metadata=meta,
        )

    async def _handle_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        task = asyncio.current_task()
        if task is not None:
            self._active_handlers.add(task)
        try:
            async with self._client_sem:
                response = await self._process_http_request(reader)
                writer.write(response)
                await writer.drain()
        except Exception:
            self._stats.errors += 1
            with contextlib.suppress(Exception):
                writer.write(_http_response(500, "Internal Server Error", {"error": "internal"}))
                await writer.drain()
        finally:
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()
            if task is not None:
                self._active_handlers.discard(task)

    async def _process_http_request(self, reader: asyncio.StreamReader) -> bytes:
        timeout = self._config.read_timeout_sec
        try:
            header_bytes = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=timeout)
        except (asyncio.IncompleteReadError, asyncio.LimitOverrunError, TimeoutError):
            return _http_response(400, "Bad Request", {"error": "malformed_or_incomplete_headers"})

        header_text = header_bytes.decode("iso-8859-1", errors="replace")
        lines = header_text.split("\r\n")
        if not lines or not lines[0].strip():
            return _http_response(400, "Bad Request", {"error": "empty_request_line"})

        parts = lines[0].split(" ", 2)
        if len(parts) < 2:
            return _http_response(400, "Bad Request", {"error": "invalid_request_line"})
        method = parts[0].upper()
        path = parts[1].split("?", 1)[0]

        headers: dict[str, str] = {}
        for line in lines[1:]:
            if not line or ":" not in line:
                continue
            k, v = line.split(":", 1)
            headers[k.strip().lower()] = v.strip()

        if path == "/health":
            if method != "GET":
                return _http_response(405, "Method Not Allowed", {"error": "use_get"})
            return _http_response(
                200,
                "OK",
                {
                    "status": "ok",
                    "adapter": self._name,
                    "emitted": self._stats.emitted,
                },
            )

        if path != "/events":
            return _http_response(404, "Not Found", {"error": "unknown_path"})

        if method != "POST":
            return _http_response(405, "Method Not Allowed", {"error": "use_post"})

        if not self._is_authorized(headers):
            return _http_response(401, "Unauthorized", {"error": "invalid_token"})

        # Block cross-site browser CSRF (simple text/plain POST / DNS rebinding) on loopback
        if not self._config.allow_non_loopback:
            req_host = _strip_host_port(headers.get("host", ""))
            if req_host and req_host not in _LOOPBACK_HOSTS:
                return _http_response(403, "Forbidden", {"error": "forbidden_host"})
            origin = headers.get("origin", "").strip().lower()
            if origin:
                from urllib.parse import urlsplit

                orig_host = (urlsplit(origin).hostname or "").strip().lower()
                if orig_host not in _LOOPBACK_HOSTS:
                    return _http_response(403, "Forbidden", {"error": "cross_origin_blocked"})

        ctype = headers.get("content-type", "").split(";", 1)[0].strip().lower()
        if ctype and ctype != "application/json":
            return _http_response(415, "Unsupported Media Type", {"error": "require_application_json"})

        raw_cl = headers.get("content-length")
        if raw_cl is None:
            return _http_response(411, "Length Required", {"error": "content_length_required"})
        try:
            content_length = int(raw_cl)
        except ValueError:
            return _http_response(400, "Bad Request", {"error": "invalid_content_length"})
        if content_length < 0:
            return _http_response(400, "Bad Request", {"error": "negative_content_length"})
        if content_length > self._config.max_body_bytes:
            return _http_response(413, "Payload Too Large", {"error": "payload_too_large"})

        try:
            body_bytes = await asyncio.wait_for(reader.readexactly(content_length), timeout=timeout)
        except (asyncio.IncompleteReadError, TimeoutError):
            return _http_response(400, "Bad Request", {"error": "incomplete_body"})

        try:
            parsed = json.loads(body_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return _http_response(400, "Bad Request", {"error": "invalid_json"})

        items = parsed if isinstance(parsed, list) else [parsed]
        if not items or len(items) > self._config.max_batch_size:
            return _http_response(
                400,
                "Bad Request",
                {"error": f"batch_size_must_be_between_1_and_{self._config.max_batch_size}"},
            )

        base_now_ms = max(max(0, int(self._clock.now_ms())), self._last_ts_ms)
        events: list[RawEvent] = []
        try:
            for item in items:
                events.append(self._parse_item(item, base_now_ms=base_now_ms))
        except ValueError as exc:
            return _http_response(400, "Bad Request", {"error": str(exc)})

        # Commit monotonic watermark without latching far into the future on skewed payloads.
        if events:
            live_now = max(0, int(self._clock.now_ms()))
            self._last_ts_ms = max(self._last_ts_ms, min(live_now, max(ev.timestamp_ms for ev in events)))

        accepted_ids: list[str] = []
        for ev in events:
            if await self._publish(ev):
                accepted_ids.append(ev.event_id)

        return _http_response(
            202,
            "Accepted",
            {"accepted": len(accepted_ids), "event_ids": accepted_ids},
        )

    async def start(self, bus: EventBus) -> None:
        if self._running:
            return
        self._bus = bus
        self._server = await asyncio.start_server(
            self._handle_client,
            host=self._config.host,
            port=self._config.port,
        )
        sockets = self._server.sockets or []
        if sockets:
            self._bound_port = int(sockets[0].getsockname()[1])
        self._running = True

    async def stop(self) -> None:
        self._running = False
        server = self._server
        self._server = None
        self._bound_port = None
        if server is not None:
            server.close()
            with contextlib.suppress(Exception):
                await server.wait_closed()
        handlers = list(self._active_handlers)
        for handler in handlers:
            if not handler.done():
                handler.cancel()
        if handlers:
            await asyncio.gather(*handlers, return_exceptions=True)
        self._active_handlers.clear()
        await super().stop()


__all__ = [
    "LocalWebhookAdapter",
    "WebhookAdapterConfig",
]
