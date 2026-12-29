"""FastAPI + WebSocket server for Cool Breeze dual-mode observability dashboard.

Security & multi-visitor isolation guarantees:
- In `demo_replay` mode (ModelScope Studio / public demo), each browser visitor
  receives an isolated `DashboardController` scoped to an `HttpOnly` `cb_session`
  cookie AND mirrored via `X-Cool-Breeze-Session` (supporting cross-site Studio
  iframes where third-party cookies may be blocked).
- `GET /api/health` is strictly stateless so platform liveness probes never allocate
  or evict active visitor sessions.
- In `local_live` mode, a single persistent `DashboardController` backs the user's
  machine; HTTP `Host` and WebSocket `Origin` headers are validated against loopback
  to prevent DNS rebinding and cross-site WebSocket hijacking.
"""

from __future__ import annotations

import asyncio
import contextlib
import ipaddress
import os
import secrets
import time
from collections import OrderedDict
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

import httpx
from fastapi import FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from cool_breeze import __version__
from cool_breeze.core.rules import RuleAction, parse_chat_rule_actions
from cool_breeze.core.schemas import EventSource, FocusState
from cool_breeze.llm.openai_compat import ProviderHTTPError, ProviderStreamError
from cool_breeze.web.controller import (
    DashboardConfig,
    DashboardController,
    DashboardMode,
    DemoApiScope,
    DemoProviderBackend,
    InjectPreset,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
_SESSION_COOKIE = "cb_session"
_SESSION_HEADER = "X-Cool-Breeze-Session"
_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1", "testserver"})
_MODELSCOPE_STUDIO_SUFFIXES: tuple[str, ...] = (".ms.show", ".modelscope.cn", ".modelscope.net")
_MODELSCOPE_STUDIO_HOSTS: frozenset[str] = frozenset({"modelscope.cn", "www.modelscope.cn", "ms.show"})
_MAX_DEMO_SESSIONS = 32
_DEMO_SESSION_IDLE_SEC = 1800.0
_MAX_WS_PER_SESSION = 8


class ReplayStartRequest(BaseModel):
    scenario_id: str | None = Field(default=None, max_length=128)
    speedup: float | None = Field(default=None, ge=0.5, le=60.0)
    enable_preemption: bool | None = None
    enable_l1: bool | None = None


class ChatRequest(BaseModel):
    content: str = Field(min_length=1, max_length=2000)


class FocusRequest(BaseModel):
    focus_state: FocusState
    note: str = Field(default="UI manual switch", max_length=200)


class InjectRequest(BaseModel):
    preset: InjectPreset = "noise_burst"
    content: str | None = Field(default=None, max_length=2000)
    source: EventSource | None = None
    channel_id: str | None = Field(default=None, max_length=128)


class FeedbackRequest(BaseModel):
    episode_id: str = Field(min_length=1, max_length=128)
    kind: Literal["useful", "snooze", "suppress"]
    source: EventSource | None = None
    channel_id: str | None = Field(default=None, max_length=128)
    topic_key: str | None = Field(default=None, max_length=256)
    note: str = Field(default="", max_length=300)


class NaturalLanguageRuleRequest(BaseModel):
    command: str = Field(min_length=1, max_length=400)


class ProviderSwitchRequest(BaseModel):
    backend: DemoProviderBackend = "sim"
    scope: DemoApiScope = "p0_chat"
    model: str | None = Field(default=None, max_length=128)
    api_key: str | None = Field(default=None, max_length=256, repr=False)


def _is_valid_session_id(value: str | None) -> bool:
    if not value:
        return False
    return 12 <= len(value) <= 64 and all(c.isalnum() or c in ("-", "_") for c in value)


def _extract_host_without_port(raw_host: str) -> str:
    host = raw_host.strip().lower()
    if not host:
        return ""
    if host.startswith("["):
        end = host.find("]")
        return host[1:end] if end > 0 else host
    return host.split(":", 1)[0]


def _is_https_request(request: Request) -> bool:
    forwarded = (request.headers.get("x-forwarded-proto") or "").split(",", 1)[0].strip().lower()
    if forwarded == "https":
        return True
    return request.url.scheme.lower() == "https"


def _allowed_extra_origins() -> set[str]:
    raw = os.environ.get("COOL_BREEZE_ALLOWED_ORIGINS", "")
    return {item.strip().lower().rstrip("/") for item in raw.split(",") if item.strip()}


def _allowed_trusted_hosts(config: DashboardConfig) -> set[str]:
    hosts: set[str] = {
        _extract_host_without_port(h) for h in config.trusted_hosts if h.strip()
    }
    raw = os.environ.get("COOL_BREEZE_ALLOWED_HOSTS", "")
    for item in raw.split(","):
        cleaned = _extract_host_without_port(item)
        if cleaned:
            hosts.add(cleaned)
    return {h for h in hosts if h}


def _is_trusted_non_loopback_host(host: str, *, trusted_hosts: set[str]) -> bool:
    """Allow explicit trusted hosts or private/LAN IP literals (still blocks DNS rebinding)."""
    if not host:
        return False
    if host in _LOOPBACK_HOSTS:
        return True
    if trusted_hosts:
        return host in trusted_hosts
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_private or ip.is_loopback or ip.is_link_local


def _is_allowed_ws_origin(
    websocket: WebSocket,
    *,
    mode: DashboardMode,
    allow_non_loopback: bool = False,
    trusted_hosts: set[str] | None = None,
) -> bool:
    """Reject cross-origin browser WebSocket handshakes (prevents CSWSH on loopback)."""
    origin = websocket.headers.get("origin")
    if not origin:
        # Non-browser clients (Python websockets / Starlette TestClient) omit Origin.
        return True
    try:
        parsed = urlsplit(origin)
    except ValueError:
        return False
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return False

    origin_norm = f"{parsed.scheme.lower()}://{parsed.netloc.strip().lower()}"
    if mode == "demo_replay" and origin_norm in _allowed_extra_origins():
        return True

    req_host = (websocket.headers.get("host") or "").strip().lower()
    origin_netloc = parsed.netloc.strip().lower()
    origin_hostname = (parsed.hostname or "").strip().lower()
    if mode == "demo_replay":
        if (
            origin_hostname in _MODELSCOPE_STUDIO_HOSTS
            or origin_hostname.endswith(_MODELSCOPE_STUDIO_SUFFIXES)
        ):
            return True
        fwd_host = (
            (websocket.headers.get("x-forwarded-host") or "").split(",", 1)[0].strip().lower()
        )
        allowed_hosts = {h for h in (req_host, fwd_host) if h}
        if allowed_hosts and origin_netloc not in allowed_hosts:
            return False
        return True

    if req_host and origin_netloc != req_host:
        return False
    if allow_non_loopback:
        return bool(req_host) and _is_trusted_non_loopback_host(
            origin_hostname,
            trusted_hosts=trusted_hosts or set(),
        )
    return origin_hostname in _LOOPBACK_HOSTS


class _SessionManager:
    """Manage either a single `local_live` controller or per-visitor `demo_replay` controllers."""

    def __init__(self, base_config: DashboardConfig) -> None:
        self._base_config = base_config
        self._lock = asyncio.Lock()
        self._live_controller: DashboardController | None = None
        self._sessions: OrderedDict[str, tuple[DashboardController, float]] = OrderedDict()

    @property
    def mode(self) -> DashboardMode:
        return self._base_config.mode

    async def start(self) -> None:
        if self._base_config.mode == "local_live":
            ctrl = DashboardController(config=self._base_config)
            await ctrl.start()
            self._live_controller = ctrl

    async def stop(self) -> None:
        async with self._lock:
            if self._live_controller is not None:
                await self._live_controller.stop()
                self._live_controller = None
            to_stop = [ctrl for ctrl, _ in self._sessions.values()]
            self._sessions.clear()
        for ctrl in to_stop:
            with contextlib.suppress(Exception):
                await ctrl.stop()

    def total_ws_clients(self) -> int:
        if self._live_controller is not None:
            return self._live_controller.ws_client_count
        return sum(ctrl.ws_client_count for ctrl, _ in self._sessions.values())

    def active_session_count(self) -> int:
        if self._live_controller is not None:
            return 1
        return len(self._sessions)

    def health_summary(self) -> dict[str, Any]:
        """Stateless health payload that never allocates or evicts visitor sessions."""
        if self._live_controller is not None:
            metrics = self._live_controller.snapshot()["metrics"]
            return {
                "status": "ok",
                "mode": self.mode,
                "version": __version__,
                "runtime_state": metrics["runtime_state"],
                "provider_name": metrics["provider_name"],
                "ws_clients": self.total_ws_clients(),
                "active_sessions": 1,
            }
        return {
            "status": "ok",
            "mode": self.mode,
            "version": __version__,
            "runtime_state": "running",
            "provider_name": "sim-arc130t-qwen3-4b",
            "ws_clients": self.total_ws_clients(),
            "active_sessions": len(self._sessions),
        }

    async def get_or_create(
        self, session_id: str | None
    ) -> tuple[DashboardController, str | None, bool]:
        """Return `(controller, effective_session_id, is_new_cookie)`."""
        if self._base_config.mode == "local_live":
            assert self._live_controller is not None
            return self._live_controller, None, False

        now = time.monotonic()
        evicted: list[DashboardController] = []
        need_start_ctrl: DashboardController | None = None
        async with self._lock:
            # Prune idle sessions with no active WebSocket clients
            for sid in list(self._sessions.keys()):
                ctrl, last_seen = self._sessions[sid]
                if ctrl.ws_client_count == 0 and (now - last_seen) > _DEMO_SESSION_IDLE_SEC:
                    self._sessions.pop(sid, None)
                    evicted.append(ctrl)

            if _is_valid_session_id(session_id) and session_id in self._sessions:
                assert session_id is not None
                ctrl, _ = self._sessions[session_id]
                self._sessions.move_to_end(session_id)
                self._sessions[session_id] = (ctrl, now)
                created = False
                eff_sid = session_id
            else:
                # Evict ONLY idle sessions (`ws_client_count == 0`) to protect active visitors.
                if len(self._sessions) >= _MAX_DEMO_SESSIONS:
                    for sid in list(self._sessions.keys()):
                        cand, _ = self._sessions[sid]
                        if cand.ws_client_count == 0:
                            self._sessions.pop(sid, None)
                            evicted.append(cand)
                            if len(self._sessions) < _MAX_DEMO_SESSIONS:
                                break
                if len(self._sessions) >= _MAX_DEMO_SESSIONS:
                    raise HTTPException(
                        status_code=503,
                        detail="All demo sessions are currently active; please retry shortly.",
                    )
                eff_sid = secrets.token_urlsafe(18)
                need_start_ctrl = DashboardController(
                    config=self._base_config.model_copy(deep=True)
                )
                self._sessions[eff_sid] = (need_start_ctrl, now)
                ctrl = need_start_ctrl
                created = True

        # Start controller outside the global session lock so one visitor never stalls others.
        if need_start_ctrl is not None:
            try:
                await need_start_ctrl.start()
            except Exception:
                async with self._lock:
                    if self._sessions.get(eff_sid, (None, 0.0))[0] is need_start_ctrl:
                        self._sessions.pop(eff_sid, None)
                raise

        for old in evicted:
            with contextlib.suppress(Exception):
                await old.stop()
        return ctrl, eff_sid, created


def _extract_session_id(request: Request) -> str | None:
    return (
        request.headers.get("x-cool-breeze-session")
        or request.cookies.get(_SESSION_COOKIE)
        or request.query_params.get("session_id")
    )


def _attach_session_cookie(
    response: Response,
    request: Request,
    session_id: str | None,
    *,
    is_new: bool,
) -> None:
    if session_id:
        response.headers[_SESSION_HEADER] = session_id
        if is_new:
            is_https = _is_https_request(request)
            response.set_cookie(
                key=_SESSION_COOKIE,
                value=session_id,
                httponly=True,
                secure=is_https,
                samesite="none" if is_https else "lax",
                path="/",
            )


def create_app(config: DashboardConfig | None = None) -> FastAPI:
    """Create a FastAPI application hosting REST API, WebSocket stream, and static UI."""
    base_cfg = config or DashboardConfig()
    sessions = _SessionManager(base_cfg)

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await sessions.start()
        try:
            yield
        finally:
            await sessions.stop()

    app = FastAPI(
        title="Cool Breeze — Preemptive Personal Agent Dashboard",
        version=__version__,
        lifespan=_lifespan,
    )
    app.state.sessions = sessions

    @app.middleware("http")
    async def _security_headers_and_host_guard(request: Request, call_next: Any) -> Response:
        if sessions.mode == "local_live":
            req_host_full = (request.headers.get("host") or "").strip().lower()
            req_host = _extract_host_without_port(req_host_full)
            trusted = _allowed_trusted_hosts(base_cfg)
            if base_cfg.allow_non_loopback:
                if req_host and not _is_trusted_non_loopback_host(req_host, trusted_hosts=trusted):
                    return JSONResponse(
                        status_code=403,
                        content={"detail": "Forbidden Host header in local_live mode"},
                    )
            elif req_host and req_host not in _LOOPBACK_HOSTS:
                return JSONResponse(
                    status_code=403,
                    content={"detail": "Forbidden Host header in local_live mode"},
                )
            origin = request.headers.get("origin")
            if origin:
                try:
                    parsed = urlsplit(origin)
                except ValueError:
                    return JSONResponse(status_code=403, content={"detail": "Invalid Origin"})
                if base_cfg.allow_non_loopback:
                    origin_netloc = parsed.netloc.strip().lower()
                    origin_host = (parsed.hostname or "").strip().lower()
                    if (
                        not req_host_full
                        or origin_netloc != req_host_full
                        or not _is_trusted_non_loopback_host(origin_host, trusted_hosts=trusted)
                    ):
                        return JSONResponse(
                            status_code=403,
                            content={"detail": "Cross-origin requests blocked in local_live mode"},
                        )
                elif (parsed.hostname or "").strip().lower() not in _LOOPBACK_HOSTS:
                    return JSONResponse(
                        status_code=403,
                        content={"detail": "Cross-origin requests blocked in local_live mode"},
                    )
        response: Response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        if sessions.mode == "local_live":
            response.headers.setdefault("X-Frame-Options", "DENY")
        return response

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        # Keep root HTML stateless so Studio iframe visits (cookie-less) and HTTP probes
        # never leak orphaned DashboardControllers; `index.html` hydrates via `/api/state`.
        html_path = STATIC_DIR / "index.html"
        if not html_path.exists():
            raise HTTPException(status_code=500, detail="Dashboard UI bundle missing")
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/favicon.ico", include_in_schema=False)
    async def favicon() -> Response:
        return Response(status_code=204)

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return sessions.health_summary()

    @app.get("/api/state")
    async def get_state(request: Request, response: Response) -> dict[str, Any]:
        ctrl, sid, is_new = await sessions.get_or_create(_extract_session_id(request))
        _attach_session_cookie(response, request, sid, is_new=is_new)
        snap = ctrl.snapshot()
        if sid:
            snap["session_id"] = sid
        return snap

    @app.get("/api/scenarios")
    async def list_scenarios(request: Request, response: Response) -> dict[str, Any]:
        ctrl, sid, is_new = await sessions.get_or_create(_extract_session_id(request))
        _attach_session_cookie(response, request, sid, is_new=is_new)
        return {"scenarios": ctrl.list_scenarios()}

    @app.post("/api/replay/start")
    async def start_replay(
        req: ReplayStartRequest, request: Request, response: Response
    ) -> dict[str, Any]:
        ctrl, sid, is_new = await sessions.get_or_create(_extract_session_id(request))
        _attach_session_cookie(response, request, sid, is_new=is_new)
        try:
            metrics = await ctrl.start_replay(
                scenario_id=req.scenario_id,
                speedup=req.speedup,
                enable_preemption=req.enable_preemption,
                enable_l1=req.enable_l1,
            )
            return {"status": "started", "metrics": metrics}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/replay/stop")
    async def stop_replay(request: Request, response: Response) -> dict[str, Any]:
        ctrl, sid, is_new = await sessions.get_or_create(_extract_session_id(request))
        _attach_session_cookie(response, request, sid, is_new=is_new)
        metrics = await ctrl.stop_replay()
        return {"status": "stopped", "metrics": metrics}

    @app.post("/api/provider")
    async def switch_provider(
        req: ProviderSwitchRequest, request: Request, response: Response
    ) -> dict[str, Any]:
        ctrl, sid, is_new = await sessions.get_or_create(_extract_session_id(request))
        _attach_session_cookie(response, request, sid, is_new=is_new)
        try:
            return await ctrl.configure_demo_provider(
                backend=req.backend,
                scope=req.scope,
                model=req.model,
                api_key=req.api_key,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/api/chat")
    async def post_chat(
        req: ChatRequest, request: Request, response: Response
    ) -> dict[str, Any]:
        ctrl, sid, is_new = await sessions.get_or_create(_extract_session_id(request))
        _attach_session_cookie(response, request, sid, is_new=is_new)
        try:
            return await ctrl.submit_chat(req.content)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except (
            httpx.HTTPError,
            ProviderHTTPError,
            ProviderStreamError,
            OSError,
            TimeoutError,
        ) as exc:
            raise HTTPException(
                status_code=503,
                detail=f"Local inference backend unavailable ({type(exc).__name__})",
            ) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/api/focus")
    async def post_focus(
        req: FocusRequest, request: Request, response: Response
    ) -> dict[str, Any]:
        ctrl, sid, is_new = await sessions.get_or_create(_extract_session_id(request))
        _attach_session_cookie(response, request, sid, is_new=is_new)
        try:
            return await ctrl.set_focus_state(req.focus_state, note=req.note)
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/api/inject")
    async def post_inject(
        req: InjectRequest, request: Request, response: Response
    ) -> dict[str, Any]:
        ctrl, sid, is_new = await sessions.get_or_create(_extract_session_id(request))
        _attach_session_cookie(response, request, sid, is_new=is_new)
        try:
            return await ctrl.inject_event(
                preset=req.preset,
                content=req.content,
                source=req.source,
                channel_id=req.channel_id,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/api/feedback")
    async def post_feedback(
        req: FeedbackRequest, request: Request, response: Response
    ) -> dict[str, Any]:
        ctrl, sid, is_new = await sessions.get_or_create(_extract_session_id(request))
        _attach_session_cookie(response, request, sid, is_new=is_new)
        try:
            return ctrl.apply_feedback(
                episode_id=req.episode_id,
                kind=req.kind,
                source=req.source,
                channel_id=req.channel_id,
                topic_key=req.topic_key,
                note=req.note,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get("/api/rules")
    async def get_rules(request: Request, response: Response) -> dict[str, Any]:
        ctrl, sid, is_new = await sessions.get_or_create(_extract_session_id(request))
        _attach_session_cookie(response, request, sid, is_new=is_new)
        return ctrl.list_rules()

    @app.post("/api/rules")
    async def post_rule(
        req: RuleAction | NaturalLanguageRuleRequest,
        request: Request,
        response: Response,
    ) -> dict[str, Any]:
        ctrl, sid, is_new = await sessions.get_or_create(_extract_session_id(request))
        _attach_session_cookie(response, request, sid, is_new=is_new)
        try:
            if isinstance(req, NaturalLanguageRuleRequest):
                actions = parse_chat_rule_actions(req.command)
                if not actions:
                    raise HTTPException(
                        status_code=400,
                        detail="No valid rule customization command recognized.",
                    )
                return await ctrl.apply_rule_actions(actions, origin="api_nl")
            return await ctrl.apply_rule_action(req)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/api/rules/undo")
    async def undo_rules(request: Request, response: Response) -> dict[str, Any]:
        ctrl, sid, is_new = await sessions.get_or_create(_extract_session_id(request))
        _attach_session_cookie(response, request, sid, is_new=is_new)
        try:
            return await ctrl.undo_rules()
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.delete("/api/rules/{rule_id}")
    async def delete_rule(
        rule_id: str, request: Request, response: Response
    ) -> dict[str, Any]:
        ctrl, sid, is_new = await sessions.get_or_create(_extract_session_id(request))
        _attach_session_cookie(response, request, sid, is_new=is_new)
        try:
            return await ctrl.remove_rule(rule_id)
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.websocket("/ws")
    async def ws_telemetry(websocket: WebSocket) -> None:
        if not _is_allowed_ws_origin(
            websocket,
            mode=sessions.mode,
            allow_non_loopback=base_cfg.allow_non_loopback,
            trusted_hosts=_allowed_trusted_hosts(base_cfg),
        ):
            await websocket.close(code=1008)
            return

        ws_sid = (
            websocket.query_params.get("session_id")
            or websocket.headers.get("x-cool-breeze-session")
            or websocket.cookies.get(_SESSION_COOKIE)
        )
        try:
            ctrl, eff_sid, _ = await sessions.get_or_create(ws_sid)
        except HTTPException:
            await websocket.close(code=1013)
            return

        if ctrl.ws_client_count >= _MAX_WS_PER_SESSION:
            await websocket.close(code=1008)
            return

        await websocket.accept()
        queue = ctrl.subscribe_ws()
        try:
            snap = ctrl.snapshot()
            if eff_sid:
                snap["session_id"] = eff_sid
            await websocket.send_json({"type": "snapshot", "data": snap})

            async def _sender() -> None:
                while True:
                    msg = await queue.get()
                    await websocket.send_json(msg)

            async def _receiver() -> None:
                while True:
                    raw = await websocket.receive_text()
                    if raw.strip().lower() == "ping":
                        await websocket.send_json({"type": "pong", "data": {}})

            send_task = asyncio.create_task(_sender(), name="cb-ws-send")
            recv_task = asyncio.create_task(_receiver(), name="cb-ws-recv")
            try:
                done, pending = await asyncio.wait(
                    {send_task, recv_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for p in pending:
                    p.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
                for d in done:
                    if not d.cancelled():
                        exc = d.exception()
                        if exc is not None and not isinstance(exc, WebSocketDisconnect):
                            raise exc
            finally:
                for t in (send_task, recv_task):
                    if not t.done():
                        t.cancel()
        except WebSocketDisconnect:
            pass
        finally:
            ctrl.unsubscribe_ws(queue)

    return app


__all__ = ["create_app"]
