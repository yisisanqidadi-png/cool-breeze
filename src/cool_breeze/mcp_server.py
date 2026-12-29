"""Cool Breeze MCP server. Run with `python -m cool_breeze.mcp_server` over stdio."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any, Literal, Never, Self
from uuid import uuid4

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from cool_breeze import __version__
from cool_breeze.adapters.privacy import TraceAnonymizer
from cool_breeze.core.clock import Clock, RealClock
from cool_breeze.core.memory_types import DeferredAlert
from cool_breeze.core.rules import DynamicRuleStore, parse_chat_rule_actions
from cool_breeze.core.schemas import DecisionRecord, EventEpisode, EventSource, FocusState, RawEvent
from cool_breeze.funnel.neural_backend import probe_npu_capabilities
from cool_breeze.memory.preference import PreferenceEngine
from cool_breeze.memory.store import MemoryStore
from cool_breeze.memory.working_memory import WorkingMemory

MCP_PROTOCOL_VERSION = "2024-11-05"
_STATUS_URI = "cool-breeze://status/live"
_RULES_URI = "cool-breeze://rules/active"
_RESOURCES = {
    _STATUS_URI: "Live focus and memory status",
    _RULES_URI: "Active dynamic rules",
}


class MCPServerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    db_path: Path | str = Path("data/breeze_memory.db")
    webhook_url: str | None = None
    webhook_token: str | None = None
    anonymize_ingested: bool = True
    neural_model_dir: Path | None = None


class _Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class _Status(_Arguments):
    """Inspect focus, rules, pending alerts and recent memory. Hardware probing is opt-in."""

    include_hardware_probe: bool = False


class _Alerts(_Arguments):
    """Peek at up to limit pending alerts, or set flush_now to claim and return ALL pending alerts."""

    limit: int = Field(default=20, ge=1, le=50)
    flush_now: bool = False


class _Search(_Arguments):
    """Search related episodes across sources, or leave query blank for recent episodes."""

    query: str = ""
    limit: int = Field(default=5, ge=1, le=20)
    min_urgency: int = Field(default=1, ge=1, le=5)


class _Rules(_Arguments):
    """List rules, apply a natural-language command, undo, remove by rule_id or target, or clear."""

    operation: Literal["apply_nl", "list", "undo", "remove", "clear"] = "list"
    command: str = ""
    rule_id: str = ""
    target: str = ""


class _Signal(_Arguments):
    """Record an external signal locally and optionally forward it to the configured loopback webhook."""

    source: str = Field(
        default="webhook",
        json_schema_extra={
            "enum": [s.value for s in EventSource if s != EventSource.FOREGROUND_CHAT]
        },
    )
    channel_id: str = Field(min_length=1, pattern=r"\S")
    sender: str = "external_agent"
    content: str = Field(
        min_length=1,
        pattern=r"\S",
        description="Signal text. For focus_state use deep_work, in_meeting or idle.",
    )
    urgency: int = Field(default=2, ge=1, le=5)
    privacy_sensitive: bool = False
    forward_to_webhook: bool = False


_TOOLS = {
    "get_focus_and_status": _Status,
    "list_deferred_alerts": _Alerts,
    "search_working_memory": _Search,
    "manage_dynamic_rules": _Rules,
    "ingest_external_signal": _Signal,
}


class _ToolError(Exception):
    """Only raise with a message safe to send to clients."""


def _reject_constant(value: str) -> Never:
    # The stdlib decoder accepts NaN and infinities by default, unlike JSON-RPC.
    raise ValueError(value)


def _error(request_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


def _tool_result(payload: dict[str, Any], *, error: bool = False) -> dict[str, Any]:
    return {
        "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False, indent=2)}],
        "structuredContent": payload,
        "isError": error,
    }


def _loopback_url(url: str) -> httpx.URL:
    # Validate the exact parsed URL that HTTPX will send, including the authority.
    try:
        parsed = httpx.URL(url)
    except httpx.InvalidURL:
        raise _ToolError("Invalid webhook URL.") from None
    if (
        parsed.scheme not in ("http", "https")
        or parsed.raw_host not in (b"127.0.0.1", b"localhost", b"::1")
        or parsed.userinfo
    ):
        raise _ToolError("Webhook forwarding requires a loopback HTTP(S) URL.")
    return parsed


class CoolBreezeMCPServer:
    """One MCP session with a shared local memory database and session-local focus."""

    def __init__(
        self, config: MCPServerConfig | None = None, *, clock: Clock | None = None
    ) -> None:
        self.config = config or MCPServerConfig()
        self.clock = clock or RealClock()
        self.store = MemoryStore(self.config.db_path)
        self.working_memory = WorkingMemory(self.store, clock=self.clock)
        self.preference_engine = PreferenceEngine(self.store, clock=self.clock)
        self.anonymizer = TraceAnonymizer()
        self.current_focus_state = FocusState.IDLE
        self._focus_expires_at_ms: int | None = None
        self.rule_store: DynamicRuleStore
        self._data_version: int | None = None
        self._pending_claimed_defer_ids: list[int] = []

    async def start(self) -> Self:
        if self._data_version is None:
            try:
                self.store.open()
                self._refresh_rules()
            except Exception:
                self.store.close()
                raise
        return self

    async def close(self) -> None:
        self.store.close()
        self._data_version = None

    async def __aenter__(self) -> Self:
        return await self.start()

    async def __aexit__(self, *exc_info: Any) -> None:
        await self.close()

    def _refresh_rules(self) -> None:
        # data_version changes only for other connections. Keep local undo history
        # across unrelated writes, but never undo over another client's rule edits.
        version = self.store.connection.execute("PRAGMA data_version").fetchone()[0]
        if version != self._data_version:
            fresh = DynamicRuleStore(store=self.store, clock=self.clock)
            # Compare before pruning. Pruning a stale snapshot could deactivate a
            # rule whose deadline another connection has since extended.
            if self._data_version is None or fresh.list_active(0) != self.rule_store.list_active(0):
                self.rule_store = fresh
            self._data_version = version

    async def handle_message(self, message: dict[str, Any]) -> dict[str, Any] | None:
        if not isinstance(message, dict):
            return _error(None, -32600, "Invalid Request")
        method = message.get("method")
        request_id = message.get("id")
        if (
            message.get("jsonrpc") != "2.0"
            or not isinstance(method, str)
            or (request_id is not None and type(request_id) not in (str, int))
        ):
            return _error(None, -32600, "Invalid Request")
        if "id" not in message:
            return None
        params = message.get("params", {})
        if not isinstance(params, dict):
            return _error(request_id, -32602, "Invalid params")

        result: dict[str, Any]
        if method == "initialize":
            version = params.get("protocolVersion")
            result = {
                "protocolVersion": "2025-03-26"
                if version == "2025-03-26"
                else MCP_PROTOCOL_VERSION,
                "capabilities": {
                    "tools": {"listChanged": False},
                    "resources": {"subscribe": False, "listChanged": False},
                },
                "serverInfo": {"name": "cool-breeze", "version": __version__},
                "instructions": (
                    "Read status and rules via resources (`current_focus_state` is MCP-session-local). "
                    "Use tools to search redacted memory, manage dynamic rules (auto-synced to daemons "
                    "via SQLite WAL), or ingest external signals. Set flush_now only to claim pending alerts."
                ),
            }
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {
                "tools": [
                    {
                        "name": name,
                        "description": model.__doc__,
                        "inputSchema": model.model_json_schema(),
                    }
                    for name, model in _TOOLS.items()
                ]
            }
        elif method == "tools/call":
            name = params.get("name")
            arguments = params.get("arguments", {})
            if not isinstance(name, str) or name not in _TOOLS or not isinstance(arguments, dict):
                return _error(request_id, -32602, "Invalid params")
            result = await self._call_tool(name, arguments)
        elif method == "resources/list":
            result = {
                "resources": [
                    {"uri": uri, "name": name, "mimeType": "application/json"}
                    for uri, name in _RESOURCES.items()
                ]
            }
        elif method == "resources/read":
            uri = params.get("uri")
            if not isinstance(uri, str) or uri not in _RESOURCES:
                return _error(request_id, -32602, "Invalid params")
            try:
                await self.start()
                payload = self._status() if uri == _STATUS_URI else self._rules(_Rules())
                content = json.dumps(payload, ensure_ascii=False, indent=2)
            except Exception:
                return _error(request_id, -32603, "Internal error")
            result = {"contents": [{"uri": uri, "mimeType": "application/json", "text": content}]}
        else:
            return _error(request_id, -32601, "Method not found")
        return {"jsonrpc": "2.0", "id": request_id, "result": result}

    async def _call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        try:
            args = _TOOLS[name].model_validate(arguments)
        except ValidationError as exc:
            # Pydantic's full exception includes the input, which may contain secrets.
            loc = exc.errors(include_input=False)[0]["loc"]
            detail = f" for {loc[0]}" if loc and loc[0] in _TOOLS[name].model_fields else ""
            return _tool_result({"error": f"Invalid tool arguments{detail}."}, error=True)
        try:
            await self.start()
            if isinstance(args, _Status):
                payload = self._status(args.include_hardware_probe)
            elif isinstance(args, _Alerts):
                payload = self._alerts(args)
            elif isinstance(args, _Search):
                payload = self._search(args)
            elif isinstance(args, _Rules):
                payload = self._rules(args)
            else:
                payload = await self._ingest(args)
            return _tool_result(payload)
        except _ToolError as exc:
            return _tool_result({"error": str(exc)}, error=True)
        except Exception:
            return _tool_result({"error": "Tool execution failed."}, error=True)

    def _safe_summary(self, summary: str) -> str:
        # Older or externally written rows may contain raw text. Scrub every
        # summary, preserving the closing bracket of already masked key/value pairs.
        clean, _, _ = self.anonymizer.scrub_text(summary)
        if "[REDACTED]" in summary:
            clean = clean.replace("[REDACTED]]", "[REDACTED]")
        return clean

    def _resolve_focus_state(self) -> FocusState:
        """Return active session-local focus state, reverting to IDLE once timed focus expires."""
        if (
            self._focus_expires_at_ms is not None
            and self.clock.now_ms() >= self._focus_expires_at_ms
        ):
            self.current_focus_state = FocusState.IDLE
            self._focus_expires_at_ms = None
        return self.current_focus_state

    def _status(self, include_hardware_probe: bool = False) -> dict[str, Any]:
        db = self.store.connection
        focus_now = self._resolve_focus_state()
        payload = {
            "version": __version__,
            "current_focus_state": focus_now.value,
            "focus_state_scope": "mcp_session_local",
            **self._rules(_Rules()),
            "pending_deferred_alerts": db.execute(
                "SELECT COUNT(*) FROM deferred_alerts WHERE flushed=0"
            ).fetchone()[0],
            "retained_episodes": db.execute("SELECT COUNT(*) FROM working_episodes").fetchone()[0],
            "recent_episodes": [
                {
                    "episode_id": hit.episode_id,
                    "source": hit.source.value,
                    "summary": self._safe_summary(hit.summary),
                    "urgency": hit.urgency,
                    "privacy_sensitive": hit.privacy_sensitive,
                }
                for hit in self.working_memory.recent_episodes(limit=3)
            ],
        }
        if include_hardware_probe:
            payload["hardware_probe"] = probe_npu_capabilities(self.config.neural_model_dir)
        return payload

    def _scrub_alert(self, alert: DeferredAlert) -> dict[str, Any]:
        data = alert.model_dump(mode="json")
        dec = data.get("decision")
        if isinstance(dec, dict):
            for field in ("title", "summary", "reasoning"):
                if isinstance(dec.get(field), str):
                    dec[field] = self._safe_summary(dec[field])
        return data

    def _alerts(self, args: _Alerts) -> dict[str, Any]:
        if args.flush_now:
            alerts = self.preference_engine.flush_deferred(force=True)
            self._pending_claimed_defer_ids.extend(
                a.defer_id for a in alerts if a.defer_id is not None
            )
        else:
            rows = self.store.connection.execute(
                """SELECT defer_id, episode_id, source, channel_id, topic_key,
                          deferred_at_ms, decision_json
                   FROM deferred_alerts WHERE flushed=0
                   ORDER BY deferred_at_ms ASC, defer_id ASC LIMIT ?""",
                (args.limit,),
            )
            alerts = []
            for row in rows:
                values = dict(row)
                decision = DecisionRecord.model_validate_json(values.pop("decision_json"))
                alerts.append(DeferredAlert(**values, decision=decision))
        return {
            "flushed": args.flush_now,
            "total": len(alerts),
            "alerts": [self._scrub_alert(alert) for alert in alerts],
        }

    def _search(self, args: _Search) -> dict[str, Any]:
        if args.query.strip():
            now = self.clock.now_ms()
            query = EventEpisode(
                episode_id="mcp-query",
                source=EventSource.FOREGROUND_CHAT,
                channel_id="mcp",
                window_start_ms=now,
                window_end_ms=now,
                event_ids=["mcp-query"],
                merged_text=args.query,
                raw_count=1,
            )
            hits = self.working_memory.retrieve_related(
                query, limit=args.limit, min_urgency=args.min_urgency
            )
        else:
            hits = self.working_memory.recent_episodes(
                limit=args.limit, min_urgency=args.min_urgency
            )
        scrubbed_hits = []
        for hit in hits:
            item = hit.model_dump(mode="json")
            if isinstance(item.get("summary"), str):
                item["summary"] = self._safe_summary(item["summary"])
            if isinstance(item.get("entities"), list):
                item["entities"] = [
                    self._safe_summary(str(ent)) for ent in item["entities"]
                ]
            scrubbed_hits.append(item)
        return {"hits": scrubbed_hits}

    def _rules(self, args: _Rules) -> dict[str, Any]:
        self._refresh_rules()
        rules = self.rule_store
        payload: dict[str, Any] = {}
        if args.operation == "apply_nl":
            command = args.command.strip()
            if not command:
                raise _ToolError("apply_nl requires a command.")
            actions = parse_chat_rule_actions(command)
            receipt = rules.apply_actions(actions)
            if receipt.focus_changed_to is not None:
                self.current_focus_state = receipt.focus_changed_to
                if (
                    receipt.focus_changed_to != FocusState.IDLE
                    and receipt.focus_ttl_minutes is not None
                ):
                    self._focus_expires_at_ms = (
                        self.clock.now_ms() + receipt.focus_ttl_minutes * 60_000
                    )
                else:
                    self._focus_expires_at_ms = None
            payload.update(
                applied_messages=receipt.applied,
                changed_rule_ids=receipt.changed_rule_ids,
                focus_changed_to=receipt.focus_changed_to,
                focus_ttl_minutes=receipt.focus_ttl_minutes,
            )
        elif args.operation == "undo":
            ok, message, _ = rules.undo_last()
            payload.update(ok=ok, message=message)
        elif args.operation == "remove":
            if not args.rule_id.strip() and not args.target.strip():
                raise _ToolError("remove requires a rule_id or target.")
            removed = rules.remove_rule(rule_id=args.rule_id.strip() or None, target=args.target)
            payload["removed_count"] = len(removed)
        elif args.operation == "clear":
            payload["removed_count"] = len(rules.clear_all())
        payload["active_rules"] = [
            {
                "rule_id": rule.rule_id,
                "kind": rule.kind.value,
                "target": rule.target,
                "force_mute": rule.force_mute,
                "expires_at_ms": rule.expires_at_ms,
                "describe_zh": rule.describe_zh(),
            }
            for rule in rules.list_active()
        ]
        payload["undo_available"] = rules.undo_available
        return payload

    async def _ingest(self, args: _Signal) -> dict[str, Any]:
        try:
            source = EventSource(args.source)
        except ValueError:
            raise _ToolError("Unknown event source.") from None
        if source == EventSource.FOREGROUND_CHAT:
            raise _ToolError("fg_chat is reserved for foreground chat.")
        url = None
        if args.forward_to_webhook and self.config.webhook_url:
            url = _loopback_url(self.config.webhook_url)

        # Construct metadata exclusively from validated inputs. Never merge caller metadata.
        metadata: dict[str, Any] = {
            "privacy_sensitive": args.privacy_sensitive
            or source in (EventSource.AUDIO_VOICE, EventSource.CAMERA_VISION),
            "urgency": args.urgency,
        }
        focus = None
        if source == EventSource.FOCUS_STATE:
            try:
                focus = FocusState(args.content.strip())
            except ValueError:
                raise _ToolError("Use deep_work, in_meeting or idle for focus_state.") from None
            metadata["focus_state"] = focus.value
        now = self.clock.now_ms()
        raw = RawEvent(
            event_id=uuid4().hex,
            timestamp_ms=now,
            source=source,
            channel_id=args.channel_id.strip(),
            sender=args.sender,
            content=args.content,
            metadata=metadata,
        )
        if self.config.anonymize_ingested:
            raw = self.anonymizer.anonymize_event(raw)
        episode = EventEpisode(
            episode_id=f"mcp-{raw.event_id}",
            source=source,
            channel_id=raw.channel_id,
            window_start_ms=now,
            window_end_ms=now,
            event_ids=[raw.event_id],
            merged_text=raw.content,
            raw_count=1,
            metadata=raw.metadata,
        )
        if focus is not None:
            self.current_focus_state = focus
            self._focus_expires_at_ms = None
        if url is not None:
            # Forward directly to the live daemon webhook without pre-writing into the shared
            # working_episodes table (avoids self-matching/amplification when the daemon processes it).
            sanitized = (
                raw if self.config.anonymize_ingested else self.anonymizer.anonymize_event(raw)
            )
            headers = {}
            if self.config.webhook_token:
                headers["Authorization"] = f"Bearer {self.config.webhook_token}"
            try:
                async with httpx.AsyncClient(trust_env=False, timeout=3.0) as client:
                    response = await client.post(
                        url, json=sanitized.model_dump(mode="json"), headers=headers
                    )
                    response.raise_for_status()
            except httpx.HTTPError:
                # Fallback to local storage so the signal is never lost when webhook is down.
                self.working_memory.record_episode(
                    episode, summary=raw.content, urgency=args.urgency, now_ms=now
                )
                raise _ToolError("Signal stored locally, but webhook forwarding failed.") from None
        else:
            self.working_memory.record_episode(
                episode, summary=raw.content, urgency=args.urgency, now_ms=now
            )
        return {
            "event_id": raw.event_id,
            "episode_id": episode.episode_id,
            "privacy_sensitive": raw.metadata["privacy_sensitive"],
            "current_focus_state": self._resolve_focus_state().value,
            "focus_state_scope": "mcp_session_local",
            "forwarded": url is not None,
        }

    async def handle_line(self, raw_line: str | bytes) -> str | None:
        try:
            if isinstance(raw_line, bytes):
                raw_line = raw_line.decode("utf-8")
            message = json.loads(raw_line, parse_constant=_reject_constant)
        except (ValueError, RecursionError):
            response: Any = _error(None, -32700, "Parse error")
        else:
            if isinstance(message, list):
                if not message:
                    response = _error(None, -32600, "Invalid Request")
                else:
                    batch_responses = []
                    for item in message:
                        res = await self.handle_message(item)
                        if res is not None:
                            batch_responses.append(res)
                    response = batch_responses if batch_responses else None
            else:
                response = await self.handle_message(message)
        return json.dumps(response) if response is not None else None

    async def serve_stdio(
        self, reader: asyncio.StreamReader | None = None, writer: Any | None = None
    ) -> None:
        """Process one JSON-RPC message per line without requiring asyncio pipe support."""
        own_store = self._data_version is None
        try:
            while True:
                if reader is None:
                    # Bypass the Windows locale encoding on redirected standard input.
                    stdin = getattr(sys.stdin, "buffer", sys.stdin)
                    line = await asyncio.to_thread(stdin.readline)
                else:
                    line = await reader.readline()
                if not line:
                    break
                self._pending_claimed_defer_ids.clear()
                response = await self.handle_line(line)
                if response is None:
                    self._pending_claimed_defer_ids.clear()
                    continue
                try:
                    if writer is not None and hasattr(writer, "drain"):
                        writer.write((response + "\n").encode("utf-8"))
                        await writer.drain()
                    else:
                        output = sys.stdout if writer is None else writer
                        output.write(response + "\n")
                        output.flush()
                except Exception:
                    if self._pending_claimed_defer_ids:
                        self.preference_engine.unflush_deferred(self._pending_claimed_defer_ids)
                        self._pending_claimed_defer_ids.clear()
                    raise
                else:
                    self._pending_claimed_defer_ids.clear()
        finally:
            if own_store:
                await self.close()


if __name__ == "__main__":
    asyncio.run(CoolBreezeMCPServer().serve_stdio())
