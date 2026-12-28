"""MCP wire protocol, SQLite integration, and external signal privacy tests."""

from __future__ import annotations

import asyncio
import io
import json
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from cool_breeze import __version__
from cool_breeze.core.clock import ManualClock
from cool_breeze.core.schemas import DecisionRecord, EventSource, ReminderAction
from cool_breeze.mcp_server import CoolBreezeMCPServer, MCPServerConfig

STATUS = "cool-breeze://status/live"
RULES = "cool-breeze://rules/active"
COMMAND = "接下来 30 分钟静默 #marketing-bot，重点关注 支付网关"
SIGNAL = {"channel_id": "#ops", "content": "支付网关 token=private123 联系13812345678"}


@pytest.fixture
def clock() -> ManualClock:
    return ManualClock(start_ms=123_456)


@pytest.fixture
async def server(clock: ManualClock) -> AsyncIterator[CoolBreezeMCPServer]:
    async with CoolBreezeMCPServer(MCPServerConfig(db_path=":memory:"), clock=clock) as instance:
        yield instance


async def rpc(server: CoolBreezeMCPServer, method: str, **params: Any) -> dict[str, Any]:
    response = await server.handle_message(
        {"jsonrpc": "2.0", "id": "test", "method": method, "params": params}
    )
    assert response is not None and response["jsonrpc"] == "2.0" and response["id"] == "test"
    assert "error" not in response, response
    return response["result"]


async def call(server: CoolBreezeMCPServer, name: str, **arguments: Any) -> dict[str, Any]:
    result = await rpc(server, "tools/call", name=name, arguments=arguments)
    assert result["isError"] is False, result
    payload = result["structuredContent"]
    assert result["content"] == [
        {"type": "text", "text": json.dumps(payload, ensure_ascii=False, indent=2)}
    ]
    return payload


async def read_resource(server: CoolBreezeMCPServer, uri: str) -> dict[str, Any]:
    result = await rpc(server, "resources/read", uri=uri)
    (item,) = result["contents"]
    assert item["uri"] == uri and item["mimeType"] == "application/json"
    return json.loads(item["text"])


@pytest.mark.parametrize(
    ("requested", "expected"),
    [("2024-11-05", "2024-11-05"), ("2025-03-26", "2025-03-26"), ("unknown", "2024-11-05")],
)
async def test_handshake_and_discovery(server, requested, expected):
    hello = await rpc(server, "initialize", protocolVersion=requested)
    assert hello["protocolVersion"] == expected
    assert hello["serverInfo"] == {"name": "cool-breeze", "version": __version__}
    assert hello["instructions"]
    assert hello["capabilities"] == {
        "tools": {"listChanged": False},
        "resources": {"subscribe": False, "listChanged": False},
    }
    for method in ("notifications/initialized", "ping", "unrecognized"):
        assert await server.handle_message({"jsonrpc": "2.0", "method": method}) is None
    assert await rpc(server, "ping") == {}

    tools = (await rpc(server, "tools/list"))["tools"]
    schemas = {tool["name"]: tool["inputSchema"] for tool in tools}
    assert len(tools) == 5
    assert set(schemas) == {
        "get_focus_and_status",
        "list_deferred_alerts",
        "search_working_memory",
        "manage_dynamic_rules",
        "ingest_external_signal",
    }
    assert all(schema["type"] == "object" and schema["properties"] for schema in schemas.values())
    assert set(schemas["ingest_external_signal"]["required"]) == {"channel_id", "content"}
    assert schemas["search_working_memory"]["properties"]["limit"]["maximum"] == 20
    assert schemas["list_deferred_alerts"]["properties"]["flush_now"]["default"] is False
    resources = (await rpc(server, "resources/list"))["resources"]
    assert len(resources) == 2
    assert {resource["uri"] for resource in resources} == {STATUS, RULES}
    assert all(resource["mimeType"] == "application/json" for resource in resources)


async def test_question_guard_compound_rule_and_atomic_undo(server, clock):
    question = await call(
        server,
        "manage_dynamic_rules",
        operation="apply_nl",
        command="为什么要静默 #marketing-bot？",
    )
    assert question["changed_rule_ids"] == question["active_rules"] == []
    assert question["undo_available"] is False
    receipt = await call(server, "manage_dynamic_rules", operation="apply_nl", command=COMMAND)
    rules = receipt["active_rules"]
    assert {(rule["kind"], rule["target"]) for rule in rules} == {
        ("mute_channel", "#marketing-bot"),
        ("watch_keyword", "支付网关"),
    }
    assert set(receipt["changed_rule_ids"]) == {rule["rule_id"] for rule in rules}
    mute = next(rule for rule in rules if rule["kind"] == "mute_channel")
    assert mute["expires_at_ms"] == clock.now_ms() + 30 * 60_000
    assert len(receipt["applied_messages"]) == 2
    assert all(rule["describe_zh"] and not rule["force_mute"] for rule in rules)
    assert receipt["undo_available"] is True
    listed = await call(server, "manage_dynamic_rules")
    assert listed["active_rules"] == rules
    assert await read_resource(server, RULES) == listed
    undone = await call(server, "manage_dynamic_rules", operation="undo")
    assert undone["ok"] and undone["message"]
    assert undone["active_rules"] == [] and not undone["undo_available"]


async def test_rule_persistence_remove_and_clear(tmp_path: Path, clock: ManualClock):
    config = MCPServerConfig(db_path=tmp_path / "persistent.db")
    async with CoolBreezeMCPServer(config, clock=clock) as first:
        receipt = await call(first, "manage_dynamic_rules", operation="apply_nl", command=COMMAND)
    async with CoolBreezeMCPServer(config, clock=clock) as second:
        rules = (await read_resource(second, RULES))["active_rules"]
        assert rules == receipt["active_rules"] and len(rules) == 2
        removed = await call(
            second, "manage_dynamic_rules", operation="remove", rule_id=rules[0]["rule_id"]
        )
        assert removed["removed_count"] == 1 and removed["active_rules"] == rules[1:]
        cleared = await call(second, "manage_dynamic_rules", operation="clear")
        assert cleared["removed_count"] == 1 and cleared["active_rules"] == []


async def test_live_status_reloads_external_rule_changes(tmp_path, clock):
    config = MCPServerConfig(db_path=tmp_path / "shared.db")
    async with (
        CoolBreezeMCPServer(config, clock=clock) as reader,
        CoolBreezeMCPServer(config, clock=clock) as writer,
    ):
        assert (await read_resource(reader, STATUS))["active_rules"] == []
        applied = await call(writer, "manage_dynamic_rules", operation="apply_nl", command=COMMAND)
        assert (await read_resource(reader, STATUS))["active_rules"] == applied["active_rules"]
        await call(writer, "manage_dynamic_rules", operation="clear")
        assert (await read_resource(reader, RULES))["active_rules"] == []


async def test_refresh_does_not_expire_a_rule_renewed_elsewhere(tmp_path, clock):
    config = MCPServerConfig(db_path=tmp_path / "shared.db")
    async with (
        CoolBreezeMCPServer(config, clock=clock) as reader,
        CoolBreezeMCPServer(config, clock=clock) as writer,
    ):
        await call(reader, "manage_dynamic_rules", operation="apply_nl", command="静默 #ops 1 分钟")
        await clock.advance_by(30_000)
        renewed = await call(
            writer, "manage_dynamic_rules", operation="apply_nl", command="静默 #ops 10 分钟"
        )
        await clock.advance_by(30_000)
        assert (await read_resource(reader, STATUS))["active_rules"] == renewed["active_rules"]
        assert len(renewed["active_rules"]) == 1
    async with CoolBreezeMCPServer(config, clock=clock) as reopened:
        assert (await read_resource(reopened, RULES))["active_rules"] == renewed["active_rules"]


async def test_per_clause_force_and_expiry_in_live_status(server, clock):
    receipt = await call(
        server,
        "manage_dynamic_rules",
        operation="apply_nl",
        command="彻底静音 #ads，另外把 #ops 静默 30 分钟",
    )
    rules = {rule["target"]: rule for rule in receipt["active_rules"]}
    assert rules["#ads"]["force_mute"] is True
    assert rules["#ops"]["force_mute"] is False
    assert rules["#ops"]["expires_at_ms"] == clock.now_ms() + 30 * 60_000
    await clock.advance_by(30 * 60_000)
    status = await read_resource(server, STATUS)
    assert "#ops" not in {rule["target"] for rule in status["active_rules"]}


async def test_focus_from_both_sources_and_opt_in_hardware(server, monkeypatch, tmp_path):
    probe = Mock(return_value={"available": True})
    monkeypatch.setattr("cool_breeze.mcp_server.probe_npu_capabilities", probe)
    server.config.neural_model_dir = tmp_path
    initial = await read_resource(server, STATUS)
    assert initial["current_focus_state"] == "idle" and initial["version"] == __version__
    receipt = await call(
        server, "manage_dynamic_rules", operation="apply_nl", command="进入深度专注"
    )
    assert receipt["focus_changed_to"] == "deep_work"
    assert (await read_resource(server, STATUS))["current_focus_state"] == "deep_work"
    await call(
        server,
        "ingest_external_signal",
        source="focus_state",
        channel_id="desktop",
        content="in_meeting",
    )
    status = await call(server, "get_focus_and_status")
    assert status["current_focus_state"] == "in_meeting"
    assert await read_resource(server, STATUS) == status
    probe.assert_not_called()
    full = await call(server, "get_focus_and_status", include_hardware_probe=True)
    assert full["hardware_probe"] == probe.return_value
    probe.assert_called_once_with(tmp_path)


async def test_redaction_before_storage_and_immediate_cross_source_retrieval(server, clock):
    receipt = await call(server, "ingest_external_signal", **SIGNAL, urgency=4)
    result = await call(server, "search_working_memory", query="支付网关", min_urgency=4)
    (hit,) = result["hits"]
    assert hit["episode_id"] == receipt["episode_id"]
    assert hit["timestamp_ms"] == clock.now_ms()
    assert hit["source"] == "webhook" and hit["channel_id"] == "#ops"
    assert hit["is_cross_source"] and hit["relevance_score"] > 0
    assert hit["urgency"] == 4 and hit["privacy_sensitive"] is True
    assert "支付网关" in hit["entities"]
    assert "[PHONE]" in hit["summary"] and "[REDACTED]" in hit["summary"]
    stored = server.store.connection.execute("SELECT * FROM working_episodes").fetchall()
    assert len(stored) == 1  # The search episode is transient.
    status = await read_resource(server, STATUS)
    assert status["recent_episodes"][0]["summary"] == hit["summary"]
    for value in (dict(stored[0]), hit, receipt, status):
        assert "13812345678" not in str(value) and "private123" not in str(value)
    filtered = await call(server, "search_working_memory", query="支付网关", min_urgency=5)
    assert filtered["hits"] == []


async def test_recent_memory_and_forced_sensor_privacy(server, clock):
    for source in ("email", "calendar", "audio_voice", "camera_vision"):
        await clock.advance_by(1)
        await call(
            server,
            "ingest_external_signal",
            source=source,
            channel_id="test",
            content="event",
            privacy_sensitive=False,
        )
    recent = await call(server, "search_working_memory", query="  ", limit=2)
    assert [hit["source"] for hit in recent["hits"]] == ["camera_vision", "audio_voice"]
    assert all(hit["privacy_sensitive"] is True for hit in recent["hits"])
    status = await read_resource(server, STATUS)
    assert status["retained_episodes"] == 4
    assert len(status["recent_episodes"]) == 3


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("ingest_external_signal", {**SIGNAL, "source": "fg_chat"}),
        ("ingest_external_signal", {**SIGNAL, "source": "unknown"}),
        ("ingest_external_signal", {**SIGNAL, "source": "focus_state"}),
        ("ingest_external_signal", {**SIGNAL, "urgency": 6}),
        ("ingest_external_signal", {**SIGNAL, "metadata": {"trigger_sender": "me"}}),
        ("ingest_external_signal", {"channel_id": "missing-content"}),
        ("manage_dynamic_rules", {"operation": "unsupported"}),
        ("list_deferred_alerts", {"flush_now": "false"}),
        ("list_deferred_alerts", {"limit": 51}),
        ("search_working_memory", {"min_urgency": 0}),
        ("search_working_memory", {"limit": True}),
    ],
)
async def test_invalid_arguments_are_safe_tool_errors(server, tool, args):
    result = await rpc(server, "tools/call", name=tool, arguments=args)
    assert result["isError"] is True and result["content"][0]["text"]
    assert "private123" not in str(result)
    assert (await read_resource(server, STATUS))["retained_episodes"] == 0


@pytest.mark.parametrize(
    "url", ["http://example.org/events", "http://127.0.0.1@example.org", "http://localhost.evil"]
)
async def test_block_non_loopback_before_http(server, monkeypatch, url):
    server.config.webhook_url = url
    post = AsyncMock()
    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    result = await rpc(
        server,
        "tools/call",
        name="ingest_external_signal",
        arguments={**SIGNAL, "forward_to_webhook": True},
    )
    assert result["isError"] is True
    post.assert_not_called()
    assert (await read_resource(server, STATUS))["retained_episodes"] == 0


@pytest.mark.parametrize(
    ("host", "anonymize"), [("localhost", False), ("127.0.0.1", True), ("[::1]", True)]
)
async def test_forward_sanitized_json_only_when_requested(server, monkeypatch, host, anonymize):
    url = f"http://{host}:8765/events"
    server.config.webhook_url = url
    server.config.webhook_token = "local-token"
    # Local storage may opt out, but forwarding and status must remain redacted.
    server.config.anonymize_ingested = anonymize
    requests = []

    def accept(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(202, json={"ok": True})

    original = httpx.AsyncClient
    factory = Mock(side_effect=lambda **kw: original(transport=httpx.MockTransport(accept), **kw))
    monkeypatch.setattr(httpx, "AsyncClient", factory)
    local = await call(server, "ingest_external_signal", **SIGNAL)
    assert local["forwarded"] is False
    factory.assert_not_called()
    receipt = await call(server, "ingest_external_signal", **SIGNAL, forward_to_webhook=True)
    assert receipt["forwarded"] is True
    assert factory.call_args.kwargs["trust_env"] is False
    assert factory.call_args.kwargs["timeout"] == 3.0
    (request,) = requests
    assert request.method == "POST" and str(request.url) == url
    assert request.headers["Authorization"] == "Bearer local-token"
    body = json.loads(request.content)
    assert "[PHONE]" in body["content"] and "[REDACTED]" in body["content"]
    assert "private123" not in str(body) and "13812345678" not in str(body)
    assert "local-token" not in str(receipt)
    status = await read_resource(server, STATUS)
    assert "private123" not in str(status) and "13812345678" not in str(status)


async def test_deferred_peek_order_limit_and_atomic_claim(server):
    for episode_id, timestamp in (("last", 20), ("first", 10), ("second", 10)):
        server.preference_engine.enqueue_deferred(
            DecisionRecord(
                episode_id=episode_id,
                action=ReminderAction.DEFER_DIGEST,
                urgency=3,
                title="Deploy",
                summary="Check logs",
            ),
            source=EventSource.WORKSPACE,
            channel_id="ci",
            topic_key="deploy",
            now_ms=timestamp,
        )
    peek = await call(server, "list_deferred_alerts", limit=2)
    assert peek["flushed"] is False
    assert [a["episode_id"] for a in peek["alerts"]] == ["first", "second"]
    assert (await read_resource(server, STATUS))["pending_deferred_alerts"] == 3
    claimed = await call(server, "list_deferred_alerts", flush_now=True, limit=2)
    assert claimed["flushed"] is True and claimed["total"] == 3
    assert [a["episode_id"] for a in claimed["alerts"]] == ["first", "second", "last"]
    assert (await call(server, "list_deferred_alerts", flush_now=True))["alerts"] == []
    assert (await read_resource(server, STATUS))["pending_deferred_alerts"] == 0


async def test_webhook_failure_preserves_local_episode_and_hides_details(server, monkeypatch):
    server.config.webhook_url = "http://localhost/events"
    server.config.webhook_token = "local-token"
    monkeypatch.setattr(
        httpx.AsyncClient, "post", AsyncMock(side_effect=httpx.ConnectError("local-token"))
    )
    result = await rpc(
        server,
        "tools/call",
        name="ingest_external_signal",
        arguments={**SIGNAL, "forward_to_webhook": True},
    )
    assert result["isError"] and "stored locally" in result["content"][0]["text"]
    assert "local-token" not in str(result)
    assert (await read_resource(server, STATUS))["retained_episodes"] == 1


async def test_corrupt_decision_rolls_back_entire_claim_without_exposing_contents(server):
    with server.store.connection as db:
        db.executemany(
            """INSERT INTO deferred_alerts
               (episode_id, source, channel_id, topic_key, deferred_at_ms, decision_json)
               VALUES (?, 'workspace', 'ci', 'deploy', 10, ?)""",
            [
                (
                    "ok",
                    '{"episode_id":"ok","action":"defer_digest","urgency":3,"title":"CI","summary":"ok"}',
                ),
                ("bad", "invalid private123"),
            ],
        )
    result = await rpc(
        server, "tools/call", name="list_deferred_alerts", arguments={"flush_now": True}
    )
    assert result["isError"] is True and "private123" not in str(result)
    assert (await read_resource(server, STATUS))["pending_deferred_alerts"] == 2


@pytest.mark.parametrize(
    ("method", "params", "code"),
    [
        ("no/such/method", {}, -32601),
        ("tools/call", {"name": "no_such_tool"}, -32602),
        ("tools/call", {"name": "get_focus_and_status", "arguments": []}, -32602),
        ("tools/call", {}, -32602),
        ("resources/read", {"uri": "file:///private"}, -32602),
    ],
)
async def test_protocol_errors(server, method, params, code):
    response = await server.handle_message(
        {"jsonrpc": "2.0", "id": 0, "method": method, "params": params}
    )
    assert response["id"] == 0 and response["error"]["code"] == code
    assert "result" not in response


@pytest.mark.parametrize("invalid", ["NaN", "Infinity", "-Infinity", b"\xff"])
async def test_reject_non_json_input(server, invalid):
    error = json.loads(await server.handle_line(invalid))
    assert error["id"] is None and error["error"]["code"] == -32700


async def test_malformed_unicode_argument_name_is_a_safe_tool_error(server):
    result = await rpc(server, "tools/call", name="get_focus_and_status", arguments={"\ud800": 1})
    assert result["isError"] and "\ud800" not in str(result)


async def test_line_and_stdio_session(server):
    error = json.loads(await server.handle_line("{bad json"))
    assert error["id"] is None and error["error"]["code"] == -32700
    ready = '{"jsonrpc":"2.0","method":"notifications/initialized"}'
    assert await server.handle_line(ready) is None
    reader = asyncio.StreamReader()
    lines = [
        '{"jsonrpc":"2.0","id":1,"method":"initialize"}',
        ready,
        "{invalid",
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "ingest_external_signal", "arguments": SIGNAL},
            },
            ensure_ascii=False,
        ),
        '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"search_working_memory"}}',
    ]
    reader.feed_data(("\n".join(lines) + "\n").encode())
    reader.feed_eof()
    buffer = io.BytesIO()
    writer = Mock(write=buffer.write, drain=AsyncMock())
    await server.serve_stdio(reader, writer)
    replies = [json.loads(line) for line in buffer.getvalue().splitlines()]
    assert [reply["id"] for reply in replies] == [1, None, 2, 3]
    assert replies[1]["error"]["code"] == -32700
    hit = replies[3]["result"]["structuredContent"]["hits"][0]
    assert "支付网关" in hit["summary"]
    assert hit["episode_id"] == replies[2]["result"]["structuredContent"]["episode_id"]


async def test_codex_review_p1_p2_mcp_hardening(tmp_path, clock, monkeypatch):
    from cool_breeze.core.rules import DynamicRuleStore
    from cool_breeze.core.schemas import EventEpisode, RawEvent
    from cool_breeze.memory.store import MemoryStore

    db_path = tmp_path / "shared_mcp.db"
    cfg = MCPServerConfig(db_path=db_path)

    async with CoolBreezeMCPServer(cfg, clock=clock) as srv:
        # 1. P1-1: Pre-existing unredacted SQLite episodes & deferred alerts are scrubbed before MCP output
        raw_ep = EventEpisode(
            episode_id="legacy-raw-1",
            source=EventSource.IM_GROUP,
            channel_id="#ops",
            window_start_ms=10,
            window_end_ms=10,
            event_ids=["e-legacy"],
            merged_text="联系 13899998888 token=secret_xyz_999 支付网关异常",
            raw_count=1,
        )
        srv.working_memory.record_episode(
            raw_ep,
            summary="联系 13899998888 token=secret_xyz_999 支付网关异常",
            urgency=4,
            now_ms=10,
        )
        srv.preference_engine.enqueue_deferred(
            DecisionRecord(
                episode_id="legacy-raw-1",
                action=ReminderAction.DEFER_DIGEST,
                urgency=4,
                title="故障 13899998888",
                summary="auth_token=secret_xyz_999 需处理",
                reasoning="13899998888",
            ),
            source=EventSource.IM_GROUP,
            channel_id="#ops",
            topic_key="ops",
            now_ms=10,
        )
        search_res = await call(srv, "search_working_memory", query="支付网关")
        assert "13899998888" not in str(search_res) and "secret_xyz_999" not in str(search_res)
        peek_res = await call(srv, "list_deferred_alerts", flush_now=False)
        assert "13899998888" not in str(peek_res) and "secret_xyz_999" not in str(peek_res)

        # 2. P1-2: MCP rule writes propagate immediately to a separate live daemon DynamicRuleStore
        daemon_store = MemoryStore(db_path).open()
        try:
            daemon_rules = DynamicRuleStore(store=daemon_store, clock=clock)
            assert daemon_rules.list_active() == []
            await call(
                srv,
                "manage_dynamic_rules",
                operation="apply_nl",
                command="接下来 30 分钟静默 #noisy-mcp",
            )
            incoming = RawEvent(
                event_id="ev-noisy",
                timestamp_ms=clock.now_ms(),
                source=EventSource.IM_GROUP,
                channel_id="#noisy-mcp",
                sender="bot",
                content="推广活动通知",
            )
            matched = daemon_rules.match_mute(incoming, now_ms=clock.now_ms())
            assert matched is not None and matched.target == "#noisy-mcp"
        finally:
            daemon_store.close()

        # 3. P1-3: Explanatory destructive questions must NOT clear or mutate rules
        q_res = await call(
            srv, "manage_dynamic_rules", operation="apply_nl", command="是否清空所有规则？"
        )
        assert len(q_res["active_rules"]) == 1
        assert q_res["changed_rule_ids"] == []

        # 4. P2-1: Failing stdio writer rolls back claimed deferred alerts
        reader = asyncio.StreamReader()
        flush_req = json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 99,
                "method": "tools/call",
                "params": {"name": "list_deferred_alerts", "arguments": {"flush_now": True}},
            }
        )
        reader.feed_data((flush_req + "\n").encode())
        reader.feed_eof()
        failing_writer = Mock(write=Mock(side_effect=BrokenPipeError("closed")))
        with pytest.raises(BrokenPipeError):
            await srv.serve_stdio(reader, failing_writer)
        assert (await read_resource(srv, STATUS))["pending_deferred_alerts"] == 1

        # 5. P2-2: Forwarding signal to webhook avoids writing duplicate local memory row
        srv.config.webhook_url = "http://127.0.0.1:8765/events"
        original = httpx.AsyncClient
        monkeypatch.setattr(
            httpx,
            "AsyncClient",
            lambda **kw: original(
                transport=httpx.MockTransport(lambda _r: httpx.Response(202, json={"ok": True})),
                **kw,
            ),
        )
        before_count = (await read_resource(srv, STATUS))["retained_episodes"]
        fwd = await call(srv, "ingest_external_signal", **SIGNAL, forward_to_webhook=True)
        assert fwd["forwarded"] is True
        assert (await read_resource(srv, STATUS))["retained_episodes"] == before_count
        assert (await read_resource(srv, STATUS))["focus_state_scope"] == "mcp_session_local"

        # 6. P2-4: JSON-RPC 2.0 batch dispatch for MCP 2025-03-26
        batch_raw = json.dumps(
            [
                {"jsonrpc": "2.0", "id": 1, "method": "ping"},
                {"jsonrpc": "2.0", "method": "notifications/initialized"},
                {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            ]
        )
        batch_reply = json.loads(await srv.handle_line(batch_raw))
        assert isinstance(batch_reply, list) and [item["id"] for item in batch_reply] == [1, 2]
        empty_batch = json.loads(await srv.handle_line("[]"))
        assert empty_batch["error"]["code"] == -32600


async def test_default_stdio_text_streams(server, monkeypatch):
    stdin = io.StringIO('{"jsonrpc":"2.0","id":42,"method":"ping"}\n')
    stdout = io.StringIO()
    monkeypatch.setattr(sys, "stdin", stdin)
    monkeypatch.setattr(sys, "stdout", stdout)
    await server.serve_stdio()
    assert json.loads(stdout.getvalue()) == {"jsonrpc": "2.0", "id": 42, "result": {}}
