"""Tests for v0.5.2 optional ModelScope Studio API-Inference switch, extra_body & <think> handling."""

from __future__ import annotations

import importlib.util
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

from cool_breeze.core.schemas import EventEpisode, EventSource, Priority
from cool_breeze.funnel.l2_decider import parse_decision_json

REPO_ROOT = Path(__file__).resolve().parents[1]
_HAS_FASTAPI = importlib.util.find_spec("fastapi") is not None


class _MockModelScopeServer:
    """Loopback OpenAI-compatible SSE server simulating ModelScope API-Inference."""

    def __init__(self) -> None:
        self.received_payloads: list[dict[str, Any]] = []
        self.received_auth: list[str] = []
        self.status_code: int = 200
        self.reply_text: str = "<think>internal draft</think>真模型已收到，当前一切正常。"
        self.error_body: str = '{"error":"rate limit"}'

        outer = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8")
                outer.received_payloads.append(json.loads(raw))
                outer.received_auth.append(self.headers.get("Authorization", ""))
                if outer.status_code != 200:
                    body = outer.error_body.encode("utf-8")
                    self.send_response(outer.status_code)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.end_headers()
                chunk1 = {
                    "choices": [{"delta": {"content": outer.reply_text}}],
                }
                chunk2 = {
                    "choices": [],
                    "usage": {"prompt_tokens": 25, "completion_tokens": 12},
                }
                self.wfile.write(f"data: {json.dumps(chunk1, ensure_ascii=False)}\n\n".encode())
                self.wfile.write(f"data: {json.dumps(chunk2, ensure_ascii=False)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        self._httpd = HTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self._httpd.server_address[1]
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def __enter__(self) -> _MockModelScopeServer:
        self._thread.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=2.0)


def test_l2_parse_decision_json_strips_qwen3_think_blocks() -> None:
    ep = EventEpisode(
        episode_id="ep-think",
        source=EventSource.IM_GROUP,
        channel_id="#ops",
        window_start_ms=0,
        window_end_ms=0,
        event_ids=["e-1"],
        merged_text="刚才看老王演示那个模拟崩盘动画哈哈哈哈",
        raw_count=1,
        priority=Priority.P2_NORMAL,
    )
    raw = (
        '<think>Maybe {"action":"interrupt","urgency":5,"title":"wrong"}? No, it is a joke.</think>\n'
        '{"action":"silent_log","urgency":1,"title":"玩笑讨论","summary":"非真实故障","reasoning":"joke"}'
    )
    dec, used_fallback = parse_decision_json(raw, episode=ep)
    assert used_fallback is False
    assert dec.urgency == 1
    assert dec.action.value == "silent_log"
    assert dec.title == "玩笑讨论"


@pytest.mark.skipif(not _HAS_FASTAPI, reason="fastapi optional [live] extra not installed")
def test_studio_api_inference_toggle_end_to_end_fallback_cap_and_privacy(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from cool_breeze.web import DashboardConfig, create_app

    secret_token = "ms-super-secret-token-987654"
    with _MockModelScopeServer() as mock_srv:
        cfg = DashboardConfig(
            mode="demo_replay",
            repo_root=REPO_ROOT,
            default_speedup=40.0,
            api_inference_base_url=mock_srv.base_url,
            api_inference_model="Qwen/Qwen3-8B",
            api_inference_api_key=secret_token,
            api_inference_max_calls_per_session=2,
        )
        with TestClient(create_app(cfg)) as client:
            # 1. Default stays strictly zero-cost Sim (`active=False`), secret never exposed
            st0 = client.get("/api/state")
            assert st0.status_code == 200
            sid = st0.headers["X-Cool-Breeze-Session"]
            assert secret_token not in st0.text
            api0 = st0.json()["metrics"]["api_inference"]
            assert api0["supported"] is True
            assert api0["server_configured"] is True
            assert api0["active"] is False
            assert api0["backend"] == "sim"

            # 2. Switch ON ModelScope API-Inference (scope=p0_chat) -> 1-click using server secret
            sw_on = client.post(
                "/api/provider",
                headers={"X-Cool-Breeze-Session": sid},
                json={"backend": "modelscope_api", "scope": "p0_chat", "model": "Qwen/Qwen3-8B"},
            )
            assert sw_on.status_code == 200
            assert secret_token not in sw_on.text
            assert sw_on.json()["metrics"]["api_inference"]["active"] is True
            assert "modelscope:Qwen/Qwen3-8B" in sw_on.json()["metrics"]["provider_name"]

            # 3. P0 Chat hits live ModelScope endpoint with enable_thinking=False and strips <think>
            chat1 = client.post(
                "/api/chat",
                headers={"X-Cool-Breeze-Session": sid},
                json={"content": "你现在收集到多少信息了？"},
            )
            assert chat1.status_code == 200
            assert "<think>" not in chat1.json()["reply"]
            assert "真模型已收到" in chat1.json()["reply"]
            assert len(mock_srv.received_payloads) == 1
            assert mock_srv.received_payloads[0]["model"] == "Qwen/Qwen3-8B"
            assert mock_srv.received_payloads[0]["enable_thinking"] is False
            assert mock_srv.received_auth[0] == f"Bearer {secret_token}"

            # 4. Restarting replay preserves active API-Inference toggle seamlessly
            rep = client.post(
                "/api/replay/start",
                headers={"X-Cool-Breeze-Session": sid},
                json={"scenario_id": "S1_burst_noise", "speedup": 60.0},
            )
            assert rep.status_code == 200
            assert rep.json()["metrics"]["api_inference"]["active"] is True
            client.post("/api/replay/stop", headers={"X-Cool-Breeze-Session": sid})

            # 5. Upstream HTTP 429 degrades gracefully to Sim without crashing AND redacts secret
            mock_srv.status_code = 429
            mock_srv.error_body = f'{{"error":"rate limit for {secret_token}"}}'
            chat2 = client.post(
                "/api/chat",
                headers={"X-Cool-Breeze-Session": sid},
                json={"content": "现在有哪些紧急告警？"},
            )
            assert chat2.status_code == 200
            assert secret_token not in chat2.text
            assert "HTTP 429" in chat2.json()["reply"]

            # 6. Per-session quota cap (2 calls used) auto-falls back to Sim without calling upstream
            mock_srv.status_code = 200
            chat3 = client.post(
                "/api/chat",
                headers={"X-Cool-Breeze-Session": sid},
                json={"content": "再查一下当前状态"},
            )
            assert chat3.status_code == 200
            assert len(mock_srv.received_payloads) == 2  # No 3rd network call!

            # 7. Switching back to zero-cost Sim cleanly resets active state
            sw_off = client.post(
                "/api/provider",
                headers={"X-Cool-Breeze-Session": sid},
                json={"backend": "sim"},
            )
            assert sw_off.status_code == 200
            assert sw_off.json()["metrics"]["api_inference"]["active"] is False

    # 8. BYOK required when server secret is absent; clearing on sim; invalid model rejected; rejected in local_live
    with _MockModelScopeServer() as mock_byok:
        cfg_byok = DashboardConfig(
            mode="demo_replay",
            repo_root=REPO_ROOT,
            api_inference_base_url=mock_byok.base_url,
        )
        with TestClient(create_app(cfg_byok)) as c_byok:
            st_b = c_byok.get("/api/state")
            sid_b = st_b.headers["X-Cool-Breeze-Session"]
            no_key = c_byok.post(
                "/api/provider",
                headers={"X-Cool-Breeze-Session": sid_b},
                json={"backend": "modelscope_api"},
            )
            assert no_key.status_code == 400

            bad_model = c_byok.post(
                "/api/provider",
                headers={"X-Cool-Breeze-Session": sid_b},
                json={"backend": "modelscope_api", "model": "bad model!@#", "api_key": "ms-byok-secret"},
            )
            assert bad_model.status_code == 400

            byok_on = c_byok.post(
                "/api/provider",
                headers={"X-Cool-Breeze-Session": sid_b},
                json={
                    "backend": "modelscope_api",
                    "scope": "all",
                    "model": "Qwen/Qwen3-32B",
                    "api_key": "ms-byok-secret",
                },
            )
            assert byok_on.status_code == 200
            assert "ms-byok-secret" not in byok_on.text
            api_b = byok_on.json()["metrics"]["api_inference"]
            assert api_b["active"] is True
            assert api_b["using_byok"] is True
            assert api_b["calls_limit"] is None

            # Switch to sim clears BYOK secret from session memory
            byok_off = c_byok.post(
                "/api/provider",
                headers={"X-Cool-Breeze-Session": sid_b},
                json={"backend": "sim"},
            )
            assert byok_off.status_code == 200
            assert byok_off.json()["metrics"]["api_inference"]["using_byok"] is False
            re_on_no_key = c_byok.post(
                "/api/provider",
                headers={"X-Cool-Breeze-Session": sid_b},
                json={"backend": "modelscope_api"},
            )
            assert re_on_no_key.status_code == 400

    live_cfg = DashboardConfig(
        mode="local_live",
        repo_root=REPO_ROOT,
        local_memory_db=tmp_path / "live_no_api.db",
        enable_focus_adapter=False,
        enable_trace_recorder=False,
    )
    with TestClient(create_app(live_cfg)) as c_live:
        blocked = c_live.post("/api/provider", json={"backend": "modelscope_api", "api_key": "ms-123"})
        assert blocked.status_code == 400
