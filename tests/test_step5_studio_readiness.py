"""Step 5 readiness tests: ModelScope Studio `app.py`, S6/S7 web playback, and release kit."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

_HAS_FASTAPI = importlib.util.find_spec("fastapi") is not None


def test_release_deliverables_and_breezebench_v2_dataset_card_exist() -> None:
    required_docs = [
        REPO_ROOT / "docs" / "PROPOSAL_AIHT2027_5_1.md",
        REPO_ROOT / "docs" / "DEMO_VIDEO_SCRIPT.md",
        REPO_ROOT / "docs" / "MODELSCOPE_RELEASE_KIT.md",
        REPO_ROOT / "docs" / "INTEGRATION_GUIDE.md",
        REPO_ROOT / "docs" / "BREEZEBENCH_V1_REPORT.md",
        REPO_ROOT / "docs" / "BREEZEBENCH_V2_REPORT.md",
        REPO_ROOT / "docs" / "REGISTRATION_KIT.md",
        REPO_ROOT / "Dockerfile",
        REPO_ROOT / "requirements.txt",
        REPO_ROOT / "app.py",
    ]
    for path in required_docs:
        assert path.is_file(), f"Missing release deliverable: {path}"
        assert path.stat().st_size > 100

    v2_dir = REPO_ROOT / "datasets" / "breezebench_v2"
    assert (v2_dir / "README.md").is_file()
    for name in (
        "S1_burst_noise.jsonl",
        "S2_cross_source_escalation.jsonl",
        "S3_fg_bg_preemption.jsonl",
        "S4_focus_etiquette_cooldown.jsonl",
        "S5_feedback_adaptation.jsonl",
        "S6_multimodal_chat_rules.jsonl",
        "S7_adversarial_hard_cases.jsonl",
    ):
        assert (v2_dir / name).is_file(), f"Missing BreezeBench-v2 trace: {name}"


@pytest.mark.skipif(not _HAS_FASTAPI, reason="fastapi optional [live] extra not installed")
def test_modelscope_studio_app_exposes_all_v2_scenarios_and_runs_s6() -> None:
    from fastapi.testclient import TestClient

    spec = importlib.util.spec_from_file_location("studio_app", REPO_ROOT / "app.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Confirm bind-host safety helper still enforces loopback in local_live mode
    assert mod.resolve_bind_host("demo_replay", None, allow_non_loopback=False) == "0.0.0.0"
    assert mod.resolve_bind_host("local_live", None, allow_non_loopback=False) == "127.0.0.1"
    with pytest.raises(ValueError, match="Refusing to bind local_live"):
        mod.resolve_bind_host("local_live", "0.0.0.0", allow_non_loopback=False)

    with TestClient(mod.app) as client:
        # ModelScope Studio Gradio/FC probes must succeed without allocating sessions
        cfg = client.get("/config")
        assert cfg.status_code == 200
        assert cfg.json()["status"] == "ok"
        assert client.head("/config").status_code == 200
        inv = client.post("/invoke", json={})
        assert inv.status_code == 200
        assert inv.json()["status"] == "ok"

        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["mode"] == "demo_replay"
        assert health.json()["active_sessions"] == 0

        res = client.get("/api/state")
        assert res.status_code == 200
        state = res.json()
        assert state["metrics"]["mode"] == "demo_replay"
        scenario_ids = {item["id"] for item in state["scenarios"]}
        assert "S1_burst_noise" in scenario_ids
        assert "S6_multimodal_chat_rules" in scenario_ids
        assert "S7_adversarial_hard_cases" in scenario_ids
        assert "multimodal_demo_v1" in scenario_ids
        # Studio mode must never expose local capture files
        assert not any(sid.startswith("capture:") for sid in scenario_ids)

        # Smoke-start S6_multimodal_chat_rules & stop cleanly
        start_res = client.post(
            "/api/replay/start",
            json={"scenario_id": "S6_multimodal_chat_rules", "speedup": 60.0},
        )
        assert start_res.status_code == 200
        stop_res = client.post("/api/replay/stop")
        assert stop_res.status_code == 200


@pytest.mark.skipif(not _HAS_FASTAPI, reason="fastapi optional [live] extra not installed")
def test_studio_homepage_html_loads_zero_external_cdn() -> None:
    from fastapi.testclient import TestClient

    spec = importlib.util.spec_from_file_location("studio_app_html", REPO_ROOT / "app.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    with TestClient(mod.app) as client:
        html_res = client.get("/")
        assert html_res.status_code == 200
        body = html_res.text
        assert "Cool Breeze" in body
        assert "cdn.jsdelivr.net" not in body
        assert "unpkg.com" not in body
        assert client.get("/favicon.ico").status_code == 204
        assert client.get("/api/health").json()["active_sessions"] == 0

        # ModelScope Studio reverse proxy may rewrite internal Host while browser sends *.ms.show Origin
        st = client.get("/api/state")
        sid = st.headers["X-Cool-Breeze-Session"]
        with client.websocket_connect(
            f"/ws?session_id={sid}",
            headers={"Host": "127.0.0.1:7860", "Origin": "https://star1794-coolbrezze.ms.show"},
        ) as ws:
            snap = ws.receive_json()
            assert snap["type"] == "snapshot"
