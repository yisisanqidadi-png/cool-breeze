"""Unit tests for `scripts/verify_live_s7_adversarial.py`."""

from __future__ import annotations

import importlib.util
import json
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

from cool_breeze.core.clock import Clock, ManualClock
from cool_breeze.core.schemas import LLMChunk, LLMRequest, ReminderAction
from cool_breeze.funnel.neural_backend import NeuralEmbeddingBackend, NeuralEmbeddingConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "verify_live_s7_adversarial.py"


def _load_s7_module() -> Any:
    mod_name = "verify_live_s7_adversarial"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


s7_script = _load_s7_module()


def _make_fake_npu_probe(tmp_path: Path) -> dict[str, Any]:
    model_dir = tmp_path / "bge-small-zh-v1.5"
    model_dir.mkdir(parents=True, exist_ok=True)
    tok = model_dir / "tokenizer.json"
    xml = model_dir / "model.xml"
    bin_f = model_dir / "model.bin"
    onnx = model_dir / "model_int8.onnx"
    tok.write_text("{}", encoding="utf-8")
    xml.write_text("<net/>", encoding="utf-8")
    bin_f.write_bytes(b"00")
    onnx.write_bytes(b"00")
    return {
        "packages": {
            "openvino": True,
            "onnxruntime": True,
            "tokenizers": True,
            "numpy": True,
        },
        "openvino_devices": ["CPU", "NPU"],
        "has_intel_npu": True,
        "onnx_providers": ["CPUExecutionProvider"],
        "has_onnx_cpu_ep": True,
        "artifacts": {
            "model_dir": str(model_dir),
            "tokenizer": str(tok),
            "openvino_ir": str(xml),
            "onnx_model": str(onnx),
        },
        "recommended_tier": "openvino_npu",
        "zero_igpu_contention": True,
    }


def _make_semantic_mock_npu_backend(tmp_path: Path) -> NeuralEmbeddingBackend:
    """Create a deterministic mock OpenVINO NPU backend matching urgent semantics."""
    urgent_cues = (
        # Chinese & English urgency prototypes
        "成功率",
        "报错",
        "异常",
        "超时",
        "连接池",
        "宕机",
        "故障",
        "回滚",
        "阻塞",
        "签名",
        "证书",
        "权限",
        "热修复",
        "客户演示",
        "会议",
        "error rate",
        "crash",
        "oauth",
        "staging",
        "blocker",
        "deadline",
        "hardware device",
        "outage",
        # Zero-lexical-overlap colloquial urgents in S7
        "卡单",
        "悬在半空",
        "终审提前",
        "拎着电脑",
        "主控盒灯全变红",
        "黑着没反应",
    )

    def _mock_ov_loader(_m: Path, _t: Path, _max_len: int) -> tuple[Any, Any]:
        def _tok(text: str, _lim: int) -> tuple[list[int], list[int], list[int]]:
            folded = text.lower()
            is_urg = any(cue in folded for cue in urgent_cues)
            return ([1, 2], [1, 1], [0, 0]) if is_urg else ([3, 4], [1, 1], [0, 0])

        def _infer(ids: list[int], _mask: list[int], _tids: list[int]) -> list[list[list[float]]]:
            if ids[0] == 1:
                return [[[1.0, 0.0], [0.8, 0.2]]]
            return [[[0.0, 1.0], [0.2, 0.8]]]

        return _tok, _infer

    return NeuralEmbeddingBackend(
        config=NeuralEmbeddingConfig(cosine_floor=0.0, pooling="cls"),
        _openvino_loader=_mock_ov_loader,
        _probe_override=_make_fake_npu_probe(tmp_path),
    )


class _MockPragmaticAsyncLLMProvider:
    """Async mock LLMProvider modeling Qwen3-4B pragmatic & temporal JSON triage."""

    def __init__(self, clock: Clock) -> None:
        self._clock = clock
        self.calls: int = 0

    @property
    def name(self) -> str:
        return "mock-qwen3-4b-pragmatic"

    def _build_json(self, user_prompt: str) -> str:
        event_text = user_prompt.split("\n\n[EVENT]\n", 1)[-1].strip()
        # Pragmatic & past-tense hard negatives -> silent_log (u=1)
        if "模拟崩盘动画" in event_text or "哈哈哈哈" in event_text:
            payload = {
                "action": "silent_log",
                "urgency": 1,
                "title": "群聊玩笑",
                "summary": "同事调侃演示动画，非真实线上故障。",
                "reasoning": "Sarcastic banter about a demo animation, not a live outage.",
            }
        elif "复盘文档归档" in event_text or "上个月" in event_text:
            payload = {
                "action": "silent_log",
                "urgency": 1,
                "title": "历史复盘归档",
                "summary": "上月故障的经验教训文档归档，无需打断。",
                "reasoning": "Past-tense postmortem archive from last month; informational only.",
            }
        # Explicit anchors + colloquial zero-overlap urgents -> interrupt (u=5)
        elif any(
            cue in event_text
            for cue in (
                "auth-gw",
                "checkout-api",
                "大面积卡单",
                "终审提前十分钟",
                "主控盒灯全变红",
            )
        ):
            payload = {
                "action": "interrupt",
                "urgency": 5,
                "title": "紧急异常需立即处理",
                "summary": event_text[:60],
                "reasoning": "Active high-impact operational/schedule emergency requiring immediate action.",
            }
        else:
            payload = {
                "action": "silent_log",
                "urgency": 1,
                "title": "日常消息",
                "summary": event_text[:60],
                "reasoning": "Ambient non-urgent chatter.",
            }
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

    async def stream_generate(self, request: LLMRequest) -> AsyncIterator[LLMChunk]:
        self.calls += 1
        # Simulate realistic prefill TTFT (40ms) + streaming decode (2 chunks x 25ms)
        await self._clock.sleep(0.04)
        text = self._build_json(request.user_prompt)
        mid = max(1, len(text) // 2)
        yield LLMChunk(
            request_id=request.request_id,
            delta=text[:mid],
            token_index=0,
            timestamp_ms=self._clock.now_ms(),
        )
        await self._clock.sleep(0.025)
        yield LLMChunk(
            request_id=request.request_id,
            delta=text[mid:],
            token_index=1,
            timestamp_ms=self._clock.now_ms(),
            is_final=True,
            prompt_tokens=request.estimate_prompt_tokens(),
            completion_tokens=max(2, len(text) // 4),
        )


def test_select_s7_events_adversarial_and_configurable_ambient() -> None:
    default_events = s7_script.select_s7_events()
    assert len(default_events) == 12
    adv_ids = {
        ev.event_id
        for ev in default_events
        if ev.metadata.get("adversarial_category") is not None
    }
    assert adv_ids == {
        "s7-0046",
        "s7-0047",
        "s7-0048",
        "s7-0049",
        "s7-0050",
        "s7-0051",
        "s7-0052",
    }
    ambient = [
        ev for ev in default_events if ev.metadata.get("adversarial_category") is None
    ]
    assert len(ambient) == 5
    assert all(
        ev.metadata.get("ground_truth_action") == ReminderAction.SILENT_LOG.value
        for ev in ambient
    )
    # Strictly non-decreasing timestamps
    timestamps = [ev.timestamp_ms for ev in default_events]
    assert timestamps == sorted(timestamps)

    zero_ambient = s7_script.select_s7_events(noise_sample=0)
    assert len(zero_ambient) == 7

    ten_ambient = s7_script.select_s7_events(noise_sample=10)
    assert len(ten_ambient) == 17

    with pytest.raises(ValueError, match="noise_sample"):
        s7_script.select_s7_events(noise_sample=-1)


def test_resolve_arms_defaults_optional_fourth_and_dry_run() -> None:
    assert s7_script.resolve_arms(None) == [
        "lexical_sim",
        "neural_sim",
        "neural_live_llm",
    ]
    assert s7_script.resolve_arms(["lexical_sim", "lexical_live_llm", "lexical_sim"]) == [
        "lexical_sim",
        "lexical_live_llm",
    ]
    assert s7_script.resolve_arms(
        ["lexical_sim", "neural_sim", "neural_live_llm"],
        dry_run_sim_only=True,
    ) == ["lexical_sim", "neural_sim"]
    assert s7_script.resolve_arms(["neural_live_llm"], dry_run_sim_only=True) == [
        "lexical_sim",
        "neural_sim",
    ]
    with pytest.raises(ValueError, match="Unsupported arm"):
        s7_script.resolve_arms(["bogus_arm"])


@pytest.mark.asyncio
async def test_lexical_sim_arm_reproduces_s7_failures_and_formats_reports() -> None:
    report = await s7_script.run_s7_adversarial_evaluation(
        arms=("lexical_sim",),
        noise_sample=5,
    )
    assert len(report.arms) == 1
    arm_run = report.arms[0]
    s = arm_run.summary

    assert s.arm == "lexical_sim"
    assert s.total_events == 12
    assert s.adversarial_events == 7
    assert s.ambient_events == 5
    assert s.tp_count == 2
    assert s.fn_count == 3
    assert s.fp_count == 2
    assert s.tn_count == 5
    assert s.urgent_precision == pytest.approx(0.5)
    assert s.urgent_recall == pytest.approx(0.4)
    assert s.urgent_f1 == pytest.approx(0.4444, abs=1e-4)
    assert s.l1_urgent_recall == pytest.approx(0.6)
    assert s.ambient_l2_calls == 0
    assert s.ambient_fp_count == 0
    assert s.l1_active_tier == "lexical"
    assert s.l1_active_device == "cpu_lexical"
    assert s.zero_igpu_contention is True
    assert s.l2_calls == 5
    assert s.l2_avg_ttft_ms > 0.0
    assert s.l2_avg_e2e_ms > s.l2_avg_ttft_ms

    by_id = {rec.event_id: rec for rec in arm_run.events}
    # Explicit anchors -> TP
    assert by_id["s7-0046"].interrupt_outcome == "TP"
    assert by_id["s7-0046"].correct is True
    assert by_id["s7-0047"].interrupt_outcome == "TP"
    assert by_id["s7-0047"].correct is True
    # Zero-lexical-overlap colloquial urgents -> FN
    assert by_id["s7-0048"].l1_keep is False
    assert by_id["s7-0048"].l2_called is False
    assert by_id["s7-0048"].interrupt_outcome == "FN"
    assert by_id["s7-0049"].l2_called is True
    assert by_id["s7-0049"].predicted_action == "defer_digest"
    assert by_id["s7-0049"].interrupt_outcome == "FN"
    assert by_id["s7-0050"].l1_keep is False
    assert by_id["s7-0050"].interrupt_outcome == "FN"
    # Sarcastic & past-tense hard negatives -> FP under sim L2
    assert by_id["s7-0051"].predicted_action == "interrupt"
    assert by_id["s7-0051"].interrupt_outcome == "FP"
    assert by_id["s7-0052"].predicted_action == "interrupt"
    assert by_id["s7-0052"].interrupt_outcome == "FP"

    # Markdown and JSON serialization
    md = s7_script.format_markdown_report(report)
    assert "Cross-Arm Summary Comparison" in md
    assert "Per-Case Adversarial & Ambient Matrix Across Arms" in md
    assert "`lexical_sim`" in md
    for eid in ("s7-0046", "s7-0047", "s7-0048", "s7-0049", "s7-0050", "s7-0051", "s7-0052"):
        assert eid in md

    json_payload = json.loads(json.dumps(report.model_dump(mode="json"), ensure_ascii=False))
    assert json_payload["scenario_id"] == "S7_adversarial_hard_cases"
    assert len(json_payload["arms"]) == 1
    assert json_payload["arms"][0]["summary"]["urgent_f1"] == pytest.approx(0.4444, abs=1e-4)
    assert len(json_payload["arms"][0]["events"]) == 12


@pytest.mark.asyncio
async def test_neural_live_llm_closes_all_s7_failures_with_mock_provider(
    tmp_path: Path,
) -> None:
    mock_npu_backend = _make_semantic_mock_npu_backend(tmp_path)
    live_clock = ManualClock(start_ms=0)
    mock_llm = _MockPragmaticAsyncLLMProvider(clock=live_clock)

    report = await s7_script.run_s7_adversarial_evaluation(
        arms=("lexical_sim", "neural_sim", "lexical_live_llm", "neural_live_llm"),
        noise_sample=5,
        neural_backend=mock_npu_backend,
        live_provider=mock_llm,
        live_clock=live_clock,
        base_url="http://mock-local/v1",
        model="mock-qwen3-4b-pragmatic",
    )

    by_arm = {ar.summary.arm: ar for ar in report.arms}
    lex_sim = by_arm["lexical_sim"]
    neu_sim = by_arm["neural_sim"]
    lex_live = by_arm["lexical_live_llm"]
    neu_live = by_arm["neural_live_llm"]

    # 1. Baseline lexical_sim reproduces 3 FN + 2 FP (F1 = 0.4444)
    assert lex_sim.summary.urgent_f1 == pytest.approx(0.4444, abs=1e-4)
    assert lex_sim.summary.fn_count == 3
    assert lex_sim.summary.fp_count == 2

    # 2. neural_sim rescues zero-overlap urgents past L1 (l1_urgent_recall 0.6 -> 1.0) on NPU
    assert neu_sim.summary.l1_active_tier == "openvino_npu"
    assert neu_sim.summary.l1_active_device == "NPU"
    assert neu_sim.summary.zero_igpu_contention is True
    assert neu_sim.summary.l1_urgent_recall == pytest.approx(1.0)
    assert neu_sim.summary.ambient_l2_calls == 0

    # 3. lexical_live_llm eliminates sarcastic/past-tense FPs via real-LLM pragmatics,
    #    but still suffers 2 FNs dropped by lexical L1 (`s7-0048`, `s7-0050`).
    assert lex_live.summary.fp_count == 0
    assert lex_live.summary.fn_count == 2
    assert lex_live.summary.urgent_precision == pytest.approx(1.0)
    assert lex_live.summary.urgent_recall == pytest.approx(0.6)
    assert lex_live.summary.urgent_f1 == pytest.approx(0.75)

    # 4. neural_live_llm closes ALL 5 failures -> F1 = 1.0, 0 JSON fallbacks, measured latencies
    assert neu_live.summary.l1_active_tier == "openvino_npu"
    assert neu_live.summary.l1_active_device == "NPU"
    assert neu_live.summary.zero_igpu_contention is True
    assert neu_live.summary.tp_count == 5
    assert neu_live.summary.fn_count == 0
    assert neu_live.summary.fp_count == 0
    assert neu_live.summary.tn_count == 7
    assert neu_live.summary.urgent_precision == pytest.approx(1.0)
    assert neu_live.summary.urgent_recall == pytest.approx(1.0)
    assert neu_live.summary.urgent_f1 == pytest.approx(1.0)
    assert neu_live.summary.urgent_f1 > lex_live.summary.urgent_f1 > lex_sim.summary.urgent_f1
    assert neu_live.summary.l2_json_fallbacks == 0
    assert neu_live.summary.l2_calls == 7
    assert neu_live.summary.ambient_l2_calls == 0
    assert neu_live.summary.ambient_fp_count == 0
    assert neu_live.summary.l2_avg_ttft_ms == pytest.approx(40.0, abs=1.0)
    assert neu_live.summary.l2_avg_e2e_ms == pytest.approx(65.0, abs=1.0)

    neu_live_by_id = {rec.event_id: rec for rec in neu_live.events}
    # Confirm sarcastic & past-tense hard negatives parsed cleanly as silent_log
    for fp_id in ("s7-0051", "s7-0052"):
        assert neu_live_by_id[fp_id].l2_called is True
        assert neu_live_by_id[fp_id].predicted_action == "silent_log"
        assert neu_live_by_id[fp_id].predicted_urgency == 1
        assert neu_live_by_id[fp_id].interrupt_outcome == "TN"
        assert neu_live_by_id[fp_id].correct is True
        assert neu_live_by_id[fp_id].l2_ttft_ms is not None
        assert neu_live_by_id[fp_id].l2_total_ms is not None
    # Confirm all 3 colloquial urgents rescued and classified as interrupt (u=5)
    for fn_id in ("s7-0048", "s7-0049", "s7-0050"):
        assert neu_live_by_id[fn_id].l1_keep is True
        assert neu_live_by_id[fn_id].predicted_action == "interrupt"
        assert neu_live_by_id[fn_id].predicted_urgency == 5
        assert neu_live_by_id[fn_id].interrupt_outcome == "TP"
        assert neu_live_by_id[fn_id].correct is True

    # Confirm Markdown failure-closure section captures the improvement
    md = s7_script.format_markdown_report(report)
    assert "S7 Failure-Case Closure Summary" in md
    assert "`lexical_sim` -> `neural_live_llm`" in md
    assert "`openvino_npu`" in md
    assert mock_llm.calls == lex_live.summary.l2_calls + neu_live.summary.l2_calls


def test_cli_dry_run_sim_only_writes_markdown_and_json(tmp_path: Path) -> None:
    md_path = tmp_path / "s7_report.md"
    json_path = tmp_path / "s7_report.json"
    missing_model_dir = tmp_path / "no-such-model"

    rc = s7_script.main(
        [
            "--dry-run-sim-only",
            "--noise-sample",
            "3",
            "--neural-model-dir",
            str(missing_model_dir),
            "--output-md",
            str(md_path),
            "--output-json",
            str(json_path),
        ]
    )
    assert rc == 0
    assert md_path.is_file()
    assert json_path.is_file()

    data = json.loads(json_path.read_text(encoding="utf-8"))
    arm_names = [a["summary"]["arm"] for a in data["arms"]]
    assert arm_names == ["lexical_sim", "neural_sim"]
    assert data["arms"][0]["summary"]["total_events"] == 10
    assert data["arms"][1]["summary"]["l1_active_tier"] == "lexical_fallback"
    assert data["arms"][1]["summary"]["zero_igpu_contention"] is True

    md_text = md_path.read_text(encoding="utf-8")
    assert "`lexical_sim`" in md_text
    assert "`neural_sim`" in md_text
