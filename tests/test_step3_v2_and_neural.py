"""Step 3 tests: >=80% Token savings, 2B-Lite 3-tier Neural L1, S6/S7 v2, and real-capture eval."""

from __future__ import annotations

from pathlib import Path

import pytest

from cool_breeze.adapters.recorder import (
    load_jsonl_events_resilient,
    merge_and_rebase_traces,
)
from cool_breeze.core.clock import ManualClock
from cool_breeze.core.runtime import load_replay_config
from cool_breeze.core.schemas import EventSource, FocusState, RawEvent
from cool_breeze.eval import (
    DEFAULT_SCENARIOS,
    BaselineId,
    ScenarioId,
    build_scenario,
    evaluate_real_capture_trace,
    format_neural_ablation_markdown,
    format_real_capture_markdown,
    format_suite_markdown,
    run_breezebench_suite,
)
from cool_breeze.funnel.l0_coalescer import L0Coalescer, L0Config
from cool_breeze.funnel.l1_scorer import BilingualLexicalBackend, L1Config, L1Scorer
from cool_breeze.funnel.neural_backend import (
    NeuralEmbeddingBackend,
    NeuralEmbeddingConfig,
    build_l1_embedding_backend,
    probe_npu_capabilities,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_fake_probe(tmp_path: Path, *, has_npu: bool = True, has_onnx: bool = True) -> dict:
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
            "openvino": has_npu,
            "onnxruntime": has_onnx,
            "tokenizers": True,
            "numpy": True,
        },
        "openvino_devices": ["CPU", "NPU"] if has_npu else ["CPU"],
        "has_intel_npu": has_npu,
        "onnx_providers": ["CPUExecutionProvider"] if has_onnx else [],
        "has_onnx_cpu_ep": has_onnx,
        "artifacts": {
            "model_dir": str(model_dir),
            "tokenizer": str(tok),
            "openvino_ir": str(xml),
            "onnx_model": str(onnx),
        },
        "recommended_tier": "openvino_npu" if has_npu else ("onnx_cpu" if has_onnx else "lexical_fallback"),
        "zero_igpu_contention": True,
    }


def test_l0_focus_aware_busy_window_extends_and_flushes_cleanly() -> None:
    clock = ManualClock(start_ms=0)
    cfg = L0Config(
        window_idle_ms=12_000,
        window_max_ms=30_000,
        busy_window_idle_ms=20_000,
        busy_window_max_ms=38_000,
    )
    l0 = L0Coalescer(clock=clock, config=cfg)

    # In IDLE, window deadline is +12_000ms
    l0.ingest(
        RawEvent(
            event_id="e-idle",
            timestamp_ms=1_000,
            source=EventSource.IM_GROUP,
            channel_id="#team",
            sender="alice",
            content="常规同步讨论消息 1",
        )
    )
    assert l0.next_flush_deadline_ms() == 13_000

    # Switch to DEEP_WORK -> window extends to +20_000ms
    l0.ingest(
        RawEvent(
            event_id="f-dw",
            timestamp_ms=5_000,
            source=EventSource.FOCUS_STATE,
            channel_id="desktop",
            sender="win",
            content="deep work",
            metadata={"focus_state": FocusState.DEEP_WORK.value},
        )
    )
    assert l0.next_flush_deadline_ms() == 21_000
    assert l0.flush_due(15_000) == []

    # Returning to IDLE shrinks deadline back to 13_000 -> flush_due(15_000) flushes cleanly
    l0.ingest(
        RawEvent(
            event_id="f-idle",
            timestamp_ms=15_000,
            source=EventSource.FOCUS_STATE,
            channel_id="desktop",
            sender="win",
            content="idle",
            metadata={"focus_state": FocusState.IDLE.value},
        )
    )
    flushed = l0.flush_due(15_000)
    assert len(flushed) == 1
    assert flushed[0].event_ids == ["e-idle"]


@pytest.mark.asyncio
async def test_breezebench_v1_achieves_80pct_token_savings_with_full_quality() -> None:
    cfg, _ = load_replay_config(REPO_ROOT / "configs" / "replay_sim.yaml")
    report = await run_breezebench_suite(
        scenario_ids=DEFAULT_SCENARIOS,
        baselines=(BaselineId.B0_NAIVE, BaselineId.B3_COOL_BREEZE),
        config=cfg,
    )
    assert report.benchmark_version == "BreezeBench-v1"
    by_bl = {s.baseline: s for s in report.baseline_summaries}
    b3 = by_bl[BaselineId.B3_COOL_BREEZE]
    assert b3.efficiency.token_savings_pct_vs_b0 is not None
    assert b3.efficiency.token_savings_pct_vs_b0 >= 80.0
    assert b3.efficiency.call_reduction_pct_vs_b0 is not None
    assert b3.efficiency.call_reduction_pct_vs_b0 >= 84.0
    assert b3.quality.interrupt_f1 == 1.0
    assert b3.quality.defer_recall == 1.0
    assert b3.quality.false_interruption_rate == 0.0


def test_neural_backend_3tier_fallback_and_zero_igpu(tmp_path: Path) -> None:
    # 1. Safe probe without optional deps
    live_probe = probe_npu_capabilities(tmp_path / "missing-dir")
    assert live_probe["zero_igpu_contention"] is True
    assert live_probe["recommended_tier"] in ("openvino_npu", "onnx_cpu", "lexical_fallback")

    # 2. Tier 1: OpenVINO NPU active with CLS pooling + cache + zero iGPU
    def _mock_ov_loader(_m: Path, _t: Path, _max_len: int):
        def _tok(text: str, _lim: int):
            if "卡单" in text or "报错" in text or "故障" in text:
                return [1, 2], [1, 1], [0, 0]
            return [3, 4], [1, 1], [0, 0]

        def _infer(ids: list[int], _mask: list[int], _tids: list[int]):
            # Shape (1, seq_len, dim=2)
            if ids[0] == 1:
                return [[[1.0, 0.0], [0.5, 0.5]]]
            return [[[0.0, 1.0], [0.5, 0.5]]]

        return _tok, _infer

    probe_all = _make_fake_probe(tmp_path, has_npu=True, has_onnx=True)
    npu_backend = NeuralEmbeddingBackend(
        config=NeuralEmbeddingConfig(cosine_floor=0.0, pooling="cls"),
        _openvino_loader=_mock_ov_loader,
        _probe_override=probe_all,
    )
    assert npu_backend.info.active_tier == "openvino_npu"
    assert npu_backend.info.active_device == "NPU"
    assert npu_backend.info.is_neural_active is True
    assert npu_backend.info.zero_igpu_contention is True
    assert npu_backend.similarity("结算通道大面积卡单", "线上故障报错") == pytest.approx(1.0)
    assert npu_backend.similarity("结算通道大面积卡单", "中午喝拿铁咖啡") == pytest.approx(0.0)
    # Second call hits LRU cache
    _ = npu_backend.similarity("结算通道大面积卡单", "线上故障报错")
    assert npu_backend.stats.cache_hits >= 2

    # 3. Tier 1 failure -> Tier 2 ONNX CPU INT8 fallback with mean pooling
    def _failing_ov(_m: Path, _t: Path, _max_len: int):
        raise RuntimeError("simulated NPU driver init failure")

    def _mock_onnx_loader(_m: Path, _t: Path, _max_len: int):
        def _tok(text: str, _lim: int):
            return ([1, 2], [1, 1], [0, 0]) if "告警" in text else ([3, 4], [1, 0], [0, 0])

        def _infer(ids: list[int], _mask: list[int], _tids: list[int]):
            if ids[0] == 1:
                return [[[1.0, 0.0], [1.0, 0.0]]]
            return [[[0.0, 1.0], [9.0, 9.0]]]  # second token masked out by attention_mask=0

        return _tok, _infer

    onnx_backend = NeuralEmbeddingBackend(
        config=NeuralEmbeddingConfig(cosine_floor=0.0, pooling="mean"),
        _openvino_loader=_failing_ov,
        _onnx_loader=_mock_onnx_loader,
        _probe_override=probe_all,
    )
    assert onnx_backend.info.active_tier == "onnx_cpu"
    assert onnx_backend.info.active_device == "CPU"
    assert onnx_backend.info.is_neural_active is True
    assert onnx_backend.info.fallback_reason is not None
    assert "NPU driver init failure" in onnx_backend.info.fallback_reason
    assert onnx_backend.similarity("告警测试", "日常闲聊") == pytest.approx(0.0)

    # 4. Tier 3 lexical fallback when neither NPU nor ONNX is available
    probe_none = _make_fake_probe(tmp_path, has_npu=False, has_onnx=False)
    fallback_backend = NeuralEmbeddingBackend(
        config=NeuralEmbeddingConfig(),
        _probe_override=probe_none,
    )
    assert fallback_backend.info.active_tier == "lexical_fallback"
    assert fallback_backend.info.is_neural_active is False
    assert fallback_backend.embed("任意文本") is None
    assert fallback_backend.similarity("线上故障报错", "线上故障报错") == pytest.approx(1.0)

    # 5. Factory helper
    assert isinstance(build_l1_embedding_backend("lexical"), BilingualLexicalBackend)
    assert isinstance(build_l1_embedding_backend("neural"), NeuralEmbeddingBackend)


@pytest.mark.asyncio
async def test_s6_multimodal_chat_rules_and_safety_rail() -> None:
    cfg, _ = load_replay_config(REPO_ROOT / "configs" / "replay_sim.yaml")
    report = await run_breezebench_suite(
        scenario_ids=(ScenarioId.S6_MULTIMODAL_CHAT_RULES,),
        baselines=(
            BaselineId.B0_NAIVE,
            BaselineId.B3_COOL_BREEZE,
            BaselineId.B4_HYBRID_SPILLOVER,
        ),
        config=cfg,
    )
    assert report.benchmark_version == "BreezeBench-v2"
    by_bl = {r.baseline: r for r in report.runs}
    b3 = by_bl[BaselineId.B3_COOL_BREEZE]
    b4 = by_bl[BaselineId.B4_HYBRID_SPILLOVER]

    assert b3.chat_rules_applied >= 2
    assert b3.quality.interrupt_f1 == 1.0
    assert b3.quality.defer_recall == 1.0
    assert b3.quality.false_interruption_rate == 0.0
    assert b3.efficiency.token_savings_pct_vs_b0 is not None
    assert b3.efficiency.token_savings_pct_vs_b0 >= 90.0
    assert b3.failure_cases == []
    # Privacy-sensitive audio_voice and camera_vision alerts never leak to cloud spillover
    assert b4.efficiency.privacy_leaked_calls == 0


@pytest.mark.asyncio
async def test_s7_adversarial_hard_cases_and_neural_l1_rescue(tmp_path: Path) -> None:
    cfg, _ = load_replay_config(REPO_ROOT / "configs" / "replay_sim.yaml")
    report = await run_breezebench_suite(
        scenario_ids=(ScenarioId.S7_ADVERSARIAL_HARD_CASES,),
        baselines=(BaselineId.B0_NAIVE, BaselineId.B3_COOL_BREEZE),
        config=cfg,
    )
    b3_run = next(r for r in report.runs if r.baseline == BaselineId.B3_COOL_BREEZE)
    failure_types = {fc.failure_type for fc in b3_run.failure_cases}
    # S7 intentionally exposes honest lexical FN and sarcastic/past-tense FP
    assert "false_negative_interrupt" in failure_types
    assert "false_positive_interrupt" in failure_types

    md = format_suite_markdown(report)
    assert "失败案例分析" in md
    assert "s7-" in md

    # Demonstrate structurally that a dense neural EmbeddingBackend rescues zero-overlap L1 drops
    probe_all = _make_fake_probe(tmp_path, has_npu=True, has_onnx=True)

    def _semantic_mock_loader(_m: Path, _t: Path, _max_len: int):
        urgent_phrases = ("卡单", "悬在半空", "主控盒灯全变红", "宕机", "故障", "报错", "超时")

        def _tok(text: str, _lim: int):
            is_urg = any(p in text for p in urgent_phrases)
            return ([1], [1], [0]) if is_urg else ([2], [1], [0])

        def _infer(ids: list[int], _mask: list[int], _tids: list[int]):
            return [[[1.0, 0.0]]] if ids[0] == 1 else [[[0.0, 1.0]]]

        return _tok, _infer

    neural_backend = NeuralEmbeddingBackend(
        config=NeuralEmbeddingConfig(cosine_floor=0.0, pooling="cls"),
        _openvino_loader=_semantic_mock_loader,
        _probe_override=probe_all,
    )
    lex_scorer = L1Scorer(config=L1Config(drop_threshold=0.34))
    neu_scorer = L1Scorer(config=L1Config(drop_threshold=0.34), backend=neural_backend)
    s7_ds = build_scenario(ScenarioId.S7_ADVERSARIAL_HARD_CASES)
    paraphrase_ev = next(
        ev for ev in s7_ds.events if ev.metadata.get("adversarial_category") == "paraphrase_zero_overlap"
    )
    from cool_breeze.core.schemas import EventEpisode, Priority

    ep = EventEpisode(
        episode_id="ep-paraphrase",
        source=paraphrase_ev.source,
        channel_id=paraphrase_ev.channel_id,
        window_start_ms=paraphrase_ev.timestamp_ms,
        window_end_ms=paraphrase_ev.timestamp_ms,
        event_ids=[paraphrase_ev.event_id],
        merged_text=paraphrase_ev.content,
        raw_count=1,
        priority=Priority.P2_NORMAL,
    )
    lex_eval = lex_scorer.score(ep, now_ms=paraphrase_ev.timestamp_ms)
    neu_eval = neu_scorer.score(ep, now_ms=paraphrase_ev.timestamp_ms)
    assert lex_eval.should_escalate is False
    assert neu_eval.should_escalate is True
    assert neu_eval.score > lex_eval.score

    # Verify neural ablation markdown formatter runs cleanly
    neu_report = await run_breezebench_suite(
        scenario_ids=(ScenarioId.S7_ADVERSARIAL_HARD_CASES,),
        baselines=(BaselineId.B0_NAIVE, BaselineId.B3_COOL_BREEZE),
        config=cfg,
        l1_backend=neural_backend,
    )
    ablation_md = format_neural_ablation_markdown(
        report,
        neu_report,
        neural_backend.info.model_dump(mode="json"),
    )
    assert "openvino_npu" in ablation_md


@pytest.mark.asyncio
async def test_resilient_merge_and_real_capture_evaluation(tmp_path: Path) -> None:
    day1 = tmp_path / "capture_day1.jsonl"
    day2 = tmp_path / "capture_day2.jsonl"
    merged_out = tmp_path / "rebased_merged.jsonl"

    e1 = RawEvent(
        event_id="c-1",
        timestamp_ms=1_700_000_000_000,
        source=EventSource.FOCUS_STATE,
        channel_id="desktop",
        sender="win_focus",
        content="Focus entered deep_work",
        metadata={"focus_state": "deep_work"},
    )
    e2 = RawEvent(
        event_id="c-2",
        timestamp_ms=1_700_000_005_000,
        source=EventSource.WORKSPACE,
        channel_id="repo",
        sender="watchdog",
        content="File modified: src/app.py",
    )
    # 1ms overlap + duplicate event_id + truncated JSON line in day2
    e3_overlap = RawEvent(
        event_id="c-3",
        timestamp_ms=1_700_000_004_999,
        source=EventSource.WORKSPACE,
        channel_id="repo",
        sender="watchdog",
        content="File modified: src/app.py",
    )
    e4_next_day = RawEvent(
        event_id="c-4",
        timestamp_ms=1_700_050_000_000,  # ~13.8h later -> capped to max_gap_ms
        source=EventSource.FOCUS_STATE,
        channel_id="desktop",
        sender="win_focus",
        content="Focus returned to idle",
        metadata={"focus_state": "idle"},
    )

    day1.write_text(
        e1.model_dump_json() + "\n" + e2.model_dump_json() + "\n" + e3_overlap.model_dump_json() + "\n",
        encoding="utf-8",
    )
    day2.write_text(
        e2.model_dump_json() + "\n" + e4_next_day.model_dump_json() + "\n" + '{"event_id": "broken',
        encoding="utf-8",
    )

    info = merge_and_rebase_traces([day1, day2], merged_out, max_gap_ms=15_000)
    assert info["total_events"] == 4
    assert info["skipped_corrupt_lines"] == 1
    assert info["clamped_non_monotonic"] == 1
    assert info["duration_ms"] == 20_000  # 0 -> 5_000 -> 5_000 -> 20_000 (capped from 13.8h)

    reloaded, skipped, clamped = load_jsonl_events_resilient(merged_out)
    assert len(reloaded) == 4
    assert skipped == 0
    assert clamped == 0
    assert reloaded[0].timestamp_ms == 0

    cfg, _ = load_replay_config(REPO_ROOT / "configs" / "replay_sim.yaml")
    real_report = await evaluate_real_capture_trace(
        merged_out,
        config=cfg,
        prior_skipped_corrupt=info["skipped_corrupt_lines"],
        prior_clamped_non_monotonic=info["clamped_non_monotonic"],
    )
    assert real_report.total_events == 4
    assert real_report.skipped_corrupt_lines == 1
    assert real_report.clamped_non_monotonic == 1
    by_bl = {b.baseline: b for b in real_report.baselines}
    assert by_bl[BaselineId.B3_COOL_BREEZE].total_tokens <= by_bl[BaselineId.B0_NAIVE].total_tokens

    md = format_real_capture_markdown(real_report)
    assert "rebased_merged.jsonl" in md
    assert "B3 Cool Breeze" in md


def test_neural_artifact_discovery_prefers_fp32_on_npu_and_int8_on_cpu(tmp_path: Path) -> None:
    from cool_breeze.funnel.neural_backend import _discover_model_artifacts

    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    (tmp_path / "model.onnx").write_bytes(b"fp32")
    (tmp_path / "model_quantized.onnx").write_bytes(b"int8")

    artifacts = _discover_model_artifacts(tmp_path)
    assert artifacts["npu_onnx_model"] == tmp_path / "model.onnx"
    assert artifacts["onnx_model"] == tmp_path / "model_quantized.onnx"

    # Quantized-only directory must stay CPU-only (never fed to NPU compiler)
    q_only = tmp_path / "quant_only"
    q_only.mkdir()
    (q_only / "tokenizer.json").write_text("{}", encoding="utf-8")
    (q_only / "model_quantized.onnx").write_bytes(b"int8")
    q_artifacts = _discover_model_artifacts(q_only)
    assert q_artifacts["npu_onnx_model"] is None
    assert q_artifacts["onnx_model"] == q_only / "model_quantized.onnx"
