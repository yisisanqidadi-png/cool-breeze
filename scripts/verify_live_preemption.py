"""Live hardware verification probe for Cool Breeze on real local LLMs (llama.cpp / Ollama).

Measures on real local hardware (e.g. Intel Core Ultra 5 225H + Arc 130T Vulkan):
1. Cold & warm steady-state TTFT (ms) and decode throughput (tok/s)
2. Real single-slot (concurrency=1) preemption A/B test:
   B2 (enable_preemption=False) vs B3 (enable_preemption=True)
   measuring actual HTTP SSE cancellation -> slot release -> P0 E2E latency
3. Live CoolBreezeRuntime mini multi-source stream with real JSON decision validation
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cool_breeze.core import (  # noqa: E402
    CoolBreezeRuntime,
    EventSource,
    LLMRequest,
    Priority,
    RawEvent,
    RealClock,
    SlotEvent,
    SlotEventKind,
    UserFeedback,
)
from cool_breeze.core.runtime import RuntimeLifecycleState  # noqa: E402
from cool_breeze.funnel import L0Config, L1Config, L2Config  # noqa: E402
from cool_breeze.llm import OpenAICompatConfig, OpenAICompatProvider, collect_stream  # noqa: E402
from cool_breeze.memory import PreferenceConfig, WorkingMemoryConfig  # noqa: E402
from cool_breeze.scheduler import PreemptivePool, SchedulerConfig  # noqa: E402


async def wait_for_server_ready(
    base_url: str,
    timeout_sec: float = 90.0,
) -> dict[str, Any]:
    """Poll llama-server /health (or OpenAI /models) until ready."""
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]

    deadline = time.monotonic() + timeout_sec
    last_err = ""
    async with httpx.AsyncClient(trust_env=False, timeout=5.0) as client:
        while time.monotonic() < deadline:
            try:
                resp = await client.get(f"{root}/health")
                if resp.status_code == 200:
                    info: dict[str, Any] = {"health": resp.json() if resp.text else {"status": "ok"}}
                    with contextlib.suppress(Exception):
                        slots_resp = await client.get(f"{root}/slots")
                        if slots_resp.status_code == 200:
                            slots = slots_resp.json()
                            info["server_slots"] = len(slots) if isinstance(slots, list) else slots
                    return info
                last_err = f"HTTP {resp.status_code}: {resp.text[:120]}"
            except Exception as exc:
                last_err = str(exc)
            # Fallback check for Ollama / OpenAI servers without /health
            with contextlib.suppress(Exception):
                m_resp = await client.get(f"{base_url.rstrip('/')}/models")
                if m_resp.status_code == 200:
                    return {"models": m_resp.json()}
            await asyncio.sleep(0.5)
    raise TimeoutError(f"Local LLM server at {base_url} not ready after {timeout_sec}s: {last_err}")


async def measure_baseline(provider: OpenAICompatProvider) -> dict[str, Any]:
    """Measure cold warmup and 3 warm steady-state TTFT & decode tok/s probes."""
    clock = RealClock()

    async def _one(req_id: str, prompt: str, max_tokens: int) -> dict[str, float]:
        req = LLMRequest(
            request_id=req_id,
            priority=Priority.P0_FOREGROUND,
            system_prompt="你是简洁高效的技术助手，直接用中文回答。",
            user_prompt=prompt,
            max_tokens=max_tokens,
            temperature=0.2,
        )
        t0 = clock.now_ms()
        text, p_tok, c_tok, first_ms, last_ms = await collect_stream(provider, req)
        t_end = clock.now_ms()
        ttft_ms = float((first_ms - t0) if first_ms is not None else (t_end - t0))
        total_ms = float(max(1, t_end - t0))
        decode_ms = float(max(1, (last_ms - first_ms) if (first_ms and last_ms and last_ms > first_ms) else total_ms))
        tok_s = (max(1, c_tok - 1) / (decode_ms / 1000.0)) if c_tok > 1 else (c_tok / (total_ms / 1000.0))
        return {
            "ttft_ms": round(ttft_ms, 1),
            "total_ms": round(total_ms, 1),
            "prompt_tokens": float(p_tok),
            "completion_tokens": float(c_tok),
            "decode_tok_s": round(tok_s, 2),
            "chars": float(len(text)),
        }

    cold = await _one("warmup-cold", "请用一句话打个招呼。", 32)
    warm_prompts = [
        ("warm-1", "用三句话总结什么是事件驱动架构，以及它为什么适合处理高频异步消息。", 96),
        ("warm-2", "用三句话解释在单并发本地大模型场景下，为什么需要流式协作抢占。", 96),
        ("warm-3", "列出三个个人智能体减少通知打扰的核心策略，每条不超过 25 字。", 96),
    ]
    warm_runs = [await _one(rid, prompt, mtok) for rid, prompt, mtok in warm_prompts]
    avg_ttft = round(sum(r["ttft_ms"] for r in warm_runs) / len(warm_runs), 1)
    avg_tok_s = round(sum(r["decode_tok_s"] for r in warm_runs) / len(warm_runs), 2)
    return {
        "cold_warmup": cold,
        "warm_runs": warm_runs,
        "warm_avg_ttft_ms": avg_ttft,
        "warm_avg_decode_tok_s": avg_tok_s,
    }


async def run_preemption_ab(
    provider: OpenAICompatProvider,
    *,
    enable_preemption: bool,
) -> dict[str, Any]:
    """Run one single-slot P3-background vs P0-foreground contention trial on real hardware."""
    clock = RealClock()
    slot_events: list[SlotEvent] = []
    p3_started = asyncio.Event()

    def _on_slot_event(ev: SlotEvent) -> None:
        slot_events.append(ev)
        if ev.kind == SlotEventKind.STARTED and ev.request_id.startswith("bg-p3-"):
            p3_started.set()

    pool = PreemptivePool(
        provider=provider,
        clock=clock,
        config=SchedulerConfig(
            max_concurrency=1,
            enable_preemption=enable_preemption,
            enable_backpressure=False,
        ),
        on_slot_event=_on_slot_event,
    )

    label = "preemptive" if enable_preemption else "no_preempt"
    p3_req = LLMRequest(
        request_id=f"bg-p3-{label}",
        priority=Priority.P3_DIGEST,
        system_prompt="你是后台摘要助手。请详细逐条归纳以下工作群聊天记录，并给出详细背景分析与待办清单。",
        user_prompt=(
            "[#dev-watercooler] 讨论了周末团建地点、咖啡推荐、新显卡驱动评测、前端配色、"
            "测试环境部署时间、日志格式规范、文档目录调整以及本周五下午的分享会主题。"
            "请写一份不少于 220 字的完整周报风格总结，分背景、讨论要点、行动项三部分。"
        ),
        max_tokens=220,
        temperature=0.3,
        source=EventSource.IM_GROUP,
        channel_id="#dev-watercooler",
    )
    p0_req = LLMRequest(
        request_id=f"fg-p0-{label}",
        priority=Priority.P0_FOREGROUND,
        system_prompt="你是冷静高效的个人智能体，请用 2 句简洁中文直接回答。",
        user_prompt="我现在正在开会，支付网关刚报 OOM 重启告警，我第一步该立刻核查哪两件事？",
        max_tokens=72,
        temperature=0.2,
        source=EventSource.FOREGROUND_CHAT,
        channel_id="foreground",
    )

    await pool.start()
    try:
        p3_task = asyncio.create_task(pool.submit(p3_req))
        await asyncio.wait_for(p3_started.wait(), timeout=15.0)
        # Let P3 enter active GPU decode for ~700ms before injecting P0 foreground query.
        await asyncio.sleep(0.7)

        p0_submit_ms = clock.now_ms()
        p0_res = await pool.submit(p0_req)
        p0_done_ms = clock.now_ms()
        p3_res = await p3_task
    finally:
        await pool.stop()

    preempt_ts = next(
        (ev.timestamp_ms for ev in slot_events if ev.kind == SlotEventKind.PREEMPTED),
        None,
    )
    p0_start_ts = next(
        (
            ev.timestamp_ms
            for ev in slot_events
            if ev.kind == SlotEventKind.STARTED and ev.request_id == p0_req.request_id
        ),
        None,
    )
    cancel_to_dispatch_ms = (
        float(p0_start_ts - preempt_ts)
        if (preempt_ts is not None and p0_start_ts is not None)
        else None
    )

    return {
        "mode": label,
        "p0_e2e_ms": round(float(p0_done_ms - p0_submit_ms), 1),
        "p0_queue_wait_ms": round(p0_res.queue_wait_ms, 1),
        "p0_ttft_ms": round(p0_res.ttft_ms, 1),
        "p0_tokens": p0_res.completion_tokens,
        "p0_preview": p0_res.content.strip().replace("\n", " ")[:100],
        "p3_preempted_count": p3_res.preempted_count,
        "p3_total_ms": round(p3_res.total_latency_ms, 1),
        "cancel_to_p0_dispatch_ms": cancel_to_dispatch_ms,
        "max_observed_slots": pool.max_observed_active_slots,
    }


async def run_live_runtime_mini_stream(provider: OpenAICompatProvider) -> dict[str, Any]:
    """Run CoolBreezeRuntime end-to-end on real Qwen3-4B with noisy burst + urgent alert + P0."""
    clock = RealClock()
    runtime = CoolBreezeRuntime(
        provider=provider,
        clock=clock,
        l0_config=L0Config(window_idle_ms=1500, window_max_ms=3000, window_max_events=10),
        scheduler_config=SchedulerConfig(max_concurrency=1, enable_preemption=True),
    )

    await runtime.start()
    try:
        base_ts = clock.now_ms()
        # 1. Focus transition -> deep_work
        await runtime.publish(
            RawEvent(
                event_id="live-focus-1",
                timestamp_ms=base_ts,
                source=EventSource.FOCUS_STATE,
                channel_id="desktop",
                sender="win_focus",
                content="User entered deep_work",
                metadata={"focus_state": "deep_work"},
            )
        )
        # 2. 12 noisy group messages (all dropped by L0 at 0 token!)
        noise_msgs = ["收到", "+1", "哈哈哈", "👍", "ok", "收到", "666", "好的", "😂", "谢谢", "ping", "收到"]
        for i, txt in enumerate(noise_msgs):
            await runtime.publish(
                RawEvent(
                    event_id=f"live-noise-{i}",
                    timestamp_ms=clock.now_ms(),
                    source=EventSource.IM_GROUP,
                    channel_id="#dev-watercooler",
                    sender=f"colleague-{i % 3}",
                    content=txt,
                )
            )
        # 3. 1 explicit urgent production alert -> L0 fast-tracks to P1
        await runtime.publish(
            RawEvent(
                event_id="live-urgent-1",
                timestamp_ms=clock.now_ms(),
                source=EventSource.IM_GROUP,
                channel_id="#ops-alerts",
                sender="oncall-bot",
                content="@我 生产故障：订单支付网关 hk-node-02 出现 OOM 重启，请立刻确认！",
                metadata={"mention_me": True},
            )
        )
        # 4. 1 foreground user query -> P0
        fg_t0 = clock.now_ms()
        fg_res = await runtime.submit_foreground("简短告诉我：现在工作区有没有需要立刻处理的线上告警？")
        fg_ms = clock.now_ms() - fg_t0

        await runtime.drain_and_stop()
    finally:
        if runtime.state != RuntimeLifecycleState.STOPPED:
            await runtime.drain_and_stop()

    l0_stats = runtime.coalescer.stats
    bg_outputs = []
    for ep, res in runtime.results:
        raw_txt = res.content.strip()
        cleaned = raw_txt.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        parsed_json: dict[str, Any] | None = None
        with contextlib.suppress(Exception):
            obj = json.loads(cleaned)
            if isinstance(obj, dict):
                parsed_json = obj
        bg_outputs.append(
            {
                "episode_id": ep.episode_id,
                "priority": ep.priority.name,
                "raw_count": ep.raw_count,
                "latency_ms": round(res.total_latency_ms, 1),
                "json_valid": parsed_json is not None,
                "parsed_decision": parsed_json,
                "preview": raw_txt.replace("\n", " ")[:160],
            }
        )
    return {
        "l0_total_in": l0_stats.total_in,
        "l0_dropped_noise": l0_stats.dropped_noise,
        "l0_dropped_duplicates": l0_stats.dropped_duplicates,
        "l0_focus_updates": l0_stats.focus_updates,
        "l0_episodes_emitted": l0_stats.episodes_emitted,
        "foreground_e2e_ms": round(float(fg_ms), 1),
        "foreground_preview": fg_res.content.strip().replace("\n", " ")[:120],
        "background_decisions": bg_outputs,
        "runtime_errors": [repr(e) for e in runtime.errors],
        "active_streams_after": provider.active_streams,
    }


async def run_live_sprint1_cascade(provider: OpenAICompatProvider) -> dict[str, Any]:
    """Run CoolBreezeRuntime Sprint 1 v0.2 (L0->L1->L2+SQLite) on a real local LLM."""
    clock = RealClock()
    followup_done = asyncio.Event()
    subtle_done = asyncio.Event()
    flush_done = asyncio.Event()
    followup_topic: str | None = None
    followup_ep_id: str | None = None

    def _on_decision(outcome: Any) -> None:
        nonlocal followup_topic, followup_ep_id
        if outcome.episode.source == EventSource.EMAIL and followup_ep_id is None:
            followup_topic = outcome.topic_fingerprint
            followup_ep_id = outcome.episode.episode_id
            followup_done.set()
        if "61%" in outcome.episode.merged_text:
            subtle_done.set()

    def _on_flush(_alerts: list[Any]) -> None:
        flush_done.set()

    with tempfile.TemporaryDirectory(prefix="cool_breeze_s1_live_") as tmp_dir:
        db_path = Path(tmp_dir) / "breeze_live_s1.db"
        runtime = CoolBreezeRuntime(
            provider=provider,
            clock=clock,
            enable_sprint1=True,
            memory_db_path=db_path,
            l0_config=L0Config(window_idle_ms=600, window_max_ms=1200, window_max_events=6),
            l1_config=L1Config(
                enabled=True,
                drop_threshold=0.34,
                normal_threshold=0.45,
                promote_threshold=0.62,
            ),
            l2_config=L2Config(max_tokens=192, temperature=0.1),
            scheduler_config=SchedulerConfig(max_concurrency=1, enable_preemption=True),
            working_memory_config=WorkingMemoryConfig(alert_cooldown_ms=600_000),
            preference_config=PreferenceConfig(suppress_threshold_count=2),
            on_decision=_on_decision,
            on_deferred_flush=_on_flush,
        )

        calls_before = provider.started_requests
        await runtime.start()
        try:
            # 1. Enter DEEP_WORK
            await runtime.publish(
                RawEvent(
                    event_id="s1-focus-deep",
                    timestamp_ms=clock.now_ms(),
                    source=EventSource.FOCUS_STATE,
                    channel_id="desktop",
                    sender="win_focus",
                    content="deep_work",
                    metadata={"focus_state": "deep_work"},
                )
            )
            # 2. Pure noise -> L0 drops at 0 tokens
            for i, txt in enumerate(["收到", "+1", "哈哈哈", "ok", "👍", "ping"]):
                await runtime.publish(
                    RawEvent(
                        event_id=f"s1-noise-{i}",
                        timestamp_ms=clock.now_ms(),
                        source=EventSource.IM_GROUP,
                        channel_id="#watercooler",
                        sender=f"user-{i % 2}",
                        content=txt,
                    )
                )
            # 3. Casual chatter -> passes L0, dropped at L1 (0 real LLM calls!)
            await runtime.publish(
                RawEvent(
                    event_id="s1-casual-1",
                    timestamp_ms=clock.now_ms(),
                    source=EventSource.IM_GROUP,
                    channel_id="#watercooler",
                    sender="alice",
                    content="今天午饭大家打算点沙拉还是拿铁咖啡外卖？",
                )
            )
            # 4. Routine work follow-up email during DEEP_WORK -> L2 JSON (urgency=3-4) + DEFER_DIGEST
            await runtime.publish(
                RawEvent(
                    event_id="s1-email-1",
                    timestamp_ms=clock.now_ms(),
                    source=EventSource.EMAIL,
                    channel_id="work-inbox",
                    sender="pm@company.local",
                    content="客户演示评审材料与上线签字确认需今日 18:00 前完成审批，请忙碌结束后及时回复。",
                )
            )
            # 5. Subtle urgent (no explicit urgent keyword!) -> L1 promotes to P1 + early flush
            await runtime.publish(
                RawEvent(
                    event_id="s1-subtle-1",
                    timestamp_ms=clock.now_ms(),
                    source=EventSource.IM_GROUP,
                    channel_id="#ops-alerts",
                    sender="sre-bob",
                    content="对了刚发现订单回调成功率掉到 61% 了，看提交记录像是昨晚合入的那个签名校验逻辑把合法请求拒掉了",
                )
            )
            await asyncio.wait_for(
                asyncio.gather(followup_done.wait(), subtle_done.wait()),
                timeout=60.0,
            )

            # 6. Return to IDLE -> flush any deferred alerts from SQLite
            await runtime.publish(
                RawEvent(
                    event_id="s1-focus-idle",
                    timestamp_ms=clock.now_ms(),
                    source=EventSource.FOCUS_STATE,
                    channel_id="desktop",
                    sender="win_focus",
                    content="idle",
                    metadata={"focus_state": "idle"},
                )
            )
            if any(d.deferred is not None for d in runtime.decisions):
                await asyncio.wait_for(flush_done.wait(), timeout=5.0)

            # 7. Apply 2x suppress feedback -> subsequent email on same topic dropped at L1!
            suppressed_ok = False
            calls_before_suppressed = provider.started_requests
            if followup_topic and followup_ep_id:
                for n in range(2):
                    sig = runtime.apply_feedback(
                        UserFeedback(
                            feedback_id=f"s1-fb-{n}",
                            episode_id=followup_ep_id,
                            timestamp_ms=clock.now_ms(),
                            kind="suppress",
                        ),
                        source=EventSource.EMAIL,
                        channel_id="work-inbox",
                        topic_key=followup_topic,
                    )
                suppressed_ok = sig.auto_suppressed
                await runtime.publish(
                    RawEvent(
                        event_id="s1-email-2",
                        timestamp_ms=clock.now_ms() + 120_000,
                        source=EventSource.EMAIL,
                        channel_id="work-inbox",
                        sender="pm@company.local",
                        content="继续跟进客户演示日程与评审材料确认，补充一下会议室链接。",
                    )
                )

            await runtime.drain_and_stop()
        finally:
            if runtime.state != RuntimeLifecycleState.STOPPED:
                await runtime.drain_and_stop()

        calls_after_suppressed = provider.started_requests
        l0_stats = runtime.coalescer.stats
        l1_stats = runtime.l1_scorer.stats if runtime.l1_scorer else None
        l2_stats = runtime.l2_decider.stats if runtime.l2_decider else None
        decisions = [
            {
                "episode_id": out.episode.episode_id,
                "source": out.episode.source.value,
                "priority": out.episode.priority.name,
                "l1_score": round(out.episode.l1_score, 3),
                "raw_model_action": out.raw_model_action.value,
                "final_action": out.decision.action.value,
                "urgency": out.decision.urgency,
                "used_fallback": out.used_fallback,
                "deferred": out.deferred is not None,
                "latency_ms": round(out.llm_result.total_latency_ms, 1),
                "title": out.decision.title,
            }
            for out in runtime.decisions
        ]
        return {
            "l0_total_in": l0_stats.total_in,
            "l0_dropped_noise": l0_stats.dropped_noise,
            "l1_dropped_low_score": l1_stats.dropped_low_score if l1_stats else 0,
            "l1_dropped_suppressed": l1_stats.dropped_suppressed if l1_stats else 0,
            "l1_promoted_urgent": l1_stats.promoted_urgent if l1_stats else 0,
            "l1_avg_scoring_ms": round(l1_stats.avg_scoring_ms, 3) if l1_stats else 0.0,
            "l2_json_parse_fallbacks": l2_stats.json_parse_fallbacks if l2_stats else 0,
            "deferred_flushed_count": len(runtime.flushed_digests),
            "feedback_auto_suppressed": suppressed_ok,
            "suppressed_followup_llm_calls": calls_after_suppressed - calls_before_suppressed,
            "total_llm_calls": provider.started_requests - calls_before,
            "final_focus_state": runtime.focus_state.value,
            "decisions": decisions,
            "runtime_errors": [repr(e) for e in runtime.errors],
            "active_streams_after": provider.active_streams,
            "db_existed": db_path.exists(),
        }


def _print_markdown_report(report: dict[str, Any]) -> None:
    print("\n" + "=" * 96)
    print("  Cool Breeze v0.2 — Real Hardware Verification Report (Intel Core Ultra 5 225H + Arc 130T)")
    print("=" * 96)
    print(f"Server URL       : {report['base_url']} (model={report['model']})")
    if "server_slots" in report.get("server_info", {}):
        print(f"Server Slots     : {report['server_info']['server_slots']} (strict single-slot)")

    if "baseline" in report:
        base = report["baseline"]
        no_p = report["preemption_ab"]["no_preempt"]
        pre = report["preemption_ab"]["preemptive"]
        live = report["live_mini_stream"]
        speedup = no_p["p0_e2e_ms"] / max(1.0, pre["p0_e2e_ms"])
        print(f"Cold Warmup TTFT : {base['cold_warmup']['ttft_ms']:.1f} ms")
        print(f"Warm Avg TTFT    : {base['warm_avg_ttft_ms']:.1f} ms")
        print(f"Warm Avg Decode  : {base['warm_avg_decode_tok_s']:.2f} tok/s")
        print("-" * 96)
        print(f"{'Single-Slot Preemption A/B Metric':<38} | {'B2 No-Preempt':>15} | {'B3 Preemptive':>15} | {'Delta'}")
        print("-" * 96)
        print(
            f"{'P0 Foreground Queue Wait':<38} | {no_p['p0_queue_wait_ms']:>12.1f} ms | "
            f"{pre['p0_queue_wait_ms']:>12.1f} ms | "
            f"{no_p['p0_queue_wait_ms'] / max(1.0, pre['p0_queue_wait_ms']):.1f}x lower"
        )
        print(
            f"{'P0 Foreground TTFT':<38} | {no_p['p0_ttft_ms']:>12.1f} ms | "
            f"{pre['p0_ttft_ms']:>12.1f} ms | -"
        )
        print(
            f"{'P0 Foreground E2E Latency':<38} | {no_p['p0_e2e_ms']:>12.1f} ms | "
            f"{pre['p0_e2e_ms']:>12.1f} ms | {speedup:.2f}x faster"
        )
        print(
            f"{'SSE Cancel -> P0 Slot Dispatch':<38} | {'N/A':>15} | "
            f"{(str(pre['cancel_to_p0_dispatch_ms']) + ' ms') if pre['cancel_to_p0_dispatch_ms'] is not None else 'N/A':>15} | "
            f"Real HTTP teardown"
        )
        print(
            f"{'P3 Preempted Count (Resumed OK)':<38} | {no_p['p3_preempted_count']:>15} | "
            f"{pre['p3_preempted_count']:>15} | Zero lost tasks"
        )
        print("-" * 96)
        print(
            f"Live Mini-Stream : {live['l0_total_in']} raw events -> "
            f"{live['l0_dropped_noise']} noise dropped (0-Token), "
            f"{live['l0_episodes_emitted']} urgent episode sent to real LLM, "
            f"P0={live['foreground_e2e_ms']:.1f} ms, errors={len(live['runtime_errors'])}, "
            f"leaked_streams={live['active_streams_after']}"
        )
        print(f"P0 Answer Sample : {pre['p0_preview']}")
        if live["background_decisions"]:
            print(f"P1 Alert Sample  : {live['background_decisions'][0]['preview']}")

    if "live_sprint1_cascade" in report:
        s1 = report["live_sprint1_cascade"]
        print("-" * 96)
        print(
            f"Sprint 1 Cascade : {s1['l0_total_in']} raw -> L0 drop={s1['l0_dropped_noise']}, "
            f"L1 drop={s1['l1_dropped_low_score']} (suppressed={s1['l1_dropped_suppressed']}), "
            f"L1 promoted={s1['l1_promoted_urgent']} (avg={s1['l1_avg_scoring_ms']:.3f}ms), "
            f"real LLM calls={s1['total_llm_calls']}, fallbacks={s1['l2_json_parse_fallbacks']}, "
            f"deferred_flushed={s1['deferred_flushed_count']}, "
            f"post_suppress_calls={s1['suppressed_followup_llm_calls']}, "
            f"errors={len(s1['runtime_errors'])}, leaked={s1['active_streams_after']}"
        )
        for dec in s1["decisions"]:
            print(
                f"  - [{dec['priority']}] {dec['source']} (L1={dec['l1_score']}) -> "
                f"raw={dec['raw_model_action']}, final={dec['final_action']} "
                f"(u={dec['urgency']}, fallback={dec['used_fallback']}, {dec['latency_ms']}ms): "
                f"{dec['title']}"
            )
    print("=" * 96)


async def _run_all(args: argparse.Namespace) -> dict[str, Any]:
    server_proc: asyncio.subprocess.Process | None = None
    try:
        if args.launch_llama_server:
            cmd = [
                str(args.launch_llama_server),
                "-m",
                str(args.model_path),
                "-ngl",
                str(args.ngl),
                "-fa",
                "on",
                "-c",
                str(args.ctx_size),
                "-np",
                str(args.parallel),
                "--host",
                args.host,
                "--port",
                str(args.port),
            ]
            env = os.environ.copy()
            if args.disable_vk_coopmat:
                env["GGML_VK_DISABLE_COOPMAT"] = "1"
            print(
                f"[launch] Starting llama-server (GGML_VK_DISABLE_COOPMAT={env.get('GGML_VK_DISABLE_COOPMAT', '0')}): "
                f"{' '.join(cmd)}"
            )
            server_proc = await asyncio.create_subprocess_exec(
                *cmd,
                env=env,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )

        server_info = await wait_for_server_ready(args.base_url, timeout_sec=args.ready_timeout)
        provider = OpenAICompatProvider(
            OpenAICompatConfig(
                base_url=args.base_url,
                model=args.model,
                timeout_sec=120.0,
                trust_env=False,
            )
        )
        try:
            report: dict[str, Any] = {
                "base_url": args.base_url,
                "model": args.model,
                "server_info": server_info,
            }
            if not args.sprint1_only:
                report["baseline"] = await measure_baseline(provider)
                report["preemption_ab"] = {
                    "no_preempt": await run_preemption_ab(provider, enable_preemption=False),
                    "preemptive": await run_preemption_ab(provider, enable_preemption=True),
                }
                report["live_mini_stream"] = await run_live_runtime_mini_stream(provider)
            report["live_sprint1_cascade"] = await run_live_sprint1_cascade(provider)
            report["provider_totals"] = {
                "started_requests": provider.started_requests,
                "completed_requests": provider.completed_requests,
                "cancelled_requests": provider.cancelled_requests,
                "active_streams": provider.active_streams,
                "max_observed_concurrency": provider.max_observed_concurrency,
                "total_prompt_tokens": provider.total_prompt_tokens,
                "total_completion_tokens_generated": provider.total_completion_tokens_generated,
            }
        finally:
            await provider.aclose()

        _print_markdown_report(report)
        if args.report_json:
            args.report_json.parent.mkdir(parents=True, exist_ok=True)
            args.report_json.write_text(
                json.dumps(report, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            print(f"[saved] JSON report written to {args.report_json}")
        return report
    finally:
        if server_proc is not None and server_proc.returncode is None:
            server_proc.terminate()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(server_proc.wait(), timeout=10.0)
            if server_proc.returncode is None:
                server_proc.kill()
                await server_proc.wait()
            print("[shutdown] Stopped managed llama-server cleanly.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify Cool Breeze single-slot preemption on a real local LLM server."
    )
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--model", default="Qwen3-4B-Instruct-2507-Q4_K_M")
    parser.add_argument("--launch-llama-server", type=Path, default=None)
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--ngl", type=int, default=99)
    parser.add_argument("--ctx-size", type=int, default=8192)
    parser.add_argument("--parallel", type=int, default=1)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--ready-timeout", type=float, default=90.0)
    parser.add_argument(
        "--disable-vk-coopmat",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Set GGML_VK_DISABLE_COOPMAT=1 (prevents batched prefill corruption on older Intel Arc Vulkan drivers).",
    )
    parser.add_argument(
        "--sprint1-only",
        action="store_true",
        help="Run only the Sprint 1 v0.2 live cascade check (L0->L1->L2 + SQLite WAL/FTS5).",
    )
    parser.add_argument("--report-json", type=Path, default=None)
    args = parser.parse_args()
    if args.base_url is None:
        args.base_url = (
            f"http://{args.host}:{args.port}/v1"
            if args.launch_llama_server
            else "http://127.0.0.1:8080/v1"
        )
    if args.launch_llama_server and not args.model_path:
        parser.error("--model-path is required when --launch-llama-server is set")
    asyncio.run(_run_all(args))


if __name__ == "__main__":
    main()
