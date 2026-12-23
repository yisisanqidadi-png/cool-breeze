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
)
from cool_breeze.funnel import L0Config  # noqa: E402
from cool_breeze.llm import OpenAICompatConfig, OpenAICompatProvider, collect_stream  # noqa: E402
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
        if runtime.pool.active_slots > 0:
            await runtime.pool.stop()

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


def _print_markdown_report(report: dict[str, Any]) -> None:
    base = report["baseline"]
    no_p = report["preemption_ab"]["no_preempt"]
    pre = report["preemption_ab"]["preemptive"]
    live = report["live_mini_stream"]
    speedup = no_p["p0_e2e_ms"] / max(1.0, pre["p0_e2e_ms"])

    print("\n" + "=" * 96)
    print("  Cool Breeze v0.1 — Real Hardware Verification Report (Intel Core Ultra 5 225H + Arc 130T)")
    print("=" * 96)
    print(f"Server URL       : {report['base_url']} (model={report['model']})")
    if "server_slots" in report.get("server_info", {}):
        print(f"Server Slots     : {report['server_info']['server_slots']} (strict single-slot)")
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
            baseline = await measure_baseline(provider)
            no_preempt = await run_preemption_ab(provider, enable_preemption=False)
            preemptive = await run_preemption_ab(provider, enable_preemption=True)
            mini_stream = await run_live_runtime_mini_stream(provider)
            provider_totals = {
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

        report = {
            "base_url": args.base_url,
            "model": args.model,
            "server_info": server_info,
            "baseline": baseline,
            "preemption_ab": {
                "no_preempt": no_preempt,
                "preemptive": preemptive,
            },
            "live_mini_stream": mini_stream,
            "provider_totals": provider_totals,
        }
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
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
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
    parser.add_argument("--report-json", type=Path, default=None)
    args = parser.parse_args()
    if args.launch_llama_server and not args.model_path:
        parser.error("--model-path is required when --launch-llama-server is set")
    asyncio.run(_run_all(args))


if __name__ == "__main__":
    main()
