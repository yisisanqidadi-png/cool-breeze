---
license: apache-2.0
task_categories:
  - text-classification
  - conversational
language:
  - zh
  - en
tags:
  - personal-agent
  - event-driven
  - local-llm
  - preemptive-scheduling
  - multimodal
  - aiht2027
  - cool-breeze
pretty_name: BreezeBench-v2
---

# BreezeBench-v2 — 高频多模态异步信号与低并发 Personal Agent 评测基准

> **所属项目**: [Cool Breeze (GitHub)](https://github.com/yisisanqidadi-png/cool-breeze) · **赛道**: ModelScope AIHT2027 Track 5.1 · **协议**: Apache-2.0  
> **在线交互创空间**: [https://modelscope.cn/studios/star1794/Coolbrezze](https://modelscope.cn/studios/star1794/Coolbrezze)

## 1. 数据集简介

**BreezeBench-v2** 是面向**低并发本地大模型（`max_concurrency = 1..2`）事件驱动 Personal Agent** 的确定性 JSONL 回放压力评测基准。它完整保留原版 `BreezeBench-v1` 的 5 个高频压力场景（`S1`–`S5`），并新增 2 个 `v0.4` 高阶场景（`S6` 四模态 + 流中 Chat 自然语言动态规则、`S7` 对抗性边界与诚实 Failure Case 压力集），覆盖多源突发噪声、跨源因果升级、前后台流式抢占、专注态礼仪冷却、反馈闭环学习与隐私本地锁定验证。

## 2. 场景文件清单

| 文件 | 场景名称 | 核心考察能力 | 配套边车 |
| :--- | :--- | :--- | :--- |
| `S1_burst_noise.jsonl` | S1 高频水群风暴 | 55–70 条/min 噪声/去重/演练误报风暴 + 3 显式 + 3 隐蔽急事召回 | — |
| `S2_cross_source_escalation.jsonl` | S2 跨源因果升级 | Workspace + Email + IM 共享实体 3 跳因果升级与无关实体隔离 | — |
| `S3_fg_bg_preemption.jsonl` | S3 前后台并发抢占 | 单槽位（`concurrency=1`）下前台 `P0` 对后台长摘要的毫秒级流式抢占 | — |
| `S4_focus_etiquette_cooldown.jsonl` | S4 专注态礼仪与冷却 | `DEEP_WORK`/`IN_MEETING` 零误打断、延后冲刷、P0 急事穿透与冷却去重 | — |
| `S5_feedback_adaptation.jsonl` | S5 反馈自适应进化 | 2 次 `suppress` 反馈后 L1 0-Token 自动静默 + 同通道真急事隔离保护 | `S5_feedback_adaptation.feedback.json` |
| `S6_multimodal_chat_rules.jsonl` | S6 四模态 + Chat 规则 | 办公文本 + 设备遥测 + 语音转写 + 智能眼镜四模态 + 流中自然语言静音/关注规则 + `urgency=5` 护栏 | `S6_multimodal_chat_rules.feedback.json` |
| `S7_adversarial_hard_cases.jsonl` | S7 对抗性失败案例集 | 零词法重叠口语急事（FN 边界，驱动 `2B-Lite` 神经 L1）+ 反讽/历史复盘硬负例（FP 边界） | — |

## 3. 单条 JSONL Schema（`RawEvent`）

每行严格遵循 Pydantic `RawEvent` 格式且按 `timestamp_ms` 单调非递减排序：

```json
{
  "event_id": "s6-0042",
  "timestamp_ms": 108000,
  "source": "audio_voice",
  "channel_id": "mic-desk",
  "sender": "audio_asr",
  "content": "语音转写：线上订单接口突然报错超时了，请马上看下告警！",
  "metadata": {
    "ground_truth_action": "interrupt",
    "privacy_sensitive": true,
    "modality": "audio_voice"
  }
}
```

- `source` 取值：`im_group` / `email` / `calendar` / `workspace` / `focus_state` / `fg_chat` / `webhook` / `device_telemetry` / `audio_voice` / `camera_vision`。
- `metadata.ground_truth_action`：`interrupt` | `defer_digest` | `silent_log`（匹配队列统一口径，不受聚合打包影响）。
- `metadata.privacy_sensitive`：标记敏感事件，用于校验混合云溢流基线 `B4` 严格满足 `0` 隐私泄漏。

## 4. 参考基线表现（Cool Breeze `v0.5.2`, `concurrency=1`, Core Ultra 5 225H 校准与真机异构实证）

| 套件 & 基线 | LLM 调用 (vs B0) | 总 Token (vs B0) | 急事 P / R / F1 | FIR | P0 P95 | GT 急事 P95 |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: |
| `v1 (S1–S5)` · B0 Naive | `633` | `124,331` | `0.75 / 0.88 / 0.81` | `0.9%` | `590,495 ms` | `727,974 ms` |
| `v1 (S1–S5)` · **B3 Cool Breeze** | **`95 (-85.0%)`** | **`22,677 (-81.8%)`** | **`1.00 / 1.00 / 1.00`** | **`0.0%`** | **`2,651 ms`** | **`4,219 ms`** |
| `v2 (S1–S7)` · B0 Naive | `840` | `165,729` | `0.75 / 0.81 / 0.78` | `0.8%` | `590,495 ms` | `619,175 ms` |
| `v2 (S1–S7)` · **B3 Cool Breeze (Lexical)** | **`114 (-86.4%)`** | **`26,538 (-84.0%)`** | **`0.92 / 0.88 / 0.90`** | **`0.3%`** | **`2,651 ms`** | **`4,216 ms`** |
| `v2 (S1–S7)` · **B3 + Intel AI Boost NPU** | **`123 (-85.4%)`** | **`28,627 (-82.7%)`** | **`S7 L1 漏报 2→0`** | **`0.3%`** | **`2,651 ms`** | **`4,216 ms`** |
| `S7` 真机异构四臂 · **NPU (`6.0ms`) + Arc 130T `Qwen3-4B`** | `7` (0 噪声穿透) | 真机流式 | **`1.00 / 0.80 / 0.89`** | **`0.0%`** | `TTFT 406 ms` | `0% iGPU 争抢` |

## 5. 一键复现

```bash
git clone https://github.com/yisisanqidadi-png/cool-breeze.git
cd cool-breeze
uv sync --extra dev
uv run cool-breeze bench --suite v2 --ablate-neural
```
