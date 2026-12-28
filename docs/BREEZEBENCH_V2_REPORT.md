# BreezeBench-v2 — 多场景全量消融评测报告

- **执行模式**: `deterministic_sim`（确定性 `ManualClock`）
- **本地参考后端**: `sim-arc130t-qwen3-4b`（`local_max_concurrency=1`, `TTFT=378ms`, `decode=21.6 tok/s`）
- **L1 语义后端**: `bilingual_lexical_v1`
- **覆盖场景**: `S1_burst_noise`, `S2_cross_source_escalation`, `S3_fg_bg_preemption`, `S4_focus_etiquette_cooldown`, `S5_feedback_adaptation`, `S6_multimodal_chat_rules`, `S7_adversarial_hard_cases`
- **主推方案**: **`B3 Cool Breeze (Full Local)`**（100% 纯本地隐私、单槽位抢占）；`B4 Hybrid Spillover` 为可选端云溢流上界对照基线（强制校验敏感数据 `privacy_leaked_calls == 0`）。

## 1. 全套件微平均总览（Suite-Wide Micro-Pooled Ablation）

| 基线配置 | LLM 调用 (vs B0) | 总 Token (vs B0) | 急事 P / R / F1 | 专注误打断率 FIR | P0 端到端 P95 | GT 急事 P95 | 抢占次 | 云溢流 / 隐私泄漏 |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: |
| B0 Naive FIFO | 840 | 165,729 | 0.75 / 0.81 / **0.78** | 0.8% | 590,495.0 ms | 619,175.0 ms | 0 | 0.0% / 0 |
| B1 Fixed-Window (15s) | 405 (-51.8%) | 85,928 (-48.1%) | 0.75 / 0.81 / **0.78** | 0.9% | 56,656.0 ms | 63,868.0 ms | 0 | 0.0% / 0 |
| B2a Ablation (No Preempt) | 104 (-87.6%) | 23,503 (-85.8%) | 0.92 / 0.88 / **0.90** | 0.3% | 3,972.0 ms | 7,343.0 ms | 0 | 0.0% / 0 |
| B2b Ablation (No L1) | 251 (-70.1%) | 58,696 (-64.6%) | 0.92 / 0.88 / **0.90** | 0.3% | 2,651.0 ms | 27,958.0 ms | 16 | 0.0% / 0 |
| **B3 Cool Breeze (Full Local)** | 114 (-86.4%) | 26,538 (-84.0%) | 0.92 / 0.88 / **0.90** | 0.3% | 2,651.0 ms | 4,216.0 ms | 10 | 0.0% / 0 |
| B4 Hybrid Spillover (Opt) | 108 (-87.1%) | 25,094 (-84.9%) | 0.92 / 0.88 / **0.90** | 0.3% | 2,651.0 ms | 4,216.0 ms | 4 | 8.3% / 0 |

## 2. 分场景细粒度表现（S1–S7 Per-Scenario Breakdown）

### `S1_burst_noise`

| 基线 | 调用数 | 总 Token | 急事 P/R/F1 | 延后召回 | FIR | P0 P95 | GT 急事 P95 | L1 丢弃(静默)/提权 | 跨源/冲刷/重报 |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: | :---: |
| B0 Naive FIFO | 273 | 53,767 | 1.00/1.00/1.00 | 100.0% | 0.0% | 757,150.0 ms | 727,974.0 ms | 0(0) / 0 | 0 / 0 / 0 |
| B1 Fixed-Window (15s) | 52 | 12,793 | 1.00/1.00/1.00 | 100.0% | 0.0% | 7,042.0 ms | 27,788.0 ms | 0(0) / 0 | 0 / 0 / 0 |
| B2a Ablation (No Preempt) | 13 | 2,489 | 1.00/1.00/1.00 | 100.0% | 0.0% | 2,651.0 ms | 7,737.0 ms | 16(0) / 3 | 2 / 2 / 0 |
| B2b Ablation (No L1) | 33 | 8,286 | 1.00/1.00/1.00 | 100.0% | 0.0% | 2,651.0 ms | 52,722.0 ms | 0(0) / 0 | 3 / 3 / 0 |
| **B3 Cool Breeze (Full Local)** | 15 | 2,800 | 1.00/1.00/1.00 | 100.0% | 0.0% | 2,651.0 ms | 3,965.0 ms | 16(0) / 3 | 2 / 2 / 0 |
| B4 Hybrid Spillover (Opt) | 13 | 2,489 | 1.00/1.00/1.00 | 100.0% | 0.0% | 2,651.0 ms | 3,965.0 ms | 16(0) / 3 | 2 / 2 / 0 |

### `S2_cross_source_escalation`

| 基线 | 调用数 | 总 Token | 急事 P/R/F1 | 延后召回 | FIR | P0 P95 | GT 急事 P95 | L1 丢弃(静默)/提权 | 跨源/冲刷/重报 |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: | :---: |
| B0 Naive FIFO | 76 | 14,861 | 1.00/0.33/0.50 | 100.0% | 0.0% | 4,088.0 ms | 4,073.0 ms | 0(0) / 0 | 0 / 0 / 0 |
| B1 Fixed-Window (15s) | 33 | 6,994 | 1.00/0.33/0.50 | 100.0% | 0.0% | 6,348.0 ms | 18,690.0 ms | 0(0) / 0 | 0 / 0 / 0 |
| B2a Ablation (No Preempt) | 11 | 2,767 | 1.00/1.00/1.00 | 100.0% | 0.0% | 2,649.0 ms | 4,216.0 ms | 12(0) / 5 | 7 / 5 / 0 |
| B2b Ablation (No L1) | 25 | 5,895 | 1.00/1.00/1.00 | 100.0% | 0.0% | 2,649.0 ms | 24,210.0 ms | 0(0) / 0 | 9 / 5 / 0 |
| **B3 Cool Breeze (Full Local)** | 11 | 2,767 | 1.00/1.00/1.00 | 100.0% | 0.0% | 2,649.0 ms | 4,216.0 ms | 12(0) / 5 | 7 / 5 / 0 |
| B4 Hybrid Spillover (Opt) | 11 | 2,767 | 1.00/1.00/1.00 | 100.0% | 0.0% | 2,649.0 ms | 4,216.0 ms | 12(0) / 5 | 7 / 5 / 0 |

### `S3_fg_bg_preemption`

| 基线 | 调用数 | 总 Token | 急事 P/R/F1 | 延后召回 | FIR | P0 P95 | GT 急事 P95 | L1 丢弃(静默)/提权 | 跨源/冲刷/重报 |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: | :---: |
| B0 Naive FIFO | 126 | 24,485 | 1.00/1.00/1.00 | 100.0% | 0.0% | 131,615.0 ms | 126,744.0 ms | 0(0) / 0 | 0 / 0 / 0 |
| B1 Fixed-Window (15s) | 106 | 21,171 | 1.00/1.00/1.00 | 100.0% | 0.0% | 64,132.0 ms | 72,808.0 ms | 0(0) / 0 | 0 / 0 / 0 |
| B2a Ablation (No Preempt) | 34 | 8,742 | 1.00/1.00/1.00 | 100.0% | 0.0% | 5,496.0 ms | 3,779.0 ms | 4(0) / 1 | 14 / 12 / 0 |
| B2b Ablation (No L1) | 41 | 10,812 | 1.00/1.00/1.00 | 100.0% | 0.0% | 2,651.0 ms | 27,941.0 ms | 0(0) / 0 | 14 / 12 / 0 |
| **B3 Cool Breeze (Full Local)** | 41 | 11,291 | 1.00/1.00/1.00 | 100.0% | 0.0% | 2,651.0 ms | 3,779.0 ms | 4(0) / 1 | 14 / 12 / 0 |
| B4 Hybrid Spillover (Opt) | 38 | 10,333 | 1.00/1.00/1.00 | 100.0% | 0.0% | 2,651.0 ms | 3,779.0 ms | 4(0) / 1 | 14 / 12 / 0 |

### `S4_focus_etiquette_cooldown`

| 基线 | 调用数 | 总 Token | 急事 P/R/F1 | 延后召回 | FIR | P0 P95 | GT 急事 P95 | L1 丢弃(静默)/提权 | 跨源/冲刷/重报 |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: | :---: |
| B0 Naive FIFO | 72 | 13,981 | 0.29/1.00/0.44 | 100.0% | 7.6% | 6,635.0 ms | 3,682.0 ms | 0(0) / 0 | 0 / 0 / 5 |
| B1 Fixed-Window (15s) | 45 | 9,153 | 0.29/1.00/0.44 | 100.0% | 7.6% | 6,342.0 ms | 18,693.0 ms | 0(0) / 0 | 0 / 0 / 5 |
| B2a Ablation (No Preempt) | 17 | 3,685 | 1.00/1.00/1.00 | 100.0% | 0.0% | 2,649.0 ms | 4,219.0 ms | 27(0) / 0 | 1 / 6 / 0 |
| B2b Ablation (No L1) | 47 | 9,501 | 1.00/1.00/1.00 | 100.0% | 0.0% | 2,649.0 ms | 4,219.0 ms | 0(0) / 0 | 1 / 6 / 0 |
| **B3 Cool Breeze (Full Local)** | 18 | 3,860 | 1.00/1.00/1.00 | 100.0% | 0.0% | 2,649.0 ms | 4,219.0 ms | 27(0) / 0 | 1 / 6 / 0 |
| B4 Hybrid Spillover (Opt) | 17 | 3,685 | 1.00/1.00/1.00 | 100.0% | 0.0% | 2,649.0 ms | 4,219.0 ms | 27(0) / 0 | 1 / 6 / 0 |

### `S5_feedback_adaptation`

| 基线 | 调用数 | 总 Token | 急事 P/R/F1 | 延后召回 | FIR | P0 P95 | GT 急事 P95 | L1 丢弃(静默)/提权 | 跨源/冲刷/重报 |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: | :---: |
| B0 Naive FIFO | 86 | 17,237 | 1.00/1.00/1.00 | 100.0% | 0.0% | 2,649.0 ms | 7,401.0 ms | 0(0) / 0 | 0 / 0 / 0 |
| B1 Fixed-Window (15s) | 86 | 17,550 | 1.00/1.00/1.00 | 100.0% | 0.0% | 2,687.0 ms | 22,423.0 ms | 0(0) / 0 | 0 / 0 / 0 |
| B2a Ablation (No Preempt) | 10 | 1,959 | 1.00/1.00/1.00 | 100.0% | 0.0% | 2,649.0 ms | 3,973.0 ms | 25(26) / 3 | 1 / 5 / 0 |
| B2b Ablation (No L1) | 61 | 13,802 | 1.00/1.00/1.00 | 100.0% | 0.0% | 2,649.0 ms | 27,958.0 ms | 0(0) / 0 | 1 / 5 / 0 |
| **B3 Cool Breeze (Full Local)** | 10 | 1,959 | 1.00/1.00/1.00 | 100.0% | 0.0% | 2,649.0 ms | 3,973.0 ms | 25(26) / 3 | 1 / 5 / 0 |
| B4 Hybrid Spillover (Opt) | 10 | 1,959 | 1.00/1.00/1.00 | 100.0% | 0.0% | 2,649.0 ms | 3,973.0 ms | 25(26) / 3 | 1 / 5 / 0 |

### `S6_multimodal_chat_rules`

| 基线 | 调用数 | 总 Token | 急事 P/R/F1 | 延后召回 | FIR | P0 P95 | GT 急事 P95 | L1 丢弃(静默)/提权 | 跨源/冲刷/重报 |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: | :---: |
| B0 Naive FIFO | 155 | 31,236 | 1.00/1.00/1.00 | 100.0% | 0.0% | 340,425.0 ms | 286,154.0 ms | 0(0) / 0 | 0 / 0 / 0 |
| B1 Fixed-Window (15s) | 63 | 13,969 | 1.00/1.00/1.00 | 100.0% | 0.0% | 32,438.0 ms | 36,583.0 ms | 0(0) / 0 | 0 / 0 / 0 |
| B2a Ablation (No Preempt) | 11 | 2,212 | 1.00/1.00/1.00 | 100.0% | 0.0% | 2,651.0 ms | 4,053.0 ms | 17(0) / 1 | 5 / 3 / 0 |
| B2b Ablation (No L1) | 31 | 7,564 | 1.00/1.00/1.00 | 100.0% | 0.0% | 2,651.0 ms | 4,053.0 ms | 0(0) / 0 | 9 / 3 / 0 |
| **B3 Cool Breeze (Full Local)** | 11 | 2,212 | 1.00/1.00/1.00 | 100.0% | 0.0% | 2,651.0 ms | 4,053.0 ms | 17(0) / 1 | 5 / 3 / 0 |
| B4 Hybrid Spillover (Opt) | 11 | 2,212 | 1.00/1.00/1.00 | 100.0% | 0.0% | 2,651.0 ms | 4,053.0 ms | 17(0) / 1 | 5 / 3 / 0 |

### `S7_adversarial_hard_cases`

| 基线 | 调用数 | 总 Token | 急事 P/R/F1 | 延后召回 | FIR | P0 P95 | GT 急事 P95 | L1 丢弃(静默)/提权 | 跨源/冲刷/重报 |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: | :---: |
| B0 Naive FIFO | 52 | 10,162 | 0.50/0.40/0.44 | 100.0% | 2.4% | 29,621.0 ms | 26,010.0 ms | 0(0) / 0 | 0 / 0 / 0 |
| B1 Fixed-Window (15s) | 20 | 4,298 | 0.50/0.40/0.44 | 100.0% | 4.9% | 5,189.0 ms | 18,891.0 ms | 0(0) / 0 | 0 / 0 / 0 |
| B2a Ablation (No Preempt) | 8 | 1,649 | 0.50/0.40/0.44 | 100.0% | 4.9% | 2,649.0 ms | 3,967.0 ms | 5(0) / 1 | 2 / 2 / 0 |
| B2b Ablation (No L1) | 13 | 2,836 | 0.50/0.40/0.44 | 100.0% | 4.9% | 2,649.0 ms | 24,082.0 ms | 0(0) / 0 | 2 / 2 / 0 |
| **B3 Cool Breeze (Full Local)** | 8 | 1,649 | 0.50/0.40/0.44 | 100.0% | 4.9% | 2,649.0 ms | 3,967.0 ms | 5(0) / 1 | 2 / 2 / 0 |
| B4 Hybrid Spillover (Opt) | 8 | 1,649 | 0.50/0.40/0.44 | 100.0% | 4.9% | 2,649.0 ms | 3,967.0 ms | 5(0) / 1 | 2 / 2 / 0 |

## 3. 失败案例分析（Failure Case Analysis — Track 5.1 Deliverable 3）

- **分析对象**: `B3_cool_breeze`（L1 后端 `bilingual_lexical_v1`），共检出 **5** 例失败样本（`FN-interrupt=3`, `FP-interrupt=2`, `FN-defer=0`, `dup-spam=0`）
- **失败阶段分布**: `l1_dropped=2`, `l2_over_classified=2`, `l2_under_classified=1`

| 场景 | 事件 ID | 失败类型 | 发生阶段 | 预期 → 实际 | 事件内容摘要 | 根因诊断与演进方向 |
| :--- | :--- | :--- | :--- | :---: | :--- | :--- |
| `S7_adversarial_hard_cases` | `s7-0051` | `false_positive_interrupt` | `l2_over_classified` | `silent_log` → `interrupt` | 刚才看老王演示那个模拟崩盘动画，感觉比真线上故障报错还刺激，哈哈哈哈 | Sarcastic comparison contains urgent keywords without explicit drill negation; requires pragmatic real-LLM L2 reasoning or negative-context cues. |
| `S7_adversarial_hard_cases` | `s7-0052` | `false_positive_interrupt` | `l2_over_classified` | `silent_log` → `interrupt` | 复盘文档归档：上个月支付接口超时连接池耗尽那次生产故障，经验教训已整理完毕供查阅 | Past-tense postmortem mentions historical outage keywords; requires temporal/tense grounding at L1/L2 to avoid false alerts. |
| `S7_adversarial_hard_cases` | `s7-0048` | `false_negative_interrupt` | `l1_dropped` | `interrupt` → `l1_dropped` | 结算通道那边突然大面积卡单，好几笔大客户的款项全悬在半空动不了 | Zero-lexical-overlap colloquial phrasing missed by lexical/rule filter (primary motivation for 2B-Lite Neural L1 bge-small-zh-v1.5 + real LLM L2). |
| `S7_adversarial_hard_cases` | `s7-0049` | `false_negative_interrupt` | `l2_under_classified` | `interrupt` → `defer_digest` | 刚刚老板在电梯口说三点半那场大客户终审提前十分钟开，让你现在拎着电脑去大会议室 | Zero-lexical-overlap colloquial phrasing missed by lexical/rule filter (primary motivation for 2B-Lite Neural L1 bge-small-zh-v1.5 + real LLM L2). |
| `S7_adversarial_hard_cases` | `s7-0050` | `false_negative_interrupt` | `l1_dropped` | `interrupt` → `l1_dropped` | 语音转写：哎呀机房那台主控盒灯全变红了，屏幕一直黑着没反应 | Zero-lexical-overlap colloquial phrasing missed by lexical/rule filter (primary motivation for 2B-Lite Neural L1 bge-small-zh-v1.5 + real LLM L2). |

### 工程边界与改进路径总结
1. **零词法重叠口语化急事漏报（FN）**：纯词法 `BilingualLexicalBackend` 无法匹配未出现显式故障词的口语表达（如“结算通道大面积卡单 / 主控盒灯全变红”）。这正是引入 **`2B-Lite` 可选 `[neural]` L1 后端（OpenVINO NPU / ONNX CPU INT8 + `bge-small-zh-v1.5`）** 的直接结构动机。
2. **反讽与历史复盘误报（FP）**：规则快速通道与确定性仿真 L2 容易被句中出现的“线上故障 / 连接池耗尽”字面关键词误触发；在真机部署下由本地 `Qwen3-4B` L2 结合语用与时态判断可显著压低此类误报，并可在后续 L1 中补充复盘/归档过去时抑制特征。

## 4. `2B-Lite` L1 后端消融与 Intel NPU / ONNX CPU 硬件探针

- **激活层级 (`active_tier`)**: `openvino_npu`（设备: `NPU`，零 Arc 130T iGPU 显存争抢: `True`）
- **神经模型就绪状态**: `已启用真实稠密向量模型 (BAAI/bge-small-zh-v1.5)`
- **S7 紧急事件 L1 漏报变化 (`l1_dropped` FN)**: `2 → 0`（本次离线消融中，真实神经向量减少了 S7 紧急事件 L1 阶段漏报；端到端联合真机 LLM 的独立硬件验证另见 `docs/REAL_HARDWARE_V05_REPORT.md`）
- **启用真实 NPU / ONNX INT8 命令**: `pip install -e ".[neural]"` 并放置 `BAAI/bge-small-zh-v1.5`（OpenVINO IR 或 FP32/INT8 ONNX + `tokenizer.json`）至 `models/bge-small-zh-v1.5`（或设置 `COOL_BREEZE_MODEL_DIR`）后执行 `cool-breeze bench --suite v2 --ablate-neural`。

| B3_cool_breeze L1 后端配置 | 激活模式 | LLM 调用 (vs B0) | 总 Token (vs B0) | 急事 P / R / F1 | FIR | L1 丢弃 / 提权 | S7 L1 漏报 |
| :--- | :---: | ---: | ---: | :---: | ---: | :---: | :---: |
| 默认零依赖词法 (`bilingual_lexical_v1`) | `lexical` | 114 (-86.4%) | 26,538 (-84.0%) | 0.92 / 0.88 / **0.90** | 0.3% | 106(26) / 14 | 2 |
| `2B-Lite` 神经后端 (`neural_openvino_npu:BAAI/bge-small-zh-v1.5`) | `openvino_npu` | 123 (-85.4%) | 28,627 (-82.7%) | 0.92 / 0.88 / **0.90** | 0.3% | 100(26) / 19 | **0** |

## 5. 真实两日桌面采集轨迹回放评测（Real-World Capture Trace）

- **脱敏轨迹**: `rebased_2day_merged.jsonl`（共 **825** 条真实事件，压缩归零后仿真时长 `102.0 min`，峰值背景流 `62 条/分钟`）
- **事件来源分布**: `focus_state=553`, `workspace=272`
- **专注态采样分布**: `deep_work=161`, `idle=391`, `in_meeting=1`
- **容错清洗统计**: 跳过截断损坏行 `1`，单调时间戳钳制 `1`（原始文件仅存于本地 `.gitignore`，绝不上传）。

| 基线配置 | 背景事件数 | L0 去噪/去重 | L0 合并片段 | L1 拦截 | LLM 调用 (vs B0) | 总 Token (vs B0) | L2 动作 (打断/延后/静默) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| B0 Naive FIFO | 272 | 0/0 | 272 | 0 | 272 | 59,237 | 0 / 0 / 272 |
| B1 Fixed-Window (15s) | 272 | 0/0 | 50 | 0 | 50 (-81.6%) | 17,571 (-70.3%) | 0 / 0 / 50 |
| B2b Ablation (No L1) | 272 | 0/66 | 41 | 0 | 41 (-84.9%) | 13,998 (-76.4%) | 0 / 0 / 41 |
| **B3 Cool Breeze (Full Local)** | 272 | 0/66 | 41 | 41 | 0 (-100.0%) | 0 (-100.0%) | 0 / 0 / 0 |
