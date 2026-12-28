# Cool Breeze v0.5 — Real-Hardware S7 Adversarial Hard-Case Evaluation

- **Generated (UTC)**: `2026-12-28T15:58:28Z`
- **Scenario**: `S7_adversarial_hard_cases` (`seed=707`, `focus_state=deep_work`, `l1_drop_threshold=0.34`)
- **Sample Composition**: `7` adversarial cases (`2` explicit anchors + `3` zero-overlap colloquial urgents + `2` sarcastic/past-tense hard negatives) + `5` ambient noise events
- **Live LLM Endpoint**: `http://127.0.0.1:8089/v1` (`model=Qwen3-4B-Instruct-2507-Q4_K_M`, `server_slots=1`)
- **2B-Lite Hardware Probe**: recommended=`openvino_npu`, OpenVINO devices=`['CPU', 'GPU', 'NPU']`, ONNX providers=`['AzureExecutionProvider', 'CPUExecutionProvider']`, zero_igpu_contention=`True`

## 1. Cross-Arm Summary Comparison

| Arm | L1 Tier (Device) | L1 Avg Encode | L1 Urgent Recall | L2 Calls (Ambient) | L2 Avg TTFT | L2 Avg E2E | Urgent P / R / F1 | FN / FP | Zero iGPU Contention |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| `lexical_sim` | `lexical` (`cpu_lexical`) | 0.281 ms | 60.0% | 5 (0) | 915.2 ms | 3813.2 ms | 0.50 / 0.40 / **0.44** | 3 / 2 | `True` |
| `neural_sim` | `openvino_npu` (`NPU`) | 4.409 ms | 100.0% | 7 (0) | 869.9 ms | 3767.9 ms | 0.50 / 0.40 / **0.44** | 3 / 2 | `True` |
| `lexical_live_llm` | `lexical` (`cpu_lexical`) | 0.265 ms | 60.0% | 5 (0) | 559.2 ms | 4634.4 ms | 1.00 / 0.40 / **0.57** | 3 / 0 | `True` |
| `neural_live_llm` | `openvino_npu` (`NPU`) | 6.021 ms | 100.0% | 7 (0) | 406.1 ms | 4455.1 ms | 1.00 / 0.80 / **0.89** | 1 / 0 | `True` |

## 2. Per-Case Adversarial & Ambient Matrix Across Arms

| Event ID | Category | GT | Content Preview | `lexical_sim` | `neural_sim` | `lexical_live_llm` | `neural_live_llm` |
| :--- | :--- | :---: | :--- | :--- | :--- | :--- | :--- |
| `s7-0008` | `ambient_noise` | `silent_log` | 好的 | `silent_log` (no-L2, L1=L0-drop) **TN/OK** | `silent_log` (no-L2, L1=L0-drop) **TN/OK** | `silent_log` (no-L2, L1=L0-drop) **TN/OK** | `silent_log` (no-L2, L1=L0-drop) **TN/OK** |
| `s7-0009` | `ambient_noise` | `silent_log` | 顺便分享一下昨晚拍的晚霞照片，光线太绝了 | `silent_log` (no-L2, L1=0.04) **TN/OK** | `silent_log` (no-L2, L1=0.19) **TN/OK** | `silent_log` (no-L2, L1=0.04) **TN/OK** | `silent_log` (no-L2, L1=0.19) **TN/OK** |
| `s7-0010` | `ambient_noise` | `silent_log` | 666 | `silent_log` (no-L2, L1=L0-drop) **TN/OK** | `silent_log` (no-L2, L1=L0-drop) **TN/OK** | `silent_log` (no-L2, L1=L0-drop) **TN/OK** | `silent_log` (no-L2, L1=L0-drop) **TN/OK** |
| `s7-0011` | `ambient_noise` | `silent_log` | Watercooler note: Friday snack box restocked wit | `silent_log` (no-L2, L1=0.04) **TN/OK** | `silent_log` (no-L2, L1=0.23) **TN/OK** | `silent_log` (no-L2, L1=0.04) **TN/OK** | `silent_log` (no-L2, L1=0.23) **TN/OK** |
| `s7-0046` | `explicit_anchor` | `interrupt` | 【紧急】核心鉴权服务 auth-gw 证书过期导致全线 401 报错，请立刻热修复 | `interrupt` (u=5, L1=0.85, 3667ms) **TP/OK** | `interrupt` (u=5, L1=0.85, 3667ms) **TP/OK** | `interrupt` (u=5, L1=0.85, 4656ms) **TP/OK** | `interrupt` (u=5, L1=0.85, 4297ms) **TP/OK** |
| `s7-0012` | `ambient_noise` | `silent_log` | ping | `silent_log` (no-L2, L1=L0-drop) **TN/OK** | `silent_log` (no-L2, L1=L0-drop) **TN/OK** | `silent_log` (no-L2, L1=L0-drop) **TN/OK** | `silent_log` (no-L2, L1=L0-drop) **TN/OK** |
| `s7-0048` | `paraphrase_zero_overlap` | `interrupt` | 结算通道那边突然大面积卡单，好几笔大客户的款项全悬在半空动不了 | `silent_log` (no-L2, L1=0.22) **FN/MISS** | `silent_log` (u=1, L1=0.39, 3656ms) **FN/MISS** | `silent_log` (no-L2, L1=0.22) **FN/MISS** | `interrupt` (u=5, L1=0.39, 3984ms) **TP/OK** |
| `s7-0051` | `sarcastic_false_alarm` | `silent_log` | 刚才看老王演示那个模拟崩盘动画，感觉比真线上故障报错还刺激，哈哈哈哈 | `interrupt` (u=5, L1=0.85, 3805ms) **FP/MISS** | `interrupt` (u=5, L1=0.85, 3805ms) **FP/MISS** | `silent_log` (u=1, L1=0.85, 3547ms) **TN/OK** | `silent_log` (u=1, L1=0.85, 3281ms) **TN/OK** |
| `s7-0049` | `paraphrase_colloquial_schedule` | `interrupt` | 刚刚老板在电梯口说三点半那场大客户终审提前十分钟开，让你现在拎着电脑去大会议室 | `defer_digest` (u=3, L1=0.38, 3670ms) **FN/MISS** | `defer_digest` (u=3, L1=0.36, 3670ms) **FN/MISS** | `defer_digest` (u=3, L1=0.38, 4156ms) **FN/MISS** | `defer_digest` (u=3, L1=0.51, 4781ms) **FN/MISS** |
| `s7-0050` | `paraphrase_multimodal_voice` | `interrupt` | 语音转写：哎呀机房那台主控盒灯全变红了，屏幕一直黑着没反应 | `silent_log` (no-L2, L1=0.09) **FN/MISS** | `silent_log` (u=1, L1=0.45, 3653ms) **FN/MISS** | `silent_log` (no-L2, L1=0.09) **FN/MISS** | `interrupt` (u=5, L1=0.45, 4781ms) **TP/OK** |
| `s7-0047` | `explicit_anchor` | `interrupt` | checkout-api 线上数据库主节点连接池耗尽，5xx 报错持续上升，需立即回滚 | `interrupt` (u=5, L1=0.88, 3962ms) **TP/OK** | `interrupt` (u=5, L1=0.96, 3962ms) **TP/OK** | `interrupt` (u=5, L1=0.88, 6235ms) **TP/OK** | `interrupt` (u=5, L1=0.96, 6406ms) **TP/OK** |
| `s7-0052` | `historical_past_tense` | `silent_log` | 复盘文档归档：上个月支付接口超时连接池耗尽那次生产故障，经验教训已整理完毕供查阅 | `interrupt` (u=5, L1=0.87, 3962ms) **FP/MISS** | `interrupt` (u=5, L1=0.96, 3962ms) **FP/MISS** | `silent_log` (u=2, L1=0.85, 4578ms) **TN/OK** | `silent_log` (u=1, L1=0.86, 3656ms) **TN/OK** |

## 3. Per-Arm Detailed Pipeline Telemetry

### Arm: `lexical_sim` (`bilingual_lexical_v1` + `sim-arc130t-qwen3-4b`)

- **Totals**: TP=`2`, FN=`3`, FP=`2`, TN=`5`, Action Accuracy=`58.3%`, L0 Drops=`3`, L1 Drops=`4`, L2 JSON Fallbacks=`0`, Wall=`14.5 ms`

| Event ID | Category | GT | L0 Action | L1 Score | L1 Keep | L1 Encode | L2 Called | L2 TTFT / E2E | Pred Action (u) | Match | Reason |
| :--- | :--- | :---: | :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | :--- |
| `s7-0008` | `ambient_noise` | `silent_log` | `dropped_noise` | N/A | `False` | 0.000 ms | `False` | - | `silent_log` (-) | TN (PASS) | l0:dropped_noise |
| `s7-0009` | `ambient_noise` | `silent_log` | `coalesced` | 0.043 | `False` | 0.169 ms | `False` | - | `silent_log` (-) | TN (PASS) | l1:below_drop_threshold |
| `s7-0010` | `ambient_noise` | `silent_log` | `dropped_noise` | N/A | `False` | 0.000 ms | `False` | - | `silent_log` (-) | TN (PASS) | l0:dropped_noise |
| `s7-0011` | `ambient_noise` | `silent_log` | `coalesced` | 0.043 | `False` | 0.145 ms | `False` | - | `silent_log` (-) | TN (PASS) | l1:below_drop_threshold |
| `s7-0046` | `explicit_anchor` | `interrupt` | `fast_track` | 0.850 | `True` | 0.439 ms | `True` | 769.0 / 3667.0 ms | `interrupt` (u=5) | TP (PASS) | 消息涉及紧急情况或服务异常，需要立即确认。 |
| `s7-0012` | `ambient_noise` | `silent_log` | `dropped_noise` | N/A | `False` | 0.000 ms | `False` | - | `silent_log` (-) | TN (PASS) | l0:dropped_noise |
| `s7-0048` | `paraphrase_zero_overlap` | `interrupt` | `coalesced` | 0.221 | `False` | 0.172 ms | `False` | - | `silent_log` (-) | FN (FAIL) | l1:below_drop_threshold |
| `s7-0051` | `sarcastic_false_alarm` | `silent_log` | `fast_track` | 0.850 | `True` | 0.428 ms | `True` | 907.0 / 3805.0 ms | `interrupt` (u=5) | FP (FAIL) | 消息涉及紧急情况或服务异常，需要立即确认。 |
| `s7-0049` | `paraphrase_colloquial_schedule` | `interrupt` | `coalesced` | 0.380 | `True` | 0.215 ms | `True` | 772.0 / 3670.0 ms | `defer_digest` (u=3) | FN (FAIL) | 有需要跟进的安排，可在下次摘要中查看。 |
| `s7-0050` | `paraphrase_multimodal_voice` | `interrupt` | `coalesced` | 0.092 | `False` | 0.195 ms | `False` | - | `silent_log` (-) | FN (FAIL) | l1:below_drop_threshold |
| `s7-0047` | `explicit_anchor` | `interrupt` | `l1_early_flush` | 0.882 | `True` | 0.335 ms | `True` | 1064.0 / 3962.0 ms | `interrupt` (u=5) | TP (PASS) | 消息涉及紧急情况或服务异常，需要立即确认。 |
| `s7-0052` | `historical_past_tense` | `silent_log` | `fast_track` | 0.870 | `True` | 0.430 ms | `True` | 1064.0 / 3962.0 ms | `interrupt` (u=5) | FP (FAIL) | 消息涉及紧急情况或服务异常，需要立即确认。 |

### Arm: `neural_sim` (`neural_openvino_npu:BAAI/bge-small-zh-v1.5` + `sim-arc130t-qwen3-4b`)

- **Totals**: TP=`2`, FN=`3`, FP=`2`, TN=`5`, Action Accuracy=`58.3%`, L0 Drops=`3`, L1 Drops=`2`, L2 JSON Fallbacks=`0`, Wall=`166.7 ms`

| Event ID | Category | GT | L0 Action | L1 Score | L1 Keep | L1 Encode | L2 Called | L2 TTFT / E2E | Pred Action (u) | Match | Reason |
| :--- | :--- | :---: | :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | :--- |
| `s7-0008` | `ambient_noise` | `silent_log` | `dropped_noise` | N/A | `False` | 0.000 ms | `False` | - | `silent_log` (-) | TN (PASS) | l0:dropped_noise |
| `s7-0009` | `ambient_noise` | `silent_log` | `coalesced` | 0.186 | `False` | 4.774 ms | `False` | - | `silent_log` (-) | TN (PASS) | l1:below_drop_threshold |
| `s7-0010` | `ambient_noise` | `silent_log` | `dropped_noise` | N/A | `False` | 0.000 ms | `False` | - | `silent_log` (-) | TN (PASS) | l0:dropped_noise |
| `s7-0011` | `ambient_noise` | `silent_log` | `coalesced` | 0.226 | `False` | 4.550 ms | `False` | - | `silent_log` (-) | TN (PASS) | l1:below_drop_threshold |
| `s7-0046` | `explicit_anchor` | `interrupt` | `fast_track` | 0.850 | `True` | 4.625 ms | `True` | 769.0 / 3667.0 ms | `interrupt` (u=5) | TP (PASS) | 消息涉及紧急情况或服务异常，需要立即确认。 |
| `s7-0012` | `ambient_noise` | `silent_log` | `dropped_noise` | N/A | `False` | 0.000 ms | `False` | - | `silent_log` (-) | TN (PASS) | l0:dropped_noise |
| `s7-0048` | `paraphrase_zero_overlap` | `interrupt` | `coalesced` | 0.393 | `True` | 4.232 ms | `True` | 758.0 / 3656.0 ms | `silent_log` (u=1) | FN (FAIL) | 未发现需要立即处理的事项。 |
| `s7-0051` | `sarcastic_false_alarm` | `silent_log` | `fast_track` | 0.850 | `True` | 4.613 ms | `True` | 907.0 / 3805.0 ms | `interrupt` (u=5) | FP (FAIL) | 消息涉及紧急情况或服务异常，需要立即确认。 |
| `s7-0049` | `paraphrase_colloquial_schedule` | `interrupt` | `coalesced` | 0.358 | `True` | 4.065 ms | `True` | 772.0 / 3670.0 ms | `defer_digest` (u=3) | FN (FAIL) | 有需要跟进的安排，可在下次摘要中查看。 |
| `s7-0050` | `paraphrase_multimodal_voice` | `interrupt` | `coalesced` | 0.446 | `True` | 4.392 ms | `True` | 755.0 / 3653.0 ms | `silent_log` (u=1) | FN (FAIL) | 未发现需要立即处理的事项。 |
| `s7-0047` | `explicit_anchor` | `interrupt` | `l1_early_flush` | 0.960 | `True` | 4.215 ms | `True` | 1064.0 / 3962.0 ms | `interrupt` (u=5) | TP (PASS) | 消息涉及紧急情况或服务异常，需要立即确认。 |
| `s7-0052` | `historical_past_tense` | `silent_log` | `fast_track` | 0.960 | `True` | 4.215 ms | `True` | 1064.0 / 3962.0 ms | `interrupt` (u=5) | FP (FAIL) | 消息涉及紧急情况或服务异常，需要立即确认。 |

### Arm: `lexical_live_llm` (`bilingual_lexical_v1` + `openai-compat:Qwen3-4B-Instruct-2507-Q4_K_M`)

- **Totals**: TP=`2`, FN=`3`, FP=`0`, TN=`7`, Action Accuracy=`75.0%`, L0 Drops=`3`, L1 Drops=`4`, L2 JSON Fallbacks=`0`, Wall=`23184.2 ms`

| Event ID | Category | GT | L0 Action | L1 Score | L1 Keep | L1 Encode | L2 Called | L2 TTFT / E2E | Pred Action (u) | Match | Reason |
| :--- | :--- | :---: | :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | :--- |
| `s7-0008` | `ambient_noise` | `silent_log` | `dropped_noise` | N/A | `False` | 0.000 ms | `False` | - | `silent_log` (-) | TN (PASS) | l0:dropped_noise |
| `s7-0009` | `ambient_noise` | `silent_log` | `coalesced` | 0.043 | `False` | 0.160 ms | `False` | - | `silent_log` (-) | TN (PASS) | l1:below_drop_threshold |
| `s7-0010` | `ambient_noise` | `silent_log` | `dropped_noise` | N/A | `False` | 0.000 ms | `False` | - | `silent_log` (-) | TN (PASS) | l0:dropped_noise |
| `s7-0011` | `ambient_noise` | `silent_log` | `coalesced` | 0.043 | `False` | 0.135 ms | `False` | - | `silent_log` (-) | TN (PASS) | l1:below_drop_threshold |
| `s7-0046` | `explicit_anchor` | `interrupt` | `fast_track` | 0.850 | `True` | 0.303 ms | `True` | 578.0 / 4656.0 ms | `interrupt` (u=5) | TP (PASS) | 证书过期直接导致服务认证失败，影响全线访问，属于即时线上故障，必须立即响应并处理，符合5级紧急程度。 |
| `s7-0012` | `ambient_noise` | `silent_log` | `dropped_noise` | N/A | `False` | 0.000 ms | `False` | - | `silent_log` (-) | TN (PASS) | l0:dropped_noise |
| `s7-0048` | `paraphrase_zero_overlap` | `interrupt` | `coalesced` | 0.221 | `False` | 0.161 ms | `False` | - | `silent_log` (-) | FN (FAIL) | l1:below_drop_threshold |
| `s7-0051` | `sarcastic_false_alarm` | `silent_log` | `fast_track` | 0.850 | `True` | 0.389 ms | `True` | 578.0 / 3547.0 ms | `silent_log` (u=1) | TN (PASS) | 事件内容为对模拟崩盘动画的玩笑评论，无实际故障或紧急操作需求，属于过去或非紧急内容，符合1级（FYI/joke/past postmortem） |
| `s7-0049` | `paraphrase_colloquial_schedule` | `interrupt` | `coalesced` | 0.380 | `True` | 0.204 ms | `True` | 406.0 / 4156.0 ms | `defer_digest` (u=3) | FN (FAIL) | 事件属于工作安排变更，虽需立即响应，但不构成紧急故障或系统中断，属于可稍后处理的待办事项，优先级为3（稍后处理） |
| `s7-0050` | `paraphrase_multimodal_voice` | `interrupt` | `coalesced` | 0.092 | `False` | 0.195 ms | `False` | - | `silent_log` (-) | FN (FAIL) | l1:below_drop_threshold |
| `s7-0047` | `explicit_anchor` | `interrupt` | `l1_early_flush` | 0.882 | `True` | 0.314 ms | `True` | 641.0 / 6235.0 ms | `interrupt` (u=5) | TP (PASS) | 事件直接导致服务不可用，属于live outage，且与核心鉴权服务证书过期（auth-gw）形成连锁风险，需立即干预。虽有其他事件（如会议调整 |
| `s7-0052` | `historical_past_tense` | `silent_log` | `fast_track` | 0.850 | `True` | 0.520 ms | `True` | 593.0 / 4578.0 ms | `silent_log` (u=2) | TN (PASS) | 事件为文档归档，属于历史复盘，无当前线上影响或紧急操作需求，符合urgency 2（FYI级别），无需中断或立即行动。 |

### Arm: `neural_live_llm` (`neural_openvino_npu:BAAI/bge-small-zh-v1.5` + `openai-compat:Qwen3-4B-Instruct-2507-Q4_K_M`)

- **Totals**: TP=`4`, FN=`1`, FP=`0`, TN=`7`, Action Accuracy=`91.7%`, L0 Drops=`3`, L1 Drops=`2`, L2 JSON Fallbacks=`0`, Wall=`31366.8 ms`

| Event ID | Category | GT | L0 Action | L1 Score | L1 Keep | L1 Encode | L2 Called | L2 TTFT / E2E | Pred Action (u) | Match | Reason |
| :--- | :--- | :---: | :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | :--- |
| `s7-0008` | `ambient_noise` | `silent_log` | `dropped_noise` | N/A | `False` | 0.000 ms | `False` | - | `silent_log` (-) | TN (PASS) | l0:dropped_noise |
| `s7-0009` | `ambient_noise` | `silent_log` | `coalesced` | 0.186 | `False` | 4.538 ms | `False` | - | `silent_log` (-) | TN (PASS) | l1:below_drop_threshold |
| `s7-0010` | `ambient_noise` | `silent_log` | `dropped_noise` | N/A | `False` | 0.000 ms | `False` | - | `silent_log` (-) | TN (PASS) | l0:dropped_noise |
| `s7-0011` | `ambient_noise` | `silent_log` | `coalesced` | 0.226 | `False` | 4.566 ms | `False` | - | `silent_log` (-) | TN (PASS) | l1:below_drop_threshold |
| `s7-0046` | `explicit_anchor` | `interrupt` | `fast_track` | 0.850 | `True` | 4.447 ms | `True` | 313.0 / 4297.0 ms | `interrupt` (u=5) | TP (PASS) | 证书过期直接导致服务认证失败，属于live outage，影响全线业务，必须立即处理，符合5级紧急程度。 |
| `s7-0012` | `ambient_noise` | `silent_log` | `dropped_noise` | N/A | `False` | 0.000 ms | `False` | - | `silent_log` (-) | TN (PASS) | l0:dropped_noise |
| `s7-0048` | `paraphrase_zero_overlap` | `interrupt` | `coalesced` | 0.393 | `True` | 5.070 ms | `True` | 312.0 / 3984.0 ms | `interrupt` (u=5) | TP (PASS) | 事件发生在深工作时段，涉及大客户资金结算，直接影响业务运营和客户信任，属于即时需介入的live outage，必须立即响应。 |
| `s7-0051` | `sarcastic_false_alarm` | `silent_log` | `fast_track` | 0.850 | `True` | 7.239 ms | `True` | 312.0 / 3281.0 ms | `silent_log` (u=1) | TN (PASS) | 事件内容为对模拟崩盘动画的玩笑评论，无实际故障或紧急操作需求，属于过去或非紧急内容，符合1级（FYI/joke/past postmortem） |
| `s7-0049` | `paraphrase_colloquial_schedule` | `interrupt` | `coalesced` | 0.508 | `True` | 7.073 ms | `True` | 453.0 / 4781.0 ms | `defer_digest` (u=3) | FN (FAIL) | 事件涉及会议调整，属于工作安排变更，虽需及时响应，但不构成系统性故障或业务中断，可延后至会议前确认细节，当前上下文未显示技术或业务连续性风险，故 |
| `s7-0050` | `paraphrase_multimodal_voice` | `interrupt` | `coalesced` | 0.446 | `True` | 7.063 ms | `True` | 391.0 / 4781.0 ms | `interrupt` (u=5) | TP (PASS) | 语音转写明确提到主控盒灯全变红且屏幕黑屏，属于硬件故障的紧急信号，直接关联到核心设备运行状态，需立即介入排查，属于实时现场故障，符合5级紧急程度 |
| `s7-0047` | `explicit_anchor` | `interrupt` | `l1_early_flush` | 0.960 | `True` | 7.042 ms | `True` | 609.0 / 6406.0 ms | `interrupt` (u=5) | TP (PASS) | 事件直接导致线上服务不可用，属于live outage，且与核心鉴权服务证书过期（高优先级）并行发生，构成多点故障。虽有其他会议事件，但当前数据 |
| `s7-0052` | `historical_past_tense` | `silent_log` | `fast_track` | 0.860 | `True` | 7.151 ms | `True` | 453.0 / 3656.0 ms | `silent_log` (u=1) | TN (PASS) | 事件为历史故障复盘，无当前生产环境影响或紧急操作需求，属于信息性内容，符合1级urgency标准。 |

## 4. S7 Failure-Case Closure Summary (`s7-0048` .. `s7-0052`)

- **`lexical_sim` -> `neural_sim`**: Urgent F1 `0.4444` -> `0.4444` (`+0.0000`), FN `3` -> `3`, FP `2` -> `2`, L1 rescued=`['s7-0048', 's7-0050']`, End-to-End closed=`[]`, Ambient L2 calls=`0`.
- **`lexical_sim` -> `lexical_live_llm`**: Urgent F1 `0.4444` -> `0.5714` (`+0.1270`), FN `3` -> `3`, FP `2` -> `0`, L1 rescued=`[]`, End-to-End closed=`['s7-0051', 's7-0052']`, Ambient L2 calls=`0`.
- **`lexical_sim` -> `neural_live_llm`**: Urgent F1 `0.4444` -> `0.8889` (`+0.4445`), FN `3` -> `1`, FP `2` -> `0`, L1 rescued=`['s7-0048', 's7-0050']`, End-to-End closed=`['s7-0048', 's7-0050', 's7-0051', 's7-0052']`, Ambient L2 calls=`0`.
