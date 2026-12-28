# Cool Breeze 技术架构文档（Technical Architecture）

本文档阐述 **Cool Breeze**（AIHT2027 课题 5.1：低并发模型下的事件驱动 Personal Agent 框架与高频信号处理）的端到端系统设计、数学模型、并发抢占机制、存储结构与评测方法论。

> **实现边界说明（v0.5.0）**：本文档完整覆盖 **Sprint 0–2 抢占调度、全漏斗与 SQLite WAL/FTS5 记忆闭环**，以及 **v0.4–v0.5 核心演进**：① P0 实况接地与 Chat 自然语言动态规则引擎（`dynamic_rules` 持久化 + 一键撤销 + `urgency=5` 护栏）；② 四模态双模式只读适配器（`device_telemetry` / `audio_voice` / `camera_vision` + 智能眼镜回放）；③ 专注态自适应 L0 滑窗与紧凑防污染 L2 上下文（原版 `S1`–`S5` Token 节省 **`-81.8% ≥ 80%`**）、真机已验证的 `2B-Lite` 三层神经 L1 后端（OpenVINO Intel AI Boost NPU `4.4–6.0ms` → ONNX CPU INT8 `1.9ms` → 词法）与 `BreezeBench-v2` / 真机异构 S7 四臂实证（F1 `0.44 → 0.89`, `P=1.00`）；④ 统一 7 合 1 `cool-breeze` CLI/Daemon 入口与零依赖标准 **MCP Server（`cool-breeze mcp`）** 外部 Agent 桥接方案（见 [INTEGRATION_GUIDE.md](INTEGRATION_GUIDE.md)）。

---

## 1. 标准化数据协议与时间域生命周期（Event Schema & Clock Lifecycle · Sprint 0 已实现）

所有内部子系统（适配器、总线、漏斗、调度器、LLM 后端、记忆库与评测器）均通过 [src/cool_breeze/core/schemas.py](../src/cool_breeze/core/schemas.py) 中冻结的 Pydantic v2 模型进行强类型通信，并依赖 [src/cool_breeze/core/clock.py](../src/cool_breeze/core/clock.py) 的统一毫秒时间协议 `Clock`（支持 `RealClock`、`ScaledClock` 与确定性离散事件时钟 `ManualClock`）。

### 核心对象流转生命周期

1. **`RawEvent`（适配器边界归一化事件）**：  
   由输入适配器产出的不可变事实单元（`frozen=True`），包含 `event_id`、`timestamp_ms`、`source`（10 类标准来源：`im_group` / `email` / `calendar` / `workspace` / `focus_state` / `fg_chat` / `webhook` / `device_telemetry` / `audio_voice` / `camera_vision`）、`channel_id`、`sender`、`content` 及结构化 `metadata`。
2. **`EventEpisode`（L0 聚合与 L1 打分单元）**：  
   L0 按 `(source, channel_id)` 滑窗压缩后生成，携带 `episode_id`、`window_start_ms` / `window_end_ms`、`event_ids`、`merged_text`、`raw_count`、初始调度优先级 `priority`（`P0_FOREGROUND` .. `P3_DIGEST`）、L1 评分 `l1_score` 与快通标志 `fast_tracked`。
3. **`LLMRequest` / `LLMChunk` / `LLMResult`（调度与流式推理单元）**：  
   `LLMRequest` 支持精确或启发式 Token 估算（`estimate_prompt_tokens()`，按约 3 字符/Token 估算）；后端通过 `stream_generate()` 逐块产出不可变 `LLMChunk`；调度器汇总排队等待时间 `queue_wait_ms`、首字延迟 `ttft_ms`、被抢占次数 `preempted_count`、队列合并列表 `coalesced_request_ids` 与降级标志 `degraded`，封装为 `LLMResult`。
4. **`DecisionRecord` & `UserFeedback`（决策与反馈闭环单元）**：  
   L2 输出 `ReminderAction`（`interrupt` / `defer_digest` / `silent_log`）、紧急度 `urgency`（`1..5`）、标题、摘要及 `related_memory_ids`；用户可通过 `UserFeedback`（`useful` / `snooze` / `suppress`）反哺偏好权重（Sprint 1 接入持久化）。
5. **`SlotEvent`（低并发槽位遥测事件）**：  
   覆盖 `enqueued` / `started` / `preempted` / `requeued` / `promoted` / `coalesced` / `shed` / `completed` / `failed` 全生命周期，支撑甘特图回放与 P50/P95/P99 延迟分位数计算。

```mermaid
flowchart LR
    RE["RawEvent (Adapter标准化)"] -->|"EventBus 发布订阅"| L0E["EventEpisode (L0滑窗压缩)"]
    L0E -->|"L1 轻量打分 (Sprint 1)"| REQ["LLMRequest (P0..P3 调度单元)"]
    REQ -->|"PreemptivePool 流式推理"| CHUNK["LLMChunk 流 (支持协作取消)"]
    CHUNK --> RES["LLMResult (含排队/抢占遥测)"]
    RES --> DEC["DecisionRecord (interrupt/defer/silent)"]
    DEC -->|"自用闭环交互 (Sprint 1-3)"| FB["UserFeedback (useful/snooze/suppress)"]
    REQ -.->|"全生命周期观测"| SE["SlotEvent (调度甘特遥测)"]
```

---

## 2. 三层渐进式信号漏斗（L0 / L1 / L2 Cascade）

针对本地 1–2 路并发下的高噪突发信号，Cool Breeze 采用 **System 1（CPU/NPU 低成本过滤）→ System 2（iGPU 稀缺深度推理）** 三层漏斗：

### 2.1 L0：确定性预处理与窗口聚合（Sprint 0 已实现 · CPU，`< 1ms`，0 Token）

对于到达的每条 `RawEvent` $e_i$（时间 $t_i$，键 $k = (\text{source}, \text{channel\_id})$），具体实现见 [src/cool_breeze/funnel/l0_coalescer.py](../src/cool_breeze/funnel/l0_coalescer.py)：

1. **特殊车道直通**：
   - `fg_chat`：完全绕过聚合桶，立即发出 `Priority.P0_FOREGROUND`、`fast_tracked=True` 的 `EventEpisode`。
   - `focus_state`：触发 `on_focus_change` 回调即时更新当前专注态（`deep_work` / `in_meeting` / `idle`），不消耗 LLM Token。
2. **规则优先序与去噪去重**：
   - **先判紧急、再去噪去重**：`L0Coalescer` 先检查硬规则紧急条件，再执行噪声过滤与去重；同时在去重键中区分是否紧急，防止早先的普通文本去重缓存误吞后续带 `urgent=True` / `mention_me=True` 的紧急升级消息。
   - **噪声过滤**：命中纯表情、`+1`、`收到`、`哈哈`、编辑器 `.swp`/`~tmp` 抖动或独立心跳（精确限定纯 `ping`/`pong`/`heartbeat`，不误杀 `ping: urgent outage`）且非 VIP → 直接丢弃并计入 `dropped_noise`。
   - **TTL 去重**：归一化文本后，四元组 `(source, channel_id, sender, norm_text, is_urgent)` 在 `dedup_ttl_ms`（默认 `60_000 ms`）内重复出现 → 丢弃并计入 `dropped_duplicates`。
3. **硬规则紧急快通（Fast-Track to `P1_URGENT`）**：  
   满足 `metadata.mention_me == True`、`metadata.urgent == True`、`sender in vip_senders`、命中紧急关键词（`@我`、`生产故障`、`CI失败`、`outage`、`ASAP` 等）或 `calendar` 距开始 `<= calendar_urgent_lead_ms`（默认 `900_000 ms`）时，将该桶内已缓存的上下文与当前事件一并立即冲刷为 `Priority.P1_URGENT`、`fast_tracked=True` 的 `EventEpisode`。
4. **自适应滑窗冲刷条件**：  
   对普通事件桶 $B_k$（起始时间 $t_{\text{start}}$，最近更新 $t_{\text{last}}$，累计条数 $n_k$），满足以下任一条件即刻发射 `EventEpisode`（且新事件到达前先校验跨度上界，确保任一发出包严格满足 $t_{\text{end}} - t_{\text{start}} < W_{\max\_\text{ms}}$ 或刚好在边界切分）：
   $$
   (n_k \ge W_{\max\_\text{events}}) \;\lor\; (t_{\text{now}} - t_{\text{start}} \ge W_{\max\_\text{ms}}) \;\lor\; (t_{\text{now}} - t_{\text{last}} \ge W_{\text{idle\_ms}})
   $$
   默认参数：空闲态 $W_{\text{idle\_ms}} = 12{,}000\text{ ms}$、$W_{\max\_\text{ms}} = 30{,}000\text{ ms}$；**v0.4 专注态自适应长滑窗**（`deep_work` / `in_meeting` 期间允许更充分合并非紧急事件）：$W_{\text{busy\_idle\_ms}} = 20{,}000\text{ ms}$、$W_{\text{busy\_max\_ms}} = 38{,}000\text{ ms}$，$W_{\max\_\text{events}} = 20$。同时接入 `DynamicRuleStore`，对用户通过 Chat 静默的频道/来源/主题在 L0 层零 Token 拦截（`urgency=5` 强急事安全护栏自动穿透软静音）。

### 2.2 L1：轻量语义初筛与 `2B-Lite` 三层神经后端（CPU / Intel AI Boost NPU，0 iGPU 占用）

L1 在独立的 CPU 或 Intel AI Boost NPU 上运行，与 L2 主模型彻底解耦（零 iGPU 显存与执行队列争抢）。通过可插拔 `EmbeddingBackend` 协议，默认采用零外部依赖的 `BilingualLexicalBackend`（CPU 单次打分 `< 1 ms`），同时提供 **`2B-Lite` 可选 `[neural]` 后端**（[src/cool_breeze/funnel/neural_backend.py](../src/cool_breeze/funnel/neural_backend.py)），按三层零争抢策略自动降级：
1. **Tier 1 (`openvino_npu`)**：显式限定 `device_name="NPU"`（严禁 `"GPU"`/`"AUTO"`），在 Intel AI Boost NPU 上运行 `BAAI/bge-small-zh-v1.5`；
2. **Tier 2 (`onnx_cpu`)**：显式限定 `providers=["CPUExecutionProvider"]` 运行 INT8 ONNX 模型；
3. **Tier 3 (`lexical_fallback`)**：缺少可选依赖或本地权重时诚实降级为 `BilingualLexicalBackend` 并透出完整诊断信息。

综合计算 `EventEpisode` 的四分量加权相关性得分 $S_{L1}(E) \in [0, 1]$：

$$
S_{L1}(E) = \text{clip}_{[0,1]}\Big(
w_{\text{urgency}} \cdot S_{\text{urgency}}(E)
+ w_{\text{memory}} \cdot S_{\text{mem}}(E, \mathcal{M}_{\text{working}})
+ w_{\text{novelty}} \cdot S_{\text{novel}}(E)
+ w_{\text{prior}} \cdot S_{\text{prior}}(\text{source})
+ \Delta_{\text{pref}}(E, \mathcal{P}_{\text{user}})
\Big)
$$

默认权重与四分量语义：
- **`urgency_sim`（$w_{\text{urgency}} = 0.50$）**：与双语业务/运维紧急概念原型（可靠性/指标恶化、安全/认证/发布风险、时效协作阻塞）的最大语义匹配度；若命中否定/演练/已恢复词（如`不用管`、`演练`、`压测脚本`、`已恢复`、`non-blocking`、`一切正常`、`benign`、`newsletter`），施加 `negation_penalty = 0.40` 抑制误报；
- **`memory_overlap`（$w_{\text{memory}} = 0.25$）**：通过 `WorkingMemoryProtocol.retrieve_related()` 检索 `MemoryHit` 列表，若存在 `is_cross_source=True` 的跨源实体命中则给予强加权，精准捞出**不含显式关键词的隐蔽急事**；
- **`novelty`（$w_{\text{novelty}} = 0.15$）**：基于每通道最近 `novelty_window_size = 16` 条 Episode 的最大相似度计算 `1.0 - max_sim`，自动压制同频道复读刷屏；
- **`source_prior`（$w_{\text{prior}} = 0.10$）+ `preference_bias`**：温和的来源先验（`calendar`/`email`/`workspace` 略高于闲聊 `im_group`/`webhook`，同时识别午饭/奶茶/团建等闲聊线索）叠加 `PreferenceEngineProtocol.get_signal()` 返回的 `PreferenceSignal.weight_bias`。

**Sprint 1 v0.2 门控与路由阈值**（`L1Config` 通用默认值 `0.24 / 0.42 / 0.62`；校准回放与本机配置 [configs/replay_sim.yaml](../configs/replay_sim.yaml) / [configs/local_ai_pc_225h.yaml](../configs/local_ai_pc_225h.yaml) 采用 `0.34 / 0.45 / 0.62`）：
- **`P0_FOREGROUND` / `fg_chat`**：无条件直通，`should_escalate=True`、`score=1.0`；
- **`auto_suppressed` 门控与触发事件隔离**：对非 `fast_tracked` Episode 优先按触发事件自身主题（`trigger_text` / 逐行挽救）查询 `PreferenceSignal.auto_suppressed`，避免同桶中早先被静默的周报/闲聊误吞后续无关急事；确认静默时立即零成本拦截（`SILENT_LOG`，0 LLM Token）；
- **`fast_tracked == True`（L0 硬规则 `P1_URGENT`）**：跳过丢弃判定，附加 `WorkingMemoryProtocol` 返回的 `related_hits` 后以 `score >= 0.85` 直通 L2；同时 `L0Coalescer` 接入无副作用的 `L1Scorer.is_subtle_urgent_event` 预检钩子，在隐蔽急事入桶瞬间提前冲刷避免等待 12s 滑窗空闲超时；
- **$S_{L1}(E) < \tau_{\text{drop}}$（默认 `0.24` / 回放 `0.34`）**：静默归档（`silent_log`），零 L2 消耗；
- **$\tau_{\text{drop}} \le S_{L1}(E) < \tau_{\text{normal}}$（默认 `0.42` / 回放 `0.45`）**：以 `Priority.P3_DIGEST` 进入低优延迟摘要车道；
- **$\tau_{\text{normal}} \le S_{L1}(E) < \tau_{\text{promote}}$（`0.62`）**：以 `Priority.P2_NORMAL` 常规决策入队；
- **$S_{L1}(E) \ge \tau_{\text{promote}}$（`0.62`）**：升级为 `Priority.P1_URGENT`，触发流式抢占以快速响应隐蔽紧急事件。

### 2.3 L2：低并发深度决策器（Intel Arc 130T iGPU，`max_concurrency=1`）

在 Sprint 0 v0.1 中，L2 已通过统一 [LLMProvider](../src/cool_breeze/llm/base.py) 协议接入 [ThrottledSimProvider](../src/cool_breeze/llm/sim_provider.py) 与 [OpenAICompatProvider](../src/cool_breeze/llm/openai_compat.py)，将 `EventEpisode` 转化为结构化 JSON 决策；Sprint 1 v0.2 的 `L2Decider` 进一步绑定 `PreemptivePool`、`WorkingMemoryProtocol` 与 `PreferenceEngineProtocol`：
- **尾部保真上下文构建与独立决策保护**：将截断可控的 `[CROSS-SOURCE MEMORY]`（来自 `MemoryHit`）注入 Prompt，超长截断时始终优先保留末尾触发急事原文，并在 `LLMRequest.metadata` 中声明 `allow_coalesce=False`，防止调度器队列合并破坏单 Episode 独立决策；
- **鲁棒多对象 JSON 解析**：`parse_decision_json` 同时扫描 Markdown 代码围栏与全文 `raw_decode`，忽略不含决策字段的元数据 JSON 对象并优先采用最终有效决策；若 4B 模型输出截断或非法 JSON，自动降级兜底并保留保守紧急度，确保管线零崩溃；
- **跨源升级保护**：当 `related_hits` 中包含高优跨源关联（`hit.is_cross_source and hit.urgency >= 3`）且当前评估 `urgency >= 3` 时，自动协同抬升紧急度防止低估；
- **实时专注态重检与冷却礼仪最终路由**（委托 `PreferenceEngineProtocol.route_action`）：通过 `focus_state_getter` 在推理返回瞬间重读最新专注态（规避排队/抢占期间专注态切换导致的错判或悬空），同时区分预算压缩降级（`degraded=True, shed=False`）与预算耗尽卸荷（`shed=True`）：
  - `urgency == 5`：无论何种专注态，强打断（`interrupt`），且可穿透同类冷却期；
  - `urgency in {3, 4}`：`idle` 且未命中冷却期时 `interrupt`；`deep_work` / `in_meeting` 时路由为 `defer_digest` 并持久化为 `DeferredAlert`，待切回 `idle` 或达到 `next_deferred_deadline_ms()` 超时阈值后统一 Flush（下游投递失败时通过 `unflush_deferred` 原子回滚重试）；
  - `urgency <= 2`、命中冷却期且未升级或 `auto_suppressed=True`：静默归档（`silent_log`）。

---

## 3. 流式协作抢占调度内核（Cooperative Streaming Preemption · Sprint 0 已实现）

在 `max_concurrency = 1` 的极端约束下，若一条后台长文本摘要（`P3_DIGEST`）耗时数秒至数十秒，非抢占队列会导致新到达的前台提问（`P0_FOREGROUND`）遭受严重的队头阻塞（Head-of-Line Blocking）。

Cool Breeze 的调度内核（[src/cool_breeze/scheduler/priority_queue.py](../src/cool_breeze/scheduler/priority_queue.py) 与 [src/cool_breeze/scheduler/preemptive_pool.py](../src/cool_breeze/scheduler/preemptive_pool.py)）基于 [src/cool_breeze/llm/base.py](../src/cool_breeze/llm/base.py) 的流式取消契约实现四项核心保障：

1. **四级严格优先级车道（`AdaptivePriorityQueue`）**：  
   `P0_FOREGROUND (0)` > `P1_URGENT (1)` > `P2_NORMAL (2)` > `P3_DIGEST (3)`，同优先级内按单调递增序列号 FIFO 调度，且独立统计纯粹队列驻留耗时（`queue_wait_ms` 剔除被抢占前的推理执行时间）。
2. **异步流式抢占（`PreemptivePool`）**：  
   当槽位已满（或并发到着使高优请求数超过空闲槽位数）且新入队请求满足 `req.priority < victim.effective_priority` 时：
   - 调度器立即取消 `victim` 的运行槽位任务；
   - `LLMProvider.stream_generate` 在 `finally` 块中即时关闭 HTTP SSE 流或中止仿真解码循环，释放稀缺槽位；
   - 发射 `SlotEventKind.PREEMPTED` 遥测，`victim.preempted_count += 1`，并将 `victim` 重新放回队列（`SlotEventKind.REQUEUED`），其原始 `await pool.submit(...)` 调用方无需感知即可在后续恢复完成；
   - **永不抢占 `P0_FOREGROUND`**，也不在同优先级间互相抢占（防止 Thrashing）；若调用方主动取消等待中的任务，立即撤销其 constituent waiter（队列中直接清理，执行中失去最后 waiter 时即时中止流并释放槽位）。
3. **防饥饿保护与防抖动预检（Anti-Starvation Promotion）**：  
   低优任务每被抢占 `max_preemptions_before_promote`（默认 `2`）次且当前优先级低于 `P1_URGENT` 时，有效优先级自动提升 1 级（上限止于 `P1_URGENT`），并发射 `SlotEventKind.PROMOTED`。在决定抢占前会预判 `victim` 提权后的优先级：若提权后已 `<= incoming.priority`，则跳过本次抢占以免无意义反复换入换出。
4. **队列内动态合并与 Token 预算背压**：  
   - **In-Queue Coalescing**：当等待队列深度达到 `coalesce_high_watermark`（默认 `6`）时，自动合并兼容 `(effective_priority, source, channel_id, system_prompt, temperature)` 的待处理 `P2/P3` 请求，在派发时公平分配预算并扇出结算所有原始 Future；
   - **SlidingTokenBudget**：维护 60 秒滑动窗口预算（默认 `6000 tokens/min`），同时精准计入被抢占或失败流已消耗的部分 Token（`wasted_tokens`）。余量比例低于 `degrade_budget_ratio`（默认 `0.2`）时压缩 `P2/P3` 提示词并限制 `max_tokens <= 96`；预算耗尽（`<= 0`）时对 `P3_DIGEST` 触发快速降级卸荷（`SlotEventKind.SHED`），优先保活 `P0` 与 `P1`。

```mermaid
sequenceDiagram
    participant FG as "前台交互 (P0)"
    participant BG as "后台摘要流 (P3)"
    participant Pool as "PreemptivePool (Slots=1)"
    participant LLM as "本地 LLMProvider (Arc 130T / Sim)"

    BG->>Pool: "submit(P3 长摘要请求 Task-A)"
    Pool->>LLM: "occupy slot-0 & stream_generate(Task-A)"
    Note over LLM: "已流式输出 20% Token"

    FG->>Pool: "submit(P0 实时提问 Task-B)"
    Pool->>Pool: "检测 active=1 且 P0 < P3"
    Pool--xLLM: "Task-A.cancel() -> aclose() 立即释放槽位"
    Pool->>Pool: "Task-A preempted_count=1 并 REQUEUED"
    Pool->>LLM: "立即派发 Task-B (P0)"
    LLM-->>Pool: "流式返回 P0 答案"
    Pool-->>FG: "亚秒级完成 P0 响应"
    Pool->>LLM: "槽位空闲 -> 恢复执行 Task-A (或合并同源 P3)"
```

---

## 4. SQLite 双层轻量记忆与专注态礼仪（Sprint 1 v0.2 · `memory_types.py` 冻结契约与 WAL + FTS5）

### 4.1 冻结的数据模型与协议契约

所有 Sprint 1 记忆、打分与决策模块严格面向 [src/cool_breeze/core/memory_types.py](../src/cool_breeze/core/memory_types.py) 中的不可变 Pydantic 模型与运行时协议编程，确保 L1、L2、记忆库与 Runtime 之间零漂移组合：

| 契约名称 | 类型 | 职责说明 |
| :--- | :--- | :--- |
| **`MemoryHit`** | Frozen `BaseModel` | 短期跨源工作记忆检索结果，携带 `episode_id`、`source`、`channel_id`、`timestamp_ms`、`summary`、`entities`、`urgency (1..5)`、`relevance_score` 与跨源标记 `is_cross_source` |
| **`CooldownResult`** | Frozen `BaseModel` | 主题指纹防刷屏检查结果：`topic_fingerprint`、`suppressed`、`escalated`（高紧急度升级穿透）、`last_sent_ms`、`last_urgency`、`reason` |
| **`PreferenceSignal`** | Frozen `BaseModel` | `(source, channel_id, topic_key)` 维度的用户偏好权重：`weight_bias ∈ [-1.0, 1.0]`、`useful_count`、`snooze_count`、`suppress_count`、`consecutive_suppress` 与 `auto_suppressed` |
| **`DeferredAlert`** | Frozen `BaseModel` | `deep_work` / `in_meeting` 期间延后的提醒实体，包含 `defer_id`、`episode_id`、`source`、`channel_id`、`topic_key`、`deferred_at_ms` 与完整 `DecisionRecord` |
| **`WorkingMemoryProtocol`** | `@runtime_checkable Protocol` | 定义 `extract_entities`、`topic_fingerprint`、`record_episode`、`retrieve_related`、`check_cooldown`、`record_alert_sent` |
| **`PreferenceEngineProtocol`** | `@runtime_checkable Protocol` | 定义 `get_signal`、`apply_feedback`、`route_action`、`enqueue_deferred`、`flush_deferred` |

### 4.2 SQLite WAL + FTS5 CJK-Bigram 持久化设计

记忆与偏好状态持久化于单一本地数据库 `breeze_memory.db`（开启 `PRAGMA journal_mode=WAL` 与 `PRAGMA synchronous=NORMAL`，支撑高并发异步读与低阻塞写），并针对中英文混杂个人工作流采用 **FTS5 + CJK 字符二元切分（CJK-Bigram Indexing）**：
- 对连续汉字自动生成重叠二元词元（如 `订单回调` → `订单 单回 回调`）并与小写 ASCII/实体词元共同写入 `working_episodes_fts`，无需依赖重型外部中文分词库即可实现毫秒级精确跨源召回；
- 检索优先级：`retrieve_related` 在 `working_window_ms`（如回放默认 `3,600,000 ms`，本地配置 `1,800,000 ms`）内综合实体重合度与 FTS5 BM25 相关性，优先返回 `is_cross_source=True` 的跨源命中。

```sql
-- 1. 短期工作记忆滑窗：支撑跨源因果关联、实体追踪与传递隐私污点隔离（旧库迁移保守 DEFAULT 1）
CREATE TABLE IF NOT EXISTS working_episodes (
    episode_id        TEXT PRIMARY KEY,
    source            TEXT NOT NULL,
    channel_id        TEXT NOT NULL,
    timestamp_ms      INTEGER NOT NULL,
    summary           TEXT NOT NULL,
    entities_json     TEXT NOT NULL,
    search_tokens     TEXT NOT NULL,
    urgency           INTEGER NOT NULL,
    privacy_sensitive INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS working_episodes_time ON working_episodes(timestamp_ms);

-- 实体倒排索引表（外键 ON DELETE CASCADE 自动随滑窗清理，避免大窗口实体查询全表扫描）
CREATE TABLE IF NOT EXISTS working_episode_entities (
    episode_id TEXT NOT NULL,
    entity     TEXT NOT NULL,
    PRIMARY KEY (episode_id, entity),
    FOREIGN KEY (episode_id) REFERENCES working_episodes(episode_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS episode_entities_lookup
    ON working_episode_entities(entity, episode_id);

-- FTS5 辅助索引（由 INSERT/UPDATE/DELETE 触发器按 rowid 同步维护，支持 CJK 二元分词与跨构建降级恢复）
CREATE VIRTUAL TABLE IF NOT EXISTS working_episodes_fts
USING fts5(episode_id UNINDEXED, search_tokens, summary);

-- 2. 已发提醒历史与冷却指纹表：防刷屏与高紧急度升级穿透
CREATE TABLE IF NOT EXISTS alert_history (
    topic_fingerprint TEXT PRIMARY KEY,
    last_episode_id   TEXT NOT NULL,
    last_sent_ms      INTEGER NOT NULL,
    max_urgency_sent  INTEGER NOT NULL,
    sent_count        INTEGER NOT NULL DEFAULT 1
);

-- 3. 用户显式反馈与偏好权重表（含反馈幂等日志 feedback_log）
CREATE TABLE IF NOT EXISTS user_preferences (
    source               TEXT NOT NULL,
    channel_id           TEXT NOT NULL,
    topic_key            TEXT NOT NULL,
    weight_bias          REAL NOT NULL DEFAULT 0.0,
    useful_count         INTEGER NOT NULL DEFAULT 0,
    snooze_count         INTEGER NOT NULL DEFAULT 0,
    suppress_count       INTEGER NOT NULL DEFAULT 0,
    consecutive_suppress INTEGER NOT NULL DEFAULT 0,
    auto_suppressed      INTEGER NOT NULL DEFAULT 0,
    updated_at_ms        INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (source, channel_id, topic_key)
);

CREATE TABLE IF NOT EXISTS feedback_log (
    feedback_id  TEXT PRIMARY KEY,
    episode_id   TEXT NOT NULL,
    source       TEXT NOT NULL,
    channel_id   TEXT NOT NULL,
    topic_key    TEXT NOT NULL,
    kind         TEXT NOT NULL,
    note         TEXT NOT NULL,
    timestamp_ms INTEGER NOT NULL
);

-- 4. 专注态延后汇总队列：原子 UPDATE ... RETURNING 认领，投递失败支持 unflush_deferred 回滚
CREATE TABLE IF NOT EXISTS deferred_alerts (
    defer_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    episode_id      TEXT NOT NULL,
    source          TEXT NOT NULL,
    channel_id      TEXT NOT NULL,
    topic_key       TEXT NOT NULL,
    deferred_at_ms  INTEGER NOT NULL,
    decision_json   TEXT NOT NULL,
    flushed         INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS pending_alerts_time
    ON deferred_alerts(deferred_at_ms) WHERE flushed = 0;

-- 5. Chat 自然语言动态规则持久化表（v0.4 新增：支持频道/来源/主题静默、关注词与 VIP 提权、TTL 与强制静音标记）
CREATE TABLE IF NOT EXISTS dynamic_rules (
    rule_id       TEXT PRIMARY KEY,
    kind          TEXT NOT NULL,
    target        TEXT NOT NULL,
    source        TEXT,
    force_mute    INTEGER NOT NULL DEFAULT 0,
    created_at_ms INTEGER NOT NULL,
    expires_at_ms INTEGER,
    active        INTEGER NOT NULL DEFAULT 1,
    note          TEXT NOT NULL DEFAULT ''
);
```

### 4.3 提醒质量与专注态状态机

```mermaid
stateDiagram-v2
    [*] --> Evaluated: "L2 输出决策 (urgency 1..5)"
    Evaluated --> SilentArchive: "auto_suppressed 或 urgency <= 2 或命中冷却期且未升级"
    Evaluated --> CheckFocus: "urgency >= 3 (含冷却升级穿透)"

    CheckFocus --> ImmediateInterrupt: "urgency == 5 (强紧急无视专注态)"
    CheckFocus --> ImmediateInterrupt: "focus == idle 且 urgency >= 3"
    CheckFocus --> DeferDigestPool: "focus in (deep_work, in_meeting) 且 urgency in (3, 4)"

    DeferDigestPool --> DigestFlush: "切回 idle (force=True) 或超过 max_age_ms"
    DigestFlush --> UserFeedback: "打包推送摘要"
    ImmediateInterrupt --> UserFeedback: "即时触发弹窗/看板提醒"

    UserFeedback --> UpdateMemory: "useful(+权重/清零连续suppress) / snooze / suppress(-权重，连续>=2自动静默)"
    UpdateMemory --> [*]
    SilentArchive --> [*]
```

---

## 5. Intel Arc 130T 16GB 真机基准与 Windows AI PC 工程发现（Sprint 0 已验证）

为验证单槽位抢占模型在真实端侧消费级硬件上的可行性，Sprint 0 已在 **Intel Core Ultra 5 225H + 32GB LPDDR5-8000 + Intel Arc 130T 16GB iGPU** 平台上完成端到端真机实测（对应配置见 [configs/local_ai_pc_225h.yaml](../configs/local_ai_pc_225h.yaml)）。

### 5.1 测试环境与部署规格

- **推理后端**：`llama.cpp b13664`（Vulkan 后端，识别设备 `Vulkan0: Intel(R) Arc(TM) 130T GPU (16GB) (18384 MiB, 17616 MiB free)`）
- **本地模型与启动参数**：`Qwen3-4B-Instruct-2507-Q4_K_M`，参数 `-ngl 99 -fa on -np 1`（严格单槽位并发 `max_concurrency=1`）
- **稳态吞吐基线**：冷启动首字延迟 `1,561 ms`；预热稳态平均 TTFT **`378.3 ms`**，预热稳态平均解码速度 **`21.58 tok/s`**（[configs/replay_sim.yaml](../configs/replay_sim.yaml) 已按 `ttft_ms: 378.0`、`decode_tokens_per_sec: 21.6` 校准）

### 5.2 真机单槽位抢占实测结果

在后台长摘要（`P3_DIGEST`）正在占用唯一推理槽位时突发注入前台交互（`P0_FOREGROUND`）与硬规则紧急决策（`P1_URGENT`）：

| 真机实测指标（Arc 130T `-np 1`） | B2 无抢占 | B3 Cool Breeze 流式抢占 | 实测收益与行为验证 |
| :--- | ---: | ---: | :--- |
| 前台 `P0` 排队等待（Queue Wait） | `10,498.0 ms` | **`3.0 ms`** | **降低 3,499×**（近零等待） |
| 前台 `P0` 首字延迟（TTFT） | `323.0 ms` | **`147.0 ms`** | **快 2.2×** |
| 前台 `P0` 端到端延迟（E2E） | `13,429.0 ms` | **`3,080.0 ms`** | **提速 4.36×** |
| SSE 取消 → 槽位派发耗时 | N/A | **`0.0 ms`** | HTTP SSE 断开瞬间 `llama-server` 立即释放槽位 |
| `P1` 紧急决策结构化输出 | — | **有效 JSON 决策** | `Qwen3-4B` 在 `P1` 车道稳定输出合规 JSON |
| 被抢占 `P3` 后台摘要恢复 | `0` | **`1`（完整恢复）** | 无任务丢失、无 SSE 连接泄漏 |

### 5.3 Windows AI PC 真机工程发现（Engineering Discoveries）

1. **Intel Arc 旧版 Vulkan 驱动 Cooperative Matrix 异常规避（`GGML_VK_DISABLE_COOPMAT=1`）**：  
   在较旧的 Intel Arc 核显驱动（实测版本 **`32.0.101.6554`**）上运行 `llama.cpp` Vulkan 时，Vulkan Cooperative Matrix（`coopmat`）批处理着色器会导致 Prefill 阶段出现数值异常/输出退化。启动 `llama-server` 时注入环境变量 **`GGML_VK_DISABLE_COOPMAT=1`**，即可彻底规避该驱动缺陷，同时保留完整的 FP16 核显加速性能。
2. **Windows 本地回环代理劫持绕过（`trust_env=False`）**：  
   Windows 系统代理环境变量常默认配置 `NO_PROXY=[::1]` 而遗漏 `127.0.0.1` 或 `localhost`，导致 `httpx.AsyncClient` 自动读取系统代理并把发往 `http://127.0.0.1:8080/v1` 的推理与 SSE 取消请求转发至本地代理端口，造成延迟激增或取消阻塞。在 [src/cool_breeze/llm/openai_compat.py](../src/cool_breeze/llm/openai_compat.py) 与 [configs/local_ai_pc_225h.yaml](../configs/local_ai_pc_225h.yaml) 中显式设置 **`trust_env: false`**，强制直连本地回环地址，确保 `0.0 ms` 级 SSE 断流释放槽位。

---

## 6. 回放评测与消融方法论（Sprint 0–1 对比 & Sprint 2 `BreezeBench-v1`）

### 6.1 Sprint 0–1 对比验证模式

在 [scripts/demo_burst_preemption.py](../scripts/demo_burst_preemption.py) 与 [datasets/mini_burst_preemption.jsonl](../datasets/mini_burst_preemption.jsonl)（520 条 12 分钟突发流）上，已通过 `ManualClock` 与 Arc 130T 校准仿真参数（见 [configs/replay_sim.yaml](../configs/replay_sim.yaml)）确定性验证并扩展以下基线配置：
- **`B0_naive`（B0 Naive FIFO）**：无 L0 聚合、无 L1 过滤、无优先级、非抢占单槽位 FIFO 直通推理；
- **`B2_no_preemption`（L0 + Priority, No Preemption）**：开启 L0 与四级优先级队列，关闭流式抢占（消融流式抢占的独立贡献）；
- **`B3_v01_l0_only`（v0.1 内核）**：开启完整 L0 信号聚合与流式协作抢占（无 L1/记忆）；
- **`B3_v02_full_cascade`（Sprint 1 v0.2 全漏斗）**：开启 L0 + L1 四分量 CPU/NPU 语义初筛 + SQLite WAL/FTS5 工作记忆与偏好冷却 + L2 跨源决策与流式抢占。

### 6.2 Sprint 2 `BreezeBench-v1` 五大标准压力场景（S1–S5 · 已落地）

确定性场景生成器位于 [src/cool_breeze/eval/scenarios.py](../src/cool_breeze/eval/scenarios.py)，导出轨迹位于 [datasets/breezebench_v1/](../datasets/breezebench_v1/)，一键评测入口为 [scripts/run_breezebench.py](../scripts/run_breezebench.py)：

1. **S1 高频水群风暴（Burst Noise Filtering）**：滚动 60 秒峰值达 **70 条/分钟** 的突发噪声流下，检验 L0 压缩比与 L1 捞出隐蔽急事的 100% 召回率。
2. **S2 跨源因果升级（Cross-Source Escalation）**：本地构建 + 邮件告警 + 群聊追问多源共享实体串联的 `+1/+2` 跨源因果升级与无关实体隔离能力。
3. **S3 前后台并发抢占（Foreground-Background Preemption）**：`local_max_concurrency=1` 下后台长推理被 `fg_chat` 前台请求（含隐私锁定请求）毫秒级抢占的 P95 延迟与零优先级反转表现。
4. **S4 专注态礼仪与抗骚扰（Focus Etiquette & Cooldown）**：`deep_work` / `in_meeting` 期间 0% 误打断、延后入库与 `IDLE` 原子冲刷、P0 急事穿透及 20 分钟同主题冷却防刷屏。
5. **S5 反馈自适应进化（Feedback Adaptation）**：跨 20 分钟冷却窗口的两个真实 `IDLE` 休止点投递后施加 2 次 `suppress` 反馈，驱动后续高信号噪声机器人事件在 L1 直接 `auto_suppressed`（0 LLM Token）。

### 6.3 Full `BreezeBench-v1` 对比基线与量化指标（已验证）

完整 5 场景 × 6 基线消融报表见 [docs/BREEZEBENCH_V1_REPORT.md](BREEZEBENCH_V1_REPORT.md)：

| 基线代号 | 配置描述 | 阶段状态 |
| :--- | :--- | :--- |
| **B0 Naive Direct** | 无 L0 聚合、无 L1 过滤、FIFO 非抢占单槽位直连 LLM | 已落地（Sprint 0–2） |
| **B1 Fixed-Window Batch** | 固定时间窗口简单拼接（默认 15s），无 L1 语义初筛，无流式抢占 | 已落地（Sprint 2） |
| **B2a Ablation (No Preempt)** | 开启 L0 + L1 + L2 与记忆/冷却，关闭流式抢占（消融抢占独立收益） | 已落地（Sprint 2） |
| **B2b Ablation (No L1)** | 开启 L0 + L2 + 抢占与记忆/冷却，关闭 L1 初筛（消融 L1 独立收益） | 已落地（Sprint 2） |
| **B3 Cool Breeze (Full Local)** | **主推方案**：完整 L0 + L1 + L2 + 流式抢占 + 记忆/反馈闭环（100% 纯本地，单槽位并发） | 已落地（Sprint 2） |
| **B4 Hybrid Spillover（可选拓展）** | 在 B3 基础上启用非敏感负载高水位云端溢流对比，含工作记忆敏感透传与本地槽位分区（严格校验 `privacy_leaked_calls == 0`） | 已落地（Sprint 2） |

**核心量化指标**：提醒 Precision / Recall / F1、专注态误打断率（False Interruption Rate）、延后召回率、`P0`/`GT 急事` 端到端 P50/P95/P99 延迟、L2 调用压缩比与 Token 节省率、云端溢流比与隐私泄漏次数。

---

## 7. 本地零侵入只读采集与双模式实时看板（Sprint 3 Step 1 & 2 · 已落地）

### 7.1 零侵入本地只读适配器与脱敏录制（`src/cool_breeze/adapters/`）

坚持**绝不 Hook 或抓取 QQ/微信客户端、绝不落盘原始窗口标题**的隐私边界：
- **`WindowsFocusAdapter`**（[win_focus.py](../src/cool_breeze/adapters/win_focus.py)）：纯标准库 `ctypes` 调用 Win32 `GetForegroundWindow` / `QueryFullProcessImageNameW` / `GetLastInputInfo`（兼容 32 位 `GetTickCount` 49.7 天回绕），仅在内存中识别会议/敏感标签，落盘仅保留 `focus_state` 与规范化进程类别，并通过迟滞防抖过滤短暂 Alt-Tab 抖动。
- **`WorkspaceWatchAdapter`**（[workspace_watch.py](../src/cool_breeze/adapters/workspace_watch.py)）：`watchdog` 原生事件 + 纯标准库 `os.scandir` 轮询双后端，支持层级 Git 分支切换识别、大目录截断防误判删除、敏感文件名（`.env`/`*secret*`）自动掩码与录制输出目录自动排除。
- **`LocalWebhookAdapter`**（[webhook_ingress.py](../src/cool_breeze/adapters/webhook_ingress.py)）：默认严格绑定 `127.0.0.1` 的零依赖 HTTP JSON 入口，支持常量时间 Token 鉴权与原子批量时间戳越界校验。
- **`TraceAnonymizer` & `TraceRecorder`**（[privacy.py](../src/cool_breeze/adapters/privacy.py)、[recorder.py](../src/cool_breeze/adapters/recorder.py)）：支持中文邻接邮箱/IP/手机号、带引号凭据、嵌套元数据敏感键、非法 URL 与仓库名一致性脱敏，并自动剥离音视频/截图原始二进制载荷（`raw_audio` / `pcm_bytes` / `raw_frame` / `image_bytes` / `screenshot_bytes`）；录制时强制单调递增时间戳、按天/大小轮转与重启断点续写，并在 `stop()` 时基于全量文件序列生成一致的 `summary.json`（保留 `last_session` 增量统计）；同时提供容错 `merge_and_rebase_traces()` 跳过异常中断残留半行并压缩多日空窗归零至 `t=0`。
- **硬件与多模态双模式适配器（v0.4 Step 2）**：
  - **`SystemTelemetryAdapter`**（[system_telemetry.py](../src/cool_breeze/adapters/system_telemetry.py)）：零依赖 Win32 `ctypes` / procfs / 可选 `psutil` 1Hz 采样 CPU、内存与电池，内置死区滞回防抖；
  - **`AudioVoiceAdapter`**（[audio_voice.py](../src/cool_breeze/adapters/audio_voice.py)）：纯 Python RMS dBFS VAD + 可选 CPU `faster-whisper` 语音转写，默认标记 `privacy_sensitive=True`；
  - **`CameraVisionAdapter`**（[camera_vision.py](../src/cool_breeze/adapters/camera_vision.py)）：纯 CPU `160×120` 帧差检测 + `WearableGlassesReplayProbe` 智能眼镜视觉事件回放协议。

### 7.2 双模式看板、Chat 实况接地与统一 CLI（`web/`、`cli.py` & `app.py`）

- **`demo_replay` 模式**（魔搭创空间默认入口 [app.py](../app.py)）：零 GPU 运行 `ScaledClock` + Arc 130T 校准仿真器，支持 S1–S7 与四模态演示流实时播放、P0 Chat 实况接地提问与自然语言实时改规则（附一键撤销与规则抽屉）、现场切换抢占（B3 vs B2a）与 L1（B3 vs B2b）开关，并为每位访客提供 `HttpOnly` Cookie + `X-Cool-Breeze-Session` / WS 令牌双轨跨站 `<iframe>` 隔离会话（`/api/health` 保持无状态探活不占用槽位）。
- **`local_live` 模式 & 统一 `cool-breeze` CLI**（[cli.py](../src/cool_breeze/cli.py)）：提供 `cool-breeze run / replay / bench / dashboard / record / probe` 六大子命令；`local_live` 默认严格绑定 `127.0.0.1` 并实施 WebSocket 同源校验，外部 Agent 桥接方案详见 [INTEGRATION_GUIDE.md](INTEGRATION_GUIDE.md)。

### 7.3 `BreezeBench-v2` 与诚实 Failure Case Analysis（v0.4 Step 3）

在严格保留原版 `S1`–`S5`（`B3` 达成 **Token `-81.8% ≥ 80%`**、`F1 = 1.00`、`FIR = 0.0%`）的前提下，`BreezeBench-v2` 新增 `S6_multimodal_chat_rules`（四模态高频流 + 流中 Chat 动态规则 + `urgency=5` 护栏）与 `S7_adversarial_hard_cases`（零词法重叠口语急事 + 反讽/历史复盘硬负例），自动输出结构化 `FailureCaseRecord` 报表，并通过 [REAL_HARDWARE_V05_REPORT.md](REAL_HARDWARE_V05_REPORT.md) 真机异构四臂实证闭环验证 Intel AI Boost NPU + Arc 130T `Qwen3-4B` 将 `S7` F1 由 `0.44` 翻倍至 `0.89`（完整离线结果见 [BREEZEBENCH_V2_REPORT.md](BREEZEBENCH_V2_REPORT.md)）。

真机本地运行配置模板请参阅 [configs/local_ai_pc_225h.yaml](../configs/local_ai_pc_225h.yaml)。
