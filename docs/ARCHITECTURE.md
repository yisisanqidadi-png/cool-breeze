# Cool Breeze 技术架构文档（Technical Architecture）

本文档阐述 **Cool Breeze**（AIHT2027 课题 5.1：低并发模型下的事件驱动 Personal Agent 框架与高频信号处理）的端到端系统设计、数学模型、并发抢占机制、存储结构与评测方法论。

> **实现边界说明**：本文档同时涵盖 **Sprint 0 v0.1 已落地内核**（`schemas`/`clock`/`bus`/`l0_coalescer`/`priority_queue`/`preemptive_pool`/`sim_provider`/`openai_compat`）与 **Sprint 1–2 Full B3 目标模块**（L1 语义初筛、SQLite 双层记忆与完整 `BreezeBench-v1`），各章节均已明确标注对应阶段。

---

## 1. 标准化数据协议与时间域生命周期（Event Schema & Clock Lifecycle · Sprint 0 已实现）

所有内部子系统（适配器、总线、漏斗、调度器、LLM 后端、记忆库与评测器）均通过 [src/cool_breeze/core/schemas.py](../src/cool_breeze/core/schemas.py) 中冻结的 Pydantic v2 模型进行强类型通信，并依赖 [src/cool_breeze/core/clock.py](../src/cool_breeze/core/clock.py) 的统一毫秒时间协议 `Clock`（支持 `RealClock`、`ScaledClock` 与确定性离散事件时钟 `ManualClock`）。

### 核心对象流转生命周期

1. **`RawEvent`（适配器边界归一化事件）**：  
   由输入适配器产出的不可变事实单元（`frozen=True`），包含 `event_id`、`timestamp_ms`、`source`（`im_group` / `email` / `calendar` / `workspace` / `focus_state` / `fg_chat` / `webhook`）、`channel_id`、`sender`、`content` 及结构化 `metadata`。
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
   默认参数：$W_{\text{idle\_ms}} = 12{,}000\text{ ms}$，$W_{\max\_\text{ms}} = 30{,}000\text{ ms}$，$W_{\max\_\text{events}} = 20$。

### 2.2 L1：轻量语义初筛（Sprint 1 规划 · CPU / Intel AI Boost NPU，5–20ms，0 iGPU 占用）

L1 将在独立的 CPU 或 NPU 上计算 `EventEpisode` 的综合相关性得分 $S_{L1}(E) \in [0, 1]$，避免与 L2 主模型争夺 iGPU 显存与执行队列：

$$
S_{L1}(E) = \text{clip}_{[0,1]}\Big(
w_{\text{lex}} \cdot S_{\text{BM25}}(E)
+ w_{\text{emb}} \cdot S_{\text{cos}}(E, Q_{\text{focus}})
+ w_{\text{mem}} \cdot O_{\text{entity}}(E, \mathcal{M}_{\text{working}})
+ \Delta_{\text{pref}}(E, \mathcal{P}_{\text{user}})
\Big)
$$

其中：
- $S_{\text{BM25}}(E)$：与高优领域词表及近期关注主题的词法匹配度；
- $S_{\text{cos}}(E, Q_{\text{focus}})$：轻量 Embedding（如 ONNX/OpenVINO `bge-small-zh`）与用户当前工作语义向量的余弦相似度；
- $O_{\text{entity}}(E, \mathcal{M}_{\text{working}})$：与 SQLite 短期工作记忆中活跃实体的重合度，用于捞出**不含显式关键词的隐蔽急事**；
- $\Delta_{\text{pref}}(E, \mathcal{P}_{\text{user}}) \in [-0.35, +0.25]$：由用户历史反馈（`useful` 升权、`suppress` 降权）动态维护的偏置。

**计划路由阈值**：
- `fast_tracked == True`：跳过拦截，直接以 `P1_URGENT` 入队；
- $S_{L1}(E) < \tau_{\text{drop}}$（`0.25`）：静默归档（`silent_log`），零 L2 消耗；
- $\tau_{\text{drop}} \le S_{L1}(E) < \tau_{\text{promote}}$（`0.65`）：按 `P3_DIGEST` 延迟摘要车道入队；
- $S_{L1}(E) \ge \tau_{\text{promote}}$：按 `P2_NORMAL`（或跨源升级 `P1_URGENT`）送入 L2。

### 2.3 L2：低并发深度决策器（Intel Arc 130T iGPU，`max_concurrency=1`）

在 Sprint 0 v0.1 中，L2 已通过统一 [LLMProvider](../src/cool_breeze/llm/base.py) 协议接入 [ThrottledSimProvider](../src/cool_breeze/llm/sim_provider.py) 与 [OpenAICompatProvider](../src/cool_breeze/llm/openai_compat.py)，将 `EventEpisode` 转化为结构化 JSON 决策；Sprint 1 将进一步引入跨源 SQLite 记忆检索与完整专注态礼仪门控：
- `urgency == 5`：无论何种专注态，强打断（`interrupt`）；
- `urgency in {3, 4}`：`idle` 时立即 `interrupt`；`deep_work` / `in_meeting` 时路由为 `defer_digest` 延后汇总；
- `urgency <= 2` 或命中冷却指纹：静默归档（`silent_log`）。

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

## 4. SQLite 双层轻量记忆与专注态礼仪（Sprint 1 规划 · SQLite Memory & Etiquette）

记忆与偏好状态将持久化于单一本地数据库 `breeze_memory.db`（开启 `PRAGMA journal_mode=WAL` 与 `FTS5` 全文检索），包含三张核心表：

```sql
-- 1. 短期工作记忆滑窗：支撑跨源因果关联与实体追踪
CREATE TABLE IF NOT EXISTS working_episodes (
    episode_id      TEXT PRIMARY KEY,
    source          TEXT NOT NULL,
    channel_id      TEXT NOT NULL,
    window_end_ms   INTEGER NOT NULL,
    entities_json   TEXT NOT NULL,
    summary         TEXT NOT NULL,
    priority        INTEGER NOT NULL,
    created_at_ms   INTEGER NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS working_episodes_fts
USING fts5(episode_id UNINDEXED, summary, entities_json);

-- 2. 已发提醒历史与冷却指纹表：防刷屏与升级穿透
CREATE TABLE IF NOT EXISTS alert_history (
    fingerprint       TEXT PRIMARY KEY,
    last_episode_id   TEXT NOT NULL,
    last_urgency      INTEGER NOT NULL,
    last_sent_ms      INTEGER NOT NULL,
    cooldown_until_ms INTEGER NOT NULL,
    repeat_count      INTEGER NOT NULL DEFAULT 1
);

-- 3. 用户专注态与显式反馈偏好表：驱动 L1 偏移与提醒礼仪
CREATE TABLE IF NOT EXISTS user_preferences (
    pref_key      TEXT PRIMARY KEY,
    pref_value    TEXT NOT NULL,
    weight_delta  REAL NOT NULL DEFAULT 0.0,
    updated_at_ms INTEGER NOT NULL
);
```

### 提醒质量与专注态状态机

```mermaid
stateDiagram-v2
    [*] --> Evaluated: "L2 输出决策 (urgency 1..5)"
    Evaluated --> SilentArchive: "urgency <= 2 或命中冷却期且未升级"
    Evaluated --> CheckFocus: "urgency >= 3"

    CheckFocus --> ImmediateInterrupt: "urgency == 5 (强紧急无视专注态)"
    CheckFocus --> ImmediateInterrupt: "focus == idle 且 urgency >= 3"
    CheckFocus --> DeferDigestPool: "focus in (deep_work, in_meeting) 且 urgency in (3, 4)"

    DeferDigestPool --> DigestFlush: "切回 idle 或达到最大延后时长"
    DigestFlush --> UserFeedback: "打包推送摘要"
    ImmediateInterrupt --> UserFeedback: "即时触发弹窗/看板提醒"

    UserFeedback --> UpdateMemory: "useful(+权重) / snooze / suppress(-权重)"
    UpdateMemory --> [*]
    SilentArchive --> [*]
```

---

## 5. 回放评测与消融方法论（Sprint 0 对比 & Sprint 2 `BreezeBench-v1`）

### 5.1 Sprint 0 对比验证模式（已落地）

在 [scripts/demo_burst_preemption.py](../scripts/demo_burst_preemption.py) 与 [datasets/mini_burst_preemption.jsonl](../datasets/mini_burst_preemption.jsonl)（520 条 12 分钟突发流）上，已通过 `ManualClock` 确定性验证以下三组配置（配置模板见 [configs/replay_sim.yaml](../configs/replay_sim.yaml)）：
- **`B0 Naive FIFO`**：无 L0 聚合、无优先级、非抢占单槽位 FIFO 直通推理；
- **`Cool Breeze v0.1 (L0 + Priority, No Preemption)`**：开启 L0 与四级优先级队列，关闭流式抢占（消融流式抢占的独立贡献）；
- **`Cool Breeze v0.1 (L0 + Priority + Preemption)`**：开启完整 v0.1 信号聚合与流式协作抢占。

### 5.2 Sprint 2 `BreezeBench-v1` 五大标准压力场景（S1–S5 · 规划）

1. **S1 高频水群风暴（Burst Noise Filtering）**：50–100 条/分钟突发噪声下，检验 L0 压缩比与 L1 捞出隐蔽急事的召回率。
2. **S2 跨源因果升级（Cross-Source Escalation）**：邮件 CI 报错 + 本地构建失败 + 群聊追问 + 10 分钟后日程串联的跨源升级能力。
3. **S3 前后台并发抢占（Foreground-Background Preemption）**：`max_concurrency=1` 下后台大摘要被 `fg_chat` 前台请求秒级抢占的 P95/P99 延迟。
4. **S4 专注态礼仪与抗骚扰（Focus Etiquette & Cooldown）**：`deep_work` / `in_meeting` 期间延后汇总与同主题冷却防刷屏。
5. **S5 反馈自适应进化（Feedback Adaptation）**：连续 `suppress` 某类通知源后自动在 L1 静默拦截。

### 5.3 Full `BreezeBench-v1` 对比基线与量化指标

| 基线代号 | 配置描述 | 阶段状态 |
| :--- | :--- | :--- |
| **B0 Naive Direct** | 无 L0 聚合、无 L1 过滤、FIFO 非抢占单槽位直连 LLM | Sprint 0 已落地 |
| **B1 Fixed-Window Batch** | 固定时间窗口简单拼接，无 L1 语义初筛，无流式抢占 | Sprint 2 规划 |
| **B2 Ablation (No L1 / No Preempt)** | 关闭 L1（及可选关闭抢占），量化各组件边际收益 | v0.1 无抢占消融已落地；含 L1 消融 Sprint 2 |
| **B3 Cool Breeze (Full Local)** | 完整 L0 + L1 + L2 + 流式抢占 + 记忆/反馈闭环（纯本地） | v0.1 内核已落地；Full B3 Sprint 1–2 |
| **B4 Hybrid Spillover（可选拓展）** | 在 B3 基础上启用高水位云端溢出策略对比 | Sprint 2 规划 |

**核心量化指标**：提醒 Precision / Recall / F1、专注态误打断率（False Interruption Rate）、`P0`/`P1` 排队与端到端 P50/P95/P99 延迟、L2 调用压缩比与 Token 节省率。

真机本地运行配置模板请参阅 [configs/local_ai_pc_225h.yaml](../configs/local_ai_pc_225h.yaml)。
