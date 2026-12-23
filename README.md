# Cool Breeze

**Calm Intelligence Under High-Frequency Noise**  
*低并发本地模型下的事件驱动 Personal Agent 框架与高频信号处理（ModelScope AIHT2027 Track 5.1）*

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-green.svg)](https://opensource.org/licenses/Apache-2.0)
[![Track: AIHT2027 5.1](https://img.shields.io/badge/ModelScope-AIHT2027%20Track%205.1-624AFF)](https://modelscope.cn/)
[![Hardware: Core Ultra 5 225H](https://img.shields.io/badge/AI%20PC-Core%20Ultra%205%20225H%20%7C%20Arc%20130T-0071C5)](https://www.intel.com/)

> **GitHub 仓库**: `https://github.com/<your-org>/cool-breeze`（占位链接，将在立项同步时更新）  
> **魔搭社区（ModelScope）镜像 / 创空间**: `https://modelscope.cn/studios/<your-org>/cool-breeze`（占位链接，与 GitHub 双向互链）

---

## 1. 项目定位与核心价值（Project Positioning）

在消费级 AI PC 上运行本地大模型时，推理槽位极其稀缺（典型仅 **1–2 路并发**、**15–35 tok/s** 吞吐）；与此同时，个人工作流中的异步信号（IM 群聊水群、CI 构建抖动、邮件、日历、桌面专注状态）却具有**高频突发、高噪低信、跨源耦合、前后台争抢**四大痛点。

**Cool Breeze** 如清风拂过高频噪声风暴——用一套统一的 `asyncio` 事件驱动内核同时支撑**双模式价值**：

1. **可复现回放评测模式（Reproducible Replay Benchmark）**：  
   借助确定性虚拟时钟（`ManualClock` 离散事件秒级复现 / `ScaledClock` 倍速回放）、JSONL 事件流回放与限速流式仿真器（`ThrottledSimProvider`），可在无外网/无 GPU 环境下快速完成高频突发抢占与消融复现。
2. **Windows 本地自用闭环模式（Windows Self-Use Closed Loop）**：  
   通过可插拔 `EventSourceAdapter` 与 `NotifierSink`，对接本地文件/Git 监控、Windows 前台专注度感知与本地 OpenAI-Compatible 推理端点（Ollama / llama.cpp Vulkan），并在 Sprint 1–3 逐步完善 FastAPI + WebSocket 实时看板与「有用 / 延后 / 降权」用户反馈闭环。

### 版本演进诚实说明（Sprint 0 v0.1 原型 vs Sprint 1–2 Full B3 目标）

- **当前已实现（Sprint 0 v0.1 Prototype）**：  
  `EventBus` + `L0Coalescer`（CPU 0-Token 去噪/去重/硬规则快通/滑窗聚合）+ `AdaptivePriorityQueue` & `PreemptivePool`（四级优先级 + 流式协作抢占 + 防饥饿提权 + 队列内合并 + Token 预算背压）+ `ThrottledSimProvider` / `OpenAICompatProvider`。可在 [scripts/demo_burst_preemption.py](scripts/demo_burst_preemption.py) 中运行 **`B0 Naive FIFO`**、**`Cool Breeze v0.1 [L0 + Priority, No Preemption]`** 与 **`Cool Breeze v0.1 [L0 + Priority + Preemption]`** 的可复现对比。
- **后续里程碑（Sprint 1–2 Full B3 Target）**：  
  在 v0.1 内核基础上补齐 **L1 CPU/NPU 轻量语义初筛**、**SQLite WAL/FTS5 双层工作与偏好记忆**、**用户反馈降权自适应闭环**以及完整的 5 场景回放基准 **`BreezeBench-v1`**。

---

## 2. 系统架构总览（Architecture Overview）

```mermaid
flowchart TD
    subgraph Sources["多源异步信号输入层 (Pluggable EventSourceAdapters)"]
        direction LR
        S_Replay["回放模式: JSONL Replay (ManualClock / ScaledClock)"]
        S_Live["自用模式: Watchdog文件监控 / 桌面专注态 / Webhook与邮件 (Sprint 1-3)"]
        S_FG["前台交互通道: P0 用户实时提问 (fg_chat)"]
    end

    Sources --> Bus["统一异步事件总线 EventBus (asyncio.Queue + RawEvent)"]

    subgraph Funnel["三层渐进式信号漏斗 (L0 -> L1 -> L2 Cascade)"]
        L0["L0 确定性预处理与窗口聚合 (v0.1已实现: CPU / 0 Token)"]
        L1["L1 轻量语义初筛 (Sprint 1规划: CPU或NPU Embedding+BM25)"]
        L2["L2 低并发深度决策器 (Arc 130T iGPU: 跨源因果推理与提醒生成)"]
    end

    Bus --> L0
    L0 -->|"噪声丢弃 / 纯心跳归档"| Drop["静默归档与指标统计"]
    L0 -->|"紧急硬规则直通 P1"| Sched
    L0 -->|"压缩事件包 EventEpisode"| L1
    L1 -->|"低相关度长尾过滤"| Drop
    L1 -->|"高价值或边界不确定 Episode"| Sched
    S_FG -->|"P0 最高优先级直通"| Sched

    subgraph Runtime["低并发流式抢占调度内核 (v0.1已实现 PreemptivePool)"]
        Sched["四级优先级调度器 (P0前台 > P1紧急 > P2常规 > P3摘要)"]
        Coalesce["队列内动态合并 (In-Queue Coalescing) + Token预算背压"]
        Preempt["流式协作抢占控制器 (Task.cancel 立即释放槽位)"]
        Pool["低并发模型池 (max_concurrency=1..2)"]
        Sched --> Coalesce --> Preempt --> Pool
    end

    Pool <--> L2

    subgraph Memory["SQLite 双层轻量记忆与偏好层 (Sprint 1规划 breeze_memory.db)"]
        WM["短期工作记忆滑窗 (跨源实体关联 + 冷却指纹)"]
        PM["用户专注态与偏好记忆 (DeepWork/Meeting/Idle + 反馈权重)"]
    end

    L1 -.->|"读取关注词与降权偏好"| PM
    L2 <-->|"检索与写入跨源事实"| WM
    L2 <-->|"读取专注态礼仪策略"| PM

    subgraph Outputs["双模式输出与闭环反馈 (Pluggable NotifierSinks)"]
        OutEval["评测模式: 指标统计与延迟甘特遥测 (SlotEvent)"]
        OutLive["自用模式: FastAPI看板 + Windows通知 + 用户反馈回流 (Sprint 3规划)"]
    end

    L2 -->|"interrupt / defer_digest / silent_log"| Outputs
    OutLive -->|"有用 / 稍后 / 降权"| PM
```

详细数学建模、状态机与协议细节请参阅 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

---

## 3. 参考 AI PC 硬件画像（Reference AI PC Hardware Profile）

Cool Breeze 针对主流消费级 AI PC 的**端侧异构零争抢**协同而设计，使 L1 初筛与 L2 主模型推理彻底解耦：

| 硬件组件 | 参考配置（实测目标平台） | Cool Breeze 职责分配 | 配置文件参考 |
| :--- | :--- | :--- | :--- |
| **CPU** | **Intel Core Ultra 5 225H**（14 核 14 线程，L3 18MB） | 运行 `asyncio` 事件总线、**L0 毫秒级预处理与滑窗聚合（0 Token）**、抢占调度器及 SQLite FTS5 记忆检索（Sprint 1） | [configs/local_ai_pc_225h.yaml](configs/local_ai_pc_225h.yaml) |
| **系统内存** | **32 GB LPDDR5-8000**（高带宽统一内存） | 驻留 4B–8B Q4 量化主模型权重与共享显存缓冲，避免磁盘换页抖动 | — |
| **iGPU** | **Intel Arc 130T 16GB iGPU**（Vulkan / Ollama 后端） | 运行 **L2 低并发深度决策主模型**（如 `qwen3:4b`，严格 `max_concurrency: 1`），专注高价值跨源推理与前台响应 | `l2.model: qwen3:4b` |
| **NPU** | **Intel AI Boost NPU**（零显存/算力争抢） | 承载 **L1 轻量级语义初筛打分器**（`cpu_or_npu`，Sprint 1 规划），与 iGPU 主模型并行执行，不占用唯一 L2 槽位 | `l1.device: cpu_or_npu` |

---

## 4. 快速开始（Quickstart）

### 环境要求
- Python `>= 3.11`
- 推荐使用 [`uv`](https://docs.astral.sh/uv/) 进行虚拟环境与依赖管理

### 安装与验证

```bash
# 1. 克隆仓库并安装开发依赖
git clone https://github.com/<your-org>/cool-breeze.git
cd cool-breeze
uv sync --extra dev

# 2. 运行全套单元测试与异步抢占/漏斗验证
uv run pytest

# 3. 运行 Sprint 0 高频突发与低并发流式抢占演示
uv run python scripts/demo_burst_preemption.py

# 或通过 CLI 指定数据集 / 回放配置运行对比实验
uv run cool-breeze-demo --dataset datasets/mini_burst_preemption.jsonl --config configs/replay_sim.yaml
```

如需连接本地 Ollama / llama.cpp Vulkan 端点（默认 `http://127.0.0.1:11434/v1`），请参考 [configs/local_ai_pc_225h.yaml](configs/local_ai_pc_225h.yaml)；确定性离线回放仿真配置位于 [configs/replay_sim.yaml](configs/replay_sim.yaml)，Sprint 0 迷你回放验证集位于 [datasets/mini_burst_preemption.jsonl](datasets/mini_burst_preemption.jsonl)。

---

## 5. 仓库结构（Repository Layout）

```text
cool-breeze/
├── pyproject.toml                   # uv / ruff / pytest 项目配置
├── README.md                        # 中英双语开源说明与快速上手
├── docs/
│   └── ARCHITECTURE.md              # 详细架构、漏斗公式、抢占时序与评测方法论
├── configs/
│   ├── local_ai_pc_225h.yaml        # Intel Core Ultra 5 225H + Arc 130T Vulkan 配置
│   └── replay_sim.yaml              # 确定性离散回放仿真配置
├── datasets/
│   └── mini_burst_preemption.jsonl  # Sprint 0 520 条高频突发与前后台抢占迷你验证集
├── scripts/
│   └── demo_burst_preemption.py     # Sprint 0 直观演示对比脚本
├── src/cool_breeze/
│   ├── core/                        # schemas.py, clock.py, bus.py, runtime.py
│   ├── funnel/                      # l0_coalescer.py (v0.1); l1_scorer.py, l2_decider.py (Sprint 1)
│   ├── scheduler/                   # priority_queue.py, preemptive_pool.py
│   ├── memory/                      # SQLite 双层工作与偏好记忆 (Sprint 1)
│   ├── llm/                         # base.py, openai_compat.py, sim_provider.py
│   ├── adapters/                    # 自用外部信号源与通知适配器 (Sprint 1-3)
│   ├── eval/                        # BreezeBench-v1 评测与基线对比 (Sprint 2)
│   └── web/                         # FastAPI + WebSocket 可观测看板 (Sprint 3)
└── tests/                           # 单元测试与竞态/抢占测试
```

---

## 6. 研发路线图（Roadmap: Sprint 0 – Sprint 3）

| 阶段 | 时间窗口 | 核心里程碑 |
| :--- | :--- | :--- |
| **Sprint 0（立项原型 · 已完成）** | 2026/12/23 – 2027/01/10 | 冻结 Pydantic 核心契约与 Clock 抽象；打通 `EventBus` + `L0Coalescer` + `PreemptivePool` 流式抢占；完成 `ThrottledSimProvider` / `OpenAICompatProvider` 与 520 条 `mini_burst_preemption.jsonl` 三路对比 Demo |
| **Sprint 1（异构漏斗与记忆）** | 2027/01/11 – 2027/02/05 | 落地 L1 CPU/NPU 轻量语义初筛、SQLite WAL/FTS5 双层记忆与反馈降权、L2 跨源决策引擎，以及 Intel Arc 130T 真机 Vulkan/Ollama 联调 |
| **Sprint 2（基准与消融评测）** | 2027/02/06 – 2027/02/22 | 构建并开源 5 场景回放基准 **`BreezeBench-v1`**，完成 `B0`–`B3`（及端云溢出 `B4`）全量消融与真机实测报告 |
| **Sprint 3（自用闭环与交付）** | 2027/02/23 – 2027/03 上旬 | 交付 FastAPI + WebSocket 实时抢占甘特看板、Windows 原生通知闭环与多源实战演示，完成 GitHub 与魔搭双向终版开源 |

---

## 7. 开放协作与组队招募（Open Collaboration / AIHT2027 Team Pool）

本项目核心调度与信号漏斗已按**严格解耦接口**设计，欢迎 AIHT2027 参赛同学或开源贡献者认领独立可插拔模块：

- **`web/` 可观测实时看板模块**：基于 FastAPI + WebSocket 消费 `SlotEvent` 遥测流与 `DecisionRecord`，构建低并发抢占甘特图、信号漏斗压缩比仪表盘与一键反馈面板。
- **`eval/` `BreezeBench-v1` 基准与可视化模块**：扩展 5 大高频压力场景生成器、多基线消融报表导出及跨源因果评测指标脚本。
- **`adapters/` 自用信号源适配器**：新增邮件（IMAP）、RSS、飞书/钉钉 Webhook、IDE/Git 状态监听等只读接入器。

欢迎通过 GitHub Issue / PR 或魔搭社区讨论区联系交流！

---

## License

Apache License 2.0
