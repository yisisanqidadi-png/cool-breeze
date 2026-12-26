# Cool Breeze

**Calm Intelligence Under High-Frequency Noise**  
*低并发本地模型下的事件驱动 Personal Agent 框架与高频信号处理（ModelScope AIHT2027 Track 5.1）*

[![Version: v0.3.0](https://img.shields.io/badge/Version-v0.3.0-0EA5E9)](pyproject.toml)
[![CI](https://github.com/yisisanqidadi-png/cool-breeze/actions/workflows/ci.yml/badge.svg)](https://github.com/yisisanqidadi-png/cool-breeze/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)
[![Track: AIHT2027 5.1](https://img.shields.io/badge/ModelScope-AIHT2027%20Track%205.1-624AFF)](https://modelscope.cn/)
[![Hardware: Core Ultra 5 225H](https://img.shields.io/badge/AI%20PC-Core%20Ultra%205%20225H%20%7C%20Arc%20130T-0071C5)](https://www.intel.com/)
[![Tests: 227 passed](https://img.shields.io/badge/Tests-227%20passed-22C55E)](tests/)

> **GitHub 仓库**: [https://github.com/yisisanqidadi-png/cool-breeze](https://github.com/yisisanqidadi-png/cool-breeze)  
> **魔搭社区（ModelScope）创空间**: 待上线（直接部署本仓根目录 `Dockerfile` / `app.py` + `requirements.txt` 即可上线零 GPU 交互演示）  
> **AIHT2027 报名材料速查包**: [docs/REGISTRATION_KIT.md](docs/REGISTRATION_KIT.md)

---

## 1. 项目定位与核心价值（Project Positioning）

在消费级 AI PC 上运行本地大模型时，推理槽位极其稀缺（典型仅 **1–2 路并发**、**15–35 tok/s** 吞吐）；与此同时，个人工作流中的异步信号（IM 群聊水群、CI 构建抖动、邮件、日历、桌面专注状态）却具有**高频突发、高噪低信、跨源耦合、前后台争抢**四大痛点。

**Cool Breeze** 如清风拂过高频噪声风暴——用一套统一的 `asyncio` 事件驱动内核同时支撑**双模式价值**：

1. **可复现回放评测模式（Reproducible Replay Benchmark）**：  
   借助确定性虚拟时钟（`ManualClock` 离散事件秒级复现 / `ScaledClock` 倍速回放）、JSONL 事件流回放与限速流式仿真器（`ThrottledSimProvider`），可在无外网/无 GPU 环境下快速完成高频突发抢占与消融复现。
2. **Windows 本地自用闭环模式（Windows Self-Use Closed Loop）**：  
   通过可插拔 `EventSourceAdapter` 与 `NotifierSink`，对接本地文件/Git 监控、Windows 前台专注度感知与本地 OpenAI-Compatible 推理端点（Ollama / llama.cpp Vulkan），并在 Sprint 1–3 逐步完善 FastAPI + WebSocket 实时看板与「有用 / 延后 / 降权」用户反馈闭环。

### 版本演进诚实说明（v0.3.0 · Sprint 0 → Sprint 3 Step 2 均已交付）

- **已完成（Sprint 0 v0.1 + Sprint 1 v0.2 + Sprint 2 v0.3 + Sprint 3 Step 1 & 2）**：  
  - **全漏斗与低并发流式抢占内核（v0.2）**：`EventBus` + `L0Coalescer`（CPU 0-Token 去噪/去重/硬规则快通/滑窗聚合 + L1 隐蔽急事早冲刷）+ `L1Scorer`（`< 1ms` CPU/NPU 零显存争抢四分量语义初筛与隐蔽急事提权，可插拔 `EmbeddingBackend`）+ `MemoryStore`/`WorkingMemory`/`PreferenceEngine`（SQLite WAL + FTS5 CJK 二元分词跨源记忆、隐私传递污点隔离、主题冷却穿透、反馈降权自适应与专注态延后原子冲刷/失败回滚）+ `L2Decider`（尾部保真跨源 Prompt、实体边界锚定多源因果升级、多对象鲁棒 JSON 解析、推理后实时专注态重检）+ `AdaptivePriorityQueue` & `PreemptivePool`（四级优先级 + 流式协作抢占 + 端云本地槽位分区防活锁与优先级反转 + 防饥饿提权 + Token 预算背压与 `shed` 区分）+ `ThrottledSimProvider` / `OpenAICompatProvider`。
  - **多场景全量消融基准 `BreezeBench-v1`（v0.3）**：内置 5 大标准高频压力场景（`S1` 突发水群风暴 70 msgs/min、`S2` 跨源因果升级、`S3` 前后台抢占、`S4` 专注态礼仪与冷却防骚扰、`S5` 投递后闭环反馈自适应）与 6 路统一口径基线（`B0 Naive FIFO`、`B1 Fixed-Window`、`B2a No Preempt`、`B2b No L1`、主推纯本地 **`B3 Cool Breeze`** 及可选端云溢流对照 **`B4 Hybrid Spillover`**），详见 [docs/BREEZEBENCH_V1_REPORT.md](docs/BREEZEBENCH_V1_REPORT.md)。
  - **零侵入本地采集与双模式实时看板（Sprint 3 Step 1 & 2）**：落地纯标准库 Windows Win32 专注态只读适配器（零 IM 抓取、原始标题不落盘）、工作区/Git 监听（`watchdog` + 轮询双后端）、本地回环 Webhook、中文邻接 PII/密钥脱敏与单调 JSONL 录制器（[scripts/record_live_trace.py](scripts/record_live_trace.py)）；以及零外部 CDN 依赖的双模式 FastAPI + WebSocket 实时抢占甘特看板（[app.py](app.py) / [scripts/run_dashboard.py](scripts/run_dashboard.py)），支持公开 `demo_replay` 多访客会话隔离与本地 `local_live` 回环自用。
- **下一阶段冲刺（先 A 后 B）**：  
  1. **方向 A（赛事与技术闭环优先）**：结合本机多日真实脱敏采集语料，扩展可选 `[neural]` 轻量本地 Embedding（OpenVINO Intel AI Boost NPU / ONNX INT8 `bge-small-zh-v1.5`）完成词法 vs 神经 L1 实证消融，并完成魔搭创空间公开部署与终版演示素材收口。  
  2. **方向 B（日常副官体验拓展）**：按需补充 Windows 原生桌面弹窗（`WindowsToastNotifierSink`）与 IMAP 邮箱 / ICS 日历 / RSS 等零风险只读信号源。

---

## 2. 系统架构总览（Architecture Overview）

```mermaid
flowchart TD
    subgraph Sources["多源异步信号输入层 (Pluggable EventSourceAdapters)"]
        direction LR
        S_Replay["回放模式: JSONL Replay (ManualClock / ScaledClock)"]
        S_Live["自用模式: Win32桌面专注态 / Watchdog+Git / 本地Webhook (已实现)"]
        S_FG["前台交互通道: P0 用户实时提问 (fg_chat)"]
    end

    Sources --> Bus["统一异步事件总线 EventBus (asyncio.Queue + RawEvent)"]

    subgraph Funnel["三层渐进式信号漏斗 (L0 -> L1 -> L2 Cascade · v0.2已实现)"]
        L0["L0 确定性预处理与窗口聚合 (CPU / 0 Token)"]
        L1["L1 轻量语义初筛 (CPU<1ms / 可插拔NPU Embedding)"]
        L2["L2 低并发深度决策器 (Arc 130T iGPU: 跨源因果推理与专注态礼仪)"]
    end

    Bus --> L0
    L0 -->|"噪声丢弃 / 纯心跳归档"| Drop["静默归档与指标统计"]
    L0 -->|"紧急硬规则直通 P1"| Sched
    L0 -->|"压缩事件包 EventEpisode"| L1
    L1 -->|"低相关度 / 自动静默过滤"| Drop
    L1 -->|"常规入队或隐蔽急事提权 P1"| Sched
    S_FG -->|"P0 最高优先级直通"| Sched

    subgraph Runtime["低并发流式抢占调度内核 (PreemptivePool)"]
        Sched["四级优先级调度器 (P0前台 > P1紧急 > P2常规 > P3摘要)"]
        Coalesce["队列内动态合并 (支持决策独立性保护) + Token预算背压"]
        Preempt["流式协作抢占控制器 (Task.cancel 立即释放槽位)"]
        Pool["低并发模型池 (max_concurrency=1..2)"]
        Sched --> Coalesce --> Preempt --> Pool
    end

    Pool <--> L2

    subgraph Memory["SQLite WAL/FTS5 双层轻量记忆与偏好层 (v0.2已实现 breeze_memory.db)"]
        WM["短期工作记忆滑窗 (跨源实体关联 + FTS5 CJK二元分词 + 冷却指纹)"]
        PM["用户专注态与偏好记忆 (DeepWork/Meeting/Idle + 延后队列 + 反馈权重)"]
    end

    L1 -.->|"读取关注词与降权偏好"| PM
    L2 <-->|"检索与写入跨源事实"| WM
    L2 <-->|"读取专注态礼仪策略"| PM

    subgraph Outputs["双模式输出与闭环反馈 (Pluggable NotifierSinks)"]
        OutEval["评测与演示: BreezeBench-v1 消融报表 & 创空间回放看板"]
        OutLive["自用控制台: FastAPI+WS实时抢占甘特看板 + 脱敏录制 + 反馈回流 (已实现)"]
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
| **CPU** | **Intel Core Ultra 5 225H**（14 核 14 线程，L3 18MB） | 运行 `asyncio` 事件总线、**L0 毫秒级预处理与滑窗聚合（0 Token）**、**L1 `< 1ms` 语义初筛**、抢占调度器及 **SQLite WAL/FTS5 记忆检索** | [configs/local_ai_pc_225h.yaml](configs/local_ai_pc_225h.yaml) |
| **系统内存** | **32 GB LPDDR5-8000**（高带宽统一内存） | 驻留 4B–8B Q4 量化主模型权重与共享显存缓冲，避免磁盘换页抖动 | — |
| **iGPU** | **Intel Arc 130T 16GB iGPU**（`llama.cpp` Vulkan / Ollama 后端） | 运行 **L2 低并发深度决策主模型**（`Qwen3-4B-Instruct-2507-Q4_K_M`，严格 `max_concurrency: 1` / `-np 1`），实测稳态 `21.58 tok/s` | `provider.base_url: http://127.0.0.1:8080/v1` |
| **NPU** | **Intel AI Boost NPU**（零显存/算力争抢） | 预留可插拔 `EmbeddingBackend` 接口，支持将 **L1 轻量级语义初筛**（`bge-small-zh-v1.5-onnx`）卸载至 NPU，与 iGPU 主模型零争抢并行 | `l1.device: cpu_or_npu` |

### 实测验证结果（Arc 130T 真机实测 + Sprint 1 v0.2 四路校准回放）

#### A. Intel Arc 130T 核显真机单槽位抢占实测（`llama.cpp b13664` Vulkan, `-ngl 99 -fa on -np 1`, `Qwen3-4B-Instruct-2507-Q4_K_M`）

- **识别设备**：`Vulkan0: Intel(R) Arc(TM) 130T GPU (16GB) (18384 MiB, 17616 MiB free)`
- **稳态基线**：冷启动 TTFT `1,561 ms`；预热稳态平均 TTFT **`378.3 ms`**，稳态解码 **`21.58 tok/s`**
- **真机工程提示**：在较旧 Intel Arc 核显驱动（如 `32.0.101.6554`）下启动 `llama-server` 时设置 `GGML_VK_DISABLE_COOPMAT=1`，可规避 Vulkan Cooperative Matrix 批处理着色器导致的 Prefill 数值异常并保留满血 FP16 核显推理。

| 真机实测指标（Arc 130T 单槽位 `-np 1`） | B2 无抢占 | B3 Cool Breeze 流式抢占 | 实测收益 |
| :--- | ---: | ---: | :--- |
| 前台 `P0` 排队等待（Queue Wait） | `10,498.0 ms` | **`3.0 ms`** | **降低 3,499×** |
| 前台 `P0` 首字延迟（TTFT） | `323.0 ms` | **`147.0 ms`** | **快 2.2×** |
| 前台 `P0` 端到端延迟（E2E） | `13,429.0 ms` | **`3,080.0 ms`** | **提速 4.36×** |
| SSE 断开 → `P0` 槽位派发耗时 | N/A | **`0.0 ms`** | `llama-server` 瞬时释放槽位 |
| 被抢占的 `P3` 摘要恢复（无泄漏） | `0` | **`1`（完整恢复）** | 0 丢任务、0 流泄漏 |

- **Sprint 1 v0.2 真机全漏斗闭环实测**（`verify_live_preemption.py --sprint1-only`，真实 `Qwen3-4B-Instruct-2507-Q4_K_M` + SQLite WAL/FTS5）：
  12 条混合事件流 → L0 零 Token 过滤 `6` 条纯噪、L1 过滤 `1` 条闲聊（CPU 平均打分 **`0.390 ms`**，零 iGPU 争抢）；无显式关键词的隐蔽急事（订单回调成功率骤降 61%）经 L1 提权至 `P1_URGENT` 并由真实 `Qwen3-4B` 输出合规 JSON（`u=5, interrupt`，`0` fallback）；`DEEP_WORK` 期间审批邮件输出 `u=3, defer_digest` 落库并在切回 `IDLE` 时自动冲刷（`deferred_flushed=1`）；施加 2 次 `suppress` 反馈后，后续同主题跟进在 L1 直接静默拦截（`post_suppress_calls=0`，`errors=0, leaked=0`）。

#### B. 520 条多源突发迷你回放集四路统一口径对照（Arc 130T 实测速度校准 `TTFT=378ms, 21.6 tok/s`, `concurrency = 1`）

| 指标（[datasets/mini_burst_preemption.jsonl](datasets/mini_burst_preemption.jsonl)） | B0 Naive FIFO | B2 无抢占 | B3-v0.1 (L0) | B3-v0.2 (Full Cascade) | 归因说明 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| L0 去噪 / 去重（0 Token） | `0` | `170 / 62` | `170 / 62` | `170 / 62` | 纯 CPU 毫秒级确定性过滤 |
| L1 语义拦截 / 隐蔽急事提权 | `0 / 0` | `0 / 0` | `0 / 0` | **`72 / 3`** | CPU `< 1ms` 四分量初筛 + 隐蔽急事早冲刷 |
| LLM 启动调用次数 | `514` | `112` | `132` | **`47`** | **`-90.9%`（11.1× 压缩）** |
| 总 Token 消耗（含取消重试） | `99,688` | `24,331` | `28,003` | **`16,107`** | **`-83.8%` vs B0 \| `-42.5%` vs v0.1** |
| 前台 `P0` P95 延迟（8/8 匹配） | `1,168,021.0 ms` | `5,389.0 ms` | `2,689.0 ms` | **`2,689.0 ms`** | **`434.4×` vs B0 \| `2.0×` 纯抢占收益 vs B2** |
| 全量 GT 紧急事件 P95（6/6，0 漏报） | `1,133,686.0 ms` | `19,418.0 ms` | `19,418.0 ms` | **`4,465.0 ms`** | **`253.9×` vs B0 \| `4.3×` vs v0.1**（严格校验 `INTERRUPT` 真阳召回） |
| L2 礼仪路由（打断 / 延后 / 静默） | `—` | `—` | `—` | **`10 / 3 / 20`** | 专注态延后汇总 + 摘要投递冷却入库 |
| 流式协作抢占次数（取消开销） | `0` | `0` | `20` (`3,672` tok) | **`6` (`1,951` tok)** | L1 减负后无效抢占下降 70% |

#### C. `BreezeBench-v1` 五场景 × 六基线全量消融（Sprint 2 已验证 · Arc 130T 校准速度 `concurrency = 1`）

完整 30 组消融数据与分场景拆解见 [docs/BREEZEBENCH_V1_REPORT.md](docs/BREEZEBENCH_V1_REPORT.md)，确定性复现轨迹见 [datasets/breezebench_v1/](datasets/breezebench_v1/)：

| 基线配置（S1–S5 微平均汇总） | LLM 调用 (vs B0) | 总 Token (vs B0) | 急事 P / R / F1 | 专注误打断率 FIR | P0 端到端 P95 | GT 急事 P95 | 抢占次 | 云溢流 / 隐私泄漏 |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: |
| B0 Naive FIFO | `633` | `124,331` | `0.75 / 0.88 / 0.81` | `0.9%` | `590,495.0 ms` | `727,974.0 ms` | `0` | `0.0% / 0` |
| B1 Fixed-Window (15s) | `322 (-49.1%)` | `67,661 (-45.6%)` | `0.75 / 0.88 / 0.81` | `0.9%` | `56,656.0 ms` | `72,808.0 ms` | `0` | `0.0% / 0` |
| B2a Ablation (No Preempt) | `109 (-82.8%)` | `33,383 (-73.2%)` | `1.00 / 1.00 / 1.00` | `0.0%` | `5,817.0 ms` | `7,592.0 ms` | `0` | `0.0% / 0` |
| B2b Ablation (No L1) | `272 (-57.0%)` | `78,722 (-36.7%)` | `0.89 / 1.00 / 0.94` | `0.0%` | `2,651.0 ms` | `44,004.0 ms` | `19` | `0.0% / 0` |
| **B3 Cool Breeze (Full Local)** | **`122 (-80.7%)`** | **`37,476 (-69.9%)`** | **`1.00 / 1.00 / 1.00`** | **`0.0%`** | **`2,651.0 ms`** | **`4,487.0 ms`** | **`13`** | **`0.0% / 0`** |
| B4 Hybrid Spillover (Opt) | `114 (-82.0%)` | `34,687 (-72.1%)` | `1.00 / 1.00 / 1.00` | `0.0%` | `2,651.0 ms` | `4,487.0 ms` | `5` | `9.7% / 0` |

- **核心消融结论**：主推纯本地 **`B3 Cool Breeze`** 相比 `B0` 压缩 **80.7%** LLM 调用、节省 **69.9%** Token，前台 `P0` P95 提速 **222.7×**（相比 `B2a 无抢占` 纯抢占收益 **2.19×**），全量急事 P95 相比 `B2b 无 L1` 快 **9.8×**，5 大场景均实现 **`F1 = 1.00`、`FIR = 0.0%`、100% 延后召回与 0 重复刷屏**；可选端云扩展基线 **`B4 Hybrid Spillover`** 将 9.7% 纯公共高峰负载溢出至云端，同时通过工作记忆传递隐私污点标记与本地槽位分区实现 **0 隐私泄漏**、0 优先级反转且本地并发严格不超过 `1`。

---

## 4. 快速开始（Quickstart）

### 环境要求
- Python `>= 3.11`
- 推荐使用 [`uv`](https://docs.astral.sh/uv/) 进行虚拟环境与依赖管理

### 安装与验证

```bash
# 1. 克隆仓库并安装开发依赖
git clone https://github.com/yisisanqidadi-png/cool-breeze.git
cd cool-breeze
uv sync --extra dev

# 2. 运行全套单元测试与异步抢占/漏斗验证
uv run pytest

# 3. 运行 Sprint 1 v0.2 四路高频突发与全漏斗抢占对比演示
uv run python scripts/demo_burst_preemption.py

# 或通过 CLI 指定数据集 / 回放配置运行对比实验
uv run cool-breeze-demo --dataset datasets/mini_burst_preemption.jsonl --config configs/replay_sim.yaml

# 4. 运行 Sprint 2 `BreezeBench-v1` 五场景 × 六基线全量消融（支持一键导出轨迹与报告）
uv run python scripts/run_breezebench.py --export-datasets datasets/breezebench_v1 --output-md docs/BREEZEBENCH_V1_REPORT.md

# 5. 在真实本地模型（llama.cpp Vulkan / Ollama）上复现单槽位抢占与全漏斗压测
uv run python scripts/verify_live_preemption.py --base-url http://127.0.0.1:8080/v1

# 6. 启动零风险 Windows 本地只读采集与脱敏 JSONL 录制（Sprint 3 Step 1：前台专注态 + 工作区/Git + 可选本地 Webhook）
uv run python scripts/record_live_trace.py --watch . --out-dir data/captures --preview-l0-l1

# 将多日采集的轨迹压缩空窗并归零至 t=0，直接投入离线回放与消融
uv run python scripts/record_live_trace.py --rebase data/captures/capture_YYYYMMDD.jsonl --rebase-out data/captures/rebased.jsonl --max-gap-ms 15000

# 7. 启动双模式实时抢占甘特看板（Sprint 3 Step 2：FastAPI + WebSocket，一套代码兼容创空间与本机真机）
uv sync --extra live
# 7a. 零 GPU 交互回放模式（魔搭创空间 / 本地离线消融演示，访问 http://127.0.0.1:7860/）
uv run python scripts/run_dashboard.py --mode demo_replay --port 7860
# 7b. 本机真机自用模式（直连 Arc 130T Qwen3-4B + Win32 专注态 + 工作区监听，默认严格绑定 127.0.0.1）
uv run python scripts/run_dashboard.py --mode local_live --base-url http://127.0.0.1:8080/v1 --watch . --record
```

如需连接本地 `llama.cpp` Vulkan / Ollama 端点（默认 `http://127.0.0.1:8080/v1`），请参考 [configs/local_ai_pc_225h.yaml](configs/local_ai_pc_225h.yaml)；确定性离线回放仿真配置位于 [configs/replay_sim.yaml](configs/replay_sim.yaml)，Sprint 0 迷你回放验证集位于 [datasets/mini_burst_preemption.jsonl](datasets/mini_burst_preemption.jsonl)。

---

## 5. 仓库结构（Repository Layout）

```text
cool-breeze/
├── LICENSE                          # Apache License 2.0 开源协议
├── .github/workflows/ci.yml         # GitHub Actions 自动化 Lint + Pytest (3.11/3.12)
├── Dockerfile                       # 魔搭创空间 / 容器化一键部署镜像配置
├── pyproject.toml                   # uv / ruff / pytest 项目配置 (v0.3.0)
├── requirements.txt                 # 魔搭创空间一键部署依赖清单
├── app.py                           # 魔搭创空间一键部署 ASGI 入口（默认安全 demo_replay）
├── README.md                        # 中英双语开源说明与快速上手
├── docs/
│   ├── ARCHITECTURE.md              # 详细架构、漏斗公式、抢占时序与评测方法论
│   ├── BREEZEBENCH_V1_REPORT.md     # BreezeBench-v1 五场景 × 六基线全量消融报告
│   └── REGISTRATION_KIT.md          # ModelScope AIHT2027 参赛报名与项目简介速查包
├── configs/
│   ├── local_ai_pc_225h.yaml        # Intel Core Ultra 5 225H + Arc 130T Vulkan 配置
│   └── replay_sim.yaml              # 确定性离散回放仿真配置
├── datasets/
│   ├── mini_burst_preemption.jsonl  # Sprint 0/1 520 条高频突发与前后台抢占迷你验证集
│   └── breezebench_v1/              # Sprint 2 S1-S5 标准压力场景 JSONL 轨迹与反馈边车
├── scripts/
│   ├── demo_burst_preemption.py     # Sprint 1 v0.2 四路对比演示脚本
│   ├── run_breezebench.py           # Sprint 2 BreezeBench-v1 五场景全量消融 CLI
│   ├── record_live_trace.py         # Sprint 3 Step 1 本地只读信号采集、脱敏录制与轨迹归零 CLI
│   ├── run_dashboard.py             # Sprint 3 Step 2 双模式实时抢占甘特看板 CLI
│   └── verify_live_preemption.py    # Arc 130T / Ollama 真机单槽位抢占与联调压测脚本
├── src/cool_breeze/
│   ├── core/                        # schemas.py, memory_types.py, clock.py, bus.py, runtime.py
│   ├── funnel/                      # l0_coalescer.py, l1_scorer.py, l2_decider.py (v0.2已实现)
│   ├── scheduler/                   # priority_queue.py, preemptive_pool.py
│   ├── memory/                      # store.py, working_memory.py, preference.py (SQLite WAL+FTS5)
│   ├── llm/                         # base.py, openai_compat.py, sim_provider.py
│   ├── eval/                        # BreezeBench-v1 评测指标、场景生成、基线与报告导出 (v0.3已实现)
│   ├── adapters/                    # 只读本地适配器（Win32 专注态、工作区/Git、本地 Webhook、脱敏录制器）
│   └── web/                         # FastAPI + WebSocket 双模式实时抢占甘特看板（多访客会话隔离 · 已实现）
└── tests/                           # 全套单元、抢占、记忆、BreezeBench、适配器与看板回归测试 (227 passed)
```

---

## 6. 研发路线图（Roadmap: Sprint 0 – Sprint 3）

| 阶段 | 时间窗口 | 核心里程碑 |
| :--- | :--- | :--- |
| **Sprint 0（立项原型 · 已完成）** | 2026/12/23 – 2027/01/10 | 冻结 Pydantic 核心契约与 Clock 抽象；打通 `EventBus` + `L0Coalescer` + `PreemptivePool` 流式抢占；完成 `ThrottledSimProvider` / `OpenAICompatProvider` 与 520 条 `mini_burst_preemption.jsonl` 三路对比 Demo |
| **Sprint 1（异构漏斗与记忆 · 已完成）** | 2027/01/11 – 2027/02/05 | 落地 L1 四分量 CPU/NPU 轻量语义初筛、SQLite WAL/FTS5 双层记忆与反馈降权、L2 跨源决策与专注态延后回滚机制、四路 Arc 130T 校准回放验证与全套 P1 加固回归测试 |
| **Sprint 2（基准与消融评测 · 已完成）** | 2027/02/06 – 2027/02/22 | 构建并开源 5 场景回放基准 **`BreezeBench-v1`**（`S1`–`S5` + 反馈边车），完成 `B0`/`B1`/`B2a`/`B2b`/`B3`/`B4` 全量消融、隐私传递污点隔离与 215 项回归测试 |
| **Sprint 3 Step 1（自用只读采集 · 已完成）** | 2027/02/23 | 落地纯标准库 Windows 前台专注度只读适配器（零 IM 抓取、原始标题不落盘）、工作区/Git 监控（`watchdog` + 轮询双后端）、本地回环 Webhook 接入、PII/密钥脱敏与单调 JSONL 录制/归零流水线（`record_live_trace.py`） |
| **Sprint 3 Step 2（双模式实时看板 · 已完成）** | 2027/02/25 | 交付零外部 CDN 依赖的 FastAPI + WebSocket 实时抢占甘特看板（[app.py](app.py) / [run_dashboard.py](scripts/run_dashboard.py)）：实时单槽位抢占甘特图、L0/L1/L2 漏斗遥测、P0 对话插队抢占、专注态延后冲刷与「有用/稍后/降权」闭环反馈，支持 `demo_replay`（多访客会话隔离、创空间直出）与 `local_live`（默认严格绑定回环、SQLite 重启回填）双模式 |
| **2B-Lite & 终版交付（NPU 消融与创空间发布 · 下一站）** | 2027/02/26 – 2027/03 上旬 | 待积累多日真实脱敏轨迹后，落地可选 `[neural]` OpenVINO Intel AI Boost NPU / ONNX INT8 `bge-small-zh-v1.5` 完成词法 vs 神经 L1 实证消融，并完成魔搭创空间上线与 GitHub 双向终版开源 |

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
