# Cool Breeze

**Calm Intelligence Under High-Frequency Noise**  
*低并发本地模型下的事件驱动 Personal Agent 框架与高频信号处理（ModelScope AIHT2027 Track 5.1）*

[![Version: v0.5.2](https://img.shields.io/badge/Version-v0.5.2-0EA5E9)](pyproject.toml)
[![CI](https://github.com/yisisanqidadi-png/cool-breeze/actions/workflows/ci.yml/badge.svg)](https://github.com/yisisanqidadi-png/cool-breeze/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)
[![Track: AIHT2027 5.1](https://img.shields.io/badge/ModelScope-AIHT2027%20Track%205.1-624AFF)](https://modelscope.cn/)
[![Hardware: Core Ultra 5 225H](https://img.shields.io/badge/AI%20PC-Core%20Ultra%205%20225H%20%7C%20Arc%20130T%20%2B%20NPU-0071C5)](https://www.intel.com/)
[![Tests: 353 passed](https://img.shields.io/badge/Tests-353%20passed-22C55E)](tests/)
[![ModelScope Studio](https://img.shields.io/badge/ModelScope-Live%20Studio-624AFF)](https://modelscope.cn/studios/star1794/Coolbrezze)

> **GitHub 仓库**: [https://github.com/yisisanqidadi-png/cool-breeze](https://github.com/yisisanqidadi-png/cool-breeze)  
> **魔搭社区（ModelScope）在线创空间**: [https://modelscope.cn/studios/star1794/Coolbrezze](https://modelscope.cn/studios/star1794/Coolbrezze)（Docker 原生零 GPU 实时抢占甘特看板 · 默认零费用仿真 + 可选魔搭免费 `API-Inference` 真 Qwen 开关 · 支持 `S1`–`S7` + 四模态 + Chat 动态规则）  
> **1 页开题 Proposal**: [docs/PROPOSAL_AIHT2027_5_1.md](docs/PROPOSAL_AIHT2027_5_1.md) · **3 分钟演示脚本**: [docs/DEMO_VIDEO_SCRIPT.md](docs/DEMO_VIDEO_SCRIPT.md) · **MCP & Linger 桥接**: [docs/INTEGRATION_GUIDE.md](docs/INTEGRATION_GUIDE.md)  
> **实机与基准报告**: [BreezeBench-v1 (S1–S5)](docs/BREEZEBENCH_V1_REPORT.md) · [BreezeBench-v2 (S1–S7 + NPU 消融 + 两日真实轨迹)](docs/BREEZEBENCH_V2_REPORT.md) · [v0.5 NPU+Arc 130T 异构真机 S7 实证](docs/REAL_HARDWARE_V05_REPORT.md)  
> **AIHT2027 报名材料速查包**: [docs/REGISTRATION_KIT.md](docs/REGISTRATION_KIT.md) · **v0.4 规范**: [docs/V04_SPEC.md](docs/V04_SPEC.md)

---

## 1. 项目定位与核心价值（Project Positioning）

在消费级 AI PC 上运行本地大模型时，推理槽位极其稀缺（典型仅 **1–2 路并发**、**15–35 tok/s** 吞吐）；与此同时，个人工作流中的多模态异步信号（IM 群聊水群、CI 构建抖动、邮件、日历、桌面专注态、设备遥测、环境语音与穿戴视觉）却具有**高频突发、高噪低信、跨源耦合、前后台争抢**四大痛点。

**Cool Breeze** 如清风拂过高频噪声风暴——用一套统一的 `asyncio` 事件驱动内核同时支撑**双模式价值**：

1. **可复现回放评测模式（Reproducible Replay Benchmark）**：  
   借助确定性虚拟时钟（`ManualClock` 离散事件秒级复现 / `ScaledClock` 倍速回放）、多模态 JSONL 事件流与限速流式仿真器（`ThrottledSimProvider`），可在无外网/无 GPU 环境下完整复现高噪突发、前后台抢占、Chat 动态规则定制与失败案例分析。
2. **Windows 本地自用与外部 Agent 护盾模式（Windows Self-Use & External Bridge）**：  
   通过统一 `cool-breeze` CLI、可插拔四模态只读适配器、Chat 自然语言动态规则引擎、双模式 FastAPI/WebSocket 实时甘特看板与本地 Webhook 桥接，既可独立本地自用，也可零侵入前置服务于外部 Personal Agent（如 Simplex AI Linger）。

### `v0.5.2` 核心能力矩阵（对齐 AIHT2027 Track 5.1 全部验收项 + 异构真机实证 + MCP 桥接 + 创空间可选真 Qwen）

- **低并发全漏斗与流式协作抢占内核**：`EventBus` → `L0Coalescer`（0-Token 去噪/去重/硬规则快通 + **专注态自适应长滑窗 `20s/38s`**）→ `L1Scorer`（`< 1ms` CPU/NPU 零显存争抢四分量语义初筛 + **`2B-Lite` 实机已验证 `[neural]` OpenVINO Intel AI Boost NPU `4.4–6.0ms` → ONNX CPU INT8 `1.9ms` → 词法三层降级后端**）→ `L2Decider`（紧凑跨源记忆注入、实体边界因果升级、防跨源记忆污染、专注态礼仪与冷却防刷屏）→ `PreemptivePool`（`P0 > P1 > P2 > P3` 实时流式取消抢占、防饥饿提权与 Token 预算背压）。
- **Chat 自然语言动态规则定制与标准化 MCP 桥接（`cool-breeze mcp`）**：P0 对话实时接地当前专注态、活跃规则、近期工作记忆与延后队列；双轨解析自然语言指令持久化至 SQLite `dynamic_rules` 即刻生效于 L0/L1，支持一键撤销与 **`urgency=5` 安全护栏**；内置零额外依赖 **MCP JSON-RPC 2.0 `stdio` 服务端**（5 Tools + 2 Resources），让 Linger / Claude Desktop / Codex / Antigravity 零胶水直连。
- **四模态双模式适配器与严格隐私守卫**：覆盖 **① 办公文本与工作区/Git**（IM/邮件/日历/Watchdog/Win32 专注态）、**② 宿主机设备遥测**（`device_telemetry`，零依赖 Win32 `ctypes`/procfs 1Hz 死区采样）、**③ 环境语音 VAD/可选 CPU ASR**（`audio_voice`）、**④ 桌面摄像头帧差与智能眼镜视觉协议**（`camera_vision`）；全部支持真机与回放双模式，绝不 Hook QQ/微信，绝不落盘原始音视频帧或原始窗口标题。
- **`BreezeBench-v1 / v2` 与 Core Ultra 5 225H（NPU + Arc 130T）异构真机实证**：
  - 原版未改动的 `BreezeBench-v1`（`S1`–`S5`）达成 **`B3` Token 节省 `-81.8%`（≥ 80% 硬指标）**、调用压缩 **`-85.0%`**、`F1 = 1.00`、`FIR = 0.0%`；
  - 扩展 `BreezeBench-v2`（全 7 场景 `S1`–`S7`）达成 **Token `-84.0%`**；启用真机 **Intel AI Boost NPU (`bge-small-zh-v1.5`)** 将 S7 零词法重叠口语急事 L1 漏报由 **`2 → 0`（L1 急事召回 100%）** 且保持 **0% Arc 130T iGPU 显存争抢**；
  - 真机异构四臂实证（[REAL_HARDWARE_V05_REPORT.md](docs/REAL_HARDWARE_V05_REPORT.md)）：`Intel AI Boost NPU (6.0ms)` + `Arc 130T Qwen3-4B (TTFT 406ms)` 将 `S7` 对抗集急事 **`F1` 从 `0.44` 翻倍提升至 `0.89`**（`Precision = 1.00`, `FP 2 → 0`, `FN 3 → 1`, 动作准确率 `91.7%`, `0` 噪声穿透）；
  - 在 825 条本机真实两日桌面采集轨迹上，`B3` 将 `272` 次日常文件变动引发的 `59,237` 无效 Token 降至 **`0`（`-100.0%`）**，`161` 次 `deep_work` 期间 **`0` 误打断**。

---

## 2. 系统架构总览（Architecture Overview）

```mermaid
flowchart TD
    subgraph Sources["四模态异步信号输入层 (Pluggable Dual-Mode Adapters)"]
        direction LR
        S_Text["办公文本与桌面态: Win32专注态 / Watchdog+Git / Webhook"]
        S_HW["硬件与外设模态: Device Telemetry (1Hz) / Audio VAD+ASR / Camera & Smart Glasses"]
        S_FG["前台交互通道: P0 Chat 实时提问 & 自然语言动态规则指令 (fg_chat)"]
    end

    Sources --> Bus["统一异步事件总线 EventBus (asyncio.Queue + RawEvent)"]

    subgraph Funnel["三层渐进式信号漏斗 (L0 -> L1 -> L2 Cascade · v0.4)"]
        L0["L0 确定性预处理 + 专注态自适应滑窗 (CPU / 0 Token)"]
        L1["L1 轻量语义初筛 (默认词法<1ms / 可选 2B-Lite OpenVINO NPU -> ONNX CPU)"]
        L2["L2 紧凑跨源深度决策器 (Arc 130T iGPU: 因果升级与专注态礼仪)"]
    end

    Bus --> L0
    L0 -->|"噪声 / 去重 / 动态规则静默"| Drop["静默归档与指标统计"]
    L0 -->|"硬规则 / VIP / urgency=5 护栏快通 P1"| Sched
    L0 -->|"EventEpisode"| L1
    L1 -->|"低分 / 自动静默 / 规则静音"| Drop
    L1 -->|"常规入队或隐蔽急事提权 P1"| Sched
    S_FG -->|"P0 实况接地直通 + 双轨规则热更新"| Sched

    subgraph Runtime["低并发流式抢占调度内核 (PreemptivePool)"]
        Sched["四级优先级调度器 (P0 > P1 > P2 > P3)"]
        Coalesce["队列合并 + SlidingTokenBudget 背压"]
        Preempt["流式协作抢占 (Task.cancel 瞬时释放单槽位)"]
        Pool["低并发模型池 (max_concurrency=1..2)"]
        Sched --> Coalesce --> Preempt --> Pool
    end

    Pool <--> L2

    subgraph Memory["SQLite WAL/FTS5 三表记忆与规则持久化 (breeze_memory.db)"]
        WM["WorkingMemory (跨源实体 + FTS5 CJK二元分词 + 冷却指纹 + 隐私污点)"]
        PM["PreferenceEngine (专注态延后队列 + 反馈权重/自动静默)"]
        DR["DynamicRuleStore (Chat 自然语言规则 + TTL + 一键撤销)"]
    end

    DR -.->|"即刻生效于 L0/L1"| L0
    DR -.->|"即刻生效于 L0/L1"| L1
    L1 -.->|"读取偏好与跨源命中"| PM
    L2 <-->|"检索与写入跨源事实"| WM
    L2 <-->|"读取专注态礼仪策略"| PM

    subgraph Outputs["统一 CLI · 双模式看板 · 外部 Agent 桥接"]
        OutCLI["cool-breeze CLI (run / replay / bench / dashboard / record / probe)"]
        OutWeb["FastAPI+WS 双模式抢占甘特看板 (demo_replay 创空间 / local_live 自用)"]
        OutBridge["外部 Agent 桥接 (Linger / Webhook Ingress / WS Egress)"]
    end

    L2 -->|"interrupt / defer_digest / silent_log"| Outputs
    OutWeb -->|"Chat 改规则 / 有用·稍后·降权反馈"| Memory
```

详细数学建模、状态机、SQLite Schema 与协议细节请参阅 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

---

## 3. 参考 AI PC 硬件画像与实测结果（Hardware & Benchmarks）

| 硬件组件 | 参考配置（实测目标平台） | Cool Breeze 职责分配 | 配置文件参考 |
| :--- | :--- | :--- | :--- |
| **CPU** | **Intel Core Ultra 5 225H**（14C/14T） | `EventBus`、**L0 0-Token 聚合**、**L1 `<1ms` 词法 / ONNX CPU INT8 兜底**、抢占调度器、**SQLite WAL+FTS5**、零依赖 Win32 遥测与帧差/VAD | [configs/local_ai_pc_225h.yaml](configs/local_ai_pc_225h.yaml) |
| **系统内存** | **32 GB LPDDR5-8000** | 驻留 4B–8B Q4 主模型权重与共享显存缓冲 | — |
| **iGPU** | **Intel Arc 130T 16GB iGPU**（`llama.cpp` Vulkan） | 独占运行 **L2 主模型**（`Qwen3-4B-Instruct-2507-Q4_K_M`，`-np 1` 稳态 `TTFT=378.3ms, 21.58 tok/s`） | `http://127.0.0.1:8080/v1` |
| **NPU** | **Intel AI Boost NPU**（零 iGPU 争抢） | **`2B-Lite` 可选 `[neural]` L1 后端**：OpenVINO `"NPU"` 优先 → ONNX CPU INT8 → 零依赖词法三层自动降级 | `l1.device: cpu_or_npu` |

### A. Intel Arc 130T 16GB 真机单槽位抢占实测（`llama.cpp b13664` Vulkan, `-np 1`, `GGML_VK_DISABLE_COOPMAT=1`）

| 真机实测指标（Arc 130T 单槽位 `-np 1`） | B2 无抢占 | B3 Cool Breeze 流式抢占 | 实测收益 |
| :--- | ---: | ---: | :--- |
| 前台 `P0` 排队等待（Queue Wait） | `10,498.0 ms` | **`3.0 ms`** | **降低 3,499×** |
| 前台 `P0` 首字延迟（TTFT） | `323.0 ms` | **`147.0 ms`** | **快 2.2×** |
| 前台 `P0` 端到端延迟（E2E） | `13,429.0 ms` | **`3,080.0 ms`** | **提速 4.36×** |
| SSE 断开 → `P0` 槽位派发耗时 | N/A | **`0.0 ms`** | `llama-server` 瞬时释放槽位 |

### B. `BreezeBench-v1`（原版 `S1`–`S5`）与 `BreezeBench-v2`（全 7 场景 `S1`–`S7`）消融总览

完整报表见 [docs/BREEZEBENCH_V1_REPORT.md](docs/BREEZEBENCH_V1_REPORT.md) 与 [docs/BREEZEBENCH_V2_REPORT.md](docs/BREEZEBENCH_V2_REPORT.md)：

| 评测套件 & 基线（微平均汇总，`concurrency=1`） | LLM 调用 (vs B0) | 总 Token (vs B0) | 急事 P / R / F1 | FIR | P0 P95 | GT 急事 P95 | 云溢流 / 隐私泄漏 |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | :---: |
| **v1 (`S1–S5`) · B0 Naive FIFO** | `633` | `124,331` | `0.75 / 0.88 / 0.81` | `0.9%` | `590,495 ms` | `727,974 ms` | `0.0% / 0` |
| **v1 (`S1–S5`) · B3 Cool Breeze (Full Local)** | **`95 (-85.0%)`** | **`22,677 (-81.8%)`** | **`1.00 / 1.00 / 1.00`** | **`0.0%`** | **`2,651 ms`** | **`4,219 ms`** | **`0.0% / 0`** |
| **v1 (`S1–S5`) · B4 Hybrid Spillover (Opt)** | `89 (-85.9%)` | `21,233 (-82.9%)` | `1.00 / 1.00 / 1.00` | `0.0%` | `2,651 ms` | `4,219 ms` | `10.1% / 0` |
| **v2 (`S1–S7`) · B0 Naive FIFO** | `840` | `165,729` | `0.75 / 0.81 / 0.78` | `0.8%` | `590,495 ms` | `619,175 ms` | `0.0% / 0` |
| **v2 (`S1–S7`) · B3 Cool Breeze (Lexical)** | **`114 (-86.4%)`** | **`26,538 (-84.0%)`** | **`0.92 / 0.88 / 0.90`** | **`0.3%`** | **`2,651 ms`** | **`4,216 ms`** | **`0.0% / 0`** |
| **v2 (`S1–S7`) · B3 + Intel AI Boost NPU** | **`123 (-85.4%)`** | **`28,627 (-82.7%)`** | **`S7 L1 漏报 2→0`** | **`0.3%`** | **`2,651 ms`** | **`4,216 ms`** | **`0.0% / 0`** |
| **真实两日采集（825 条, 62 bg/min）· B0 → B3** | **`272 → 0 (-100%)`** | **`59,237 → 0 (-100%)`** | `161 deep_work / 0 误打断` | **`0.0%`** | — | — | **`0.0% / 0`** |

### C. Core Ultra 5 225H 真机异构四臂实证（Intel AI Boost NPU + Arc 130T `Qwen3-4B` on `S7`）

完整真机逐条推理日志见 [docs/REAL_HARDWARE_V05_REPORT.md](docs/REAL_HARDWARE_V05_REPORT.md)：

| 真机异构对照臂（`S7` 7 例对抗硬例 + 5 例背景噪声） | L1 硬件设备 (均耗时) | L1 急事召回 | 噪声穿透 L2 | L2 真机 TTFT | 急事 P / R / **F1** | FN / FP | 0 iGPU 争抢 |
| :--- | :--- | :---: | :---: | ---: | :---: | :---: | :---: |
| `lexical_sim`（零依赖基线） | `cpu_lexical` (`0.28 ms`) | `60.0%` | `0` | `915.2 ms` (sim) | `0.50 / 0.40 /` **`0.44`** | `3 / 2` | `True` |
| `neural_sim`（真机 NPU + 仿真 L2） | **`Intel NPU`** (`4.41 ms`) | **`100.0%`** | `0` | `869.9 ms` (sim) | `0.50 / 0.40 /` **`0.44`** | `3 / 2` | **`True`** |
| `lexical_live_llm`（词法 L1 + 真机 Arc 130T） | `cpu_lexical` (`0.27 ms`) | `60.0%` | `0` | `559.2 ms` (real) | **`1.00`** `/ 0.40 /` **`0.57`** | `3 /` **`0`** | **`True`** |
| **`neural_live_llm`（真机 NPU + 真机 Arc 130T）** | **`Intel NPU`** (`6.02 ms`) | **`100.0%`** | **`0`** | **`406.1 ms`** (real) | **`1.00 / 0.80 / 0.89`** | **`1 / 0`** | **`True`** |

> **诚实边界说明**：`S7_adversarial_hard_cases` 刻意保留了 3 例零词法重叠口语急事漏报（FN）与 2 例反讽/历史复盘误报（FP），详见 [BREEZEBENCH_V2_REPORT.md §3](docs/BREEZEBENCH_V2_REPORT.md) Failure Case Analysis。

---

## 4. 快速开始（Unified `cool-breeze` CLI Quickstart）

```bash
# 1. 克隆仓库并安装（核心零重依赖；按需追加 live / multimodal / neural / asr）
git clone https://github.com/yisisanqidadi-png/cool-breeze.git
cd cool-breeze
uv sync --extra dev --extra live

# 2. 运行全套回归测试与硬件/NPU/本地 LLM 就绪探针
uv run pytest
uv run cool-breeze probe

# 3. 启动双模式实时抢占甘特看板（支持 Chat 自然语言改规则、四模态演示、P0 插队抢占）
# 3a. 零 GPU 交互回放模式（创空间 / 本地离线消融演示，访问 http://127.0.0.1:7860/）
uv run cool-breeze dashboard --mode demo_replay --port 7860
# 3b. 本机真机自用模式（连接 Arc 130T Qwen3-4B + Win32 专注态 + 1Hz 设备遥测 + 脱敏录制）
uv run cool-breeze dashboard --mode local_live --base-url http://127.0.0.1:8080/v1 --watch . --telemetry --record

# 4. 启动无头事件驱动守护进程（适合后台常驻或通过 --webhook-port 桥接 Linger 等外部 Agent）
uv run cool-breeze run --base-url http://127.0.0.1:8080/v1 --watch . --telemetry --webhook-port 8765

# 5. 一键运行 BreezeBench-v2 全 7 场景消融 + 神经 L1 探针 + 真实采集回放
uv run cool-breeze bench --suite v2 --ablate-neural --output-md docs/BREEZEBENCH_V2_REPORT.md

# 6. 零侵入本地脱敏采集与多日轨迹容错合并归零
uv run cool-breeze record --watch . --telemetry --out-dir data/captures
uv run cool-breeze record --merge data/captures/capture_day1.jsonl data/captures/capture_day2.jsonl --rebase-out data/captures/rebased_merged.jsonl

# 7. 启动标准 MCP Server（零胶水直连 Linger / Claude Desktop / Codex / Antigravity）
uv run cool-breeze mcp --db data/breeze_memory.db --webhook-url http://127.0.0.1:8765/events

# 8. 运行 520 条 4 路突发抢占快速对比（兼容旧版 cool-breeze-demo）
uv run cool-breeze replay --config configs/replay_sim.yaml
```

---

## 5. 仓库结构（Repository Layout）

```text
cool-breeze/
├── LICENSE                          # Apache License 2.0 开源协议
├── .github/workflows/ci.yml         # GitHub Actions 自动化 Ruff + Pytest (3.11/3.12)
├── Dockerfile / requirements.txt    # 魔搭创空间容器化部署清单
├── app.py                           # 魔搭创空间一键部署 ASGI 入口（默认安全 demo_replay）
├── pyproject.toml                   # 项目元数据与可选 extras (dev/live/multimodal/asr/neural)
├── README.md                        # 中英双语开源说明与统一 CLI 快速上手
├── docs/
│   ├── PROPOSAL_AIHT2027_5_1.md     # 1 页 AIHT2027 Track 5.1 开题与终版技术方案书
│   ├── DEMO_VIDEO_SCRIPT.md         # 3 分钟评审演示视频分镜与口播脚本
│   ├── MODELSCOPE_RELEASE_KIT.md    # 魔搭创空间上线 + BreezeBench-v2 发布与双平台互链手册
│   ├── V04_SPEC.md                  # v0.4 验收规范与 AIHT2027 Track 5.1 对齐矩阵
│   ├── ARCHITECTURE.md              # 详细架构、漏斗公式、抢占时序与存储设计
│   ├── INTEGRATION_GUIDE.md         # Linger / 外部 Agent 零侵入桥接与 NPU 部署指南
│   ├── BREEZEBENCH_V1_REPORT.md     # BreezeBench-v1 (S1–S5) 全量消融报告 (Token -81.8%)
│   ├── BREEZEBENCH_V2_REPORT.md     # BreezeBench-v2 (S1–S7) + 真机 NPU 消融 + 两日真实轨迹报告
│   ├── REAL_HARDWARE_V05_REPORT.md  # Core Ultra 5 225H (NPU + Arc 130T Qwen3-4B) S7 四臂异构真机实证
│   └── REGISTRATION_KIT.md          # ModelScope AIHT2027 参赛报名与简介速查包
├── configs/
│   ├── local_ai_pc_225h.yaml        # Intel Core Ultra 5 225H + Arc 130T + 四模态配置
│   └── replay_sim.yaml              # 确定性离散回放仿真配置
├── datasets/
│   ├── mini_burst_preemption.jsonl  # 520 条高频突发与前后台抢占验证集
│   ├── multimodal_demo_v1.jsonl     # 94 条四模态联动演示轨迹
│   ├── breezebench_v1/              # S1–S5 原版冻结压力场景轨迹
│   └── breezebench_v2/              # S1–S7 含四模态 Chat 规则与对抗硬例轨迹
├── scripts/                         # 便捷独立脚本（全部能力已收编至 cool-breeze CLI）
├── src/cool_breeze/
│   ├── cli.py                       # 统一 7 合 1 cool-breeze CLI & 无头守护进程入口
│   ├── mcp_server.py                # 零额外依赖标准 MCP JSON-RPC 2.0 stdio 桥接服务端 (5 Tools + 2 Resources)
│   ├── core/                        # schemas, memory_types, clock, bus, rules, runtime
│   ├── funnel/                      # l0_coalescer, l1_scorer, neural_backend (2B-Lite), l2_decider
│   ├── scheduler/                   # priority_queue, preemptive_pool
│   ├── memory/                      # store (SQLite WAL+FTS5), working_memory, preference
│   ├── llm/                         # base, openai_compat, sim_provider
│   ├── eval/                        # BreezeBench-v1/v2 场景、指标、Failure Analysis 与真实回放
│   ├── adapters/                    # 四模态只读适配器（专注态/工作区/遥测/语音/视觉/Webhook/脱敏录制）
│   └── web/                         # FastAPI + WebSocket 双模式实时抢占甘特看板与规则面板
└── tests/                           # 353 项全覆盖单元、抢占、记忆、规则、四模态、MCP、异构真机脚本、创空间真模型开关与安全加固回归测试
```

---

## 6. 研发路线图（Roadmap: v0.1 – v0.5.2）

| 阶段 | 状态 | 核心里程碑 |
| :--- | :---: | :--- |
| **Sprint 0 (`v0.1`)** | 已完成 | Pydantic 协议、`Clock`、`EventBus`、`L0Coalescer`、`PreemptivePool` 流式抢占、Intel Arc 130T 真机实测 |
| **Sprint 1 (`v0.2`)** | 已完成 | L1 四分量轻量初筛、SQLite WAL+FTS5 双层记忆/冷却/延后回滚、L2 跨源升级 |
| **Sprint 2 (`v0.3`)** | 已完成 | `BreezeBench-v1`（`S1`–`S5` × `B0`–`B4`）全量消融与隐私传递污点隔离 |
| **Sprint 3 Step 1–2** | 已完成 | 零侵入 Win32 专注态/工作区/Webhook 采集录制、双模式 FastAPI+WS 实时抢占甘特看板 |
| **v0.4 Step 1–4** | **已完成** | P0 实况接地 + Chat 自然语言动态规则 + 四模态双模式适配器 + 原版 `S1–S5` **-81.8% Token** + `2B-Lite` 三层神经 L1 + `BreezeBench-v2`（`S6/S7`/Failure Analysis/825 条真实轨迹）+ 统一 `cool-breeze` CLI & Linger 桥接文档 |
| **v0.4 Step 5（参赛发布包）** | **已完成** | 1 页 AIHT2027 开题 Proposal、魔搭创空间（S1–S7 + 四模态即点即播）& `BreezeBench-v2` 数据集 Card、3 分钟演示视频分镜脚本与双平台互链清单 |
| **v0.4.1（全面审计加固）** | **已完成** | 修复全仓 6 项 P0 + 核心 P1/P2 隐患：创空间跨站 iframe 会话与无状态 `/api/health`、Gradio/FC 探活兼容、XSS/CSRF/隐私脱敏加固、规则作用域、调度池与 SQLite FTS5 边界 |
| **v0.5.0（异构真机实证 & MCP 桥接）** | **已完成** | Core Ultra 5 225H 真机跑通 **Intel AI Boost NPU (`bge-small-zh-v1.5`, 4.4–6.0ms, S7 L1 漏报 `2→0`) + Arc 130T `Qwen3-4B` (S7 急事 F1 `0.44→0.89`, `P=1.00`, `FP 2→0`, 0% iGPU 争抢)**；新增零额外依赖 **`cool-breeze mcp`** 标准桥接（5 Tools + 2 Resources，314 项测试全绿） |
| **v0.5.1（稳定性、异步卸载与安全加固）** | **已完成** | 消除延迟冲刷忙等自旋；将 SQLite / OpenVINO NPU / TraceRecorder 全部卸载至单线程异步 Worker；封堵 L0/L1/记忆隐私污点边界；修复自然语言规则解析与 `local_ai_pc_225h.yaml` 全量接入；魔搭创空间切换至 Docker 原生直出（351 项测试全绿） |
| **v0.5.2（创空间免费 API-Inference 开关 & 赛前定稿）** | **已完成** | `demo_replay` 新增可选「✨ 魔搭真 Qwen」一键切换开关（默认零费用确定性仿真演示抢占；支持服务端 `MODELSCOPE_API_KEY` 限额共享或访客会话级 BYOK，支持 `p0_chat` / `all` 作用域、Qwen3 `enable_thinking=false`、`<think>` 剥离与 HTTP 429 自动降级）；校验打包 `BreezeBench-v2` 魔搭数据集上传包并定稿 AIHT2027 报名材料（353 项测试全绿） |

---

## License

Apache License 2.0
