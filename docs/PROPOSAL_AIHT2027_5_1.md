# Cool Breeze：低并发本地模型下的事件驱动 Personal Agent 框架与高频信号处理

**ModelScope AIHT2027 Track 5.1 开题与终版技术方案书（1-Page Proposal）**  
**版本**: `v0.5.2` · **开源协议**: Apache-2.0 · **GitHub**: `https://github.com/yisisanqidadi-png/cool-breeze` · **ModelScope Studio**: `https://modelscope.cn/studios/star1794/Coolbrezze`

---

## 1. 问题定义与赛题切入点（Problem & Motivation）

在普通消费级 AI PC（如 Intel Core Ultra 5 225H + 32GB LPDDR5 + Arc 130T 16GB iGPU + AI Boost NPU）上本地运行 4B–8B Personal Agent 时，存在根本性的**算力—信号错配**：本地 LLM 推理槽位极其稀缺（典型仅 **`max_concurrency = 1`**、`~21.6 tok/s`），但个人日常工作流中的多模态异步信号（IM 群聊水群、CI/Git 抖动、邮件、日历、桌面专注态、设备遥测、环境语音与穿戴视觉）具有**高频突发（55–70 条/分钟）、高噪低信、跨源因果耦合、前后台争抢**四大痛点。若采用传统 FIFO 直连，后台长摘要会阻塞前台交互长达数分钟，浪费 80%+ Token，并在 `DEEP_WORK` / `IN_MEETING` 期间产生骚扰式误打断。

**Cool Breeze（清风）** 定位为独立可扩展、零侵入前置的**低并发事件驱动外骨骼与认知护盾框架**（既可本地独立自用，也可通过零额外依赖标准 **MCP JSON-RPC 2.0（`cool-breeze mcp`）** 与回环 Webhook/WebSocket 零侵入桥接 Simplex AI Linger、Claude Desktop、Codex 等外部 Agent）。

---

## 2. 核心架构与四大技术创新（Architecture & Technical Contributions）

1. **三层渐进式信号漏斗（L0 → L1 → L2 Cascade）**：
   - **L0（CPU `<1ms` · 0 Token）**：硬规则快通（VIP/`@我`/故障词）+ 去噪去重 + **专注态自适应长滑窗**（空闲 `12s/30s`，`DEEP_WORK/IN_MEETING` 自动延展至 `20s/38s` 充分聚合）。
   - **L1（CPU/NPU 零 iGPU 争抢）**：四分量相关性初筛（紧急度语义 + 跨源记忆重合 + 通道新颖度 + 来源先验与偏好权重），提供 **`2B-Lite` 三层自动降级后端**（OpenVINO 仅 `"NPU"` → ONNX `CPUExecutionProvider` INT8 → 零依赖双语词法兜底，严禁碰触 Arc iGPU）。
   - **L2（Arc 130T 单槽位深度决策）**：尾部保真紧凑 Prompt + 跨源因果升级 + 专注态礼仪路由（`urgency=5` 强打断，`3–4` 专注态延后原子入库并在 `IDLE` 冲刷，`1–2` 静默）+ 20 分钟主题冷却。
2. **流式协作抢占调度器（`PreemptivePool`）**：四级优先级（`P0 > P1 > P2 > P3`），新到 `P0/P1` 通过中止 HTTP SSE 流即时释放稀缺槽位，被抢占任务无损重排并具防饥饿提权与 60s 滑动 Token 预算背压。
3. **Chat 自然语言实时动态定制与实况接地**：P0 对话实时接地专注态、近期记忆、延后队列与活跃规则；双轨解析自然语言规则（如“静默 `#marketing-bot` 30 分钟，重点关注访客敲门”），持久化至 SQLite `dynamic_rules` 即刻生效于 L0/L1，支持一键撤销（`/api/rules/undo`）并内置 **`urgency=5` 安全护栏**防止软静音漏报真故障。
4. **四模态双模式只读感知、异步非阻塞内核与隐私守卫**：覆盖办公文本/专注态、`device_telemetry`（1Hz Win32 `ctypes` 零依赖死区采样）、`audio_voice`（纯 Python RMS VAD + 可选 CPU `faster-whisper`）、`camera_vision`（CPU `160×120` 帧差 + 智能眼镜回放协议）；SQLite WAL/FTS5、OpenVINO NPU 编码与录制落盘全部卸载至独立单线程 Worker，避免阻塞 `asyncio` 主循环抢占；严禁 Hook QQ/微信、严禁落盘原始音视频帧或窗口标题，隐私传递污点标记确保可选端云溢流基线 `B4` 实现 **`0` 隐私泄漏**。

---

## 3. 核心实测结果与诚实失败分析（Quantitative Results & Failure Analysis）

| 评测维度 | 基准 / 硬件条件 | B0 Naive / 无抢占对照 | **B3 Cool Breeze（纯本地）** | 核心收益与验收对齐 |
| :--- | :--- | :---: | :---: | :--- |
| **真机单槽位抢占** | Intel Arc 130T 16GB (`Qwen3-4B Q4`, `-np 1`) | P0 排队 `10,498 ms`<br>E2E `13,429 ms` | P0 排队 **`3.0 ms`**<br>E2E **`3,080 ms`** | 排队降 **3,499×**、E2E 快 **4.36×**；沉淀 `GGML_VK_DISABLE_COOPMAT=1` 与 `trust_env=False` 实战发现 |
| **`BreezeBench-v1` (原版 S1–S5)** | 30 组确定性消融 (`concurrency=1`, 零篡改原集) | `633` 调用 / `124,331` tok<br>F1 `0.81` / FIR `0.9%` | **`95` (-85.0%)** / **`22,677` (-81.8%)**<br>F1 **`1.00`** / FIR **`0.0%`** | **达标官方 ≥80% Token 节省硬红线**；P0 P95 `2,651 ms`（快 222.7×）；B4 溢流 `10.1%` / **`0` 隐私泄漏** |
| **`BreezeBench-v2` (全 7 场景 S1–S7)** | 新增 `S6` 四模态+Chat 规则 & `S7` 对抗硬例 | `840` 调用 / `165,729` tok<br>F1 `0.78` / FIR `0.8%` | **`114` (-86.4%)** / **`26,538` (-84.0%)**<br>F1 **`0.90`** / FIR **`0.3%`** | `S6` Token 省 **-92.9%**（F1 `1.00`）；真机 NPU 消融使 `S7` L1 漏报 **`2 → 0`**（`-82.7%` Token，0 iGPU 争抢） |
| **真机异构 NPU+iGPU 实证 (`S7`)** | Intel AI Boost NPU (`bge-small-zh-v1.5`) + Arc 130T (`Qwen3-4B`) | 词法+仿真基线：<br>P `0.50` / R `0.40` / F1 **`0.44`** (`3 FN / 2 FP`) | 真机异构四臂全开：<br>P **`1.00`** / R **`0.80`** / F1 **`0.89`** (`1 FN / 0 FP`) | **F1 翻倍 (`+0.44`)**；NPU `4.4–6.0 ms` 将 L1 召回拉至 **100%**；`Qwen3-4B` (`TTFT 406ms`) 将反讽/复盘 FP **`2 → 0`** |
| **两日真实桌面采集** | 本机 825 条脱敏事件（`553` 专注态 + `272` 工作区，峰值 `62/min`） | `272` 调用 / `59,237` tok（全为日常无效变更） | **`0` 调用 (-100.0%)** / **`0` tok (-100.0%)** | `161` 次 `deep_work` 期间 **`0` 误打断**，L0 去重 66 + L1 过滤 41，容错清洗截断行与时间重叠 |

- **诚实失败案例闭环（Deliverable 3 · 真机实证）**：在 `S7_adversarial_hard_cases` 中，零依赖词法+仿真基线诚实暴露 5 例失败（3 例零词法重叠口语 FN + 2 例反讽/复盘 FP，F1 `0.44`）。在真实 Core Ultra 5 225H 硬件上通过四臂解耦实验（[REAL_HARDWARE_V05_REPORT.md](REAL_HARDWARE_V05_REPORT.md)）证实：① **Intel AI Boost NPU**（FP32→FP16，`4.4–6.0 ms`，0 iGPU 争抢）挽救 100% 口语急事通过 L1（避开动态 QDQ 量化在 NPU 上的坍缩坑）；② **Arc 130T `Qwen3-4B`** 结合防跨源记忆污染提示词将反讽/历史复盘 FP 清零（`2 → 0`），整体急事 F1 提升至 **`0.89`**（`P=1.00`, `91.7%` 动作准确，0 噪声穿透），仅保留 1 例诚实的深工作日程改期边界（可由 VIP 规则覆盖）。

---

## 4. 交付物清单与开放复现（Deliverables & Reproducibility）

1. **独立框架、统一 7 合 1 CLI & 标准 MCP 桥接**（`cool-breeze run / replay / bench / dashboard / record / probe / mcp`，全面接入 `configs/local_ai_pc_225h.yaml`）+ **353 项全绿回归测试**（GitHub Actions 3.11/3.12 CI，Ruff 零告警）。
2. **双模式实时甘特看板（已上线魔搭创空间 Docker 原生直出）**：一套代码支持魔搭创空间零 GPU `demo_replay` 多访客隔离演示（**默认零费用确定性仿真演示抢占，并内置可选「魔搭免费 `API-Inference` 真 Qwen」一键切换开关**）+ 本机 `local_live` 真机自用。
3. **开源基准与文档**：`BreezeBench-v1 / v2` JSONL 轨迹与边车（含魔搭数据集标准 Dataset Card）、[BREEZEBENCH_V2_REPORT.md](BREEZEBENCH_V2_REPORT.md)、[REAL_HARDWARE_V05_REPORT.md](REAL_HARDWARE_V05_REPORT.md)、[INTEGRATION_GUIDE.md](INTEGRATION_GUIDE.md)（MCP & Linger 零侵入桥接指南）及 3 分钟全流程演示脚本。
