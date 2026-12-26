# Cool Breeze — ModelScope AIHT2027 报名材料速查包（Track 5.1）

本文件汇总项目核心介绍、实测数据、技术创新亮点与开源清单，便于直接填报 **ModelScope AIHT2027（课题 5.1：低并发模型下的事件驱动 Personal Agent 框架与高频信号处理）** 报名表与后续创空间/答辩材料整理。

---

## 1. 基本信息（可直接填表）

- **项目名称**：`Cool Breeze`（清风）
- **一句话定位（Tagline）**：  
  面向消费级 AI PC 低并发本地大模型（1–2 路并发）的事件驱动 Personal Agent 框架——以「三层信号漏斗 + 流式协作抢占 + SQLite 跨源记忆与专注态礼仪」，在高频噪声风暴下实现零卡顿、零误打扰与隐私 0 泄漏。
- **目标赛道**：ModelScope AIHT2027 Track 5.1（低并发模型下的事件驱动 Personal Agent 框架与高频信号处理）
- **开源协议**：Apache-2.0（见根目录 [LICENSE](../LICENSE)）
- **当前版本**：`v0.3.0`（核心内核、五场景消融基准、只读自采脱敏管线与双模式实时看板均已落地，227 项自动化回归测试全绿）
- **实测参考硬件**：Intel Core Ultra 5 225H（14C/14T）+ 32GB LPDDR5-8000 + Intel Arc 130T 16GB iGPU（Vulkan `Qwen3-4B-Instruct-2507-Q4_K_M`）+ Intel AI Boost NPU

---

## 2. 项目简介（两版字数，按报名表字数限制选用）

### 精简版（约 220 字）
在普通消费级 AI PC 上部署本地大模型时，推理槽位极其稀缺（典型仅 1 路并发、~20 tok/s），而个人工作流中的异步信号（水群、CI 抖动、邮件、桌面状态）却高频突发、高噪低信且跨源耦合。**Cool Breeze** 提出一套纯 `asyncio` 事件驱动架构：以 CPU 0-Token 去噪聚合（L0）+ `<1ms` 语义初筛（L1）压缩 **80%+** 冗余负载，以流式协作抢占池（`PreemptivePool`）在单槽位下保障前台 `P0` 毫秒级插队响应，并结合 SQLite WAL/FTS5 跨源因果记忆、专注态礼仪与 2×降权闭环学习。在 Intel Arc 130T 核显真机上 `P0` 排队降至 `3ms`（E2E 提速 `4.36×`），在自研 5 场景基准 `BreezeBench-v1` 上实现调用 `-80.7%`、Token `-69.9%`、急事 `F1=1.00` 与 `0%` 专注误打断。

### 完整版（约 480 字）
随着端侧大模型普及，越来越多用户希望在本地 AI PC 上运行隐私不出机的 Personal Agent。然而消费级本地推理面临严峻的资源错配：iGPU 仅支持 1–2 路并发，一旦高频异步信号（IM 群聊、CI/Git 变动、邮件、告警）涌入，传统 FIFO 队列会产生长达数分钟的队头阻塞，同时小模型上下文受限、极易产生骚扰式误打断或漏报隐蔽急事。

**Cool Breeze（清风）** 构建了一套面向低并发本地模型的事件驱动外骨骼框架，包含四大核心机制：
1. **三层渐进式信号漏斗（L0→L1→L2）**：CPU 侧 L0 确定性 0-Token 去噪/去重/滑窗聚合，L1 以 `<0.4ms` CPU（并预留 Intel AI Boost NPU 可插拔 `EmbeddingBackend`）完成四分量语义初筛与隐蔽急事提权，仅将高信噪比摘要包送入稀缺的 iGPU L2 主模型。
2. **单槽位流式协作抢占内核（`PreemptivePool`）**：四级优先级车道（`P0` 前台 > `P1` 紧急 > `P2` 常规 > `P3` 摘要），新到高优请求即时通过 SSE 断流释放槽位、防饥饿提权并无损续跑被抢占任务；同时支持 Token 滑动预算背压与端云本地槽位分区防活锁。
3. **SQLite WAL/FTS5 双层记忆与专注态礼仪**：支持 CJK 二元分词跨源实体因果升级、20 分钟主题冷却穿透、隐私传递污点隔离、`DEEP_WORK`/`IN_MEETING` 延后原子冲刷，以及用户 2 次「降权」自动在 L1 零 Token 静默的闭环进化。
4. **可复现评测基准 + 双模式交互交付**：开源 5 场景 × 6 基线消融套件 **`BreezeBench-v1`**、零侵入本地只读采集与脱敏录制器，以及一套代码同时支撑本地真机自用与魔搭创空间零 GPU 交互演示的 FastAPI + WebSocket 实时抢占甘特看板。

---

## 3. 核心量化成果（可直接作为亮点列表）

1. **Intel Arc 130T 16GB 真机单槽位流式抢占实测（`Qwen3-4B-Instruct-2507-Q4_K_M`, `-np 1`）**：
   - 前台 `P0` 排队等待：`10,498 ms → 3.0 ms`（**降低 3,499×**）
   - 前台 `P0` 端到端延迟：`13,429 ms → 3,080 ms`（**提速 4.36×**）
   - 稳态吞吐：`TTFT 378.3 ms`、`21.58 tok/s`，被抢占 `P3` 摘要 **100% 恢复、0 连接泄漏**
   - 沉淀两条 Windows AI PC 实战工程发现：`GGML_VK_DISABLE_COOPMAT=1`（规避旧版 Arc Vulkan 驱动 Prefill 数值异常）与 `trust_env=False`（绕过 Windows 回环代理劫持）
2. **`BreezeBench-v1` 五场景 × 六基线全量消融（30 组确定性复现）**：
   - 主推纯本地 **`B3 Cool Breeze`** vs `B0 Naive`：LLM 调用 **`-80.7%`**（`633 → 122`）、总 Token **`-69.9%`**（`124,331 → 37,476`）、急事 **`F1 = 1.00`**、专注误打断率 **`FIR = 0.0%`**、`P0 P95 = 2,651 ms`（快 **`222.7×`** vs B0、纯抢占收益 **`2.19×`** vs B2a）、GT 急事 P95 相比 B2b 无 L1 快 **`9.8×`**
   - 可选端云扩展 **`B4 Hybrid Spillover`**：`9.7%` 纯公共高峰溢流、**`0` 隐私泄漏**（通过 SQLite 工作记忆隐私传递污点隔离与本地槽位分区保障）、本地并发严格 `<= 1`
3. **工程质量与安全边界**：
   - 历经 4 轮独立多模型代码盲审（Codex `review --uncommitted`），累计发现并加固 52 项并发、隐私、脱敏与会话隔离问题；全仓 **227/227** 自动化测试全绿、`ruff` 零告警
   - 零侵入本地采集（绝不 Hook QQ/微信、原始窗口标题不落盘）+ 公开创空间多访客 Cookie 会话隔离

---

## 4. 评委/开发者 3 分钟一键复现命令

```bash
# 1. 安装依赖并跑通全量 227 项测试
uv sync --extra dev --extra live
uv run pytest

# 2. 一键复现 BreezeBench-v1 五场景 × 六基线消融报表
uv run python scripts/run_breezebench.py --output-md docs/BREEZEBENCH_V1_REPORT.md

# 3. 启动零 GPU 实时抢占甘特看板（浏览器打开 http://127.0.0.1:7860/）
uv run python scripts/run_dashboard.py --mode demo_replay --port 7860
```

---

## 5. 报名后冲刺路线（先 A 后 B）

- **Phase A（近期冲刺 · 赛事与开源终版）**：
  1. 收集本机多日真实脱敏工作流轨迹（`scripts/record_live_trace.py` 后台无感运行）并压缩归零作为真实世界验证切片；
  2. 落地 **2B-Lite** 可选 `[neural]` 轻量本地 Embedding（OpenVINO Intel AI Boost NPU / ONNX INT8 `bge-small-zh-v1.5`），输出「CPU 词法 L1 vs NPU 神经 L1」在合成基准与真实语料上的对比消融；
  3. 推送 GitHub 仓库并一键部署 [app.py](../app.py) 至魔搭社区创空间（ModelScope Studio），完成录屏演示与终版文档收口。
- **Phase B（长期自用打磨）**：
  - 补充 Windows 原生桌面 Toast 通知器与 IMAP 邮箱 / ICS 日历 / RSS 只读信号源，演进为常驻个人日常工作流的冷静副官。
