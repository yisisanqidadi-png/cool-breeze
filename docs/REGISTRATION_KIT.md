# Cool Breeze — ModelScope AIHT2027 报名与终版材料速查包（Track 5.1）

本文件汇总项目核心介绍、实测数据、技术创新亮点与双平台开源清单，便于直接填报 **ModelScope AIHT2027（课题 5.1：低并发模型下的事件驱动 Personal Agent 框架与高频信号处理）** 报名表、创空间卡片与评审答辩。

---

## 1. 基本信息（可直接填表）

- **项目名称**：`Cool Breeze`（清风）
- **一句话定位（Tagline）**：  
  面向消费级 AI PC 低并发本地大模型（1–2 路并发）的事件驱动 Personal Agent 框架——以「三层多模态信号漏斗 + 异构 NPU/iGPU 零争抢 + 流式协作抢占 + Chat 自然语言动态规则 + 标准 MCP 桥接」，在高频噪声风暴下实现 **≥81.8% Token 节省**、毫秒级前台响应与隐私 0 泄漏。
- **目标赛道**：ModelScope AIHT2027 Track 5.1（低并发模型下的事件驱动 Personal Agent 框架与高频信号处理）
- **开源协议**：Apache-2.0（见根目录 [LICENSE](../LICENSE)）
- **当前版本**：`v0.5.2`（353 项自动化回归测试全绿，Ruff 零告警）
- **开源与演示链接**：
  - GitHub 代码仓库：`https://github.com/yisisanqidadi-png/cool-breeze`
  - 魔搭创空间（ModelScope Studio · Docker 原生实时看板，支持零费用仿真 + 可选魔搭免费 `API-Inference` 真 Qwen）：`https://modelscope.cn/studios/star1794/Coolbrezze`
  - 魔搭数据集（`BreezeBench-v2`）：已备好干净上传包 `datasets/breezebench_v2/`（含标准 Dataset Card），创建后补充 `https://modelscope.cn/datasets/star1794/BreezeBench-v2`
  - 1 页开题方案书：[docs/PROPOSAL_AIHT2027_5_1.md](PROPOSAL_AIHT2027_5_1.md)
  - 异构真机实证报告：[docs/REAL_HARDWARE_V05_REPORT.md](REAL_HARDWARE_V05_REPORT.md)
  - 3 分钟演示视频脚本：[docs/DEMO_VIDEO_SCRIPT.md](DEMO_VIDEO_SCRIPT.md)
- **实测参考硬件**：Intel Core Ultra 5 225H（14C/14T）+ 32GB LPDDR5-8000 + Intel Arc 130T 16GB iGPU（Vulkan `Qwen3-4B-Instruct-2507-Q4_K_M`）+ Intel AI Boost NPU

---

## 2. 项目简介（两版字数，按表单限制选用）

### 精简版（约 250 字）
在普通消费级 AI PC 上运行本地大模型时，推理槽位极其稀缺（典型仅 1 路并发、~21.6 tok/s），而个人工作流中的多模态异步信号（群聊水群、CI 抖动、邮件、设备遥测、语音与穿戴视觉）却高频突发、高噪低信且跨源耦合。**Cool Breeze** 提出一套纯 `asyncio` 事件驱动框架：以 CPU 0-Token 去噪与专注态自适应滑窗（L0）+ `<1ms` 词法 / `2B-Lite` 三层 Intel AI Boost NPU·ONNX 神经初筛（L1）压缩 **81%–86%** 冗余负载；以单槽位流式协作抢占池（`PreemptivePool`）保障前台 `P0` 毫秒级插队；并支持 **Chat 自然语言动态改规则**、SQLite 跨源记忆与零依赖 **`cool-breeze mcp`** 标准桥接。在 Core Ultra 5 225H 真机上 `P0` 排队降至 `3ms`（提速 `4.36×`），原版 `BreezeBench-v1` Token 省 **-81.8%**（`F1=1.00`, `FIR=0%`），真机 NPU+Arc 130T 异构联跑将 `S7` 对抗集 F1 从 `0.44` 翻倍至 **`0.89`**（`P=1.00`, 0 iGPU 争抢），两天 825 条真实轨迹实现无效 Token **-100%** 拦截。

### 完整版（约 520 字）
随着端侧大模型普及，越来越多用户希望在本地 AI PC 上运行隐私不出机的 Personal Agent。然而消费级本地推理面临严峻的资源错配：iGPU 仅支持 1–2 路并发，一旦高频多模态信号（IM 群聊、CI/Git 变动、邮件、设备温度/电量、语音与穿戴视觉）涌入，传统 FIFO 队列会产生长达数分钟的队头阻塞，且极易引发骚扰式误打断或漏报隐蔽急事。

**Cool Breeze（清风）** 构建了一套独立可扩展、零侵入前置的低并发事件驱动 Personal Agent 框架，核心包含五大能力：
1. **三层渐进式信号漏斗（L0→L1→L2）**：L0 在 CPU 零 Token 完成硬规则快通、去噪去重与专注态自适应长滑窗聚合；L1 提供零依赖 `<1ms` 词法与 **`2B-Lite` 可选 `[neural]` 三层降级后端**（OpenVINO Intel AI Boost NPU → ONNX CPU INT8 → 词法，严格零 iGPU 争抢），将极少高信噪比摘要送入稀缺的 iGPU L2。
2. **单槽位流式协作抢占内核（`PreemptivePool`）**：`P0 > P1 > P2 > P3` 四级车道，新到高优请求即时断流释放槽位，被抢占任务无损续跑并具备防饥饿提权与 Token 滑动预算背压。
3. **Chat 自然语言动态定制与实况接地**：P0 对话严格接地实时状态，双轨解析自然语言静音/关注/VIP 规则写入 SQLite `dynamic_rules` 即刻生效于 L0/L1，支持一键撤销与 `urgency=5` 安全护栏。
4. **四模态双模式只读感知、异步非阻塞内核与隐私边界**：覆盖办公文本/专注态、宿主机 1Hz 遥测、语音 VAD/可选 CPU ASR 及摄像头帧差/智能眼镜回放；SQLite/NPU/录制全部异步卸载至单线程 Worker 不阻塞抢占循环；绝不 Hook QQ/微信、绝不落盘原始音视频帧，并在可选混合云基线 `B4` 实现 **`0` 隐私泄漏**。
5. **诚实评测基准、标准 MCP 桥接与双平台交付**：开源 `BreezeBench-v1 / v2`（含 `S6` 四模态+Chat 规则、`S7` 诚实 Failure Case Analysis 与真机异构 NPU+Arc 130T 实证、两天 825 条本机真机轨迹回放）、统一 `cool-breeze` 7 合 1 CLI、零依赖 **`cool-breeze mcp`** 标准桥接与已上线魔搭创空间的 Docker 原生实时看板（支持可选魔搭免费 `API-Inference` 真 Qwen 开关）。

---

## 3. 核心量化成果（可直接作为亮点列表）

1. **Intel Arc 130T 16GB 真机单槽位抢占实测（`Qwen3-4B-Instruct-2507-Q4_K_M`, `-np 1`）**：
   - 前台 `P0` 排队等待：`10,498 ms → 3.0 ms`（**降低 3,499×**）；端到端延迟：`13,429 ms → 3,080 ms`（**提速 4.36×**）
   - 稳态吞吐：`TTFT 378.3 ms`、`21.58 tok/s`，被抢占 `P3` 摘要 **100% 恢复、0 连接泄漏**
   - 沉淀两条 Windows AI PC 工程发现：`GGML_VK_DISABLE_COOPMAT=1` 与 `trust_env=False`
2. **`BreezeBench-v1`（原版 S1–S5 零篡改）与 `BreezeBench-v2`（全 7 场景 S1–S7）**：
   - **`BreezeBench-v1` (`B3` vs `B0`)**：LLM 调用 **`-85.0%`**（`633 → 95`）、总 Token **`-81.8%`**（`124,331 → 22,677`，**超过官方 ≥80% 硬指标**）、急事 **`F1 = 1.00`**、`FIR = 0.0%`、`100%` 延后召回；`B4 Hybrid Spillover` 云溢流 `10.1%`、**`0` 隐私泄漏**
   - **`BreezeBench-v2` (`B3` vs `B0`)**：全 7 场景 LLM 调用 **`-86.4%`**、总 Token **`-84.0%`**；`S6` 四模态+Chat 规则省 **`-92.9%` Token**（`F1 = 1.00`）；真机 **Intel AI Boost NPU (`bge-small-zh-v1.5`)** 将 `S7` L1 漏报从 **`2 → 0`**（`-82.7%` Token，0% iGPU 争抢）
   - **Core Ultra 5 225H 真机异构四臂实证（NPU + Arc 130T `Qwen3-4B` on `S7`）**：NPU (`4.4–6.0 ms`) 挽救 100% 零词法重叠口语急事 + `Qwen3-4B` (`TTFT 406 ms`) 消除 100% 反讽/历史复盘误报（`FP 2 → 0`），急事 F1 **`0.44 → 0.89`**（`P = 1.00`, 动作准确率 `91.7%`）
3. **本机两日真实脱敏轨迹回放（825 条真实事件，峰值 `62 条/分钟`）**：
   - `B0 Naive` 对 `272` 条日常文件变更浪费 `59,237` Tokens → **`B3 Cool Breeze`** 通过 L0 去重 `66` 条 + L1 拦截 `41` 个日常变更片段，实现 **`0` 无效调用 / `-100.0%` 无效 Token**，`161` 次 `deep_work` 期间 **`0` 误打断**

---

## 4. 评委 / 开发者 3 分钟一键复现命令

```bash
# 1. 安装依赖并跑通全量测试 + 硬件/NPU 体检
uv sync --extra dev --extra live
uv run pytest
uv run cool-breeze probe

# 2. 一键复现 BreezeBench-v2 全 7 场景消融 + 诚实 Failure Case Analysis
uv run cool-breeze bench --suite v2 --ablate-neural --output-md docs/BREEZEBENCH_V2_REPORT.md

# 3. 启动零 GPU 实时抢占甘特看板（浏览器打开 http://127.0.0.1:7860/）
uv run cool-breeze dashboard --mode demo_replay --port 7860
```
