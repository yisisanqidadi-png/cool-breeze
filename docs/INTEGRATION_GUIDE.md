# Cool Breeze 外部 Agent 桥接与部署集成指南（Integration & Linger Bridge Guide）

> **适用版本**: `Cool Breeze v0.5.0`（ModelScope AIHT2027 Track 5.1）  
> **设计哲学**: **零侵入解耦桥接（Zero-Invasive Decoupled Bridge）**——Cool Breeze 作为前置高频信号漏斗与低并发认知护盾独立运行，通过标准 **MCP (`stdio` JSON-RPC 2.0)**、HTTP Webhook、WebSocket/REST API 与 OpenAI-Compatible 协议与外部 Personal Agent（如 Simplex AI **Linger**、Claude Desktop、OpenAI Codex、Antigravity）、CI/CD 管道及穿戴式设备解耦协作，无需修改上游 Agent 内核源码。

---

## 1. 架构定位：Cool Breeze × Linger / 外部 Personal Agent 协同拓扑

当你的桌面端同时运行 **Cool Breeze**（负责高频多模态信号降噪、专注态礼仪与单槽位抢占）与上游 Personal Agent（如 **Simplex AI Linger**、自动化编排器或任务执行型 Agent）时，两者形成清晰的 **Perception Shield → Action Agent** 分工：

```mermaid
flowchart LR
    subgraph External["外部信号源 & 硬件"]
        CI["CI/CD / GitHub Actions"]
        LingerIn["Linger / 日程 / 邮件转发器"]
        Glasses["穿戴设备 / 语音 ASR / 摄像头"]
    end

    subgraph CB["Cool Breeze v0.4 (独立信号漏斗与低并发调度层)"]
        WH["LocalWebhookAdapter\nPOST 127.0.0.1:8765/events"]
        Funnel["L0 0-Token 去噪聚合 -> L1 CPU/NPU 初筛 -> L2 单槽位抢占决策"]
        Rules["DynamicRuleStore\nChat 自然语言动态规则 + urgency=5 护栏"]
        API["Dashboard REST & WS\n/api/chat · /api/rules · /ws"]
    end

    subgraph Downstream["下游动作与交互层"]
        LLM["本地 OpenAI-Compat LLM\n(llama.cpp Vulkan / Ollama, -np 1)"]
        LingerOut["Linger / 下游执行 Agent\n(仅消费高信噪比 INTERRUPT / DIGEST)"]
    end

    External -->|"标准 JSON 事件流"| WH
    WH --> Funnel
    Rules <--> Funnel
    Funnel <-->|"流式协作抢占 (trust_env=False)"| LLM
    Funnel -->|"DecisionRecord / DeferredAlert"| API
    API -->|"WS 订阅 / NotifierSink 回调"| LingerOut
    LingerOut -.->|"Chat 指令或 REST 动态调参"| Rules
```

---

## 2. 桥接模式一：外部信号接入（Ingress Bridge via Local Webhook）

Cool Breeze 内置零依赖回环 HTTP 接入器 `LocalWebhookAdapter`（默认严格绑定 `127.0.0.1`，拒绝非回环暴露，支持常量时间 Token 鉴权）。

### 2.1 启动带 Webhook 入口的 Cool Breeze 守护进程

```bash
# 真机本地模式（连接 Arc 130T llama-server + 开放回环 Webhook 8765）
cool-breeze run \
  --base-url http://127.0.0.1:8080/v1 \
  --model Qwen3-4B-Instruct-2507-Q4_K_M \
  --watch . \
  --telemetry \
  --webhook-port 8765 \
  --webhook-token "replace-with-local-secret" \
  --record

# 无 GPU 快速联调模式（--sim 使用校准仿真后端）
cool-breeze run --sim --no-focus --no-workspace --webhook-port 8765 --webhook-token dev-token
```

### 2.2 推送单条或批量事件（Linger / CI / 穿戴设备通用协议）

支持所有 10 种标准化 `EventSource`：`im_group`、`email`、`calendar`、`workspace`、`focus_state`、`fg_chat`、`webhook`、`device_telemetry`、`audio_voice`、`camera_vision`。

```bash
curl -X POST http://127.0.0.1:8765/events \
  -H "Authorization: Bearer dev-token" \
  -H "Content-Type: application/json" \
  -d '[
    {
      "source": "webhook",
      "channel_id": "linger-bridge",
      "sender": "linger-watcher",
      "content": "客户演示环境 checkout-api 5xx 报错上升，请尽快核查",
      "metadata": {"service": "checkout-api", "privacy_sensitive": true}
    },
    {
      "source": "camera_vision",
      "channel_id": "smart-glasses",
      "sender": "glasses-relay",
      "content": "智能眼镜检测：会议室白板标注 15:00 紧急评审",
      "metadata": {"privacy_sensitive": true}
    }
  ]'
```

> **隐私边界**：凡标记 `"privacy_sensitive": true` 或来源为外部 `audio_voice` / `camera_vision` 的事件，均会被 `TraceAnonymizer` 剥离原始二进制字段（`raw_audio`、`pcm_bytes`、`raw_frame`、`image_bytes`、`screenshot_bytes`），并在 `WorkingMemory` 与 `B4 Hybrid Spillover` 中强制本地锁定（`0` 隐私外泄）。

---

## 3. 桥接模式二：决策订阅与自然语言动态规则控制（Egress & Control Bridge）

当运行双模式看板或 API 服务（`cool-breeze dashboard --mode local_live`）时，Linger 或任意外部 Agent 可通过标准 WebSocket + REST 接口完成双向联动：

| 接口 | 方法 | 作用 | 示例载荷 / 说明 |
| :--- | :---: | :--- | :--- |
| `/ws` | WebSocket | 实时订阅 `{"type", "data"}` 事件流（`snapshot`、`gantt_span`、`metrics`、`decision`、`digest_flush`、`chat_reply`、`focus_change`、`feedback_applied`、`rules_updated`、`activity`） | 下游 Agent 仅需监听 `msg["type"] == "decision" and msg["data"]["action"] == "interrupt"` 或 `msg["type"] == "digest_flush"` |
| `/api/chat` | `POST` | 前台 `P0` 抢占式提问，同时支持自然语言实时改规则 | `{"content": "接下来30分钟静默 #marketing-bot，重点关注 客户演示"}` |
| `/api/rules` | `GET` / `POST` | 查询当前生效规则，或提交自然语言指令 / 结构化 `RuleAction` JSON 增删规则 | `{"command": "静默 #ops-bot 60分钟"}` 或 `{"action": "add_rule", "rule_kind": "mute_channel", "target": "#ops-bot", "ttl_minutes": 60}` |
| `/api/rules/undo` | `POST` | 一键撤销最近一次 Chat / API 规则变更 | 返回撤销回执与最新活跃规则表 |
| `/api/feedback` | `POST` | 回传 `useful` / `snooze` / `suppress` 闭环反馈 | 连续 2 次 `suppress` 自动触发 L1 0-Token 静默 |

### Python 侧自定义 `NotifierSink` 进程内嵌入示例

如果希望在同一个 Python 异步进程内直接把 Cool Breeze 嵌入 Linger 或自定义 Agent：

```python
import asyncio
from cool_breeze.core import CoolBreezeRuntime, RealClock
from cool_breeze.funnel import NeuralEmbeddingBackend, NeuralEmbeddingConfig
from cool_breeze.llm import OpenAICompatConfig, OpenAICompatProvider

async def forward_to_downstream_agent(outcome) -> None:
    if outcome.decision.action.value == "interrupt":
        print(f"[FORWARD -> AGENT] u={outcome.decision.urgency} {outcome.decision.title}")

async def main() -> None:
    clock = RealClock()
    provider = OpenAICompatProvider(
        OpenAICompatConfig(
            base_url="http://127.0.0.1:8080/v1",
            model="Qwen3-4B-Instruct-2507-Q4_K_M",
            trust_env=False,  # 绕过 Windows 系统代理对 127.0.0.1 的劫持
        )
    )
    # 2B-Lite 可选神经 L1（OpenVINO NPU -> ONNX CPU -> 零依赖词法自动降级，零 iGPU 争抢）
    l1_backend = NeuralEmbeddingBackend(NeuralEmbeddingConfig())

    runtime = CoolBreezeRuntime(
        provider=provider,
        clock=clock,
        l1_backend=l1_backend,
        memory_db_path="data/breeze_memory.db",
        enable_sprint1=True,
        on_decision=forward_to_downstream_agent,
    )
    await runtime.start()
    try:
        # 外部 Agent 可随时通过 runtime.bus.publish(raw_event) 注入信号，
        # 或通过 runtime.rule_store.apply_actions(...) 热更新规则
        await asyncio.sleep(5.0)
    finally:
        await runtime.drain_and_stop()
        await provider.aclose()
```

---

## 4. 桥接模式三：标准化 MCP Server 零胶水直连（`cool-breeze mcp` · v0.5.0 新增）

Cool Breeze 内置零额外依赖的 **Model Context Protocol（MCP `2024-11-05` / `2025-03-26`）JSON-RPC 2.0 `stdio` 服务端**（`src/cool_breeze/mcp_server.py`），直接对接共享的 SQLite WAL+FTS5 数据库（`data/breeze_memory.db`），让 **Linger / Claude Desktop / OpenAI Codex / Antigravity / Cursor** 无需编写任何胶水代码即可调用 Cool Breeze 的 5 项标准工具与 2 项只读资源：

| MCP 能力类型 | 名称 / URI | 职责与安全护栏 |
| :--- | :--- | :--- |
| **Tool** | `get_focus_and_status` | 读取当前专注态、活跃规则列表、延后队列计数、近期记忆摘要与可选 NPU/硬件探针 |
| **Tool** | `list_deferred_alerts` | 预览（`flush_now=false`）或原子提取（`flush_now=true`）专注期延后提醒 |
| **Tool** | `search_working_memory` | 按中英关键词/实体检索 SQLite FTS5 跨源工作记忆（附 `privacy_sensitive` 标记） |
| **Tool** | `manage_dynamic_rules` | 执行自然语言动态规则指令（`apply_nl` / `list` / `undo` / `remove` / `clear`），完整继承疑问句守卫、子句级 `force_mute` 与 `urgency=5` 护栏 |
| **Tool** | `ingest_external_signal` | 安全注入外部信号并自动经 `TraceAnonymizer` 脱敏，拒绝伪造 `fg_chat`，强制音视频隐私标记并仅允许回环 Webhook 转发（防 SSRF） |
| **Resource** | `cool-breeze://status/live` | 实时专注态、记忆与延后队列 JSON 快照 |
| **Resource** | `cool-breeze://rules/active` | 当前生效动态规则与撤销状态 JSON |

### 开箱即用 `mcpServers` 客户端配置（可直接粘贴）

```json
{
  "mcpServers": {
    "cool-breeze": {
      "command": "cool-breeze",
      "args": [
        "mcp",
        "--db", "data/breeze_memory.db",
        "--webhook-url", "http://127.0.0.1:8765/events"
      ]
    }
  }
}
```

> 也可直接通过 `python -m cool_breeze.mcp_server` 启动；所有 JSON-RPC 帧走 `stdout`、绝不打印杂散日志，完整兼容 Windows `ProactorEventLoop` 与 UTF-8 中文载荷。

---

## 5. 硬件与本地推理后端最佳实践（Intel Core Ultra 5 225H + Arc 130T + AI Boost NPU）

### 5.1 `llama.cpp` Vulkan 单槽位启动命令（Arc 130T 16GB iGPU）

```powershell
# 规避旧版 Intel Arc Vulkan 驱动 coopmat 批处理数值异常，并锁死单槽位 -np 1
$env:GGML_VK_DISABLE_COOPMAT = "1"
D:\魔搭\runtime\llama-vulkan\llama-server.exe `
  -m D:\魔搭\models\Qwen3-4B-Instruct-2507-Q4_K_M.gguf `
  --host 127.0.0.1 --port 8080 -ngl 99 -fa on -np 1
```

### 5.2 启用 `2B-Lite` 神经 L1（OpenVINO Intel AI Boost NPU / ONNX CPU INT8）

```bash
# 1. 安装可选 [neural] 依赖（不影响零 GPU 创空间容器的轻量化主依赖）
pip install -e ".[neural]"

# 2. 将 BAAI/bge-small-zh-v1.5（FP32 model.onnx + 可选 model_quantized.onnx + tokenizer.json）放入：
#    models/bge-small-zh-v1.5/ （或设置环境变量 COOL_BREEZE_MODEL_DIR）

# 3. 探针核验 NPU 与本地 LLM 连通性（严格不碰 GPU/DML，零显存争抢）
cool-breeze probe --neural-model-dir models/bge-small-zh-v1.5

# 4. 一键运行词法 vs 神经 L1 全量消融对比与真机异构 S7 四臂验证
cool-breeze bench --suite v2 --ablate-neural --neural-model-dir models/bge-small-zh-v1.5
python scripts/verify_live_s7_adversarial.py --arms lexical_sim neural_sim lexical_live_llm neural_live_llm --neural-model-dir models/bge-small-zh-v1.5 --launch-llama-server --llama-server-bin D:\魔搭\runtime\llama-vulkan\llama-server.exe --model-path D:\魔搭\models\Qwen3-4B-Instruct-2507-Q4_K_M.gguf
```

> **Windows Intel AI Boost NPU 实机工程避坑记录**：
> 1. **NPU 优先加载 FP32 `model.onnx`（自动编译为原生 NPU FP16，`4.4–6.0 ms`）**：实测 Optimum 动态 QDQ uint8 量化模型（`model_quantized.onnx`）在 Intel NPU 上会出现余弦相似度坍缩至 `~0.93` 且耗时劣化 11×（`52ms`），而在 ONNX Runtime CPU 上 INT8 精度完全正常（`1.9ms`）；`NeuralEmbeddingBackend` 已自动按 Tier 分别优选 `model.onnx`（NPU）与 `model_quantized.onnx`（CPU）。
> 2. **驱动版本与 OpenVINO ABI 对齐**：若 Windows Intel AI Boost 驱动为 2024 年版本（如 `32.0.100.3103`），推荐安装 `openvino==2024.6.0`（可即时识别 `NPU` 设备）；新版 OpenVINO 2026+ 需配合更新后的 2025/2026 NPU 驱动，否则会自动安全降级至 Tier 2 `onnx_cpu`。
