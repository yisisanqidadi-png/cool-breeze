# Cool Breeze 外部 Agent 桥接与部署集成指南（Integration & Linger Bridge Guide）

> **适用版本**: `Cool Breeze v0.4.0`（ModelScope AIHT2027 Track 5.1）  
> **设计哲学**: **零侵入解耦桥接（Zero-Invasive Decoupled Bridge）**——Cool Breeze 作为前置高频信号漏斗与低并发认知护盾独立运行，通过标准 HTTP Webhook、WebSocket/REST API 与 OpenAI-Compatible 协议与外部 Personal Agent（如 Simplex AI **Linger**）、CI/CD 管道及穿戴式设备解耦协作，无需修改上游 Agent 内核源码。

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

## 4. 硬件与本地推理后端最佳实践（Intel Core Ultra 5 225H + Arc 130T + AI Boost NPU）

### 4.1 `llama.cpp` Vulkan 单槽位启动命令（Arc 130T 16GB iGPU）

```powershell
# 规避旧版 Intel Arc Vulkan 驱动 coopmat 批处理数值异常，并锁死单槽位 -np 1
$env:GGML_VK_DISABLE_COOPMAT = "1"
D:\魔搭\runtime\llama-vulkan\llama-server.exe `
  -m D:\魔搭\models\Qwen3-4B-Instruct-2507-Q4_K_M.gguf `
  --host 127.0.0.1 --port 8080 -ngl 99 -fa on -np 1
```

### 4.2 启用 `2B-Lite` 神经 L1（OpenVINO NPU / ONNX CPU INT8）

```bash
# 1. 安装可选 [neural] 依赖（不影响零 GPU 创空间容器的轻量化主依赖）
pip install -e ".[neural]"

# 2. 将 BAAI/bge-small-zh-v1.5（OpenVINO IR .xml/.bin 或 ONNX + tokenizer.json）放入：
#    models/bge-small-zh-v1.5/

# 3. 探针核验 NPU 与本地 LLM 连通性（严格不碰 GPU/DML，零显存争抢）
cool-breeze probe --neural-model-dir models/bge-small-zh-v1.5

# 4. 一键运行词法 vs 神经 L1 全量消融对比
cool-breeze bench --suite v2 --ablate-neural --neural-model-dir models/bge-small-zh-v1.5
```
