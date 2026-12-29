"""Dual-mode async controller powering Cool Breeze's live & demo-replay Web dashboard.

Supports two operating modes from one unified runtime codebase:
- `demo_replay`: Zero-GPU interactive replay (ideal for ModelScope Studio & offline
  ablation demos). Streams BreezeBench-v1 S1-S5 (including S5 post-delivery feedback
  hooks), mini_burst, or opt-in local anonymized captures through a real
  `CoolBreezeRuntime` on `ScaledClock` + calibrated `ThrottledSimProvider`, while
  accepting live P0 foreground chat, focus switches, burst injections, and closed-loop
  feedback (`useful`/`snooze`/`suppress`).
- `local_live`: Real-time Windows AI PC console connecting `CoolBreezeRuntime` to a
  local OpenAI-compatible inference server (Arc 130T `llama.cpp` Vulkan / Ollama)
  with persistent SQLite WAL/FTS5 memory (hydrated on startup) and optional read-only
  local adapters (`WindowsFocusAdapter`, `WorkspaceWatchAdapter`, `TraceRecorder`).
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import math
import re
import secrets
import sys
from collections import deque
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field

from cool_breeze.adapters import (
    AdapterManager,
    AnonymizerConfig,
    SystemTelemetryAdapter,
    TraceRecorder,
    TraceRecorderConfig,
    WindowsFocusAdapter,
    WorkspaceWatchAdapter,
    build_multimodal_demo_events,
)
from cool_breeze.core import (
    Clock,
    CoolBreezeRuntime,
    DeferredAlert,
    EventEpisode,
    EventSource,
    FocusState,
    LLMChunk,
    LLMRequest,
    LLMResult,
    Priority,
    RawEvent,
    RealClock,
    ReplayConfig,
    RuleAction,
    RuleActionType,
    RuleExecutionResult,
    ScaledClock,
    SlotEvent,
    SlotEventKind,
    UserFeedback,
    extract_llm_rule_actions,
    load_jsonl_events,
    parse_chat_rule_actions,
)
from cool_breeze.core.config import (
    LiveConfig,
    load_live_config,
    resolve_default_config_path,
)
from cool_breeze.eval import (
    DEFAULT_SCENARIOS,
    V2_SCENARIOS,
    ScenarioId,
    build_scenario,
)
from cool_breeze.funnel import (
    BilingualLexicalBackend,
    EmbeddingBackend,
    L1Evaluation,
    L2Outcome,
    NeuralEmbeddingBackend,
    NeuralEmbeddingConfig,
)
from cool_breeze.llm import (
    LLMProvider,
    OpenAICompatConfig,
    OpenAICompatProvider,
    ThrottledSimProvider,
)
from cool_breeze.llm.openai_compat import ProviderHTTPError, ProviderStreamError

DashboardMode = Literal["demo_replay", "local_live"]
DemoProviderBackend = Literal["sim", "modelscope_api"]
DemoApiScope = Literal["p0_chat", "all"]
DEFAULT_MODELSCOPE_API_BASE_URL = "https://api-inference.modelscope.cn/v1"
DEFAULT_MODELSCOPE_API_MODEL = "Qwen/Qwen3-8B"
DEFAULT_MODELSCOPE_API_MODELS: tuple[str, ...] = (
    "Qwen/Qwen3-8B",
    "Qwen/Qwen3-32B",
    "Qwen/Qwen2.5-7B-Instruct",
    "Qwen/Qwen2.5-32B-Instruct",
    "Qwen/Qwen3-4B-Instruct-2507",
)
_SAFE_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/\-]{1,119}$")
_THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?(?:</think>|$)", re.IGNORECASE)
InjectPreset = Literal[
    "noise_burst",
    "subtle_urgent",
    "explicit_outage",
    "routine_work",
    "telemetry_spike",
    "voice_urgent",
    "glasses_vision",
    "custom",
]
FeedbackKind = Literal["useful", "snooze", "suppress"]

_MAX_GANTT_SPANS = 360
_MAX_DECISIONS = 140
_MAX_CHAT_MESSAGES = 80
_MAX_ACTIVITY_LOG = 160
_MAX_P0_SAMPLES = 200
_MAX_DELIVERED_DIGESTS = 50
_MAX_RECENT_OBSERVATIONS = 24
_MAX_P0_CONTEXT_CHARS = 1800

INTERACTIVE_P0_SYSTEM_PROMPT = (
    "你是 Cool Breeze（清风），运行在用户本地电脑上的冷静、克制、诚实的个人信号总督。\n"
    "硬性准则：\n"
    "1. 只依据下方 [LIVE SYSTEM STATE] 提供的真实数据与记忆作答，绝不编造不存在的告警、会议或事件；没有的信息直接说明。\n"
    "2. 你仅有只读信息观测与过滤规则管理权限，绝不承诺帮你打开文件、操控桌面图标、操作其他软件或直接查看屏幕画面。\n"
    "3. 用简洁、清晰的中文直接回答，避免堆砌表情符号和废话寒暄。\n"
    "4. 若 [LIVE SYSTEM STATE] 中尚无 [RECENT RULE RECEIPT]，且用户本次明确要求调整/屏蔽/关注/设置VIP/切换专注态/查看或撤销过滤规则，"
    "请在正常中文回复末尾附一段严格 JSON 块（仅支持白名单 action: add_rule/remove_rule/undo_last/clear_rules/list_rules/set_focus；"
    "rule_kind: mute_channel/mute_source/mute_topic/watch_keyword/add_vip）：\n"
    "[RULE_ACTIONS]\n"
    '[{"action":"add_rule","rule_kind":"mute_topic","target":"关键词","ttl_minutes":60,"force_mute":false}]\n'
    "[/RULE_ACTIONS]\n"
    "普通问答或已包含 [RECENT RULE RECEIPT] 时，禁止输出 [RULE_ACTIONS] 块。"
)


def _sanitize_p0_snippet(text: str, limit: int = 120) -> str:
    """Collapse whitespace and escape delimiter brackets in untrusted observed text."""
    cleaned = " ".join(str(text or "").split())
    cleaned = cleaned.replace("[", "(").replace("]", ")")
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: max(1, limit - 1)].rstrip() + "…"
_MAX_RUNTIME_HISTORY = 200
_WS_CLIENT_QUEUE_MAX = 256


_USER_RULE_INTENT_RE = re.compile(
    r"(?:静默|静音|屏蔽|勿扰|别提醒|不再提醒|别再|不再给我|别给我|不要给我|不想看|过滤|挡掉|关注|盯紧|提权|设为\s*vip|加\s*vip|取消|撤销|清空|删除|移除|查看|列出|切到|切换|进入|回到)"
    r"|\b(?:mute|silence|block|filter|hide|watch|vip|undo|clear|remove|delete|list|focus|deep_work|in_meeting|idle)\b",
    re.IGNORECASE,
)


@functools.lru_cache(maxsize=1)
def _cached_builtin_scenarios() -> tuple[dict[str, Any], ...]:
    items: list[dict[str, Any]] = []
    for sc in V2_SCENARIOS:
        ds = build_scenario(sc)
        items.append(
            {
                "id": sc.value,
                "title": ds.title,
                "description": ds.description,
                "event_count": len(ds.events),
                "kind": "breezebench_v1" if sc in DEFAULT_SCENARIOS else "breezebench_v2",
            }
        )
    items.append(
        {
            "id": "multimodal_demo_v1",
            "title": "4-Modality Hardware & Host Demo (Text + Telemetry + Voice + Vision)",
            "description": "4 模态综合演练：办公文本 + 本机系统遥测/专注态 + 麦克风语音 + 摄像头/智能眼镜视觉。",
            "event_count": len(build_multimodal_demo_events()),
            "kind": "multimodal_demo",
        }
    )
    return tuple(items)


class DashboardConfig(BaseModel):
    """Configuration for `DashboardController`."""

    model_config = ConfigDict(extra="forbid")

    mode: DashboardMode = "demo_replay"
    repo_root: Path = Field(default_factory=lambda: Path(__file__).resolve().parents[3])
    replay_config_path: Path | None = None
    default_scenario: str = ScenarioId.S3_PREEMPTION.value
    default_speedup: float = Field(default=10.0, ge=0.5, le=60.0)
    enable_preemption: bool = True
    enable_l1: bool = True
    l1_backend: Literal["lexical", "neural"] = "lexical"
    neural_model_dir: Path | None = None
    # Explicitly opt-in to replaying local `data/captures/*.jsonl` in local demo_replay sessions
    allow_local_captures: bool = False
    allow_non_loopback: bool = False
    trusted_hosts: list[str] = Field(default_factory=list)
    # Optional ModelScope Studio free API-Inference toggle (`demo_replay` only; off by default)
    api_inference_base_url: str = DEFAULT_MODELSCOPE_API_BASE_URL
    api_inference_model: str = DEFAULT_MODELSCOPE_API_MODEL
    api_inference_api_key: str | None = Field(default=None, repr=False)
    api_inference_max_calls_per_session: int = Field(default=40, ge=1, le=500)
    api_inference_allowed_models: list[str] = Field(
        default_factory=lambda: list(DEFAULT_MODELSCOPE_API_MODELS)
    )
    # Local live mode settings (ignored in demo_replay for safe public hosting)
    local_base_url: str = "http://127.0.0.1:8080/v1"
    local_model: str = "Qwen3-4B-Instruct-2507-Q4_K_M"
    local_api_key: str = "local-no-key"
    local_memory_db: Path | None = None
    enable_focus_adapter: bool = True
    enable_telemetry_adapter: bool = False
    watch_paths: list[Path] = Field(default_factory=list)
    enable_trace_recorder: bool = False
    capture_dir: Path | None = None


@dataclass(slots=True)
class _ActiveGanttSpan:
    span_id: str
    request_id: str
    priority: int
    priority_name: str
    slot_id: int
    start_ms: int
    end_ms: int | None
    status: str
    detail: str
    preempted_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "span_id": self.span_id,
            "request_id": self.request_id,
            "priority": self.priority,
            "priority_name": self.priority_name,
            "slot_id": self.slot_id,
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "status": self.status,
            "detail": self.detail,
            "preempted_count": self.preempted_count,
        }


def _nearest_rank_percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil((pct / 100.0) * len(ordered)))
    return round(ordered[min(rank - 1, len(ordered) - 1)], 1)


def _is_path_within(candidate: Path, base: Path) -> bool:
    try:
        candidate.resolve().relative_to(base.resolve())
        return True
    except ValueError:
        return False


def _validate_api_inference_base_url(url: str) -> str:
    cleaned = url.strip().rstrip("/")
    parsed = urlsplit(cleaned)
    host = (parsed.hostname or "").strip().lower()
    if parsed.scheme == "https" and bool(host):
        return cleaned
    if parsed.scheme == "http" and host in {"127.0.0.1", "localhost", "::1"}:
        return cleaned
    raise ValueError("api_inference_base_url must be an HTTPS URL (or loopback HTTP for tests)")


class SwitchableDemoProvider:
    """Zero-restart `demo_replay` provider switching between Sim and ModelScope API-Inference.

    Defaults to zero-cost deterministic `ThrottledSimProvider`. When the visitor enables
    ModelScope API-Inference, P0 chat (or all requests in `scope="all"`) streams from the
    live Qwen endpoint while gracefully falling back to `sim` on rate-limit/network errors
    so interactive Studio preemption demos never crash.
    """

    def __init__(
        self,
        sim_provider: ThrottledSimProvider,
        *,
        on_fallback: Callable[[str], None] | None = None,
    ) -> None:
        self._sim = sim_provider
        self._api: OpenAICompatProvider | None = None
        self._scope: DemoApiScope = "p0_chat"
        self._model_id: str = DEFAULT_MODELSCOPE_API_MODEL
        self._max_calls: int | None = None
        self._calls_used: int = 0
        self._last_error: str | None = None
        self._on_fallback = on_fallback

    @property
    def name(self) -> str:
        if self._api is None:
            return self._sim.name
        scope_tag = "P0真模型" if self._scope == "p0_chat" else "全链路真模型"
        return f"modelscope:{self._model_id} [{scope_tag}]"

    @property
    def is_api_active(self) -> bool:
        return self._api is not None

    @property
    def calls_used(self) -> int:
        return self._calls_used

    @property
    def max_calls(self) -> int | None:
        return self._max_calls

    @property
    def last_error(self) -> str | None:
        return self._last_error

    def rebind_sim(self, sim_provider: ThrottledSimProvider, *, clock: Clock) -> None:
        self._sim = sim_provider
        if self._api is not None:
            self._api._clock = clock

    def set_api_provider(
        self,
        api_provider: OpenAICompatProvider | None,
        *,
        model_id: str = DEFAULT_MODELSCOPE_API_MODEL,
        scope: DemoApiScope = "p0_chat",
        max_calls: int | None = None,
        reset_counter: bool = False,
    ) -> OpenAICompatProvider | None:
        prev = self._api
        self._api = api_provider
        self._model_id = model_id
        self._scope = scope
        self._max_calls = max_calls
        self._last_error = None
        if reset_counter:
            self._calls_used = 0
        return prev

    async def aclose_api(self) -> None:
        prev = self._api
        self._api = None
        if prev is not None:
            with contextlib.suppress(Exception):
                await prev.aclose()

    def _notify_fallback(self, reason: str) -> None:
        self._last_error = reason
        if self._on_fallback is not None:
            with contextlib.suppress(Exception):
                self._on_fallback(reason)

    async def stream_generate(self, request: LLMRequest) -> AsyncIterator[LLMChunk]:
        api = self._api
        should_use_api = api is not None and (
            self._scope == "all" or request.priority == Priority.P0_FOREGROUND
        )
        if not should_use_api or api is None:
            async for chunk in self._sim.stream_generate(request):
                yield chunk
            return

        if self._max_calls is not None and self._calls_used >= self._max_calls:
            self._notify_fallback(
                f"本会话免费真模型体验额度（{self._max_calls}次）已达上限，已自动切回仿真"
            )
            async for chunk in self._sim.stream_generate(request):
                yield chunk
            return

        self._calls_used += 1
        emitted_any = False
        try:
            async for chunk in api.stream_generate(request):
                emitted_any = True
                yield chunk
            self._last_error = None
            return
        except (asyncio.CancelledError, GeneratorExit):
            raise
        except (
            httpx.HTTPError,
            ProviderHTTPError,
            ProviderStreamError,
            OSError,
            TimeoutError,
            ValueError,
        ) as exc:
            if emitted_any:
                raise
            if isinstance(exc, ProviderHTTPError):
                reason = f"HTTP {exc.status_code}"
            else:
                reason = type(exc).__name__
            self._notify_fallback(f"魔搭 API-Inference 暂不可用 ({reason})，已自动降级为仿真作答")
            first_delta = True
            async for chunk in self._sim.stream_generate(request):
                if (
                    first_delta
                    and request.priority == Priority.P0_FOREGROUND
                    and chunk.delta
                    and not chunk.is_final
                ):
                    first_delta = False
                    prefix = f"[魔搭 API-Inference 暂不可用 ({reason})，已自动降级仿真] "
                    yield chunk.model_copy(update={"delta": prefix + chunk.delta})
                else:
                    yield chunk


class DashboardController:
    """Async controller orchestrating `CoolBreezeRuntime` and live WebSocket telemetry."""

    def __init__(self, config: DashboardConfig | None = None) -> None:
        self._config = config or DashboardConfig()
        self._live_cfg: LiveConfig = self._load_base_live_config()
        self._replay_cfg: ReplayConfig = self._live_cfg.to_replay_config()
        self._lifecycle_lock = asyncio.Lock()

        self._runtime: CoolBreezeRuntime | None = None
        self._clock: Clock | None = None
        self._provider: LLMProvider | None = None
        self._demo_switch_provider: SwitchableDemoProvider | None = None
        self._demo_api_backend: DemoProviderBackend = "sim"
        self._demo_api_scope: DemoApiScope = "p0_chat"
        self._demo_api_model: str = self._config.api_inference_model
        self._demo_api_byok_key: str | None = None
        self._adapter_manager: AdapterManager | None = None
        self._recorder: TraceRecorder | None = None
        self._replay_task: asyncio.Task[None] | None = None
        self._metrics_task: asyncio.Task[None] | None = None
        self._focus_ttl_task: asyncio.Task[None] | None = None

        self._started = False
        self._replay_running = False
        self._replay_scenario_id: str = self._config.default_scenario
        self._replay_speedup: float = self._config.default_speedup
        self._replay_total_events: int = 0
        self._replay_published_events: int = 0
        fields_set = self._config.model_fields_set
        self._enable_preemption: bool = (
            self._config.enable_preemption
            if "enable_preemption" in fields_set
            else self._replay_cfg.scheduler.enable_preemption
        )
        self._enable_l1: bool = (
            self._config.enable_l1
            if "enable_l1" in fields_set
            else self._replay_cfg.l1.enabled
        )
        self._session_epoch_ms: int = 0
        self._inject_seq: int = 0
        self._span_seq: int = 0
        self._focus_generation: int = 0
        self._focus_timer_event_id: str | None = None

        # Scripted replay feedback hooks (e.g. S5_feedback_adaptation) triggered strictly AFTER delivery
        self._replay_feedback_hooks: dict[str, list[FeedbackKind]] = {}
        self._pending_deferred_hooks: dict[
            str, list[tuple[EventSource, str, str, list[FeedbackKind]]]
        ] = {}

        # Telemetry state (strictly bounded for multi-day local sessions)
        self._gantt_spans: deque[dict[str, Any]] = deque(maxlen=_MAX_GANTT_SPANS)
        self._open_spans_by_req: dict[str, _ActiveGanttSpan] = {}
        self._decisions: deque[dict[str, Any]] = deque(maxlen=_MAX_DECISIONS)
        self._decisions_by_ep: dict[str, dict[str, Any]] = {}
        self._chat_messages: deque[dict[str, Any]] = deque(maxlen=_MAX_CHAT_MESSAGES)
        self._activity_log: deque[dict[str, Any]] = deque(maxlen=_MAX_ACTIVITY_LOG)
        self._p0_latencies_ms: deque[float] = deque(maxlen=_MAX_P0_SAMPLES)
        self._p0_completed_total: int = 0
        self._deferred_alerts: list[dict[str, Any]] = []
        self._delivered_digests: deque[dict[str, Any]] = deque(maxlen=_MAX_DELIVERED_DIGESTS)
        self._suppressed_topics: dict[str, dict[str, Any]] = {}
        self._recent_observations: deque[dict[str, Any]] = deque(maxlen=_MAX_RECENT_OBSERVATIONS)
        self._raw_events_in: int = 0
        self._focus_state: FocusState = FocusState.IDLE
        self._last_l0_counters: tuple[int, int, int, int] = (0, 0, 0, 0)

        # WebSocket subscribers (drop-oldest bounded queues so slow tabs never block runtime)
        self._ws_queues: set[asyncio.Queue[dict[str, Any]]] = set()
        self._metrics_dirty = False

    def _load_base_live_config(self) -> LiveConfig:
        cfg_path = self._config.replay_config_path
        if cfg_path is None:
            default_mode = "live" if self._config.mode == "local_live" else "replay"
            cfg_path = resolve_default_config_path(self._config.repo_root, mode=default_mode)
        if cfg_path is not None and cfg_path.exists():
            return load_live_config(cfg_path)
        return LiveConfig(mode="live" if self._config.mode == "local_live" else "replay")

    @property
    def config(self) -> DashboardConfig:
        return self._config

    @property
    def mode(self) -> DashboardMode:
        return self._config.mode

    @property
    def ws_client_count(self) -> int:
        return len(self._ws_queues)

    def _rel_ms(self, ts_ms: int | None = None) -> int:
        now = ts_ms if ts_ms is not None else (self._clock.now_ms() if self._clock else 0)
        return max(0, int(now) - self._session_epoch_ms)

    def _reset_telemetry(self) -> None:
        self._gantt_spans.clear()
        self._open_spans_by_req.clear()
        self._decisions.clear()
        self._decisions_by_ep.clear()
        self._chat_messages.clear()
        self._activity_log.clear()
        self._p0_latencies_ms.clear()
        self._p0_completed_total = 0
        self._deferred_alerts.clear()
        self._delivered_digests.clear()
        self._suppressed_topics.clear()
        self._recent_observations.clear()
        self._replay_feedback_hooks.clear()
        self._pending_deferred_hooks.clear()
        self._raw_events_in = 0
        self._replay_total_events = 0
        self._replay_published_events = 0
        self._focus_state = FocusState.IDLE
        self._span_seq = 0
        self._last_l0_counters = (0, 0, 0, 0)

    def _hydrate_persisted_live_memory_sync(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Read persisted suppressed topics & pending deferred alerts from SQLite."""
        rt = self._runtime
        if rt is None or rt.memory_store is None:
            return [], []
        with rt.memory_store.lock:
            db = rt.memory_store.connection
            sup_rows = db.execute(
                """SELECT source, channel_id, topic_key, weight_bias, consecutive_suppress
                   FROM user_preferences
                   WHERE auto_suppressed = 1"""
            ).fetchall()
            def_rows = db.execute(
                """SELECT episode_id, topic_key, deferred_at_ms, decision_json
                   FROM deferred_alerts
                   WHERE flushed = 0
                   ORDER BY deferred_at_ms ASC"""
            ).fetchall()

        suppressed: list[dict[str, Any]] = []
        for row in sup_rows:
            suppressed.append(
                {
                    "source": str(row["source"]),
                    "channel_id": str(row["channel_id"]),
                    "topic_key": str(row["topic_key"]),
                    "weight_bias": round(float(row["weight_bias"]), 3),
                    "consecutive_suppress": int(row["consecutive_suppress"]),
                    "auto_suppressed": True,
                }
            )
        deferred: list[dict[str, Any]] = []
        for row in def_rows:
            title = "待跟进事项"
            summary = ""
            urgency = 3
            with contextlib.suppress(Exception):
                dec = json.loads(row["decision_json"])
                title = str(dec.get("title") or title)
                summary = str(dec.get("summary") or "")
                urgency = int(dec.get("urgency") or 3)
            deferred.append(
                {
                    "episode_id": str(row["episode_id"]),
                    "topic_key": str(row["topic_key"]),
                    "title": title,
                    "summary": summary,
                    "urgency": urgency,
                    "deferred_at_ms": self._rel_ms(int(row["deferred_at_ms"])),
                }
            )
        return suppressed, deferred

    async def _hydrate_persisted_live_memory(self) -> None:
        """Restore persisted suppressed topics & pending deferred alerts from SQLite on startup."""
        rt = self._runtime
        if rt is None or rt.memory_store is None:
            return
        suppressed, deferred = await rt.memory_store.run(self._hydrate_persisted_live_memory_sync)
        for item in suppressed:
            key = f"{item['source']}:{item['channel_id']}:{item['topic_key']}"
            self._suppressed_topics[key] = item
        self._deferred_alerts.extend(deferred)
        # Deterministically flush any already-aged offline deferred alerts before serving HTTP/WS.
        await rt.flush_aged_deferred_now()

    def _broadcast(self, msg_type: str, data: dict[str, Any]) -> None:
        payload = {"type": msg_type, "data": data}
        for q in list(self._ws_queues):
            if q.full():
                with contextlib.suppress(asyncio.QueueEmpty):
                    q.get_nowait()
            with contextlib.suppress(asyncio.QueueFull):
                q.put_nowait(payload)

    def _push_activity(self, kind: str, title: str, detail: str = "") -> None:
        entry = {
            "ts_ms": self._rel_ms(),
            "kind": kind,
            "title": title,
            "detail": detail,
        }
        self._activity_log.append(entry)
        self._broadcast("activity", entry)

    def subscribe_ws(self) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=_WS_CLIENT_QUEUE_MAX)
        self._ws_queues.add(q)
        return q

    def unsubscribe_ws(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        self._ws_queues.discard(q)

    def list_scenarios(self) -> list[dict[str, Any]]:
        if self._config.mode == "local_live":
            return []
        items: list[dict[str, Any]] = [dict(item) for item in _cached_builtin_scenarios()]
        mini = self._config.repo_root / "datasets" / "mini_burst_preemption.jsonl"
        if mini.exists():
            items.append(
                {
                    "id": "mini_burst_preemption",
                    "title": "Sprint 0/1 Mini Burst Preemption (520 events)",
                    "description": "520 条 12 分钟多源突发与前后台抢占迷你验证集。",
                    "event_count": 520,
                    "kind": "dataset_jsonl",
                }
            )
        # Local captures are only exposed when explicitly opted in via `allow_local_captures=True`
        if self._config.allow_local_captures:
            captures_dir = self._config.capture_dir or (
                self._config.repo_root / "data" / "captures"
            )
            if captures_dir.exists():
                for fp in sorted(captures_dir.glob("*.jsonl"), reverse=True)[:10]:
                    items.append(
                        {
                            "id": f"capture:{fp.name}",
                            "title": f"Real Capture: {fp.name}",
                            "description": "本机脱敏录制的真实工作流 JSONL 轨迹。",
                            "event_count": None,
                            "kind": "local_capture",
                        }
                    )
        return items

    def _load_scenario_events(
        self, scenario_id: str
    ) -> tuple[list[RawEvent], str, dict[str, list[FeedbackKind]], dict[int, list[str]]]:
        # 1. Built-in BreezeBench-v1 / v2 scenario (preserving feedback & mid-stream Chat rules!)
        for sc in V2_SCENARIOS:
            if scenario_id == sc.value:
                ds = build_scenario(sc)
                hooks: dict[str, list[FeedbackKind]] = {
                    k: list(v) for k, v in ds.feedback_hooks.items()
                }
                chat_hooks: dict[int, list[str]] = {
                    int(ts): list(cmds) for ts, cmds in ds.chat_rule_hooks.items()
                }
                return ds.events, ds.title, hooks, chat_hooks

        # 1b. Built-in 4-modality Track 5.1 showcase demo
        if scenario_id == "multimodal_demo_v1":
            mm_file = self._config.repo_root / "datasets" / "multimodal_demo_v1.jsonl"
            if mm_file.exists():
                return (
                    load_jsonl_events(mm_file, validate_monotonic=True),
                    "4-Modality Hardware & Host Demo",
                    {},
                    {},
                )
            return build_multimodal_demo_events(), "4-Modality Hardware & Host Demo", {}, {}

        # 2. Built-in mini_burst_preemption.jsonl
        if scenario_id == "mini_burst_preemption":
            mini = self._config.repo_root / "datasets" / "mini_burst_preemption.jsonl"
            if not mini.exists():
                raise ValueError("mini_burst_preemption.jsonl not found")
            return load_jsonl_events(mini, validate_monotonic=True), "Mini Burst Preemption", {}, {}

        # 3. Local captured JSONL (strictly opt-in & confined to captures_dir)
        if scenario_id.startswith("capture:"):
            if not self._config.allow_local_captures:
                raise ValueError(
                    "Local capture replay is disabled (pass allow_local_captures=True for local use)"
                )
            filename = scenario_id.split(":", 1)[1].strip()
            if (
                not filename
                or not filename.lower().endswith(".jsonl")
                or "/" in filename
                or "\\" in filename
                or ".." in filename
            ):
                raise ValueError("Invalid capture filename")
            captures_dir = (
                self._config.capture_dir or (self._config.repo_root / "data" / "captures")
            ).resolve()
            target = (captures_dir / filename).resolve()
            if not _is_path_within(target, captures_dir) or not target.is_file():
                raise ValueError(f"Capture file not found: {filename}")
            try:
                raw_events = load_jsonl_events(target, validate_monotonic=True)
            except Exception as exc:
                raise ValueError(f"Failed to parse capture trace: {filename}") from exc
            rebased: list[RawEvent] = []
            cur_ts = 0
            prev_ts = raw_events[0].timestamp_ms if raw_events else 0
            for idx, ev in enumerate(raw_events):
                if idx > 0:
                    delta = min(15_000, max(0, ev.timestamp_ms - prev_ts))
                    cur_ts += delta
                    prev_ts = ev.timestamp_ms
                rebased.append(ev.model_copy(update={"timestamp_ms": cur_ts}))
            return rebased, f"Real Capture ({filename})", {}, {}

        raise ValueError(f"Unknown scenario_id: {scenario_id!r}")

    def _on_slot_event(self, ev: SlotEvent) -> None:
        rel_ts = self._rel_ms(ev.timestamp_ms)
        req_id = ev.request_id
        prio_int = int(ev.priority)
        prio_name = ev.priority.name

        if ev.kind == SlotEventKind.STARTED:
            self._span_seq += 1
            prev_preempts = 0
            for existing in reversed(self._gantt_spans):
                if existing["request_id"] == req_id:
                    prev_preempts = int(existing.get("preempted_count", 0))
                    break
            span = _ActiveGanttSpan(
                span_id=f"sp-{self._span_seq}",
                request_id=req_id,
                priority=prio_int,
                priority_name=prio_name,
                slot_id=ev.slot_id if ev.slot_id is not None else 0,
                start_ms=rel_ts,
                end_ms=None,
                status="running",
                detail=ev.detail,
                preempted_count=prev_preempts,
            )
            self._open_spans_by_req[req_id] = span
            span_dict = span.to_dict()
            self._gantt_spans.append(span_dict)
            self._broadcast("gantt_span", span_dict)
        elif ev.kind in (
            SlotEventKind.PREEMPTED,
            SlotEventKind.COMPLETED,
            SlotEventKind.FAILED,
        ):
            open_span = self._open_spans_by_req.pop(req_id, None)
            status_map = {
                SlotEventKind.PREEMPTED: "preempted",
                SlotEventKind.COMPLETED: "completed",
                SlotEventKind.FAILED: "failed",
            }
            if open_span is not None:
                open_span.end_ms = max(open_span.start_ms + 1, rel_ts)
                open_span.status = status_map[ev.kind]
                if ev.kind == SlotEventKind.PREEMPTED:
                    open_span.preempted_count += 1
                if ev.detail:
                    open_span.detail = ev.detail
                updated = open_span.to_dict()
                for idx in range(len(self._gantt_spans) - 1, -1, -1):
                    if self._gantt_spans[idx]["span_id"] == open_span.span_id:
                        self._gantt_spans[idx] = updated
                        break
                self._broadcast("gantt_span", updated)
            if ev.kind == SlotEventKind.PREEMPTED:
                self._push_activity(
                    "preempt",
                    f"⚡ 流式抢占: {req_id} ({prio_name})",
                    ev.detail or "低优先级推理被即时取消释放槽位",
                )
        elif ev.kind == SlotEventKind.SHED:
            self._span_seq += 1
            shed_dict = {
                "span_id": f"sp-{self._span_seq}",
                "request_id": req_id,
                "priority": prio_int,
                "priority_name": prio_name,
                "slot_id": 0,
                "start_ms": rel_ts,
                "end_ms": rel_ts + 40,
                "status": "shed",
                "detail": ev.detail or "budget_shed",
                "preempted_count": 0,
            }
            self._gantt_spans.append(shed_dict)
            self._broadcast("gantt_span", shed_dict)

        self._metrics_dirty = True

    def _on_focus_change(self, state: FocusState, event: RawEvent) -> None:
        self._focus_state = state
        if event.event_id != self._focus_timer_event_id:
            self._focus_generation += 1
            self._cancel_focus_ttl_timer()
        self._broadcast(
            "focus_change",
            {
                "focus_state": state.value,
                "ts_ms": self._rel_ms(event.timestamp_ms),
                "detail": event.content[:120],
            },
        )
        self._push_activity("focus", f"专注态切换 → {state.value}", event.content[:100])
        self._metrics_dirty = True

    def _on_l1_eval(self, ev: L1Evaluation) -> None:
        raw_line = (
            ev.episode.merged_text.splitlines()[0]
            if ev.episode.merged_text.strip()
            else "(empty)"
        )
        status = (
            f"dropped:{ev.dropped_reason or 'low_score'}"
            if not ev.should_escalate
            else ("promoted_p1" if ev.promoted else "passed_l2")
        )
        self._recent_observations.append(
            {
                "ts_ms": self._rel_ms(ev.episode.window_end_ms),
                "source": ev.episode.source.value,
                "channel_id": ev.episode.channel_id,
                "status": status,
                "score": round(ev.score, 2),
                "preview": _sanitize_p0_snippet(raw_line, 96),
            }
        )
        if not ev.should_escalate:
            reason = ev.dropped_reason or "low_score"
            if reason == "auto_suppressed":
                self._push_activity(
                    "l1_suppress",
                    f"🔇 L1 自动静默拦截 ({ev.episode.source.value}:{ev.episode.channel_id})",
                    f"0 Token · topic={ev.topic_key}",
                )
            elif reason == "dynamic_rule_muted":
                self._push_activity(
                    "rule_mute",
                    f"🎛️ 动态规则静默拦截 ({ev.episode.source.value}:{ev.episode.channel_id})",
                    f"0 Token · {_sanitize_p0_snippet(raw_line, 70)}",
                )
        elif ev.promoted:
            self._push_activity(
                "l1_promote",
                f"🚀 L1 隐蔽急事提权 P1 ({ev.score:.2f} · {ev.scoring_ms:.2f}ms)",
                raw_line[:90],
            )
        self._metrics_dirty = True

    def _record_bounded_decision(self, record: dict[str, Any]) -> None:
        """Append to bounded `_decisions` deque while evicting matching `_decisions_by_ep` key."""
        if self._decisions.maxlen is not None and len(self._decisions) >= self._decisions.maxlen:
            oldest = self._decisions.popleft()
            self._decisions_by_ep.pop(oldest["episode_id"], None)
        self._decisions.append(record)
        self._decisions_by_ep[record["episode_id"]] = record

    def _apply_scripted_hooks(
        self,
        *,
        episode_id: str,
        source: EventSource,
        channel_id: str,
        topic_key: str,
        kinds: list[FeedbackKind],
    ) -> None:
        for kind in kinds:
            with contextlib.suppress(Exception):
                self.apply_feedback(
                    episode_id=episode_id,
                    kind=kind,
                    source=source,
                    channel_id=channel_id,
                    topic_key=topic_key,
                    note="scripted_scenario_feedback",
                )

    def _on_decision(self, outcome: L2Outcome) -> None:
        dec = outcome.decision
        ep = outcome.episode
        is_auto_sup = False
        if self._runtime is not None and self._runtime.preference_engine is not None:
            sig = self._runtime.preference_engine.get_signal(
                ep.source, ep.channel_id, outcome.topic_fingerprint
            )
            is_auto_sup = sig.auto_suppressed

        record = {
            "episode_id": dec.episode_id,
            "ts_ms": self._rel_ms(),
            "source": ep.source.value,
            "channel_id": ep.channel_id,
            "topic_key": outcome.topic_fingerprint,
            "action": dec.action.value,
            "urgency": dec.urgency,
            "title": dec.title,
            "summary": dec.summary,
            "reasoning": dec.reasoning,
            "related_memory_ids": list(dec.related_memory_ids),
            "latency_ms": round(dec.latency_ms, 1),
            "prompt_tokens": dec.prompt_tokens,
            "completion_tokens": dec.completion_tokens,
            "cooldown_suppressed": bool(outcome.cooldown and outcome.cooldown.suppressed),
            "feedback_history": [],
            "auto_suppressed": is_auto_sup,
        }
        self._record_bounded_decision(record)
        if outcome.deferred is not None:
            self._deferred_alerts.append(
                {
                    "episode_id": dec.episode_id,
                    "topic_key": outcome.topic_fingerprint,
                    "title": dec.title,
                    "summary": dec.summary,
                    "urgency": dec.urgency,
                    "deferred_at_ms": self._rel_ms(outcome.deferred.deferred_at_ms),
                }
            )
        self._broadcast("decision", record)

        # Trigger scripted scenario feedback hooks ONLY on actual delivery (matching eval/runner.py)
        if self._replay_feedback_hooks:
            matched_kinds: list[FeedbackKind] = []
            for raw_eid in ep.event_ids:
                kinds = self._replay_feedback_hooks.pop(raw_eid, None)
                if kinds:
                    matched_kinds.extend(kinds)
            if matched_kinds:
                if dec.action.value == "interrupt":
                    self._apply_scripted_hooks(
                        episode_id=dec.episode_id,
                        source=ep.source,
                        channel_id=ep.channel_id,
                        topic_key=outcome.topic_fingerprint,
                        kinds=matched_kinds,
                    )
                elif outcome.deferred is not None:
                    self._pending_deferred_hooks.setdefault(dec.episode_id, []).append(
                        (ep.source, ep.channel_id, outcome.topic_fingerprint, matched_kinds)
                    )

        self._metrics_dirty = True

    def _on_deferred_flush(self, flushed: list[DeferredAlert]) -> None:
        flushed_ids = {a.episode_id for a in flushed}
        self._deferred_alerts = [
            item for item in self._deferred_alerts if item["episode_id"] not in flushed_ids
        ]
        payload = {
            "ts_ms": self._rel_ms(),
            "count": len(flushed),
            "delivered_live_clients": len(self._ws_queues),
            "items": [
                {
                    "episode_id": a.episode_id,
                    "title": a.decision.title,
                    "summary": a.decision.summary,
                    "urgency": a.decision.urgency,
                }
                for a in flushed
            ],
        }
        # Always retain full flushed digest payload so reconnecting tabs never lose offline flushes.
        self._delivered_digests.append(payload)
        self._broadcast("digest_flush", payload)
        self._push_activity(
            "digest",
            f"📬 专注态切回 IDLE：原子冲刷 {len(flushed)} 条延后摘要",
            "、".join(a.decision.title for a in flushed[:3]),
        )

        # Fire scripted post-delivery feedback hooks for any flushed deferred episodes (e.g. S5!)
        for alert in flushed:
            pending = self._pending_deferred_hooks.pop(alert.episode_id, None)
            if pending:
                for src, ch, topic_fp, kinds in pending:
                    self._apply_scripted_hooks(
                        episode_id=alert.episode_id,
                        source=src,
                        channel_id=ch,
                        topic_key=topic_fp,
                        kinds=kinds,
                    )

        self._metrics_dirty = True

    def _on_result(self, episode: EventEpisode, result: LLMResult) -> None:
        is_fg = (
            episode.priority == Priority.P0_FOREGROUND
            or episode.source == EventSource.FOREGROUND_CHAT
        )
        if is_fg:
            self._p0_completed_total += 1
            self._p0_latencies_ms.append(result.total_latency_ms)
            entry = {
                "request_id": result.request_id,
                "ts_ms": self._rel_ms(),
                "role": "assistant",
                "query": episode.merged_text[:200],
                "reply": result.content,
                "queue_wait_ms": round(result.queue_wait_ms, 1),
                "ttft_ms": round(result.ttft_ms, 1),
                "total_latency_ms": round(result.total_latency_ms, 1),
                "preempted_count": result.preempted_count,
                "origin": "trace",
            }
            self._chat_messages.append(entry)
            self._broadcast("chat_reply", entry)
            self._metrics_dirty = True

    def _trim_runtime_history(self) -> None:
        """Keep `CoolBreezeRuntime` in-memory audit lists bounded during long-running local_live sessions."""
        rt = self._runtime
        if rt is None:
            return
        for attr in ("results", "decisions", "l1_evaluations", "flushed_digests", "errors"):
            buf = getattr(rt, attr, None)
            if isinstance(buf, list) and len(buf) > _MAX_RUNTIME_HISTORY:
                del buf[: len(buf) - _MAX_RUNTIME_HISTORY]

    def _build_metrics_snapshot(self) -> dict[str, Any]:
        rt = self._runtime
        l0 = rt.coalescer.stats if rt is not None else None
        l1 = rt.l1_scorer.stats if (rt is not None and rt.l1_scorer is not None) else None
        l2 = rt.l2_decider.stats if (rt is not None and rt.l2_decider is not None) else None
        pool_stats = rt.pool.stats() if rt is not None else {}

        p0_list = list(self._p0_latencies_ms)
        avg_l1_ms = round(l1.avg_scoring_ms, 3) if l1 is not None else 0.0
        raw_total = max(self._raw_events_in, l0.total_in if l0 is not None else 0)
        llm_calls = int(pool_stats.get("completed", 0)) + int(pool_stats.get("preempted", 0))

        return {
            "mode": self._config.mode,
            "runtime_state": rt.state.value if rt is not None else "stopped",
            "now_ms": self._rel_ms(),
            "focus_state": self._focus_state.value,
            "enable_preemption": self._enable_preemption,
            "enable_l1": self._enable_l1,
            "provider_name": (
                self._demo_switch_provider.name
                if self._demo_switch_provider is not None
                and self._demo_switch_provider.is_api_active
                else (self._provider.name if self._provider is not None else "uninitialized")
            ),
            "api_inference": self._api_inference_status(),
            "replay": {
                "running": self._replay_running,
                "scenario_id": self._replay_scenario_id,
                "speedup": self._replay_speedup,
                "published_events": self._replay_published_events,
                "total_events": self._replay_total_events,
            },
            "funnel": {
                "raw_events": raw_total,
                "l0_dropped_noise": l0.dropped_noise if l0 is not None else 0,
                "l0_dropped_duplicates": l0.dropped_duplicates if l0 is not None else 0,
                "l0_dropped_by_rule": l0.dropped_by_rule if l0 is not None else 0,
                "l0_episodes_emitted": l0.episodes_emitted if l0 is not None else 0,
                "l1_scored": l1.total_in if l1 is not None else 0,
                "l1_dropped_low_score": l1.dropped_low_score if l1 is not None else 0,
                "l1_dropped_suppressed": l1.dropped_suppressed if l1 is not None else 0,
                "l1_promoted_urgent": l1.promoted_urgent if l1 is not None else 0,
                "l1_passed_to_l2": l1.passed_to_l2 if l1 is not None else 0,
                "l1_avg_ms": avg_l1_ms,
                "l2_evaluated": l2.total_evaluated if l2 is not None else 0,
                "l2_interrupt": l2.interrupt_count if l2 is not None else 0,
                "l2_defer": l2.defer_digest_count if l2 is not None else 0,
                "l2_silent": l2.silent_log_count if l2 is not None else 0,
                "l2_cooldown_suppressed": l2.cooldown_suppressed_count if l2 is not None else 0,
                "deferred_pending": len(self._deferred_alerts),
                "deferred_flushed": l2.deferred_flushed_count if l2 is not None else 0,
            },
            "scheduler": {
                "active_slots": int(pool_stats.get("active_slots", 0)),
                "queue_depth": int(pool_stats.get("queue_depth", 0)),
                "completed": int(pool_stats.get("completed", 0)),
                "llm_attempts": llm_calls,
                "preempted": int(pool_stats.get("preempted", 0)),
                "promoted": int(pool_stats.get("promoted", 0)),
                "coalesced": int(pool_stats.get("coalesced", 0)),
                "shed": int(pool_stats.get("shed", 0)),
                "total_tokens": int(pool_stats.get("total_tokens", 0)),
                "wasted_tokens": int(pool_stats.get("wasted_tokens", 0)),
                "p0_count": self._p0_completed_total,
                "p0_p50_ms": _nearest_rank_percentile(p0_list, 50.0),
                "p0_p95_ms": _nearest_rank_percentile(p0_list, 95.0),
            },
            "ws_clients": len(self._ws_queues),
        }

    def _serialize_active_rules(self) -> list[dict[str, Any]]:
        rt = self._runtime
        if rt is None:
            return []
        rules = rt.rule_store.list_active(now_ms=rt.clock.now_ms())
        return [
            {
                "rule_id": r.rule_id,
                "kind": r.kind.value,
                "target": r.target,
                "source": r.source.value if r.source is not None else None,
                "force_mute": r.force_mute,
                "created_at_ms": r.created_at_ms,
                "expires_at_ms": r.expires_at_ms,
                "description": r.describe_zh(),
            }
            for r in rules
        ]

    def snapshot(self) -> dict[str, Any]:
        """Return complete dashboard state snapshot for REST /api/state and initial WS sync."""
        rt = self._runtime
        return {
            "metrics": self._build_metrics_snapshot(),
            "scenarios": self.list_scenarios(),
            "gantt_spans": list(self._gantt_spans),
            "decisions": list(self._decisions),
            "deferred_alerts": list(self._deferred_alerts),
            "delivered_digests": list(self._delivered_digests),
            "suppressed_topics": list(self._suppressed_topics.values()),
            "dynamic_rules": self._serialize_active_rules(),
            "rule_undo_available": rt.rule_store.undo_available if rt is not None else False,
            "chat_messages": list(self._chat_messages),
            "activity_log": list(self._activity_log),
        }

    async def _metrics_heartbeat_loop(self) -> None:
        while self._started:
            await asyncio.sleep(0.25)
            rt = self._runtime
            if rt is not None:
                l0 = rt.coalescer.stats
                cur_l0 = (
                    l0.total_in,
                    l0.dropped_noise,
                    l0.dropped_duplicates,
                    l0.dropped_by_rule,
                )
                if cur_l0 != self._last_l0_counters:
                    self._last_l0_counters = cur_l0
                    self._metrics_dirty = True
                if self._config.mode == "local_live":
                    self._trim_runtime_history()
            if self._metrics_dirty or self._open_spans_by_req or self._replay_running:
                self._metrics_dirty = False
                self._broadcast("metrics", self._build_metrics_snapshot())

    async def _build_and_start_runtime(
        self,
        *,
        clock: Clock,
        provider: LLMProvider,
        enable_preemption: bool,
        enable_l1: bool,
        memory_db_path: str | Path | None = None,
    ) -> CoolBreezeRuntime:
        sched_cfg = self._replay_cfg.scheduler.model_copy(
            update={"enable_preemption": enable_preemption}
        )
        l1_cfg = self._replay_cfg.l1.model_copy(update={"enabled": enable_l1})
        l2_cfg = self._replay_cfg.l2.model_copy(
            update={
                "bg_sim_output_tokens": self._replay_cfg.bg_output_tokens,
                "fg_sim_output_tokens": self._replay_cfg.fg_output_tokens,
            }
        )
        l1_backend: EmbeddingBackend = (
            NeuralEmbeddingBackend(
                config=NeuralEmbeddingConfig(model_dir=self._config.neural_model_dir)
            )
            if self._config.l1_backend == "neural"
            else BilingualLexicalBackend()
        )
        runtime = CoolBreezeRuntime(
            provider=provider,
            clock=clock,
            l0_config=self._replay_cfg.l0,
            l1_config=l1_cfg,
            l1_backend=l1_backend,
            l2_config=l2_cfg,
            scheduler_config=sched_cfg,
            working_memory_config=self._replay_cfg.working_memory,
            preference_config=self._replay_cfg.preference,
            memory_db_path=memory_db_path,
            memory_wal_mode=self._live_cfg.memory.wal_mode,
            enable_sprint1=True,
            on_slot_event=self._on_slot_event,
            on_focus_change=self._on_focus_change,
            on_l1_eval=self._on_l1_eval,
            on_decision=self._on_decision,
            on_deferred_flush=self._on_deferred_flush,
            on_result=self._on_result,
        )
        await runtime.start()
        return runtime

    def _cancel_focus_ttl_timer(self) -> None:
        task = self._focus_ttl_task
        self._focus_ttl_task = None
        self._focus_timer_event_id = None
        if task is not None and not task.done():
            task.cancel()

    async def _stop_runtime_unlocked(self) -> None:
        self._cancel_focus_ttl_timer()
        replay_task = self._replay_task
        self._replay_task = None
        self._replay_running = False
        if replay_task is not None and not replay_task.done():
            replay_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await replay_task

        if self._adapter_manager is not None:
            await self._adapter_manager.stop_all()
            self._adapter_manager = None

        if self._runtime is not None:
            await self._runtime.drain_and_stop()
            self._runtime = None

        if self._recorder is not None:
            await self._recorder.stop()
            self._recorder = None

        if isinstance(self._provider, OpenAICompatProvider):
            with contextlib.suppress(Exception):
                await self._provider.aclose()
        self._provider = None
        self._clock = None

    def _api_inference_status(self) -> dict[str, Any]:
        """Public status of the optional ModelScope API-Inference toggle (never exposes secrets)."""
        server_configured = bool((self._config.api_inference_api_key or "").strip())
        using_byok = bool(self._demo_api_byok_key)
        sw = self._demo_switch_provider
        active = bool(sw is not None and sw.is_api_active)
        allowed_models = list(self._config.api_inference_allowed_models)
        if self._demo_api_model and self._demo_api_model not in allowed_models:
            allowed_models.insert(0, self._demo_api_model)
        return {
            "supported": self._config.mode == "demo_replay",
            "server_configured": server_configured,
            "using_byok": using_byok,
            "active": active,
            "backend": "modelscope_api" if active else "sim",
            "scope": self._demo_api_scope,
            "model": self._demo_api_model,
            "allowed_models": allowed_models,
            "calls_used": sw.calls_used if sw is not None else 0,
            "calls_limit": sw.max_calls if sw is not None else None,
            "last_error": sw.last_error if sw is not None else None,
        }

    def _build_demo_api_provider(
        self,
        *,
        clock: Clock,
        model_id: str,
        api_key: str,
    ) -> OpenAICompatProvider:
        base_url = _validate_api_inference_base_url(self._config.api_inference_base_url)
        extra_body: dict[str, Any] = {}
        # Disable Qwen3 reasoning trace by default for crisp low-latency chat & JSON output
        if "qwen3" in model_id.lower() and "thinking" not in model_id.lower():
            extra_body["enable_thinking"] = False
        return OpenAICompatProvider(
            OpenAICompatConfig(
                base_url=base_url,
                model=model_id,
                api_key=api_key,
                timeout_sec=45.0,
                extra_body=extra_body,
                stream_include_usage=True,
                trust_env=None,
            ),
            clock=clock,
        )

    def _on_demo_api_fallback(self, reason: str) -> None:
        self._push_activity("warn", "⚠️ 魔搭 API-Inference 自动回退", reason)
        self._metrics_dirty = True

    async def configure_demo_provider(
        self,
        *,
        backend: DemoProviderBackend,
        scope: DemoApiScope = "p0_chat",
        model: str | None = None,
        api_key: str | None = None,
    ) -> dict[str, Any]:
        """Toggle `demo_replay` between zero-cost Sim and ModelScope API-Inference live."""
        async with self._lifecycle_lock:
            if self._config.mode != "demo_replay":
                raise ValueError(
                    "ModelScope API-Inference toggle is only available in demo_replay mode"
                )
            if not self._started or self._clock is None or self._demo_switch_provider is None:
                raise RuntimeError("Demo controller is not active")

            if backend == "sim":
                prev = self._demo_switch_provider.set_api_provider(None)
                if prev is not None:
                    with contextlib.suppress(Exception):
                        await prev.aclose()
                self._demo_api_backend = "sim"
                self._demo_api_byok_key = None
                self._push_activity(
                    "system",
                    "⚡ 已切回零费用确定性仿真模式",
                    f"Provider: {self._replay_cfg.provider_name}",
                )
                metrics = self._build_metrics_snapshot()
                self._broadcast("metrics", metrics)
                return {"status": "ok", "metrics": metrics}

            chosen_model = (model or self._demo_api_model or DEFAULT_MODELSCOPE_API_MODEL).strip()
            if not _SAFE_MODEL_ID_RE.match(chosen_model):
                raise ValueError(f"Invalid model identifier: {chosen_model!r}")

            cleaned_byok = (api_key or "").strip()
            server_key = (self._config.api_inference_api_key or "").strip()
            effective_key = cleaned_byok or self._demo_api_byok_key or server_key
            if not effective_key:
                raise ValueError(
                    "未检测到服务端 MODELSCOPE_API_KEY，请输入你自己的魔搭访问令牌（仅存当前会话内存）"
                )

            if cleaned_byok:
                self._demo_api_byok_key = cleaned_byok
            using_byok = bool(self._demo_api_byok_key)

            api_provider = self._build_demo_api_provider(
                clock=self._clock,
                model_id=chosen_model,
                api_key=effective_key,
            )
            max_calls = None if using_byok else self._config.api_inference_max_calls_per_session
            prev = self._demo_switch_provider.set_api_provider(
                api_provider,
                model_id=chosen_model,
                scope=scope,
                max_calls=max_calls,
                reset_counter=False,
            )
            if prev is not None:
                with contextlib.suppress(Exception):
                    await prev.aclose()

            self._demo_api_backend = "modelscope_api"
            self._demo_api_scope = scope
            self._demo_api_model = chosen_model
            scope_desc = "仅 P0 对话（回放保持零费用稳抢占）" if scope == "p0_chat" else "P0 + L2 全链路"
            self._push_activity(
                "system",
                f"✨ 已开启魔搭 API-Inference 真模型 ({chosen_model})",
                f"作用范围: {scope_desc} · 凭据来源: {'访客会话令牌' if using_byok else '创空间密钥'}",
            )
            metrics = self._build_metrics_snapshot()
            self._broadcast("metrics", metrics)
            return {"status": "ok", "metrics": metrics}

    async def start(self) -> None:
        """Start the dashboard controller according to `config.mode`."""
        async with self._lifecycle_lock:
            if self._started:
                return
            self._started = True
            self._reset_telemetry()
            try:
                if self._config.mode == "local_live":
                    clock = RealClock()
                    self._clock = clock
                    self._session_epoch_ms = clock.now_ms()
                    fields_set = self._config.model_fields_set
                    eff_base_url = (
                        self._config.local_base_url
                        if "local_base_url" in fields_set
                        else self._live_cfg.provider.base_url
                    )
                    eff_model = (
                        self._config.local_model
                        if "local_model" in fields_set
                        else self._live_cfg.provider.model
                    )
                    eff_api_key = (
                        self._config.local_api_key
                        if "local_api_key" in fields_set
                        else self._live_cfg.provider.api_key
                    )
                    use_sim_live = (
                        self._live_cfg.provider.kind == "sim"
                        and "local_base_url" not in fields_set
                    )
                    provider: LLMProvider
                    if use_sim_live:
                        provider = ThrottledSimProvider(
                            clock=clock,
                            name=self._live_cfg.provider.name,
                            ttft_ms=self._live_cfg.provider.ttft_ms,
                            prefill_tokens_per_sec=self._live_cfg.provider.prefill_tokens_per_sec,
                            decode_tokens_per_sec=self._live_cfg.provider.decode_tokens_per_sec,
                            default_output_tokens=self._live_cfg.provider.bg_output_tokens,
                        )
                    else:
                        provider = OpenAICompatProvider(
                            OpenAICompatConfig(
                                base_url=eff_base_url,
                                model=eff_model,
                                api_key=eff_api_key,
                                timeout_sec=self._live_cfg.provider.timeout_sec,
                                stream_include_usage=self._live_cfg.provider.stream_include_usage,
                                trust_env=self._live_cfg.provider.trust_env,
                            ),
                            clock=clock,
                        )
                    self._provider = provider
                    if self._config.local_memory_db is not None:
                        db_path: Path | str = self._config.local_memory_db
                    else:
                        raw_db = self._live_cfg.memory.db_path
                        if str(raw_db) == ":memory:":
                            db_path = ":memory:"
                        else:
                            cand = Path(raw_db)
                            db_path = cand if cand.is_absolute() else (self._config.repo_root / cand)
                    if isinstance(db_path, Path):
                        db_path.parent.mkdir(parents=True, exist_ok=True)
                    self._runtime = await self._build_and_start_runtime(
                        clock=clock,
                        provider=provider,
                        enable_preemption=self._enable_preemption,
                        enable_l1=self._enable_l1,
                        memory_db_path=db_path,
                    )
                    await self._hydrate_persisted_live_memory()

                    if self._live_cfg.focus.initial_state != FocusState.IDLE:
                        await self.set_focus_state(
                            self._live_cfg.focus.initial_state,
                            note="YAML initial focus state",
                        )

                    mgr = AdapterManager(self._runtime.bus)
                    out_dir = self._config.capture_dir or (
                        self._live_cfg.adapters.recorder.output_dir
                        if self._live_cfg.adapters.recorder.output_dir.is_absolute()
                        else (self._config.repo_root / self._live_cfg.adapters.recorder.output_dir)
                    )
                    if self._config.enable_focus_adapter and sys.platform == "win32":
                        mgr.add(
                            WindowsFocusAdapter(
                                config=self._live_cfg.adapters.windows_focus.config,
                                clock=clock,
                            )
                        )
                    if self._config.enable_telemetry_adapter:
                        mgr.add(
                            SystemTelemetryAdapter(
                                config=self._live_cfg.adapters.device_telemetry.config,
                                clock=clock,
                            )
                        )
                    if self._config.watch_paths:
                        merged_excludes = list(
                            dict.fromkeys(
                                [
                                    *(
                                        p.resolve()
                                        for p in self._live_cfg.adapters.workspace_watch.config.exclude_paths
                                    ),
                                    out_dir.resolve(),
                                ]
                            )
                        )
                        ws_cfg = self._live_cfg.adapters.workspace_watch.config.model_copy(
                            update={
                                "paths": self._config.watch_paths,
                                "exclude_paths": merged_excludes,
                            }
                        )
                        mgr.add(WorkspaceWatchAdapter(config=ws_cfg, clock=clock))
                    if self._config.enable_trace_recorder:
                        self._recorder = TraceRecorder(
                            TraceRecorderConfig(
                                output_dir=out_dir,
                                rotate_daily=self._live_cfg.adapters.recorder.rotate_daily,
                                anonymizer=AnonymizerConfig(
                                    enabled=self._live_cfg.adapters.recorder.anonymize
                                ),
                            )
                        )
                        await self._recorder.start(self._runtime.bus)
                    await mgr.start_all()
                    self._adapter_manager = mgr
                    self._push_activity(
                        "system",
                        "Local Live 模式已就绪",
                        f"模型端点 {eff_base_url} ({eff_model})",
                    )
                else:
                    clock = ScaledClock(start_ms=0, speedup=self._replay_speedup)
                    self._clock = clock
                    self._session_epoch_ms = 0
                    sim_provider = ThrottledSimProvider(
                        clock=clock,
                        name=self._replay_cfg.provider_name,
                        ttft_ms=self._replay_cfg.ttft_ms,
                        prefill_tokens_per_sec=self._replay_cfg.prefill_tokens_per_sec,
                        decode_tokens_per_sec=self._replay_cfg.decode_tokens_per_sec,
                        default_output_tokens=self._replay_cfg.bg_output_tokens,
                    )
                    self._provider = sim_provider
                    if self._demo_switch_provider is None:
                        self._demo_switch_provider = SwitchableDemoProvider(
                            sim_provider,
                            on_fallback=self._on_demo_api_fallback,
                        )
                    else:
                        self._demo_switch_provider.rebind_sim(sim_provider, clock=clock)
                    self._runtime = await self._build_and_start_runtime(
                        clock=clock,
                        provider=self._demo_switch_provider,
                        enable_preemption=self._enable_preemption,
                        enable_l1=self._enable_l1,
                        memory_db_path=":memory:",
                    )
                    self._push_activity(
                        "system",
                        "Demo Replay 交互模式已就绪",
                        "可一键启动 S1–S7 压力场景或四模态演示，运行中可随时插话 P0 体验流式抢占与自然语言动态规则。",
                    )

                self._metrics_task = asyncio.create_task(
                    self._metrics_heartbeat_loop(), name="cool-breeze-web-metrics"
                )
            except Exception:
                self._started = False
                await self._stop_runtime_unlocked()
                if self._demo_switch_provider is not None:
                    await self._demo_switch_provider.aclose_api()
                    self._demo_switch_provider = None
                self._demo_api_byok_key = None
                raise

    async def stop(self) -> None:
        """Cleanly shut down runtime, adapters, replay tasks, and heartbeat loop."""
        async with self._lifecycle_lock:
            self._started = False
            metrics_task = self._metrics_task
            self._metrics_task = None
            if metrics_task is not None and not metrics_task.done():
                metrics_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await metrics_task
            await self._stop_runtime_unlocked()
            if self._demo_switch_provider is not None:
                await self._demo_switch_provider.aclose_api()
                self._demo_switch_provider = None
            self._demo_api_byok_key = None

    async def start_replay(
        self,
        *,
        scenario_id: str | None = None,
        speedup: float | None = None,
        enable_preemption: bool | None = None,
        enable_l1: bool | None = None,
    ) -> dict[str, Any]:
        """Start (or restart) an interactive `ScaledClock` replay of a selected trace."""
        async with self._lifecycle_lock:
            if not self._started:
                raise RuntimeError("DashboardController has not been started")
            if self._config.mode == "local_live":
                raise RuntimeError("Cannot start demo replay while running in local_live mode")

            target_sc = scenario_id or self._replay_scenario_id
            events, title, hooks, chat_hooks = self._load_scenario_events(target_sc)

            eff_speedup = float(speedup) if speedup is not None else self._replay_speedup
            eff_preempt = (
                bool(enable_preemption)
                if enable_preemption is not None
                else self._enable_preemption
            )
            eff_l1 = bool(enable_l1) if enable_l1 is not None else self._enable_l1

            await self._stop_runtime_unlocked()
            self._reset_telemetry()

            self._replay_scenario_id = target_sc
            self._replay_speedup = eff_speedup
            self._enable_preemption = eff_preempt
            self._enable_l1 = eff_l1
            self._replay_total_events = len(events)
            self._replay_published_events = 0
            self._replay_feedback_hooks = hooks

            clock = ScaledClock(start_ms=0, speedup=eff_speedup)
            self._clock = clock
            self._session_epoch_ms = 0
            sim_provider = ThrottledSimProvider(
                clock=clock,
                name=self._replay_cfg.provider_name,
                ttft_ms=self._replay_cfg.ttft_ms,
                prefill_tokens_per_sec=self._replay_cfg.prefill_tokens_per_sec,
                decode_tokens_per_sec=self._replay_cfg.decode_tokens_per_sec,
                default_output_tokens=self._replay_cfg.bg_output_tokens,
            )
            self._provider = sim_provider
            if self._demo_switch_provider is None:
                self._demo_switch_provider = SwitchableDemoProvider(
                    sim_provider,
                    on_fallback=self._on_demo_api_fallback,
                )
            else:
                self._demo_switch_provider.rebind_sim(sim_provider, clock=clock)
            self._runtime = await self._build_and_start_runtime(
                clock=clock,
                provider=self._demo_switch_provider,
                enable_preemption=eff_preempt,
                enable_l1=eff_l1,
                memory_db_path=":memory:",
            )
            self._replay_running = True
            self._replay_task = asyncio.create_task(
                self._replay_feeder(events, title, clock, self._runtime, chat_hooks),
                name=f"cool-breeze-replay-{target_sc}",
            )
            self._push_activity(
                "replay",
                f"▶ 开始回放: {title}",
                f"{len(events)} 条事件 · {eff_speedup:.1f}x · 抢占={'开' if eff_preempt else '关'} · L1={'开' if eff_l1 else '关'}",
            )
            snap = self.snapshot()
            self._broadcast("snapshot", snap)
            return snap["metrics"]

    async def _replay_feeder(
        self,
        events: list[RawEvent],
        title: str,
        clock: ScaledClock,
        runtime: CoolBreezeRuntime,
        chat_rule_hooks: dict[int, list[str]] | None = None,
    ) -> None:
        pending_rule_times = sorted(chat_rule_hooks.keys()) if chat_rule_hooks else []
        rule_cursor = 0
        try:
            for ev in events:
                if not self._replay_running or self._runtime is not runtime:
                    break
                delay_ms = ev.timestamp_ms - clock.now_ms()
                if delay_ms > 0:
                    await clock.sleep(delay_ms / 1000.0)
                if not self._replay_running or self._runtime is not runtime:
                    break
                if chat_rule_hooks:
                    while (
                        rule_cursor < len(pending_rule_times)
                        and pending_rule_times[rule_cursor] <= ev.timestamp_ms
                    ):
                        hook_ts = pending_rule_times[rule_cursor]
                        rule_cursor += 1
                        for cmd in chat_rule_hooks.get(hook_ts, []):
                            actions = parse_chat_rule_actions(cmd)
                            if actions:
                                await self._execute_rule_actions(actions, origin="replay_chat")
                self._raw_events_in += 1
                self._replay_published_events += 1
                await runtime.publish(ev)
                self._metrics_dirty = True
            if self._replay_running and self._runtime is runtime:
                await clock.sleep((self._replay_cfg.l0.window_idle_ms + 500) / 1000.0)
                self._push_activity(
                    "replay",
                    f"✓ 回放完成: {title}",
                    f"已投递 {self._replay_published_events}/{len(events)} 条事件，仍可继续 P0 对话与反馈测试。",
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._push_activity("error", "回放异常中止", str(exc))
        finally:
            self._replay_running = False
            self._metrics_dirty = True
            self._broadcast("metrics", self._build_metrics_snapshot())

    async def stop_replay(self) -> dict[str, Any]:
        """Stop active replay feeder while keeping the runtime open for inspection/chat."""
        async with self._lifecycle_lock:
            task = self._replay_task
            self._replay_task = None
            self._replay_running = False
            if task is not None and not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
            self._push_activity("replay", "⏹ 已暂停/停止当前回放", "")
            metrics = self._build_metrics_snapshot()
            self._broadcast("metrics", metrics)
            return metrics

    def list_rules(self) -> dict[str, Any]:
        """Return active dynamic customization rules and undo state."""
        rt = self._runtime
        return {
            "rules": self._serialize_active_rules(),
            "undo_available": rt.rule_store.undo_available if rt is not None else False,
        }

    async def _execute_rule_actions(
        self,
        actions: list[RuleAction],
        *,
        origin: str = "chat",
    ) -> RuleExecutionResult:
        rt = self._runtime
        if rt is None:
            raise RuntimeError("Runtime is not active")
        result = rt.rule_store.apply_actions(actions, now_ms=rt.clock.now_ms())
        if result.focus_changed_to is not None:
            focus_res = await self.set_focus_state(
                result.focus_changed_to,
                note=f"Chat 动态规则切换 ({origin})",
            )
            focus_ttl = getattr(result, "focus_ttl_minutes", None)
            if (
                isinstance(focus_ttl, int)
                and focus_ttl > 0
                and result.focus_changed_to != FocusState.IDLE
                and self._clock is not None
            ):
                target_rt = rt
                target_clock = self._clock
                self._focus_generation += 1
                expected_gen = self._focus_generation
                self._focus_timer_event_id = str(focus_res.get("event_id") or "")

                async def _auto_revert_focus() -> None:
                    try:
                        await target_clock.sleep(focus_ttl * 60.0)
                        if (
                            self._runtime is target_rt
                            and self._focus_generation == expected_gen
                            and self._focus_state != FocusState.IDLE
                        ):
                            await self.set_focus_state(
                                FocusState.IDLE,
                                note=f"专注定时到期自动恢复 ({focus_ttl}分钟)",
                            )
                    except asyncio.CancelledError:
                        return

                self._focus_ttl_task = asyncio.create_task(
                    _auto_revert_focus(), name="cb-focus-ttl"
                )
        if result.changed_rule_ids or result.focus_changed_to is not None:
            payload = self.list_rules()
            self._broadcast("rules_updated", payload)
            self._push_activity(
                "rule",
                f"🎛️ 动态规则更新 ({origin})",
                _sanitize_p0_snippet(result.summary_text, 110),
            )
            self._metrics_dirty = True
        return result

    async def apply_rule_actions(
        self, actions: list[RuleAction], *, origin: str = "api"
    ) -> dict[str, Any]:
        """Apply one or more schema-validated `RuleAction`s via REST API."""
        res = await self._execute_rule_actions(actions, origin=origin)
        return {
            "summary": res.summary_text,
            "changed_rule_ids": res.changed_rule_ids,
            "focus_changed_to": (
                res.focus_changed_to.value if res.focus_changed_to is not None else None
            ),
            **self.list_rules(),
        }

    async def apply_rule_action(self, action: RuleAction) -> dict[str, Any]:
        """Apply one schema-validated `RuleAction` via REST API."""
        return await self.apply_rule_actions([action], origin="api")

    async def remove_rule(self, rule_id: str) -> dict[str, Any]:
        """Deactivate a dynamic rule by ID (undoable)."""
        res = await self._execute_rule_actions(
            [RuleAction(action=RuleActionType.REMOVE_RULE, rule_id=rule_id)],
            origin="api_delete",
        )
        return {
            "summary": res.summary_text,
            "changed_rule_ids": res.changed_rule_ids,
            **self.list_rules(),
        }

    async def undo_rules(self) -> dict[str, Any]:
        """Undo the most recent dynamic rule change."""
        res = await self._execute_rule_actions(
            [RuleAction(action=RuleActionType.UNDO_LAST)],
            origin="api_undo",
        )
        return {
            "summary": res.summary_text,
            "changed_rule_ids": res.changed_rule_ids,
            **self.list_rules(),
        }

    def _build_grounded_p0_prompt(
        self,
        query: str,
        *,
        req_id: str,
        rule_receipt: str = "",
    ) -> tuple[str, str]:
        """Build bounded live-state context for interactive P0 chat + factual sim fallback."""
        rt = self._runtime
        assert rt is not None
        now_ms = rt.clock.now_ms()
        metrics = self._build_metrics_snapshot()
        f = metrics["funnel"]
        sc = metrics["scheduler"]
        active_rules = self._serialize_active_rules()

        lines: list[str] = [
            "[LIVE SYSTEM STATE]",
            f"运行模式: {self._config.mode} | 当前专注态: {self._focus_state.value}",
            (
                f"漏斗统计: Raw输入={f['raw_events']} | L0去噪={f['l0_dropped_noise']} "
                f"去重={f['l0_dropped_duplicates']} 规则拦截={f['l0_dropped_by_rule']} "
                f"输出包={f['l0_episodes_emitted']} | L1低分弃={f['l1_dropped_low_score']} "
                f"静默弃={f['l1_dropped_suppressed']} 提权P1={f['l1_promoted_urgent']} | "
                f"L2评估={f['l2_evaluated']} (打断={f['l2_interrupt']} 延后={f['l2_defer']} 静默={f['l2_silent']})"
            ),
            (
                f"调度状态: 活跃槽位={sc['active_slots']} 队列深度={sc['queue_depth']} "
                f"协作抢占={sc['preempted']}次 待冲刷延后={f['deferred_pending']}条"
            ),
        ]

        if active_rules:
            rule_desc = "; ".join(
                _sanitize_p0_snippet(r["description"], 64) for r in active_rules[-6:]
            )
            lines.append(f"当前动态规则({len(active_rules)}条): {rule_desc}")
        else:
            lines.append("当前动态规则(0条): 无")

        if self._suppressed_topics:
            sup_desc = ", ".join(
                _sanitize_p0_snippet(f"{t['source']}:{t['channel_id']}({t['topic_key']})", 48)
                for t in list(self._suppressed_topics.values())[-4:]
            )
            lines.append(f"L1自动静默主题: {sup_desc}")

        if self._deferred_alerts:
            def_desc = "; ".join(
                _sanitize_p0_snippet(f"[u={d['urgency']}]{d['title']}:{d['summary']}", 64)
                for d in self._deferred_alerts[-4:]
            )
            lines.append(f"延后待冲刷摘要({len(self._deferred_alerts)}条): {def_desc}")

        # Query working memory for query-relevant hits + most recent stored episodes.
        mem_items: list[str] = []
        seen_ep_ids: set[str] = set()
        if rt.working_memory is not None:
            probe_ep = EventEpisode(
                episode_id=f"p0-probe-{req_id}",
                event_ids=[f"p0-{req_id}"],
                source=EventSource.FOREGROUND_CHAT,
                channel_id="foreground",
                window_start_ms=now_ms,
                window_end_ms=now_ms,
                raw_count=1,
                merged_text=query,
            )
            for hit in rt.working_memory.retrieve_related(probe_ep, now_ms=now_ms, limit=3):
                if hit.episode_id not in seen_ep_ids:
                    seen_ep_ids.add(hit.episode_id)
                    mem_items.append(
                        _sanitize_p0_snippet(
                            f"{hit.source.value}:{hit.channel_id}(u={hit.urgency}) {hit.summary}",
                            76,
                        )
                    )
            for hit in rt.working_memory.recent_episodes(limit=3, now_ms=now_ms):
                if hit.episode_id not in seen_ep_ids:
                    seen_ep_ids.add(hit.episode_id)
                    mem_items.append(
                        _sanitize_p0_snippet(
                            f"{hit.source.value}:{hit.channel_id}(u={hit.urgency}) {hit.summary}",
                            76,
                        )
                    )
        if mem_items:
            lines.append("工作记忆摘录: " + " | ".join(mem_items[:4]))

        if self._recent_observations:
            obs_items = [
                _sanitize_p0_snippet(
                    f"{o['source']}:{o['channel_id']}({o['status']},s={o['score']}) {o['preview']}",
                    120,
                )
                for o in list(self._recent_observations)[-4:]
            ]
            lines.append("近期观测事件: " + " | ".join(obs_items))

        if self._chat_messages:
            hist_items = [
                f"用户:{_sanitize_p0_snippet(m['query'], 42)} -> 助手:{_sanitize_p0_snippet(m['reply'], 56)}"
                for m in list(self._chat_messages)[-3:]
            ]
            lines.append("近期对话历史: " + " || ".join(hist_items))

        if rule_receipt:
            lines.append(f"[RECENT RULE RECEIPT] {_sanitize_p0_snippet(rule_receipt, 240)}")

        context_block = "\n".join(lines)
        if len(context_block) > _MAX_P0_CONTEXT_CHARS:
            context_block = context_block[: _MAX_P0_CONTEXT_CHARS - 1].rstrip() + "…"

        user_prompt = f"{context_block}\n\n[USER QUERY]\n{query}"

        # Concise factual reply hint used ONLY by ThrottledSimProvider in zero-GPU demo_replay mode.
        if rule_receipt:
            sim_hint = f"{rule_receipt} 当前专注态为 {self._focus_state.value}。"
        else:
            raw_n = f["raw_events"]
            l2_n = f["l2_evaluated"]
            def_n = f["deferred_pending"]
            int_n = f["l2_interrupt"]
            if "告警" in query or "紧急" in query or "优先级" in query:
                if int_n > 0 or def_n > 0:
                    sim_hint = (
                        f"当前共采集 {raw_n} 条信号，L2 评估 {l2_n} 条（其中紧急打断 {int_n} 条、"
                        f"延后摘要 {def_n} 条）。建议优先处理已触发打断的高优事项，其余延后条目可在切回 IDLE 后集中查看。"
                    )
                else:
                    sim_hint = (
                        f"当前共采集 {raw_n} 条信号，未发现未处理的紧急告警（L2 打断 0 条、延后队列为空），"
                        f"可以放心保持 {self._focus_state.value} 状态。"
                    )
            elif "信息" in query or "收集" in query or "状态" in query or "统计" in query:
                sim_hint = (
                    f"目前共采集 {raw_n} 条事件：L0 去噪 {f['l0_dropped_noise']} 条、去重 {f['l0_dropped_duplicates']} 条、"
                    f"动态规则拦截 {f['l0_dropped_by_rule']} 条；L1 拦截 {f['l1_dropped_low_score'] + f['l1_dropped_suppressed']} 条；"
                    f"进入 L2 评估 {l2_n} 条，延后队列 {def_n} 条，生效动态规则 {len(active_rules)} 条。"
                )
            else:
                sim_hint = (
                    f"已收到（当前专注态 {self._focus_state.value}，累计观测 {raw_n} 条信号，"
                    f"紧急打断 {int_n} 条，延后队列 {def_n} 条，生效自定义规则 {len(active_rules)} 条）。"
                    "如需实时调整过滤策略，可直接说「静默 #频道」「重点关注 关键词」或「查看当前规则」。"
                )
        return user_prompt, sim_hint

    async def submit_chat(self, content: str) -> dict[str, Any]:
        """Submit an interactive P0 foreground query with live grounding & NL rule customization."""
        rt = self._runtime
        if rt is None:
            raise RuntimeError("Runtime is not active")
        cleaned = content.strip()
        if not cleaned:
            raise ValueError("Chat content cannot be empty")
        req_id = f"p0-ui-{secrets.token_hex(3)}"
        self._push_activity("chat", f"💬 P0 前台提问 ({req_id})", cleaned[:90])

        # Track 1: Deterministic fast-track parser for explicit NL rule customization commands.
        parsed_actions = parse_chat_rule_actions(cleaned)
        rule_exec: RuleExecutionResult | None = None
        if parsed_actions:
            rule_exec = await self._execute_rule_actions(parsed_actions, origin="chat_nl")

        rule_receipt = rule_exec.summary_text if rule_exec is not None else ""
        grounded_prompt, sim_hint = self._build_grounded_p0_prompt(
            cleaned,
            req_id=req_id,
            rule_receipt=rule_receipt,
        )
        res = await rt.submit_foreground(
            cleaned,
            request_id=req_id,
            system_prompt=INTERACTIVE_P0_SYSTEM_PROMPT,
            user_prompt=grounded_prompt,
            max_tokens=256,
            temperature=0.2,
            metadata={
                "raw_user_query": cleaned,
                "grounded_reply_hint": sim_hint,
                # Grounded P0 context carries personal memory/observations -> pin local-only.
                "privacy_sensitive": True,
            },
        )

        # Track 2: Parse optional `[RULE_ACTIONS]...[/RULE_ACTIONS]` emitted by Qwen3-4B in local_live
        # or ModelScope API-Inference Qwen in demo_replay. Strip any `<think>...</think>` block first.
        raw_reply_no_think = (
            _THINK_BLOCK_RE.sub("", res.content).strip()
            if "<think>" in res.content.lower()
            else res.content
        )
        visible_reply, raw_llm_actions = extract_llm_rule_actions(raw_reply_no_think)
        if not parsed_actions and raw_llm_actions and _USER_RULE_INTENT_RE.search(cleaned):
            safe_llm_actions = [
                act
                for act in raw_llm_actions[:4]
                if not act.force_mute and act.action != RuleActionType.CLEAR_RULES
            ]
            if safe_llm_actions:
                rule_exec = await self._execute_rule_actions(safe_llm_actions, origin="chat_llm")
                rule_receipt = rule_exec.summary_text
        if not visible_reply and rule_receipt:
            visible_reply = rule_receipt
        elif rule_receipt and rule_receipt not in visible_reply and not parsed_actions:
            visible_reply = f"{visible_reply}\n\n{rule_receipt}"

        self._p0_completed_total += 1
        self._p0_latencies_ms.append(res.total_latency_ms)
        entry = {
            "request_id": res.request_id,
            "ts_ms": self._rel_ms(),
            "role": "assistant",
            "query": cleaned,
            "reply": visible_reply,
            "rule_receipt": rule_receipt,
            "changed_rule_ids": rule_exec.changed_rule_ids if rule_exec is not None else [],
            "queue_wait_ms": round(res.queue_wait_ms, 1),
            "ttft_ms": round(res.ttft_ms, 1),
            "total_latency_ms": round(res.total_latency_ms, 1),
            "preempted_count": res.preempted_count,
            "origin": "interactive",
        }
        self._chat_messages.append(entry)
        self._broadcast("chat_reply", entry)
        self._metrics_dirty = True
        return entry

    async def set_focus_state(
        self, state: FocusState, note: str = "UI manual switch"
    ) -> dict[str, Any]:
        """Publish a live `FOCUS_STATE` event onto the active runtime."""
        self._cancel_focus_ttl_timer()
        rt = self._runtime
        clock = self._clock
        if rt is None or clock is None:
            raise RuntimeError("Runtime is not active")
        self._inject_seq += 1
        ev = RawEvent(
            event_id=f"ui-focus-{self._inject_seq:04d}",
            timestamp_ms=clock.now_ms(),
            source=EventSource.FOCUS_STATE,
            channel_id="desktop",
            sender="ui_control",
            content=f"focus_state={state.value} ({note})",
            metadata={"focus_state": state.value},
        )
        self._raw_events_in += 1
        await rt.publish(ev)
        self._metrics_dirty = True
        return {"focus_state": state.value, "event_id": ev.event_id}

    async def inject_event(
        self,
        *,
        preset: InjectPreset,
        content: str | None = None,
        source: EventSource | None = None,
        channel_id: str | None = None,
    ) -> dict[str, Any]:
        """Inject one or a burst of synthetic test events live into the running `EventBus`."""
        rt = self._runtime
        clock = self._clock
        if rt is None or clock is None:
            raise RuntimeError("Runtime is not active")

        now_ms = clock.now_ms()
        events_to_send: list[RawEvent] = []

        if preset == "noise_burst":
            chatter = [
                "收到",
                "+1",
                "哈哈哈笑死我了",
                "中午点什么外卖呀",
                "周末天气不错可以去骑车",
                "压测演练脚本告警，已恢复正常不用管",
            ]
            for idx in range(15):
                self._inject_seq += 1
                events_to_send.append(
                    RawEvent(
                        event_id=f"ui-inj-{self._inject_seq:04d}",
                        timestamp_ms=now_ms + idx,
                        source=EventSource.IM_GROUP,
                        channel_id="#dev-watercooler",
                        sender=f"member-{idx % 4}",
                        content=chatter[idx % len(chatter)],
                    )
                )
        elif preset == "subtle_urgent":
            self._inject_seq += 1
            events_to_send.append(
                RawEvent(
                    event_id=f"ui-inj-{self._inject_seq:04d}",
                    timestamp_ms=now_ms,
                    source=EventSource.IM_GROUP,
                    channel_id="#ops-alerts",
                    sender="sre-ivan",
                    content="刚发现订单回调成功率掉到 58%，签名校验逻辑把线上正常请求全拒掉了",
                    metadata={"subtle_urgent": True},
                )
            )
        elif preset == "explicit_outage":
            self._inject_seq += 1
            events_to_send.append(
                RawEvent(
                    event_id=f"ui-inj-{self._inject_seq:04d}",
                    timestamp_ms=now_ms,
                    source=EventSource.IM_GROUP,
                    channel_id="#ops-alerts",
                    sender="oncall-bot",
                    content="@我 生产故障：核心网关 hk-node-02 503 飙升并触发 OOM 重启，请立刻排查！",
                    metadata={"mention_me": True},
                )
            )
        elif preset == "routine_work":
            self._inject_seq += 1
            events_to_send.append(
                RawEvent(
                    event_id=f"ui-inj-{self._inject_seq:04d}",
                    timestamp_ms=now_ms,
                    source=EventSource.EMAIL,
                    channel_id="bot-digest",
                    sender="metrics-bot@company.local",
                    content=(
                        f"ops-kpi-report staging-eu 接口延迟超过 220ms 阻塞发布 review 审批报告 "
                        f"#{self._inject_seq}，请有空审阅。"
                    ),
                    metadata={"topic": "ops-kpi-report"},
                )
            )
        elif preset == "telemetry_spike":
            self._inject_seq += 1
            events_to_send.append(
                RawEvent(
                    event_id=f"ui-inj-{self._inject_seq:04d}",
                    timestamp_ms=now_ms,
                    source=EventSource.DEVICE_TELEMETRY,
                    channel_id="system-telemetry",
                    sender="telemetry_probe",
                    content="[本机遥测] 内存占用达到 93.4%（剩余 1820 MB），存在 OOM 溢出风险，请立即释放显存或关闭高占用进程！",
                    metadata={
                        "modality": "host_device",
                        "hardware_kind": "host_pc",
                        "event_kind": "telemetry_alert",
                        "ram_percent": 93.4,
                        "ram_available_mb": 1820,
                        "urgent": True,
                    },
                )
            )
        elif preset == "voice_urgent":
            self._inject_seq += 1
            events_to_send.append(
                RawEvent(
                    event_id=f"ui-inj-{self._inject_seq:04d}",
                    timestamp_ms=now_ms,
                    source=EventSource.AUDIO_VOICE,
                    channel_id="mic-voice",
                    sender="audio_vad",
                    content="[语音硬件] 麦克风捕获同事口头急事：payment-gateway 回调成功率掉到 54%，客户演示前必须回滚！",
                    metadata={
                        "modality": "audio",
                        "hardware_kind": "microphone",
                        "event_kind": "voice_utterance",
                        "speech_duration_ms": 2800,
                        "peak_dbfs": -15.2,
                        "privacy_sensitive": True,
                        "urgent": True,
                    },
                )
            )
        elif preset == "glasses_vision":
            self._inject_seq += 1
            events_to_send.append(
                RawEvent(
                    event_id=f"ui-inj-{self._inject_seq:04d}",
                    timestamp_ms=now_ms,
                    source=EventSource.CAMERA_VISION,
                    channel_id="smart-glasses",
                    sender="wearable_glasses",
                    content="[智能眼镜视觉] 白板与会议室门牌识别：10 分钟后客户评审演示，需核对 payment-gateway 清单。",
                    metadata={
                        "modality": "vision",
                        "hardware_kind": "smart_glasses",
                        "event_kind": "glasses_scene",
                        "motion_ratio": 0.16,
                        "privacy_sensitive": True,
                    },
                )
            )
        else:
            if not content or not content.strip():
                raise ValueError("Custom injection requires non-empty content")
            self._inject_seq += 1
            events_to_send.append(
                RawEvent(
                    event_id=f"ui-inj-{self._inject_seq:04d}",
                    timestamp_ms=now_ms,
                    source=source or EventSource.IM_GROUP,
                    channel_id=(channel_id or "#custom").strip() or "#custom",
                    sender="ui_inject",
                    content=content.strip(),
                )
            )

        for ev in events_to_send:
            self._raw_events_in += 1
            await rt.publish(ev)

        self._metrics_dirty = True
        self._push_activity(
            "inject",
            f"🧪 注入测试信号 ({preset})",
            f"共注入 {len(events_to_send)} 条事件进入 EventBus",
        )
        return {"injected": len(events_to_send), "preset": preset}

    def apply_feedback(
        self,
        *,
        episode_id: str,
        kind: FeedbackKind,
        source: EventSource | None = None,
        channel_id: str | None = None,
        topic_key: str | None = None,
        note: str = "",
    ) -> dict[str, Any]:
        """Record closed-loop user feedback (`useful`/`snooze`/`suppress`) into SQLite memory."""
        rt = self._runtime
        clock = self._clock
        if rt is None or clock is None:
            raise RuntimeError("Runtime is not active")

        stored = self._decisions_by_ep.get(episode_id)
        eff_source = source or (EventSource(stored["source"]) if stored is not None else None)
        eff_channel = channel_id or (stored["channel_id"] if stored is not None else None)
        eff_topic = topic_key or (stored["topic_key"] if stored is not None else None)
        if eff_source is None or not eff_channel or not eff_topic:
            raise ValueError(
                "Unknown episode_id and missing explicit source/channel_id/topic_key"
            )

        fb = UserFeedback(
            feedback_id=f"fb-ui-{secrets.token_hex(4)}",
            episode_id=episode_id,
            timestamp_ms=clock.now_ms(),
            kind=kind,
            note=note,
        )
        signal = rt.apply_feedback(
            fb,
            source=eff_source,
            channel_id=eff_channel,
            topic_key=eff_topic,
        )

        if stored is not None:
            stored["feedback_history"].append(kind)
            stored["auto_suppressed"] = signal.auto_suppressed
        for dec_item in self._decisions:
            if (
                dec_item["source"] == eff_source.value
                and dec_item["channel_id"] == eff_channel
                and dec_item["topic_key"] == eff_topic
            ):
                dec_item["auto_suppressed"] = signal.auto_suppressed

        topic_id = f"{eff_source.value}:{eff_channel}:{eff_topic}"
        if signal.auto_suppressed:
            self._suppressed_topics[topic_id] = {
                "source": eff_source.value,
                "channel_id": eff_channel,
                "topic_key": eff_topic,
                "weight_bias": round(signal.weight_bias, 3),
                "consecutive_suppress": signal.consecutive_suppress,
                "auto_suppressed": True,
            }
        else:
            self._suppressed_topics.pop(topic_id, None)

        payload = {
            "episode_id": episode_id,
            "kind": kind,
            "source": eff_source.value,
            "channel_id": eff_channel,
            "topic_key": eff_topic,
            "weight_bias": round(signal.weight_bias, 3),
            "consecutive_suppress": signal.consecutive_suppress,
            "auto_suppressed": signal.auto_suppressed,
        }
        self._broadcast("feedback_applied", payload)
        label_map = {"useful": "👍 有用", "snooze": "⏰ 稍后", "suppress": "🔇 降权"}
        extra = (
            " → 已触发 L1 自动静默 (0 Token)！"
            if signal.auto_suppressed
            else f" (bias={signal.weight_bias:+.2f})"
        )
        self._push_activity("feedback", f"反馈已入库: {label_map[kind]}", f"topic={eff_topic}{extra}")
        self._metrics_dirty = True
        return payload


__all__ = [
    "DashboardConfig",
    "DashboardController",
    "DashboardMode",
    "InjectPreset",
]
