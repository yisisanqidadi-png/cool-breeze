"""L1 zero-contention lightweight CPU/NPU semantic scorer and priority promoter.

Sits between L0 (deterministic window coalescer) and L2 (single-slot local LLM
reasoner). Scores each `EventEpisode` in sub-millisecond CPU time (or via a
pluggable ONNX/NPU `EmbeddingBackend`) across four orthogonal signals:
1. Bilingual operational/security/time-critical urgency similarity (with drill/benign negation guard),
2. Cross-source working-memory overlap (`WorkingMemoryProtocol`),
3. Per-channel conversational novelty (suppressing repetitive chatter),
4. Honest source prior + closed-loop user `PreferenceSignal` weight bias.
"""

from __future__ import annotations

import functools
import math
import re
import time
from collections import Counter, deque
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator

from cool_breeze.core.memory_types import (
    MemoryHit,
    PreferenceEngineProtocol,
    PreferenceSignal,
    WorkingMemoryProtocol,
)
from cool_breeze.core.schemas import EventEpisode, EventSource, Priority, RawEvent
from cool_breeze.funnel.l0_coalescer import _sanitize_event_metadata

if TYPE_CHECKING:
    from cool_breeze.core.rules import DynamicRuleStore

# Curated general bilingual operational/business urgency concept prototypes.
# Kept compact and domain-general (zero dataset-specific sentence hardcoding)
# so both lexical cosine and dense neural ONNX/NPU embeddings match cleanly.
DEFAULT_URGENCY_PROTOTYPES: tuple[str, ...] = (
    # 1. Reliability & metric degradation
    "成功率下降 掉到 跌破",
    "报错 异常 超时 重试失败",
    "延迟飙升 内存溢出 连接池",
    "宕机 故障 崩溃 回滚 阻塞",
    "error rate latency spike timeout",
    "crash rollback degraded 5xx",
    # 2. Security, auth & release risk
    "签名 密钥 证书过期 鉴权失败",
    "权限异常 泄露 安全",
    "热修复 线上 发布 上线",
    "oauth signing certificate token",
    "staging prod production migration hotfix",
    # 3. Time-critical collaboration & blockers
    "客户演示 汇报 截止 马上 尽快",
    "会议 审批 阻塞发布",
    "blocker review deadline client demo asap",
    # 4. Hardware & physical multimodal anomalies (telemetry / voice / vision)
    "硬件设备异常告警 指示灯报警 断电黑屏 无响应 过热宕机",
    "hardware device failure indicator alert unresponsive power outage",
)

DEFAULT_SOURCE_PRIORS: dict[EventSource, float] = {
    EventSource.FOREGROUND_CHAT: 1.00,
    EventSource.CALENDAR: 0.65,
    EventSource.EMAIL: 0.60,
    EventSource.WORKSPACE: 0.55,
    EventSource.AUDIO_VOICE: 0.55,
    EventSource.CAMERA_VISION: 0.45,
    EventSource.DEVICE_TELEMETRY: 0.40,
    EventSource.IM_GROUP: 0.35,
    EventSource.WEBHOOK: 0.35,
    EventSource.FOCUS_STATE: 0.20,
}

_L0_LINE_PREFIX_RE = re.compile(r"^\[\d{2}:\d{2}:\d{2}\s*\|\s*[^\]]+\]\s*", re.MULTILINE)
_L0_REPEAT_SUFFIX_RE = re.compile(r"\s*\(x\d+\)\s*$", re.MULTILINE)
_WHITESPACE_RE = re.compile(r"\s+")
_ASCII_TOKEN_RE = re.compile(r"[a-z0-9]+")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")

_EN_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "to",
        "of",
        "in",
        "on",
        "at",
        "by",
        "for",
        "and",
        "or",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "with",
        "from",
        "as",
        "it",
        "this",
        "that",
    }
)

_EN_GENERIC_PREFIXES: frozenset[str] = frozenset(
    {
        "time",
        "week",
        "work",
        "team",
        "good",
        "have",
        "just",
        "like",
        "some",
        "more",
        "than",
        "very",
        "what",
        "when",
        "will",
        "your",
        "from",
        "with",
        "that",
        "this",
        "info",
        "note",
    }
)

_CJK_PARTICLES: frozenset[str] = frozenset(
    "的了是在有个我你他她它这那和与或及把被让给向从到对就都也还又很太更吗呢吧啊呀哦嗯"
)

# General operational risk & negation pattern detectors
_FAILURE_DEGRADATION_RE = re.compile(
    r"(?:成功率|可用率|命中率|转化率|健康度)?(?:掉到|跌破)"
    r"|(?:成功率|可用率|吞吐)(?:下降|骤降)"
    r"|报错|异常|超时|延迟飙升|飙升|内存溢出|溢出|耗尽|打满"
    r"|低电量|电量低于|过热|温度过高|有人靠近|访客敲门"
    r"|宕机|故障|崩溃|重试失败|失败|回滚|阻塞|不可用|死锁"
    r"|\b(?:error\s+rate|latency\s+spike|timeout(?:s)?|crash(?:ed|ing)?"
    r"|outage(?:s)?|rollback|degrad(?:ed|ation)|401|403|5\d\d|5xx|fail(?:ed|ure|ing)"
    r"|exhausted|deadlock|oom|blocked|low\s+battery|overheat(?:ing)?|thermal)\b",
    re.IGNORECASE,
)

_SCOPE_SERVICE_RE = re.compile(
    r"成功率|可用率|错误率|延迟|连接池|内存|接口|服务|网关|数据库|订单|支付|回调|集群|电量|温度|磁盘|摄像头|麦克风|工位"
    r"|\b(?:api|service|gateway|database|db|pool|callback|checkout|payment|cluster|node|cpu|ram|battery|gpu|disk)\b",
    re.IGNORECASE,
)

_SCOPE_SECURITY_RE = re.compile(
    r"签名|密钥|证书|鉴权|权限|泄露|过期|令牌|轮换"
    r"|\b(?:oauth|signing|signature|certificate|cert|token|secret|key|keys"
    r"|auth|credential|permission|expired|rotat(?:e|es|ed|ing|ion))\b",
    re.IGNORECASE,
)

_SCOPE_RELEASE_RE = re.compile(
    r"线上|生产|发布|上线|热修复|合入|提交记录|迁移|部署"
    r"|\b(?:staging|prod|production|migration|hotfix|release|deploy(?:ment)?)\b",
    re.IGNORECASE,
)

_METRIC_ANOMALY_RE = re.compile(
    r"(?:成功率|可用率|命中率|转化率)[^\n，。；]{0,10}(?:掉到|跌破|下降|降至|低于)\s*\d+(?:\.\d+)?\s*%?"
    r"|(?:错误率|失败率|超时率|延迟|耗时|内存|连接池|error\s*rate|latency|5xx)"
    r"[^\n，。；]{0,16}(?:飙升|暴涨|超过|突破|高达|达到|打满|spik(?:e|ed)|jump(?:ed)?|over|above|to)\s*\d+",
    re.IGNORECASE,
)

_TIME_CRITICAL_STRONG_RE = re.compile(
    r"客户演示|阻塞发布|发版阻塞|截止"
    r"|\b(?:client\s+demo|release\s+blocker|blocker|deadline|asap)\b",
    re.IGNORECASE,
)

_COLLAB_ITEM_RE = re.compile(
    r"汇报|审批|评审|审阅|会议|演示|日程|复核|\b(?:review|approval|meeting|demo)\b",
    re.IGNORECASE,
)

_TIME_PRESSURE_RE = re.compile(
    r"马上|尽快|紧急|阻塞|立即|立刻|\b(?:urgent|immediately|imminent|soon|blocking)\b",
    re.IGNORECASE,
)

_NEGATION_RE = re.compile(
    r"(?<!不是)(?<!非)演练"
    r"|压测脚本|不用管|无需处理|忽略|误报|已恢复|恢复正常|一切正常"
    r"|回落到|已解决|已修复|非紧急|非阻塞|无影响|测试告警|测试脚本已停"
    r"|\b(?:non[-_\s]?blocking|benign|newsletter|false\s+alarm|not\s+urgent"
    r"|already\s+resolved|back\s+to\s+normal|test\s+alert|ignored\s+known)\b"
    r"|(?<!not\s)(?<!not\sa\s)\bdrill\b",
    re.IGNORECASE,
)

_CASUAL_CHAT_CUE_RE = re.compile(
    r"午饭|午餐|早饭|晚饭|咖啡|拿铁|美式|外卖|团建|摸鱼|沙拉|轻食|奶茶|下午茶"
    r"|周末|食堂|点餐|拼单|神券|零食|火锅|烧烤"
    r"|\b(?:newsletter|weekly|benign|coffee|lunch|salad|tea\s+time|watercooler)\b",
    re.IGNORECASE,
)


def _clamp01(value: float) -> float:
    if not math.isfinite(value) or value <= 0.0:
        return 0.0
    if value >= 1.0:
        return 1.0
    return value


def _extract_semantic_text(merged_text: str) -> str:
    """Strip L0 `[HH:MM:SS | sender]` headers and `(xN)` repeat counters."""
    stripped = _L0_LINE_PREFIX_RE.sub("", merged_text)
    stripped = _L0_REPEAT_SUFFIX_RE.sub("", stripped)
    cleaned = _WHITESPACE_RE.sub(" ", stripped).strip()
    return cleaned if cleaned else _WHITESPACE_RE.sub(" ", merged_text).strip()


@functools.lru_cache(maxsize=512)
def _vectorize_bilingual(text: str) -> tuple[dict[str, float], float]:
    """Build L2-normed hybrid feature dict (lowercased ASCII words/stems + CJK bigrams)."""
    normalized = _extract_semantic_text(text).lower()
    if not normalized:
        return {}, 0.0

    counts: Counter[str] = Counter()
    feature_weights: dict[str, float] = {}

    for match in _ASCII_TOKEN_RE.finditer(normalized):
        tok = match.group(0)
        key = f"w:{tok}"
        counts[key] += 1
        feature_weights[key] = 0.15 if tok in _EN_STOPWORDS else 1.0

        if len(tok) >= 4 and tok.isalpha() and tok not in _EN_STOPWORDS:
            prefix = tok[:4]
            if prefix not in _EN_GENERIC_PREFIXES:
                stem_key = f"s:{prefix}"
                counts[stem_key] += 1
                feature_weights[stem_key] = 0.45

    for match in _CJK_RUN_RE.finditer(normalized):
        run = match.group(0)
        run_len = len(run)
        if run_len == 1:
            if run not in _CJK_PARTICLES:
                key = f"c:{run}"
                counts[key] += 1
                feature_weights[key] = 0.60
        else:
            for idx in range(run_len - 1):
                bigram = run[idx : idx + 2]
                key = f"b:{bigram}"
                counts[key] += 1
                feature_weights[key] = 1.0

    if not counts:
        return {}, 0.0

    vec: dict[str, float] = {}
    sq_sum = 0.0
    for feat, cnt in counts.items():
        base_w = feature_weights[feat]
        tf = 1.0 + 0.35 * math.log(cnt) if cnt > 1 else 1.0
        val = base_w * tf
        vec[feat] = val
        sq_sum += val * val

    return vec, math.sqrt(sq_sum)


@runtime_checkable
class EmbeddingBackend(Protocol):
    """Pluggable text similarity backend (ready for CPU/NPU ONNX `bge-small-zh`)."""

    @property
    def name(self) -> str:
        """Identifier of the active embedding/similarity backend."""
        ...

    def similarity(self, text_a: str, text_b: str) -> float:
        """Return semantic or lexical similarity between two texts in `[0.0, 1.0]`."""
        ...


class BilingualLexicalBackend:
    """Zero-dependency deterministic hybrid cosine backend (ASCII tokens + CJK bigrams)."""

    @property
    def name(self) -> str:
        return "bilingual_lexical_v1"

    def similarity(self, text_a: str, text_b: str) -> float:
        """Compute hybrid cosine similarity in `< 1ms` on CPU."""
        if not text_a or not text_b:
            return 0.0
        vec_a, norm_a = _vectorize_bilingual(text_a)
        if norm_a == 0.0:
            return 0.0
        vec_b, norm_b = _vectorize_bilingual(text_b)
        if norm_b == 0.0:
            return 0.0

        if len(vec_a) > len(vec_b):
            vec_a, vec_b = vec_b, vec_a

        dot = 0.0
        for feat, val_a in vec_a.items():
            val_b = vec_b.get(feat)
            if val_b is not None:
                dot += val_a * val_b

        if dot <= 0.0:
            return 0.0
        return _clamp01(dot / (norm_a * norm_b))


class L1Config(BaseModel):
    """Configuration for the L1 zero-contention lightweight semantic scorer."""

    model_config = ConfigDict(extra="ignore")

    enabled: bool = True
    device: str = "cpu_or_npu"
    drop_threshold: float = Field(default=0.24, ge=0.0, le=1.0)
    normal_threshold: float = Field(default=0.42, ge=0.0, le=1.0)
    promote_threshold: float = Field(default=0.62, ge=0.0, le=1.0)
    w_urgency: float = Field(default=0.50, ge=0.0)
    w_memory: float = Field(default=0.25, ge=0.0)
    w_novelty: float = Field(default=0.15, ge=0.0)
    w_source_prior: float = Field(default=0.10, ge=0.0)
    novelty_window_size: int = Field(default=16, ge=1)
    negation_penalty: float = Field(default=0.40, ge=0.0, le=1.0)

    @model_validator(mode="before")
    @classmethod
    def _unpack_nested_weights(cls, data: Any) -> Any:
        if isinstance(data, dict) and isinstance(data.get("weights"), dict):
            merged = dict(data)
            nested = merged.pop("weights")
            for key in ("w_urgency", "w_memory", "w_novelty", "w_source_prior"):
                if key in nested and key not in merged:
                    merged[key] = nested[key]
            return merged
        return data

    @property
    def weights(self) -> dict[str, float]:
        """Return component weights mapping."""
        return {
            "w_urgency": self.w_urgency,
            "w_memory": self.w_memory,
            "w_novelty": self.w_novelty,
            "w_source_prior": self.w_source_prior,
        }


class L1Evaluation(BaseModel):
    """Per-episode L1 evaluation outcome, score breakdown, and cross-source context."""

    episode: EventEpisode
    should_escalate: bool
    dropped_reason: str | None = None
    promoted: bool = False
    score: float = Field(ge=0.0, le=1.0)
    components: dict[str, float] = Field(default_factory=dict)
    related_hits: list[MemoryHit] = Field(default_factory=list)
    topic_key: str
    scoring_ms: float = Field(default=0.0, ge=0.0)


class L1Stats(BaseModel):
    """Cumulative L1 filtering, promotion, and latency telemetry."""

    total_in: int = 0
    passed_fast_track: int = 0
    dropped_low_score: int = 0
    dropped_suppressed: int = 0
    promoted_urgent: int = 0
    passed_to_l2: int = 0
    total_scoring_ms: float = 0.0

    @computed_field  # type: ignore[prop-decorator]
    @property
    def avg_scoring_ms(self) -> float:
        """Mean L1 evaluation latency in milliseconds."""
        return self.total_scoring_ms / max(1, self.total_in)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def drop_rate(self) -> float:
        """Fraction of incoming episodes dropped at L1 with 0 LLM tokens."""
        return (self.dropped_low_score + self.dropped_suppressed) / max(1, self.total_in)


def _compute_operational_cues(
    clean_text: str,
) -> tuple[float, bool, bool]:
    """Compute `(cue_score, is_negated, is_pure_casual)` from general operational patterns."""
    has_failure = bool(_FAILURE_DEGRADATION_RE.search(clean_text))
    scope_hits = (
        int(bool(_SCOPE_SERVICE_RE.search(clean_text)))
        + int(bool(_SCOPE_SECURITY_RE.search(clean_text)))
        + int(bool(_SCOPE_RELEASE_RE.search(clean_text)))
    )
    has_metric_anomaly = bool(_METRIC_ANOMALY_RE.search(clean_text))
    has_strong_time_critical = bool(_TIME_CRITICAL_STRONG_RE.search(clean_text))
    has_collab_item = bool(_COLLAB_ITEM_RE.search(clean_text))
    has_collab_urgent = has_collab_item and bool(_TIME_PRESSURE_RE.search(clean_text))
    has_time_critical = has_strong_time_critical or has_collab_urgent

    is_negated = bool(_NEGATION_RE.search(clean_text))
    has_casual_cue = bool(_CASUAL_CHAT_CUE_RE.search(clean_text))
    is_pure_casual = (
        has_casual_cue
        and scope_hits == 0
        and not has_metric_anomaly
        and not has_time_critical
    )

    cue_score = 0.0
    if has_failure:
        cue_score += 0.28
    if scope_hits >= 1:
        cue_score += 0.26 if (has_failure or has_time_critical) else 0.14
    if scope_hits >= 2:
        cue_score += 0.16 if (has_failure or has_time_critical) else 0.10
    if has_metric_anomaly:
        cue_score += 0.22
    if has_time_critical:
        cue_score += 0.34 if (has_failure or scope_hits >= 1 or has_collab_urgent) else 0.24

    return cue_score, is_negated, is_pure_casual


def _compute_memory_overlap(related_hits: list[MemoryHit], episode: EventEpisode) -> float:
    """Derive `[0.0, 1.0]` memory overlap score with strong cross-source boost."""
    if not related_hits:
        return 0.0

    best = 0.0
    cross_source_count = 0
    for hit in related_hits:
        if hit.episode_id == episode.episode_id:
            continue

        rel = hit.relevance_score
        if rel <= 0.0:
            base = 0.45
        elif rel <= 1.0:
            base = 0.35 + 0.65 * rel
        else:
            base = min(1.0, 0.65 + 0.35 * (rel / (rel + 2.0)))

        urgency_boost = max(0.0, (hit.urgency - 2) * 0.10)
        is_cross = hit.is_cross_source or (hit.source != episode.source)

        if is_cross:
            cross_source_count += 1
            hit_score = min(1.0, base + urgency_boost + 0.35)
        else:
            cap = 0.60 if hit.urgency >= 3 else 0.40
            hit_score = min(cap, base + urgency_boost)

        if hit_score > best:
            best = hit_score

    if cross_source_count >= 2:
        best = min(1.0, best + 0.10)

    return _clamp01(best)


class L1Scorer:
    """Zero-contention lightweight semantic scorer isolating L2 from background noise."""

    def __init__(
        self,
        config: L1Config | None = None,
        working_memory: WorkingMemoryProtocol | None = None,
        preference_engine: PreferenceEngineProtocol | None = None,
        backend: EmbeddingBackend | None = None,
        *,
        prototypes: tuple[str, ...] = DEFAULT_URGENCY_PROTOTYPES,
        rule_store: DynamicRuleStore | None = None,
    ) -> None:
        self._config = config or L1Config()
        self._working_memory = working_memory
        self._preference_engine = preference_engine
        self._backend: EmbeddingBackend = backend or BilingualLexicalBackend()
        self._prototypes = prototypes
        self._rule_store = rule_store
        self._novelty_windows: dict[tuple[EventSource, str], deque[str]] = {}
        self._stats = L1Stats()

    @property
    def config(self) -> L1Config:
        return self._config

    @property
    def backend(self) -> EmbeddingBackend:
        return self._backend

    @property
    def stats(self) -> L1Stats:
        """Return a snapshot copy of cumulative L1 statistics."""
        return self._stats.model_copy()

    def reset_novelty(self) -> None:
        """Clear per-channel novelty windows."""
        self._novelty_windows.clear()

    def _resolve_topic_key(self, episode: EventEpisode) -> str:
        if self._working_memory is not None:
            return self._working_memory.topic_fingerprint(episode)
        norm_channel = _WHITESPACE_RE.sub("_", episode.channel_id.strip().lower()) or "default"
        return f"{episode.source.value}:{norm_channel}"

    @staticmethod
    def _extract_trigger_episode(episode: EventEpisode) -> EventEpisode | None:
        """Build a clean single-event view of the urgent trigger when coalesced with older buffer."""
        raw_trigger = episode.metadata.get("trigger_text")
        if not isinstance(raw_trigger, str) or not raw_trigger.strip():
            return None

        trigger_ts_raw = episode.metadata.get("trigger_timestamp_ms", episode.window_end_ms)
        try:
            trigger_ts = max(0, int(trigger_ts_raw))
        except (TypeError, ValueError):
            trigger_ts = episode.window_end_ms

        trigger_ev_id = str(episode.metadata.get("trigger_event_id") or episode.event_ids[-1])
        trigger_sender = episode.metadata.get("trigger_sender")
        trigger_meta = episode.metadata.get("trigger_metadata")
        if isinstance(trigger_meta, dict):
            clean_meta = dict(trigger_meta)
        else:
            clean_meta = {
                k: v for k, v in episode.metadata.items() if not k.startswith("trigger_")
            }
        if isinstance(trigger_sender, str) and trigger_sender.strip():
            clean_meta["senders"] = [trigger_sender.strip()]

        return EventEpisode(
            episode_id=episode.episode_id,
            source=episode.source,
            channel_id=episode.channel_id,
            window_start_ms=trigger_ts,
            window_end_ms=trigger_ts,
            event_ids=[trigger_ev_id],
            merged_text=raw_trigger,
            raw_count=1,
            priority=episode.priority,
            fast_tracked=episode.fast_tracked,
            metadata=clean_meta,
        )

    def _extract_constituent_episodes(self, episode: EventEpisode) -> list[EventEpisode]:
        """Reconstruct per-constituent views preserving each event's own topic metadata."""
        raw_entries = episode.metadata.get("event_entries")
        if isinstance(raw_entries, list) and raw_entries:
            constituents: list[EventEpisode] = []
            for idx, entry in enumerate(raw_entries):
                if not isinstance(entry, dict):
                    continue
                text = str(entry.get("text", "")).strip()
                if not text:
                    continue
                ev_id = str(
                    entry.get("event_id")
                    or episode.event_ids[min(idx, len(episode.event_ids) - 1)]
                )
                try:
                    ts_ms = max(0, int(entry.get("timestamp_ms", episode.window_end_ms)))
                except (TypeError, ValueError):
                    ts_ms = episode.window_end_ms
                entry_meta = entry.get("metadata")
                clean_meta = _sanitize_event_metadata(
                    entry_meta if isinstance(entry_meta, dict) else {}, episode.source
                )
                sender = entry.get("sender")
                if isinstance(sender, str) and sender.strip():
                    clean_meta["senders"] = [sender.strip()]
                constituents.append(
                    EventEpisode(
                        episode_id=episode.episode_id,
                        source=episode.source,
                        channel_id=episode.channel_id,
                        window_start_ms=ts_ms,
                        window_end_ms=ts_ms,
                        event_ids=[ev_id],
                        merged_text=text,
                        raw_count=1,
                        priority=episode.priority,
                        fast_tracked=episode.fast_tracked,
                        metadata=clean_meta,
                    )
                )
            if constituents:
                return constituents

        # Fallback for episodes built without `event_entries`: preserve episode metadata!
        lines = [ln for ln in episode.merged_text.splitlines() if ln.strip()]
        if len(lines) <= 1:
            return [episode]
        inherited_meta = {
            k: v
            for k, v in episode.metadata.items()
            if not k.startswith("trigger_") and k != "event_entries"
        }
        return [
            EventEpisode(
                episode_id=episode.episode_id,
                source=episode.source,
                channel_id=episode.channel_id,
                window_start_ms=episode.window_end_ms,
                window_end_ms=episode.window_end_ms,
                event_ids=[episode.event_ids[min(idx, len(episode.event_ids) - 1)]],
                merged_text=line,
                raw_count=1,
                priority=episode.priority,
                fast_tracked=episode.fast_tracked,
                metadata=dict(inherited_meta),
            )
            for idx, line in enumerate(lines)
        ]

    def _filter_suppressed_constituents(
        self,
        episode: EventEpisode,
    ) -> tuple[str, tuple[EventEpisode, EventEpisode, str, PreferenceSignal] | None]:
        """Exclude auto-suppressed constituents while keeping per-event topic & sender metadata.

        Returns:
          - `("all_suppressed", None)` when every constituent is auto-suppressed (must drop!).
          - `("filtered", (filtered_ep, primary_ep, primary_topic, primary_sig))` when partial.
          - `("unchanged", None)` when no constituent was suppressed or single-event episode.
        """
        if self._preference_engine is None:
            return "unchanged", None
        constituents = self._extract_constituent_episodes(episode)
        if len(constituents) <= 1:
            return "unchanged", None

        kept: list[tuple[EventEpisode, str, PreferenceSignal]] = []
        dropped_any = False
        for item in constituents:
            item_topic = self._resolve_topic_key(item)
            item_sig = self._preference_engine.get_signal(
                episode.source,
                episode.channel_id,
                item_topic,
            )
            if item_sig.auto_suppressed:
                dropped_any = True
            else:
                kept.append((item, item_topic, item_sig))

        if not kept:
            return "all_suppressed", None
        if not dropped_any:
            return "unchanged", None

        # Choose the highest-urgency kept constituent as primary (breaking ties by recency)
        # so a trailing casual line cannot poison source_prior/topic_key of an earlier actionable item.
        primary_ep, primary_topic, primary_sig = max(
            kept,
            key=lambda tup: (
                self._score_single_line_urgency(_extract_semantic_text(tup[0].merged_text))[0],
                tup[0].window_end_ms,
            ),
        )
        kept_ids: list[str] = []
        kept_meta: dict[str, Any] = {}
        kept_entries: list[dict[str, Any]] = []
        kept_senders: list[str] = []
        seen_senders: set[str] = set()
        any_private = False
        for item, _, _ in kept:
            kept_ids.extend(item.event_ids)
            clean = _sanitize_event_metadata(item.metadata, episode.source)
            any_private |= clean.get("privacy_sensitive") is True
            kept_meta.update(clean)
            senders = item.metadata.get("senders")
            sender_val = senders[0] if isinstance(senders, list) and senders else ""
            if sender_val and sender_val not in seen_senders:
                seen_senders.add(sender_val)
                kept_senders.append(sender_val)
            kept_entries.append(
                {
                    "event_id": item.event_ids[0],
                    "text": item.merged_text,
                    "sender": sender_val,
                    "timestamp_ms": item.window_end_ms,
                    "metadata": clean,
                }
            )
        if kept_senders:
            kept_meta["senders"] = kept_senders
        if any_private:
            kept_meta["privacy_sensitive"] = True
        if episode.metadata.get("trigger_event_id") in kept_ids:
            for key in (
                "trigger_event_id",
                "trigger_text",
                "trigger_sender",
                "trigger_timestamp_ms",
            ):
                if key in episode.metadata:
                    kept_meta[key] = episode.metadata[key]
            trigger_meta = episode.metadata.get("trigger_metadata")
            if isinstance(trigger_meta, dict):
                kept_meta["trigger_metadata"] = _sanitize_event_metadata(
                    trigger_meta, episode.source
                )
        if len(kept_entries) > 1:
            kept_meta["event_entries"] = kept_entries

        filtered_ep = episode.model_copy(
            update={
                "window_start_ms": min(item.window_start_ms for item, _, _ in kept),
                "window_end_ms": max(item.window_end_ms for item, _, _ in kept),
                "event_ids": kept_ids,
                "merged_text": "\n".join(item.merged_text for item, _, _ in kept),
                "raw_count": len(kept),
                "metadata": kept_meta,
            }
        )
        return "filtered", (filtered_ep, primary_ep, primary_topic, primary_sig)

    def _retrieve_hits(
        self,
        episode: EventEpisode,
        *,
        now_ms: int | None,
    ) -> list[MemoryHit]:
        if self._working_memory is None:
            return []
        try:
            hits = self._working_memory.retrieve_related(
                episode,
                now_ms=now_ms,
                min_urgency=2,  # type: ignore[call-arg]
            )
        except TypeError:
            hits = self._working_memory.retrieve_related(episode, now_ms=now_ms)
        # Ignore urgency=1 noise entries so casual chatter never self-amplifies via memory overlap.
        return [h for h in hits if h.urgency >= 2]

    def _compute_source_prior(
        self,
        episode: EventEpisode,
        *,
        clean_text: str,
        is_negated: bool,
        is_pure_casual: bool,
    ) -> float:
        base_prior = DEFAULT_SOURCE_PRIORS.get(episode.source, 0.35)
        if is_pure_casual or is_negated:
            return min(base_prior, 0.05)

        # Also check channel/sender hints for obvious casual or bulk-newsletter streams
        channel_lower = episode.channel_id.lower()
        senders = episode.metadata.get("senders")
        sender_blob = " ".join(str(s) for s in senders) if isinstance(senders, list) else ""
        if _CASUAL_CHAT_CUE_RE.search(channel_lower) or _CASUAL_CHAT_CUE_RE.search(sender_blob):
            if not _FAILURE_DEGRADATION_RE.search(clean_text) and not _TIME_CRITICAL_STRONG_RE.search(
                clean_text
            ):
                return min(base_prior, 0.05)

        return base_prior

    def _score_single_line_urgency(self, line_text: str) -> tuple[float, bool, bool]:
        """Compute urgency similarity for a single logical message line without cross-line negation leakage."""
        proto_sim = 0.0
        for proto in self._prototypes:
            sim = _clamp01(self._backend.similarity(line_text, proto))
            if sim > proto_sim:
                proto_sim = sim

        cue_score, is_negated, is_pure_casual = _compute_operational_cues(line_text)
        if is_negated:
            raw_urgency = min(1.0, proto_sim + 0.20 * cue_score)
            urgency_sim = _clamp01(raw_urgency - self._config.negation_penalty)
        elif is_pure_casual:
            raw_urgency = min(1.0, proto_sim + 0.20 * cue_score)
            urgency_sim = _clamp01(raw_urgency - 0.20)
        else:
            urgency_sim = _clamp01(proto_sim + cue_score)
        return urgency_sim, is_negated, is_pure_casual

    def _score_components(
        self,
        episode: EventEpisode,
        *,
        related_hits: list[MemoryHit],
        signal: PreferenceSignal | None,
        update_novelty: bool = True,
    ) -> tuple[float, dict[str, float]]:
        clean_text = _extract_semantic_text(episode.merged_text)

        # 1. Per-line urgency scoring so one negated drill line never poisons a real incident in the same bucket.
        raw_lines = [
            _extract_semantic_text(ln)
            for ln in episode.merged_text.splitlines()
            if ln.strip()
        ]
        if not raw_lines:
            raw_lines = [clean_text]

        line_results = [self._score_single_line_urgency(ln) for ln in raw_lines]
        urgency_sim = max(r[0] for r in line_results)
        all_negated = all(r[1] for r in line_results)
        all_pure_casual = all(r[2] for r in line_results)

        # 2. Cross-source working-memory overlap
        memory_overlap = _compute_memory_overlap(related_hits, episode)

        # 3. Per-channel novelty (relevance-gated when zero urgency & zero memory overlap)
        channel_key = (episode.source, episode.channel_id)
        history = self._novelty_windows.get(channel_key)
        if not history:
            novelty = 1.0
        else:
            max_recent_sim = max(
                (_clamp01(self._backend.similarity(clean_text, prev)) for prev in history),
                default=0.0,
            )
            novelty = _clamp01(1.0 - max_recent_sim)

        if update_novelty:
            if history is None:
                if len(self._novelty_windows) >= 256:
                    oldest_key = next(iter(self._novelty_windows))
                    self._novelty_windows.pop(oldest_key, None)
                history = deque(maxlen=self._config.novelty_window_size)
                self._novelty_windows[channel_key] = history
            history.append(clean_text)

        effective_novelty = (
            novelty * 0.25 if (urgency_sim <= 0.05 and memory_overlap <= 0.05) else novelty
        )

        # 4. Honest source prior + learned user preference bias
        source_prior = self._compute_source_prior(
            episode,
            clean_text=clean_text,
            is_negated=all_negated,
            is_pure_casual=all_pure_casual,
        )
        preference_bias = signal.weight_bias if signal is not None else 0.0

        computed_score = _clamp01(
            self._config.w_urgency * urgency_sim
            + self._config.w_memory * memory_overlap
            + self._config.w_novelty * effective_novelty
            + self._config.w_source_prior * source_prior
            + preference_bias
        )

        components = {
            "urgency_sim": round(urgency_sim, 6),
            "memory_overlap": round(memory_overlap, 6),
            "novelty": round(novelty, 6),
            "source_prior": round(source_prior, 6),
            "preference_bias": round(preference_bias, 6),
        }
        return computed_score, components

    def is_subtle_urgent_event(self, event: RawEvent) -> bool:
        """Fast side-effect-free CPU peek to let L0 early-flush subtle semantic urgents."""
        if not self._config.enabled:
            return False
        if event.source in (EventSource.FOREGROUND_CHAT, EventSource.FOCUS_STATE):
            return False
        ephemeral = EventEpisode(
            episode_id=f"peek-{event.event_id}",
            source=event.source,
            channel_id=event.channel_id,
            window_start_ms=event.timestamp_ms,
            window_end_ms=event.timestamp_ms,
            event_ids=[event.event_id],
            merged_text=event.content,
            raw_count=1,
            priority=Priority.P2_NORMAL,
            metadata=dict(event.metadata),
        )
        topic_key = self._resolve_topic_key(ephemeral)
        sig: PreferenceSignal | None = None
        if self._preference_engine is not None:
            sig = self._preference_engine.get_signal(event.source, event.channel_id, topic_key)
            if sig.auto_suppressed:
                return False
        related_hits = self._retrieve_hits(ephemeral, now_ms=event.timestamp_ms)
        computed_score, _ = self._score_components(
            ephemeral,
            related_hits=related_hits,
            signal=sig,
            update_novelty=False,
        )
        return computed_score >= self._config.promote_threshold

    def score(
        self,
        episode: EventEpisode,
        *,
        now_ms: int | None = None,
    ) -> L1Evaluation:
        """Score one `EventEpisode` and decide drop vs priority assignment for L2."""
        t0 = time.perf_counter()
        self._stats.total_in += 1

        trigger_ep = self._extract_trigger_episode(episode)
        primary_ep = trigger_ep if trigger_ep is not None else episode
        topic_key = self._resolve_topic_key(primary_ep)

        # 1. Foreground P0 always passes straight through untouched.
        if (
            episode.priority == Priority.P0_FOREGROUND
            or episode.source == EventSource.FOREGROUND_CHAT
        ):
            related_hits = self._retrieve_hits(episode, now_ms=now_ms)
            mem_overlap = _compute_memory_overlap(related_hits, episode)
            updated_ep = episode.model_copy(
                update={"l1_score": 1.0, "priority": Priority.P0_FOREGROUND}
            )
            self._stats.passed_fast_track += 1
            self._stats.passed_to_l2 += 1
            scoring_ms = (time.perf_counter() - t0) * 1000.0
            self._stats.total_scoring_ms += scoring_ms
            return L1Evaluation(
                episode=updated_ep,
                should_escalate=True,
                dropped_reason=None,
                promoted=False,
                score=1.0,
                components={
                    "urgency_sim": 1.0,
                    "memory_overlap": round(mem_overlap, 6),
                    "novelty": 1.0,
                    "source_prior": 1.0,
                    "preference_bias": 0.0,
                },
                related_hits=related_hits,
                topic_key=topic_key,
                scoring_ms=scoring_ms,
            )

        # 2. Check learned user suppression signal against the trigger and constituent topics,
        #    excluding suppressed buffered constituents while preserving per-event topic metadata.
        active_episode = episode
        signal: PreferenceSignal | None = None
        if self._preference_engine is not None:
            signal = self._preference_engine.get_signal(
                episode.source,
                episode.channel_id,
                topic_key,
            )
            if self._config.enabled and not episode.fast_tracked:
                status, filtered = self._filter_suppressed_constituents(episode)
                if status == "all_suppressed" or (status == "unchanged" and signal.auto_suppressed):
                    updated_ep = episode.model_copy(
                        update={"l1_score": 0.0, "priority": Priority.P3_DIGEST}
                    )
                    self._stats.dropped_suppressed += 1
                    scoring_ms = (time.perf_counter() - t0) * 1000.0
                    self._stats.total_scoring_ms += scoring_ms
                    return L1Evaluation(
                        episode=updated_ep,
                        should_escalate=False,
                        dropped_reason="auto_suppressed",
                        promoted=False,
                        score=0.0,
                        components={
                            "urgency_sim": 0.0,
                            "memory_overlap": 0.0,
                            "novelty": 0.0,
                            "source_prior": 0.0,
                            "preference_bias": round(signal.weight_bias, 6),
                        },
                        related_hits=[],
                        topic_key=topic_key,
                        scoring_ms=scoring_ms,
                    )
                if status == "filtered" and filtered is not None:
                    active_episode, rescued_primary, rescued_topic, rescued_sig = filtered
                    if (
                        signal.auto_suppressed
                        or trigger_ep is None
                        or "trigger_event_id" not in active_episode.metadata
                    ):
                        primary_ep, topic_key, signal = (
                            rescued_primary,
                            rescued_topic,
                            rescued_sig,
                        )

        related_hits = self._retrieve_hits(primary_ep, now_ms=now_ms)
        if primary_ep is not active_episode and len(related_hits) < 5:
            seen_hit_ids = {h.episode_id for h in related_hits}
            for extra_hit in self._retrieve_hits(active_episode, now_ms=now_ms):
                if extra_hit.episode_id not in seen_hit_ids:
                    related_hits.append(extra_hit)
                    seen_hit_ids.add(extra_hit.episode_id)
                    if len(related_hits) >= 5:
                        break

        computed_score, components = self._score_components(
            primary_ep,
            related_hits=related_hits,
            signal=signal,
            update_novelty=True,
        )
        if primary_ep is not active_episode:
            full_lines = [
                _extract_semantic_text(ln)
                for ln in active_episode.merged_text.splitlines()
                if ln.strip()
            ]
            if full_lines:
                max_full_urg = max(self._score_single_line_urgency(ln)[0] for ln in full_lines)
                if max_full_urg > components["urgency_sim"]:
                    delta = self._config.w_urgency * (max_full_urg - components["urgency_sim"])
                    components["urgency_sim"] = round(max_full_urg, 6)
                    computed_score = _clamp01(computed_score + delta)

        is_early_l1_flush = (
            episode.metadata.get("urgent_reason") == "l1_semantic_early_flush"
            or episode.metadata.get("fast_track_reason") == "l1_semantic_early_flush"
        )
        if is_early_l1_flush:
            computed_score = max(computed_score, self._config.drop_threshold)

        # 2b. Apply dynamic user customization rules (safety rail: critical urgency penetrates soft mutes).
        if self._rule_store is not None and self._config.enabled:
            is_critical_ep = (
                episode.fast_tracked
                or is_early_l1_flush
                or computed_score >= self._config.promote_threshold
                or components.get("urgency_sim", 0.0) >= 0.75
            )
            mute_rule = self._rule_store.match_episode_mute(
                active_episode,
                is_critical_urgent=is_critical_ep,
                now_ms=now_ms,
            )
            if mute_rule is not None:
                updated_ep = active_episode.model_copy(
                    update={"l1_score": 0.0, "priority": Priority.P3_DIGEST}
                )
                self._stats.dropped_suppressed += 1
                scoring_ms = (time.perf_counter() - t0) * 1000.0
                self._stats.total_scoring_ms += scoring_ms
                return L1Evaluation(
                    episode=updated_ep,
                    should_escalate=False,
                    dropped_reason="dynamic_rule_muted",
                    promoted=False,
                    score=0.0,
                    components=components,
                    related_hits=[],
                    topic_key=topic_key,
                    scoring_ms=scoring_ms,
                )
            boost_reason = self._rule_store.match_episode_boost(active_episode, now_ms=now_ms)
            if boost_reason is not None:
                computed_score = max(computed_score, max(0.85, self._config.promote_threshold))

        # 3. L0 hard-rule fast-tracked P1_URGENT passes straight through with cross-source hits.
        if episode.fast_tracked:
            fast_score = max(0.85, computed_score)
            fast_priority = (
                Priority.P1_URGENT
                if episode.priority > Priority.P1_URGENT
                else episode.priority
            )
            updated_ep = episode.model_copy(
                update={"l1_score": fast_score, "priority": fast_priority}
            )
            self._stats.passed_fast_track += 1
            self._stats.passed_to_l2 += 1
            scoring_ms = (time.perf_counter() - t0) * 1000.0
            self._stats.total_scoring_ms += scoring_ms
            return L1Evaluation(
                episode=updated_ep,
                should_escalate=True,
                dropped_reason=None,
                promoted=False,
                score=fast_score,
                components=components,
                related_hits=related_hits,
                topic_key=topic_key,
                scoring_ms=scoring_ms,
            )

        # 4. Ablation bypass when L1 filtering/promotion is explicitly disabled.
        if not self._config.enabled:
            updated_ep = episode.model_copy(update={"l1_score": computed_score})
            self._stats.passed_to_l2 += 1
            scoring_ms = (time.perf_counter() - t0) * 1000.0
            self._stats.total_scoring_ms += scoring_ms
            return L1Evaluation(
                episode=updated_ep,
                should_escalate=True,
                dropped_reason=None,
                promoted=False,
                score=computed_score,
                components=components,
                related_hits=related_hits,
                topic_key=topic_key,
                scoring_ms=scoring_ms,
            )

        # 5. Apply 4-component thresholds (drop -> P3_DIGEST -> P2_NORMAL -> promote P1_URGENT).
        drop_th = self._config.drop_threshold
        promote_th = max(drop_th, self._config.promote_threshold)
        normal_th = min(promote_th, max(drop_th, self._config.normal_threshold))

        # Retention adjustment for routine work collaboration items (review/approval/meeting/report):
        # strictly separated from urgent-promotion eligibility (capped below `promote_th` and
        # skipped whenever the user has applied negative preference feedback).
        if computed_score < drop_th and (signal is None or signal.weight_bias >= 0.0):
            active_lines = [
                _extract_semantic_text(ln)
                for ln in active_episode.merged_text.splitlines()
                if ln.strip()
            ]
            has_routine_collab = any(
                bool(_COLLAB_ITEM_RE.search(ln))
                and not bool(_NEGATION_RE.search(ln))
                and not bool(_CASUAL_CHAT_CUE_RE.search(ln))
                for ln in active_lines
            )
            if has_routine_collab and promote_th > drop_th:
                retention_cap = max(drop_th, promote_th - 0.05)
                computed_score = min(retention_cap, max(computed_score, drop_th + 0.04))

        if computed_score < drop_th:
            should_escalate = False
            dropped_reason: str | None = "below_drop_threshold"
            promoted = False
            new_priority = Priority.P3_DIGEST
            self._stats.dropped_low_score += 1
        elif computed_score >= promote_th:
            should_escalate = True
            dropped_reason = None
            promoted = True
            new_priority = Priority.P1_URGENT
            self._stats.promoted_urgent += 1
            self._stats.passed_to_l2 += 1
        elif computed_score >= normal_th:
            should_escalate = True
            dropped_reason = None
            promoted = False
            new_priority = Priority.P2_NORMAL
            self._stats.passed_to_l2 += 1
        else:
            should_escalate = True
            dropped_reason = None
            promoted = False
            new_priority = Priority.P3_DIGEST
            self._stats.passed_to_l2 += 1

        updated_ep = active_episode.model_copy(
            update={"l1_score": computed_score, "priority": new_priority}
        )
        scoring_ms = (time.perf_counter() - t0) * 1000.0
        self._stats.total_scoring_ms += scoring_ms
        return L1Evaluation(
            episode=updated_ep,
            should_escalate=should_escalate,
            dropped_reason=dropped_reason,
            promoted=promoted,
            score=computed_score,
            components=components,
            related_hits=related_hits,
            topic_key=topic_key,
            scoring_ms=scoring_ms,
        )


__all__ = [
    "BilingualLexicalBackend",
    "DEFAULT_SOURCE_PRIORS",
    "DEFAULT_URGENCY_PROTOTYPES",
    "EmbeddingBackend",
    "L1Config",
    "L1Evaluation",
    "L1Scorer",
    "L1Stats",
]
