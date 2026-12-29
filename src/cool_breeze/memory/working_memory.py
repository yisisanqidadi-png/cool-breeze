"""Bounded episode retrieval and topic-level alert cooldowns."""

from __future__ import annotations

import hashlib
import json
import re

from pydantic import BaseModel, Field

from cool_breeze.core.clock import Clock, RealClock
from cool_breeze.core.memory_types import CooldownResult, MemoryHit
from cool_breeze.core.schemas import EventEpisode, EventSource
from cool_breeze.memory.store import MemoryStore, tokenize_bilingual

_L0_HEADER = re.compile(r"^\[\d{2}:\d{2}:\d{2} \| [^\]\n]*\]\s*", re.MULTILINE)
_IDENTIFIER = re.compile(r"(?<![a-z0-9])[a-z0-9]+(?:[-/][a-z0-9]+)+")
_MENTION = re.compile(r"(?<!\w)@[\w-]+")
_TECH = frozenset(
    "redis oauth oauth2 oom ci cd main master k8s kubernetes sql api mysql postgres "
    "postgresql nginx docker kafka grpc dns tls ssl cpu gpu http https jwt".split()
)
_KEYWORDS = (
    "支付网关",
    "订单回调",
    "连接池",
    "客户演示",
    "架构评审",
    "生产故障",
    "内存溢出",
    "数据库",
    "网关",
    "证书",
    "签名",
    "线上故障",
    "服务宕机",
    "负载均衡",
    "缓存",
    "部署",
)
_RETRIEVAL_STOPWORDS = frozenset(
    (
        "a an the to of in on at by for and or is are was were be been being with from as it "
        "its this that these those we you he she they i me my our your their his her not no "
        "yes ok hi hello thanks please has have had do does did will would can could should "
        "about into out up down over under just very some any all more most than then now "
        "here there when where what which who how why today tomorrow yesterday "
        "的是 了在 我们 你们 大家 今天 明天 一下 可以 这个 那个 没有 已经 还是 怎么 什么 收到 好的"
    ).split()
)


def _meaningful_tokens(text: str) -> set[str]:
    """Return retrieval tokens excluding generic stopwords and single-letter ASCII noise."""
    result: set[str] = set()
    for tok in tokenize_bilingual(text):
        if tok in _RETRIEVAL_STOPWORDS:
            continue
        if tok.isascii() and len(tok) < 2:
            continue
        result.add(tok)
    return result


class WorkingMemoryConfig(BaseModel):
    working_window_ms: int = Field(default=3_600_000, gt=0)
    alert_cooldown_ms: int = Field(default=1_200_000, ge=0)
    cross_source_boost: float = Field(default=1.6, gt=0)
    max_retained_episodes: int = Field(default=2000, ge=1)


class WorkingMemory:
    def __init__(
        self,
        store: MemoryStore,
        config: WorkingMemoryConfig | None = None,
        *,
        clock: Clock | None = None,
    ) -> None:
        self.store = store
        self.config = config or WorkingMemoryConfig()
        self.clock = clock or RealClock()

    def extract_entities(self, text: str, metadata: dict[str, object] | None = None) -> list[str]:
        """Order specific identifiers ahead of broader keywords and mentions."""
        text = _L0_HEADER.sub("", text).lower()
        identifiers = [s for s in _IDENTIFIER.findall(text) if re.search("[a-z]", s)]
        # A host with a numeric suffix is more specific than a service or branch.
        identifiers.sort(key=lambda s: not s[-1].isdigit())
        entities = list(identifiers)
        for key in ("service", "branch", "project", "topic"):
            value = (metadata or {}).get(key)
            if isinstance(value, str) and value.strip():
                entities.append(" ".join(value.lower().split()))
        entities.extend(phrase for phrase in _KEYWORDS if phrase in text)
        entities.extend(word for word in re.findall("[a-z0-9]+", text) if word in _TECH)
        entities.extend(_MENTION.findall(text))
        return list(dict.fromkeys(entities))

    def topic_fingerprint(self, episode: EventEpisode) -> str:
        """Anchor specific topics across channels, scoping generic reports to their channel."""
        entities = self.extract_entities(episode.merged_text, episode.metadata)
        channel = episode.channel_id.strip().lower().lstrip("#")
        if entities and (_IDENTIFIER.fullmatch(entities[0]) or entities[0] in _KEYWORDS):
            topic = entities[0]
        elif entities:
            topic = f"{channel}|{' '.join(sorted(entities[:3]))}"
        else:
            text = _L0_HEADER.sub("", episode.merged_text)
            topic = f"{channel}|{' '.join(tokenize_bilingual(text)[:8])}"
        return hashlib.blake2s(topic.encode(), digest_size=10).hexdigest()

    def record_episode(
        self,
        episode: EventEpisode,
        *,
        summary: str,
        urgency: int = 2,
        now_ms: int | None = None,
        entities: list[str] | None = None,
    ) -> None:
        if not 1 <= urgency <= 5:
            raise ValueError("urgency must be between 1 and 5")
        now = self.clock.now_ms() if now_ms is None else now_ms
        text = _L0_HEADER.sub("", episode.merged_text)
        if entities is None:
            entities = self.extract_entities(text, episode.metadata)
        tokens = tokenize_bilingual(f"{text} {summary}")
        is_private = bool(episode.metadata.get("privacy_sensitive", False)) or (
            episode.source in (EventSource.AUDIO_VOICE, EventSource.CAMERA_VISION)
            and episode.metadata.get("privacy_sensitive") is not False
        )
        with self.store.lock, self.store.connection as db:
            db.execute(
                """INSERT INTO working_episodes
                   (episode_id, source, channel_id, timestamp_ms, summary, entities_json,
                    search_tokens, urgency, privacy_sensitive)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(episode_id) DO UPDATE SET
                       source=excluded.source, channel_id=excluded.channel_id,
                       timestamp_ms=excluded.timestamp_ms, summary=excluded.summary,
                       entities_json=excluded.entities_json, search_tokens=excluded.search_tokens,
                       urgency=excluded.urgency, privacy_sensitive=excluded.privacy_sensitive""",
                (
                    episode.episode_id,
                    episode.source,
                    episode.channel_id,
                    now,
                    summary,
                    json.dumps(entities, ensure_ascii=False),
                    " ".join(tokens),
                    urgency,
                    int(is_private),
                ),
            )
            norm_entities = list(
                dict.fromkeys(e.strip().lower() for e in entities if isinstance(e, str) and e.strip())
            )
            db.execute(
                "DELETE FROM working_episode_entities WHERE episode_id = ?",
                (episode.episode_id,),
            )
            if norm_entities:
                db.executemany(
                    """INSERT OR IGNORE INTO working_episode_entities(episode_id, entity)
                       VALUES (?, ?)""",
                    ((episode.episode_id, ent) for ent in norm_entities),
                )
            db.execute(
                "DELETE FROM working_episodes WHERE timestamp_ms < ?",
                (now - self.config.working_window_ms,),
            )
            db.execute(
                """DELETE FROM working_episodes WHERE rowid IN (
                       SELECT rowid FROM working_episodes
                       ORDER BY timestamp_ms DESC, rowid DESC LIMIT -1 OFFSET ?
                   )""",
                (self.config.max_retained_episodes,),
            )

    def retrieve_related(
        self,
        episode: EventEpisode,
        *,
        now_ms: int | None = None,
        limit: int = 5,
        min_urgency: int = 1,
    ) -> list[MemoryHit]:
        if limit <= 0:
            return []
        now = self.clock.now_ms() if now_ms is None else now_ms
        window = self.config.working_window_ms
        tokens = _meaningful_tokens(_L0_HEADER.sub("", episode.merged_text))
        entities = {
            e.strip().lower()
            for e in self.extract_entities(episode.merged_text, episode.metadata)
            if e.strip()
        }
        if not tokens and not entities:
            return []

        with self.store.lock:
            db = self.store.connection
            use_fts = self.store.fts5_available
            # Bound SQLite IN/FTS5 parameters cleanly (avoids 32k variable limit & O(N) OR-query stalls).
            sorted_entities = sorted(entities)[:64]
            ranked_tokens = sorted(tokens, key=lambda t: (-len(t), t))[:48]
            ent_placeholders = ", ".join("?" for _ in sorted_entities)

            # Indexed retrieval: combine FTS5 matches + indexed entity table without full-window scan.
            if use_fts and ranked_tokens and sorted_entities:
                query = " OR ".join(f'"{token}"' for token in ranked_tokens)
                rows = db.execute(
                    f"""WITH fts_matches AS MATERIALIZED (
                           SELECT rowid, -bm25(working_episodes_fts) AS score
                           FROM working_episodes_fts WHERE working_episodes_fts MATCH ?
                       ),
                       entity_matches AS MATERIALIZED (
                           SELECT episode_id, COUNT(*) AS entity_overlap
                           FROM working_episode_entities
                           WHERE entity IN ({ent_placeholders})
                           GROUP BY episode_id
                       ),
                       candidate_rows AS (
                           SELECT rowid FROM fts_matches
                           UNION
                           SELECT e.rowid FROM working_episodes e
                           JOIN entity_matches em ON em.episode_id = e.episode_id
                       )
                       SELECT e.*, COALESCE(m.score, 0.0) AS score,
                              COALESCE(em.entity_overlap, 0) AS entity_overlap
                       FROM candidate_rows c
                       JOIN working_episodes e ON e.rowid = c.rowid
                       LEFT JOIN fts_matches m ON m.rowid = e.rowid
                       LEFT JOIN entity_matches em ON em.episode_id = e.episode_id
                       WHERE e.timestamp_ms BETWEEN ? AND ? AND e.episode_id != ?
                         AND e.urgency >= ?""",
                    (query, *sorted_entities, now - window, now, episode.episode_id, min_urgency),
                )
            elif use_fts and ranked_tokens:
                query = " OR ".join(f'"{token}"' for token in ranked_tokens)
                rows = db.execute(
                    """WITH fts_matches AS MATERIALIZED (
                           SELECT rowid, -bm25(working_episodes_fts) AS score
                           FROM working_episodes_fts WHERE working_episodes_fts MATCH ?
                       )
                       SELECT e.*, m.score AS score, 0 AS entity_overlap
                       FROM fts_matches m
                       JOIN working_episodes e ON e.rowid = m.rowid
                       WHERE e.timestamp_ms BETWEEN ? AND ? AND e.episode_id != ?
                         AND e.urgency >= ?""",
                    (query, now - window, now, episode.episode_id, min_urgency),
                )
            elif sorted_entities and (not ranked_tokens):
                rows = db.execute(
                    f"""WITH entity_matches AS MATERIALIZED (
                           SELECT episode_id, COUNT(*) AS entity_overlap
                           FROM working_episode_entities
                           WHERE entity IN ({ent_placeholders})
                           GROUP BY episode_id
                       )
                       SELECT e.*, 0.0 AS score, em.entity_overlap AS entity_overlap
                       FROM entity_matches em
                       JOIN working_episodes e ON e.episode_id = em.episode_id
                       WHERE e.timestamp_ms BETWEEN ? AND ? AND e.episode_id != ?
                         AND e.urgency >= ?""",
                    (*sorted_entities, now - window, now, episode.episode_id, min_urgency),
                )
            else:
                rows = db.execute(
                    """SELECT *, 0.0 AS score, 0 AS entity_overlap FROM working_episodes
                       WHERE timestamp_ms BETWEEN ? AND ? AND episode_id != ?
                         AND urgency >= ?""",
                    (now - window, now, episode.episode_id, min_urgency),
                )

            candidates = []
            for row in rows:
                stored = json.loads(row["entities_json"])
                if use_fts and (tokens or sorted_entities):
                    overlap = int(row["entity_overlap"])
                else:
                    overlap = len(entities.intersection(entity.lower() for entity in stored))
                row_meaningful = {
                    tok
                    for tok in str(row["search_tokens"]).split()
                    if tok not in _RETRIEVAL_STOPWORDS and (not tok.isascii() or len(tok) >= 2)
                }
                matched_tokens = tokens.intersection(row_meaningful) if tokens else set()
                if use_fts:
                    words = (row["score"] or 0.0) if matched_tokens else 0.0
                else:
                    words = float(len(matched_tokens))
                if words or overlap:
                    candidates.append((row, stored, words, overlap, len(matched_tokens)))

        # BM25 magnitudes depend on corpus frequency. Normalize relative to the best
        # match and weight by query coverage so lone incidental tokens never saturate relevance.
        best = max((item[2] for item in candidates), default=0.0) or 1.0
        coverage_denom = max(1, min(len(tokens), 2))
        hits = []
        for row, stored, words, overlap, token_hits in candidates:
            cross_source = row["source"] != episode.source
            recency = window / (window + now - row["timestamp_ms"])
            coverage = min(1.0, token_hits / coverage_denom) if token_hits > 0 else 0.0
            lexical_score = (words / best) * coverage if words > 0.0 else 0.0
            score = (lexical_score + overlap) * recency
            if cross_source:
                score *= self.config.cross_source_boost
            hits.append(
                MemoryHit(
                    episode_id=row["episode_id"],
                    source=row["source"],
                    channel_id=row["channel_id"],
                    timestamp_ms=row["timestamp_ms"],
                    summary=row["summary"],
                    entities=stored,
                    urgency=row["urgency"],
                    relevance_score=score,
                    is_cross_source=cross_source,
                    privacy_sensitive=bool(row["privacy_sensitive"]),
                )
            )
        hits.sort(key=lambda hit: (-hit.relevance_score, -hit.timestamp_ms, hit.episode_id))
        return hits[:limit]

    def recent_episodes(
        self,
        *,
        limit: int = 5,
        now_ms: int | None = None,
        min_urgency: int = 1,
    ) -> list[MemoryHit]:
        """Return the most recent episodes still inside the working window."""
        if limit <= 0:
            return []
        now = self.clock.now_ms() if now_ms is None else now_ms
        window = self.config.working_window_ms
        with self.store.lock:
            rows = self.store.connection.execute(
                """SELECT * FROM working_episodes
                   WHERE timestamp_ms BETWEEN ? AND ? AND urgency >= ?
                   ORDER BY timestamp_ms DESC, rowid DESC
                   LIMIT ?""",
                (now - window, now, min_urgency, limit),
            ).fetchall()
        hits: list[MemoryHit] = []
        for row in rows:
            stored = json.loads(row["entities_json"])
            hits.append(
                MemoryHit(
                    episode_id=row["episode_id"],
                    source=row["source"],
                    channel_id=row["channel_id"],
                    timestamp_ms=row["timestamp_ms"],
                    summary=row["summary"],
                    entities=stored,
                    urgency=row["urgency"],
                    relevance_score=1.0,
                    is_cross_source=False,
                    privacy_sensitive=bool(row["privacy_sensitive"]),
                )
            )
        return hits

    def check_cooldown(
        self,
        topic_fingerprint: str,
        *,
        urgency: int,
        now_ms: int | None = None,
    ) -> CooldownResult:
        now = self.clock.now_ms() if now_ms is None else now_ms
        with self.store.lock:
            row = self.store.connection.execute(
                "SELECT last_sent_ms, max_urgency_sent FROM alert_history WHERE topic_fingerprint=?",
                (topic_fingerprint,),
            ).fetchone()
        if row is None:
            return CooldownResult(topic_fingerprint=topic_fingerprint, suppressed=False)
        last_sent, peak = row
        active = now - last_sent < self.config.alert_cooldown_ms
        escalated = active and urgency > peak
        return CooldownResult(
            topic_fingerprint=topic_fingerprint,
            suppressed=active and not escalated,
            escalated=escalated,
            last_sent_ms=last_sent,
            last_urgency=peak,
            reason="urgency_escalated" if escalated else "cooldown_active" if active else "",
        )

    def record_alert_sent(
        self,
        topic_fingerprint: str,
        *,
        episode_id: str,
        urgency: int,
        now_ms: int | None = None,
    ) -> None:
        now = self.clock.now_ms() if now_ms is None else now_ms
        with self.store.lock, self.store.connection as db:
            db.execute(
                """INSERT INTO alert_history
                   (topic_fingerprint, last_episode_id, last_sent_ms, max_urgency_sent)
                   VALUES (?, ?, ?, ?)
                   ON CONFLICT(topic_fingerprint) DO UPDATE SET
                       last_episode_id=excluded.last_episode_id,
                       last_sent_ms=excluded.last_sent_ms,
                       max_urgency_sent=CASE WHEN excluded.last_sent_ms - last_sent_ms >= ?
                           THEN excluded.max_urgency_sent
                           ELSE max(max_urgency_sent, excluded.max_urgency_sent) END,
                       sent_count=sent_count+1""",
                (topic_fingerprint, episode_id, now, urgency, self.config.alert_cooldown_ms),
            )
