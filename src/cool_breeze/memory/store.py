"""SQLite storage shared by working memory and learned user preferences."""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from types import TracebackType
from typing import Self

_TOKEN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*|[\u3400-\u4dbf\u4e00-\u9fff]+")


def tokenize_bilingual(text: str) -> list[str]:
    """Preserve ASCII identifiers and emit overlapping bigrams within each Han run."""
    tokens = []
    for word in _TOKEN.findall(text.lower()):
        if word.isascii():
            tokens.append(word)
        else:
            tokens.extend(word[i : i + 2] for i in range(len(word) - 1))
    return tokens


_SCHEMA = """
CREATE TABLE IF NOT EXISTS working_episodes (
    episode_id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    channel_id TEXT NOT NULL,
    timestamp_ms INTEGER NOT NULL,
    summary TEXT NOT NULL,
    entities_json TEXT NOT NULL,
    search_tokens TEXT NOT NULL,
    urgency INTEGER NOT NULL,
    privacy_sensitive INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS working_episodes_time ON working_episodes(timestamp_ms);
CREATE TABLE IF NOT EXISTS working_episode_entities (
    episode_id TEXT NOT NULL,
    entity TEXT NOT NULL,
    PRIMARY KEY (episode_id, entity),
    FOREIGN KEY (episode_id) REFERENCES working_episodes(episode_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS episode_entities_lookup
    ON working_episode_entities(entity, episode_id);

CREATE TABLE IF NOT EXISTS alert_history (
    topic_fingerprint TEXT PRIMARY KEY,
    last_episode_id TEXT NOT NULL,
    last_sent_ms INTEGER NOT NULL,
    max_urgency_sent INTEGER NOT NULL,
    sent_count INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS user_preferences (
    source TEXT NOT NULL,
    channel_id TEXT NOT NULL,
    topic_key TEXT NOT NULL,
    weight_bias REAL NOT NULL DEFAULT 0.0,
    useful_count INTEGER NOT NULL DEFAULT 0,
    snooze_count INTEGER NOT NULL DEFAULT 0,
    suppress_count INTEGER NOT NULL DEFAULT 0,
    consecutive_suppress INTEGER NOT NULL DEFAULT 0,
    auto_suppressed INTEGER NOT NULL DEFAULT 0,
    updated_at_ms INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (source, channel_id, topic_key)
);
CREATE TABLE IF NOT EXISTS feedback_log (
    feedback_id TEXT PRIMARY KEY,
    episode_id TEXT NOT NULL,
    source TEXT NOT NULL,
    channel_id TEXT NOT NULL,
    topic_key TEXT NOT NULL,
    kind TEXT NOT NULL,
    note TEXT NOT NULL,
    timestamp_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS deferred_alerts (
    defer_id INTEGER PRIMARY KEY AUTOINCREMENT,
    episode_id TEXT NOT NULL,
    source TEXT NOT NULL,
    channel_id TEXT NOT NULL,
    topic_key TEXT NOT NULL,
    deferred_at_ms INTEGER NOT NULL,
    decision_json TEXT NOT NULL,
    flushed INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS pending_alerts_time
    ON deferred_alerts(deferred_at_ms) WHERE flushed = 0;

CREATE TABLE IF NOT EXISTS dynamic_rules (
    rule_id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    target TEXT NOT NULL,
    source TEXT,
    force_mute INTEGER NOT NULL DEFAULT 0,
    created_at_ms INTEGER NOT NULL,
    expires_at_ms INTEGER,
    active INTEGER NOT NULL DEFAULT 1,
    note TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS dynamic_rules_active ON dynamic_rules(active, kind);
"""

# Use the base rowid so replacements and bulk pruning never scan the FTS index by ID.
_FTS_SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS working_episodes_fts
    USING fts5(episode_id UNINDEXED, search_tokens, summary);
CREATE TRIGGER IF NOT EXISTS episodes_insert AFTER INSERT ON working_episodes BEGIN
    INSERT INTO working_episodes_fts(rowid, episode_id, search_tokens, summary)
    VALUES (new.rowid, new.episode_id, new.search_tokens, new.summary);
END;
CREATE TRIGGER IF NOT EXISTS episodes_delete AFTER DELETE ON working_episodes BEGIN
    DELETE FROM working_episodes_fts WHERE rowid = old.rowid;
END;
CREATE TRIGGER IF NOT EXISTS episodes_update AFTER UPDATE ON working_episodes BEGIN
    DELETE FROM working_episodes_fts WHERE rowid = old.rowid;
    INSERT INTO working_episodes_fts(rowid, episode_id, search_tokens, summary)
    VALUES (new.rowid, new.episode_id, new.search_tokens, new.summary);
END;
"""

# A database may move between SQLite builds. Suspend index maintenance while
# FTS5 is absent, then populate the index from retained episodes on its return.
_DISABLE_FTS = """
DROP TRIGGER IF EXISTS episodes_insert;
DROP TRIGGER IF EXISTS episodes_delete;
DROP TRIGGER IF EXISTS episodes_update;
"""


def _has_fts5(db: sqlite3.Connection) -> bool:
    return any(row[0] == "fts5" for row in db.execute("PRAGMA module_list"))


class MemoryStore:
    """One lazily opened SQLite connection. Use as a context manager or close explicitly."""

    def __init__(self, path: str | Path = ":memory:") -> None:
        self.path = str(path)
        self._connection: sqlite3.Connection | None = None
        self.fts5_available = False

    def open(self) -> Self:
        if self._connection is not None:
            return self
        if self.path != ":memory:" and not self.path.startswith("file:"):
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path)
        try:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA busy_timeout=5000")
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("PRAGMA recursive_triggers=ON")  # DELETE triggers on REPLACE
            if self.path != ":memory:":
                db.execute("PRAGMA journal_mode=WAL")
                db.execute("PRAGMA synchronous=NORMAL")
            self.fts5_available = _has_fts5(db)
            self._setup_schema(db)
        except Exception:
            db.close()
            raise
        self._connection = db
        return self

    def _setup_schema(self, db: sqlite3.Connection) -> None:
        indexed = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='trigger' AND name='episodes_insert'"
        ).fetchone()
        search = _FTS_SCHEMA if self.fts5_available else _DISABLE_FTS
        with db:
            db.executescript("BEGIN IMMEDIATE;\n" + _SCHEMA + search)
            cols = {
                row["name"]
                for row in db.execute("PRAGMA table_info(working_episodes)").fetchall()
            }
            if "privacy_sensitive" not in cols:
                # Conservatively classify pre-existing rows from legacy schemas (which discarded
                # sensitivity metadata) as private so they cannot spill over to cloud providers.
                db.execute(
                    "ALTER TABLE working_episodes ADD COLUMN privacy_sensitive INTEGER NOT NULL DEFAULT 1"
                )
            if self.fts5_available and not indexed:
                db.execute("DELETE FROM working_episodes_fts")
                db.execute(
                    """INSERT INTO working_episodes_fts(rowid, episode_id, search_tokens, summary)
                       SELECT rowid, episode_id, search_tokens, summary FROM working_episodes"""
                )
            has_entities_idx = db.execute(
                "SELECT 1 FROM working_episode_entities LIMIT 1"
            ).fetchone()
            if not has_entities_idx:
                rows = db.execute(
                    "SELECT episode_id, entities_json FROM working_episodes WHERE entities_json != '[]'"
                ).fetchall()
                pairs = []
                for row in rows:
                    try:
                        parsed = json.loads(row["entities_json"])
                    except Exception:
                        continue
                    if isinstance(parsed, list):
                        for entity in parsed:
                            if isinstance(entity, str) and entity.strip():
                                pairs.append((row["episode_id"], entity.strip().lower()))
                if pairs:
                    db.executemany(
                        """INSERT OR IGNORE INTO working_episode_entities(episode_id, entity)
                           VALUES (?, ?)""",
                        pairs,
                    )

    @property
    def connection(self) -> sqlite3.Connection:
        self.open()
        assert self._connection is not None
        return self._connection

    def __enter__(self) -> Self:
        return self.open()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        if self._connection is not None:
            self._connection.close()
            self._connection = None
