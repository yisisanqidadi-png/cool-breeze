"""Dynamic natural-language signal rule engine, hybrid parser, and SQLite persistence.

Implements Track 5.1 conversational customization: users can adjust signal filtering,
watch keywords, VIP senders, and focus etiquette via natural-language Chat with
immediate effect, one-step undo, SQLite durability, and an `urgency=5` safety rail.
"""

from __future__ import annotations

import contextlib
import json
import re
import secrets
import threading
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from cool_breeze.core.clock import Clock, RealClock
from cool_breeze.core.schemas import EventEpisode, EventSource, FocusState, RawEvent
from cool_breeze.memory.store import MemoryStore


class RuleKind(StrEnum):
    """Supported dynamic signal customization rule categories."""

    MUTE_CHANNEL = "mute_channel"
    MUTE_SOURCE = "mute_source"
    MUTE_TOPIC = "mute_topic"
    WATCH_KEYWORD = "watch_keyword"
    ADD_VIP = "add_vip"


class RuleActionType(StrEnum):
    """Whitelisted structured mutations accepted from Chat or REST API."""

    ADD_RULE = "add_rule"
    REMOVE_RULE = "remove_rule"
    UNDO_LAST = "undo_last"
    CLEAR_RULES = "clear_rules"
    LIST_RULES = "list_rules"
    SET_FOCUS = "set_focus"


class RuleAction(BaseModel):
    """Schema-validated rule mutation produced by hybrid NL parser or Qwen3-4B."""

    model_config = ConfigDict(extra="ignore")

    action: RuleActionType
    rule_kind: RuleKind | None = None
    target: str = Field(default="", max_length=64)
    source: EventSource | None = None
    ttl_minutes: int | None = Field(default=None, ge=1, le=10080)
    force_mute: bool = False
    focus_state: FocusState | None = None
    rule_id: str | None = None
    reason: str = ""


class DynamicRule(BaseModel):
    """Active or archived user-customized signal rule persisted in SQLite."""

    model_config = ConfigDict(frozen=True)

    rule_id: str
    kind: RuleKind
    target: str
    source: EventSource | None = None
    force_mute: bool = False
    created_at_ms: int = Field(ge=0)
    expires_at_ms: int | None = None
    active: bool = True
    note: str = ""

    def is_expired(self, now_ms: int) -> bool:
        return self.expires_at_ms is not None and now_ms >= self.expires_at_ms

    def describe_zh(self) -> str:
        """Compact Chinese human-readable description for receipts & UI badges."""
        kind_labels = {
            RuleKind.MUTE_CHANNEL: "彻底屏蔽频道" if self.force_mute else "静默频道",
            RuleKind.MUTE_SOURCE: "彻底屏蔽来源" if self.force_mute else "静默来源",
            RuleKind.MUTE_TOPIC: "彻底屏蔽主题" if self.force_mute else "静默主题",
            RuleKind.WATCH_KEYWORD: "重点关注",
            RuleKind.ADD_VIP: "VIP 提权",
        }
        label = kind_labels[self.kind]
        ttl_tag = ""
        if self.expires_at_ms is not None and self.expires_at_ms > self.created_at_ms:
            mins = max(1, round((self.expires_at_ms - self.created_at_ms) / 60_000))
            ttl_tag = f" ({mins}分钟)"
        rail_tag = " [含急事强制静音]" if self.force_mute else ""
        return f"[{self.rule_id}] {label} `{self.target}`{ttl_tag}{rail_tag}"


class RuleExecutionResult(BaseModel):
    """Structured execution receipt returned after applying one or more RuleActions."""

    applied: list[str] = Field(default_factory=list)
    changed_rule_ids: list[str] = Field(default_factory=list)
    focus_changed_to: FocusState | None = None
    focus_ttl_minutes: int | None = None
    listed_only: bool = False
    active_rules: list[DynamicRule] = Field(default_factory=list)
    undo_available: bool = False
    summary_text: str = ""


class DynamicRuleStore:
    """SQLite-backed (or in-memory) store & fast evaluator for dynamic Chat rules."""

    def __init__(
        self,
        store: MemoryStore | None = None,
        clock: Clock | None = None,
    ) -> None:
        self._store = store
        self._local_lock = threading.RLock()
        self._clock: Clock = clock or RealClock()
        self._rules: dict[str, DynamicRule] = {}
        # Each undo frame stores `(before_snapshot_list_of_active_rules, label)`.
        self._undo_stack: list[tuple[list[DynamicRule], str]] = []
        self._db_data_version: int | None = None
        if self._store is not None:
            with self._db_lock():
                self._load_from_db()

    def _db_lock(self) -> Any:
        return getattr(self._store, "lock", self._local_lock)

    @property
    def undo_available(self) -> bool:
        with self._db_lock():
            return bool(self._undo_stack)

    def _sync_from_db(self) -> None:
        """Reload active rules whenever another connection/process (e.g. MCP) writes to SQLite."""
        if self._store is None:
            return
        version = int(self._store.connection.execute("PRAGMA data_version").fetchone()[0])
        if version == self._db_data_version:
            return
        previous = dict(self._rules)
        self._load_from_db()
        if self._db_data_version is not None and self._rules != previous:
            # Clear local undo history when an external process mutated the rule table.
            self._undo_stack.clear()
        self._db_data_version = version

    def _load_from_db(self) -> None:
        assert self._store is not None
        self._db_data_version = int(
            self._store.connection.execute("PRAGMA data_version").fetchone()[0]
        )
        rows = self._store.connection.execute(
            """SELECT rule_id, kind, target, source, force_mute,
                      created_at_ms, expires_at_ms, active, note
               FROM dynamic_rules
               WHERE active = 1
               ORDER BY created_at_ms ASC"""
        ).fetchall()
        self._rules.clear()
        for row in rows:
            try:
                kind = RuleKind(str(row["kind"]))
                src = EventSource(str(row["source"])) if row["source"] else None
            except ValueError:
                continue
            rule = DynamicRule(
                rule_id=str(row["rule_id"]),
                kind=kind,
                target=str(row["target"]),
                source=src,
                force_mute=bool(row["force_mute"]),
                created_at_ms=int(row["created_at_ms"]),
                expires_at_ms=(
                    int(row["expires_at_ms"]) if row["expires_at_ms"] is not None else None
                ),
                active=bool(row["active"]),
                note=str(row["note"] or ""),
            )
            self._rules[rule.rule_id] = rule

    def _persist_rule(self, rule: DynamicRule, *, commit: bool = True) -> None:
        if self._store is None:
            return
        db = self._store.connection
        sql = """INSERT INTO dynamic_rules
                 (rule_id, kind, target, source, force_mute,
                  created_at_ms, expires_at_ms, active, note)
                 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                 ON CONFLICT(rule_id) DO UPDATE SET
                     kind=excluded.kind,
                     target=excluded.target,
                     source=excluded.source,
                     force_mute=excluded.force_mute,
                     created_at_ms=excluded.created_at_ms,
                     expires_at_ms=excluded.expires_at_ms,
                     active=excluded.active,
                     note=excluded.note"""
        params = (
            rule.rule_id,
            rule.kind.value,
            rule.target,
            rule.source.value if rule.source is not None else None,
            int(rule.force_mute),
            rule.created_at_ms,
            rule.expires_at_ms,
            int(rule.active),
            rule.note,
        )
        if commit:
            with db:
                db.execute(sql, params)
        else:
            db.execute(sql, params)

    def _deactivate_in_db(self, rule_ids: list[str], *, commit: bool = True) -> None:
        if self._store is None or not rule_ids:
            return
        db = self._store.connection
        placeholders = ",".join("?" for _ in rule_ids)
        sql = f"UPDATE dynamic_rules SET active = 0 WHERE rule_id IN ({placeholders})"
        if commit:
            with db:
                db.execute(sql, tuple(rule_ids))
        else:
            db.execute(sql, tuple(rule_ids))

    def _prune_expired(self, now_ms: int, *, commit: bool = True) -> None:
        expired = [rid for rid, r in self._rules.items() if r.is_expired(now_ms)]
        if not expired:
            return
        self._deactivate_in_db(expired, commit=commit)
        for rid in expired:
            self._rules.pop(rid, None)

    def _list_active_unlocked(self, now_ms: int, *, commit: bool = True) -> list[DynamicRule]:
        self._prune_expired(now_ms, commit=commit)
        return sorted(self._rules.values(), key=lambda r: (r.created_at_ms, r.rule_id))

    def list_active(self, now_ms: int | None = None) -> list[DynamicRule]:
        with self._db_lock():
            self._sync_from_db()
            now = self._clock.now_ms() if now_ms is None else now_ms
            return self._list_active_unlocked(now)

    def _snapshot_active(self) -> list[DynamicRule]:
        return list(self._rules.values())

    def _push_undo(self, snapshot: list[DynamicRule], label: str) -> None:
        self._undo_stack.append((snapshot, label))
        if len(self._undo_stack) > 32:
            self._undo_stack.pop(0)

    def _restore_snapshot(
        self, target_rules: list[DynamicRule], *, commit: bool = True
    ) -> None:
        current_ids = set(self._rules.keys())
        target_ids = {r.rule_id for r in target_rules}
        to_deactivate = list(current_ids - target_ids)
        if self._store is not None and commit:
            with self._store.connection:
                if to_deactivate:
                    self._deactivate_in_db(to_deactivate, commit=False)
                for rule in target_rules:
                    self._persist_rule(rule, commit=False)
        else:
            if to_deactivate:
                self._deactivate_in_db(to_deactivate, commit=False)
            for rule in target_rules:
                self._persist_rule(rule, commit=False)
        self._rules = {r.rule_id: r for r in target_rules}

    def _add_rule_unlocked(
        self,
        *,
        kind: RuleKind,
        target: str,
        source: EventSource | None = None,
        ttl_minutes: int | None = None,
        force_mute: bool = False,
        note: str = "",
        now_ms: int,
        record_undo: bool = True,
        commit: bool = True,
    ) -> DynamicRule:
        cleaned = target.strip()
        if not cleaned:
            raise ValueError("Dynamic rule target cannot be empty")
        self._prune_expired(now_ms, commit=commit)

        if kind == RuleKind.MUTE_SOURCE:
            resolved_src = _parse_event_source_alias(cleaned) or source
            if resolved_src is None:
                raise ValueError(f"Unknown EventSource for mute_source rule: {cleaned!r}")
            cleaned = resolved_src.value
            source = resolved_src

        pre_snapshot = self._snapshot_active() if record_undo else None

        expires_at = (now_ms + ttl_minutes * 60_000) if ttl_minutes is not None else None
        norm_target = cleaned.lower()
        norm_key = (
            (norm_target.lstrip("#") or norm_target)
            if kind == RuleKind.MUTE_CHANNEL
            else norm_target
        )

        # Upsert if an identical active (kind, target, source) rule already exists.
        existing_id: str | None = None
        for rid, existing in self._rules.items():
            if existing.kind != kind or existing.source != source:
                continue
            existing_low = existing.target.lower()
            existing_key = (
                (existing_low.lstrip("#") or existing_low)
                if kind == RuleKind.MUTE_CHANNEL
                else existing_low
            )
            if existing_key == norm_key:
                existing_id = rid
                break

        rule_id = existing_id or f"r-{secrets.token_hex(3)}"
        rule = DynamicRule(
            rule_id=rule_id,
            kind=kind,
            target=cleaned,
            source=source,
            force_mute=force_mute if kind in _MUTE_KINDS else False,
            created_at_ms=now_ms,
            expires_at_ms=expires_at,
            active=True,
            note=note.strip()[:200],
        )
        self._persist_rule(rule, commit=commit)
        self._rules[rule_id] = rule
        if pre_snapshot is not None:
            self._push_undo(pre_snapshot, f"add:{kind.value}:{cleaned}")
        return rule

    def add_rule(
        self,
        *,
        kind: RuleKind,
        target: str,
        source: EventSource | None = None,
        ttl_minutes: int | None = None,
        force_mute: bool = False,
        note: str = "",
        now_ms: int | None = None,
        record_undo: bool = True,
    ) -> DynamicRule:
        with self._db_lock():
            self._sync_from_db()
            now = self._clock.now_ms() if now_ms is None else now_ms
            return self._add_rule_unlocked(
                kind=kind,
                target=target,
                source=source,
                ttl_minutes=ttl_minutes,
                force_mute=force_mute,
                note=note,
                now_ms=now,
                record_undo=record_undo,
                commit=True,
            )

    def _remove_rule_unlocked(
        self,
        *,
        rule_id: str | None = None,
        target: str = "",
        kind: RuleKind | None = None,
        now_ms: int,
        record_undo: bool = True,
        commit: bool = True,
    ) -> list[DynamicRule]:
        self._prune_expired(now_ms, commit=commit)
        matched: list[DynamicRule] = []

        if rule_id and rule_id in self._rules:
            matched.append(self._rules[rule_id])
        elif target.strip():
            norm = target.strip().lower()
            norm_no_hash = norm.lstrip("#")
            alias_src = _parse_event_source_alias(norm)
            for rule in self._rules.values():
                if kind is not None and rule.kind != kind:
                    continue
                rt = rule.target.lower()
                if (
                    rt == norm
                    or rt.lstrip("#") == norm_no_hash
                    or (alias_src is not None and rt == alias_src.value)
                ):
                    matched.append(rule)
        elif kind is not None:
            matched = [r for r in self._rules.values() if r.kind == kind]

        if not matched:
            return []
        pre_snapshot = self._snapshot_active() if record_undo else None
        removed_ids = [r.rule_id for r in matched]
        self._deactivate_in_db(removed_ids, commit=commit)
        for rid in removed_ids:
            self._rules.pop(rid, None)
        if pre_snapshot is not None:
            self._push_undo(pre_snapshot, f"remove:{len(matched)}")
        return matched

    def remove_rule(
        self,
        *,
        rule_id: str | None = None,
        target: str = "",
        kind: RuleKind | None = None,
        now_ms: int | None = None,
        record_undo: bool = True,
    ) -> list[DynamicRule]:
        with self._db_lock():
            self._sync_from_db()
            now = self._clock.now_ms() if now_ms is None else now_ms
            return self._remove_rule_unlocked(
                rule_id=rule_id,
                target=target,
                kind=kind,
                now_ms=now,
                record_undo=record_undo,
                commit=True,
            )

    def _clear_all_unlocked(
        self, *, now_ms: int, record_undo: bool = True, commit: bool = True
    ) -> list[DynamicRule]:
        self._prune_expired(now_ms, commit=commit)
        removed = list(self._rules.values())
        if not removed:
            return []
        pre_snapshot = self._snapshot_active() if record_undo else None
        removed_ids = [r.rule_id for r in removed]
        self._deactivate_in_db(removed_ids, commit=commit)
        self._rules.clear()
        if pre_snapshot is not None:
            self._push_undo(pre_snapshot, "clear_all")
        return removed

    def clear_all(
        self, *, now_ms: int | None = None, record_undo: bool = True
    ) -> list[DynamicRule]:
        with self._db_lock():
            self._sync_from_db()
            now = self._clock.now_ms() if now_ms is None else now_ms
            return self._clear_all_unlocked(now_ms=now, record_undo=record_undo, commit=True)

    def _undo_last_unlocked(
        self, *, now_ms: int, commit: bool = True
    ) -> tuple[bool, str, list[DynamicRule]]:
        if not self._undo_stack:
            return (
                False,
                "当前没有可撤销的规则变更。",
                self._list_active_unlocked(now_ms, commit=commit),
            )
        snapshot, label = self._undo_stack[-1]
        self._restore_snapshot(snapshot, commit=commit)
        self._undo_stack.pop()
        active = self._list_active_unlocked(now_ms, commit=commit)
        return True, f"已撤销上一次规则变更（{label}），当前生效规则 {len(active)} 条。", active

    def undo_last(self, *, now_ms: int | None = None) -> tuple[bool, str, list[DynamicRule]]:
        with self._db_lock():
            self._sync_from_db()
            now = self._clock.now_ms() if now_ms is None else now_ms
            return self._undo_last_unlocked(now_ms=now, commit=True)

    def apply_actions(
        self,
        actions: list[RuleAction],
        *,
        now_ms: int | None = None,
    ) -> RuleExecutionResult:
        """Apply a batch of validated `RuleAction`s atomically under one undo checkpoint."""
        with self._db_lock():
            self._sync_from_db()
            now = self._clock.now_ms() if now_ms is None else now_ms

            if not actions:
                active = self._list_active_unlocked(now)
                return RuleExecutionResult(
                    active_rules=active,
                    undo_available=bool(self._undo_stack),
                )

            mutating_types = {
                RuleActionType.ADD_RULE,
                RuleActionType.REMOVE_RULE,
                RuleActionType.CLEAR_RULES,
            }
            has_mutation = any(a.action in mutating_types for a in actions)

            applied: list[str] = []
            changed_ids: list[str] = []
            focus_changed_to: FocusState | None = None
            focus_ttl_minutes: int | None = None
            listed_only = False
            actually_mutated = False

            rollback_rules = dict(self._rules)
            rollback_undo = list(self._undo_stack)
            tx_ctx: Any = (
                self._store.connection
                if self._store is not None
                else contextlib.nullcontext()
            )
            try:
                with tx_ctx:
                    self._prune_expired(now, commit=False)
                    pre_snapshot = self._snapshot_active() if has_mutation else None

                    for act in actions:
                        if act.action == RuleActionType.LIST_RULES:
                            listed_only = True
                            active_now = self._list_active_unlocked(now, commit=False)
                            if not active_now:
                                applied.append("当前没有生效中的自定义规则。")
                            else:
                                applied.append(
                                    "当前生效规则："
                                    + "；".join(r.describe_zh() for r in active_now)
                                )
                        elif act.action == RuleActionType.UNDO_LAST:
                            ok, msg, _ = self._undo_last_unlocked(now_ms=now, commit=False)
                            applied.append(msg)
                            if ok:
                                changed_ids.append("undo")
                        elif act.action == RuleActionType.CLEAR_RULES:
                            removed = self._clear_all_unlocked(
                                now_ms=now, record_undo=False, commit=False
                            )
                            if removed:
                                actually_mutated = True
                                changed_ids.extend(r.rule_id for r in removed)
                                applied.append(f"已清空全部 {len(removed)} 条自定义规则。")
                            else:
                                applied.append("当前没有可清空的自定义规则。")
                        elif act.action == RuleActionType.REMOVE_RULE:
                            removed = self._remove_rule_unlocked(
                                rule_id=act.rule_id,
                                target=act.target,
                                kind=act.rule_kind,
                                now_ms=now,
                                record_undo=False,
                                commit=False,
                            )
                            if removed:
                                actually_mutated = True
                                changed_ids.extend(r.rule_id for r in removed)
                                applied.append(
                                    "已取消规则："
                                    + "、".join(r.describe_zh() for r in removed)
                                )
                            else:
                                label = act.rule_id or act.target or "指定目标"
                                applied.append(f"未找到匹配的生效规则 `{label}`。")
                        elif act.action == RuleActionType.ADD_RULE:
                            if act.rule_kind is None or not act.target.strip():
                                continue
                            try:
                                rule = self._add_rule_unlocked(
                                    kind=act.rule_kind,
                                    target=act.target,
                                    source=act.source,
                                    ttl_minutes=act.ttl_minutes,
                                    force_mute=act.force_mute,
                                    note=act.reason,
                                    now_ms=now,
                                    record_undo=False,
                                    commit=False,
                                )
                            except ValueError:
                                continue
                            actually_mutated = True
                            changed_ids.append(rule.rule_id)
                            applied.append(f"已生效：{rule.describe_zh()}")
                        elif act.action == RuleActionType.SET_FOCUS:
                            if act.focus_state is not None:
                                focus_changed_to = act.focus_state
                                focus_ttl_minutes = act.ttl_minutes
                                focus_zh = {
                                    FocusState.DEEP_WORK: "深度专注 (DEEP_WORK)",
                                    FocusState.IN_MEETING: "会议模式 (IN_MEETING)",
                                    FocusState.IDLE: "空闲可提醒 (IDLE)",
                                }[act.focus_state]
                                ttl_suffix = (
                                    f" ({act.ttl_minutes}分钟)"
                                    if act.ttl_minutes is not None
                                    else ""
                                )
                                applied.append(f"已切换专注态为：{focus_zh}{ttl_suffix}")

                    if actually_mutated and pre_snapshot is not None:
                        self._push_undo(pre_snapshot, f"batch:{len(changed_ids)}")

                    active_after = self._list_active_unlocked(now, commit=False)
            except Exception:
                self._rules = rollback_rules
                self._undo_stack = rollback_undo
                raise

            summary = "；".join(applied)
            if actually_mutated:
                summary += "（可回复「撤销规则」或点击规则栏撤销键一键回退）"
            return RuleExecutionResult(
                applied=applied,
                changed_rule_ids=changed_ids,
                focus_changed_to=focus_changed_to,
                focus_ttl_minutes=focus_ttl_minutes,
                listed_only=listed_only and not actually_mutated and focus_changed_to is None,
                active_rules=active_after,
                undo_available=bool(self._undo_stack),
                summary_text=summary,
            )

    # ------------------------------------------------------------------
    # Fast runtime evaluators used by L0Coalescer & L1Scorer
    # ------------------------------------------------------------------

    def match_boost(
        self,
        event: RawEvent,
        *,
        now_ms: int | None = None,
    ) -> str | None:
        """Return a fast-track reason if `event` hits any active VIP or watch rule."""
        with self._db_lock():
            self._sync_from_db()
            if not self._rules:
                return None
            now = self._clock.now_ms() if now_ms is None else now_ms
            self._prune_expired(now)
            sender_low = event.sender.strip().lower()
            content_low = event.content.lower()

            for rule in self._rules.values():
                if rule.source is not None and rule.source != event.source:
                    continue
                target_low = rule.target.lower()
                if rule.kind == RuleKind.ADD_VIP:
                    if sender_low == target_low or (
                        len(target_low) >= 2 and target_low in sender_low
                    ):
                        return f"dynamic_vip:{rule.target}"
                elif rule.kind == RuleKind.WATCH_KEYWORD:
                    if target_low in content_low:
                        return f"dynamic_watch:{rule.target}"
            return None

    def _match_episode_boost_rules(self, episode: EventEpisode) -> str | None:
        content_low = episode.merged_text.lower()
        senders = [
            str(s).strip().lower()
            for s in (episode.metadata.get("senders") or [])
            if isinstance(s, str)
        ]

        for rule in self._rules.values():
            if rule.source is not None and rule.source != episode.source:
                continue
            target_low = rule.target.lower()
            if rule.kind == RuleKind.ADD_VIP:
                if any(
                    s == target_low or (len(target_low) >= 2 and target_low in s)
                    for s in senders
                ):
                    return f"dynamic_vip:{rule.target}"
            elif rule.kind == RuleKind.WATCH_KEYWORD:
                if target_low in content_low:
                    return f"dynamic_watch:{rule.target}"
        return None

    def match_episode_boost(
        self,
        episode: EventEpisode,
        *,
        now_ms: int | None = None,
    ) -> str | None:
        """Check whether an `EventEpisode` matches any active VIP or watch rule."""
        with self._db_lock():
            self._sync_from_db()
            if not self._rules:
                return None
            now = self._clock.now_ms() if now_ms is None else now_ms
            self._prune_expired(now)
            return self._match_episode_boost_rules(episode)

    def match_mute(
        self,
        event: RawEvent,
        *,
        is_critical_urgent: bool = False,
        is_boosted: bool = False,
        now_ms: int | None = None,
    ) -> DynamicRule | None:
        """Return matching mute rule, respecting VIP/watch precedence & urgency=5 safety rail."""
        with self._db_lock():
            self._sync_from_db()
            if not self._rules:
                return None
            now = self._clock.now_ms() if now_ms is None else now_ms
            self._prune_expired(now)

            channel_low = event.channel_id.strip().lower()
            channel_no_hash = channel_low.lstrip("#")
            content_low = event.content.lower()
            topic_meta = str(event.metadata.get("topic") or "").strip().lower()

            soft_match: DynamicRule | None = None
            for rule in self._rules.values():
                if rule.kind not in _MUTE_KINDS:
                    continue
                # Explicit VIP/watch rule overrides soft channel/source mute (unless force_mute).
                if is_boosted and not rule.force_mute:
                    continue
                # Urgency=5 / safety-critical events penetrate ordinary mutes unless force_mute=True.
                if is_critical_urgent and not rule.force_mute:
                    continue
                if rule.source is not None and rule.source != event.source:
                    continue

                target_low = rule.target.lower()
                matched = (
                    (rule.kind == RuleKind.MUTE_SOURCE and event.source.value == target_low)
                    or (
                        rule.kind == RuleKind.MUTE_CHANNEL
                        and (channel_low == target_low or channel_no_hash == target_low.lstrip("#"))
                    )
                    or (
                        rule.kind == RuleKind.MUTE_TOPIC
                        and (target_low in content_low or (topic_meta and target_low in topic_meta))
                    )
                )
                if not matched:
                    continue
                if rule.force_mute:
                    return rule
                if soft_match is None:
                    soft_match = rule
            return soft_match

    def match_episode_mute(
        self,
        episode: EventEpisode,
        *,
        is_critical_urgent: bool = False,
        now_ms: int | None = None,
    ) -> DynamicRule | None:
        """Episode-level mute check for L1 (respects watch precedence & safety rail)."""
        with self._db_lock():
            self._sync_from_db()
            if not self._rules:
                return None
            now = self._clock.now_ms() if now_ms is None else now_ms
            self._prune_expired(now)
            is_boosted = self._match_episode_boost_rules(episode) is not None

            channel_low = episode.channel_id.strip().lower()
            channel_no_hash = channel_low.lstrip("#")
            content_low = episode.merged_text.lower()
            topic_meta = str(episode.metadata.get("topic") or "").strip().lower()

            soft_match: DynamicRule | None = None
            for rule in self._rules.values():
                if rule.kind not in _MUTE_KINDS:
                    continue
                if is_boosted and not rule.force_mute:
                    continue
                if is_critical_urgent and not rule.force_mute:
                    continue
                if rule.source is not None and rule.source != episode.source:
                    continue

                target_low = rule.target.lower()
                matched = (
                    (rule.kind == RuleKind.MUTE_SOURCE and episode.source.value == target_low)
                    or (
                        rule.kind == RuleKind.MUTE_CHANNEL
                        and (channel_low == target_low or channel_no_hash == target_low.lstrip("#"))
                    )
                    or (
                        rule.kind == RuleKind.MUTE_TOPIC
                        and (target_low in content_low or (topic_meta and target_low in topic_meta))
                    )
                )
                if not matched:
                    continue
                if rule.force_mute:
                    return rule
                if soft_match is None:
                    soft_match = rule
            return soft_match


_MUTE_KINDS: frozenset[RuleKind] = frozenset(
    {RuleKind.MUTE_CHANNEL, RuleKind.MUTE_SOURCE, RuleKind.MUTE_TOPIC}
)

# ---------------------------------------------------------------------------
# Hybrid natural-language rule parser (deterministic fast-track + LLM block)
# ---------------------------------------------------------------------------

_SOURCE_ALIASES: dict[str, EventSource] = {
    "im": EventSource.IM_GROUP,
    "im_group": EventSource.IM_GROUP,
    "群聊": EventSource.IM_GROUP,
    "群消息": EventSource.IM_GROUP,
    "水群": EventSource.IM_GROUP,
    "email": EventSource.EMAIL,
    "mail": EventSource.EMAIL,
    "邮件": EventSource.EMAIL,
    "邮箱": EventSource.EMAIL,
    "calendar": EventSource.CALENDAR,
    "日程": EventSource.CALENDAR,
    "日历": EventSource.CALENDAR,
    "workspace": EventSource.WORKSPACE,
    "工作区": EventSource.WORKSPACE,
    "git": EventSource.WORKSPACE,
    "文件变动": EventSource.WORKSPACE,
    "webhook": EventSource.WEBHOOK,
    "ci": EventSource.WEBHOOK,
    "告警机器人": EventSource.WEBHOOK,
    "device_telemetry": EventSource.DEVICE_TELEMETRY,
    "telemetry": EventSource.DEVICE_TELEMETRY,
    "系统遥测": EventSource.DEVICE_TELEMETRY,
    "系统参数": EventSource.DEVICE_TELEMETRY,
    "硬件监控": EventSource.DEVICE_TELEMETRY,
    "电脑状态": EventSource.DEVICE_TELEMETRY,
    "audio_voice": EventSource.AUDIO_VOICE,
    "audio": EventSource.AUDIO_VOICE,
    "voice": EventSource.AUDIO_VOICE,
    "mic": EventSource.AUDIO_VOICE,
    "microphone": EventSource.AUDIO_VOICE,
    "麦克风": EventSource.AUDIO_VOICE,
    "语音": EventSource.AUDIO_VOICE,
    "音频": EventSource.AUDIO_VOICE,
    "camera_vision": EventSource.CAMERA_VISION,
    "camera": EventSource.CAMERA_VISION,
    "vision": EventSource.CAMERA_VISION,
    "glasses": EventSource.CAMERA_VISION,
    "wearable": EventSource.CAMERA_VISION,
    "摄像头": EventSource.CAMERA_VISION,
    "视觉": EventSource.CAMERA_VISION,
    "智能眼镜": EventSource.CAMERA_VISION,
    "眼镜": EventSource.CAMERA_VISION,
}


def _parse_event_source_alias(text: str) -> EventSource | None:
    norm = text.strip().lower()
    if norm in _SOURCE_ALIASES:
        return _SOURCE_ALIASES[norm]
    try:
        return EventSource(norm)
    except ValueError:
        return None


_CLAUSE_SPLIT_RE = re.compile(
    r"[，,；;。!\n]+|\s*(?:但是|但|不过|同时|并且|另外|顺便|还有)\s*|\s+(?:but|and|also)\s+",
    re.IGNORECASE,
)
_TTL_HOURS_RE = re.compile(
    r"(?<!\d)(\d+(?:\.\d+)?)\s*个?小时"
    r"|(?<![a-zA-Z0-9.])(\d+(?:\.\d+)?)\s*h(?:ours?|rs?)?(?![a-zA-Z])",
    re.IGNORECASE,
)
_TTL_MINS_RE = re.compile(
    r"(?<!\d)(?<!\d\.)(\d+)\s*分钟"
    r"|(?<![a-zA-Z0-9.])(\d+)\s*(?:min(?:ute)?s?|m)(?![a-zA-Z])",
    re.IGNORECASE,
)
_TTL_HOURS_STRIP_RE = re.compile(
    rf"(?:{_TTL_HOURS_RE.pattern})(?:\s*(?:里面|内(?![容部网存核置])|里))?",
    re.IGNORECASE,
)
_TTL_MINS_STRIP_RE = re.compile(
    rf"(?:{_TTL_MINS_RE.pattern})(?:\s*(?:里面|内(?![容部网存核置])|里))?",
    re.IGNORECASE,
)
_TIME_WINDOW_PREFIX_WORDS_RE = re.compile(
    r"^(?:(?:接下来|未来|以后|之后|今后|后面|这|近|最近|下面|从现在起|现在起|暂时|先|请|帮我|给我"
    r"|for(?:\s+the)?(?:\s+next)?|in(?:\s+the)?(?:\s+next)?|next|during)\s*)+$",
    re.IGNORECASE,
)
_LIST_QUERY_RE = re.compile(
    r"(?:查看|列出|看看|显示|有哪些|目前有什么|当前有什么).*(?:规则|屏蔽|静默|静音|关注|vip)"
    r"|^/rules\b|\blist\s+rules\b",
    re.IGNORECASE,
)
_LIST_MUTATE_CONFLICT_RE = re.compile(
    r"取消|解除|恢复|删除|移除|清空|重置|设为|设置为|加为|加入|提权|切换|切到|进入|退出|撤销|回退|撤回|把|将"
    r"|重点关注|特别关注|紧盯|盯着"
    r"|彻底(?:静音|屏蔽|静默)(?!规则)|强制(?:静音|屏蔽|静默)(?!规则)",
    re.IGNORECASE,
)
_LIST_PREFIX_MUTATE_RE = re.compile(
    r"屏蔽|静默|静音|忽略|免打扰|别提醒|不要提醒|不再提醒|关注|mute|silence|ignore|watch",
    re.IGNORECASE,
)
_FORCE_MUTE_RE = re.compile(
    r"彻底(?:静音|屏蔽|静默)|强制(?:静音|屏蔽|静默)|连(?:急事|紧急|告警|故障)也(?:别打扰|屏蔽|静音)|force[\s_-]?mute",
    re.IGNORECASE,
)
_CHANNEL_HASH_RE = re.compile(r"(#[a-zA-Z0-9_\-\u4e00-\u9fff]+)")
_RULE_ID_RE = re.compile(r"\b(r-[a-f0-9]{4,8})\b", re.IGNORECASE)
_CLEAN_TOKEN_RE = re.compile(
    r"^[\s`'\"“”‘’【】\[\]（）()：:把将对给关于的先暂时一会一下]+|"
    r"[\s`'\"“”‘’【】\[\]（）()：:的吧啊呢呀吗啦了先暂时一下掉都全给]+$"
)
_TRAIL_ACTION_WORDS_RE = re.compile(
    r"(?:频道|群聊?|主题|关键词|消息|通知|提醒|告警|事件|内容|规则|都|全|全部|先|暂时|一会|一下|的|吧|啊|呢|呀|了|给|掉|找我|发消息|说话|发来"
    r"|不要提醒|不要打扰|不要通知|不再提醒|不再打扰|不再通知|别提醒|别打扰|别通知|免打扰)+$"
)
_LEAD_FILLER_RE = re.compile(
    r"^(?:也把|也将|再把|再将|然后|把|将|对|关于|只要|如果|一旦|遇到|包含|提到|涉及|出现|来自|来自发件人|把发件人|发件人|设为|设置为|加为|加入|给我|帮我|请帮我|请)+",
)
_RULE_ACTION_BLOCK_RE = re.compile(
    r"\[RULE_ACTIONS\]\s*([\s\S]*?)\s*\[/RULE_ACTIONS\]",
    re.IGNORECASE,
)


def _extract_ttl_minutes(clause: str) -> int | None:
    hm = _TTL_HOURS_RE.search(clause)
    if hm:
        val = hm.group(1) or hm.group(2)
        mins = round(float(val) * 60)
        return max(1, min(10080, mins))
    mm = _TTL_MINS_RE.search(clause)
    if mm:
        val = mm.group(1) or mm.group(2)
        return max(1, min(10080, int(val)))
    return None


def _strip_ttl_phrases(text: str) -> str:
    txt = _TTL_HOURS_STRIP_RE.sub("", text)
    return _TTL_MINS_STRIP_RE.sub("", txt)


def _is_standalone_time_window_clause(clause: str) -> bool:
    if _extract_ttl_minutes(clause) is None:
        return False
    if re.search(
        r"(?:以前|之前|刚才|刚刚|\d\s*(?:个?小时|分钟|h|m)\s*前)",
        clause,
        re.IGNORECASE,
    ):
        return False
    residual = _strip_ttl_phrases(clause)
    residual = re.sub(r"[\s，,；;。:：、]+", " ", residual).strip()
    if not residual:
        return True
    return bool(_TIME_WINDOW_PREFIX_WORDS_RE.fullmatch(residual))


def _is_list_rules_clause(clause: str) -> bool:
    match = _LIST_QUERY_RE.search(clause)
    if match is None:
        return False
    if _LIST_MUTATE_CONFLICT_RE.search(clause):
        return False
    if _LIST_PREFIX_MUTATE_RE.search(clause[: match.start()]):
        return False
    return True


def _clean_target(raw: str) -> str:
    txt = _strip_ttl_phrases(raw)
    txt = _CLEAN_TOKEN_RE.sub("", txt).strip()
    txt = _LEAD_FILLER_RE.sub("", txt).strip()
    if _parse_event_source_alias(txt) is not None:
        return txt[:64]
    stripped = _TRAIL_ACTION_WORDS_RE.sub("", txt).strip()
    if stripped:
        txt = stripped
    txt = _CLEAN_TOKEN_RE.sub("", txt).strip()
    return txt[:64]


def _extract_targets_from_segment(segment: str) -> list[str]:
    parts = re.split(r"\s*(?:或者|或|和|以及|、|/|or)\s*", segment, flags=re.IGNORECASE)
    out: list[str] = []
    for p in parts:
        cleaned = _clean_target(p)
        if cleaned and len(cleaned) >= 1:
            out.append(cleaned)
    return out


def parse_chat_rule_actions(text: str) -> list[RuleAction]:
    """Deterministically parse explicit natural-language customization commands from Chat.

    Returns an empty list for normal Q&A queries so plain questions pass cleanly to P0 LLM.
    """
    raw = text.strip()
    if not raw:
        return []

    actions: list[RuleAction] = []
    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(raw) if c.strip()]

    # Guard against benign/explanatory interrogative questions BEFORE any destructive
    # mutation checks (e.g., "是否清空所有规则？", "为什么要撤销上一条规则？").
    looks_interrogative = (
        raw.endswith(("?", "？"))
        or bool(
            re.search(
                r"(?:^|[，,；;\s])(?:为什么|为啥|怎么|如何|有没有|是否|是不是|能否|能不能|要不要|会不会|刚才谁|谁找)",
                raw,
            )
        )
        or bool(re.search(r"(?:了吗|了没|吗|呢)[？?]?$", raw))
    )

    # Read-only rule list queries are always safe even when phrased as questions.
    if (
        len(clauses) == 1
        and _is_list_rules_clause(raw)
        and not re.search(r"(?:^|[，,；;\s])(?:为什么|为啥|怎么|如何)", raw)
    ):
        return [RuleAction(action=RuleActionType.LIST_RULES, reason="chat_list")]

    # 1. Pure undo/clear commands (only when NOT an explanatory/confirmation question)
    if not looks_interrogative:
        if re.search(
            r"(?:撤销|回退|取消上一条|撤回).*(?:规则|设置|变更|操作)|^/undo\b|^undo\b",
            raw,
            re.IGNORECASE,
        ):
            return [RuleAction(action=RuleActionType.UNDO_LAST, reason="chat_undo")]

        if re.search(
            r"(?:清空|重置|删除全部|取消所有|清除所有).*(?:规则|屏蔽|静默|自定义)|^/clear\b",
            raw,
            re.IGNORECASE,
        ):
            return [RuleAction(action=RuleActionType.CLEAR_RULES, reason="chat_clear")]
    elif re.match(r"^/(?:undo|clear)\b", raw, re.IGNORECASE):
        if raw.lower().startswith("/undo"):
            return [RuleAction(action=RuleActionType.UNDO_LAST, reason="chat_undo")]
        return [RuleAction(action=RuleActionType.CLEAR_RULES, reason="chat_clear")]

    has_explicit_imperative = bool(
        re.search(
            r"(?:^/|请帮我|帮我|给我|把|将|以后|接下来|从现在起|务必|只要|重点关注|特别关注|静默|静音|屏蔽|取消屏蔽|取消静默|取消关注|撤销规则|设为\s*vip|加为\s*vip|切到|切换(?:到|为)?|进入(?:深度|专注|开会))",
            raw,
            re.IGNORECASE,
        )
    )
    if looks_interrogative and not has_explicit_imperative:
        return []
    # Never let an explanatory question starting with 为什么/怎么/如何/是否/能否 trigger mutations
    if looks_interrogative and re.search(
        r"(?:^|[，,；;\s])(?:为什么|为啥|怎么|如何|是否|是不是|能否|能不能|要不要|会不会)", raw
    ):
        return []

    pending_ttl: int | None = None
    for clause in clauses:
        actions_before = len(actions)
        explicit_clause_ttl = _extract_ttl_minutes(clause)
        clause_ttl = explicit_clause_ttl if explicit_clause_ttl is not None else pending_ttl
        # Scope `force_mute` strictly per clause so "彻底静音 #ads，另外把 #ops 静默 30 分钟"
        # never disables the urgency=5 safety rail on `#ops`.
        clause_force = _FORCE_MUTE_RE.search(clause) is not None

        # A. List rules inside a compound sentence
        if _is_list_rules_clause(clause):
            actions.append(RuleAction(action=RuleActionType.LIST_RULES, reason="chat_list"))
            continue

        # B. Undo / Remove / Unmute specific target or rule_id
        unmute_match = re.search(
            r"(?:取消屏蔽|取消静默|解除屏蔽|解除静音|取消关注|恢复提醒|恢复|删除规则|移除规则|取消规则|unmute|unwatch|remove\s+rule)\s*(.*)",
            clause,
            re.IGNORECASE,
        )
        if unmute_match:
            rid_m = _RULE_ID_RE.search(clause)
            if rid_m:
                actions.append(
                    RuleAction(
                        action=RuleActionType.REMOVE_RULE,
                        rule_id=rid_m.group(1).lower(),
                        reason="chat_remove_id",
                    )
                )
                continue
            ch_m = _CHANNEL_HASH_RE.search(clause)
            if ch_m:
                actions.append(
                    RuleAction(
                        action=RuleActionType.REMOVE_RULE,
                        target=ch_m.group(1),
                        reason="chat_unmute_channel",
                    )
                )
                continue
            tail = unmute_match.group(1).strip()
            before = clause[: unmute_match.start()].strip()
            candidate = tail or before
            for t in _extract_targets_from_segment(candidate):
                actions.append(
                    RuleAction(
                        action=RuleActionType.REMOVE_RULE,
                        target=t,
                        reason="chat_remove_target",
                    )
                )
            continue

        # C. Focus state switching
        if re.search(
            r"(?:进入|开启|切到|切换(?:到|为)?|开始|保持).*(?:深度工作|深度专注|专注模式|勿扰|deep[_\s]?work)|^/focus\s+deep",
            clause,
            re.IGNORECASE,
        ):
            actions.append(
                RuleAction(
                    action=RuleActionType.SET_FOCUS,
                    focus_state=FocusState.DEEP_WORK,
                    ttl_minutes=clause_ttl,
                    reason="chat_focus_deep_work",
                )
            )
            continue
        if re.search(
            r"(?:进入|开启|切到|切换(?:到|为)?|去).*(?:开会|会议模式|in[_\s]?meeting)|我(?:要|去|正在)开会|^/focus\s+meeting",
            clause,
            re.IGNORECASE,
        ):
            actions.append(
                RuleAction(
                    action=RuleActionType.SET_FOCUS,
                    focus_state=FocusState.IN_MEETING,
                    ttl_minutes=clause_ttl,
                    reason="chat_focus_meeting",
                )
            )
            continue
        if re.search(
            r"(?:退出|结束|关闭).*(?:专注|勿扰|会议)|(?:切到|切换(?:到|为)?|恢复).*(?:空闲|正常提醒|idle)|我(?:空闲|忙完|散会)了|^/focus\s+idle",
            clause,
            re.IGNORECASE,
        ):
            actions.append(
                RuleAction(
                    action=RuleActionType.SET_FOCUS,
                    focus_state=FocusState.IDLE,
                    reason="chat_focus_idle",
                )
            )
            continue

        # D. VIP / Watch boost rules (check BEFORE mute so "静默X，但只要提到Y或老板找我就打断" splits cleanly)
        vip_explicit = re.search(
            r"(?:把|将)?\s*([^\s，,；;]{1,36})\s*(?:设为|设置为|加为|加入)\s*vip"
            r"|vip\s*[:：]\s*([^\s，,；;]{1,36})"
            r"|([^\s，,；;]{1,20})\s*(?:找我|发消息|发来|联系我)",
            clause,
            re.IGNORECASE,
        )
        watch_explicit = re.search(
            r"(?:重点关注|特别关注|紧盯|盯着|只要提到|提到|涉及|包含|出现|watch|alert\s+on)\s*[:：]?\s*([^，,；;。]+?)(?:就(?:立刻|马上|立即)?(?:打断|提醒|通知|告诉我)|$)",
            clause,
            re.IGNORECASE,
        )
        if vip_explicit or watch_explicit:
            # Handle combined clause like "只要提到支付网关或者老板找我就立刻打断提醒"
            if watch_explicit:
                seg = watch_explicit.group(1)
                sub_parts = re.split(r"\s*(?:或者|或|和|以及|、|\bor\b)\s*", seg, flags=re.IGNORECASE)
                for sp in sub_parts:
                    sp_s = sp.strip()
                    if not sp_s:
                        continue
                    vm = re.search(r"([^\s]{1,20})\s*(?:找我|发消息|发来|联系我)", sp_s)
                    if vm:
                        vip_name = _clean_target(vm.group(1))
                        if vip_name:
                            actions.append(
                                RuleAction(
                                    action=RuleActionType.ADD_RULE,
                                    rule_kind=RuleKind.ADD_VIP,
                                    target=vip_name,
                                    ttl_minutes=clause_ttl,
                                    reason="chat_vip",
                                )
                            )
                        continue
                    kw = _clean_target(sp_s)
                    if kw and kw not in {"打断", "提醒", "立刻", "马上", "立即"}:
                        actions.append(
                            RuleAction(
                                action=RuleActionType.ADD_RULE,
                                rule_kind=RuleKind.WATCH_KEYWORD,
                                target=kw,
                                ttl_minutes=clause_ttl,
                                reason="chat_watch",
                            )
                        )
            elif vip_explicit:
                raw_vip = vip_explicit.group(1) or vip_explicit.group(2) or vip_explicit.group(3) or ""
                vip_name = _clean_target(raw_vip)
                if vip_name:
                    actions.append(
                        RuleAction(
                            action=RuleActionType.ADD_RULE,
                            rule_kind=RuleKind.ADD_VIP,
                            target=vip_name,
                            ttl_minutes=clause_ttl,
                            reason="chat_vip",
                        )
                    )
            continue

        # E. Mute channel / source / topic
        mute_verb = re.search(
            r"(?:彻底)?(?:静默|静音|屏蔽|忽略|免打扰|别提醒|不要提醒|不再提醒|mute|silence|ignore)",
            clause,
            re.IGNORECASE,
        )
        if mute_verb:
            channels = _CHANNEL_HASH_RE.findall(clause)
            if channels:
                for ch in channels:
                    actions.append(
                        RuleAction(
                            action=RuleActionType.ADD_RULE,
                            rule_kind=RuleKind.MUTE_CHANNEL,
                            target=ch,
                            ttl_minutes=clause_ttl,
                            force_mute=clause_force,
                            reason="chat_mute_channel",
                        )
                    )
                continue

            # Extract text either before ("把 #x / bot-digest 频道静默") or after ("静默 周报")
            before_verb = clause[: mute_verb.start()].strip()
            after_verb = clause[mute_verb.end() :].strip()
            # Prefer non-filler side containing the target
            target_seg = after_verb if len(_clean_target(after_verb)) >= 2 else before_verb
            if not _clean_target(target_seg):
                target_seg = after_verb or before_verb

            # Check if user explicitly named a channel without '#' (e.g. "把 bot-digest 频道静默")
            is_channel_hint = bool(re.search(r"频道|channel", clause, re.IGNORECASE))
            for t in _extract_targets_from_segment(target_seg):
                src_alias = _parse_event_source_alias(t)
                if src_alias is not None and not is_channel_hint:
                    actions.append(
                        RuleAction(
                            action=RuleActionType.ADD_RULE,
                            rule_kind=RuleKind.MUTE_SOURCE,
                            target=src_alias.value,
                            source=src_alias,
                            ttl_minutes=clause_ttl,
                            force_mute=clause_force,
                            reason="chat_mute_source",
                        )
                    )
                elif is_channel_hint or t.startswith("#"):
                    actions.append(
                        RuleAction(
                            action=RuleActionType.ADD_RULE,
                            rule_kind=RuleKind.MUTE_CHANNEL,
                            target=t,
                            ttl_minutes=clause_ttl,
                            force_mute=clause_force,
                            reason="chat_mute_channel",
                        )
                    )
                else:
                    actions.append(
                        RuleAction(
                            action=RuleActionType.ADD_RULE,
                            rule_kind=RuleKind.MUTE_TOPIC,
                            target=t,
                            ttl_minutes=clause_ttl,
                            force_mute=clause_force,
                            reason="chat_mute_topic",
                        )
                    )
            continue

        # Standalone time-window prefix clause (e.g. "接下来30分钟，屏蔽 #ads，也静默 #chat")
        if (
            len(actions) == actions_before
            and explicit_clause_ttl is not None
            and _is_standalone_time_window_clause(clause)
        ):
            pending_ttl = explicit_clause_ttl

    return actions


def extract_llm_rule_actions(reply_text: str) -> tuple[str, list[RuleAction]]:
    """Strip optional `[RULE_ACTIONS]...[/RULE_ACTIONS]` block from LLM reply and validate."""
    match = _RULE_ACTION_BLOCK_RE.search(reply_text)
    if match is None:
        return reply_text.strip(), []

    raw_block = match.group(1).strip()
    cleaned_reply = (
        reply_text[: match.start()].rstrip() + "\n" + reply_text[match.end() :].lstrip()
    ).strip()

    # Strip optional markdown code fences inside the block
    raw_block = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_block, flags=re.IGNORECASE).strip()
    if not raw_block:
        return cleaned_reply, []

    try:
        parsed = json.loads(raw_block)
    except json.JSONDecodeError:
        return cleaned_reply, []

    items = parsed if isinstance(parsed, list) else ([parsed] if isinstance(parsed, dict) else [])
    validated: list[RuleAction] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        # Tolerate alias keys from 4B models (`kind` -> `rule_kind`, `type` -> `action`)
        normalized = dict(item)
        if "rule_kind" not in normalized and "kind" in normalized:
            normalized["rule_kind"] = normalized["kind"]
        if "action" not in normalized and "type" in normalized:
            normalized["action"] = normalized["type"]
        try:
            validated.append(RuleAction.model_validate(normalized))
        except ValidationError:
            continue
    return cleaned_reply, validated


__all__ = [
    "DynamicRule",
    "DynamicRuleStore",
    "RuleAction",
    "RuleActionType",
    "RuleExecutionResult",
    "RuleKind",
    "extract_llm_rule_actions",
    "parse_chat_rule_actions",
]
