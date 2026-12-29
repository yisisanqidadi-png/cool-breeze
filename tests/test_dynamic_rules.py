"""Unit and integration tests for Step 1 dynamic natural-language rule engine."""

from __future__ import annotations

from pathlib import Path

import pytest

from cool_breeze.core import (
    CoolBreezeRuntime,
    DynamicRuleStore,
    EventSource,
    FocusState,
    ManualClock,
    Priority,
    RawEvent,
    RuleAction,
    RuleActionType,
    RuleKind,
    extract_llm_rule_actions,
    parse_chat_rule_actions,
)
from cool_breeze.funnel import L0Coalescer, L1Scorer
from cool_breeze.llm import ThrottledSimProvider
from cool_breeze.memory import MemoryStore


def test_parse_chat_rule_actions_compound_and_plain_qa_guard() -> None:
    # Plain questions must NOT trigger rule mutations
    assert parse_chat_rule_actions("你现在收集到多少信息了？") == []
    assert parse_chat_rule_actions("现在有哪些紧急告警需要处理？") == []
    assert parse_chat_rule_actions("帮我总结一下刚才的会议内容") == []

    # Compound NL instruction: mute channel with TTL + watch keyword + VIP
    actions = parse_chat_rule_actions(
        "把 #dev-ci 频道静默 2 小时，但只要提到支付网关或者老板找我就立刻打断提醒"
    )
    assert len(actions) == 3
    assert actions[0].action == RuleActionType.ADD_RULE
    assert actions[0].rule_kind == RuleKind.MUTE_CHANNEL
    assert actions[0].target == "#dev-ci"
    assert actions[0].ttl_minutes == 120
    assert actions[0].force_mute is False

    assert actions[1].action == RuleActionType.ADD_RULE
    assert actions[1].rule_kind == RuleKind.WATCH_KEYWORD
    assert actions[1].target == "支付网关"

    assert actions[2].action == RuleActionType.ADD_RULE
    assert actions[2].rule_kind == RuleKind.ADD_VIP
    assert actions[2].target == "老板"

    # Force mute detection
    force_acts = parse_chat_rule_actions("彻底静音 #noisy-ops 连急事也别打扰")
    assert len(force_acts) == 1
    assert force_acts[0].rule_kind == RuleKind.MUTE_CHANNEL
    assert force_acts[0].target == "#noisy-ops"
    assert force_acts[0].force_mute is True

    # Source mute, focus switch, unmute, list, undo, clear
    src_acts = parse_chat_rule_actions("静默群聊 30 分钟")
    assert len(src_acts) == 1
    assert src_acts[0].rule_kind == RuleKind.MUTE_SOURCE
    assert src_acts[0].source == EventSource.IM_GROUP
    assert src_acts[0].ttl_minutes == 30

    foc_acts = parse_chat_rule_actions("接下来 45 分钟进入深度专注")
    assert len(foc_acts) == 1
    assert foc_acts[0].action == RuleActionType.SET_FOCUS
    assert foc_acts[0].focus_state == FocusState.DEEP_WORK

    unmute_acts = parse_chat_rule_actions("恢复 #dev-ci")
    assert len(unmute_acts) == 1
    assert unmute_acts[0].action == RuleActionType.REMOVE_RULE
    assert unmute_acts[0].target == "#dev-ci"

    assert parse_chat_rule_actions("查看当前规则")[0].action == RuleActionType.LIST_RULES
    assert parse_chat_rule_actions("撤销刚才的规则")[0].action == RuleActionType.UNDO_LAST
    assert parse_chat_rule_actions("清空所有规则")[0].action == RuleActionType.CLEAR_RULES


def test_extract_llm_rule_actions_sanitizes_and_validates() -> None:
    raw = (
        "好的，已为您屏蔽团建与午饭相关消息。\n"
        "[RULE_ACTIONS]\n"
        '[{"action":"add_rule","kind":"mute_topic","target":"团建","ttl_minutes":90},'
        '{"action":"invalid_action","target":"bad"},'
        '{"type":"set_focus","focus_state":"deep_work"}]\n'
        "[/RULE_ACTIONS]"
    )
    visible, actions = extract_llm_rule_actions(raw)
    assert "[RULE_ACTIONS]" not in visible
    assert "团建" in visible
    assert len(actions) == 2
    assert actions[0].rule_kind == RuleKind.MUTE_TOPIC
    assert actions[0].target == "团建"
    assert actions[0].ttl_minutes == 90
    assert actions[1].action == RuleActionType.SET_FOCUS
    assert actions[1].focus_state == FocusState.DEEP_WORK

    # Malformed JSON degrades cleanly without crashing
    bad_visible, bad_actions = extract_llm_rule_actions(
        "正常回复\n[RULE_ACTIONS]{broken json[/RULE_ACTIONS]"
    )
    assert bad_visible == "正常回复"
    assert bad_actions == []


def test_dynamic_rule_store_sqlite_persistence_ttl_and_atomic_undo(tmp_path: Path) -> None:
    db_path = tmp_path / "rules_persist.db"
    clock = ManualClock(start_ms=10_000)

    store1 = MemoryStore(db_path)
    rules1 = DynamicRuleStore(store=store1, clock=clock)
    res = rules1.apply_actions(
        [
            RuleAction(
                action=RuleActionType.ADD_RULE,
                rule_kind=RuleKind.MUTE_CHANNEL,
                target="#dev-ci",
                ttl_minutes=10,
            ),
            RuleAction(
                action=RuleActionType.ADD_RULE,
                rule_kind=RuleKind.WATCH_KEYWORD,
                target="支付网关",
            ),
        ],
        now_ms=10_000,
    )
    assert len(res.active_rules) == 2
    assert rules1.undo_available is True
    store1.close()

    # Reopen from disk — both rules survive restart
    store2 = MemoryStore(db_path)
    rules2 = DynamicRuleStore(store=store2, clock=clock)
    assert len(rules2.list_active(now_ms=10_000)) == 2

    # Advance past 10-minute TTL -> #dev-ci expires automatically while 支付网关 remains
    remaining = rules2.list_active(now_ms=10_000 + 11 * 60_000)
    assert len(remaining) == 1
    assert remaining[0].target == "支付网关"
    store2.close()

    # Atomic batch undo reverts both rules at once
    mem_rules = DynamicRuleStore(store=None, clock=clock)
    mem_rules.apply_actions(
        [
            RuleAction(
                action=RuleActionType.ADD_RULE,
                rule_kind=RuleKind.MUTE_CHANNEL,
                target="#alpha",
            ),
            RuleAction(
                action=RuleActionType.ADD_RULE,
                rule_kind=RuleKind.ADD_VIP,
                target="boss",
            ),
        ],
        now_ms=10_000,
    )
    assert len(mem_rules.list_active(now_ms=10_000)) == 2
    ok, _, active = mem_rules.undo_last(now_ms=10_000)
    assert ok is True
    assert active == []


def test_l0_and_l1_safety_rail_watch_precedence_and_force_mute() -> None:
    clock = ManualClock(start_ms=1_000)
    rule_store = DynamicRuleStore(store=None, clock=clock)
    l1 = L1Scorer(rule_store=rule_store)
    l0 = L0Coalescer(
        clock=clock,
        early_urgent_check=l1.is_subtle_urgent_event,
        rule_store=rule_store,
    )

    # Soft mute #dev-ci, watch 支付网关, VIP 老板
    rule_store.apply_actions(
        parse_chat_rule_actions("把 #dev-ci 静默，但只要提到支付网关或者老板找我就立刻提醒"),
        now_ms=1_000,
    )

    # 1. Ordinary routine message on #dev-ci is dropped at L0 (0 tokens!)
    ev_routine = RawEvent(
        event_id="e1",
        timestamp_ms=2_000,
        source=EventSource.IM_GROUP,
        channel_id="#dev-ci",
        sender="ci-bot",
        content="第 12 次日常构建日志归档完成",
    )
    assert l0.ingest(ev_routine) == []
    assert l0.stats.dropped_by_rule == 1

    # 2. Watch keyword overrides soft channel mute & fast-tracks to P1_URGENT
    ev_watch = RawEvent(
        event_id="e2",
        timestamp_ms=3_000,
        source=EventSource.IM_GROUP,
        channel_id="#dev-ci",
        sender="dev-a",
        content="支付网关的路由配置刚刚被改动了",
    )
    emitted_watch = l0.ingest(ev_watch)
    assert len(emitted_watch) == 1
    assert emitted_watch[0].priority == Priority.P1_URGENT
    assert emitted_watch[0].fast_tracked is True

    # 3. VIP sender overrides soft channel mute & fast-tracks to P1_URGENT
    ev_vip = RawEvent(
        event_id="e3",
        timestamp_ms=4_000,
        source=EventSource.IM_GROUP,
        channel_id="#dev-ci",
        sender="老板",
        content="下午两点过来对一下进度",
    )
    emitted_vip = l0.ingest(ev_vip)
    assert len(emitted_vip) == 1
    assert emitted_vip[0].priority == Priority.P1_URGENT

    # 4. Safety rail: critical outage (both explicit and subtle) penetrates soft channel mute!
    ev_outage = RawEvent(
        event_id="e4",
        timestamp_ms=5_000,
        source=EventSource.IM_GROUP,
        channel_id="#dev-ci",
        sender="oncall-bot",
        content="生产故障：核心集群宕机 503 飙升！",
    )
    emitted_outage = l0.ingest(ev_outage)
    assert len(emitted_outage) == 1
    assert emitted_outage[0].priority == Priority.P1_URGENT

    ev_subtle = RawEvent(
        event_id="e5",
        timestamp_ms=6_000,
        source=EventSource.IM_GROUP,
        channel_id="#dev-ci",
        sender="sre-ivan",
        content="刚发现订单回调成功率掉到 52%，签名校验把线上正常请求全拒掉了",
    )
    emitted_subtle = l0.ingest(ev_subtle)
    assert len(emitted_subtle) == 1
    assert emitted_subtle[0].priority == Priority.P1_URGENT

    # 5. Force mute explicitly suppresses even critical outage on #dev-ci
    rule_store.apply_actions(
        parse_chat_rule_actions("彻底静音 #dev-ci 连急事也别打扰"),
        now_ms=7_000,
    )
    ev_outage2 = RawEvent(
        event_id="e6",
        timestamp_ms=8_000,
        source=EventSource.IM_GROUP,
        channel_id="#dev-ci",
        sender="oncall-bot",
        content="生产故障：核心集群宕机 503 飙升（第二次）！",
    )
    assert l0.ingest(ev_outage2) == []
    assert l0.stats.dropped_by_rule == 2


@pytest.mark.asyncio
async def test_runtime_dynamic_rule_immediate_effect_and_undo() -> None:
    import asyncio

    clock = ManualClock(start_ms=10_000)
    provider = ThrottledSimProvider(clock=clock, ttft_ms=10.0, decode_tokens_per_sec=1000.0)
    rt = CoolBreezeRuntime(provider=provider, clock=clock, enable_sprint1=True)
    await rt.start()
    try:
        rt.rule_store.apply_actions(
            parse_chat_rule_actions("把 #noisy 频道静默"),
            now_ms=10_000,
        )
        await rt.publish(
            RawEvent(
                event_id="r1",
                timestamp_ms=11_000,
                source=EventSource.IM_GROUP,
                channel_id="#noisy",
                sender="bot",
                content="日常进度同步 review 汇报",
            )
        )
        for _ in range(10):
            await asyncio.sleep(0)
            if rt.coalescer.stats.total_in >= 1:
                break
        await clock.advance_by(15_000)
        assert rt.coalescer.stats.dropped_by_rule == 1
        assert len(rt.decisions) == 0

        # Undo rule -> subsequent message passes through normally
        rt.rule_store.undo_last(now_ms=26_000)
        await rt.publish(
            RawEvent(
                event_id="r2",
                timestamp_ms=27_000,
                source=EventSource.IM_GROUP,
                channel_id="#noisy",
                sender="bot",
                content="日常进度同步 review 汇报 #2",
            )
        )
        for _ in range(10):
            await asyncio.sleep(0)
            if rt.coalescer.stats.total_in >= 2:
                break
        await clock.advance_by(15_000)
        for _ in range(20):
            await asyncio.sleep(0)
            await clock.advance_by(1_000)
            if rt.decisions:
                break
        assert len(rt.decisions) >= 1
    finally:
        await rt.drain_and_stop()


def test_parse_cjk_ttl_units_and_ascii_unit_boundaries() -> None:
    # CJK TTL followed immediately by Chinese characters (no word boundary)
    a1 = parse_chat_rule_actions("30分钟静默 #ops")
    assert len(a1) == 1
    assert a1[0].rule_kind == RuleKind.MUTE_CHANNEL
    assert a1[0].target == "#ops"
    assert a1[0].ttl_minutes == 30

    a2 = parse_chat_rule_actions("2小时内屏蔽 #ads")
    assert len(a2) == 1
    assert a2[0].rule_kind == RuleKind.MUTE_CHANNEL
    assert a2[0].target == "#ads"
    assert a2[0].ttl_minutes == 120

    a3 = parse_chat_rule_actions("把 #ops 静默30分钟不要提醒")
    assert len(a3) == 1
    assert a3[0].rule_kind == RuleKind.MUTE_CHANNEL
    assert a3[0].target == "#ops"
    assert a3[0].ttl_minutes == 30

    a4 = parse_chat_rule_actions("静默 #ops 30m")
    assert len(a4) == 1
    assert a4[0].rule_kind == RuleKind.MUTE_CHANNEL
    assert a4[0].target == "#ops"
    assert a4[0].ttl_minutes == 30

    a5 = parse_chat_rule_actions("屏蔽 #ops 2h")
    assert len(a5) == 1
    assert a5[0].target == "#ops"
    assert a5[0].ttl_minutes == 120

    # Trailing 内/里 immediately after TTL is stripped cleanly from targets
    a_src = parse_chat_rule_actions("静默群聊30分钟内")
    assert len(a_src) == 1
    assert a_src[0].rule_kind == RuleKind.MUTE_SOURCE
    assert a_src[0].source == EventSource.IM_GROUP
    assert a_src[0].ttl_minutes == 30

    a_topic = parse_chat_rule_actions("把团建屏蔽2小时内")
    assert len(a_topic) == 1
    assert a_topic[0].rule_kind == RuleKind.MUTE_TOPIC
    assert a_topic[0].target == "团建"
    assert a_topic[0].ttl_minutes == 120

    # Non-TTL ASCII units (30ms / 100MB) must NEVER be misinterpreted as TTL
    a_ms = parse_chat_rule_actions("提到30ms延迟就提醒")
    assert len(a_ms) == 1
    assert a_ms[0].rule_kind == RuleKind.WATCH_KEYWORD
    assert a_ms[0].target == "30ms延迟"
    assert a_ms[0].ttl_minutes is None

    a_mb = parse_chat_rule_actions("提到100MB内存泄漏就提醒")
    assert len(a_mb) == 1
    assert a_mb[0].rule_kind == RuleKind.WATCH_KEYWORD
    assert a_mb[0].target == "100MB内存泄漏"
    assert a_mb[0].ttl_minutes is None


def test_interrogative_guard_blocks_how_to_questions() -> None:
    for q in (
        "怎么屏蔽 #ops？",
        "如何进入深度专注？",
        "怎么清空所有规则",
        "怎么清空规则",
        "如何静音 #ads",
        "怎么把 boss 设为 VIP？",
    ):
        assert parse_chat_rule_actions(q) == [], f"Unexpected mutation for question: {q}"


def test_list_rules_queries_and_compound_add_list() -> None:
    for query in (
        "查看当前静默",
        "看看有哪些屏蔽",
        "列出目前关注",
        "列出当前关注",
        "目前有什么静音规则",
        "当前有什么屏蔽规则？",
        "显示当前 VIP",
    ):
        acts = parse_chat_rule_actions(query)
        assert len(acts) == 1, f"Expected single LIST_RULES for {query!r}, got {acts}"
        assert acts[0].action == RuleActionType.LIST_RULES

    # Compound mutation + list must emit BOTH ADD_RULE and LIST_RULES
    compound = parse_chat_rule_actions("把 #ops 屏蔽，再查看规则")
    assert len(compound) == 2
    assert compound[0].action == RuleActionType.ADD_RULE
    assert compound[0].rule_kind == RuleKind.MUTE_CHANNEL
    assert compound[0].target == "#ops"
    assert compound[1].action == RuleActionType.LIST_RULES

    compound2 = parse_chat_rule_actions("静默 #ops 30分钟，再看看有哪些屏蔽")
    assert len(compound2) == 2
    assert compound2[0].action == RuleActionType.ADD_RULE
    assert compound2[0].target == "#ops"
    assert compound2[0].ttl_minutes == 30
    assert compound2[1].action == RuleActionType.LIST_RULES


def test_clause_scoped_ttl_pending_prefix_and_focus_ttl_receipt() -> None:
    # TTL in one action-bearing clause must NOT leak to unrelated clauses
    acts = parse_chat_rule_actions("静默 #ads 30 分钟，另外把 boss 设为 VIP")
    assert len(acts) == 2
    assert acts[0].rule_kind == RuleKind.MUTE_CHANNEL
    assert acts[0].target == "#ads"
    assert acts[0].ttl_minutes == 30
    assert acts[1].rule_kind == RuleKind.ADD_VIP
    assert acts[1].target == "boss"
    assert acts[1].ttl_minutes is None

    # Standalone leading time-window prefix clause propagates as pending_ttl
    prefixed1 = parse_chat_rule_actions("接下来30分钟，屏蔽 #ads，也静默 #chat")
    assert len(prefixed1) == 2
    assert [(a.rule_kind, a.target, a.ttl_minutes) for a in prefixed1] == [
        (RuleKind.MUTE_CHANNEL, "#ads", 30),
        (RuleKind.MUTE_CHANNEL, "#chat", 30),
    ]

    prefixed2 = parse_chat_rule_actions("未来 1 小时内，把 #ads 静默，同时屏蔽团建")
    assert len(prefixed2) == 2
    assert [(a.rule_kind, a.target, a.ttl_minutes) for a in prefixed2] == [
        (RuleKind.MUTE_CHANNEL, "#ads", 60),
        (RuleKind.MUTE_TOPIC, "团建", 60),
    ]

    # SET_FOCUS preserves ttl_minutes in RuleExecutionResult & Chinese receipt
    clock = ManualClock(start_ms=5_000)
    rs = DynamicRuleStore(clock=clock)
    foc_acts = parse_chat_rule_actions("接下来 45 分钟进入深度专注")
    assert len(foc_acts) == 1
    assert foc_acts[0].action == RuleActionType.SET_FOCUS
    assert foc_acts[0].ttl_minutes == 45

    receipt = rs.apply_actions(foc_acts, now_ms=5_000)
    assert receipt.focus_changed_to == FocusState.DEEP_WORK
    assert receipt.focus_ttl_minutes == 45
    assert any("(45分钟)" in msg for msg in receipt.applied)
    assert "(45分钟)" in receipt.summary_text


def test_dynamic_rule_store_dedup_clock_trust_atomic_tx_and_lock(tmp_path: Path) -> None:
    import threading

    from cool_breeze.core.schemas import EventEpisode

    db_path = tmp_path / "hardened_rules.db"
    clock = ManualClock(start_ms=10_000)
    store = MemoryStore(db_path).open()
    # Wrap store with a non-reentrant Lock spy to verify DynamicRuleStore acquires store.lock
    # around SQLite calls without nested re-entrant acquisition deadlocks.
    raw_lock = threading.Lock()
    enter_count = 0

    class _TrackingLock:
        def __enter__(self) -> None:
            nonlocal enter_count
            acquired = raw_lock.acquire(blocking=False)
            assert acquired, "Re-entrant acquisition deadlock detected on store.lock"
            enter_count += 1

        def __exit__(self, *exc_info: object) -> None:
            raw_lock.release()

    class _LockSpyStore:
        def __init__(self, inner: MemoryStore) -> None:
            self._inner = inner
            self.lock = _TrackingLock()

        @property
        def connection(self):  # type: ignore[no-untyped-def]
            return self._inner.connection

    try:
        spy_store = _LockSpyStore(store)
        rs = DynamicRuleStore(store=spy_store, clock=clock)  # type: ignore[arg-type]
        assert enter_count >= 1

        # 1. #ops vs ops MUTE_CHANNEL upsert deduplication
        r1 = rs.add_rule(kind=RuleKind.MUTE_CHANNEL, target="#ops", ttl_minutes=5, now_ms=10_000)
        r2 = rs.add_rule(kind=RuleKind.MUTE_CHANNEL, target="ops", ttl_minutes=5, now_ms=10_000)
        assert r2.rule_id == r1.rule_id
        active = rs.list_active(now_ms=10_000)
        assert len(active) == 1

        # Also deduplicate ops -> #ops
        r3 = rs.add_rule(kind=RuleKind.MUTE_CHANNEL, target="#ops", ttl_minutes=5, now_ms=10_000)
        assert r3.rule_id == r1.rule_id
        assert len(rs.list_active(now_ms=10_000)) == 1

        # 2. Untrusted future event/episode timestamp passed without now_ms must NOT expire rule
        future_ev = RawEvent(
            event_id="ev-future",
            timestamp_ms=10_000 + 60 * 60_000,  # +1 hour future-skewed event payload
            source=EventSource.IM_GROUP,
            channel_id="#ops",
            sender="bot",
            content="常规推广消息",
        )
        matched_ev = rs.match_mute(future_ev)
        assert matched_ev is not None and matched_ev.rule_id == r1.rule_id
        assert len(rs.list_active()) == 1

        future_ep = EventEpisode(
            episode_id="ep-future",
            source=EventSource.IM_GROUP,
            channel_id="#ops",
            window_start_ms=10_000 + 60 * 60_000,
            window_end_ms=10_000 + 60 * 60_000,
            event_ids=["ev-future"],
            merged_text="常规推广消息",
            raw_count=1,
        )
        matched_ep = rs.match_episode_mute(future_ep)
        assert matched_ep is not None and matched_ep.rule_id == r1.rule_id
        assert len(rs.list_active()) == 1

        # Same check for watch boost rule
        rs.add_rule(kind=RuleKind.WATCH_KEYWORD, target="网关", ttl_minutes=5, now_ms=10_000)
        boost_ev = RawEvent(
            event_id="ev-boost-future",
            timestamp_ms=10_000 + 60 * 60_000,
            source=EventSource.IM_GROUP,
            channel_id="#dev",
            sender="alice",
            content="网关状态更新",
        )
        assert rs.match_boost(boost_ev) == "dynamic_watch:网关"
        boost_ep = EventEpisode(
            episode_id="ep-boost-future",
            source=EventSource.IM_GROUP,
            channel_id="#dev",
            window_start_ms=10_000 + 60 * 60_000,
            window_end_ms=10_000 + 60 * 60_000,
            event_ids=["ev-boost-future"],
            merged_text="网关状态更新",
            raw_count=1,
        )
        assert rs.match_episode_boost(boost_ep) == "dynamic_watch:网关"
        assert len(rs.list_active()) == 2

        # 3. Single atomic SQLite transaction in apply_actions() & undo_last()/_restore_snapshot()
        before_batch = rs.list_active()
        res = rs.apply_actions(
            [
                RuleAction(
                    action=RuleActionType.ADD_RULE,
                    rule_kind=RuleKind.MUTE_CHANNEL,
                    target="#batch-a",
                ),
                RuleAction(
                    action=RuleActionType.ADD_RULE,
                    rule_kind=RuleKind.MUTE_CHANNEL,
                    target="#batch-b",
                ),
            ]
        )
        assert len(res.changed_rule_ids) == 2
        assert len(rs.list_active()) == len(before_batch) + 2

        ok, _, after_undo = rs.undo_last()
        assert ok is True
        assert {r.rule_id for r in after_undo} == {r.rule_id for r in before_batch}

        # 4. Mid-batch DB failure rolls back the entire SQLite transaction (no half-applied batch)
        real_persist = rs._persist_rule
        call_num = 0

        def _fail_on_second(rule, *, commit: bool = True) -> None:  # type: ignore[no-untyped-def]
            nonlocal call_num
            call_num += 1
            if call_num == 2:
                raise RuntimeError("simulated mid-batch DB failure")
            real_persist(rule, commit=commit)

        rs._persist_rule = _fail_on_second  # type: ignore[method-assign]
        try:
            with pytest.raises(RuntimeError, match="simulated mid-batch DB failure"):
                rs.apply_actions(
                    [
                        RuleAction(
                            action=RuleActionType.ADD_RULE,
                            rule_kind=RuleKind.MUTE_CHANNEL,
                            target="#rollback-first",
                        ),
                        RuleAction(
                            action=RuleActionType.ADD_RULE,
                            rule_kind=RuleKind.MUTE_CHANNEL,
                            target="#rollback-second",
                        ),
                    ]
                )
        finally:
            rs._persist_rule = real_persist  # type: ignore[method-assign]

        # Neither in-memory cache nor SQLite table contains #rollback-first
        assert all(r.target != "#rollback-first" for r in rs.list_active())
        rows = store.connection.execute(
            "SELECT target FROM dynamic_rules WHERE active = 1"
        ).fetchall()
        assert all(row["target"] != "#rollback-first" for row in rows)
    finally:
        store.close()


def test_codex_review_channel_scoped_list_query_and_in_memory_rule_lock() -> None:
    import threading

    # 1. Channel-scoped read-only list queries MUST stay LIST_RULES (never mutate `#ops`)
    for q in (
        "查看 #ops 的屏蔽规则？",
        "查看 #ops 的强制静音规则",
        "列出 #dev-ci 的静默规则",
    ):
        acts = parse_chat_rule_actions(q)
        assert len(acts) == 1, f"Expected single LIST_RULES for {q!r}, got {acts}"
        assert acts[0].action == RuleActionType.LIST_RULES

    # 2. In-memory DynamicRuleStore(store=None) still synchronizes concurrent threads
    clock = ManualClock(start_ms=10_000)
    rs = DynamicRuleStore(store=None, clock=clock)
    ev = RawEvent(
        event_id="conc-1",
        timestamp_ms=10_000,
        source=EventSource.IM_GROUP,
        channel_id="#ops",
        sender="bot",
        content="routine",
    )
    errors: list[BaseException] = []

    def _writer() -> None:
        try:
            for idx in range(100):
                rs.add_rule(kind=RuleKind.MUTE_TOPIC, target=f"topic-{idx % 10}", now_ms=10_000)
                if idx % 5 == 0:
                    rs.clear_all(now_ms=10_000)
        except BaseException as exc:
            errors.append(exc)

    def _reader() -> None:
        try:
            for _ in range(200):
                rs.match_mute(ev, now_ms=10_000)
                rs.match_boost(ev, now_ms=10_000)
        except BaseException as exc:
            errors.append(exc)

    t1 = threading.Thread(target=_writer)
    t2 = threading.Thread(target=_reader)
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert errors == []
