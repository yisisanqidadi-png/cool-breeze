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
