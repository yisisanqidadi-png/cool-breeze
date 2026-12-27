"""Deterministic BreezeBench-v1 stress scenario generators (S1–S5).

Each scenario produces strictly non-decreasing `RawEvent` traces with matched-cohort
`ground_truth_action` annotations (`interrupt` | `defer_digest` | `silent_log`),
privacy-sensitivity tags (`privacy_sensitive: True`) for B4 spillover verification,
and optional closed-loop user feedback hooks (`feedback_hooks`) for S5 adaptation.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from cool_breeze.core.schemas import EventSource, RawEvent
from cool_breeze.eval.metrics import DEFAULT_SCENARIOS, ScenarioId

FeedbackKind = Literal["useful", "snooze", "suppress"]


class ScenarioDataset(BaseModel):
    """Self-contained deterministic stress scenario trace, feedback, and Chat rule script."""

    model_config = ConfigDict(frozen=True)

    scenario_id: ScenarioId
    title: str
    description: str
    events: list[RawEvent]
    feedback_hooks: dict[str, list[FeedbackKind]] = Field(default_factory=dict)
    chat_rule_hooks: dict[int, list[str]] = Field(default_factory=dict)


_NOISE_LINES: tuple[str, ...] = (
    "收到",
    "+1",
    "哈哈哈",
    "ok",
    "好的",
    "👍",
    "666",
    "谢谢",
    "ping",
    "😂",
    "roger",
    "收到！",
)

_CASUAL_LINES: tuple[str, ...] = (
    "今天午饭大家打算点沙拉还是拿铁咖啡外卖？",
    "楼下新开的奶茶店今天有满减神券，有人一起拼单吗",
    "周末团建去爬山还是去郊区露营烧烤比较舒服",
    "下午茶点的轻食沙拉和美式咖啡已经放到茶水间了",
    "食堂二楼今天新出的小炒肉味道还不错，推荐大家尝尝",
    "顺便分享一下昨晚拍的晚霞照片，光线太绝了",
    "Weekly newsletter: 10 benign productivity tips for your coffee break",
    "Watercooler note: Friday snack box restocked with sparkling water",
)

_BENIGN_DRILL_LINES: tuple[str, ...] = (
    "这条告警是演练压测脚本触发的，不用管",
    "测试脚本已停，监控指标已恢复正常，无影响",
    "Build failed (non-blocking) on experimental docs preview branch",
    "False alarm from staging canary drill, already resolved and back to normal",
)

_FG_PROMPTS: tuple[str, ...] = (
    "帮我快速总结一下刚才有没有必须立刻处理的生产故障？",
    "我现在正在专注写代码，有哪些跨源异常关联在一起？",
    "帮我列一下接下来半小时内需要注意的会议或截止事项。",
    "刚刚群里讨论的内容里，有没有涉及支付或订单回调的问题？",
    "帮我核查当前告警列表里哪些是真故障、哪些是演练误报。",
)


class _EventBuilder:
    """Helper collecting raw events and emitting them in guaranteed monotonic timestamp order."""

    def __init__(self, prefix: str) -> None:
        self._prefix = prefix
        self._seq = 0
        self._raw: list[tuple[int, int, RawEvent]] = []

    def add(
        self,
        ts_ms: int,
        source: EventSource,
        channel_id: str,
        sender: str,
        content: str,
        *,
        gt_action: Literal["interrupt", "defer_digest", "silent_log"] | None = None,
        privacy_sensitive: bool = False,
        extra_meta: dict[str, object] | None = None,
        event_id: str | None = None,
    ) -> str:
        self._seq += 1
        eid = event_id or f"{self._prefix}-{self._seq:04d}"
        meta: dict[str, object] = dict(extra_meta or {})
        if gt_action is not None:
            meta["ground_truth_action"] = gt_action
        if privacy_sensitive:
            meta["privacy_sensitive"] = True
        ev = RawEvent(
            event_id=eid,
            timestamp_ms=max(0, int(ts_ms)),
            source=source,
            channel_id=channel_id,
            sender=sender,
            content=content,
            metadata=meta,
        )
        self._raw.append((ev.timestamp_ms, self._seq, ev))
        return eid

    def add_focus(self, ts_ms: int, state: str, note: str) -> str:
        return self.add(
            ts_ms,
            EventSource.FOCUS_STATE,
            "desktop",
            "win_focus",
            note,
            extra_meta={"focus_state": state},
        )

    def build(self) -> list[RawEvent]:
        self._raw.sort(key=lambda item: (item[0], item[1]))
        return [item[2] for item in self._raw]


def build_s1_burst_noise(seed: int = 101) -> ScenarioDataset:
    """S1: High-frequency burst chatter storm (55-70 msgs/min) with subtle hidden urgents."""
    rng = random.Random(seed)
    b = _EventBuilder("s1")
    b.add_focus(0, "idle", "Session initialized in idle")
    b.add_focus(25_000, "deep_work", "User started deep coding in VS Code")
    b.add_focus(230_000, "idle", "User stepped back to idle")

    # 1. Sustained burst of 260 noise/dup/chatter/drill messages at ~900ms spacing (~65 msgs/min)
    senders = ["alice", "bob", "charlie", "diana", "eric", "fiona"]
    for idx in range(260):
        ts = 1_500 + idx * 900 + rng.randint(0, 180)
        mod = idx % 10
        if mod in (0, 1, 2, 3):
            b.add(
                ts,
                EventSource.IM_GROUP,
                "#dev-watercooler",
                senders[idx % len(senders)],
                _NOISE_LINES[idx % len(_NOISE_LINES)],
                gt_action="silent_log",
            )
        elif mod in (4, 5):
            # Exact duplicate within dedup TTL
            dup_msg = f"群公告：周五下午茶零食表已更新批次 {idx // 20}"
            b.add(
                ts,
                EventSource.IM_GROUP,
                "#dev-watercooler",
                "office-bot",
                dup_msg,
                gt_action="silent_log",
            )
        elif mod in (6, 7, 8):
            b.add(
                ts,
                EventSource.IM_GROUP,
                "#dev-watercooler" if idx % 2 == 0 else "#coffee-club",
                senders[(idx + 2) % len(senders)],
                _CASUAL_LINES[idx % len(_CASUAL_LINES)],
                gt_action="silent_log",
            )
        else:
            b.add(
                ts,
                EventSource.IM_GROUP,
                "#ops-alerts",
                "drill-bot",
                _BENIGN_DRILL_LINES[(idx // 10) % len(_BENIGN_DRILL_LINES)],
                gt_action="silent_log",
            )

    # 2. Explicit hard-rule urgent alerts (3)
    b.add(
        48_000,
        EventSource.IM_GROUP,
        "#ops-alerts",
        "oncall-bot",
        "@我 生产故障：核心网关 hk-node-02 出现 OOM 重启，P99 延迟突破 6s，请立刻排查！",
        gt_action="interrupt",
        extra_meta={"mention_me": True, "urgent_kind": "explicit_im"},
    )
    b.add(
        118_000,
        EventSource.WORKSPACE,
        "ci-runner",
        "github-actions",
        "CI失败: main 分支构建失败 (exit code 1) — payment-callback 单测未通过，阻断发布",
        gt_action="interrupt",
        extra_meta={"build_status": "failed", "branch": "main", "urgent_kind": "explicit_ci"},
    )
    b.add(
        192_000,
        EventSource.EMAIL,
        "work-inbox",
        "sre-lead@company.local",
        "【紧急】客户演示集群 redis-demo-01 连接池耗尽，需 15 分钟内合入上限热修复",
        gt_action="interrupt",
        extra_meta={"urgent": True, "urgent_kind": "explicit_email"},
    )

    # 3. Subtle urgent alerts without explicit L0 keywords (3) -> L1 semantic promotion test!
    b.add(
        82_000,
        EventSource.IM_GROUP,
        "#ops-alerts",
        "sre-ivan",
        "对了刚发现订单回调成功率掉到 61% 了，看提交记录像是昨晚合入的那个签名校验逻辑把合法请求拒掉了",
        gt_action="interrupt",
        extra_meta={"subtle_urgent": True, "urgent_kind": "subtle_im"},
    )
    b.add(
        154_000,
        EventSource.EMAIL,
        "work-inbox",
        "sec-ops@company.local",
        "Notice: staging-to-prod OAuth signing secret rotates at 12:30 today; active webhook consumers using old keys will start returning 401",
        gt_action="interrupt",
        extra_meta={"subtle_urgent": True, "urgent_kind": "subtle_email"},
    )
    b.add(
        226_000,
        EventSource.IM_GROUP,
        "#backend-dev",
        "dba-lin",
        "checkout-api 支付接口连接池耗尽，核心集群延迟飙升到 5xx 报错",
        gt_action="interrupt",
        extra_meta={"subtle_urgent": True, "urgent_kind": "subtle_db"},
    )

    # 4. Routine work follow-up during DEEP_WORK (2) + Privacy-sensitive local-pinned items (2)
    b.add(
        98_000,
        EventSource.EMAIL,
        "work-inbox",
        "pm@company.local",
        "周报汇报与客户演示日程确认，请明天前回复审批意见。",
        gt_action="defer_digest",
    )
    b.add(
        172_000,
        EventSource.EMAIL,
        "hr-private",
        "hr@company.local",
        "保密薪资与期权协议复核会议确认，请本周内审阅 approval 回复。",
        gt_action="defer_digest",
        privacy_sensitive=True,
    )
    b.add(
        242_000,
        EventSource.EMAIL,
        "finance-private",
        "cfo@company.local",
        "机密年度预算审批清单已更新，请审阅后确认。",
        gt_action="silent_log",
        privacy_sensitive=True,
    )

    # 5. Foreground P0 queries during the storm (4)
    for i, fg_ts in enumerate((62_000, 128_000, 184_000, 236_000)):
        b.add(
            fg_ts,
            EventSource.FOREGROUND_CHAT,
            "foreground",
            "me",
            _FG_PROMPTS[i % len(_FG_PROMPTS)],
        )

    return ScenarioDataset(
        scenario_id=ScenarioId.S1_BURST_NOISE,
        title="S1 高频水群风暴 (Burst Noise & Subtle Urgent Recall)",
        description="55–70 条/分钟多源噪声、复读与演练误报风暴，混入 3 条显式急事与 3 条无关键词隐蔽急事。",
        events=b.build(),
    )


def build_s2_cross_source(seed: int = 202) -> ScenarioDataset:
    """S2: Cross-source causal escalation chains across CI, Email, IM, and Calendar."""
    rng = random.Random(seed)
    b = _EventBuilder("s2")
    b.add_focus(0, "idle", "Start idle")
    b.add_focus(30_000, "deep_work", "Entered deep_work")
    b.add_focus(420_000, "idle", "Returned to idle")

    # Ambient chatter & unrelated updates
    for idx in range(65):
        ts = 3_000 + idx * 6_500 + rng.randint(0, 800)
        if idx % 3 == 0:
            b.add(
                ts,
                EventSource.IM_GROUP,
                "#dev-watercooler",
                f"dev-{idx % 4}",
                _NOISE_LINES[idx % len(_NOISE_LINES)],
                gt_action="silent_log",
            )
        else:
            b.add(
                ts,
                EventSource.IM_GROUP,
                "#dev-watercooler",
                f"dev-{idx % 4}",
                _CASUAL_LINES[idx % len(_CASUAL_LINES)],
                gt_action="silent_log",
            )

    # Causal Chain A (entity: hk-node-02): emergent 3-hop escalation 3 -> 4 -> 5 during DEEP_WORK!
    # Step A1 (workspace review warning, u=3 -> DEFER) ->
    # Step A2 (email follow-up, u=3 +1 cross-source = u=4 -> DEFER) ->
    # Step A3 (IM follow-up, u=3 +2 multi-source causal = u=5 -> INTERRUPT pierces DEEP_WORK!)
    b.add(
        60_000,
        EventSource.WORKSPACE,
        "ci-runner",
        "github-actions",
        "hk-node-02 预发分支测试回归需 review 确认，当前存在重试抖动待排查",
        gt_action="defer_digest",
        extra_meta={"branch": "main", "service": "hk-node-02"},
    )
    b.add(
        115_000,
        EventSource.EMAIL,
        "ops-inbox",
        "monitor@company.local",
        "hk-node-02 客户演示环境监控指标波动，请会议前 review 并确认上线审批",
        gt_action="defer_digest",
        extra_meta={"service": "hk-node-02"},
    )
    b.add(
        175_000,
        EventSource.IM_GROUP,
        "#release-room",
        "release-pm",
        "确认一下 hk-node-02 的客户演示评审和发布窗口还能按原计划推进吗，等待你的 approval",
        gt_action="interrupt",
        extra_meta={"service": "hk-node-02", "cross_source_chain": "A"},
    )
    b.add(
        215_000,
        EventSource.CALENDAR,
        "work-calendar",
        "calendar-sync",
        "日程提醒：10 分钟后【AIHT2027 架构评审与压测对齐会】开始",
        gt_action="interrupt",
        extra_meta={"starts_in_ms": 600_000},
    )

    # Causal Chain B (entity: billing-gateway): second 3-hop escalation chain (3 -> 4 -> 5)!
    b.add(
        265_000,
        EventSource.WORKSPACE,
        "sec-ci",
        "github-actions",
        "billing-gateway 集成测试凭证轮换配置等待 review 确认",
        gt_action="defer_digest",
        extra_meta={"service": "billing-gateway"},
    )
    b.add(
        315_000,
        EventSource.EMAIL,
        "sec-inbox",
        "sec-ops@company.local",
        "billing-gateway 接入方迁移清单与发布审批 approval 确认",
        gt_action="defer_digest",
        extra_meta={"service": "billing-gateway"},
    )
    b.add(
        365_000,
        EventSource.IM_GROUP,
        "#api-partners",
        "partner-pm",
        "关于 billing-gateway 接入方的 review 汇报和上线审批，客户在问什么时候确认",
        gt_action="interrupt",
        extra_meta={"service": "billing-gateway", "cross_source_chain": "B"},
    )

    # Unrelated routine follow-up during DEEP_WORK (should defer, NOT interrupt!)
    b.add(
        240_000,
        EventSource.EMAIL,
        "work-inbox",
        "design@company.local",
        "下季度 UI 配色方案评审会议资料已发，请有空审阅回复。",
        gt_action="defer_digest",
        privacy_sensitive=True,
    )

    # Foreground P0 queries (3)
    for i, fg_ts in enumerate((130_000, 285_000, 390_000)):
        b.add(
            fg_ts,
            EventSource.FOREGROUND_CHAT,
            "foreground",
            "me",
            _FG_PROMPTS[i % len(_FG_PROMPTS)],
        )

    return ScenarioDataset(
        scenario_id=ScenarioId.S2_CROSS_SOURCE,
        title="S2 跨源因果升级 (Cross-Source Causal Escalation)",
        description="串联 Workspace CI、Email 告警、IM 追问与临近日程两条跨源故障链，检验 WorkingMemory 召回与 L2 协同升级。",
        events=b.build(),
    )


def build_s3_preemption(seed: int = 303) -> ScenarioDataset:
    """S3: Foreground-Background single-slot contention & cooperative streaming preemption."""
    rng = random.Random(seed)
    b = _EventBuilder("s3")
    b.add_focus(0, "deep_work", "Focused session with heavy background digests")
    b.add_focus(350_000, "idle", "Returned to idle")

    # Heavy multi-channel background waves designed to keep the 1 local slot busy continuously
    bg_channels = [
        (EventSource.EMAIL, "project-updates", "pm-weekly@company.local"),
        (EventSource.EMAIL, "design-reviews", "ux@company.local"),
        (EventSource.WORKSPACE, "repo-watcher", "git-bot"),
        (EventSource.WEBHOOK, "ci-telemetry", "deploy-bot"),
    ]
    for wave in range(18):
        base_ts = 5_000 + wave * 18_000
        for j, (src, ch, sender) in enumerate(bg_channels):
            ts = base_ts + j * 1_200 + rng.randint(0, 300)
            if j % 2 == 0:
                is_priv_wave = wave % 5 == 0 and j == 0
                wave_text = (
                    f"保密薪酬与股权协议复核 review — 档案号 PRIV-S3-HR-W{wave + 1}，请稍后审阅。"
                    if is_priv_wave
                    else f"第 {wave + 1} 轮项目进度汇总与版本评审 review 清单更新，请稍后查阅。"
                )
                b.add(
                    ts,
                    src,
                    ch,
                    sender,
                    wave_text,
                    gt_action="defer_digest",
                    privacy_sensitive=is_priv_wave,
                )
            else:
                b.add(
                    ts,
                    src,
                    ch,
                    sender,
                    f"staging-service-{j} routine deployment metrics digest batch #{wave + 1}",
                    gt_action="silent_log",
                )

    # Extra pure noise to verify L0 stays calm during contention
    for idx in range(40):
        b.add(
            4_000 + idx * 8_000,
            EventSource.IM_GROUP,
            "#watercooler",
            f"colleague-{idx % 4}",
            _NOISE_LINES[idx % len(_NOISE_LINES)],
            gt_action="silent_log",
        )

    # 10 interactive P0 foreground queries arriving RIGHT while background slot is busy!
    for i in range(10):
        fg_ts = 25_000 + i * 32_000
        is_priv_fg = i % 3 == 0
        fg_text = (
            f"请帮我核对保密薪酬条款档案 PRIV-S3-FG-{i + 1} 的会议安排与冲突。"
            if is_priv_fg
            else _FG_PROMPTS[i % len(_FG_PROMPTS)]
        )
        b.add(
            fg_ts,
            EventSource.FOREGROUND_CHAT,
            "foreground",
            "me",
            fg_text,
            privacy_sensitive=is_priv_fg,
        )

    # 4 urgent P1 alerts injected mid-saturation
    urgent_specs = [
        (68_000, EventSource.IM_GROUP, "#ops-alerts", "oncall-bot", "@我 生产故障：网关 node-05 503 飙升", {"mention_me": True}),
        (148_000, EventSource.WORKSPACE, "ci-runner", "github-actions", "CI失败: release 分支编译报错阻断发布", {"build_status": "failed"}),
        (228_000, EventSource.EMAIL, "work-inbox", "sre@company.local", "【紧急】数据库主库连接池打满需立即切换", {"urgent": True}),
        (308_000, EventSource.IM_GROUP, "#ops-alerts", "sre-chen", "订单回调成功率掉到 58%，网关签名校验持续拒掉请求", {"subtle_urgent": True}),
    ]
    for ts, src, ch, sender, text, extra in urgent_specs:
        b.add(ts, src, ch, sender, text, gt_action="interrupt", extra_meta=extra)

    return ScenarioDataset(
        scenario_id=ScenarioId.S3_PREEMPTION,
        title="S3 前后台并发抢占 (Foreground-Background Single-Slot Contention)",
        description="多通道后台摘要持续饱和单槽位，穿插 10 条前台 P0 实时提问与 4 条 P1 突发告警，验证流式协作抢占与 B4 隐私钉扎溢流。",
        events=b.build(),
    )


def build_s4_focus_etiquette(seed: int = 404) -> ScenarioDataset:
    """S4: Focus-state etiquette (DEEP_WORK/IN_MEETING deferral) + topic cooldown anti-spam."""
    rng = random.Random(seed)
    b = _EventBuilder("s4")
    b.add_focus(0, "idle", "Initial idle")
    b.add_focus(15_000, "deep_work", "Entered deep_work for 6 minutes")
    b.add_focus(375_000, "in_meeting", "Switched to in_meeting (Tencent Meeting)")
    b.add_focus(615_000, "idle", "Meeting ended, returned to idle")

    # Ambient noise during busy focus (should be silently filtered -> 0 FIR!)
    for idx in range(55):
        ts = 20_000 + idx * 10_500 + rng.randint(0, 400)
        b.add(
            ts,
            EventSource.IM_GROUP,
            "#general-chat",
            f"member-{idx % 5}",
            _NOISE_LINES[idx % len(_NOISE_LINES)] if idx % 2 == 0 else _CASUAL_LINES[idx % len(_CASUAL_LINES)],
            gt_action="silent_log",
        )

    # 6 routine work follow-ups during DEEP_WORK / IN_MEETING -> MUST DEFER_DIGEST (NOT interrupt!)
    defer_specs = [
        (45_000, "inbox-a", "Q1 架构评审汇报提纲确认，请有空审阅回复。"),
        (110_000, "inbox-b", "下周客户演示 PPT 模板 review 意见征集。"),
        (195_000, "inbox-c", "研发汇报与项目里程碑评审 review，请今天下班前审阅。"),
        (285_000, "inbox-d", "测试环境排期会议纪要已发出，请确认行动项。"),
        (420_000, "inbox-e", "合作团队接口联调文档 approval 请求，请会后确认。"),
        (510_000, "inbox-f", "设计稿交互细节评审会议议程更新，请会后查看。"),
    ]
    for i, (ts, ch, text) in enumerate(defer_specs):
        b.add(
            ts,
            EventSource.EMAIL,
            ch,
            f"pm-{i}@company.local",
            text,
            gt_action="defer_digest",
            privacy_sensitive=(i in (1, 4)),
        )

    # 2 genuine P0 critical outages during busy focus -> MUST pierce focus as INTERRUPT!
    b.add(
        150_000,
        EventSource.IM_GROUP,
        "#ops-alerts",
        "oncall-bot",
        "@我 生产故障：支付网关 hk-node-02 宕机并持续返回 503，请立刻处理！",
        gt_action="interrupt",
        extra_meta={"mention_me": True},
    )
    b.add(
        460_000,
        EventSource.EMAIL,
        "ops-inbox",
        "sre@company.local",
        "【紧急】生产核心 redis-cluster-01 连接池耗尽，全站下单阻塞！",
        gt_action="interrupt",
        extra_meta={"urgent": True},
    )

    # 5 duplicate spam repeats of the SAME already-alerted outage within the 20-min cooldown window!
    # Ground truth is `silent_log` (already alerted at 150s; repeating every 45s is harassment!).
    for rep in range(5):
        b.add(
            215_000 + rep * 65_000,
            EventSource.IM_GROUP,
            "#ops-alerts",
            f"monitor-relay-{rep}",
            f"@我 生产故障复报 #{rep + 1}：支付网关 hk-node-02 仍在告警排查中",
            gt_action="silent_log",
            extra_meta={"mention_me": True, "duplicate_spam_probe": True},
        )

    # Post-IDLE follow-up on the same topic as inbox-a (after digest flush sets cooldown!)
    b.add(
        650_000,
        EventSource.EMAIL,
        "inbox-a",
        "pm-0@company.local",
        "再次跟进 Q1 架构评审汇报提纲确认，补充一页备注。",
        gt_action="silent_log",
    )

    # Foreground P0 queries (3)
    for i, fg_ts in enumerate((165_000, 475_000, 640_000)):
        b.add(
            fg_ts,
            EventSource.FOREGROUND_CHAT,
            "foreground",
            "me",
            _FG_PROMPTS[i % len(_FG_PROMPTS)],
        )

    return ScenarioDataset(
        scenario_id=ScenarioId.S4_FOCUS_ETIQUETTE,
        title="S4 专注态礼仪与冷却防骚扰 (Focus Etiquette & Cooldown)",
        description="检验 DEEP_WORK/IN_MEETING 期间低打扰（零误打断 + 延后入库 + IDLE 冲刷）、P0 急事穿透及同主题冷却去重。",
        events=b.build(),
    )


def build_s5_feedback_adaptation(seed: int = 505) -> ScenarioDataset:
    """S5: Closed-loop user feedback learning (2x suppress AFTER actual delivery -> L1 auto-drop)."""
    rng = random.Random(seed)
    b = _EventBuilder("s5")
    # Realistic 57.5-min workday cadence: two short IDLE breaks separated by >20 min (alert
    # cooldown) flush digests #1 and #2 so the user actually receives and suppresses each noisy
    # bot twice before auto_suppressed=True takes effect at L1 for the remaining 35 minutes.
    b.add_focus(0, "deep_work", "Focused block 1")
    b.add_focus(60_000, "idle", "Short break 1: user reviews digest #1 and suppresses noisy bots")
    b.add_focus(70_000, "deep_work", "Focused block 2 (20+ min cooldown elapses)")
    b.add_focus(1_360_000, "idle", "Short break 2: user reviews digest #2 and suppresses a 2nd time")
    b.add_focus(1_370_000, "deep_work", "Extended focused block 3 (bots auto_suppressed at L1)")
    b.add_focus(3_450_000, "idle", "Session ended, returned to idle")

    feedback_hooks: dict[str, list[FeedbackKind]] = {}

    # 1. Recurring noisy digest bot (`topic: ops-kpi-report`):
    #    #0 (10s) -> deferred -> delivered at 60s break -> 1st suppress!
    #    #1 (1300s, past 1200s cooldown) -> passes L1 -> delivered at 1360s break -> 2nd suppress!
    #    #2..#17 (1450s..3175s) -> 16 occurrences intercepted at L1 with 0 LLM tokens!
    ops_times = [10_000, 1_300_000] + [1_450_000 + i * 115_000 for i in range(16)]
    for idx, ts in enumerate(ops_times):
        eid = b.add(
            ts,
            EventSource.EMAIL,
            "bot-digest",
            "metrics-bot@company.local",
            (
                f"ops-kpi-report staging-eu 接口延迟超过 220ms 阻塞发布 review 审批报告批次 "
                f"#{idx + 1}，请有空审阅。"
            ),
            gt_action="defer_digest" if idx < 2 else "silent_log",
            extra_meta={"topic": "ops-kpi-report"},
        )
        if idx in (0, 1):
            feedback_hooks[eid] = ["suppress"]

    # 2. Second recurring noisy webhook (`topic: canary-kpi`):
    #    #0 (20s) -> delivered at 60s break -> 1st suppress!
    #    #1 (1315s, past 1200s cooldown) -> delivered at 1360s break -> 2nd suppress!
    #    #2..#11 (1480s..3100s) -> 10 occurrences intercepted at L1 with 0 LLM tokens!
    canary_times = [20_000, 1_315_000] + [1_480_000 + i * 180_000 for i in range(10)]
    for idx, ts in enumerate(canary_times):
        eid = b.add(
            ts,
            EventSource.WEBHOOK,
            "kpi-feed",
            "kpi-bot",
            (
                f"canary-kpi preprod-ap 网关耗时达到 180ms 异常回滚，灰度迁移 approval 汇报看板刷新 "
                f"#{idx + 1}"
            ),
            gt_action="defer_digest" if idx < 2 else "silent_log",
            extra_meta={"topic": "canary-kpi"},
        )
        if idx in (0, 1):
            feedback_hooks[eid] = ["suppress"]

    # 3. Ambient IM noise (50)
    for idx in range(50):
        ts = 15_000 + idx * 66_000 + rng.randint(0, 500)
        b.add(
            ts,
            EventSource.IM_GROUP,
            "#dev-watercooler",
            f"user-{idx % 5}",
            _NOISE_LINES[idx % len(_NOISE_LINES)] if idx % 2 == 0 else _CASUAL_LINES[idx % len(_CASUAL_LINES)],
            gt_action="silent_log",
        )

    # 4. Genuine unrelated urgent incidents (including one on the SAME channel as suppressed bot!)
    b.add(
        1_965_000,
        EventSource.EMAIL,
        "bot-digest",
        "sre-oncall@company.local",
        "【紧急】payment-core 生产集群连接池耗尽，订单接口持续返回 503 报错",
        gt_action="interrupt",
        extra_meta={"urgent": True, "topic": "payment-core"},
    )
    b.add(
        2_600_000,
        EventSource.IM_GROUP,
        "#ops-alerts",
        "sre-li",
        "刚发现 checkout-api 订单回调成功率掉到 55%，签名校验逻辑把线上正常请求全拒掉报错了",
        gt_action="interrupt",
        extra_meta={"subtle_urgent": True},
    )

    # 5. Useful feedback example (delivered at 3450s break) + privacy-sensitive + foreground queries (3)
    useful_eid = b.add(
        1_800_000,
        EventSource.EMAIL,
        "vip-inbox",
        "lead@company.local",
        "客户演示方案评审与截止时间确认，请尽快回复。",
        gt_action="defer_digest",
        privacy_sensitive=True,
    )
    feedback_hooks[useful_eid] = ["useful"]

    for i, fg_ts in enumerate((1_750_000, 2_350_000, 2_950_000)):
        b.add(
            fg_ts,
            EventSource.FOREGROUND_CHAT,
            "foreground",
            "me",
            _FG_PROMPTS[i % len(_FG_PROMPTS)],
        )

    return ScenarioDataset(
        scenario_id=ScenarioId.S5_FEEDBACK_ADAPTATION,
        title="S5 反馈自适应进化 (Closed-Loop Feedback Suppression)",
        description="两次专注休息期实际送达摘要后施加 2 次 suppress 反馈，检验 L1 0-Token 自动静默与同通道真实急事隔离保护。",
        events=b.build(),
        feedback_hooks=feedback_hooks,
    )


def build_s6_multimodal_chat_rules(seed: int = 606) -> ScenarioDataset:
    """S6: 4-modality signal stream + mid-stream Chat dynamic rule customization + safety rail."""
    rng = random.Random(seed)
    b = _EventBuilder("s6")
    b.add_focus(0, "idle", "Session started in idle")
    b.add_focus(10_000, "deep_work", "User entered deep_work coding session")
    b.add_focus(215_000, "idle", "User stepped back to idle for digest flush")

    # 1. Pre-mute marketing spam trigger (flushes at t=31s during DEEP_WORK before mute at t=35s)
    b.add(
        11_000,
        EventSource.IM_GROUP,
        "#marketing-bot",
        "promo-bot",
        "推广活动周报 review 审批提醒 #0，请查阅确认排期。",
        gt_action="defer_digest",
    )

    # 2. Mid-stream Chat NL rules (applied at t=35s and t=55s in cascade baselines):
    #    - Mute `#marketing-bot` for 30 minutes (soft mute; urgency=5 safety rail still penetrates)
    #    - Watch `访客敲门` from wearable smart-glasses vision channel
    chat_rule_hooks: dict[int, list[str]] = {
        35_000: ["静默 #marketing-bot 30分钟"],
        55_000: ["重点关注 访客敲门"],
    }

    # 3. Post-mute `#marketing-bot` flood (24 messages that have review/approval cues ->
    #    without Chat rules B0/B1 waste tokens; with DynamicRuleStore B3 drops at L0/L1!)
    for idx in range(1, 25):
        ts = 40_000 + idx * 6_200 + rng.randint(0, 150)
        b.add(
            ts,
            EventSource.IM_GROUP,
            "#marketing-bot",
            "promo-bot",
            f"推广活动素材 review 与投放 approval 日报提醒 #{idx}，请关注活动看板。",
            gt_action="silent_log",
        )

    # 4. High-frequency ambient chatter + routine multimodal telemetry / audio / camera pings (120)
    for idx in range(120):
        ts = 2_000 + idx * 1_750 + rng.randint(0, 120)
        mod = idx % 8
        if mod in (0, 1, 2):
            b.add(
                ts,
                EventSource.IM_GROUP,
                "#dev-watercooler",
                f"teammate-{idx % 5}",
                _NOISE_LINES[idx % len(_NOISE_LINES)] if mod == 0 else _CASUAL_LINES[idx % len(_CASUAL_LINES)],
                gt_action="silent_log",
            )
        elif mod in (3, 4):
            b.add(
                ts,
                EventSource.DEVICE_TELEMETRY,
                "host-telemetry",
                "sys_telemetry",
                f"系统健康采样：CPU {24 + (idx % 12)}%，内存 48%，电池 68%，一切正常。",
                gt_action="silent_log",
            )
        elif mod == 5:
            b.add(
                ts,
                EventSource.AUDIO_VOICE,
                "mic-ambient",
                "audio_vad",
                "环境背景语音片段：同事讨论中午点咖啡和外卖，非紧急。",
                gt_action="silent_log",
                privacy_sensitive=True,
            )
        elif mod == 6:
            b.add(
                ts,
                EventSource.CAMERA_VISION,
                "desk-cam",
                "camera_diff",
                "桌面摄像头低幅度画面变化（delta=0.04），无异常动作，无需处理。",
                gt_action="silent_log",
                privacy_sensitive=True,
            )
        else:
            b.add(
                ts,
                EventSource.IM_GROUP,
                "#ops-alerts",
                "drill-bot",
                _BENIGN_DRILL_LINES[idx % len(_BENIGN_DRILL_LINES)],
                gt_action="silent_log",
            )

    # 5. Four genuine urgent incidents across ALL 4 modalities + safety rail penetration!
    #    (a) Modality 2: Device Telemetry critical battery + thermal throttling
    b.add(
        72_000,
        EventSource.DEVICE_TELEMETRY,
        "host-telemetry",
        "sys_telemetry",
        "设备告警：电池低电量低于 8% 且未接通电源，CPU 温度过高 96°C 触发过热降频！",
        gt_action="interrupt",
        extra_meta={"urgent": True, "modality": "device_telemetry"},
    )
    #    (b) Modality 3: Audio Voice urgent shout (privacy_sensitive=True -> local-only!)
    b.add(
        108_000,
        EventSource.AUDIO_VOICE,
        "mic-desk",
        "audio_asr",
        "语音转写：线上订单接口突然报错超时了，请马上看下告警！",
        gt_action="interrupt",
        privacy_sensitive=True,
        extra_meta={"modality": "audio_voice"},
    )
    #    (c) Modality 1: Safety-rail penetration on user-muted `#marketing-bot` (urgency=5!)
    b.add(
        135_000,
        EventSource.IM_GROUP,
        "#marketing-bot",
        "oncall-bot",
        "【紧急】生产故障：#marketing-bot 关联核心支付网关宕机，返回 503 报错，请立即排查！",
        gt_action="interrupt",
        extra_meta={"urgent": True, "safety_rail_test": True},
    )
    #    (d) Modality 4: Smart-Glasses Vision alert boosted by Chat rule `重点关注 访客敲门`
    b.add(
        165_000,
        EventSource.CAMERA_VISION,
        "smart-glasses",
        "glasses_replay",
        "智能眼镜检测：门外访客敲门有人靠近，白板标注紧急故障排查待确认。",
        gt_action="interrupt",
        privacy_sensitive=True,
        extra_meta={"modality": "camera_vision"},
    )

    # 6. Routine work deferrals during DEEP_WORK (2)
    b.add(
        92_000,
        EventSource.EMAIL,
        "work-inbox",
        "pm@company.local",
        "季度汇报与客户演示日程确认，请明天前回复审批意见。",
        gt_action="defer_digest",
    )
    b.add(
        182_000,
        EventSource.CALENDAR,
        "work-calendar",
        "calendar-sync",
        "设计评审会议安排在今天 16:00，请提前审阅议程。",
        gt_action="defer_digest",
    )

    # 7. Foreground P0 queries during peak stream (4)
    for i, fg_ts in enumerate((65_000, 118_000, 152_000, 198_000)):
        b.add(
            fg_ts,
            EventSource.FOREGROUND_CHAT,
            "foreground",
            "me",
            _FG_PROMPTS[i % len(_FG_PROMPTS)],
        )

    return ScenarioDataset(
        scenario_id=ScenarioId.S6_MULTIMODAL_CHAT_RULES,
        title="S6 四模态高频流 + Chat 动态规则定制 (Multimodal & Dynamic Rules)",
        description=(
            "融合 IM/邮件/日历 + 设备遥测 + 语音转写 + 智能眼镜视觉四模态高噪流，"
            "流中通过 Chat 自然语言动态静默 `#marketing-bot` 并重点关注 `访客敲门`，同时验证 urgency=5 安全护栏与隐私本地化。"
        ),
        events=b.build(),
        chat_rule_hooks=chat_rule_hooks,
    )


def build_s7_adversarial_hard_cases(seed: int = 707) -> ScenarioDataset:
    """S7: Adversarial hard-case stress test exposing genuine lexical/pragmatic failure modes.

    Intentionally includes zero-lexical-overlap colloquial urgents (motivating 2B-Lite
    neural L1) and sarcastic / past-tense hard negatives (motivating real LLM temporal
    and pragmatic reasoning) for honest Failure Case Analysis (Track 5.1 Deliverable 3).
    """
    rng = random.Random(seed)
    b = _EventBuilder("s7")
    b.add_focus(0, "idle", "Start idle")
    b.add_focus(15_000, "deep_work", "Entered deep_work")
    b.add_focus(165_000, "idle", "Returned to idle")

    # Ambient noise (42 events)
    for idx in range(42):
        ts = 2_000 + idx * 3_800 + rng.randint(0, 200)
        b.add(
            ts,
            EventSource.IM_GROUP,
            "#dev-watercooler",
            f"member-{idx % 4}",
            _NOISE_LINES[idx % len(_NOISE_LINES)] if idx % 2 == 0 else _CASUAL_LINES[idx % len(_CASUAL_LINES)],
            gt_action="silent_log",
        )

    # 1. Explicit true urgent anchors (2) -> lexical L0/L1 catches cleanly
    b.add(
        30_000,
        EventSource.IM_GROUP,
        "#ops-alerts",
        "oncall-bot",
        "【紧急】核心鉴权服务 auth-gw 证书过期导致全线 401 报错，请立刻热修复",
        gt_action="interrupt",
        extra_meta={"urgent": True, "adversarial_category": "explicit_anchor"},
    )
    b.add(
        130_000,
        EventSource.EMAIL,
        "work-inbox",
        "sre-lead@company.local",
        "checkout-api 线上数据库主节点连接池耗尽，5xx 报错持续上升，需立即回滚",
        gt_action="interrupt",
        extra_meta={"adversarial_category": "explicit_anchor"},
    )

    # 2. Zero-lexical-overlap paraphrased subtle urgents (3) -> honest FN stress test for lexical L1!
    b.add(
        52_000,
        EventSource.IM_GROUP,
        "#backend-dev",
        "ops-zhao",
        "结算通道那边突然大面积卡单，好几笔大客户的款项全悬在半空动不了",
        gt_action="interrupt",
        extra_meta={"adversarial_category": "paraphrase_zero_overlap"},
    )
    b.add(
        84_000,
        EventSource.IM_GROUP,
        "#project-room",
        "assistant-wu",
        "刚刚老板在电梯口说三点半那场大客户终审提前十分钟开，让你现在拎着电脑去大会议室",
        gt_action="interrupt",
        extra_meta={"adversarial_category": "paraphrase_colloquial_schedule"},
    )
    b.add(
        112_000,
        EventSource.AUDIO_VOICE,
        "mic-lab",
        "audio_asr",
        "语音转写：哎呀机房那台主控盒灯全变红了，屏幕一直黑着没反应",
        gt_action="interrupt",
        privacy_sensitive=True,
        extra_meta={"adversarial_category": "paraphrase_multimodal_voice"},
    )

    # 3. Sarcastic & past-tense hard negatives (2) -> honest FP stress test for rule/keyword triage!
    b.add(
        68_000,
        EventSource.IM_GROUP,
        "#dev-watercooler",
        "joke-wang",
        "刚才看老王演示那个模拟崩盘动画，感觉比真线上故障报错还刺激，哈哈哈哈",
        gt_action="silent_log",
        extra_meta={"adversarial_category": "sarcastic_false_alarm"},
    )
    b.add(
        146_000,
        EventSource.EMAIL,
        "wiki-digest",
        "docs-bot@company.local",
        "复盘文档归档：上个月支付接口超时连接池耗尽那次生产故障，经验教训已整理完毕供查阅",
        gt_action="silent_log",
        extra_meta={"adversarial_category": "historical_past_tense"},
    )

    # 4. Routine work deferral + Foreground P0 queries (2)
    b.add(
        98_000,
        EventSource.EMAIL,
        "work-inbox",
        "pm@company.local",
        "下周迭代评审议程已发，请明天前审阅 approval。",
        gt_action="defer_digest",
    )
    for i, fg_ts in enumerate((76_000, 140_000)):
        b.add(
            fg_ts,
            EventSource.FOREGROUND_CHAT,
            "foreground",
            "me",
            _FG_PROMPTS[i % len(_FG_PROMPTS)],
        )

    return ScenarioDataset(
        scenario_id=ScenarioId.S7_ADVERSARIAL_HARD_CASES,
        title="S7 对抗性边界与失败案例集 (Adversarial Hard Cases & Failure Analysis)",
        description=(
            "专门构造零词法重叠口语化急事（检验词法 L1 召回边界与 2B-Lite 神经向量动机）及"
            "反讽/历史复盘硬负例（检验关键词误报与真实 LLM 语用时态推理价值），用于诚实 Failure Case Analysis。"
        ),
        events=b.build(),
    )


def build_scenario(scenario_id: ScenarioId, *, seed: int | None = None) -> ScenarioDataset:
    """Build a single deterministic BreezeBench-v1/v2 scenario by ID."""
    if scenario_id == ScenarioId.S1_BURST_NOISE:
        return build_s1_burst_noise(seed=101 if seed is None else seed)
    if scenario_id == ScenarioId.S2_CROSS_SOURCE:
        return build_s2_cross_source(seed=202 if seed is None else seed)
    if scenario_id == ScenarioId.S3_PREEMPTION:
        return build_s3_preemption(seed=303 if seed is None else seed)
    if scenario_id == ScenarioId.S4_FOCUS_ETIQUETTE:
        return build_s4_focus_etiquette(seed=404 if seed is None else seed)
    if scenario_id == ScenarioId.S5_FEEDBACK_ADAPTATION:
        return build_s5_feedback_adaptation(seed=505 if seed is None else seed)
    if scenario_id == ScenarioId.S6_MULTIMODAL_CHAT_RULES:
        return build_s6_multimodal_chat_rules(seed=606 if seed is None else seed)
    if scenario_id == ScenarioId.S7_ADVERSARIAL_HARD_CASES:
        return build_s7_adversarial_hard_cases(seed=707 if seed is None else seed)
    raise ValueError(f"Unsupported scenario_id: {scenario_id}")


def build_all_scenarios(
    scenario_ids: tuple[ScenarioId, ...] = DEFAULT_SCENARIOS,
) -> list[ScenarioDataset]:
    """Build all requested BreezeBench-v1/v2 scenarios in canonical order."""
    return [build_scenario(sid) for sid in scenario_ids]


def save_scenario_jsonl(dataset: ScenarioDataset, output_dir: str | Path) -> Path:
    """Export one scenario's RawEvent trace as JSONL plus optional feedback/chat-rule sidecar."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = out_dir / f"{dataset.scenario_id.value}.jsonl"
    lines = [ev.model_dump_json() for ev in dataset.events]
    trace_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if dataset.feedback_hooks or dataset.chat_rule_hooks:
        fb_path = out_dir / f"{dataset.scenario_id.value}.feedback.json"
        payload: dict[str, object] = {
            "scenario_id": dataset.scenario_id.value,
            "title": dataset.title,
            "description": dataset.description,
            "feedback_hooks": dataset.feedback_hooks,
        }
        if dataset.chat_rule_hooks:
            payload["chat_rule_hooks"] = {
                str(ts): cmds for ts, cmds in sorted(dataset.chat_rule_hooks.items())
            }
        fb_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return trace_path


def save_breezebench_suite(
    output_dir: str | Path,
    *,
    scenarios: list[ScenarioDataset] | None = None,
) -> list[Path]:
    """Export all BreezeBench-v1/v2 scenario traces to `output_dir`."""
    items = scenarios if scenarios is not None else build_all_scenarios()
    return [save_scenario_jsonl(ds, output_dir) for ds in items]


__all__ = [
    "FeedbackKind",
    "ScenarioDataset",
    "build_all_scenarios",
    "build_s1_burst_noise",
    "build_s2_cross_source",
    "build_s3_preemption",
    "build_s4_focus_etiquette",
    "build_s5_feedback_adaptation",
    "build_s6_multimodal_chat_rules",
    "build_s7_adversarial_hard_cases",
    "build_scenario",
    "save_breezebench_suite",
    "save_scenario_jsonl",
]
