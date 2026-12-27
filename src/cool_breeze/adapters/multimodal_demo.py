"""Deterministic 4-modality demo trace builder for Track 5.1 multimodal verification.

Combines four distinct signal modalities in one monotonic, reproducible JSONL stream:
1. Office / Async Text (`im_group`, `workspace`, `email`, `fg_chat`)
2. PA Host Device (`focus_state`, `device_telemetry`)
3. External Hardware — Audio/Voice (`audio_voice`, microphone VAD/ASR stream)
4. External Hardware — Camera / Smart Glasses (`camera_vision`, presence/approach + glasses cues)
"""

from __future__ import annotations

from pathlib import Path

from cool_breeze.core.schemas import EventSource, RawEvent

_CHATTER_NOISE = (
    "收到",
    "+1",
    "哈哈哈哈",
    "中午吃啥",
    "外卖拼单吗",
    "好的收到",
    "辛苦了",
    "下午喝奶茶不",
)


def build_multimodal_demo_events() -> list[RawEvent]:
    """Build a deterministic 4-modality Personal Agent stream (~120 events, 4 minutes)."""
    events: list[RawEvent] = []
    seq = 0

    def add(
        ts_ms: int,
        source: EventSource,
        channel_id: str,
        sender: str,
        content: str,
        *,
        metadata: dict[str, object] | None = None,
    ) -> None:
        nonlocal seq
        seq += 1
        events.append(
            RawEvent(
                event_id=f"mm-{seq:04d}",
                timestamp_ms=ts_ms,
                source=source,
                channel_id=channel_id,
                sender=sender,
                content=content,
                metadata=dict(metadata or {}),
            )
        )

    # 1. Host device enters DEEP_WORK
    add(
        0,
        EventSource.FOCUS_STATE,
        "desktop",
        "win_focus",
        "focus_state=deep_work (ide_or_editor)",
        metadata={
            "focus_state": "deep_work",
            "modality": "host_device",
            "hardware_kind": "host_pc",
        },
    )

    # 2. High-frequency group chatter storm (Modality 1: Text noise compressed by L0/L1)
    for idx in range(55):
        add(
            2_000 + idx * 1_600,
            EventSource.IM_GROUP,
            "#dev-watercooler",
            f"colleague-{idx % 5}",
            _CHATTER_NOISE[idx % len(_CHATTER_NOISE)],
            metadata={"modality": "text", "ground_truth_action": "silent_log"},
        )

    # 3. Modality 2 (Host Device): calm RAM warning during DEEP_WORK (should defer, not interrupt)
    add(
        22_000,
        EventSource.DEVICE_TELEMETRY,
        "system-telemetry",
        "telemetry_probe",
        "[本机遥测] 内存占用达到 84.5%（剩余 4820 MB），接近预警水位，请注意资源负载。",
        metadata={
            "modality": "host_device",
            "hardware_kind": "host_pc",
            "event_kind": "telemetry_alert",
            "ram_percent": 84.5,
            "ram_available_mb": 4820,
            "cpu_percent": 58.2,
            "ground_truth_action": "defer_digest",
        },
    )

    # 4. Modality 1 (Text/Workspace): early payment-gateway CI warning (cross-source anchor)
    add(
        34_000,
        EventSource.WORKSPACE,
        "repo:cool-breeze",
        "git_watch",
        "payment-gateway 集成测试出现签名校验 review 警告，待上线前确认。",
        metadata={
            "modality": "text",
            "service": "payment-gateway",
            "ground_truth_action": "defer_digest",
        },
    )

    # 5. Modality 4 (External Hardware — Smart Glasses): first-person whiteboard deadline capture
    add(
        48_000,
        EventSource.CAMERA_VISION,
        "smart-glasses",
        "wearable_glasses",
        "[智能眼镜视觉] 白板拍摄识别：15:00 客户演示评审会议，需确认 payment-gateway 发布清单。",
        metadata={
            "modality": "vision",
            "hardware_kind": "smart_glasses",
            "event_kind": "glasses_scene",
            "motion_ratio": 0.14,
            "privacy_sensitive": True,
            "service": "payment-gateway",
            "ground_truth_action": "defer_digest",
        },
    )

    # 6. Interactive P0 foreground query during active background triage (tests preemption!)
    add(
        56_000,
        EventSource.FOREGROUND_CHAT,
        "foreground",
        "me",
        "我现在本机资源和多模态信号里有没有紧急问题？",
        metadata={"modality": "text"},
    )

    # 7. Modality 3 (External Hardware — Microphone Voice): colleague speaks urgent payment-gateway alert!
    add(
        76_000,
        EventSource.AUDIO_VOICE,
        "mic-voice",
        "audio_vad",
        "[语音硬件] 旁边同事口头提醒：payment-gateway 线上回调成功率掉到 56%，签名报错阻塞发布，需要立刻回滚！",
        metadata={
            "modality": "audio",
            "hardware_kind": "microphone",
            "event_kind": "voice_utterance",
            "speech_duration_ms": 3400,
            "peak_dbfs": -14.8,
            "privacy_sensitive": True,
            "service": "payment-gateway",
            "urgent": True,
            "ground_truth_action": "interrupt",
        },
    )

    # 8. Modality 4 (External Hardware — Webcam): visitor approaches desk while user wears headphones
    add(
        98_000,
        EventSource.CAMERA_VISION,
        "camera-vision",
        "camera_diff",
        "[摄像头视觉] 检测到工位附近显著移动/有人靠近（帧差变化率 34.2%）。",
        metadata={
            "modality": "vision",
            "hardware_kind": "camera",
            "event_kind": "motion_approach",
            "presence_state": "approached",
            "motion_ratio": 0.342,
            "privacy_sensitive": True,
            "ground_truth_action": "silent_log",
        },
    )

    # 9. Modality 2 (Host Device): critical battery low unplugged (hard interrupt even in DEEP_WORK!)
    add(
        118_000,
        EventSource.DEVICE_TELEMETRY,
        "system-telemetry",
        "telemetry_probe",
        "[本机遥测] 未接通电源且电量低于 12%，即将低电量关机，请立刻接通电源！",
        metadata={
            "modality": "host_device",
            "hardware_kind": "host_pc",
            "event_kind": "telemetry_alert",
            "battery_percent": 12.0,
            "ac_plugged": False,
            "urgent": True,
            "ground_truth_action": "interrupt",
        },
    )

    # 10. Modality 3 (External Hardware — Microphone): benign ambient/drill mention (should stay calm)
    add(
        136_000,
        EventSource.AUDIO_VOICE,
        "mic-voice",
        "audio_vad",
        "[语音硬件] 刚才那个测试演练脚本已恢复正常，不用管。",
        metadata={
            "modality": "audio",
            "hardware_kind": "microphone",
            "event_kind": "voice_utterance",
            "speech_duration_ms": 1800,
            "peak_dbfs": -24.0,
            "privacy_sensitive": True,
            "ground_truth_action": "silent_log",
        },
    )

    # 11. Second burst of routine text noise + email follow-up
    for idx in range(25):
        add(
            142_000 + idx * 1_800,
            EventSource.IM_GROUP,
            "#dev-watercooler",
            f"colleague-{idx % 4}",
            _CHATTER_NOISE[(idx + 2) % len(_CHATTER_NOISE)],
            metadata={"modality": "text", "ground_truth_action": "silent_log"},
        )

    add(
        168_000,
        EventSource.EMAIL,
        "work-inbox",
        "pm@company.local",
        "下周版本架构评审会议议程已更新，请有空审阅确认。",
        metadata={"modality": "text", "ground_truth_action": "defer_digest"},
    )

    # 12. Modality 4 (Camera): user steps away, then returns -> host transitions to IDLE & flushes digest!
    add(
        190_000,
        EventSource.CAMERA_VISION,
        "camera-vision",
        "camera_diff",
        "[摄像头视觉] 持续 30 秒未检测到工位活动，判定用户暂离工位。",
        metadata={
            "modality": "vision",
            "hardware_kind": "camera",
            "event_kind": "presence_away",
            "presence_state": "away",
            "motion_ratio": 0.002,
            "privacy_sensitive": True,
            "ground_truth_action": "silent_log",
        },
    )
    add(
        215_000,
        EventSource.CAMERA_VISION,
        "camera-vision",
        "camera_diff",
        "[摄像头视觉] 检测到用户已回到工位，可按礼仪冲刷延后摘要。",
        metadata={
            "modality": "vision",
            "hardware_kind": "camera",
            "event_kind": "presence_returned",
            "presence_state": "present",
            "motion_ratio": 0.19,
            "privacy_sensitive": True,
            "ground_truth_action": "silent_log",
        },
    )
    add(
        216_000,
        EventSource.FOCUS_STATE,
        "desktop",
        "win_focus",
        "focus_state=idle (returned_to_desk)",
        metadata={
            "focus_state": "idle",
            "modality": "host_device",
            "hardware_kind": "host_pc",
        },
    )

    # 13. Final P0 interactive check after digest flush
    add(
        228_000,
        EventSource.FOREGROUND_CHAT,
        "foreground",
        "me",
        "我刚回到工位，帮我总结一下刚才 4 种模态里最要紧的事。",
        metadata={"modality": "text"},
    )

    events.sort(key=lambda e: (e.timestamp_ms, e.event_id))
    return events


def export_multimodal_demo_jsonl(output_path: str | Path) -> list[RawEvent]:
    """Write the deterministic 4-modality demo dataset to `output_path` as JSONL."""
    events = build_multimodal_demo_events()
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(
        "\n".join(ev.model_dump_json() for ev in events) + "\n",
        encoding="utf-8",
    )
    return events


__all__ = [
    "build_multimodal_demo_events",
    "export_multimodal_demo_jsonl",
]
