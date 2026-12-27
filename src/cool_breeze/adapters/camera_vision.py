"""External camera & smart-glasses vision adapter with pure-CPU frame-diff gating.

Performs zero-VRAM, pure-CPU static-frame suppression (dropping 98%+ unchanged frames
at 0 LLM tokens) and emits structured `EventSource.CAMERA_VISION` events ONLY on
meaningful presence transitions (`presence_away`, `presence_returned`), sudden approach
motion (`motion_approach`), or first-person smart-glasses scene cues (`glasses_scene`).

Privacy guarantee: raw image frames are processed strictly in RAM and NEVER persisted
to disk or attached to `RawEvent.metadata`; all emitted events default to
`privacy_sensitive=True` so cloud spillover can never leak visual telemetry.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from cool_breeze.adapters.base import BasePollingAdapter
from cool_breeze.core.bus import EventBus
from cool_breeze.core.clock import Clock
from cool_breeze.core.schemas import EventSource, RawEvent

HardwareVisionKind = Literal["camera", "smart_glasses"]


@dataclass(frozen=True, slots=True)
class VisionFrameSummary:
    """Compact privacy-safe metrics extracted from one visual frame (no raw pixels)."""

    timestamp_ms: int
    motion_ratio: float
    mean_luma: float = 128.0
    person_present: bool | None = None
    hardware_kind: HardwareVisionKind = "camera"
    # Optional structured scene cue from smart-glasses edge SDK or replay dataset
    glasses_caption: str = ""
    urgent_hint: bool = False


@runtime_checkable
class VisionFrameProbe(Protocol):
    """Pluggable visual frame summary provider (webcam OpenCV or smart-glasses replay)."""

    @property
    def backend_name(self) -> str: ...

    async def read_frame_summary(self) -> VisionFrameSummary | None: ...

    async def close(self) -> None: ...


class OpenCVCameraProbe:
    """Optional pure-CPU webcam frame-diff probe (`opencv-python-headless`, zero iGPU VRAM)."""

    def __init__(
        self,
        *,
        camera_index: int = 0,
        poll_interval_ms: int = 300,
        diff_pixel_threshold: int = 22,
        clock: Clock | None = None,
    ) -> None:
        self._camera_index = camera_index
        self._poll_interval_ms = poll_interval_ms
        self._diff_pixel_threshold = diff_pixel_threshold
        self._clock = clock
        self._cap: Any = None
        self._cv2: Any = None
        self._prev_gray: Any = None
        self._cap_lock = threading.Lock()

    @property
    def backend_name(self) -> str:
        return "opencv"

    def _open_blocking(self) -> None:
        if self._cap is not None:
            return
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError(
                "Live camera capture requires `[multimodal]` extra (`opencv-python-headless`)."
            ) from exc
        cap = cv2.VideoCapture(self._camera_index)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Unable to open camera index {self._camera_index}")
        self._cv2 = cv2
        self._cap = cap

    def _sample_blocking(self) -> VisionFrameSummary | None:
        with self._cap_lock:
            self._open_blocking()
            if self._cap is None:
                return None
            ok, frame = self._cap.read()
            if not ok or frame is None:
                return None
            cv2 = self._cv2
            small = cv2.resize(frame, (160, 120))
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            mean_luma = float(gray.mean())
            motion_ratio = 0.0
            if self._prev_gray is not None:
                diff = cv2.absdiff(self._prev_gray, gray)
                changed = int((diff > self._diff_pixel_threshold).sum())
                motion_ratio = changed / float(gray.size)
            self._prev_gray = gray
            ts = self._clock.now_ms() if self._clock is not None else 0
            # Covered/pitch-dark lens -> explicitly away (`False`); otherwise require real motion (>=5%).
            if mean_luma < 12.0:
                person_present: bool | None = False
            elif motion_ratio >= 0.05:
                person_present = True
            else:
                person_present = None
            return VisionFrameSummary(
                timestamp_ms=ts,
                motion_ratio=round(motion_ratio, 4),
                mean_luma=round(mean_luma, 1),
                person_present=person_present,
                hardware_kind="camera",
            )

    async def read_frame_summary(self) -> VisionFrameSummary | None:
        summary = await asyncio.to_thread(self._sample_blocking)
        if self._clock is not None and self._poll_interval_ms > 0:
            await self._clock.sleep(self._poll_interval_ms / 1000.0)
        return summary

    def _close_blocking(self) -> None:
        with self._cap_lock:
            cap = self._cap
            self._cap = None
            self._prev_gray = None
            if cap is not None:
                cap.release()

    async def close(self) -> None:
        await asyncio.to_thread(self._close_blocking)


class WearableGlassesReplayProbe:
    """Deterministic smart-glasses / camera replay probe for demos & automated tests."""

    def __init__(
        self,
        frames: Sequence[VisionFrameSummary],
        *,
        step_ms: int = 300,
        clock: Clock | None = None,
    ) -> None:
        self._frames = list(frames)
        self._step_ms = step_ms
        self._idx = 0
        self._clock = clock

    @property
    def backend_name(self) -> str:
        return "replay"

    async def read_frame_summary(self) -> VisionFrameSummary | None:
        if self._idx >= len(self._frames):
            return None
        item = self._frames[self._idx]
        self._idx += 1
        if self._clock is not None and self._step_ms > 0:
            await self._clock.sleep(self._step_ms / 1000.0)
        return item

    async def close(self) -> None:
        return None


class CameraVisionConfig(BaseModel):
    """Pure-CPU frame-diff, presence debounce, and anti-flap settings."""

    channel_id: str = "camera-vision"
    glasses_channel_id: str = "smart-glasses"
    sender: str = "camera_diff"
    glasses_sender: str = "wearable_glasses"
    motion_threshold: float = Field(default=0.08, ge=0.005, le=1.0)
    approach_threshold: float = Field(default=0.28, ge=0.05, le=1.0)
    away_debounce_ms: int = Field(default=30_000, ge=500)
    motion_cooldown_ms: int = Field(default=15_000, ge=500)
    privacy_sensitive: bool = True


@dataclass(slots=True)
class VisionAdapterStats:
    """Zero-token static-frame compression counters for `CameraVisionAdapter`."""

    frames_total: int = 0
    frames_dropped_static: int = 0
    events_emitted: int = 0


class CameraVisionAdapter(BasePollingAdapter):
    """Camera & smart-glasses adapter compressing static frames at 0 LLM tokens."""

    def __init__(
        self,
        config: CameraVisionConfig | None = None,
        *,
        probe: VisionFrameProbe | None = None,
        clock: Clock | None = None,
        name: str = "camera_vision",
    ) -> None:
        super().__init__(name=name, source=EventSource.CAMERA_VISION, clock=clock)
        self._config = config or CameraVisionConfig()
        self._probe: VisionFrameProbe = probe or OpenCVCameraProbe(clock=self._clock)
        self._vision_stats = VisionAdapterStats()

        self._presence_state: str = "present"
        self._last_motion_ms: int | None = None
        self._last_approach_emit_ms: int | None = None
        self._away_since_ms: int | None = None

    @property
    def vision_stats(self) -> VisionAdapterStats:
        return self._vision_stats

    def process_frame(self, frame: VisionFrameSummary) -> list[RawEvent]:
        """Synchronously evaluate one frame summary and emit 0+ high-value visual events."""
        self._vision_stats.frames_total += 1
        ts = frame.timestamp_ms if frame.timestamp_ms > 0 else self._monotonic_now_ms()
        cfg = self._config
        events: list[RawEvent] = []

        # 1. Explicit smart-glasses visual caption always emits as structured scene event
        if frame.glasses_caption.strip():
            self._vision_stats.events_emitted += 1
            meta: dict[str, Any] = {
                "adapter": self._name,
                "modality": "vision",
                "hardware_kind": "smart_glasses",
                "backend": self._probe.backend_name,
                "event_kind": "glasses_scene",
                "motion_ratio": round(frame.motion_ratio, 4),
                "mean_luma": round(frame.mean_luma, 1),
                "presence_state": self._presence_state,
                "privacy_sensitive": cfg.privacy_sensitive,
            }
            if frame.urgent_hint:
                meta["urgent"] = True
            events.append(
                RawEvent(
                    event_id=self._next_event_id("vis"),
                    timestamp_ms=ts,
                    source=EventSource.CAMERA_VISION,
                    channel_id=cfg.glasses_channel_id,
                    sender=cfg.glasses_sender,
                    content=f"[智能眼镜视觉] {frame.glasses_caption.strip()}",
                    metadata=meta,
                )
            )
            return events

        # 2. Presence & motion state machine for webcam frames
        has_motion = frame.motion_ratio >= cfg.motion_threshold
        explicitly_away = frame.person_present is False
        explicitly_present = frame.person_present is True or has_motion

        if explicitly_present:
            self._away_since_ms = None
            self._last_motion_ms = ts
            if self._presence_state == "away":
                self._presence_state = "present"
                self._vision_stats.events_emitted += 1
                events.append(
                    RawEvent(
                        event_id=self._next_event_id("vis"),
                        timestamp_ms=ts,
                        source=EventSource.CAMERA_VISION,
                        channel_id=cfg.channel_id,
                        sender=cfg.sender,
                        content="[摄像头视觉] 检测到用户已回到工位，可按礼仪冲刷延后摘要。",
                        metadata={
                            "adapter": self._name,
                            "modality": "vision",
                            "hardware_kind": frame.hardware_kind,
                            "backend": self._probe.backend_name,
                            "event_kind": "presence_returned",
                            "presence_state": "present",
                            "motion_ratio": round(frame.motion_ratio, 4),
                            "mean_luma": round(frame.mean_luma, 1),
                            "privacy_sensitive": cfg.privacy_sensitive,
                        },
                    )
                )
                return events

            # Sudden strong motion spike (e.g. visitor approaching desk while user wears headphones)
            if frame.motion_ratio >= cfg.approach_threshold:
                cooldown_ok = (
                    self._last_approach_emit_ms is None
                    or (ts - self._last_approach_emit_ms) >= cfg.motion_cooldown_ms
                )
                if cooldown_ok:
                    self._last_approach_emit_ms = ts
                    self._vision_stats.events_emitted += 1
                    events.append(
                        RawEvent(
                            event_id=self._next_event_id("vis"),
                            timestamp_ms=ts,
                            source=EventSource.CAMERA_VISION,
                            channel_id=cfg.channel_id,
                            sender=cfg.sender,
                            content=(
                                f"[摄像头视觉] 检测到工位附近显著移动/有人靠近"
                                f"（帧差变化率 {frame.motion_ratio * 100:.1f}%）。"
                            ),
                            metadata={
                                "adapter": self._name,
                                "modality": "vision",
                                "hardware_kind": frame.hardware_kind,
                                "backend": self._probe.backend_name,
                                "event_kind": "motion_approach",
                                "presence_state": "approached",
                                "motion_ratio": round(frame.motion_ratio, 4),
                                "mean_luma": round(frame.mean_luma, 1),
                                "privacy_sensitive": cfg.privacy_sensitive,
                            },
                        )
                    )
                    return events

            self._vision_stats.frames_dropped_static += 1
            return []

        # No motion or explicitly away -> check away debounce
        if self._presence_state != "away":
            if explicitly_away:
                if self._away_since_ms is None:
                    self._away_since_ms = ts
                away_elapsed = ts - self._away_since_ms
            else:
                if self._last_motion_ms is None:
                    self._last_motion_ms = ts
                away_elapsed = ts - self._last_motion_ms

            if away_elapsed >= cfg.away_debounce_ms:
                self._presence_state = "away"
                self._vision_stats.events_emitted += 1
                events.append(
                    RawEvent(
                        event_id=self._next_event_id("vis"),
                        timestamp_ms=ts,
                        source=EventSource.CAMERA_VISION,
                        channel_id=cfg.channel_id,
                        sender=cfg.sender,
                        content=(
                            f"[摄像头视觉] 持续 {away_elapsed // 1000} 秒未检测到工位活动，"
                            "判定用户暂离工位。"
                        ),
                        metadata={
                            "adapter": self._name,
                            "modality": "vision",
                            "hardware_kind": frame.hardware_kind,
                            "backend": self._probe.backend_name,
                            "event_kind": "presence_away",
                            "presence_state": "away",
                            "motion_ratio": round(frame.motion_ratio, 4),
                            "mean_luma": round(frame.mean_luma, 1),
                            "privacy_sensitive": cfg.privacy_sensitive,
                        },
                    )
                )
                return events

        self._vision_stats.frames_dropped_static += 1
        return []

    async def start(self, bus: EventBus) -> None:
        if self._running:
            return
        self._bus = bus
        self._running = True
        self._task = asyncio.create_task(self._capture_loop(), name=f"cb-adapter-{self._name}")

    async def _capture_loop(self) -> None:
        while self._running:
            try:
                frame = await self._probe.read_frame_summary()
                if frame is None:
                    if self._probe.backend_name == "replay":
                        break
                    await self._clock.sleep(0.25)
                    continue
                for ev in self.process_frame(frame):
                    await self._publish(ev)
            except asyncio.CancelledError:
                raise
            except Exception:
                self._stats.errors += 1
                await self._clock.sleep(0.25)

    async def stop(self) -> None:
        await super().stop()
        await self._probe.close()


__all__ = [
    "CameraVisionAdapter",
    "CameraVisionConfig",
    "HardwareVisionKind",
    "OpenCVCameraProbe",
    "VisionAdapterStats",
    "VisionFrameProbe",
    "VisionFrameSummary",
    "WearableGlassesReplayProbe",
]
