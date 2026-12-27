"""External microphone / voice hardware adapter with pure-CPU zero-token VAD gating.

Processes high-frequency audio chunks (10–50Hz) with a lightweight pure-Python RMS
dBFS voice-activity gate (zero iGPU contention, zero raw PCM persisted). Silent and
ambient room-noise frames are dropped at 0 LLM tokens; only sustained speech bursts
reach optional CPU-only local ASR (`faster-whisper` INT8 on CPU) or acoustic summary,
and emit `EventSource.AUDIO_VOICE` events tagged `privacy_sensitive=True`.

Supports both real microphone capture (`SoundDeviceAudioProbe`, optional `[multimodal]`
extra) and deterministic offline replay (`ReplayAudioProbe`) for zero-GPU demos & CI.
"""

from __future__ import annotations

import asyncio
import math
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from cool_breeze.adapters.base import BasePollingAdapter
from cool_breeze.core.bus import EventBus
from cool_breeze.core.clock import Clock
from cool_breeze.core.schemas import EventSource, RawEvent


def compute_rms_dbfs(pcm_int16: bytes | Sequence[int]) -> float:
    """Compute RMS level in dBFS (`[-96.0, 0.0]`) from 16-bit signed mono PCM samples."""
    if isinstance(pcm_int16, (bytes, bytearray)):
        n = len(pcm_int16) // 2
        if n <= 0:
            return -96.0
        samples = struct.unpack(f"<{n}h", pcm_int16[: n * 2])
    else:
        samples = pcm_int16
        n = len(samples)
        if n <= 0:
            return -96.0
    mean_sq = sum(int(s) * int(s) for s in samples) / n
    if mean_sq <= 0.0:
        return -96.0
    rms = math.sqrt(mean_sq) / 32768.0
    return round(max(-96.0, min(0.0, 20.0 * math.log10(max(rms, 1e-6)))), 2)


@dataclass(frozen=True, slots=True)
class AudioChunk:
    """Single short audio frame (typically 100–250ms) delivered by an `AudioFrameProbe`."""

    timestamp_ms: int
    duration_ms: int
    rms_dbfs: float
    pcm_bytes: bytes = b""
    sample_rate: int = 16_000
    # Optional pre-transcribed text for hardware-ASR devices or deterministic replay probes
    transcript_hint: str = ""
    speaker_hint: str = ""
    urgent_hint: bool = False


@runtime_checkable
class AudioFrameProbe(Protocol):
    """Pluggable audio frame source (real mic or deterministic replay stream)."""

    @property
    def backend_name(self) -> str: ...

    async def read_chunk(self) -> AudioChunk | None: ...

    async def close(self) -> None: ...


@runtime_checkable
class AudioTranscriber(Protocol):
    """Pluggable CPU-only speech transcriber (never touches Arc iGPU VRAM)."""

    @property
    def name(self) -> str: ...

    def transcribe(
        self, pcm_bytes: bytes, *, sample_rate: int, duration_ms: int, peak_dbfs: float
    ) -> str: ...


class AcousticOnlyTranscriber:
    """Zero-dependency fallback describing sustained voice activity without external ASR weights."""

    @property
    def name(self) -> str:
        return "acoustic_only"

    def transcribe(
        self, pcm_bytes: bytes, *, sample_rate: int, duration_ms: int, peak_dbfs: float
    ) -> str:
        del pcm_bytes, sample_rate
        sec = duration_ms / 1000.0
        return f"检测到持续语音活动（时长 {sec:.1f}s，峰值 {peak_dbfs:.1f} dBFS）"


class FasterWhisperTranscriber:
    """Optional CPU-only INT8 `faster-whisper` transcriber (strictly isolated from iGPU)."""

    def __init__(self, model_size: str = "tiny", language: str = "zh") -> None:
        self._model_size = model_size
        self._language = language
        self._model: Any = None

    @property
    def name(self) -> str:
        return f"faster_whisper_cpu:{self._model_size}"

    def _ensure_loaded(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError(
                "faster-whisper is not installed; run `uv sync --extra multimodal --extra asr`"
            ) from exc
        # Strictly pin to CPU INT8 so Arc 130T single-slot LLM inference suffers zero contention.
        self._model = WhisperModel(self._model_size, device="cpu", compute_type="int8")
        return self._model

    def transcribe(
        self, pcm_bytes: bytes, *, sample_rate: int, duration_ms: int, peak_dbfs: float
    ) -> str:
        del sample_rate
        if not pcm_bytes:
            return AcousticOnlyTranscriber().transcribe(
                pcm_bytes, sample_rate=16_000, duration_ms=duration_ms, peak_dbfs=peak_dbfs
            )
        import numpy as np

        model = self._ensure_loaded()
        audio_f32 = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        segments, _ = model.transcribe(audio_f32, language=self._language, beam_size=1)
        text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
        return text or AcousticOnlyTranscriber().transcribe(
            pcm_bytes, sample_rate=16_000, duration_ms=duration_ms, peak_dbfs=peak_dbfs
        )


class SoundDeviceAudioProbe:
    """Optional live microphone capture using `sounddevice` (pure CPU, raw PCM kept in RAM only)."""

    def __init__(
        self,
        *,
        sample_rate: int = 16_000,
        chunk_ms: int = 200,
        device: int | str | None = None,
        clock: Clock | None = None,
    ) -> None:
        self._sample_rate = sample_rate
        self._chunk_ms = chunk_ms
        self._device = device
        self._clock = clock
        self._sd: Any = None
        self._np: Any = None

    @property
    def backend_name(self) -> str:
        return "sounddevice"

    def _ensure_deps(self) -> None:
        if self._sd is not None:
            return
        try:
            import numpy as np
            import sounddevice as sd
        except ImportError as exc:
            raise RuntimeError(
                "Live microphone capture requires `[multimodal]` extra (`sounddevice` + `numpy`)."
            ) from exc
        self._sd = sd
        self._np = np

    def _blocking_record(self) -> AudioChunk:
        self._ensure_deps()
        frames = max(160, int(self._sample_rate * self._chunk_ms / 1000))
        rec = self._sd.rec(
            frames,
            samplerate=self._sample_rate,
            channels=1,
            dtype="int16",
            device=self._device,
            blocking=True,
        )
        pcm_bytes = bytes(rec.tobytes())
        rms = compute_rms_dbfs(pcm_bytes)
        ts = self._clock.now_ms() if self._clock is not None else 0
        return AudioChunk(
            timestamp_ms=ts,
            duration_ms=self._chunk_ms,
            rms_dbfs=rms,
            pcm_bytes=pcm_bytes,
            sample_rate=self._sample_rate,
        )

    async def read_chunk(self) -> AudioChunk | None:
        return await asyncio.to_thread(self._blocking_record)

    async def close(self) -> None:
        return None


class ReplayAudioProbe:
    """Deterministic audio-chunk probe for reproducible demos and unit tests."""

    def __init__(self, chunks: Sequence[AudioChunk], *, clock: Clock | None = None) -> None:
        self._chunks = list(chunks)
        self._idx = 0
        self._clock = clock

    @property
    def backend_name(self) -> str:
        return "replay"

    async def read_chunk(self) -> AudioChunk | None:
        if self._idx >= len(self._chunks):
            return None
        chunk = self._chunks[self._idx]
        self._idx += 1
        if self._clock is not None and chunk.duration_ms > 0:
            await self._clock.sleep(chunk.duration_ms / 1000.0)
        return chunk

    async def close(self) -> None:
        return None


class AudioVoiceConfig(BaseModel):
    """Pure-CPU VAD & utterance grouping parameters for `AudioVoiceAdapter`."""

    channel_id: str = "mic-voice"
    sender: str = "audio_vad"
    sample_rate: int = Field(default=16_000, ge=8_000, le=48_000)
    vad_threshold_dbfs: float = Field(default=-32.0, ge=-90.0, le=-1.0)
    min_speech_ms: int = Field(default=600, ge=100, le=30_000)
    silence_hangover_ms: int = Field(default=800, ge=100, le=10_000)
    max_utterance_ms: int = Field(default=10_000, ge=1_000, le=60_000)
    meeting_speech_ms: int = Field(default=6_000, ge=1_000)
    privacy_sensitive: bool = True


@dataclass(slots=True)
class AudioAdapterStats:
    """Zero-token silence suppression counters for `AudioVoiceAdapter`."""

    frames_total: int = 0
    frames_dropped_silence: int = 0
    utterances_emitted: int = 0


class AudioVoiceAdapter(BasePollingAdapter):
    """External microphone/voice adapter filtering ambient silence at 0 LLM tokens."""

    def __init__(
        self,
        config: AudioVoiceConfig | None = None,
        *,
        probe: AudioFrameProbe | None = None,
        transcriber: AudioTranscriber | None = None,
        clock: Clock | None = None,
        name: str = "audio_voice",
    ) -> None:
        super().__init__(name=name, source=EventSource.AUDIO_VOICE, clock=clock)
        self._config = config or AudioVoiceConfig()
        self._probe: AudioFrameProbe = probe or SoundDeviceAudioProbe(
            sample_rate=self._config.sample_rate, clock=self._clock
        )
        self._transcriber: AudioTranscriber = transcriber or AcousticOnlyTranscriber()
        self._audio_stats = AudioAdapterStats()

        # Utterance buffer state (kept strictly in RAM; never written to disk)
        self._in_speech = False
        self._speech_ms = 0
        self._silence_ms = 0
        self._peak_dbfs = -96.0
        self._pcm_buf = bytearray()
        self._hints: list[str] = []
        self._urgent_flag = False
        self._speaker_hint = ""

    @property
    def audio_stats(self) -> AudioAdapterStats:
        return self._audio_stats

    def _reset_utterance(self) -> None:
        self._in_speech = False
        self._speech_ms = 0
        self._silence_ms = 0
        self._peak_dbfs = -96.0
        self._pcm_buf.clear()
        self._hints.clear()
        self._urgent_flag = False
        self._speaker_hint = ""

    def _finalize_utterance(self, ts_ms: int) -> RawEvent | None:
        if self._speech_ms < self._config.min_speech_ms:
            self._reset_utterance()
            return None

        speech_ms = self._speech_ms
        peak_dbfs = self._peak_dbfs
        urgent = self._urgent_flag
        speaker = self._speaker_hint or self._config.sender
        if self._hints:
            transcript = " ".join(self._hints).strip()
        else:
            transcript = self._transcriber.transcribe(
                bytes(self._pcm_buf),
                sample_rate=self._config.sample_rate,
                duration_ms=speech_ms,
                peak_dbfs=peak_dbfs,
            )
        self._reset_utterance()

        is_meeting_burst = speech_ms >= self._config.meeting_speech_ms and not urgent
        event_kind = "voice_meeting_detected" if is_meeting_burst else "voice_utterance"
        self._audio_stats.utterances_emitted += 1
        meta: dict[str, Any] = {
            "adapter": self._name,
            "modality": "audio",
            "hardware_kind": "microphone",
            "backend": self._probe.backend_name,
            "event_kind": event_kind,
            "speech_duration_ms": speech_ms,
            "peak_dbfs": round(peak_dbfs, 1),
            "privacy_sensitive": self._config.privacy_sensitive,
        }
        if urgent:
            meta["urgent"] = True

        return RawEvent(
            event_id=self._next_event_id("aud"),
            timestamp_ms=ts_ms,
            source=EventSource.AUDIO_VOICE,
            channel_id=self._config.channel_id,
            sender=speaker,
            content=f"[语音硬件] {transcript}",
            metadata=meta,
        )

    def process_chunk(self, chunk: AudioChunk) -> list[RawEvent]:
        """Synchronously feed one audio frame through the pure-CPU VAD gate."""
        self._audio_stats.frames_total += 1
        ts = chunk.timestamp_ms if chunk.timestamp_ms > 0 else self._monotonic_now_ms()
        is_voiced = chunk.rms_dbfs >= self._config.vad_threshold_dbfs or bool(
            chunk.transcript_hint.strip()
        )

        if is_voiced:
            self._in_speech = True
            self._silence_ms = 0
            self._speech_ms += chunk.duration_ms
            if chunk.rms_dbfs > self._peak_dbfs:
                self._peak_dbfs = chunk.rms_dbfs
            if chunk.pcm_bytes:
                self._pcm_buf.extend(chunk.pcm_bytes)
            if chunk.transcript_hint.strip():
                self._hints.append(chunk.transcript_hint.strip())
            if chunk.urgent_hint:
                self._urgent_flag = True
            if chunk.speaker_hint.strip():
                self._speaker_hint = chunk.speaker_hint.strip()

            if self._speech_ms >= self._config.max_utterance_ms:
                ev = self._finalize_utterance(ts)
                return [ev] if ev is not None else []
            return []

        # Silent / ambient frame
        self._audio_stats.frames_dropped_silence += 1
        if not self._in_speech:
            return []

        self._silence_ms += chunk.duration_ms
        if self._silence_ms >= self._config.silence_hangover_ms:
            ev = self._finalize_utterance(ts)
            return [ev] if ev is not None else []
        return []

    def flush(self, *, now_ms: int | None = None) -> list[RawEvent]:
        """Flush any buffered active speech segment on shutdown/end-of-stream."""
        if not self._in_speech:
            return []
        ts = self._monotonic_now_ms() if now_ms is None else now_ms
        ev = self._finalize_utterance(ts)
        return [ev] if ev is not None else []

    async def start(self, bus: EventBus) -> None:
        if self._running:
            return
        self._bus = bus
        self._running = True
        self._task = asyncio.create_task(self._capture_loop(), name=f"cb-adapter-{self._name}")

    async def _capture_loop(self) -> None:
        while self._running:
            try:
                chunk = await self._probe.read_chunk()
                if chunk is None:
                    flushed = await asyncio.to_thread(self.flush)
                    for ev in flushed:
                        await self._publish(ev)
                    break
                events = await asyncio.to_thread(self.process_chunk, chunk)
                for ev in events:
                    await self._publish(ev)
            except asyncio.CancelledError:
                raise
            except Exception:
                self._stats.errors += 1
                await self._clock.sleep(0.2)

    async def stop(self) -> None:
        await super().stop()
        await self._probe.close()


__all__ = [
    "AcousticOnlyTranscriber",
    "AudioAdapterStats",
    "AudioChunk",
    "AudioFrameProbe",
    "AudioTranscriber",
    "AudioVoiceAdapter",
    "AudioVoiceConfig",
    "FasterWhisperTranscriber",
    "ReplayAudioProbe",
    "SoundDeviceAudioProbe",
    "compute_rms_dbfs",
]
