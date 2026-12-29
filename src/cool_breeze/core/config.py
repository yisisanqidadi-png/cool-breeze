"""Unified YAML configuration loader for Cool Breeze live AI PC & replay modes.

Parses all sections of `configs/local_ai_pc_225h.yaml` and `configs/replay_sim.yaml`
so live daemon (`cool-breeze run`) and `local_live` dashboard consume real provider,
memory, focus, L0/L1/L2, scheduler, and adapter settings instead of silently discarding
live YAML keys.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from cool_breeze.adapters.audio_voice import AudioVoiceConfig
from cool_breeze.adapters.camera_vision import CameraVisionConfig
from cool_breeze.adapters.system_telemetry import SystemTelemetryConfig
from cool_breeze.adapters.webhook_ingress import WebhookAdapterConfig
from cool_breeze.adapters.win_focus import FocusAdapterConfig
from cool_breeze.adapters.workspace_watch import WorkspaceWatchConfig
from cool_breeze.core.runtime import ReplayConfig
from cool_breeze.core.schemas import FocusState
from cool_breeze.funnel.l0_coalescer import L0Config
from cool_breeze.funnel.l1_scorer import L1Config
from cool_breeze.funnel.l2_decider import L2Config
from cool_breeze.memory.preference import PreferenceConfig
from cool_breeze.memory.working_memory import WorkingMemoryConfig
from cool_breeze.scheduler.preemptive_pool import SchedulerConfig


class ProviderConfigSection(BaseModel):
    """Unified provider settings supporting both `openai_compat` live and `sim` modes."""

    model_config = ConfigDict(extra="ignore")

    kind: Literal["openai_compat", "sim"] = "openai_compat"
    base_url: str = "http://127.0.0.1:8080/v1"
    model: str = "Qwen3-4B-Instruct-2507-Q4_K_M"
    api_key: str = "local-no-key"
    timeout_sec: float = Field(default=120.0, gt=0.0)
    stream_include_usage: bool = True
    trust_env: bool | None = None
    # Deterministic simulator parameters (used when kind == "sim" or --sim)
    name: str = "sim-arc130t-qwen3-4b"
    ttft_ms: float = Field(default=378.0, ge=0.0)
    prefill_tokens_per_sec: float = Field(default=350.0, gt=0.0)
    decode_tokens_per_sec: float = Field(default=21.6, gt=0.0)
    bg_output_tokens: int = Field(default=64, ge=1)
    fg_output_tokens: int = Field(default=48, ge=1)


class MemoryConfigSection(BaseModel):
    """Persistence, working-memory window, and preference settings."""

    model_config = ConfigDict(extra="ignore")

    db_path: str = "data/breeze_memory.db"
    wal_mode: bool = True
    working_memory: WorkingMemoryConfig = Field(default_factory=WorkingMemoryConfig)
    preference: PreferenceConfig = Field(default_factory=PreferenceConfig)


class FocusConfigSection(BaseModel):
    """Initial focus state and etiquette defaults."""

    model_config = ConfigDict(extra="ignore")

    initial_state: FocusState = FocusState.IDLE
    defer_urgencies_during_focus: list[int] = Field(default_factory=lambda: [3, 4])
    always_interrupt_urgency: int = Field(default=5, ge=1, le=5)


class WindowsFocusSection(BaseModel):
    model_config = ConfigDict(extra="ignore")

    enabled: bool = True
    config: FocusAdapterConfig = Field(default_factory=FocusAdapterConfig)


class WorkspaceWatchSection(BaseModel):
    model_config = ConfigDict(extra="ignore")

    enabled: bool = True
    config: WorkspaceWatchConfig = Field(default_factory=WorkspaceWatchConfig)


class LocalWebhookSection(BaseModel):
    model_config = ConfigDict(extra="ignore")

    enabled: bool = False
    config: WebhookAdapterConfig = Field(default_factory=WebhookAdapterConfig)


class DeviceTelemetrySection(BaseModel):
    model_config = ConfigDict(extra="ignore")

    enabled: bool = False
    config: SystemTelemetryConfig = Field(default_factory=SystemTelemetryConfig)


class AudioVoiceSection(BaseModel):
    model_config = ConfigDict(extra="ignore")

    enabled: bool = False
    asr_backend: str = "acoustic_only"
    config: AudioVoiceConfig = Field(default_factory=AudioVoiceConfig)


class CameraVisionSection(BaseModel):
    model_config = ConfigDict(extra="ignore")

    enabled: bool = False
    camera_index: int = Field(default=0, ge=0)
    poll_interval_ms: int = Field(default=300, ge=50, le=10_000)
    config: CameraVisionConfig = Field(default_factory=CameraVisionConfig)


class RecorderSection(BaseModel):
    model_config = ConfigDict(extra="ignore")

    enabled: bool = False
    output_dir: Path = Field(default=Path("data/captures"))
    anonymize: bool = True
    rotate_daily: bool = True


class AdaptersConfigSection(BaseModel):
    """Read-only host/multimodal adapter toggles & per-adapter parameters."""

    model_config = ConfigDict(extra="ignore")

    windows_focus: WindowsFocusSection = Field(default_factory=WindowsFocusSection)
    workspace_watch: WorkspaceWatchSection = Field(default_factory=WorkspaceWatchSection)
    local_webhook: LocalWebhookSection = Field(default_factory=LocalWebhookSection)
    device_telemetry: DeviceTelemetrySection = Field(default_factory=DeviceTelemetrySection)
    audio_voice: AudioVoiceSection = Field(default_factory=AudioVoiceSection)
    camera_vision: CameraVisionSection = Field(default_factory=CameraVisionSection)
    recorder: RecorderSection = Field(default_factory=RecorderSection)


class LiveConfig(BaseModel):
    """Full parsed Cool Breeze configuration (compatible with both live & replay YAML)."""

    model_config = ConfigDict(extra="ignore")

    mode: Literal["live", "replay"] = "live"
    l0: L0Config = Field(default_factory=L0Config)
    l1: L1Config = Field(default_factory=L1Config)
    l1_device: str = "cpu_or_npu"
    l1_embedding_model: str | None = None
    l2: L2Config = Field(default_factory=L2Config)
    l2_model: str | None = None
    scheduler: SchedulerConfig = Field(default_factory=SchedulerConfig)
    provider: ProviderConfigSection = Field(default_factory=ProviderConfigSection)
    memory: MemoryConfigSection = Field(default_factory=MemoryConfigSection)
    focus: FocusConfigSection = Field(default_factory=FocusConfigSection)
    adapters: AdaptersConfigSection = Field(default_factory=AdaptersConfigSection)
    replay_dataset: Path | None = None
    source_path: Path | None = None

    def to_replay_config(self) -> ReplayConfig:
        """Project into `ReplayConfig` for deterministic replay & dashboard compatibility."""
        return ReplayConfig(
            l0=self.l0.model_copy(deep=True),
            l1=self.l1.model_copy(deep=True),
            l2=self.l2.model_copy(deep=True),
            scheduler=self.scheduler.model_copy(deep=True),
            working_memory=self.memory.working_memory.model_copy(deep=True),
            preference=self.memory.preference.model_copy(deep=True),
            provider_name=self.provider.name,
            ttft_ms=self.provider.ttft_ms,
            prefill_tokens_per_sec=self.provider.prefill_tokens_per_sec,
            decode_tokens_per_sec=self.provider.decode_tokens_per_sec,
            bg_output_tokens=self.provider.bg_output_tokens,
            fg_output_tokens=self.provider.fg_output_tokens,
        )


def _sub_dict(raw: dict[str, Any], key: str) -> dict[str, Any]:
    val = raw.get(key)
    return dict(val) if isinstance(val, dict) else {}


def _filter_fields(raw: dict[str, Any], model_cls: type[BaseModel]) -> dict[str, Any]:
    return {k: v for k, v in raw.items() if k in model_cls.model_fields}


def resolve_default_config_path(
    repo_root: Path,
    *,
    mode: Literal["live", "replay"] = "live",
) -> Path | None:
    """Locate the default YAML profile if present on disk (returns `None` outside repo)."""
    filename = "local_ai_pc_225h.yaml" if mode == "live" else "replay_sim.yaml"
    candidate = repo_root / "configs" / filename
    return candidate if candidate.is_file() else None


def load_live_config(path: str | Path) -> LiveConfig:
    """Load and validate all sections of a Cool Breeze live or replay YAML config file."""
    cfg_path = Path(path)
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Cool Breeze config must be a YAML mapping: {cfg_path}")

    raw_mode = str(raw.get("mode", "live")).strip().lower()
    mode: Literal["live", "replay"] = "replay" if raw_mode == "replay" else "live"

    l0_raw = _sub_dict(raw, "l0")
    l1_raw = _sub_dict(raw, "l1")
    l2_raw = _sub_dict(raw, "l2")
    sched_raw = _sub_dict(raw, "scheduler")
    prov_raw = _sub_dict(raw, "provider")
    mem_raw = _sub_dict(raw, "memory")
    focus_raw = _sub_dict(raw, "focus")
    adapters_raw = _sub_dict(raw, "adapters")
    replay_raw = _sub_dict(raw, "replay")

    # Provider section: harmonize `l2.model` fallback if `provider.model` omitted.
    if "model" not in prov_raw and isinstance(l2_raw.get("model"), str):
        prov_raw["model"] = l2_raw["model"]
    if "kind" not in prov_raw and mode == "replay":
        prov_raw["kind"] = "sim"
    provider_sec = ProviderConfigSection.model_validate(prov_raw)

    memory_sec = MemoryConfigSection(
        db_path=str(mem_raw.get("db_path", "data/breeze_memory.db")),
        wal_mode=mem_raw.get("wal_mode", True),
        working_memory=WorkingMemoryConfig.model_validate(
            _filter_fields(mem_raw, WorkingMemoryConfig)
        ),
        preference=PreferenceConfig.model_validate(
            {
                **_filter_fields(mem_raw, PreferenceConfig),
                **_filter_fields(focus_raw, PreferenceConfig),
            }
        ),
    )

    focus_sec = FocusConfigSection.model_validate(focus_raw)

    # Parse every adapter subsection via Pydantic boolean validation (so YAML string
    # values like "false" / "0" never become truthy via Python `bool(...)`).
    wf_raw = _sub_dict(adapters_raw, "windows_focus")
    ws_raw = _sub_dict(adapters_raw, "workspace_watch")
    wh_raw = _sub_dict(adapters_raw, "local_webhook")
    tel_raw = _sub_dict(adapters_raw, "device_telemetry")
    aud_raw = _sub_dict(adapters_raw, "audio_voice")
    cam_raw = _sub_dict(adapters_raw, "camera_vision")
    rec_raw = _sub_dict(adapters_raw, "recorder")

    ws_paths_raw = ws_raw.get("paths")
    ws_cfg_dict = _filter_fields(ws_raw, WorkspaceWatchConfig)
    if isinstance(ws_paths_raw, list):
        ws_cfg_dict["paths"] = [Path(str(p)) for p in ws_paths_raw]
    ws_excl_raw = ws_raw.get("exclude_paths")
    if isinstance(ws_excl_raw, list):
        ws_cfg_dict["exclude_paths"] = [Path(str(p)) for p in ws_excl_raw]

    adapters_sec = AdaptersConfigSection(
        windows_focus=WindowsFocusSection.model_validate(
            {
                **({"enabled": wf_raw["enabled"]} if "enabled" in wf_raw else {}),
                "config": _filter_fields(wf_raw, FocusAdapterConfig),
            }
        ),
        workspace_watch=WorkspaceWatchSection.model_validate(
            {
                **({"enabled": ws_raw["enabled"]} if "enabled" in ws_raw else {}),
                "config": ws_cfg_dict,
            }
        ),
        local_webhook=LocalWebhookSection.model_validate(
            {
                **({"enabled": wh_raw["enabled"]} if "enabled" in wh_raw else {}),
                "config": _filter_fields(wh_raw, WebhookAdapterConfig),
            }
        ),
        device_telemetry=DeviceTelemetrySection.model_validate(
            {
                **({"enabled": tel_raw["enabled"]} if "enabled" in tel_raw else {}),
                "config": _filter_fields(tel_raw, SystemTelemetryConfig),
            }
        ),
        audio_voice=AudioVoiceSection.model_validate(
            {
                **({"enabled": aud_raw["enabled"]} if "enabled" in aud_raw else {}),
                **({"asr_backend": aud_raw["asr_backend"]} if "asr_backend" in aud_raw else {}),
                "config": _filter_fields(aud_raw, AudioVoiceConfig),
            }
        ),
        camera_vision=CameraVisionSection.model_validate(
            {
                **({"enabled": cam_raw["enabled"]} if "enabled" in cam_raw else {}),
                **({"camera_index": cam_raw["camera_index"]} if "camera_index" in cam_raw else {}),
                **(
                    {"poll_interval_ms": cam_raw["poll_interval_ms"]}
                    if "poll_interval_ms" in cam_raw
                    else {}
                ),
                "config": _filter_fields(cam_raw, CameraVisionConfig),
            }
        ),
        recorder=RecorderSection.model_validate(
            {
                k: rec_raw[k]
                for k in ("enabled", "output_dir", "anonymize", "rotate_daily")
                if k in rec_raw
            }
        ),
    )

    dataset_path: Path | None = None
    dataset_rel = replay_raw.get("dataset")
    if isinstance(dataset_rel, str) and dataset_rel.strip():
        candidate = Path(dataset_rel)
        if not candidate.is_absolute():
            repo_candidate = cfg_path.resolve().parent.parent / candidate
            dataset_path = repo_candidate if repo_candidate.exists() else candidate
        else:
            dataset_path = candidate

    return LiveConfig(
        mode=mode,
        l0=L0Config.model_validate(l0_raw),
        l1=L1Config.model_validate(l1_raw),
        l1_device=str(l1_raw.get("device", "cpu_or_npu")),
        l1_embedding_model=(
            str(l1_raw["embedding_model"])
            if l1_raw.get("embedding_model") is not None
            else None
        ),
        l2=L2Config.model_validate(l2_raw),
        l2_model=str(l2_raw["model"]) if l2_raw.get("model") is not None else None,
        scheduler=SchedulerConfig.model_validate(sched_raw),
        provider=provider_sec,
        memory=memory_sec,
        focus=focus_sec,
        adapters=adapters_sec,
        replay_dataset=dataset_path,
        source_path=cfg_path.resolve(),
    )


__all__ = [
    "AdaptersConfigSection",
    "AudioVoiceSection",
    "CameraVisionSection",
    "DeviceTelemetrySection",
    "FocusConfigSection",
    "LiveConfig",
    "LocalWebhookSection",
    "MemoryConfigSection",
    "ProviderConfigSection",
    "RecorderSection",
    "WindowsFocusSection",
    "WorkspaceWatchSection",
    "load_live_config",
    "resolve_default_config_path",
]
