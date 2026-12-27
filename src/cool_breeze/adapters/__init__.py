"""Read-only local adapters, privacy redaction, and anonymized JSONL trace recorder."""

from cool_breeze.adapters.audio_voice import (
    AcousticOnlyTranscriber,
    AudioAdapterStats,
    AudioChunk,
    AudioFrameProbe,
    AudioTranscriber,
    AudioVoiceAdapter,
    AudioVoiceConfig,
    FasterWhisperTranscriber,
    ReplayAudioProbe,
    SoundDeviceAudioProbe,
    compute_rms_dbfs,
)
from cool_breeze.adapters.base import (
    AdapterManager,
    AdapterStats,
    BasePollingAdapter,
    ConsoleNotifierSink,
    EventSourceAdapter,
    NotifierSink,
)
from cool_breeze.adapters.camera_vision import (
    CameraVisionAdapter,
    CameraVisionConfig,
    HardwareVisionKind,
    OpenCVCameraProbe,
    VisionAdapterStats,
    VisionFrameProbe,
    VisionFrameSummary,
    WearableGlassesReplayProbe,
)
from cool_breeze.adapters.multimodal_demo import (
    build_multimodal_demo_events,
    export_multimodal_demo_jsonl,
)
from cool_breeze.adapters.privacy import (
    AnonymizerConfig,
    AnonymizerStats,
    TraceAnonymizer,
)
from cool_breeze.adapters.recorder import (
    TraceRecorder,
    TraceRecorderConfig,
    TraceRecorderStats,
    rebase_trace_timestamps,
    summarize_trace_file,
)
from cool_breeze.adapters.system_telemetry import (
    NativeTelemetryProbe,
    SystemTelemetryAdapter,
    SystemTelemetryConfig,
    TelemetryAdapterStats,
    TelemetryProbe,
    TelemetrySnapshot,
)
from cool_breeze.adapters.webhook_ingress import (
    LocalWebhookAdapter,
    WebhookAdapterConfig,
)
from cool_breeze.adapters.win_focus import (
    FocusAdapterConfig,
    FocusProbe,
    ForegroundSnapshot,
    Win32FocusProbe,
    WindowsFocusAdapter,
    classify_focus_snapshot,
)
from cool_breeze.adapters.workspace_watch import (
    WorkspaceWatchAdapter,
    WorkspaceWatchConfig,
)

__all__ = [
    "AcousticOnlyTranscriber",
    "AdapterManager",
    "AdapterStats",
    "AnonymizerConfig",
    "AnonymizerStats",
    "AudioAdapterStats",
    "AudioChunk",
    "AudioFrameProbe",
    "AudioTranscriber",
    "AudioVoiceAdapter",
    "AudioVoiceConfig",
    "BasePollingAdapter",
    "CameraVisionAdapter",
    "CameraVisionConfig",
    "ConsoleNotifierSink",
    "EventSourceAdapter",
    "FasterWhisperTranscriber",
    "FocusAdapterConfig",
    "FocusProbe",
    "ForegroundSnapshot",
    "HardwareVisionKind",
    "LocalWebhookAdapter",
    "NativeTelemetryProbe",
    "NotifierSink",
    "OpenCVCameraProbe",
    "ReplayAudioProbe",
    "SoundDeviceAudioProbe",
    "SystemTelemetryAdapter",
    "SystemTelemetryConfig",
    "TelemetryAdapterStats",
    "TelemetryProbe",
    "TelemetrySnapshot",
    "TraceAnonymizer",
    "TraceRecorder",
    "TraceRecorderConfig",
    "TraceRecorderStats",
    "VisionAdapterStats",
    "VisionFrameProbe",
    "VisionFrameSummary",
    "WearableGlassesReplayProbe",
    "WebhookAdapterConfig",
    "Win32FocusProbe",
    "WindowsFocusAdapter",
    "WorkspaceWatchAdapter",
    "WorkspaceWatchConfig",
    "build_multimodal_demo_events",
    "classify_focus_snapshot",
    "compute_rms_dbfs",
    "export_multimodal_demo_jsonl",
    "rebase_trace_timestamps",
    "summarize_trace_file",
]
