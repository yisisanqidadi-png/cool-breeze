"""Read-only local adapters, privacy redaction, and anonymized JSONL trace recorder."""

from cool_breeze.adapters.base import (
    AdapterManager,
    AdapterStats,
    BasePollingAdapter,
    ConsoleNotifierSink,
    EventSourceAdapter,
    NotifierSink,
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
    "AdapterManager",
    "AdapterStats",
    "AnonymizerConfig",
    "AnonymizerStats",
    "BasePollingAdapter",
    "ConsoleNotifierSink",
    "EventSourceAdapter",
    "FocusAdapterConfig",
    "FocusProbe",
    "ForegroundSnapshot",
    "LocalWebhookAdapter",
    "NotifierSink",
    "TraceAnonymizer",
    "TraceRecorder",
    "TraceRecorderConfig",
    "TraceRecorderStats",
    "WebhookAdapterConfig",
    "Win32FocusProbe",
    "WindowsFocusAdapter",
    "WorkspaceWatchAdapter",
    "WorkspaceWatchConfig",
    "classify_focus_snapshot",
    "rebase_trace_timestamps",
    "summarize_trace_file",
]
