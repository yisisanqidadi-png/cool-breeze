"""Read-only Windows foreground focus-state adapter (zero third-party deps).

Uses standard library `ctypes` calls against Win32 `user32.dll` and `kernel32.dll`
to observe only the foreground process name, OS idle duration, and in-memory
meeting keyword detection. Raw window titles are NEVER persisted by default and
no desktop IM clients are ever hooked or scraped.
"""

from __future__ import annotations

import asyncio
import os
import re
import sys
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, Field

from cool_breeze.adapters.base import BasePollingAdapter
from cool_breeze.core.bus import EventBus
from cool_breeze.core.clock import Clock
from cool_breeze.core.schemas import EventSource, FocusState, RawEvent

# Normalized lowercase executable names by attention category
_DEEP_WORK_APPS: frozenset[str] = frozenset(
    {
        "code.exe",
        "code - insiders.exe",
        "antigravity.exe",
        "cursor.exe",
        "windsurf.exe",
        "pycharm64.exe",
        "idea64.exe",
        "clion64.exe",
        "goland64.exe",
        "webstorm64.exe",
        "rider64.exe",
        "devenv.exe",
        "sublime_text.exe",
        "notepad++.exe",
        "nvim.exe",
        "vim.exe",
        "windowsterminal.exe",
        "wt.exe",
        "pwsh.exe",
        "powershell.exe",
        "cmd.exe",
        "mintty.exe",
        "obsidian.exe",
        "typora.exe",
        "winword.exe",
        "excel.exe",
        "powerpnt.exe",
        "wps.exe",
        "blender.exe",
        "figma.exe",
        "photoshop.exe",
        "matlab.exe",
        "rstudio.exe",
    }
)

_MEETING_APPS: frozenset[str] = frozenset(
    {
        "zoom.exe",
        "wemeetapp.exe",
        "teams.exe",
        "ms-teams.exe",
        "webex.exe",
        "ciscocollabhost.exe",
        "voovmeeting.exe",
        "obs64.exe",
    }
)

_COMMUNICATION_APPS: frozenset[str] = frozenset(
    {
        "qq.exe",
        "wechat.exe",
        "weixin.exe",
        "tim.exe",
        "feishu.exe",
        "lark.exe",
        "dingtalk.exe",
        "slack.exe",
        "discord.exe",
        "telegram.exe",
        "outlook.exe",
        "olk.exe",
        "thunderbird.exe",
        "foxmail.exe",
    }
)

_BROWSER_APPS: frozenset[str] = frozenset(
    {
        "chrome.exe",
        "msedge.exe",
        "firefox.exe",
        "brave.exe",
        "opera.exe",
        "vivaldi.exe",
        "arc.exe",
    }
)

_LOCKSCREEN_APPS: frozenset[str] = frozenset(
    {
        "lockapp.exe",
        "logonui.exe",
        "searchhost.exe",
    }
)

_MEETING_TITLE_RE = re.compile(
    r"(?i)(?:\b(?:zoom\s+meeting|google\s+meet|microsoft\s+teams|webex\s+meeting|huddle|call\s+in\s+progress)\b"
    r"|腾讯会议|飞书会议|钉钉会议|视频会议|语音通话|正在共享屏幕)"
)

_SENSITIVE_TITLE_OR_APP_RE = re.compile(
    r"(?i)(?:1password|keepass|bitwarden|enpass|alipay|网银|银行|薪资|工资条|财务|税务)"
)


@dataclass(frozen=True, slots=True)
class ForegroundSnapshot:
    """Single read-only snapshot of desktop foreground activity."""

    process_name: str
    window_title: str = ""
    idle_ms: int = 0


@runtime_checkable
class FocusProbe(Protocol):
    """Pluggable probe returning the current desktop `ForegroundSnapshot`."""

    def sample(self) -> ForegroundSnapshot:
        """Read current foreground process name, title (in-memory only), and idle duration."""


class Win32FocusProbe:
    """Pure-stdlib Windows `ctypes` read-only foreground & idle-time probe."""

    def __init__(self, *, inspect_window_title_in_memory: bool = True) -> None:
        self._inspect_title = inspect_window_title_in_memory
        self._initialized = False
        self._available = False
        self._user32 = None
        self._kernel32 = None
        self._last_input_cls = None
        self._setup_win32()

    @property
    def available(self) -> bool:
        return self._available

    def _setup_win32(self) -> None:
        if self._initialized:
            return
        self._initialized = True
        if sys.platform != "win32":
            return

        import ctypes
        from ctypes import wintypes

        class _LASTINPUTINFO(ctypes.Structure):
            _fields_ = [
                ("cbSize", wintypes.UINT),
                ("dwTime", wintypes.DWORD),
            ]

        user32 = ctypes.WinDLL("user32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

        user32.GetForegroundWindow.argtypes = []
        user32.GetForegroundWindow.restype = wintypes.HWND

        user32.GetWindowThreadProcessId.argtypes = [
            wintypes.HWND,
            ctypes.POINTER(wintypes.DWORD),
        ]
        user32.GetWindowThreadProcessId.restype = wintypes.DWORD

        user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
        user32.GetWindowTextLengthW.restype = ctypes.c_int

        user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        user32.GetWindowTextW.restype = ctypes.c_int

        user32.GetLastInputInfo.argtypes = [ctypes.POINTER(_LASTINPUTINFO)]
        user32.GetLastInputInfo.restype = wintypes.BOOL

        kernel32.GetTickCount.argtypes = []
        kernel32.GetTickCount.restype = wintypes.DWORD

        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.OpenProcess.restype = wintypes.HANDLE

        kernel32.QueryFullProcessImageNameW.argtypes = [
            wintypes.HANDLE,
            wintypes.DWORD,
            wintypes.LPWSTR,
            ctypes.POINTER(wintypes.DWORD),
        ]
        kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL

        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL

        self._user32 = user32
        self._kernel32 = kernel32
        self._last_input_cls = _LASTINPUTINFO
        self._available = True

    def _read_idle_ms(self) -> int:
        if not self._available or self._user32 is None or self._kernel32 is None:
            return 0
        import ctypes

        info = self._last_input_cls()
        info.cbSize = ctypes.sizeof(info)
        if not self._user32.GetLastInputInfo(ctypes.byref(info)):
            return 0
        now_tick = int(self._kernel32.GetTickCount())
        # Unsigned 32-bit difference handles 49.7-day GetTickCount wraparound safely.
        return int((now_tick - int(info.dwTime)) & 0xFFFFFFFF)

    def _read_process_name(self, pid: int) -> str:
        if pid <= 0 or not self._available or self._kernel32 is None:
            return "unknown"
        import ctypes
        from ctypes import wintypes

        process_query_limited = 0x1000
        handle = self._kernel32.OpenProcess(process_query_limited, False, pid)
        if not handle:
            return "unknown"
        try:
            buf_len = wintypes.DWORD(1024)
            buf = ctypes.create_unicode_buffer(buf_len.value)
            if self._kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(buf_len)):
                return os.path.basename(buf.value) or "unknown"
            return "unknown"
        finally:
            self._kernel32.CloseHandle(handle)

    def _read_window_title(self, hwnd: object) -> str:
        if not self._inspect_title or not hwnd or not self._available or self._user32 is None:
            return ""
        import ctypes

        length = int(self._user32.GetWindowTextLengthW(hwnd))
        if length <= 0:
            return ""
        buf = ctypes.create_unicode_buffer(min(length, 512) + 1)
        self._user32.GetWindowTextW(hwnd, buf, len(buf))
        return buf.value

    def sample(self) -> ForegroundSnapshot:
        if not self._available or self._user32 is None:
            return ForegroundSnapshot(process_name="unsupported_os", window_title="", idle_ms=0)
        import ctypes
        from ctypes import wintypes

        idle_ms = self._read_idle_ms()
        hwnd = self._user32.GetForegroundWindow()
        if not hwnd:
            return ForegroundSnapshot(process_name="desktop", window_title="", idle_ms=idle_ms)

        pid = wintypes.DWORD(0)
        self._user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        proc_name = self._read_process_name(int(pid.value))
        title = self._read_window_title(hwnd)
        return ForegroundSnapshot(process_name=proc_name, window_title=title, idle_ms=idle_ms)


class FocusAdapterConfig(BaseModel):
    """Configuration for `WindowsFocusAdapter`."""

    poll_interval_ms: int = Field(default=2_000, ge=100)
    idle_threshold_ms: int = Field(default=120_000, ge=5_000)
    debounce_polls: int = Field(default=2, ge=1)
    fast_enter_meeting: bool = True
    emit_initial_state: bool = True
    emit_category_changes: bool = False
    inspect_window_title_in_memory: bool = True
    extra_deep_work_apps: list[str] = Field(default_factory=list)
    extra_meeting_apps: list[str] = Field(default_factory=list)


def classify_focus_snapshot(
    snapshot: ForegroundSnapshot,
    *,
    config: FocusAdapterConfig | None = None,
) -> tuple[FocusState, str, bool]:
    """Classify `(FocusState, app_category, privacy_sensitive)` without retaining raw title."""
    cfg = config or FocusAdapterConfig()
    proc = snapshot.process_name.strip().lower()
    title = snapshot.window_title.strip()

    is_sensitive = bool(_SENSITIVE_TITLE_OR_APP_RE.search(proc)) or bool(
        title and _SENSITIVE_TITLE_OR_APP_RE.search(title)
    )

    extra_deep = {a.strip().lower() for a in cfg.extra_deep_work_apps if a.strip()}
    extra_meet = {a.strip().lower() for a in cfg.extra_meeting_apps if a.strip()}

    # 1. Active meeting apps or in-memory meeting window titles take priority over idle timer
    #    (users often listen in a meeting for >2 minutes without touching keyboard/mouse).
    if proc in _MEETING_APPS or proc in extra_meet:
        return FocusState.IN_MEETING, "meeting", is_sensitive
    if title and _MEETING_TITLE_RE.search(title):
        return FocusState.IN_MEETING, "meeting", is_sensitive

    # 2. User idle or OS lockscreen -> IDLE
    if snapshot.idle_ms >= cfg.idle_threshold_ms or proc in _LOCKSCREEN_APPS:
        return FocusState.IDLE, "idle_or_locked", is_sensitive
    if proc in ("desktop", "explorer.exe") and not title:
        return FocusState.IDLE, "desktop", is_sensitive

    # 3. Focused creative / coding / engineering tools -> DEEP_WORK
    if proc in _DEEP_WORK_APPS or proc in extra_deep:
        return FocusState.DEEP_WORK, "ide_or_editor", is_sensitive

    # 4. Communication & browser apps -> IDLE (interruptible) with category label
    if proc in _COMMUNICATION_APPS:
        return FocusState.IDLE, "communication", is_sensitive
    if proc in _BROWSER_APPS:
        return FocusState.IDLE, "browser", is_sensitive

    return FocusState.IDLE, "other", is_sensitive


class WindowsFocusAdapter(BasePollingAdapter):
    """Read-only Windows foreground focus-state adapter emitting `EventSource.FOCUS_STATE`."""

    def __init__(
        self,
        config: FocusAdapterConfig | None = None,
        *,
        probe: FocusProbe | None = None,
        clock: Clock | None = None,
        name: str = "windows_focus",
    ) -> None:
        super().__init__(name=name, source=EventSource.FOCUS_STATE, clock=clock)
        self._config = config or FocusAdapterConfig()
        self._probe: FocusProbe = probe or Win32FocusProbe(
            inspect_window_title_in_memory=self._config.inspect_window_title_in_memory
        )
        self._committed_state: FocusState | None = None
        self._committed_category: str | None = None
        self._pending_state: FocusState | None = None
        self._pending_streak: int = 0

    @property
    def config(self) -> FocusAdapterConfig:
        return self._config

    @property
    def current_state(self) -> FocusState | None:
        return self._committed_state

    async def poll_once(self) -> RawEvent | None:
        """Take one foreground sample, apply debounce hysteresis, and emit on state change."""
        try:
            snapshot = await asyncio.to_thread(self._probe.sample)
        except Exception:
            self._stats.errors += 1
            return None

        state, category, is_sensitive = classify_focus_snapshot(snapshot, config=self._config)
        safe_proc = snapshot.process_name.strip().lower() or "unknown"

        # Initial observation
        if self._committed_state is None:
            self._committed_state = state
            self._committed_category = category
            self._pending_state = None
            self._pending_streak = 0
            if not self._config.emit_initial_state:
                return None
            return await self._emit_focus_event(
                state=state,
                category=category,
                process_name=safe_proc,
                idle_ms=snapshot.idle_ms,
                privacy_sensitive=is_sensitive,
                debounced=False,
            )

        # No change in FocusState
        if state == self._committed_state:
            self._pending_state = None
            self._pending_streak = 0
            if self._config.emit_category_changes and category != self._committed_category:
                self._committed_category = category
                return await self._emit_focus_event(
                    state=state,
                    category=category,
                    process_name=safe_proc,
                    idle_ms=snapshot.idle_ms,
                    privacy_sensitive=is_sensitive,
                    debounced=False,
                )
            return None

        # Candidate FocusState transition: apply debounce hysteresis (fast-track IN_MEETING)
        required_polls = (
            1
            if (self._config.fast_enter_meeting and state == FocusState.IN_MEETING)
            else self._config.debounce_polls
        )
        if state == self._pending_state:
            self._pending_streak += 1
        else:
            self._pending_state = state
            self._pending_streak = 1

        if self._pending_streak < required_polls:
            return None

        self._committed_state = state
        self._committed_category = category
        self._pending_state = None
        self._pending_streak = 0
        return await self._emit_focus_event(
            state=state,
            category=category,
            process_name=safe_proc,
            idle_ms=snapshot.idle_ms,
            privacy_sensitive=is_sensitive,
            debounced=required_polls > 1,
        )

    async def _emit_focus_event(
        self,
        *,
        state: FocusState,
        category: str,
        process_name: str,
        idle_ms: int,
        privacy_sensitive: bool,
        debounced: bool,
    ) -> RawEvent:
        ts = self._monotonic_now_ms()
        # Raw window title is intentionally NEVER included in content or metadata.
        meta: dict[str, object] = {
            "focus_state": state.value,
            "app_category": category,
            "app_process": process_name,
            "idle_ms": max(0, int(idle_ms)),
            "debounced": debounced,
            "adapter": self._name,
        }
        if privacy_sensitive:
            meta["privacy_sensitive"] = True

        event = RawEvent(
            event_id=self._next_event_id("focus"),
            timestamp_ms=ts,
            source=EventSource.FOCUS_STATE,
            channel_id="desktop",
            sender="win_focus",
            content=f"focus_state={state.value} | category={category} | app={process_name}",
            metadata=meta,
        )
        await self._publish(event)
        return event

    async def start(self, bus: EventBus) -> None:
        if self._running:
            return
        self._bus = bus
        self._running = True
        self._task = asyncio.create_task(self._run_loop(), name=f"adapter-{self._name}")

    async def _run_loop(self) -> None:
        while self._running:
            await self.poll_once()
            if not self._running:
                break
            await self._clock.sleep(self._config.poll_interval_ms / 1000.0)


__all__ = [
    "FocusAdapterConfig",
    "FocusProbe",
    "ForegroundSnapshot",
    "Win32FocusProbe",
    "WindowsFocusAdapter",
    "classify_focus_snapshot",
]
