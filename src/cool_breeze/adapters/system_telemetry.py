"""Host-device high-frequency system telemetry adapter with zero-token deadband gating.

Monitors CPU load, RAM utilization, available memory, and battery/AC status on the
PA host machine (Intel Core Ultra / Windows or Linux) using `psutil` when installed
or zero-dependency OS-native probes (`ctypes` Win32 `GetSystemTimes` /
`GlobalMemoryStatusEx` / `GetSystemPowerStatus`, or Linux `/proc/*`).

High-frequency calm samples are dropped internally via deadband + sustained-breach
hysteresis so steady operation burns 0 LLM tokens, while real thermal/memory/battery
anomalies fast-track cleanly into `EventBus` as `EventSource.DEVICE_TELEMETRY`.
"""

from __future__ import annotations

import asyncio
import contextlib
import ctypes
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from cool_breeze.adapters.base import BasePollingAdapter
from cool_breeze.core.bus import EventBus
from cool_breeze.core.clock import Clock
from cool_breeze.core.schemas import EventSource, RawEvent


@dataclass(frozen=True, slots=True)
class TelemetrySnapshot:
    """Single point-in-time host hardware telemetry reading."""

    cpu_percent: float
    ram_percent: float
    ram_available_mb: int
    battery_percent: float | None = None
    ac_plugged: bool | None = None
    process_count: int | None = None
    backend: str = "win32_ctypes"


@runtime_checkable
class TelemetryProbe(Protocol):
    """Pluggable host telemetry reader (real OS probe or deterministic test double)."""

    @property
    def backend_name(self) -> str: ...

    def sample(self) -> TelemetrySnapshot: ...


class SystemTelemetryConfig(BaseModel):
    """Deadband, sustained-breach, and cooldown settings for `SystemTelemetryAdapter`."""

    poll_interval_ms: int = Field(default=1000, ge=100, le=60_000)
    channel_id: str = "system-telemetry"
    sender: str = "telemetry_probe"
    cpu_warn_percent: float = Field(default=82.0, ge=10.0, le=100.0)
    cpu_crit_percent: float = Field(default=92.0, ge=10.0, le=100.0)
    ram_warn_percent: float = Field(default=82.0, ge=10.0, le=100.0)
    ram_crit_percent: float = Field(default=90.0, ge=10.0, le=100.0)
    battery_warn_percent: float = Field(default=25.0, ge=1.0, le=99.0)
    battery_crit_percent: float = Field(default=15.0, ge=1.0, le=99.0)
    hysteresis_margin: float = Field(default=5.0, ge=1.0, le=25.0)
    sustained_polls_for_cpu: int = Field(default=2, ge=1, le=20)
    alert_cooldown_ms: int = Field(default=60_000, ge=1_000)
    emit_recovery_events: bool = True


@dataclass(slots=True)
class TelemetryAdapterStats:
    """Zero-token deadband compression counters for `SystemTelemetryAdapter`."""

    samples_polled: int = 0
    samples_dropped_deadband: int = 0
    alerts_emitted: int = 0
    recoveries_emitted: int = 0


# ---------------------------------------------------------------------------
# OS-native zero-dependency telemetry probes (`psutil` optional fast-path)
# ---------------------------------------------------------------------------


class _FILETIME(ctypes.Structure):
    _fields_ = [("dwLowDateTime", ctypes.c_uint32), ("dwHighDateTime", ctypes.c_uint32)]


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_uint32),
        ("dwMemoryLoad", ctypes.c_uint32),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


class _SYSTEM_POWER_STATUS(ctypes.Structure):
    _fields_ = [
        ("ACLineStatus", ctypes.c_ubyte),
        ("BatteryFlag", ctypes.c_ubyte),
        ("BatteryLifePercent", ctypes.c_ubyte),
        ("SystemStatusFlag", ctypes.c_ubyte),
        ("BatteryLifeTime", ctypes.c_uint32),
        ("BatteryFullLifeTime", ctypes.c_uint32),
    ]


def _ft_to_int(ft: _FILETIME) -> int:
    return (int(ft.dwHighDateTime) << 32) | int(ft.dwLowDateTime)


class NativeTelemetryProbe:
    """Host telemetry probe using `psutil` if installed, else stdlib Win32/procfs."""

    def __init__(self) -> None:
        self._psutil: Any = None
        with contextlib.suppress(ImportError):
            import psutil

            self._psutil = psutil
            # Prime psutil non-blocking cpu_percent window once.
            self._psutil.cpu_percent(interval=None)
        self._prev_cpu_totals: tuple[int, int] | None = None

    @property
    def backend_name(self) -> str:
        if self._psutil is not None:
            return "psutil"
        if sys.platform == "win32":
            return "win32_ctypes"
        return "procfs"

    def _sample_win32(self) -> TelemetrySnapshot:
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        idle_ft, kernel_ft, user_ft = _FILETIME(), _FILETIME(), _FILETIME()
        cpu_pct = 0.0
        if kernel32.GetSystemTimes(
            ctypes.byref(idle_ft), ctypes.byref(kernel_ft), ctypes.byref(user_ft)
        ):
            idle = _ft_to_int(idle_ft)
            total = _ft_to_int(kernel_ft) + _ft_to_int(user_ft)
            if self._prev_cpu_totals is not None:
                prev_idle, prev_total = self._prev_cpu_totals
                d_total = max(1, total - prev_total)
                d_idle = max(0, idle - prev_idle)
                cpu_pct = max(0.0, min(100.0, (1.0 - d_idle / d_total) * 100.0))
            self._prev_cpu_totals = (idle, total)

        mem = _MEMORYSTATUSEX()
        mem.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        ram_pct = 0.0
        avail_mb = 0
        if kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
            ram_pct = float(mem.dwMemoryLoad)
            avail_mb = int(mem.ullAvailPhys // (1024 * 1024))

        pwr = _SYSTEM_POWER_STATUS()
        batt_pct: float | None = None
        ac_plugged: bool | None = None
        if kernel32.GetSystemPowerStatus(ctypes.byref(pwr)):
            if pwr.ACLineStatus in (0, 1):
                ac_plugged = pwr.ACLineStatus == 1
            if pwr.BatteryLifePercent <= 100 and (pwr.BatteryFlag & 128) == 0:
                batt_pct = float(pwr.BatteryLifePercent)

        return TelemetrySnapshot(
            cpu_percent=round(cpu_pct, 1),
            ram_percent=round(ram_pct, 1),
            ram_available_mb=avail_mb,
            battery_percent=batt_pct,
            ac_plugged=ac_plugged,
            backend="win32_ctypes",
        )

    def _sample_procfs(self) -> TelemetrySnapshot:
        cpu_pct = 0.0
        stat_path = Path("/proc/stat")
        if stat_path.exists():
            first = stat_path.read_text(encoding="utf-8", errors="ignore").splitlines()[0].split()
            if len(first) >= 5 and first[0] == "cpu":
                nums = [int(x) for x in first[1:8]]
                idle = nums[3] + (nums[4] if len(nums) > 4 else 0)
                total = sum(nums)
                if self._prev_cpu_totals is not None:
                    prev_idle, prev_total = self._prev_cpu_totals
                    d_total = max(1, total - prev_total)
                    d_idle = max(0, idle - prev_idle)
                    cpu_pct = max(0.0, min(100.0, (1.0 - d_idle / d_total) * 100.0))
                self._prev_cpu_totals = (idle, total)

        ram_pct = 0.0
        avail_mb = 0
        meminfo = Path("/proc/meminfo")
        if meminfo.exists():
            vals: dict[str, int] = {}
            for ln in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = ln.split(":")
                if len(parts) == 2:
                    num = parts[1].strip().split()[0]
                    if num.isdigit():
                        vals[parts[0].strip()] = int(num)
            total_kb = vals.get("MemTotal", 0)
            avail_kb = vals.get("MemAvailable", vals.get("MemFree", 0))
            if total_kb > 0:
                ram_pct = round((1.0 - avail_kb / total_kb) * 100.0, 1)
                avail_mb = avail_kb // 1024

        return TelemetrySnapshot(
            cpu_percent=round(cpu_pct, 1),
            ram_percent=ram_pct,
            ram_available_mb=avail_mb,
            backend="procfs",
        )

    def sample(self) -> TelemetrySnapshot:
        if self._psutil is not None:
            cpu_pct = float(self._psutil.cpu_percent(interval=None))
            vm = self._psutil.virtual_memory()
            batt = None
            with contextlib.suppress(Exception):
                batt = self._psutil.sensors_battery()
            proc_n = None
            with contextlib.suppress(Exception):
                proc_n = len(self._psutil.pids())
            return TelemetrySnapshot(
                cpu_percent=round(cpu_pct, 1),
                ram_percent=round(float(vm.percent), 1),
                ram_available_mb=int(vm.available // (1024 * 1024)),
                battery_percent=round(float(batt.percent), 1) if batt is not None else None,
                ac_plugged=bool(batt.power_plugged) if batt is not None else None,
                process_count=proc_n,
                backend="psutil",
            )
        if sys.platform == "win32":
            return self._sample_win32()
        return self._sample_procfs()


class SystemTelemetryAdapter(BasePollingAdapter):
    """High-frequency host-PC telemetry adapter with zero-token deadband suppression."""

    def __init__(
        self,
        config: SystemTelemetryConfig | None = None,
        *,
        probe: TelemetryProbe | None = None,
        clock: Clock | None = None,
        name: str = "system_telemetry",
    ) -> None:
        super().__init__(name=name, source=EventSource.DEVICE_TELEMETRY, clock=clock)
        self._config = config or SystemTelemetryConfig()
        self._probe: TelemetryProbe = probe or NativeTelemetryProbe()
        self._telemetry_stats = TelemetryAdapterStats()
        self._cpu_high_streak = 0
        # Track active alert levels per metric: "ok" | "warn" | "crit"
        self._metric_state: dict[str, str] = {"cpu": "ok", "ram": "ok", "battery": "ok"}
        self._last_alert_ms: dict[str, int] = {}

    @property
    def telemetry_stats(self) -> TelemetryAdapterStats:
        return self._telemetry_stats

    def evaluate_snapshot(
        self, snap: TelemetrySnapshot, *, now_ms: int | None = None
    ) -> list[RawEvent]:
        """Synchronously evaluate one telemetry sample and return 0+ threshold-breach events."""
        self._telemetry_stats.samples_polled += 1
        ts = self._monotonic_now_ms() if now_ms is None else now_ms
        cfg = self._config
        events: list[RawEvent] = []

        # 1. CPU sustained high load
        if snap.cpu_percent >= cfg.cpu_warn_percent:
            self._cpu_high_streak += 1
        else:
            self._cpu_high_streak = 0

        cpu_breach = "ok"
        if self._cpu_high_streak >= cfg.sustained_polls_for_cpu:
            cpu_breach = "crit" if snap.cpu_percent >= cfg.cpu_crit_percent else "warn"
        cpu_level = cpu_breach
        if cpu_level == "ok" and self._metric_state["cpu"] != "ok" and snap.cpu_percent > (
            cfg.cpu_warn_percent - cfg.hysteresis_margin
        ):
            # Hold warn state only to prevent flapping recovery events (never re-alert below warn).
            cpu_level = "warn"
        events.extend(
            self._transition_metric("cpu", cpu_level, snap, ts, active_breach=(cpu_breach != "ok"))
        )

        # 2. RAM utilization
        ram_breach = "ok"
        if snap.ram_percent >= cfg.ram_crit_percent:
            ram_breach = "crit"
        elif snap.ram_percent >= cfg.ram_warn_percent:
            ram_breach = "warn"
        ram_level = ram_breach
        if ram_level == "ok" and self._metric_state["ram"] != "ok" and snap.ram_percent > (
            cfg.ram_warn_percent - cfg.hysteresis_margin
        ):
            # Downgrade from crit -> warn in hysteresis band; suppress recovery flap without re-alerting.
            ram_level = "warn"
        events.extend(
            self._transition_metric("ram", ram_level, snap, ts, active_breach=(ram_breach != "ok"))
        )

        # 3. Battery (only alert when unplugged and battery sensor is present)
        batt_level = "ok"
        if snap.battery_percent is not None and snap.ac_plugged is False:
            if snap.battery_percent <= cfg.battery_crit_percent:
                batt_level = "crit"
            elif snap.battery_percent <= cfg.battery_warn_percent:
                batt_level = "warn"
        events.extend(
            self._transition_metric(
                "battery", batt_level, snap, ts, active_breach=(batt_level != "ok")
            )
        )

        if not events:
            self._telemetry_stats.samples_dropped_deadband += 1
        return events

    def _transition_metric(
        self,
        metric: str,
        new_level: str,
        snap: TelemetrySnapshot,
        ts: int,
        *,
        active_breach: bool = True,
    ) -> list[RawEvent]:
        prev = self._metric_state[metric]
        severity = {"ok": 0, "warn": 1, "crit": 2}
        last_ms = self._last_alert_ms.get(metric)
        cooldown_ok = last_ms is None or (ts - last_ms) >= self._config.alert_cooldown_ms

        base_meta: dict[str, Any] = {
            "adapter": self._name,
            "modality": "host_device",
            "hardware_kind": "host_pc",
            "backend": snap.backend,
            "cpu_percent": snap.cpu_percent,
            "ram_percent": snap.ram_percent,
            "ram_available_mb": snap.ram_available_mb,
            "topic": f"telemetry:{metric}",
        }
        if snap.battery_percent is not None:
            base_meta["battery_percent"] = snap.battery_percent
        if snap.ac_plugged is not None:
            base_meta["ac_plugged"] = snap.ac_plugged
        if snap.process_count is not None:
            base_meta["process_count"] = snap.process_count

        # Only emit/refresh alerts when the current sample actively breaches warn/crit thresholds.
        if (
            active_breach
            and severity[new_level] > 0
            and (severity[new_level] > severity[prev] or cooldown_ok)
        ):
            self._metric_state[metric] = new_level
            self._last_alert_ms[metric] = ts
            self._telemetry_stats.alerts_emitted += 1
            is_crit = new_level == "crit"
            if metric == "ram":
                content = (
                    f"[本机遥测] 内存占用达到 {snap.ram_percent:.1f}%（剩余 {snap.ram_available_mb} MB），"
                    + ("存在 OOM 溢出风险，请立即释放显存或关闭高占用进程！" if is_crit else "接近预警水位，请注意资源负载。")
                )
            elif metric == "cpu":
                content = (
                    f"[本机遥测] CPU 持续高负载 {snap.cpu_percent:.1f}%（内存 {snap.ram_percent:.1f}%），"
                    + ("系统可能出现过热节流或推理卡顿，请立即排查！" if is_crit else "后台计算负载偏高。")
                )
            else:
                bp = snap.battery_percent or 0.0
                content = (
                    f"[本机遥测] 未接通电源且电量低于 {bp:.0f}%，"
                    + ("即将低电量关机，请立刻接通电源！" if is_crit else "请尽快准备充电器。")
                )
            meta = {
                **base_meta,
                "event_kind": "telemetry_alert",
                "urgent": is_crit,
            }
            return [
                RawEvent(
                    event_id=self._next_event_id("tel"),
                    timestamp_ms=ts,
                    source=EventSource.DEVICE_TELEMETRY,
                    channel_id=self._config.channel_id,
                    sender=self._config.sender,
                    content=content,
                    metadata=meta,
                )
            ]

        # Clean recovery back to OK
        if prev != "ok" and new_level == "ok":
            self._metric_state[metric] = "ok"
            if self._config.emit_recovery_events:
                self._telemetry_stats.recoveries_emitted += 1
                meta = {**base_meta, "event_kind": "telemetry_recovery"}
                return [
                    RawEvent(
                        event_id=self._next_event_id("tel"),
                        timestamp_ms=ts,
                        source=EventSource.DEVICE_TELEMETRY,
                        channel_id=self._config.channel_id,
                        sender=self._config.sender,
                        content=(
                            f"[本机遥测] {metric.upper()} 指标已恢复正常"
                            f"（CPU={snap.cpu_percent:.1f}%, RAM={snap.ram_percent:.1f}%），无需处理。"
                        ),
                        metadata=meta,
                    )
                ]
        return []

    async def start(self, bus: EventBus) -> None:
        if self._running:
            return
        self._bus = bus
        self._running = True
        self._task = asyncio.create_task(self._poll_loop(), name=f"cb-adapter-{self._name}")

    async def _poll_loop(self) -> None:
        interval_sec = self._config.poll_interval_ms / 1000.0
        while self._running:
            try:
                snap = await asyncio.to_thread(self._probe.sample)
                for ev in self.evaluate_snapshot(snap):
                    await self._publish(ev)
            except asyncio.CancelledError:
                raise
            except Exception:
                self._stats.errors += 1
            await self._clock.sleep(interval_sec)


__all__ = [
    "NativeTelemetryProbe",
    "SystemTelemetryAdapter",
    "SystemTelemetryConfig",
    "TelemetryAdapterStats",
    "TelemetryProbe",
    "TelemetrySnapshot",
]
