"""Dual-mode FastAPI + WebSocket real-time preemption Gantt & telemetry dashboard."""

from cool_breeze.web.app import create_app
from cool_breeze.web.controller import (
    DashboardConfig,
    DashboardController,
    DashboardMode,
    InjectPreset,
)

__all__ = [
    "DashboardConfig",
    "DashboardController",
    "DashboardMode",
    "InjectPreset",
    "create_app",
]
