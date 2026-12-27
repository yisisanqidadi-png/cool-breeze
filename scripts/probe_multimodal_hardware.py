"""Read-only hardware & dependency probe for Cool Breeze Step 2 multimodal adapters.

Checks:
1. Live host-device telemetry (`NativeTelemetryProbe`: zero-dep Win32 ctypes / psutil / procfs).
2. Optional `[multimodal]` and `[asr]` Python packages (`psutil`, `numpy`, `sounddevice`,
   `opencv-python-headless`, `faster-whisper`).
3. Live microphone & webcam enumeration when optional packages are installed (zero A/V saved).
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cool_breeze.adapters.system_telemetry import NativeTelemetryProbe  # noqa: E402
from cool_breeze.funnel.neural_backend import probe_npu_capabilities  # noqa: E402


def main() -> None:
    packages = {
        pkg: bool(importlib.util.find_spec(pkg))
        for pkg in ("psutil", "numpy", "sounddevice", "cv2", "faster_whisper", "onnxruntime", "openvino")
    }

    # Two samples 250ms apart so OS CPU delta is populated accurately
    probe = NativeTelemetryProbe()
    _ = probe.sample()
    time.sleep(0.25)
    snap = probe.sample()

    audio_devices: list[str] = []
    if packages["sounddevice"]:
        try:
            import sounddevice as sd

            for idx, dev in enumerate(sd.query_devices()):
                if int(dev.get("max_input_channels", 0)) > 0:
                    audio_devices.append(f"[{idx}] {dev['name']} (in={dev['max_input_channels']})")
        except Exception as exc:
            audio_devices.append(f"error: {exc}")

    camera_indices: list[int] = []
    if packages["cv2"]:
        try:
            import cv2

            for idx in range(3):
                cap = cv2.VideoCapture(idx)
                try:
                    if cap.isOpened():
                        camera_indices.append(idx)
                finally:
                    cap.release()
        except Exception:
            pass

    report: dict[str, Any] = {
        "platform": sys.platform,
        "telemetry": {
            "backend": snap.backend,
            "cpu_percent": snap.cpu_percent,
            "ram_percent": snap.ram_percent,
            "ram_available_mb": snap.ram_available_mb,
            "battery_percent": snap.battery_percent,
            "ac_plugged": snap.ac_plugged,
        },
        "optional_packages": packages,
        "neural_l1_probe": probe_npu_capabilities(),
        "microphone_inputs": audio_devices,
        "camera_indices_opened": camera_indices,
        "install_hint": (
            "pip install -e \".[multimodal,neural]\"  # (+ ,asr for CPU faster-whisper)"
        ),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
