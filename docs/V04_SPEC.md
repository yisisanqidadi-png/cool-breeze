# Cool Breeze v0.4 Specification & Acceptance Alignment (AIHT2027 Track 5.1)

> **Status**: Frozen Baseline for v0.4 Delivery | **Base Commit**: `main @ 501ae86` (`v0.3.0`)  
> **Target Track**: ModelScope AIHT2027 Track 5.1 — *低并发模型下的事件驱动 Personal Agent 框架与高频信号处理*  
> **Official Reference**: `https://yinchao-ms-aiht2027.ms.show/5.1.html`

---

## 1. Strategic Reconciliation: Prior `Q1–Q4` Plan vs. `v0.4` Spec

| Prior Milestone | Current Status on `main @ 501ae86` | Role in `v0.4` |
| :--- | :--- | :--- |
| **Q1 (`A+`)**: Close Sprint 2 (`BreezeBench-v1`) + Sprint 3 Step 1 (Watchdog + Win32 focus + anonymized JSONL recorder) | **Completed** (`233d675`, `a399e56`) | Serves as the verified regression floor; `S1`–`S5` datasets remain untouched for apples-to-apples longitudinal comparison. |
| **Q3 (`3A`)**: Pure-local `B3` primary + optional `B4 Hybrid Spillover` with `0` privacy leaks | **Completed** (`233d675`) | Extends cleanly to new multimodal sources: sensitive voice/camera/telemetry events inherit `privacy_sensitive=True` local-only pinning. |
| **Q4 (`4A`)**: Unified `web/` codebase for `local_live` (AI PC) + `demo_replay` (ModelScope Studio zero-GPU) | **Completed** (`6ef45e8`, `501ae86`) | Preserved strictly: all new multimodal & neural dependencies stay under optional extras (`[multimodal]`, `[neural]`) so CPU Studio container stays lightweight. |
| **Q2 (`2B-Lite`)**: Optional `[neural]` L1 backend (`OpenVINO NPU` → `ONNX CPU INT8` → lexical fallback) | **Scheduled in Step 3** | Upgraded with adversarial/synonym-shift hard cases so lexical vs. neural L1 shows genuine, non-saturated gain and honest failure analysis. |

---

## 2. Official Track 5.1 Hard Acceptance Matrix

| Requirement (`5.1.html`) | `v0.3.0` Gap | `v0.4` Target & Verification |
| :--- | :--- | :--- |
| **Customization (功能-定制化)**: User adjusts signal handling, filtering rules, and watched topics via natural-language Chat with immediate effect | Button feedback only (`useful`/`snooze`/`suppress`); P0 chat blind to live state | **Step 1**: P0 live context grounding + calm read-only persona + hybrid dual-track `RuleAction` engine (`Qwen3-4B` JSON + deterministic fallback), SQLite `dynamic_rules` persistence, immediate effect + undo receipt + `urgency=5` safety rail. |
| **Multimodal Demo (交付物-2)**: ≥ 3 distinct modalities, including ≥ 1 external hardware (voice/camera/glasses) and ≥ 1 host device signal (telemetry/screenshot/focus), reproducible replay + video | Pure text/app-state sources only | **Step 2**: 4 modalities (office text + host telemetry/focus + microphone voice VAD/optional CPU ASR + camera CPU frame-diff & glasses replay protocol), all supporting live capture + deterministic JSONL replay; raw A/V never persisted. |
| **Token Reduction ≥ 80% (效率-低成本)** & **Failure Case Analysis (交付物-3)** | `BreezeBench-v1` micro-pooled Token reduction `69.9%` (dragged down by `S3` at `3.8%`); all `F1=1.00`, no failure analysis | **Step 3**: Honest architectural efficiency (focus-aware extended L0 coalescing window + compact L2 memory/prompt budget) pushing unmodified `S1`–`S5` Token reduction to **`≥ 82%`**, plus `BreezeBench-v2` (`S6` multimodal+Chat customization, adversarial Failure Case Analysis, `2B-Lite` NPU/ONNX ablation, Arc 130T Sim-to-Real slice). |
| **Standalone Framework + Dual-Platform Open Source (交付物-1 & 同步开源)** | `cool-breeze` CLI only covers demo; ModelScope Studio pending; no 1-page Proposal | **Steps 4–5**: Unified `cool-breeze` CLI (`run`/`replay`/`bench`/`dashboard`/`record`), Linger/external-agent bridge guide, `recorder.py` summary fix, 1-page opening Proposal, ModelScope Studio + Dataset deployment & bidirectional GitHub ↔ ModelScope links. |

---

## 3. Step-by-Step Execution & Commit Discipline

Each step must end with `ruff check .`, full `pytest`, non-regression verification, and a clean local Git commit:

- **Step 0**: Freeze `docs/V04_SPEC.md` (this file).
- **Step 1**: P0 live grounding + calm read-only persona + hybrid natural-language dynamic rule engine (`dynamic_rules` SQLite persistence, L0/L1/Preference live hooks, REST/WS/UI undo & rule drawer, regression tests).
- **Step 2**: Backward-compatible `EventSource` extension + 4-modality dual-mode adapters (`device_telemetry`, `audio_voice`, `camera_vision`, `wearable_glasses` replay) under optional `[multimodal]` extra + privacy guardrails & tests.
- **Step 3**: Focus-aware adaptive L0 windowing + compact L2 prompt/memory budget (`S1`–`S5` Token reduction `≥ 80%` without modifying datasets) + `BreezeBench-v2` (`S6` multimodal/Chat, adversarial Failure Case Analysis, `2B-Lite` `[neural]` OpenVINO NPU / ONNX CPU INT8 ablation, Arc 130T real `Qwen3-4B` Sim-to-Real validation).
- **Step 4**: Unified `cool-breeze` CLI/Daemon entrypoint, Linger/OpenAI-compat/Webhook integration guide, `recorder.py` full-file summary consistency fix, doc synchronization.
- **Step 5**: 1-page AIHT2027 opening Proposal, ModelScope Studio & Dataset deployment package, bidirectional GitHub ↔ ModelScope links, demo video script.

---

## 4. Explicit Non-Goals (Out of Scope for v0.4)

- Desktop GUI / browser automation (belongs to Track 5.2).
- Phase B daily-driver extras (Windows Toast popups, system tray hotkey launcher, IMAP/ICS/RSS ingestion).
- Invasive upstream PRs against `simplexai-labs/linger` internals (provide clean decoupled bridge instead).
- Any QQ/WeChat hooking, or persisting/uploading raw screenshots, audio waveforms, or camera frames.
