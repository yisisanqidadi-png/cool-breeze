"""Anonymized monotonic JSONL trace recorder and replay post-processing utilities.

Subscribes to an `EventBus`, runs every `RawEvent` through `TraceAnonymizer`,
guarantees monotonic non-decreasing timestamps compatible with
`load_jsonl_events(..., validate_monotonic=True)`, rotates logs cleanly by date
or byte size, and exports companion summary sidecars for dataset curation.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Self, TextIO

from pydantic import BaseModel, Field

from cool_breeze.adapters.privacy import AnonymizerConfig, TraceAnonymizer
from cool_breeze.core.bus import EventBus, Subscription
from cool_breeze.core.runtime import load_jsonl_events
from cool_breeze.core.schemas import EventSource, RawEvent


class TraceRecorderConfig(BaseModel):
    """Configuration for `TraceRecorder`."""

    output_dir: Path = Field(default=Path("data/captures"))
    file_prefix: str = "capture"
    max_file_bytes: int = Field(default=20 * 1024 * 1024, ge=1024)
    rotate_daily: bool = True
    flush_every_event: bool = True
    write_summary_on_stop: bool = True
    queue_maxsize: int = Field(default=4096, ge=64)
    anonymizer: AnonymizerConfig = Field(default_factory=AnonymizerConfig)


@dataclass(slots=True)
class TraceRecorderStats:
    """Live telemetry counters for `TraceRecorder`."""

    events_recorded: int = 0
    bytes_written: int = 0
    privacy_sensitive_events: int = 0
    redactions_applied: int = 0
    files_created: list[str] = field(default_factory=list)
    by_source: dict[str, int] = field(default_factory=dict)
    first_timestamp_ms: int | None = None
    last_timestamp_ms: int | None = None

    def to_dict(self) -> dict[str, Any]:
        duration_ms = (
            max(0, self.last_timestamp_ms - self.first_timestamp_ms)
            if self.first_timestamp_ms is not None and self.last_timestamp_ms is not None
            else 0
        )
        return {
            "events_recorded": self.events_recorded,
            "bytes_written": self.bytes_written,
            "privacy_sensitive_events": self.privacy_sensitive_events,
            "redactions_applied": self.redactions_applied,
            "files_created": list(self.files_created),
            "by_source": dict(self.by_source),
            "first_timestamp_ms": self.first_timestamp_ms,
            "last_timestamp_ms": self.last_timestamp_ms,
            "duration_ms": duration_ms,
        }


class TraceRecorder:
    """Async subscriber writing anonymized, replay-ready monotonic JSONL traces."""

    def __init__(self, config: TraceRecorderConfig | None = None) -> None:
        self._config = config or TraceRecorderConfig()
        self._anonymizer = TraceAnonymizer(self._config.anonymizer)
        self._stats = TraceRecorderStats()
        self._sub: Subscription[RawEvent] | None = None
        self._task: asyncio.Task[None] | None = None
        self._executor: ThreadPoolExecutor | None = None
        self._fh: TextIO | None = None
        self._current_path: Path | None = None
        self._current_date_tag: str = ""
        self._current_part: int = 0
        self._current_bytes: int = 0
        self._last_written_ts_ms: int = 0
        self._running = False

    @property
    def config(self) -> TraceRecorderConfig:
        return self._config

    @property
    def stats(self) -> TraceRecorderStats:
        return self._stats

    @property
    def current_file(self) -> Path | None:
        return self._current_path

    @property
    def created_file_paths(self) -> list[Path]:
        """Full filesystem paths of trace files written in this session (internal use)."""
        return [self._config.output_dir / name for name in self._stats.files_created]

    @property
    def is_running(self) -> bool:
        return self._running

    def _date_tag_for_ms(self, timestamp_ms: int) -> str:
        # Handle both epoch-ms (real clock) and small synthetic timestamps (ManualClock tests)
        if 946_684_800_000 <= timestamp_ms <= 4_102_444_800_000:
            try:
                dt = datetime.fromtimestamp(timestamp_ms / 1000.0).astimezone()
                return dt.strftime("%Y%m%d")
            except (OverflowError, OSError, ValueError):
                return "session"
        return "session"

    def _discover_latest_part(self, out_dir: Path, date_tag: str) -> tuple[int, int]:
        """Return `(highest_existing_part, last_timestamp_ms)` for `date_tag` (or `(-1, 0)`)."""
        if not out_dir.exists():
            return -1, 0
        pattern = re.compile(
            rf"^{re.escape(self._config.file_prefix)}_{re.escape(date_tag)}(?:_part(\d+))?\.jsonl$"
        )
        highest_part = -1
        latest_path: Path | None = None
        for entry in out_dir.iterdir():
            if not entry.is_file():
                continue
            m = pattern.match(entry.name)
            if not m:
                continue
            part_num = int(m.group(1)) if m.group(1) is not None else 0
            if part_num > highest_part:
                highest_part = part_num
                latest_path = entry

        if latest_path is not None:
            # A crash can leave a partial JSON object or UTF-8 sequence at EOF, while a
            # valid event can exceed 64 KiB; progressively widen the tail read up to cap.
            with contextlib.suppress(OSError), latest_path.open("rb") as fh:
                size = fh.seek(0, 2)
                max_tail = min(size, 2 * 1024 * 1024)
                tail_size = min(size, 64 * 1024)
                while tail_size > 0:
                    start_pos = max(0, size - tail_size)
                    fh.seek(start_pos)
                    raw_lines = fh.read(size - start_pos).splitlines()
                    # Drop the leading partial line unless we read from byte 0.
                    candidates = raw_lines[1:] if start_pos > 0 and len(raw_lines) > 1 else raw_lines
                    for line in reversed(candidates):
                        if not line.strip():
                            continue
                        try:
                            payload = json.loads(line)
                        except (ValueError, RecursionError):
                            continue
                        if isinstance(payload, dict) and type(payload.get("timestamp_ms")) is int:
                            return highest_part, max(0, payload["timestamp_ms"])
                    if start_pos == 0 or tail_size >= max_tail:
                        break
                    tail_size = min(max_tail, tail_size * 4)
        return highest_part, 0

    def _ensure_file_open(self, timestamp_ms: int, next_line_bytes: int) -> TextIO:
        date_tag = self._date_tag_for_ms(timestamp_ms) if self._config.rotate_daily else "session"
        need_rotate = self._fh is None
        resuming_date = False
        if not need_rotate and date_tag != self._current_date_tag:
            need_rotate = True
            resuming_date = True
        elif need_rotate:
            resuming_date = True
        elif (
            self._current_bytes > 0
            and (self._current_bytes + next_line_bytes) > self._config.max_file_bytes
        ):
            need_rotate = True
            self._current_part += 1

        if need_rotate:
            self._close_current_file()
            out_dir = self._config.output_dir
            out_dir.mkdir(parents=True, exist_ok=True)
            self._current_date_tag = date_tag

            if resuming_date:
                highest_part, existing_last_ts = self._discover_latest_part(out_dir, date_tag)
                if existing_last_ts > self._last_written_ts_ms:
                    self._last_written_ts_ms = existing_last_ts
                self._current_part = max(0, highest_part)

            while True:
                suffix = f"_part{self._current_part:02d}" if self._current_part > 0 else ""
                candidate = out_dir / f"{self._config.file_prefix}_{date_tag}{suffix}.jsonl"
                if (
                    candidate.exists()
                    and candidate.stat().st_size > 0
                    and candidate.stat().st_size + next_line_bytes > self._config.max_file_bytes
                ):
                    self._current_part += 1
                    continue
                self._current_path = candidate
                break

            existed_bytes = self._current_path.stat().st_size if self._current_path.exists() else 0
            needs_leading_nl = False
            if existed_bytes > 0:
                with contextlib.suppress(OSError), self._current_path.open("rb") as rfh:
                    rfh.seek(-1, 2)
                    needs_leading_nl = rfh.read(1) != b"\n"
            self._fh = self._current_path.open("a", encoding="utf-8", newline="\n")
            if needs_leading_nl:
                self._fh.write("\n")
                self._fh.flush()
                existed_bytes += 1
            self._current_bytes = existed_bytes
            rel_name = self._current_path.name
            if rel_name not in self._stats.files_created:
                self._stats.files_created.append(rel_name)

        assert self._fh is not None
        return self._fh

    def _close_current_file(self) -> None:
        if self._fh is not None:
            with contextlib.suppress(Exception):
                self._fh.flush()
            with contextlib.suppress(Exception):
                self._fh.close()
            self._fh = None

    def record_event_sync(self, event: RawEvent) -> RawEvent:
        """Anonymize, enforce timestamp monotonicity, and persist a single `RawEvent`."""
        clean = self._anonymizer.anonymize_event(event)
        # If a file is already open, clamp backward jitter BEFORE checking date-tag rotation
        # so an out-of-order post-midnight event never re-opens yesterday's trace file.
        if self._fh is not None and clean.timestamp_ms < self._last_written_ts_ms:
            clean = clean.model_copy(update={"timestamp_ms": self._last_written_ts_ms})

        line = clean.model_dump_json() + "\n"
        line_bytes = len(line.encode("utf-8"))
        fh = self._ensure_file_open(clean.timestamp_ms, line_bytes)

        if clean.timestamp_ms < self._last_written_ts_ms:
            clean = clean.model_copy(update={"timestamp_ms": self._last_written_ts_ms})
            line = clean.model_dump_json() + "\n"
            line_bytes = len(line.encode("utf-8"))
        else:
            self._last_written_ts_ms = clean.timestamp_ms

        if self._current_bytes > 0 and (self._current_bytes + line_bytes) > self._config.max_file_bytes:
            fh = self._ensure_file_open(clean.timestamp_ms, line_bytes)
        fh.write(line)
        if self._config.flush_every_event:
            fh.flush()

        self._current_bytes += line_bytes
        self._stats.events_recorded += 1
        self._stats.bytes_written += line_bytes
        src_key = clean.source.value
        self._stats.by_source[src_key] = self._stats.by_source.get(src_key, 0) + 1
        if bool(clean.metadata.get("privacy_sensitive", False)):
            self._stats.privacy_sensitive_events += 1
        self._stats.redactions_applied = self._anonymizer.stats.redactions_applied
        if self._stats.first_timestamp_ms is None:
            self._stats.first_timestamp_ms = clean.timestamp_ms
        self._stats.last_timestamp_ms = clean.timestamp_ms
        return clean

    async def start(self, bus: EventBus) -> None:
        """Subscribe to `bus` and begin recording events asynchronously."""
        if self._running:
            return
        sub = bus.subscribe(
            maxsize=self._config.queue_maxsize,
            backpressure="block",
        )
        self._sub = sub
        self._running = True
        self._task = asyncio.create_task(
            self._consume_loop(sub), name="cool-breeze-trace-recorder"
        )

    def _get_executor(self) -> ThreadPoolExecutor:
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cb-recorder")
        return self._executor

    async def _consume_loop(self, sub: Subscription[RawEvent]) -> None:
        loop = asyncio.get_running_loop()
        async for event in sub:
            try:
                await loop.run_in_executor(self._get_executor(), self.record_event_sync, event)
            except Exception:
                # Never allow a single malformed payload to crash the consumer and stall publishers.
                continue

    def _list_series_files(self, out_dir: Path, date_tag: str) -> list[Path]:
        """Return all existing JSONL trace parts for `date_tag` in ascending part order."""
        if not out_dir.exists():
            return []
        pattern = re.compile(
            rf"^{re.escape(self._config.file_prefix)}_{re.escape(date_tag)}(?:_part(\d+))?\.jsonl$"
        )
        matched: list[tuple[int, Path]] = []
        for entry in out_dir.iterdir():
            if not entry.is_file():
                continue
            m = pattern.match(entry.name)
            if not m:
                continue
            part_num = int(m.group(1)) if m.group(1) is not None else 0
            matched.append((part_num, entry))
        matched.sort(key=lambda item: item[0])
        return [item[1] for item in matched]

    def _build_full_series_summary(self, summary_path: Path) -> dict[str, Any]:
        """Aggregate consistent full-file summary across restarts and rotated parts."""
        series_files = self._list_series_files(self._config.output_dir, self._current_date_tag)
        if not series_files and self._current_path is not None and self._current_path.exists():
            series_files = [self._current_path]

        total_events = 0
        total_bytes = 0
        privacy_count = 0
        total_redactions = 0
        skipped_corrupt = 0
        by_source: Counter[str] = Counter()
        first_ts: int | None = None
        last_ts: int | None = None
        rel_files: list[str] = []

        for fpath in series_files:
            rel_files.append(fpath.name)
            with contextlib.suppress(OSError):
                total_bytes += fpath.stat().st_size
            evs, skipped, _clamped = load_jsonl_events_resilient(fpath)
            skipped_corrupt += skipped
            for ev in evs:
                total_events += 1
                by_source[ev.source.value] += 1
                if bool(ev.metadata.get("privacy_sensitive", False)):
                    privacy_count += 1
                rc = ev.metadata.get("redaction_count")
                if isinstance(rc, int) and rc > 0:
                    total_redactions += rc
                if first_ts is None or ev.timestamp_ms < first_ts:
                    first_ts = ev.timestamp_ms
                if last_ts is None or ev.timestamp_ms > last_ts:
                    last_ts = ev.timestamp_ms

        duration_ms = (
            max(0, last_ts - first_ts)
            if first_ts is not None and last_ts is not None
            else 0
        )
        return {
            "summary_scope": "full_series",
            "events_recorded": total_events,
            "bytes_written": total_bytes,
            "privacy_sensitive_events": privacy_count,
            "redactions_applied": max(total_redactions, self._stats.redactions_applied),
            "skipped_corrupt_lines": skipped_corrupt,
            "files_created": rel_files,
            "by_source": dict(by_source),
            "first_timestamp_ms": first_ts,
            "last_timestamp_ms": last_ts,
            "duration_ms": duration_ms,
            "last_session": self._stats.to_dict(),
        }

    def _write_full_series_summary(self) -> Path | None:
        """Flush the last part before reading the completed series on the recorder worker."""
        self._close_current_file()
        if not self._config.write_summary_on_stop or self._current_path is None:
            return None
        date_tag = self._current_date_tag or "session"
        summary_path = self._config.output_dir / f"{self._config.file_prefix}_{date_tag}.summary.json"
        payload = self._build_full_series_summary(summary_path)
        summary_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return summary_path

    async def stop(self) -> Path | None:
        """Close subscription, drain remaining events, close file, and write full-series summary."""
        self._running = False
        sub = self._sub
        self._sub = None
        if sub is not None:
            sub.close()

        task = self._task
        self._task = None
        try:
            if task is not None:
                with contextlib.suppress(asyncio.CancelledError):
                    await task
            if self._executor is None and self._current_path is None:
                return None
            return await asyncio.get_running_loop().run_in_executor(
                self._get_executor(), self._write_full_series_summary
            )
        finally:
            executor, self._executor = self._executor, None
            if executor is not None:
                await asyncio.to_thread(executor.shutdown, wait=True)

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        await self.stop()


def load_jsonl_events_resilient(
    path: str | Path,
) -> tuple[list[RawEvent], int, int]:
    """Load a raw live-captured JSONL trace tolerating partial lines and 1ms timestamp jitter.

    Returns `(events, skipped_corrupt_lines, clamped_non_monotonic)` with strictly
    non-decreasing timestamps ready for replay or merging.
    """
    file_path = Path(path)
    parsed: list[RawEvent] = []
    skipped_corrupt = 0
    with file_path.open("r", encoding="utf-8", errors="ignore") as fh:
        for raw_line in fh:
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                parsed.append(RawEvent.model_validate_json(stripped))
            except Exception:
                skipped_corrupt += 1

    clamped = 0
    monotonic: list[RawEvent] = []
    prev_ts: int | None = None
    for ev in parsed:
        if prev_ts is not None and ev.timestamp_ms < prev_ts:
            clamped += 1
            ev = ev.model_copy(update={"timestamp_ms": prev_ts})
        else:
            prev_ts = ev.timestamp_ms
        monotonic.append(ev)
    return monotonic, skipped_corrupt, clamped


def merge_and_rebase_traces(
    input_paths: list[str | Path],
    output_path: str | Path,
    *,
    max_gap_ms: int | None = 15_000,
) -> dict[str, Any]:
    """Merge one or more raw capture JSONL files resiliently and rebase timestamps to `t=0`.

    Handles truncated trailing lines from hard process kills and minor multi-thread
    timestamp overlaps while preserving original chronological order.
    """
    if max_gap_ms is not None and max_gap_ms < 0:
        raise ValueError("max_gap_ms must be non-negative or None")

    indexed_events: list[tuple[int, int, RawEvent]] = []
    seen_ids: set[str] = set()
    total_skipped_corrupt = 0
    total_clamped = 0
    seq = 0
    for raw_p in input_paths:
        evs, skipped, clamped = load_jsonl_events_resilient(raw_p)
        total_skipped_corrupt += skipped
        total_clamped += clamped
        for ev in evs:
            if ev.event_id in seen_ids:
                continue
            seen_ids.add(ev.event_id)
            seq += 1
            indexed_events.append((ev.timestamp_ms, seq, ev))

    indexed_events.sort(key=lambda item: (item[0], item[1]))
    ordered = [item[2] for item in indexed_events]

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not ordered:
        out.write_text("", encoding="utf-8")
        return {
            "output_path": str(out),
            "input_files": [str(p) for p in input_paths],
            "total_events": 0,
            "duration_ms": 0,
            "skipped_corrupt_lines": total_skipped_corrupt,
            "clamped_non_monotonic": total_clamped,
            "by_source": {},
        }

    rebased: list[RawEvent] = []
    cur_ts = 0
    prev_raw_ts = ordered[0].timestamp_ms
    for idx, ev in enumerate(ordered):
        if idx > 0:
            delta = max(0, ev.timestamp_ms - prev_raw_ts)
            if max_gap_ms is not None and delta > max_gap_ms:
                delta = max_gap_ms
            cur_ts += delta
            prev_raw_ts = ev.timestamp_ms
        rebased.append(ev.model_copy(update={"timestamp_ms": cur_ts}))

    with out.open("w", encoding="utf-8", newline="\n") as fh:
        for ev in rebased:
            fh.write(ev.model_dump_json() + "\n")

    by_source = Counter(ev.source.value for ev in rebased)
    return {
        "output_path": str(out),
        "input_files": [str(p) for p in input_paths],
        "total_events": len(rebased),
        "duration_ms": rebased[-1].timestamp_ms - rebased[0].timestamp_ms,
        "skipped_corrupt_lines": total_skipped_corrupt,
        "clamped_non_monotonic": total_clamped,
        "by_source": dict(by_source),
    }


def rebase_trace_timestamps(
    input_path: str | Path,
    output_path: str | Path,
    *,
    max_gap_ms: int | None = None,
) -> list[RawEvent]:
    """Rebase a wall-clock JSONL trace to `t=0` (optionally capping long idle gaps).

    Makes multi-hour or multi-day live captures immediately replayable on `ManualClock`
    or `ScaledClock` in `CoolBreezeRuntime` and `BreezeBench-v1`.
    """
    if max_gap_ms is not None and max_gap_ms < 0:
        raise ValueError("max_gap_ms must be non-negative or None")
    events = load_jsonl_events(input_path, validate_monotonic=True)
    if not events:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("", encoding="utf-8")
        return []

    rebased: list[RawEvent] = []
    cur_ts = 0
    prev_raw_ts = events[0].timestamp_ms
    for idx, ev in enumerate(events):
        if idx > 0:
            delta = max(0, ev.timestamp_ms - prev_raw_ts)
            if max_gap_ms is not None and delta > max_gap_ms:
                delta = max_gap_ms
            cur_ts += delta
            prev_raw_ts = ev.timestamp_ms
        rebased.append(ev.model_copy(update={"timestamp_ms": cur_ts}))

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        for ev in rebased:
            fh.write(ev.model_dump_json() + "\n")
    return rebased


def summarize_trace_file(path: str | Path) -> dict[str, Any]:
    """Compute quick descriptive statistics for a captured or benchmark JSONL trace."""
    events = load_jsonl_events(path, validate_monotonic=True)
    by_source = Counter(ev.source.value for ev in events)
    bg_ts = [
        ev.timestamp_ms
        for ev in events
        if ev.source not in (EventSource.FOREGROUND_CHAT, EventSource.FOCUS_STATE)
    ]
    peak_per_min = 0
    if bg_ts:
        left = 0
        for right, t_r in enumerate(bg_ts):
            while bg_ts[left] <= t_r - 60_000:
                left += 1
            peak_per_min = max(peak_per_min, right - left + 1)

    duration_ms = (events[-1].timestamp_ms - events[0].timestamp_ms) if len(events) >= 2 else 0
    return {
        "path": str(path),
        "total_events": len(events),
        "duration_ms": duration_ms,
        "by_source": dict(by_source),
        "privacy_sensitive_events": sum(
            1 for ev in events if bool(ev.metadata.get("privacy_sensitive", False))
        ),
        "peak_bg_events_per_min": peak_per_min,
    }


__all__ = [
    "TraceRecorder",
    "TraceRecorderConfig",
    "TraceRecorderStats",
    "load_jsonl_events_resilient",
    "merge_and_rebase_traces",
    "rebase_trace_timestamps",
    "summarize_trace_file",
]
