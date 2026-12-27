"""Read-only workspace filesystem & Git state watcher adapter.

Uses native OS filesystem notifications via `watchdog` when installed, and
automatically falls back to a pure-stdlib `os.scandir` async snapshot poller
so zero-install local capture works immediately on any Python 3.11+ environment.
Never modifies watched files and never reads arbitrary user file contents.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from cool_breeze.adapters.base import BasePollingAdapter
from cool_breeze.core.bus import EventBus
from cool_breeze.core.clock import Clock
from cool_breeze.core.schemas import EventSource, RawEvent

_DEFAULT_IGNORE_DIRS: tuple[str, ...] = (
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    "node_modules",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    ".tox",
    "dist",
    "build",
    "data",
)

_DEFAULT_IGNORE_SUFFIXES: tuple[str, ...] = (
    ".pyc",
    ".pyo",
    ".tmp",
    ".swp",
    ".swo",
    ".db-wal",
    ".db-shm",
    ".db-journal",
    ".lock",
)

_SENSITIVE_PATH_RE = re.compile(
    r"(?i)(?:^|[\\/])(?:\.env(?:\.[^\\/]*)?|.*(?:secret|credential|password|passwd|id_rsa|private[_-]?key|salary|payroll|tax).*)$"
)


class WorkspaceWatchConfig(BaseModel):
    """Configuration for `WorkspaceWatchAdapter`."""

    paths: list[Path] = Field(default_factory=list)
    exclude_paths: list[Path] = Field(default_factory=list)
    poll_interval_ms: int = Field(default=1_500, ge=100)
    debounce_ms: int = Field(default=1_500, ge=0)
    max_depth: int = Field(default=6, ge=1)
    max_files_per_root: int = Field(default=5_000, ge=100)
    prefer_watchdog: bool = True
    watch_git_state: bool = True
    ignore_dirs: list[str] = Field(default_factory=lambda: list(_DEFAULT_IGNORE_DIRS))
    ignore_suffixes: list[str] = Field(default_factory=lambda: list(_DEFAULT_IGNORE_SUFFIXES))


@dataclass(frozen=True, slots=True)
class _GitSnapshot:
    branch: str
    head_ref: str
    log_mtime_ns: int


def _read_git_snapshot(root: Path) -> _GitSnapshot | None:
    """Read `.git/HEAD` and `.git/logs/HEAD` mtime without spawning subprocesses."""
    git_dir = root / ".git"
    if git_dir.is_file():
        # Worktree / submodule pointer file: `gitdir: <path>`
        try:
            text = git_dir.read_text(encoding="utf-8", errors="ignore").strip()
            if text.lower().startswith("gitdir:"):
                raw_target = text.split(":", 1)[1].strip()
                resolved = Path(raw_target)
                git_dir = resolved if resolved.is_absolute() else (root / resolved)
        except OSError:
            return None
    if not git_dir.is_dir():
        return None

    head_file = git_dir / "HEAD"
    if not head_file.is_file():
        return None
    try:
        head_raw = head_file.read_text(encoding="utf-8", errors="ignore").strip()
    except OSError:
        return None

    branch = "detached"
    head_ref = head_raw[:12]
    if head_raw.startswith("ref:"):
        ref_rel = head_raw.split(":", 1)[1].strip()
        branch = ref_rel.removeprefix("refs/heads/")
        ref_file = git_dir / Path(*ref_rel.split("/"))
        if ref_file.is_file():
            try:
                head_ref = ref_file.read_text(encoding="utf-8", errors="ignore").strip()[:12]
            except OSError:
                head_ref = "unknown"
        else:
            head_ref = "unknown"
            packed = git_dir / "packed-refs"
            if packed.is_file():
                with contextlib.suppress(OSError):
                    for line in packed.read_text(encoding="utf-8", errors="ignore").splitlines():
                        line = line.strip()
                        if not line or line.startswith("#") or line.startswith("^"):
                            continue
                        parts = line.split(" ", 1)
                        if len(parts) == 2 and parts[1].strip() == ref_rel:
                            head_ref = parts[0][:12]
                            break

    log_file = git_dir / "logs" / "HEAD"
    log_mtime_ns = 0
    if log_file.is_file():
        with contextlib.suppress(OSError):
            log_mtime_ns = log_file.stat().st_mtime_ns

    return _GitSnapshot(branch=branch, head_ref=head_ref, log_mtime_ns=log_mtime_ns)


def _is_under_any(path: Path, excluded: tuple[Path, ...]) -> bool:
    for ex in excluded:
        try:
            path.relative_to(ex)
            return True
        except ValueError:
            continue
    return False


def _mask_sensitive_relpath(rel_posix: str) -> tuple[str, bool]:
    """Detect sensitive filenames (e.g., `.env`, `*secret*`) and mask the filename stem."""
    if not _SENSITIVE_PATH_RE.search(rel_posix):
        return rel_posix, False
    digest = hashlib.sha256(rel_posix.encode("utf-8")).hexdigest()[:8]
    parent = Path(rel_posix).parent.as_posix()
    suffix = Path(rel_posix).suffix or ".secret"
    masked = f"sensitive-{digest}{suffix}" if parent in ("", ".") else f"{parent}/sensitive-{digest}{suffix}"
    return masked, True


class WorkspaceWatchAdapter(BasePollingAdapter):
    """Read-only workspace file & Git watcher publishing `EventSource.WORKSPACE` events."""

    def __init__(
        self,
        config: WorkspaceWatchConfig | None = None,
        *,
        clock: Clock | None = None,
        name: str = "workspace_watch",
    ) -> None:
        super().__init__(name=name, source=EventSource.WORKSPACE, clock=clock)
        self._config = config or WorkspaceWatchConfig()
        self._roots: list[Path] = [p.resolve() for p in self._config.paths]
        self._excluded: tuple[Path, ...] = tuple(p.resolve() for p in self._config.exclude_paths)
        self._ignore_dirs: frozenset[str] = frozenset(d.lower() for d in self._config.ignore_dirs)
        self._ignore_suffixes: tuple[str, ...] = tuple(s.lower() for s in self._config.ignore_suffixes)
        self._snapshots: dict[Path, dict[str, tuple[int, int]]] = {}
        self._snapshot_truncated: dict[Path, bool] = {}
        self._git_states: dict[Path, _GitSnapshot | None] = {}
        self._last_emitted_by_key: dict[tuple[str, str], int] = {}
        self._backend: Literal["watchdog", "polling"] = "polling"
        self._observer: object | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._pending_tasks: set[asyncio.Task[object]] = set()

    @property
    def config(self) -> WorkspaceWatchConfig:
        return self._config

    @property
    def backend_name(self) -> Literal["watchdog", "polling"]:
        return self._backend

    def _should_ignore(self, root: Path, path: Path) -> bool:
        resolved = path.resolve()
        if _is_under_any(resolved, self._excluded):
            return True
        try:
            rel = resolved.relative_to(root)
        except ValueError:
            return True
        for part in rel.parts[:-1]:
            if part.lower() in self._ignore_dirs:
                return True
        name_lower = path.name.lower()
        if name_lower in self._ignore_dirs:
            return True
        return any(name_lower.endswith(sfx) for sfx in self._ignore_suffixes)

    def _scan_root(self, root: Path) -> tuple[dict[str, tuple[int, int]], bool]:
        """Collect `({rel_posix: (mtime_ns, size)}, truncated)` for non-ignored files under `root`."""
        result: dict[str, tuple[int, int]] = {}
        truncated = False
        if not root.exists() or not root.is_dir():
            return result, False

        stack: list[tuple[Path, int]] = [(root, 0)]
        max_files = self._config.max_files_per_root
        max_depth = self._config.max_depth

        while stack:
            cur_dir, depth = stack.pop()
            try:
                with os.scandir(cur_dir) as entries:
                    for entry in entries:
                        entry_path = Path(entry.path)
                        if entry.is_dir(follow_symlinks=False):
                            if depth < max_depth and entry.name.lower() not in self._ignore_dirs:
                                if not _is_under_any(entry_path.resolve(), self._excluded):
                                    stack.append((entry_path, depth + 1))
                        elif entry.is_file(follow_symlinks=False):
                            if self._should_ignore(root, entry_path):
                                continue
                            if len(result) >= max_files:
                                truncated = True
                                return result, truncated
                            try:
                                st = entry.stat(follow_symlinks=False)
                            except OSError:
                                continue
                            rel_posix = entry_path.resolve().relative_to(root).as_posix()
                            result[rel_posix] = (st.st_mtime_ns, st.st_size)
            except OSError:
                continue
        return result, truncated

    def _debounced(self, repo_name: str, rel_posix: str, now_ms: int) -> bool:
        if self._config.debounce_ms <= 0:
            return False
        key = (repo_name, rel_posix)
        prev = self._last_emitted_by_key.get(key)
        if prev is not None and (now_ms - prev) < self._config.debounce_ms:
            return True
        self._last_emitted_by_key[key] = now_ms
        return False

    async def _emit_file_event(
        self,
        *,
        root: Path,
        event_kind: str,
        rel_posix: str,
    ) -> RawEvent | None:
        now_ms = self._monotonic_now_ms()
        repo_name = root.name or "workspace"
        if self._debounced(repo_name, f"{event_kind}:{rel_posix}", now_ms):
            return None

        safe_rel, is_sensitive = _mask_sensitive_relpath(rel_posix)
        file_ext = Path(rel_posix).suffix.lower() or "none"
        meta: dict[str, object] = {
            "repo": repo_name,
            "event_kind": event_kind,
            "rel_path": safe_rel,
            "file_ext": file_ext,
            "backend": self._backend,
            "adapter": self._name,
        }
        if is_sensitive:
            meta["privacy_sensitive"] = True

        event = RawEvent(
            event_id=self._next_event_id("ws"),
            timestamp_ms=now_ms,
            source=EventSource.WORKSPACE,
            channel_id=f"repo:{repo_name}",
            sender="workspace_watch",
            content=f"[workspace:{repo_name}] file {event_kind}: {safe_rel}",
            metadata=meta,
        )
        await self._publish(event)
        return event

    async def _emit_git_event(
        self,
        *,
        root: Path,
        git_event: str,
        prev: _GitSnapshot | None,
        curr: _GitSnapshot,
    ) -> RawEvent:
        now_ms = self._monotonic_now_ms()
        repo_name = root.name or "workspace"
        if git_event == "branch_switched" and prev is not None:
            content = (
                f"[git:{repo_name}] branch switched {prev.branch} -> {curr.branch} "
                f"(head={curr.head_ref})"
            )
        else:
            content = f"[git:{repo_name}] commit/head updated on branch {curr.branch} (head={curr.head_ref})"

        event = RawEvent(
            event_id=self._next_event_id("git"),
            timestamp_ms=now_ms,
            source=EventSource.WORKSPACE,
            channel_id=f"repo:{repo_name}",
            sender="git_watch",
            content=content,
            metadata={
                "repo": repo_name,
                "branch": curr.branch,
                "git_event": git_event,
                "backend": self._backend,
                "adapter": self._name,
            },
        )
        await self._publish(event)
        return event

    async def poll_once(self) -> list[RawEvent]:
        """Scan watched roots once and publish file/Git change events (deterministic for tests)."""
        emitted: list[RawEvent] = []
        for root in self._roots:
            # 1. File diffs (used in polling mode; watchdog mode relies on OS callbacks for files)
            if self._backend == "polling":
                curr_files, curr_truncated = await asyncio.to_thread(self._scan_root, root)
                prev_files = self._snapshots.get(root)
                prev_truncated = self._snapshot_truncated.get(root, False)
                self._snapshots[root] = curr_files
                self._snapshot_truncated[root] = curr_truncated
                if prev_files is not None:
                    for rel_posix, stat_pair in sorted(curr_files.items()):
                        if rel_posix not in prev_files:
                            ev = await self._emit_file_event(
                                root=root, event_kind="created", rel_posix=rel_posix
                            )
                            if ev is not None:
                                emitted.append(ev)
                        elif prev_files[rel_posix] != stat_pair:
                            ev = await self._emit_file_event(
                                root=root, event_kind="modified", rel_posix=rel_posix
                            )
                            if ev is not None:
                                emitted.append(ev)
                    for rel_posix in sorted(prev_files.keys() - curr_files.keys()):
                        if curr_truncated or prev_truncated:
                            # Do not infer false deletions when enumeration hit max_files_per_root.
                            still_exists = await asyncio.to_thread((root / rel_posix).exists)
                            if still_exists:
                                continue
                        ev = await self._emit_file_event(
                            root=root, event_kind="deleted", rel_posix=rel_posix
                        )
                        if ev is not None:
                            emitted.append(ev)

            # 2. Lightweight read-only Git state check
            if self._config.watch_git_state:
                curr_git = await asyncio.to_thread(_read_git_snapshot, root)
                prev_git = self._git_states.get(root)
                self._git_states[root] = curr_git
                if prev_git is not None and curr_git is not None:
                    if curr_git.branch != prev_git.branch:
                        emitted.append(
                            await self._emit_git_event(
                                root=root,
                                git_event="branch_switched",
                                prev=prev_git,
                                curr=curr_git,
                            )
                        )
                    elif (
                        curr_git.head_ref != prev_git.head_ref
                        or curr_git.log_mtime_ns != prev_git.log_mtime_ns
                    ):
                        emitted.append(
                            await self._emit_git_event(
                                root=root,
                                git_event="head_updated",
                                prev=prev_git,
                                curr=curr_git,
                            )
                        )
        return emitted

    def _try_start_watchdog(self, loop: asyncio.AbstractEventLoop) -> bool:
        if not self._config.prefer_watchdog or not self._roots:
            return False
        try:
            from watchdog.events import FileSystemEvent, FileSystemEventHandler
            from watchdog.observers import Observer
        except ImportError:
            return False

        adapter = self

        class _Handler(FileSystemEventHandler):
            def __init__(self, root: Path) -> None:
                self._root = root

            def _schedule_emit(self, kind: str, rel_posix: str) -> None:
                if not adapter._running or loop.is_closed():
                    return

                def _spawn() -> None:
                    if not adapter._running:
                        return
                    t: asyncio.Task[object] = asyncio.create_task(
                        adapter._emit_file_event(
                            root=self._root,
                            event_kind=kind,
                            rel_posix=rel_posix,
                        )
                    )
                    adapter._pending_tasks.add(t)
                    t.add_done_callback(adapter._pending_tasks.discard)

                with contextlib.suppress(RuntimeError):
                    loop.call_soon_threadsafe(_spawn)

            def _dispatch(self, event: FileSystemEvent, kind: str) -> None:
                if event.is_directory:
                    return
                src_path = Path(str(event.src_path))
                if adapter._should_ignore(self._root, src_path):
                    return
                try:
                    rel_posix = src_path.resolve().relative_to(self._root).as_posix()
                except ValueError:
                    return
                self._schedule_emit(kind, rel_posix)

            def on_created(self, event: FileSystemEvent) -> None:
                self._dispatch(event, "created")

            def on_modified(self, event: FileSystemEvent) -> None:
                self._dispatch(event, "modified")

            def on_deleted(self, event: FileSystemEvent) -> None:
                self._dispatch(event, "deleted")

            def on_moved(self, event: FileSystemEvent) -> None:
                dest = getattr(event, "dest_path", None)
                if dest and not event.is_directory:
                    dest_path = Path(str(dest))
                    if not adapter._should_ignore(self._root, dest_path):
                        try:
                            rel_posix = dest_path.resolve().relative_to(self._root).as_posix()
                        except ValueError:
                            return
                        self._schedule_emit("moved", rel_posix)

        observer = Observer()
        try:
            scheduled = 0
            for root in self._roots:
                if root.exists() and root.is_dir():
                    observer.schedule(_Handler(root), str(root), recursive=True)
                    scheduled += 1
            if scheduled == 0:
                return False
            observer.start()
        except Exception:
            with contextlib.suppress(Exception):
                observer.stop()
            with contextlib.suppress(Exception):
                observer.join(1.0)
            return False
        self._observer = observer
        self._backend = "watchdog"
        return True

    async def start(self, bus: EventBus) -> None:
        if self._running:
            return
        self._bus = bus
        self._running = True
        self._loop = asyncio.get_running_loop()

        try:
            # Baseline snapshots so initial startup does not spam existing files as "created"
            for root in self._roots:
                if self._config.watch_git_state:
                    self._git_states[root] = await asyncio.to_thread(_read_git_snapshot, root)

            if not self._try_start_watchdog(self._loop):
                self._backend = "polling"
                for root in self._roots:
                    snap, truncated = await asyncio.to_thread(self._scan_root, root)
                    self._snapshots[root] = snap
                    self._snapshot_truncated[root] = truncated

            self._task = asyncio.create_task(self._run_loop(), name=f"adapter-{self._name}")
        except Exception:
            self._running = False
            self._bus = None
            raise

    async def _run_loop(self) -> None:
        while self._running:
            await self._clock.sleep(self._config.poll_interval_ms / 1000.0)
            if not self._running:
                break
            try:
                await self.poll_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                self._stats.errors += 1
            if len(self._last_emitted_by_key) > 2048:
                cutoff = self._clock.now_ms() - max(self._config.debounce_ms * 4, 60_000)
                self._last_emitted_by_key = {
                    k: v for k, v in self._last_emitted_by_key.items() if v >= cutoff
                }

    async def stop(self) -> None:
        observer = self._observer
        self._observer = None
        await super().stop()
        if observer is not None:
            with contextlib.suppress(Exception):
                stop_fn = getattr(observer, "stop", None)
                join_fn = getattr(observer, "join", None)
                if callable(stop_fn):
                    stop_fn()
                if callable(join_fn):
                    await asyncio.to_thread(join_fn, 2.0)
        for task in list(self._pending_tasks):
            if not task.done():
                task.cancel()
        if self._pending_tasks:
            await asyncio.gather(*list(self._pending_tasks), return_exceptions=True)
            self._pending_tasks.clear()


__all__ = [
    "WorkspaceWatchAdapter",
    "WorkspaceWatchConfig",
]
