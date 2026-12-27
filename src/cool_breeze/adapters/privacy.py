"""Deterministic privacy redaction and pseudonymization for real-world trace capture.

Ensures real personal workflow traces recorded on a user's machine never persist
raw credentials, emails, phone numbers, local usernames, IP addresses, or private
window titles while preserving stable pseudonymized identifiers so cross-source
correlation and WorkingMemory entity linkage remain testable during replay.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from pydantic import BaseModel, Field

from cool_breeze.core.schemas import EventSource, RawEvent

# ASCII-aware boundaries so PII/secrets adjacent to CJK text (e.g. `联系alice@foo.com或10.1.2.3`)
# are reliably matched (Python Unicode `\b` treats CJK characters as `\w`).
_JWT_RE = re.compile(
    r"(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}(?![A-Za-z0-9_-])"
)
_NAMED_SECRET_RE = re.compile(
    r"(?<![A-Za-z0-9_-])(?:sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|xox[baprs]-[A-Za-z0-9-]{10,}|AKIA[0-9A-Z]{16}|hf_[A-Za-z0-9]{16,}|glpat-[A-Za-z0-9_-]{16,})(?![A-Za-z0-9_-])"
)
_PEM_KEY_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
)
_KV_SECRET_RE = re.compile(
    r"""(?i)(?<![A-Za-z0-9_])(["']?)([A-Za-z0-9_-]*(?:api[_-]?key|secret|token|password|passwd|pwd|authorization|cookie))\1(\s*[:=]\s*)(["']?)(?:bearer\s+)?([^\s,;}"'\]]{4,})\4"""
)
_CREDENTIALED_URI_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:redis|rediss|postgres|postgresql|mysql|mongodb|mongodb\+srv|amqp|amqps|ftp|ftps|sftp)://[^\s<>\"'\u4e00-\u9fff]*@[^\s<>\"'\u4e00-\u9fff]+",
    re.IGNORECASE,
)
_CN_ID_RE = re.compile(r"(?<!\d)[1-9]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx](?!\d)")
_BEARER_RE = re.compile(r"(?i)(?<![A-Za-z0-9_])Bearer\s+[A-Za-z0-9._~+/=-]{10,}")
_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+(?![A-Za-z0-9._%+-])"
)
_URL_RE = re.compile(r"(?<![A-Za-z0-9])https?://[^\s<>\"'\u4e00-\u9fff]+", re.IGNORECASE)
_CN_PHONE_RE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
_INTL_PHONE_RE = re.compile(r"(?<!\d)\+\d{1,3}[-\s]?\d{2,4}[-\s]?\d{3,4}[-\s]?\d{3,4}(?!\d)")
_IPV4_RE = re.compile(
    r"(?<!\d)(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?!\d)"
)
_WIN_USER_PATH_RE = re.compile(r"(?i)[A-Z]:\\Users\\[^\\\s\"'\u4e00-\u9fff]+")
_POSIX_USER_PATH_RE = re.compile(r"/(?:Users|home)/[^/\s\"'\u4e00-\u9fff]+")

_SENSITIVE_CONTENT_HINT_RE = re.compile(
    r"(?i)(?:\.env\b|id_rsa|private[_-]?key|credential|secret|password|salary|payroll|bank|保密|薪资|薪酬|期权|密码|银行卡|身份证)"
)
_SENSITIVE_META_KEY_RE = re.compile(
    r"(?i)(?:password|passwd|pwd|secret|token|api[_-]?key|authorization|cookie|credential|private[_-]?key|ssn|phone|email)"
)
_STRIPPED_META_KEYS: frozenset[str] = frozenset(
    {
        "raw_window_title",
        "window_title",
        "_caller_event_id",
        "raw_audio",
        "audio_bytes",
        "pcm_bytes",
        "raw_frame",
        "image_bytes",
        "frame_bytes",
        "screenshot_bytes",
    }
)
_SAFE_GENERATED_EVENT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,31}$")

# Allowed validated values for preserved structural metadata keys
_VALID_ENUM_METADATA: dict[str, frozenset[str]] = {
    "focus_state": frozenset({"deep_work", "in_meeting", "idle"}),
    "state": frozenset({"deep_work", "in_meeting", "idle"}),
    "ground_truth_action": frozenset({"interrupt", "defer_digest", "silent_log"}),
    "app_category": frozenset(
        {"ide_or_editor", "meeting", "communication", "browser", "idle_or_locked", "desktop", "other"}
    ),
    "event_kind": frozenset(
        {
            "created",
            "modified",
            "deleted",
            "moved",
            "telemetry_alert",
            "telemetry_recovery",
            "voice_utterance",
            "voice_meeting_detected",
            "presence_away",
            "presence_returned",
            "motion_approach",
            "glasses_scene",
        }
    ),
    "git_event": frozenset({"branch_switched", "head_updated"}),
    "backend": frozenset(
        {"watchdog", "polling", "psutil", "win32_ctypes", "procfs", "sounddevice", "opencv", "replay"}
    ),
    "modality": frozenset({"text", "host_device", "audio", "vision"}),
    "hardware_kind": frozenset({"host_pc", "microphone", "camera", "smart_glasses"}),
    "presence_state": frozenset({"present", "away", "approached"}),
}
_SAFE_BOOL_OR_INT_KEYS: frozenset[str] = frozenset(
    {
        "privacy_sensitive",
        "mention_me",
        "urgent",
        "subtle_urgent",
        "idle_ms",
        "debounced",
        "redacted",
        "redaction_count",
        "ac_plugged",
        "speech_duration_ms",
        "process_count",
        "ram_available_mb",
    }
)
_SAFE_FLOAT_KEYS: frozenset[str] = frozenset(
    {"cpu_percent", "ram_percent", "battery_percent", "peak_dbfs", "motion_ratio", "mean_luma"}
)
_SAFE_FILE_EXT_RE = re.compile(r"^(?:none|\.[A-Za-z0-9_+-]{1,12})$")
_SAFE_ADAPTER_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")

_SAFE_CHANNELS: frozenset[str] = frozenset(
    {
        "desktop",
        "foreground",
        "workspace",
        "webhook",
        "local-webhook",
        "system-telemetry",
        "mic-voice",
        "camera-vision",
        "smart-glasses",
    }
)
_SAFE_SENDERS: frozenset[str] = frozenset(
    {
        "win_focus",
        "workspace_watch",
        "git_watch",
        "webhook",
        "me",
        "system",
        "telemetry_probe",
        "audio_vad",
        "camera_diff",
        "wearable_glasses",
    }
)


class AnonymizerConfig(BaseModel):
    """Configuration for deterministic `TraceAnonymizer`."""

    enabled: bool = True
    salt: str = Field(default_factory=lambda: secrets.token_hex(16))
    pseudonymize_senders: bool = True
    pseudonymize_channels: bool = False
    pseudonymize_repo_names: bool = False
    preserve_local_loopback_ip: bool = True
    tag_redacted_as_privacy_sensitive: bool = True


@dataclass(slots=True)
class AnonymizerStats:
    """Counters for redactions performed across a trace capture session."""

    events_processed: int = 0
    events_modified: int = 0
    redactions_applied: int = 0
    sensitive_tagged: int = 0


class TraceAnonymizer:
    """Scrub PII/secrets and pseudonymize identifiers on `RawEvent` streams."""

    def __init__(self, config: AnonymizerConfig | None = None) -> None:
        self._config = config or AnonymizerConfig()
        self._key = self._config.salt.encode()
        self._stats = AnonymizerStats()

    @property
    def config(self) -> AnonymizerConfig:
        return self._config

    @property
    def stats(self) -> AnonymizerStats:
        return self._stats

    def pseudonym(self, namespace: str, raw_value: str, *, length: int = 8) -> str:
        """Compute a stable salted pseudonym `<namespace>-<hex>` for correlation preservation."""
        digest = hmac.new(
            self._key,
            f"{namespace}:{raw_value.strip().casefold()}".encode(),
            hashlib.sha256,
        ).hexdigest()[:length]
        return f"{namespace}-{digest}"

    def scrub_text(self, text: str) -> tuple[str, int, bool]:
        """Scrub secrets/PII from `text`; returns `(clean_text, redaction_count, found_sensitive)`."""
        if not self._config.enabled or not text:
            return text, 0, False

        count = 0
        sensitive = bool(_SENSITIVE_CONTENT_HINT_RE.search(text))
        out = text

        def _replace_fixed(pattern: re.Pattern[str], repl: str, *, mark_sensitive: bool) -> None:
            nonlocal out, count, sensitive
            out, n = pattern.subn(repl, out)
            if n:
                count += n
                if mark_sensitive:
                    sensitive = True

        _replace_fixed(_PEM_KEY_RE, "[PRIVATE_KEY_REDACTED]", mark_sensitive=True)
        _replace_fixed(_JWT_RE, "[JWT_REDACTED]", mark_sensitive=True)
        _replace_fixed(_NAMED_SECRET_RE, "[SECRET_REDACTED]", mark_sensitive=True)
        _replace_fixed(_BEARER_RE, "Bearer [TOKEN_REDACTED]", mark_sensitive=True)
        _replace_fixed(_CREDENTIALED_URI_RE, "[URI_CREDENTIAL_REDACTED]", mark_sensitive=True)

        def _kv_repl(match: re.Match[str]) -> str:
            nonlocal count, sensitive
            count += 1
            sensitive = True
            kq, key_name, sep, vq = match.group(1), match.group(2), match.group(3), match.group(4)
            return f"{kq}{key_name}{kq}{sep}{vq}[REDACTED]{vq}"

        out = _KV_SECRET_RE.sub(_kv_repl, out)

        def _url_repl(match: re.Match[str]) -> str:
            nonlocal count, sensitive
            raw_url = match.group(0)
            try:
                parsed = urlsplit(raw_url)
                host = (parsed.hostname or "").lower()
            except ValueError:
                count += 1
                sensitive = True
                return "[MALFORMED_URL_REDACTED]"
            if self._config.preserve_local_loopback_ip and host in ("127.0.0.1", "localhost", "::1"):
                if not parsed.query and not parsed.username and not parsed.password:
                    return raw_url
            count += 1
            if parsed.username or parsed.password or parsed.query:
                sensitive = True
            host_tag = self.pseudonym("host", host or raw_url, length=6)
            return f"{parsed.scheme}://{host_tag}/[PATH]"

        out = _URL_RE.sub(_url_repl, out)

        def _email_repl(match: re.Match[str]) -> str:
            nonlocal count
            count += 1
            addr = match.group(0)
            return f"{self.pseudonym('user', addr, length=6)}@redacted.local"

        out = _EMAIL_RE.sub(_email_repl, out)
        _replace_fixed(_CN_ID_RE, "[CN_ID_REDACTED]", mark_sensitive=True)
        _replace_fixed(_CN_PHONE_RE, "[PHONE]", mark_sensitive=True)
        _replace_fixed(_INTL_PHONE_RE, "[PHONE]", mark_sensitive=True)

        def _ip_repl(match: re.Match[str]) -> str:
            nonlocal count
            ip = match.group(0)
            if self._config.preserve_local_loopback_ip and ip == "127.0.0.1":
                return ip
            count += 1
            return "[IP]"

        out = _IPV4_RE.sub(_ip_repl, out)
        _replace_fixed(_WIN_USER_PATH_RE, r"<USER_HOME>", mark_sensitive=False)
        _replace_fixed(_POSIX_USER_PATH_RE, "<USER_HOME>", mark_sensitive=False)

        return out, count, sensitive

    def _is_validated_structural(self, key: str, value: Any) -> bool:
        if key in _VALID_ENUM_METADATA:
            return isinstance(value, str) and value.strip().lower() in _VALID_ENUM_METADATA[key]
        if key in _SAFE_BOOL_OR_INT_KEYS:
            return isinstance(value, (bool, int))
        if key in _SAFE_FLOAT_KEYS:
            return isinstance(value, (int, float)) and not isinstance(value, bool)
        if key == "file_ext":
            return isinstance(value, str) and bool(_SAFE_FILE_EXT_RE.match(value))
        if key == "adapter":
            return isinstance(value, str) and bool(_SAFE_ADAPTER_NAME_RE.match(value))
        if key == "build_status":
            return isinstance(value, str) and value.strip().lower() in {
                "passed",
                "failed",
                "running",
                "cancelled",
                "error",
            }
        return False

    def _scrub_metadata_value(self, key: str, value: Any) -> tuple[Any, int, bool]:
        key_lower = key.strip().lower()
        if _SENSITIVE_META_KEY_RE.search(key_lower):
            if isinstance(value, (dict, list)):
                return "[REDACTED]", 1, True
            if value is not None and value != "":
                return "[REDACTED]", 1, True
            return value, 0, True

        if self._is_validated_structural(key_lower, value):
            return value, 0, False

        if isinstance(value, str):
            if key_lower == "repo" and self._config.pseudonymize_repo_names and value.strip():
                return self.pseudonym("repo", value, length=6), 1, False
            return self.scrub_text(value)
        if isinstance(value, list):
            new_list: list[Any] = []
            total_n = 0
            any_sens = False
            for item in value:
                cleaned, n, sens = self._scrub_metadata_value(key, item)
                new_list.append(cleaned)
                total_n += n
                any_sens = any_sens or sens
            return new_list, total_n, any_sens
        if isinstance(value, dict):
            new_dict: dict[str, Any] = {}
            total_n = 0
            any_sens = False
            for sub_k, sub_v in value.items():
                sk = str(sub_k)
                if sk.strip().lower() in _STRIPPED_META_KEYS:
                    total_n += 1
                    continue
                cleaned, n, sens = self._scrub_metadata_value(sk, sub_v)
                new_dict[sk] = cleaned
                total_n += n
                any_sens = any_sens or sens
            return new_dict, total_n, any_sens
        return value, 0, False

    def _sanitize_event_id(self, event: RawEvent) -> tuple[str, int, bool]:
        raw_id = event.event_id
        caller_supplied = bool(event.metadata.get("_caller_event_id", False))
        if caller_supplied:
            return self.pseudonym("evt", raw_id, length=10), 1, False
        _, n_id, sens_id = self.scrub_text(raw_id)
        if n_id > 0 or sens_id or not _SAFE_GENERATED_EVENT_ID_RE.match(raw_id):
            return self.pseudonym("evt", raw_id, length=10), max(1, n_id), sens_id
        return raw_id, 0, False

    def anonymize_event(self, event: RawEvent) -> RawEvent:
        """Return a redacted copy of `event` (or original when disabled)."""
        self._stats.events_processed += 1
        if not self._config.enabled:
            return event

        total_redactions = 0
        was_private = bool(event.metadata.get("privacy_sensitive", False))
        # External audio/vision hardware events default to local-only privacy pinning unless explicitly synthetic public.
        if (
            event.source in (EventSource.AUDIO_VOICE, EventSource.CAMERA_VISION)
            and event.metadata.get("privacy_sensitive") is not False
        ):
            was_private = True
        found_sensitive = was_private

        clean_event_id, n_id, sens_id = self._sanitize_event_id(event)
        total_redactions += n_id
        found_sensitive = found_sensitive or sens_id

        # Consistent repository pseudonym across metadata.repo, channel_id, and content
        repo_raw: str | None = None
        repo_pseudo: str | None = None
        if self._config.pseudonymize_repo_names:
            meta_repo = event.metadata.get("repo")
            if isinstance(meta_repo, str) and meta_repo.strip():
                repo_raw = meta_repo.strip()
            elif event.channel_id.startswith("repo:") and len(event.channel_id) > 5:
                repo_raw = event.channel_id[5:].strip()
            if repo_raw:
                repo_pseudo = self.pseudonym("repo", repo_raw, length=6)

        content_in = event.content
        if repo_raw and repo_pseudo:
            for prefix in ("workspace", "git"):
                tag = f"[{prefix}:{repo_raw}]"
                if tag in content_in:
                    content_in = content_in.replace(tag, f"[{prefix}:{repo_pseudo}]")
                    total_redactions += 1

        clean_content, n_content, sens_content = self.scrub_text(content_in)
        total_redactions += n_content
        found_sensitive = found_sensitive or sens_content

        clean_sender = event.sender
        if self._config.pseudonymize_senders and event.sender.strip().lower() not in _SAFE_SENDERS:
            clean_sender = self.pseudonym("sender", event.sender, length=6)
            if clean_sender != event.sender:
                total_redactions += 1
        else:
            clean_sender, n_sender, sens_sender = self.scrub_text(event.sender)
            total_redactions += n_sender
            found_sensitive = found_sensitive or sens_sender

        clean_channel = event.channel_id
        if repo_raw and repo_pseudo and clean_channel == f"repo:{repo_raw}":
            clean_channel = f"repo:{repo_pseudo}"
            total_redactions += 1
        elif (
            self._config.pseudonymize_channels
            and event.source not in (EventSource.FOCUS_STATE, EventSource.FOREGROUND_CHAT)
            and event.channel_id.strip().lower() not in _SAFE_CHANNELS
        ):
            clean_channel = self.pseudonym("chan", event.channel_id, length=6)
            if clean_channel != event.channel_id:
                total_redactions += 1
        else:
            clean_channel, n_chan, sens_chan = self.scrub_text(event.channel_id)
            total_redactions += n_chan
            found_sensitive = found_sensitive or sens_chan

        clean_meta: dict[str, Any] = {}
        for k, v in event.metadata.items():
            if k.strip().lower() in _STRIPPED_META_KEYS:
                if k != "_caller_event_id":
                    total_redactions += 1
                continue
            cleaned_v, n_v, sens_v = self._scrub_metadata_value(k, v)
            clean_meta[k] = cleaned_v
            total_redactions += n_v
            found_sensitive = found_sensitive or sens_v

        if was_private or (self._config.tag_redacted_as_privacy_sensitive and found_sensitive):
            clean_meta["privacy_sensitive"] = True
            raw_app = clean_meta.get("app_process")
            if isinstance(raw_app, str) and raw_app.strip():
                clean_meta["app_process"] = self.pseudonym("app", raw_app, length=6)
                if raw_app in clean_content:
                    clean_content = clean_content.replace(raw_app, clean_meta["app_process"])
                total_redactions += 1
            self._stats.sensitive_tagged += 1

        if total_redactions > 0:
            clean_meta["redacted"] = True
            clean_meta["redaction_count"] = total_redactions
            self._stats.events_modified += 1
            self._stats.redactions_applied += total_redactions

        return RawEvent(
            event_id=clean_event_id,
            timestamp_ms=event.timestamp_ms,
            source=event.source,
            channel_id=clean_channel,
            sender=clean_sender,
            content=clean_content,
            metadata=clean_meta,
        )


__all__ = [
    "AnonymizerConfig",
    "AnonymizerStats",
    "TraceAnonymizer",
]
