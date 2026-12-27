"""Deterministic streaming simulation for local inference and scheduler replay."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator, Callable

from cool_breeze.core.clock import Clock
from cool_breeze.core.schemas import EventSource, LLMChunk, LLMRequest, Priority, ReminderAction

_URGENT = (
    "紧急",
    "告警",
    "宕机",
    "p0",
    "生产",
    "报错",
    "超时",
    "error",
    "down",
    "outage",
    "build failed",
    "成功率",
    "掉到",
    "跌破",
    "飙升",
    "oauth",
    "signing",
    "连接池",
    "耗尽",
    "热修复",
    "签名",
    "证书过期",
    "拒掉",
    "低电量",
    "电量低于",
    "过热",
    "温度过高",
    "访客敲门",
    "有人靠近",
)
_INCIDENT = re.compile(
    r"\b(?:401|403|5xx|5\d\d|oom(?:killed)?)\b"
    r"|\bci\s*(?:失败|fail)"
    r"|(?<!not\s)(?<!non-)(?<!non\s)\burgent\b",
    re.ASCII,
)
_IMMINENT = re.compile(
    r"(?<!\d)(?:\d|1[0-5])\s*分钟后"
    r"|\bin\s+(?:\d|1[0-5])\s*(?:m|mins?|minutes?)\b"
)
_NEGATED_RE = re.compile(
    r"(?<!不是)(?<!非)演练"
    r"|压测脚本|不用管|已恢复|一切正常|非紧急"
    r"|\b(?:non[-_\s]?blocking|benign|not\s+urgent|non[-_\s]?urgent|false\s+alarm)\b"
    r"|(?<!not\s)(?<!not\sa\s)\bdrill\b"
)
_FOLLOW_UP = ("deadline", "演示", "汇报", "@我", "会议", "截止", "review", "approval")


def _is_urgent(line: str) -> bool:
    if _NEGATED_RE.search(line) is not None:
        return False
    return (
        any(cue in line for cue in _URGENT)
        or _INCIDENT.search(line) is not None
        or _IMMINENT.search(line) is not None
    )


def default_decision_response(request: LLMRequest) -> str:
    """Produce a short assistant reply or a compact, reproducible reminder decision."""
    prompt = request.user_prompt.split("\n\n[EVENT]\n", 1)[-1].strip()
    if (
        request.priority == Priority.P0_FOREGROUND
        or request.source == EventSource.FOREGROUND_CHAT
        or request.metadata.get("semantic_mode") == "foreground"
    ):
        grounded_hint = request.metadata.get("grounded_reply_hint")
        if isinstance(grounded_hint, str) and grounded_hint.strip():
            return grounded_hint.strip()
        raw_query = request.metadata.get("raw_user_query")
        query_text = raw_query if isinstance(raw_query, str) and raw_query.strip() else prompt
        if "告警" in query_text:
            return "建议先核实告警是否影响生产服务，再联系值班同事。已确认的演练消息可以留到稍后的摘要里查看。"
        if "会议" in query_text:
            return "请发我今天的日程和各场会议的起止时间，我可以帮你标出冲突的时段，并建议哪些会议适合改期。"
        return "建议先处理影响线上服务或临近截止时间的事项，再集中查看其余消息。你可以把具体内容发来，我帮你逐项梳理。"

    folded = prompt.casefold()
    if any(_is_urgent(line) for line in folded.splitlines()):
        action, urgency = ReminderAction.INTERRUPT, 5
        title, reasoning = "紧急事项", "消息涉及紧急情况或服务异常，需要立即确认。"
    elif any(cue in folded for cue in _FOLLOW_UP):
        action, urgency = ReminderAction.DEFER_DIGEST, 3
        title, reasoning = "待跟进事项", "有需要跟进的安排，可在下次摘要中查看。"
    else:
        action, urgency = ReminderAction.SILENT_LOG, 1
        title, reasoning = "日常消息", "未发现需要立即处理的事项。"

    return json.dumps(
        {
            "action": action,
            "urgency": urgency,
            "title": title,
            "summary": prompt[:120] or "无消息内容",
            "reasoning": reasoning,
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )


class ThrottledSimProvider:
    """Model prefill and decode separately, using only the injected clock for timing."""

    def __init__(
        self,
        clock: Clock,
        name: str = "sim-local-arc130t",
        ttft_ms: float = 280.0,
        prefill_tokens_per_sec: float = 350.0,
        decode_tokens_per_sec: float = 26.0,
        default_output_tokens: int = 48,
        response_builder: Callable[[LLMRequest], str] | None = None,
    ) -> None:
        if ttft_ms < 0 or prefill_tokens_per_sec <= 0 or decode_tokens_per_sec <= 0:
            raise ValueError("TTFT must be nonnegative and token rates must be positive")
        if default_output_tokens < 1:
            raise ValueError("default_output_tokens must be positive")
        self._clock = clock
        self._name = name
        self._ttft_ms = ttft_ms
        self._prefill_tokens_per_sec = prefill_tokens_per_sec
        self._decode_interval = 1.0 / decode_tokens_per_sec
        self._default_output_tokens = default_output_tokens
        self._response_builder = response_builder or default_decision_response

        self.started_requests = 0
        self.completed_requests = 0
        self.cancelled_requests = 0
        self.wasted_tokens_from_cancelled = 0
        self.active_streams = 0
        self.max_observed_concurrency = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens_generated = 0

    @property
    def name(self) -> str:
        return self._name

    async def stream_generate(self, request: LLMRequest) -> AsyncIterator[LLMChunk]:
        prompt_tokens = request.estimate_prompt_tokens()
        emitted = 0
        self.started_requests += 1
        self.active_streams += 1
        self.max_observed_concurrency = max(self.max_observed_concurrency, self.active_streams)
        self.total_prompt_tokens += prompt_tokens
        try:
            prefill_ms = prompt_tokens / self._prefill_tokens_per_sec * 1000.0
            await self._clock.sleep((self._ttft_ms + prefill_ms) / 1000.0)
            text = self._response_builder(request)
            target = int(request.metadata.get("sim_output_tokens", self._default_output_tokens))
            count = min(len(text), request.max_tokens, max(1, target))

            # Integer boundaries preserve every character, even for uneven splits.
            start = 0
            for index in range(count - 1):
                end = (index + 1) * len(text) // count
                chunk = LLMChunk(
                    request_id=request.request_id,
                    delta=text[start:end],
                    token_index=index,
                    timestamp_ms=self._clock.now_ms(),
                )
                emitted += 1
                self.total_completion_tokens_generated += 1
                yield chunk
                start = end
                await self._clock.sleep(self._decode_interval)

            final = LLMChunk(
                request_id=request.request_id,
                delta=text[start:],
                token_index=max(0, count - 1),
                timestamp_ms=self._clock.now_ms(),
                is_final=True,
                prompt_tokens=prompt_tokens,
                completion_tokens=count,
            )
            if final.delta:
                self.total_completion_tokens_generated += 1
            self.completed_requests += 1
        except (asyncio.CancelledError, GeneratorExit):
            self.cancelled_requests += 1
            self.wasted_tokens_from_cancelled += prompt_tokens + emitted
            raise
        finally:
            self.active_streams -= 1

        # A consumer may stop as soon as it sees the final chunk.
        yield final
