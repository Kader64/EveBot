"""NVIDIA NIM client (OpenAI-compatible, streaming) with automatic model fallback.

Fallback chain: current model -> healthy others -> unhealthy others. Three consecutive failures mark a
model unhealthy and a successful fallback is promoted to current. A stream can only fall back before
its first token. Tool calls (for voice actions) are streamed back as ``ToolCall`` events.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Literal

import httpx

from evebot.config import AIConfig

log = logging.getLogger(__name__)

_RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}
UNHEALTHY_AFTER = 3


@dataclass(slots=True)
class ToolCall:
    id: str
    name: str
    arguments: str  # JSON text


@dataclass(slots=True)
class ChatMessage:
    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    user_id: int | None = None
    username: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None

    def to_openai(self) -> dict:
        if self.role == "tool":
            return {"role": "tool", "tool_call_id": self.tool_call_id, "content": self.content}
        if self.role == "assistant" and self.tool_calls:
            return {
                "role": "assistant",
                "content": self.content or None,
                "tool_calls": [
                    {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
                    for c in self.tool_calls
                ],
            }
        content = f"[{self.username}]: {self.content}" if self.role == "user" and self.username else self.content
        return {"role": self.role, "content": content}

    @classmethod
    def from_user(cls, user_id: int, username: str, content: str) -> ChatMessage:
        return cls("user", content, user_id, username)

    @classmethod
    def from_assistant(cls, content: str) -> ChatMessage:
        return cls("assistant", content)

    @classmethod
    def system(cls, content: str) -> ChatMessage:
        return cls("system", content)

    @classmethod
    def assistant_tool_calls(cls, calls: list[ToolCall]) -> ChatMessage:
        return cls("assistant", tool_calls=calls)

    @classmethod
    def tool_result(cls, call_id: str, content: str) -> ChatMessage:
        return cls("tool", content, tool_call_id=call_id)


@dataclass(slots=True)
class ModelHealth:
    consecutive_failures: int = 0
    healthy: bool = True
    last_error: str = ""


class NIMError(Exception):
    def __init__(self, message: str, *, retryable: bool = True):
        super().__init__(message)
        self.retryable = retryable


class AllModelsFailed(RuntimeError):
    pass


class NIMClient:
    def __init__(self, cfg: AIConfig):
        self.cfg = cfg
        self._client: httpx.AsyncClient | None = None
        self._health = {m: ModelHealth() for m in cfg.all_models}
        self._current = cfg.primary_model
        self._lock = asyncio.Lock()

    async def start(self) -> None:
        self._client = httpx.AsyncClient(
            base_url=self.cfg.nim_base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {self.cfg.nim_api_key.get_secret_value()}"},
            timeout=httpx.Timeout(self.cfg.request_timeout_s, connect=5.0),
        )

    async def close(self) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None

    @property
    def current_model(self) -> str:
        return self._current

    def set_model(self, name: str) -> None:
        if name not in self._health:
            raise ValueError(f"Unknown model: {name}")
        self._current = name

    def model_status(self) -> dict[str, ModelHealth]:
        return dict(self._health)

    def _model_order(self) -> list[str]:
        others = [m for m in self._health if m != self._current]
        return [self._current, *(m for m in others if self._health[m].healthy),
                *(m for m in others if not self._health[m].healthy)]

    async def _record_success(self, model: str) -> None:
        async with self._lock:
            h = self._health[model]
            h.consecutive_failures, h.healthy, h.last_error = 0, True, ""
            if model != self._current:
                log.info("Promoting %s to primary (was %s)", model, self._current)
                self._current = model

    async def _record_failure(self, model: str, error: Exception) -> None:
        async with self._lock:
            h = self._health[model]
            h.consecutive_failures += 1
            h.last_error = f"{type(error).__name__}: {error}"[:200]
            if h.consecutive_failures >= UNHEALTHY_AFTER and h.healthy:
                h.healthy = False
                log.warning("Model %s marked unhealthy", model)
            if model == self._current:
                for m, other in self._health.items():
                    if m != model and other.healthy:
                        log.warning("Falling back from %s to %s", model, m)
                        self._current = m
                        break

    async def stream(self, messages: list[ChatMessage], tools: list[dict] | None = None) -> AsyncIterator[str | ToolCall]:
        """Yield text deltas and tool calls, retrying and falling back until the first token arrives."""
        last: Exception | None = None
        for model in self._model_order():
            for attempt in range(self.cfg.max_retries_per_model + 1):
                started = False
                try:
                    async for item in self._stream_once(model, messages, tools):
                        if not started:
                            started = True
                            await self._record_success(model)
                        yield item
                    if not started:
                        raise NIMError("empty response")
                    return
                except NIMError as e:
                    last = e
                    if started:
                        log.error("Stream from %s broke mid-answer: %s", model, e)
                        await self._record_failure(model, e)
                        return
                    log.warning("Model %s attempt %d failed: %s", model, attempt + 1, e)
                    if not e.retryable:
                        break
                    if attempt < self.cfg.max_retries_per_model:
                        delay = self.cfg.retry_backoff_base_s * 2**attempt
                        await asyncio.sleep(delay * (0.5 + random.random() / 2))
            await self._record_failure(model, last or RuntimeError("unknown"))
        raise AllModelsFailed(f"All NIM models failed. Last error: {last}")

    async def _stream_once(self, model: str, messages: list[ChatMessage], tools: list[dict] | None) -> AsyncIterator[str | ToolCall]:
        payload = {
            "model": model,
            "messages": [m.to_openai() for m in messages],
            "max_tokens": self.cfg.max_tokens,
            "temperature": self.cfg.temperature,
            "top_p": self.cfg.top_p,
            "stream": True,
        }
        if tools:
            payload["tools"], payload["tool_choice"] = tools, "auto"
        calls: dict[int, dict[str, str]] = {}
        first = True
        try:
            async with self._client.stream("POST", "/chat/completions", json=payload) as resp:
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode("utf-8", "replace")[:300]
                    raise NIMError(f"HTTP {resp.status_code}: {body}", retryable=resp.status_code in _RETRYABLE_STATUS)
                lines = resp.aiter_lines()
                while True:
                    try:
                        if first:
                            line = await asyncio.wait_for(lines.__anext__(), self.cfg.first_token_timeout_s)
                        else:
                            line = await lines.__anext__()
                    except StopAsyncIteration:
                        break
                    except TimeoutError as e:
                        raise NIMError(f"no data within {self.cfg.first_token_timeout_s}s") from e
                    line = line.strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        delta = (json.loads(data).get("choices") or [{}])[0].get("delta") or {}
                    except ValueError:
                        continue
                    if delta.get("content"):
                        first = False
                        yield delta["content"]
                    for tc in delta.get("tool_calls") or []:
                        first = False
                        slot = calls.setdefault(tc.get("index", 0), {"id": "", "name": "", "arguments": ""})
                        fn = tc.get("function") or {}
                        slot["id"] = tc.get("id") or slot["id"]
                        slot["name"] = fn.get("name") or slot["name"]
                        slot["arguments"] += fn.get("arguments") or ""
        except httpx.HTTPError as e:
            raise NIMError(f"{type(e).__name__}: {e}") from e
        for index in sorted(calls):
            c = calls[index]
            yield ToolCall(c["id"] or f"call_{index}", c["name"], c["arguments"] or "{}")
