"""Turns a text request into speech: LLM stream -> sentences -> TTS stream -> playback.

LLM generation and synthesis overlap: audio starts after the first sentence. When the LLM asks for a
tool (voice action), it is executed through the ActionRegistry and its result is fed back.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from evebot.actions.base import ActionContext
from evebot.actions.registry import ActionRegistry
from evebot.brain.llm import ChatMessage, NIMClient, ToolCall
from evebot.brain.memory import ConversationMemory
from evebot.brain.persona import build_messages
from evebot.brain.text import SentenceSplitter, ThinkFilter, clean_for_tts
from evebot.speech.audio import DISCORD_RATE, StreamResampler
from evebot.speech.tts import TTSClient, TTSError

log = logging.getLogger(__name__)

MAX_TOOL_ROUNDS = 3
SENTENCE_GAP = bytes(int(0.08 * DISCORD_RATE) * 4)


class SpeechStream(Protocol):
    def enqueue(self, pcm: bytes) -> None: ...
    def finish(self) -> None: ...
    async def wait_done(self) -> None: ...


@dataclass(slots=True)
class ReplyRequest:
    user_id: int
    username: str
    text: str
    started: float = field(default_factory=time.monotonic)  # when the user stopped speaking
    context: ActionContext | None = None


@dataclass(slots=True)
class ReplyResult:
    ok: bool
    text: str = ""
    error: str = ""


class Replier:
    def __init__(self, llm: NIMClient, tts: TTSClient, actions: ActionRegistry):
        self.llm, self.tts, self.actions = llm, tts, actions

    async def reply(
        self,
        req: ReplyRequest,
        memory: ConversationMemory,
        open_stream: Callable[[], Awaitable[SpeechStream]],
        on_first_audio: Callable[[], None] | None = None,
    ) -> ReplyResult:
        user_msg = ChatMessage.from_user(req.user_id, req.username, req.text)
        messages = build_messages(memory.history(), user_msg)
        spoken: list[str] = []
        sentences: asyncio.Queue[str | None] = asyncio.Queue()
        marks: dict[str, float] = {}

        async def produce() -> None:
            think, splitter = ThinkFilter(), SentenceSplitter(min_chars=60, first_min_chars=20, max_chars=260)
            try:
                for _ in range(MAX_TOOL_ROUNDS):
                    calls: list[ToolCall] = []
                    async for item in self.llm.stream(messages, self.actions.specs() or None):
                        if isinstance(item, ToolCall):
                            calls.append(item)
                            continue
                        marks.setdefault("llm_first_token", time.monotonic())
                        for s in splitter.feed(think.feed(item)):
                            await sentences.put(s)
                    for s in splitter.feed(think.flush()) + splitter.flush():
                        await sentences.put(s)
                    if not calls:
                        break
                    messages.append(ChatMessage.assistant_tool_calls(calls))
                    for call in calls:
                        log.info("Action requested: %s %s", call.name, call.arguments)
                        messages.append(ChatMessage.tool_result(call.id, await self.actions.run(call, req.context)))
            finally:
                await sentences.put(None)

        async def speak() -> None:
            stream: SpeechStream | None = None
            while (sentence := await sentences.get()) is not None:
                text = clean_for_tts(sentence)
                if not text:
                    continue
                resampler = StreamResampler(self.tts.cfg.sample_rate)
                t0, samples = time.monotonic(), 0
                try:
                    async for chunk in self.tts.stream(text):
                        samples += chunk.size
                        pcm = resampler.feed(chunk)
                        if not pcm:
                            continue
                        if stream is None:
                            stream = await open_stream()
                            marks["first_audio"] = time.monotonic()
                            if on_first_audio:
                                on_first_audio()
                        stream.enqueue(pcm)
                    tail = resampler.feed(np.zeros(0, dtype=np.int16), last=True)
                    if stream is not None:
                        stream.enqueue(tail + SENTENCE_GAP)
                    spoken.append(sentence)
                    gen_s, audio_s = time.monotonic() - t0, samples / self.tts.cfg.sample_rate
                    if audio_s:
                        log.info("TTS %.1fs audio in %.1fs (RTF %.2f)%s", audio_s, gen_s, gen_s / audio_s,
                                 " - SLOWER THAN REAL TIME" if gen_s > audio_s else "")
                except TTSError as e:
                    log.error("TTS failed for %r: %s", text[:60], e)
            if stream is not None:
                stream.finish()
                await stream.wait_done()

        try:
            try:
                async with asyncio.TaskGroup() as tg:
                    tg.create_task(produce())
                    tg.create_task(speak())
            except* Exception as eg:
                raise eg.exceptions[0] from None
        except asyncio.CancelledError:
            self._remember(memory, user_msg, spoken, interrupted=True)
            raise
        except Exception as e:
            log.error("Reply failed: %s", e)
            self._remember(memory, user_msg, spoken)
            return ReplyResult(False, error=str(e))

        if not spoken:
            return ReplyResult(False, error="no audio produced")
        self._remember(memory, user_msg, spoken)
        if "first_audio" in marks:
            log.info("Reply ok: first audio %.0fms after end of speech, llm first token %.0fms",
                     (marks["first_audio"] - req.started) * 1000,
                     (marks.get("llm_first_token", req.started) - req.started) * 1000)
        return ReplyResult(True, text=" ".join(spoken))

    @staticmethod
    def _remember(memory: ConversationMemory, user_msg: ChatMessage, spoken: list[str], interrupted: bool = False) -> None:
        if spoken:
            memory.add_turn(user_msg, ChatMessage.from_assistant(" ".join(spoken) + (" …" if interrupted else "")))
