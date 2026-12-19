"""Turns a text request into speech: LLM stream -> sentences -> TTS stream -> playback.

LLM generation and synthesis overlap: audio starts after the first sentence. The same LLM call may
instead answer with a command (see ``brain.routing``); the Replier then returns the intent without
speaking and leaves executing it, and the recorded answer, to the voice pipeline.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from contextlib import aclosing
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from evebot.brain.llm import ChatMessage, NIMClient, ToolCall
from evebot.brain.memory import ConversationMemory
from evebot.brain.persona import build_messages
from evebot.brain.routing import CommandIntent, IntentRouter
from evebot.brain.text import SentenceSplitter, ThinkFilter, clean_for_tts
from evebot.speech.audio import DISCORD_RATE, StreamResampler
from evebot.speech.tts import TTSClient, TTSError

log = logging.getLogger(__name__)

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
    context: object | None = None  # opaque: handed to the IntentRouter and the command executor


@dataclass(slots=True)
class ReplyResult:
    ok: bool
    text: str = ""
    error: str = ""
    command: CommandIntent | None = None  # set when the model chose a command instead of speaking


class Replier:
    def __init__(self, llm: NIMClient, tts: TTSClient, router: IntentRouter | None = None):
        self.llm, self.tts, self.router = llm, tts, router

    async def reply(
        self,
        req: ReplyRequest,
        memory: ConversationMemory,
        open_stream: Callable[[], Awaitable[SpeechStream]],
        on_first_audio: Callable[[], None] | None = None,
    ) -> ReplyResult:
        user_msg = ChatMessage.from_user(req.user_id, req.username, req.text)
        plan = self.router.plan(req.context) if self.router else None
        messages = build_messages(memory.history(), user_msg, plan.system_prompt if plan else None)
        spoken: list[str] = []
        commands: list[CommandIntent] = []
        sentences: asyncio.Queue[str | None] = asyncio.Queue()
        marks: dict[str, float] = {}

        async def produce() -> None:
            think, splitter = ThinkFilter(), SentenceSplitter(min_chars=60, first_min_chars=20, max_chars=260)
            tag_parser = plan.new_tag_parser() if plan else None
            queued = 0

            async def emit(text: str) -> None:
                nonlocal queued
                for s in splitter.feed(text):
                    queued += 1
                    await sentences.put(s)

            try:
                async with aclosing(self.llm.stream(messages, plan.tools if plan else None)) as events:
                    async for item in events:
                        if isinstance(item, ToolCall):
                            intent = plan.intent_from_tool(item) if plan else None
                            if intent is not None and queued:
                                log.warning("Command %s ignored: the model had already started speaking", item.name)
                            elif intent is not None:
                                commands.append(intent)
                                return
                            continue
                        marks.setdefault("llm_first_token", time.monotonic())
                        text = think.feed(item)
                        if tag_parser:
                            text, intent = tag_parser.feed(text)
                            if intent is not None:
                                commands.append(intent)
                                return
                        await emit(text)
                text = think.flush()
                if tag_parser:
                    text, intent = tag_parser.feed(text)
                    if intent is not None:
                        commands.append(intent)
                        return
                    text += tag_parser.finish()
                await emit(text)
                for s in splitter.flush():
                    await sentences.put(s)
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

        if commands:
            log.info("Voice command intent: %s %s", commands[0].name, commands[0].args)
            return ReplyResult(True, command=commands[0])  # not remembered: keeps the persona's memory clean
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
