"""One voice session per guild: listen -> transcribe -> wake word -> request queue -> spoken reply.

Every utterance of every user is transcribed (English only). When it contains the wake word anywhere:
  - "stop"-style command  -> stop talking and clear the queue
  - enough words          -> the whole sentence is queued as a request
  - wake word alone       -> activation sound, then the same user's next utterance is the request
Requests are answered one at a time; the bot keeps listening while it talks and only ducks its volume
while somebody is speaking.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import TYPE_CHECKING, Any

from evebot.actions.base import ActionContext
from evebot.brain.intents import StopIntent
from evebot.brain.replier import ReplyRequest, ReplyResult
from evebot.speech import audio
from evebot.speech.audio import rms
from evebot.speech.vad import Utterance
from evebot.speech.wake import WakeMatch, WakeWordMatcher
from evebot.voice.playback import AudioPlayback, SpeechStream
from evebot.voice.receiver import EveSink, VoiceReceiver

if TYPE_CHECKING:
    from evebot.bot import EveBot

log = logging.getLogger(__name__)

REPLY_TIMEOUT_S = 180.0
DUCK_POLL_S = 0.05


class GuildVoiceSession:
    def __init__(self, bot: EveBot, voice_client: Any):
        s = bot.settings
        self.bot, self.vc = bot, voice_client
        self.guild = voice_client.guild
        self.audio_cfg, self.wake_cfg = s.audio, s.wake
        self.playback = AudioPlayback(voice_client, s.audio)
        self.memory = bot.memory.get(self.guild.id)
        self.matcher = WakeWordMatcher(s.wake.words, s.wake.threshold)
        self.stop_intent = StopIntent(s.wake.stop_words, s.wake.stop_max_words)
        self.receiver = VoiceReceiver(
            bot.vad, s.audio, get_end_silence_ms=self._end_silence_ms, on_utterance=self._on_utterance
        )
        self._ack = audio.ack_sound(s.wake.ack_volume)
        self._error = audio.error_sound()
        self._utterances: asyncio.Queue[Utterance] = asyncio.Queue(maxsize=8)
        self._requests: asyncio.Queue[ReplyRequest] = asyncio.Queue(maxsize=s.wake.queue_max)
        self._follow_up: tuple[int, float] | None = None  # (user id, deadline) after a bare wake word
        self._reply_task: asyncio.Task | None = None
        self._tasks: list[asyncio.Task] = []
        self._stopped = False
        self.started_at = time.time()
        self.queries = 0

    async def start(self) -> None:
        self.receiver.start()
        self._tasks = [
            asyncio.create_task(self._listen_loop(), name="listen"),
            asyncio.create_task(self._reply_loop(), name="reply"),
            asyncio.create_task(self._duck_loop(), name="duck"),
        ]
        self.vc.listen(EveSink(asyncio.get_running_loop(), self.receiver.on_pcm))
        log.info("Voice session started in %s", self.guild.name)

    async def stop(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        tasks = [*self._tasks, self._reply_task]
        for task in tasks:
            if task and not task.done():
                task.cancel()
        await asyncio.gather(*(t for t in tasks if t), return_exceptions=True)
        try:
            if self.vc.is_listening():
                self.vc.stop_listening()
        except Exception:
            log.exception("stop_listening failed")
        self.playback.stop()
        await self.receiver.stop()
        await self.memory.save()
        log.info("Voice session stopped in %s", self.guild.name)

    def _end_silence_ms(self, uid: int) -> float:
        return self.audio_cfg.command_silence_ms if self._following_up(uid) else self.audio_cfg.silence_ms

    def _following_up(self, uid: int) -> bool:
        fu = self._follow_up
        return bool(fu and fu[0] == uid and (time.monotonic() < fu[1] or self.receiver.is_speaking(uid)))

    def _on_utterance(self, utt: Utterance) -> None:
        if self._utterances.full():
            self._utterances.get_nowait()
        self._utterances.put_nowait(utt)

    async def _listen_loop(self) -> None:
        while True:
            utt = await self._utterances.get()
            try:
                await self._handle(utt)
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("Utterance handling failed")

    async def _handle(self, utt: Utterance) -> None:
        if utt.speech_ms < self.audio_cfg.min_utterance_ms or rms(utt.to_numpy()) < self.audio_cfg.min_rms:
            return
        result = await self.bot.stt.transcribe(utt.pcm)
        if not result.text:
            return
        match = self.matcher.match(result.text)
        if match.matched:
            self._on_wake(utt, result.text, match)
        elif self._follow_up and self._follow_up[0] == utt.user_id and utt.started_at < self._follow_up[1]:
            self._follow_up = None
            self._enqueue(utt, result.text)
        else:
            log.debug("No wake word in %r", result.text)

    def _on_wake(self, utt: Utterance, text: str, match: WakeMatch) -> None:
        log.info("Wake word %r from %s: %r", match.token, utt.username, text)
        if self.stop_intent.matches(text, match.rest_words):
            log.info("Stop command from %s", utt.username)
            self._follow_up = None
            self._stop_all()
            return
        self.playback.play_effect(self._ack)
        if len(match.rest_words) >= self.wake_cfg.min_query_words:
            self._follow_up = None
            self._enqueue(utt, text)
        else:
            self._follow_up = (utt.user_id, time.monotonic() + self.wake_cfg.follow_up_timeout_ms / 1000)

    def _enqueue(self, utt: Utterance, text: str) -> None:
        ctx = ActionContext(self.bot, self.guild, self.guild.get_member(utt.user_id), self.vc.channel)
        req = ReplyRequest(utt.user_id, utt.username, text, started=utt.ended_at, context=ctx)
        try:
            self._requests.put_nowait(req)
        except asyncio.QueueFull:
            log.warning("Request queue full; dropped request from %s", utt.username)
            return
        self.queries += 1

    def _stop_all(self) -> None:
        while not self._requests.empty():
            self._requests.get_nowait()
        if self._reply_task and not self._reply_task.done():
            self._reply_task.cancel()
        self.playback.stop_speech()

    async def _reply_loop(self) -> None:
        while True:
            req = await self._requests.get()
            self._reply_task = asyncio.create_task(self._respond(req), name="respond")
            await asyncio.wait({self._reply_task})
            self._reply_task = None

    async def _open_stream(self) -> SpeechStream:
        return self.playback.open_speech()

    async def _respond(self, req: ReplyRequest) -> None:
        log.info("Request from %s: %r", req.username, req.text)
        try:
            async with asyncio.timeout(REPLY_TIMEOUT_S):
                result = await self.bot.replier.reply(req, self.memory, self._open_stream)
        except asyncio.CancelledError:
            self.playback.stop_speech()
            raise
        except Exception as e:
            log.exception("Reply crashed")
            result = ReplyResult(False, error=f"{type(e).__name__}: {e}")
        if result.ok:
            await self.memory.save()
        else:
            log.error("Reply failed: %s", result.error)
            self.playback.stop_speech()
            self.playback.play_effect(self._error)

    async def _duck_loop(self) -> None:
        window = self.audio_cfg.duck_release_ms / 1000
        while True:
            await asyncio.sleep(DUCK_POLL_S)
            self.playback.set_duck(self.receiver.anyone_talking(window))

    def status(self) -> dict[str, Any]:
        return {
            "channel": getattr(self.vc.channel, "name", None),
            "speaking": self.playback.speaking,
            "queued": self._requests.qsize(),
            "queries": self.queries,
            "memory_turns": len(self.memory),
            "uptime_s": int(time.time() - self.started_at),
        }
