"""One voice session per guild: listen -> transcribe -> wake word -> spoken reply -> listen again.

The session is strictly half-duplex, so the GPU never runs STT and TTS at the same time:

  LISTENING   audio is segmented by the VAD, every utterance is transcribed (English only).
              Wake word + enough words  -> the whole sentence is the request.
              Wake word alone           -> activation sound, the same user's next utterance is the request.
  RESPONDING  as soon as a request is accepted, listening is switched off completely (incoming audio is
              dropped before the VAD, nothing is transcribed). The LLM answer is synthesized and played;
              only after the last audio frame has been played does the bot start listening again.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import TYPE_CHECKING, Any

from evebot.actions.base import ActionContext
from evebot.brain.replier import ReplyRequest, ReplyResult
from evebot.speech import audio
from evebot.speech.audio import rms
from evebot.speech.vad import Utterance
from evebot.speech.wake import WakeWordMatcher
from evebot.voice.playback import AudioPlayback, SpeechStream
from evebot.voice.receiver import EveSink, VoiceReceiver

if TYPE_CHECKING:
    from evebot.bot import EveBot

log = logging.getLogger(__name__)

REPLY_TIMEOUT_S = 180.0


class GuildVoiceSession:
    def __init__(self, bot: EveBot, voice_client: Any):
        s = bot.settings
        self.bot, self.vc = bot, voice_client
        self.guild = voice_client.guild
        self.audio_cfg, self.wake_cfg = s.audio, s.wake
        self.playback = AudioPlayback(voice_client, s.audio)
        self.memory = bot.memory.get(self.guild.id)
        self.matcher = WakeWordMatcher(s.wake.words, s.wake.threshold)
        self.receiver = VoiceReceiver(
            bot.vad, s.audio, get_end_silence_ms=self._end_silence_ms, on_utterance=self._on_utterance
        )
        self._ack = audio.ack_sound(s.wake.ack_volume)
        self._error = audio.error_sound()
        self._utterances: asyncio.Queue[Utterance] = asyncio.Queue(maxsize=8)
        self._follow_up: tuple[int, float] | None = None  # (user id, deadline) after a bare wake word
        self._task: asyncio.Task | None = None
        self._responding = False
        self._stopped = False
        self.started_at = time.time()
        self.queries = 0

    async def start(self) -> None:
        self.receiver.start()
        self._task = asyncio.create_task(self._run(), name="voice-session")
        self.vc.listen(EveSink(asyncio.get_running_loop(), self.receiver.on_pcm, self.receiver.is_active))
        log.info("Voice session started in %s", self.guild.name)

    async def stop(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        task, self._task = self._task, None
        if task and not task.done():
            task.cancel()
        if task:
            await asyncio.gather(task, return_exceptions=True)
        try:
            if self.vc.is_listening():
                self.vc.stop_listening()
        except Exception:
            log.exception("stop_listening failed")
        self.playback.stop()
        await self.receiver.stop()
        await self.memory.save()
        log.info("Voice session stopped in %s", self.guild.name)

    # ------------------------------------------------------------------ listening

    def _end_silence_ms(self, uid: int) -> float:
        return self.audio_cfg.command_silence_ms if self._following_up(uid) else self.audio_cfg.silence_ms

    def _following_up(self, uid: int) -> bool:
        fu = self._follow_up
        return bool(fu and fu[0] == uid and (time.monotonic() < fu[1] or self.receiver.is_speaking(uid)))

    def _on_utterance(self, utt: Utterance) -> None:
        if self._utterances.full():
            self._utterances.get_nowait()
        self._utterances.put_nowait(utt)

    def _drain_utterances(self) -> None:
        while not self._utterances.empty():
            self._utterances.get_nowait()

    async def _run(self) -> None:
        """The only loop of the session. A reply is awaited right here, so while the bot answers nothing
        is listened to or transcribed."""
        while True:
            utt = await self._utterances.get()
            try:
                req = await self._handle(utt)
                if req is not None:
                    await self._respond(req)
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("Utterance handling failed")

    async def _handle(self, utt: Utterance) -> ReplyRequest | None:
        """Transcribes one utterance; returns a request if the bot should answer it."""
        if utt.speech_ms < self.audio_cfg.min_utterance_ms or rms(utt.to_numpy()) < self.audio_cfg.min_rms:
            return None
        result = await self.bot.stt.transcribe(utt.pcm)
        if not result.text:
            return None
        match = self.matcher.match(result.text)
        if match.matched:
            log.info("Wake word %r from %s: %r", match.token, utt.username, result.text)
            self.playback.play_effect(self._ack)
            if len(match.rest_words) >= self.wake_cfg.min_query_words:
                self._follow_up = None
                return self._make_request(utt, result.text)
            self._follow_up = (utt.user_id, time.monotonic() + self.wake_cfg.follow_up_timeout_ms / 1000)
            return None
        if self._follow_up and self._follow_up[0] == utt.user_id and utt.started_at < self._follow_up[1]:
            self._follow_up = None
            return self._make_request(utt, result.text)
        log.debug("No wake word in %r", result.text)
        return None

    def _make_request(self, utt: Utterance, text: str) -> ReplyRequest:
        ctx = ActionContext(self.bot, self.guild, self.guild.get_member(utt.user_id), self.vc.channel)
        self.queries += 1
        return ReplyRequest(utt.user_id, utt.username, text, started=utt.ended_at, context=ctx)

    # ------------------------------------------------------------------ responding

    async def _open_stream(self) -> SpeechStream:
        return self.playback.open_speech()

    async def _respond(self, req: ReplyRequest) -> None:
        log.info("Request from %s: %r", req.username, req.text)
        # Deaf from here on: audio is dropped before the VAD and every half-finished or queued utterance is lost.
        self._responding = True
        self.receiver.pause()
        self._drain_utterances()
        try:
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
        finally:
            # The reply has been played to the end (or failed): start listening from scratch.
            self._drain_utterances()
            self._follow_up = None
            self._responding = False
            self.receiver.resume()
            log.debug("Listening again")

    def status(self) -> dict[str, Any]:
        return {
            "channel": getattr(self.vc.channel, "name", None),
            "state": "responding" if self._responding else "listening",
            "queries": self.queries,
            "memory_turns": len(self.memory),
            "uptime_s": int(time.time() - self.started_at),
        }
