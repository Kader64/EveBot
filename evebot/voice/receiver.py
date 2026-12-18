"""Voice receive: Discord sink -> per-user VAD and utterance segmentation."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable

import numpy as np
import soxr
from discord.ext import voice_recv

from evebot.config import AudioConfig
from evebot.speech.vad import SileroVAD, Utterance, UtteranceSegmenter

log = logging.getLogger(__name__)

TICK_S = 0.05
IDLE_EVICT_S = 300.0


class EveSink(voice_recv.AudioSink):
    """Receives decoded 48 kHz stereo PCM on voice-recv's router thread; downmixes and resamples to 16 kHz.

    While ``is_active()`` is false (the bot is answering) incoming audio is discarded immediately."""

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        on_pcm: Callable[[int, str, np.ndarray], None],
        is_active: Callable[[], bool],
    ):
        super().__init__()
        self._loop, self._on_pcm, self._is_active = loop, on_pcm, is_active
        self._resamplers: dict[int, soxr.ResampleStream] = {}

    def wants_opus(self) -> bool:
        return False

    def write(self, user, data) -> None:
        if not self._is_active() or user is None or getattr(user, "bot", False) or not data.pcm:
            return
        stereo = np.frombuffer(data.pcm, dtype=np.int16)
        if stereo.size < 2:
            return
        mono = stereo.reshape(-1, 2).mean(axis=1).astype(np.int16)
        rs = self._resamplers.get(user.id)
        if rs is None:
            rs = self._resamplers[user.id] = soxr.ResampleStream(48000, 16000, 1, dtype="int16")
        pcm16k = rs.resample_chunk(mono)
        if pcm16k.size:
            name = getattr(user, "display_name", None) or getattr(user, "name", str(user.id))
            try:
                self._loop.call_soon_threadsafe(self._on_pcm, user.id, name, pcm16k)
            except RuntimeError:
                pass

    def cleanup(self) -> None:
        self._resamplers.clear()

    @voice_recv.AudioSink.listener()
    def on_voice_member_disconnect(self, member, ssrc) -> None:
        self._resamplers.pop(member.id, None)


class VoiceReceiver:
    """Owns one ``UtteranceSegmenter`` per speaking user."""

    def __init__(
        self,
        vad: SileroVAD,
        cfg: AudioConfig,
        *,
        get_end_silence_ms: Callable[[int], float],
        on_utterance: Callable[[Utterance], None],
    ):
        self.vad, self.cfg = vad, cfg
        self._end_silence_ms = get_end_silence_ms
        self._on_utterance = on_utterance
        self._streams: dict[int, UtteranceSegmenter] = {}
        self._task: asyncio.Task | None = None
        self._active = True

    def is_active(self) -> bool:
        return self._active

    def pause(self) -> None:
        """Stop listening: incoming audio is dropped and all partially recorded utterances are discarded."""
        self._active = False
        self._streams.clear()

    def resume(self) -> None:
        """Start listening again with clean VAD state."""
        self._streams.clear()
        self._active = True

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._tick_loop(), name="receiver-tick")

    async def stop(self) -> None:
        task, self._task = self._task, None
        if task:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        self._streams.clear()

    def _segmenter(self, uid: int, name: str) -> UtteranceSegmenter:
        seg = self._streams.get(uid)
        if seg is None:
            c = self.cfg
            seg = self._streams[uid] = UtteranceSegmenter(
                self.vad.new_stream(),
                user_id=uid,
                username=name,
                threshold=c.vad_threshold,
                min_speech_ms=c.vad_min_speech_ms,
                pre_roll_ms=c.vad_pre_roll_ms,
                max_utterance_ms=c.max_utterance_ms,
                get_end_silence_ms=lambda u=uid: self._end_silence_ms(u),
                on_utterance=self._on_utterance,
            )
        seg.username = name
        return seg

    def on_pcm(self, uid: int, name: str, pcm16k: np.ndarray) -> None:
        if not self._active:
            return
        try:
            self._segmenter(uid, name).feed(pcm16k)
        except Exception:
            log.exception("Audio processing error for user %s", uid)

    def is_speaking(self, uid: int) -> bool:
        seg = self._streams.get(uid)
        return bool(seg and seg.in_speech)

    async def _tick_loop(self) -> None:
        while True:
            await asyncio.sleep(TICK_S)
            now = time.monotonic()
            for uid, seg in list(self._streams.items()):
                try:
                    seg.tick(now)
                except Exception:
                    log.exception("Segmenter tick failed for %s", uid)
                if not seg.in_speech and now - seg.last_audio > IDLE_EVICT_S:
                    del self._streams[uid]
