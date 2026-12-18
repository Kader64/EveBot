"""Audio output to a Discord voice client.

A single ``MixerSource`` is read by discord.py's player thread every 20 ms. It mixes the spoken reply
(which can be ducked: faded down while people talk) with short effects such as the activation sound,
so an effect never interrupts speech. The source ends by itself when nothing is left to play.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import Callable

import discord
import numpy as np

from evebot.config import AudioConfig
from evebot.speech.audio import FRAME_BYTES

log = logging.getLogger(__name__)
_SILENCE = bytes(FRAME_BYTES)


class MixerSource(discord.AudioSource):
    """Mixes speech and effects. Speech goes through a jitter buffer: playback of a reply starts only once\n    ``prebuffer_ms`` of audio is queued, and after an underrun (TTS slower than real time) it pauses cleanly\n    until ``rebuffer_ms`` is queued again instead of stuttering frame by frame."""

    def __init__(self, gain: float, fade_step: float, prebuffer_ms: int = 600, rebuffer_ms: int = 400):
        self._prebuffer = int(prebuffer_ms / 20) * FRAME_BYTES
        self._rebuffer = int(rebuffer_ms / 20) * FRAME_BYTES
        self._buffering = True
        self._threshold = self._prebuffer
        self._lock = threading.Lock()
        self._speech = bytearray()
        self._effects = bytearray()
        self._speech_open = False
        self._speech_finished = False
        self._on_done: Callable[[], None] | None = None
        self._gain = self._target = gain
        self._step = fade_step
        self.ended = False

    @property
    def speech_open(self) -> bool:
        return self._speech_open

    def _close_speech(self) -> Callable[[], None] | None:
        self._speech_open = False
        cb, self._on_done = self._on_done, None
        return cb

    def begin_speech(self, on_done: Callable[[], None]) -> bool:
        with self._lock:
            if self.ended:
                return False
            old = self._close_speech() if self._speech_open else None
            self._speech.clear()
            self._buffering, self._threshold = True, self._prebuffer
            self._speech_open, self._speech_finished, self._on_done = True, False, on_done
        if old:
            old()
        return True

    def write_speech(self, pcm: bytes) -> None:
        with self._lock:
            if self._speech_open:
                self._speech += pcm

    def finish_speech(self) -> None:
        with self._lock:
            self._speech_finished = True

    def abort_speech(self) -> None:
        with self._lock:
            self._speech.clear()
            cb = self._close_speech() if self._speech_open else None
        if cb:
            cb()

    def add_effect(self, pcm: bytes) -> bool:
        with self._lock:
            if self.ended:
                return False
            self._effects += pcm
            return True

    def set_target(self, gain: float) -> None:
        self._target = gain

    def stop(self) -> None:
        with self._lock:
            self.ended = True
            self._speech.clear()
            self._effects.clear()
            cb = self._close_speech() if self._speech_open else None
        if cb:
            cb()

    def read(self) -> bytes:
        done_cb = None
        with self._lock:
            if self.ended:
                return b""
            speech = None
            if self._speech_open:
                if self._buffering and (len(self._speech) >= self._threshold or self._speech_finished):
                    self._buffering = False
                if self._buffering:
                    speech = _SILENCE
                elif len(self._speech) >= FRAME_BYTES:
                    speech = bytes(self._speech[:FRAME_BYTES])
                    del self._speech[:FRAME_BYTES]
                elif self._speech_finished:
                    speech = bytes(self._speech).ljust(FRAME_BYTES, b"\x00") if self._speech else None
                    self._speech.clear()
                else:
                    # Underrun: wait until a safe amount of audio is buffered again.
                    self._buffering, self._threshold = True, self._rebuffer
                    speech = _SILENCE
                if self._speech_finished and not self._speech:
                    done_cb = self._close_speech()
            effect = None
            if self._effects:
                effect = bytes(self._effects[:FRAME_BYTES]).ljust(FRAME_BYTES, b"\x00")
                del self._effects[:FRAME_BYTES]
            if speech is None and effect is None and not self._speech_open:
                self.ended = True
                frame = b""
            else:
                frame = self._mix(speech, effect)
        if done_cb:
            done_cb()
        return frame

    def _mix(self, speech: bytes | None, effect: bytes | None) -> bytes:
        self._gain += max(-self._step, min(self._step, self._target - self._gain))
        out = np.zeros(FRAME_BYTES // 2, dtype=np.int32)
        if speech is not None:
            out += (np.frombuffer(speech, dtype=np.int16) * self._gain).astype(np.int32)
        if effect is not None:
            out += np.frombuffer(effect, dtype=np.int16)
        return np.clip(out, -32768, 32767).astype(np.int16).tobytes()

    def is_opus(self) -> bool:
        return False


class SpeechStream:
    """Handle for one spoken reply."""

    def __init__(self, source: MixerSource, done: asyncio.Event):
        self._source, self._done = source, done

    def enqueue(self, pcm: bytes) -> None:
        self._source.write_speech(pcm)

    def finish(self) -> None:
        self._source.finish_speech()

    async def wait_done(self) -> None:
        await self._done.wait()


class AudioPlayback:
    def __init__(self, voice_client, cfg: AudioConfig):
        self.vc = voice_client
        self._source: MixerSource | None = None
        self._ducked = False
        self._duck_volume = cfg.duck_volume
        self._prebuffer_ms = getattr(cfg, "speech_prebuffer_ms", 600)
        self._rebuffer_ms = getattr(cfg, "speech_rebuffer_ms", 400)
        self._step = (1.0 - cfg.duck_volume) / max(1.0, cfg.duck_fade_ms / 20)

    @property
    def speaking(self) -> bool:
        return bool(self._source and not self._source.ended and self._source.speech_open)

    def _gain(self) -> float:
        return self._duck_volume if self._ducked else 1.0

    def _start(self, source: MixerSource) -> None:
        if not self.vc.is_connected():
            return
        if self.vc.is_playing():
            self._stop_player()
        self._source = source
        self.vc.play(source, after=lambda err: log.error("Playback error: %s", err) if err else None)

    def _stop_player(self) -> None:
        try:
            # VoiceRecvClient.stop() would also stop listening; only stop playing.
            (getattr(self.vc, "stop_playing", None) or self.vc.stop)()
        except Exception:
            log.exception("Failed to stop playback")

    def open_speech(self) -> SpeechStream:
        loop = asyncio.get_running_loop()
        done = asyncio.Event()

        def on_done() -> None:
            loop.call_soon_threadsafe(done.set)

        source = self._source
        if source is None or not source.begin_speech(on_done):
            source = MixerSource(self._gain(), self._step, self._prebuffer_ms, self._rebuffer_ms)
            source.begin_speech(on_done)
            self._start(source)
        return SpeechStream(source, done)

    def play_effect(self, pcm: bytes) -> None:
        source = self._source
        if source is None or not source.add_effect(pcm):
            source = MixerSource(self._gain(), self._step, self._prebuffer_ms, self._rebuffer_ms)
            source.add_effect(pcm)
            self._start(source)

    def set_duck(self, ducked: bool) -> None:
        self._ducked = ducked
        if self._source:
            self._source.set_target(self._gain())

    def stop_speech(self) -> None:
        if self._source:
            self._source.abort_speech()

    def stop(self) -> None:
        if self._source:
            self._source.stop()
        self._source = None
        if self.vc.is_connected() and self.vc.is_playing():
            self._stop_player()
