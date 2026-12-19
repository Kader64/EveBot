"""Recorded voice answers for voice commands (no LLM or TTS at answer time).

Clips live in ``<dir>/<status>/*.wav`` (success, denied, not_found, failed). They are decoded once
at startup to Discord's PCM format; one is picked at random, never the same twice in a row.
Missing clips fall back to the built-in confirmation / error sounds.
"""

from __future__ import annotations

import logging
import random
import wave
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Protocol

import numpy as np

from evebot.commands.models import Status
from evebot.speech import audio

log = logging.getLogger(__name__)


class SpeechStream(Protocol):
    def enqueue(self, pcm: bytes) -> None: ...
    def finish(self) -> None: ...
    async def wait_done(self) -> None: ...


def decode_wav(path: Path, volume: float = 1.0) -> bytes:
    """16-bit PCM WAV (any rate, mono or stereo) -> 48 kHz stereo int16 bytes."""
    with wave.open(str(path), "rb") as wav:
        if wav.getsampwidth() != 2:
            raise ValueError("only 16-bit PCM WAV is supported")
        rate, channels = wav.getframerate(), wav.getnchannels()
        samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    if volume != 1.0:
        samples = samples * volume
    return audio.to_discord_pcm(np.clip(samples, -32768, 32767).astype(np.int16), rate)


class VoiceLineBank:
    def __init__(self, directory: Path, volume: float = 1.0):
        self.directory, self.volume = Path(directory), volume
        self._clips: dict[Status, list[bytes]] = {s: [] for s in Status}
        self._last: dict[Status, int] = {}
        self._fallback = {s: audio.ack_sound() if s is Status.OK else audio.error_sound() for s in Status}

    def load(self) -> None:
        for status in Status:
            clips = []
            for path in sorted((self.directory / status.value).glob("*.wav")):
                try:
                    clips.append(decode_wav(path, self.volume))
                except (OSError, ValueError, EOFError, wave.Error) as e:  # a broken file must never block startup
                    log.warning("Skipping voice line %s: %s", path, e)
            self._clips[status] = clips
            if not clips:
                log.warning("No voice lines for %r in %s: using a plain sound", status.value, self.directory / status.value)
        log.info("Voice lines loaded: %s", {s.value: len(c) for s, c in self._clips.items()})

    def pick(self, status: Status) -> bytes:
        clips = self._clips[status]
        if not clips:
            return self._fallback[status]
        choices = [i for i in range(len(clips)) if i != self._last.get(status)] or [0]
        self._last[status] = random.choice(choices)
        return clips[self._last[status]]

    async def play(self, status: Status, open_stream: Callable[[], Awaitable[SpeechStream]]) -> None:
        """Play one answer through the normal speech channel and wait until it has finished."""
        stream = await open_stream()
        stream.enqueue(self.pick(status))
        stream.finish()
        await stream.wait_done()
