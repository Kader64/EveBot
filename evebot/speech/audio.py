"""Audio helpers: resampling to Discord's format, RMS, and the generated activation/error sounds."""

from __future__ import annotations

import numpy as np
import soxr

DISCORD_RATE = 48000
FRAME_BYTES = 3840  # 20 ms of 48 kHz stereo int16


def float_to_pcm16(audio: np.ndarray) -> np.ndarray:
    return (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)


def rms(audio: np.ndarray) -> float:
    if audio.size == 0:
        return 0.0
    x = audio.astype(np.float32) / 32768.0 if audio.dtype == np.int16 else audio.astype(np.float32)
    return float(np.sqrt(np.mean(x * x)))


def mono_to_stereo_bytes(audio: np.ndarray) -> bytes:
    return np.repeat(audio[:, None], 2, axis=1).astype(np.int16).tobytes()


def to_discord_pcm(audio: np.ndarray, sample_rate: int) -> bytes:
    """Mono int16 at ``sample_rate`` -> 48 kHz stereo int16 bytes."""
    if sample_rate != DISCORD_RATE and audio.size:
        audio = soxr.resample(audio, sample_rate, DISCORD_RATE, quality="HQ")
    return mono_to_stereo_bytes(audio)


class StreamResampler:
    """Streaming mono int16 -> 48 kHz stereo bytes (no clicks at chunk borders)."""

    def __init__(self, in_rate: int):
        self._rs = None if in_rate == DISCORD_RATE else soxr.ResampleStream(in_rate, DISCORD_RATE, 1, dtype="int16")

    def feed(self, audio: np.ndarray, last: bool = False) -> bytes:
        if self._rs is not None:
            audio = self._rs.resample_chunk(audio, last=last)
        return mono_to_stereo_bytes(audio) if audio.size else b""


_RATE = 16000


def _tone(freq: float, ms: int) -> np.ndarray:
    t = np.arange(int(ms * _RATE / 1000)) / _RATE
    return np.sin(2 * np.pi * freq * t).astype(np.float32)


def ack_sound(volume: float = 0.6) -> bytes:
    """Two soft rising notes played when the wake word is heard."""
    snd = np.concatenate([_tone(880, 110), _tone(1175, 110)])
    env = np.minimum(1.0, np.arange(snd.size) / (_RATE * 0.01)) * np.exp(-np.arange(snd.size) / (_RATE * 0.12))
    return to_discord_pcm(float_to_pcm16(snd * env * 0.4 * volume), _RATE)


def error_sound() -> bytes:
    t = np.arange(int(0.35 * _RATE)) / _RATE
    freq = np.linspace(440, 220, t.size)
    tone = 0.3 * np.sin(2 * np.pi * np.cumsum(freq) / _RATE) * np.exp(-t * 5)
    return to_discord_pcm(float_to_pcm16(tone.astype(np.float32)), _RATE)
