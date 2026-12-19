"""Keeps ``assets/voicelines`` in sync with the ``voicelines:`` texts of commands.yaml.

File names are ``gen-<hash>.wav`` where the hash covers text, voice, model and speed. A file therefore
exists exactly when it was rendered from the current text with the current voice: editing a text or
changing ``tts.voice`` makes the old file "missing" and the new one is rendered on the next start.
Stale ``gen-*`` files are removed; other file names (your own recordings) are never touched.
"""

from __future__ import annotations

import hashlib
import logging
import os
import wave
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from evebot.commands.models import Status
from evebot.config import TTSConfig
from evebot.speech.tts import TTSClient, TTSError

log = logging.getLogger(__name__)

_SILENCE_LEVEL = 300  # int16 amplitude below which audio counts as silence
_PAD_MS = 60


@dataclass(slots=True)
class SyncReport:
    created: int = 0
    unchanged: int = 0
    removed: int = 0
    failed: int = 0

    @property
    def ok(self) -> bool:
        return self.failed == 0


def line_filename(text: str, cfg: TTSConfig) -> str:
    digest = hashlib.sha1(f"{cfg.voice}|{cfg.model}|{cfg.speed}|{text}".encode()).hexdigest()[:10]
    return f"gen-{digest}.wav"


def trim_silence(samples: np.ndarray, rate: int) -> np.ndarray:
    loud = np.flatnonzero(np.abs(samples) > _SILENCE_LEVEL)
    if loud.size == 0:
        return samples
    pad = rate * _PAD_MS // 1000
    return samples[max(loud[0] - pad, 0): loud[-1] + pad]


def write_wav(path: Path, samples: np.ndarray, rate: int) -> None:
    """Atomic: a crash can never leave a half-written file that later counts as present."""
    tmp = path.with_suffix(".tmp")
    with wave.open(str(tmp), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(samples.astype("<i2").tobytes())
    os.replace(tmp, path)


async def synthesize(tts: TTSClient, text: str) -> np.ndarray:
    chunks = [chunk async for chunk in tts.stream(text)]
    if not chunks:
        raise TTSError("the TTS server returned no audio")
    return trim_silence(np.concatenate(chunks), tts.cfg.sample_rate)


async def sync_voicelines(
    tts: TTSClient, texts: Mapping[Status, list[str]], root: Path, *, force: bool = False
) -> SyncReport:
    """Render missing (or, with ``force``, all) lines and delete stale generated ones.

    Raises ``OSError`` when ``root`` is not writable; TTS failures are counted in the report.
    """
    cfg, report = tts.cfg, SyncReport()
    expected = {s: {line_filename(t, cfg): t for t in texts.get(s, [])} for s in Status}
    todo = [(s, name, text) for s, files in expected.items() for name, text in files.items()
            if force or not (root / s.value / name).is_file()]
    report.unchanged = sum(map(len, expected.values())) - len(todo)

    if todo:
        for status, name, text in todo:
            log.warning("Missing voice line %s/%s (voice %r): %r", status.value, name, cfg.voice, text)
        log.warning("Generating %d voice line(s); the bot becomes available when they are ready", len(todo))
    for status, name, text in todo:
        folder = root / status.value
        folder.mkdir(parents=True, exist_ok=True)
        try:
            write_wav(folder / name, await synthesize(tts, text), cfg.sample_rate)
        except TTSError as e:
            log.error("Voice line %s/%s failed: %s", status.value, name, e)
            report.failed += 1
            continue
        report.created += 1
        log.info("Voice line %s/%s ready (%d/%d)", status.value, name, report.created + report.failed, len(todo))

    for status, files in expected.items():
        for stale in (root / status.value).glob("gen-*.wav"):
            if stale.name not in files:
                stale.unlink()
                report.removed += 1
                log.info("Removed outdated voice line %s/%s", status.value, stale.name)
    return report
