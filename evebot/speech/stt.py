"""Speech-to-text: faster-whisper with language gating (only English is accepted)."""

from __future__ import annotations

import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from evebot.config import STTConfig

log = logging.getLogger(__name__)

_HALLUCINATIONS = (
    "thanks for watching", "thank you for watching", "please subscribe", "subtitles by",
    "amara.org", "like and subscribe", "see you in the next",
)


@dataclass(slots=True)
class STTResult:
    text: str
    language: str
    probability: float
    latency_ms: float
    dropped: str = ""


class FasterWhisperSTT:
    def __init__(self, cfg: STTConfig, download_dir: Path):
        self.cfg = cfg
        self.download_dir = Path(download_dir)
        self._model = None
        self._hotwords = cfg.hotwords
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="stt")

    def add_hotwords(self, words: list[str], limit: int = 30) -> None:
        """Extra words (e.g. spoken names of members) the recogniser should expect."""
        base = [w.strip() for w in self.cfg.hotwords.split(",") if w.strip()]
        merged = list(dict.fromkeys([*base, *words]))[:limit]
        self._hotwords = ", ".join(merged)

    def load(self) -> None:
        from faster_whisper import WhisperModel

        log.info("Loading Whisper '%s' (first start downloads the model)", self.cfg.model)
        t0 = time.monotonic()
        self._model = WhisperModel(
            self.cfg.model,
            device=self.cfg.device,
            compute_type=self.cfg.compute_type,
            cpu_threads=self.cfg.cpu_threads,
            download_root=str(self.download_dir),
        )
        log.info("Whisper loaded in %.1fs", time.monotonic() - t0)

    def _transcribe(self, pcm: bytes) -> STTResult:
        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        t0 = time.monotonic()
        segments, info = self._model.transcribe(
            audio,
            language=None,  # detected first; non-English speech is dropped before decoding
            beam_size=self.cfg.beam_size,
            temperature=0.0,
            condition_on_previous_text=False,
            without_timestamps=True,
            vad_filter=False,
            hotwords=self._hotwords or None,
        )
        lang, prob = info.language, info.language_probability
        if lang != self.cfg.language or prob < self.cfg.min_language_probability:
            return STTResult("", lang, prob, (time.monotonic() - t0) * 1000, "language")

        parts, no_speech, logprob, n = [], 0.0, 0.0, 0
        for seg in segments:
            parts.append(seg.text.strip())
            no_speech = max(no_speech, seg.no_speech_prob)
            logprob += seg.avg_logprob
            n += 1
        text = " ".join(p for p in parts if p).strip()
        dropped = ""
        if text and no_speech > 0.6 and logprob / max(n, 1) < -1.0:
            dropped = "no_speech"
        elif text and any(h in text.lower() for h in _HALLUCINATIONS):
            dropped = "hallucination"
        return STTResult("" if dropped else text, lang, prob, (time.monotonic() - t0) * 1000, dropped)

    async def transcribe(self, pcm: bytes) -> STTResult:
        result = await asyncio.get_running_loop().run_in_executor(self._pool, self._transcribe, pcm)
        if result.dropped:
            log.debug("STT dropped (%s, lang=%s %.2f)", result.dropped, result.language, result.probability)
        else:
            log.info("STT %.0fms: %r", result.latency_ms, result.text[:120])
        return result

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
