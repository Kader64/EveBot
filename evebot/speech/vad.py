"""Voice activity detection: Silero VAD v5 (ONNX) and the per-user utterance segmenter.

One ``SileroVAD`` session is shared by all users; each user owns a ``VADStream`` (recurrent state plus the
64-sample context Silero v5 needs before every 512-sample frame). Discord sends nothing while a user is
silent, so the end of an utterance is decided on the wall clock in ``UtteranceSegmenter.tick``.
"""

from __future__ import annotations

import logging
import time
import urllib.request
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import onnxruntime as ort

log = logging.getLogger(__name__)

SILERO_URL = "https://raw.githubusercontent.com/snakers4/silero-vad/v5.1.2/src/silero_vad/data/silero_vad.onnx"
FRAME_SAMPLES = 512
CONTEXT_SAMPLES = 64
FRAME_MS = FRAME_SAMPLES / 16000 * 1000


class SileroVAD:
    def __init__(self, model_path: Path):
        self.model_path = Path(model_path)
        self._session: ort.InferenceSession | None = None
        self._sr = np.array(16000, dtype=np.int64)

    def load(self) -> None:
        if not self.model_path.is_file():
            self.model_path.parent.mkdir(parents=True, exist_ok=True)
            log.info("Downloading Silero VAD to %s", self.model_path)
            part = self.model_path.with_suffix(".part")
            urllib.request.urlretrieve(SILERO_URL, part)
            part.replace(self.model_path)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(str(self.model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        log.info("Silero VAD loaded")

    def new_stream(self) -> VADStream:
        return VADStream(self)

    def run(self, x: np.ndarray, state: np.ndarray) -> tuple[float, np.ndarray]:
        out, new_state = self._session.run(None, {"input": x, "state": state, "sr": self._sr})
        return float(out[0][0]), new_state


class VADStream:
    def __init__(self, vad: SileroVAD):
        self._vad = vad
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, CONTEXT_SAMPLES), dtype=np.float32)

    def probability(self, frame: np.ndarray) -> float:
        x = frame.astype(np.float32).reshape(1, -1) / 32768.0
        prob, self._state = self._vad.run(np.concatenate([self._context, x], axis=1), self._state)
        self._context = x[:, -CONTEXT_SAMPLES:]
        return prob


@dataclass(slots=True)
class Utterance:
    user_id: int
    username: str
    pcm: bytes  # int16 mono 16 kHz
    duration_ms: float
    speech_ms: float
    ended_at: float = field(default_factory=time.monotonic)

    def to_numpy(self) -> np.ndarray:
        return np.frombuffer(self.pcm, dtype=np.int16)

    @property
    def started_at(self) -> float:
        return self.ended_at - self.duration_ms / 1000


class UtteranceSegmenter:
    def __init__(
        self,
        vad: VADStream,
        *,
        user_id: int,
        username: str,
        threshold: float,
        min_speech_ms: int,
        pre_roll_ms: int,
        max_utterance_ms: int,
        get_end_silence_ms: Callable[[], float],
        on_utterance: Callable[[Utterance], None],
        trailing_keep_ms: int = 250,
    ):
        self.vad, self.user_id, self.username = vad, user_id, username
        self.threshold, self.max_utterance_ms = threshold, max_utterance_ms
        self._end_silence_ms = get_end_silence_ms
        self._on_utterance = on_utterance
        self._min_speech_frames = max(1, round(min_speech_ms / FRAME_MS))
        pre_roll_frames = max(0, round(pre_roll_ms / FRAME_MS))
        self._trail_frames = max(0, round(trailing_keep_ms / FRAME_MS))
        self._pending = np.zeros(0, dtype=np.int16)
        self._ring: deque[np.ndarray] = deque(maxlen=pre_roll_frames + self._min_speech_frames)
        self._voiced_run = 0
        self._frames: list[np.ndarray] = []
        self._flags: list[bool] = []
        self._in_speech = False
        self._last_voice = 0.0
        self.last_audio = 0.0

    @property
    def in_speech(self) -> bool:
        return self._in_speech

    def talking(self, now: float, window_s: float) -> bool:
        """True while speech was detected within the last ``window_s`` seconds."""
        return self._in_speech and now - self._last_voice < window_s

    def feed(self, pcm: np.ndarray, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        self.last_audio = now
        buf = np.concatenate([self._pending, pcm]) if self._pending.size else pcm
        n = buf.size // FRAME_SAMPLES
        self._pending = buf[n * FRAME_SAMPLES:]
        for i in range(n):
            self._process(buf[i * FRAME_SAMPLES:(i + 1) * FRAME_SAMPLES], now)

    def tick(self, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        if self._in_speech and now - self._last_voice >= self._end_silence_ms() / 1000:
            self._finish()

    def _process(self, frame: np.ndarray, now: float) -> None:
        voiced = self.vad.probability(frame) >= self.threshold
        if not self._in_speech:
            self._ring.append(frame)
            self._voiced_run = self._voiced_run + 1 if voiced else 0
            if self._voiced_run >= self._min_speech_frames:
                self._in_speech, self._last_voice = True, now
                self._frames = list(self._ring)
                self._flags = [False] * (len(self._frames) - self._voiced_run) + [True] * self._voiced_run
                self._ring.clear()
            return
        self._frames.append(frame)
        self._flags.append(voiced)
        if voiced:
            self._last_voice = now
        elif now - self._last_voice >= self._end_silence_ms() / 1000:
            self._finish()
            return
        if len(self._frames) * FRAME_MS >= self.max_utterance_ms:
            self._finish()

    def _finish(self) -> None:
        frames, flags = self._frames, self._flags
        last = max((i for i, f in enumerate(flags) if f), default=len(frames) - 1)
        keep = frames[: last + 1 + self._trail_frames]
        pcm = np.concatenate(keep) if keep else np.zeros(0, dtype=np.int16)
        utt = Utterance(self.user_id, self.username, pcm.tobytes(), pcm.size / 16, sum(flags) * FRAME_MS)
        self._ring.clear()
        self._voiced_run, self._frames, self._flags, self._in_speech = 0, [], [], False
        self.vad.reset()
        self._on_utterance(utt)
