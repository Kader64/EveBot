"""Wake word detection on the transcript.

The wake word may appear anywhere in the text. Short words ("eve") must match exactly, longer ones
("evelynn") are matched fuzzily, also when Whisper splits them in two ("Eve Lynn").
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from difflib import SequenceMatcher

_TOKEN_RE = re.compile(r"[^\W_]+(?:'[^\W_]+)?")
_GREETINGS = {"hey", "hi", "hello", "yo", "ok", "okay", "oh", "so", "well", "please"}
FUZZY_MIN_LEN = 6


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.replace("’", "'"))
    return "".join(c for c in text if not unicodedata.combining(c)).lower()


@dataclass(slots=True)
class WakeMatch:
    matched: bool = False
    token: str = ""
    rest_words: list[str] = field(default_factory=list)  # words left after removing wake word and greetings


class WakeWordMatcher:
    def __init__(self, words: list[str], threshold: float):
        self.variants = [normalize(w) for w in words if w.strip()]
        self.threshold = threshold

    def _similarity(self, word: str) -> float:
        best = 0.0
        for v in self.variants:
            if word == v:
                return 1.0
            if len(v) >= FUZZY_MIN_LEN and abs(len(word) - len(v)) <= 1:
                best = max(best, SequenceMatcher(None, word, v).ratio())
        return best

    def _is_wake(self, word: str) -> bool:
        return len(word) >= 3 and self._similarity(word) >= self.threshold

    def match(self, text: str) -> WakeMatch:
        words = [normalize(m.group()).split("'")[0] for m in _TOKEN_RE.finditer(text)]
        for i, word in enumerate(words):
            if self._is_wake(word):
                consumed = 1
            elif i + 1 < len(words) and self._is_wake(word + words[i + 1]):
                consumed = 2
            else:
                continue
            rest = [w for j, w in enumerate(words) if not i <= j < i + consumed and w not in _GREETINGS]
            return WakeMatch(True, " ".join(words[i:i + consumed]), rest)
        return WakeMatch()
