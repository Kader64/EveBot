"""Fast-path voice intents handled without the LLM (currently: stop talking)."""

from __future__ import annotations

import re

from evebot.speech.wake import normalize


class StopIntent:
    """A short utterance containing a stop word (the wake word is required by the caller)."""

    def __init__(self, stop_words: list[str], max_words: int):
        self.max_words = max_words
        self._patterns = [re.compile(rf"(?<!\w){re.escape(normalize(w))}(?!\w)") for w in stop_words if w.strip()]

    def matches(self, text: str, rest_words: list[str]) -> bool:
        if len(rest_words) > self.max_words:
            return False
        norm = normalize(text.replace("’", "'"))
        return any(p.search(norm) for p in self._patterns)
