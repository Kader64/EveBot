"""Per-guild conversation memory: a short sliding window persisted as JSON."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from collections import deque
from pathlib import Path

from evebot.brain.llm import ChatMessage

log = logging.getLogger(__name__)


class ConversationMemory:
    def __init__(self, max_turns: int, path: Path):
        self.path = Path(path)
        self._turns: deque[tuple[ChatMessage, ChatMessage]] = deque(maxlen=max_turns)
        self._load()

    def history(self) -> list[ChatMessage]:
        return [m for turn in self._turns for m in turn]

    def __len__(self) -> int:
        return len(self._turns)

    def add_turn(self, user: ChatMessage, assistant: ChatMessage) -> None:
        self._turns.append((user, assistant))

    def clear(self) -> None:
        self._turns.clear()

    def _load(self) -> None:
        if not self.path.is_file():
            return
        try:
            for item in json.loads(self.path.read_text(encoding="utf-8")).get("turns", []):
                u, a = item["user"], item["assistant"]
                self._turns.append((
                    ChatMessage.from_user(u["user_id"], u["username"], u["content"]),
                    ChatMessage.from_assistant(a["content"]),
                ))
        except (OSError, ValueError, KeyError, TypeError) as e:
            log.warning("Ignoring unreadable memory file %s: %s", self.path, e)

    def _save_sync(self) -> None:
        data = {"turns": [
            {"user": {"user_id": u.user_id, "username": u.username, "content": u.content},
             "assistant": {"content": a.content}}
            for u, a in self._turns
        ]}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.path)

    async def save(self) -> None:
        try:
            await asyncio.to_thread(self._save_sync)
        except OSError as e:
            log.warning("Cannot persist memory: %s", e)


class MemoryStore:
    def __init__(self, max_turns: int, data_dir: Path):
        self.max_turns = max_turns
        self.dir = Path(data_dir) / "memory"
        self._by_guild: dict[int, ConversationMemory] = {}

    def get(self, guild_id: int) -> ConversationMemory:
        if guild_id not in self._by_guild:
            self._by_guild[guild_id] = ConversationMemory(self.max_turns, self.dir / f"{guild_id}.json")
        return self._by_guild[guild_id]

    async def clear(self, guild_id: int) -> None:
        mem = self.get(guild_id)
        mem.clear()
        await mem.save()
