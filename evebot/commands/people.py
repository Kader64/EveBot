"""``people.yaml``: hand-written spoken names (aliases) for Discord members.

Aliases are used in three places: the member resolver (a spoken alias finds the person), the LLM prompt
(the model sees "John [Johnny]" and maps what it heard to a real member) and the STT hotwords.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

if TYPE_CHECKING:
    import discord


class PersonEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user: int | str   # Discord user ID (preferred) or exact username
    aliases: list[str] = Field(default_factory=list)

    @field_validator("user")
    @classmethod
    def _user(cls, v: int | str) -> int | str:
        if isinstance(v, str):
            v = v.strip().lstrip("@")
            if v.isdigit():
                return int(v)
            if not v:
                raise ValueError("user must not be empty")
            return v.lower()
        return v

    @field_validator("aliases")
    @classmethod
    def _aliases(cls, v: list[str]) -> list[str]:
        return [a.strip() for a in v if a and a.strip()]


class PeopleFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    people: list[PersonEntry] = Field(default_factory=list)


class PeopleDirectory:
    def __init__(self, entries: Iterable[PersonEntry] = ()):
        self._entries = list(entries)
        self._by_id: dict[int, list[str]] = {}
        self._by_name: dict[str, list[str]] = {}
        for e in self._entries:
            index = self._by_id if isinstance(e.user, int) else self._by_name
            index.setdefault(e.user, []).extend(e.aliases)  # type: ignore[arg-type]

    @classmethod
    def load(cls, path: Path) -> PeopleDirectory:
        if not path.is_file():
            return cls()
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            return cls(PeopleFile.model_validate(raw).people)
        except (yaml.YAMLError, ValidationError) as e:
            raise ValueError(f"Invalid people file {path}:\n{e}") from e

    def __len__(self) -> int:
        return len(self._entries)

    def aliases_for(self, member: discord.Member) -> tuple[str, ...]:
        found = [*self._by_id.get(member.id, ()), *self._by_name.get(member.name.lower(), ())]
        return tuple(dict.fromkeys(found))

    def all_aliases(self) -> list[str]:
        return list(dict.fromkeys(a for e in self._entries for a in e.aliases))

    def members_in(self, guild: discord.Guild) -> list[discord.Member]:
        return [m for m in guild.members if self.aliases_for(m)]

    def unresolved(self, guilds: Iterable[discord.Guild]) -> list[PersonEntry]:
        """Entries that match no member of any guild the bot is in (typo in the ID or username)."""
        guilds = list(guilds)
        return [
            e for e in self._entries
            if not any(self._matches(e, m) for g in guilds for m in g.members)
        ]

    @staticmethod
    def _matches(entry: PersonEntry, member: discord.Member) -> bool:
        return member.id == entry.user if isinstance(entry.user, int) else member.name.lower() == entry.user
