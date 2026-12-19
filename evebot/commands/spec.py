"""``commands.yaml``: declarative definitions of every command (bot control and server management)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import discord
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from evebot.commands.models import Status

_IDENT = re.compile(r"^[a-z][a-z0-9_]{0,31}$")


def permission_label(flag: str) -> str:
    return flag.replace("_", " ").title()


class CommandSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = ""                        # filled from the YAML key
    enabled: bool = True
    handler: str                          # built-in handler, see handlers.py
    params: dict[str, Any] = Field(default_factory=dict)
    description: str
    aliases: list[str] = Field(default_factory=list)
    text: bool = True                     # usable as "!name ..."
    voice: bool = True                    # usable by voice
    owner_only: bool = False              # only the bot owner may use it
    permissions: list[str] = Field(default_factory=list)   # required of the speaker AND of the bot
    cooldown_s: float = Field(0.0, ge=0)  # per speaker
    voice_examples: list[str] = Field(default_factory=list)  # phrases shown to the LLM

    @field_validator("name")
    @classmethod
    def _name(cls, v: str) -> str:
        if v and not _IDENT.match(v):
            raise ValueError(f"{v!r}: use lowercase letters, digits and underscores (max 32, start with a letter)")
        return v

    @field_validator("aliases")
    @classmethod
    def _aliases(cls, v: list[str]) -> list[str]:
        bad = [a for a in v if not _IDENT.match(a)]
        if bad:
            raise ValueError(f"invalid aliases {bad}: use lowercase letters, digits and underscores")
        return v

    @field_validator("permissions")
    @classmethod
    def _permissions(cls, v: list[str]) -> list[str]:
        unknown = [p for p in v if p not in discord.Permissions.VALID_FLAGS]
        if unknown:
            raise ValueError(f"unknown Discord permissions {unknown}")
        return v


class CommandsFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    voicelines: dict[Status, list[str]] = Field(default_factory=dict)
    commands: dict[str, CommandSpec]


def load_commands_file(path: Path) -> CommandsFile:
    if not path.is_file():
        raise ValueError(f"Commands file not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        for key, value in (raw.get("commands") or {}).items():
            if isinstance(value, dict):
                value["name"] = key
        return CommandsFile.model_validate(raw)
    except (yaml.YAMLError, ValidationError, AttributeError) as e:
        raise ValueError(f"Invalid commands file {path}:\n{e}") from e
