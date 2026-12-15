"""Voice actions: things Evelynn can do on Discord when asked (see registry.py)."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import discord
    from discord.ext import commands


@dataclass(slots=True)
class ActionContext:
    bot: commands.Bot
    guild: discord.Guild
    member: discord.Member | None  # who asked
    channel: discord.abc.Connectable | None  # the voice channel the bot is in


@dataclass(slots=True)
class Action:
    name: str
    description: str
    parameters: dict  # JSON schema of the arguments
    handler: Callable[[ActionContext, dict], Awaitable[str]]  # returns text the LLM turns into speech
    permissions: dict[str, bool] = field(default_factory=dict)  # guild permissions the speaker needs, e.g. {"move_members": True}
    owner_only: bool = False
