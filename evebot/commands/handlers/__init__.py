"""Command handlers: the code behind the ``handler:`` key of a ``commands.yaml`` entry.

``commands.yaml`` picks a handler per command and parametrises it. A command that no handler covers
needs one small class with ``@register_handler`` in one of the modules below; variants of existing
behaviour (unmute, mute + deafen, ...) need no Python at all.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict

from evebot.commands.models import CommandContext, Outcome
from evebot.commands.resolver import Scope


@dataclass(frozen=True, slots=True)
class Arg:
    name: str
    kind: Literal["member", "text"]
    description: str
    scope: Scope = "voice"   # members only, see MemberResolver.pool
    required: bool = True


@dataclass(frozen=True, slots=True)
class HandlerCall:
    ctx: CommandContext
    args: dict[str, Any]  # member args are discord.Member, text args are str; optional ones may be absent


class HandlerParams(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CommandHandler(ABC):
    name: ClassVar[str]
    arguments: ClassVar[tuple[Arg, ...]] = ()
    # Where the speaker's/bot's permissions are checked: the target's voice channel or the whole server.
    permission_scope: ClassVar[Literal["voice_channel", "guild"]] = "guild"

    class Params(HandlerParams):
        pass

    def __init__(self, params: dict[str, Any]):
        self.params = self.Params.model_validate(params)

    @abstractmethod
    async def run(self, call: HandlerCall) -> Outcome: ...


HANDLERS: dict[str, type[CommandHandler]] = {}


def register_handler(cls: type[CommandHandler]) -> type[CommandHandler]:
    HANDLERS[cls.name] = cls
    return cls


# Importing the modules registers their handlers.
from evebot.commands.handlers import bot_control, moderation  # noqa: E402,F401
