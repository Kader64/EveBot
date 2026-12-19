"""Text frontend: turns every enabled ``text`` command of the registry into a ``!command``."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import discord
from discord.ext import commands

from evebot.commands.handlers import Arg

if TYPE_CHECKING:
    from evebot.commands.registry import RegisteredCommand
    from evebot.commands.system import CommandSystem

_TOKEN = re.compile(r'"([^"]+)"|(\S+)')
_NO_MENTIONS = discord.AllowedMentions.none()


def parse_arguments(arguments: tuple[Arg, ...], raw: str) -> dict[str, str] | None:
    """Split the text after the command name: one token per argument, the last one takes the rest.

    ``!mute John Smith`` -> target="John Smith";  ``!dm "John Smith" hello there`` -> target + text.
    Optional arguments may be left out. Returns ``None`` when a required argument is missing.
    """
    rest, parsed = raw.strip(), {}
    for index, arg in enumerate(arguments):
        if not rest:
            if arg.required:
                return None
            continue
        if index == len(arguments) - 1:
            parsed[arg.name], rest = rest, ""
        else:
            token = _TOKEN.match(rest)
            parsed[arg.name], rest = token.group(1) or token.group(2), rest[token.end():].lstrip()
    return parsed


def _usage(cmd: RegisteredCommand) -> str:
    return " ".join(f"<{a.name}>" if a.required else f"[{a.name}]" for a in cmd.handler.arguments)


async def _guild_only(ctx: commands.Context) -> bool:
    if ctx.guild is None:
        raise commands.NoPrivateMessage()
    return True


def _build(system: CommandSystem, cmd: RegisteredCommand) -> commands.Command:
    async def callback(ctx: commands.Context, *, args: str = "") -> None:
        parsed = parse_arguments(cmd.handler.arguments, args)
        if parsed is None:
            await ctx.reply(f"Usage: `{ctx.clean_prefix}{cmd.name} {_usage(cmd)}`",
                            mention_author=False, allowed_mentions=_NO_MENTIONS)
            return
        outcome = await system.execute(cmd.name, system.text_context(ctx), parsed)
        await ctx.reply(outcome.render() if outcome.message else None, embed=outcome.embed,
                        mention_author=False, allowed_mentions=_NO_MENTIONS)

    command = commands.Command(
        callback, name=cmd.name, aliases=cmd.spec.aliases, help=cmd.spec.description,
        usage=_usage(cmd), brief=cmd.spec.description,
    )
    command.add_check(_guild_only)
    return command


def install(bot: commands.Bot, system: CommandSystem) -> list[str]:
    """Register all text commands; refuse names that clash with commands the bot already has."""
    built = [_build(system, cmd) for cmd in system.registry.for_source("text")]
    for command in built:
        for token in (command.name, *command.aliases):
            if bot.get_command(token) is not None:
                raise ValueError(f"commands.yaml: text command {token!r} clashes with an existing bot command")
    for command in built:
        bot.add_command(command)
    return [c.name for c in built]
