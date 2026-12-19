"""Runs a command on behalf of a speaker: resolve targets, check rules and permissions, execute.

One code path for text and voice. The returned ``Outcome`` is rendered as a chat message (text) or
mapped to a recorded voice line (voice).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Collection, Mapping
from typing import TYPE_CHECKING, Any

from evebot.commands.handlers import HandlerCall
from evebot.commands.models import CommandContext, Outcome
from evebot.commands.registry import CommandRegistry, RegisteredCommand
from evebot.commands.resolver import MemberResolver
from evebot.commands.spec import permission_label

if TYPE_CHECKING:
    import discord

log = logging.getLogger(__name__)


class CommandExecutor:
    def __init__(self, registry: CommandRegistry, resolver: MemberResolver, protected_ids: Collection[int] = ()):
        self.registry, self.resolver = registry, resolver
        self.protected_ids = frozenset(protected_ids)
        self._last_used: dict[tuple[int, str], float] = {}

    async def execute(self, name: str, ctx: CommandContext, raw: Mapping[str, Any]) -> Outcome:
        cmd = self.registry.get(name)
        if cmd is None or not cmd.allows(ctx.source):
            return Outcome.failed(f"The command `{name}` is not available.")
        if cmd.spec.owner_only and not await ctx.bot.is_owner(ctx.actor):
            return Outcome.denied("Only the bot owner can use that.")
        args = self._resolve_args(cmd, ctx, raw)
        if isinstance(args, Outcome):
            return args
        for check in (self._check_protected, self._check_permissions, self._check_cooldown):
            if (refusal := check(cmd, ctx, args)) is not None:
                return refusal
        try:
            return await cmd.handler.run(HandlerCall(ctx, args))
        except Exception:
            log.exception("Command %s crashed", name)
            return Outcome.failed("Something went wrong. Details are in the logs.")

    # ------------------------------------------------------------------ steps

    def _resolve_args(self, cmd: RegisteredCommand, ctx: CommandContext, raw: Mapping[str, Any]) -> dict[str, Any] | Outcome:
        args: dict[str, Any] = {}
        for arg in cmd.handler.arguments:
            value = str(raw.get(arg.name) or "").strip()
            if not value:
                if arg.required:
                    return Outcome.failed(f"Missing argument: {arg.name}.")
                continue
            if arg.kind == "text":
                args[arg.name] = value
                continue
            found = self.resolver.resolve(value, ctx, arg.scope)
            if found.member is not None:
                args[arg.name] = found.member
            elif found.ambiguous:
                names = ", ".join(f"**{m.display_name}**" for m in found.ambiguous[:4])
                return Outcome.not_found(f"“{value}” is ambiguous: {names}. Be more specific.")
            else:
                where = "in a voice channel" if arg.scope == "voice" else "on this server"
                return Outcome.not_found(f"No member matching “{value}” {where}.")
        return args

    def _check_protected(self, cmd: RegisteredCommand, ctx: CommandContext, args: dict[str, Any]) -> Outcome | None:
        for member in self._targets(cmd, args):
            if member.id == ctx.guild.me.id:
                return Outcome.denied("I will not do that to myself.")
            if member.id in self.protected_ids:
                return Outcome.denied(f"**{member.display_name}** is protected.")
        return None

    def _check_permissions(self, cmd: RegisteredCommand, ctx: CommandContext, args: dict[str, Any]) -> Outcome | None:
        needed = cmd.spec.permissions
        if not needed:
            return None
        channel = self._permission_channel(cmd, ctx, args)
        for who, refuse in ((ctx.actor, Outcome.denied), (ctx.guild.me, Outcome.failed)):
            have = channel.permissions_for(who) if channel else who.guild_permissions
            missing = [permission_label(p) for p in needed if not getattr(have, p)]
            if missing:
                subject = "You need" if who is ctx.actor else "I need"
                return refuse(f"{subject} the {', '.join(f'**{m}**' for m in missing)} permission"
                              f"{'s' if len(missing) > 1 else ''} for that.")
        return None

    @staticmethod
    def _targets(cmd: RegisteredCommand, args: dict[str, Any]) -> list[discord.Member]:
        return [args[a.name] for a in cmd.handler.arguments if a.kind == "member" and a.name in args]

    @staticmethod
    def _permission_channel(cmd: RegisteredCommand, ctx: CommandContext, args: dict[str, Any]):
        """Channel overwrites can change permissions, so check where the action happens."""
        if cmd.handler.permission_scope != "voice_channel":
            return None
        for member in CommandExecutor._targets(cmd, args):
            if member.voice and member.voice.channel:
                return member.voice.channel
        return ctx.voice_channel

    def _check_cooldown(self, cmd: RegisteredCommand, ctx: CommandContext, args: dict[str, Any]) -> Outcome | None:
        if cmd.spec.cooldown_s <= 0:
            return None
        key, now = (ctx.actor.id, cmd.name), time.monotonic()
        wait = self._last_used.get(key, -cmd.spec.cooldown_s) + cmd.spec.cooldown_s - now
        if wait > 0:
            return Outcome.denied(f"Slow down: try again in {wait:.0f}s.")
        self._last_used[key] = now
        return None
