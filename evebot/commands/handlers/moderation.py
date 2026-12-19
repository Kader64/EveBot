"""Handlers that act on other members: server mute / deafen / disconnect and direct messages."""

from __future__ import annotations

import string
from typing import Self

import discord
from pydantic import field_validator, model_validator

from evebot.commands.handlers import Arg, CommandHandler, HandlerCall, HandlerParams, register_handler
from evebot.commands.models import CommandContext, Outcome


def _reason(ctx: CommandContext) -> str:
    return f"EveBot: requested by {ctx.actor} ({ctx.source})"


@register_handler
class VoiceStateHandler(CommandHandler):
    """Server mute / deafen / disconnect of a member who is in a voice channel."""

    name = "voice_state"
    arguments = (Arg("target", "member", "The member to affect"),)
    permission_scope = "voice_channel"

    class Params(HandlerParams):
        mute: bool | None = None
        deafen: bool | None = None
        disconnect: bool = False

        @model_validator(mode="after")
        def _consistent(self) -> Self:
            changes_state = self.mute is not None or self.deafen is not None
            if self.disconnect and changes_state:
                raise ValueError("'disconnect' cannot be combined with 'mute' or 'deafen'")
            if not self.disconnect and not changes_state:
                raise ValueError("set at least one of 'mute', 'deafen' or 'disconnect'")
            return self

    async def run(self, call: HandlerCall) -> Outcome:
        member: discord.Member = call.args["target"]
        if member.voice is None or member.voice.channel is None:
            return Outcome.not_found(f"**{member.display_name}** is not in a voice channel.")
        p = self.params
        try:
            if p.disconnect:
                await member.move_to(None, reason=_reason(call.ctx))
            else:
                changes = {k: v for k, v in (("mute", p.mute), ("deafen", p.deafen)) if v is not None}
                await member.edit(reason=_reason(call.ctx), **changes)
        except discord.Forbidden:
            return Outcome.failed(f"Discord refused to change **{member.display_name}** (permissions or role order).")
        except discord.HTTPException as e:
            return Outcome.failed(f"Discord error while changing **{member.display_name}**: {e.text or e.status}")
        return Outcome.ok(self._summary(member))

    def _summary(self, member: discord.Member) -> str:
        p, name = self.params, member.display_name
        if p.disconnect:
            return f"Disconnected **{name}** from voice."
        parts = []
        if p.mute is not None:
            parts.append("muted" if p.mute else "unmuted")
        if p.deafen is not None:
            parts.append("deafened" if p.deafen else "undeafened")
        return f"{' and '.join(parts).capitalize()} **{name}**."


@register_handler
class SendDmHandler(CommandHandler):
    """Private message with text taken from the command."""

    name = "send_dm"
    arguments = (
        Arg("target", "member", "The member to message", scope="guild"),
        Arg("text", "text", "What the message should say"),
    )

    class Params(HandlerParams):
        template: str = "💬 Message from **{sender}** (via EveBot):\n{text}"
        max_length: int = 500

        @field_validator("template")
        @classmethod
        def _fields(cls, v: str) -> str:
            used = {f for _, f, _, _ in string.Formatter().parse(v) if f}
            if not used <= {"sender", "text"} or "text" not in used:
                raise ValueError("template must use {text} and may use {sender}, nothing else")
            return v

    async def run(self, call: HandlerCall) -> Outcome:
        member: discord.Member = call.args["target"]
        text = discord.utils.escape_mentions(call.args["text"].strip())[: self.params.max_length]
        if member.bot:
            return Outcome.failed("Bots cannot be messaged.")
        if not text:
            return Outcome.failed("The message is empty.")
        body = self.params.template.format(sender=call.ctx.actor.display_name, text=text)
        try:
            await member.send(body, allowed_mentions=discord.AllowedMentions.none())
        except discord.Forbidden:
            return Outcome.failed(f"**{member.display_name}** does not accept direct messages from me.")
        except discord.HTTPException as e:
            return Outcome.failed(f"Could not send the message: {e.text or e.status}")
        return Outcome.ok(f"Message sent to **{member.display_name}**.")
