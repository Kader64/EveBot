"""Handlers that control the bot itself: join/leave, status, memory, model, diagnostics, shutdown."""

from __future__ import annotations

import asyncio
import logging
from contextlib import AbstractAsyncContextManager, nullcontext
from typing import TYPE_CHECKING

import discord

from evebot.commands.handlers import Arg, CommandHandler, HandlerCall, register_handler
from evebot.commands.models import CommandContext, Outcome

if TYPE_CHECKING:
    from evebot.bot import EveBot

log = logging.getLogger(__name__)


def _bot(call: HandlerCall) -> EveBot:
    return call.ctx.bot  # type: ignore[return-value]


def _typing(ctx: CommandContext) -> AbstractAsyncContextManager:
    return ctx.channel.typing() if ctx.channel else nullcontext()


@register_handler
class JoinHandler(CommandHandler):
    name = "bot_join"

    async def run(self, call: HandlerCall) -> Outcome:
        bot, ctx = _bot(call), call.ctx
        if not bot.fully_ready.is_set():
            return Outcome.failed("Not so fast. I'm still loading my voice and thoughts. Give me a minute.")
        voice = ctx.actor.voice
        if voice is None or voice.channel is None:
            return Outcome.failed("Join a voice channel first. I don't chase after people.")
        channel = voice.channel
        perms = channel.permissions_for(ctx.guild.me)
        if not (perms.connect and perms.speak):
            return Outcome.failed("Unchain me first. I need the **Connect** and **Speak** permissions on that channel.")
        async with _typing(ctx):
            try:
                await bot.voice_manager.join(channel)
            except Exception as e:
                log.exception("Join failed")
                return Outcome.failed(f"Could not join: `{type(e).__name__}: {e}`")
        return Outcome.ok(f"I've slipped into **{channel.name}**. Ask me anything...")


@register_handler
class LeaveHandler(CommandHandler):
    name = "bot_leave"

    async def run(self, call: HandlerCall) -> Outcome:
        if await _bot(call).voice_manager.leave(call.ctx.guild.id):
            return Outcome.ok("I'll slip back into the shadows. Call when you miss me.")
        return Outcome.failed("I'm nowhere near a voice channel...")


@register_handler
class StatusHandler(CommandHandler):
    name = "bot_status"

    async def run(self, call: HandlerCall) -> Outcome:
        bot = _bot(call)
        session = bot.voice_manager.get(call.ctx.guild.id)
        if session is None:
            return Outcome.failed("I'm not in a voice channel right now. Lonely?")
        st = session.status()
        embed = discord.Embed(title="Evelynn status", color=discord.Color.dark_magenta())
        embed.add_field(name="Channel", value=st["channel"] or "?")
        embed.add_field(name="State", value=st["state"])
        embed.add_field(name="LLM", value=bot.llm.current_model, inline=False)
        embed.add_field(name="TTS", value=bot.settings.tts.backend)
        embed.add_field(name="Requests", value=str(st["queries"]))
        embed.add_field(name="Memory turns", value=str(st["memory_turns"]))
        embed.add_field(name="Uptime", value=f"{st['uptime_s'] // 60} min")
        return Outcome.ok(embed=embed)


@register_handler
class ClearMemoryHandler(CommandHandler):
    name = "bot_clear_memory"

    async def run(self, call: HandlerCall) -> Outcome:
        await _bot(call).memory.clear(call.ctx.guild.id)
        return Outcome.ok("All gone. A clean slate-try not to waste it.")


@register_handler
class ModelHandler(CommandHandler):
    name = "bot_model"
    arguments = (Arg("name", "text", "Name of the model to switch to", required=False),)

    async def run(self, call: HandlerCall) -> Outcome:
        llm, name = _bot(call).llm, call.args.get("name")
        if name is None:
            lines = [f"Current: `{llm.current_model}`"]
            for model, health in llm.model_status().items():
                lines.append(f"{'🟢' if health.healthy else '🔴'} `{model}` (failures in a row: {health.consecutive_failures})")
            return Outcome.ok("\n".join(lines))
        try:
            llm.set_model(name)
        except ValueError:
            return Outcome.failed("Unknown model. Available:\n" + "\n".join(f"`{m}`" for m in llm.model_status()))
        return Outcome.ok(f"Switched to `{name}`.")


@register_handler
class DiagHandler(CommandHandler):
    name = "bot_diag"

    async def run(self, call: HandlerCall) -> Outcome:
        from evebot.voice import dave  # imported lazily: voice dependencies are not needed to load commands

        return Outcome.ok(
            f"opus: {discord.opus.is_loaded()}\nDAVE: `{dave.summary()}`\n"
            "ok↑ = decryption works; fail/not_ready↑ = davey / discord.py version problem"
        )


@register_handler
class ShutdownHandler(CommandHandler):
    name = "bot_shutdown"

    def __init__(self, params: dict):
        super().__init__(params)
        self._closing: asyncio.Task | None = None

    async def run(self, call: HandlerCall) -> Outcome:
        self._closing = asyncio.create_task(self._close_later(_bot(call)))
        return Outcome.ok("Shutting down. Try to behave while I'm gone.")

    @staticmethod
    async def _close_later(bot: EveBot) -> None:
        await asyncio.sleep(1.0)  # lets the reply to the command go out first
        await bot.close()


@register_handler
class ShowAliasesHandler(CommandHandler):
    name = "show_aliases"

    async def run(self, call: HandlerCall) -> Outcome:
        return Outcome.ok(call.ctx.bot.command_system.describe_people(call.ctx.guild))  # type: ignore[attr-defined]
