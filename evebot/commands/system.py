"""Facade of the command system: the single place where every ``!command`` and voice command lives.

Definitions come from ``commands.yaml`` (bot control and server management alike), spoken names of
people from ``people.yaml``. ``EveBot`` owns one ``CommandSystem``.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

from evebot.commands import text_commands
from evebot.commands.executor import CommandExecutor
from evebot.commands.models import CommandContext, Outcome
from evebot.commands.people import PeopleDirectory
from evebot.commands.registry import CommandRegistry
from evebot.commands.resolver import MemberResolver
from evebot.commands.spec import CommandsFile, load_commands_file
from evebot.commands.voice_router import VoiceIntentRouter
from evebot.commands.voicegen import sync_voicelines
from evebot.commands.voicelines import VoiceLineBank
from evebot.config import CommandsConfig

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping
    from typing import Any

    import discord
    from discord.ext import commands

    from evebot.speech.tts import TTSClient

log = logging.getLogger(__name__)


class CommandSystem:
    def __init__(self, cfg: CommandsConfig):
        self.cfg = cfg
        self.file: CommandsFile = load_commands_file(cfg.commands_file)
        self.registry = CommandRegistry.from_file(self.file)
        self.people = PeopleDirectory.load(cfg.people_file)
        self.resolver = MemberResolver(self.people)
        self.executor = CommandExecutor(self.registry, self.resolver, cfg.protected_user_ids)
        self.voicelines = VoiceLineBank(cfg.voicelines_dir, cfg.voiceline_volume)
        self.router: VoiceIntentRouter | None = None
        if cfg.voice_enabled and self.registry.for_source("voice"):
            self.router = VoiceIntentRouter(self.registry, self.people, cfg.voice_router, cfg.voice_max_candidates)
        self.bot: commands.Bot | None = None

    async def start(self, bot: commands.Bot) -> None:
        self.bot = bot
        names = text_commands.install(bot, self)
        stt = getattr(bot, "stt", None)
        if stt is not None:
            stt.add_hotwords(self.people.all_aliases())
        log.info("Commands ready: text=%s, voice=%s (router: %s), people entries: %d",
                 names, [c.name for c in self.registry.for_source("voice")] if self.router else "off",
                 self.cfg.voice_router, len(self.people))

    async def prepare_voicelines(self, tts: TTSClient) -> None:
        """Render missing voice lines (waits for the TTS), then load all of them into memory.

        Never raises: without clips the bot falls back to plain sounds.
        """
        if self.router is None:
            return
        try:
            report = await sync_voicelines(tts, self.file.voicelines, self.cfg.voicelines_dir)
            log.info("Voice lines checked: %s", report)
        except OSError as e:
            log.error("Cannot write voice lines to %s (%s); using the files that exist", self.cfg.voicelines_dir, e)
        except Exception:
            log.exception("Voice line generation failed; using the files that exist")
        await asyncio.to_thread(self.voicelines.load)

    # ------------------------------------------------------------------ contexts

    def voice_context(self, member: discord.Member | None, channel: discord.abc.Connectable | None) -> CommandContext | None:
        if member is None:
            return None
        return CommandContext(self.bot, member.guild, member, "voice", voice_channel=channel)

    def text_context(self, ctx: commands.Context) -> CommandContext:
        return CommandContext(self.bot, ctx.guild, ctx.author, "text", channel=ctx.channel)

    async def execute(self, name: str, ctx: CommandContext, raw: Mapping[str, Any]) -> Outcome:
        return await self.executor.execute(name, ctx, raw)

    # ------------------------------------------------------------------ diagnostics

    def report_unresolved(self, guilds: Iterable[discord.Guild]) -> None:
        for entry in self.people.unresolved(guilds):
            log.warning("people.yaml: %r (aliases %s) matches nobody on the servers I am in",
                        entry.user, entry.aliases)

    def describe_people(self, guild: discord.Guild) -> str:
        members = self.people.members_in(guild)
        if not members:
            return "No aliases from `people.yaml` match anyone on this server."
        lines = [f"**{m.display_name}** (`{m.name}`): {', '.join(self.people.aliases_for(m))}" for m in members]
        return "\n".join(lines)[:1900]
