"""Voice connections: join/leave, one ``GuildVoiceSession`` per guild, auto-leave when the channel is empty."""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

import discord
from discord.ext import voice_recv

from evebot.voice.session import GuildVoiceSession

if TYPE_CHECKING:
    from evebot.bot import EveBot

log = logging.getLogger(__name__)


class VoiceManager:
    def __init__(self, bot: EveBot):
        self.bot = bot
        self.sessions: dict[int, GuildVoiceSession] = {}
        self._empty_timers: dict[int, asyncio.Task] = {}
        self._locks: dict[int, asyncio.Lock] = {}

    def get(self, guild_id: int) -> GuildVoiceSession | None:
        return self.sessions.get(guild_id)

    def _lock(self, guild_id: int) -> asyncio.Lock:
        return self._locks.setdefault(guild_id, asyncio.Lock())

    async def join(self, channel: discord.VoiceChannel | discord.StageChannel) -> GuildVoiceSession:
        guild = channel.guild
        async with self._lock(guild.id):
            existing = self.sessions.get(guild.id)
            if existing and existing.vc.channel == channel and existing.vc.is_connected():
                return existing
            if existing:
                await self._teardown(guild.id)
            if guild.voice_client is not None:
                await guild.voice_client.disconnect(force=True)

            vc = await channel.connect(cls=voice_recv.VoiceRecvClient, timeout=30.0, reconnect=True)
            session = GuildVoiceSession(self.bot, vc)
            try:
                await session.start()
            except Exception:
                await vc.disconnect(force=True)
                raise
            self.sessions[guild.id] = session
            self._check_empty(guild.id)
            return session

    async def leave(self, guild_id: int) -> bool:
        async with self._lock(guild_id):
            return await self._teardown(guild_id)

    async def _teardown(self, guild_id: int) -> bool:
        timer = self._empty_timers.pop(guild_id, None)
        if timer:
            timer.cancel()
        session = self.sessions.pop(guild_id, None)
        if session is None:
            return False
        await session.stop()
        try:
            await session.vc.disconnect(force=True)
        except Exception:
            log.exception("Disconnect failed")
        return True

    async def leave_all(self) -> None:
        for guild_id in list(self.sessions):
            await self.leave(guild_id)

    async def on_voice_state_update(self, member: discord.Member, before: discord.VoiceState, after: discord.VoiceState) -> None:
        guild = member.guild
        if self.bot.user and member.id == self.bot.user.id:
            if after.channel is None and guild.id in self.sessions:
                log.info("Bot was disconnected from voice in %s", guild.name)
                await self.leave(guild.id)
            return
        if guild.id in self.sessions:
            self._check_empty(guild.id)

    def _check_empty(self, guild_id: int) -> None:
        minutes = self.bot.settings.discord.auto_leave_minutes
        session = self.sessions.get(guild_id)
        if not session or minutes <= 0:
            return
        humans = [m for m in getattr(session.vc.channel, "members", []) if not m.bot]
        timer = self._empty_timers.pop(guild_id, None)
        if timer:
            timer.cancel()
        if not humans:
            self._empty_timers[guild_id] = asyncio.create_task(self._auto_leave(guild_id, minutes * 60))

    async def _auto_leave(self, guild_id: int, delay: float) -> None:
        await asyncio.sleep(delay)
        log.info("Leaving guild %s: voice channel empty for %.0f min", guild_id, delay / 60)
        self._empty_timers.pop(guild_id, None)
        await self.leave(guild_id)
