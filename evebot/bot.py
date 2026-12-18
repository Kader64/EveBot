"""Discord client (wiring of all components) and chat commands."""

from __future__ import annotations

import asyncio
import logging
import time

import discord
from discord.ext import commands

from evebot.actions.registry import ActionRegistry
from evebot.brain.llm import NIMClient
from evebot.brain.memory import MemoryStore
from evebot.brain.replier import Replier
from evebot.config import Settings
from evebot.speech.stt import FasterWhisperSTT
from evebot.speech.tts import TTSClient
from evebot.speech.vad import SileroVAD
from evebot.voice import dave
from evebot.voice.manager import VoiceManager

log = logging.getLogger(__name__)


class EveBot(commands.Bot):
    def __init__(self, settings: Settings):
        intents = discord.Intents.default()
        intents.message_content = True  # privileged: enable in the Developer Portal
        intents.voice_states = True
        # Start as "Do Not Disturb / Loading..." so the bot never shows as available before it can talk.
        super().__init__(command_prefix=settings.discord.command_prefix, intents=intents,
                         help_command=commands.DefaultHelpCommand(),
                         status=discord.Status.dnd, activity=discord.Game(name="Loading..."))
        self.settings = settings
        models = settings.paths.models_dir
        self.vad = SileroVAD(models / "silero" / "silero_vad.onnx")
        self.stt = FasterWhisperSTT(settings.stt, models / "whisper")
        self.tts = TTSClient(settings.tts)
        self.llm = NIMClient(settings.ai)
        self.memory = MemoryStore(settings.ai.conversation_turns, settings.paths.data_dir)
        self.actions = ActionRegistry()
        self.replier = Replier(self.llm, self.tts, self.actions)
        self.voice_manager = VoiceManager(self)
        self.started_at = time.time()
        self.models_ready = asyncio.Event()  # VAD + STT loaded
        self.fully_ready = asyncio.Event()   # speech models loaded AND TTS server warmed up
        self._loading_task: asyncio.Task | None = None

    async def is_owner(self, user: discord.abc.User) -> bool:
        if user.id in self.settings.discord.owner_ids:
            return True
        try:
            return await super().is_owner(user)
        except Exception:
            return False

    async def setup_hook(self) -> None:
        dave.install()
        self._ensure_opus()
        await self.llm.start()
        await self.tts.start()
        await self.add_cog(Commands(self))
        self._loading_task = asyncio.create_task(self._load_models(), name="load-models")

    async def _set_presence(self) -> None:
        """Online + listening when everything is ready, otherwise unavailable (DND) with "Loading..."."""
        if self.fully_ready.is_set():
            await self.change_presence(
                status=discord.Status.online,
                activity=discord.Activity(type=discord.ActivityType.listening, name="“Evelynn”"),
            )
        else:
            await self.change_presence(status=discord.Status.dnd, activity=discord.Game(name="Loading..."))

    async def _load_models(self) -> None:
        """Runs in the background. The bot stays DND "Loading..." until speech models AND TTS are ready."""
        try:
            log.info("Loading models (first start downloads Whisper, this can take several minutes)...")

            async def load_speech() -> None:
                await asyncio.gather(asyncio.to_thread(self.vad.load), asyncio.to_thread(self.stt.load))
                self.models_ready.set()
                log.info("Speech models ready")

            # Speech models and the TTS server (compile + warm-up) load in parallel.
            _, tts_ok = await asyncio.gather(load_speech(), self.tts.wait_ready())
            await self.wait_until_ready()
            if tts_ok:
                self.fully_ready.set()
                await self._set_presence()
                log.info("EveBot is ready")
            else:
                await self.change_presence(
                    status=discord.Status.dnd, activity=discord.Game(name="TTS unavailable")
                )
                log.error("TTS server is not ready; staying unavailable (check the evebot-tts container)")
        except Exception:
            log.exception("Model loading failed")

    @staticmethod
    def _ensure_opus() -> None:
        if discord.opus.is_loaded():
            return
        for name in ("libopus.so.0", "libopus.so", "opus"):
            try:
                discord.opus.load_opus(name)
                return
            except OSError:
                continue
        log.error("libopus not found: voice receive will not work")

    async def on_ready(self) -> None:
        log.info("Logged in as %s in %d guild(s)", self.user, len(self.guilds))
        if not self.fully_ready.is_set():
            await self._set_presence()

    async def on_voice_state_update(self, member, before, after) -> None:
        await self.voice_manager.on_voice_state_update(member, before, after)

    async def on_command_error(self, ctx: commands.Context, error: commands.CommandError) -> None:
        error = getattr(error, "original", error)
        if isinstance(error, commands.CommandNotFound):
            return
        if isinstance(error, commands.NoPrivateMessage):
            await ctx.reply("This command only works in a server.")
        elif isinstance(error, commands.CheckFailure):
            await ctx.reply("Only the bot owner can use that.")
        elif isinstance(error, commands.UserInputError):
            await ctx.reply(f"Bad argument: {error}")
        else:
            log.error("Command %s failed", ctx.command, exc_info=error)
            await ctx.reply("Something went wrong. Details are in the logs.")

    async def close(self) -> None:
        log.info("Shutting down...")
        if self._loading_task:
            self._loading_task.cancel()
        await self.voice_manager.leave_all()
        await self.llm.close()
        await self.tts.close()
        self.stt.close()
        await super().close()


class Commands(commands.Cog):
    def __init__(self, bot: EveBot):
        self.bot = bot

    async def cog_check(self, ctx: commands.Context) -> bool:
        if ctx.guild is None:
            raise commands.NoPrivateMessage()
        return True

    @commands.command(name="cometome", aliases=["join", "come"], help="Join your voice channel")
    async def cometome(self, ctx: commands.Context) -> None:
        if not self.bot.fully_ready.is_set():
            await ctx.reply("I'm still loading (speech models and voice engine). Try again in a minute.")
            return
        voice = getattr(ctx.author, "voice", None)
        if voice is None or voice.channel is None:
            await ctx.reply("Join a voice channel first.")
            return
        channel = voice.channel
        perms = channel.permissions_for(ctx.guild.me)
        if not (perms.connect and perms.speak):
            await ctx.reply("I need the **Connect** and **Speak** permissions on that channel.")
            return
        async with ctx.typing():
            try:
                await self.bot.voice_manager.join(channel)
            except Exception as e:
                log.exception("Join failed")
                await ctx.reply(f"Could not join: `{type(e).__name__}: {e}`")
                return
        await ctx.reply(f"I'm in **{channel.name}**. Say “Evelynn” and ask away.")

    @commands.command(name="leave", aliases=["disconnect", "bye"], help="Leave the voice channel")
    async def leave(self, ctx: commands.Context) -> None:
        if await self.bot.voice_manager.leave(ctx.guild.id):
            await ctx.reply("Until next time.")
        else:
            await ctx.reply("I'm not in a voice channel.")

    @commands.command(name="status", aliases=["state"], help="Show bot status")
    async def status(self, ctx: commands.Context) -> None:
        session = self.bot.voice_manager.get(ctx.guild.id)
        if session is None:
            await ctx.reply("I'm not in a voice channel.")
            return
        st = session.status()
        embed = discord.Embed(title="Evelynn status", color=discord.Color.dark_magenta())
        embed.add_field(name="Channel", value=st["channel"] or "?")
        embed.add_field(name="Speaking", value="yes" if st["speaking"] else "no")
        embed.add_field(name="Queued", value=str(st["queued"]))
        embed.add_field(name="LLM", value=self.bot.llm.current_model, inline=False)
        embed.add_field(name="TTS", value=self.bot.settings.tts.backend)
        embed.add_field(name="Requests", value=str(st["queries"]))
        embed.add_field(name="Memory turns", value=str(st["memory_turns"]))
        embed.add_field(name="Uptime", value=f"{st['uptime_s'] // 60} min")
        await ctx.reply(embed=embed)

    @commands.command(name="clear", aliases=["clr"], help="Clear conversation memory (owner)")
    @commands.is_owner()
    async def clear(self, ctx: commands.Context) -> None:
        await self.bot.memory.clear(ctx.guild.id)
        await ctx.reply("Memory wiped.")

    @commands.command(name="model", help="Show or switch the LLM: !model [name] (owner)")
    @commands.is_owner()
    async def model(self, ctx: commands.Context, name: str | None = None) -> None:
        llm = self.bot.llm
        if name is None:
            lines = [f"Current: `{llm.current_model}`"]
            for m, h in llm.model_status().items():
                lines.append(f"{'🟢' if h.healthy else '🔴'} `{m}` (failures in a row: {h.consecutive_failures})")
            await ctx.reply("\n".join(lines))
            return
        try:
            llm.set_model(name)
        except ValueError:
            await ctx.reply("Unknown model. Available:\n" + "\n".join(f"`{m}`" for m in llm.model_status()))
            return
        await ctx.reply(f"Switched to `{name}`.")

    @commands.command(name="diag", help="Voice diagnostics: DAVE / opus (owner)")
    @commands.is_owner()
    async def diag(self, ctx: commands.Context) -> None:
        await ctx.reply(
            f"opus: {discord.opus.is_loaded()}\nDAVE: `{dave.summary()}`\n"
            "ok↑ = decryption works; fail/not_ready↑ = davey / discord.py version problem"
        )

    @commands.command(name="shutdown", aliases=["exit"], help="Shut the bot down (owner)")
    @commands.is_owner()
    async def shutdown(self, ctx: commands.Context) -> None:
        await ctx.reply("Shutting down.")
        await self.bot.close()
