"""Discord client: wiring of all components. Commands live in ``commands.yaml`` (see ``evebot.commands``)."""

from __future__ import annotations

import asyncio
import logging
import time

import discord
from discord.ext import commands

from evebot.brain.llm import NIMClient
from evebot.brain.memory import MemoryStore
from evebot.brain.replier import Replier
from evebot.commands import CommandSystem
from evebot.config import Settings
from evebot.speech.stt import FasterWhisperSTT
from evebot.speech.tts import TTSClient
from evebot.speech.vad import SileroVAD
from evebot.voice import dave
from evebot.voice.manager import VoiceManager
from evebot.voice.pipeline import VoiceRequestPipeline

log = logging.getLogger(__name__)


class EveBot(commands.Bot):
    def __init__(self, settings: Settings):
        intents = discord.Intents.default()
        intents.message_content = True  # privileged: enable in the Developer Portal
        intents.voice_states = True
        intents.members = True  # privileged: needed to find members by name for commands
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
        self.command_system = CommandSystem(settings.commands)
        self.replier = Replier(self.llm, self.tts, self.command_system.router)
        self.voice_pipeline = VoiceRequestPipeline(self.replier, self.command_system)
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
        await self.command_system.start(self)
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
                # Missing voice lines are rendered now; the bot stays "Loading..." until they exist.
                await self.command_system.prepare_voicelines(self.tts)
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
        self.command_system.report_unresolved(self.guilds)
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
