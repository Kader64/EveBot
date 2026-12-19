"""Pipeline of one accepted voice request, after STT and the wake word:

    Replier (one LLM call) --chat----> spoken reply (TTS)                        [handled inside Replier]
                           \\-command-> CommandSystem.execute -> recorded voice line

Everything here runs while the session is deaf (half-duplex), so a command can never be triggered by
the bot's own answer.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING

from evebot.brain.memory import ConversationMemory
from evebot.brain.replier import ReplyRequest, ReplyResult, Replier, SpeechStream

if TYPE_CHECKING:
    from evebot.commands import CommandSystem

log = logging.getLogger(__name__)


class VoiceRequestPipeline:
    def __init__(self, replier: Replier, commands: CommandSystem):
        self.replier, self.commands = replier, commands

    async def run(
        self,
        req: ReplyRequest,
        memory: ConversationMemory,
        open_stream: Callable[[], Awaitable[SpeechStream]],
    ) -> ReplyResult:
        result = await self.replier.reply(req, memory, open_stream)
        if result.command is None:
            return result
        outcome = await self.commands.execute(result.command.name, req.context, result.command.args)
        log.info("Command %s by %s: %s (%s)", result.command.name, req.username, outcome.status.value, outcome.message)
        await self.commands.voicelines.play(outcome.status, open_stream)
        return ReplyResult(True, text=outcome.message)
