"""Registry of voice actions: exposes them to the LLM as tools and runs them with permission checks.

To add an action, create an ``Action`` and call ``bot.actions.register(action)`` in ``EveBot.setup_hook``.
"""

from __future__ import annotations

import json
import logging

from evebot.actions.base import Action, ActionContext
from evebot.brain.llm import ToolCall

log = logging.getLogger(__name__)


class ActionRegistry:
    def __init__(self) -> None:
        self._actions: dict[str, Action] = {}

    def register(self, action: Action) -> None:
        self._actions[action.name] = action

    def specs(self) -> list[dict]:
        return [
            {"type": "function", "function": {"name": a.name, "description": a.description, "parameters": a.parameters}}
            for a in self._actions.values()
        ]

    async def run(self, call: ToolCall, ctx: ActionContext | None) -> str:
        action = self._actions.get(call.name)
        if action is None or ctx is None:
            return f"Unknown action: {call.name}"
        member = ctx.member
        if action.owner_only and not (member and await ctx.bot.is_owner(member)):
            return "Refused: only the bot owner may do that."
        if action.permissions:
            have = member.guild_permissions if member else None
            missing = [p for p in action.permissions if not (have and getattr(have, p, False))]
            if missing:
                return f"Refused: the speaker lacks permission ({', '.join(missing)})."
        try:
            args = json.loads(call.arguments or "{}")
            return await action.handler(ctx, args)
        except Exception as e:
            log.exception("Action %s failed", call.name)
            return f"Action failed: {type(e).__name__}: {e}"
