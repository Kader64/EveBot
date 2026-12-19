"""Builds the per-request ``RoutingPlan``: tells the LLM which commands exist and whom they may target."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import chain
from typing import Literal

from evebot.brain.routing import RoutingPlan
from evebot.commands.models import CommandContext
from evebot.commands.people import PeopleDirectory
from evebot.commands.registry import CommandRegistry, RegisteredCommand

_CONTROL = re.compile(r"[\x00-\x1f\x7f\[\]{}<>`\"]+")
_NAME_MAX = 32

_RULES = """
VOICE COMMANDS
Besides talking, you can run server-management commands. The text comes from speech recognition, so phrasing is loose and names may be misspelled.
- Run a command only when the speaker clearly orders it right now. If they merely talk about it, joke, ask a question, or ask what you can do, just answer in character and run nothing.
- When you run a command, write no spoken text at all. The system plays a recorded answer by itself.
- For a member argument use the matching name from the member list exactly as written there. If nobody matches, pass the name as it was said. "me" or "myself" means the speaker.
"""


@dataclass(frozen=True, slots=True)
class Candidate:
    name: str
    aliases: tuple[str, ...] = ()


def safe_name(text: str) -> str:
    """Nicknames are user-controlled and end up in the prompt: strip anything that could look like syntax."""
    return " ".join(_CONTROL.sub(" ", text).split())[:_NAME_MAX]


class VoiceIntentRouter:
    def __init__(
        self,
        registry: CommandRegistry,
        people: PeopleDirectory,
        mode: Literal["tools", "tag"] = "tools",
        max_candidates: int = 25,
    ):
        self.registry, self.people, self.mode, self.max_candidates = registry, people, mode, max_candidates

    # ------------------------------------------------------------------ IntentRouter

    def plan(self, context: object | None) -> RoutingPlan | None:
        if not isinstance(context, CommandContext) or context.source != "voice":
            return None
        return self.build_plan(safe_name(context.actor.display_name), self._candidates(context))

    # ------------------------------------------------------------------ plan building

    def build_plan(self, speaker: str, candidates: Sequence[Candidate]) -> RoutingPlan | None:
        commands = self.registry.for_source("voice")
        if not commands:
            return None
        members = "\n".join(
            f"- {c.name}" + (f" [{', '.join(c.aliases)}]" if c.aliases else "") for c in candidates
        ) or "- (nobody)"
        prompt = f'{_RULES}Speaker: "{speaker}".\nMembers you can target (aliases in brackets):\n{members}\n'
        if self.mode == "tools":
            tools = [self._tool(c) for c in commands]
            return RoutingPlan(prompt, frozenset(c.name for c in commands), tools)
        return RoutingPlan(prompt + self._tag_instructions(commands), frozenset(c.name for c in commands))

    @staticmethod
    def _tool(cmd: RegisteredCommand) -> dict:
        properties = {
            a.name: {
                "type": "string",
                "description": a.description + (" (name from the member list)" if a.kind == "member" else ""),
            }
            for a in cmd.handler.arguments
        }
        description = cmd.spec.description
        if cmd.spec.voice_examples:
            description += " Examples: " + "; ".join(f'"{e}"' for e in cmd.spec.voice_examples)
        return {
            "type": "function",
            "function": {
                "name": cmd.name,
                "description": description,
                "parameters": {"type": "object", "properties": properties, "required": [a.name for a in cmd.handler.arguments if a.required]},
            },
        }

    @staticmethod
    def _tag_instructions(commands: Iterable[RegisteredCommand]) -> str:
        lines = [
            'To run a command, reply with ONLY one tag and nothing else, exactly like this:',
            '[[CMD command_name {"argument": "value"}]]',
            "Commands:",
        ]
        for cmd in commands:
            args = {a.name: f"<{a.description}>" for a in cmd.handler.arguments}
            examples = f' Examples: {"; ".join(cmd.spec.voice_examples)}.' if cmd.spec.voice_examples else ""
            lines.append(f"- {cmd.name} {json.dumps(args)}: {cmd.spec.description}{examples}")
        return "\n".join(lines) + "\n"

    # ------------------------------------------------------------------ candidates

    def _candidates(self, ctx: CommandContext) -> list[Candidate]:
        in_channel = [m for m in getattr(ctx.voice_channel, "members", ()) if not m.bot]
        aliased = [m for m in self.people.members_in(ctx.guild) if not m.bot]
        out: list[Candidate] = []
        for member in dict.fromkeys(chain([ctx.actor], in_channel, aliased)):
            name = safe_name(member.display_name)
            if name:
                out.append(Candidate(name, tuple(filter(None, map(safe_name, self.people.aliases_for(member))))))
        return out[: self.max_candidates]
