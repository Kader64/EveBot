"""Intent routing: lets one LLM call decide between a spoken reply and a command.

The command module (``evebot.commands``) builds a ``RoutingPlan`` per request; ``Replier`` only
knows this small contract. Two wire formats are supported:

* **tools** - native function calling: the tool name is the command, the JSON arguments its arguments.
* **tag**   - the model answers with exactly one tag instead of speech: ``[[CMD name {"arg": "value"}]]``.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

from evebot.brain.llm import ToolCall

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class CommandIntent:
    name: str
    args: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class RoutingPlan:
    """Everything the LLM call needs to be able to answer with a command."""

    system_prompt: str                    # appended to the persona prompt
    allowed: frozenset[str]               # command names the model may use
    tools: list[dict] | None = None       # tool specs; ``None`` selects the tag protocol

    def intent_from_tool(self, call: ToolCall) -> CommandIntent | None:
        if call.name not in self.allowed:
            log.warning("Model called unknown command %r", call.name)
            return None
        try:
            args = json.loads(call.arguments or "{}")
        except ValueError:
            log.warning("Model sent invalid JSON arguments for %s: %r", call.name, call.arguments[:120])
            return None
        return CommandIntent(call.name, args) if isinstance(args, dict) else None

    def new_tag_parser(self) -> TagStreamParser | None:
        return TagStreamParser(self.allowed) if self.tools is None else None


class IntentRouter(Protocol):
    def plan(self, context: object | None) -> RoutingPlan | None:
        """Return a plan for this request, or ``None`` when commands are not available."""


_TAG_RE = re.compile(r"^\[\[CMD\s+(\w+)\s*(\{.*\})?\s*\]\]$", re.DOTALL)


class TagStreamParser:
    """Splits a streamed answer into speech or a single leading ``[[CMD ...]]`` tag.

    The decision is made on the first characters, so ordinary speech is passed through with no delay
    beyond the first few characters.
    """

    OPEN, CLOSE = "[[CMD", "]]"

    def __init__(self, allowed: frozenset[str]):
        self._allowed = allowed
        self._buf = ""
        self._state = "start"  # start -> text | tag -> done

    def feed(self, delta: str) -> tuple[str, CommandIntent | None]:
        """Return ``(speech to pass on, intent if a complete tag was read)``."""
        if self._state == "text":
            return delta, None
        if self._state == "done":
            return "", None
        self._buf += delta
        if self._state == "start":
            head = self._buf.lstrip()
            if head.startswith(self.OPEN):
                self._state = "tag"
            elif self.OPEN.startswith(head):
                return "", None  # could still turn into a tag
            else:
                self._state = "text"
                text, self._buf = self._buf, ""
                return text, None
        tag = self._buf.lstrip()
        end = tag.find(self.CLOSE)
        if end < 0:
            return "", None
        self._state = "done"
        return "", self._parse(tag[: end + len(self.CLOSE)])

    def finish(self) -> str:
        """Speech held back at the end of the stream (an unfinished tag is dropped)."""
        text = self._buf if self._state == "start" else ""
        if self._state == "tag":
            log.warning("Unterminated command tag dropped: %r", self._buf[:120])
        self._buf = ""
        return text

    def _parse(self, tag: str) -> CommandIntent | None:
        match = _TAG_RE.match(tag.strip())
        if not match or match.group(1) not in self._allowed:
            log.warning("Malformed or unknown command tag: %r", tag[:120])
            return None
        try:
            args = json.loads(match.group(2) or "{}")
        except ValueError:
            log.warning("Invalid JSON in command tag: %r", tag[:120])
            return None
        return CommandIntent(match.group(1), args) if isinstance(args, dict) else None
