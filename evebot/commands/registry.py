"""Enabled commands, built from ``commands.yaml``."""

from __future__ import annotations

from dataclasses import dataclass

from evebot.commands.handlers import HANDLERS, CommandHandler
from evebot.commands.models import Source
from evebot.commands.spec import CommandsFile, CommandSpec


@dataclass(frozen=True, slots=True)
class RegisteredCommand:
    spec: CommandSpec
    handler: CommandHandler

    @property
    def name(self) -> str:
        return self.spec.name

    def allows(self, source: Source) -> bool:
        return self.spec.voice if source == "voice" else self.spec.text


class CommandRegistry:
    def __init__(self, commands: list[RegisteredCommand]):
        self._by_name = {c.name: c for c in commands}
        self._check_unique_names(commands)

    @classmethod
    def from_file(cls, file: CommandsFile) -> CommandRegistry:
        enabled: list[RegisteredCommand] = []
        for name, spec in file.commands.items():
            handler_cls = HANDLERS.get(spec.handler)
            if handler_cls is None:
                raise ValueError(f"commands.{name}: unknown handler {spec.handler!r} (available: {sorted(HANDLERS)})")
            try:
                handler = handler_cls(spec.params)  # validated even when disabled, so typos surface early
            except ValueError as e:
                raise ValueError(f"commands.{name}.params: {e}") from e
            if spec.enabled:
                enabled.append(RegisteredCommand(spec, handler))
        return cls(enabled)

    @staticmethod
    def _check_unique_names(commands: list[RegisteredCommand]) -> None:
        seen: dict[str, str] = {}
        for cmd in commands:
            for token in (cmd.name, *cmd.spec.aliases):
                if token in seen:
                    raise ValueError(f"commands: {token!r} is used by both {seen[token]!r} and {cmd.name!r}")
                seen[token] = cmd.name

    def get(self, name: str) -> RegisteredCommand | None:
        return self._by_name.get(name)

    def for_source(self, source: Source) -> list[RegisteredCommand]:
        return [c for c in self._by_name.values() if c.allows(source)]
