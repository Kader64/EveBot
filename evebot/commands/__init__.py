"""Server-management commands (mute, deafen, voice kick, DM, ...) usable by text and by voice.

Entry point: ``CommandSystem``. Definitions live in ``commands.yaml``, spoken names in ``people.yaml``.
"""

from evebot.commands.system import CommandSystem

__all__ = ["CommandSystem"]
