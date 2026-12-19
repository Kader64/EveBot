"""Checks which of your NIM models can route voice commands, and in which mode (tools or tag).

    docker compose exec evebot python -m evebot.commands.cli.probe_llm

For every model it sends two requests per mode: a clear command ("mute John") that must produce a
command, and a normal question that must produce speech. Result per model:

  tools  OK  = native function calling works  -> keep ``commands.voice_router: tools``
  tools  --  = HTTP error or no tool call     -> try ``tag``
  "+text"    = the model spoke AND called the tool (the spoken part would be discarded or, worse, played)

Needs AI_NIM_API_KEY. Uses a few requests per model.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import time

from evebot.brain.llm import ChatMessage, NIMClient, NIMError, ToolCall
from evebot.brain.persona import build_messages
from evebot.brain.routing import RoutingPlan
from evebot.config import Settings
from evebot.commands.registry import CommandRegistry
from evebot.commands.people import PeopleDirectory
from evebot.commands.spec import load_commands_file
from evebot.commands.voice_router import Candidate, VoiceIntentRouter

CANDIDATES = [Candidate("Alex"), Candidate("John", ("Johnny",)), Candidate("Maria")]
COMMAND_PHRASE = "Evelynn, could you mute John for me please"
CHAT_PHRASE = "Evelynn, what is the capital of France"


async def ask(client: NIMClient, model: str, plan: RoutingPlan, phrase: str) -> tuple[str, float]:
    """Returns (verdict, seconds). Verdict: 'command:<name> <args>' | 'speech' | 'error:<...>'."""
    messages = build_messages([], ChatMessage.from_user(1, "Alex", phrase), plan.system_prompt)
    started = time.monotonic()
    try:
        items = await client.probe(model, messages, plan.tools)
    except NIMError as e:
        return f"error: {str(e)[:90]}", time.monotonic() - started
    elapsed = time.monotonic() - started
    text = "".join(i for i in items if isinstance(i, str)).strip()
    calls = [i for i in items if isinstance(i, ToolCall)]
    if calls:
        intent = plan.intent_from_tool(calls[0])
        tag = f"command:{calls[0].name} {calls[0].arguments}" if intent else f"bad-call:{calls[0].name}"
        return tag + (" +text" if text else ""), elapsed
    parser = plan.new_tag_parser()
    if parser:
        spoken, intent = parser.feed(text)
        if intent:
            return f"command:{intent.name} {intent.args}", elapsed
    return "speech", elapsed


async def run(args: argparse.Namespace) -> int:
    settings = Settings.load(args.config)
    file = load_commands_file(settings.commands.commands_file)
    registry, people = CommandRegistry.from_file(file), PeopleDirectory()
    plans = {}
    for mode in ("tools", "tag"):
        plan = VoiceIntentRouter(registry, people, mode).build_plan("Alex", CANDIDATES)
        if plan is None:
            print("No voice commands are enabled in commands.yaml.")
            return 1
        plans[mode] = plan
    client = NIMClient(settings.ai)
    await client.start()
    try:
        for model in settings.ai.all_models:
            print(f"\n{model}")
            for mode, plan in plans.items():
                cmd, t1 = await ask(client, model, plan, COMMAND_PHRASE)
                chat, t2 = await ask(client, model, plan, CHAT_PHRASE)
                ok = cmd.startswith("command:") and "+text" not in cmd and chat == "speech"
                print(f"  {mode:5} {'OK' if ok else '--'}  command -> {cmd} ({t1:.1f}s) | chat -> {chat} ({t2:.1f}s)")
    finally:
        await client.close()
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", help="config.yaml path")
    logging.basicConfig(level=logging.WARNING)
    sys.exit(asyncio.run(run(parser.parse_args())))


if __name__ == "__main__":
    main()
