"""Manually re-render the voice lines (the bot already does this for missing ones at startup).

    docker compose exec evebot python -m evebot.commands.cli.gen_voicelines [--force] [--url URL]

``--force`` renders every line again, e.g. to get a different take from the TTS.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys

from evebot.commands.spec import load_commands_file
from evebot.commands.voicegen import sync_voicelines
from evebot.config import Settings
from evebot.speech.tts import TTSClient

log = logging.getLogger("gen_voicelines")


async def run(args: argparse.Namespace) -> int:
    settings = Settings.load(args.config)
    if args.url:
        settings.tts.url = args.url
    texts = load_commands_file(settings.commands.commands_file).voicelines
    if not texts:
        log.error("No 'voicelines:' section in %s", settings.commands.commands_file)
        return 1
    tts = TTSClient(settings.tts)
    await tts.start()
    try:
        if not await tts.wait_ready(timeout_s=args.wait):
            return 1
        report = await sync_voicelines(tts, texts, settings.commands.voicelines_dir, force=args.force)
    finally:
        await tts.close()
    log.info("Done: %s", report)
    return 0 if report.ok else 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", help="config.yaml path (default: EVEBOT_CONFIG_FILE or ./config.yaml)")
    parser.add_argument("--url", help="TTS server URL override, e.g. http://127.0.0.1:8880 when run on the host")
    parser.add_argument("--force", action="store_true", help="render every line again")
    parser.add_argument("--wait", type=float, default=900.0, help="seconds to wait for the TTS server")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    sys.exit(asyncio.run(run(parser.parse_args())))


if __name__ == "__main__":
    main()
