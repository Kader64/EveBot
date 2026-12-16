"""EveBot entry point: ``python -m evebot.main``."""

from __future__ import annotations

import asyncio
import logging
import signal
import sys

from evebot.config import Settings

log = logging.getLogger("evebot")

_QUIET = ("discord", "discord.ext.voice_recv", "httpx", "httpx2", "httpcore", "faster_whisper", "huggingface_hub", "hf_xet", "urllib3", "filelock", "watchfiles")


def setup_logging(level: str) -> None:
    logging.basicConfig(
        level=level, stream=sys.stdout, force=True,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s", datefmt="%H:%M:%S",
    )
    for name in _QUIET:
        logging.getLogger(name).setLevel(logging.WARNING)


async def run(settings: Settings) -> None:
    from evebot.bot import EveBot  # heavy imports after logging is configured

    bot = EveBot(settings)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop.set)
        except NotImplementedError:
            pass

    runner = asyncio.create_task(bot.start(settings.discord.token.get_secret_value()))
    waiter = asyncio.create_task(stop.wait())
    try:
        done, _ = await asyncio.wait({runner, waiter}, return_when=asyncio.FIRST_COMPLETED)
        if runner in done:
            runner.result()
    finally:
        waiter.cancel()
        await bot.close()
        if not runner.done():
            runner.cancel()
        await asyncio.gather(runner, waiter, return_exceptions=True)


def main() -> int:
    settings = Settings.load()
    setup_logging(settings.logging.level)
    try:
        settings.validate_for_run()
    except ValueError as e:
        log.error("%s (set them in .env)", e)
        return 2
    try:
        asyncio.run(run(settings))
    except Exception:
        log.exception("Fatal error")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
