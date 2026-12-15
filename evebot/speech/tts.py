"""TTS client for an OpenAI-compatible server (POST /v1/audio/speech, streamed s16le PCM).

The server is a separate container selected by TTS_BACKEND (see tts/<backend>/).
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator

import httpx
import numpy as np

from evebot.config import TTSConfig

log = logging.getLogger(__name__)


class TTSError(RuntimeError):
    pass


class TTSClient:
    def __init__(self, cfg: TTSConfig):
        self.cfg = cfg
        self._client: httpx.AsyncClient | None = None

    async def start(self) -> None:
        self._client = httpx.AsyncClient(
            base_url=self.cfg.url.rstrip("/"), timeout=httpx.Timeout(self.cfg.timeout_s, connect=5.0)
        )

    async def close(self) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None

    async def stream(self, text: str) -> AsyncIterator[np.ndarray]:
        """Yield mono int16 chunks at ``cfg.sample_rate`` as the server generates them."""
        payload = {
            "model": self.cfg.model,
            "voice": self.cfg.voice,
            "input": text,
            "response_format": "pcm",
            "stream": True,
            "speed": self.cfg.speed,
        }
        try:
            async with self._client.stream("POST", "/v1/audio/speech", json=payload) as resp:
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode("utf-8", "replace")[:300]
                    raise TTSError(f"TTS HTTP {resp.status_code}: {body}")
                carry = b""
                async for chunk in resp.aiter_bytes():
                    data = carry + chunk
                    n = len(data) // 2 * 2
                    carry = data[n:]
                    if n:
                        yield np.frombuffer(data[:n], dtype="<i2")
        except httpx.HTTPError as e:
            raise TTSError(f"TTS request failed: {type(e).__name__}: {e}") from e

    async def wait_ready(self, timeout_s: float = 900.0) -> bool:
        """Poll /health until the server answers, then warm it up with a short sentence."""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            try:
                resp = await self._client.get("/health")
                if resp.status_code == 200 and resp.json().get("status") != "initializing":
                    break
            except (httpx.HTTPError, ValueError):
                pass
            await asyncio.sleep(3)
        else:
            log.error("TTS server not ready after %.0fs (%s)", timeout_s, self.cfg.url)
            return False
        try:
            t0 = time.monotonic()
            async for _ in self.stream("Mm."):
                pass
            log.info("TTS ready (warm-up %.1fs)", time.monotonic() - t0)
        except TTSError as e:
            log.error("TTS warm-up failed: %s (check voices/ profile and TTS container logs)", e)
            return False
        return True
