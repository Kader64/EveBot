"""DAVE (Discord end-to-end encrypted voice) support for *receiving* audio.

Since 2026-03-02 Discord requires DAVE.  ``discord.py>=2.7`` negotiates it (via
``davey``) and decrypts/encrypts what the bot *sends*, but ``discord-ext-voice-recv``
0.5.2a179 only removes the transport layer: every frame it hands to the Opus decoder
is still DAVE-encrypted, so the bot "joins and hears noise".

This module patches ``AudioReader`` so that, right after transport decryption, each
frame is decrypted with the voice connection's own ``dave_session``.  Frames that
cannot be decrypted become Opus silence instead of static.

Note: pin ``davey>=0.1.7,<0.2`` - discord.py 2.7.1 does not call the
``prepare_transition``/``execute_transition`` API introduced in davey 0.2.
"""

from __future__ import annotations

import functools
import logging
from collections import Counter
from typing import Any

log = logging.getLogger(__name__)

OPUS_SILENCE = b"\xf8\xff\xfe"
DAVE_MAGIC = b"\xfa\xfa"  # DAVE frames end with this marker

stats: Counter[str] = Counter()
_installed = False


def _media_type_audio() -> Any:
    import davey

    return davey.MediaType.audio


def decrypt_frame(voice_client: Any, ssrc: int, data: bytes, *, padded: bool = False) -> bytes:
    """Return the Opus payload for ``data`` (already transport-decrypted)."""
    conn = getattr(voice_client, "_connection", None)
    session = getattr(conn, "dave_session", None)
    if session is None or not getattr(conn, "dave_protocol_version", 0):
        stats["bypass"] += 1  # call is not end-to-end encrypted
        return data

    if padded and data and 0 < data[-1] < len(data):  # RTP padding (RFC 3550 5.1)
        data = data[: -data[-1]]
        stats["padded"] += 1

    if not data.endswith(DAVE_MAGIC):
        stats["passthru"] += 1  # unencrypted keep-alive / silence frame
        return data
    if not getattr(session, "ready", False):
        stats["not_ready"] += 1
        return OPUS_SILENCE

    user_id = voice_client._get_id_from_ssrc(ssrc)
    if user_id is None:
        stats["nouser"] += 1
        return OPUS_SILENCE
    try:
        out = bytes(session.decrypt(user_id, _media_type_audio(), data))
    except Exception as e:  # davey raises on bad keys / epochs
        stats["fail"] += 1
        if stats["fail"] in (1, 10, 100) or stats["fail"] % 1000 == 0:
            log.warning("DAVE decrypt failed (%s) x%d", e, stats["fail"])
        return OPUS_SILENCE
    stats["ok"] += 1
    return out


def install() -> bool:
    """Patch voice-recv once. Returns False when voice-recv is unavailable."""
    global _installed
    if _installed:
        return True
    try:
        from discord.ext.voice_recv import reader
    except ImportError:
        log.error("discord-ext-voice-recv is not installed; voice receive disabled")
        return False

    original_init = reader.AudioReader.__init__

    @functools.wraps(original_init)
    def patched_init(self: Any, *args: Any, **kwargs: Any) -> None:
        original_init(self, *args, **kwargs)
        wrap_decryptor(self)

    reader.AudioReader.__init__ = patched_init  # type: ignore[method-assign]
    _guard_opus_decode()
    _installed = True
    log.info("DAVE receive patch installed")
    return True


def _guard_opus_decode() -> None:
    """One undecodable frame must not kill the packet router.

    voice-recv does not catch ``OpusError``; the router thread dies and calls
    ``stop_listening()``, so the bot silently stops hearing anyone.  Treat a bad frame as
    20 ms of silence instead (and reset the decoder so its state stays sane).
    """
    from discord.ext.voice_recv import opus as vr_opus
    from discord.opus import Decoder, OpusError

    original = vr_opus.PacketDecoder._decode_packet
    silence = bytes(Decoder.FRAME_SIZE)

    @functools.wraps(original)
    def safe_decode(self: Any, packet: Any) -> Any:
        try:
            return original(self, packet)
        except OpusError as e:
            stats["opus_error"] += 1
            if stats["opus_error"] in (1, 10, 100) or stats["opus_error"] % 1000 == 0:
                log.warning("Opus decode failed (%s) x%d - frame replaced with silence", e, stats["opus_error"])
            try:
                self._decoder = Decoder()
            except Exception:  # pragma: no cover
                pass
            return packet, silence

    vr_opus.PacketDecoder._decode_packet = safe_decode  # type: ignore[method-assign]


def wrap_decryptor(audio_reader: Any) -> None:
    decryptor = audio_reader.decryptor
    original = decryptor.decrypt_rtp

    def decrypt_rtp(packet: Any) -> bytes:
        data = original(packet)
        return decrypt_frame(audio_reader.voice_client, packet.ssrc, data, padded=bool(getattr(packet, "padding", False)))

    decryptor.decrypt_rtp = decrypt_rtp


def summary() -> dict[str, int]:
    return dict(stats)