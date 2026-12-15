# EveBot

Discord voice assistant that talks like **Evelynn** (League of Legends). It joins your voice channel, listens, and answers when it hears its name: *“Evelynn, what's the capital of Australia?”*

English only: speech in other languages is ignored.

```
Discord voice ─► VAD ─► Whisper (large-v3-turbo) ─► wake word? ─► request queue ─► LLM (NVIDIA NIM)
                                                                                        │
Discord voice ◄─ ducking mixer ◄─ PCM stream ◄─ TTS server (Qwen3-TTS, voice clone) ◄───┘
```

## Requirements

- Docker with the NVIDIA Container Toolkit and an NVIDIA GPU (built for an RTX 3060 Ti, 8 GB)
- A Discord bot token (enable **Message Content Intent** in the Developer Portal)
- An NVIDIA NIM API key (https://build.nvidia.com)

## Quick start

1. Copy `.env.example` to `.env` and set `DISCORD_TOKEN` and `AI_NIM_API_KEY`.
2. Add the voice reference (see below).
3. `docker compose up --build -d`, then `docker compose logs -f`.
   The first start downloads Whisper (~1.6 GB) and the TTS model into Docker volumes.
4. In Discord, join a voice channel and type `!cometome`.

### Voice reference (`voices/evelynn/`)

The TTS server clones the voice from one clean clip:

- `reference.wav`: 5-15 s, one speaker, no music or effects.
- `meta.json`: set `ref_text` to the **exact** words spoken in the clip. Without it the server refuses to synthesize.

If you have several clips, pick the cleanest or join them into one file (up to ~15 s).

## Using the bot

| You say | What happens |
|---|---|
| “Hey Evelynn, tell me a joke” | Activation sound, the whole sentence is the request |
| “Evelynn” (alone) | Activation sound, your next sentence is the request (6 s window) |
| “Evelynn, stop” / “quiet” / “enough” / “shut up” / “never mind” | Stops talking and clears the queue |
| Anything without the wake word | Ignored |

- The wake word (`Evelynn`, `Evelyn`, `Eveline`, `Eve`, ...) works anywhere in the sentence. It is detected after you pause (~0.7 s).
- The bot keeps listening while it talks. New requests are queued (max 3) and answered in order.
- While anybody talks, the bot's volume drops to 30% and returns ~0.4 s after they stop. Use headphones: mic echo of the bot would keep it ducked.

Commands: `!join`, `!leave`, `!status`, and for owners `!clear` (memory), `!model [name]`, `!diag`, `!shutdown`.

## Configuration

`config.yaml` holds defaults and is commented. Any value can be overridden by an environment variable or `.env` using `SECTION_KEY`, e.g. `STT_MODEL=small`, `AUDIO_DUCK_VOLUME=0.2`, `WAKE_WORDS=evelynn,eve`, `DISCORD_OWNER_IDS=123,456`. Precedence: environment / `.env` > `config.yaml` > defaults.

## Changing the TTS model

The bot only talks HTTP to the `tts` container (`POST /v1/audio/speech`, streamed 16-bit mono PCM). The backend is a folder in `tts/`:

1. Set `TTS_BACKEND=<folder>` in `.env`.
2. Adjust `TTS_URL`, `TTS_MODEL`, `TTS_VOICE`, `TTS_SAMPLE_RATE` in `.env` if the new server differs.
3. `docker compose up --build -d`.

A new backend is a folder `tts/<name>/` with a `Dockerfile` for a server that listens on port 8880, implements the endpoint above and reads voice profiles from `/voices/profiles`. If a server's API needs something the bot does not send, change `evebot/speech/tts.py`.

The `qwen3` backend runs [Qwen3-TTS-Openai-Fastapi](https://github.com/groxaxo/Qwen3-TTS-Openai-Fastapi) (pinned commit) with the 0.6B-Base model, `optimized` backend, native streaming. Tuning is in `tts/qwen3/config.yaml`; for lower latency try `use_compile: true` (slow first start, needs a compiler in the image) or a smaller `emit_every_frames`.

## Project layout

```
evebot/
  main.py  config.py  bot.py        entry point, settings, Discord client and commands
  voice/    session.py              per-guild loop: listen -> wake -> queue -> reply
            receiver.py             Discord audio in, per-user segmentation
            playback.py             audio out: mixer with ducking and effects
            manager.py  dave.py     join/leave, Discord E2EE (DAVE) glue
  speech/   vad.py  stt.py  wake.py  tts.py  audio.py
  brain/    llm.py  persona.py  replier.py  memory.py  text.py  intents.py
  actions/  base.py  registry.py    voice actions on Discord (empty for now)
tts/<backend>/                      TTS server images
voices/evelynn/                     voice reference
```

Models live in Docker volumes (`models`, `tts_cache`); conversation memory in the `data` volume.

## Voice actions (planned)

`evebot/actions/` is the hook for “Evelynn, move everyone to the other channel”. An `Action` has a name, description, JSON-schema parameters, an async handler and the Discord permissions the speaker must have. Register it in `EveBot.setup_hook` with `self.actions.register(...)`. The LLM client already streams tool calls, and `Replier` runs them through the registry (permission check included) and feeds the result back to the model. Whether a given NIM model supports tool calling has to be verified when the first action is added.

## Docker cheat sheet

```
docker compose up --build -d          start / rebuild
docker compose logs -f evebot         bot logs
docker compose logs -f tts            TTS logs
docker compose restart evebot         restart the bot (Python changes in ./evebot reload automatically)
docker compose down                   stop
docker compose down -v                stop and delete downloaded models and memory
```

## Troubleshooting

- **Bot does not react:** set `LOG_LEVEL=DEBUG` to see every transcript and why it was dropped (`language`, `no_speech`, no wake word).
- **Everything is dropped as non-English:** lower `STT_MIN_LANGUAGE_PROBABILITY`; very short phrases are detected less reliably.
- **TTS error at startup:** check `docker compose logs tts` and that `voices/evelynn/reference.wav` and `ref_text` exist.
- **Out of GPU memory:** use `STT_MODEL=small` or `STT_COMPUTE_TYPE=int8`, or stop other GPU programs.
- **Voice receive does not work:** `!diag` shows the DAVE status; check `discord.py` / `davey` versions.

> *Disclaimer: This is an unofficial fan project. League of Legends and Evelynn are trademarks or registered trademarks of Riot Games, Inc. This project is not endorsed by or affiliated with Riot Games.*
