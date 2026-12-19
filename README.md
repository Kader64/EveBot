# EveBot

Discord voice assistant. It joins your voice channel, listens, and answers when it hears its name: *“Evelynn, what's the capital of Australia?”*

English only: speech in other languages is ignored.

```
Discord voice ─► VAD ─► Whisper (large-v3-turbo) ─► wake word? ─► LLM (NVIDIA NIM)
                                                                  │
Discord voice ◄─ mixer ◄─ PCM stream ◄─ TTS server (Qwen3-TTS, voice clone) ◄┘
```

## Requirements

- Docker with the NVIDIA Container Toolkit and an NVIDIA GPU (built for an RTX 3060 Ti, 8 GB)
- A Discord bot token (enable **Message Content Intent** in the Developer Portal)
- An NVIDIA NIM API key (https://build.nvidia.com)

## Quick start

1. Copy `.env.example` to `.env` and set `DISCORD_TOKEN` and `AI_NIM_API_KEY`.
2. Copy `people.example.yaml` to `people.yaml` and fill in your server members (optional, for spoken names).
3. Add the voice reference (see below).
4. `docker compose up --build -d`, then `docker compose logs -f`.
   The first start downloads Whisper (~1.6 GB) and the TTS model into Docker volumes.
5. In Discord, join a voice channel and type `!join`.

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
| Anything without the wake word | Ignored |

- The wake word (`Evelynn`, `Evelyn`, `Eveline`, `Eve`, ...) works anywhere in the sentence. It is detected after you pause (~0.7 s).
- While the bot answers it does not listen at all: anything said during the reply is lost, and a reply cannot be interrupted by voice. Wait for it to finish (or use `!leave`). Listening restarts from scratch right after the last word.
- Only one request is handled at a time; there is no queue.

All commands (names, aliases, permissions, on/off) are defined in [`commands.yaml`](#commands). Defaults: `!join` (`!come`), `!leave` (`!disconnect`, `!bye`), `!status`, `!help`, owner-only `!clear`, `!model [name]`, `!diag`, `!shutdown`, `!aliases`, plus the server-management commands below.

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
  main.py  config.py  bot.py        entry point, settings, Discord client (wiring only)
  voice/    session.py              per-guild loop: listen -> wake -> reply -> listen
            pipeline.py             request pipeline: Replier -> command -> recorded answer
            receiver.py             Discord audio in, per-user segmentation (paused while replying)
            playback.py             audio out: mixer with effects
            manager.py  dave.py     join/leave, Discord E2EE (DAVE) glue
  speech/   vad.py  stt.py  wake.py  tts.py  audio.py
  brain/    llm.py  persona.py  replier.py  memory.py  text.py
            routing.py              one LLM call = spoken reply OR command (tools / [[CMD]] tag)
  commands/ system.py  spec.py  registry.py  executor.py     every command: load, check, run
            text_commands.py        "!name" frontend          voice_router.py  voice frontend (prompt for the LLM)
            handlers/               code behind a command (bot_control.py, moderation.py)
            people.py  resolver.py  spoken names -> members   voicelines.py  voicegen.py  recorded answers
            cli/                    gen_voicelines.py, probe_llm.py
commands.yaml  people.example.yaml  command definitions, template for spoken names of members
people.yaml                         local spoken names of members (gitignored; copy from people.example.yaml)
assets/voicelines/<status>/*.wav    recorded answers for voice commands (generated at startup)
data/                               conversation memory: data/memory/<server id>.json (bind mount)
tts/<backend>/                      TTS server images
voices/evelynn/                     voice reference
```

Models live in Docker volumes (`models`, `tts_cache`); conversation memory is a plain folder, `./data`, so you can read it. On a Linux host create it yourself (`mkdir data`) so it belongs to you and is writable by uid 1000.

## Commands

`commands.yaml` is the single place for every command of the bot: name, aliases, who may use it,
text and/or voice, on/off. `config.yaml` (`commands:`) only holds global switches (`voice_enabled`,
`protected_user_ids`, `voice_router`, paths).

**Bot control** (text only): `!join` (alias `!come`), `!leave` (`!disconnect`, `!bye`), `!status` (`!state`), `!help`,
and for owners `!clear` (`!clr`), `!model [name]`, `!diag`, `!shutdown` (`!exit`), `!aliases`.

**Server management** (text and voice):

| Text | Voice (after the wake word) | Needs (speaker **and** bot) |
|---|---|---|
| `!mute John` / `!unmute John` | “Evelynn, mute John” | Mute Members |
| `!deafen John` / `!undeafen John` | “...deafen John” | Deafen Members |
| `!silence John` / `!unsilence John` | “...mute and deafen John” | Mute + Deafen Members |
| `!kick John` (out of the **voice channel**, never the server) | “...kick John out of the channel” | Move Members |
| `!dm John text` (alias `!tell`) | “...tell John that dinner is ready” | nothing, 30 s cooldown |

Targets: `John`, `"John Smith"`, a mention or an ID. By voice only people in the bot's channel can be
targeted (DMs: anyone on the server); by text anyone in a voice channel. The bot and `protected_user_ids`
can never be targeted. Permissions are checked in the channel where the action happens.

**How a voice command is recognised.** There is no fixed phrase: the wake word is required, then the
same LLM call that would answer a question may instead call a command (“mute John”, “shut Mike up”) -
or just talk if you only *discuss* muting. The model sees the enabled voice commands and the members it
may target (speaker, bot's channel, people from `people.yaml`); its answer is validated, the target is
matched again locally and permissions are checked against the real speaker. The answer is a recorded
clip (success / denied / not_found / failed), so there is no LLM or TTS wait; the bot does not listen
while it plays. Denials never say which permission is missing. Text commands reply in the channel and
do say it.

### Adding, changing and disabling commands

- **Disable**: `enabled: false` in `commands.yaml` (or `text: false` / `voice: false` for one channel).
- **Rename / aliases**: change `aliases:` (or the key) of the entry. Names may not clash with each other.
- **Owner only**: `owner_only: true`. **Discord permissions**: `permissions: [mute_members]`.
- **Variant of existing behaviour** (e.g. “unmute and deafen”): copy an entry, change name and `params`.
- **New behaviour**: a small class with `@register_handler` in `commands/handlers/`.
- The file is validated at startup; mistakes name the offending key. Saving it restarts the dev bot.

### Spoken names (`people.yaml`)

Copy `people.example.yaml` to `people.yaml`:

```yaml
people:
- user: 123456789012345678       # user ID (or exact username)
    aliases: [John, Johnny]
```
An alias finds the person, appears in the LLM prompt next to the member and is added to the Whisper
hotwords. `!aliases` (owner) shows what each alias resolved to; entries matching nobody are logged at startup.

### Voice answers

Texts are in `commands.yaml` under `voicelines:`. **At startup the bot checks `assets/voicelines/`**: every
line must exist as `gen-<hash>.wav`, where the hash covers the text, `tts.voice`, `tts.model` and
`tts.speed`. Missing files are logged (`Missing voice line ...`), rendered with the TTS server, and the
bot stays “Loading...” until they exist. So:

- changing the voice = edit `tts.voice` in `config.yaml` and restart; outdated files are replaced and deleted,
- editing a text = restart; only that line is rendered again,
- a TTS or disk error is logged and does not block startup (plain sounds are used for missing lines).

Your own 16-bit WAV files in `assets/voicelines/<status>/` (any name not starting with `gen-`) are used too and
never touched. To get different takes of the same lines run
`docker compose exec evebot python -m evebot.commands.cli.gen_voicelines --force`.

### Which LLM mode?

`commands.voice_router: tools` uses native function calling; `tag` makes the model answer with
`[[CMD mute {"target": "John"}]]` and works with models without tool support. Check your models:

```
docker compose exec evebot python -m evebot.commands.cli.probe_llm
```
`OK` per mode means a clear command was routed and a normal question was spoken. A model that
fails both modes should not be the primary model while voice commands are enabled.

### Setup checklist

1. Developer Portal -> Bot -> enable **Server Members Intent** (next to Message Content).
2. Give the bot Mute Members, Deafen Members and Move Members (role or invite link).
3. Copy `people.example.yaml` to `people.yaml` and fill it in, then run `probe_llm` once to choose `voice_router`.
4. First start renders the voice lines (watch the logs); later starts only check the files.

## Docker cheat sheet

```
docker compose up --build -d          start / rebuild
docker compose logs -f evebot         bot logs
docker compose logs -f tts            TTS logs
docker compose restart evebot         restart the bot (changes in ./evebot, config.yaml, commands.yaml, people.yaml reload automatically)
docker compose down                   stop
docker compose down -v                stop and delete downloaded models (conversation memory stays in ./data)
```

## Troubleshooting

- **Bot does not react:** set `LOG_LEVEL=DEBUG` to see every transcript and why it was dropped (`language`, `no_speech`, no wake word).
- **Everything is dropped as non-English:** lower `STT_MIN_LANGUAGE_PROBABILITY`; very short phrases are detected less reliably.
- **TTS error at startup:** check `docker compose logs tts` and that `voices/evelynn/reference.wav` and `ref_text` exist.
- **Out of GPU memory:** use `STT_MODEL=small` or `STT_COMPUTE_TYPE=int8`, or stop other GPU programs.
- **Voice command does nothing / is spoken as chat:** `LOG_LEVEL=DEBUG` shows the transcript; the log line `Voice command intent:` appears when the model chose a command. Run `probe_llm`, try `commands.voice_router: tag`, and add the name to `people.yaml` if it is misheard.
- **“No member matching ...” by voice:** only people in the bot's channel are candidates; check `!aliases`, and that the Server Members Intent is enabled.
- **YAML edits not picked up:** single-file mounts break when an editor replaces the file instead of writing into it; save in place or `docker compose restart evebot`.
- **Voice receive does not work:** `!diag` shows the DAVE status; check `discord.py` / `davey` versions.