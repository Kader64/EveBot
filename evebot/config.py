"""Settings. Precedence: environment variables > .env > config.yaml > defaults.

Each section has its own env prefix: DISCORD_*, COMMANDS_*, AUDIO_*, WAKE_*, STT_*, TTS_*, AI_*, LOG_*, PATHS_*.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, PydanticBaseSettingsSource, SettingsConfigDict


def _csv(value: Any) -> Any:
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("["):
            return json.loads(text)
        return [part.strip() for part in text.split(",") if part.strip()]
    return value


class _Section(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", validate_assignment=True
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return env_settings, dotenv_settings, init_settings


class DiscordConfig(_Section):
    model_config = SettingsConfigDict(env_prefix="DISCORD_")

    token: SecretStr = SecretStr("")
    command_prefix: str = "!"
    owner_ids: Annotated[list[int], NoDecode] = Field(default_factory=list)
    auto_leave_minutes: int = Field(5, ge=0)

    _csv_owners = field_validator("owner_ids", mode="before")(_csv)


class CommandsConfig(_Section):
    """Command system (``evebot.commands``). The commands themselves are defined in ``commands_file``,
    spoken names of people in ``people_file``."""

    model_config = SettingsConfigDict(env_prefix="COMMANDS_")

    commands_file: Path = Path("commands.yaml")
    people_file: Path = Path("people.yaml")
    protected_user_ids: Annotated[list[int], NoDecode] = Field(default_factory=list)  # nobody may target these
    voice_enabled: bool = True            # voice commands (text commands are unaffected)
    voice_router: Literal["tools", "tag"] = "tools"   # how the LLM signals a command, see brain/routing.py
    voice_max_candidates: int = Field(25, ge=1)       # members listed to the LLM as possible targets
    voicelines_dir: Path = Path("assets/voicelines")
    voiceline_volume: float = Field(1.0, ge=0, le=1)

    _csv_protected = field_validator("protected_user_ids", mode="before")(_csv)


class AudioConfig(_Section):
    model_config = SettingsConfigDict(env_prefix="AUDIO_")

    vad_threshold: float = Field(0.5, ge=0, le=1)
    vad_min_speech_ms: int = Field(200, ge=32)
    vad_pre_roll_ms: int = Field(300, ge=0)
    silence_ms: int = Field(700, ge=100)
    command_silence_ms: int = Field(1200, ge=100)
    max_utterance_ms: int = Field(30000, ge=1000)
    min_utterance_ms: int = Field(350, ge=0)
    min_rms: float = Field(0.004, ge=0)
    speech_prebuffer_ms: int = Field(600, ge=0)   # audio queued before a reply starts playing
    speech_rebuffer_ms: int = Field(400, ge=0)    # audio queued before resuming after an underrun


class WakeConfig(_Section):
    model_config = SettingsConfigDict(env_prefix="WAKE_")

    # Words of 5 letters or fewer must match exactly; longer ones are matched fuzzily.
    words: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["evelynn", "evelyn", "eveline", "evelin", "evelynne", "eve"]
    )
    threshold: float = Field(0.8, ge=0, le=1)
    min_query_words: int = Field(2, ge=1)
    follow_up_timeout_ms: int = Field(6000, ge=500)
    ack_volume: float = Field(0.6, ge=0, le=1)

    _csv_words = field_validator("words", mode="before")(_csv)

    @field_validator("words")
    @classmethod
    def _lower(cls, v: list[str]) -> list[str]:
        return [w.strip().lower() for w in v if w.strip()]


class STTConfig(_Section):
    model_config = SettingsConfigDict(env_prefix="STT_")

    model: str = "large-v3-turbo"
    device: str = "cuda"
    compute_type: str = "int8_float16"
    beam_size: int = Field(5, ge=1)
    cpu_threads: int = Field(4, ge=0)
    language: str = "en"
    min_language_probability: float = Field(0.4, ge=0, le=1)
    hotwords: str = "Evelynn, Eve"


class TTSConfig(_Section):
    model_config = SettingsConfigDict(env_prefix="TTS_")

    backend: str = "qwen3"
    url: str = "http://tts:8880"
    model: str = "tts-1"
    voice: str = "clone:Evelynn"
    sample_rate: int = 24000
    speed: float = Field(1.0, gt=0)
    timeout_s: float = Field(60.0, gt=0)


class AIConfig(_Section):
    model_config = SettingsConfigDict(env_prefix="AI_")

    nim_base_url: str = "https://integrate.api.nvidia.com/v1"
    nim_api_key: SecretStr = SecretStr("")
    primary_model: str = "nvidia/nemotron-3.5-lightning-30b-a3b"
    fallback_models: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["google/gemma-3-12b-it", "z-ai/glm-5.3-flash"]
    )
    max_tokens: int = Field(512, ge=16)
    temperature: float = Field(0.8, ge=0, le=2)
    top_p: float = Field(0.9, gt=0, le=1)
    request_timeout_s: float = Field(30.0, gt=0)
    first_token_timeout_s: float = Field(8.0, gt=0)
    max_retries_per_model: int = Field(2, ge=0)
    retry_backoff_base_s: float = Field(1.0, ge=0)
    conversation_turns: int = Field(10, ge=1)

    _csv_models = field_validator("fallback_models", mode="before")(_csv)

    @property
    def all_models(self) -> list[str]:
        models: list[str] = []
        for m in [self.primary_model, *self.fallback_models]:
            if m and m not in models:
                models.append(m)
        return models


class LoggingConfig(_Section):
    model_config = SettingsConfigDict(env_prefix="LOG_")

    level: str = "INFO"

    @field_validator("level")
    @classmethod
    def _upper(cls, v: str) -> str:
        return v.upper()


class PathsConfig(_Section):
    model_config = SettingsConfigDict(env_prefix="PATHS_")

    models_dir: Path = Path("models")
    data_dir: Path = Path("data")


_SECTIONS: dict[str, type[_Section]] = {
    "discord": DiscordConfig,
    "commands": CommandsConfig,
    "audio": AudioConfig,
    "wake": WakeConfig,
    "stt": STTConfig,
    "tts": TTSConfig,
    "ai": AIConfig,
    "logging": LoggingConfig,
    "paths": PathsConfig,
}


class Settings(BaseModel):
    discord: DiscordConfig
    commands: CommandsConfig
    audio: AudioConfig
    wake: WakeConfig
    stt: STTConfig
    tts: TTSConfig
    ai: AIConfig
    logging: LoggingConfig
    paths: PathsConfig

    @classmethod
    def load(cls, config_file: str | Path | None = None) -> Settings:
        path = Path(config_file or os.getenv("EVEBOT_CONFIG_FILE", "config.yaml"))
        raw = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}) if path.is_file() else {}
        unknown = set(raw) - set(_SECTIONS)
        if unknown:
            raise ValueError(f"{path}: unknown config sections: {sorted(unknown)}")
        return cls(**{name: model(**(raw.get(name) or {})) for name, model in _SECTIONS.items()})

    def validate_for_run(self) -> None:
        missing = []
        if not self.discord.token.get_secret_value().strip():
            missing.append("DISCORD_TOKEN")
        if not self.ai.nim_api_key.get_secret_value().strip():
            missing.append("AI_NIM_API_KEY")
        if missing:
            raise ValueError("Missing required settings: " + ", ".join(missing))
