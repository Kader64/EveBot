# TTS backend: Qwen3-TTS 0.6B-Base (voice cloning) behind an OpenAI-compatible API.
# Contract for every backend in tts/<name>/: serve POST /v1/audio/speech on port 8880
# (stream=true, response_format=pcm -> mono s16le) and read voice profiles from /voices/profiles.
FROM python:3.12-slim-bookworm

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 NUMBA_CACHE_DIR=/tmp/numba_cache

RUN apt-get update && apt-get install -y --no-install-recommends \
    git ffmpeg libsndfile1 sox curl libgomp1 tini build-essential \
    && rm -rf /var/lib/apt/lists/*

ARG QWEN3_TTS_REPO=https://github.com/groxaxo/Qwen3-TTS-Openai-Fastapi.git
ARG QWEN3_TTS_REF=e17c1c9c913a96c257b25d710226abd2c6f0e797

WORKDIR /app
RUN git init -q . \
    && git remote add origin ${QWEN3_TTS_REPO} \
    && git fetch -q --depth 1 origin ${QWEN3_TTS_REF} \
    && git checkout -q FETCH_HEAD

RUN --mount=type=cache,target=/root/.cache/pip \
    pip install torch==2.9.1 torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cu128 \
    && pip install -c requirements/frontend-constraints.txt -e ".[api]"

RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /voices/profiles /config /home/appuser/.cache/huggingface /tmp/numba_cache \
    && chown -R appuser:appuser /app /voices /home/appuser /tmp/numba_cache
COPY --chown=appuser:appuser config.yaml /config/config.yaml
USER appuser

ENV HOST=0.0.0.0 PORT=8880 WORKERS=1 \
    TTS_BACKEND=optimized TTS_CONFIG=/config/config.yaml \
    TTS_LAZY_LOAD=false TTS_WARMUP_ON_START=false TTS_MAX_CONCURRENT=1 \
    VOICE_LIBRARY_DIR=/voices \
    HF_HOME=/home/appuser/.cache/huggingface \
    NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility

EXPOSE 8880
ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["python", "-m", "api.main"]
