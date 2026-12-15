FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app \
    PATHS_MODELS_DIR=/models \
    PATHS_DATA_DIR=/app/data \
    EVEBOT_CONFIG_FILE=/app/config.yaml \
    LD_LIBRARY_PATH=/usr/local/lib/python3.12/site-packages/nvidia/cublas/lib:/usr/local/lib/python3.12/site-packages/nvidia/cudnn/lib

RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    rm -f /etc/apt/apt.conf.d/docker-clean \
    && apt-get update \
    && apt-get install -y --no-install-recommends libopus0 libgomp1 ca-certificates tini

WORKDIR /app

COPY pyproject.toml ./
RUN --mount=type=cache,target=/root/.cache/pip \
    python -c "import tomllib; print('\n'.join(tomllib.load(open('pyproject.toml','rb'))['project']['dependencies']))" > /tmp/requirements.txt \
    && pip install -r /tmp/requirements.txt

RUN useradd --create-home --uid 1000 eve \
    && mkdir -p /models /app/data \
    && chown -R eve:eve /models /app
USER eve

COPY --chown=eve:eve . .

ENTRYPOINT ["tini", "--"]
CMD ["python", "-m", "evebot.main"]
