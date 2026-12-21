# syntax=docker/dockerfile:1
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt pyproject.toml ./
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --retries 20 --timeout 120 --upgrade pip \
    && python -m pip install --retries 20 --resume-retries 20 --timeout 120 -r requirements.txt

COPY configs ./configs
COPY data ./data
COPY src ./src
COPY scripts ./scripts
COPY demo ./demo
COPY tests ./tests
COPY MODEL_CARD.md ./MODEL_CARD.md

RUN python -m pip install --no-deps --no-build-isolation -e .

CMD ["python", "scripts/run_experiments.py"]
