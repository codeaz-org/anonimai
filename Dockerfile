# AnonimAI - single image for api + worker (command differs per service).
# CPU-only base: the NER model runs on onnxruntime; torch is never installed.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /srv

# Install the application (runtime deps only; dev extras never ship)
COPY pyproject.toml README.md ./
COPY app ./app
# [ner]: onnxruntime + tokenizers for the exported model in models/ner (CPU only)
RUN pip install --no-cache-dir ".[ner]"

# Configuration and model placeholder are baked in; runtime data is a volume
COPY config.yaml ./
COPY models ./models

# Runtime data lives on volumes: /data/{inbox,outbox,feedback,vault}
RUN mkdir -p /data/inbox /data/outbox /data/feedback /data/vault

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]