# AnonimAI - developer & operator entrypoints
.PHONY: up down logs ps test lint demo clean env data eval

# Start the full stack (api + worker + db + redis). Copies .env on first run.
up:
	@test -f .env || cp .env.example .env
	docker compose up -d --build
	@echo "AnonimAI is starting... API: http://localhost:8000  (healthz: /healthz)"

down:
	docker compose down

logs:
	docker compose logs -f api worker

ps:
	docker compose ps

# Run tests locally (no Docker needed; uses SQLite + inline jobs)
test:
	python -m pytest

lint:
	python -m ruff check app tests tools scripts

# Seed 5 sample documents into the running stack and process them.
demo:
	bash scripts/demo.sh

clean:
	docker compose down -v
	rm -rf data/inbox/* data/outbox/* 2>/dev/null || true

# --- Detection core benchmark (ml/) - needs: pip install -e ".[dev,bench,ml]" ---
GOLD ?= data/synthetic/dev.jsonl
SYSTEMS ?= rules ro_bert_ner cee_pii gliner_multi_pii

# SYNTHETIC dev benchmark (dev/test templates only; fixed seed = reproducible)
data:
	python -m ml.synth.generate --split dev --n 300 --seed 13 --out data/synthetic/dev.jsonl

# Run every baseline on $(GOLD) and write results/<dataset>__<system>.json
eval:
	@for s in $(SYSTEMS); do python -m ml.baselines --system $$s --gold $(GOLD) || exit 1; done
