# AnonimAI - developer & operator entrypoints
.PHONY: up down logs ps test lint demo clean env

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