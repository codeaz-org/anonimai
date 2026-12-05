# AnonimAI - developer & operator entrypoints
.PHONY: up down logs ps test lint demo clean env data eval push-data fetch-results model kaggle-train kaggle-status kaggle-fetch dashboard space eval-pipeline tune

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

# SYNTHETIC data (fixed seeds = reproducible). Three disjoint template sets:
# train -> fitting, val -> early stopping + choices, dev -> the benchmark we look at.
# test = dev's templates with held-out names (never in train): scored once, at the end.
data:
	python -m ml.synth.generate --split dev --n 300 --seed 13 --out data/synthetic/dev.jsonl
	python -m ml.synth.generate --split test --n 300 --seed 77 --out data/synthetic/test.jsonl
	python -m ml.synth.generate --split val --n 500 --seed 21 --out data/synthetic/val.jsonl
	python -m ml.synth.generate --split train --n 12000 --seed 42 --out data/synthetic/train.jsonl
	python -m ml.ronec --out data/synthetic/ronec.jsonl

# Upload data/synthetic/ to a PRIVATE Hugging Face dataset repo (needs HF_TOKEN)
push-data:
	python -m ml.push_hf dataset --repo $(HF_DATASET) --folder data/synthetic

# Run every baseline on $(GOLD) and write results/<dataset>__<system>.json
eval:
	@for s in $(SYSTEMS); do python -m ml.baselines --system $$s --gold $(GOLD) || exit 1; done

# Score the product (rules + models/ner) inside the Linux API image: int8 models
# can predict differently on macOS, so this is the number that counts.
eval-pipeline:
	docker compose run --rm --no-deps --user "$$(id -u):$$(id -g)" -v "$(CURDIR)":/w -w /w \
		api python -m ml.baselines --system pipeline --gold $(GOLD) $(if $(NAME),--name $(NAME))

# Pick the hiding threshold for models/ner on val, inside the Linux API image.
tune:
	docker compose run --rm --no-deps --user "$$(id -u):$$(id -g)" -v "$(CURDIR)":/w -w /w \
		api python -m ml.tune --name $(NAME)

# Training runs on Colab/Kaggle (notebooks/train_colab.ipynb). This copies the
# results/*.json it pushed to a model repo back here (needs HF_TOKEN).
fetch-results:
	python -m ml.train fetch --hub-repo $(HF_MODEL)

# Download the exported ONNX int8 model into models/ner (used by the API, Engine B)
model:
	python -c "from huggingface_hub import snapshot_download as d; d('$(HF_MODEL)', allow_patterns=['onnx-int8/*'], local_dir='models/_dl')"
	mkdir -p models/ner && cp models/_dl/onnx-int8/* models/ner/ && rm -rf models/_dl

# Phase 4 on a free Kaggle T4, no secrets on Kaggle (see ml/kaggle_job.py).
# Needs `pip install kaggle` + a Kaggle login, and HF_TOKEN locally for kaggle-fetch.
kaggle-train:
	python -m ml.kaggle_job push $(if $(BASES),--bases $(BASES))
kaggle-status:
	python -m ml.kaggle_job status
kaggle-fetch:
	python -m ml.kaggle_job fetch --hf-user $(HF_USER)

# Benchmark dashboard (Phase 6): reads results/*.json. Needs pip install -e ".[dashboard]"
dashboard:
	streamlit run dashboard/streamlit_app.py
# Deploy it to a PRIVATE Hugging Face Space (needs HF_TOKEN; commit first, it ships HEAD)
space:
	python dashboard/space.py --hf-user $(HF_USER)
