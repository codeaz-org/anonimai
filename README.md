# AnonimAI

**On-premise pseudonymization gateway for Romanian-language documents.**
Detects personal data (PII), replaces it with consistent tokens, validates
results adversarially and logs everything immutably for GDPR compliance.

> **Prime directive: NO data ever leaves the machine.** No external API calls
> at runtime — no cloud OCR, no telemetry, no CDN assets in the dashboard.
> Everything runs offline in Docker.

## Status: Phase 0 + Phase 1 complete (deterministic core)

| Phase | Scope | State |
|-------|-------|-------|
| 0 | Skeleton: compose, FastAPI+DB+worker, healthz, CI | ✅ |
| 1 | Deterministic core: extractors, Engine A validators, tokens, irreversible mode | ✅ |
| 2 | Vault + reversible mode + audit hash chain | planned |
| 3 | NER engine + identity resolution (inflection) | planned |
| 4 | Adversarial LLM validation + review queue backend | planned |
| 5 | Dashboard | planned |
| 6 | OCR path + redacted-PDF output | planned |
| 7 | Benchmark + synthgen + training harness | planned |
| 8 | Hardening, packaging, docs, demo polish | planned |

## Quickstart

```bash
make up      # docker compose up -d --build (api, worker, postgres, redis)
make demo    # submit 5 sample documents, poll results, print token registry
```

API on `http://localhost:8000` — interactive docs at `/docs`.
Health: `curl localhost:8000/healthz` (DB/Redis status, GPU, model checksums).

Local development without Docker:

```bash
pip install -e ".[dev]"
pytest            # SQLite + inline jobs; no external services needed
ruff check app tests tools scripts
```

## Example

```bash
curl -X POST localhost:8000/api/v1/jobs \
  -H "X-API-Key: dev-operator-key" \
  -H "Content-Type: application/json" \
  -d '{"text":"CNP 1850312400012, tel 0722 314 556","policy":"legal"}'
# -> {"id":"...","status":"done", ...}

curl localhost:8000/api/v1/jobs/<id>/result -H "X-API-Key: dev-operator-key"
# -> CNP [CNP_01], tel [TEL_01]
```

## Architecture

```
Ingest -> Extract -> Detect -> Resolve -> Pseudonymize -> Validate -> Deliver + Audit
```

- **Extract**: txt/md/csv/docx/pdf/eml → normalized UTF-8 text + char-offset
  map back to the source (offsets survive for redacted-PDF rebuilds later).
- **Detect — Engine A (this phase)**: regex + checksum validators:
  CNP (official weights `279146358279`, remainder 10 → control digit 1,
  prose variants with spaces/dots/dashes/line breaks), IBAN (RO + generic mod-97),
  RO phones (+40/0040/07xx/landlines, bracketed prefixes), e-mail,
  CUI/CIF (key `753217532`, only next to "CUI"/"CIF"/"cod fiscal" or an "RO" prefix),
  CI serie, vehicle plates,
  dates (`03.03.1985`, `3 martie 1985`). Engines B (NER) / C (LLM verifier)
  are hot-swap stubs until Phases 3–4.
- **Resolve**: mentions cluster per (type, normalized value); same value ⇒
  same token across a namespace (`document` scope default; `case`/`global`
  shared registries).
- **Pseudonymize**: `[CNP_01]`, `[TEL_01]`, … per policy action
  `tokenize | mask | keep`. Irreversible mode stores nothing; reversible mode
  arrives with the encrypted vault (Phase 2).
- **Validate**: re-runs all detectors on the output — anything found is a
  leak; residual risk score with bands `OK <1% | REVIEW 1–5% | FAIL >5%`;
  REVIEW jobs land in the future human-review queue.
- **Deliver + Audit**: outputs to `/data/outbox/<job>/`
  (`clean.txt`, `entities.json`, `risk_report.json`); every state change is
  appended to an audit table (hash chain lands Phase 2).
- **No-PII-in-logs**: a logging filter runs the detectors on every log line,
  redacts matches, and CI runs with strict mode that fails the build.

## API surface (v1)

| Endpoint | Auth | Notes |
|----------|------|-------|
| `POST /api/v1/jobs` | operator/admin | multipart file or `{text}`; params `mode`, `policy`, `namespace` |
| `GET /api/v1/jobs` · `/jobs/{id}` · `/report` · `/result` | all roles | status, risk report, pseudonymized text |
| `POST /api/v1/batch` | operator/admin | ingest a folder of documents |
| `GET /api/v1/entities?namespace=` | all roles | token registry (tokens only, never plaintext) |
| `GET /api/v1/audit?from=&to=` | admin/auditor | append-only trail |
| `POST /api/v1/reidentify` | — | **501** until vault (Phase 2) |
| `GET /healthz` | public | DB/Redis/GPU/model checksums |

Roles: `operator` (process jobs) · `admin` (everything) · `auditor`
(read-only incl. audit). Keys are seeded via `ANONIMAI_API_KEYS`.

## Configuration

- Operational settings: env vars prefixed `ANONIMAI_` (see `.env.example`).
- Pipeline logic & policies: `config.yaml` — profiles `legal`, `medical`
  (stricter), `hr`, `custom`; per-type actions, risk weights, band thresholds.

## Layout

```
app/
├── api/v1/router.py     # endpoints + auth + rate limiting
├── core/                # config, PII-redacting logging, audit helper
├── db.py, models.py     # SQLAlchemy (Job, EntityRecord, AuditEvent)
├── pipeline/
│   ├── extract.py       # format extractors + offset maps
│   ├── detect.py        # Engine A validators + merge layer
│   ├── tokenize.py      # identity registry + pseudonymize
│   ├── validate.py      # adversarial rerun + risk score
│   └── orchestrator.py  # stage composition
└── workers/             # RQ worker + recovery sweep
samples/                 # 5 Romanian demo documents
tests/                   # validators, pipeline, API, no-PII-in-logs
models/ner/              # hot-swap checkpoint contract (Phase 3)
```

See `ASSUMPTIONS.md` for documented defaults and deferred decisions.
## Detection core (`ml/`): benchmark, training data and models

This part measures and improves *how well* personal data is found. It lives in
`ml/` so the API image never ships training code. Everything here can be
re-run from scratch; nothing is hand-edited.

> **Data rule.** Only synthetic or openly licensed data is used. Never put real
> patient documents in this repo, Colab, Kaggle or a Hugging Face Space.
> Licenses of everything we use: `LICENSES.md`.

### Setup (once)

```bash
pip install -e ".[dev,bench,ml]"   # bench = data generator, ml = baseline models
```

### Phase 1: benchmark harness and baselines

**What it is.** A fixed test set plus an evaluator, so every detector (rules,
public models, our own models) is scored the same way.

- **Format** (`ml/io.py`): one JSON object per line with `text` and character
  `spans` (`start`, `end`, `label`). Gold data, synthetic data and model
  predictions all use it.
- **Labels** (`ml/labels.py`): PERSON_PATIENT, PERSON_STAFF, CNP,
  DATE_OF_BIRTH, DATE, AGE, PHONE, EMAIL, ADDRESS, FACILITY, RECORD_ID,
  INSURANCE_ID, IBAN.
- **Metrics** (`ml/evaluate.py`):
  - *Recall* (headline) = share of real personal data the system found.
    *Precision* = share of what it flagged that really was personal data.
    *F1* = their balance.
  - *Strict*: the span must match exactly (same start, end, label).
    *Partial*: any overlap with the right label counts.
  - *Coarse*: patient/staff merged into PERSON and birth date into DATE, so
    public models that cannot tell them apart are still comparable.
  - *Leak rate*: share of documents where at least one piece of personal data
    stays visible (not covered by any prediction). This is what matters for
    privacy: one leak = the document is not safe to send.
  - *Slices*: the same metrics on hard cases: inflected names ("Mariei",
    "Popescului", "lui Andrei"), text without diacritics, OCR noise, and CNPs
    split by spaces or line breaks.
- **Synthetic dev benchmark**: `make data` writes 300 generated documents to
  `data/synthetic/dev.jsonl`. They are marked `SYNTHETIC` in every output.
  They are made from the *test* templates only (`ml/synth/templates_test/`).
- **Baselines**: `make eval` runs the existing rules engine and three public
  models, then writes one results file per system to `results/`. How each
  model's labels map to ours is documented at the top of `ml/baselines.py`.

```bash
make data    # generate the SYNTHETIC dev set
make eval    # run all baselines -> results/SYNTHETIC-dev__<system>.json
make eval SYSTEMS=rules           # just one system
```

**What you do by hand: the gold test set.** Synthetic data tells us little
about real documents. Follow `ml/labelstudio/GUIDELINES.md` to label 300–500
real-looking documents locally in Label Studio, then
`make eval GOLD=data/gold/gold.jsonl`. Results on that file are marked `GOLD`.

### Phase 2: rules layer

The rules live in the existing `app/pipeline/detect.py` (Engine A), not in
Presidio: they already covered most of what was needed, and a second rules
engine would mean two places to fix every bug. Phase 2 added CUI/CIF, CNPs
broken across lines or next to other numbers, bracketed phone prefixes, and
fixed e-mails at the end of a sentence. Tests: `tests/test_validators_*.py`.
Rules are exact but brittle: an OCR error inside a CNP breaks the checksum, so
the rules (correctly) reject it. The trained model covers those cases.

### Phase 3: synthetic training data

**Why synthetic?** Real medical documents cannot be used. Instead the
generator fills document templates with fake people, CNPs (valid checksums),
IBANs, addresses, and so on. Because the code inserts every value itself, it
knows each label's exact position: no hand labelling needed.

- **Templates** are plain text in `ml/synth/templates_*/`, with slots like
  `{PATIENT}`, `{CNP}`, `{PATIENT_GD}` (genitive/dative: "Mariei Pop",
  "lui Andrei Pop"), `{PATIENT_LAST_GD}` ("Popescului"), random choices
  `[[a|b]]` and gendered words `<<Pacientul|Pacienta>>`. Add a template by
  dropping a new `.txt` file in the right folder.
- **Three separate template sets**, so scores are honest:
  `templates_train/` (16 layouts, used to fit the model), `templates_val/`
  (3 layouts, used only to decide when to stop training) and
  `templates_test/` (8 layouts, the benchmark). A test checks they share no lines.
- **Variation**: 20% of documents lose their diacritics, 15% get OCR noise,
  10% use old cedilla letters (ş ţ), 5% are all caps; CNPs are sometimes
  split by spaces or line breaks.
- **RONEC** (MIT, Romanian news NER) adds about 7,000 real sentences. Its
  classes are broader than ours (it tags "el" and "copiii" as PERSON), so
  `ml/ronec.py` keeps only proper names, medical facility names, full dates
  and ages, and documents every rule at the top of the file.

```bash
make data                                   # train 8000, val 500, dev 300, ronec
export HF_TOKEN=hf_...                      # write token, huggingface.co/settings/tokens
make push-data HF_DATASET=<your-user>/anonimai-medical-ro   # creates a PRIVATE repo
```

### Phase 4: fine-tuning (Colab / Kaggle)

**What "fine-tuning" means here.** We start from a model that already knows
Romanian (pre-trained on lots of text) and teach it our 13 labels by showing
it the synthetic documents with their answers. Two starting models are
compared with identical settings: `bert-base-romanian-cased-v1` (Romanian
only) and `mmBERT-base` (multilingual, newer architecture).

**How to run.** Open `notebooks/train_colab.ipynb` in Colab (or Kaggle), pick a
T4 GPU, add the `HF_TOKEN` secret (plus `GITHUB_TOKEN` if the code repo is
private), then **Run all**. Checkpoints go to private model repos
`<user>/anonimai-ner-robert` and `<user>/anonimai-ner-mmbert`. Bring the
scores back with `make fetch-results HF_MODEL=<user>/anonimai-ner-robert`.

Terms used in `ml/train.py`:

- **BIO tags**: each token gets `B-LABEL` (first piece of an entity),
  `I-LABEL` (inside) or `O` (nothing). Predictions are turned back into
  character spans and scored with the same evaluator as the baselines.
- **Sliding window**: models read at most 512 tokens at a time. Long
  documents are cut into overlapping windows (128 tokens overlap); where
  two windows see the same token, their predictions are averaged.
- **Cedilla fix**: ş/ţ are replaced by ș/ț before the model sees the text;
  the Romanian BERT vocabulary only knows the comma forms.
- **Epoch / early stopping**: an epoch is one pass over the training data.
  After each epoch the model is scored on the *val* templates; if recall
  stops improving, training stops and the best epoch is kept. Recall
  (share of personal data found) comes first, because a miss is a leak.
- **ONNX int8**: the best model is converted to a CPU-friendly format with
  8-bit weights (about 4x smaller, faster). It is scored on dev again so the
  cost of compression is visible, and timed in ms per 2000-character page
  (`results/latency__*.json`). Colab CPUs differ from production servers;
  re-time on the target machine before quoting latency.

### Phase 5: the model inside the API

**Detection = rules + model.** `detect()` runs the rules (Engine A) and the
fine-tuned model (Engine B, `app/pipeline/ner.py`, ONNX on CPU, no torch).
Where both find something, the rules win for the things they check
precisely (CNP, IBAN, phone, e-mail, dates): the model's span is dropped.
For other labels the overlap is cut out and the rest of the model's span is
kept, so a long address that contains a phone number still hides the street.

```bash
make model HF_MODEL=<user>/anonimai-ner-robert   # puts the ONNX model in models/ner/
make eval-pipeline                                # score rules + model inside the Linux API image
```

**Reversible pseudonymization** (set `ANONIMAI_VAULT_KEY` first; make one
with `python -m app.vault`):

```bash
curl -s localhost:8000/api/v1/pseudonymize -H "X-API-Key: dev-operator-key" \
  -H "Content-Type: application/json" \
  -d '{"text": "CNP 1850312400012, tel 0722 314 556", "policy": "medical"}'
# -> {"mapping_id": "...", "text": "CNP [CNP_01], tel [TEL_01]", "placeholders": [...]}

curl -s localhost:8000/api/v1/restore -H "X-API-Key: dev-operator-key" \
  -H "Content-Type: application/json" \
  -d '{"mapping_id": "...", "text": "Am sunat la [TEL_01]."}'
# -> {"text": "Am sunat la 0722 314 556.", "restored": 1, "unknown_tokens": []}
```

- The same value always gets the same placeholder within one mapping.
- The original values are stored only encrypted (AES-256-GCM) in the existing
  `entity_records` table; the key stays in the environment, never in the DB.
  Losing the key means the mappings can no longer be restored.
- The input text is not stored. Both calls are written to the audit log
  (counts only, no values).
- The model sees the text before the placeholders are inserted; the new
  medical types use placeholders `[AGE_01]`, `[FAC_01]`, `[REC_01]`, `[INS_01]`.

### Results so far (SYNTHETIC-dev, 300 generated documents)

Generated by the evaluator; the table is a copy of `results/SYNTHETIC-dev__*.json`
and `results/latency__*.json`. Fine labels, recall/precision with partial
match. **Synthetic data: these numbers do not show performance on real records.**

| system | recall | strict recall | precision | leak rate (docs) | ms / page | scored on |
|---|---|---|---|---|---|---|
| **pipeline** | 0.971 | 0.918 | 0.924 | 0.027 (8/300) | – | Linux (Docker API image), RoBERT int8 |
| ft_mmbert | 0.992 | 0.977 | 0.960 | 0.027 (8/300) | – | Kaggle T4, PyTorch |
| ft_mmbert_onnx_int8 | 0.988 | 0.971 | 0.952 | 0.040 (12/300) | 149 | macOS ARM |
| pipeline_mmbert | 0.983 | 0.941 | 0.934 | 0.163 (49/300) | – | Linux (Docker API image), mmBERT int8 |
| ft_robert | 0.971 | 0.921 | 0.940 | 0.023 (7/300) | – | Kaggle T4, PyTorch |
| ft_robert_onnx_int8 | 0.969 | 0.916 | 0.938 | 0.023 (7/300) | 62 | macOS ARM |
| gliner_multi_pii | 0.498 | 0.453 | 0.595 | 0.853 (256/300) | – | laptop |
| rules | 0.274 | 0.273 | 0.903 | 1.000 (300/300) | – | laptop |
| ro_bert_ner | 0.243 | 0.158 | 0.273 | 1.000 (300/300) | – | laptop |
| cee_pii | 0.223 | 0.222 | 0.399 | 1.000 (300/300) | – | laptop |

- **`pipeline` is what the API runs**: rules + RoBERT int8 in `models/ner`,
  scored with `make eval-pipeline`, i.e. inside the Linux Docker image.
- **Why RoBERT, not mmBERT.** On macOS, mmBERT int8 looked best. Inside the
  Linux API image the *same file* leaks in far more documents
  (`pipeline_mmbert` above): int8 arithmetic differs slightly between
  platforms and mmBERT has many borderline predictions (e.g. a first name at
  57% confidence) that flip. RoBERT int8 is stable across platforms, smaller
  and faster. **Lesson: always score the pipeline where it will run**
  (`make eval-pipeline`), never only on a laptop.
- Model selection on val: both bases reached val recall 1.000 (a tie); the
  tie-break rule (exact-boundary val recall) was added after the dev scores
  had been seen. The Linux check above overrode it.
- `ms / page` = ONNX int8 on CPU, per 2000 characters, on a 12-core ARM
  laptop. Re-time on the production server.

### Phase 6: the dashboard

```bash
pip install -e ".[dashboard]"
make dashboard                     # http://localhost:8501, full demo with the model
make space HF_USER=<you>           # private Hugging Face Space, rules-only demo
```

What you see:

- **Headline**: for what the API runs, the share of personal data found, how
  many documents still had something readable, and how many marks were right.
- **Compare systems**: two charts. *Found* (higher is better) and *documents
  with a leak* (lower is better). The good systems all find about the same
  share; the leak chart is where they differ.
- **By kind of data**: which kinds (patient name, CNP, address...) a system
  finds or misses. **Hard cases**: no diacritics, OCR mistakes, inflected
  names, CNP split by spaces. **Mistakes**: every miss, wrong cut, wrong type
  or false alarm, in its surrounding text. **Try it**: type made-up text.
- **Banner**: yellow SYNTHETIC for generated documents, green GOLD only for
  hand-labelled ones.
- **It only displays files.** Every number comes from `results/*.json`. To
  change a number, re-run the evaluation; never edit the JSON by hand.

Where it runs:

| | Model in "Try it" | Cost |
|---|---|---|
| `make dashboard` (your machine) | yes | free |
| Streamlit Community Cloud (private app) | yes | free |
| Hugging Face static Space (`make space`) | no, rules only (runs in the browser) | free |

**Streamlit Community Cloud, once:**

1. On huggingface.co: Settings -> Access Tokens -> *Fine-grained*, read access
   to `antonzaharia/anonimai-ner-robert` only.
2. On share.streamlit.io: sign in with GitHub, allow access to
   `codeaz-org/anonimai`, *Create app* -> repo `codeaz-org/anonimai`, branch
   `feat/detection-core` (or `main` later), main file
   `dashboard/streamlit_app.py`, Python 3.12.
3. *Advanced settings -> Secrets*:
   ```toml
   HF_TOKEN = "hf_..."   # the read-only token from step 1
   HF_MODEL = "antonzaharia/anonimai-ner-robert"
   ```
4. Deploy, then in the app's *Share* settings keep it private (only invited
   viewers). Streamlit installs `dashboard/requirements.txt`; the app
   downloads the model once at start-up.

The Hugging Face Space is created **private** and the script refuses to
upload if it is public. It gets the code and the scores, but no tokens, no
model and no raw predictions.
