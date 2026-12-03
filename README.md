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
  prose variants with spaces/dots/dashes), IBAN (RO + generic mod-97),
  RO phones (+40/0040/07xx/landlines), e-mail, CI serie, vehicle plates,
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