# Assumptions & documented defaults

Decisions taken without asking, per the "zero questions" rule. Each entry
states the default chosen and how to change it.

## Phase 0 — Skeleton

1. **RQ over Celery** for async jobs: lighter footprint, Redis is already in
   the stack. Swap point is isolated in `app/workers/tasks.py`.
2. **API keys from env** (`ANONIMAI_API_KEYS`, JSON array) with constant-time
   comparison and roles `operator|admin|auditor`. Hashed-at-rest key storage
   plus vault-backed management lands in Phase 2.
3. **No Alembic yet**: startup runs `Base.metadata.create_all`. The schema is
   young; migrations arrive with Phase 8 hardening (or earlier if a breaking
   change forces it). Audit hash-chain columns are already reserved so no
   migration will be needed for Phase 2.
4. **Rate limiting** is an in-process sliding window per API key / client IP
   (`ANONIMAI_RATE_LIMIT_PER_MIN`, default 120/min). Single-node assumption;
   move to Redis counters if the deployment scales horizontally.
5. **`index.html` at repo root** is the existing marketing landing page and
   stays untouched. It is not served by the backend.

## Phase 1 — Deterministic core

6. **Inline job fallback**: when Redis is unreachable or
   `ANONIMAI_INLINE_JOBS=true`, jobs run synchronously inside the API
   process. Production compose always uses the worker.
7. **Global/case token registries are process-local** (in-memory dicts).
   Cross-restart persistence of cross-document consistency arrives with the
   DB-backed registry in Phase 2. Default scope is `document` (per-job),
   which has no persistence requirement.
8. **CI serie detection accepts uppercase only** (`AB 123456`). Lowercase
   series are rare in practice; accepting them would raise false positives.
9. **Plates**: post-1992 format only (county code + 2 digits + 3 letters,
   county validated against the official list). Pre-1992 formats excluded.
10. **Dates assume Romanian day-first ordering** (`dd.mm.yyyy`). US-style
    month-first values with impossible months (e.g. `05.13.1985`) are
    rejected rather than guessed.
11. **All detected dates tokenize as `DATE_01`** — distinguishing *birth*
    dates from other dates requires NER context (Phase 3). Policies can set
    per-type actions once that lands.
12. **PDF extraction uses pypdf**, falling back to pdfplumber when pypdf
    yields no text. Scanned PDFs are flagged `needs_ocr` in source metadata;
    the OCR path itself is Phase 6.
13. **EML attachments are ignored** (headers + text body only) in Phase 1;
    attachment scanning is deferred to Phase 6 alongside OCR.
14. **entities.json never contains plaintext values** — spans reference
    positions in clean.txt; originals remain only in `/data/inbox`.
15. **Risk score weights** live in `config.yaml`
    (leak_high=3%, leak_medium=1%, low-confidence span=0.5%,
    quasi-identifier combo=1%). Low-confidence skips and quasi-identifier
    flags are stubs until Phases 3–4 populate them.
16. **REVIEW band semantics**: jobs scoring REVIEW (or FAIL under stricter
    policies) get status `review` with outputs already delivered; the human
    review queue UI/backend is Phase 4–5.
17. **Audit rows are plain appends in Phase 1**; the verifiable
    sha256(prev_hash+content) chain is computed in Phase 2 over the same
    table (columns reserved now).

## Security posture

18. **Error responses never include internals** — a global handler returns
    `{detail:"internal_error"}`; details go to logs through the PII-redacting
    filter. Job error strings stored in DB pass through the redactor too.
19. **Strict log mode in CI** (`ANONIMAI_LOG_STRICT=true`) makes any PII
    pattern in a log line fail the build instead of redacting.
20. **No external calls anywhere at runtime** — dependency install happens
    at build time only; models load from local disk (`./models/ner`).

## Deferred by design (see master spec phases)

Vault/reversible mode/audit-chain verification (Phase 2), transformer NER +
Romanian inflection normalization (Phase 3), LLM adversarial verifier +
review queue backend (Phase 4), dashboard (Phase 5), OCR + redacted PDFs
(Phase 6), benchmark/synthgen/training harness (Phase 7), performance
hardening + Alembic + DPO docs (Phase 8).