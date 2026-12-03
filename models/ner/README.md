# ./models/ner — hot-swappable NER checkpoint directory

This directory is the **contract** between the product pipeline and the
grant-funded fine-tuning work (EDIH GPU phase). The pipeline hot-swaps
whatever checkpoint is placed here at startup — no code changes required.

## Expected layout (Phase 3 loader)

```
models/ner/
├── config.json          # HF transformer config (XLM-RoBERTa-large based)
├── tokenizer.json       # fast tokenizer files
├── tokenizer_config.json
├── model.safetensors    # weights (gitignored; checksums tracked in MODELS.md)
└── labels.json          # ordered label list incl. custom tags:
                         # PERSON, ADDRESS, ORG, MEDICAL_CONDITION,
                         # JOB_TITLE_EMPLOYER_COMBO (+ BIO prefixes)
```

## Rules

1. Only permissive/open licenses (Apache-2.0 / MIT / BSD). Document each
   model's license in `MODELS.md` (Phase 7).
2. `GET /healthz` reports sha256 checksums of the files here so operators can
   verify exactly which checkpoint is loaded.
3. Until a real checkpoint lands, `pipeline.engines.ner` stays `false` in
   `config.yaml` and Engine B returns no entities.