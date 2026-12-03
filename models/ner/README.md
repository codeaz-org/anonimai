# ./models/ner — NER model used by the API (Engine B)

The pipeline loads whatever exported model is in this directory at startup.
No code change is needed to swap models. If `model.onnx` is missing, Engine B
returns nothing and only the rules run.

## Layout (written by `python -m ml.train export`)

```
models/ner/
├── model.onnx           # ONNX, int8 weights (gitignored; checksums in /healthz)
├── tokenizer.json       # fast tokenizer (read with the `tokenizers` library)
├── tokenizer_config.json
├── config.json          # HF config of the fine-tuned model (reference only)
└── labels.json          # ordered BIO tag list: O, B-PERSON_PATIENT, I-PERSON_PATIENT, ...
```

Get it with `make model HF_MODEL=<user>/anonimai-ner-robert` (or `-mmbert`,
whichever the notebook exported). Inference code: `app/pipeline/ner.py`.

## Rules

1. Only permissive licenses (Apache-2.0 / MIT / BSD); see LICENSES.md.
2. `GET /healthz` reports sha256 checksums of the files here so operators can
   verify exactly which model is loaded.
3. `pipeline.engines.ner` in `config.yaml` is on; without a model it is a no-op.
