"""Run a baseline detector over a JSONL file and write predictions.

    python -m ml.baselines --system rules --gold data/synthetic/dev.jsonl

Systems and how their labels map to ours (anything unmapped is dropped, so it
neither helps recall nor hurts precision):

  rules             existing Engine A (app/pipeline/detect.py). CNP, IBAN, PHONE,
                    EMAIL map 1:1; DATE -> DATE (rules cannot tell birth dates);
                    CI_SERIE, PLATE dropped (not in our label set).
  ro_bert_ner       dumitrescustefan/bert-base-romanian-ner (RONEC v2 classes).
                    PERSON -> PERSON (generic), DATETIME -> DATE,
                    ORG / FACILITY -> FACILITY, GPE / LOC -> ADDRESS.
  cee_pii           flowxai/cee-pii (GLiNER, its own 34 types, threshold 0.5).
                    cnp, iban, phone, email map 1:1; dob -> DATE_OF_BIRTH;
                    person_name / first_name / surname -> PERSON;
                    address / postal -> ADDRESS; employer -> FACILITY;
                    policy_ref -> INSURANCE_ID; account_ref -> RECORD_ID.
  gliner_multi_pii  urchade/gliner_multi_pii-v1 (GLiNER, zero-shot prompts below,
                    threshold 0.5).
  pipeline          the product: app.pipeline.detect.detect with rules + the
                    fine-tuned ONNX model in models/ner (`make model`). NER spans
                    keep their fine label; rule-only types map as for `rules`.

"PERSON" is scored in the coarse view only (see ml/evaluate.py).
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

from ml.evaluate import main as evaluate_main
from ml.io import read_jsonl, write_jsonl
from ml.synth.noise import TO_COMMA

CHUNK_CHARS = 1000

RULES_MAP = {"CNP": "CNP", "IBAN": "IBAN", "PHONE": "PHONE", "EMAIL": "EMAIL", "DATE": "DATE"}
RONEC_MAP = {"PERSON": "PERSON", "DATETIME": "DATE", "ORG": "FACILITY",
             "FACILITY": "FACILITY", "GPE": "ADDRESS", "LOC": "ADDRESS"}
CEE_MAP = {"cnp": "CNP", "iban": "IBAN", "phone": "PHONE", "email": "EMAIL",
           "dob": "DATE_OF_BIRTH", "person_name": "PERSON", "first_name": "PERSON",
           "surname": "PERSON", "address": "ADDRESS", "postal": "ADDRESS",
           "employer": "FACILITY", "policy_ref": "INSURANCE_ID", "account_ref": "RECORD_ID"}
GLINER_PROMPTS = {
    "person": "PERSON", "date of birth": "DATE_OF_BIRTH", "date": "DATE", "age": "AGE",
    "phone number": "PHONE", "email": "EMAIL", "address": "ADDRESS",
    "hospital or clinic name": "FACILITY", "medical record number": "RECORD_ID",
    "health insurance number": "INSURANCE_ID", "iban": "IBAN",
    "personal numeric code (CNP)": "CNP",
}


def chunks(text: str, size: int = CHUNK_CHARS):
    """Yield (offset, piece) at line boundaries, each at most ``size`` chars.

    ponytail: an entity that straddles a chunk boundary is cut in two;
    boundaries fall only on newlines so this is rare. Overlapping windows
    arrive with the trained model (Phase 4).
    """
    start = 0
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):
            nl = text.rfind("\n", start, end)
            sp = text.rfind(" ", start, end)
            end = nl + 1 if nl > start else (sp + 1 if sp > start else end)
        yield start, text[start:end]
        start = end


def non_overlapping(spans: list[dict]) -> list[dict]:
    """Keep the highest-scoring (then longest) spans that do not overlap."""
    kept: list[dict] = []
    for s in sorted(spans, key=lambda s: (-s.get("score", 1.0), s["start"] - s["end"])):
        if all(s["end"] <= k["start"] or k["end"] <= s["start"] for k in kept):
            kept.append(s)
    return sorted(({k: v for k, v in s.items() if k != "score"} for s in kept),
                  key=lambda s: s["start"])


def rules():
    from app.pipeline.detect import run_deterministic

    def predict(text):
        return [{"start": e.start, "end": e.end, "label": RULES_MAP[e.type]}
                for e in run_deterministic(text) if e.type in RULES_MAP]
    return predict


def ro_bert_ner():
    from transformers import pipeline

    nlp = pipeline("token-classification", model="dumitrescustefan/bert-base-romanian-ner",
                   aggregation_strategy="simple")
    nlp.model.config.id2label = dict(enumerate(
        ["O"] + [f"{p}-{c}" for c in ["PERSON", "ORG", "GPE", "LOC", "NAT_REL_POL", "EVENT",
                                      "LANGUAGE", "WORK_OF_ART", "DATETIME", "PERIOD", "MONEY",
                                      "QUANTITY", "NUMERIC", "ORDINAL", "FACILITY"]
                 for p in "BI"]))

    def predict(text):
        text = text.translate(TO_COMMA)  # model expects comma-below ș ț (1:1, offsets kept)
        out = []
        for off, piece in chunks(text):
            for e in nlp(piece):
                if e["entity_group"] in RONEC_MAP:
                    out.append({"start": off + e["start"], "end": off + e["end"],
                                "label": RONEC_MAP[e["entity_group"]], "score": float(e["score"])})
        return out
    return predict


def _gliner(model_id: str, prompts: dict[str, str]):
    from gliner import GLiNER

    model = GLiNER.from_pretrained(model_id)

    def predict(text):
        out = []
        for off, piece in chunks(text):
            for e in model.predict_entities(piece, list(prompts), threshold=0.5):
                if prompts.get(e["label"]):
                    out.append({"start": off + e["start"], "end": off + e["end"],
                                "label": prompts[e["label"]], "score": float(e["score"])})
        return out
    return predict


def cee_pii():
    url = ("https://huggingface.co/flowxai/cee-pii/raw/main/"
           "inference_contract/labels_ceepii_v1.json")
    with urllib.request.urlopen(url, timeout=30) as r:
        contract = json.load(r)
    prompts = {x["label"][0]: CEE_MAP.get(x["type"]) for x in contract["labels"]}
    return _gliner("flowxai/cee-pii", prompts)


def gliner_multi_pii():
    return _gliner("urchade/gliner_multi_pii-v1", GLINER_PROMPTS)


def pipeline():
    from app.core.config import get_settings
    from app.pipeline.detect import detect
    from app.pipeline.ner import get_model

    if get_model(str(get_settings().ner_dir)) is None:
        raise SystemExit("no model in models/ner; run `make model HF_MODEL=...` first")

    def predict(text):
        out = []
        for e in detect(text, {"deterministic": True, "ner": True}):
            # everything the API hides; a rule type outside our 13 labels (CI_SERIE,
            # CUI, PLATE) keeps its own name: it covers the text, but the label is wrong
            label = e.meta.get("ner_label") or RULES_MAP.get(e.type) or e.type
            out.append({"start": e.start, "end": e.end, "label": label})
        return out
    return predict


SYSTEMS = {"rules": rules, "pipeline": pipeline, "ro_bert_ner": ro_bert_ner, "cee_pii": cee_pii,
           "gliner_multi_pii": gliner_multi_pii}


def run(system: str, docs: list[dict]) -> list[dict]:
    predict = SYSTEMS[system]()
    return [{"id": d["id"], "spans": non_overlapping(predict(d["text"]))} for d in docs]


def main() -> None:
    ap = argparse.ArgumentParser(description="Run a baseline and write predictions")
    ap.add_argument("--system", choices=list(SYSTEMS), required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--out-dir", default="results/preds")
    ap.add_argument("--name", help="system name in results (default: --system)")
    a = ap.parse_args()
    name = a.name or a.system
    docs = read_jsonl(a.gold)
    dataset = docs[0]["meta"].get("dataset", "unknown")
    out = Path(a.out_dir) / f"{dataset}__{name}.jsonl"
    write_jsonl(out, run(a.system, docs))
    print(f"{name}: {len(docs)} docs -> {out}")
    evaluate_main(["--gold", a.gold, "--pred", str(out), "--system", name])


if __name__ == "__main__":
    main()
