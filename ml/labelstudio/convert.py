"""Convert between our JSONL format and Label Studio.

Import (texts -> Label Studio tasks, optionally pre-labelled by the rules so
you only correct instead of starting from zero):

    python -m ml.labelstudio.convert to-ls --src data/gold/raw/ \
        --out data/gold/tasks.json --prelabel

``--src`` is a folder of .txt files (one document each) or a JSONL file.

Export (Label Studio "JSON" export -> gold JSONL used by the evaluator):

    python -m ml.labelstudio.convert from-ls --src export.json --out data/gold/gold.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ml.io import read_jsonl, validate_doc, write_jsonl


def _load_texts(src: Path) -> list[dict]:
    if src.is_dir():
        return [{"id": p.stem, "text": p.read_text(encoding="utf-8")}
                for p in sorted(src.glob("*.txt"))]
    return [{"id": d["id"], "text": d["text"]} for d in read_jsonl(src)]


def to_ls(src: Path, prelabel: bool) -> list[dict]:
    predict = None
    if prelabel:
        from ml.baselines import non_overlapping, rules
        predict = rules()
    tasks = []
    for d in _load_texts(src):
        task = {"data": {"text": d["text"], "doc_id": d["id"]}}
        if predict:
            result = [{"from_name": "label", "to_name": "text", "type": "labels",
                       "value": {"start": s["start"], "end": s["end"],
                                 "text": d["text"][s["start"]:s["end"]], "labels": [s["label"]]}}
                      for s in non_overlapping(predict(d["text"]))]
            task["predictions"] = [{"model_version": "rules", "result": result}]
        tasks.append(task)
    return tasks


def from_ls(src: Path, dataset: str) -> list[dict]:
    docs = []
    for task in json.loads(src.read_text(encoding="utf-8")):
        anns = [a for a in task.get("annotations", []) if not a.get("was_cancelled")]
        if not anns:
            continue  # not labelled yet
        ann = max(anns, key=lambda a: a.get("updated_at") or a.get("created_at") or "")
        text = task["data"]["text"]
        spans, tags = [], []
        for r in ann["result"]:
            if r["type"] == "labels":
                spans.append({"start": r["value"]["start"], "end": r["value"]["end"],
                              "label": r["value"]["labels"][0]})
            elif r["type"] == "choices" and "ocr_noise" in r["value"]["choices"]:
                tags.append("ocr_noise")
        doc = {"id": str(task["data"].get("doc_id", task["id"])), "text": text,
               "spans": sorted(spans, key=lambda s: s["start"]),
               "meta": {"dataset": dataset, "tags": tags}}
        validate_doc(doc)
        docs.append(doc)
    return docs


def main() -> None:
    ap = argparse.ArgumentParser(description="Label Studio import/export")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("to-ls")
    a1.add_argument("--src", type=Path, required=True)
    a1.add_argument("--out", type=Path, required=True)
    a1.add_argument("--prelabel", action="store_true", help="pre-fill with rule predictions")
    a2 = sub.add_parser("from-ls")
    a2.add_argument("--src", type=Path, required=True)
    a2.add_argument("--out", type=Path, required=True)
    a2.add_argument("--dataset", default="GOLD-test")
    a = ap.parse_args()
    if a.cmd == "to-ls":
        tasks = to_ls(a.src, a.prelabel)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(tasks, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{len(tasks)} tasks -> {a.out}")
    else:
        docs = from_ls(a.src, a.dataset)
        write_jsonl(a.out, docs)
        print(f"{len(docs)} labelled docs -> {a.out}")


if __name__ == "__main__":
    main()
