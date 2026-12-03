"""Evaluator: precision / recall / F1 (strict + partial), leak rate, slices.

    python -m ml.evaluate --gold data/synthetic/dev.jsonl \
        --pred results/preds/SYNTHETIC-dev__rules.jsonl --system rules

Definitions (also in README):
  strict   a prediction counts only if start, end and label all match a gold span.
  partial  a gold span is found if any prediction with the same label overlaps it;
           a prediction is correct if it overlaps a gold span with the same label.
  coarse   the same two views after merging PERSON_PATIENT/PERSON_STAFF -> PERSON
           and DATE_OF_BIRTH -> DATE (for baselines that cannot tell them apart).
  leak     a gold span is leaked if any non-space character of it is not covered
           by some prediction (label ignored: a wrong label still hides the text).
           Leak rate = share of documents with at least one leaked span.
Recall is the headline metric.
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

from ml.io import read_jsonl, validate_doc
from ml.labels import LABELS, coarse

SPAN_TAGS = ("inflected", "cnp_split")
DOC_TAGS = ("no_diacritics", "ocr_noise")
CONTEXT = 40


def _prf(tp_p: int, n_pred: int, tp_r: int, n_gold: int) -> dict:
    p = tp_p / n_pred if n_pred else 0.0
    r = tp_r / n_gold if n_gold else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f1, "n_gold": n_gold, "n_pred": n_pred}


def _key(s: dict, fn) -> tuple:
    return (s["start"], s["end"], fn(s["label"]))


def _overlaps(a: dict, b: dict) -> bool:
    return a["start"] < b["end"] and b["start"] < a["end"]


def _score(pairs: list[tuple[dict, dict]], fn=lambda x: x) -> dict:
    """Strict + partial P/R/F1, overall and per label, under label map ``fn``."""
    c: Counter = Counter()  # (view, label, what) -> count
    for gold, pred in pairs:
        gs, ps = gold["spans"], pred["spans"]
        gkeys = {_key(s, fn) for s in gs}
        pkeys = {_key(s, fn) for s in ps}
        for s in gs:
            lab = fn(s["label"])
            c[("n_gold", lab)] += 1
            c[("strict_r", lab)] += _key(s, fn) in pkeys
            c[("partial_r", lab)] += any(
                fn(p["label"]) == lab and _overlaps(s, p) for p in ps)
        for p in ps:
            lab = fn(p["label"])
            c[("n_pred", lab)] += 1
            c[("strict_p", lab)] += _key(p, fn) in gkeys
            c[("partial_p", lab)] += any(
                fn(g["label"]) == lab and _overlaps(g, p) for g in gs)
    labels = sorted({lab for (_, lab) in c})

    def view(kind: str, lab: str | None) -> dict:
        def total(what):
            return sum(v for (w, lb), v in c.items() if w == what and lab in (None, lb))
        return _prf(total(f"{kind}_p"), total("n_pred"), total(f"{kind}_r"), total("n_gold"))

    return {
        "overall": {"strict": view("strict", None), "partial": view("partial", None)},
        "per_label": {lab: {"strict": view("strict", lab), "partial": view("partial", lab)}
                      for lab in labels},
    }


def _leaked(span: dict, preds: list[dict], text: str) -> bool:
    covered = set()
    for p in preds:
        if _overlaps(span, p):
            covered.update(range(max(p["start"], span["start"]), min(p["end"], span["end"])))
    return any(not text[i].isspace() and i not in covered
               for i in range(span["start"], span["end"]))


def _leak_rate(pairs) -> dict:
    docs = [any(_leaked(s, p["spans"], g["text"]) for s in g["spans"]) for g, p in pairs]
    return {"leak_rate": sum(docs) / len(docs) if docs else 0.0,
            "n_docs": len(docs), "n_leaked_docs": sum(docs)}


# Diacritics present anywhere -> not the no-diacritics slice.
_RO_DIACRITICS = re.compile("[ăâîșțşţĂÂÎȘȚŞŢ]")
_NOMINATIVE_EI = {"andrei", "matei", "mihai", "ilie"}  # names that end in -ei/-ii naturally


def auto_tags(doc: dict) -> None:
    """Infer slice tags for hand-labelled gold docs that carry none.

    ponytail: heuristics. ``inflected`` = person preceded by "lui" or ending in
    -ului / -ei / -ii (minus a few nominative names); ``cnp_split`` = whitespace
    inside a CNP span. ``ocr_noise`` comes from the Label Studio choice.
    """
    text = doc["text"]
    tags = set(doc.setdefault("meta", {}).get("tags", []))
    if len(text) > 200 and not _RO_DIACRITICS.search(text):
        tags.add("no_diacritics")
    doc["meta"]["tags"] = sorted(tags)
    for s in doc["spans"]:
        st = set(s.get("tags", []))
        val = text[s["start"]:s["end"]]
        if s["label"].startswith("PERSON"):
            last = unicodedata.normalize("NFC", val.split()[-1].lower()) if val.split() else ""
            before = text[max(0, s["start"] - 4):s["start"]].lower()
            if before.endswith("lui ") or last.endswith("ului") or (
                    last.endswith(("ei", "ii")) and last not in _NOMINATIVE_EI):
                st.add("inflected")
        if s["label"] == "CNP" and re.search(r"\s", val):
            st.add("cnp_split")
        s["tags"] = sorted(st)


def _errors(pairs) -> list[dict]:
    out = []
    for g, p in pairs:
        text = g["text"]

        def ctx(s, text=text):
            return {"left": text[max(0, s["start"] - CONTEXT):s["start"]],
                    "span": text[s["start"]:s["end"]],
                    "right": text[s["end"]:s["end"] + CONTEXT]}

        pkeys = {_key(s, str) for s in p["spans"]}
        for s in g["spans"]:
            if _key(s, str) in pkeys:
                continue
            hits = [q for q in p["spans"] if _overlaps(s, q)]
            same_bounds = [q for q in hits if (q["start"], q["end"]) == (s["start"], s["end"])]
            kind = ("missed" if not hits else "wrong_label" if same_bounds else "boundary")
            out.append({"doc_id": g["id"], "kind": kind, "gold_label": s["label"],
                        "pred_label": hits[0]["label"] if hits else None,
                        "leaked": _leaked(s, p["spans"], text), **ctx(s)})
        for q in p["spans"]:
            if not any(_overlaps(q, s) for s in g["spans"]):
                out.append({"doc_id": g["id"], "kind": "spurious", "gold_label": None,
                            "pred_label": q["label"], "leaked": False, **ctx(q)})
    return out


def evaluate(gold_docs: list[dict], pred_docs: list[dict], system: str) -> dict:
    preds = {d["id"]: d for d in pred_docs}
    dataset = gold_docs[0]["meta"].get("dataset", "unknown") if gold_docs else "unknown"
    synthetic = dataset.upper().startswith("SYNTHETIC")
    for g in gold_docs:
        validate_doc(g)
        if not synthetic:  # synthetic docs carry exact tags from the generator
            auto_tags(g)
    pairs = [(g, preds.get(g["id"], {"id": g["id"], "spans": []})) for g in gold_docs]
    for g, p in pairs:
        validate_doc({**p, "text": g["text"]}, allow_generic=True)

    res = {
        "system": system,
        "dataset": dataset,
        "synthetic": synthetic,
        "labels": list(LABELS),
        "fine": _score(pairs),
        "coarse": _score(pairs, coarse),
        **_leak_rate(pairs),
        "slices": {},
        "errors": _errors(pairs),
    }
    for tag in DOC_TAGS + SPAN_TAGS:
        sub = [(g, p) for g, p in pairs
               if tag in g["meta"].get("tags", [])
               or any(tag in s.get("tags", []) for s in g["spans"])]
        sl = {"n_docs": len(sub), "fine": _score(sub)["overall"],
              "coarse": _score(sub, coarse)["overall"], **_leak_rate(sub)}
        if tag in SPAN_TAGS:  # recall on the tagged spans themselves
            tagged = [({**g, "spans": [s for s in g["spans"] if tag in s.get("tags", [])]}, p)
                      for g, p in sub]
            sc = _score(tagged, coarse)["overall"]
            n = sum(len(g["spans"]) for g, _ in tagged)
            sl["tagged_spans"] = {
                "n_spans": n,
                "coarse_strict_recall": sc["strict"]["recall"],
                "coarse_partial_recall": sc["partial"]["recall"],
                "span_leak_rate": (sum(_leaked(s, p["spans"], g["text"])
                                       for g, p in tagged for s in g["spans"]) / n) if n else 0.0,
            }
        res["slices"][tag] = sl
    return res


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gold", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--system", required=True)
    ap.add_argument("--out", default="results")
    a = ap.parse_args(argv)
    res = evaluate(read_jsonl(a.gold), read_jsonl(a.pred), a.system)
    out = Path(a.out) / f"{res['dataset']}__{a.system}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    o = res["fine"]["overall"]
    banner = "SYNTHETIC" if res["synthetic"] else "GOLD"
    print(f"[{banner}] {res['dataset']} / {a.system}: "
          f"strict R={o['strict']['recall']:.3f} P={o['strict']['precision']:.3f} "
          f"partial R={o['partial']['recall']:.3f} leak={res['leak_rate']:.3f} -> {out}")


if __name__ == "__main__":
    main()
