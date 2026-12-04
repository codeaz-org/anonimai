"""Tune how eagerly the model hides words, on VAL, for the model in models/ner.

    make tune            # runs inside the Linux API image (int8 differs by platform)

For each threshold the full pipeline (rules + model) is scored on val. The
chosen one has the fewest documents with a leak while at least
--min-precision of the marks are real personal data (default 0.85); ties go
to the higher precision. Writes models/ner/decode.json (shipped with the
model) and results/threshold__<name>.json with the whole curve.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.core.config import get_settings
from app.pipeline.ner import get_model
from ml.baselines import run
from ml.evaluate import evaluate
from ml.io import read_jsonl

GRID = [None, 0.5, 0.4, 0.3, 0.2, 0.1]  # None = plain argmax


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gold", default="data/synthetic/val.jsonl")
    ap.add_argument("--name", required=True, help="e.g. ft_robert")
    ap.add_argument("--min-precision", type=float, default=0.85)
    ap.add_argument("--results", type=Path, default=Path("results"))
    a = ap.parse_args()
    model_dir = get_settings().ner_dir
    model = get_model(str(model_dir))
    if model is None:
        raise SystemExit(f"no model in {model_dir}")
    gold = read_jsonl(a.gold)
    curve = []
    for t in GRID:
        model.threshold = t
        r = evaluate(gold, run("pipeline", gold), f"pipeline_t{t}")
        o = r["fine"]["overall"]["partial"]
        curve.append({"threshold": t, "n_leaked_docs": r["n_leaked_docs"], "n_docs": r["n_docs"],
                      "recall": o["recall"], "precision": o["precision"]})
        print(curve[-1])
    ok = [c for c in curve if c["precision"] >= a.min_precision] or curve[:1]
    best = min(ok, key=lambda c: (c["n_leaked_docs"], -c["precision"]))
    (model_dir / "decode.json").write_text(json.dumps({"threshold": best["threshold"]}))
    out = {"system": a.name, "dataset": gold[0]["meta"]["dataset"], "platform": "linux",
           "min_precision": a.min_precision, "chosen": best, "curve": curve}
    (a.results / f"threshold__{a.name}.json").write_text(json.dumps(out, indent=1))
    print("chosen:", best)


if __name__ == "__main__":
    main()
