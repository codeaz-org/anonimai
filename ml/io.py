"""The one labelled-document format used everywhere (gold, synthetic, predictions).

One JSON object per line:

    {"id": "dev-00001",
     "text": "Pacient: Maria Pop ...",
     "spans": [{"start": 9, "end": 18, "label": "PERSON_PATIENT", "tags": ["inflected"]}],
     "meta": {"dataset": "SYNTHETIC-dev", "template": "scrisoare", "tags": ["ocr_noise"]}}

``start``/``end`` are character offsets (end exclusive). ``tags`` are optional
and drive the slice metrics: span tags ``inflected`` and ``cnp_split``, document
tags ``no_diacritics`` and ``ocr_noise``.
"""

from __future__ import annotations

import json
from pathlib import Path

from ml.labels import GENERIC_LABELS, LABELS


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str | Path, docs: list[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")


def validate_doc(doc: dict, allow_generic: bool = False) -> None:
    """Raise ValueError if spans are out of range, unknown or overlapping."""
    allowed = set(LABELS) | (set(GENERIC_LABELS) if allow_generic else set())
    n = len(doc["text"])
    prev_end = -1
    for s in sorted(doc["spans"], key=lambda s: s["start"]):
        if not (0 <= s["start"] < s["end"] <= n):
            raise ValueError(f"{doc['id']}: span out of range {s}")
        if s["label"] not in allowed:
            raise ValueError(f"{doc['id']}: unknown label {s['label']}")
        if s["start"] < prev_end:
            raise ValueError(f"{doc['id']}: overlapping spans at {s['start']}")
        prev_end = s["end"]
