"""RONEC v2 (MIT) -> our JSONL format, as extra training data.

    python -m ml.ronec --out data/synthetic/ronec.jsonl

RONEC is news text annotated with general NER classes; most of them are not
personal data in our sense, so the mapping is filtered (rules chosen after
looking at the most frequent values of each class):

  PERSON    -> PERSON_PATIENT only for proper names: every token capitalised,
               and not a single capitalised word at sentence start (RONEC marks
               "el", "copiii", "Președintele" as PERSON); pronouns, religious
               names and leading titles are removed (PERSON_STOP). Preceded by
               dr./doctor/medicul/prof. -> PERSON_STAFF. Otherwise O.
  ORG, FACILITY -> FACILITY only for medical names (spital, clinică, ...); else O.
  DATETIME  -> DATE only for full dates ("19 iunie 2004", "03.03.2005");
               bare years and "astăzi" / "anul trecut" -> O.
  ages      -> "vârstă de 43 de ani" adds an AGE span on "43" (RONEC has no age class).
  GPE, LOC  -> O. A lone town or country is not an address under our labelling
               guidelines; addresses are learned from the synthetic documents.
  others    -> O.

Sentences with at least one mapped entity are kept, plus 30% of the rest as
negatives. 20% get their diacritics stripped.
"""

from __future__ import annotations

import argparse
import random
import re

from ml.io import validate_doc, write_jsonl
from ml.synth import noise

MEDICAL_ORG = re.compile(
    r"spital|clinic|policlinic|laborator|institutul? (?:de|național de) (?:boli|cardio|onco|"
    r"pneumo|sănăt|medic)|centr\w* medical|dispensar|maternitat|sanatori|cabinet\w* medical",
    re.IGNORECASE)
_MONTHS = ("ianuarie|februarie|martie|aprilie|mai|iunie|iulie|august|septembrie|"
           "octombrie|noiembrie|decembrie")
FULL_DATE = re.compile(
    rf"\d{{1,2}}\s*(?:{_MONTHS})\s*\d{{4}}|\d{{1,2}}[./-]\d{{1,2}}[./-]\d{{2,4}}", re.IGNORECASE)
# Pronouns, religious names and titles that RONEC capitalises as PERSON. Leading
# titles are trimmed ("Președintele Ion Iliescu" -> "Ion Iliescu"); a span made
# only of these words is dropped.
PERSON_STOP = {
    "el", "ea", "ei", "ele", "noi", "voi", "dumnezeu", "domnul", "domnului", "doamna",
    "doamnei", "hristos",
    "isus", "iisus", "fiul", "tatăl", "maica", "sfântul", "sfânta", "președintele",
    "președintelui", "premierul", "ministrul", "regele", "regina", "papa", "patriarhul",
}
# RONEC leaves ages unlabelled for us; mark "(în) vârstă de 43 de ani" -> AGE "43".
AGE_RE = re.compile(r"v[âa]rst[aăe]i? de\s+(\d{1,3})\s+(?:de\s+)?ani", re.IGNORECASE)
STAFF_CUE = {"dr", "dr.", "doctor", "doctorul", "doctorului", "medicul", "medicului",
             "prof", "prof.", "profesorul", "asistenta", "asistentei"}


def map_span(cls: str, tokens: list[str], start_idx: int, prev: str | None) -> str | None:
    text = " ".join(tokens)
    if cls == "PERSON":
        if not tokens or not all(t[:1].isupper() for t in tokens if t[:1].isalpha()):
            return None
        if len(tokens) == 1 and start_idx == 0:
            return None
        return "PERSON_STAFF" if (prev or "").lower() in STAFF_CUE else "PERSON_PATIENT"
    if cls in ("ORG", "FACILITY"):
        return "FACILITY" if MEDICAL_ORG.search(text) else None
    if cls == "DATETIME":
        return "DATE" if FULL_DATE.fullmatch(text.strip()) else None
    return None


def convert_row(row: dict, names: list[str]) -> dict:
    """Rebuild the sentence text from tokens + space_after and map spans."""
    text, offsets = "", []
    for tok, sp in zip(row["tokens"], row["space_after"], strict=True):
        offsets.append((len(text), len(text) + len(tok)))
        text += tok + (" " if sp else "")
    ents, cur = [], None  # [cls, first_token_idx, last_token_idx]
    for i, tag in enumerate(names[t] for t in row["ner_tags"]):
        if tag.startswith("B-") or (tag.startswith("I-") and (not cur or cur[0] != tag[2:])):
            cur = [tag[2:], i, i]
            ents.append(cur)
        elif tag.startswith("I-"):
            cur[2] = i
        else:
            cur = None
    spans = []
    for cls, a, b in ents:
        while cls == "PERSON" and a <= b and row["tokens"][a].lower() in PERSON_STOP:
            a += 1
        if a > b:
            continue
        label = map_span(cls, row["tokens"][a:b + 1], a, row["tokens"][a - 1] if a else None)
        if label:
            spans.append({"start": offsets[a][0], "end": offsets[b][1], "label": label})
    for m in AGE_RE.finditer(text):
        if not any(s["start"] < m.end(1) and m.start(1) < s["end"] for s in spans):
            spans.append({"start": m.start(1), "end": m.end(1), "label": "AGE"})
    return {"text": text.strip(), "spans": sorted(spans, key=lambda s: s["start"])}


def build(seed: int = 7, p_negative: float = 0.3, p_nodiac: float = 0.2) -> list[dict]:
    from datasets import load_dataset

    rng = random.Random(seed)
    ds = load_dataset("community-datasets/ronec")
    names = ds["train"].features["ner_tags"].feature.names
    docs = []
    for split in ("train", "validation", "test"):  # all of RONEC is training data for us
        for row in ds[split]:
            doc = convert_row(row, names)
            if not doc["spans"] and rng.random() > p_negative:
                continue
            tags = []
            if rng.random() < p_nodiac:
                doc = noise.strip_diacritics(doc)
                tags.append("no_diacritics")
            doc = {"id": f"ronec-{split}-{row['id']}", **doc,
                   "meta": {"dataset": "RONEC-mapped", "license": "MIT", "tags": tags}}
            validate_doc(doc)
            docs.append(doc)
    return docs


def main() -> None:
    ap = argparse.ArgumentParser(description="Map RONEC v2 into our labels")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    docs = build()
    write_jsonl(a.out, docs)
    print(f"wrote {len(docs)} RONEC-mapped sentences -> {a.out}")


if __name__ == "__main__":
    main()
