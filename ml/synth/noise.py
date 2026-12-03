"""Text transforms that keep labelled spans exact.

Every transform maps each input character to zero or more output characters;
span offsets are recomputed from that mapping, so labels never drift.
"""

from __future__ import annotations

import random

STRIP = str.maketrans("ăâîșțşţĂÂÎȘȚŞŢ", "aaiststAAISTST")
TO_CEDILLA = str.maketrans("șțȘȚ", "şţŞŢ")
TO_COMMA = str.maketrans("şţŞŢ", "șțȘȚ")

# Typical OCR confusions (one char -> one or two chars).
_OCR_SUBS = {
    "l": "1", "i": "l", "o": "0", "O": "0", "e": "c", "a": "o", "m": "rn", "S": "5",
    "B": "8", "ă": "a", "ș": "s", "ț": "t", "î": "i", "â": "a", "1": "l", "0": "O",
    "5": "S", "n": "ri", "u": "v", "c": "e", ",": ".",
}


def transform(doc: dict, fn) -> dict:
    """Apply ``fn(char) -> str`` to every character and remap span offsets."""
    text = doc["text"]
    pieces = [fn(ch) for ch in text]
    pos = [0]
    for p in pieces:
        pos.append(pos[-1] + len(p))
    new_text = "".join(pieces)
    spans = []
    for s in doc["spans"]:
        start, end = pos[s["start"]], pos[s["end"]]
        while start < end and new_text[start].isspace():
            start += 1
        while end > start and new_text[end - 1].isspace():
            end -= 1
        if end > start:
            spans.append({**s, "start": start, "end": end})
    return {**doc, "text": new_text, "spans": spans}


def strip_diacritics(doc: dict) -> dict:
    return transform(doc, lambda ch: ch.translate(STRIP))


def to_cedilla(doc: dict) -> dict:
    return transform(doc, lambda ch: ch.translate(TO_CEDILLA))


def ocr_noise(doc: dict, rng: random.Random, rate: float = 0.03) -> dict:
    def fn(ch: str) -> str:
        r = rng.random()
        if r < rate and ch in _OCR_SUBS:
            return _OCR_SUBS[ch]
        if r < rate * 1.15 and ch.isalnum():
            return ""  # dropped character
        if r < rate * 1.3 and ch.isalpha():
            return ch + " "  # broken word
        if ch == "\n" and r < 0.1:
            return " "  # merged lines
        return ch
    return transform(doc, fn)


if __name__ == "__main__":
    d = {"text": "Pacienta Ștefania Pop, CNP 2950130402338.",
         "spans": [{"start": 9, "end": 21, "label": "PERSON_PATIENT"},
                   {"start": 27, "end": 40, "label": "CNP"}]}
    s = strip_diacritics(d)
    assert s["text"][9:21] == "Stefania Pop", s
    n = ocr_noise(d, random.Random(0), rate=0.5)
    for sp in n["spans"]:
        assert not n["text"][sp["start"]].isspace() and not n["text"][sp["end"] - 1].isspace()
    print("ok")
