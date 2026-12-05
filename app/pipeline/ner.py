"""Engine B: fine-tuned token classifier, run with ONNX Runtime on CPU.

Loads ``models/ner/{model.onnx, tokenizer.json, labels.json}`` as written by
``python -m ml.train export`` (see models/ner/README.md). Needs only
onnxruntime + tokenizers + numpy (``pip install ".[ner]"``), not torch.

Long documents are read in 512-token windows overlapping by 128 tokens; a
token seen by two windows gets the average of both predictions. The same
``merge_windows`` / ``decode`` code is used by ml/train.py, so the benchmark
scores exactly what the API runs.
"""

from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path

import numpy as np

logger = logging.getLogger("anonimai.ner")

MAX_LEN, STRIDE = 512, 128
# Romanian BERT only knows comma-below letters; 1 char -> 1 char keeps offsets valid.
TO_COMMA = str.maketrans("şţŞŢ", "șțȘȚ")

# Model label -> app entity type (tokens like [PERS_01]). The fine label is kept
# in Entity.meta["ner_label"].
LABEL_TO_TYPE = {
    "PERSON_PATIENT": "PERSON", "PERSON_STAFF": "PERSON", "CNP": "CNP",
    "DATE_OF_BIRTH": "DATE", "DATE": "DATE", "AGE": "AGE", "PHONE": "PHONE",
    "EMAIL": "EMAIL", "ADDRESS": "ADDRESS", "FACILITY": "FACILITY",
    "RECORD_ID": "RECORD_ID", "INSURANCE_ID": "INSURANCE_ID", "IBAN": "IBAN",
}


def merge_windows(win_offsets, win_probs, threshold: float | None = None, o_index: int = 0):
    """Average the probabilities of tokens seen by several windows.

    Returns sorted token offsets, the winning tag index and its probability.
    With ``threshold``, a token is personal data as soon as all non-O tags
    together reach it (e.g. 0.3), not only when one tag beats O: fewer leaks,
    more false alarms. The value is tuned on val (ml/tune.py).
    """
    acc: dict[tuple[int, int], np.ndarray] = {}
    cnt: dict[tuple[int, int], int] = {}
    for offs, probs in zip(win_offsets, win_probs, strict=True):
        for (a, b), p in zip(offs, probs, strict=False):  # probs may be padded
            if a == b:  # special token
                continue
            acc[(a, b)] = acc.get((a, b), 0) + p
            cnt[(a, b)] = cnt.get((a, b), 0) + 1
    keys = sorted(acc)
    avg = [acc[k] / cnt[k] for k in keys]
    if threshold is not None:
        avg = [np.where(np.arange(len(p)) == o_index, -1.0, p) if 1 - p[o_index] >= threshold
               else p for p in avg]  # entity mass high enough: best non-O tag wins
    return keys, [int(np.argmax(p)) for p in avg], [float(np.max(p)) for p in avg]


def decode(text: str, offsets, tags: list[str], scores: list[float] | None = None) -> list[dict]:
    """BIO tags per token -> character spans. Span score = weakest token."""
    spans, cur = [], None
    scores = scores or [1.0] * len(tags)
    for (a, b), tag, sc in zip(offsets, tags, scores, strict=True):
        if tag == "O":
            cur = None
        elif cur and tag == "I-" + cur["label"]:
            cur["end"] = max(cur["end"], b)
            cur["score"] = min(cur["score"], sc)
        else:
            cur = {"start": a, "end": b, "label": tag[2:], "score": sc}
            spans.append(cur)
    out, edge = [], 0
    for s in sorted(spans, key=lambda s: s["start"]):
        # pieces can share or revisit characters (XLM-R "▁", window seams):
        # each span starts after the furthest end so far, so none overlap
        s["start"] = max(s["start"], edge)
        while s["start"] < s["end"] and text[s["start"]].isspace():  # leading space
            s["start"] += 1  # in the offsets (some tokenizers)
        while s["end"] > s["start"] and text[s["end"] - 1].isspace():
            s["end"] -= 1
        if s["end"] > s["start"]:
            out.append(s)
            edge = s["end"]
    return out


class NerModel:
    def __init__(self, model_dir: Path):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.labels = json.loads((model_dir / "labels.json").read_text())
        dec = model_dir / "decode.json"  # {"threshold": 0.3}, written by ml/tune.py
        self.threshold = json.loads(dec.read_text())["threshold"] if dec.exists() else None
        self.tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tok.no_padding()
        self.tok.enable_truncation(MAX_LEN, stride=STRIDE)
        self.pad = next((i for t in ("[PAD]", "<pad>") if (i := self.tok.token_to_id(t))
                         is not None), 0)
        self.sess = ort.InferenceSession(str(model_dir / "model.onnx"),
                                         providers=["CPUExecutionProvider"])

    def __call__(self, text: str) -> list[dict]:
        enc = self.tok.encode(text.translate(TO_COMMA))
        wins = [enc, *enc.overflowing]
        width = max(len(w.ids) for w in wins)
        ids = np.array([w.ids + [self.pad] * (width - len(w.ids)) for w in wins], np.int64)
        mask = np.array([[1] * len(w.ids) + [0] * (width - len(w.ids)) for w in wins], np.int64)
        logits = self.sess.run(None, {"input_ids": ids, "attention_mask": mask})[0]
        e = np.exp(logits - logits.max(-1, keepdims=True))
        keys, tags, scores = merge_windows([w.offsets for w in wins], e / e.sum(-1, keepdims=True),
                                           self.threshold, self.labels.index("O"))
        return decode(text, keys, [self.labels[t] for t in tags], scores)


@lru_cache
def get_model(model_dir: str) -> NerModel | None:
    """None (and one warning) when no exported model is present."""
    path = Path(model_dir)
    if not (path / "model.onnx").exists():
        logger.warning("NER enabled but no model at %s; Engine B returns nothing", path)
        return None
    try:
        return NerModel(path)
    except ImportError:
        logger.warning("NER model found but onnxruntime/tokenizers missing; pip install '.[ner]'")
        return None
