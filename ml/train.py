"""Fine-tune a token classifier on SYNTHETIC + RONEC data, export it to ONNX int8.

    python -m ml.train fit --base robert --data <user>/anonimai-medical-ro \
        --hub-repo <user>/anonimai-ner-robert
    python -m ml.train export --model runs/robert/best --name ft_robert --data <same>

Meant for the Colab / Kaggle notebook (notebooks/train_colab.ipynb); runs on CPU
too, only slowly. Every number it prints is also written to results/*.json.

How a document becomes model input:
  * cedilla letters (ş ţ) become comma-below (ș ț) before tokenizing. The Romanian
    BERT vocabulary only knows the comma forms; the swap is 1 char -> 1 char, so
    span offsets stay valid. Applied to both bases (harmless for mmBERT).
  * documents are cut into 512-token windows overlapping by 128 tokens. At
    prediction time a token seen by two windows gets the average of both
    windows' probabilities, then BIO tags are turned back into character spans.
  * early stopping and best-checkpoint selection use recall on SYNTHETIC-val
    (its own templates), never on the dev benchmark.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np

from ml.evaluate import evaluate
from ml.io import read_jsonl, write_jsonl
from ml.labels import BIO_TAGS, TAG2ID
from ml.synth import noise

BASES = {
    "robert": "dumitrescustefan/bert-base-romanian-cased-v1",
    "mmbert": "jhu-clsp/mmBERT-base",
}
MAX_LEN, STRIDE = 512, 128
PAGE_CHARS = 2000  # "pagina standard": 2000 characters incl. spaces
SELECT_METRIC = ("fine", "partial", "recall")  # recall first: a missed span is a leak


def windows(tok, text: str, max_len: int = MAX_LEN):
    return tok(text.translate(noise.TO_COMMA), truncation=True, max_length=max_len,
               stride=min(STRIDE, max_len // 4), return_overflowing_tokens=True,
               return_offsets_mapping=True)


def token_labels(offsets, spans: list[dict]) -> list[int]:
    """Every token touching a span is labelled: first one B-, the rest I-."""
    out, prev = [], None
    for a, b in offsets:
        if a == b:  # special token
            out.append(-100)
            prev = None
            continue
        s = next((s for s in spans if s["start"] < b and a < s["end"]), None)
        out.append(TAG2ID["O"] if s is None else TAG2ID[("I-" if s is prev else "B-") + s["label"]])
        prev = s
    return out


def decode(text: str, offsets, tag_ids) -> list[dict]:
    spans, cur = [], None
    for (a, b), t in zip(offsets, tag_ids, strict=True):
        tag = BIO_TAGS[t]
        if tag == "O":
            cur = None
        elif cur and tag == "I-" + cur["label"]:
            cur["end"] = b
        else:
            cur = {"start": a, "end": b, "label": tag[2:]}
            spans.append(cur)
    for s in spans:  # some tokenizers include the leading space in the offsets
        while s["start"] < s["end"] and text[s["start"]].isspace():
            s["start"] += 1
        while s["end"] > s["start"] and text[s["end"] - 1].isspace():
            s["end"] -= 1
    return [s for s in spans if s["end"] > s["start"]]


def merge_windows(win_offsets, win_probs):
    """Average the probabilities of tokens seen by several windows."""
    acc: dict[tuple[int, int], np.ndarray] = {}
    cnt: dict[tuple[int, int], int] = {}
    for offs, probs in zip(win_offsets, win_probs, strict=True):
        for (a, b), p in zip(offs, probs, strict=False):  # probs may be padded
            if a == b:
                continue
            acc[(a, b)] = acc.get((a, b), 0) + p
            cnt[(a, b)] = cnt.get((a, b), 0) + 1
    keys = sorted(acc)
    return keys, [int(np.argmax(acc[k] / cnt[k])) for k in keys]


def predict(docs: list[dict], tok, logits_fn) -> list[dict]:
    out = []
    for d in docs:
        enc = windows(tok, d["text"])
        ids = enc["input_ids"]
        width = max(map(len, ids))
        pad = tok.pad_token_id or 0
        logits = logits_fn([x + [pad] * (width - len(x)) for x in ids],
                           [[1] * len(x) + [0] * (width - len(x)) for x in ids])
        e = np.exp(logits - logits.max(-1, keepdims=True))
        keys, tags = merge_windows(enc["offset_mapping"], e / e.sum(-1, keepdims=True))
        out.append({"id": d["id"], "spans": decode(d["text"], keys, tags)})
    return out


def torch_logits(model):
    import torch

    def fn(ids, mask):
        model.eval()
        with torch.no_grad():
            t = lambda x: torch.tensor(x, device=model.device)  # noqa: E731
            return model(input_ids=t(ids), attention_mask=t(mask)).logits.float().cpu().numpy()
    return fn


def onnx_logits(path: Path):
    import onnxruntime as ort

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return lambda ids, mask: sess.run(None, {"input_ids": np.array(ids, dtype=np.int64),
                                             "attention_mask": np.array(mask, dtype=np.int64)})[0]


def load_data(data: str) -> Path:
    if Path(data).is_dir():
        return Path(data)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(data, repo_type="dataset", allow_patterns=["*.jsonl"]))


def score(gold: list[dict], pred: list[dict], system: str, results: Path) -> dict:
    res = evaluate(gold, pred, system)
    results.mkdir(parents=True, exist_ok=True)
    write_jsonl(results / "preds" / f"{res['dataset']}__{system}.jsonl", pred)
    out = results / f"{res['dataset']}__{system}.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    o = res["fine"]["overall"]
    print(f"[{'SYNTHETIC' if res['synthetic'] else 'GOLD'}] {res['dataset']} / {system}: "
          f"strict R={o['strict']['recall']:.3f} partial R={o['partial']['recall']:.3f} "
          f"leak={res['leak_rate']:.3f} -> {out}")
    return res


def metric(res: dict) -> float:
    view, kind, name = SELECT_METRIC
    return res[view]["overall"][kind][name]


def fit(a) -> None:
    import torch
    from transformers import (
        AutoModelForTokenClassification,
        AutoTokenizer,
        DataCollatorForTokenClassification,
        EarlyStoppingCallback,
        Trainer,
        TrainingArguments,
    )

    data = load_data(a.data)
    base = BASES[a.base]
    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForTokenClassification.from_pretrained(
        base, num_labels=len(BIO_TAGS), id2label=dict(enumerate(BIO_TAGS)), label2id=TAG2ID)

    train_docs = read_jsonl(data / "train.jsonl") + read_jsonl(data / "ronec.jsonl")
    val_docs = read_jsonl(data / "val.jsonl")
    if a.max_docs:  # smoke tests only
        train_docs, val_docs = train_docs[:a.max_docs], val_docs[:a.max_docs]
    rows = []
    for d in train_docs:
        enc = windows(tok, d["text"], a.max_len)
        for ids, offs in zip(enc["input_ids"], enc["offset_mapping"], strict=True):
            rows.append({"input_ids": ids, "attention_mask": [1] * len(ids),
                         "labels": token_labels(offs, d["spans"])})
    print(f"{len(train_docs)} training docs -> {len(rows)} windows of <= {a.max_len} tokens")

    class DocTrainer(Trainer):
        """Evaluates on whole val documents with our own evaluator (not token accuracy)."""

        def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
            res = evaluate(val_docs, predict(val_docs, tok, torch_logits(self.model)), a.base)
            m = {"eval_recall": metric(res), "eval_leak_rate": res["leak_rate"],
                 "eval_strict_recall": res["fine"]["overall"]["strict"]["recall"],
                 "eval_precision": res["fine"]["overall"]["partial"]["precision"]}
            self.log(m)
            self.control = self.callback_handler.on_evaluate(self.args, self.state, self.control, m)
            return m

    report = ["wandb"] if os.environ.get("WANDB_API_KEY") else ["tensorboard"]
    args = TrainingArguments(
        output_dir=str(a.out), learning_rate=3e-5, num_train_epochs=a.epochs,
        per_device_train_batch_size=16, weight_decay=0.01, seed=42,
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model="recall", greater_is_better=True,
        fp16=torch.cuda.is_available(), logging_steps=50, report_to=report,
        run_name=f"anonimai-{a.base}", max_steps=a.max_steps or -1,
        push_to_hub=bool(a.hub_repo), hub_model_id=a.hub_repo, hub_private_repo=True,
        hub_strategy="every_save")
    trainer = DocTrainer(model=model, args=args, train_dataset=rows, eval_dataset=rows[:1],
                         data_collator=DataCollatorForTokenClassification(tok),
                         callbacks=[EarlyStoppingCallback(early_stopping_patience=1)])
    trainer.train()  # best checkpoint (val recall) is loaded at the end
    best = a.out / "best"
    trainer.save_model(str(best))
    tok.save_pretrained(str(best))

    name = f"ft_{a.base}"
    fn = torch_logits(trainer.model)
    score(val_docs, predict(val_docs, tok, fn), name, a.results)
    score(read_jsonl(data / "dev.jsonl"), predict(read_jsonl(data / "dev.jsonl"), tok, fn),
          name, a.results)
    if a.hub_repo:
        trainer.push_to_hub(commit_message="best checkpoint (val recall)")
        upload_results(a.hub_repo, a.results)


def export(a) -> None:
    import onnxruntime
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    out = a.out or Path(a.model).parent / "onnx"
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForTokenClassification.from_pretrained(a.model, attn_implementation="eager")
    model.eval()
    x = tok("Pacient Ion Pop, CNP 1850312400012.", return_tensors="pt")
    dyn = {0: "batch", 1: "seq"}
    torch.onnx.export(model, (x["input_ids"], x["attention_mask"]), str(out / "model_fp32.onnx"),
                      input_names=["input_ids", "attention_mask"], output_names=["logits"],
                      dynamic_axes={"input_ids": dyn, "attention_mask": dyn, "logits": dyn},
                      opset_version=17, dynamo=False)
    quantize_dynamic(str(out / "model_fp32.onnx"), str(out / "model.onnx"),
                     weight_type=QuantType.QInt8)
    (out / "model_fp32.onnx").unlink()
    tok.save_pretrained(str(out))
    model.config.save_pretrained(str(out))
    (out / "labels.json").write_text(json.dumps(list(BIO_TAGS)))

    # quality after quantization, on the same dev set
    data = load_data(a.data)
    dev = read_jsonl(data / "dev.jsonl")
    fn = onnx_logits(out / "model.onnx")
    name = f"{a.name}_onnx_int8"
    predict(dev[:3], tok, fn)  # warm-up
    t0 = time.perf_counter()
    pred = predict(dev, tok, fn)
    dt = time.perf_counter() - t0
    score(dev, pred, name, a.results)
    chars = sum(len(d["text"]) for d in dev)
    lat = {"system": name, "dataset": dev[0]["meta"]["dataset"], "n_docs": len(dev),
           "n_chars": chars, "page_chars": PAGE_CHARS, "seconds": round(dt, 3),
           "ms_per_page": round(dt * 1000 / (chars / PAGE_CHARS), 1),
           "cpu": platform.processor() or platform.machine(), "cpu_count": os.cpu_count(),
           "onnxruntime": onnxruntime.__version__,
           "model_mb": round((out / "model.onnx").stat().st_size / 2**20, 1)}
    (a.results / f"latency__{name}.json").write_text(json.dumps(lat, indent=1))
    print(f"CPU latency: {lat['ms_per_page']} ms per {PAGE_CHARS}-char page "
          f"({lat['cpu_count']} CPUs), model {lat['model_mb']} MB -> {out}")
    if a.hub_repo:
        from huggingface_hub import HfApi

        HfApi().upload_folder(folder_path=str(out), path_in_repo="onnx-int8",
                              repo_id=a.hub_repo, commit_message="ONNX int8 export")
        upload_results(a.hub_repo, a.results)


def upload_results(repo: str, results: Path) -> None:
    """Results travel with the model, so `fetch` can bring them back into the repo."""
    from huggingface_hub import HfApi

    HfApi().upload_folder(folder_path=str(results), path_in_repo="results", repo_id=repo,
                          allow_patterns=["*.json"], commit_message="evaluation results")


def fetch(a) -> None:
    from huggingface_hub import snapshot_download

    src = Path(snapshot_download(a.hub_repo, allow_patterns=["results/*.json"]))
    for p in (src / "results").glob("*.json"):
        (a.results / p.name).write_bytes(p.read_bytes())
        print("fetched", a.results / p.name)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--base", choices=list(BASES), required=True)
    f.add_argument("--data", default="data/synthetic", help="folder or HF dataset repo id")
    f.add_argument("--out", type=Path)
    f.add_argument("--hub-repo", help="private model repo, e.g. user/anonimai-ner-robert")
    f.add_argument("--epochs", type=float, default=4)
    f.add_argument("--max-len", type=int, default=MAX_LEN)
    f.add_argument("--max-docs", type=int, help="smoke test: use only the first N docs")
    f.add_argument("--max-steps", type=int, help="smoke test: stop after N steps")
    e = sub.add_parser("export")
    e.add_argument("--model", type=Path, required=True)
    e.add_argument("--name", required=True, help="e.g. ft_robert")
    e.add_argument("--data", default="data/synthetic")
    e.add_argument("--out", type=Path)
    e.add_argument("--hub-repo")
    g = sub.add_parser("fetch", help="copy results/*.json from a model repo into results/")
    g.add_argument("--hub-repo", required=True)
    for p in (f, e, g):
        p.add_argument("--results", type=Path, default=Path("results"))
    a = ap.parse_args(argv)
    if a.cmd == "fit":
        a.out = a.out or Path("runs") / a.base
    {"fit": fit, "export": export, "fetch": fetch}[a.cmd](a)


if __name__ == "__main__":
    main()
