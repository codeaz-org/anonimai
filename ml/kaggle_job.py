"""Run Phase 4 training on a free Kaggle T4 without putting any secret on Kaggle.

    python -m ml.kaggle_job push     # upload code + SYNTHETIC data (private), start the run
    python -m ml.kaggle_job status
    python -m ml.kaggle_job fetch --hf-user <user>   # download outputs, push to private HF repos

How: the committed code (``git archive HEAD``) and data/synthetic/*.jsonl go to a
private Kaggle dataset; a private Kaggle script (KERNEL_SCRIPT below) trains both
bases, exports the best one and leaves everything in its output folder. ``fetch``
downloads that folder here and uploads it to Hugging Face with your local HF_TOKEN.
Needs the Kaggle CLI logged in (~/.kaggle) and `make data` run first.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path

BUILD = Path("runs/kaggle")
SLUG = "anonimai-train"

KERNEL_SCRIPT = r'''
import glob, os, shutil, subprocess, sys, tarfile
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # T4 x2 -> one GPU, keeps batch size 16
src = Path("/tmp/src")
found = glob.glob("/kaggle/input/**/ml/train.py", recursive=True)
if found:
    shutil.copytree(Path(found[0]).parents[1], src)
else:
    with tarfile.open(glob.glob("/kaggle/input/**/code.tar.gz", recursive=True)[0]) as t:
        t.extractall(src)
data = Path(glob.glob("/kaggle/input/**/train.jsonl", recursive=True)[0]).parent
out = Path("/kaggle/working")

def run(*cmd):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=src, check=True)

run(sys.executable, "-m", "pip", "install", "-q", "transformers>=4.48", "accelerate>=1.1",
    "onnx", "onnxruntime", "tensorboard", "tokenizers")
best, best_key = None, (-1.0, -1.0)
for base in ("robert", "mmbert"):
    run(sys.executable, "-m", "ml.train", "fit", "--base", base, "--data", str(data),
        "--out", f"/tmp/runs/{base}", "--results", str(out / "results"))
    shutil.copytree(f"/tmp/runs/{base}/best", out / "models" / base)
    for tb in glob.glob(f"/tmp/runs/{base}/runs"):
        shutil.copytree(tb, out / "tensorboard" / base)
    import json
    r = json.loads((out / "results" / f"SYNTHETIC-val__ft_{base}.json").read_text())
    o = r["fine"]["overall"]  # chosen on val, never on dev; ties -> exact-boundary recall
    key = (o["partial"]["recall"], o["strict"]["recall"])
    if key > best_key:
        best, best_key = base, key
(out / "BEST").write_text(best)
run(sys.executable, "-m", "ml.train", "export", "--model", str(out / "models" / best),
    "--name", f"ft_{best}", "--data", str(data), "--out", str(out / "onnx"),
    "--results", str(out / "results"))
print("DONE best =", best)
'''


def kaggle(*args: str) -> str:
    r = subprocess.run(["kaggle", *args], capture_output=True, text=True)
    print(r.stdout.strip() or r.stderr.strip())
    if r.returncode:
        raise SystemExit(r.returncode)
    return r.stdout


def user() -> str:
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    return api.get_config_value("username") or api.config_values.get("username")


def push(_a) -> None:
    owner = user()
    ds, kn = BUILD / "dataset", BUILD / "kernel"
    shutil.rmtree(BUILD, ignore_errors=True)
    ds.mkdir(parents=True)
    kn.mkdir(parents=True)
    data = sorted(Path("data/synthetic").glob("*.jsonl"))
    if not data:
        raise SystemExit("run `make data` first")
    for p in data:
        shutil.copy(p, ds / p.name)
    subprocess.run(["git", "archive", "--format=tar.gz", "-o", str(ds / "code.tar.gz"),
                    "HEAD", "app", "ml", "pyproject.toml"], check=True)
    (ds / "dataset-metadata.json").write_text(json.dumps({
        "title": "anonimai train bundle (synthetic)", "id": f"{owner}/{SLUG}-bundle",
        "licenses": [{"name": "apache-2.0"}]}))
    r = subprocess.run(["kaggle", "datasets", "status", f"{owner}/{SLUG}-bundle"],
                       capture_output=True, text=True)
    if r.returncode == 0 and "ready" in r.stdout.lower():
        kaggle("datasets", "version", "-p", str(ds), "-m", "update", "--dir-mode", "skip")
    else:
        kaggle("datasets", "create", "-p", str(ds))  # private by default
    for _ in range(60):  # the kernel cannot attach a dataset that is still processing
        r = subprocess.run(["kaggle", "datasets", "status", f"{owner}/{SLUG}-bundle"],
                           capture_output=True, text=True)
        if "ready" in r.stdout.lower():
            break
        time.sleep(10)
    (kn / "run.py").write_text(KERNEL_SCRIPT)
    (kn / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{owner}/{SLUG}", "title": SLUG, "code_file": "run.py", "language": "python",
        "kernel_type": "script", "is_private": "true", "enable_gpu": "true",
        "enable_internet": "true", "dataset_sources": [f"{owner}/{SLUG}-bundle"],
        "competition_sources": [], "kernel_sources": []}))
    kaggle("kernels", "push", "-p", str(kn), "--accelerator", "NvidiaTeslaT4")


def status(_a) -> None:
    kaggle("kernels", "status", f"{user()}/{SLUG}")


def fetch(a) -> None:
    from huggingface_hub import HfApi

    out = BUILD / "output"
    if not (out / "BEST").exists() or a.redownload:
        shutil.rmtree(out, ignore_errors=True)
        # the CLI can exit 1 after downloading everything; BEST is the real check
        subprocess.run(["kaggle", "kernels", "output", f"{user()}/{SLUG}", "-p", str(out),
                        "--force"])
    if not (out / "BEST").exists():
        raise SystemExit(f"download incomplete: no {out}/BEST")
    best = (out / "BEST").read_text().strip()
    api = HfApi()
    for base in ("robert", "mmbert"):
        repo = f"{a.hf_user}/anonimai-ner-{base}"
        api.create_repo(repo, private=True, exist_ok=True)
        if not api.repo_info(repo).private:
            raise SystemExit(f"{repo} is PUBLIC; refusing to upload")
        api.upload_folder(folder_path=str(out / "models" / base), repo_id=repo,
                          commit_message="best checkpoint (val recall), trained on Kaggle T4")
        api.upload_folder(folder_path=str(out / "results"), path_in_repo="results",
                          repo_id=repo, allow_patterns=[f"*ft_{base}*.json"])
        if base == best:
            api.upload_folder(folder_path=str(out / "onnx"), path_in_repo="onnx-int8",
                              repo_id=repo, commit_message="ONNX int8 export")
        print(f"pushed -> https://huggingface.co/{repo} (private)")
    Path("results").mkdir(exist_ok=True)
    for p in (out / "results").glob("*.json"):
        shutil.copy(p, Path("results") / p.name)
        print("results/" + p.name)
    print(f"best = {best}; install it with: make model HF_MODEL={a.hf_user}/anonimai-ner-{best}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("push")
    sub.add_parser("status")
    f = sub.add_parser("fetch")
    f.add_argument("--hf-user", required=True)
    f.add_argument("--redownload", action="store_true", help="ignore runs/kaggle/output")
    a = ap.parse_args()
    {"push": push, "status": status, "fetch": fetch}[a.cmd](a)


if __name__ == "__main__":
    main()
