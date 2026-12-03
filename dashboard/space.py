"""Deploy the dashboard to a PRIVATE Hugging Face Space (free CPU, Docker).

    python dashboard/space.py --hf-user <user> [--dry-run]

Uploads the committed code (git archive HEAD: app, dashboard, config.yaml,
pyproject.toml), the scores in results/*.json (not the raw predictions) and,
if present, the ONNX model in models/ner so the live demo runs the real
detector. No token or secret goes to the Space. Needs HF_TOKEN locally.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

BUILD = Path("runs/space")

README = """---
title: AnonimAI benchmark
sdk: docker
app_port: 8501
pinned: false
---
Detection benchmark for AnonimAI. SYNTHETIC data only; see the banner.
"""

DOCKERFILE = """FROM python:3.12-slim
RUN useradd -m -u 1000 user
WORKDIR /home/user/app
COPY --chown=user . .
RUN pip install --no-cache-dir ".[ner]" streamlit pandas
USER user
EXPOSE 8501
CMD ["streamlit", "run", "dashboard/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]
"""


def build() -> None:
    shutil.rmtree(BUILD, ignore_errors=True)
    BUILD.mkdir(parents=True)
    tar = subprocess.run(["git", "archive", "HEAD", "app", "dashboard", "config.yaml",
                          "pyproject.toml"], capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(BUILD)], input=tar, check=True)
    (BUILD / "results").mkdir()
    for p in Path("results").glob("*.json"):
        shutil.copy(p, BUILD / "results" / p.name)
    if (Path("models/ner") / "model.onnx").exists():
        shutil.copytree("models/ner", BUILD / "models" / "ner")
    (BUILD / "README.md").write_text(README)  # Space card; pyproject also needs a README
    (BUILD / "Dockerfile").write_text(DOCKERFILE)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--hf-user", required=True)
    ap.add_argument("--dry-run", action="store_true", help="only build runs/space")
    a = ap.parse_args()
    build()
    if a.dry_run:
        return print(f"built {BUILD}")
    from huggingface_hub import HfApi

    api, repo = HfApi(), f"{a.hf_user}/anonimai-dashboard"
    api.create_repo(repo, repo_type="space", space_sdk="docker", private=True, exist_ok=True)
    if not api.repo_info(repo, repo_type="space").private:
        raise SystemExit(f"{repo} is PUBLIC; refusing to upload")
    api.upload_folder(folder_path=str(BUILD), repo_id=repo, repo_type="space",
                      delete_patterns=["*"], commit_message="deploy dashboard")
    print(f"https://huggingface.co/spaces/{repo} (private)")


if __name__ == "__main__":
    main()
