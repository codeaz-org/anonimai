"""Deploy the dashboard to a PRIVATE, free, static Hugging Face Space.

    python dashboard/space.py --hf-user <user> [--dry-run]

Free Spaces must be static, so Streamlit runs in the viewer's browser with
stlite (Pyodide). The page loads the committed dashboard, the scores in
results/*.json (not raw predictions) and the rules detector from app/. The
ONNX model cannot run there, so the live demo is rules only. No token or
secret goes to the Space. Needs HF_TOKEN locally.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

BUILD = Path("runs/space")
STLITE = "https://cdn.jsdelivr.net/npm/@stlite/browser@1.12.2/build"
# What the dashboard + the rules demo import (app.pipeline.detect and friends).
CODE = ["dashboard/streamlit_app.py", "config.yaml", "app/__init__.py", "app/core/__init__.py",
        "app/core/config.py", "app/pipeline/detect.py", "app/pipeline/ner.py",
        "app/pipeline/types.py"]

README = """---
title: AnonimAI benchmark
sdk: static
pinned: false
---
Detection benchmark for AnonimAI. SYNTHETIC data only; see the banner.
"""

INDEX = """<!doctype html>
<html>
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AnonimAI benchmark</title>
<link rel="stylesheet" href="{stlite}/stlite.css">
</head>
<body>
<div id="root"></div>
<script type="module">
import {{ mount }} from "{stlite}/stlite.js";
mount({{
  requirements: ["pandas", "pyyaml", "pydantic-settings", "numpy"],
  entrypoint: "dashboard/streamlit_app.py",
  files: {files},
}}, document.getElementById("root"));
</script>
</body>
</html>
"""


def build() -> None:
    shutil.rmtree(BUILD, ignore_errors=True)
    BUILD.mkdir(parents=True)
    tar = subprocess.run(["git", "archive", "HEAD", *CODE], capture_output=True,
                         check=True).stdout  # committed code only
    subprocess.run(["tar", "-x", "-C", str(BUILD)], input=tar, check=True)
    (BUILD / "results").mkdir()
    for p in Path("results").glob("*.json"):
        shutil.copy(p, BUILD / "results" / p.name)
    # Inlined, not fetched by URL: a private Space answers the page's own file
    # requests with "Invalid username or password".
    files = {str(p.relative_to(BUILD)): p.read_text() for p in sorted(BUILD.rglob("*"))
             if p.is_file()}
    html = INDEX.format(stlite=STLITE, files=json.dumps(files).replace("</", "<\\/"))
    (BUILD / "index.html").write_text(html)
    (BUILD / "README.md").write_text(README)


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
    api.create_repo(repo, repo_type="space", space_sdk="static", private=True, exist_ok=True)
    if not api.repo_info(repo, repo_type="space").private:
        raise SystemExit(f"{repo} is PUBLIC; refusing to upload")
    api.upload_folder(folder_path=str(BUILD), repo_id=repo, repo_type="space",
                      allow_patterns=["index.html", "README.md"], delete_patterns=["*"],
                      commit_message="deploy dashboard")
    print(f"https://huggingface.co/spaces/{repo} (private)")


if __name__ == "__main__":
    main()
