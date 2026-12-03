"""AnonimAI detection benchmark dashboard (Streamlit).

    make dashboard            # local, http://localhost:8501
    make space HF_USER=<you>  # private Hugging Face Space (dashboard/space.py)

Every number shown is read from results/*.json, written by ml/evaluate.py and
ml/train.py. Nothing is computed or typed in here except sorting and display.
"""

from __future__ import annotations

import html
import json
from pathlib import Path

import pandas as pd
import streamlit as st

RESULTS = Path("results")
# A synthetic document (from the dev generator): safe to show anywhere.
SAMPLE = ("Nume și prenume: Eliza Ionescu\nCNP: 2850312400014\nAdresa: Intrarea Ababei, "
          "Marghita\nTelefon: 0790421476\nMedic de familie: Dr. Tania Voinea")

st.set_page_config(page_title="AnonimAI benchmark", layout="wide")


@st.cache_data
def load() -> tuple[list[dict], dict[str, dict]]:
    runs, latency = [], {}
    for p in sorted(RESULTS.glob("*.json")):
        r = json.loads(p.read_text())
        if p.name.startswith("latency__"):
            latency[r["system"]] = r
        elif "fine" in r:
            runs.append(r)
    return runs, latency


runs, latency = load()
if not runs:
    st.error("No results/*.json yet. Run `make eval` first.")
    st.stop()

datasets = sorted({r["dataset"] for r in runs})
dataset = st.sidebar.selectbox("Dataset", datasets)
view = st.sidebar.radio("Labels", ["fine", "coarse"],
                        help="fine = the 13 medical labels; coarse = merged to app entity types")
match = st.sidebar.radio("Match", ["partial", "strict"],
                         help="partial = any overlap with the right label counts; "
                              "strict = exact boundaries")
runs = [r for r in runs if r["dataset"] == dataset]

if all(r["synthetic"] for r in runs):
    st.warning(f"**SYNTHETIC** data ({dataset}): generated documents, not real ones. "
               "Scores here do not prove performance on real medical records.")
else:
    st.success(f"**GOLD** data ({dataset}): hand-labelled documents.")

tab_lb, tab_slices, tab_err, tab_demo = st.tabs(
    ["Leaderboard", "Slices", "Error browser", "Live demo"])

with tab_lb:
    rows = []
    for r in runs:
        o = r[view]["overall"][match]
        lat = latency.get(r["system"])
        rows.append({"system": r["system"], "recall": o["recall"], "precision": o["precision"],
                     "f1": o["f1"], "leak rate": r["leak_rate"], "n gold": o["n_gold"],
                     "ms / page (CPU)": lat["ms_per_page"] if lat else None})
    st.subheader("Recall first: a missed name is a leak, a false alarm is not")
    st.dataframe(pd.DataFrame(rows).sort_values("recall", ascending=False),
                 hide_index=True, width="stretch",
                 column_config={"leak rate": st.column_config.NumberColumn(
                     help="share of documents where at least one gold entity leaked")})
    st.subheader("Recall per label")
    per = pd.DataFrame({r["system"]: {k: v[match]["recall"]
                                      for k, v in r[view]["per_label"].items()
                                      if v[match]["n_gold"]}  # no gold -> recall undefined
                        for r in runs}).T
    st.dataframe(per.style.format("{:.3f}", na_rep="–"), width="stretch")
    if latency:
        st.caption("Latency: " + "; ".join(
            f"{k}: {v['ms_per_page']:.0f} ms per {v['page_chars']}-char page on {v['cpu']}, "
            f"{v['model_mb']:.0f} MB" for k, v in latency.items()))

with tab_slices:
    st.caption("Recall on hard cases tagged by the generator. `docs` = all entities in "
               "the documents with that tag; `spans` = only the tagged entities, coarse labels.")
    tbl = {}
    for r in runs:
        for name, s in r.get("slices", {}).items():
            tbl.setdefault(f"{name}: docs", {})[r["system"]] = s[view][match]["recall"]
            tbl[f"{name}: docs"]["n"] = s["n_docs"]
            if t := s.get("tagged_spans"):  # recall on just the tagged spans (coarse labels)
                tbl.setdefault(f"{name}: spans", {})[r["system"]] = t[f"coarse_{match}_recall"]
                tbl[f"{name}: spans"]["n"] = t["n_spans"]
    st.dataframe(pd.DataFrame(tbl).T, width="stretch")

with tab_err:
    c1, c2, c3 = st.columns(3)
    system = c1.selectbox("System", [r["system"] for r in runs])
    errors = next(r for r in runs if r["system"] == system).get("errors", [])
    kinds = c2.multiselect("Kind", ["missed", "boundary", "wrong_label", "spurious"],
                           default=["missed"])
    labels = sorted({e["gold_label"] or e["pred_label"] for e in errors})
    label = c3.selectbox("Label", ["(all)", *labels])
    leaked = st.checkbox("Only leaks (gold entity still readable in the output)")
    shown = [e for e in errors if e["kind"] in kinds
             and label in ("(all)", e["gold_label"], e["pred_label"])
             and (e["leaked"] or not leaked)]
    st.caption(f"{len(shown)} of {len(errors)} errors (fine labels, strict match)")
    st.dataframe(pd.DataFrame([{
        "doc": e["doc_id"], "kind": e["kind"], "gold": e["gold_label"], "pred": e["pred_label"],
        "context": f"{e['left']}⟦{e['span']}⟧{e['right']}".replace("\n", " ⏎ ")}
        for e in shown[:500]]), hide_index=True, width="stretch")

with tab_demo:
    st.caption("Runs the API's detector (rules + the NER model in models/ner, if present). "
               "Use synthetic text only; never paste real patient data.")
    text = st.text_area("Text", SAMPLE, height=180)
    if text:
        from app.pipeline.detect import detect
        from app.pipeline.ner import get_model

        ents = detect(text, {"deterministic": True, "ner": True})
        if get_model("models/ner") is None:
            st.info("No NER model in models/ner: rules only. `make model HF_MODEL=...`")
        out, i = [], 0
        for e in sorted(ents, key=lambda e: e.start):
            out += [html.escape(text[i:e.start]),
                    f"<mark title='{e.engine} {e.confidence}'>{html.escape(text[e.start:e.end])}"
                    f" <small>{e.meta.get('ner_label', e.type)}</small></mark>"]
            i = e.end
        out.append(html.escape(text[i:]))
        st.markdown("<div style='white-space:pre-wrap'>" + "".join(out) + "</div>",
                    unsafe_allow_html=True)
