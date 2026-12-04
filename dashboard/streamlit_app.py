"""AnonimAI detection benchmark dashboard (Streamlit).

    make dashboard            # local, http://localhost:8501
    make space HF_USER=<you>  # static private HF Space (rules-only demo)
    Streamlit Community Cloud # full demo; see README "Phase 6"

Every number shown is read from results/*.json, written by ml/evaluate.py and
ml/train.py. Nothing is computed here except sorting, renaming and display.
"""

from __future__ import annotations

import html
import json
import os
import shutil
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)  # results/, config.yaml and models/ner are relative to the repo root
sys.path.insert(0, str(ROOT))  # `app` package (Streamlit Cloud does not pip install it)

RESULTS = ROOT / "results"
IN_BROWSER = sys.platform == "emscripten"  # static Space (stlite): no model there
PRODUCT = "pipeline"  # what the API runs
# A synthetic document (from the dev generator): safe to show anywhere.
SAMPLE = ("Nume și prenume: Eliza Ionescu\nCNP: 2850312400014\nAdresa: Intrarea Ababei, "
          "Marghita\nTelefon: 0790421476\nMedic de familie: Dr. Tania Voinea")

SYSTEMS = {
    "pipeline": "AnonimAI: rules + RoBERT (what the API runs)",
    "pipeline_mmbert": "AnonimAI: rules + mmBERT (rejected, leaks on Linux)",
    "ft_robert": "RoBERT fine-tuned, full size",
    "ft_robert_onnx_int8": "RoBERT fine-tuned, compressed",
    "ft_mmbert": "mmBERT fine-tuned, full size",
    "ft_mmbert_onnx_int8": "mmBERT fine-tuned, compressed",
    "rules": "Rules only (before this project)",
    "gliner_multi_pii": "GLiNER PII (ready-made model)",
    "ro_bert_ner": "Romanian BERT NER (ready-made model)",
    "cee_pii": "CEE PII (ready-made model)",
}
LABELS = {
    "PERSON_PATIENT": "Patient name", "PERSON_STAFF": "Doctor / staff name", "PERSON": "Name",
    "CNP": "CNP", "DATE_OF_BIRTH": "Date of birth", "DATE": "Other date", "AGE": "Age",
    "PHONE": "Phone", "EMAIL": "E-mail", "ADDRESS": "Address", "FACILITY": "Hospital / clinic",
    "RECORD_ID": "Record number", "INSURANCE_ID": "Insurance number", "IBAN": "IBAN",
}
SLICES = {
    "no_diacritics": "Typed without diacritics (s instead of ș)",
    "ocr_noise": "Scanned text with OCR mistakes",
    "inflected": "Names in inflected form (lui Popescu)",
    "cnp_split": "CNP split by spaces or dots",
}
KINDS = {
    "missed": "Missed: not found at all",
    "boundary": "Cut wrong: found, but too short or too long",
    "wrong_label": "Wrong type: right text, wrong kind",
    "spurious": "False alarm: marked something that isn't personal data",
}
BAR = "#3b6fd4"  # one series, one hue

st.set_page_config(page_title="AnonimAI benchmark", layout="wide")


def name(system: str) -> str:
    return SYSTEMS.get(system, system)


def bars(df: pd.DataFrame, y: str, x: str, title: str, sort: str = "-x") -> alt.Chart:
    """Horizontal bars, 0-100%, sorted, with a hover tooltip."""
    return alt.Chart(df).mark_bar(color=BAR, cornerRadiusEnd=4, height={"band": 0.7}).encode(
        x=alt.X(f"{x}:Q", title=title, scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format="%", grid=True, gridOpacity=0.3)),
        y=alt.Y(f"{y}:N", sort=sort, title=None, axis=alt.Axis(labelLimit=360)),
        tooltip=[alt.Tooltip(f"{y}:N", title=""), alt.Tooltip(f"{x}:Q", format=".1%")],
    ).properties(height=34 * len(df) + 40)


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


@st.cache_resource
def ensure_model() -> bool:
    """On Streamlit Cloud: download the private ONNX model once, using the
    HF_TOKEN / HF_MODEL secrets. Locally: use models/ner as installed."""
    target = ROOT / "models" / "ner"
    if (target / "model.onnx").exists():
        return True
    try:
        token, repo = st.secrets["HF_TOKEN"], st.secrets["HF_MODEL"]
    except (KeyError, FileNotFoundError, st.errors.StreamlitSecretNotFoundError):
        return False
    from huggingface_hub import snapshot_download

    got = Path(snapshot_download(repo, allow_patterns=["onnx-int8/*"], token=token))
    target.mkdir(parents=True, exist_ok=True)
    for f in (got / "onnx-int8").iterdir():
        shutil.copy(f, target / f.name)
    return True


runs, latency = load()
if not runs:
    st.error("No results/*.json yet. Run `make eval` first.")
    st.stop()

st.title("AnonimAI: how much personal data do we find?")
st.caption("Each system reads the same medical documents. We count how much of the personal "
           "data in them it finds and hides. Missing something is the dangerous mistake: "
           "that data stays readable.")

datasets = sorted({r["dataset"] for r in runs})
with st.sidebar:
    st.header("Settings")
    dataset = st.selectbox("Test documents", datasets)
    view = st.radio("Kinds of data", ["fine", "coarse"], format_func={
        "fine": "13 detailed kinds (patient vs doctor name...)",
        "coarse": "Grouped (any name, any date...)"}.get)
    match = st.radio("Counting", ["partial", "strict"], format_func={
        "partial": "Found = overlaps the right text",
        "strict": "Found = exactly the right characters"}.get)
runs = [r for r in runs if r["dataset"] == dataset]
by_sys = {r["system"]: r for r in runs}

if all(r["synthetic"] for r in runs):
    st.warning(f"**SYNTHETIC** test documents ({dataset}, {runs[0]['n_docs']} documents): "
               "generated by our own code, not real records. Real documents will score lower.")
else:
    st.success(f"**GOLD** test documents ({dataset}): real-style documents labelled by hand.")

if PRODUCT in by_sys:
    r = by_sys[PRODUCT]
    o = r[view]["overall"][match]
    c1, c2, c3 = st.columns(3)
    c1.metric("Personal data found", f"{o['recall']:.1%}",
              help=f"{o['n_gold']} items to find in total")
    c2.metric("Documents with something left readable",
              f"{r['n_leaked_docs']} of {r['n_docs']}", help="leak rate")
    c3.metric("Marks that were really personal data", f"{o['precision']:.1%}",
              help="precision: the rest are false alarms, which only cost a review")
    st.caption(f"Numbers for **{name(PRODUCT)}**.")

tab_lb, tab_lbl, tab_slices, tab_err, tab_demo = st.tabs(
    ["Compare systems", "By kind of data", "Hard cases", "Mistakes", "Try it"])

with tab_lb:
    rows = []
    for r in runs:
        o = r[view]["overall"][match]
        lat = latency.get(r["system"])
        rows.append({"System": name(r["system"]), "Found": o["recall"],
                     "Correct marks": o["precision"],
                     "Docs with a leak": r["leak_rate"],
                     "ms per page (CPU)": lat["ms_per_page"] if lat else None})
    df = pd.DataFrame(rows)
    st.subheader("How much personal data each system finds (higher is better)")
    st.altair_chart(bars(df, "System", "Found", "Share of personal data found"),
                    use_container_width=True)
    st.subheader("Documents where something stayed readable (lower is better)")
    st.caption("The top systems all find about the same share; this is where they differ.")
    st.altair_chart(bars(df, "System", "Docs with a leak", "Share of documents with a leak",
                         sort="x"), use_container_width=True)
    with st.expander("Table"):
        st.dataframe(df.sort_values("Found", ascending=False), hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="percent")
                                    for c in ("Found", "Correct marks", "Docs with a leak")})

with tab_lbl:
    system = st.selectbox("System", [r["system"] for r in runs], format_func=name,
                          index=[r["system"] for r in runs].index(PRODUCT)
                          if PRODUCT in by_sys else 0, key="lbl_sys")
    per = pd.DataFrame([{"Kind": LABELS.get(k, k), "Found": v[match]["recall"],
                         "Items": v[match]["n_gold"]}
                        for k, v in by_sys[system][view]["per_label"].items()
                        if v[match]["n_gold"]])  # no items of that kind -> nothing to find
    st.altair_chart(bars(per, "Kind", "Found", "Share found"), use_container_width=True)
    with st.expander("Table"):
        st.dataframe(per.sort_values("Found"), hide_index=True, width="stretch",
                     column_config={"Found": st.column_config.NumberColumn(format="percent")})

with tab_slices:
    st.caption("Documents made harder on purpose. *Whole documents* counts every item in the "
               "documents of that kind; *just those items* counts only the hard items.")
    tbl = []
    for r in runs:
        for key, s in r.get("slices", {}).items():
            row = {"Hard case": SLICES.get(key, key), "System": name(r["system"]),
                   "Whole documents": s[view][match]["recall"], "Documents": s["n_docs"]}
            if t := s.get("tagged_spans"):
                row["Just those items"] = t[f"coarse_{match}_recall"]
            tbl.append(row)
    sl = pd.DataFrame(tbl)
    pick = st.selectbox("Hard case", list(dict.fromkeys(sl["Hard case"])))
    sub = sl[sl["Hard case"] == pick]
    col = "Just those items" if sub.get("Just those items") is not None \
        and sub["Just those items"].notna().all() else "Whole documents"
    st.altair_chart(bars(sub, "System", col, f"Share found ({col.lower()})"),
                    use_container_width=True)
    with st.expander("Table, all hard cases"):
        st.dataframe(sl, hide_index=True, width="stretch", column_config={
            c: st.column_config.NumberColumn(format="percent")
            for c in ("Whole documents", "Just those items")})

with tab_err:
    c1, c2, c3 = st.columns(3)
    system = c1.selectbox("System", [r["system"] for r in runs], format_func=name,
                          index=[r["system"] for r in runs].index(PRODUCT)
                          if PRODUCT in by_sys else 0, key="err_sys")
    errors = by_sys[system].get("errors", [])
    kinds = c2.multiselect("Mistake", list(KINDS), default=["missed"], format_func=KINDS.get)
    labels = sorted({e["gold_label"] or e["pred_label"] for e in errors})
    label = c3.selectbox("Kind of data", ["(all)", *labels], format_func=lambda k:
                         k if k == "(all)" else LABELS.get(k, k))
    leaked = st.checkbox("Only leaks (the real text is still readable in the output)")
    shown = [e for e in errors if e["kind"] in kinds
             and label in ("(all)", e["gold_label"], e["pred_label"])
             and (e["leaked"] or not leaked)]
    st.caption(f"{len(shown)} of {len(errors)} mistakes. The text in ⟦brackets⟧ is the item.")
    st.dataframe(pd.DataFrame([{
        "Document": e["doc_id"], "Mistake": KINDS[e["kind"]].split(":")[0],
        "Should be": LABELS.get(e["gold_label"], e["gold_label"]),
        "Marked as": LABELS.get(e["pred_label"], e["pred_label"]),
        "In context": f"{e['left']}⟦{e['span']}⟧{e['right']}".replace("\n", " ⏎ ")}
        for e in shown[:500]]), hide_index=True, width="stretch")

with tab_demo:
    has_model = not IN_BROWSER and ensure_model()
    if IN_BROWSER:
        st.info("This online copy runs inside your browser, where the AI model can't run: "
                "**rules only** (CNP, phone, e-mail, IBAN, dates). Names, addresses and "
                "clinics need the model: use the Streamlit Cloud app or `make dashboard`.")
    elif not has_model:
        st.info("No model installed: rules only. `make model HF_MODEL=...`")
    st.caption("Use made-up text only. Never paste real patient data.")
    text = st.text_area("Text", SAMPLE, height=180)
    if text:
        from app.pipeline.detect import detect

        ents = detect(text, {"deterministic": True, "ner": has_model})
        out, i = [], 0
        for e in sorted(ents, key=lambda e: e.start):
            kind = LABELS.get(e.meta.get("ner_label", e.type), e.type)
            out += [html.escape(text[i:e.start]),
                    f"<mark title='{e.engine} {e.confidence}'>{html.escape(text[e.start:e.end])}"
                    f" <small>{kind}</small></mark>"]
            i = e.end
        out.append(html.escape(text[i:]))
        st.markdown("<div style='white-space:pre-wrap'>" + "".join(out) + "</div>",
                    unsafe_allow_html=True)
