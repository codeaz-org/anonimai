"""Benchmark harness: evaluator maths, synthetic generator, Label Studio round trip."""

import json

import pytest

from ml.evaluate import evaluate
from ml.labelstudio.convert import from_ls


def _doc(text, spans, dataset="SYNTHETIC-dev", tags=()):
    return {"id": "d1", "text": text, "meta": {"dataset": dataset, "tags": list(tags)},
            "spans": [{"start": s, "end": e, "label": lab} for s, e, lab in spans]}


TEXT = "Pacient Ion Pop, CNP 1850312400012, tel 0722 314 556."
GOLD = [(8, 15, "PERSON_PATIENT"), (21, 34, "CNP"), (40, 52, "PHONE")]


def test_perfect_prediction():
    r = evaluate([_doc(TEXT, GOLD)], [_doc(TEXT, GOLD)], "x")
    assert r["fine"]["overall"]["strict"]["recall"] == 1.0
    assert r["fine"]["overall"]["strict"]["precision"] == 1.0
    assert r["leak_rate"] == 0.0 and r["synthetic"] is True


def test_strict_vs_partial_and_leak():
    # person cut short (boundary), CNP exact, phone missed
    pred = [(8, 11, "PERSON_PATIENT"), (21, 34, "CNP")]
    r = evaluate([_doc(TEXT, GOLD)], [_doc(TEXT, pred)], "x")
    o = r["fine"]["overall"]
    assert o["strict"]["recall"] == pytest.approx(1 / 3)
    assert o["partial"]["recall"] == pytest.approx(2 / 3)
    assert o["partial"]["precision"] == 1.0
    assert r["leak_rate"] == 1.0  # "Pop" and the phone are visible
    kinds = sorted(e["kind"] for e in r["errors"])
    assert kinds == ["boundary", "missed"]


def test_generic_person_counts_only_in_coarse_view():
    pred = [(8, 15, "PERSON"), (21, 34, "CNP"), (40, 52, "PHONE")]
    r = evaluate([_doc(TEXT, GOLD)], [_doc(TEXT, pred)], "x")
    assert r["fine"]["overall"]["strict"]["recall"] == pytest.approx(2 / 3)
    assert r["coarse"]["overall"]["strict"]["recall"] == 1.0
    assert r["leak_rate"] == 0.0  # wrong label still hides the text


def test_gold_docs_get_auto_slices():
    text = "I-am comunicat lui Andrei Pop rezultatul. CNP 18503\n12400012" + " x" * 100
    gold = [(19, 29, "PERSON_PATIENT"), (46, 60, "CNP")]
    r = evaluate([_doc(text, gold, dataset="GOLD-test")], [_doc(text, [])], "x")
    assert r["synthetic"] is False
    assert r["slices"]["inflected"]["tagged_spans"]["n_spans"] == 1
    assert r["slices"]["cnp_split"]["tagged_spans"]["n_spans"] == 1
    assert r["slices"]["no_diacritics"]["n_docs"] == 1


def test_generator_spans_are_exact_and_tagged():
    pytest.importorskip("faker")
    from app.pipeline.detect import validate_cnp, validate_iban
    from ml.synth.generate import generate

    docs = generate("dev", 60, seed=1, p_nodiac=0.3, p_ocr=0.0)
    labels, tags = set(), set()
    for d in docs:
        assert d["meta"]["dataset"] == "SYNTHETIC-dev"
        for s in d["spans"]:
            val = d["text"][s["start"]:s["end"]]
            assert val == val.strip() and val
            labels.add(s["label"])
            tags.update(s.get("tags", []))
            if s["label"] == "CNP":
                assert validate_cnp("".join(c for c in val if c.isdigit()))
            if s["label"] == "IBAN":
                assert validate_iban(val)
        tags.update(d["meta"]["tags"])
    assert len(labels) == 13
    assert {"inflected", "cnp_split", "no_diacritics"} <= tags


def test_generator_inflection():
    from ml.synth.generate import Doc

    assert Doc._fem_gd("Maria") == "Mariei"
    assert Doc._fem_gd("Ioana") == "Ioanei"
    assert Doc._fem_gd("Anca") == "Ancăi"
    assert Doc._fem_gd("Andreea") == "Andreei"
    assert Doc._fem_gd("Carmen") is None


def test_labelstudio_export_roundtrip(tmp_path):
    export = [{"id": 7, "data": {"text": TEXT, "doc_id": "g1"}, "annotations": [{
        "was_cancelled": False, "updated_at": "2026-01-01",
        "result": [
            {"type": "labels", "value": {"start": 21, "end": 34, "labels": ["CNP"]}},
            {"type": "choices", "value": {"choices": ["ocr_noise"]}},
        ]}]}, {"id": 8, "data": {"text": "nelabelat"}, "annotations": []}]
    p = tmp_path / "export.json"
    p.write_text(json.dumps(export))
    docs = from_ls(p, "GOLD-test")
    assert len(docs) == 1
    assert docs[0]["id"] == "g1" and docs[0]["meta"]["tags"] == ["ocr_noise"]
    assert docs[0]["spans"] == [{"start": 21, "end": 34, "label": "CNP"}]


def test_template_sets_are_disjoint():
    from ml.synth.generate import TEMPLATE_DIRS

    def lines(split):
        return {ln.strip() for p in TEMPLATE_DIRS[split].glob("*.txt")
                for ln in p.read_text(encoding="utf-8").splitlines() if len(ln.strip()) > 25}

    train, val, test = lines("train"), lines("val"), lines("test")
    assert train and val and test
    assert not (train & test) and not (train & val) and not (val & test)


def test_ronec_mapping_filters_non_personal_spans():
    from ml.ronec import convert_row

    names = ["O", "B-PERSON", "I-PERSON", "B-ORG", "I-ORG", "B-DATETIME", "I-DATETIME"]
    tokens = ["El", "și", "Președintele", "Ion", "Iliescu", "au", "vizitat", "Spitalul",
              "Municipal", "pe", "3", "martie", "2004", ",", "în", "vârstă", "de", "70",
              "de", "ani", ",", "nu", "în", "2005", "."]
    tags = [1, 0, 1, 2, 2, 0, 0, 3, 4, 0, 5, 6, 6, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 5, 0]
    space = [True] * len(tokens)
    doc = convert_row({"tokens": tokens, "ner_tags": tags, "space_after": space}, names)
    got = [(doc["text"][s["start"]:s["end"]], s["label"]) for s in doc["spans"]]
    assert got == [("Ion Iliescu", "PERSON_PATIENT"), ("Spitalul Municipal", "FACILITY"),
                   ("3 martie 2004", "DATE"), ("70", "AGE")]


def test_train_bio_roundtrip_and_window_merge():
    np = pytest.importorskip("numpy")
    from app.pipeline.ner import decode, merge_windows
    from ml.labels import BIO_TAGS, TAG2ID
    from ml.train import token_labels

    text = "Pacient Ion Pop, CNP 1850312400012."
    spans = [{"start": 8, "end": 15, "label": "PERSON_PATIENT"},
             {"start": 21, "end": 34, "label": "CNP"}]
    # leading-space offsets like mmBERT's tokenizer; (0, 0) = special token
    offs = [(0, 0), (0, 7), (7, 11), (11, 15), (15, 16), (16, 20), (20, 27), (27, 34), (34, 35)]
    labels = token_labels(offs, spans)
    assert [BIO_TAGS[i] if i >= 0 else None for i in labels] == [
        None, "O", "B-PERSON_PATIENT", "I-PERSON_PATIENT", "O", "O", "B-CNP", "I-CNP", "O"]
    strip = lambda ss: [{k: x[k] for k in ("start", "end", "label")} for x in ss]  # noqa: E731
    assert strip(decode(text, offs[1:], [BIO_TAGS[i] for i in labels[1:]])) == spans

    # two overlapping windows disagree on token (7, 11); the average decides
    one_hot = lambda t, p: np.eye(len(BIO_TAGS))[TAG2ID[t]] * p  # noqa: E731
    w1 = [(0, 0), (0, 7), (7, 11)]
    w2 = [(0, 0), (7, 11), (11, 15)]
    p1 = [one_hot("O", 1), one_hot("O", 1), one_hot("O", 0.4)]
    p2 = [one_hot("O", 1), one_hot("B-PERSON_PATIENT", 0.9), one_hot("I-PERSON_PATIENT", 1)]
    keys, tags, scores = merge_windows([w1, w2], [p1, p2])
    assert keys == [(0, 7), (7, 11), (11, 15)]
    got = decode(text, keys, [BIO_TAGS[i] for i in tags], scores)
    assert strip(got) == [spans[0]] and got[0]["score"] == pytest.approx(0.45)


def test_threshold_hides_a_borderline_token():
    np = pytest.importorskip("numpy")
    from app.pipeline.ner import merge_windows
    from ml.labels import BIO_TAGS, TAG2ID

    p = np.zeros(len(BIO_TAGS))
    p[TAG2ID["O"]], p[TAG2ID["B-PERSON_PATIENT"]], p[TAG2ID["I-PERSON_PATIENT"]] = .6, .25, .15
    o = TAG2ID["O"]
    assert merge_windows([[(0, 5)]], [[p]], None, o)[1] == [o]  # argmax: O wins
    _, tags, _ = merge_windows([[(0, 5)]], [[p]], 0.3, o)  # 40% entity mass >= 0.3
    assert BIO_TAGS[tags[0]] == "B-PERSON_PATIENT"
    assert merge_windows([[(0, 5)]], [[p]], 0.5, o)[1] == [o]


def test_decode_never_overlaps_when_pieces_share_a_character():
    from app.pipeline.ner import decode

    # XLM-R can give a lone "▁" piece and the next piece the same offsets
    spans = decode("Ana 12", [(0, 3), (4, 5), (4, 5), (5, 6)],
                   ["B-PERSON_PATIENT", "B-AGE", "B-DATE", "I-DATE"])
    assert [(s["start"], s["end"], s["label"]) for s in spans] == [
        (0, 3, "PERSON_PATIENT"), (4, 5, "AGE"), (5, 6, "DATE")]


def test_decode_never_overlaps_even_when_offsets_go_back():
    from app.pipeline.ner import decode

    spans = decode("Ion Pop azi", [(0, 7), (4, 7), (2, 3), (8, 11)],
                   ["B-PERSON_PATIENT", "B-PERSON_STAFF", "B-AGE", "B-DATE"])
    assert [(s["start"], s["end"], s["label"]) for s in spans] == [
        (0, 7, "PERSON_PATIENT"), (8, 11, "DATE")]
