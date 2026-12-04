"""Merge-layer precedence + tokenizer consistency/mask/keep tests."""

from __future__ import annotations

from app.pipeline.detect import merge_entities
from app.pipeline.tokenize import (
    TokenRegistry,
    count_by_type,
    normalize_value,
    pseudonymize,
    resolve_identities,
)
from app.pipeline.types import CNP, EMAIL, Entity


def _ent(etype, start, end, text, engine="deterministic", conf=0.95):
    return Entity(type=etype, start=start, end=end, text=text,
                  confidence=conf, engine=engine)


# --- Merge -------------------------------------------------------------------
def test_widest_span_wins_within_same_engine():
    wide = _ent(CNP, 0, 13, "1850312400012")
    narrow = _ent("PHONE", 0, 10, "1850312400")
    merged = merge_entities([[wide], [narrow]])
    assert len(merged) == 1 and merged[0] is wide


def test_precedence_deterministic_over_ner():
    det = _ent(CNP, 0, 13, "1850312400012", engine="deterministic")
    ner = _ent("PERSON", 2, 9, "5031240", engine="ner")
    merged = merge_entities([[ner], [det]])
    assert len(merged) == 1 and merged[0].engine == "deterministic"


def test_non_overlapping_entities_all_kept_sorted():
    a = _ent(EMAIL, 0, 10, "a@b.ro")
    b = _ent(CNP, 20, 33, "1850312400012")
    merged = merge_entities([[a], [b]])
    assert [m.text for m in merged] == ["a@b.ro", "1850312400012"]


def test_chain_overlap_cluster_resolves_to_two_widest():
    # spans: [0,10) and [5,15) overlap -> one cluster; winner is wider (tie -> first)
    e1 = _ent("PHONE", 0, 10, "0123456789")
    e2 = _ent("PHONE", 5, 16, "56789012345")
    merged = merge_entities([[e1, e2]])
    assert len(merged) == 1 and merged[0] is e2


# --- Identity resolution -------------------------------------------------------
def test_resolve_clusters_same_normalized_value():
    e1 = _ent(CNP, 0, 13, "1850312400012")
    e2 = _ent(CNP, 30, 43, "185.031.240.001.2")
    e2.meta["normalized"] = "1850312400012"
    clusters = resolve_identities([e1, e2])
    assert clusters[0] == clusters[1]


def test_normalize_prefers_meta_normalized():
    e = _ent(CNP, 0, 3, "185")
    e.meta["normalized"] = "1850312400012"
    assert normalize_value(e) == "1850312400012"


# --- Tokenizer -------------------------------------------------------------------
def test_same_value_same_token_within_document():
    reg = TokenRegistry()
    actions = {CNP: "tokenize"}
    text = "CNP 1850312400012 si iar 1850312400012."
    ents = [
        _ent(CNP, 4, 17, "1850312400012"),
        _ent(CNP, 26, 39, "1850312400012"),
    ]
    out = pseudonymize(text, ents, actions, reg)
    assert out.text.count("[CNP_01]") == 2
    assert "1850312400012" not in out.text


def test_distinct_values_get_sequential_tokens():
    reg = TokenRegistry()
    actions = {EMAIL: "tokenize"}
    text = "a@x.ro si b@y.ro"
    ents = [_ent(EMAIL, 0, 7, "a@x.ro"), _ent(EMAIL, 12, 19, "b@y.ro")]
    out = pseudonymize(text, ents, actions, reg)
    assert "[EMAIL_01]" in out.text and "[EMAIL_02]" in out.text


def test_mask_action_preserves_length():
    reg = TokenRegistry()
    ent = _ent(CNP, 4, 17, "1850312400012")
    out = pseudonymize("CNP 1850312400012.", [ent], {CNP: "mask"}, reg)
    assert out.text == "CNP *************."
    assert all(a.action == "mask" for a in out.assignments)


def test_keep_action_leaves_text_untouched():
    reg = TokenRegistry()
    ent = _ent(CNP, 4, 17, "1850312400012")
    out = pseudonymize("CNP 1850312400012.", [ent], {CNP: "keep"}, reg)
    assert out.text == "CNP 1850312400012."


def test_multiple_replacements_right_to_left_keep_offsets_valid():
    reg = TokenRegistry()
    actions = {"PHONE": "tokenize", CNP: "tokenize"}
    text = "tel 0722314556 cnp 1850312400012"
    ents = [_ent("PHONE", 4, 14, "0722314556"), _ent(CNP, 19, 32, "1850312400012")]
    out = pseudonymize(text, ents, actions, reg)
    assert out.text == "tel [TEL_01] cnp [CNP_01]"


def test_count_by_type_excludes_keep():
    reg = TokenRegistry()
    kept = _ent("ORG", 0, 3, "SRL")
    tokd = _ent(CNP, 10, 23, "1850312400012")
    out = pseudonymize("SRL are 1850312400012", [kept, tokd],
                       {"ORG": "keep", CNP: "tokenize"}, reg)
    assert count_by_type(out.assignments) == {CNP: 1}


def test_rules_win_over_ner_and_ner_spans_are_trimmed():
    from app.pipeline.detect import run_deterministic, subtract_rules
    from app.pipeline.types import Entity

    t = "Adresa: Str. Lalelelor 5, tel. 0722 314 556, Cluj"
    ner = [Entity("ADDRESS", 8, len(t), t[8:], 0.9, "ner"),
           Entity("PHONE", 29, 43, t[29:43], 0.9, "ner")]
    got = [(e.type, e.text) for e in subtract_rules(ner, run_deterministic(t))]
    assert got == [("ADDRESS", "Str. Lalelelor 5, tel"), ("ADDRESS", "Cluj")]
    for e in subtract_rules(ner, run_deterministic(t)):
        assert t[e.start:e.end] == e.text

    d = "Data nasterii: 15.09.1977"  # rule span wins, model's finer label is kept
    rules = run_deterministic(d)
    ner = [Entity("DATE", 15, 25, d[15:25], 0.9, "ner", {"ner_label": "DATE_OF_BIRTH"})]
    assert subtract_rules(ner, rules) == []
    assert [(r.type, r.meta.get("ner_label")) for r in rules] == [("DATE", "DATE_OF_BIRTH")]

    o = "Data: l6/06/2026"  # OCR noise: the model's wider span is kept, nothing readable
    rules = run_deterministic(o)
    assert subtract_rules([Entity("DATE", 6, 16, o[6:16], 0.9, "ner")], rules) == []
    assert [(r.type, r.text) for r in rules] == [("DATE", "l6/06/2026")]


def test_ner_engine_is_a_noop_without_a_model(monkeypatch, tmp_path):
    from app.core.config import get_settings
    from app.pipeline.detect import run_ner

    monkeypatch.setenv("ANONIMAI_NER_DIR", str(tmp_path))
    get_settings.cache_clear()
    assert run_ner("Pacient Ion Pop") == []


def test_model_label_beats_a_loose_rule(monkeypatch):
    from app.pipeline import detect as d
    from app.pipeline.types import Entity

    t = "Externare - Ionescu Anda, FO 327572"
    assert [e.type for e in d.run_deterministic(t)] == ["CI_SERIE"]  # the loose rule fires
    monkeypatch.setattr(d, "run_ner", lambda text: [
        Entity("RECORD_ID", 29, 35, t[29:35], 0.9, "ner", {"ner_label": "RECORD_ID"})])
    got = [(e.type, e.text) for e in d.detect(t, {"deterministic": True, "ner": True})]
    assert got == [("RECORD_ID", "327572")]


def test_model_and_table_rule_cover_each_other(monkeypatch):
    from app.pipeline import detect as d
    from app.pipeline.types import Entity

    t = "Pacient | Medic\nIon Pop | Suciu Vasile-Ion\n"
    a = t.index("Suciu")  # the model sees only part of the name, the column all of it
    monkeypatch.setattr(d, "run_ner", lambda text: [
        Entity("PERSON", a + 6, a + 16, t[a + 6:a + 16], 0.9, "ner",
               {"ner_label": "PERSON_STAFF"})])
    got = [(e.text, e.meta.get("ner_label"))
           for e in d.detect(t, {"deterministic": True, "ner": True})]
    assert got == [("Ion Pop", None), ("Suciu Vasile-Ion", "PERSON_STAFF")]
