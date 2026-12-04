"""Engine A tests for IBAN, phone, e-mail, CI serie, plates and dates."""

from __future__ import annotations

from helpers import make_iban

from app.pipeline.detect import (
    CUI_WEIGHTS,
    find_ci_series,
    find_cuis,
    find_dates,
    find_emails,
    find_ibans,
    find_phones,
    find_plates,
    validate_cui,
    validate_iban,
)


# --- IBAN -------------------------------------------------------------------
def test_valid_ro_iban_with_and_without_spaces():
    iban = make_iban()  # RO49AAAA1B31007593840000
    assert validate_iban(iban)
    spaced = " ".join([iban[i : i + 4] for i in range(0, len(iban), 4)])
    hits = find_ibans(f"contul {spaced} este activ")
    assert len(hits) == 1
    assert hits[0].meta["normalized"] == iban


def test_invalid_iban_checksum_rejected():
    good = make_iban()
    bad = good[:3] + ("0" if good[3] != "0" else "1") + good[4:]
    assert not validate_iban(bad)
    assert find_ibans(f"cont {bad}") == []


def test_wrong_length_rejected():
    assert not validate_iban("RO49AAAA1B310075938400")  # truncated


def test_lowercase_iban_normalized():
    iban = make_iban().lower()
    hits = find_ibans(f"cont {iban}")
    assert len(hits) == 1
    assert hits[0].meta["normalized"] == iban.upper()


# --- Phone -------------------------------------------------------------------
def test_phone_formats_detected():
    cases = [
        "0722 314 556",
        "0722.314.556",
        "0722-314-556",
        "0722314556",
        "+40 722 314 556",
        "+40722314556",
        "0040 722 314 556",
        "021 123 4567",       # Bucharest landline (7 digits)
        "0251 123 456",       # county landline (6 digits)
        "+40 251 123 456",
        "0040211234567",
        "(0722) 314 556",     # bracketed prefix
        "(021) 123 4567",
    ]
    for case in cases:
        hits = find_phones(f"sunati la {case} azi")
        assert len(hits) == 1, f"missed phone format: {case}"
        assert hits[0].type == "PHONE"


def test_non_phones_not_flagged():
    for case in ["112", "12345", "03.03.1985", "1850312400012", "abcd"]:
        assert find_phones(f"text {case} text") == [], f"false positive: {case}"


# --- E-mail -------------------------------------------------------------------
def test_email_detection():
    hits = find_emails("scrieti la contact@exemplu-srl.ro sau la a.b+c@sub.domeniu.ro")
    assert [h.text for h in hits] == [
        "contact@exemplu-srl.ro",
        "a.b+c@sub.domeniu.ro",
    ]


def test_email_before_sentence_end():
    hits = find_emails("Rezultatele vor fi trimise la ion.pop@spital.ro. Multumim.")
    assert [h.text for h in hits] == ["ion.pop@spital.ro"]


def test_email_no_false_positive_in_urls():
    assert find_emails("vezi https://exemplu.ro/pagina") == []


# --- CI serie -------------------------------------------------------------------
def test_ci_serie_formats():
    for case in ["AB 123456", "AB123456", "RX045632", "CT-456789"]:
        hits = find_ci_series(f"seria {case} valabila")
        assert len(hits) == 1, f"missed CI format: {case}"


def test_ci_serie_negative():
    assert find_ci_series("cod AB 12345") == []          # 5 digits
    assert find_ci_series("cod ab123456") == []          # lowercase rejected
    assert find_ci_series("ID: X1234567890123") == []    # embedded digits


# --- Plates -------------------------------------------------------------------
def test_plate_formats():
    for case in ["BV-07-APC", "B 01 ABC", "TM14IRP", "IS-25-MYZ"]:
        hits = find_plates(f"autoturismul {case} circula")
        assert len(hits) == 1, f"missed plate: {case}"


def test_plate_invalid_county_rejected():
    assert find_plates("masina XX-01-ABC nu exista") == []


# --- Dates -------------------------------------------------------------------
def test_numeric_dates():
    for case in ["03.03.1985", "14/06/2025", "20.06.2025", "1.2.2024"]:
        hits = find_dates(f"la data de {case} s-a semnat")
        assert len(hits) == 1, f"missed date: {case}"


def test_prose_dates_with_month_names():
    for case in [
        "3 martie 1985",
        "31 decembrie 2026",
        "15 Septembrie 2001",
        "1 ianuarie 2024",
    ]:
        hits = find_dates(f"in data de {case} evenimentul")
        assert len(hits) == 1, f"missed prose date: {case}"


def test_impossible_dates_rejected():
    assert find_dates("data 31.02.2020 nu exista") == []
    assert find_dates("data 32.01.2020 nu exista") == []
    assert find_dates("data 13.13.2020 nu exista") == []
    assert find_dates("in data de 32 martie 2020 nimic") == []


def test_us_style_month_first_not_matched_as_day():
    # 05.13.1985 has month=13 -> invalid under dd.mm.yyyy assumption
    assert find_dates("on 05.13.1985 nothing") == []


# --- CUI / CIF ----------------------------------------------------------------
def _make_cui(body: str) -> str:
    c = sum(int(d) * w for d, w in zip(body.zfill(9), CUI_WEIGHTS, strict=True)) * 10 % 11
    return body + str(0 if c == 10 else c)


def test_cui_checksum():
    cui = _make_cui("1854729")
    assert validate_cui(cui)
    assert not validate_cui(cui[:-1] + str((int(cui[-1]) + 1) % 10))
    assert not validate_cui("1")                 # too short
    assert not validate_cui("12345678901")       # too long


def test_cui_needs_context():
    cui = _make_cui("1854729")
    for text in (f"SC Exemplu SRL, CUI: {cui}", f"CIF {cui}", f"cod fiscal nr. {cui}",
                 f"C.U.I. RO {cui}", f"cod TVA RO{cui}"):
        hits = find_cuis(text)
        assert len(hits) == 1, text
        assert hits[0].meta["normalized"] == cui
    assert find_cuis(f"factura {cui} din martie") == []       # bare number: no context
    assert find_cuis(f"ro {cui}") == []                       # VAT prefix is uppercase only


def test_cui_invalid_checksum_rejected():
    cui = _make_cui("1854729")
    assert find_cuis(f"CUI {cui[:-1]}{(int(cui[-1]) + 1) % 10}") == []


# --- Structure: table columns + labelled fields -----------------------------
def test_table_columns_hide_names_and_ages():
    from app.pipeline.detect import find_structured

    t = ("Salon | Pacient | Vârstă | Diagnostic | Medic\n"
         "1 | MARIN Rica | 63 | AVC ischemic | Suciu V.\n"
         "5 | Ion Pop | - | în observație | -\n"
         "Total: 2 pacienți | internați | azi\n")
    got = [(e.type, e.text) for e in find_structured(t)]
    assert got == [("PERSON", "MARIN Rica"), ("AGE", "63"), ("PERSON", "Suciu V."),
                   ("PERSON", "Ion Pop")]


def test_labelled_fields_hide_their_value():
    from app.pipeline.detect import find_structured

    t = ("NUME: POPA  PRENUME: Adi  VÂRSTA: 36\nBeneficiar: Putifar A.\n"
         "Medic trimițător: Suciu V.\n\nStimate coleg RIBBENTROP Arian,\n"
         "Pacient: prezintă dureri. Vârsta biologică normală.\n"
         "Trimis de: Dr. Ababei A.\nCu colegialitate,\nPOMPILIA BEBILĂ")
    got = [(e.type, e.text) for e in find_structured(t)]
    assert got == [("PERSON", "POPA"), ("PERSON", "Adi"), ("AGE", "36"),
                   ("PERSON", "Putifar A."), ("PERSON", "Suciu V."),
                   ("PERSON", "RIBBENTROP Arian"), ("PERSON", "Ababei A."),
                   ("PERSON", "POMPILIA BEBILĂ")]
    for e in find_structured(t):
        assert t[e.start:e.end] == e.text
