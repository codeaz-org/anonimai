"""Engine A - deterministic detection: regex + checksum validators.

Detectors implemented here (Phase 1):
  CNP (official checksum), IBAN (mod-97), RO phone numbers, e-mail,
  CUI/CIF (key 753217532), CI serie+number, vehicle plates, dates in Romanian formats.

The module also provides the engine-merge layer used by Detect stage:
precedence deterministic > ner > llm, overlapping spans unify to the widest.

Design notes:
  * Numeric detectors first collect *candidate* spans (digit/letter runs with
    optional single separators such as space, dot, dash - the way they appear
    in Romanian prose), strip separators, then run strict validators. This
    catches ``185.031.225.478.9`` style CNPs while rejecting anything that
    fails the checksum/calendar rules.
  * Every detector returns Entity objects with absolute char offsets.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import replace
from datetime import date

from app.pipeline.types import (
    AGE,
    CI_SERIE,
    CNP,
    CUI,
    DATE,
    EMAIL,
    ENGINE_PRECEDENCE,
    IBAN,
    PERSON,
    PHONE,
    PLATE,
    Entity,
)

# ---------------------------------------------------------------------------
# CNP - Cod Numeric Personal
# ---------------------------------------------------------------------------
CNP_WEIGHTS = (2, 7, 9, 1, 4, 6, 3, 5, 8, 2, 7, 9)

# Candidate: digit groups separated by a single space/dot/dash or a line break
# (prose and wrapped-line variants). Any contiguous run of groups holding
# exactly 13 digits is then validated, so a neighbouring number ("CNP ... 2 zile")
# no longer hides the CNP.
# OCR often reads digits as look-alike letters (l/I -> 1, O -> 0, S -> 5); a
# group may contain them as long as it also holds a real digit. Substituted
# CNPs still have to pass the full checksum and get a lower confidence.
_OCR_DIGITS = str.maketrans("lIOS", "1105")
_CNP_GROUP = r"[lIOS]*\d[\dlIOS]*"
_CNP_CANDIDATE = re.compile(
    rf"(?<![A-Za-z0-9]){_CNP_GROUP}(?:(?:[ .\-]|[ \t]*\r?\n[ \t]*){_CNP_GROUP})*"
    r"(?![A-Za-z0-9])"
)


def cnp_control_digit(first12: str) -> int:
    """Official checksum: weights 279146358279 over the first 12 digits;
    remainder 10 means control digit 1."""
    s = sum(int(d) * w for d, w in zip(first12, CNP_WEIGHTS, strict=True))
    r = s % 11
    return 1 if r == 10 else r


def _cnp_century(s: int) -> int:
    return {1: 1900, 2: 1900, 3: 1800, 4: 1800, 5: 2000, 6: 2000, 7: 1900, 8: 1900}[s]


def validate_cnp(digits: str) -> bool:
    """Strict CNP validation: S digit, real calendar date, county, checksum."""
    if len(digits) != 13 or not digits.isdigit():
        return False
    s = int(digits[0])
    if s < 1 or s > 8:
        return False
    yy, mm, dd = int(digits[1:3]), int(digits[3:5]), int(digits[5:7])
    year = _cnp_century(s) + yy
    try:
        date(year, mm, dd)
    except ValueError:
        return False
    county = int(digits[7:9])
    # 47/48 = former Bucharest sectors 7 and 8 (still found on older CNPs)
    if not (1 <= county <= 48 or county in (51, 52)):
        return False
    return int(digits[12]) == cnp_control_digit(digits[:12])


def find_cnps(text: str) -> list[Entity]:
    found: list[Entity] = []
    for m in _CNP_CANDIDATE.finditer(text):
        groups = list(re.finditer(_CNP_GROUP, m.group()))
        i = 0
        while i < len(groups):
            digits, j = "", i
            while j < len(groups) and len(digits) < 13:
                digits += groups[j].group().translate(_OCR_DIGITS)
                j += 1
            if len(digits) != 13 or not validate_cnp(digits):
                i += 1
                continue
            start, end = m.start() + groups[i].start(), m.start() + groups[j - 1].end()
            raw = text[start:end]
            found.append(
                Entity(
                    type=CNP,
                    start=start,
                    end=end,
                    text=raw,
                    confidence=(0.85 if re.search("[lIOS]", raw) else
                                0.97 if j - i > 1 else 0.99),
                    engine="deterministic",
                    meta={"normalized": digits},
                )
            )
            i = j
    return found


# ---------------------------------------------------------------------------
# IBAN - mod-97 validation (RO-specific shape + generic)
# ---------------------------------------------------------------------------
_IBAN_CANDIDATE = re.compile(
    r"(?<![A-Za-z0-9])[A-Za-z]{2}\d{2}(?:[ .\-]?[A-Za-z0-9]{4}){2,8}(?![A-Za-z0-9])"
)


def validate_iban(value: str) -> bool:
    """ISO 13616 mod-97 check. Accepts spaced/dotted formatting."""
    v = re.sub(r"[ .\-]", "", value).upper()
    if not (15 <= len(v) <= 34) or not v[:2].isalpha() or not v[2:4].isdigit():
        return False
    rearranged = v[4:] + v[:4]
    num = "".join(str(int(c, 36)) for c in rearranged)  # A=10 .. Z=35, digits pass
    try:
        return int(num) % 97 == 1
    except ValueError:
        return False


def find_ibans(text: str) -> list[Entity]:
    """The candidate regex greedily consumes trailing 4-char groups (it may
    swallow a following word like ``...0000 este``), so each match is trimmed
    group-by-group and revalidated until mod-97 passes or it's too short."""
    found: list[Entity] = []
    claimed: set[tuple[int, int]] = set()
    for m in _IBAN_CANDIDATE.finditer(text):
        candidate = m.group()
        while True:
            normalized = re.sub(r"[ .\-]", "", candidate).upper()
            if len(normalized) < 15:
                break
            if validate_iban(normalized):
                span = (m.start(), m.start() + len(candidate))
                if span not in claimed:
                    claimed.add(span)
                    is_ro = normalized.startswith("RO") and len(normalized) == 24
                    found.append(
                        Entity(
                            type=IBAN,
                            start=span[0],
                            end=span[1],
                            text=candidate,
                            confidence=0.99 if is_ro else 0.95,
                            engine="deterministic",
                            meta={"normalized": normalized},
                        )
                    )
                break
            trimmed = re.sub(r"[ .\-]?[A-Za-z0-9]{4}$", "", candidate)
            if trimmed == candidate:
                break
            candidate = trimmed
    return found


# ---------------------------------------------------------------------------
# Phone numbers (Romania): +40 / 0040 / 0 prefixes, mobile 07xx, landlines
# ---------------------------------------------------------------------------
_SEP = r"[ .\-]"
# Bucharest geographic numbers (021/031) carry 7 subscriber digits; all other
# county areas carry 6. Both shapes are matched explicitly.
_PHONE_PATTERNS = [
    # international mobile: +40/0040 7XX XXX XXX
    re.compile(rf"(?<![\d+])(?:\+40|0040){_SEP}?7\d{{2}}{_SEP}?\d{{3}}{_SEP}?\d{{3}}(?!\d)"),
    # international Bucharest landline: +40/0040 21|31 XXX XXXX
    re.compile(rf"(?<![\d+])(?:\+40|0040){_SEP}?[23]1{_SEP}?\d{{3}}{_SEP}?\d{{4}}(?!\d)"),
    # international county landline: +40/0040 2XX/3XX XXX XXX
    re.compile(rf"(?<![\d+])(?:\+40|0040){_SEP}?[23]\d{{2}}{_SEP}?\d{{3}}{_SEP}?\d{{3}}(?!\d)"),
    # national mobile: 07XX XXX XXX, (07XX) XXX XXX
    re.compile(rf"(?<![\d(])(?:07\d{{2}}|\(07\d{{2}}\)){_SEP}?\d{{3}}{_SEP}?\d{{3}}(?!\d)"),
    # national Bucharest landline: 021/031 XXX XXXX, (021) XXX XXXX
    re.compile(rf"(?<![\d(])(?:0[23]1|\(0[23]1\)){_SEP}?\d{{3}}{_SEP}?\d{{4}}(?!\d)"),
    # national county landline: 02X/03X XXX XXX, (02XX) XXX XXX
    re.compile(rf"(?<![\d(])(?:0[23]\d{{2}}|\(0[23]\d{{2}}\)){_SEP}?\d{{3}}{_SEP}?\d{{3}}(?!\d)"),
]


def _validate_ro_phone(digits: str) -> bool:
    if digits.startswith("00"):  # 0040 international prefix
        digits = digits[2:]
    if digits.startswith("40"):  # +40 international prefix ('+' stripped earlier)
        rest = digits[2:]
        return len(rest) == 9 and rest[0] in "723"
    if digits.startswith("0"):
        return len(digits) == 10 and digits[1] in "723"
    return False


def find_phones(text: str) -> list[Entity]:
    found: list[Entity] = []
    seen: set[tuple[int, int]] = set()
    for pat in _PHONE_PATTERNS:
        for m in pat.finditer(text):
            if (m.start(), m.end()) in seen:
                continue
            digits = re.sub(r"\D", "", m.group())
            if not _validate_ro_phone(digits):
                continue
            seen.add((m.start(), m.end()))
            found.append(
                Entity(
                    type=PHONE,
                    start=m.start(),
                    end=m.end(),
                    text=m.group(),
                    confidence=0.95,
                    engine="deterministic",
                    meta={"normalized": digits},
                )
            )
    return found


# ---------------------------------------------------------------------------
# E-mail
# ---------------------------------------------------------------------------
# The address may be followed by a sentence-ending dot ("... la ion@x.ro.").
_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+\-])[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*"
    r"\.[A-Za-z]{2,}(?![A-Za-z0-9\-]|\.[A-Za-z0-9])"
)


def find_emails(text: str) -> list[Entity]:
    return [
        Entity(
            type=EMAIL,
            start=m.start(),
            end=m.end(),
            text=m.group(),
            confidence=0.95,
            engine="deterministic",
            meta={"normalized": m.group().lower()},
        )
        for m in _EMAIL_RE.finditer(text)
    ]


# ---------------------------------------------------------------------------
# CI serie + number (e.g. AB 123456 / RX045632) - uppercase only
# ---------------------------------------------------------------------------
_CI_RE = re.compile(r"(?<![A-Za-z0-9])[A-Z]{2}[ .\-]?\d{6}(?![A-Za-z0-9])")


def find_ci_series(text: str) -> list[Entity]:
    return [
        Entity(
            type=CI_SERIE,
            start=m.start(),
            end=m.end(),
            text=m.group(),
            confidence=0.95,
            engine="deterministic",
            meta={"normalized": re.sub(r"[ .\-]", "", m.group())},
        )
        for m in _CI_RE.finditer(text)
    ]


# ---------------------------------------------------------------------------
# CUI / CIF - company (or PFA) fiscal code, control key 753217532
# ---------------------------------------------------------------------------
CUI_WEIGHTS = (7, 5, 3, 2, 1, 7, 5, 3, 2)

# Bare 2-10 digit numbers are everywhere, so a CUI needs context: a keyword
# (CUI / CIF / cod fiscal) or the VAT prefix "RO". Span = the code itself.
_CUI_RE = re.compile(
    r"(?:\b(?:CUI|C\.U\.I\.|CIF|C\.I\.F\.|cod(?:ul)? fiscal|"
    r"cod(?:ul)? de identificare fiscal[aă])\s*(?:nr\.?\s*)?[:\-]?\s*"
    r"(?P<kw>(?:RO\s?)?\d{2,10})"
    r"|(?<![A-Za-z0-9])(?P<vat>(?-i:RO)\s?\d{2,10}))(?![A-Za-z0-9])",
    re.IGNORECASE,
)


def validate_cui(digits: str) -> bool:
    """Control digit: weighted sum of the zero-padded body * 10 mod 11 (10 -> 0)."""
    if not (2 <= len(digits) <= 10) or not digits.isdigit():
        return False
    body = digits[:-1].zfill(9)
    c = sum(int(d) * w for d, w in zip(body, CUI_WEIGHTS, strict=True)) * 10 % 11
    return int(digits[-1]) == (0 if c == 10 else c)


def find_cuis(text: str) -> list[Entity]:
    found: list[Entity] = []
    for m in _CUI_RE.finditer(text):
        grp = "kw" if m.group("kw") else "vat"
        digits = re.sub(r"\D", "", m.group(grp))
        if not validate_cui(digits):
            continue
        found.append(
            Entity(type=CUI, start=m.start(grp), end=m.end(grp), text=m.group(grp),
                   confidence=0.95 if grp == "kw" else 0.9, engine="deterministic",
                   meta={"normalized": digits})
        )
    return found


# ---------------------------------------------------------------------------
# Vehicle plates (post-1992 RO format: county code + 2 digits + 3 letters)
# ---------------------------------------------------------------------------
RO_COUNTY_CODES = frozenset(
    """AB AG AR B BC BH BN BR BT BV BZ CJ CL CS CT CV DB DJ GJ GL GR HD HR
       IF IL IS MH MM MS NT OT PH SB SJ SM SV TL TM TR VL VN VS""".split()
)

_PLATE_RE = re.compile(r"(?<![A-Za-z0-9])(B|[A-Z]{2})[ .\-]?\d{2}[ .\-]?[A-Z]{3}(?![A-Za-z0-9])")


def find_plates(text: str) -> list[Entity]:
    found: list[Entity] = []
    for m in _PLATE_RE.finditer(text):
        county = m.group(1)
        if county not in RO_COUNTY_CODES:
            continue
        found.append(
            Entity(
                type=PLATE,
                start=m.start(),
                end=m.end(),
                text=m.group(),
                confidence=0.95,
                engine="deterministic",
                meta={"normalized": re.sub(r"[ .\-]", "", m.group()).upper()},
            )
        )
    return found


# ---------------------------------------------------------------------------
# Dates in Romanian formats (numeric + prose month names)
# ---------------------------------------------------------------------------
_DATE_NUMERIC_RE = re.compile(
    r"(?<!\d)(0?[1-9]|[12]\d|3[01])[./\-](0?[1-9]|1[0-2])[./\-](19\d{2}|20[0-4]\d)(?!\d)"
)

_RO_MONTHS = {
    "ianuarie": 1, "februarie": 2, "martie": 3, "aprilie": 4, "mai": 5,
    "iunie": 6, "iulie": 7, "august": 8, "septembrie": 9, "octombrie": 10,
    "noiembrie": 11, "decembrie": 12,
}
_DATE_PROSE_RE = re.compile(
    r"(?<!\d)\b([0-3]?\d)\s+(" + "|".join(_RO_MONTHS) + r")\s+(\d{4})\b",
    re.IGNORECASE,
)


def _valid_date(y: int, m: int, d: int) -> bool:
    try:
        date(y, m, d)
        return True
    except ValueError:
        return False


def find_dates(text: str) -> list[Entity]:
    found: list[Entity] = []
    for m in _DATE_NUMERIC_RE.finditer(text):
        d_, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if not _valid_date(y, mo, d_):
            continue
        found.append(
            Entity(type=DATE, start=m.start(), end=m.end(), text=m.group(),
                   confidence=0.95, engine="deterministic",
                   meta={"iso": f"{y:04d}-{mo:02d}-{d_:02d}"})
        )
    for m in _DATE_PROSE_RE.finditer(text):
        d_, y = int(m.group(1)), int(m.group(3))
        mo = _RO_MONTHS[m.group(2).lower()]
        if not (1900 <= y <= 2039) or not _valid_date(y, mo, d_):
            continue
        found.append(
            Entity(type=DATE, start=m.start(), end=m.end(), text=m.group(),
                   confidence=0.95, engine="deterministic",
                   meta={"iso": f"{y:04d}-{mo:02d}-{d_:02d}"})
        )
    return found


# ---------------------------------------------------------------------------
# Structure - table columns and labelled fields ("Vârsta: 36", "Medic: Pop I.")
# ---------------------------------------------------------------------------
# A name: 1-4 capitalised words or initials ("MARIN Rica", "Suciu V.", "Calmoi-Abram").
_WORD = r"[A-ZĂÂÎȘŞȚŢ](?:[^\W\d_]|['-])*\.?"  # no digits: "S2021" is a code
_NAME = rf"{_WORD}(?: {_WORD}){{0,3}}"
_LABEL_NAME_RE = re.compile(
    r"(?i:\b(?:pacient(?:ul|a)?|beneficiar(?:ul)?|nume(?:le)?"
    r"(?:[ \t]+(?:și|si|şi)[ \t]+prenume(?:le)?)?|prenume(?:le)?|medic(?:ul)?(?:[ \t]+\w+)?"
    r"|asistent(?:a|ă|ul)?(?:[ \t]+\w+)?|trimis[ \t]+de|[iî]ntocmit|semn[aă]tura|semnat)[ \t]*:"
    r"|\bstimat(?:e|ă|a)[ \t]+coleg(?:e|ă|a)?"  # greeting, and the signature under a closing
    r"|\bcu[ \t]+(?:colegialitate|stim[aă]|respect|considera[tț]ie),?[ \t]*\r?\n[ \t]*)"
    rf"[ \t]*(?i:(?:dr|prof|as)\.[ \t]*)?({_NAME})")
_LABEL_AGE_RE = re.compile(r"(?i:\bv[aâ]rs?t[aă]\b)[ \t]*:?[ \t]*(\d{1,3})\b")
_COLUMNS = {  # header cell (lower case, no diacritics) -> what its column holds
    **dict.fromkeys(("pacient", "pacienta", "nume", "nume si prenume", "nume prenume",
                     "beneficiar", "medic", "medic curant", "asistent",
                     "asistenta", "doctor"), PERSON),
    **dict.fromkeys(("varsta", "varsta (ani)", "ani"), AGE),
}


def _plain(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s.strip().lower())
                   if not unicodedata.combining(c)).strip(" .:")


def find_structured(text: str) -> list[Entity]:
    """Values the layout names: cells under a "Pacient"/"Medic"/"Vârstă" column
    header and words after a "Nume:"/"Beneficiar:"/"Vârsta:" label. Catches
    what a model trained on prose misses in tables and forms."""
    found = [Entity(type=PERSON, start=m.start(1), end=m.end(1), text=m.group(1),
                    confidence=0.8, engine="deterministic")
             for m in _LABEL_NAME_RE.finditer(text)]
    found += [Entity(type=AGE, start=m.start(1), end=m.end(1), text=m.group(1),
                     confidence=0.8, engine="deterministic")
              for m in _LABEL_AGE_RE.finditer(text)]
    columns: dict[int, str] = {}
    pos = 0
    for line in text.splitlines(keepends=True):
        start, pos = pos, pos + len(line)
        if "|" not in line:
            columns = {}  # the table ended
            continue
        cells, a = [], start
        for cell in line.rstrip("\r\n").split("|"):
            cells.append((a, cell))
            a += len(cell) + 1
        header = {i: _COLUMNS[_plain(c)] for i, (_, c) in enumerate(cells) if _plain(c) in _COLUMNS}
        if header:
            columns = header
            continue
        for i, kind in columns.items():
            if i >= len(cells):
                continue
            a, cell = cells[i]
            value = cell.strip()
            a += len(cell) - len(cell.lstrip())
            if (kind == AGE and value.isdigit() and len(value) <= 3) or (
                    kind == PERSON and value[:1].isupper()):
                found.append(Entity(type=kind, start=a, end=a + len(value), text=value,
                                    confidence=0.8, engine="deterministic"))
    return merge_entities([found])


# ---------------------------------------------------------------------------
# Detector registry + merge layer
# ---------------------------------------------------------------------------
DETECTORS = {
    CNP: find_cnps,
    IBAN: find_ibans,
    PHONE: find_phones,
    EMAIL: find_emails,
    CI_SERIE: find_ci_series,
    CUI: find_cuis,
    PLATE: find_plates,
    DATE: find_dates,
    "STRUCTURE": find_structured,  # PERSON + AGE from tables and labelled fields
}


def run_deterministic(text: str) -> list[Entity]:
    """Run every Engine A detector and merge their results."""
    results = [det(text) for det in DETECTORS.values()]
    return merge_entities(results)


def run_ner(text: str) -> list[Entity]:
    """Engine B: fine-tuned ONNX model from models/ner/ (empty if none is installed)."""
    from app.core.config import get_settings
    from app.pipeline.ner import LABEL_TO_TYPE, get_model

    model = get_model(str(get_settings().ner_dir))
    if model is None:
        return []
    return [Entity(type=LABEL_TO_TYPE[s["label"]], start=s["start"], end=s["end"],
                   text=text[s["start"]:s["end"]], confidence=round(s["score"], 3),
                   engine="ner", meta={"ner_label": s["label"]})
            for s in model(text)]


# Patterns that also match ordinary text ("FO 327572" is a record number, not an
# ID card). Where the model marks the same text, the model's label is kept.
WEAK_RULES = frozenset({CI_SERIE, CUI, PLATE})


def subtract_rules(ner: list[Entity], rules: list[Entity]) -> list[Entity]:
    """Rules win on structured IDs. An NER span overlapping a rule span is
    dropped if its type is one the rules detect (CNP, PHONE, DATE, ...);
    otherwise the overlap is cut out and the remaining pieces are kept, so a
    long ADDRESS that contains a phone number still hides the street."""
    out: list[Entity] = []
    for e in ner:
        hits = [r for r in rules if r.start < e.end and e.start < r.end]
        if not hits:
            out.append(e)
            continue
        if e.type in DETECTORS or any(r.type == e.type for r in hits):
            for r in hits:  # same type: the rule's entity is kept, with the model's
                if r.type != e.type:  # finer label (DATE_OF_BIRTH, PERSON_STAFF) ...
                    continue
                if "ner_label" in e.meta:
                    r.meta.setdefault("ner_label", e.meta["ner_label"])
                if e.start < r.start:  # ... and covering both spans
                    r.text, r.start = e.text[:r.start - e.start] + r.text, e.start
                if e.end > r.end:  # (OCR "l6/06/2026": the rule alone sees "6/06/2026")
                    r.text, r.end = r.text + e.text[r.end - e.start:], e.end
            continue
        pieces = [(e.start, e.end)]
        for r in hits:
            pieces = [p for a, b in pieces
                      for p in (((a, b),) if r.end <= a or b <= r.start
                                else ((a, r.start), (r.end, b))) if p[1] > p[0]]
        for a, b in pieces:
            piece = e.text[a - e.start:b - e.start]
            lead = len(piece) - len(piece.lstrip(_PUNCT))
            piece = piece.strip(_PUNCT)
            if len(piece) >= 2:
                out.append(replace(e, start=a + lead, end=a + lead + len(piece), text=piece))
    return out


_PUNCT = " \t\r\n,;:.-()/"


def run_llm_verifier(text: str, spans: list[Entity]) -> list[Entity]:
    """Engine C stub - local LLM verifier, flagged off by default (Phase 4)."""
    return []


def merge_entities(entity_lists: list[list[Entity]]) -> list[Entity]:
    """Merge entities from multiple engines.

    Rules (spec §3): precedence deterministic > NER > LLM; overlapping spans
    unify to the widest span within the winning precedence class.
    """
    flat = [e for lst in entity_lists for e in lst]
    if not flat:
        return []
    flat.sort(key=lambda e: (e.start, -e.end))

    # Group transitively-overlapping entities into clusters
    clusters: list[list[Entity]] = []
    current: list[Entity] = []
    cluster_end = -1
    for e in flat:
        if current and e.start >= cluster_end:
            clusters.append(current)
            current = []
        current.append(e)
        cluster_end = max(cluster_end, e.end)
    if current:
        clusters.append(current)

    merged: list[Entity] = []
    for cluster in clusters:
        cluster.sort(key=lambda e: (-ENGINE_PRECEDENCE.get(e.engine, 0), -e.width))
        chosen: list[Entity] = []
        for e in cluster:
            if not any(e.start < c.end and c.start < e.end for c in chosen):
                chosen.append(e)
        merged.extend(chosen)

    merged.sort(key=lambda e: e.start)
    return merged


def detect(text: str, engines: dict[str, bool] | None = None) -> list[Entity]:
    """Detect stage entrypoint: run enabled engines, merge with precedence."""
    engines = engines or {"deterministic": True, "ner": False, "llm_verifier": False}
    results: list[list[Entity]] = []
    if engines.get("deterministic", True):
        results.append(run_deterministic(text))
    if engines.get("ner", False):
        ner = run_ner(text)
        if results:  # a loose pattern loses to the model's reading of the same text
            results[0] = [r for r in results[0] if r.type not in WEAK_RULES
                          or not any(r.start < e.end and e.start < r.end for e in ner)]
        results.append(subtract_rules(ner, results[0] if results else []))
    base = merge_entities(results)
    if engines.get("llm_verifier", False):
        verified = run_llm_verifier(text, base)
        base = merge_entities([base, verified])
    return base
