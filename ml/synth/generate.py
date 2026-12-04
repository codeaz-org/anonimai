"""Synthetic Romanian medical documents with exact character spans.

    python -m ml.synth.generate --split dev --n 300 --seed 13 --out data/synthetic/dev.jsonl

Templates are plain text files with slots such as ``{PATIENT}``, random choices
``[[varianta A|varianta B]]`` and patient-gendered words ``<<Pacientul|Pacienta>>``.
Each split reads its own template folder (``templates_train/`` for train,
``templates_val/`` for early stopping, ``templates_test/`` for the dev/test
benchmark), so the model is never fitted or selected on an evaluation layout.

Everything produced here is SYNTHETIC. No real person is described.
"""

from __future__ import annotations

import argparse
import random
import re
import unicodedata
from datetime import date, timedelta
from pathlib import Path

from faker import Faker

from app.pipeline.detect import cnp_control_digit
from ml.io import validate_doc, write_jsonl
from ml.synth import names, noise

HERE = Path(__file__).parent
# Three disjoint template sets: train (fit), val (early stopping), test (benchmark).
TEMPLATE_DIRS = {"train": HERE / "templates_train", "val": HERE / "templates_val",
                 "dev": HERE / "templates_test", "test": HERE / "templates_test"}

# Training sees more noise than the evaluation splits: robustness, not the test mix.
TRAIN_NOISE = {"p_nodiac": 0.25, "p_ocr": 0.25, "p_upper": 0.08}

SLOT = re.compile(r"\{([A-Z0-9_]+)\}")
CHOICE = re.compile(r"\[\[(.*?)\]\]", re.S)
GENDER = re.compile(r"<<(.*?)\|(.*?)>>")  # <<masculine|feminine>> follows the patient's sex

RO_MONTHS = ["ianuarie", "februarie", "martie", "aprilie", "mai", "iunie", "iulie",
             "august", "septembrie", "octombrie", "noiembrie", "decembrie"]
BANKS = ["BTRL", "RNCB", "BRDE", "INGB", "RZBR", "BACX", "CECE", "TREZ", "PIRB", "UGBI"]
COUNTIES = [f"{i:02d}" for i in range(1, 47)] + ["51", "52"]
FACILITY_PATTERNS = [
    "Spitalul Clinic Județean de Urgență {city}", "Spitalul Municipal {city}",
    "Spitalul Orășenesc {city}", "Clinica Medicală {last}", "Centrul Medical {last} Med",
    "Policlinica {city}", "Laboratorul {last} Lab", "Spitalul de Boli Infecțioase {city}",
    "Institutul de Cardiologie {city}", "Cabinetul Medical Individual Dr. {last}",
]
DIAGNOSES = [
    "hipertensiune arterială grad II", "diabet zaharat tip 2", "pneumonie comunitară",
    "fibrilație atrială paroxistică", "insuficiență cardiacă NYHA II", "BPOC stadiul II",
    "litiază biliară", "infecție urinară joasă", "anemie feriprivă", "gastrită cronică",
    "lombosciatică stângă", "hipotiroidie", "boală cronică de rinichi stadiul 3",
    "cardiopatie ischemică", "astm bronșic", "colecistită acută", "AVC ischemic",
]
MEDS = [
    "metformin 1000 mg", "ramipril 5 mg", "bisoprolol 2,5 mg", "atorvastatină 20 mg",
    "omeprazol 20 mg", "amoxicilină 1 g", "paracetamol 500 mg", "levotiroxină 50 µg",
    "furosemid 40 mg", "apixaban 5 mg", "salbutamol spray", "fier 100 mg",
]


# --- values ---------------------------------------------------------------

def _ascii(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.translate(noise.STRIP))
    return "".join(c for c in s if c.isascii())


def make_cnp(rng: random.Random, sex: str, dob: date) -> str:
    s = {("M", 19): 1, ("F", 19): 2, ("M", 20): 5, ("F", 20): 6}[(sex, dob.year // 100)]
    first12 = f"{s}{dob:%y%m%d}{rng.choice(COUNTIES)}{rng.randint(1, 999):03d}"
    return first12 + str(cnp_control_digit(first12))


def make_iban(rng: random.Random) -> str:
    bban = rng.choice(BANKS) + "".join(rng.choice("0123456789") for _ in range(16))
    num = int("".join(str(int(c, 36)) for c in bban + "RO00"))
    return f"RO{98 - num % 97:02d}{bban}"


class Doc:
    """Holds one document's consistent fake identities and renders slots."""

    def __init__(self, rng: random.Random, fake: Faker, split: str):
        self.rng, self.fake, self.split = rng, fake, split
        self.patient = self._person()
        self.staff = [self._person() for _ in range(3)]
        self.others = [self._person() for _ in range(4)]  # other patients in lists
        today = date(2023, 1, 1) + timedelta(days=rng.randint(0, 1400))
        self.dates = [today - timedelta(days=rng.randint(0, 30)) for _ in range(3)]
        self.dates.sort()
        self.dob = date(rng.randint(1932, 2014), rng.randint(1, 12), rng.randint(1, 28))
        self.age = (today - self.dob).days // 365
        self.cnp = make_cnp(rng, self.patient["sex"], self.dob)
        city = fake.city()
        self.facilities = [rng.choice(FACILITY_PATTERNS).format(city=c, last=fake.last_name())
                           for c in (city, fake.city())]
        street = re.sub(r"\s+", " ", fake.street_address())
        street = street.replace("Strada", rng.choice(["Strada", "Str.", "str."]))
        street = street.replace("Bulevardul", rng.choice(["Bulevardul", "Bd.", "B-dul"]))
        self.address = street + rng.choice([f", {city}", f", {city}, jud. {fake.state()}",
                                            f", loc. {city}", ""])
        self.phones = [self._phone(), self._phone()]
        self.iban = make_iban(rng)
        self.email = self._email(self.patient)
        self.record_id = rng.choice([
            f"{rng.randint(100, 99999)}/{today.year}",
            f"FO-{today.year}-{rng.randint(1, 999999):06d}",
            f"P{rng.randint(1, 9999999):07d}", str(rng.randint(10000, 999999))])
        self.insurance_id = "80642" + "".join(rng.choice("0123456789") for _ in range(15))

    def _person(self) -> dict:
        r, sex = self.rng, self.rng.choice("MF")
        pool = names.pools(self.split)[sex]  # the test split uses held-out names only
        first = r.choice(pool)
        if r.random() < 0.12:  # Ana-Maria, Mihai Alexandru
            first += r.choice(["-", " "]) + r.choice(pool)
        return {"sex": sex, "first": first, "last": names.surname(r, self.split)}

    def _phone(self) -> str:
        r = self.rng
        if r.random() < 0.8:
            d = "7" + "".join(r.choice("0123456789") for _ in range(8))
        else:
            d = "21" + "".join(r.choice("0123456789") for _ in range(7))
        fmt = r.choice(["0{a} {b} {c}", "0{a}{b}{c}", "+40 {a} {b} {c}", "0{a}.{b}.{c}",
                        "0040 {a} {b} {c}", "(0{a}) {b} {c}"])
        return fmt.format(a=d[:3], b=d[3:6], c=d[6:])

    def _email(self, p: dict) -> str:
        f, last = _ascii(p["first"]).lower(), _ascii(p["last"]).lower()
        user = self.rng.choice([f"{f}.{last}", f"{last}.{f}{self.rng.randint(1, 99)}",
                                f"{f}_{last}", f"{f[0]}{last}"])
        return f"{user}@{self.rng.choice(['yahoo.com', 'gmail.com', 'example.ro', 'mail.ro'])}"

    # -- name forms ------------------------------------------------------

    def _nom(self, p: dict) -> str:
        f, last = p["first"], p["last"]
        return self.rng.choices([
            f"{f} {last}", f"{last.upper()} {f}", f"{last} {f}", f"{f[0]}. {last}",
            f"{last} {f[0]}.", f"{f} {last}".upper(), f"{f} {last.upper()}",
        ], weights=[50, 13, 13, 7, 4, 7, 6])[0]

    @staticmethod
    def _fem_gd(first: str) -> str | None:
        """Genitive/dative of a feminine first name, or None if not declinable."""
        if "-" in first or not first.endswith("a"):
            return None
        if first.endswith(("ca", "ga")):
            return first[:-1] + "ăi"
        if first.endswith("ea"):
            return first[:-1] + "i"
        return first[:-1] + "ei"

    def _gd(self, p: dict, label: str) -> list:
        """Genitive/dative full name: 'Mariei Pop' or 'lui Andrei Pop'."""
        fem = self._fem_gd(p["first"]) if p["sex"] == "F" else None
        if fem:
            return [(f"{fem} {p['last']}", label, ["inflected"])]
        return [("lui ", None, []), (f"{p['first']} {p['last']}", label, ["inflected"])]

    def _last_gd(self, p: dict, label: str) -> list:
        """Genitive/dative surname: 'Popescului', 'lui Pop', 'doamnei Pop'."""
        if p["sex"] == "F":
            return [("doamnei ", None, []), (p["last"], label, [])]
        if p["last"].endswith("u") and self.rng.random() < 0.6:
            return [(p["last"] + "lui", label, ["inflected"])]
        return [("lui ", None, []), (p["last"], label, ["inflected"])]

    # -- formats ---------------------------------------------------------

    def _date(self, d: date) -> str:
        return self.rng.choice([f"{d:%d.%m.%Y}", f"{d:%d/%m/%Y}", f"{d:%Y-%m-%d}",
                                f"{d.day} {RO_MONTHS[d.month - 1]} {d.year}", f"{d:%d.%m.%Y}"])

    def _cnp(self) -> list:
        c, r = self.cnp, self.rng.random()
        if r < 0.65:
            return [(c, "CNP", [])]
        if r < 0.8:
            cut = self.rng.choice([(1, 7, 9), (4, 8), (3, 6, 9)])
            parts, prev = [], 0
            for i in cut + (13,):
                parts.append(c[prev:i])
                prev = i
            return [(" ".join(parts), "CNP", ["cnp_split"])]
        if r < 0.85:
            return [(".".join(c[i:i + 3] for i in range(0, 13, 3)), "CNP", [])]
        k = self.rng.randint(4, 9)
        return [(c[:k] + "\n" + c[k:], "CNP", ["cnp_split"])]

    def render(self, slot: str) -> list:
        """Return [(text, label|None, span_tags)] for one slot occurrence."""
        P, S = "PERSON_PATIENT", "PERSON_STAFF"
        p, st, r = self.patient, self.staff, self.rng
        simple = {
            "PATIENT": lambda: [(self._nom(p), P, [])],
            "PATIENT_FIRST": lambda: [(p["first"], P, [])],
            "PATIENT_LAST": lambda: [(p["last"], P, [])],
            "PATIENT_GD": lambda: self._gd(p, P),
            "PATIENT_LAST_GD": lambda: self._last_gd(p, P),
            **{f"OTHER{i + 1}": (lambda o=o: [(self._nom(o), P, [])])
               for i, o in enumerate(self.others)},
            "DOCTOR": lambda: [(self._nom(st[0]), S, [])],
            "DOCTOR2": lambda: [(self._nom(st[1]), S, [])],
            "NURSE": lambda: [(self._nom(st[2]), S, [])],
            "DOCTOR_LAST": lambda: [(st[0]["last"], S, [])],
            "DOCTOR_GD": lambda: self._gd(st[0], S),
            "DOCTOR2_GD": lambda: self._gd(st[1], S),
            "CNP": self._cnp,
            "DOB": lambda: [(self._date(self.dob), "DATE_OF_BIRTH", [])],
            "AGE": lambda: [(str(self.age), "AGE", [])],
            "AGE_OTHER": lambda: [(str(r.randint(18, 95)), "AGE", [])],  # another patient
            "DATE1": lambda: [(self._date(self.dates[0]), "DATE", [])],
            "DATE2": lambda: [(self._date(self.dates[1]), "DATE", [])],
            "DATE3": lambda: [(self._date(self.dates[2]), "DATE", [])],
            "PHONE": lambda: [(self.phones[0], "PHONE", [])],
            "PHONE2": lambda: [(self.phones[1], "PHONE", [])],
            "EMAIL": lambda: [(self.email, "EMAIL", [])],
            "ADDRESS": lambda: [(self.address, "ADDRESS", [])],
            "FACILITY": lambda: [(self.facilities[0], "FACILITY", [])],
            "FACILITY2": lambda: [(self.facilities[1], "FACILITY", [])],
            "RECORD_ID": lambda: [(self.record_id, "RECORD_ID", [])],
            "INSURANCE_ID": lambda: [(self.insurance_id, "INSURANCE_ID", [])],
            "IBAN": lambda: [(self.iban if r.random() < 0.5 else
                              " ".join(self.iban[i:i + 4] for i in range(0, 24, 4)), "IBAN", [])],
            "DIAG": lambda: [(r.choice(DIAGNOSES), None, [])],
            "MED": lambda: [(r.choice(MEDS), None, [])],
            "NUM": lambda: [(str(r.randint(2, 30)), None, [])],
        }
        if slot not in simple:
            raise KeyError(f"unknown template slot {{{slot}}}")
        return simple[slot]()


def fill(template: str, d: Doc) -> dict:
    fem = d.patient["sex"] == "F"
    template = GENDER.sub(lambda m: m.group(2 if fem else 1), template)
    template = CHOICE.sub(lambda m: d.rng.choice(m.group(1).split("|")), template)
    text, spans, pos = [], [], 0
    for i, chunk in enumerate(SLOT.split(template)):  # even = literal, odd = slot name
        for piece, label, tags in ([(chunk, None, [])] if i % 2 == 0 else d.render(chunk)):
            if label:
                spans.append({"start": pos, "end": pos + len(piece), "label": label,
                              **({"tags": tags} if tags else {})})
            text.append(piece)
            pos += len(piece)
    return {"text": "".join(text), "spans": spans}


def generate(split: str, n: int, seed: int, p_nodiac=0.2, p_ocr=0.15, p_cedilla=0.1,
             p_upper=0.05) -> list:
    rng = random.Random(seed)
    fake = Faker("ro_RO")
    fake.seed_instance(seed)
    templates = sorted(TEMPLATE_DIRS[split].glob("*.txt"))
    if not templates:
        raise SystemExit(f"no templates in {TEMPLATE_DIRS[split]}")
    docs = []
    for i in range(n):
        tpl = templates[i % len(templates)]
        doc = fill(unicodedata.normalize("NFC", tpl.read_text(encoding="utf-8")),
                   Doc(rng, fake, split))
        tags = []
        if rng.random() < p_upper:  # all-caps forms
            doc = noise.transform(doc, str.upper)
        if rng.random() < p_cedilla:
            doc = noise.to_cedilla(doc)
        if rng.random() < p_nodiac:
            doc = noise.strip_diacritics(doc)
            tags.append("no_diacritics")
        if rng.random() < p_ocr:
            doc = noise.ocr_noise(doc, rng)
            tags.append("ocr_noise")
        doc = {"id": f"{split}-{i:05d}", **doc,
               "meta": {"dataset": f"SYNTHETIC-{split}", "template": tpl.stem, "tags": tags}}
        validate_doc(doc)
        docs.append(doc)
    return docs


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate SYNTHETIC labelled medical documents")
    ap.add_argument("--split", choices=list(TEMPLATE_DIRS), required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    docs = generate(a.split, a.n, a.seed, **TRAIN_NOISE if a.split == "train" else {})
    write_jsonl(a.out, docs)
    print(f"wrote {len(docs)} SYNTHETIC-{a.split} docs -> {a.out}")


if __name__ == "__main__":
    main()
