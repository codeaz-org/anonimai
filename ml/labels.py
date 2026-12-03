"""The 13 entity labels of the detection core and their BIO tags."""

LABELS: tuple[str, ...] = (
    "PERSON_PATIENT", "PERSON_STAFF", "CNP", "DATE_OF_BIRTH", "DATE", "AGE", "PHONE",
    "EMAIL", "ADDRESS", "FACILITY", "RECORD_ID", "INSURANCE_ID", "IBAN",
)

# Baselines that cannot tell patient from staff predict the generic "PERSON".
# The evaluator scores them on the fine labels (where PERSON is always a label
# error) and on the coarse view below (where it is not).
GENERIC_LABELS = ("PERSON",)
COARSE = {"PERSON_PATIENT": "PERSON", "PERSON_STAFF": "PERSON", "DATE_OF_BIRTH": "DATE"}

BIO_TAGS: tuple[str, ...] = ("O",) + tuple(f"{p}-{lab}" for lab in LABELS for p in "BI")
TAG2ID = {t: i for i, t in enumerate(BIO_TAGS)}


def coarse(label: str) -> str:
    return COARSE.get(label, label)
