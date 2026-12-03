"""Typed results shared by pipeline stages.

Every stage consumes/produces these plain dataclasses so the pipeline stays
composable and testable. Offsets are always character offsets into the
normalized UTF-8 text produced by the Extract stage.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

# --- Entity taxonomy ----------------------------------------------------
# Deterministic (Engine A) types are detected in Phase 1.
# NER/LLM types arrive with Phases 3-4; they are declared now so policies,
# tokens and the DB schema never need a breaking change.
CNP = "CNP"
IBAN = "IBAN"
PHONE = "PHONE"
EMAIL = "EMAIL"
CI_SERIE = "CI_SERIE"
CUI = "CUI"
PLATE = "PLATE"
DATE = "DATE"
PERSON = "PERSON"
ADDRESS = "ADDRESS"
ORG = "ORG"
MEDICAL_CONDITION = "MEDICAL_CONDITION"
JOB_TITLE_EMPLOYER_COMBO = "JOB_TITLE_EMPLOYER_COMBO"
# Medical profile (fine-tuned NER, ml/)
AGE = "AGE"
FACILITY = "FACILITY"
RECORD_ID = "RECORD_ID"
INSURANCE_ID = "INSURANCE_ID"

ALL_TYPES: tuple[str, ...] = (
    CNP, IBAN, PHONE, EMAIL, CI_SERIE, CUI, PLATE, DATE,
    PERSON, ADDRESS, ORG, MEDICAL_CONDITION, JOB_TITLE_EMPLOYER_COMBO,
    AGE, FACILITY, RECORD_ID, INSURANCE_ID,
)

# Token prefix per entity type, e.g. [CNP_01], [PERS_01]
TOKEN_PREFIX: dict[str, str] = {
    CNP: "CNP",
    IBAN: "IBAN",
    PHONE: "TEL",
    EMAIL: "EMAIL",
    CI_SERIE: "CI",
    CUI: "CUI",
    PLATE: "PLATE",
    DATE: "DATE",
    PERSON: "PERS",
    ADDRESS: "ADR",
    ORG: "ORG",
    MEDICAL_CONDITION: "MED",
    JOB_TITLE_EMPLOYER_COMBO: "JOB",
    AGE: "AGE",
    FACILITY: "FAC",
    RECORD_ID: "REC",
    INSURANCE_ID: "INS",
}

# Severity used by the adversarial validation stage for leaked entities.
HIGH_SEVERITY_TYPES = frozenset({CNP, IBAN, CI_SERIE})
MEDIUM_SEVERITY_TYPES = frozenset({PHONE, EMAIL, CUI, DATE, PLATE, PERSON, ADDRESS,
                                   AGE, FACILITY, RECORD_ID, INSURANCE_ID})

ENGINES = ("deterministic", "ner", "llm")
ENGINE_PRECEDENCE = {"deterministic": 3, "ner": 2, "llm": 1}


@dataclass
class Entity:
    """A detected personal-data mention."""

    type: str
    start: int  # char offset into normalized text (inclusive)
    end: int  # exclusive
    text: str
    confidence: float
    engine: str  # deterministic | ner | llm
    meta: dict[str, Any] = field(default_factory=dict)  # e.g. normalized value

    @property
    def width(self) -> int:
        return self.end - self.start


@dataclass
class OffsetSegment:
    """Maps a slice of normalized text back to the source document."""

    segment_id: int
    source_ref: str  # e.g. "page:1" or "paragraph:12" or "body"
    text_start: int
    text_end: int


@dataclass
class ExtractedDoc:
    """Output of the Extract stage."""

    text: str
    offset_map: list[OffsetSegment] = field(default_factory=list)
    source_meta: dict[str, Any] = field(default_factory=dict)  # pages, needs_ocr, mime...

    def ref_for_offset(self, offset: int) -> str | None:
        for seg in self.offset_map:
            if seg.text_start <= offset < seg.text_end:
                return seg.source_ref
        return None


@dataclass
class TokenAssignment:
    """One pseudonymization decision applied to an entity."""

    entity: Entity
    token: str | None  # None when action == keep
    action: str  # tokenize | mask | keep


@dataclass
class PseudonymizedDoc:
    text: str
    assignments: list[TokenAssignment] = field(default_factory=list)
    # mapping token -> original value lives ONLY in-memory (irreversible mode)
    # or in the encrypted vault (reversible mode, Phase 2). Never on disk.


@dataclass
class Leak:
    """A PII pattern found in supposedly-clean output."""

    type: str
    start: int
    end: int
    severity: str  # high | medium


@dataclass
class RiskReport:
    job_id: str
    score_percent: float
    band: str  # OK | REVIEW | FAIL
    leaks: list[Leak] = field(default_factory=list)
    skipped_low_confidence: int = 0
    quasi_identifier_flags: list[str] = field(default_factory=list)
    checks: dict[str, Any] = field(default_factory=dict)
    generated_at: str = field(
        default_factory=lambda: datetime.now(UTC).isoformat()
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "score_percent": round(self.score_percent, 2),
            "band": self.band,
            "leaks": [
                {"type": leak.type, "start": leak.start, "end": leak.end,
                 "severity": leak.severity}
                for leak in self.leaks
            ],
            "skipped_low_confidence": self.skipped_low_confidence,
            "quasi_identifier_flags": self.quasi_identifier_flags,
            "checks": self.checks,
            "generated_at": self.generated_at,
        }
