"""Validate stage - adversarial re-identification attempt (Phase 1 scope).

(a) Rerun every deterministic detector on the pseudonymized output; anything
    found is a leak.
(b) LLM adversarial pass: disabled until Phase 4 (local-only, flagged off).
(c) Residual risk score = weighted sum of leaks (by severity), skipped
    low-confidence spans and quasi-identifier combos. Bands:
    OK < ok_below <= REVIEW < review_below <= FAIL.

Leak records intentionally contain only type + span - never the leaked
plaintext itself.
"""

from __future__ import annotations

from app.pipeline.detect import run_deterministic
from app.pipeline.types import (
    HIGH_SEVERITY_TYPES,
    Leak,
    RiskReport,
)


def validate_output(
    job_id: str,
    clean_text: str,
    weights: dict[str, float] | None = None,
    bands: dict[str, float] | None = None,
    skipped_low_confidence: int = 0,
    quasi_identifier_flags: list[str] | None = None,
) -> RiskReport:
    w = {
        "leak_high": 3.0,
        "leak_medium": 1.0,
        "low_confidence_span": 0.5,
        "quasi_identifier_combo": 1.0,
        **(weights or {}),
    }
    b = {"ok_below": 1.0, "review_below": 5.0, **(bands or {})}

    found = run_deterministic(clean_text)
    leaks = [
        Leak(
            type=e.type,
            start=e.start,
            end=e.end,
            severity="high" if e.type in HIGH_SEVERITY_TYPES else "medium",
        )
        for e in found
    ]

    score = 0.0
    for leak in leaks:
        score += w["leak_high"] if leak.severity == "high" else w["leak_medium"]
    score += skipped_low_confidence * w["low_confidence_span"]
    qi = quasi_identifier_flags or []
    score += len(qi) * w["quasi_identifier_combo"]

    if score < b["ok_below"]:
        band = "OK"
    elif score < b["review_below"]:
        band = "REVIEW"
    else:
        band = "FAIL"

    return RiskReport(
        job_id=job_id,
        score_percent=score,
        band=band,
        leaks=leaks,
        skipped_low_confidence=skipped_low_confidence,
        quasi_identifier_flags=qi,
        checks={
            "deterministic_rerun": {"found": len(leaks)},
            "llm_adversarial": "disabled",  # Phase 4
            "quasi_identifiers": "stub",  # Phase 3
        },
    )
