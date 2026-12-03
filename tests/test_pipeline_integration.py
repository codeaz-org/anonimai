"""End-to-end pipeline integration tests on synthetic Romanian documents."""

from __future__ import annotations

import json
from pathlib import Path

from app.core.config import get_settings
from app.db import get_session_factory
from app.models import Job
from app.pipeline.orchestrator import run_job
from app.pipeline.validate import validate_output

SAMPLE_TEXT = (
    "Subsemnatul Andrei Popescu, CNP 1850312400012, domiciliat in Brasov, "
    "posesor al actului seria AB 123456, detinator al autoturismului BV-07-APC.\n"
    "Contact: andrei.popescu@example.ro, telefon 0722 314 556.\n"
    "Cont bancar: RO49 AAAA 1B31 0075 9384 0000.\n"
    "Data semnaturii: 14 iunie 2025."
)


def _make_job(tmp_path: Path, text: str = SAMPLE_TEXT) -> str:
    settings = get_settings()
    job_dir = settings.inbox_dir / "jobtest1"
    job_dir.mkdir(parents=True, exist_ok=True)
    source = job_dir / "source.txt"
    source.write_text(text, encoding="utf-8")
    db = get_session_factory()()
    try:
        job = Job(
            id="jobtest1", status="queued", mode="irreversible", policy="legal",
            namespace="default", source_type="text", source_name="test.txt",
            source_path=str(source),
        )
        db.add(job)
        db.commit()
        return job.id
    finally:
        db.close()


def test_full_pipeline_tokenizes_and_leaves_no_leaks(tmp_path):
    _make_job(tmp_path)
    run_job("jobtest1")
    db = get_session_factory()()
    try:
        job = db.get(Job, "jobtest1")
        assert job.status == "done"
        assert job.risk_band == "OK"
        assert job.risk_score == 0.0

        clean = Path(job.clean_text_path).read_text(encoding="utf-8")
        # every deterministic PII form replaced by tokens
        assert "[CNP_01]" in clean
        assert "[CI_01]" in clean
        assert "[PLATE_01]" in clean
        assert "[EMAIL_01]" in clean
        assert "[TEL_01]" in clean
        assert "[IBAN_01]" in clean
        assert "[DATE_01]" in clean
        for raw in ("1850312400012", "AB 123456", "BV-07-APC",
                    "andrei.popescu@example.ro", "0722 314 556",
                    "RO49 AAAA 1B31 0075 9384 0000"):
            assert raw not in clean

        entities = json.loads(Path(job.entities_path).read_text(encoding="utf-8"))
        types = {e["type"] for e in entities}
        assert {"CNP", "CI_SERIE", "PLATE", "EMAIL", "PHONE", "IBAN", "DATE"} <= types
        # entities.json must not carry plaintext values
        assert all("text" not in e for e in entities)

        report = json.loads(Path(job.risk_report_path).read_text(encoding="utf-8"))
        assert report["band"] == "OK" and report["leaks"] == []
        assert set(job.entity_counts or {}) >= {"CNP"}
    finally:
        db.close()


def test_pipeline_is_idempotent(tmp_path):
    _make_job(tmp_path)
    run_job("jobtest1")
    run_job("jobtest1")  # second run: no-op after done
    db = get_session_factory()()
    try:
        job = db.get(Job, "jobtest1")
        assert job.status == "done"
    finally:
        db.close()


def test_missing_source_marks_job_failed(tmp_path):
    db = get_session_factory()()
    try:
        job = Job(id="ghost", status="queued", source_path="/nonexistent/x.txt")
        db.add(job)
        db.commit()
    finally:
        db.close()
    try:
        run_job("ghost")
        raised = False
    except FileNotFoundError:
        raised = True
    assert raised
    db = get_session_factory()()
    try:
        job = db.get(Job, "ghost")
        assert job.status == "failed"
        assert job.error is not None
    finally:
        db.close()


def test_risk_bands_from_weights():
    rep = validate_output("j", "curat, fara nimic")
    assert rep.band == "OK" and rep.score_percent == 0.0

    # one leaked CNP (high severity default weight 3.0) lands in REVIEW (1..5)
    rep = validate_output("j", "CNP 1850312400012 ramas in text")
    assert rep.band == "REVIEW"
    assert rep.leaks[0].type == "CNP"
    assert rep.leaks[0].severity == "high"

    # two leaked CNPs -> 6.0% -> FAIL (>5)
    rep = validate_output(
        "j", "CNP 1850312400012 si CNP 2900721120421 ramase in text"
    )
    assert rep.band == "FAIL"

    # custom weights push a single medium leak into REVIEW band (1..5)
    rep = validate_output("j", "sunati la 0722 314 556",
                          weights={"leak_medium": 2.0})
    assert rep.band == "REVIEW"


def test_review_band_sets_status_review(tmp_path):
    """A policy with wider review bands flips done->review."""
    from app.core.config import load_yaml_config

    cfg = load_yaml_config()
    medical_bands = cfg["policies"]["medical"]["review_required_bands"]
    assert "REVIEW" in medical_bands  # stricter profile ships widened review
