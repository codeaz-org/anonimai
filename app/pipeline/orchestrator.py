"""Pipeline orchestrator: Ingest -> Extract -> Detect -> Resolve ->
Pseudonymize -> Validate -> Deliver + Audit.

Runs one job end-to-end. Idempotent and resumable: a job stuck in
``processing`` (worker crash) is requeued by the worker's recovery sweep and
re-running this function overwrites the same outputs deterministically.
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

from app.core.config import get_settings, load_yaml_config
from app.core.logging import redact_pii
from app.db import get_session_factory
from app.models import EntityRecord, Job, utcnow
from app.pipeline.detect import detect
from app.pipeline.extract import extract_document
from app.pipeline.tokenize import count_by_type, get_registry, pseudonymize, resolve_identities
from app.pipeline.validate import validate_output

logger = logging.getLogger("anonimai.pipeline")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def run_job(job_id: str) -> None:
    settings = get_settings()
    cfg = load_yaml_config()
    SessionLocal = get_session_factory()
    db = SessionLocal()
    try:
        job = db.get(Job, job_id)
        if job is None:
            logger.error("job %s not found", job_id)
            return
        if job.status == "done":
            return  # idempotent no-op

        job.status = "processing"
        db.commit()

        source_path = Path(job.source_path)
        if source_path.exists():
            extracted = extract_document(
                source_path,
                min_chars_per_page=cfg.get("extract", {})
                .get("pdf", {})
                .get("min_chars_per_page_for_text", 40),
            )
            original_sha = _sha256_bytes(source_path.read_bytes())
        else:
            raise FileNotFoundError(f"source missing for job {job_id}")

        # --- Detect -----------------------------------------------------
        engines = cfg.get("pipeline", {}).get("engines", {})
        entities = detect(extracted.text, engines)

        # --- Resolve (Phase 1: exact normalized-value clustering) --------
        resolve_identities(entities)

        # --- Pseudonymize -------------------------------------------------
        policy_cfg = cfg.get("policies", {}).get(job.policy)
        if policy_cfg is None:
            raise ValueError(f"unknown policy {job.policy!r}")
        actions = policy_cfg.get("actions", {})
        scope = cfg.get("pipeline", {}).get("namespace_scope", "document")
        registry = get_registry(job.namespace, scope)
        pseudo = pseudonymize(extracted.text, entities, actions, registry, job.namespace)

        # --- Validate (adversarial rerun + risk score) --------------------
        vcfg = cfg.get("validate", {})
        report = validate_output(
            job_id=job_id,
            clean_text=pseudo.text,
            weights=vcfg.get("risk_weights"),
            bands=vcfg.get("bands"),
        )

        # --- Deliver -------------------------------------------------------
        out_dir = settings.outbox_dir / job_id
        out_dir.mkdir(parents=True, exist_ok=True)
        clean_path = out_dir / "clean.txt"
        entities_path = out_dir / "entities.json"
        report_path = out_dir / "risk_report.json"

        clean_path.write_text(pseudo.text, encoding="utf-8")
        entities_payload = [
            {
                "type": a.entity.type,
                "start": a.entity.start,
                "end": a.entity.end,
                "token": a.token,
                "action": a.action,
                "confidence": a.entity.confidence,
                "engine": a.entity.engine,
                "source_ref": extracted.ref_for_offset(a.entity.start),
            }
            for a in pseudo.assignments
        ]
        entities_path.write_text(
            json.dumps(entities_payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        report_path.write_text(
            json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )

        # --- Persist metadata (no plaintext PII in DB) ----------------------
        for a in pseudo.assignments:
            if a.action != "tokenize" or a.token is None:
                continue
            db.add(
                EntityRecord(
                    job_id=job_id,
                    namespace=job.namespace,
                    type=a.entity.type,
                    token=a.token,
                )
            )

        counts = count_by_type(pseudo.assignments)
        review_bands = policy_cfg.get("review_required_bands", ["REVIEW"])
        job.status = "review" if report.band in review_bands else "done"
        job.out_dir = str(out_dir)
        job.clean_text_path = str(clean_path)
        job.entities_path = str(entities_path)
        job.risk_report_path = str(report_path)
        job.original_sha256 = original_sha
        job.output_sha256 = _sha256_bytes(pseudo.text.encode("utf-8"))
        job.risk_score = report.score_percent
        job.risk_band = report.band
        job.entity_counts = counts
        job.finished_at = datetime.now(UTC)
        job.error = None
        db.commit()
        logger.info(
            "job %s %s: %d entities, risk %.2f%% (%s)",
            job_id, job.status, len(entities), report.score_percent, report.band,
        )
    except Exception as exc:  # noqa: BLE001 - job-level failure isolation
        db.rollback()
        try:
            job = db.get(Job, job_id)
            if job is not None:
                job.status = "failed"
                # Sanitize: exception text may embed document content.
                job.error = redact_pii(str(exc))[:1000]
                job.finished_at = datetime.now(UTC)
                db.commit()
        except Exception:  # noqa: BLE001
            db.rollback()
        logger.exception("job %s failed", job_id)
        raise
    finally:
        db.close()


def mark_job_failed(job_id: str, reason: str) -> None:
    """Used by the worker when a job cannot even be loaded."""
    db = get_session_factory()()
    try:
        job = db.get(Job, job_id)
        if job is not None and job.status != "done":
            job.status = "failed"
            job.error = redact_pii(reason)[:1000]
            job.updated_at = utcnow()
            db.commit()
    finally:
        db.close()
