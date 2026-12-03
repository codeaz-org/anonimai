"""API v1: jobs, batch, entities, audit, healthz.

Auth: ``X-API-Key`` header mapped to seeded keys (env ANONIMAI_API_KEYS) with
roles operator | admin | auditor. Per-key sliding-window rate limiting.
Every state-changing call is audited. No endpoint ever returns plaintext PII
from the DB; document contents live only on the /data volume.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import re
import time
from collections import defaultdict, deque
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from cryptography.exceptions import InvalidTag
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import PlainTextResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app import __version__, vault
from app.core.audit import record_audit
from app.core.config import ApiKeyDef, get_settings, load_yaml_config
from app.db import get_db
from app.models import AuditEvent, EntityRecord, Job, new_job_id
from app.pipeline.detect import detect
from app.pipeline.extract import SUPPORTED_SUFFIXES
from app.pipeline.tokenize import TokenRegistry, count_by_type, pseudonymize
from app.schemas import (
    AuditEventOut,
    BatchCreate,
    EntitiesOut,
    HealthOut,
    JobCreateText,
    JobDetail,
    JobOut,
    Placeholder,
    PseudonymizeIn,
    PseudonymizeOut,
    RestoreIn,
    RestoreOut,
    TokenInfo,
)
from app.workers.tasks import enqueue_job

logger = logging.getLogger("anonimai.api")
router = APIRouter()

VALID_ROLES = ("operator", "admin", "auditor")


# ---------------------------------------------------------------------------
# Auth + rate limiting
# ---------------------------------------------------------------------------
class AuthContext:
    def __init__(self, name: str, role: str):
        self.name = name
        self.role = role


_RATE_BUCKETS: dict[str, deque[float]] = defaultdict(deque)


def _check_rate_limit(ident: str, limit_per_min: int) -> None:
    now = time.monotonic()
    bucket = _RATE_BUCKETS[ident]
    while bucket and now - bucket[0] > 60.0:
        bucket.popleft()
    if len(bucket) >= limit_per_min:
        raise HTTPException(status_code=429, detail="rate limit exceeded")
    bucket.append(now)


def _match_api_key(presented: str) -> ApiKeyDef | None:
    for keydef in get_settings().api_keys:
        if hmac.compare_digest(keydef.key, presented):
            return keydef
    return None


def get_auth(request: Request) -> AuthContext:
    settings = get_settings()
    presented = request.headers.get("X-API-Key", "")
    client_ip = request.client.host if request.client else "unknown"
    keydef = _match_api_key(presented) if presented else None
    ident = f"key:{keydef.name}" if keydef else f"ip:{client_ip}"
    _check_rate_limit(ident, settings.rate_limit_per_min)
    if keydef is None:
        raise HTTPException(status_code=401, detail="invalid or missing API key")
    if keydef.role not in VALID_ROLES:
        raise HTTPException(status_code=403, detail="invalid role configuration")
    return AuthContext(name=keydef.name, role=keydef.role)


def require_roles(*roles: str) -> Callable[..., AuthContext]:
    def dep(auth: AuthContext = Depends(get_auth)) -> AuthContext:
        if auth.role not in roles:
            raise HTTPException(
                status_code=403, detail=f"role {auth.role!r} not permitted here"
            )
        return auth

    return dep


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _job_out(job: Job) -> JobOut:
    return JobOut(
        id=job.id,
        status=job.status,
        mode=job.mode,
        policy=job.policy,
        namespace=job.namespace,
        source_type=job.source_type,
        source_name=job.source_name,
        risk_score=job.risk_score,
        risk_band=job.risk_band,
        error=job.error,
        created_at=job.created_at,
        finished_at=job.finished_at,
    )


def _validate_policy_mode(policy: str, mode: str) -> None:
    cfg = load_yaml_config()
    if policy not in cfg.get("policies", {}):
        raise HTTPException(
            status_code=400,
            detail=f"unknown policy {policy!r}; available: {sorted(cfg.get('policies', {}))}",
        )
    if mode == "reversible":
        # Vault lands in Phase 2; fail loudly rather than silently degrade.
        raise HTTPException(
            status_code=501, detail="reversible mode requires the vault (Phase 2)"
        )
    if mode != "irreversible":
        raise HTTPException(status_code=400, detail="mode must be reversible|irreversible")


def _create_job_row(
    db: Session,
    *,
    source_path: Path,
    source_name: str,
    source_type: str,
    policy: str,
    mode: str,
    namespace: str,
) -> Job:
    job = Job(
        id=new_job_id(),
        status="queued",
        mode=mode,
        policy=policy,
        namespace=namespace,
        source_type=source_type,
        source_name=source_name[:512],
        source_path=str(source_path),
        original_sha256=hashlib.sha256(source_path.read_bytes()).hexdigest(),
    )
    db.add(job)
    db.commit()
    return job


def _dispatch(job_id: str) -> str:
    """Enqueue to RQ or run inline (fallback when Redis is unavailable)."""
    if enqueue_job(job_id):
        return "queued"
    from app.pipeline.orchestrator import run_job

    try:
        run_job(job_id)
    except Exception:  # noqa: BLE001 - orchestrator already marked the job failed
        pass
    return "done"


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------
@router.get("/healthz", response_model=HealthOut)
def healthz(db: Session = Depends(get_db)):
    db_status = "ok"
    try:
        db.execute(select(1))
    except Exception:  # noqa: BLE001
        db_status = "unavailable"

    redis_status = "unavailable"
    try:
        import redis as redis_lib

        redis_lib.from_url(get_settings().redis_url).ping()
        redis_status = "ok"
    except Exception:  # noqa: BLE001
        pass

    gpu = {"available": False, "device": "cpu"}
    try:
        import torch

        gpu = {
            "available": torch.cuda.is_available(),
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "gpus": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        }
    except ImportError:
        gpu["note"] = "torch not installed (deterministic-only build)"

    models: dict = {}
    ner_dir = Path("./models/ner")
    if ner_dir.exists():
        checksums = {}
        for p in sorted(ner_dir.rglob("*")):
            if p.is_file() and p.stat().st_size < 512 * 1024 * 1024:
                checksums[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
        models["ner"] = {"path": str(ner_dir), "files": checksums} if checksums else {
            "path": str(ner_dir), "files": {}
        }
    else:
        models["ner"] = None

    status = "ok" if db_status == "ok" else "degraded"
    body = HealthOut(
        status=status,
        version=__version__,
        db=db_status,
        redis=redis_status,
        gpu=gpu,
        models=models,
    )
    if status != "ok":
        return Response(content=body.model_dump_json(), media_type="application/json",
                        status_code=503)
    return body


# ---------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------
@router.post("/api/v1/jobs", response_model=JobOut, status_code=201)
async def create_job(request: Request, db: Session = Depends(get_db),
                     auth: AuthContext = Depends(require_roles("operator", "admin"))):
    ctype = request.headers.get("content-type", "")
    text: str | None = None
    upload_bytes: bytes | None = None
    upload_name: str = ""
    mode, policy, namespace = "irreversible", "legal", "default"

    if ctype.startswith("multipart/form-data"):
        form = await request.form()
        upload = form.get("file")
        if upload is not None and hasattr(upload, "read"):
            upload_bytes = await upload.read()
            upload_name = getattr(upload, "filename", "") or "upload"
        raw_text = form.get("text")
        if isinstance(raw_text, str):
            text = raw_text
        for param, target in (("mode", "mode"), ("policy", "policy"),
                              ("namespace", "namespace")):
            val = form.get(param)
            if isinstance(val, str) and val:
                if target == "mode":
                    mode = val
                elif target == "policy":
                    policy = val
                else:
                    namespace = val
    elif ctype.startswith("application/json"):
        payload = JobCreateText(**await request.json())
        text = payload.text
        mode, policy, namespace = payload.mode, payload.policy, payload.namespace
    else:
        raise HTTPException(status_code=415, detail="use multipart/form-data or JSON")

    if not text and upload_bytes is None:
        raise HTTPException(status_code=400, detail="provide 'file' or 'text'")
    _validate_policy_mode(policy, mode)

    settings = get_settings()
    inbox_job_dir = settings.inbox_dir / new_job_id()
    inbox_job_dir.mkdir(parents=True, exist_ok=True)

    if upload_bytes is not None:
        suffix = Path(upload_name).suffix.lower()
        if suffix not in SUPPORTED_SUFFIXES:
            raise HTTPException(
                status_code=400,
                detail=f"unsupported file type {suffix!r}; supported: {sorted(SUPPORTED_SUFFIXES)}",
            )
        source_path = inbox_job_dir / f"source{suffix}"
        source_path.write_bytes(upload_bytes)
        source_type = "file"
    else:
        assert text is not None
        source_path = inbox_job_dir / "source.txt"
        source_path.write_text(text, encoding="utf-8")
        source_type = "text"

    job = _create_job_row(
        db, source_path=source_path, source_name=upload_name or "inline-text",
        source_type=source_type, policy=policy, mode=mode, namespace=namespace,
    )
    record_audit(db, actor=auth.name, role=auth.role, action="job.created",
                 resource=f"job:{job.id}", detail={"policy": policy, "mode": mode})
    dispatch_state = _dispatch(job.id)
    db.refresh(job)
    out = _job_out(job)
    logger.info("job %s accepted (%s)", job.id, dispatch_state)
    return out


@router.get("/api/v1/jobs", response_model=list[JobOut])
def list_jobs(db: Session = Depends(get_db),
              auth: AuthContext = Depends(require_roles("operator", "admin", "auditor"))):
    jobs = db.query(Job).order_by(Job.created_at.desc()).limit(100).all()
    return [_job_out(j) for j in jobs]


@router.get("/api/v1/jobs/{job_id}", response_model=JobDetail)
def get_job(job_id: str, db: Session = Depends(get_db),
            auth: AuthContext = Depends(require_roles("operator", "admin", "auditor"))):
    job = db.get(Job, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    outputs = {}
    for label, path in (("clean_text", job.clean_text_path),
                        ("entities", job.entities_path),
                        ("risk_report", job.risk_report_path)):
        outputs[label] = bool(path) and Path(path).exists()
    return JobDetail(**_job_out(job).model_dump(), entity_counts=job.entity_counts,
                     outputs=outputs)


@router.get("/api/v1/jobs/{job_id}/report")
def get_report(job_id: str, db: Session = Depends(get_db),
               auth: AuthContext = Depends(require_roles("operator", "admin", "auditor"))):
    job = db.get(Job, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    if not job.risk_report_path or not Path(job.risk_report_path).exists():
        raise HTTPException(status_code=404, detail="report not ready")
    return json.loads(Path(job.risk_report_path).read_text(encoding="utf-8"))


@router.get("/api/v1/jobs/{job_id}/result", response_class=PlainTextResponse)
def get_result(job_id: str, db: Session = Depends(get_db),
               auth: AuthContext = Depends(require_roles("operator", "admin", "auditor"))):
    job = db.get(Job, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    if not job.clean_text_path or not Path(job.clean_text_path).exists():
        raise HTTPException(status_code=404, detail="result not ready")
    return Path(job.clean_text_path).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Batch (folder ingestion)
# ---------------------------------------------------------------------------
@router.post("/api/v1/batch", response_model=list[JobOut], status_code=201)
def create_batch(payload: BatchCreate, db: Session = Depends(get_db),
                 auth: AuthContext = Depends(require_roles("operator", "admin"))):
    folder = Path(payload.folder)
    if not folder.is_dir():
        raise HTTPException(status_code=400, detail=f"folder not found: {payload.folder}")
    files = sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
    )[:500]
    if not files:
        raise HTTPException(status_code=400, detail="no supported documents in folder")
    jobs = []
    for path in files:
        job = _create_job_row(
            db, source_path=path, source_name=path.name, source_type="folder",
            policy="legal", mode="irreversible", namespace="default",
        )
        _dispatch(job.id)
        jobs.append(job)
    record_audit(db, actor=auth.name, role=auth.role, action="batch.created",
                 resource=str(folder), detail={"count": len(jobs)})
    for j in jobs:  # inline processing may have finished them via another session
        db.refresh(j)
    return [_job_out(j) for j in jobs]


# ---------------------------------------------------------------------------
# Entities registry (tokens only - no plaintext without unlock, Phase 2)
# ---------------------------------------------------------------------------
@router.get("/api/v1/entities", response_model=EntitiesOut)
def list_entities(namespace: str = "default", db: Session = Depends(get_db),
                  auth: AuthContext = Depends(require_roles("operator", "admin", "auditor"))):
    rows = (
        db.query(EntityRecord.type, EntityRecord.token, func.count(EntityRecord.id))
        .filter(EntityRecord.namespace == namespace)
        .group_by(EntityRecord.type, EntityRecord.token)
        .order_by(EntityRecord.type, EntityRecord.token)
        .all()
    )
    return EntitiesOut(
        namespace=namespace,
        tokens=[TokenInfo(type=t, token=tok, count=c) for t, tok, c in rows],
    )


# ---------------------------------------------------------------------------
# Audit trail
# ---------------------------------------------------------------------------
@router.get("/api/v1/audit", response_model=list[AuditEventOut])
def query_audit(from_ts: str | None = None, to_ts: str | None = None,
                db: Session = Depends(get_db),
                auth: AuthContext = Depends(require_roles("admin", "auditor"))):
    q = db.query(AuditEvent)
    try:
        if from_ts:
            q = q.filter(AuditEvent.ts >= datetime.fromisoformat(from_ts))
        if to_ts:
            q = q.filter(AuditEvent.ts <= datetime.fromisoformat(to_ts))
    except ValueError:
        raise HTTPException(status_code=400, detail="invalid ISO timestamp") from None
    events = q.order_by(AuditEvent.ts.asc()).limit(1000).all()
    return [
        AuditEventOut(
            id=e.id, ts=e.ts, actor=e.actor, role=e.role, action=e.action,
            resource=e.resource, detail=e.detail,
        )
        for e in events
    ]


# ---------------------------------------------------------------------------
# Reversible pseudonymization of inline text (mapping kept in the vault)
# ---------------------------------------------------------------------------
_TOKEN_RE = re.compile(r"\[[A-Z]+_\d{2,}\]")


@router.post("/api/v1/pseudonymize", response_model=PseudonymizeOut)
def pseudonymize_text(body: PseudonymizeIn, db: Session = Depends(get_db),
                      auth: AuthContext = Depends(require_roles("operator", "admin"))):
    """Replace personal data with placeholders; the same value always gets the
    same placeholder. Originals are stored encrypted under ``mapping_id``.
    The input text itself is not stored."""
    cfg = load_yaml_config()
    policy_cfg = cfg.get("policies", {}).get(body.policy)
    if policy_cfg is None:
        raise HTTPException(status_code=400, detail=f"unknown policy {body.policy!r}")
    try:
        vault.encrypt("", "check", "check")
    except vault.VaultUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    entities = detect(body.text, cfg.get("pipeline", {}).get("engines", {}))
    job = Job(id=new_job_id(), status="done", mode="reversible", policy=body.policy,
              source_type="api", source_name="pseudonymize",
              original_sha256=hashlib.sha256(body.text.encode()).hexdigest(),
              finished_at=datetime.now(UTC))
    pseudo = pseudonymize(body.text, entities, policy_cfg.get("actions", {}), TokenRegistry(),
                          job.id)
    first: dict[str, list] = {}  # token -> [first entity, count]
    for a in pseudo.assignments:
        if a.token:
            first.setdefault(a.token, [a.entity, 0])[1] += 1
    job.output_sha256 = hashlib.sha256(pseudo.text.encode()).hexdigest()
    job.entity_counts = count_by_type(pseudo.assignments)
    db.add(job)
    db.flush()
    for token, (entity, _) in first.items():
        db.add(EntityRecord(job_id=job.id, namespace=job.namespace, type=entity.type,
                            token=token, value_encrypted=vault.encrypt(entity.text, job.id, token)))
    db.commit()
    record_audit(db, actor=auth.name, role=auth.role, action="text.pseudonymized",
                 resource=f"mapping:{job.id}", detail={"counts": job.entity_counts})
    return PseudonymizeOut(
        mapping_id=job.id, text=pseudo.text,
        placeholders=[Placeholder(token=t, type=e.type, count=n) for t, (e, n) in first.items()])


@router.post("/api/v1/restore", response_model=RestoreOut)
def restore_text(body: RestoreIn, db: Session = Depends(get_db),
                 auth: AuthContext = Depends(require_roles("operator", "admin"))):
    """Put the original values back into a text that contains placeholders
    from ``/api/v1/pseudonymize`` (e.g. an LLM answer). Every call is audited."""
    job = db.get(Job, body.mapping_id)
    if job is None or job.mode != "reversible" or job.source_type != "api":
        raise HTTPException(status_code=404, detail="unknown mapping_id")
    rows = db.scalars(select(EntityRecord).where(EntityRecord.job_id == job.id)).all()
    try:
        values = {r.token: vault.decrypt(r.value_encrypted, job.id, r.token)
                  for r in rows if r.value_encrypted}
    except vault.VaultUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except InvalidTag as exc:
        raise HTTPException(status_code=500, detail="vault key does not match this mapping") \
            from exc
    restored, unknown = 0, []

    def put_back(m: re.Match) -> str:
        nonlocal restored
        if m.group() in values:
            restored += 1
            return values[m.group()]
        unknown.append(m.group())
        return m.group()

    text = _TOKEN_RE.sub(put_back, body.text)
    record_audit(db, actor=auth.name, role=auth.role, action="text.restored",
                 resource=f"mapping:{job.id}", detail={"restored": restored})
    return RestoreOut(text=text, restored=restored, unknown_tokens=sorted(set(unknown)))


# ---------------------------------------------------------------------------
# Phase-2+ endpoints (explicit stubs)
# ---------------------------------------------------------------------------
@router.post("/api/v1/reidentify")
def reidentify():
    raise HTTPException(
        status_code=501,
        detail="re-identification requires the encrypted vault (Phase 2)",
    )
