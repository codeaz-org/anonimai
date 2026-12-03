"""SQLAlchemy models.

Security notes:
  * No model ever stores plaintext PII. Original documents live only under
    /data/inbox (operator-owned volume); outputs under /data/outbox.
  * ``EntityRecord.value_encrypted`` is reserved for the Phase 2 vault
    (reversible mode). In irreversible mode it stays NULL forever.
  * ``AuditEvent`` reserves prev_hash/row_hash columns for the Phase 2
    verifiable hash chain so no migration is needed later.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from sqlalchemy import JSON, BigInteger, DateTime, Float, ForeignKey, Integer, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db import Base


def utcnow() -> datetime:
    return datetime.now(UTC)


def new_job_id() -> str:
    return uuid.uuid4().hex


class Job(Base):
    __tablename__ = "jobs"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_job_id)
    status: Mapped[str] = mapped_column(String(16), default="queued", index=True)
    # queued | processing | review | done | failed
    mode: Mapped[str] = mapped_column(String(16), default="irreversible")
    policy: Mapped[str] = mapped_column(String(16), default="legal")
    namespace: Mapped[str] = mapped_column(String(64), default="default", index=True)

    source_type: Mapped[str] = mapped_column(String(16), default="text")  # text|file|folder
    source_name: Mapped[str] = mapped_column(String(512), default="")
    source_path: Mapped[str] = mapped_column(String(1024), default="")

    error: Mapped[str | None] = mapped_column(String(2048), nullable=True)

    out_dir: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    clean_text_path: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    entities_path: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    risk_report_path: Mapped[str | None] = mapped_column(String(1024), nullable=True)

    original_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    output_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)

    risk_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    risk_band: Mapped[str | None] = mapped_column(String(8), nullable=True)
    entity_counts: Mapped[dict | None] = mapped_column(JSON, nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )
    finished_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    entities: Mapped[list[EntityRecord]] = relationship(back_populates="job")


class EntityRecord(Base):
    """Token registry row - one per detected mention.

    Plaintext values are NEVER stored here (irreversible mode). Phase 2 adds
    AES-256-GCM encrypted values for reversible namespaces.
    """

    __tablename__ = "entity_records"

    id: Mapped[int] = mapped_column(
        BigInteger().with_variant(Integer(), "sqlite"), primary_key=True, autoincrement=True
    )
    job_id: Mapped[str] = mapped_column(ForeignKey("jobs.id"), index=True)
    namespace: Mapped[str] = mapped_column(String(64), index=True)
    type: Mapped[str] = mapped_column(String(32))
    token: Mapped[str] = mapped_column(String(32))
    value_encrypted: Mapped[bytes | None] = mapped_column(nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    job: Mapped[Job] = relationship(back_populates="entities")


class AuditEvent(Base):
    """Append-only audit trail. Rows are never updated or deleted."""

    __tablename__ = "audit_events"

    id: Mapped[int] = mapped_column(
        BigInteger().with_variant(Integer(), "sqlite"), primary_key=True, autoincrement=True
    )
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    actor: Mapped[str] = mapped_column(String(128))  # api key name
    role: Mapped[str] = mapped_column(String(16))
    action: Mapped[str] = mapped_column(String(64))  # e.g. job.created
    resource: Mapped[str] = mapped_column(String(256))  # e.g. job:<id>
    detail: Mapped[dict | None] = mapped_column(JSON, nullable=True)

    # Hash chain (verifiable via `anonimai audit verify`, implemented Phase 2)
    prev_hash: Mapped[str] = mapped_column(String(64), default="")
    row_hash: Mapped[str] = mapped_column(String(64), default="")
