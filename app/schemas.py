"""Pydantic v2 API schemas."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class JobCreateText(BaseModel):
    text: str = Field(min_length=1, max_length=2_000_000)
    mode: str = "irreversible"  # reversible|irreversible (reversible -> Phase 2)
    policy: str = "legal"
    namespace: str = "default"


class BatchCreate(BaseModel):
    folder: str = Field(min_length=1, max_length=1024)


class JobOut(BaseModel):
    id: str
    status: str
    mode: str
    policy: str
    namespace: str
    source_type: str
    source_name: str
    risk_score: float | None = None
    risk_band: str | None = None
    error: str | None = None
    created_at: datetime
    finished_at: datetime | None = None


class JobDetail(JobOut):
    entity_counts: dict[str, int] | None = None
    outputs: dict[str, bool] = {}


class TokenInfo(BaseModel):
    type: str
    token: str
    count: int


class EntitiesOut(BaseModel):
    namespace: str
    tokens: list[TokenInfo]


class AuditEventOut(BaseModel):
    id: int
    ts: datetime
    actor: str
    role: str
    action: str
    resource: str
    detail: dict | None = None


class HealthOut(BaseModel):
    status: str
    version: str
    db: str
    redis: str
    gpu: dict
    models: dict


class PseudonymizeIn(BaseModel):
    text: str = Field(min_length=1, max_length=2_000_000)
    policy: str = "medical"


class Placeholder(BaseModel):
    token: str
    type: str
    count: int


class PseudonymizeOut(BaseModel):
    mapping_id: str
    text: str
    placeholders: list[Placeholder]


class RestoreIn(BaseModel):
    mapping_id: str = Field(min_length=1, max_length=32)
    text: str = Field(min_length=1, max_length=2_000_000)


class RestoreOut(BaseModel):
    text: str
    restored: int
    unknown_tokens: list[str]
