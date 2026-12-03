"""Append-only audit trail helper.

Every state-changing API call and pipeline transition writes an AuditEvent.
Rows are never updated or deleted. The verifiable hash chain
(sha256(prev_row_hash + row_content)) is computed in Phase 2; the columns are
already reserved so no migration will be needed.
"""

from __future__ import annotations

import json
from typing import Any

from sqlalchemy.orm import Session

from app.models import AuditEvent


def record_audit(
    db: Session,
    *,
    actor: str,
    role: str,
    action: str,
    resource: str,
    detail: dict[str, Any] | None = None,
) -> None:
    """Append one audit row. Never raises into the caller's flow."""
    try:
        # Detail must never carry PII; callers pass ids/counts only.
        safe_detail = json.loads(json.dumps(detail or {}, default=str))
        db.add(
            AuditEvent(
                actor=actor[:128],
                role=role[:16],
                action=action[:64],
                resource=resource[:256],
                detail=safe_detail,
            )
        )
        db.commit()
    except Exception:  # noqa: BLE001 - auditing must not break the request
        db.rollback()
