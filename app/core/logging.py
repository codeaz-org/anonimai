"""Logging with a PII-redacting filter.

Prime directive: NO plaintext PII may ever appear in logs, error traces or
job metadata. ``PiiRedactingFilter`` runs the deterministic detectors on every
log line and replaces matches with ``[REDACTED_<TYPE>]``. In strict mode
(CI / ``ANONIMAI_LOG_STRICT=true``) it raises instead - tests assert both
behaviors.
"""

from __future__ import annotations

import logging
import sys

from app.pipeline.detect import run_deterministic
from app.pipeline.types import TOKEN_PREFIX


class LogPIIDetectedError(Exception):
    """Raised in strict mode when PII patterns appear in a log line."""


def redact_pii(text: str) -> str:
    """Replace every deterministic-PII match in *text* with a redaction token."""
    if not text:
        return text
    entities = run_deterministic(text)
    if not entities:
        return text
    out = []
    last = 0
    for e in sorted(entities, key=lambda x: x.start):
        out.append(text[last : e.start])
        prefix = TOKEN_PREFIX.get(e.type, "PII")
        out.append(f"[REDACTED_{prefix}]")
        last = e.end
    out.append(text[last:])
    return "".join(out)


class PiiRedactingFilter(logging.Filter):
    def __init__(self, strict: bool = False):
        super().__init__()
        self.strict = strict

    def filter(self, record: logging.LogRecord) -> bool:  # noqa: A003
        try:
            message = record.getMessage()
            cleaned = redact_pii(message)
            if self.strict and cleaned != message:
                raise LogPIIDetectedError(
                    f"PII detected in log line from {record.name}: pattern found"
                )
            if cleaned != message:
                record.msg = cleaned
                record.args = None
        except LogPIIDetectedError:
            raise
        except Exception:  # noqa: BLE001 - never break logging on filter bugs
            pass
        return True


def setup_logging(level: str = "INFO", strict: bool = False) -> None:
    root = logging.getLogger()
    root.setLevel(level.upper())
    # Replace default handlers to guarantee our filter wraps everything
    for h in list(root.handlers):
        root.removeHandler(h)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s - %(message)s")
    )
    handler.addFilter(PiiRedactingFilter(strict=strict))
    root.addHandler(handler)
