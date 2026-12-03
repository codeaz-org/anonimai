"""No-PII-in-logs guarantee: redaction filter + strict CI mode."""

from __future__ import annotations

import logging

import pytest

from app.core.logging import (
    LogPIIDetectedError,
    PiiRedactingFilter,
    redact_pii,
    setup_logging,
)

PII_LINE = "procesat document pentru CNP 1850312400012, tel 0722 314 556"


def test_redact_pii_replaces_all_matches():
    cleaned = redact_pii(PII_LINE)
    assert "1850312400012" not in cleaned
    assert "0722 314 556" not in cleaned
    assert "[REDACTED_CNP]" in cleaned
    assert "[REDACTED_TEL]" in cleaned


def test_redact_pii_passthrough_clean_text():
    line = "job abc123 finished with 0 entities"
    assert redact_pii(line) == line


def test_filter_redacts_log_records(caplog):
    logger = logging.getLogger("pii.test.redact")
    logger.handlers = [h for h in logger.handlers]
    filt = PiiRedactingFilter(strict=False)
    record = logging.LogRecord(
        name="pii.test", level=logging.INFO, pathname=__file__, lineno=1,
        msg=PII_LINE, args=None, exc_info=None,
    )
    assert filt.filter(record) is True
    out = record.getMessage()
    assert "1850312400012" not in out
    assert "[REDACTED_CNP]" in out


def test_strict_mode_raises_on_pii():
    filt = PiiRedactingFilter(strict=True)
    record = logging.LogRecord(
        name="pii.test", level=logging.INFO, pathname=__file__, lineno=1,
        msg=PII_LINE, args=None, exc_info=None,
    )
    with pytest.raises(LogPIIDetectedError):
        filt.filter(record)


def test_setup_logging_wires_filter_end_to_end(capsys):
    setup_logging(level="INFO", strict=False)
    logging.getLogger("anonimai.e2e").info("CNP 1850312400012 in log")
    captured = capsys.readouterr().out
    assert "1850312400012" not in captured
    assert "[REDACTED_CNP]" in captured


def test_exception_traceback_sanitized_for_job_error():
    """Job error strings (stored in DB) pass through the redactor."""
    from app.core.logging import redact_pii as rp

    simulated = "ValueError: invalid value '1850312400012' near column 4"
    safe = rp(simulated)[:1000]
    assert "1850312400012" not in safe
