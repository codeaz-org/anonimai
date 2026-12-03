"""Extract stage - normalized UTF-8 text + character-offset map to source.

Supported formats (Phase 1): .txt/.md/.csv (identity offsets), .docx
(per-paragraph), .pdf (per-page text layer; OCR path arrives Phase 6),
.eml (per-MIME-part).

The offset map is critical: later phases rebuild redacted PDFs/DOCX from it,
so every segment records where its slice of normalized text came from.
"""

from __future__ import annotations

import email
import email.policy
import html
import re
from pathlib import Path

from app.pipeline.types import ExtractedDoc, OffsetSegment

SUPPORTED_SUFFIXES = {".txt", ".md", ".csv", ".eml", ".docx", ".pdf"}

_TAG_BLOCK_RE = re.compile(r"<(script|style)[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
_BR_RE = re.compile(r"<br\s*/?>|</p>|</div>|</li>", re.IGNORECASE)
_TAG_RE = re.compile(r"<[^>]+>")


def _segments_from_parts(parts: list[tuple[str, str]]) -> ExtractedDoc:
    """Build an ExtractedDoc from (source_ref, text) parts joined by '\n'."""
    chunks: list[str] = []
    offset_map: list[OffsetSegment] = []
    pos = 0
    for i, (ref, txt) in enumerate(parts):
        start = pos
        chunks.append(txt)
        pos += len(txt)
        end = pos
        offset_map.append(OffsetSegment(i, ref, start, end))
        if i < len(parts) - 1:
            chunks.append("\n")
            pos += 1
    return ExtractedDoc(text="".join(chunks), offset_map=offset_map)


def _extract_plain(path: Path) -> ExtractedDoc:
    raw = path.read_bytes()
    text = raw.decode("utf-8", errors="replace").lstrip("﻿")
    return ExtractedDoc(
        text=text,
        offset_map=[OffsetSegment(0, "body", 0, len(text))],
        source_meta={"format": path.suffix.lstrip(".").lower()},
    )


def _extract_docx(path: Path) -> ExtractedDoc:
    from docx import Document  # python-docx

    doc = Document(str(path))
    parts = [(f"paragraph:{i}", p.text) for i, p in enumerate(doc.paragraphs)]
    extracted = _segments_from_parts(parts)
    extracted.source_meta = {"format": "docx", "paragraphs": len(parts)}
    return extracted


def _extract_pdf(path: Path, min_chars_per_page: int = 40) -> ExtractedDoc:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    page_texts: list[str] = []
    for page in reader.pages:
        t = page.extract_text() or ""
        page_texts.append(t.strip())

    # Fallback: pdfplumber sometimes recovers text pypdf misses
    if sum(len(t) for t in page_texts) == 0:
        try:
            import pdfplumber

            with pdfplumber.open(str(path)) as pdf:
                page_texts = [
                    (p.extract_text() or "").strip() for p in pdf.pages
                ]
        except Exception:  # noqa: BLE001 - extraction best-effort
            pass

    parts = [(f"page:{i + 1}", t) for i, t in enumerate(page_texts)]
    extracted = _segments_from_parts(parts)
    n_pages = max(len(page_texts), 1)
    avg_chars = sum(len(t) for t in page_texts) / n_pages
    extracted.source_meta = {
        "format": "pdf",
        "pages": len(page_texts),
        "needs_ocr": avg_chars < min_chars_per_page,
    }
    return extracted


def _html_to_text(raw_html: str) -> str:
    txt = _TAG_BLOCK_RE.sub("", raw_html)
    txt = _BR_RE.sub("\n", txt)
    txt = _TAG_RE.sub("", txt)
    return html.unescape(txt)


def _extract_eml(path: Path) -> ExtractedDoc:
    msg = email.message_from_bytes(path.read_bytes(), policy=email.policy.default)

    plain_parts: list[tuple[str, str]] = []
    html_parts: list[tuple[str, str]] = []
    for i, part in enumerate(msg.walk()):
        if part.get_content_maintype() != "text":
            continue  # attachments ignored in Phase 1 (documented limitation)
        payload = part.get_content()
        if not isinstance(payload, str):
            continue
        if part.get_content_subtype() == "plain":
            plain_parts.append((f"part:{i}", payload.strip()))
        elif part.get_content_subtype() == "html":
            html_parts.append((f"part:{i}", _html_to_text(payload).strip()))

    chosen = plain_parts or html_parts
    headers = []
    for hdr in ("From", "To", "Cc", "Subject", "Date"):
        val = msg.get(hdr)
        if val:
            headers.append(f"{hdr}: {val}")
    header_block = "\n".join(headers)

    all_parts = ([("headers", header_block)] if header_block else []) + chosen
    extracted = _segments_from_parts(all_parts)
    extracted.source_meta = {
        "format": "eml",
        "subject": str(msg.get("Subject") or ""),
        "attachments_ignored": True,
    }
    return extracted


def extract_document(path: Path, min_chars_per_page: int = 40) -> ExtractedDoc:
    """Dispatch on file extension. Raises ValueError for unsupported types."""
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(f"Unsupported document type: {suffix!r}")
    if suffix == ".docx":
        return _extract_docx(path)
    if suffix == ".pdf":
        return _extract_pdf(path, min_chars_per_page=min_chars_per_page)
    if suffix == ".eml":
        return _extract_eml(path)
    return _extract_plain(path)


def extract_text_payload(text: str) -> ExtractedDoc:
    """Wrap a raw-text submission (POST /jobs with JSON body) as ExtractedDoc."""
    return ExtractedDoc(
        text=text,
        offset_map=[OffsetSegment(0, "body", 0, len(text))],
        source_meta={"format": "text"},
    )
