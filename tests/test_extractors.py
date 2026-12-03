"""Extractor tests: offset maps must round-trip back to source content."""

from __future__ import annotations

import io
from pathlib import Path

from app.pipeline.extract import (
    _extract_eml,
    _extract_plain,
    extract_document,
    extract_text_payload,
)


def _write(tmp_path: Path, name: str, data: bytes) -> Path:
    p = tmp_path / name
    p.write_bytes(data)
    return p


def test_txt_offsets_roundtrip(tmp_path):
    content = "Prima linie cu CNP 1850312400012.\nA doua linie."
    path = _write(tmp_path, "doc.txt", content.encode("utf-8"))
    doc = extract_document(path)
    assert doc.text == content
    seg = doc.offset_map[0]
    assert (seg.text_start, seg.text_end) == (0, len(content))
    assert doc.text[seg.text_start : seg.text_end] == content


def test_docx_paragraph_offsets(tmp_path):
    from docx import Document

    d = Document()
    d.add_paragraph("Paragraful unu.")
    d.add_paragraph("CNP 1850312400012 in al doilea.")
    buf = io.BytesIO()
    d.save(buf)
    path = _write(tmp_path, "doc.docx", buf.getvalue())

    doc = extract_document(path)
    assert "CNP 1850312400012" in doc.text
    # offset map covers the whole text and refs paragraphs
    assert doc.offset_map[-1].text_end == len(doc.text)
    assert all(r.startswith("paragraph:") for r in
               [s.source_ref for s in doc.offset_map])
    # locate the CNP offset and verify its source ref resolves
    idx = doc.text.index("1850312400012")
    assert doc.ref_for_offset(idx) == "paragraph:1"


def test_eml_headers_and_body_with_offsets(tmp_path):
    raw = (
        b"From: a@example.ro\r\n"
        b"To: b@example.ro\r\n"
        b"Subject: Test\r\n"
        b"MIME-Version: 1.0\r\n"
        b"Content-Type: text/plain; charset=utf-8\r\n"
        b"\r\n"
        b"Corp mesaj cu telefon 0722 314 556.\r\n"
    )
    path = _write(tmp_path, "mail.eml", raw)
    doc = _extract_eml(path)
    assert "Subject: Test" in doc.text
    assert "0722 314 556" in doc.text
    idx = doc.text.index("0722 314 556")
    assert doc.ref_for_offset(idx) is not None


def test_pdf_needs_ocr_flag(tmp_path):
    # A valid PDF with no text layer (blank page) -> needs_ocr True
    from pypdf import PdfWriter

    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    writer.write(buf)
    path = _write(tmp_path, "scan.pdf", buf.getvalue())
    doc = extract_document(path)
    assert doc.source_meta["format"] == "pdf"
    assert doc.source_meta["needs_ocr"] is True


def test_unsupported_suffix_raises(tmp_path):
    path = _write(tmp_path, "doc.exe", b"MZ...")
    try:
        extract_document(path)
        raised = False
    except ValueError:
        raised = True
    assert raised


def test_text_payload_wrapper():
    doc = extract_text_payload("text simplu")
    assert doc.text == "text simplu"
    assert doc.offset_map[0].source_ref == "body"


def test_bom_stripped_from_plain_text(tmp_path):
    path = _write(tmp_path, "bom.txt", "﻿continut".encode())
    doc = _extract_plain(path)
    assert not doc.text.startswith("﻿")
