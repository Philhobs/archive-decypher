import pytest
from pathlib import Path
from docx import Document
from pipeline.export import export_docx


def test_docx_is_created(tmp_path):
    pages = ["Page one text.", "Page two text."]
    out = tmp_path / "output.docx"
    result = export_docx(pages, out)
    assert result == out
    assert out.exists()


def test_docx_contains_all_pages(tmp_path):
    pages = ["First page.", "Second page.", "Third page."]
    out = tmp_path / "output.docx"
    export_docx(pages, out)
    doc = Document(str(out))
    full_text = " ".join(p.text for p in doc.paragraphs)
    for page_text in pages:
        assert page_text in full_text
    for i in range(1, len(pages) + 1):
        assert f"Page {i}" in full_text


def test_low_confidence_marker_preserved(tmp_path):
    pages = ["[LOW CONFIDENCE — PAGE 1]\nSome unclear text."]
    out = tmp_path / "output.docx"
    export_docx(pages, out)
    doc = Document(str(out))
    full_text = " ".join(p.text for p in doc.paragraphs)
    assert "LOW CONFIDENCE" in full_text


def test_empty_pages_list(tmp_path):
    out = tmp_path / "empty.docx"
    result = export_docx([], out)
    assert result.exists()
