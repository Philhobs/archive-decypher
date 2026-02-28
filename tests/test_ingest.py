import pytest
from pathlib import Path
from PIL import Image
import fitz  # pymupdf
from pipeline.ingest import ingest


@pytest.fixture
def tmp_pdf(tmp_path):
    """Create a minimal single-page PDF for testing."""
    pdf_path = tmp_path / "sample.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Test manuscript text")
    doc.save(str(pdf_path))
    doc.close()
    return pdf_path


@pytest.fixture
def tmp_image(tmp_path):
    """Create a minimal PNG image for testing."""
    img_path = tmp_path / "sample.png"
    Image.new("RGB", (100, 100), color="white").save(str(img_path))
    return img_path


def test_pdf_ingest_returns_image_paths(tmp_pdf, tmp_path):
    output_dir = tmp_path / "pages"
    result = ingest(tmp_pdf, output_dir)
    assert len(result) == 1
    assert result[0].suffix == ".png"
    assert result[0].exists()


def test_image_ingest_copies_file(tmp_image, tmp_path):
    output_dir = tmp_path / "pages"
    result = ingest(tmp_image, output_dir)
    assert len(result) == 1
    assert result[0].exists()
    assert result[0].name == tmp_image.name


def test_unsupported_format_raises(tmp_path):
    bad_file = tmp_path / "file.docx"
    bad_file.touch()
    with pytest.raises(ValueError, match="Unsupported file type"):
        ingest(bad_file, tmp_path / "out")


def test_output_dir_created_if_missing(tmp_pdf, tmp_path):
    output_dir = tmp_path / "deep" / "nested" / "dir"
    ingest(tmp_pdf, output_dir)
    assert output_dir.exists()
