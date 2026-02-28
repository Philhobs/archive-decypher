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


def test_empty_pdf_raises(tmp_path):
    # PyMuPDF refuses to save() a zero-page doc, so write a minimal valid
    # PDF with an empty Pages tree directly as raw bytes.
    pdf_path = tmp_path / "empty.pdf"
    pdf_bytes = (
        b"%PDF-1.4\n"
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
        b"2 0 obj\n<< /Type /Pages /Kids [] /Count 0 >>\nendobj\n"
        b"xref\n0 3\n"
        b"0000000000 65535 f \n"
        b"0000000009 00000 n \n"
        b"0000000058 00000 n \n"
        b"trailer\n<< /Size 3 /Root 1 0 R >>\n"
        b"startxref\n110\n%%EOF\n"
    )
    pdf_path.write_bytes(pdf_bytes)
    with pytest.raises(ValueError, match="no pages"):
        ingest(pdf_path, tmp_path / "out")


def test_same_path_copy_raises(tmp_image, tmp_path):
    # output_dir same as the image's parent — dest would overwrite source
    with pytest.raises(ValueError, match="identical"):
        ingest(tmp_image, tmp_image.parent)


def test_pdf_output_is_valid_image(tmp_pdf, tmp_path):
    from PIL import Image as PILImage
    output_dir = tmp_path / "pages"
    result = ingest(tmp_pdf, output_dir)
    assert len(result) == 1
    img = PILImage.open(result[0])
    img.verify()  # raises if file is corrupt or not a real image
