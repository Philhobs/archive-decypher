import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock
import fitz
from pipeline import run_pipeline


@pytest.fixture
def tmp_pdf(tmp_path):
    pdf_path = tmp_path / "test.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Manuscript text")
    doc.save(str(pdf_path))
    doc.close()
    return pdf_path


def _make_mock_record(text="Sample line", conf=0.95):
    r = MagicMock()
    r.prediction = text
    r.confidences = [conf]
    return r


def test_pipeline_produces_docx(tmp_pdf, tmp_path):
    model_path = tmp_path / "model.mlmodel"
    model_path.touch()
    output_path = tmp_path / "out.docx"

    with patch("pipeline.segment.blla.segment", return_value=MagicMock()), \
         patch("pipeline.recognize.models.load_any", return_value=MagicMock()), \
         patch("pipeline.recognize.rpred.rpred", return_value=[_make_mock_record()]), \
         patch("pipeline.correct.ollama.chat", return_value={"message": {"content": "Corrected."}}):

        result = run_pipeline(
            input_path=tmp_pdf,
            model_path=model_path,
            output_path=output_path,
            work_dir=tmp_path / "work",
        )

    assert result == output_path
    assert output_path.exists()


def test_pipeline_flags_low_confidence_pages(tmp_pdf, tmp_path):
    model_path = tmp_path / "model.mlmodel"
    model_path.touch()
    output_path = tmp_path / "out.docx"

    from docx import Document

    with patch("pipeline.segment.blla.segment", return_value=MagicMock()), \
         patch("pipeline.recognize.models.load_any", return_value=MagicMock()), \
         patch("pipeline.recognize.rpred.rpred", return_value=[_make_mock_record(conf=0.3)]), \
         patch("pipeline.correct.ollama.chat", side_effect=Exception("offline")):

        run_pipeline(
            input_path=tmp_pdf,
            model_path=model_path,
            output_path=output_path,
            work_dir=tmp_path / "work",
        )

    doc = Document(str(output_path))
    full_text = " ".join(p.text for p in doc.paragraphs)
    assert "LOW CONFIDENCE" in full_text


def test_pipeline_calls_progress_callback(tmp_pdf, tmp_path):
    model_path = tmp_path / "model.mlmodel"
    model_path.touch()
    messages = []

    with patch("pipeline.segment.blla.segment", return_value=MagicMock()), \
         patch("pipeline.recognize.models.load_any", return_value=MagicMock()), \
         patch("pipeline.recognize.rpred.rpred", return_value=[_make_mock_record()]), \
         patch("pipeline.correct.ollama.chat", return_value={"message": {"content": "ok"}}):

        run_pipeline(
            input_path=tmp_pdf,
            model_path=model_path,
            output_path=tmp_path / "out.docx",
            work_dir=tmp_path / "work",
            progress_callback=messages.append,
        )

    assert len(messages) > 0
    assert any("Ingesting" in m for m in messages)
    assert any("Exporting" in m for m in messages)
