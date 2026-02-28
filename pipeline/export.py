from pathlib import Path

from docx import Document
from docx.shared import Pt


def export_docx(pages: list[str], output_path: Path) -> Path:
    """Assemble a DOCX from a list of page transcription strings.

    Each page becomes a titled section. Newlines within a page are
    preserved as separate paragraphs.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = Document()
    doc.add_heading("Manuscript Transcription", level=0)

    for i, page_text in enumerate(pages, start=1):
        doc.add_heading(f"Page {i}", level=1)
        for line in page_text.split("\n"):
            p = doc.add_paragraph()
            run = p.add_run(line)
            run.font.size = Pt(11)
        if i < len(pages):
            doc.add_page_break()

    doc.save(str(output_path))
    return output_path
