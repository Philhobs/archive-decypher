from pathlib import Path
from typing import Callable

from .ingest import ingest
from .segment import segment_page
from .recognize import recognize_page
from .correct import correct_text
from .export import export_docx

_LOW_CONF_THRESHOLD = 0.70


def run_pipeline(
    input_path: Path,
    model_path: Path,
    output_path: Path,
    work_dir: Path,
    progress_callback: Callable[[str], None] = lambda s: None,
    ollama_model: str = "llama3",
) -> Path:
    """Run the full Archive-Decypher pipeline end-to-end."""
    progress_callback("Ingesting...")
    images = ingest(input_path, work_dir / "pages")

    pages_text = []
    for i, img_path in enumerate(images, start=1):
        progress_callback(f"Segmenting page {i}/{len(images)}...")
        seg = segment_page(img_path)

        progress_callback(f"Recognizing page {i}/{len(images)}...")
        records = recognize_page(img_path, seg, model_path)

        raw_text = "\n".join(r["text"] for r in records)

        # Flag pages with average confidence below threshold
        if records:
            avg_conf = sum(
                sum(r["confidences"]) / len(r["confidences"])
                for r in records if r["confidences"]
            ) / len(records)
            if avg_conf < _LOW_CONF_THRESHOLD:
                raw_text = f"[LOW CONFIDENCE — PAGE {i}]\n{raw_text}"

        progress_callback(f"Correcting page {i}/{len(images)}...")
        corrected = correct_text(raw_text, model=ollama_model)
        pages_text.append(corrected)

    progress_callback("Exporting DOCX...")
    return export_docx(pages_text, output_path)
