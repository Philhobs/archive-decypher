import shutil
from pathlib import Path

import fitz  # pymupdf


def _pdf_to_images(pdf_path: Path, output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    with fitz.open(str(pdf_path)) as doc:
        if len(doc) == 0:
            raise ValueError(f"PDF has no pages: {pdf_path}")
        image_paths = []
        for page_num in range(len(doc)):
            page = doc[page_num]
            mat = fitz.Matrix(2, 2)  # 144 DPI — good balance for HTR
            pix = page.get_pixmap(matrix=mat)
            img_path = output_dir / f"page_{page_num + 1:04d}.png"
            pix.save(str(img_path))
            image_paths.append(img_path)
    return image_paths


def _copy_image(image_path: Path, output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    dest = output_dir / image_path.name
    if image_path.resolve() == dest.resolve():
        raise ValueError(f"Input and output paths are identical: {image_path}")
    shutil.copy2(str(image_path), str(dest))
    return [dest]


def ingest(input_path: Path, output_dir: Path) -> list[Path]:
    """Convert input PDF or image to a list of page image paths.

    PDFs are converted to PNG (144 DPI). Images are copied in their
    original format.
    """
    suffix = input_path.suffix.lower()
    if suffix == ".pdf":
        return _pdf_to_images(input_path, output_dir)
    elif suffix in {".jpg", ".jpeg", ".tiff", ".tif", ".png"}:
        return _copy_image(input_path, output_dir)
    else:
        raise ValueError(f"Unsupported file type: {suffix}")
