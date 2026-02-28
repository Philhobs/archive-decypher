# Archive-Decypher

Transcribe historical manuscripts (PDFs or images) to editable DOCX files using Kraken HTR and Ollama post-correction.

## What it does

1. Upload a PDF or image of a historical manuscript
2. Select the script type (Medieval Latin, Early Modern, German Kurrent, General)
3. Download a clean DOCX transcription

Supported scripts: Latin, French, German — 11th through 20th century.

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Install and start Ollama

Download from https://ollama.com, then:

```bash
ollama pull llama3
ollama serve  # keep running in a separate terminal
```

### 3. Download Kraken models

```bash
python scripts/download_models.py
```

Follow the printed instructions to browse and download models for your target script type. Save each model to the `models/` directory.

### 4. Run the app

```bash
python app.py
```

Open http://localhost:7860 in your browser.

## Run tests

```bash
pytest -v
```

## Supported inputs

| Format | Notes |
|---|---|
| PDF | Multi-page, converted to PNG at 144 DPI per page |
| JPG / JPEG | Copied as-is |
| PNG | Copied as-is |
| TIFF / TIF | Copied as-is |

## Output

DOCX file with:
- `Manuscript Transcription` heading
- `Page N` section headings with page breaks
- `[LOW CONFIDENCE — PAGE N]` markers on pages where Kraken confidence < 70%
- Raw Kraken text if Ollama is unavailable (fallback is automatic)

## Script types

| Option | Century | Scripts |
|---|---|---|
| Medieval Latin | 11th–14th c. | Gothic, Caroline minuscule |
| Early Modern European | 15th–17th c. | Humanistic, mixed |
| German Kurrent/Fraktur | 18th–19th c. | Kurrent, Fraktur, Sütterlin |
| General Handwriting | 19th–20th c. | Mixed cursive |

## Project structure

```
archive-decypher/
├── app.py                  # Gradio UI + FastAPI server
├── pipeline/
│   ├── __init__.py         # run_pipeline() orchestrator
│   ├── ingest.py           # PDF/image → PNG pages
│   ├── segment.py          # Kraken baseline layout analysis
│   ├── recognize.py        # Kraken HTR inference
│   ├── correct.py          # Ollama post-correction
│   └── export.py           # DOCX assembly
├── scripts/
│   └── download_models.py  # Kraken model download helper
├── models/                 # Downloaded Kraken models (not in git)
├── uploads/                # Temp uploads (not in git)
├── outputs/                # Generated DOCX files (not in git)
└── tests/                  # pytest test suite
```

## Notes

- Models must be downloaded separately before first use (see Setup step 3)
- Ollama must be running for post-correction; the pipeline falls back to raw Kraken output if it is unavailable
- The `work_dir` used during pipeline runs is cleaned up automatically via `tempfile.TemporaryDirectory`
- GPU is not required but significantly speeds up Kraken inference on large documents
