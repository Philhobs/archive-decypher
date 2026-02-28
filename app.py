import tempfile
from pathlib import Path

import gradio as gr
import uvicorn
from fastapi import FastAPI

from pipeline import run_pipeline

# Map display names to model file paths.
# Run scripts/download_models.py first to populate the models/ directory.
MODELS: dict[str, str] = {
    "Medieval Latin (11th–14th c.)": "models/medieval_latin.mlmodel",
    "Early Modern European (15th–17th c.)": "models/early_modern.mlmodel",
    "German Kurrent/Fraktur (18th–19th c.)": "models/german_kurrent.mlmodel",
    "General Handwriting (19th–20th c.)": "models/general.mlmodel",
}

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


def transcribe(file_path: str, script_type: str, progress=gr.Progress(track_tqdm=True)):
    """Gradio handler: run the pipeline and return the output DOCX path."""
    if file_path is None:
        raise gr.Error("Please upload a file first.")

    model_path = Path(MODELS[script_type])
    if not model_path.exists():
        raise gr.Error(
            f"Model file not found: {model_path}\n"
            "Run: python scripts/download_models.py"
        )

    input_path = Path(file_path)
    output_path = OUTPUT_DIR / f"{input_path.stem}_transcribed.docx"

    with tempfile.TemporaryDirectory() as work_dir:
        def update(msg: str) -> None:
            progress(0, desc=msg)

        run_pipeline(
            input_path=input_path,
            model_path=model_path,
            output_path=output_path,
            work_dir=Path(work_dir),
            progress_callback=update,
        )

    return str(output_path)


with gr.Blocks(title="Archive-Decypher", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        "# Archive-Decypher\n"
        "Transcribe historical manuscripts (PDFs or images) to editable DOCX files."
    )

    with gr.Row():
        with gr.Column():
            file_input = gr.File(
                label="Upload PDF or Image",
                file_types=[".pdf", ".jpg", ".jpeg", ".png", ".tiff", ".tif"],
            )
            script_dropdown = gr.Dropdown(
                choices=list(MODELS.keys()),
                value=list(MODELS.keys())[0],
                label="Script Type",
            )
            transcribe_btn = gr.Button("Transcribe", variant="primary")

        with gr.Column():
            output_file = gr.File(label="Download DOCX")

    transcribe_btn.click(
        fn=transcribe,
        inputs=[file_input, script_dropdown],
        outputs=[output_file],
    )

app = FastAPI()
app = gr.mount_gradio_app(app, demo, path="/")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860, reload=False)
