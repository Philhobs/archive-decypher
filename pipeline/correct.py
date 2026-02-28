import ollama

_PROMPT = (
    "Fix OCR errors in this historical manuscript transcription. "
    "Preserve the original language exactly — do not translate. "
    "Do not add or remove content. "
    "Return only the corrected text.\n\n"
    "{text}"
)


def correct_text(text: str, model: str = "llama3") -> str:
    """Post-correct OCR output using a local Ollama model.

    Falls back to raw text if Ollama is unavailable.
    """
    try:
        response = ollama.chat(
            model=model,
            messages=[{"role": "user", "content": _PROMPT.format(text=text)}],
        )
        return response["message"]["content"].strip()
    except Exception:
        return text
