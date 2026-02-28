import logging

import ollama

logger = logging.getLogger(__name__)

_PROMPT = (
    "Fix only clear OCR errors (misread characters, broken words) in this "
    "historical manuscript transcription. "
    "Preserve archaic and period-correct spelling, punctuation, and "
    "abbreviations even if they differ from modern usage. "
    "Do not modernize, expand, or normalize historical language forms. "
    "Do not translate. "
    "Do not add or remove content. "
    "Return only the corrected text.\n\n"
    "{text}"
)


def correct_text(text: str, model: str = "llama3") -> str:
    """Post-correct OCR output using a local Ollama model.

    Falls back to raw text if Ollama is unavailable or returns an error.
    Logs a warning when the fallback fires so the failure is visible.
    """
    try:
        response = ollama.chat(
            model=model,
            messages=[{"role": "user", "content": _PROMPT.format(text=text)}],
        )
        return response["message"]["content"].strip()
    except Exception as e:
        logger.warning("Ollama correction failed (%s: %s) — using raw text", type(e).__name__, e)
        return text
