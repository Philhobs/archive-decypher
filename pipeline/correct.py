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
    "Do not add any commentary, explanation, or notes. "
    "Output ONLY the corrected text with absolutely nothing else.\n\n"
    "{text}"
)

# Prefixes that indicate the model added an unwanted preamble line.
_PREAMBLE_PREFIXES = ("here is", "here's", "the corrected", "note:")


def _strip_model_commentary(text: str) -> str:
    """Remove preamble/footer lines added by the LLM that aren't part of the text."""
    lines = text.splitlines()

    # Drop a leading preamble line (e.g. "Here is the corrected text:")
    if lines and lines[0].lower().rstrip(": ").startswith(_PREAMBLE_PREFIXES):
        lines = lines[1:]

    # Drop trailing note/commentary lines
    while lines and lines[-1].lower().lstrip().startswith(_PREAMBLE_PREFIXES):
        lines = lines[:-1]

    return "\n".join(lines).strip()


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
        return _strip_model_commentary(response["message"]["content"].strip())
    except Exception as e:
        logger.warning("Ollama correction failed (%s: %s) — using raw text", type(e).__name__, e)
        return text
