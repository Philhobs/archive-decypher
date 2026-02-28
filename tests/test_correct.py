import pytest
from unittest.mock import patch
from pipeline.correct import correct_text


def test_returns_corrected_text_when_ollama_available():
    mock_response = {"message": {"content": "Corrected text."}}
    with patch("pipeline.correct.ollama.chat", return_value=mock_response):
        result = correct_text("Raw OCR texxt with errrors.", model="llama3")
    assert result == "Corrected text."


def test_falls_back_to_raw_text_when_ollama_unavailable():
    with patch("pipeline.correct.ollama.chat", side_effect=Exception("Connection refused")):
        raw = "Raw text that could not be corrected."
        result = correct_text(raw, model="llama3")
    assert result == raw


def test_strips_whitespace_from_response():
    mock_response = {"message": {"content": "  Trimmed output.  "}}
    with patch("pipeline.correct.ollama.chat", return_value=mock_response):
        result = correct_text("input", model="llama3")
    assert result == "Trimmed output."


def test_prompt_includes_original_text():
    captured = {}

    def capture_call(**kwargs):
        captured["messages"] = kwargs["messages"]
        return {"message": {"content": "ok"}}

    with patch("pipeline.correct.ollama.chat", side_effect=capture_call):
        correct_text("my manuscript text", model="llama3")

    assert len(captured["messages"]) == 1
    assert captured["messages"][0]["role"] == "user"
    assert "my manuscript text" in captured["messages"][0]["content"]
    assert "OCR" in captured["messages"][0]["content"]
