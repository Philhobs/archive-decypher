import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock
from PIL import Image
from pipeline.recognize import recognize_page


def test_recognize_returns_list_of_dicts(tmp_path):
    img_path = tmp_path / "page.png"
    Image.new("RGB", (800, 1200)).save(str(img_path))
    model_path = tmp_path / "fake.mlmodel"
    model_path.touch()

    mock_record = MagicMock()
    mock_record.prediction = "Transcribed line text"
    mock_record.confidences = [0.95, 0.87, 0.91]

    with patch("pipeline.recognize.models.load_any", return_value=MagicMock()):
        with patch("pipeline.recognize.rpred.rpred", return_value=[mock_record]):
            result = recognize_page(img_path, MagicMock(), model_path)

    assert isinstance(result, list)
    assert len(result) == 1
    assert result[0]["text"] == "Transcribed line text"
    assert result[0]["confidences"] == [0.95, 0.87, 0.91]


def test_recognize_empty_segmentation(tmp_path):
    img_path = tmp_path / "page.png"
    Image.new("RGB", (100, 100)).save(str(img_path))
    model_path = tmp_path / "fake.mlmodel"
    model_path.touch()

    with patch("pipeline.recognize.models.load_any", return_value=MagicMock()):
        with patch("pipeline.recognize.rpred.rpred", return_value=[]):
            result = recognize_page(img_path, MagicMock(), model_path)

    assert result == []
