import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock
from PIL import Image
from pipeline.segment import segment_page


def test_segment_returns_segmentation_object(tmp_path):
    img_path = tmp_path / "page.png"
    Image.new("RGB", (800, 1200), color="white").save(str(img_path))

    mock_seg = MagicMock()
    with patch("pipeline.segment.blla.segment", return_value=mock_seg) as mock_blla:
        result = segment_page(img_path)

    mock_blla.assert_called_once()
    assert result is mock_seg


def test_segment_passes_pil_image_to_blla(tmp_path):
    img_path = tmp_path / "page.png"
    Image.new("RGB", (100, 100)).save(str(img_path))

    with patch("pipeline.segment.blla.segment", return_value=MagicMock()) as mock_blla:
        segment_page(img_path)

    call_args = mock_blla.call_args
    assert call_args is not None
    arg = call_args.args[0]
    assert isinstance(arg, Image.Image)
