from pathlib import Path

from kraken import blla
from PIL import Image


def segment_page(image_path: Path):
    """Run Kraken baseline layout analysis on a page image.

    Returns a Kraken Segmentation object containing detected baselines.
    """
    with Image.open(str(image_path)) as im:
        return blla.segment(im)
