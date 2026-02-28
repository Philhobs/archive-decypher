from pathlib import Path

from kraken import blla
from PIL import Image


def segment_page(image_path: Path):
    """Run Kraken baseline layout analysis on a page image.

    Returns a Kraken Segmentation object containing detected baselines.
    """
    im = Image.open(str(image_path))
    return blla.segment(im)
