from pathlib import Path

from kraken import rpred
from kraken.lib import models
from PIL import Image


def load_model(model_path: Path):
    """Load a Kraken HTR model from disk. Call once and reuse across pages."""
    return models.load_any(str(model_path))


def recognize_page(image_path: Path, segmentation, model) -> list[dict]:
    """Run Kraken HTR inference on a segmented page image.

    Args:
        image_path: Path to the page image.
        segmentation: Kraken Segmentation object from segment_page.
        model: Pre-loaded Kraken model from load_model().

    Returns:
        List of dicts: {"text": str, "confidences": list[float]}
    """
    results = []
    with Image.open(str(image_path)) as im:
        for record in rpred.rpred(network=model, im=im, bounds=segmentation):
            results.append({
                "text": record.prediction,
                "confidences": list(record.confidences),
            })
    return results
