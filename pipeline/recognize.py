from pathlib import Path

from kraken import rpred
from kraken.lib import models
from PIL import Image


def recognize_page(image_path: Path, segmentation, model_path: Path) -> list[dict]:
    """Run Kraken HTR inference on a segmented page image.

    Returns a list of dicts: {"text": str, "confidences": list[float]}
    """
    model = models.load_any(str(model_path))
    results = []
    with Image.open(str(image_path)) as im:
        for record in rpred.rpred(network=model, im=im, bounds=segmentation):
            results.append({
                "text": record.prediction,
                "confidences": list(record.confidences),
            })
    return results
