#!/usr/bin/env python3
"""
Download pretrained Kraken models for Archive-Decypher.

Run once before first use:
    python scripts/download_models.py

Models are saved to the models/ directory.
Browse all available models with: kraken list
"""
import subprocess
from pathlib import Path

MODELS_DIR = Path(__file__).parent.parent / "models"
MODELS_DIR.mkdir(exist_ok=True)

# Recommended search terms for European historical manuscript models
MODELS = {
    "medieval_latin": "Medieval Latin manuscripts (11th-14th c.) — Gothic, Caroline minuscule",
    "early_modern": "Early modern European (15th-17th c.) — humanistic scripts",
    "german_kurrent": "German Kurrent/Fraktur (18th-19th c.)",
    "general": "General handwriting (19th-20th c.) — catch-all",
}


def list_available_models() -> None:
    """Print available Kraken models from the community Zenodo repository."""
    print("\nAvailable models (copy a model name to download it):\n")
    result = subprocess.run(["kraken", "list"], capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  Error listing models: {result.stderr}")
    else:
        print(result.stdout)


def download_model(model_name: str, output_name: str) -> None:
    """Download a named Kraken model to the models/ directory."""
    output_path = MODELS_DIR / f"{output_name}.mlmodel"
    if output_path.exists():
        print(f"  ✓ {output_name} already exists, skipping.")
        return
    print(f"  Downloading {model_name} → {output_path} ...")
    result = subprocess.run(
        ["kraken", "get", model_name, "--output", str(output_path)],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        print(f"  Error downloading {model_name}: {result.stderr}")
    else:
        print(f"  ✓ Saved to {output_path}")


if __name__ == "__main__":
    print("Archive-Decypher — Model Download Helper")
    print("=" * 45)
    print("\nStep 1: Listing available Kraken community models...")
    list_available_models()
    print("\nStep 2: To download a model, run:")
    print("  kraken get <model-name> --output models/<your-name>.mlmodel")
    print("\nThen update the MODELS dict in app.py with the path.")
    print("\nRecommended search terms for European historical scripts:")
    for key, description in MODELS.items():
        print(f"  • {key}: {description}")
