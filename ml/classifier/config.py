"""Shared paths and model constants."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOCAL_IMAGES = PROJECT_ROOT / "local_images"
DATA_DIR = LOCAL_IMAGES / "classifier_data"
CHECKPOINT = LOCAL_IMAGES / "models" / "shirt_classifier.pt"
IMAGE_SIZE = 224
BACKGROUND = (128, 128, 128)
ARCHITECTURE = "resnet18"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}

