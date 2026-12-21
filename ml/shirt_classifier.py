"""Train and run a ResNet-18 classifier on segmented shirt images."""

import argparse
from pathlib import Path
import sys

# Support both "python ml/shirt_classifier.py" and notebook/package imports.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Existing imports continue to work; the implementations live in classifier/.
from ml.classifier.config import (
    ARCHITECTURE, BACKGROUND, CHECKPOINT, DATA_DIR, IMAGE_EXTENSIONS,
    IMAGE_SIZE, LOCAL_IMAGES, PROJECT_ROOT,
)
from ml.classifier.data import (
    image_transform, is_supported_image, load_shirt_image, prepare_shirt_image,
    validate_dataset,
)
from ml.classifier.inference import ShirtClassifier, classify_images, find_shirt_crops
from ml.classifier.model import checkpoint_classes, make_model, resolve_device
from ml.classifier.training import run_epoch, train_classifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    train = subcommands.add_parser("train", help="Train on labeled segmentation crops")
    train.add_argument("--data", type=Path, default=DATA_DIR)
    train.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    train.add_argument("--epochs", type=int, default=15)
    train.add_argument("--batch-size", type=int, default=16)
    train.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    train.add_argument("--learning-rate", type=float, default=0.001)
    train.add_argument("--backbone-learning-rate", type=float, default=0.0001)
    train.add_argument("--trainable-stage", choices=["head", "layer4"], default="head")
    train.add_argument("--initial-checkpoint", type=Path)

    predict = subcommands.add_parser("predict", help="Classify segmented shirts")
    predict.add_argument("--input", type=Path, default=LOCAL_IMAGES / "segmented")
    predict.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    predict.add_argument("--output", type=Path, default=LOCAL_IMAGES / "classification_results.json")
    predict.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    try:
        if args.command == "train":
            train_classifier(
                args.data, args.checkpoint, args.epochs, args.batch_size, args.device,
                learning_rate=args.learning_rate,
                backbone_learning_rate=args.backbone_learning_rate,
                trainable_stage=args.trainable_stage, initial_checkpoint=args.initial_checkpoint,
            )
            return 0
        return classify_images(args.input, args.checkpoint, args.output, args.device)
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
