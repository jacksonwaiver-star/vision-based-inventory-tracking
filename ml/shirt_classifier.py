"""Train and run a ResNet-18 classifier on segmented shirt images."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOCAL_IMAGES = PROJECT_ROOT / "local_images"
DATA_DIR = LOCAL_IMAGES / "classifier_data"
CHECKPOINT = LOCAL_IMAGES / "models" / "shirt_classifier.pt"
IMAGE_SIZE = 224
BACKGROUND = (128, 128, 128)
ARCHITECTURE = "resnet18"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


def prepare_shirt_image(image, size=IMAGE_SIZE):
    """Remove transparent background pixels and pad to a square."""
    rgba = ImageOps.exif_transpose(image).convert("RGBA")
    background = Image.new("RGBA", rgba.size, BACKGROUND + (255,))
    rgb = Image.alpha_composite(background, rgba).convert("RGB")

    # Preserve shirt proportions and colors before normalization.
    fitted = ImageOps.contain(rgb, (size, size), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size), BACKGROUND)
    canvas.paste(fitted, ((size - fitted.width) // 2, (size - fitted.height) // 2))
    return canvas


def load_shirt_image(path):
    """Read a transparent segmentation crop for training or inference."""
    with Image.open(path) as image:
        return prepare_shirt_image(image)


def image_transform():
    from torchvision import transforms

    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


def validate_dataset(data_dir):
    """Require matching, nonempty label folders in training and validation."""
    def labels(split):
        folder = data_dir / split
        if not folder.is_dir():
            raise ValueError(f"Missing labeled {split} directory: {folder}")
        classes = sorted(path for path in folder.iterdir() if path.is_dir())
        for path in classes:
            if not any(
                image.is_file() and image.suffix.lower() in IMAGE_EXTENSIONS
                for image in path.rglob("*")
            ):
                raise ValueError(f"No supported images in {path}")
        return [path.name for path in classes]

    train_labels, val_labels = labels("train"), labels("val")
    if len(train_labels) < 2:
        raise ValueError("Provide at least two labeled shirt classes")
    if train_labels != val_labels:
        raise ValueError("Training and validation must contain the same shirt classes")
    return train_labels


def is_supported_image(path):
    return Path(path).suffix.lower() in IMAGE_EXTENSIONS


def make_model(num_classes, pretrained=True):
    """Use ImageNet features and learn a new shirt classification head."""
    from torch import nn
    from torchvision.models import ResNet18_Weights, resnet18

    if num_classes < 2:
        raise ValueError("At least two shirt classes are required")
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)
    for parameter in model.parameters():
        parameter.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def resolve_device(requested):
    import torch

    device = "cuda" if requested == "auto" and torch.cuda.is_available() else requested
    if device == "auto":
        device = "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Install a CUDA-enabled PyTorch build or use --device cpu.")
    return torch.device(device)


def run_epoch(model, loader, device, optimizer=None):
    """Train the new head or evaluate without updating model parameters."""
    import torch
    from torch import nn

    training = optimizer is not None
    # Keep frozen batch normalization statistics fixed during training.
    model.eval()
    model.fc.train(training)
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, targets)
            if training:
                loss.backward()
                optimizer.step()

        count = targets.size(0)
        total_loss += loss.item() * count
        correct += (logits.argmax(dim=1) == targets).sum().item()
        total += count

    if not total:
        raise ValueError("The dataset is empty")
    return {"loss": total_loss / total, "accuracy": correct / total}


def train_classifier(data_dir, checkpoint, epochs=15, batch_size=16, device="auto", seed=42):
    """Train the classifier, retaining the best validation checkpoint."""
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive")
    classes = validate_dataset(data_dir)

    import torch
    from torch.utils.data import DataLoader
    from torchvision.datasets import ImageFolder

    device = resolve_device(device)
    torch.manual_seed(seed)
    transform = image_transform()
    train_data = ImageFolder(
        data_dir / "train", loader=load_shirt_image,
        transform=transform, is_valid_file=is_supported_image,
    )
    val_data = ImageFolder(
        data_dir / "val", loader=load_shirt_image,
        transform=transform, is_valid_file=is_supported_image,
    )
    if train_data.classes != classes or train_data.class_to_idx != val_data.class_to_idx:
        raise ValueError("Training and validation class mappings do not match")

    # num_workers=0 works in PowerShell and avoids Windows spawn issues.
    train_loader = DataLoader(
        train_data, batch_size=batch_size, shuffle=True, num_workers=0,
        generator=torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False, num_workers=0)
    model = make_model(len(classes)).to(device)
    optimizer = torch.optim.AdamW(model.fc.parameters(), lr=0.001)

    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    best_score = (-1.0, float("-inf"))
    history = []
    print(f"Training {ARCHITECTURE} on {device}. Shirt classes: {classes}", flush=True)
    for epoch in range(1, epochs + 1):
        train = run_epoch(model, train_loader, device, optimizer)
        val = run_epoch(model, val_loader, device)
        entry = {"epoch": epoch, "train": train, "validation": val}
        history.append(entry)
        print(
            f"Epoch {epoch}/{epochs} | train loss={train['loss']:.4f} "
            f"accuracy={train['accuracy']:.1%} | val loss={val['loss']:.4f} "
            f"accuracy={val['accuracy']:.1%}", flush=True,
        )
        score = (val["accuracy"], -val["loss"])
        if score > best_score:
            best_score = score
            torch.save({
                "architecture": ARCHITECTURE,
                "image_size": IMAGE_SIZE,
                "classes": classes,
                "model_state_dict": {
                    name: tensor.detach().cpu() for name, tensor in model.state_dict().items()
                },
                "epoch": epoch,
                "validation_accuracy": val["accuracy"],
                "validation_loss": val["loss"],
            }, checkpoint)

    history_path = checkpoint.with_suffix(".history.json")
    history_path.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    print(f"Best validation accuracy: {best_score[0]:.1%}. Saved model: {checkpoint}", flush=True)
    return checkpoint


def checkpoint_classes(checkpoint):
    """Verify model metadata and preserve the class order used in training."""
    if checkpoint.get("architecture") != ARCHITECTURE or checkpoint.get("image_size") != IMAGE_SIZE:
        raise ValueError("Checkpoint architecture or input size does not match this classifier")
    classes = checkpoint.get("classes")
    if (
        not isinstance(classes, list)
        or len(classes) < 2
        or not all(isinstance(name, str) and name for name in classes)
        or len(set(classes)) != len(classes)
    ):
        raise ValueError("Checkpoint contains invalid shirt classes")
    return classes


class ShirtClassifier:
    """Load a trained checkpoint once and classify segmented shirts."""

    def __init__(self, checkpoint=CHECKPOINT, device="auto"):
        import torch

        if not checkpoint.is_file():
            raise FileNotFoundError(f"Train the classifier first: {checkpoint}")
        self.torch = torch
        self.device = resolve_device(device)
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.classes = checkpoint_classes(saved)
        # The checkpoint already contains the pretrained backbone and learned head.
        self.model = make_model(len(self.classes), pretrained=False)
        self.model.load_state_dict(saved["model_state_dict"])
        self.model.to(self.device).eval()
        self.transform = image_transform()

    def predict(self, image_path):
        image = self.transform(load_shirt_image(image_path)).unsqueeze(0).to(self.device)
        with self.torch.inference_mode():
            probabilities = self.model(image).softmax(dim=1)[0].cpu()
        index = int(probabilities.argmax().item())
        return {
            "predicted_class": self.classes[index],
            "probability": float(probabilities[index].item()),
            "probabilities": {
                label: float(probabilities[i].item()) for i, label in enumerate(self.classes)
            },
        }


def find_shirt_crops(source):
    """Read a crop or find only shirt.png outputs from the segmentation stage."""
    if source.is_file() and is_supported_image(source):
        return [source]
    if source.is_dir():
        return sorted(path for path in source.rglob("shirt.png") if path.is_file())
    return []


def classify_images(source, checkpoint, output, device="auto"):
    crops = find_shirt_crops(source)
    if not crops:
        raise ValueError(f"No segmented shirt crops found in {source}")

    classifier = ShirtClassifier(checkpoint, device)
    results = []
    failures = 0
    for path in crops:
        source_name = str(path.relative_to(source)) if source.is_dir() else path.name
        try:
            prediction = classifier.predict(path)
            result = {"source": source_name, "status": "classified", **prediction}
            print(
                f"{source_name}: {prediction['predicted_class']} "
                f"({prediction['probability']:.1%})", flush=True
            )
        except (OSError, RuntimeError, ValueError) as error:
            failures += 1
            result = {"source": source_name, "status": "failed", "error": str(error)}
            print(f"{source_name}: {error}", flush=True)
        results.append(result)

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return 1 if failures else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    train = subcommands.add_parser("train", help="Train on labeled segmentation crops")
    train.add_argument("--data", type=Path, default=DATA_DIR)
    train.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    train.add_argument("--epochs", type=int, default=15)
    train.add_argument("--batch-size", type=int, default=16)
    train.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")

    predict = subcommands.add_parser("predict", help="Classify segmented shirts")
    predict.add_argument("--input", type=Path, default=LOCAL_IMAGES / "segmented")
    predict.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    predict.add_argument("--output", type=Path, default=LOCAL_IMAGES / "classification_results.json")
    predict.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    try:
        if args.command == "train":
            train_classifier(args.data, args.checkpoint, args.epochs, args.batch_size, args.device)
            return 0
        return classify_images(args.input, args.checkpoint, args.output, args.device)
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
