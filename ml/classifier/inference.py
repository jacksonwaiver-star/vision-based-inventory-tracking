"""Load a classifier checkpoint and predict segmented shirts."""

import json

from .config import CHECKPOINT
from .data import image_transform, is_supported_image, load_shirt_image
from .model import checkpoint_classes, make_model, resolve_device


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
