"""Isolate upper clothing from camera photos using a pretrained SegFormer."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

MODEL_ID = "mattmdjaga/segformer_b2_clothes"
SHIRT_LABEL = "Upper-clothes"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_DIR = PROJECT_ROOT / "local_images"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def shirt_label_id(id_to_label):
    """Find the shirt class in the model configuration."""
    for class_id, name in id_to_label.items():
        if name.casefold() == SHIRT_LABEL.casefold():
            return int(class_id)
    raise ValueError(f"Model is missing the {SHIRT_LABEL!r} class")


def mask_from_labels(label_map, label_id, image_size):
    """Create a binary mask at the original image's width and height."""
    if label_map.ndim != 2:
        raise ValueError("Expected a two-dimensional class label map")
    pixels = np.where(label_map == label_id, 255, 0).astype(np.uint8)
    return Image.fromarray(pixels).resize(image_size, Image.Resampling.NEAREST)


class ShirtSegmenter:
    """Load the model once and run inference on one image at a time."""

    def __init__(self, device="auto"):
        import torch
        from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation

        self.torch = torch
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Install CUDA-enabled PyTorch or use --device cpu.")

        self.device = device
        self.processor = AutoImageProcessor.from_pretrained(MODEL_ID)
        self.model = AutoModelForSemanticSegmentation.from_pretrained(
            MODEL_ID, use_safetensors=True
        ).to(device)
        self.model.eval()
        self.label_id = shirt_label_id(self.model.config.id2label)

    def segment(self, image):
        """Predict a shirt mask while keeping the original image size."""
        # Bound the intermediate segmentation map for large Pi camera images.
        working_image = image.copy()
        working_image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        inputs = self.processor(images=working_image, return_tensors="pt")
        inputs = {name: value.to(self.device) for name, value in inputs.items()}

        with self.torch.inference_mode():
            outputs = self.model(**inputs)
            labels = self.processor.post_process_semantic_segmentation(
                outputs, target_sizes=[(working_image.height, working_image.width)]
            )[0]

        return mask_from_labels(labels.cpu().numpy(), self.label_id, image.size)


def save_outputs(image, mask, output_dir, source_name, min_area=0.005):
    """Save a binary mask, visual overlay, and a cropped transparent shirt."""
    if image.size != mask.size or mask.mode != "L":
        raise ValueError("The grayscale mask must match the source image size")
    if not 0 <= min_area <= 1:
        raise ValueError("min_area must be between 0 and 1")

    result_dir = output_dir / source_name
    result_dir.mkdir(parents=True, exist_ok=True)

    mask.save(result_dir / "mask.png")
    highlighted = Image.blend(image, Image.new("RGB", image.size, (0, 255, 0)), 0.4)
    Image.composite(highlighted, image, mask).save(result_dir / "overlay.png")

    fraction = mask.histogram()[255] / (image.width * image.height)
    bbox = mask.getbbox()
    crop_path = result_dir / "shirt.png"
    found = bbox is not None and fraction >= min_area
    if found:
        shirt = image.convert("RGBA")
        shirt.putalpha(mask)
        shirt.crop(bbox).save(crop_path)
    else:
        # Prevent an old successful crop from being mistaken for a new detection.
        crop_path.unlink(missing_ok=True)

    result = {
        "source": source_name,
        "model": MODEL_ID,
        "label": SHIRT_LABEL,
        "status": "shirt_mask_found" if found else "no_reliable_mask",
        "mask_fraction": fraction,
        "bounding_box": list(bbox) if found else None,
        "shirt_crop": "shirt.png" if found else None,
        "mask": "mask.png",
        "overlay": "overlay.png",
    }
    (result_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def find_images(source):
    """Return supported image files in a single folder or a single image."""
    if source.is_file() and source.suffix.lower() in IMAGE_EXTENSIONS:
        return [source]
    if source.is_dir():
        return sorted(
            path for path in source.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
    return []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=IMAGE_DIR, help="Image file or folder")
    parser.add_argument("--output", type=Path, default=IMAGE_DIR / "segmented", help="Output folder")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--min-area", type=float, default=0.005, help="Minimum shirt area as a fraction of the image")
    args = parser.parse_args()

    if not 0 <= args.min_area <= 1:
        parser.error("--min-area must be between 0 and 1")
    images = find_images(args.input)
    if not images:
        parser.error(f"No supported images found in {args.input}")

    segmenter = ShirtSegmenter(args.device)
    print(f"Loaded {MODEL_ID} on {segmenter.device}.", flush=True)
    failures = 0
    for path in images:
        try:
            with Image.open(path) as opened:
                image = ImageOps.exif_transpose(opened).convert("RGB")
            mask = segmenter.segment(image)
            result = save_outputs(image, mask, args.output, path.name, args.min_area)
            print(f"{path.name}: {result['status']} ({result['mask_fraction']:.1%} of image)", flush=True)
        except (OSError, ValueError, RuntimeError) as exc:
            failures += 1
            print(f"{path.name}: segmentation failed: {exc}", flush=True)

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
