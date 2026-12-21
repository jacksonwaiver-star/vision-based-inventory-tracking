"""Prepare segmented images and build labeled training and validation loaders."""

from pathlib import Path

from PIL import Image, ImageOps

from .config import BACKGROUND, IMAGE_EXTENSIONS, IMAGE_SIZE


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


def build_loaders(data_dir, batch_size, seed):
    """Return train loader, validation loader and ordered class names."""
    classes = validate_dataset(data_dir)
    import torch
    from torch.utils.data import DataLoader
    from torchvision.datasets import ImageFolder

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

    # num_workers=0 avoids Windows spawn issues in notebooks.
    train_loader = DataLoader(
        train_data, batch_size=batch_size, shuffle=True, num_workers=0,
        generator=torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, val_loader, classes
