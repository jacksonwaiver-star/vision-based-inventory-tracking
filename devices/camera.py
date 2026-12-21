"""Capture one numbered laundry inventory photo on the Raspberry Pi."""

import subprocess
from datetime import datetime
from pathlib import Path


BIN_NAME = "clean"
IMAGE_DIR = Path.home() / "pictures"


def next_photo_number(image_dir, bin_name):
    """Find the next photo number for the specified laundry bin."""
    largest_number = 0
    for image in image_dir.glob(f"{bin_name}_*.jpg"):
        parts = image.stem.split("_")
        if image.is_file() and len(parts) >= 2 and parts[1].isdigit():
            largest_number = max(largest_number, int(parts[1]))

    return largest_number + 1


def take_picture():
    """Take one picture and return the path to the saved image."""
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    number = next_photo_number(IMAGE_DIR, BIN_NAME)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    image_path = IMAGE_DIR / f"{BIN_NAME}_{number:04d}_{timestamp}.jpg"

    subprocess.run(
        ["rpicam-still", "--nopreview", "--output", str(image_path)],
        check=True,
    )

    print(f"Saved on Raspberry Pi: {image_path}", flush=True)
    return image_path


if __name__ == "__main__":
    take_picture()
