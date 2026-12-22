#code for camera once it is activated by lid_sensory.py



import subprocess
from datetime import datetime
from pathlib import Path


BIN_NAME = "clean"


def get_next_image_number(image_directory):
    """Find the next image number for this bin."""

    highest_number = 0

    for image in image_directory.glob(f"{BIN_NAME}_*.jpg"):
        parts = image.stem.split("_")

        if len(parts) >= 2 and parts[1].isdigit():
            highest_number = max(
                highest_number,
                int(parts[1])
            )

    return highest_number + 1


def take_picture():
    """Take a photograph and transfer it to Windows."""

    # Create local Raspberry Pi storage directory
    image_directory = Path.home() / "pictures"
    image_directory.mkdir(parents=True, exist_ok=True)

    # Generate filename
    image_number = get_next_image_number(image_directory)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    filename = f"{BIN_NAME}_{image_number:04d}_{timestamp}.jpg"
    image_path = image_directory / filename

    print("Capturing image...")

    # Capture photograph
    subprocess.run(
        [
            "rpicam-still",
            "--nopreview",
            "--output",
            str(image_path)
        ],
        check=True
    )

    print(f"Saved on Raspberry Pi: {image_path}")


    return image_path


if __name__ == "__main__":
    take_picture()
