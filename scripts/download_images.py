
#this mass downloads all images from raspberry pi to local computer for processing and analysis.



import subprocess
from pathlib import Path


PI_HOST = "laundry-clean.local"
PI_USERNAME = "piuser"
PI_IMAGE_FOLDER = "/home/piuser/pictures"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOCAL_IMAGE_FOLDER = PROJECT_ROOT / "local_images"


def download_images():
    """Download only images not already stored locally."""

    LOCAL_IMAGE_FOLDER.mkdir(parents=True, exist_ok=True)

    remote = f"{PI_USERNAME}@{PI_HOST}"

    # Ask the Raspberry Pi which JPEG files it has
    result = subprocess.run(
        [
            "ssh",
            remote,
            f"find {PI_IMAGE_FOLDER} -maxdepth 1 "
            "-type f -name '*.jpg' -printf '%f\\n'"
        ],
        capture_output=True,
        text=True,
        check=True
    )

    remote_images = sorted(result.stdout.splitlines())

    # Compare remote filenames against the local directory
    missing_images = [
        filename
        for filename in remote_images
        if not (LOCAL_IMAGE_FOLDER / filename).exists()
    ]

    print(f"Images on Pi: {len(remote_images)}")
    print(f"Images to download: {len(missing_images)}")

    for filename in missing_images:
        print(f"Downloading: {filename}")

        remote_path = (
            f"{remote}:{PI_IMAGE_FOLDER}/{filename}"
        )

        # Download to a temporary file
        temporary_path = LOCAL_IMAGE_FOLDER / (filename + ".part")

        subprocess.run(
            ["scp", remote_path, str(temporary_path)],
            check=True
        )

        # Rename only after the download succeeds
        temporary_path.rename(LOCAL_IMAGE_FOLDER / filename)

    print("Synchronization complete!")


if __name__ == "__main__":
    download_images()
