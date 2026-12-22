
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen


# Windows computer's local IP address
PC_IP = "192.168.0.237"
PC_PORT = 8765


def upload_to_pc(image_path):
    """
    Send a photograph directly to the Windows PC.

    Returns True if successful, False otherwise.
    """

    image_path = Path(image_path)
    token = os.environ.get("LAUNDRY_UPLOAD_TOKEN")

    if not token:
        print("Upload skipped: no upload token configured.")
        return False

    url = (
        f"http://{PC_IP}:{PC_PORT}/upload/"
        f"{quote(image_path.name)}"
    )

    try:
        # Read the saved photograph
        image_data = image_path.read_bytes()

        request = Request(
            url,
            data=image_data,
            headers={
                "Content-Type": "image/jpeg",
                "X-Upload-Token": token
            },
            method="POST"
        )

        # Transfer the image over the local network
        with urlopen(request, timeout=15) as response:
            if response.status == 201:
                print(f"Uploaded to PC: {image_path.name}")
                return True

    except (HTTPError, URLError, OSError) as error:
        print(f"PC upload failed: {error}")

    print("Original image remains on Raspberry Pi.")
    return False
