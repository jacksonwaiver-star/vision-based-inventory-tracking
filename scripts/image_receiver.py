
import os
import re
import secrets
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import unquote


# Your Windows PC's local network address
HOST = "192.168.0.237"
PORT = 8765

# Where downloaded images will be saved
PROJECT_ROOT = Path(__file__).resolve().parent.parent
IMAGE_FOLDER = PROJECT_ROOT / "local_images"

# Shared secret used to authorize uploads
UPLOAD_TOKEN = os.environ.get("LAUNDRY_UPLOAD_TOKEN")

MAX_IMAGE_SIZE = 20 * 1024 * 1024  # 20 MB

# Only accept filenames from our laundry cameras
IMAGE_NAME = re.compile(
    r"(clean|dirty)_[0-9]{4,}_[0-9]{8}_[0-9]{6}_[0-9]{6}\.jpg"
)


class ImageReceiver(BaseHTTPRequestHandler):

    def do_POST(self):
        if not secrets.compare_digest(
            self.headers.get("X-Upload-Token", ""),
            UPLOAD_TOKEN
        ):
            self.send_error(403, "Invalid upload token")
            return

        if not self.path.startswith("/upload/"):
            self.send_error(404)
            return

        filename = unquote(self.path[len("/upload/"):])

        if not IMAGE_NAME.fullmatch(filename):
            self.send_error(400, "Invalid filename")
            return

        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self.send_error(400, "Invalid content length")
            return

        if not 0 < size <= MAX_IMAGE_SIZE:
            self.send_error(413, "Invalid image size")
            return

        image_path = IMAGE_FOLDER / filename

        if image_path.exists():
            self.send_error(409, "Image already exists")
            return

        image_data = self.rfile.read(size)

        if len(image_data) != size:
            self.send_error(400, "Incomplete image")
            return

        # Basic JPEG validation
        if not (
            image_data.startswith(b"\xff\xd8")
            and image_data.endswith(b"\xff\xd9")
        ):
            self.send_error(400, "Invalid JPEG")
            return

        image_path.write_bytes(image_data)

        print(f"Received image: {filename}", flush=True)

        self.send_response(201)
        self.end_headers()
        self.wfile.write(b"Image saved")


def main():
    if not UPLOAD_TOKEN:
        raise RuntimeError(
            "Set LAUNDRY_UPLOAD_TOKEN before starting."
        )

    IMAGE_FOLDER.mkdir(parents=True, exist_ok=True)

    server = HTTPServer((HOST, PORT), ImageReceiver)

    print(f"Listening on http://{HOST}:{PORT}")
    print(f"Saving pictures to: {IMAGE_FOLDER}")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nReceiver stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
