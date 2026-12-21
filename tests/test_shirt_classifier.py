import importlib.util
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from ml.shirt_classifier import (
    ARCHITECTURE, BACKGROUND, IMAGE_SIZE, checkpoint_classes, find_shirt_crops,
    load_shirt_image, make_model, prepare_shirt_image, validate_dataset,
)


class ShirtClassifierTests(unittest.TestCase):
    def test_transparent_background_does_not_leak_hidden_original_color(self):
        original = Image.new("RGBA", (4, 4), (255, 0, 0, 0))
        original.putpixel((1, 1), (0, 0, 255, 255))
        transformed = prepare_shirt_image(original, size=4)
        self.assertEqual(transformed.mode, "RGB")
        self.assertEqual(transformed.getpixel((0, 0)), BACKGROUND)
        self.assertEqual(transformed.getpixel((1, 1)), (0, 0, 255))

    def test_padding_preserves_shape_and_color(self):
        original = Image.new("RGBA", (4, 2), (15, 65, 120, 255))
        transformed = prepare_shirt_image(original, size=8)
        self.assertEqual(transformed.size, (8, 8))
        self.assertEqual(transformed.getpixel((4, 0)), BACKGROUND)
        self.assertEqual(transformed.getpixel((4, 3)), (15, 65, 120))

    def test_loader_reads_transparent_crop(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "shirt.png"
            Image.new("RGBA", (10, 20), (12, 50, 100, 255)).save(path)
            loaded = load_shirt_image(path)
            self.assertEqual(loaded.size, (IMAGE_SIZE, IMAGE_SIZE))
            self.assertEqual(loaded.getpixel((112, 112)), (12, 50, 100))

    def test_dataset_requires_matching_nonempty_class_folders(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split in ("train", "val"):
                for label in ("pink", "blue"):
                    folder = root / split / label
                    folder.mkdir(parents=True)
                    (folder / "capture.png").touch()
            self.assertEqual(validate_dataset(root), ["blue", "pink"])
            (root / "val" / "green").mkdir()
            with self.assertRaises(ValueError):
                validate_dataset(root)
            (root / "val" / "green" / "capture.png").touch()
            with self.assertRaisesRegex(ValueError, "same shirt classes"):
                validate_dataset(root)

    def test_batch_prediction_finds_only_segmentation_crops(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("photo1.jpg", "photo2.jpg"):
                (root / name).mkdir()
                (root / name / "mask.png").touch()
                (root / name / "overlay.png").touch()
            crop = root / "photo2.jpg" / "shirt.png"
            crop.touch()
            self.assertEqual(find_shirt_crops(root), [crop])
            self.assertEqual(find_shirt_crops(crop), [crop])

    def test_checkpoint_keeps_training_class_order(self):
        saved = {
            "architecture": ARCHITECTURE, "image_size": IMAGE_SIZE,
            "classes": ["pink", "blue"],
        }
        self.assertEqual(checkpoint_classes(saved), ["pink", "blue"])
        saved["classes"] = ["pink", "pink"]
        with self.assertRaises(ValueError):
            checkpoint_classes(saved)

    @unittest.skipUnless(
        importlib.util.find_spec("torch") and importlib.util.find_spec("torchvision"),
        "PyTorch and TorchVision are not installed",
    )
    def test_resnet_has_seven_outputs_and_only_head_is_trainable(self):
        import torch

        model = make_model(7, pretrained=False).eval()
        trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
        self.assertEqual(trainable, ["fc.weight", "fc.bias"])
        with torch.inference_mode():
            result = model(torch.zeros((1, 3, IMAGE_SIZE, IMAGE_SIZE)))
        self.assertEqual(tuple(result.shape), (1, 7))


if __name__ == "__main__":
    unittest.main()
