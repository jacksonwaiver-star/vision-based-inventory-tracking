import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from ml.object_segmentation import find_images, mask_from_labels, save_outputs, shirt_label_id


class ObjectSegmentationTests(unittest.TestCase):
    def test_class_lookup(self):
        self.assertEqual(shirt_label_id({"0": "Background", "4": "Upper-clothes"}), 4)
        with self.assertRaises(ValueError):
            shirt_label_id({0: "Background"})

    def test_binary_mask_resized_to_source_dimensions(self):
        labels = np.array([[0, 4], [6, 4]])
        mask = mask_from_labels(labels, 4, (4, 6))
        self.assertEqual(mask.size, (4, 6))
        self.assertEqual(set(np.unique(np.asarray(mask))), {0, 255})
        self.assertEqual(mask.histogram()[255], 12)
        with self.assertRaises(ValueError):
            mask_from_labels(np.zeros((2, 2, 2)), 4, (4, 6))

    def test_crop_preserves_original_color_and_transparency(self):
        image = Image.new("RGB", (4, 3), (25, 50, 75))
        mask = Image.new("L", image.size)
        mask.putpixel((1, 0), 255)
        mask.putpixel((2, 2), 255)
        with tempfile.TemporaryDirectory() as directory:
            result = save_outputs(image, mask, Path(directory), "clean_0001.jpg")
            result_dir = Path(directory) / "clean_0001.jpg"
            self.assertEqual(result["status"], "shirt_mask_found")
            self.assertEqual(result["bounding_box"], [1, 0, 3, 3])
            self.assertAlmostEqual(result["mask_fraction"], 2 / 12)
            with Image.open(result_dir / "shirt.png") as shirt:
                self.assertEqual(shirt.size, (2, 3))
                self.assertEqual(shirt.getpixel((0, 0)), (25, 50, 75, 255))
                self.assertEqual(shirt.getpixel((1, 0)), (25, 50, 75, 0))
            with Image.open(result_dir / "overlay.png") as overlay:
                self.assertEqual(overlay.getpixel((0, 0)), (25, 50, 75))
                self.assertNotEqual(overlay.getpixel((1, 0)), (25, 50, 75))
            self.assertEqual(json.loads((result_dir / "result.json").read_text()), result)

    def test_no_detection_removes_stale_crop(self):
        image = Image.new("RGB", (10, 10))
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            save_outputs(image, Image.new("L", image.size, 255), output, "photo.jpg")
            empty_mask = Image.new("L", image.size, 0)
            result = save_outputs(image, empty_mask, output, "photo.jpg")
            self.assertEqual(result["status"], "no_reliable_mask")
            self.assertIsNone(result["shirt_crop"])
            self.assertFalse((output / "photo.jpg" / "shirt.png").exists())
            self.assertTrue((output / "photo.jpg" / "mask.png").is_file())

    def test_area_threshold(self):
        image = Image.new("RGB", (20, 20))
        mask = Image.new("L", image.size)
        mask.putpixel((3, 4), 255)
        with tempfile.TemporaryDirectory() as directory:
            result = save_outputs(image, mask, Path(directory), "photo.jpg", min_area=0.01)
            self.assertEqual(result["status"], "no_reliable_mask")

    def test_input_directory_excludes_subfolders_and_other_files(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "one.JPG").touch()
            (folder / "two.png").touch()
            (folder / "notes.txt").touch()
            (folder / "nested.jpg").mkdir()
            self.assertEqual([p.name for p in find_images(folder)], ["one.JPG", "two.png"])
            self.assertEqual(find_images(folder / "one.JPG"), [folder / "one.JPG"])


if __name__ == "__main__":
    unittest.main()
