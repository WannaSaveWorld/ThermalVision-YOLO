import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from thermalvision.data import coco_to_yolo, flip_pair, paired_image, prepare_llvip


class DataTests(unittest.TestCase):
    def test_sparse_category_mapping_clipping_and_invalid_box_report(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            source = p / "labels.json"
            source.write_text(
                json.dumps(
                    {
                        "categories": [{"id": 7, "name": "person"}, {"id": 19, "name": "car"}],
                        "images": [{"id": 1, "file_name": "frame.jpg", "width": 100, "height": 50}],
                        "annotations": [
                            {"image_id": 1, "category_id": 19, "bbox": [-5, 0, 25, 25]},
                            {"image_id": 1, "category_id": 7, "bbox": [2, 2, -1, 3]},
                        ],
                    }
                )
            )
            report = coco_to_yolo(source, p / "out", [7, 19])
            values = (p / "out/frame.txt").read_text().split()
            self.assertEqual(values[0], "1")
            np.testing.assert_allclose(list(map(float, values[1:])), [0.1, 0.25, 0.2, 0.5])
            self.assertEqual(report["invalid_boxes"], 1)

    def test_pair_channel_order_and_synchronized_flip(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            rgb = np.zeros((3, 4, 3), np.uint8)
            rgb[:, :, 0] = 10
            ir = np.arange(12, dtype=np.uint8).reshape(3, 4)
            Image.fromarray(rgb).save(p / "rgb.png")
            Image.fromarray(ir).save(p / "ir.png")
            pair = paired_image(p / "rgb.png", p / "ir.png")
            self.assertEqual(pair.shape, (3, 4, 6))
            np.testing.assert_array_equal(pair[:, :, 0], 10)
            np.testing.assert_array_equal(pair[:, :, 3], ir)
            flipped, boxes = flip_pair(pair, np.array([[0.2, 0.5, 0.1, 0.4]], np.float32))
            np.testing.assert_array_equal(flipped, pair[:, ::-1, :])
            self.assertAlmostEqual(float(boxes[0, 0]), 0.8, places=6)

    def test_missing_pair_and_mismatched_shape_fail(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            Image.new("RGB", (4, 3)).save(p / "rgb.png")
            with self.assertRaises(FileNotFoundError):
                paired_image(p / "rgb.png", p / "missing.png")
            Image.new("L", (3, 3)).save(p / "ir.png")
            with self.assertRaises(ValueError):
                paired_image(p / "rgb.png", p / "ir.png")

    def test_untrusted_coco_path_cannot_escape_output(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            source = p / "labels.json"
            source.write_text(
                json.dumps(
                    {
                        "categories": [{"id": 7, "name": "person"}],
                        "images": [{"id": 1, "file_name": "../escape.jpg", "width": 100, "height": 50}],
                        "annotations": [],
                    }
                )
            )
            with self.assertRaises(ValueError):
                coco_to_yolo(source, p / "out", [7])

    def test_llvip_converts_xml_and_holds_out_sequence(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            raw = p / "raw"
            for split, names in [("train", ["010001", "010002", "020001", "020002"]), ("test", ["190001"])]:
                for name in names:
                    for modality in ["visible", "infrared"]:
                        folder = raw / modality / split
                        folder.mkdir(parents=True, exist_ok=True)
                        Image.new("RGB", (100, 50)).save(folder / (name + ".jpg"))
                    ann = raw / "Annotations"
                    ann.mkdir(exist_ok=True)
                    (ann / (name + ".xml")).write_text(
                        "<annotation><object><name>person</name><bndbox><xmin>11</xmin><ymin>6</ymin><xmax>30</xmax><ymax>25</ymax></bndbox></object></annotation>"
                    )
            report = prepare_llvip(raw, p / "out", seed=42)
            self.assertEqual(report["counts"], {"train": 2, "val": 2, "test": 1})
            manifest = json.loads((p / "out/manifest.json").read_text())
            train = {x[:2] for x in manifest["train"]}
            val = {x[:2] for x in manifest["val"]}
            self.assertFalse(train & val)
            with self.assertRaises(FileExistsError):
                prepare_llvip(raw, p / "out")


if __name__ == "__main__":
    unittest.main()
