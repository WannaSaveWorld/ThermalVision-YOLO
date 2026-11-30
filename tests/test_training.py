import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from thermalvision.training import DetectionDataset, collate, train


class TrainingTests(unittest.TestCase):
    def test_checkpoint_can_resume_optimizer_and_loss_history(self):
        import torch

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "images/train").mkdir(parents=True)
            (p / "labels/train").mkdir(parents=True)
            for i in range(2):
                Image.new("RGB", (64, 64)).save(p / f"images/train/{i}.png")
                (p / f"labels/train/{i}.txt").write_text("0 0.5 0.5 0.2 0.2")
            config = {
                "images": str(p / "images/train"),
                "device": "cpu",
                "imgsz": 64,
                "batch": 2,
                "epochs": 1,
                "limit": 2,
                "output": str(p / "runs"),
            }
            first = train(config)
            checkpoint = Path(first["output"]) / "last.pt"
            saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
            self.assertIn("optimizer_state", saved)
            resumed = train(dict(config, epochs=2, resume=str(checkpoint)))
            self.assertEqual(len(resumed["history"]), 2)
            self.assertEqual(resumed["history"][-1]["epoch"], 2)

    def test_resume_preserves_best_metric_and_validation_history(self):
        from unittest.mock import patch

        import torch

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "images/train").mkdir(parents=True)
            (p / "labels/train").mkdir(parents=True)
            for i in range(2):
                Image.new("RGB", (64, 64)).save(p / f"images/train/{i}.png")
                (p / f"labels/train/{i}.txt").write_text("0 0.5 0.5 0.2 0.2")
            cfg = {
                "images": str(p / "images/train"),
                "val_images": str(p / "images/train"),
                "device": "cpu",
                "imgsz": 64,
                "batch": 2,
                "epochs": 1,
                "limit": 2,
                "output": str(p / "runs"),
            }
            # Replace the costly metric calculation only; train and checkpoint I/O remain real.
            with patch("thermalvision.evaluation.evaluate", return_value={"mAP50_95": 0.7}):
                first = train(cfg)
            last = Path(first["output"]) / "last.pt"
            original = torch.load(last, map_location="cpu", weights_only=False)
            self.assertEqual(original["history"][-1]["val_map50_95"], 0.7)
            with patch("thermalvision.evaluation.evaluate", return_value={"mAP50_95": 0.4}):
                second = train(dict(cfg, epochs=2, resume=str(last)))
            best = torch.load(Path(second["output"]) / "best.pt", map_location="cpu", weights_only=False)
            self.assertEqual(best["epoch"], 1)
            self.assertEqual(best["best_metric"], 0.7)

    def test_nonpositive_limit_cannot_bypass_training_guard(self):
        for limit in [0, -1, 1.5, True]:
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                train({"limit": limit})

    def test_high_bit_depth_single_image_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "images/train").mkdir(parents=True)
            (p / "labels/train").mkdir(parents=True)
            Image.fromarray(np.full((4, 4), 4095, np.uint16)).save(p / "images/train/high.png")
            (p / "labels/train/high.txt").write_text("0 0.5 0.5 0.2 0.2")
            with self.assertRaises(ValueError):
                DetectionDataset(p / "images/train", 64)[0]

    def test_fractional_or_out_of_range_class_id_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "images/train").mkdir(parents=True)
            (p / "labels/train").mkdir(parents=True)
            Image.new("RGB", (64, 64)).save(p / "images/train/a.png")
            for cls in ["0.5", "-1", "2"]:
                (p / "labels/train/a.txt").write_text(cls + " 0.5 0.5 0.2 0.2")
                with self.subTest(cls=cls), self.assertRaises(ValueError):
                    DetectionDataset(p / "images/train", 64, nc=1)[0]

    def test_pair_loader_letterbox_transforms_boxes_and_collates(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            for modality in ["visible", "infrared"]:
                (p / modality / "images/train").mkdir(parents=True)
                (p / modality / "labels/train").mkdir(parents=True)
                Image.new("RGB", (100, 50)).save(p / modality / "images/train/a.jpg")
                (p / modality / "labels/train/a.txt").write_text("0 0.5 0.5 0.2 0.4")
            ds = DetectionDataset(p / "visible/images/train", 100, paired=True)
            sample = ds[0]
            batch = collate([sample, sample])
            self.assertEqual(tuple(batch["img"].shape), (2, 6, 100, 100))
            np.testing.assert_allclose(
                batch["bboxes"].numpy(), [[0.5, 0.5, 0.2, 0.2], [0.5, 0.5, 0.2, 0.2]], atol=1e-6
            )
            self.assertEqual(batch["batch_idx"].tolist(), [0.0, 1.0])


if __name__ == "__main__":
    unittest.main()
