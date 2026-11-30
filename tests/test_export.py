import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from thermalvision.export import export_onnx
from thermalvision.inference import Detector
from thermalvision.models import RGBTDetectionModel


class ExportTests(unittest.TestCase):
    def test_custom_six_channel_onnx_matches_pytorch(self):
        with tempfile.TemporaryDirectory() as td:
            torch.manual_seed(3)
            model = RGBTDetectionModel(nc=1, fusion="adaptive").eval()
            checkpoint = Path(td) / "test.pt"
            path = Path(td) / "test.onnx"
            torch.save({"thermalvision": True, "model": model}, checkpoint)
            export_onnx(checkpoint, path, size=64, device="cpu")
            detector = Detector(path, backend="onnx", device="cpu")
            batch = np.random.default_rng(3).random((1, 6, 64, 64), dtype=np.float32)
            with torch.no_grad():
                expected = model(torch.from_numpy(batch))[0].numpy()
            np.testing.assert_allclose(detector.forward(batch), expected, rtol=1e-3, atol=1e-3)


if __name__ == "__main__":
    unittest.main()
