import unittest

import numpy as np

from thermalvision.inference import decode, preprocess


class InferenceTests(unittest.TestCase):
    def test_letterbox_and_decoding_restore_original_coordinates_and_nms(self):
        image = np.zeros((50, 100, 3), np.uint8)
        batch, meta = preprocess(image, 100)
        self.assertEqual(batch.shape, (1, 3, 100, 100))
        raw = np.array([[[50, 50], [50, 50], [20, 20], [20, 20], [0.9, 0.8]]], np.float32)
        det = decode(raw, meta, confidence=0.25, iou=0.5)
        self.assertEqual(det.shape, (1, 6))
        np.testing.assert_allclose(det[0, :4], [40, 15, 60, 35])

    def test_threshold_and_empty_outputs(self):
        _, meta = preprocess(np.zeros((64, 64, 6), np.uint8), 64)
        self.assertEqual(decode(np.zeros((1, 5, 1)), meta).shape, (0, 6))
        with self.assertRaises(ValueError):
            preprocess(np.zeros((64, 64, 4), np.uint8), 64)


if __name__ == "__main__":
    unittest.main()
