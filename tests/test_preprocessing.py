import unittest

import numpy as np

from thermalvision.preprocessing import normalize_uint8, quality_metrics


class PreprocessingTests(unittest.TestCase):
    def test_constant_and_high_bit_depth_mapping(self):
        np.testing.assert_array_equal(
            normalize_uint8(np.full((4, 4), 500, np.uint16)), np.zeros((4, 4), np.uint8)
        )
        mapped = normalize_uint8(np.array([[0, 65535]], np.uint16))
        np.testing.assert_array_equal(mapped, [[0, 255]])

    def test_constant_image_has_zero_entropy_and_gradient(self):
        metrics = quality_metrics(np.zeros((8, 8), np.uint8))
        self.assertEqual(metrics["entropy"], 0)
        self.assertEqual(metrics["mean_gradient"], 0)


if __name__ == "__main__":
    unittest.main()
