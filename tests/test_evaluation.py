import unittest

import numpy as np

from thermalvision.evaluation import match_detections


class EvaluationTests(unittest.TestCase):
    def test_duplicate_predictions_match_once_and_wrong_class_is_false_positive(self):
        gt = np.array([[0, 0, 0, 10, 10]], np.float32)
        pred = np.array([[0, 0, 10, 10, 0.9, 0], [0, 0, 10, 10, 0.8, 0], [0, 0, 10, 10, 0.7, 1]], np.float32)
        correct = match_detections(gt, pred, np.array([0.5, 0.75]))
        np.testing.assert_array_equal(correct, [[True, True], [False, False], [False, False]])


if __name__ == "__main__":
    unittest.main()
