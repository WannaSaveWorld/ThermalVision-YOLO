import unittest

import numpy as np

from thermalvision.tracking import create_tracker, update_tracker


class TrackingTests(unittest.TestCase):
    def test_consecutive_detections_keep_identity(self):
        tracker = create_tracker(25)
        a = update_tracker(tracker, np.array([[10, 10, 30, 40, 0.9, 0]], np.float32), (100, 100))
        b = update_tracker(tracker, np.array([[11, 10, 31, 40, 0.9, 0]], np.float32), (100, 100))
        self.assertEqual(len(a), 1)
        self.assertEqual(len(b), 1)
        self.assertEqual(a[0, 4], b[0, 4])


if __name__ == "__main__":
    unittest.main()
