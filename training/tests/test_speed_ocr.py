"""Unit tests for speed region validation and the MLP input representation."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from speed_ocr import load_region, speed_features


class SpeedFeatureTests(unittest.TestCase):
    def test_missing_is_not_zero_speed(self):
        np.testing.assert_array_equal(speed_features(None), [0, 0])
        np.testing.assert_array_equal(speed_features(0), [0, 1])

    def test_normalization_and_clipping(self):
        np.testing.assert_allclose(speed_features(100), [0.5, 1])
        np.testing.assert_allclose(speed_features(200), [1, 1])
        np.testing.assert_allclose(speed_features(500), [2, 1])

    def test_region_load_and_reject_invalid_box(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "speed_region.json"
            self.assertIsNone(load_region(Path(temp)))
            path.write_text(json.dumps({"box": [0.8, 0.8, 0.1, 0.1], "unit": "mph"}))
            self.assertEqual(load_region(Path(temp))["unit"], "mph")
            path.write_text(json.dumps({"box": [0.8, 0.8, 0.5, 0.5], "unit": "km/h"}))
            with self.assertRaises(ValueError):
                load_region(Path(temp))


if __name__ == "__main__":
    unittest.main()
