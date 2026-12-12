"""Fast pure-feature tests: no network or YOLO weights needed."""
import unittest
import numpy as np
from training.mlp_pipeline import SLOTS, encode_boxes, parse_keys, COCO_CLASSES, compact_features, road_boundaries, ROAD_FEATURES


class MLPFeaturesTests(unittest.TestCase):
    def test_exact_fifteen_slots(self):
        classes = 4
        features = encode_boxes([], 640, 360, classes)
        self.assertEqual(features.shape, (15 * (classes + 6),))
        self.assertTrue(np.all(features == 0))

    def test_presence_and_normalized_geometry(self):
        features = encode_boxes([(2, .9, 64, 36, 192, 108)], 640, 360, 4)
        matrix = features.reshape(SLOTS, -1)
        self.assertEqual(matrix[0, 2], 1)
        np.testing.assert_allclose(matrix[0, 4:], [.2, .2, .2, .2, .9, 1], atol=1e-6)
        self.assertEqual(matrix[1, -1], 0)

    def test_top_fifteen_by_confidence(self):
        detections = [(0, i / 100, i, 0, i + 1, 4) for i in range(25)]
        features = encode_boxes(detections, 100, 100, 1).reshape(SLOTS, -1)
        self.assertEqual(int(features[:, -1].sum()), 15)
        self.assertAlmostEqual(features[0, -2], .24, places=5)
        self.assertAlmostEqual(features[-1, -2], .10, places=5)

    def test_invalid_boxes_do_not_claim_slots(self):
        data = [(0, .9, 20, 20, 20, 50), (5, .99, 0, 0, 30, 30),
                (0, .7, 5, 6, 8, 10)]
        output = encode_boxes(data, 100, 100, 1).reshape(SLOTS, -1)
        self.assertEqual(output[0, -1], 1)
        self.assertEqual(output[1, -1], 0)

    def test_order_deterministic(self):
        items = [(1, .7, 50, 20, 70, 50), (0, .7, 10, 20, 30, 40)]
        np.testing.assert_array_equal(
            encode_boxes(items, 100, 100, 3),
            encode_boxes(items[::-1], 100, 100, 3))

    def test_arrow_keys_and_class_vocabulary(self):
        self.assertEqual(parse_keys("126,125,123,124"), [126, 125, 123, 124])
        self.assertEqual(len(COCO_CLASSES), 80)
        with self.assertRaises(ValueError):
            parse_keys("126,126,123,124")

    def test_pruned_classes_and_unknown_live_classes(self):
        full = encode_boxes([(1, .9, 0, 0, 20, 20),
                             (3, .8, 30, 30, 60, 60)], 100, 100, 5)
        reduced = compact_features(full, 5, [1, 3])
        self.assertEqual(reduced.size, 15 * (2 + 6))
        self.assertEqual(reduced.reshape(15, 8)[0, 0], 1)
        self.assertEqual(reduced.reshape(15, 8)[1, 1], 1)
        unknown = encode_boxes([(4, .9, 0, 0, 20, 20)], 100, 100, 5)
        compact_unknown = compact_features(unknown, 5, [1, 3]).reshape(15, 8)
        self.assertEqual(compact_unknown[0, :2].sum(), 0)
        self.assertEqual(compact_unknown[0, -1], 1)

    def test_road_boundary_shape_and_missing_row(self):
        mask = np.zeros((100, 100), dtype=np.uint8)
        for y in range(100):
            half_width = 5 + y // 5
            mask[y, 50-half_width:50+half_width] = 1
        result = road_boundaries(mask).reshape(5, 3)
        self.assertEqual(result.size, ROAD_FEATURES)
        self.assertTrue(np.all(result[:, 2] == 1))
        self.assertGreater(result[0, 1] - result[0, 0],
                           result[-1, 1] - result[-1, 0])
        mask[89:92] = 0
        self.assertEqual(road_boundaries(mask).reshape(5, 3)[0, 2], 0)

    def test_compaction_preserves_road_features(self):
        raw = np.concatenate((encode_boxes([], 100, 100, 5),
                              np.arange(ROAD_FEATURES, dtype=np.float32)))
        compact = compact_features(raw, 5, [], road=True)
        self.assertEqual(compact.size, 15 * 6 + ROAD_FEATURES)
        np.testing.assert_array_equal(compact[-ROAD_FEATURES:],
                                      np.arange(ROAD_FEATURES))


if __name__ == "__main__":
    unittest.main()
