import unittest

import numpy as np

from core import encode, build_plan, validate_plan, FEATURE_COUNT, FEATURES_PER_SLOT, CLASSES


class CoreTests(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(len(encode([], 100, 100)), FEATURE_COUNT)
        self.assertTrue(np.all(encode([], 100, 100) == 0))

    def test_box(self):
        output = encode([(CLASSES[0], .9, 10, 20, 30, 60)], 100, 100)
        row = output.reshape(-1, FEATURES_PER_SLOT)[0]
        self.assertAlmostEqual(row[len(CLASSES)], .2)
        self.assertAlmostEqual(row[len(CLASSES) + 1], .4)
        self.assertEqual(row[-1], 1)

    def test_plan(self):
        plan = build_plan([(1.2, 'left', True), (1.6, 'left', False)], 1.0, 2)
        self.assertEqual(len(plan), 10)
        self.assertEqual(plan[0][1:3], ['left', True])
        self.assertEqual(plan[1][1:3], ['left', False])
        self.assertEqual(plan[2][1], 'none')
        self.assertEqual(validate_plan(plan), plan)

    def test_padding_is_valid(self):
        plan = build_plan([], 0, 2)
        self.assertEqual(validate_plan(plan), plan)


if __name__ == '__main__':
    unittest.main()
