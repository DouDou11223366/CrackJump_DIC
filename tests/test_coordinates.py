"""Check the public coordinate conventions with synthetic observations."""

import unittest

import numpy as np

from crackjump.evaluation import common_row_mae, relative_displacement
from crackjump.io import normalized_image


class CoordinatesTest(unittest.TestCase):
    def test_equal_rigid_motions_cancel(self):
        shift = [[1.2, .25], [1.2, .25]]
        np.testing.assert_array_equal(relative_displacement(shift, shift), np.zeros((2, 2)))

    def test_projected_lips_cross_the_same_target_row(self):
        y = np.arange(50.)
        slope = .7
        left = np.column_stack((slope*y + 4., y + 5.))
        right = np.column_stack((slope*y + 9., y + 8.))
        rows = np.arange(14., 26.)
        observed = .5 * (slope*(rows-5.)+4. + slope*(rows-8.)+9.)
        scores, support = common_row_mae(rows, observed, {"model": (left, right)})
        self.assertTrue(support.all())
        self.assertLess(scores["model"], 1e-12)

    def test_score_support_is_shared_across_methods(self):
        left = [[2., 0.], [2., 10.]]
        right = [[4., 0.], [4., 10.]]
        short_right = [[6., 6.], [6., 10.]]
        rows = [1., 5., 7., 9.]
        scores, support = common_row_mae(
            rows, [90., 90., 3., 3.], {"first": (left, right), "second": (left, short_right)}
        )
        np.testing.assert_array_equal(support, [False, False, True, True])
        self.assertEqual(scores, {"first": 0., "second": 1.})

    def test_normalize_camera_counts(self):
        counts = np.array([[0, 4095]], dtype=np.uint16)
        np.testing.assert_array_equal(normalized_image(counts, 4095), [[0., 1.]])


if __name__ == "__main__":
    unittest.main()
