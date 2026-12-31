import unittest

import numpy as np

from module1.observations import FULL_SIZE
from module1.reference import ReferencePoint
from module3.seasonal_positions import _checked_groups


class SeasonalPositionTests(unittest.TestCase):
    def test_checks_both_new_and_missing_native_matches(self):
        close, farther, adjacent, outside = (FULL_SIZE + col for col in range(4))
        points = {
            code: [ReferencePoint(10., 105., utc, 1, code % FULL_SIZE, "N", frp)]
            for code, utc, frp in ((close, 1300., 3.), (farther, 1400., 12.),
                                   (adjacent, 1870., 4.), (outside, 1300., 1.))
        }
        times = np.array([[1000., 1000.], [1900., 1900.]])
        native = {close, farther, adjacent}
        expected = {close, farther}

        groups = _checked_groups("core", points, times, 0, native, expected, {close}, {close})
        self.assertEqual(set(groups), expected)
        with self.assertRaisesRegex(ValueError, "missing .+, extra .+"):
            _checked_groups("core", points, times, 0, native, {close, adjacent}, {close}, {close})
        with self.assertRaisesRegex(ValueError, "changed near-time cells"):
            _checked_groups("core", points, times, 0, native, expected, {farther}, {close})
        with self.assertRaisesRegex(ValueError, "changed weak-FRP cells"):
            _checked_groups("core", points, times, 0, native, expected, {close}, {farther})
