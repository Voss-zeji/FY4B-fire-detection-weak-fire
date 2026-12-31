import unittest

import numpy as np

from module1.observations import FULL_SIZE
from module1.reference import project_grid
from module3.position import match
from module3.subpixel import _pairs, coordinates, offsets


class SubpixelTests(unittest.TestCase):
    def test_centered_clamped_reflection_and_missing_neighborhood(self):
        image = np.zeros((7, 7))
        image[4, 3] = 12
        image[3, 2] = 8
        row = col = np.array([3])
        move = offsets(image, None, row, col, [2.])
        np.testing.assert_allclose(move, [[.35, -.35]])
        reflected = offsets(image[:, ::-1], None, row, col, [2.])
        np.testing.assert_allclose(reflected, move * [1, -1])
        np.testing.assert_array_equal(offsets(np.zeros_like(image), None, row, col, [2.]), 0)
        ff = np.array([2700])
        lat, lon = coordinates(ff, ff, move)
        np.testing.assert_allclose(project_grid(lon, lat, "1050"), [[2700.35], [2699.65]])

        image[4, 3] = np.nan
        move = offsets(image, None, row, col, [2.])
        native = (np.array([.013]), np.array([105.013]))
        np.testing.assert_array_equal(coordinates(ff, ff, move, native), native)

    def test_native_assignment_maximizes_cardinality_and_does_not_wrap(self):
        code = 100*FULL_SIZE+100
        truth = {code:(30., 105., True, False), code+2:(30., 105.01, True, False)}
        alerts = {code+1:(30., 105.01), code+3:(30., 105.03)}
        self.assertEqual(_pairs(truth, alerts), {code:code+1, code+2:code+3})
        self.assertEqual(set(_pairs(truth, alerts)), set(match(truth, alerts)))

        first = 101*FULL_SIZE
        self.assertEqual(_pairs({first-1:(30., 105., True, False)}, {first:(30., 105.)}), {})
