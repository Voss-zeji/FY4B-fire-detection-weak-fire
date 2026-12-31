import unittest

from pyproj import Transformer

from module1.observations import FULL_SIZE
from module1.reference import GEOS_HEIGHT, NOMINAL_GRID_STEP_RAD, nominal_geos_crs
from module3.position import _centroids, match


class PositionTests(unittest.TestCase):
    def test_frp_centroid_and_sensitivity_flags(self):
        row, col = 2730, 2735
        code = row * FULL_SIZE + col
        center = (FULL_SIZE - 1) / 2
        step = GEOS_HEIGHT * NOMINAL_GRID_STEP_RAD
        inverse = Transformer.from_crs(nominal_geos_crs("1050"), 4326, always_xy=True)

        def point(x):
            return inverse.transform((x - center) * step, (center - row) * step)

        edge = point(col + .4)
        self.assertEqual(_centroids({code: (300., {edge: 0.})})[code][2:], (True, True))
        lat, lon, single, boundary = _centroids({code: (299., {point(col - .4): 1., edge: 3.})})[code]
        expected_lon, expected_lat = point(col + .2)
        self.assertAlmostEqual(lon, expected_lon)
        self.assertAlmostEqual(lat, expected_lat)
        self.assertEqual((single, boundary), (False, False))

    def test_maximum_cardinality_precedes_minimum_distance(self):
        origin = 100 * FULL_SIZE + 100
        refs = {origin: (30., 105., True, False), origin + 2: (30., 105.01, True, False)}
        alerts = {origin + 1: (30., 105.01), origin + 3: (30., 105.03)}
        distances = match(refs, alerts)
        self.assertEqual(set(distances), set(refs))
        self.assertTrue(all(value > 0 for value in distances.values()))

    def test_minimum_distance_with_no_grid_wrapping(self):
        edge = FULL_SIZE - 1
        refs = {edge - 1: (30., 105., True, False), edge: (30., 105.01, True, False)}
        alerts = {edge - 1: (30., 105.01), edge: (30., 105.), edge + 1: (30., 105.01)}
        self.assertEqual(match(refs, alerts), {edge - 1: 0., edge: 0.})
        self.assertEqual(match(refs, {edge + 1: (30., 105.01)}), {})
