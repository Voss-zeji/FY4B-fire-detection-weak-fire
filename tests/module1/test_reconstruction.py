"""Reconstruction calibration must preserve missing support on the 2 km grid."""

import unittest

import numpy as np

from module1.observations import Band
from module3.reconstruction import _temperature


class ReconstructionTests(unittest.TestCase):
    def test_fractional_dn_calibration_preserves_invalid_support(self):
        radiance = np.array([[11., 9., 13.], [17., -1., 11.]], dtype=np.float32)
        supported = np.array([[True, True, True], [True, True, False]])
        band = Band(radiance, radiance, np.zeros_like(supported),
                    np.array([250., 270., np.nan, 310.]), 2., 8.)

        temperature = _temperature(radiance, supported, band)

        np.testing.assert_array_equal(temperature, [[np.nan, 260., np.nan], [np.nan, np.nan, np.nan]])
        self.assertEqual(temperature.dtype, np.float32)
