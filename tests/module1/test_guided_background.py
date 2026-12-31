"""Guard the C13 projection and quiet, causal history contract."""

import unittest

import numpy as np

from module1.observations import Band, block_mean
from module1.rule import parent_to_child
from module3 import guided_background, task_sr


class TestGuidedBackground(unittest.TestCase):
    def test_projection_history_and_lut(self):
        coarse = (2. + np.arange(64, dtype="f4").reshape(8, 8)*.05)
        coarse[0, 0] = np.nan
        band = Band(200 + 10*coarse, coarse, np.zeros(coarse.shape, bool),
                    200 + .1*np.arange(1000), .01, 0.)
        spec = {"spatial": np.array([1., 0., 0.]), "guided": np.array([1., 0.])}
        temporal = np.zeros((8, 16, 16), "f4")
        core = np.s_[8:10, 8:10]
        temporal[:2, *core] = np.array([[2., -2.], [-2., 2.]])/8
        temporal[4:6, *core] = 1.

        out = guided_background.reconstruct(band, temporal, spec)
        self.assertEqual(tuple(out), guided_background.ARMS)
        for values in out.values():
            self.assertEqual(values.shape, (16, 16))
            self.assertTrue(np.isnan(values[:2, :2]).all())
            radiance = (values - 200)/10
            parent = block_mean(radiance)
            support = np.isfinite(parent)
            np.testing.assert_allclose(parent[support], coarse[support], atol=2e-6, rtol=0)
            self.assertLessEqual(np.nanmax(np.abs(radiance - parent_to_child(coarse))),
                                 task_sr.DETAIL_LIMIT + 2e-6)
        self.assertFalse(np.array_equal(out["spatial"][core], out["guided"][core]))

        for rejected in (np.nan, 8./8):
            broken = temporal.copy()
            broken[0, 8, 8] = rejected
            out = guided_background.reconstruct(band, broken, spec)
            np.testing.assert_array_equal(out["spatial"], out["guided"])
        unseen = temporal.copy()
        unseen[4, 8, 8] = 0
        out = guided_background.reconstruct(band, unseen, spec)
        np.testing.assert_array_equal(out["spatial"], out["guided"])

    def test_synthetic_history_rejects_bad_fine_samples_before_aggregation(self):
        temporal = np.zeros((8, 8, 8), "f4")
        temporal[4:6, :4, :4] = 1.
        temporal[:2, :2, :2] = .5
        detail = guided_background.history(temporal, (4, 4), degradation=2)
        np.testing.assert_array_equal(detail[:2, :2], [[3., -1.], [-1., -1.]])
        temporal[0, 0, 0] = 1.
        np.testing.assert_array_equal(guided_background.history(temporal, (4, 4), degradation=2),
                                      np.zeros((4, 4)))
