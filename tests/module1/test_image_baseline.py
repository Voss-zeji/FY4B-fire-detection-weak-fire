"""CPU-only checks using synthetic native-grid development samples."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from module1 import image_baseline as image
from module1.learn import Frame
from module1.supervised import Sample


class ImageBaselineTest(unittest.TestCase):
    def test_paired_training_loading_scores_and_thresholds(self):
        rng = np.random.default_rng(42)
        data = {}
        for i, phase in enumerate(image.PHASES):
            fine = rng.normal(size=(13, 64, 64)).astype("f4")
            coarse = rng.normal(size=(6, 32, 32)).astype("f4")
            fine[11] = coarse[3] = 1
            pos = fine[0] > 1
            frame = Frame("2026-03-19T06:00:00Z", fine, coarse, fine[11].astype(bool),
                          pos, fine[0], fine[0], {})
            sample = Sample(frame, ~pos, (~pos) & (fine[0] < -1))
            data[phase] = {k: [replace(sample, frame=replace(frame, baseline={}))]
                           for k in ("train", "calibration", "holdout")}

        def cpu_check(patches, seed, model):
            for phase, (s, mask, y, x) in zip(image.PHASES, patches, strict=True):
                original = data[phase]["train"][0]
                np.testing.assert_array_equal(s.frame.fine, original.frame.fine[[0, 11]])
                np.testing.assert_array_equal(s.frame.coarse, original.frame.coarse[[0, 3]])
            return model.eval(), {}

        with TemporaryDirectory() as temp, patch.object(image, "train_patches", cpu_check):
            directory = Path(temp)
            records = image.train(data, directory, 1, [913])
            report = {"weights": records}
            models = image.load_models(report, directory, "cpu")
            for phase in image.PHASES:
                sample = data[phase]["train"][0]
                frame = sample.frame
                scores = image.image_scores(frame, models, phase)
                self.assertEqual(set(scores), set(image.METHODS))
                x = image.forest_pixels(frame, frame.eligible)
                reference = image.fit_forest([sample], 913).predict_proba(x)[:, 1]
                np.testing.assert_allclose(scores["raw_rf"].ravel(), reference, atol=1e-7)
                fine = np.full_like(frame.fine, np.nan)
                coarse = np.full_like(frame.coarse, np.nan)
                fine[[0, 11]] = frame.fine[[0, 11]]
                coarse[[0, 3]] = frame.coarse[[0, 3]]
                changed = replace(frame, fine=fine, coarse=coarse, positive=None,
                                  lag=None, frp=None, baseline=None, scan=None)
                for key, value in image.image_scores(changed, models, phase).items():
                    self.assertEqual(value.shape, frame.eligible.shape)
                    self.assertEqual(value.dtype, np.float32)
                    np.testing.assert_array_equal(value, scores[key])
            results = image.evaluate(data, models)
            for group in results.values():
                self.assertEqual(set(group), set(image.METHODS))
                for levels in group.values():
                    self.assertEqual(set(levels), {"1000", "5000"})
            records["raw_unet"][0]["sha256"] = "bad"
            with self.assertRaisesRegex(ValueError, "checksum"):
                image.load_models(report, directory, "cpu")
