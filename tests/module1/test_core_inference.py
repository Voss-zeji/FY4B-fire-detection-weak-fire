"""Synthetic checks for the label-free AGRI inference entry point."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from module1.core_inference import core_tiles, infer
from module1.__main__ import combine, dense_scene
from module1.observations import FULL_SIZE, Scan, Window, clm_scan_key


class CoreInferenceTest(unittest.TestCase):
    def test_experimental_budget_uses_only_valid_native_alarms(self):
        from module1.temporal_inference import released_mask

        valid = np.ones((2, 6), dtype=bool)
        valid[1, 4:] = False
        optical = np.zeros(valid.shape)
        optical[0] = 2.
        hot = np.ones(valid.shape)*3
        hot[1, 3] = 0.
        profile = dict(selected=dict(cutoff=1.), baseline=dict(cutoff=1.))
        a = dict(hot=hot, fhs=~valid, positive=~valid)
        day = released_mask(a, valid, optical, "day", profile)
        self.assertEqual(day.sum(), 9)
        self.assertEqual(released_mask(a, valid, optical, "night", profile).sum(), 6)
        self.assertFalse((day & ~valid).any())
        hot[1, 2] = 0.
        self.assertEqual(released_mask(a, valid, optical, "day", profile).sum(), 6)

    def test_dense_rescue_requires_joint_evidence_and_more_physical_detections(self):
        optical = set(range(6))
        physical = set(range(9))
        self.assertTrue(dense_scene(physical, optical))
        self.assertEqual(combine(physical, optical), physical)
        self.assertEqual(combine(set(range(8)), optical), optical)
        self.assertEqual(combine(set(range(2, 15)), optical), optical)
        self.assertFalse(dense_scene(set(), set()))
        self.assertEqual(combine(physical, set()), set())

    def setUp(self):
        start = datetime(2024, 8, 5, 2, tzinfo=timezone.utc)
        self.scan = Scan(start, start + timedelta(minutes=15), "1050", Path("fine"), Path("coarse"))
        self.profile = {"phase": {phase: {"model": None, "selected": {"name": "fake", "cutoff": 0.5}}
                                  for phase in ("day", "night")}}

    def run_inference(self, window, **kwargs):
        return infer(Path("archive"), Path("cloud"), Path("land"), self.scan, window,
                     kwargs.pop("profile", self.profile), **kwargs)

    def test_temporal_inference_rejects_missing_clm_and_skips_joint_zero(self):
        from module1 import temporal_inference as trial

        detector = (None, {}, {}, ({"land": "known"}, {}), None, "abc")
        args = Path("archive"), Path("cloud"), self.scan, Window(128, 128, 64, 64), detector, Path("land")
        with (patch.object(trial, "sha256", return_value="known"),
              patch.object(trial, "index_clm", return_value={}) as lookup,
              patch.object(trial, "thermal_window_quality", return_value={"zero_dn_window": True}),
              patch.object(trial, "replay_window") as replay):
            with self.assertRaisesRegex(ValueError, "Missing target CLM"):
                trial.infer(*args)
            lookup.return_value = {clm_scan_key(self.scan): Path("official.NC")}
            actual = trial.infer(*args)
        replay.assert_not_called()
        self.assertEqual(actual["alerts"], 0)
        self.assertEqual(actual["tiles"][0]["status"], "unusable_joint_zero")

    def test_response_ranker_requires_a_defined_workload(self):
        from module1.temporal_inference import infer as temporal_infer

        args = Path("archive"), Path("cloud"), self.scan, Window(128, 128, 64, 64)
        with self.assertRaisesRegex(ValueError, "requires the released workload"):
            temporal_infer(*args, (None, {"response":{}}, {}, None, None, ""), Path("land"))
        with self.assertRaisesRegex(ValueError, "incompatible response mode"):
            temporal_infer(*args, (None, {}, {}, None, None, ""), Path("land"), response_mode="joint")
        with self.assertRaisesRegex(ValueError, "Reliability ranking"):
            temporal_infer(*args, (None, {"reliability":{}}, {}, None, None, ""), Path("land"))
        with self.assertRaisesRegex(ValueError, "Reliability ranking"):
            temporal_infer(*args, (None, {"reliability":{}}, {}, None, None, ""), Path("land"),
                           workload="released", component="joint")

    def test_fixed_replay_context_and_duplicate_free_crop(self):
        def replay(_archive, _cloud, _land, scan, win, viirs=(), callback=None):
            self.assertFalse(viirs)
            row, col = np.indices((win.height, win.width))
            lat_lon = np.stack(((win.row + row) / 100, (win.col + col) / 100), axis=-1)
            clocks = np.full(win.height, scan.start.timestamp() + 120.)
            raw = SimpleNamespace(scan=scan, row_start=clocks, row_end=clocks)
            decision = SimpleNamespace(features=SimpleNamespace(data=raw))
            callback(decision, [], lat_lon, np.ones(row.shape, dtype=bool))
            return {"read_scan_pairs": [{"nominal_start": "prior", "history_ok": False}]}

        def fields(_decision, coords, land, clear, _edge, phase, _region):
            row = np.rint(coords[..., 0] * 100).astype(int)
            col = np.rint(coords[..., 1] * 100).astype(int)
            panel = land & ((row % 2 == 0) == (phase == "day"))
            selected = np.isin(row, [255, 256]) & np.isin(col, [255, 256])
            # Sensitivity to local context exposes substitutions of the requested clip.
            score = np.where(selected, 1. + coords[0, 0, 0], np.nan)
            return dict(eligible=panel & clear, panel=panel, fake=score)

        layers = np.ones((160, 160), dtype=bool)
        mask = Path("official.NC")
        module = "module1.core_inference"
        with (patch(f"{module}.thermal_window_quality", return_value={"zero_dn_window": False}),
              patch(f"{module}.index_clm", return_value={clm_scan_key(self.scan): mask}),
              patch(f"{module}.clouds", return_value=(layers, ~layers, layers, ~layers)),
              patch(f"{module}.replay_window", side_effect=replay) as runner,
              patch(f"{module}.fields_for_prediction", side_effect=fields),
              patch.dict("sys.modules", {"module1.local_evidence": SimpleNamespace(
                  scores=lambda arrays, _phase, _model: {"fake": arrays["fake"]})})):
            full = self.run_inference(Window(240, 240, 32, 32))
            self.assertEqual(runner.call_count, 4)
            lower = self.run_inference(Window(256, 240, 16, 32))
            upper = self.run_inference(Window(240, 240, 16, 32))
            corner = self.run_inference(Window(256, 256, 16, 16))

        rows = full["detections"]
        self.assertEqual(rows, upper["detections"] + lower["detections"])
        self.assertEqual([(r["row_2km"], r["col_2km"], r["phase"]) for r in rows],
                         [(255, 255, "night"), (255, 256, "night"),
                          (256, 255, "day"), (256, 256, "day")])
        self.assertEqual(corner["detections"], rows[-1:])
        self.assertEqual(corner["tiles"], full["tiles"][-1:])
        self.assertEqual(full["tiles"][0]["missing_history"], ["prior"])
        self.assertEqual(full["clm"], mask.name)

    def test_disk_edge_geometry(self):
        self.assertEqual(list(core_tiles(Window(0, 0, 16, 16))),
                         [(Window(0, 0, 128, 128), Window(0, 0, 160, 160))])
        edge = FULL_SIZE - 16
        self.assertEqual(list(core_tiles(Window(edge, edge, 16, 16))),
                         [(Window(5376, 5376, 120, 120), Window(5336, 5336, 160, 160))])

    def test_unusable_and_invalid_inputs(self):
        module = "module1.core_inference"
        win = Window(128, 128, 16, 16)
        with (patch(f"{module}.index_clm") as clm,
              patch(f"{module}.thermal_window_quality", return_value={"zero_dn_window": True}),
              patch(f"{module}.replay_window") as replay):
            with self.assertRaisesRegex(ValueError, "Unknown inference region"):
                self.run_inference(win, region="unknown")
            with self.assertRaisesRegex(ValueError, "model, method and cutoff"):
                self.run_inference(win, profile={})
            with self.assertRaisesRegex(ValueError, "integer native"):
                self.run_inference(Window(128.0, 128, 16, 16))
            clm.assert_not_called()
            clm.return_value = {}
            with self.assertRaisesRegex(ValueError, "Missing official CLM"):
                self.run_inference(win)
            clm.return_value = {clm_scan_key(self.scan): Path("official.NC")}
            result = self.run_inference(win)
        replay.assert_not_called()
        self.assertFalse(result["detections"])
        self.assertEqual(result["tiles"][0]["status"], "unusable_joint_zero")


if __name__ == "__main__":
    unittest.main()
