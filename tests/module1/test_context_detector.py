"""Engineering checks for the regional fire comparison. No satellite data needed."""

import unittest
from datetime import timedelta
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import h5py
import numpy as np

from module1.cloud_recovery import recovery_scores
from module1.context_detector import (RATES, benchmark_fhs, choose, counts, local_anomaly,
                                      temporal_audit, thermal_modules)
from module1.observations import Scan, clm_scan_key
from module1.rule import parse_utc
from module1.thermal_context import FEATURES, evidence, scores
from module2.regional_windows import region_mask
from module2.thermal_transfer import metrics, passes, pooled


class ContextDetectorTests(unittest.TestCase):
    def test_cloud_recovery_requires_missing_background_and_preserves_the_center(self):
        fine, coarse = np.zeros((13, 40, 40), "f4"), np.zeros((6, 20, 20), "f4")
        fine[11], coarse[4] = 1, 1
        fine[0, 20, 20] = .4
        a = dict(fine=fine, coarse=coarse, spatial=np.full((40, 40), -np.inf),
                 eligible=np.zeros((40, 40), bool))
        self.assertTrue(all(np.isneginf(v).all() for v in recovery_scores(a).values()))
        a["eligible"][20, 20] = True
        first = recovery_scores(a)
        self.assertTrue(all(v[20, 20] > 0 and np.isfinite(v).sum() == 1 for v in first.values()))
        coarse[4] = 0
        reduced = recovery_scores(a)
        self.assertTrue(np.isneginf(reduced["wide"]).all())
        self.assertEqual(reduced["matched"][20, 20], first["matched"][20, 20])
        coarse[0, 10, 10] = .2  # No neighbors within 3 K of the center's parent.
        self.assertTrue(np.isneginf(recovery_scores(a)["matched"]).all())
        coarse[0], coarse[4] = 0, 1
        a["spatial"][20, 20] = 1
        self.assertTrue(all(np.isneginf(v).all() for v in recovery_scores(a).values()))

    def test_thermal_center_and_missing_time_support(self):
        fine, coarse = np.zeros((13, 32, 32), "f4"), np.zeros((6, 16, 16), "f4")
        fine[11], coarse[4] = 1, 1
        temporal = np.zeros((8, 32, 32), "f4")
        fine[0, 16, 16], fine[1, 16, 16] = .3, .75
        temporal[0] = 4  # No corresponding validity flag
        features = evidence(fine, coarse, temporal)
        center = dict(zip(FEATURES, features[16, 16]))
        self.assertGreater(center["local_btd"], 4)
        self.assertEqual(center["neighbor"], 0)
        self.assertEqual(center["new_heat"], 0)
        self.assertEqual(center["persistence"], 0)
        temporal[4, 16, 16] = 1
        self.assertLess(evidence(fine, coarse, temporal)[16, 16, FEATURES.index("new_heat")], 0)
        # A warm longwave parent removes the false mid-infrared excess.
        coarse[0, 8, 8] = .3
        self.assertAlmostEqual(float(evidence(fine, coarse, temporal)[16, 16, FEATURES.index("local_btd")]), 0)

    def test_thermal_prediction_has_no_reference_dependency(self):
        fine, coarse = np.zeros((13, 32, 32), "f4"), np.zeros((6, 16, 16), "f4")
        fine[11], coarse[4] = 1, 1
        fine[0, 12, 12], fine[1, 12, 12] = .4, 1
        domain = np.ones((32, 32), bool)
        a = dict(fine=fine, coarse=coarse, temporal=np.zeros((8, 32, 32), "f4"),
                 eligible=domain, edge=~domain)
        model = dict(weights=dict.fromkeys(FEATURES, .5), bias=0)
        first = scores(a, model)
        for name in ("near_rank", "near_norm"):
            self.assertTrue(np.isfinite(first[name][12, 12]))
            self.assertEqual(np.isfinite(first[name]).sum(), 1)
            np.testing.assert_array_equal(first[name], scores(dict(a, positive=domain, background=~domain), model)[name])
        domain[12, 12] = False
        self.assertTrue(all(np.isneginf(x).all() for x in scores(a, model).values()))
        domain[:] = False
        domain[12, 12] = True
        self.assertTrue(np.isneginf(scores(a, model)["near_rank"]).all())

    def test_transfer_subsets_share_their_actual_domain(self):
        ref = np.zeros((8, 8), bool)
        ref[3, 3] = ref[5, 5] = True
        edge = np.zeros_like(ref)
        edge[:, 3] = True
        a = dict(eligible=np.ones_like(ref), positive=ref, background=~ref, weak=ref,
                 close_time=ref, high=~ref, edge=edge)
        row = metrics(ref, a, edge)
        self.assertEqual((row["exact"], row["weak_n"], row["weak_exact"], row["high_n"]), (1, 1, 1, 0))
        self.assertEqual(row["edge_background"], 7)
        item = dict(row, panel="primary", scan_utc="2024-03-21T06:30:00+00:00", phase="day", method="m",
                    region="se_asia", cloud_fraction=.4, domain="common")
        total = pooled([item, dict(item, cloud_fraction=.2)])
        self.assertEqual({r["group"]: r["reference"] for r in total},
                         {"all": 2, "se_asia": 2, "cloudy_se_asia": 1})
        separate = pooled([item, dict(item, panel="repeat_area")])
        self.assertEqual(len(separate), 6)
        self.assertEqual({r["windows"] for r in separate}, {1})

    def test_transfer_requires_all_three_benchmarks(self):
        base = dict(exact=10, one_cell=15, reference=100, background=1000, background_alerts=2)
        improved = dict(base, exact=11, background_alerts=1)
        self.assertTrue(passes(improved, base))
        for failure in (dict(one_cell=14), dict(exact=10), dict(background_alerts=2)):
            self.assertFalse(passes(dict(improved, **failure), base))
        self.assertIsNone(passes(improved, dict(base, exact=0)))
        with self.assertRaisesRegex(ValueError, "Different support"):
            passes(dict(improved, background=999), base)

    def test_fhs_common_support_does_not_admit_conditional_product_cells(self):
        t = parse_utc("2024-03-26T05:30:00Z")
        scan = Scan(t, t+timedelta(seconds=899), "1050", Path("fine.HDF"), Path("coarse.HDF"))
        with TemporaryDirectory() as scratch:
            base = Path(scratch)
            product = base / ("FY4B-_AGRI--_N_DISK_1050E_L2-_FHS-_MULT_NOM_"
                              "20240326053000_20240326054459_2000M_V0001.NC")
            with h5py.File(product, "w") as h:
                options = {"shape": (5496, 5496), "dtype": "u1", "chunks": (32, 32)}
                h.create_dataset("FHS", fillvalue=100, **options)[8, 8] = 10
                h.create_dataset("DQF", fillvalue=0, **options)[8, 9] = 1
            catalog = base / "reference.csv"
            catalog.touch()
            args = SimpleNamespace(fhs=product, archive=base, cloud_dir=base, window=[0, 0, 32, 32],
                                   phase="day", region="north", points=[catalog], modis_zip=catalog,
                                   output=base / "summary.json", lock=catalog)
            positive = np.zeros((32, 32), bool)
            positive[8, 8:10] = True
            data = {"eligible": np.ones_like(positive), "positive": positive, "background": ~positive}
            alarms = np.zeros_like(positive)
            alarms[8, 9] = True
            with patch("module1.context_detector.index_scans", return_value=[scan]), \
                 patch("module1.context_detector.index_clm", return_value={clm_scan_key(scan): Path("mask.NC")}), \
                 patch("module1.context_detector.sample", return_value=({}, data)), \
                 patch("module1.context_detector.decisions", return_value={"candidate": (alarms, None)}):
                benchmark_fhs(args, {}, None)
            report = json.loads(args.output.read_bytes())
            self.assertTrue(report["supported"])
            self.assertEqual(report["methods"]["fhs"]["exact"], 1)
            self.assertEqual(report["methods"]["candidate"]["reference"], 1)
            self.assertEqual(report["methods"]["candidate"]["alerts"], 0)

    def test_background_ring_ignores_inner_and_cloud_pixels(self):
        fine = np.zeros((13, 30, 30), dtype="f4")
        fine[11] = 1
        fine[0, 15, 15] = .25
        fine[0, 14, 15] = 3
        fine[0, 18, 15] = 3
        fine[11, 18, 15] = 0
        self.assertAlmostEqual(float(local_anomaly(fine)[15, 15]), 5, places=4)
        self.assertTrue(np.isnan(local_anomaly(fine)[18, 15]))
        fine[11] = 0
        self.assertFalse(np.isfinite(local_anomaly(fine)).any())

    def test_high_latitude_boost_requires_support_and_never_fills_cloud(self):
        shape = 24, 24
        fine = np.zeros((13, *shape), dtype="f4")
        fine[11] = 1
        fine[0, 12, 12] = .2
        a = dict(fine=fine, temporal=np.zeros((8, *shape)), coarse=np.zeros((6, 12, 12)),
                 vza=np.full(shape, 70), edge=np.zeros(shape, bool), eligible=np.ones(shape, bool))
        scores = {k: np.zeros(shape) for k in ("physical", "logistic", "temporal_unet", "swin_unet")}

        def thermal(latitude):
            return thermal_modules(dict(a, lat=np.full(shape, latitude)), scores, "day")["adaptive_thermal"][12, 12]

        self.assertEqual(thermal(55), thermal(15))
        fine[12, 12, 12] = fine[3, 12, 12] = 1
        self.assertGreater(thermal(55), thermal(15))
        clear = thermal(55)
        a["edge"][12, 12] = True
        self.assertLess(thermal(55), clear)
        fine[11, 12, 12] = 0
        self.assertTrue(np.isneginf(thermal(55)))

    def test_geography_and_view_angle_are_different(self):
        lat = np.array([50., 49.9, 19., -6., 19.])
        lon = np.array([120., 110., 100., 110., 135.])
        np.testing.assert_array_equal(region_mask(lat, lon, "north"), [1, 0, 0, 0, 0])
        np.testing.assert_array_equal(region_mask(lat, lon, "se_asia"), [0, 0, 1, 1, 0])

    def test_conditional_count_and_temporal_audit_do_not_relabel_background(self):
        blank = np.zeros((8, 8), bool)
        event = blank.copy()
        event[2, 2:4] = True
        active = blank.copy()
        active[2, 2] = True
        a = dict(eligible=~blank, positive=event, background=~event, window=1, scan="2026-03-20T12:45:00Z")
        c = counts(active, a)
        self.assertEqual((c["reference"], c["exact"], c["one_cell"], c["detected_clusters"]), (2, 1, 1, 1))
        self.assertEqual(counts(active, a, ~event)["reference"], 0)
        past = dict(a, scan="2026-03-20T12:00:00Z", positive=blank, background=~blank)
        audit = temporal_audit([(past, {"heat": active}), (a, {"heat": blank})],
                               {"candidate": {"name": "heat", "cutoff": .5}})
        self.assertEqual((audit[0]["alerts"], audit[0]["near_later_reference"]), (1, 1))
        self.assertEqual(past["background"].sum(), 64)

    def test_select_under_common_budget_even_if_more_alerts_give_more_hits(self):
        def arm(hits, alarms):
            return {str(rate): {"cutoff": 1., "development": {
                "reference": 20, "background": 10000, "exact": hits, "one_cell": hits,
                "background_alerts": alarms, "detected_clusters": 1}} for rate in RATES}

        result = choose({"a": arm(15, 11), "b": arm(10, 10)}, ["a", "b"])
        self.assertEqual(result["name"], "b")
        self.assertTrue(result["budget_met"])


if __name__ == "__main__":
    unittest.main()
