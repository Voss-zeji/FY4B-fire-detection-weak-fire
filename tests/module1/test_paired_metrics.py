import json
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from module2.paired_metrics import equal_alerts, measure, summarize
from module2.adjacent_check import paired_result
from module1.observations import FULL_SIZE, Window
from module1 import fire_ranking as rank, heat_localization as local
from module1.operating_audit import night_allocation, ranking_case, recall_limits, thermal_bins
from module1.viirs_clear_support import sha256
from module2.diagnostic_samples import reviewed_cases
from module2 import daylight_benchmark as daylight
from module2 import month_transfer as transfer
from module2.release_pairs import ordinal
from module2 import night_benchmark as night
from module2.seasonal_benchmark import catalog_mask, core_domain, merge_scan, report, schedule


class ShortlistTests(unittest.TestCase):
    def test_modis_and_viirs_are_separate_across_a_seam(self):
        from module2.shortlist_evaluation import scan_counts
        from module1.daylight_calibration import codes
        items = []
        for col in (0, 40):
            valid = np.ones((40, 40), dtype=bool)
            ref = np.zeros_like(valid)
            modis = np.zeros_like(valid)
            alarms = np.zeros_like(valid)
            if col:
                modis[2, 0] = True   # Zero alerts here. Keep this reference in the denominator.
            else:
                ref[2, 39] = alarms[2, 39] = True
            a = dict(eligible=valid, positive=ref, modis=modis, background=~(ref | modis),
                     high=ref, weak=ref, edge=ref, close_time=ref)
            win = dict(row=0, col=col)
            items.append(dict(scan_utc="2024-03-19T05:45:00+00:00", phase="day", region="north",
                              modis=codes(modis,win), part=dict(methods=measure({"vote":alarms}, a),
                              positives=codes(ref,win), alarms={"vote":codes(alarms,win)})))
        result = scan_counts(items)["methods"]["vote"]
        self.assertEqual((result["exact"], result["modis_exact"], result["modis_reference"],
                          result["modis_one_cell"]), (1, 0, 1, 1))

    def test_explicit_budget_and_stable_ties(self):
        from module1 import consensus, shortlist
        domain = np.ones((4, 6), dtype=bool)
        domain[0, 1] = False
        maps = {name: np.zeros(domain.shape) for name in consensus.SOURCES}
        maps["sequence"][-1, -1] = 1.
        ids, ranks = shortlist.propose(maps, domain, 1)
        self.assertEqual(ids.tolist(), [0, 2, 3, 4, 5, 6, 7, 8, 23])
        self.assertEqual(ranks[-1].tolist(), [23, 23, 1, 23, 23, 23])
        earlier = np.zeros_like(domain)
        earlier.flat[20] = True
        taken = shortlist.top(ids, np.zeros(len(ids)), int(earlier.sum()), domain)
        self.assertEqual(np.flatnonzero(taken).tolist(), [0])
        for k in (0, 3, 23):
            ids, _ = shortlist.propose(maps, domain, k)
            self.assertEqual(len(ids), 23 if k else 0)
            self.assertEqual(shortlist.top(ids, np.zeros(len(ids)), k, domain).sum(), k)

    def test_invalid_support_and_scores(self):
        from module1 import consensus, shortlist
        valid = np.ones((3, 4), dtype=bool)
        maps = {name: np.zeros(valid.shape) for name in consensus.SOURCES}
        for k in (-1, .5, 13):
            with self.assertRaises(ValueError):
                shortlist.propose(maps, valid, k)
        maps["joint"][0, 0] = np.nan
        with self.assertRaises(ValueError):
            shortlist.propose(maps, valid, 1)
        valid[0, 0] = False
        self.assertNotIn(0, shortlist.propose(maps, valid, 1)[0])
        with self.assertRaises(ValueError):
            shortlist.top(np.array([1, 1]), np.ones(2), 2, valid)


def regional_sample():
    eligible = np.ones((40, 40), dtype=bool)
    empty = np.zeros_like(eligible)
    positive = empty.copy()
    positive[1, 1:3] = True
    weak = empty.copy()
    weak[1, 2] = True
    modis = empty.copy()
    modis[3, 3] = True
    return dict(
        eligible=eligible, positive=positive, background=~(positive | modis),
        weak=weak, high=positive & ~weak, edge=weak, close_time=weak, modis=modis,
    )


class PairedMetricsTests(unittest.TestCase):
    def test_release_coverage_does_not_lose_matches_across_quota_groups(self):
        from module2.temporal_benchmark import competition

        parts = [dict(scan_utc="2024-03-19T18:30:00Z",phase="night",region="se_asia",native=dict(positives=[128],alarms={"a":[]},
                      methods={"a":dict(alerts=0, reference=1)})),
                 dict(scan_utc="2024-03-19T18:30:00Z",phase="night",region="se_asia",native=dict(positives=[],alarms={"a":[127]},
                      methods={"a":dict(alerts=1, reference=0)}))]
        self.assertEqual(sum(merge_scan([p], "native")["methods"]["a"]["one_cell"] for p in parts),0)
        merged = merge_scan(parts,"native")["methods"]
        self.assertEqual(merged["a"]["one_cell"],1)
        self.assertEqual(competition(parts,"native",merged)["a"]["no_nearby_reference"],0)

    def test_transfer_requires_complete_registered_dates_and_unchanged_geometry(self):
        from module2.published_windows import GROUPS, require_same, validate_roster

        dates = {"transfer":26, "regional":29, "native":28}
        rows = []
        for name, count in GROUPS.items():
            day = dates[name.split("_")[0]]
            for _ in range(count):
                minute = len(rows)
                rows.append(dict(group=name, case=dict(scan_utc=f"2026-03-{day}T07:{minute:02d}:00+00:00")))
        self.assertEqual(len(validate_roster(rows)),31)
        with self.assertRaisesRegex(ValueError, "Missing or extra"):
            validate_roster(rows[:-1])
        with self.assertRaisesRegex(ValueError, "Repeated"):
            validate_roster([rows[1],*rows[1:]])
        rows[0]["case"]["scan_utc"] = "2026-03-31T12:00:00+00:00"
        with self.assertRaisesRegex(ValueError, "Unregistered"):
            validate_roster(rows)
        with self.assertRaisesRegex(ValueError, "registration"):
            require_same(dict(window=dict(row=0,col=128)),dict(window=dict(row=0,col=126)))

    def test_transfer_rejects_changed_physical_counts_and_combined_supplements(self):
        from module2.published_windows import validate_result
        from module2.transfer_assessment import summarize as transfer_summary

        a = regional_sample()
        a["hot"] = a["positive"].astype("f4")
        entry = dict(case=dict(phase="day"), cutoff=.5, check=dict(exact=2, reference=2, weak_exact=1))
        validate_result(entry, a)
        entry["check"]["weak_exact"] = 0
        with self.assertRaisesRegex(ValueError, "comparator changed"):
            validate_result(entry, a)
        first = dict(phase="night", group="transfer_primary", scan_utc="2026-03-26T18:00:00Z")
        extra = dict(first, group="transfer_repeat_area", scan_utc="2026-03-27T18:00:00Z")
        with self.assertRaisesRegex(ValueError, "cannot be pooled"):
            transfer_summary([first, extra], "night")

    def test_date_enumeration_matches_brute_force_and_can_include_zero_at_perfect_ranking(self):
        from itertools import product
        from module2.alert_capacity import date_interval

        n = [4, 7, 0]
        change = [1, -2, 0]
        direct = sorted(sum(change[i] for i in ix)/sum(n[i] for i in ix)
                        for ix in product(range(3), repeat=3) if sum(n[i] for i in ix))
        result = date_interval(n, change)
        self.assertEqual(result["ordered_draws"], 27)
        self.assertEqual(result["supported_draws"], len(direct))
        np.testing.assert_allclose(result["exact_ci95"], [direct[0], direct[-1]])
        self.assertAlmostEqual(result["nonpositive_mass"], sum(v<=0 for v in direct)/len(direct))
        oracle = date_interval([343,115,0,0,251,270,206,114,5,816],[0,3,0,0,1,0,0,2,0,0])
        self.assertEqual(oracle["count_vectors"], 92378)
        self.assertAlmostEqual(oracle["zero_mass"], (7**10-2**10)/(10**10-2**10))
        self.assertEqual(oracle["exact_ci95"][0], 0)
        with self.assertRaisesRegex(ValueError, "support"):
            date_interval([0, 0], [0, 0])

    def test_candidate_ceiling_crosses_seams_without_borrowing_quota_or_reusing_reference(self):
        from module2.alert_capacity import near_bound

        def core(k, labels, candidates):
            return dict(k=k, truth=set(labels), pools={1:set(candidates)})
        left = core(1, [124], [124, 127])
        right = core(0, [128], [])
        self.assertEqual(near_bound([left, right], 1), 1)
        self.assertEqual(near_bound([dict(left, k=2), right], 1), 2)
        self.assertEqual(near_bound([core(1, [], [127]), core(1, [128], [129])], 1), 1)
        self.assertEqual(near_bound([core(1, [FULL_SIZE], [FULL_SIZE-1])], 1), 0)

    def test_zero_quota_and_tied_source_ranks_keep_labels_out_of_proposal_sets(self):
        from module2.alert_capacity import core_pools, RANKS

        a = regional_sample()
        maps = {key:np.ones_like(a["eligible"], float) for key in RANKS}
        window = dict(row=128, col=128)
        first = core_pools(a, maps, a["eligible"], 2, window)
        altered = core_pools(dict(a, positive=~a["positive"]), maps, a["eligible"], 2, window)
        self.assertEqual(first["pools"], altered["pools"])
        self.assertEqual(first["pools"][1], {128*FULL_SIZE+128, 128*FULL_SIZE+129})
        no_alert = core_pools(a, maps, a["eligible"], 0, window)
        self.assertTrue(all(not ids for ids in no_alert["pools"].values()))
        self.assertEqual(len(no_alert["truth"]), 2)
        maps["calibrated"][-1,-1] = 2.
        altered = core_pools(a, maps, a["eligible"], 2, window)
        self.assertEqual(altered["pools"], first["pools"])
        self.assertEqual(altered["extras"]["calibrated_outside_k1"], 1)

    def test_reliability_uses_monthly_calibration_and_cannot_change_eligibility(self):
        from module1.consensus import MONTHS, SOURCES
        from module1.reliability import curves, apply

        blocks = [dict(month=month, fire=np.array([False, True, True]), weak=np.array([False, True, False]),
                       **{k:np.array([0.,1.,2.]) for k in SOURCES}) for month in MONTHS]
        model = curves(blocks)
        valid = np.array([[True, True, True, False]])
        x = {k: np.array([[-5.,1.,7.,9.]]) for k in SOURCES}
        output = apply(x, valid, model)
        np.testing.assert_array_equal(output["calibrated"], [[0.,1.,1.,-np.inf]])
        np.testing.assert_array_equal(output["prefer_weak"], [[0.,.75,.75,-np.inf]])
        with self.assertRaisesRegex(ValueError, "months"):
            curves(blocks[:-1])
        blocks[0]["weak"][0] = True
        with self.assertRaisesRegex(ValueError, "class"):
            curves(blocks)

    def test_consensus_ignores_extrema_and_preserves_ineligibility(self):
        from module1.consensus import combine as fuse, SOURCES

        scores = {name:np.array([[x, x]], dtype=float) for name,x in zip(SOURCES, (-100,1,2,3,10,100))}
        scales = {name:dict(center=0., span=1.) for name in SOURCES}
        gate = np.array([[True,False]])
        result = fuse(scores, scales, gate)
        np.testing.assert_array_equal(result["trimmed"], [[4.,-np.inf]])
        np.testing.assert_array_equal(result["median"], [[2.5,-np.inf]])
        scores[SOURCES[0]][0,0] = np.nan
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            fuse(scores, scales, gate)

    def test_matched_filter_keeps_channels_separate_and_learns_an_off_center_signal(self):
        from module1.event_geometry_audit import common_scale
        from module1.response_filter import estimate, symmetric

        impulse = np.zeros(18)
        impulse[3] = 1.
        radial = symmetric(impulse)
        np.testing.assert_array_equal(radial[[1,3,5,7]], .25)
        self.assertEqual(radial.sum(), 1.)
        rng = np.random.default_rng(7)
        sites = np.stack([impulse]*40)
        controls = rng.normal(size=(3000, 18))
        model = estimate(dict(weak=[sites], positive=[sites], background=[controls]))
        self.assertEqual(np.argmax(model["directional"]), 3)
        self.assertAlmostEqual((controls @ model["directional"]).std(ddof=1), 1.)
        spec = dict(filters={"current": {"all": model, "low": {"counts": {}}}})
        view = common_scale(spec)["filters"]["current"]["all"]
        self.assertEqual(view["directional"], model["directional"])
        self.assertIsNot(view, model)
        residual = np.asarray(view["directional"]) - view["symmetric"]
        np.testing.assert_allclose(symmetric(residual), 0., atol=1.e-12)
        self.assertNotIn("mean", estimate(dict(weak=[sites[:5]], positive=[sites], background=[controls])))

    def test_response_filter_falls_back_without_observations_and_does_not_see_labels(self):
        from module1.response_filter import scores

        valid = np.ones((20,20), bool)
        valid[12, 13] = False
        a = dict(fine=np.zeros((13,20,20)), coarse=np.zeros((6,10,10)), eligible=valid,
                 spatial=np.ones_like(valid, float), temporal=np.zeros((8,20,20)))
        a["fine"][1, 10, 9] = .5
        def template(size):
            weight = np.zeros(size)
            weight[3] = 1.
            return dict(mean=[0.]*size, directional=weight.tolist(), symmetric=[0.]*size)
        policy = dict(filters={k:dict(all=template(size), low={}, oblique={})
                               for k,size in (("current",18), ("joint",27))})
        base = np.ones_like(valid, float)
        first = scores(a, base, base, policy)
        self.assertEqual(first["current"][10,10], 3.)
        self.assertEqual(first["joint"][12,12], 1.)
        self.assertEqual(first["joint"][12,13], -np.inf)
        np.testing.assert_array_equal(first["joint"], first["current"])
        a["temporal"][:4] = 999.
        second = scores(dict(a, positive=valid, fhs=valid, owned=~valid), base, base, policy)
        for name, score in first.items():
            np.testing.assert_array_equal(score, second[name])

    def test_invalid_c07_codes_partition_but_coarse_and_qa_flags_can_overlap(self):
        import h5py
        from module2.lag_coverage import invalid_samples
        from module1.observations import RegionalDNCache

        with TemporaryDirectory() as temp:
            path = Path(temp) / "fine.HDF"
            values = np.ones((16, 16), dtype="u2")
            values[0, :4] = [0, 255, 120, 1]
            with h5py.File(path, "w") as h:
                dn = h.create_dataset("Data/NOMChannel07", data=values)
                dn.attrs["valid_range"] = [1, 100]
                dn.attrs["FillValue"] = 255
                for name in ("CalQualityFlag", "NavQualityFlag", "L1QualityFlag"):
                    h.create_dataset("QA/"+name, data=np.zeros(7, dtype="u1"))
                h["QA/CalQualityFlag"][6] = 1
                h.attrs["Sun Avoidance Flag"] = 0
            band = SimpleNamespace(temperature=np.ones((8, 8)), rail=np.zeros((8, 8), bool))
            raw = SimpleNamespace(scan=SimpleNamespace(fine=path), c07=SimpleNamespace(lut=np.ones(256)),
                                  c07_coarse=band, c13=band)
            bad = np.zeros((16, 16), bool)
            bad[0, :4] = True
            cloud = np.zeros((8, 8), bool)
            cloud[0, 0] = True
            win = Window(0, 0, 16, 16)
            out = invalid_samples(raw, win, RegionalDNCache(win, 4096), bad, cloud)
            self.assertEqual([int(out[k].sum()) for k in ("dn_zero", "nonzero_fill", "outside_range",
                             "flagged", "calibration_or_radiance")], [1, 1, 1, 1, 0])
            self.assertEqual(out["product_flag"].sum(), 4)
            self.assertEqual(out["clear_paired_4km"].sum(), 2)

    def test_parent_history_requires_all_four_original_cells(self):
        from module2.lag_coverage import sibling_excess

        temperature = np.array([[302, 300, 305, 300], [299, 301, 301, 302]], dtype="f4")
        valid = np.ones_like(temperature, bool)
        valid[1, 3] = False
        contrast = sibling_excess(temperature, valid)
        self.assertAlmostEqual(contrast[0, 0], 2.)
        self.assertTrue(np.isnan(contrast[:, 2:]).all())
        self.assertAlmostEqual(float(contrast[:, :2].sum()), 0., places=5)

    def test_historical_observation_gates_are_disjoint_and_cannot_override_cloud(self):
        from module2.lag_coverage import classify

        owned = np.ones((2, 3), bool)
        known = np.zeros_like(owned)
        known[0, 0] = True
        contrast = np.ones_like(known, dtype=float)
        contrast[1, 2] = np.nan
        bad = dict(clock=np.array([[False], [True]]),
                   cloud=np.array([[False, True, False], [True, False, False]]))
        flags = classify(owned, known, bad, contrast)
        np.testing.assert_array_equal(sum(v.astype(int) for v in flags.values()), owned.astype(int))
        self.assertEqual(flags["available"].sum(), 1)
        self.assertEqual(flags["clock"].sum(), 3)
        self.assertEqual(flags["cloud"].sum(), 1)
        self.assertEqual(flags["clear_with_siblings"].sum(), 1)
        known[0, 1] = True
        with self.assertRaisesRegex(ValueError, "contradicts"):
            classify(owned, known, bad, contrast)

    def test_weak_rank_bins_ignore_halo_and_respect_zero_quota(self):
        from module1.spectral_change import rank_support

        domain = np.ones((40, 40), bool)
        owned = domain.copy()
        owned[:10] = False
        weak = np.zeros_like(domain)
        weak[10, 0] = weak[10, 12] = weak[13, 0] = True
        a = dict(eligible=domain, owned=owned, common=owned, weak=weak, positive=weak)
        stats = rank_support(a, {"base": np.ones(domain.shape)}, np.zeros((2, 40, 40), bool), 0)
        self.assertEqual(stats["zero_quota_weak"], 3)
        self.assertEqual(stats["max_weak"], 0)
        self.assertEqual([stats["base_top_1_in_"+str(k)] for k in (1000, 100, 10)], [1, 1, 2])

    def test_competition_crosses_core_edges_but_not_scans(self):
        from module2.temporal_benchmark import competition

        def case(stamp, ref, alarms):
            return dict(scan_utc=stamp, common=dict(positives=ref, alarms=dict(trial=alarms)))
        cases = [case("a", [127], [127]), case("a", [], [128]), case("b", [], [127])]
        actual = competition(cases, "common", {"trial": dict(alerts=3, one_cell=1)})
        self.assertEqual(actual["trial"], dict(no_nearby_reference=1, competition=1))

    def test_history_support_distinguishes_raw_and_operational_background(self):
        from module2.temporal_benchmark import history_support

        a = regional_sample()
        shape = a["eligible"].shape
        a.update(spatial=np.zeros(shape), fine=np.zeros((13, *shape)), temporal=np.zeros((8, *shape)))
        a["temporal"][4] = 1
        a["spatial"][1, 1] = np.nan
        args = a, a["eligible"], a["positive"], a["positive"]
        strict, recovered = history_support(*args), history_support(*args, recover=True)
        self.assertEqual(strict["reference_raw_any"], 2)
        self.assertEqual(strict["reference_any"], 1)
        self.assertEqual(recovered["reference_any"], 2)
        self.assertEqual(recovered["reference_full"], 0)

    def test_night_allocation_preserves_total_and_never_orders_by_label(self):
        def one(date, hits, score, budget):
            return dict(scan_utc=date, common=dict(positives=hits, alarms={"candidate": [1], "fhs": [1]*budget}),
                        candidates=[dict(score=score, row_2km=0, col_2km=1)])
        a = one("2024-03-20T19:00:00Z", [1], 3., 1)
        b = one("2024-03-21T19:00:00Z", [], 4., 0)
        self.assertEqual(night_allocation([a, b]), dict(scan=dict(alerts=1, exact=1),
                         date=dict(alerts=1, exact=1), period=dict(alerts=1, exact=0)))
        with self.assertRaisesRegex(ValueError, "Missing earlier"):
            night_allocation([dict(a, candidates=[])])

    def test_recall_ceiling_keeps_zero_budget_and_nonintersecting_support(self):
        c = dict(counts=dict(catalog=11, positive=7), catalog_cloud=3,
                 common=dict(methods=dict(fhs=dict(eligible=10, reference=5, alerts=0, exact=0)),
                             alarms=dict(fhs=[]), positives=[12, 13, 14, 15, 16]),
                 scan_utc="2024-03-19T00:00:00+00:00", phase="day", region="north", control=False)
        self.assertEqual(recall_limits(c), dict(catalog=11, native=7, common=5, cloud=3, other_screening=1,
                         outside_fhs=2, zero_budget=5, unused_on_empty=0, ceiling=0, lost_to_budget=5))
        rows = ranking_case(c, None, None, ["model"])["common"]
        self.assertEqual(rows["methods"]["model"]["reference"], 5)
        self.assertEqual(rows["alarms"]["model"], [])
        c["common"]["methods"]["fhs"]["alerts"] = 2
        self.assertEqual(recall_limits(c)["ceiling"], 2)
        with self.assertRaisesRegex(ValueError, "Incorrect official count"):
            ranking_case(c, None, None, ["model"])
        c["counts"]["positive"] = 4
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            recall_limits(c)

    def test_thermal_support_separates_incomplete_rings_and_no_signal(self):
        y = np.zeros((7, 7), bool)
        y[1, 1] = y[1, 2] = y[1, 5] = y[5, 1] = y[5, 5] = True
        heat = np.zeros(y.shape)
        heat[1, 1] = heat[4, 4] = 2.
        heat[0, 5] = heat[5, 5] = np.nan
        self.assertEqual(thermal_bins(heat, y, 2), dict(same=1, neighbor_only=1,
                         below_complete=1, below_partial=1, missing_center_with_peak=1, missing_center_no_peak=0))

    def test_footprint_excludes_missing_neighbor_and_catalog_masks(self):
        from module1.report_native import spectral_scores

        valid = np.ones((20, 20), bool)
        valid[8, 9] = False
        t = np.full(valid.shape, 299.)
        t[8, 8], t[8, 9] = 305., np.nan
        sibling, local_delta, _, _ = rank.contrasts(t, valid)
        self.assertEqual(sibling[8, 8], 6.)
        self.assertAlmostEqual(local_delta[8, 8], 6.)
        fine = np.zeros((13, *valid.shape))
        fine[0] = np.where(valid, (t-295)/20, 0.)
        fine[11] = valid
        data = dict(eligible=valid, fine=fine, coarse=np.zeros((6, 10, 10)), edge=~valid,
                    temporal=np.zeros((8, *valid.shape)), spatial=t)
        coefficients = np.ones(local.footprint(data, "night")[0].shape[-1])
        first = local.scores(data, "night", t, coefficients)
        second = local.scores(dict(data, fhs=valid, common=~valid, positive=valid), "night", t, coefficients)
        for key in local.METHODS:
            np.testing.assert_array_equal(first[key], second[key])
            self.assertTrue(np.isfinite(first[key][valid]).all())
            self.assertEqual(first[key][8, 9], -np.inf)
        sweep = spectral_scores(data, "night", t)
        self.assertEqual(len(sweep), 50)
        np.testing.assert_array_equal(sweep["color_peak"], first["color_peak"])
        for score in sweep.values():
            self.assertTrue(np.isfinite(score[valid]).all())
            self.assertEqual(score[8, 9], -np.inf)
        self.assertGreater(sweep["color_t0_s0"][8, 8], sweep["color_t0_s0"][9, 8])

    def test_localization_competitors_never_relabel_true_neighbors(self):
        pos = np.zeros((5, 5), bool)
        pos[2, 1:3] = True
        a = dict(positive=pos, background=np.zeros_like(pos), eligible=np.ones_like(pos))
        positives, background, neighbors = rank.training_masks(a)
        self.assertEqual(neighbors.sum(), 10)
        self.assertFalse((neighbors & (positives | background)).any())
        with self.assertRaisesRegex(ValueError, "Reference present"):
            rank.training_masks(dict(a, background=pos))

    def test_release_order_preserves_optical_then_supplement_then_remainder(self):
        optical = np.array([[.8, .8, .3, .1, .2, .4, .6, .9]])
        physical = np.array([[0., .1, 100., 200., 0., 0., 0., 0.]])
        domain = np.array([[1, 1, 1, 1, 1, 1, 1, 0]], bool)
        accepted = optical >= .8
        extra = physical > 1
        ranks = ordinal(optical, physical, accepted, extra, domain)
        np.testing.assert_array_equal(ranks, [[7, 6, 4, 5, 1, 2, 3, -np.inf]])
        for n in range(8):
            budget = np.arange(8)[None, :] < n
            flags = equal_alerts(ranks, budget, domain)
            self.assertEqual(flags.sum(), n)
            if n == 4:
                np.testing.assert_array_equal(flags, domain & (accepted | extra))
        with self.assertRaises(ValueError):
            ordinal(optical, physical, accepted, accepted, domain)

    def test_corroboration_replay_checks_old_cells_before_counting_new_hits(self):
        a = regional_sample()
        score = np.zeros((40, 40))
        score[1, 1:3] = [2., 1.]
        original = score > 1.
        controls = dict(candidate=original, optical=original, baseline=original)
        old = dict(positives=[FULL_SIZE+1, FULL_SIZE+2], methods=measure(controls, a),
                   alarms={k: [FULL_SIZE+1] for k in controls})
        flags = dict(candidate=score > 0, thermal=original, optical=original, baseline=original)
        output = paired_result(a, dict(row=0, col=0), a["eligible"], score, flags, old)
        self.assertEqual(output["methods"]["candidate"]["exact"], 2)
        self.assertEqual(output["equal"]["optical"]["candidate"]["exact"], 1)
        old["alarms"]["optical"] = [FULL_SIZE+2]
        with self.assertRaisesRegex(ValueError, "optical control"):
            paired_result(a, dict(row=0, col=0), a["eligible"], score, flags, old)

    def test_month_selection_uses_only_geometric_support_and_tie_time(self):
        start = datetime(2024, 3, 19, 5, 30, tzinfo=timezone.utc)
        later = start + timedelta(minutes=15)
        times = {start + timedelta(minutes=n) for n in (-60, -45, -30, -15, 0, 15)}
        times.update(start - timedelta(days=n) for n in (1, 2, 3))
        win = dict(row=112, col=240, height=160, width=160)
        a = dict(scan_utc=start.isoformat(), window=win, catalog_cells_pre_screen=4, control=False)
        b = dict(a, scan_utc=later.isoformat())
        control = dict(b, control=True, catalog_cells_pre_screen=50)
        seen = {start: [("coverage", Window(128, 256, 16, 16))]}
        chosen, = transfer.take_daily([b, control, a], times, seen)
        self.assertEqual(chosen["scan_utc"], start.isoformat())
        self.assertTrue(chosen["complete_context"])
        self.assertEqual(chosen["previous_same_scan"], ["coverage"])
        x, y = transfer.take_daily([a, dict(b, catalog_cells_pre_screen=10), control], times, seen)
        self.assertTrue(y["control"])
        self.assertEqual(x["previous_same_scan"], [])
        self.assertTrue(x["previous_location"])
        self.assertFalse(x["complete_context"])
        self.assertEqual(transfer.take_daily([], times, seen), [])

    def test_cross_date_recurrence_does_not_join_distant_events(self):
        origin = 200 * FULL_SIZE + 255
        cases = []
        for stamp, cells in (("19", [origin, origin + 20]), ("20", [origin + 1]), ("22", [origin + 1])):
            cases.append(dict(scan_utc=f"2024-03-{stamp}T06:00:00+00:00",
                              native=dict(positives=cells, alarms={"candidate": cells[:1], "baseline": []})))
        counts = transfer.persistence(cases)
        self.assertEqual((counts["reference"], counts["clusters"], counts["multiple_dates"]), (4, 3, 1))
        self.assertEqual(counts["detected"], dict(candidate=2, baseline=0))
        self.assertEqual(transfer.persistence([])["clusters"], 0)
        with self.assertRaisesRegex(ValueError, "Repeated reference"):
            transfer.persistence(cases * 2)

    def test_month_audit_keeps_unusable_cases_and_forbids_promotion(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            plan = folder / "plan.json"
            plan.write_text("{}")
            for phase in ("night", "day"):
                out = folder / phase
                out.mkdir()
                args = SimpleNamespace(output=out, plan=plan, phase=phase, night_profile=plan, day_profile=plan,
                                       probable_profile=plan,
                                       registration_commit="abc1234")
                target = dict(phase=phase, region="north", scan_utc="2024-03-19T05:30:00+00:00",
                              control=False, complete_context=True, previous_same_scan=[], previous_location=False)
                design = dict(cases=[target], unavailable=[], scope="retrospective only")
                with patch("builtins.print"):
                    transfer.report(args, [dict(target, status="joint_zero")], design)
                summary = json.loads((out / "audit.json").read_bytes())
                self.assertEqual(summary["coverage"]["north"]["status"], {"joint_zero": 1})
                self.assertFalse(summary["independent"])
                self.assertNotIn("promotion", summary["primary"]["native"])
                self.assertNotIn("eligible_for_promotion", summary["primary"]["native"])
                self.assertNotIn("fhs_superiority", summary)
                with self.assertRaises(ValueError):
                    transfer.report(args, [], design)

    def test_month_scored_empty_common_domain_is_not_effective_coverage(self):
        a = regional_sample()
        native = a["eligible"]
        empty = np.zeros_like(native)
        active = {"candidate": a["positive"], "baseline": empty}
        primary = dict(methods=measure(active, a), positives=[FULL_SIZE+1, FULL_SIZE+2],
                       alarms=dict(candidate=[FULL_SIZE+1, FULL_SIZE+2], baseline=[]), equal={})
        no_alarm = measure(dict(active, fhs=empty), a, empty)
        common = dict(methods=no_alarm, positives=[], alarms={k: [] for k in no_alarm},
                      equal={"fhs": dict(candidate=no_alarm["candidate"], codes=[])})
        target = dict(phase="night", region="north", scan_utc="2024-03-21T18:00:00+00:00",
                      control=False, complete_context=True, previous_same_scan=[], previous_location=False,
                      catalog_cells_pre_screen=2)
        case = dict(target, native=primary, novel=primary, common=common, candidates=[], status="scored")
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            plan = out / "plan.json"
            plan.write_text("{}")
            args = SimpleNamespace(output=out, plan=plan, phase="night", night_profile=plan,
                                   registration_commit="abc1234")
            with patch("builtins.print"):
                transfer.report(args, [case], dict(cases=[target], unavailable=[], scope="retrospective"))
            summary = json.loads((out / "audit.json").read_bytes())
            self.assertEqual(summary["matched"]["fhs"]["paired_cores"], 1)
            self.assertEqual(summary["coverage"]["north"]["nonempty_paired_cores"], 0)
            self.assertEqual(summary["coverage"]["north"]["empty_common_cores"], 1)
            self.assertEqual(summary["primary"]["native"]["methods"]["candidate"]["exact"], 2)
            self.assertNotIn("promotion", summary["primary"]["native"])
            self.assertTrue((out / "sensitivity.csv").is_file())

    def test_daytime_schedule_excludes_night_dates_and_includes_history(self):
        calendar = set(daylight.requested_times())
        self.assertEqual(len(calendar), 99)
        self.assertFalse(calendar & set(night.requested_times()))
        for area, slots in daylight.SLOTS.items():
            self.assertIn(area, night.SLOTS)
            self.assertEqual(len(slots), 6)
            for day, hhmm in enumerate(slots, 20):
                start = datetime.strptime(f"202409{day:02d}{hhmm}", "%Y%m%d%H%M")
                for minutes in (-60, -45, -30, -15, 0, 15):
                    self.assertIn((start + timedelta(minutes=minutes)).strftime("%Y%m%d%H%M%S"), calendar)
                for days in range(1, 4):
                    self.assertIn((start - timedelta(days=days)).strftime("%Y%m%d%H%M%S"), calendar)

    def test_fresh_schedule_has_history_and_competing_clocks(self):
        slots = set(night.requested_times())
        self.assertEqual(len(slots), 108)
        for times in night.SLOTS.values():
            self.assertEqual(len(times), 6)
            for day, hhmm in enumerate(times, 8):
                start = datetime.strptime(f"202408{day:02d}{hhmm}", "%Y%m%d%H%M")
                for lag in (-60, -45, -30, -15, 0, 15):
                    self.assertIn((start + timedelta(minutes=lag)).strftime("%Y%m%d%H%M%S"), slots)
                for offset in range(1, 4):
                    self.assertIn((start - timedelta(days=offset)).strftime("%Y%m%d%H%M%S"), slots)

    def test_fresh_plan_requires_the_original_commit(self):
        plan = Path(__file__).resolve().parents[2] / "results" / "plan.json"
        with self.assertRaisesRegex(ValueError, "registration commit"):
            night.committed_plan(plan, None)
        with (patch("subprocess.check_output", side_effect=["a" * 40, b'{"cases":[1,2]}']),
              patch.object(Path, "read_bytes", return_value=b'{"cases":[1]}')):
            with self.assertRaisesRegex(ValueError, "differs"):
                night.committed_plan(plan, "a" * 40)

    def test_closer_competing_scan_wins_even_when_target_is_within_range(self):
        point = SimpleNamespace(row=0, col=0, utc=445.)
        clocks = {1: np.array([0.]), 2: np.array([880.])}
        self.assertFalse(night.matched_cells([point], clocks, 1, (1, 1)).any())
        self.assertTrue(night.matched_cells([point], clocks, 2, (1, 1)).all())

    def test_small_region_and_uncertain_fhs_gain_cannot_pass(self):
        cases = []
        for region in night.SLOTS:
            for day in range(8, 12):
                for control in (True, False):
                    counts = dict(reference=0 if control else 25, background=4000)
                    cases.append(dict(region=region, status="scored", scan_utc=f"2024-08-{day:02d}T17:45:00Z",
                                      control=control, common=dict(methods={"candidate": counts})))
        support = night.support_by_area(cases, "common")
        self.assertTrue(all(r["supported"] for r in support.values()))
        rate = {"ci95": [-.001, .02]}
        other = dict(alerts=30, exact=15, one_cell=20, background_alerts=1)
        pair = dict(unmatched_cores=0, methods=dict(candidate=dict(other, exact=17), fhs=other),
                    paired_differences={"fhs": {"rates": {"exact_recall": rate}}})
        self.assertEqual(night.fhs_status(pair, support), "not_established")
        rate["ci95"][0] = .001
        self.assertEqual(night.fhs_status(pair, support), "supported_on_this_panel")
        cases[-1]["status"] = "joint_zero"
        support = night.support_by_area(cases, "common")
        self.assertFalse(support["se_asia"]["supported"])
        self.assertEqual(night.fhs_status(pair, support), "insufficient_support")

    def test_only_published_and_scored_cases_can_be_reused(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan, table, receipt = (root / name for name in ("plan.json", "pooled.csv", "audit.json"))
            rows = [dict(phase=phase, index=i) for i, phase in enumerate(("night", "day", "night"))]
            plan.write_text(json.dumps(dict(cases=rows)))
            table.write_text("reference,alerts\n5,3\n")
            with self.assertRaises(FileNotFoundError):
                list(reviewed_cases(root, plan, "night"))
            meta = [dict(row, status="scored" if i < 2 else "joint_zero") for i, row in enumerate(rows)]
            receipt.write_text(json.dumps(dict(plan_sha256=sha256(plan), cores=meta,
                                               tables_sha256={table.name: sha256(table)})))
            self.assertEqual(list(reviewed_cases(root, plan, "night")), [(0, rows[0], meta[0])])
            table.write_text("reference,alerts\n5,0\n")
            with self.assertRaisesRegex(ValueError, "Published counts"):
                list(reviewed_cases(root, plan, "night"))

    def test_missing_country_is_not_a_background_label(self):
        import shapely

        y, x = np.indices((9, 9))
        with patch("module2.seasonal_benchmark.catalog_land", return_value=shapely.box(-1, -1, 5, 10)):
            support = catalog_mask(dict(lon=x, lat=y), Path("unused"))
        self.assertTrue(support[4, 3])
        self.assertFalse(support[4, 4])  # also exclude the border of the known catalog
        self.assertFalse(support[4, 6])

    def test_repeat_publication_checks_existing_receipt(self):
        with TemporaryDirectory() as directory:
            out = Path(directory)
            plan = out / "windows.json"
            plan.write_text("{}")
            args = SimpleNamespace(output=out, plan=plan)
            case = dict(status="joint_zero", scan_utc="2024-04-26T06:00:00+00:00")
            with patch("builtins.print"):
                report(args, [case])
                first = (out / "audit.json").read_bytes()
                report(args, [case])
                self.assertEqual(first, (out / "audit.json").read_bytes())
                with self.assertRaises(FileExistsError):
                    report(args, [dict(case, status="different")])

    def test_neighbor_assignment_and_proxy_clusters_cross_core_boundaries(self):
        cases = []
        for i in (0, 1):
            ref = 480 * FULL_SIZE + 255 + i
            alarms = [] if i == 0 else [ref, ref+1]
            stats = dict(reference=1, eligible=4, alerts=len(alarms), exact=i, one_cell=i,
                         clusters=1, detected_clusters=i)
            cases.append(dict(phase="day", region="north", scan_utc="2024-07-05T04:00:00+00:00",
                              native=dict(positives=[ref], alarms=dict(candidate=alarms),
                                          methods=dict(candidate=stats))))
        merged = merge_scan(cases, "native")["methods"]["candidate"]
        self.assertEqual((merged["exact"], merged["one_cell"], merged["clusters"]), (1, 2, 1))
        with self.assertRaisesRegex(ValueError, "Duplicate cell"):
            merge_scan(cases * 2, "native")
        for c in cases:
            fields = c["native"]
            fields["equal"] = {"baseline": dict(candidate=fields["methods"]["candidate"],
                                                codes=fields["alarms"]["candidate"])}
            fields["methods"]["baseline"] = fields["methods"]["candidate"]
            fields["alarms"]["baseline"] = fields["alarms"]["candidate"]
        pair = merge_scan(cases, "native", "baseline")
        self.assertEqual(pair["methods"]["candidate"]["one_cell"], 2)
        self.assertEqual(pair["methods"]["candidate"], pair["methods"]["baseline"])

    def test_excludes_halo_and_uses_fresh_months(self):
        items = list(schedule())
        self.assertEqual(len(items), len({s[-1] for s in items}))
        self.assertTrue(all(s[0] in {"202404", "202407"} for s in items))
        win = Window(112, 112, 160, 160)
        owned = core_domain((160, 160), win, Window(128, 128, 128, 128))
        self.assertEqual(owned.sum(), 128**2)
        self.assertFalse(owned[15].any())
        with self.assertRaises(ValueError):
            core_domain((160, 160), win, Window(126, 128, 128, 128))

    def test_equal_workload_ties_and_unavailable_scores(self):
        scores = np.array([[2, 2, 3], [4, -np.inf, np.nan]])
        valid = np.array([[True, True, True], [False, True, True]])
        reference = np.array([[False, True, True], [True, False, False]])
        result = equal_alerts(scores, reference, valid)
        np.testing.assert_array_equal(result, [[True, False, True], [False, False, False]])
        self.assertIsNone(equal_alerts(scores, valid, valid))
        self.assertFalse(equal_alerts(scores, ~valid, valid).any())

    def test_common_domain_and_independent_reference(self):
        a = regional_sample()
        valid = a["eligible"].copy()
        valid[1, 2] = False
        row = measure({"all": a["eligible"]}, a, valid)["all"]
        self.assertEqual(row["eligible"], 1599)
        self.assertEqual((row["reference"], row["exact"], row["one_cell"]), (1, 1, 1))
        self.assertEqual((row["high_reference"], row["high_exact"]), (1, 1))
        self.assertEqual((row["modis_reference"], row["modis_exact"]), (1, 1))
        for key in ("weak", "edge", "close_time"):
            self.assertEqual((row[f"{key}_reference"], row[f"{key}_exact"]), (0, 0))
        a["background"][3, 3] = True
        with self.assertRaisesRegex(ValueError, "modis reference overlaps"):
            measure({"all": a["eligible"]}, a, valid)
        with self.assertRaisesRegex(ValueError, "boolean mask"):
            measure({"all": a["eligible"]}, a, np.ones((40, 1), bool))

    def test_pooled_dates_and_promotion(self):
        a = regional_sample()
        candidate = a["positive"].copy()
        baseline = a["high"]
        better = measure({"candidate": candidate, "baseline": baseline}, a)
        equal = measure({"candidate": baseline, "baseline": baseline}, a)
        records = [
            dict(scan_utc="2026-03-19T00:00:00Z", methods=better),
            dict(scan_utc="2026-03-19T01:00:00Z", methods=better),
            dict(scan_utc="2026-03-20T02:00:00Z", methods=equal),
        ]
        report = summarize(records)
        self.assertEqual((report["n_scans"], report["n_dates"]), (3, 2))
        self.assertEqual(report["methods"]["candidate"]["reference"], 6)
        self.assertEqual(report["methods"]["candidate"]["exact"], 5)
        compare = report["paired_differences"]["baseline"]
        self.assertFalse(compare["equal_observed_alert_counts"])
        self.assertTrue(compare["equal_observed_background_alert_counts"])
        recall = compare["rates"]["exact_recall"]
        self.assertAlmostEqual(recall["estimate"], 2 / 6)
        self.assertEqual(recall["ci95"], [0, 0.5])
        self.assertEqual(report["promotion"]["status"], "pass")
        json.dumps(report, allow_nan=False)
        self.assertEqual(report, summarize(list(reversed(records))))

    def test_zero_support_and_single_date(self):
        a = regional_sample()
        a["positive"][:] = False
        flags = {method: a["eligible"] for method in ("candidate", "baseline")}
        methods = measure(flags, a, np.zeros_like(a["eligible"]))
        report = summarize([dict(scan_utc="2026-03-19T00:00:00Z", methods=methods)])
        self.assertEqual(report["promotion"]["status"], "not_estimable")
        recall = report["paired_differences"]["baseline"]["rates"]["exact_recall"]
        self.assertEqual((recall["estimate"], recall["ci95"], recall["reason"]),
                         (None, None, "zero_denominator"))
        rates = summarize([dict(scan_utc="2026-03-19", methods=measure(flags, a))])
        rate = rates["paired_differences"]["baseline"]["rates"]["background_rate"]
        self.assertEqual((rate["estimate"], rate["ci95"], rate["reason"]), (0, None, "single_date"))

    def test_one_cell_matching_and_operating_point_checks(self):
        a = regional_sample()
        candidate = a["positive"].copy()
        candidate[3, :2] = True
        offset = np.zeros_like(candidate)
        offset[0, 2] = True
        methods = measure({"candidate": candidate, "baseline": offset}, a)
        self.assertEqual(methods["baseline"]["one_cell"], 1)
        report = summarize([dict(scan_utc="2026-03-19", methods=methods)])
        self.assertEqual(report["promotion"]["status"], "not_estimable")
        methods = measure({"candidate": candidate, "baseline": a["high"]}, a)
        report = summarize([dict(scan_utc="2026-03-19", methods=methods)])
        self.assertEqual(report["promotion"]["status"], "fail")
        self.assertFalse(report["promotion"]["checks"]["background_at_most_0_1_percent"])
