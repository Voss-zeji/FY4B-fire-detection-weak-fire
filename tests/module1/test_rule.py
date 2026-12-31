"""Small synthetic checks for the Module 1 physics and reference policy."""

from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import h5py
import numpy as np
from pyproj import Transformer

from module1.compare import (Block, budget_threshold, measure_frame_budget, measure_view_bands,
                             one_cell_hits, view_budget_cutoffs)
from module1.control_calibration import fit_threshold, fit_workpoint_policies
from module1.fhs import (compare_masks, paired_events, pooled_background, read_event_members, read_fhs,
                         read_verified_background, weather_labels)
from module1.negative_support import catalog_fire_centers, control_masks, recoverable_fire_neighbors, weather_fire_exclusion
from module1.radiance_evidence import contiguous_support, normalize_upper_tail, radiance_contrast
from module1.observations import (Band, RegionalDNCache, Scan, Tile, Window, block_mean, clm_filename, clm_scan_key,
                                  decode_line_times, index_clm, lookup_temperature, read_clm, scan_line_time_span)
from module1.reference import (GEOS_HEIGHT, NOMINAL_GRID_STEP_RAD, ReferencePoint, best_match,
                               nominal_cell_area_km2, nominal_geos_crs, project_elevated_grid, project_grid)
from module1.tiled_rule import plan_tiles, published_bounds
from module1.registered_event_replay import paired_summary, watch_events
from module1.viirs_clear_support import paired_centers, valid_clear_land
from module1.rule import (Decision, Features, Thresholds, _temporal_residuals, classify, nominal_grid_error, reference_matches,
                          observed_in_past, robust_history, rule_margins, space_background, temporal_match,
                          vza_routed_night_margin, replay, weather_offset)


class RuleTests(unittest.TestCase):
    def test_geometry_clock_competition_and_frp_grouping(self):
        from module1.event_geometry_audit import matched_group
        from module1.reference import ReferencePoint

        points = [ReferencePoint(10., 105., 1000., 0, 0, "N", 2.),
                  ReferencePoint(10., 105., 1000., 0, 0, "N", 3.),
                  ReferencePoint(10., 105.001, 1000., 0, 0, "N", 5.),
                  ReferencePoint(10., 105., 940., 0, 0, "N", 12.),
                  ReferencePoint(10., 105., 1000., 0, 0, "N20", 12.)]
        lag, power = matched_group(points, np.array([990., 1890.]), 0)
        self.assertEqual(lag, -10.)
        self.assertEqual(sum(power.values()), 8.)
        self.assertEqual(len(power), 2)
        self.assertIsNone(matched_group(points, np.array([990., 1890.]), 1))
        self.assertIsNone(matched_group(points[:1], np.array([550., 1450.]), 1))
        self.assertIsNone(matched_group(points[:1], np.array([1451.]), 0))

    def test_offset_requires_isolation_and_full_observation(self):
        from module1.event_geometry_audit import peak_offset

        contrast = np.zeros((7, 7))
        valid = np.ones_like(contrast, bool)
        catalog = ~valid
        catalog[3, 3] = True
        def check():
            return peak_offset(contrast, valid, catalog, 3, 3)
        self.assertEqual(check(), ("below", None))
        contrast[4, 2] = 2.
        self.assertEqual(check(), ("unique", (1, -1)))
        contrast[4, 4] = 2.
        self.assertEqual(check(), ("tie", None))
        valid[2, 3] = False
        self.assertEqual(check(), ("incomplete", None))
        catalog[1, 1] = True
        self.assertEqual(check(), ("crowded", None))

    def test_power_strata_keep_separate_times_and_respect_mw_boundaries(self):
        from module1.event_geometry_audit import power_bin, power_counts

        self.assertEqual([power_bin(p) for p in (0, 2.99, 3, 10, 30)],
                         ["unknown", "under3", "3to10", "10to30", "30plus"])
        reference = [dict(identity=(time, 1234), power=power, area="north", boundary=True, edge=False, delta=-60.)
                     for time,power in (("a", 1.), ("b", 4.))]
        cases = [dict(scan_utc=time, native=dict(positives=[1234], alarms=dict(trial=alarms)))
                 for time,alarms in (("a", []), ("b", [1234]))]
        totals = dict(trial=dict(reference=2, weak_reference=2, exact=1, weak_exact=1))
        result = power_counts(reference, cases, "native", totals)
        self.assertEqual(result["under3"]["trial"], 0)
        self.assertEqual(result["3to10"]["trial"], 1)
        self.assertEqual(result["weak_north"]["reference"], 2)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            power_counts(reference*2, cases, "native", totals)

    def test_unreliable_clm_cannot_supply_history_even_with_early_l1(self):
        earlier = SimpleNamespace(data=SimpleNamespace(available=11, row_end=np.array([10.])), history_ok=False)
        later = SimpleNamespace(data=SimpleNamespace(available=20, row_start=np.array([18.])))
        self.assertFalse(observed_in_past(earlier, later).any())
        earlier.history_ok = True
        self.assertTrue(observed_in_past(earlier, later).all())

    def test_watch_first_alert_uses_product_time_and_weak_confirmation_delay(self):
        t0 = datetime(2026, 3, 21, 19, 15, tzinfo=timezone.utc)
        shape = (40, 40)
        r, c = 20, 20

        def decision(minutes, product_lag, value):
            start = t0 + timedelta(minutes=minutes)
            scan = SimpleNamespace(start=start, subpoint="1050")
            time = start.timestamp()
            tile = SimpleNamespace(scan=scan, available=time + 60*product_lag,
                                   row_start=np.full(shape[0], time + 240), row_end=np.full(shape[0], time + 300))
            features = SimpleNamespace(data=tile, eligible=np.ones(shape, bool), sza=np.full(shape, 110.))
            score = np.full(shape, -np.inf, dtype="f4")
            score[r, c] = value
            return SimpleNamespace(features=features, space=score, score=score)

        frames = [decision(-30, 16, 0.), decision(-15, 16, 2.), decision(0, 18, 2.), decision(30, 16, 4.)]
        event = {"row_col": [r, c], "viirs_scan_utc_seconds": [t0.timestamp()+260, t0.timestamp()+280]}
        with patch("module1.registered_event_replay.score_fields", side_effect=lambda d, _: {"compact_peak": d.score}):
            watch = watch_events(frames, {"events": {"event": []}}, {"event": [event]}, Window(0, 0, *shape), t0, 1., 3.)
        first = watch["events"]["event"]["first_product_available_utc"]
        immediate = datetime.fromisoformat(first["weak_immediate"]["same_grid"])
        confirmed = datetime.fromisoformat(first["weak_two_frame"]["same_grid"])
        strong = datetime.fromisoformat(first["strong_only"]["same_grid"])
        self.assertEqual(immediate, t0 + timedelta(minutes=1))
        self.assertEqual((confirmed - immediate).total_seconds(), 17*60)
        self.assertEqual(strong, t0 + timedelta(minutes=46))
        self.assertIsNone(watch["scans"][2]["product_available_utc"])

    def test_temporal_residual_lags_are_causal_per_pixel(self):
        now = datetime(2026, 1, 1, tzinfo=timezone.utc)
        eligible = np.ones((3, 2), dtype=bool)

        def frame(minutes, available=10):
            scan = SimpleNamespace(start=now - timedelta(minutes=minutes))
            data = SimpleNamespace(scan=scan, available=available, row_start=np.full(3, 5),
                                   row_end=np.array([4, 5, 6]))
            return SimpleNamespace(data=data, eligible=eligible, sza=np.full((3, 2), 89.0), history_ok=True)

        current = frame(0)
        valid, late, night, off_grid = frame(15), frame(30, 11), frame(45), frame(59)
        valid.sza[0, 1] = 90
        night.sza[:] = 90
        frames = {f.data.scan.start: f for f in (valid, late, night, off_grid)}
        scans = {stamp: f.data.scan for stamp, f in frames.items()}
        planes = _temporal_residuals(current, scans, frames.__getitem__,
                                     lambda stamp: np.full((3, 2), 7, dtype="f4"))
        expected = np.full((4, 3, 2), np.nan, dtype="f4")
        expected[0, 0, 0] = 7
        self.assertEqual(planes.dtype, np.float32)
        np.testing.assert_array_equal(planes, expected)
        empty = _temporal_residuals(current, {}, frames.__getitem__, self.fail)
        np.testing.assert_array_equal(empty, np.full_like(expected, np.nan))

    def test_weather_uses_pixel_medians_before_same_land_ring(self):
        classes = np.full((15, 15), 2, dtype="i4")
        classes[6:9, 6:9] = 1
        values = np.full(classes.shape, 90, dtype="f4")
        values[7, 7] = 2
        for radius, count, expected in [(7, 15, 3), (7, 16, 11), (5, 16, 21)]:
            with self.subTest(radius=radius, count=count):
                row = 7 - radius
                # Use two rows to reach the support threshold within each ring.
                columns = slice(7 - radius, 7 - radius + 8)
                classes[row:row + 2, columns] = 1
                values[row:row + 2, columns] = expected - 1 if count == 16 else 10
                if count == 15:
                    classes[row + 1, columns.stop - 1] = 2
                residuals = [values, values + 2]
                pixel = weather_offset(residuals, classes.shape)
                np.testing.assert_array_equal(pixel, values + 1)
                corrected = weather_offset(residuals, classes.shape, classes=classes)
                self.assertEqual(corrected[7, 7], expected)

    def test_weather_selector_validates_before_archive_access(self):
        start = datetime(2026, 3, 1, tzinfo=timezone.utc)
        for mode, message in [("same_land", "requires a landcover"), ("other", "Unknown weather_correction")]:
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, message):
                replay(Path("unused"), Path("unused"), Window(0, 0, 32, 32), start, start,
                       point_paths=[], confidence="all", diagnostic=True, landcover=None,
                       cloud_dir=None, history_days=3, weather_correction=mode)

    def test_workpoint_policies_share_scores_and_preserve_strict_ties(self):
        day = np.array([-np.inf, 1, 9, 9, 9, 10], dtype="f4")
        night = np.full(2, -np.inf, dtype="f4")
        result = fit_workpoint_policies({
            "day": (day, np.array([False, False, True, True, True, False])),
            "night": (night, np.ones(2, dtype=bool)),
        }, 375_000)
        self.assertEqual(result["global"], dict(cutoff=9, n=8, cap=3, alerts=1, scope="global"))
        self.assertEqual(result["by_phase"]["day"], dict(cutoff=9, n=6, cap=2, alerts=1, scope="day"))
        bands = result["by_phase_vza"]
        self.assertEqual(bands["day"]["<45"], dict(cutoff=1, n=3, cap=1, alerts=1, scope="day/<45"))
        self.assertEqual(bands["day"][">=45"], dict(cutoff=9, n=3, cap=1, alerts=0, scope="day/>=45"))
        self.assertEqual(bands["night"][">=45"]["cutoff"], np.inf)
        self.assertEqual(bands["night"]["<45"], dict(cutoff=np.inf, n=0, cap=0, alerts=0,
                                                     scope="night/<45", fallback="night"))
        all_missing = {phase: (night, np.zeros(2, dtype=bool)) for phase in ("day", "night")}
        self.assertEqual(fit_workpoint_policies(all_missing, 500_000)["global"],
                         dict(cutoff=np.inf, n=4, cap=2, alerts=0, scope="global"))

    def test_workpoint_policies_require_phase_support_and_aligned_boolean_mask(self):
        scores, mask = np.ones(2), np.ones(2, dtype=bool)
        for invalid in ((scores[:0], mask[:0]), (scores, mask[:1]), (scores, mask.astype(int)),
                        (scores[:, None], mask[:, None])):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                fit_workpoint_policies({"day": invalid, "night": (scores, mask)}, 1000)
        with self.assertRaises(ValueError):
            fit_workpoint_policies({"day": (scores, mask)}, 1000)

    def test_physical_score_ablations(self):
        from module1.rule import footprint_compensated_peak, interior, rule_evidence_ablations, score_fields

        space = np.full((36, 36), 12, dtype="f4")
        temp = np.full_like(space, 300)
        sza = np.zeros_like(space)
        sza[18:] = 100
        support = interior(space.shape)
        btd = np.full((18, 18), 20, dtype="f4")
        spectral = np.ones_like(btd)
        btd[8, 8] = 15
        btd[9, 8] = 8
        btd[8:10, 9] = np.nan
        temp[16, 18] = temp[18, 18] = 350
        feat = Features(SimpleNamespace(c07=SimpleNamespace(temperature=temp)), sza, sza, sza,
                        support.copy(), support, btd)
        days = np.full(space.shape, 5)
        days[16, 16] = 0
        temporal = np.full_like(space, 5)
        mad = np.full_like(space, 5)
        t = Thresholds()
        alarms, branches = classify(feat, space, mad, temporal, days, spectral, t)
        d = Decision(feat, alarms, branches, space, temporal, days, space, space, spectral, space, mad)
        ranks = rule_evidence_ablations(d, t)
        self.assertEqual(set(ranks), {"spatial_only", "space_history", "c13_none", "c13_hard",
                                      "mad_uncapped", "mad_4k", "mad_6k", "mad_8k"})
        self.assertEqual(ranks["spatial_only"][16, 16], 5)
        self.assertEqual(ranks["space_history"][16, 16], 2)
        self.assertEqual(ranks["space_history"][16, 18], 2)
        self.assertEqual(ranks["c13_none"][16, 18], 10)
        self.assertEqual(ranks["c13_none"][18, 18], 35)
        self.assertAlmostEqual(ranks["c13_none"][19, 19], 5.7, places=5)
        self.assertTrue(np.isneginf(ranks["c13_hard"][16:20, 16:20]).all())
        expected = score_fields(d, t)["diurnal_peak"]
        np.testing.assert_array_equal(ranks["c13_hard"][16:20, 14], expected[16:20, 14])
        area = np.full_like(space, 4.)
        base_peak = score_fields(d, t)["compact_peak"]
        np.testing.assert_array_equal(footprint_compensated_peak(d, t, area), base_peak)
        area[19, 19] = 8.
        area[18, 18] = np.nan
        compensated = footprint_compensated_peak(d, t, area)
        self.assertAlmostEqual(compensated[19, 19] - base_peak[19, 19], 12.)
        self.assertEqual(compensated[18, 18], base_peak[18, 18])
        for name, cap in (("mad_uncapped", np.inf), ("mad_4k", 4), ("mad_6k", 6), ("mad_8k", 8)):
            trial = Thresholds(mad_cap=cap)
            d.alarms["rule"] = classify(feat, space, mad, temporal, days, spectral, trial)[0]["rule"]
            np.testing.assert_array_equal(ranks[name][support], score_fields(d, trial)["diurnal_peak"][support])
        d.alarms["rule"] = np.zeros_like(support)
        with self.assertRaisesRegex(ValueError, "operational rule"):
            rule_evidence_ablations(d, t)
        feat.eligible[:] = False
        for rank in rule_evidence_ablations(d, t).values():
            self.assertTrue(np.isneginf(rank).all())

    def test_nominal_footprint_area_counts_ground_not_projected_plane(self):
        rows = np.array([2747.5,2747.5,4100,0])
        cols = np.array([2747.5,2747.5,4480,0])
        values = nominal_cell_area_km2(rows,cols,"1050")
        step = GEOS_HEIGHT*NOMINAL_GRID_STEP_RAD
        self.assertAlmostEqual(values[0],(step/1000)**2,places=5)
        self.assertEqual(values[0],values[1])
        self.assertGreater(values[2],1.8*values[0])
        self.assertTrue(np.isnan(values[3]))

    def test_weather_background_excludes_catalog_points_by_row_time_and_one_cell_buffer(self):
        clocks = np.array([1000, 1000, 1100, np.nan, 1600, 1600], dtype="f8")
        points = [ReferencePoint(0., 0., when, row, col, "N20", 2.)
                  for when, row, col in ((1450, 1, 1), (1551, 2, 4), (1600, 3, 4), (1600, 5, 5))]
        mask = weather_fire_exclusion(points, clocks, (6, 6))
        np.testing.assert_array_equal(np.argwhere(catalog_fire_centers(points, clocks, mask.shape)), [[1, 1], [5, 5]])
        expected = np.zeros((6, 6), dtype=bool)
        expected[:3, :3] = True
        expected[4:, 4:] = True
        np.testing.assert_array_equal(mask, expected)

    def test_recoverable_neighbors_require_admitted_sources_and_protect_other_fires(self):
        centers = np.zeros((7, 8), dtype=bool)
        centers[3, [1, 3, 5]] = True  # admitted, catalog only, outside valid support
        positive = centers.copy()
        positive[3, 3] = False
        positive[2, 0] = True  # positive without a catalog center
        eligible = np.ones_like(centers)
        eligible[3, 5] = eligible[4, 1] = False
        expected = np.zeros_like(centers)
        expected[2, 1] = expected[3, 0] = expected[4, 0] = True
        np.testing.assert_array_equal(recoverable_fire_neighbors(centers, positive, eligible), expected)

    def test_fhs_weather_catalog_filter_and_operational_denominator(self):
        clock = np.full(16, np.nan)
        clock[:4] = [30., 30., 30., 1000.]
        tile = SimpleNamespace(scan=SimpleNamespace(subpoint="1050"), row_start=clock, row_end=clock)
        eligible = np.ones((16, 16), dtype=bool)
        eligible[0, 4] = False
        with TemporaryDirectory() as scratch:
            paths = [Path(scratch) / name for name in ("viirs.csv", "modis.csv")]
            header = "latitude,longitude,acq_date,acq_time,confidence,satellite,frp,type\n"
            paths[0].write_text(header + "1,1,1970-01-01,0000,l,N20,1,2\n")
            paths[1].write_text(header + "2,4,1970-01-01,0000,12,Aqua,1,1\n"
                                + "3,0,1970-01-01,0000,99,Aqua,1,0\n")
            with patch("module1.reference.project_grid", side_effect=lambda lon, lat, subpoint: (lat, lon)):
                labels = weather_labels(paths, Window(0, 0, 16, 16), tile, eligible)
        expected = eligible.copy()
        expected[:3, :3] = False
        expected[1:4, 3:6] = False
        expected[4:] = False
        np.testing.assert_array_equal(labels, expected)
        valid = np.ones_like(eligible)
        valid[3, 1] = False
        for support in (valid, np.zeros_like(valid)):
            row = compare_masks(eligible, support, eligible.astype(float), eligible, np.zeros_like(valid),
                                np.zeros_like(labels), background=(labels, eligible, np.zeros(labels.shape)),
                                weather=True)
            self.assertNotIn("verified_background", row)
            groups = row["weather_background"]["groups"]
            self.assertNotIn("persistent_industrial_source", groups)
            total = groups["all"]
            n = int((expected & support).sum())
            self.assertEqual(total["operational_catalog_absence_background_cells"], n)
            self.assertNotIn("verified_negative_cells", total)
            self.assertEqual(total["methods"]["official_fhs"]["false_positive_rate"], 1 if n else None)
            self.assertEqual(pooled_background([row], weather=True)["all"], total)

    def test_fhs_event_pairing_and_equal_background_budget(self):
        shape = (12, 12)
        mask = np.zeros(shape, dtype=bool)
        eligible = np.ones_like(mask)
        official_valid = eligible.copy()
        refs = mask.copy()
        refs[4, 4] = refs[4, 6] = refs[4, 8] = refs[10, 10] = True
        official_valid[10, 10] = False
        members = {(4, 4): "persistent", (4, 6): "candidate", (4, 8): "fhs", (10, 10): "unknown"}
        labels = mask.copy()
        labels[0, 0] = labels[0, 2] = labels[4, 5] = True
        scores = np.zeros(shape, dtype="f4")
        scores[0, 0] = 2
        scores[0, 2] = 1
        scores[4, 4] = 3
        scores[4, 6] = 1.5
        official = mask.copy()
        official[4, 8] = True
        support = labels, eligible, np.full(shape, 30.0)
        first = compare_masks(official, official_valid, scores, eligible, refs, np.full(shape, 1.0),
                              background=support, event_members=members)
        equal = first["diurnal_at_fhs_background_budget"]
        self.assertEqual((equal["background_cells"], equal["fhs_background_alerts"],
                          equal["candidate_background_alerts"], equal["same_cell_hits"]), (2, 0, 0, 1))
        matched = paired_events([first], "event_hits_at_fhs_background_budget")
        self.assertEqual(matched["paired_outcomes"], {"both": 0, "candidate_only": 1, "fhs_only": 1, "neither": 1})
        official[0, 0] = official[4, 4] = True
        second = compare_masks(official, official_valid, scores, eligible, refs, np.full(shape, 1.0),
                               background=support, event_members=members)
        equal = second["diurnal_at_fhs_background_budget"]
        self.assertEqual((equal["fhs_background_alerts"], equal["candidate_background_alerts"],
                          equal["same_cell_hits"]), (1, 1, 2))
        result = paired_events([first, second])
        self.assertEqual(result["paired_outcomes"], {"both": 1, "candidate_only": 1, "fhs_only": 1, "neither": 0})
        self.assertEqual(result["evaluable_events"], 3)
        self.assertEqual(result["event_detection_difference"], 0)

    def test_fhs_event_members_require_unique_scan_and_cell(self):
        listing = "scan_utc,subpoint,row_2km,col_2km,event_id\n2026-03-21T19:15:00Z,1050,12,24,fire-A\n"
        with TemporaryDirectory(prefix="fy4b-fhs-event-test-") as scratch:
            file = Path(scratch) / "events.csv"
            file.write_text(listing, encoding="utf-8")
            members = read_event_members(file, Window(10, 20, 16, 16))
            self.assertEqual(list(members.values()), [{(2, 4): "fire-A"}])
            file.write_text(listing + "2026-03-21T19:15:00Z,1050,12,24,fire-B\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate event member"):
                read_event_members(file, Window(10, 20, 16, 16))

    def test_fhs_false_alarm_denominator_uses_verified_background_and_shared_support(self):
        shape = (8, 8)
        reference = np.zeros(shape, dtype=bool)
        reference[0, 0] = True
        labels = np.zeros(shape, dtype="u1")
        labels[0, 1], labels[1, 4], labels[2, 5], labels[3, 7] = 1, 1, 2, 2
        labels[4, 0], labels[5, 3], labels[6, 5] = 3, 4, 4
        valid = np.ones(shape, dtype=bool)
        valid[0, 0] = False
        valid[3, 7] = False
        day = np.indices(shape)[0] < 4
        vza = np.full(shape, 40, dtype="f4")
        vza[5, 3] = 55
        official = np.zeros(shape, dtype=bool)
        official[0, 1] = official[2, 5] = official[6, 5] = True
        scores = np.zeros(shape, dtype="f4")
        scores[1, 4] = scores[3, 7] = scores[5, 3] = scores[7, 7] = 5
        counts = compare_masks(official, valid, scores, np.ones_like(valid), reference, np.ones_like(scores),
                               background=(labels, day, vza))["verified_background"]
        self.assertEqual(counts["provided_background_cells"], 7)
        self.assertEqual(counts["excluded_outside_common_support"], 1)
        self.assertEqual(counts["excluded_near_reference_fire"], 1)
        totals = counts["groups"]["all"]
        self.assertEqual(totals["verified_negative_cells"], 5)
        for algorithm in ("official_fhs", "diurnal_locked"):
            self.assertEqual(totals["methods"][algorithm],
                             {"false_positives":2, "true_negatives":3, "false_positive_rate":.4})
        self.assertEqual(counts["groups"]["night_vza_ge45"]["methods"]["diurnal_locked"]["false_positive_rate"], 1)
        self.assertIsNone(counts["groups"]["day_vza_ge45"]["methods"]["official_fhs"]["false_positive_rate"])

    def test_verified_background_preserves_scan_subpoint_and_rejects_duplicate_cells(self):
        with TemporaryDirectory(prefix="fy4b-fhs-background-test-") as directory:
            path = Path(directory) / "verified.csv"
            time = datetime(2026, 3, 21, 3, 30, tzinfo=timezone.utc)
            source = ("scan_utc,subpoint,row_2km,col_2km,label,background_class\n"
                      "2026-03-21T03:30:00Z,1050,301,403,0,clear_land\n"
                      "2026-03-21T03:30:00Z,1330,301,403,0,hot_bare_land\n")
            path.write_text(source, encoding="utf-8")
            labels = read_verified_background(path, Window(300, 400, 24, 24))
            self.assertEqual(labels[(time, "1050")][1, 3], 1)
            self.assertEqual(labels[(time, "1330")][1, 3], 2)
            path.write_text(source+"2026-03-21T11:30:00+08:00,1050,301,403,0,clear_land\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                read_verified_background(path, Window(300, 400, 24, 24))
            path.write_text(source+"2026-03-21T03:30:00Z,1050,302,403,1,clear_land\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Invalid"):
                read_verified_background(path, Window(300, 400, 24, 24))
        self.assertFalse(path.exists())

    def test_regional_dn_cache_slices_native_codes_and_evicts_within_budget(self):
        with TemporaryDirectory(prefix="fy4b-raw-cache-test-") as scratch:
            path = Path(scratch) / "native_planes.hdf"
            shape = (2748, 2748)
            with h5py.File(path, "w") as file:
                c07 = file.create_dataset("c07", shape=shape, chunks=shape, dtype=">u2",
                                          compression="gzip", fillvalue=3)
                c13 = file.create_dataset("c13", shape=shape, chunks=shape, dtype=">u2",
                                          compression="gzip", fillvalue=4)
                c07[11, 16] = 23
                c13[12, 17] = 42
            cache = RegionalDNCache(Window(20, 30, 32, 32), 512)
            first = np.s_[11:15, 16:20]
            second = np.s_[12:16, 17:21]
            with h5py.File(path, "r") as file:
                initial = cache.read(file["c07"], first)
                np.testing.assert_array_equal(initial, file["c07"][first])
                self.assertFalse(initial.flags.writeable)
                np.testing.assert_array_equal(cache.read(file["c07"], second), file["c07"][second])
                np.testing.assert_array_equal(cache.read(file["c13"], second), file["c13"][second])
                np.testing.assert_array_equal(cache.read(file["c07"], first), file["c07"][first])
            self.assertEqual(cache.metrics(), {"limit_bytes":512, "peak_bytes":512,
                                               "hits":1, "decodes":3, "bypasses":0})
            info = path.stat()
            os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns+2_000_000_000))
            with h5py.File(path, "r") as changed, self.assertRaisesRegex(ValueError, "changed"):
                cache.read(changed["c07"], first)
        self.assertFalse(path.exists())

    def test_projected_navigation_uses_half_fine_cell_center_for_coarse_grid(self):
        w = Window(1500, 1600, 32, 32)
        idx = np.indices((16, 16))
        step = GEOS_HEIGHT * NOMINAL_GRID_STEP_RAD
        center = (5496-1)/2
        inverse = Transformer.from_crs(nominal_geos_crs("1050"), 4326, always_xy=True)
        latlon = []
        for offset in (0., .5):
            lon, lat = inverse.transform((w.col + 2*idx[1] + .5 + offset - center) * step,
                                         (center - w.row - 2*idx[0] - .5) * step)
            latlon.append(np.stack((lat, lon), axis=-1))
        good = np.ones(idx.shape[1:], dtype=bool)
        self.assertLess(nominal_grid_error(latlon[0], good, w, "1050", 2), 1e-7)
        self.assertAlmostEqual(nominal_grid_error(latlon[1], good, w, "1050", 2), .5)

    def test_tiling_core_coverage_at_nondivisible_roi_and_grid_edge(self):
        region = Window(0, 4, 108, 130)
        visited = np.zeros((region.height, region.width), dtype=int)
        for core, context in plan_tiles(region, 64):
            self.assertLessEqual(max(core.height, core.width), 64)
            self.assertTrue(all(size % 2 == 0 for size in vars(context).values()))
            y0, y1, x0, x1 = published_bounds(core, context)
            visited[y0:y1, x0-region.col:x1-region.col] += 1
        expected = np.ones_like(visited)
        expected[:16, :] = 0
        expected[:, :12] = 0
        np.testing.assert_array_equal(visited, expected)

    def test_conditional_threshold_retains_zero_budget_and_conservative_ties(self):
        scores = np.array([-np.inf, -3, 0, 1, 1, 2], dtype="f4")
        self.assertEqual(fit_threshold(scores, 1_000), (2., 0))
        cutoff, cap = fit_threshold(scores, 400_000)
        self.assertEqual((cutoff, cap), (1., 2))
        self.assertEqual(int((scores > cutoff).sum()), 1)
        self.assertEqual(fit_threshold(np.full(10, -np.inf, dtype="f4"), 1_000), (np.inf, 0))
        with self.assertRaisesRegex(ValueError, "unknown"):
            fit_threshold(np.array([np.nan], dtype="f4"), 1_000)

    def test_clear_control_requires_clear_centers_and_preserves_optics_tiers(self):
        counts = np.zeros((3, 3, 5), dtype=int)
        counts[0, 0, 4] = 1
        counts[0, 1, [0, 4]] = 1
        counts[1, 1, 2] = 1
        counts[2, 2, 4] = 1
        nominal = np.full((3, 3), 2)
        nominal[2, 2] = 0
        window = [0, 3, 0, 3]
        cloud = {"FY_zero_based_window": window,
                 "actual_750m_center_cloud_class_counts": counts,
                 "original_FY_center_interp_C2_nominal": nominal}
        optics = {"FY_window_zero_based": window,
                  "native_optics_ideal_cell_masks": {
                      "full": np.ones((3, 3), dtype=bool),
                      "single_scan": np.eye(3, dtype=bool),
                      "individual_1m_inset": np.zeros((3, 3), dtype=bool)}}

        masks = control_masks(cloud, optics)

        np.testing.assert_array_equal(np.argwhere(masks["nominal_confident_clear"]), [[0, 0]])
        np.testing.assert_array_equal(np.argwhere(masks["nominal_clear_next_to_cloud_centers"]), [[0, 0]])
        np.testing.assert_array_equal(np.argwhere(masks["conditional_optics_full"]), [[0, 0], [2, 2]])
        self.assertFalse(masks["conditional_optics_individual_1m_inset"].any())

    def test_viirs_clear_mesh_checks_official_classes_time_and_adjacent_fires(self):
        codes = np.array([5, 5, 5, 4, 7, 5], dtype="u1")
        qa = np.array([0, 1 << 5, 1 << 10, 0, 0, 0], dtype="u4")
        np.testing.assert_array_equal(valid_clear_land(codes, qa, np.zeros_like(codes),
                                                       np.array([1, 1, 1, 1, 1, 2])),
                                      [True, False, False, False, False, False])

        y, x = np.meshgrid(np.linspace(-.75, .75, 32), [-.75, -.25, .25, .75], indexing="ij")
        times = np.array([1000.0])
        starts, ends = np.array([900.0]), np.array([902.0])
        nominal = np.array([True])
        fire = np.full(x.shape, 5, dtype="u1")
        clear = np.ones_like(fire, dtype=bool)
        local = [0, 1, 0, 1]
        masks, _ = paired_centers(local,times,starts,ends,nominal,y,x,fire,clear,0)
        self.assertTrue(masks["margin_02"][0, 0])

        late, _ = paired_centers(local,times,starts+600,ends+600,nominal,y,x,fire,clear,0)
        self.assertFalse(late["full"][0, 0])
        fire[31, 3] = 7
        clear[31, 3] = False
        occupied, _ = paired_centers(local,times,starts,ends,nominal,y,x,fire,clear,0)
        self.assertFalse(occupied["full"][0, 0])

    def test_radiance_aggregation_preserves_constant_and_missing_support(self):
        radiant = np.ones((4, 4), dtype="f4") * 10
        np.testing.assert_array_equal(block_mean(radiant), np.full((2, 2), 10))
        radiant[0, 0] = np.nan
        self.assertTrue(np.isnan(block_mean(radiant)[0, 0]))
        rad = np.array([[1, 3], [3, 3]], dtype="f4")
        band = Band(rad, rad, np.zeros_like(rad, dtype=bool),
                    np.array([320, 300, 280, 270.]), -1, 4)
        self.assertEqual(float(lookup_temperature(block_mean(rad), band)[0, 0]), 290)
        self.assertNotEqual(float(block_mean(lookup_temperature(rad, band))[0, 0]), 290)

    def test_radiance_excess_uses_calibrated_noise_floor_and_same_phase_neighbors(self):
        heat = np.array([[282.0, np.nan]], dtype="f4")
        rad = np.array([[5.0, np.nan]], dtype="f4")
        band = Band(heat, rad, np.zeros(heat.shape, dtype=bool), np.arange(280, 285), 2.0, 1.0)
        contrast = radiance_contrast(band, np.array([[2.0, np.nan]]), np.zeros(heat.shape))
        self.assertEqual(float(contrast[0, 0]), 1.0)
        self.assertTrue(np.isnan(contrast[0, 1]))

        weak = np.full((5, 5), 2, dtype="f4")
        valid = np.ones((5, 5), dtype=bool)
        day = np.zeros_like(valid)
        self.assertEqual(float(contiguous_support(weak, valid, day)[2, 2]), 2.0)
        day[1:4, 1:4] = True
        day[2, 2] = False
        self.assertEqual(float(contiguous_support(weak, valid, day)[2, 2]), 0.0)

        scores = np.array([1, 2, 3, 4, 100], dtype="f4")
        support = np.array([True, True, True, True, False])
        tail = normalize_upper_tail(scores, support)
        self.assertTrue(np.all(np.diff(tail[:4]) > 0))
        self.assertTrue(np.isneginf(tail[4]))
        np.testing.assert_allclose(normalize_upper_tail(scores + 10, support), tail)

    def test_scan_line_decode_and_match_boundary(self):
        packet = np.array([[20260320043405550, 20260320043406406], [9999, 9999]], dtype="i8")
        starts = decode_line_times(packet)
        self.assertAlmostEqual(float(starts[0, 1] - starts[0, 0]), .856, places=5)
        self.assertTrue(np.isnan(starts[1]).all())
        self.assertEqual(best_match(np.array([np.nan, 550.0]), 1000.0), (1, -450))
        self.assertIsNone(best_match(np.array([np.nan, 549.9]), 1000.0))

    def test_reference_frp_sums_unique_same_platform_minute_points_in_one_cell(self):
        t0 = datetime(2026, 3, 20, 4, 30, tzinfo=timezone.utc)
        minute = t0.timestamp() + 30
        scan = Scan(t0, t0 + timedelta(minutes=15), "1050", Path("fine"), Path("coarse"))
        window = Window(0, 0, 16, 16)
        zeros = np.zeros((window.height, window.width), dtype="f4")
        valid = np.ones_like(zeros, dtype=bool)
        band = Band(zeros, zeros, ~valid, np.zeros(1), 1, 0)
        time = np.full(window.height, minute)
        tile = Tile(scan, time, time, 0, band, band, band)
        features = Features(tile, zeros, zeros, zeros, valid, valid, zeros)
        decision = Decision(features, {"rule": valid}, {}, zeros, zeros, zeros,
                            zeros, zeros, zeros, zeros, zeros)
        point = ReferencePoint(18.0, 82.0, minute, 1, 1, "N21", 8.0)
        points = [point, point, ReferencePoint(18.01, 82.0, minute, 1, 1, "N21", 7.0),
                  ReferencePoint(18.02, 82.0, minute, 1, 1, "N20", 100.0),
                  ReferencePoint(18.03, 82.0, minute + 60, 1, 1, "N21", 100.0),
                  ReferencePoint(18.04, 82.0, minute, 1, 1, "N21", 0.0),
                  ReferencePoint(18.06, 82.0, minute, 1, 2, "N21", 10.0)]

        first, second = reference_matches(points, [decision], valid, window)

        self.assertEqual((first["frp_group"], first["same_platform_minute_frp_group"]), ("<10", "10-<30"))
        self.assertEqual(first["same_platform_minute_frp_points"], 2)
        self.assertEqual(first["same_platform_minute_frp_mw"], 15.0)
        self.assertEqual(second["same_platform_minute_frp_mw"], 10.0)
        adjacent = {t0 + timedelta(minutes=15): time + 600}
        between = ReferencePoint(18.02, 82.0, minute + 420, 1, 1, "N21", 40.0)
        self.assertEqual(len(reference_matches([between], [decision], valid, window)), 1)
        self.assertEqual(reference_matches([between], [decision], valid, window, adjacent), [])
        self.assertEqual(len(reference_matches([point], [decision], valid, window, adjacent)), 1)

    def test_reference_search_span_uses_observed_rows_after_nominal_start(self):
        nominal = datetime(2026, 3, 24, 14, 15, tzinfo=timezone.utc)
        scan = Scan(nominal, nominal + timedelta(minutes=15), "1050", Path("fine"), Path("coarse"))
        clock = nominal.timestamp()
        start = np.array([clock + 550, clock + 600, clock + 700, np.nan])
        end = np.array([clock + 552, clock + 602, clock + 699, clock + 702])
        zeros = np.zeros((2, 2), dtype="f4")
        band = Band(zeros, zeros, zeros.astype(bool), np.zeros(1), 1, 0)
        tile = Tile(scan, start, end, clock + 900, band, band, band)
        reference_start, reference_end = scan_line_time_span([tile])
        self.assertEqual(reference_start, nominal + timedelta(seconds=551))
        self.assertEqual(reference_end, nominal + timedelta(seconds=601))

    def test_future_scans_are_excluded_and_nearest_prior_is_selected(self):
        today = datetime(2026, 3, 20, 4, 30, tzinfo=timezone.utc)
        prior = today - timedelta(days=1)
        later = today + timedelta(minutes=15)
        before = prior - timedelta(minutes=15)
        scans = {d: Scan(d, d + timedelta(minutes=15), "1050", Path("a"), Path("b"))
                 for d in (today, later, before)}
        self.assertIsNone(temporal_match(scans, today, today, 15))
        self.assertEqual(temporal_match(scans, prior, today, 15).start, before)
        self.assertIsNone(temporal_match(scans, prior, today, 0))

    def test_history_trim_ignores_nan_and_rejects_warm_top_tail(self):
        values = [np.array([[v]], dtype="f4") for v in (293, 294, 295, 296, 380, np.nan)]
        base, count = robust_history(values, (1, 1))
        self.assertEqual(count[0, 0], 5)
        self.assertEqual(base[0, 0], 294.5)
        self.assertTrue(np.isnan(robust_history([], (1, 1))[0][0, 0]))

    def test_ring_exclusion_and_both_landcover_fallbacks(self):
        temperature = np.full((25, 25), 295, dtype="f4")
        temperature[11:14, 11:14] = 380
        target = np.zeros_like(temperature, dtype=bool)
        target[12, 12] = True
        background = np.ones_like(target)
        classes = np.ones_like(temperature, dtype="i4")
        classes[5:20, 5:20] = 2
        classes[7:18, 7:18] = 1
        classes[12, 12] = 2
        baseline, mad, quality = space_background(temperature, background, target, classes)
        self.assertEqual(quality[12, 12], 2)
        self.assertEqual(baseline[12, 12], 295)
        self.assertEqual(mad[12, 12], 0)
        classes[:] = 1
        classes[12, 12] = 2
        _, _, quality = space_background(temperature, background, target, classes)
        self.assertEqual(quality[12, 12], 3)

    def test_alternative_primary_ring_retains_expanded_clear_support(self):
        temperature = np.full((21, 21), 300, dtype="f4")
        temperature[7:14, 7:14] = 280
        temperature[9:12, 9:12] = 360
        target = np.zeros_like(temperature, dtype=bool)
        target[10, 10] = True
        clear = np.ones_like(target)

        for radius, expected in ((3, 280), (5, 300), (7, 300)):
            with self.subTest(radius=radius):
                background, _, quality = space_background(temperature, clear, target, primary_radius=radius)
                self.assertEqual(background[10, 10], expected)
                self.assertEqual(quality[10, 10], 1)

        clear[7:14, 7:14] = False
        background, _, quality = space_background(temperature, clear, target, primary_radius=3)
        self.assertEqual(background[10, 10], 300)
        self.assertEqual(quality[10, 10], 2)

    def test_rule_distinguishes_joint_fallback_absolute_and_missing(self):
        shape = (4, 4)
        shape4 = (2, 2)
        bt = np.full(shape, 310, dtype="f4")
        bt[0, 3] = 350
        valid = np.ones(shape, dtype=bool)
        valid[1, 3] = False
        band = Band(bt, bt, ~valid, np.zeros(4), 1, 0)
        current = datetime(2026, 3, 20, 4, 30, tzinfo=timezone.utc)
        scan = Scan(current, current, "1050", Path("a"), Path("b"))
        row_time = np.zeros(shape[0])
        tile = Tile(scan, row_time, row_time, 0, band, band, band)
        sza = np.zeros(shape, dtype="f4")
        feat = Features(tile, sza, sza, sza, valid, valid, np.full(shape4, 20, dtype="f4"))
        evidence = np.full(shape, 8, dtype="f4")
        evidence[0, 1] = 11
        days = np.full(shape, 5)
        days[0, 1] = 1
        days[1, 0] = 4
        evidence[1, 0] = 9
        coarse = np.full(shape4, 1, dtype="f4")
        coarse[0, 1] = -4
        alarms, branches = classify(feat, evidence, np.full_like(evidence, 10),
                                    np.full_like(evidence, 4), days, coarse, Thresholds())
        self.assertTrue(branches["joint"][0, 0])
        self.assertTrue(branches["history_fallback"][0, 1])
        self.assertFalse(alarms["rule"][0, 2])
        self.assertTrue(branches["absolute"][0, 3])

        decision = Decision(feat, alarms, branches, evidence, np.full_like(evidence, 4),
                            days, evidence, evidence, coarse, evidence, np.full_like(evidence, 10))
        _, history, absolute, context = rule_margins(decision, Thresholds())
        self.assertTrue(history[0, 0])
        self.assertFalse(history[0, 1])
        self.assertEqual(context["c07_space"][0, 0], 1)
        self.assertEqual(context["c07_space"][0, 1], 1)
        self.assertEqual(context["c07_history"][0, 0], 1)
        self.assertEqual(context["c07_history"][0, 1], np.inf)
        self.assertEqual(context["btd4"][0, 0], 16)
        self.assertEqual(context["btd4"][0, 1], 14)
        self.assertEqual(absolute["c07_absolute"][0, 3], 10)
        self.assertFalse(alarms["rule"][1, 3])

        self.assertTrue(branches["joint"][1, 0])
        for tightening, should_pass in ((1.5, True), (3, False)):
            with self.subTest(tightening=tightening):
                config = Thresholds(min_history_days=5, fallback_tightening=tightening)
                _, variant = classify(feat, evidence, decision.space_mad, decision.temporal, days, coarse, config)
                self.assertFalse(variant["joint"][1, 0])
                self.assertEqual(variant["history_fallback"][1, 0], should_pass)
                _, history, _, context = rule_margins(decision, config)
                self.assertFalse(history[1, 0])
                self.assertEqual(context["c07_space"][1, 0] > 0, should_pass)
                self.assertTrue(history[0, 0])

    def test_official_cloud_checks_qa_and_time_and_cleans_fixture(self):
        t0 = datetime(2026, 3, 20, 4, 30, tzinfo=timezone.utc)
        coarse = Path(
            "FY4B-_AGRI--_N_DISK_1050E_L1-_FDI-_MULT_NOM_20260320043000_"
            "20260320044459_4000M_V0001.HDF")
        scan = Scan(t0, t0 + timedelta(minutes=15, seconds=-1), "1050", Path("fine.HDF"), coarse)
        window = Window(0, 0, 32, 32)
        with TemporaryDirectory(prefix="fy4b-clm-test-") as scratch:
            path = Path(scratch) / clm_filename(scan).replace("V0001.NC", "V0002.NC")
            with h5py.File(path, "w") as source:
                source.attrs["date_created"] = "2026-03-20T04:47:00Z"
                source["nominal_satellite_subpoint_lon"] = 105.0
                clm = source.create_dataset("CLM", shape=(2748, 2748), dtype="u1",
                                            chunks=(32, 32), fillvalue=3)
                dqf = source.create_dataset("DQF", shape=(2748, 2748), dtype="u1",
                                            chunks=(32, 32), fillvalue=1)
                clm[0, 0:3] = [0, 2, 127]
                dqf[0, 3] = 4
            self.assertEqual(index_clm(Path(scratch))[clm_scan_key(scan)], path)
            invalid, created = read_clm(path, scan, window)
            self.assertEqual(int(invalid.sum()), 4)
            self.assertEqual(created - t0.timestamp(), 17 * 60)
            with h5py.File(path, "r+") as source:
                source.attrs["time_coverage_end"] = "2026-03-20T04:42:00Z"
                source.attrs["date_created"] = "2026-03-20T04:33:00Z"
            with self.assertRaisesRegex(ValueError, "precedes observation"):
                read_clm(path, scan, window)
            offline_mask, availability = read_clm(path, scan, window, offline=True)
            np.testing.assert_array_equal(offline_mask, invalid)
            self.assertTrue(np.isnan(availability))
            wrong_scan = Scan(t0, t0 + timedelta(minutes=15), scan.subpoint, scan.fine, scan.coarse)
            with self.assertRaisesRegex(ValueError, "does not match the paired AGRI scan"):
                read_clm(path, wrong_scan, window)
            (Path(scratch) / clm_filename(scan)).touch()
            with self.assertRaisesRegex(ValueError, "Multiple official CLM files for the same scan"):
                index_clm(Path(scratch))
        self.assertFalse(path.exists())

    def test_fhs_comparison_uses_same_scan_grid_and_quality_support(self):
        start = datetime(2026, 3, 22, 6, tzinfo=timezone.utc)
        end = start + timedelta(minutes=15) - timedelta(seconds=1)
        scan = Scan(start, end, "1050", Path("fine.HDF"), Path("coarse.HDF"))
        name = "FY4B-_AGRI--_N_DISK_1050E_L2-_FHS-_MULT_NOM_20260322060000_20260322061459_2000M_V0002.NC"
        window = Window(0, 0, 16, 16)
        with TemporaryDirectory(prefix="fy4b-fhs-test-") as scratch:
            path = Path(scratch) / name
            with h5py.File(path, "w") as source:
                source["nominal_satellite_subpoint_lon"] = 105.0
                tags = source.create_dataset("FHS", shape=(5496, 5496), dtype="i2",
                                             chunks=(16, 16), fillvalue=0)
                dqf = source.create_dataset("DQF", shape=(5496, 5496), dtype="u1",
                                            chunks=(16, 16), fillvalue=0)
                tags[0, :7] = [10, 100, 200, 10, 100, 10, 100]
                dqf[0, 3:7] = [1, 1, 2, 3]
            fire, valid = read_fhs(path, scan, window)
            self.assertTrue(valid[0, :2].all())
            self.assertFalse(valid[0, 2:7].any())
            with self.assertRaisesRegex(ValueError, "does not match the scan"):
                read_fhs(path, Scan(start, end, "1330", scan.fine, scan.coarse), window)

        reference = np.zeros_like(valid)
        reference[0, [0, 1, 3]] = True
        scores = np.zeros(valid.shape, dtype="f4")
        scores[0, :4] = [-1, 2, 20, 30]
        result = compare_masks(fire, valid, scores, np.ones_like(valid), reference, np.zeros_like(scores))
        self.assertEqual(result["common_cells"], 2)
        self.assertEqual(result["common_reference_cells"], 2)
        self.assertEqual(result["official_fhs"]["same_cell_hits"], 1)
        self.assertEqual(result["diurnal_locked"]["same_cell_hits"], 1)
        self.assertEqual(result["diurnal_at_fhs_alert_budget"]["alerts"], 1)
        self.assertEqual(result["official_and_locked_alert_overlap"], 0)
        self.assertFalse(path.exists())

    def test_alert_budget_is_conservative_with_ties_and_missing_scores(self):
        values = np.array([-np.inf, 1, 2, 9, 9, 10], dtype="f4")
        cutoff = budget_threshold(values, 2)
        self.assertEqual(cutoff, 9)
        self.assertEqual(int((values > cutoff).sum()), 1)
        self.assertEqual(int((values > budget_threshold(values, 5)).sum()), 5)

    def test_equal_per_frame_budget_fits_no_reference_labels(self):
        scores = np.array([1, 2, 3, 4, 100, 200, 300, 400], dtype="f4")
        block = Block("two frames", 8, np.array(["<10", ">=30"]), np.zeros(2),
                      {"test": scores}, {"test": np.array([4, 300], dtype="f4")},
                      [4, 4], np.array([0, 1]),
                      reference_minute_groups=np.array(["10-<30", ">=30"]))
        result = measure_frame_budget([block], "test", 250_000)
        self.assertEqual(result["alarms"], 2)
        self.assertEqual(result["hits"], 1)
        self.assertEqual(result["matched_positive_cells"], 2)
        self.assertEqual(result["frp"]["<10"], {"n": 1, "hits": 1})
        self.assertEqual(result["frp"][">=30"], {"n": 1, "hits": 0})
        self.assertEqual(result["same_platform_minute_frp"]["10-<30"], {"n": 1, "hits": 1})

    def test_view_bands_share_frame_budget_and_can_use_locked_individual_cutoffs(self):
        block = Block("two bands", 4, np.array(["<10", ">=30"]), np.array([400, 120]),
                      {"test": np.array([2, 4, 8, 10], dtype="f4")},
                      {"test": np.array([4, 8], dtype="f4")}, [4], np.array([0, 0]),
                      eligible_vza=np.array([20, 44, 45, 65], dtype="f4"),
                      reference_vza=np.array([44, 45], dtype="f4"))

        shared = measure_view_bands([block], "test", 500_000)
        self.assertEqual((shared["<45"]["alarms"], shared[">=45"]["alarms"]), (0, 2))
        self.assertEqual(shared[">=45"]["within_300s"], {"n": 1, "hits": 1})
        self.assertEqual(shared[">=45"]["frp_at_least_30_mw"], {"n": 1, "hits": 1})
        self.assertEqual(shared[">=45"]["vza_min"], 45)

        cutoffs = view_budget_cutoffs([block], "test", 500_000)
        self.assertEqual(cutoffs, {"<45": 2, ">=45": 8})
        separate = measure_view_bands([block], "test", 500_000, cutoff=cutoffs)
        self.assertEqual((separate["<45"]["alarms"], separate[">=45"]["alarms"]), (1, 1))
        self.assertEqual((separate["<45"]["hits"], separate[">=45"]["hits"]), (1, 0))

    def test_vza_routing_uses_each_score_with_its_own_cutoff(self):
        angle = np.array([44.99, 45.0, 70.0], dtype="f4")
        peak = np.array([1.0, 10.0, 0.0], dtype="f4")
        adaptive = np.array([0.0, 1.9, 2.25], dtype="f4")
        margins = vza_routed_night_margin(angle, peak, adaptive, 0.5, 2.0)
        np.testing.assert_array_equal(margins > 0, [True, False, True])

    def test_elevated_projection_matches_nominal_axes_and_expands_off_nadir(self):
        lon = np.array([105., 74., 146., 79.6, 178.])
        lat = np.array([0., 17., -30., 43., 28.])
        zero = np.zeros(lon.shape)
        y0, x0 = project_grid(lon, lat, "1050")
        yn, xn = project_elevated_grid(lon, lat, zero, "1050")
        np.testing.assert_allclose(yn, y0, atol=1e-8, rtol=0)
        np.testing.assert_allclose(xn, x0, atol=1e-8, rtol=0)

        high_y, high_x = project_elevated_grid(lon, lat, np.full(lon.shape, 1000.), "1050")
        self.assertEqual(high_y[0], yn[0])
        self.assertEqual(high_x[0], xn[0])
        self.assertGreater(high_x[2], xn[2])
        self.assertGreater(high_y[2], yn[2])
        self.assertLess(high_y[3], yn[3])

    def test_registered_event_pairing_leaves_unobserved_events_out_of_recall(self):
        observed = {"same_cell": True, "any_neighbor": True}
        missed = {"same_cell": False, "any_neighbor": True}
        records = [{"events": {
            "one": {"results": {"locked_peak": observed, "locked_adaptive": observed}},
            "two": {"results": {"locked_peak": missed, "locked_adaptive": observed}},
            "three": {"results": {"locked_peak": None, "locked_adaptive": None}},
        }}]
        self.assertEqual(paired_summary(records, "locked"), {
            "both": 1, "peak_only": 0, "adaptive_only": 1, "neither": 0, "no_eligible_reference": 1,
        })

    def test_one_cell_matching_does_not_reuse_alarms_or_cross_scan(self):
        references = np.array([[2, 2], [3, 2]])
        self.assertEqual(one_cell_hits(references, np.array([[3, 3]])), 1)
        self.assertEqual(one_cell_hits(references, np.array([[3, 3], [1, 1]])), 2)
        self.assertEqual(one_cell_hits(references, np.array([[6, 6]])), 0)
        self.assertEqual(one_cell_hits(references, np.empty((0, 2), dtype=int)), 0)

    def test_recurrence_needs_separated_days_and_preserves_new_heating(self):
        from module1.rule import recurrence_penalty
        current = np.array([[7, 12, 7, 7, 7]], dtype="f4")
        day = np.ones_like(current, dtype=bool)
        history = [(age, np.array([row], dtype="f4")) for age, row in [
            (1, [7, 7, 7, 7, 7]), (2, [0, 0, 7, 0, 0]),
            (3, [7, 7, 7, np.nan, 7]), (5, [0, 0, 0, np.nan, 0]),
            (7, [7, 7, 0, 7, 7]), (8, [0, 0, 0, 0, 0])]]
        rise = np.array([[0, 0, 0, 0, 4]], dtype="f4")
        np.testing.assert_array_equal(recurrence_penalty(history, current, day, rise),
                                      np.array([[5, 0, 0, 0, 0]], dtype="f4"))
        self.assertFalse(recurrence_penalty([], current, day, None).any())

    def test_static_catalog_uses_distinct_days_before_cutoff_only(self):
        from unittest.mock import patch
        from module1.reference import stationary_catalog
        w = Window(0, 0, 32, 32)
        header = "latitude,longitude,acq_date,type,confidence\n"
        rows = ("0,2,2026-03-01,2,80\n0,2,2026-03-01,2,80\n"
                "0,3,2026-03-01,2,80\n0,3,2026-03-02,2,80\n"
                "0,2,2026-03-03,2,80\n0,4,2026-03-02,0,80\n")
        # Deliberately mock the geometry to isolate admission and time semantics.
        with TemporaryDirectory() as temp:
            path = Path(temp) / "catalog.csv"
            path.write_text(header + rows, encoding="utf-8")
            with patch("module1.reference.project_grid", side_effect=lambda x, y, _: (y, x)):
                mask = stationary_catalog(path, w, "1050",
                                          datetime(2026, 3, 3, tzinfo=timezone.utc), 2)
        self.assertEqual(int(mask.sum()), 1)
        self.assertTrue(mask[0, 3])

    def test_radiance_injection_quantizes_native_dn_and_rejects_saturation(self):
        from module1.inject import KERNEL, quantized_injection
        shape = (2, 2)
        band = Band(np.full(shape, 300, dtype="f4"), np.full(shape, .3, dtype="f4"),
                    np.zeros(shape, dtype=bool), np.array([320, 310, 300, 290, 280]),
                    -.1, .5)
        add = np.array([[.06, 2.0], [0, 0]], dtype="f4")
        modified, bad = quantized_injection(band, add)
        self.assertAlmostEqual(float(KERNEL.sum()), 1, places=6)
        self.assertAlmostEqual(float(modified.radiance[0, 0]), .4, places=6)
        self.assertEqual(float(modified.temperature[0, 0]), 310)
        self.assertTrue(bad[0, 1])
        np.testing.assert_array_equal(modified.temperature[1], band.temperature[1])

    def test_inland_glint_exemption_preserves_coast_and_missing_geometry(self):
        from module1.inland import buffered_land
        from module1.rule import glint_allowed
        centers = np.ones((9, 9), dtype=bool)
        centers[:, :2] = False
        interior = buffered_land(centers, 2)
        self.assertFalse(interior[4, 3])
        self.assertTrue(interior[4, 4])
        self.assertFalse(interior[0, 4])
        sza = np.array([[10, 10, 100, 10, np.nan]], dtype="f4")
        glint = np.array([[12, 12, 12, 23, 12]], dtype="f4")
        direct = glint_allowed(sza, glint, 20, np.array([[False, True, False, False, True]]))
        np.testing.assert_array_equal(direct, [[False, True, True, True, False]])

    def test_temporal_filters_restart_at_gaps_and_ignore_padding(self):
        from module1.temporal_detection import filters, history

        valid = np.ones((2, 2), bool)
        valid[1, 1] = False
        fine = np.zeros((13, 2, 2), dtype="f4")
        fine[1] = .5
        temporal = np.zeros((8, 2, 2), dtype="f4")
        temporal[0] = 99  # Missing lag, must not be used.
        temporal[1], temporal[5] = .5, 1
        a = dict(fine=fine, eligible=valid, temporal=temporal, spatial=np.zeros_like(valid, dtype=float))
        a["spatial"][0, 1] = np.nan
        now, past, mask = history(a)
        self.assertEqual(int(mask.sum()), 2)
        self.assertFalse(past[0].any())
        self.assertFalse(mask[:, 0, 1].any())
        self.assertFalse(mask[:, 1, 1].any())
        observed = filters(now, past, mask)
        self.assertEqual(observed["cusum"][0, 0], 0.)
        self.assertEqual(observed["step"][0, 0], 0.)
        self.assertGreater(observed["ewma"][0, 0], 0.)
        self.assertTrue(all(v[0, 1] == 0. for v in observed.values()))
        temporal[4] = 2
        with self.assertRaisesRegex(ValueError, "validity masks"):
            history(a)

    def test_value_ablation_keeps_clock_order_flags_and_current(self):
        from module1.temporal_archive_audit import retain_lags

        x = np.arange(40).reshape(5, 2, 2, 2) + 1
        y = retain_lags(x, 1)
        self.assertTrue((y[:3, 0] == 0).all())
        np.testing.assert_array_equal(y[:, 1], x[:, 1])
        np.testing.assert_array_equal(y[3:], x[3:])
        np.testing.assert_array_equal(retain_lags(x, 4), x)
        with self.assertRaises(ValueError):
            retain_lags(x, 5)

    def test_state_filter_missing_lags_revert_to_prior_and_decay_with_age(self):
        from module1.fire_states import EDGES, posterior

        counts = np.ones((3, len(EDGES)+1))
        counts[0, 3] = 100
        counts[1:, -1] = 100
        a = dict(fine=np.zeros((13, 2, 2)), eligible=np.ones((2, 2), bool),
                 spatial=np.zeros((2, 2)), temporal=np.zeros((8, 2, 2)))
        a["temporal"][:4] = 5.
        self.assertFalse(posterior(a, counts, 30)[1].any())
        a["temporal"][4, 0, 0] = 1
        a["temporal"][7, 0, 1] = 1
        _, gain, _, probability = posterior(a, counts, 30)
        self.assertGreater(gain[0, 0], gain[0, 1])
        self.assertGreater(gain[0, 1], 0)
        self.assertTrue(((probability >= 0) & (probability <= 1)).all())
        np.testing.assert_array_equal(gain[1], 0)

    def test_common_band_drift_cancels_only_with_paired_history(self):
        from module1.spectral_change import correction, scores

        valid = np.ones((20, 20), bool)
        valid[0, 0] = False
        a = dict(eligible=valid, temporal=np.zeros((8, 20, 20)), fine=np.zeros((13, 20, 20)),
                 spatial=np.ones(valid.shape))
        a["fine"][4] = .5
        changes = np.full((2, *valid.shape), np.nan)
        paired = np.zeros(changes.shape, bool)
        base = np.arange(400.).reshape(valid.shape)
        for row in scores(a, "night", base, changes, paired).values():
            np.testing.assert_array_equal(row[valid], base[valid])
            self.assertEqual(row[0, 0], -np.inf)
        paired[0] = valid
        changes[0] = 3.
        with self.assertRaisesRegex(ValueError, "paired lag"):
            correction(a, changes, paired)
        a["temporal"][4] = 1
        control = correction(a, changes, paired)
        self.assertTrue((control["c07"][valid] > 0).all())
        np.testing.assert_array_equal(control["adjusted"], 0.)
        np.testing.assert_array_equal(control["combined"], 0.)
        changes[0, 10, 10] = 0.
        self.assertGreater(correction(a, changes, paired)["combined"][10, 10], 0.)

    def test_spectral_change_rejects_rails_at_both_ends_and_late_lines(self):
        from module1.spectral_change import longwave_changes
        from module1.observations import Scan, Window

        def file(root, stamp, channel, temperature_code, rail=None):
            size = 16 if channel == 7 else 8
            path = root / f"{stamp:%H%M}-{channel}.HDF"
            with h5py.File(path, "w") as stream:
                for key in ("Data Quality", "QA_Pixel_Flag", "QA_Scan_Flag"):
                    stream.attrs[key] = 0
                for key in ("CalQualityFlag", "NavQualityFlag", "L1QualityFlag"):
                    stream.create_dataset("QA/"+key, data=np.zeros(13, "u1"))
                stream.attrs["Data Creating Date"] = np.bytes_("2024-03-19")
                stream.attrs["Data Creating Time"] = np.bytes_("18:45:00")
                stream.create_dataset("NOMObs/NOMObsTime", data=np.full((size,2), int(stamp.strftime("%Y%m%d%H%M%S000"))))
                raw = np.full((size, size), temperature_code, dtype="u2")
                if rail is not None:
                    raw[rail] = 31
                band = stream.create_dataset(f"Data/NOMChannel{channel:02d}", data=raw)
                band.attrs["valid_range"] = [0, 31]
                lut = stream.create_dataset(f"Calibration/CALChannel{channel:02d}", data=np.arange(32)+270.)
                lut.attrs["valid_range"] = [200., 400.]
                stream.create_dataset("Calibration/CALIBRATION_COEF(SCALE+OFFSET)", data=np.ones((13,2)))
            return path

        with TemporaryDirectory() as temp:
            root = Path(temp)
            now = datetime(2024, 3, 19, 18, 30, tzinfo=timezone.utc)
            old = now - timedelta(minutes=15)
            current = Scan(now, now+timedelta(minutes=15), "1050", file(root, now, 7, 20), file(root, now, 13, 16, (0,0)))
            earlier = Scan(old, now, "1050", file(root, old, 7, 19), file(root, old, 13, 15, (0,1)))
            with h5py.File(earlier.coarse, "r+") as source:
                source["NOMObs/NOMObsTime"][1, 1] = 20240319183000000
            a = dict(eligible=np.ones((16,16), bool), fine=np.zeros((13,16,16)), coarse=np.ones((6,8,8)),
                     temporal=np.zeros((8,16,16)))
            a["coarse"][0] = 1./20
            a["coarse"][0, 0, 0] = 16./20
            a["fine"][4], a["temporal"][4] = 1./6, 1.
            changes, valid = longwave_changes(a, current, Window(0,0,16,16), {old: earlier})
            self.assertEqual(valid[0].sum(), 16*16-8-32)
            self.assertFalse(valid[1].any())
            self.assertFalse(valid[0, :2, :4].any())
            self.assertFalse(valid[0, 2:4].any())
            np.testing.assert_array_equal(changes[valid], 1.)

    def test_local_exchange_preserves_every_component_and_skips_unpaired_cells(self):
        from module1.spectral_change import within_spot

        base = np.zeros((30, 30))
        base[2, 2:4] = [10., 9.]
        base[20, 20:22] = [8., 7.]
        changed = -base
        valid = np.ones_like(base, bool)
        paired = valid.copy()
        paired[20, 21] = False
        actual = within_spot(base, changed, valid, paired)
        np.testing.assert_array_equal(actual[2, 2:4], [9., 10.])
        np.testing.assert_array_equal(actual[20, 20:22], [8., 7.])
        np.testing.assert_array_equal(np.sort(actual.ravel()), np.sort(base.ravel()))

    def test_memory_requires_recent_observed_confirmation_and_a_current_anomaly(self):
        from module1.spectral_change import memory_bonus

        a = dict(temporal=np.zeros((8, 2, 2)), fine=np.zeros((13, 2, 2)), spatial=np.ones((2, 2)))
        a["temporal"][[0, 2, 4, 6]] = 1.
        a["fine"][1] = .125
        a["fine"][1, 1, 0] = -.1
        a["spatial"][1, 1] = np.nan
        paired = np.ones((2, 2, 2), bool)
        paired[0, 0, 1] = False
        np.testing.assert_array_equal(memory_bonus(a, paired), [[.75, 0.], [0., 0.]])

    def test_separation_respects_peak_validity_and_does_not_wrap(self):
        from module1.temporal_detection import separate

        score = np.array([[13., 12., 11., 10., 9.], [1., 1., 1., 1., 1.]])
        evidence = np.array([[2., 4., 1., 7., 8.], [0., 0., 0., 0., 0.]])
        valid = np.ones_like(score, bool)
        valid[0, 3] = False
        safe = separate(score, evidence, valid, 2., True)
        spaced = separate(score, evidence, valid, 2., False)
        self.assertEqual(safe[0, 1], 12.)
        self.assertLess(spaced[0, 1], 12.)
        self.assertEqual(spaced[0, 4], 9.)
        self.assertEqual(safe[0, 3], -np.inf)
        self.assertEqual(safe[0, 0], 13.)

    def test_masked_spatial_network_retains_only_available_history_and_current_image(self):
        import torch
        from module1.spatiotemporal import HeatMap, signals

        dims = (20, 20)
        fine = np.zeros((13, *dims), dtype="f4")
        fine[11] = 1
        coarse = np.zeros((6, 10, 10), dtype="f4")
        coarse[3] = 1
        a = dict(eligible=np.ones(dims, bool), fine=fine, coarse=coarse, spatial=np.full(dims, np.nan),
                 temporal=np.zeros((8, *dims), dtype="f4"), edge=np.zeros(dims, bool))
        a["temporal"][0, 10, 10] = .5
        a["temporal"][4, 10, 10] = 1
        image, seq = signals(a, "night")
        self.assertEqual(seq[3, 1, 10, 10], 1)
        self.assertEqual(seq[3, 0, 10, 10], 1)
        a["temporal"][1:4] = 100
        np.testing.assert_array_equal(signals(a, "night")[1], seq)
        net = HeatMap(image.shape[0])
        x = torch.from_numpy(image)
        raw = torch.from_numpy(seq)
        zero = raw.clone()
        zero[:-1, 0] = 0.
        torch.testing.assert_close(net(x, raw, "mask_only"), net(x, zero, "series"))
        torch.testing.assert_close(net(x, raw, "single"), net(x, zero, "single"))

    def test_weak_alert_policies(self):
        from module1.sequence import weak_alert_policies

        score = np.array([1, 2, 2, 3, 4, 2], dtype="f4")
        prior = np.array([2, 1, 2, -np.inf, 2, -np.inf], dtype="f4")
        eligible = np.array([True, True, True, True, False, True])
        masks = weak_alert_policies(score, eligible, prior, weak_cutoff=1, strong_cutoff=2)
        self.assertEqual(set(masks), {"strong_only", "weak_immediate", "weak_two_frame"})
        np.testing.assert_array_equal(masks["strong_only"], [0, 0, 0, 1, 0, 0])
        np.testing.assert_array_equal(masks["weak_immediate"], [0, 1, 1, 1, 0, 1])
        np.testing.assert_array_equal(masks["weak_two_frame"], [0, 0, 1, 1, 0, 0])
        for cutoff in (-np.inf, 2, np.inf):
            masks = weak_alert_policies(score, eligible, prior, weak_cutoff=cutoff, strong_cutoff=cutoff)
            for mask in masks.values():
                np.testing.assert_array_equal(mask, eligible & (score > cutoff))
        for weak, strong in ((2, 1), (np.nan, 2), (1, np.nan)):
            with self.assertRaises(ValueError):
                weak_alert_policies(score, eligible, prior, weak_cutoff=weak, strong_cutoff=strong)

    def test_phase_prior_score(self):
        from module1.sequence import phase_prior_score

        start = datetime(2026, 3, 1, tzinfo=timezone.utc)

        def frame(minutes, sza):
            scan = SimpleNamespace(start=start + timedelta(minutes=minutes), subpoint="1050")
            tile = SimpleNamespace(scan=scan, available=10, row_start=np.array([5]), row_end=np.array([4]))
            return SimpleNamespace(features=SimpleNamespace(data=tile, sza=np.array([sza])))

        previous = frame(0, [90, 89, 89, 90])
        current = frame(15, [89, 90, 89, 89])
        scores = np.array([[8, 2, np.nan, 9]], dtype="f4")
        np.testing.assert_array_equal(phase_prior_score(previous, current, scores), [[2, 8, 2, -np.inf]])
        tile = previous.features.data
        tile.row_end[:] = 5
        self.assertTrue(np.isneginf(phase_prior_score(previous, current, scores)).all())
        tile.row_end[:] = 4
        tile.available = 11
        self.assertTrue(np.isneginf(phase_prior_score(previous, current, scores)).all())
        tile.available = 10
        tile.scan.start += timedelta(seconds=1)
        self.assertTrue(np.isneginf(phase_prior_score(previous, current, scores)).all())

    def test_sequence_needs_current_signal_and_contiguous_prior(self):
        from module1.sequence import repeated_scores
        now = np.array([[-np.inf, -1, -1, -1]], dtype="f4")
        last = np.array([[1, -np.inf, -1, -1]], dtype="f4")
        older = np.array([[1, 20, -np.inf, 3]], dtype="f4")
        base = np.array([[-3, -2, -3, -3]], dtype="f4")
        confirm, accum = repeated_scores(now, last, older, base)
        np.testing.assert_array_equal(confirm[0, :3], [-3, -2, 1.5])
        self.assertEqual(accum[0, 0], -3)
        self.assertEqual(accum[0, 1], -2)
        self.assertGreater(accum[0, 3], accum[0, 2])

    def test_sequence_neighborhood_rejects_late_and_nonconsecutive_rows(self):
        from types import SimpleNamespace as NS
        from module1.sequence import prior_neighbors, prior_same_cell
        t0 = datetime(2026, 3, 21, tzinfo=timezone.utc)
        def frame(minute, ready, start, end):
            return NS(features=NS(data=NS(
                scan=NS(start=t0 + timedelta(minutes=minute), subpoint="1050"),
                available=ready, row_start=np.array(start), row_end=np.array(end))))
        earlier = frame(0, 3, [0, 0, 0], [2, 2, 7])
        later = frame(15, 10, [4, 4, 8], [9, 9, 9])
        field = np.array([[1, 0], [2, 0], [-3, 3]], dtype="f4")
        result = prior_neighbors(earlier, later, field, 15)
        np.testing.assert_array_equal(result[:, 0], [2, -np.inf, 3])
        self.assertTrue(np.isneginf(prior_neighbors(earlier, later, field, 30)).all())
        np.testing.assert_array_equal(prior_same_cell(earlier, later, field, 15), field)
        earlier.features.data.row_end[1] = 4
        self.assertTrue(np.isnan(prior_same_cell(earlier, later, field, 15)[1]).all())
        earlier.features.data.available = 11
        self.assertTrue(np.isnan(prior_same_cell(earlier, later, field, 15)).all())

    def test_coherent_radiance_requires_current_and_complete_earlier_support(self):
        from module1.sequence import coherent_lift
        current = np.array([[.8, -.3, .8, 1, .8, 12]], dtype="f4")
        earlier = np.array([[.8, 8, np.nan, 8, -.1, 12]], dtype="f4")
        oldest = np.array([[.8, 8, 8, 8, -.1, 12]], dtype="f4")
        point = np.array([[.8, -np.inf, .8, 15, .8, 12]], dtype="f4")
        absolute = np.array([[0,0,0,1,0,0]], dtype=bool)
        result = coherent_lift(current,[earlier,oldest],point,absolute)
        self.assertGreater(result[0,0], 1)
        np.testing.assert_array_equal(result[0,1:5],point[0,1:5])
        self.assertLess(result[0,5], 15)
        self.assertGreater(result[0,5], point[0,5])

    def test_diurnal_profile_requires_the_validated_branch_definition(self):
        import hashlib
        import json
        from module1.rule import read_diurnal_profile
        profile = {"schema": "fy4b-diurnal-candidate-v1", "day_sza_boundary_deg": 90,
                   "day_method": "rule_margin", "night_method": "compact_peak",
                   "day_night_cutoffs": [-1.35, .65]}
        with TemporaryDirectory() as temp:
            file = Path(temp) / "profile.json"
            file.write_text(json.dumps(profile), encoding="utf-8")
            self.assertEqual(read_diurnal_profile(file),
                             ((-1.35, .65), hashlib.sha256(file.read_bytes()).hexdigest()))
            profile["night_method"] = "wrong"
            file.write_text(json.dumps(profile), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                read_diurnal_profile(file)

    def test_window_rejects_incomplete_parent_grid(self):
        with self.assertRaisesRegex(ValueError, "align"):
            Window(1, 0, 64, 64)
        self.assertEqual(Window(20, 22, 64, 80).slices(2), (slice(10, 42), slice(11, 51)))


if __name__ == "__main__":
    unittest.main()
