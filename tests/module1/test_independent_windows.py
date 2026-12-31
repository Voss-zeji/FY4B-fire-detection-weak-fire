"""Synthetic registration checks without reading any archive products."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from module1.observations import FULL_SIZE, Scan, clm_scan_key
from module2 import control_support
from module2.independent_windows import select_windows, validate_isolation


class IndependentWindowsTest(unittest.TestCase):
    def test_availability_counts_dates_and_uses_only_prior_same_time_history(self):
        times = {datetime(2024, 3, day, hour, tzinfo=timezone.utc)
                 for day in range(15, 21) for hour in (17, 18, 19)}
        times.remove(datetime(2024, 3, 15, 19, tzinfo=timezone.utc))
        audit = control_support.date_support(times, {"2024-03-19"}, {"2024-03-20"}, {"2024-03-18"})
        self.assertEqual(audit["counts"], dict(short_history=9, remaining=2, fitting=3, retrospective=3))
        self.assertEqual(audit["remaining_utc"], {"2024-03-18": ["17:00", "18:00"]})
        self.assertEqual(audit["remaining_with_prior_screening"], ["2024-03-18"])
        self.assertEqual(audit["maximum_possible_dates"], 1)
        self.assertFalse(audit["enough_dates_possible"])

    def test_availability_requires_both_products_and_consistent_l1_versions(self):
        fine = "FY4B-_AGRI--_N_DISK_1050E_L1-_FDI-_MULT_NOM_20240315000000_20240315001459_2000M_V0001.HDF"
        coarse = fine.replace("2000M", "4000M")
        group = dict(FHS=[Path("fire")], CLM=[Path("cloud")], FDI_2000M=[Path(fine)], FDI_4000M=[Path(coarse)])
        self.assertTrue(control_support.available_groups(group))
        for key in group:
            self.assertFalse(control_support.available_groups({**group, key: []}))
        group["FDI_4000M"] = [Path(coarse.replace("V0001", "V0002"))]
        self.assertFalse(control_support.available_groups(group))

    def test_control_land_filter_keeps_valid_original_and_rejects_a_fire_in_the_halo(self):
        anchors = [(512, 512)]
        original = (384, 512)
        # The left-hand alternative contains a reference only in the outer halo.
        matched = pd.DataFrame({"r": [497], "c": [384]})
        minimum = control_support.MIN_LAND
        qualified = control_support.choose_control(anchors, matched, original, lambda _: minimum)
        self.assertEqual(qualified, (original, minimum, minimum))
        sizes = {original: 23, (512, 384): 16000, (512, 640): 5000, (640, 512): 8000}
        selected = control_support.choose_control(anchors, matched, original, lambda pos: sizes.get(pos, 0))
        self.assertEqual(selected, ((512, 640), 23, 5000))
        self.assertEqual(control_support.choose_control(anchors, matched, original, lambda _: 0), (original, 0, 0))
        self.assertEqual(control_support.choose_control(anchors, matched, None, lambda _: 0), (None, 0, 0))

    def test_control_registration_excludes_unqualified_core_or_nominal_clock(self):
        row = dict(region="north", stamp="20240808190000", proposed=(128, 256), clock="observed", static_after=23)
        anchor = dict(scan_utc="2024-08-08T19:00:00+00:00", region="north", core=dict(row=256, col=256),
                      control=False)
        control = dict(anchor, core=dict(row=128, col=256), control=True, static_land_cells=23)
        control_support.check_final([anchor], "night", [row])
        with self.assertRaisesRegex(ValueError, "Control audit"):
            control_support.check_final([anchor, control], "night", [row])
        row["static_after"] = control["static_land_cells"] = 6000
        control_support.check_final([anchor, control], "night", [row])
        with self.assertRaisesRegex(ValueError, "Control audit"):
            control_support.check_final([anchor, control], "night", [dict(row, clock="nominal")])
        with self.assertRaisesRegex(ValueError, "repeated"):
            control_support.check_final([anchor, control, dict(anchor, region="se_asia")], "night", [row])

    def test_control_does_not_use_invalid_clocks_or_coverage_in_the_outer_margin(self):
        stamp = datetime(2024, 9, 20, 6, tzinfo=timezone.utc)
        scan = Scan(stamp, stamp + timedelta(minutes=15), "1050", Path("fine"), Path("coarse"))
        coords = np.broadcast_to(np.array([1., 106.]), (160, 160, 2))
        mask = np.ones((160, 160), bool)
        mask[16:144, 16:144] = False
        clock = np.full(FULL_SIZE, stamp.timestamp())
        def count():
            return control_support.support(lambda y, x: (coords, mask), (128, 128), scan, clock, "se_asia", "day")
        self.assertEqual(count(), 0)
        mask[:] = True
        self.assertEqual(count(), 16384)
        clock[113] = np.nan
        self.assertEqual(count(), 0)

    def test_registration_ranks_cells_and_respects_adjacent_lines(self):
        start = datetime(2024, 8, 5, 2, tzinfo=timezone.utc)
        previous = start - timedelta(minutes=15)
        scan = Scan(start, start + timedelta(minutes=15), "1050", Path("fine"), Path("coarse"))
        other = Scan(previous, start, "1050", Path("adjacent"), Path("other_coarse"))
        key = clm_scan_key(scan)
        seconds = start.timestamp()
        points = pd.DataFrame([
            (2689, 2817, seconds + 130, 8),
            (2689, 2817, seconds + 150, 20),
            (2689, 2818, seconds + 130, 15),
            (2689, 2819, seconds - 120, 9),  # Closer to the adjacent line.
            (2689, 2820, seconds + 751, 9),  # More than 450 s from the target.
            (2689, 2945, seconds + 150, 5),
            (2689, 15, seconds + 150, 5),    # Edge core has no full halo.
        ], columns=["r", "c", "utc", "frp"]).assign(latitude=1., longitude=106.)
        clocks = {scan: np.full(FULL_SIZE, seconds + 300),
                  other: np.full(FULL_SIZE, seconds - 300)}
        clocks[scan][2689] = seconds + 130
        stamp = start.strftime("%Y%m%d%H%M%S")
        with patch("module2.independent_windows.read_line_midpoints",
                   side_effect=lambda scan, window: clocks[scan][window.slices()[0]]) as reader:
            cases = select_windows(points, [scan, other], {key: Path("clm")}, {key: Path("fhs")},
                                   [stamp, stamp], "se_asia", "day", limit=2)
        self.assertEqual(reader.call_count, 2)
        self.assertEqual([c["catalog_cells_pre_screen"] for c in cases], [2, 1, 0])
        self.assertEqual([c["weak_catalog_cells_pre_screen"] for c in cases], [1, 1, 0])
        self.assertEqual([c["control"] for c in cases], [False, False, True])
        self.assertEqual(cases[0]["core"], dict(row=2688, col=2816, height=128, width=128))
        self.assertEqual(cases[0]["window"], dict(row=2672, col=2800, height=160, width=160))
        self.assertEqual(len({(c["core"]["row"], c["core"]["col"]) for c in cases}), 3)
        self.assertEqual(cases[0]["fhs"], "fhs")
        self.assertEqual(select_windows(points, [scan], {key: Path("clm")}, {},
                                        [stamp], "se_asia", "day"), [])

    def test_isolation_rejects_old_month_or_cross_split_neighbor(self):
        with self.assertRaisesRegex(ValueError, "Excluded UTC month"):
            validate_isolation([{"scan_utc": "2024-03-02T02:00:00+00:00"}], ["2024-03"])
        previous = pd.DataFrame({"r": [5], "c": [8]})
        neighbor = pd.DataFrame({"r": [6], "c": [8]})
        with self.assertRaisesRegex(ValueError, "Spatial near-repeat"):
            validate_isolation([], [], proposed_points=neighbor, prior_points=previous)
        validate_isolation([], [], proposed_points=neighbor, prior_points=previous, radius_cells=0)


if __name__ == "__main__":
    unittest.main()
