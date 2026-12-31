"""Synthetic tests for development reference associations and proxy events."""

from datetime import datetime, timedelta, timezone
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd

from module2 import reference_events as ref
from module2 import polar_transfer as polar


def cell(minutes, row, col, cohort="train"):
    return dict(scan_utc=(ref.START + timedelta(minutes=minutes)).isoformat(),
                row_2km=row, col_2km=col, cohort=cohort, phase="day")


class ReferenceEventsTest(unittest.TestCase):
    def test_noaa20_transfer_rejects_repeated_scans_and_wrong_platform(self):
        t = datetime(2024, 3, 24, 4, 45, tzinfo=timezone.utc)
        case = dict(scan_utc=t.isoformat(), core=dict(row=128, col=128), reference_sensor="NOAA-20",
                    history_days=3)
        polar.validate([case], set(), {t})
        for rows, excluded in (([case], {t}), ([case, case], set()),
                               ([dict(case, reference_sensor="S-NPP")], set())):
            with self.assertRaisesRegex(ValueError, "NOAA-20 target"):
                polar.validate(rows, excluded, {t})
        frame = pd.DataFrame(dict(acq_time=[30], acq_date=["2024-03-24"], satellite=["N20"],
                                  latitude=[65], longitude=[90], daynight=["D"], instrument=["VIIRS"],
                                  confidence=["n"]))
        polar.check_rows(frame)
        with self.assertRaises(ValueError):
            polar.check_rows(frame.assign(satellite="N"))
        with self.assertRaises(ValueError):
            polar.check_rows(frame.assign(acq_time=1265))

    def test_other_platform_excludes_background_without_adding_reference_cells(self):
        t = datetime(2024, 3, 24, 4, 45, tzinfo=timezone.utc)
        scan = SimpleNamespace(start=t, nominal_end=t+timedelta(minutes=15), subpoint="1050")
        valid = np.ones((16, 16), bool)
        positive = np.zeros_like(valid)
        positive[0, 0] = True
        a = dict(eligible=valid, positive=positive.copy(), background=~positive, owned=valid)
        points = {"noaa": [SimpleNamespace(row=0, col=0, utc=t.timestamp())], "modis": [],
                  "snpp": [SimpleNamespace(row=7, col=6, utc=t.timestamp()+450)]}
        with (patch.object(polar, "read_line_midpoints", return_value=np.full(16, t.timestamp())),
              patch.object(polar, "load_points", side_effect=lambda paths, *args: points[paths[0]])):
            removed = polar.other_references(a, scan, ref.Window(0, 0, 16, 16), [scan], "noaa", "snpp", "modis")
        self.assertEqual(removed, 9)
        np.testing.assert_array_equal(a["positive"], positive)
        np.testing.assert_array_equal(a["high"], positive)
        self.assertFalse(a["background"][6:9, 5:8].any())

    def test_labels_and_transitive_groups(self):
        mask = np.array([[1, 0, 0, 1], [0, 1, 0, 0]], dtype=bool)
        np.testing.assert_array_equal(ref.event_labels(mask), [[1, 0, 0, 2], [0, 1, 0, 0]])
        with self.assertRaises(ValueError):
            ref.event_labels(mask.astype(int))
        rows = [cell(0, 5, 5), cell(30, 6, 6), cell(60, 7, 7), cell(91, 7, 7), cell(0, 5, 8)]
        shuffled = [dict(row) for row in reversed(rows)]
        ref.group_events(rows)
        ref.group_events(shuffled)
        self.assertEqual(rows, shuffled[::-1])
        self.assertEqual(len({row["event_id"] for row in rows[:3]}), 1)
        self.assertEqual(len({row["event_id"] for row in rows}), 3)

    def test_invalid_group_does_not_mutate_input(self):
        first = cell(0, 5, 5)
        duplicate = dict(first, scan_utc="2026-03-01T00:00:00Z", phase="night")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            ref.group_events([first, duplicate])
        rows = [first, cell(30, 6, 6), cell(60, 7, 7, "holdout")]
        with self.assertRaisesRegex(ValueError, "Cross-cohort"):
            ref.group_events(rows)
        self.assertTrue(all("event_id" not in row for row in rows))

    def test_competition_uses_actual_row_and_inclusive_limit(self):
        stamp = ref.START
        later = stamp + timedelta(minutes=15)
        window = ref.Window(0, 0, 32, 32)
        catalog = pd.DataFrame(dict(row=[14, 15, 16], col=[14, 14, 14],
                                    utc=[1300., 1450., 1450.001], kind=["VIIRS"] * 3))
        target = np.full(32, 1000.)
        neighbor = np.full(32, 2200.)
        neighbor[14] = 1310.
        hit = ref._matches(catalog, window, {stamp: target, later: neighbor}, {stamp})
        self.assertEqual(list(hit), [(stamp, 15, 14, "VIIRS")])
        self.assertEqual(hit[stamp, 15, 14, "VIIRS"][0][1], -450.)

    def test_build_synthetic_development(self):
        with TemporaryDirectory() as scratch:
            base = Path(scratch)
            viirs = {}
            header = "latitude,longitude,acq_date,acq_time,satellite,confidence,frp"
            good = "0,105,2026-03-01,0000,N20,h,10"
            for i in range(3):
                path = base / f"viirs-{i}.csv"
                body = f"{good},0\n{good},0\n0,105,2026-03-01,0000,N20,h,90,2\n" if i == 0 else ""
                path.write_text(header + ",type\n" + body, encoding="utf-8")
                viirs[str(path)] = ref._sha256(path)
            modis = base / "modis.zip"
            with ZipFile(modis, "w") as zipped:
                zipped.writestr("fires.csv", header + "\n0,105,2026-03-01,0000,Terra,80,12\n")
            registration = base / "registration.json"
            registration.write_text(json.dumps({"source_point_tables_sha256": viirs}), encoding="utf-8")
            scans = []
            inputs = []
            positive = np.zeros((32, 32), dtype=bool)
            background = positive.copy()
            background[15, 15] = True
            eligible = np.ones_like(positive)
            for j in range(2):
                receipts = []
                for i in range(33):
                    n = j * 33 + i
                    stamp = ref.START + timedelta(minutes=n * 45)
                    scans.append(SimpleNamespace(start=stamp, nominal_end=stamp + timedelta(minutes=14),
                                                 subpoint=ref.SUBPOINT))
                    positive[16, 16] = n in (0, 1)
                    name = f"sample-{n}.npz"
                    path = base / name
                    np.savez(path, positive=positive, background=background, eligible=eligible,
                             fine=np.array([object()], dtype=object))
                    receipts.append({
                        "start": stamp.isoformat(), "end": (stamp + timedelta(seconds=1)).isoformat(),
                        "target_scans": [stamp.isoformat()], "cohort": "train" if j == 0 else "holdout",
                        "phase": "day", "window": dict(row=2732, col=2732, height=32, width=32),
                        "samples": [dict(file=name, sha256=ref._sha256(path), scan=stamp.isoformat(),
                                         positives=int(positive.sum()), background=1)],
                    })
                manifest = base / f"manifest-{j}.json"
                manifest.write_text(json.dumps(dict(receipts=receipts, viirs_sha256=viirs,
                                                     modis_sha256=ref._sha256(modis))), encoding="utf-8")
                inputs.append((manifest, base))
            output = base / "output"

            def clock(scan, window):
                if scan == scans[1]:
                    raise OSError("synthetic clock gap")
                return np.full(window.height, scan.start.timestamp() + 30)

            with (patch.object(ref, "index_scans", return_value=scans),
                  patch.object(ref, "read_line_midpoints", side_effect=clock)):
                result = ref.build(base, registration, modis, inputs, output)
            self.assertEqual(result["positive_checks"], {"exact": 65, "incomplete": 1, "mismatch": 0})
            self.assertEqual(result["windows"][1]["npz_only_positive_cells"], [[2748, 2748]])
            self.assertEqual(result["splits"]["train"]["label_counts"], {"1": 2, "0": 33, "-1": 33757})
            self.assertEqual(len(result["splits"]["train"]["event_ids"]), 2)
            with (output / "positive_cells.csv").open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(rows[0]["row_mid_utc"], "2026-03-01T00:00:30+00:00")
            self.assertEqual(json.loads(rows[0]["viirs"])[0]["frp_mw"], 10)
            self.assertEqual(json.loads(rows[0]["modis"])[0]["frp_mw"], 12)
            self.assertEqual(rows[1]["reference_status"], "unverified_clock")
            self.assertTrue((output / "events.csv").is_file())
            self.assertEqual(json.loads((output / "splits.json").read_bytes()), result)


if __name__ == "__main__":
    unittest.main()
