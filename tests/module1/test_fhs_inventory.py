"""Exercise the inventory with in-memory CSV and HDF metadata."""

from datetime import date
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import h5py
import numpy as np

from module1.input_inventory import thermal_window_quality
from module1.cold_support import parent_evidence
from module1.observations import Window, index_clm, index_scans
from module2 import fhs_inventory as inventory
from module2 import fhs_replay as replay
from module2 import fhs_support as support
from module2 import fhs_temperature


def filename(day, product, resolution, version="0001"):
    level, ext = ("L1", "HDF") if product == "FDI" else ("L2", "NC")
    return (f"FY4B-_AGRI--_N_DISK_1050E_{level}-_{product}-_MULT_NOM_"
            f"202403{day}020000_202403{day}021459_{resolution}M_V{version}.{ext}")


class InventoryTest(unittest.TestCase):
    def test_spectral_contrasts_share_the_same_background_and_cannot_open_a_missing_cell(self):
        coarse = np.zeros((6, 20, 20), "f4")
        coarse[3:5] = 1.
        delta = np.zeros((2, 20, 20), "f4")
        delta[:, 10, 10] = 3., 12.
        delta[1, 9, 9] = np.nan
        good = np.ones((20, 20), bool)
        support, (z7, z8) = parent_evidence(coarse, delta, good)
        self.assertTrue(support[20:22, 20:22].all())
        np.testing.assert_array_equal(z7[20:22, 20:22], 2.)
        np.testing.assert_array_equal(z8[20:22, 20:22], 4.)
        self.assertFalse(support[18:20, 18:20].any())
        self.assertFalse(z7[18:20, 18:20].any())
        coarse[4] = 0
        support, fields = parent_evidence(coarse, delta, good)
        self.assertFalse(support.any())
        self.assertFalse(any(f.any() for f in fields))

    def test_temperature_audit_separates_missing_bands_from_cold_measurements(self):
        records = [dict(fhs=126, dqf=0, c07_2km=199.99, c07_4km=200., c07_parent=200., c08_4km=None, c13_4km=264.),
                   dict(fhs=126, dqf=0, c07_2km=255.5, c07_4km=257., c07_parent=253., c08_4km=None, c13_4km=259.),
                   dict(fhs=126, dqf=3, c07_2km=None, c07_4km=None, c07_parent=None, c08_4km=None, c13_4km=None)]
        good, missing = fhs_temperature.summarize(records)
        self.assertEqual(good["n"], 2)
        self.assertEqual(good["kelvin"]["c07_2km"]["below_200"], 1)
        self.assertEqual(good["kelvin"]["c07_parent"]["below_200"], 0)
        self.assertEqual(good["kelvin"]["c08_4km"]["finite"], 0)
        self.assertIsNone(missing["kelvin"]["c13_4km"]["median"])
        self.assertEqual(fhs_temperature.summarize([]), [])

    def test_joint_zero_dn_is_not_a_local_saturation_rule(self):
        win = Window(2, 2, 16, 16)
        with TemporaryDirectory() as tmp:
            scan = SimpleNamespace(fine=Path(tmp) / "fine", coarse=Path(tmp) / "coarse")
            with h5py.File(scan.fine, "w") as f:
                f.attrs["Sun Avoidance Flag"] = [1]
                f["Data/NOMChannel07"] = np.zeros((18, 18), dtype="u2")
                f["Data/NOMChannel07"][0, 0] = 10
            with h5py.File(scan.coarse, "w") as f:
                f["Data/NOMChannel13"] = np.zeros((9, 9), dtype="u2")
            self.assertEqual(thermal_window_quality(scan, win),
                             dict(zero_dn_window=True, c07_zero=256, c13_zero=64, sun_avoidance=1))
            with h5py.File(scan.coarse, "r+") as f:
                f["Data/NOMChannel13"][2, 2] = 3000
            self.assertFalse(thermal_window_quality(scan, win)["zero_dn_window"])
            with h5py.File(scan.fine, "r+") as f:
                f["Data/NOMChannel07"][2:10, 2:10] = 4000
            self.assertFalse(thermal_window_quality(scan, win)["zero_dn_window"])

    def test_support_keeps_native_reference_when_fhs_is_missing(self):
        border = support.core_mask(Window(0, 0, 128, 128))
        self.assertEqual(border.sum(), 96 * 96)
        active = np.zeros_like(border)
        active[16, 16] = active[15, 15] = True
        a = dict(eligible=np.ones_like(border), positive=active, background=~active)
        flags = dict.fromkeys(("baseline", "previous", "candidate", "adaptive_thermal_1000"), (active, None))
        empty = np.zeros_like(active)
        native, paired = support.summarize(None, a, flags, empty, empty, border)
        self.assertEqual(native["candidate"]["exact"], 1)
        self.assertEqual(paired["candidate"]["reference"], 0)
        self.assertEqual(paired["fhs"]["background"], 0)
        with self.assertRaisesRegex(ValueError, "counts changed"):
            support.summarize(dict(methods=paired, scan_utc="target"), a, flags, empty, border, border)

    def test_ambiguous_end_times_and_changed_target_rejected(self):
        keys = [("20240317020000", "20240317021459"), ("20240317020000", "20240317021458")]
        batches = {k: {f"FDI_{size}M": [Path(filename(17, "FDI", size).replace("021459", k[1][-6:]))]
                       for size in (2000, 4000)} for k in keys}
        with patch.object(replay, "inspect_metadata", return_value=dict(status="metadata_ok")):
            with self.assertRaisesRegex(ValueError, "Ambiguous L1"):
                replay.pair_batches(batches, *keys[0])
        scan = SimpleNamespace(fine=Path("fine"), coarse=Path("coarse"), start="a")
        record = dict(target_l1_sha256={"fine": "f", "coarse": "c"}, clm_sha256="m", fhs={"sha256": "p"})
        with patch.object(support, "sha256", side_effect=lambda path: path.name[0]):
            support.verify_target(record, scan, Path("mask"), Path("product"))
            with self.assertRaisesRegex(ValueError, "Target observation changed"):
                support.verify_target(record, scan, Path("other"), Path("product"))

    def test_read_only_batches_reject_truncation_and_mismatched_versions(self):
        key = ("20240317020000", "20240317021459")
        fine = Path("original") / filename(17, "FDI", 2000)
        recovery = Path("other") / fine.name
        coarse = Path("coarse") / filename(17, "FDI", 4000)
        clm = Path("clouds") / filename(17, "CLM", 4000)
        fhs = Path("fire") / filename(17, "FHS", 2000)
        items = dict(FDI_2000M=[fine, recovery], FDI_4000M=[coarse], CLM=[clm], FHS=[fhs])

        def metadata(path, kind):
            return dict(status="metadata_error" if path == fine else "metadata_ok", path=str(path))

        with patch.object(replay, "inspect_metadata", side_effect=metadata):
            paths, issues = replay.pair_batches({key: items}, *key)
            self.assertEqual([row["path"] for row in issues], [str(fine)])
            view = replay.ArchiveView(Path("archive"), paths)
            scan, = index_scans(view)
            self.assertEqual((scan.fine, scan.coarse), (recovery, coarse))
            self.assertEqual(list(index_clm(replay.ArchiveView(None, paths, "CLM")).values()), [clm])
            self.assertEqual(paths["FHS"], [fhs])
            items["FDI_4000M"] = [Path(filename(17, "FDI", 4000, "0002"))]
            paths, _ = replay.pair_batches({key: items}, *key)
            self.assertFalse(any(paths.values()))

    def test_relocated_catalog_requires_all_registered_bytes(self):
        header = "acq_date,acq_time,confidence,type\n"
        data = (header + "2024-03-25,0004,l,2\n2024-03-26,1730,h,0\n"
                "2024-03-27,0000,n,0\n2024-03-28,0000,h,0\n").encode()
        with TemporaryDirectory() as tmp, patch.object(replay, "COUNTRIES", ["China"]):
            root = Path(tmp)
            tables = []
            for sensor in ("modis", "viirs-snpp"):
                url = inventory.URL.format(sensor=sensor, country="China")
                name = url.rsplit("/", 1)[1]
                (root / name).write_bytes(data)
                tables.append(dict(url=url, path="C:\\temp\\" + name, bytes=len(data), sha256=sha256(data).hexdigest()))
            paths = replay.verified_catalog(tables, root)
            subset = replay.subset_catalog(paths, root, date(2024, 3, 26))
            self.assertEqual(subset["viirs-snpp"].read_text().splitlines(), data.decode().splitlines()[:4])
            self.assertEqual(paths[1].read_bytes(), data)
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                replay.verified_catalog(tables[:1], root)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                replay.verified_catalog(tables * 2, root)
            paths[1].write_bytes(data.replace(b"0004", b"0005"))
            with self.assertRaisesRegex(ValueError, "changed"):
                replay.verified_catalog(tables, root)

    def test_screen_consumes_the_verified_file_locations(self):
        header = "latitude,longitude,acq_date,acq_time,confidence,daynight,type\n"
        with TemporaryDirectory() as tmp, patch.object(inventory, "COUNTRIES", ["China"]):
            paths = {}
            for sensor, confidence in (("viirs-snpp", "n"), ("modis", "80")):
                directory = Path(tmp) / sensor
                directory.mkdir()
                file = directory / f"{sensor}_2024_China.csv"
                file.write_text(header + f"52,105,2024-03-24,0301,{confidence},N,0\n")
                paths[file.name] = file
            tables, points = inventory.read_tables(None, "2024-03", sources=paths)
            self.assertEqual({t["path"] for t in tables}, {str(p) for p in paths.values()})
            self.assertEqual(set(points.sensor), {"modis", "viirs-snpp"})

    def test_rank_filters_exact_keys_and_extra_available_fhs(self):
        header = "latitude,longitude,acq_date,acq_time,confidence,daynight,type\n"
        csvs = {
            "viirs-snpp_2024_China.csv": (header + "".join(
                f"52,105,2024-03-{day},0207,n,D,0\n" for day in (5, 10, 17, 18, 19)
            ) + "52,105,2024-03-20,0207,l,D,0\n52,105,2024-03-21,0207,h,D,2\n"
                "52,105,2024-02-01,0207,h,D,0\n").encode(),
            "modis_2024_Thailand.csv": (header + "15,101,2024-03-22,0207,80,N,0\n"
                                       "15,101,2024-03-23,0207,79,N,0\n").encode(),
        }
        fhs = filename(10, "FHS", 2000)
        clm = filename(10, "CLM", 4000)
        fine = filename(10, "FDI", 2000)
        coarse = filename(10, "FDI", 4000, "0002")
        wrong_end = filename(10, "CLM", 4000).replace("021459", "021458")
        wrong_satellite = filename(17, "FHS", 2000).replace("FY4B", "FY4A")
        archive, downloads = Path("archive"), Path("downloads")
        size = inventory.FULL_SIZE
        shapes = {
            fhs: {"FHS": (size, size), "DQF": (size, size)},
            clm: {"CLM": (1, 1), "DQF": (size // 2, size // 2)},
            fine: {"Data/NOMChannel07": (size, size), "NOMObs/NOMObsTime": (size, 2)},
            coarse: {f"Data/NOMChannel{band}": (size // 2, size // 2) for band in ("07", "13")},
        }
        shapes[coarse]["NOMObs/NOMObsTime"] = (size // 2, 2)
        buffers = {}
        for name, datasets in shapes.items():
            stream = BytesIO()
            with h5py.File(stream, "w") as source:
                for dataset, shape in datasets.items():
                    source.create_dataset(dataset, shape=shape, dtype="u2", chunks=True)
            buffers[name] = stream.getvalue()

        def walk(root):
            if root == archive:
                yield archive, [], [fhs, clm, fine, coarse, wrong_end, wrong_satellite]

        def open_hdf(path, mode):
            self.assertEqual(mode, "r")
            return real_hdf(BytesIO(buffers[path.name]), mode)

        real_hdf = h5py.File
        self.addCleanup(inventory.inspect_metadata.cache_clear)
        with (patch.object(Path, "is_file", lambda path: path.name in csvs),
              patch.object(Path, "open", lambda path, mode: BytesIO(csvs[path.name])),
              patch.object(inventory.os, "walk", walk),
              patch.object(inventory.h5py, "File", side_effect=open_hdf) as opened,
              patch.object(h5py.Dataset, "__getitem__", side_effect=AssertionError("payload read"))):
            report = inventory.inventory(downloads, archive, "202403")

        json.dumps(report, allow_nan=False)
        self.assertEqual(len(report["tables"]), 20)
        china = report["tables"][0]
        self.assertEqual(china["sha256"], sha256(csvs["viirs-snpp_2024_China.csv"]).hexdigest())
        self.assertEqual(china["bytes"], len(csvs["viirs-snpp_2024_China.csv"]))
        self.assertEqual(china["month_records"], 7)
        self.assertEqual(sum(t["sha256"] is None for t in report["tables"]), 18)
        north, _, _, southeast = report["targets"]
        self.assertEqual([c["scan_start_utc"][6:8] for c in north["priority"]], ["17", "18", "19"])
        estimated = north["priority"][0]
        self.assertEqual(estimated["time_basis"], "utc_15min_estimate")
        self.assertEqual(estimated["gaps"], list(inventory.PRODUCTS))
        self.assertIn("20240317020000_20240317021459_2000M_V*.NC",
                      estimated["products"]["FHS"]["download_pattern"])
        extra = north["best_available_fhs"]
        self.assertEqual(extra["time_basis"], "filename_interval")
        self.assertEqual(extra["products"]["FHS"]["status"], "metadata_ok")
        self.assertEqual(extra["products"]["CLM"]["status"], "metadata_error")
        self.assertEqual(extra["gaps"], ["CLM", "FDI_common_version"])
        self.assertFalse(extra["metadata_pair_complete"])
        self.assertEqual(len(southeast["modis_only"]), 1)
        self.assertEqual(southeast["modis_only"][0]["viirs_cells"], 0)
        self.assertEqual(southeast["priority_shortfall"], 3)
        self.assertEqual(opened.call_count, 4)

    def test_complete_pair_requires_shared_l1_version(self):
        key = ("20240317020000", "20240317021459")
        scans = {key: {product: [Path(filename(17, label, size))]
                       for product, label, size in zip(inventory.PRODUCTS,
                                                       ("FHS", "CLM", "FDI", "FDI"),
                                                       (2000, 4000, 2000, 4000))}}
        candidate = dict(scan_start_utc=key[0], scan_end_utc=key[1])
        with patch.object(inventory, "inspect_metadata",
                          side_effect=lambda path, _: dict(path=str(path), status="metadata_ok")):
            report = inventory.describe(candidate, scans)
        self.assertTrue(report["metadata_pair_complete"])
        self.assertEqual(report["l1_paired_versions"], ["V0001"])
        self.assertEqual(report["gaps"], [])


if __name__ == "__main__":
    unittest.main()
