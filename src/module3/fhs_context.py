"""Read co-registered AGRI context on already published 2024 cores."""

import argparse
from collections import defaultdict
from datetime import timedelta
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import h5py
import numpy as np

from module1.native_validation import save
from module1.observations import (FULL_SIZE, RegionalDNCache, Window, clm_scan_key,
                                  decode_line_times, file_ready_at, read_band, read_clm, scalar)
from module1.viirs_clear_support import sha256
from module2.daylight_channels import reflectance
from module2.ranking_replay import read
from module2.seasonal_benchmark import frozen_archive
from . import inputs


LAG = timedelta(minutes=15)
ARCHIVES = {"march": "march_transfer_inventory.json", "season": "local_evidence/inventory.json"}
CACHE = Path("module3/data/fhs_context")


@lru_cache(maxsize=1)
def source_hash():
    return sha256(Path(__file__))


def clocks(source, scan, win, scale, channels):
    size = FULL_SIZE // scale
    times = source["NOMObs/NOMObsTime"]
    if (times.shape != (size, 2)
            or scalar(source.attrs["NOMCenterLon"]) != int(scan.subpoint) / 10
            or any(scalar(source.attrs[k]) != 0 for k in ("Begin Line Number", "Begin Pixel Number"))
            or any(source[f"Data/NOMChannel{ch:02d}"].shape != (size, size) for ch in channels)):
        raise ValueError(f"Unexpected grid for {source.filename}")
    rows = decode_line_times(times[win.slices(scale)[0]])
    ready = file_ready_at(source)
    valid = np.isfinite(rows).all(1) & (rows[:, 0] <= rows[:, 1]) & (rows[:, 1] <= ready)
    rows[~valid] = np.nan
    return rows, ready


def thermal(scan, win, channels, raw_cache):
    with h5py.File(scan.fine) as fine, h5py.File(scan.coarse) as coarse:
        fine_rows, ready2 = clocks(fine, scan, win, 1, (7,))
        rows, ready4 = clocks(coarse, scan, win, 2, channels)
        values = {}
        for ch in channels:
            band = read_band(coarse, ch, win.slices(2), raw_cache=raw_cache)
            band.temperature[band.rail | ~np.isfinite(rows[:, 0, None])] = np.nan
            values[f"t{ch:02d}"] = band.temperature
    return values, rows, fine_rows.reshape(-1, 2, 2), max(ready2, ready4)


def observe(scan, win, phase, cloud, *, previous=None, previous_cloud=None, raw_cache=None):
    """Return context for this exact 2 km Window and, when causal, its prior scan."""
    if phase not in ("day", "night"):
        raise ValueError(f"Unexpected solar phase: {phase}")
    if (previous is None) != (previous_cloud is None):
        raise ValueError("The prior L1 and cloud mask must be supplied together")
    fields, rows, fine, ready = thermal(scan, win, (8, 13, 14), raw_cache)
    shape = (win.height, win.width)
    fields["optical"] = (reflectance(scan, win, raw_cache) if phase == "day" else
                         np.full((4, *shape), np.nan, dtype="f4"))
    fields["drift"] = np.full_like(fields["t13"], np.nan)
    if previous is None:
        return fields
    if scan.start - previous.start != LAG or previous.subpoint != scan.subpoint:
        raise ValueError("Expected a co-registered scan exactly 15 minutes earlier")
    now_cloud, cloud_ready = read_clm(cloud, scan, win, offline=True)
    then_cloud, then_cloud_ready = read_clm(previous_cloud, previous, win, offline=True)
    if not np.isfinite(then_cloud_ready):
        return fields
    then, prior_rows, prior_fine, prior_ready = thermal(previous, win, (13, 14), raw_cache)
    if max(prior_ready, then_cloud_ready) > np.fmax(ready, cloud_ready):
        return fields
    end = np.maximum(prior_rows[:, 1], prior_fine[:, :, 1].max(1))
    start = np.minimum(rows[:, 0], fine[:, :, 0].min(1))
    valid = (end < start)[:, None] & ~now_cloud & ~then_cloud
    delta = (fields["t13"] - fields["t14"]) - (then["t13"] - then["t14"])
    fields["drift"] = np.where(valid, delta, np.nan)
    return fields


def cache_path(root, case):
    return root.parent / CACHE / f"{case['name']}.npz"


def binding(case):
    return dict(case=case, implementation=source_hash())


def load(root, case):
    """Verify a prepared context tile for a case from module3.inputs.roster."""
    path = cache_path(root, case)
    receipt = read(path.with_suffix(".json"))
    if receipt["binding"] != binding(case) or receipt["arrays"] != sha256(path):
        raise ValueError(f"Changed context cache: {path.name}")
    with np.load(path, allow_pickle=False) as arrays:
        return dict(arrays)


def publish(path, case, fields, source):
    meta = path.with_suffix(".json")
    with TemporaryDirectory(dir=path.parent) as pending:
        pending = Path(pending)
        if path.exists():
            # Recover an interrupted write after the array was published.
            with np.load(path, allow_pickle=False) as previous:
                if set(previous.files) != fields.keys() or not all(
                        np.array_equal(previous[k], v, equal_nan=True) for k, v in fields.items()):
                    raise ValueError(f"Different existing context arrays: {path.name}")
        else:
            arrays = pending / path.name
            np.savez_compressed(arrays, **fields)
            arrays.rename(path)
        receipt = pending / meta.name
        save(receipt, dict(binding=binding(case), arrays=sha256(path), source=source))
        receipt.rename(meta)


def prepare(args, cohort):
    inventory = (args.refs if cohort == "march" else args.root) / ARCHIVES[cohort]
    _, _, scans, masks, _ = frozen_archive(SimpleNamespace(
        inventory=inventory, drop=args.drop, archive=args.archive, verify_bytes=False))
    registered = read(inventory)["files"]
    scans = {s.start: s for s in scans}
    by_stamp = {t.isoformat(): s for t, s in scans.items()}
    groups = defaultdict(list)
    index = args.root.parent / f"module3/data/cores/{cohort}.json"
    plan = read(index)
    if plan["inputs"] != inputs.bindings(args.root, args.refs):
        raise ValueError(f"Changed input index: {index}")
    for case in plan["cases"]:
        if args.priority and case["stage"] == "train":
            continue
        path = index.parent / f"{case['name']}.npz"
        if sha256(path) != case["sha256"]:
            raise ValueError(f"Changed core cache: {path.name}")
        with np.load(path, allow_pickle=False) as core:
            if args.priority and not core["fhs"].any():
                continue
        groups[case["scan_utc"]].append(case)
    result = 0
    for stamp, cases in sorted(groups.items()):
        scan = by_stamp.get(stamp)
        if scan is None:
            raise ValueError(f"Missing registered scan: {stamp}")
        cloud = masks[clm_scan_key(scan)]
        prior = scans.get(scan.start - LAG)
        prior_cloud = None if prior is None else masks[clm_scan_key(prior)]
        files = (scan.fine, scan.coarse, cloud)
        if prior is not None:
            files += (prior.fine, prior.coarse, prior_cloud)
        source = {p.relative_to(args.drop.resolve()).as_posix():
                  registered[p.relative_to(args.drop.resolve()).as_posix()]["sha256"] for p in files}
        windows = [Window(**c["window"]) for c in cases]
        top, left = min(w.row for w in windows), min(w.col for w in windows)
        cover = Window(top, left, max(w.row+w.height for w in windows)-top,
                       max(w.col+w.width for w in windows)-left)
        cache = RegionalDNCache(cover, 128 * 1024**2)
        for case, win in zip(cases, windows, strict=True):
            if (scan.fine.name, scan.coarse.name) != (case["fine"], case["coarse"]):
                raise ValueError(f"Changed L1 filenames: {case['name']}")
            path = cache_path(args.root, case)
            if path.with_suffix(".json").exists():
                load(args.root, case)
                if read(path.with_suffix(".json"))["source"] != source:
                    raise ValueError(f"Changed archive binding: {path.name}")
            else:
                fields = observe(scan, win, case["phase"], cloud, previous=prior,
                                 previous_cloud=prior_cloud, raw_cache=cache)
                with np.load(index.parent / path.name, allow_pickle=False) as core:
                    expected = core["c13_temperature"]
                    support = np.isfinite(expected) & np.isfinite(fields["t13"])
                    if not np.array_equal(expected[support], fields["t13"][support]):
                        raise ValueError(f"Misregistered C13 temperature: {path.name}")
                publish(path, case, fields, source)
            result += 1
        print(cohort, stamp, result, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "refs", "archive", "drop"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--priority", action="store_true", help="Prepare non-training cores with FHS alerts first")
    args = parser.parse_args()
    args.root.parent.joinpath(CACHE).mkdir(exist_ok=True)
    for cohort in ("season", "march"):
        print(cohort, "verified cores", prepare(args, cohort), flush=True)


if __name__ == "__main__":
    main()
