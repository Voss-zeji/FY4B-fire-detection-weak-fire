"""Bind additional daytime AGRI channels to previously released thermal windows."""

import argparse
from collections import defaultdict
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from module1.input_inventory import check_l1
from module1.local_calibration import checked_profile
from module1.native_validation import save
from module1.observations import (RegionalDNCache, SCAN_NAME, Window, decode_line_times, index_scans,
                                  line_midpoints, read_band)
from module1.viirs_clear_support import sha256
from .diagnostic_samples import reviewed_cases
from .seasonal_benchmark import frozen_archive


CHANNELS = (2, 3, 4, 6)
WAVELENGTHS = (.65, .825, 1.379, 2.225)


def reflectance(scan, win, raw_cache=None):
    """Use the file LUT and QA, leaving missing or saturated channels as NaNs."""
    layers = []
    with h5py.File(scan.fine) as source:
        grid = win.slices()
        clocks = line_midpoints(*decode_line_times(source["NOMObs/NOMObsTime"][grid[0]]).T)
        for ch, expected in zip(CHANNELS, WAVELENGTHS, strict=True):
            if f"Data/NOMChannel{ch:02d}" not in source or f"Calibration/CALChannel{ch:02d}" not in source:
                # An absent optional band disables the optical model, never C07/C13 or CLM quality checks.
                layers.append(np.full((win.height, win.width), np.nan, dtype="f4"))
                continue
            lut = source[f"Calibration/CALChannel{ch:02d}"]
            lo, hi = lut.attrs["valid_range"]
            wave = float(lut.attrs["center_wavelength"].decode("ascii").removesuffix("um"))
            if not (0 <= lo < hi <= 2 and abs(wave - expected) < .03):
                raise ValueError(f"Unexpected reflective calibration range for C{ch:02d}")
            band = read_band(source, ch, grid, raw_cache=raw_cache)
            # The legacy Band.temperature field holds the LUT output, unitless for C02-06.
            values = band.temperature
            if values.shape != (win.height, win.width):
                raise ValueError("Incomplete daytime window")
            values[band.rail | ~np.isfinite(clocks[:, None])] = np.nan
            layers.append(values)
    return np.stack(layers)


def cache_key(stamp, window):
    w = Window(**window)
    return f"{stamp[:10]}_{stamp[11:16].replace(':', '')}_{w.row}_{w.col}_{w.height}_{w.width}"


def fingerprint(plane):
    return hashlib.sha256(np.asarray(plane, dtype="<f4").tobytes()).hexdigest()


def target_c07(scan, win, raw):
    """Independently reproduce the normalized thermal plane bound to the target NPZ."""
    grid = win.slices()
    with h5py.File(scan.fine) as h:
        times = line_midpoints(*decode_line_times(h["NOMObs/NOMObsTime"][grid[0]]).T)
        bt = read_band(h, 7, grid, raw_cache=raw).temperature
    bt[~np.isfinite(times)] = np.nan
    return fingerprint(np.nan_to_num(np.clip((bt - 295) / 20, -12, 12)))


def load(cache, index, case, *, thermal_plane=None):
    key = cache_key(case["scan_utc"], case["window"])
    entry = index["windows"][key]
    path = cache / (key + ".npz")
    registered = index["scans"][case["scan_utc"]]["name"]
    if (entry["scan_utc"] != case["scan_utc"] or entry["window"] != case["window"]
            or registered != entry["fine"] or case.get("fine", registered) != registered
            or sha256(path) != entry["sha256"]):
        raise ValueError(f"Misaligned daylight data: {key}")
    if thermal_plane is not None and fingerprint(thermal_plane) != entry["c07_sha256"]:
        raise ValueError(f"Daylight L1 C07 differs from the previous thermal sample: {key}")
    with np.load(path, allow_pickle=False) as z:
        values = z["reflectance"]
    if values.shape != (len(CHANNELS), case["window"]["height"], case["window"]["width"]):
        raise ValueError("Mismatched daylight dimensions")
    return values


def grouped_inputs(args, prior):
    march = {s.start.isoformat(): s for s in index_scans(args.archive) if s.subpoint == "1050"}
    with args.march_inventory.open(encoding="utf-8-sig", newline="") as stream:
        inventory = {r["scan_start"]: r for r in csv.DictReader(stream) if r["subpoint"] == "1050"}
    groups = defaultdict(list)
    for r in prior["inputs"].values():
        if r["phase"] == "day":
            if r["stage"] not in ("train", "calibration", "development") or not r["scan_utc"].startswith("2026-03-"):
                raise ValueError("Unexpected March input")
            scan = march[r["scan_utc"]]
            old = inventory[scan.start.strftime("%Y%m%d%H%M%S")]
            if (old["l1_2km_status"] != "ok" or old["l1_2km_parent"] != scan.fine.parent.relative_to(args.archive).as_posix()
                    or int(old["l1_2km_bytes"]) != scan.fine.stat().st_size
                    or old["l1_version"] != SCAN_NAME.fullmatch(scan.fine.name)[5]
                    or old["scan_end"] != scan.nominal_end.strftime("%Y%m%d%H%M%S")):
                raise ValueError("March 2 km L1 does not match its published inventory")
            groups[scan].append(Window(**r["window"]))
    plan = args.season / "windows.json"
    bindings = json.loads(plan.read_bytes())["sources"]
    if bindings["inventory"] != sha256(args.inventory) or bindings["profile"] != sha256(args.season / "detector_lock.json"):
        raise ValueError("Wrong seasonal archive")
    scans = {s.start.isoformat(): s for s in frozen_archive(args)[2]}
    for _, case, _ in reviewed_cases(args.season / "seasonal", plan, "day"):
        scan = scans[case["scan_utc"]]
        if (scan.fine.name != case["fine"] or case["scan_utc"][:7] not in ("2024-04", "2024-07")):
            raise ValueError("Unreviewed seasonal observation")
        groups[scan].append(Window(**case["window"]))
    return groups


def extract(args):
    parent = args.season / "detector_lock.json"
    if not getattr(args, "march_inventory", None):
        args.march_inventory = args.season.parent / "202603_native" / "input_inventory.csv"
    prior = checked_profile(parent, args.land_zip)
    groups = grouped_inputs(args, prior)
    known = json.loads(args.inventory.read_bytes())["files"]
    out = args.cache
    out.mkdir(parents=True, exist_ok=True)
    receipt = out / "index.json"
    meta = dict(parent=sha256(parent), plan=sha256(args.season / "windows.json"),
                march_inventory=sha256(args.march_inventory), extractor=sha256(Path(__file__)),
                channels=list(CHANNELS), windows={}, scans={})
    existing = json.loads(receipt.read_bytes()) if receipt.exists() else None
    if existing and any(existing[k] != meta[k] for k in ("parent", "plan", "extractor", "channels")):
        raise ValueError("Daylight cache dependencies changed")
    for scan, windows in groups.items():
        stamp = scan.start.isoformat()
        stat = scan.fine.stat()
        check_l1(scan.fine, 1, (7,))
        digest = sha256(scan.fine)
        if stamp.startswith("2024-") and known[scan.fine.relative_to(args.drop).as_posix()]["sha256"] != digest:
            raise ValueError("Seasonal 2 km L1 file changed")
        meta["scans"][stamp] = dict(name=scan.fine.name, bytes=stat.st_size, sha256=digest)
        y, x = min(w.row for w in windows), min(w.col for w in windows)
        cover = Window(y, x, max(w.row+w.height for w in windows)-y, max(w.col+w.width for w in windows)-x)
        raw = RegionalDNCache(cover, 256 * 1024**2)
        for win in windows:
            key = cache_key(stamp, asdict(win))
            if key in meta["windows"]:
                raise ValueError(f"Duplicate daylight window: {key}")
            path = out / (key + ".npz")
            if existing:
                entry = existing["windows"][key]
                load(out, existing, dict(scan_utc=stamp, window=asdict(win), fine=scan.fine.name))
            else:
                values = reflectance(scan, win, raw)
                with TemporaryDirectory(dir=out) as tmp:
                    scratch = Path(tmp) / path.name
                    np.savez_compressed(scratch, reflectance=values)
                    if path.exists():
                        if sha256(path) != sha256(scratch):
                            raise FileExistsError(f"Unrelated daylight cache: {path}")
                    else:
                        scratch.rename(path)
                entry = dict(scan_utc=stamp, window=asdict(win), fine=scan.fine.name, sha256=sha256(path),
                             c07_sha256=target_c07(scan, win, raw),
                             finite_by_channel=np.isfinite(values).sum(axis=(1, 2)).tolist())
            meta["windows"][key] = entry
        if (stat.st_size, stat.st_mtime_ns) != (scan.fine.stat().st_size, scan.fine.stat().st_mtime_ns):
            raise ValueError(f"File changed during extraction: {scan.fine}")
        print(stamp, len(windows), "windows", flush=True)
    if existing:
        if existing != meta:
            raise ValueError("Different daylight input manifest")
    else:
        with TemporaryDirectory(dir=out) as tmp:
            scratch = Path(tmp) / receipt.name
            save(scratch, meta)
            scratch.rename(receipt)
    print(len(meta["scans"]), "scans", len(meta["windows"]), "windows")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "drop", "season", "land-zip", "cache"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--march-inventory", type=Path)
    args = cli.parse_args()
    args.inventory = args.season / "inventory.json"
    args.verify_bytes = False
    extract(args)
