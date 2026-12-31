"""Prepare FY-4B C07 history and WGS84 pixel areas for the 2024 training cores."""

import argparse
from collections import defaultdict
from datetime import datetime, timedelta
from functools import lru_cache
from hashlib import file_digest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import h5py
import numpy as np
from pyproj import Geod

from module1.observations import (FULL_SIZE, RegionalDNCache, SCAN_NAME, Window,
                                  decode_line_times, file_ready_at, nav_tile, read_band, scalar)


SEASONS = ("2024-04", "2024-07")
LAGS_MINUTES = (15, 30, 45, 60)
CACHE = Path("module3/data/perturbation_history")
GEOD = Geod(ellps="WGS84")


def sha256(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


@lru_cache(maxsize=1)
def implementation():
    return sha256(Path(__file__))


def training(case):
    return case["stage"] == "train" and case["scan_utc"][:7] in SEASONS


def cache_path(root, case):
    return root.parent / CACHE / f"{case['name']}.npz"


def load(root, case):
    """Return masked C07 Kelvin [15/30/45/60 min] and square metres on the core halo."""
    if not training(case):
        raise ValueError("Perturbation history is registered for 2024 training cores only")
    path = cache_path(root, case)
    receipt = read(path.with_suffix(".json"))
    if (receipt["case"] != case or receipt["arrays"] != sha256(path)
            or receipt["source"]["implementation"] != implementation()):
        raise ValueError(f"Changed history cache: {path.name}")
    shape = (case["window"]["height"], case["window"]["width"])
    with np.load(path, allow_pickle=False) as data:
        arrays = dict(data)
    if (arrays.keys() != {"past", "area"} or arrays["past"].shape != (len(LAGS_MINUTES), *shape)
            or arrays["area"].shape != shape
            or any(a.dtype != np.float32 or np.isinf(a).any() for a in arrays.values())
            or (arrays["area"] <= 0).any()):
        raise ValueError(f"Invalid history arrays: {path.name}")
    return arrays


def coordinates_valid(lat, lon):
    return (np.abs(lat) <= 90) & (np.abs(lon) <= 180)


def spacing(lat, lon, axis):
    """Mean adjacent-cell displacement in the tangent plane, along increasing index."""
    lat, lon = np.moveaxis(lat, axis, 0), np.moveaxis(lon, axis, 0)
    valid = coordinates_valid(lat, lon)
    neighbors = valid[:-1] & valid[1:]
    forward, back, length = GEOD.inv(lon[:-1][neighbors], lat[:-1][neighbors],
                                     lon[1:][neighbors], lat[1:][neighbors])
    total = np.zeros((*lat.shape, 2))
    count = np.zeros(lat.shape, dtype=np.uint8)
    for slc, angle, sign in ((slice(None, -1), forward, 1), (slice(1, None), back, -1)):
        angle = np.deg2rad(angle)
        displacement = np.column_stack((np.sin(angle), np.cos(angle)))
        total[slc][neighbors] += displacement * (sign * length[:, None])
        count[slc][neighbors] += 1
    return np.moveaxis(np.divide(total, count[..., None], out=np.full_like(total, np.nan),
                                 where=count[..., None] > 0), 0, axis)


def pixel_area(lat, lon):
    col, row = spacing(lat, lon, 1), spacing(lat, lon, 0)
    area = np.abs(col[..., 0] * row[..., 1] - col[..., 1] * row[..., 0])
    return np.where((area > 0) & np.isfinite(area), area, np.nan).astype("f4")


def window_key(case):
    return (datetime.fromisoformat(case["scan_utc"]), case["phase"], case["region"],
            Window(**case["window"]), Window(**case["core"]))


def fine_index(record, wanted):
    files = {}
    for relative, identity in record["files"].items():
        if identity["kind"] != "FDI_2000M":
            continue
        match = SCAN_NAME.fullmatch(Path(relative).name)
        if match is None or match[4] != "2000":
            raise ValueError(f"Invalid registered fine scan: {relative}")
        key = (match[1], match[2])
        if key in wanted:
            if key in files:
                raise ValueError(f"Duplicate registered fine scan: {key}")
            files[key] = relative, identity
    if files.keys() != wanted:
        raise ValueError(f"Missing registered training scans: {sorted(wanted - files.keys())}")
    return files


def verify_source(path, identity):
    stat = path.stat()
    if stat.st_size != identity["size"] or (stat.st_mtime_ns != identity["modified_ns"]
                                            and sha256(path) != identity["sha256"]):
        raise ValueError(f"Registered observation changed: {path.name}")


def read_fine(path, identity, grid, win, cache):
    verify_source(path, identity)
    with h5py.File(path) as source:
        # Match fhs_context.clocks on the native scale without importing its replay stack.
        times = source["NOMObs/NOMObsTime"]
        if (times.shape != (FULL_SIZE, 2)
                or source["Data/NOMChannel07"].shape != (FULL_SIZE, FULL_SIZE)
                or scalar(source.attrs["NOMCenterLon"]) != int(grid.subpoint) / 10
                or any(scalar(source.attrs[key]) != 0 for key in ("Begin Line Number", "Begin Pixel Number"))):
            raise ValueError(f"Unexpected fine grid: {path.name}")
        clock = decode_line_times(times[win.slices()[0]])
        ready = file_ready_at(source)
        valid = np.isfinite(clock).all(axis=1) & (clock[:, 0] <= clock[:, 1]) & (clock[:, 1] <= ready)
        clock[~valid] = np.nan
        temp = read_band(source, 7, win.slices(), raw_cache=cache).temperature
    return clock, ready, temp


def publish(path, case, source, past, area):
    with TemporaryDirectory(dir=path.parent) as temporary:
        local = Path(temporary) / path.name
        np.savez_compressed(local, past=past, area=area)
        digest = sha256(local)
        if path.exists():
            with np.load(path, allow_pickle=False) as prior:
                if not (np.array_equal(prior["past"], past, equal_nan=True)
                        and np.array_equal(prior["area"], area, equal_nan=True)):
                    raise ValueError(f"Different arrays already exist: {path.name}")
            digest = sha256(path)
        else:
            local.rename(path)
        local_receipt = local.with_suffix(".json")
        local_receipt.write_text(json.dumps(dict(case=case, arrays=digest, source=source)), encoding="utf-8")
        local_receipt.rename(path.with_suffix(".json"))


def prepare(root, archive, drop):
    core_dir = root.parent / "module3/data/cores"
    plan_path = core_dir / "season.json"
    inventory_path = root / "local_evidence/inventory.json"
    windows_path = root / "local_evidence/windows.json"
    plan = read(plan_path)
    training_cases = [case for case in plan["cases"] if training(case)]
    if len(training_cases) != 48 or len({case["name"] for case in training_cases}) != 48:
        raise ValueError("Expected 48 distinct training cores")
    windows = read(windows_path)
    inventory_hash, windows_hash = sha256(inventory_path), sha256(windows_path)
    if (plan["inputs"]["inventory.json"] != inventory_hash or plan["inputs"]["windows.json"] != windows_hash
            or windows["sources"]["inventory"] != inventory_hash):
        raise ValueError("Training core and window registrations disagree")

    wanted_windows = {window_key(case) for case in training_cases}
    registered = {window_key(case): case for case in windows["cases"] if window_key(case) in wanted_windows}
    if registered.keys() != wanted_windows:
        raise ValueError("Training windows differ from seasonal registration")
    groups, wanted = defaultdict(list), set()
    for case in training_cases:
        stamp, _, _, win, _ = key = window_key(case)
        row = registered[key]
        match = SCAN_NAME.fullmatch(case["fine"])
        if (match is None or (case["fine"], case["coarse"]) != (row["fine"], row["coarse"])
                or match[2] != stamp.strftime("%Y%m%d%H%M%S")):
            raise ValueError(f"Training scan identity changed: {case['name']}")
        lags = row["preceding_minutes"]
        if len(set(lags)) != len(lags) or not set(lags).issubset(LAGS_MINUTES):
            raise ValueError(f"Invalid registered lags: {case['name']}")
        subpoint = match[1]
        history_keys = {lag: (subpoint, (stamp - timedelta(minutes=lag)).strftime("%Y%m%d%H%M%S"))
                        for lag in (0, *lags)}
        wanted.update(history_keys.values())
        groups[history_keys[0]].append((case, win, history_keys))
    files = fine_index(read(inventory_path), wanted)
    common = dict(implementation=implementation(), cores=sha256(plan_path), inventory=inventory_hash,
                  windows=windows_hash, lags_minutes=list(LAGS_MINUTES))
    nav_records = windows["sources"]["navigation"]
    navigation = {}
    (root.parent / CACHE).mkdir(exist_ok=True)
    completed = 0
    for target, cases in sorted(groups.items()):
        grid = SimpleNamespace(subpoint=target[0])
        top = min(win.row for _, win, _ in cases)
        left = min(win.col for _, win, _ in cases)
        bottom = max(win.row + win.height for _, win, _ in cases)
        right = max(win.col + win.width for _, win, _ in cases)
        cache = RegionalDNCache(Window(top, left, bottom - top, right - left), 128 * 1024**2)
        for case, win, keys in cases:
            out = cache_path(root, case)
            if out.with_suffix(".json").exists():
                load(root, case)
                existing = read(out.with_suffix(".json"))["source"]
                if any(existing[key] != value for key, value in common.items()):
                    raise ValueError(f"Changed training history registration: {out.name}")
                continue
            path = core_dir / out.name
            if sha256(path) != case["sha256"]:
                raise ValueError(f"Changed training core: {path.name}")
            with np.load(path, allow_pickle=False) as core:
                seen = core["temporal"][4:]
                current = core["temperature"]
                coords = np.stack((core["lat"], core["lon"]), axis=-1) if {"lat", "lon"}.issubset(core) else None
            if seen.shape != (len(LAGS_MINUTES), win.height, win.width) or not np.isin(seen, (0, 1)).all():
                raise ValueError(f"Invalid temporal support: {out.name}")
            lut, nav_coords = nav_tile(archive, grid, win, 1)
            if lut not in navigation:
                relative = lut.relative_to(archive).as_posix()
                expected = nav_records[relative]
                if lut.stat().st_size != expected["bytes"] or sha256(lut) != expected["sha256"]:
                    raise ValueError(f"Changed navigation LUT: {lut.name}")
                navigation[lut] = dict(path=relative, sha256=expected["sha256"])
            if coords is None:
                coords = nav_coords
                fallback = win.height * win.width
            else:
                if coords.shape != nav_coords.shape:
                    raise ValueError(f"Mismatched navigation shape: {out.name}")
                valid_coords = coordinates_valid(coords[..., 0], coords[..., 1])
                if not np.array_equal(coords[valid_coords], nav_coords[valid_coords].astype(coords.dtype)):
                    raise ValueError(f"Cached coordinates differ from the registered LUT: {out.name}")
                coords = np.where(valid_coords[..., None], coords, nav_coords)
                fallback = int((~valid_coords).sum())
            area = pixel_area(coords[..., 0], coords[..., 1])
            past = np.full(seen.shape, np.nan, dtype="f4")
            source = {}
            for lag, key in sorted(keys.items()):
                relative, identity = files[key]
                fine = (drop / relative).resolve()
                if not fine.is_relative_to(drop):
                    raise ValueError(f"Observation is outside the registered archive: {relative}")
                clock, ready, temp = read_fine(fine, identity, grid, win, cache)
                source[str(lag)] = dict(path=relative, sha256=identity["sha256"])
                if lag == 0:
                    if fine.name != case["fine"] or not np.array_equal(
                            current, np.where(np.isfinite(clock[:, :1]), temp, np.nan), equal_nan=True):
                        raise ValueError(f"Current C07 differs from the registered core: {out.name}")
                    current_clock, current_ready = clock, ready
                    continue
                index = LAGS_MINUTES.index(lag)
                support = seen[index].astype(bool)
                causal = (clock[:, 1] < current_clock[:, 0]) & (ready <= current_ready)
                if np.any(support & ~(causal[:, None] & np.isfinite(temp))):
                    raise ValueError(f"Supported {lag}-minute history is unavailable or misaligned: {out.name}")
                past[index] = np.where(support, temp, np.nan)
            if not np.array_equal(np.isfinite(past), seen.astype(bool)):
                raise ValueError(f"Missing registered C07 observation where history was valid: {out.name}")
            receipt = dict(common, fine=source, navigation=navigation[lut], filled_from_lut=fallback,
                           area_method="WGS84 tangent-plane area from adjacent pixel centers; invalid is NaN")
            publish(out, case, receipt, past, area)
            load(root, case)
        completed += len(cases)
        print(target[1], f"{completed}/{len(training_cases)}", flush=True)
    return completed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "archive", "drop"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    prepare(args.root.resolve(), args.archive.resolve(), args.drop.resolve())


if __name__ == "__main__":
    main()
