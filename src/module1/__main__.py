"""Run the native FY-4B detector with the completed local daylight and night profiles."""

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import daylight, night_consensus
from .core_inference import core_tiles, observation_inputs
from .input_inventory import thermal_window_quality
from .native_validation import save
from .observations import Window, clm_scan_key, index_clm, line_midpoints
from .rule import parse_utc, timestamp_text, write_records
from .viirs_clear_support import sha256
from module2.daylight_channels import reflectance
from module2.regional_samples import clouds, fields_for_prediction, replay_window
from module2.seasonal_benchmark import catalog_mask


ROOT = Path(__file__).resolve().parents[2] / "results/module1"


def dense_scene(physics, optical):
    """Use only coincident detector decisions on the fixed core. No reference points."""
    return len(physics & optical) >= 5 and 2 * len(physics) >= 3 * len(optical)


def combine(physics, optical):
    return optical | physics if dense_scene(physics, optical) else optical


def load_profiles(root):
    day = root / "daylight/model/detector_lock.json"
    base = root / "night_consensus/detector_lock.json"
    night = root / "night_consensus/low_background.json"
    lock, models = daylight.load_detector(day)
    low, fitted = night_consensus.load_detector(night)
    if (low["primary_profile_sha256"] != sha256(base) or low["land"] != lock["land"]
            or not lock["optical_comparator"]):
        raise ValueError("Different native detector profiles")
    return ((dict(lock, selected=lock["optical_comparator"]), models), (low, fitted),
            dict(day=sha256(day), night=sha256(night), entry=sha256(Path(__file__))))


def infer(view, cloud, land, scan, request, profiles, *, region=None, countries=None):
    """Fuse within a complete anchored core before clipping to the requested window."""
    daytime, nighttime, hashes = profiles
    if sha256(land) != daytime[0]["land"]:
        raise ValueError("Land mask differs from the fitted detector")
    mask = index_clm(cloud).get(clm_scan_key(scan))
    if mask is None:
        raise ValueError("Missing official CLM")
    rows, receipts = [], []
    for core, win in core_tiles(request):
        quality = thermal_window_quality(scan, win)
        tile = dict(core=asdict(core), window=asdict(win), quality=quality, support={})
        receipts.append(tile)
        if quality["zero_dn_window"]:
            tile["status"] = "unusable_joint_zero"
            continue
        valid, cloudy, clear, edge = clouds(mask, win)
        if valid.shape != (win.height, win.width):
            raise ValueError("Truncated cloud mask")
        owned = np.zeros_like(valid)
        y, x = core.row-win.row, core.col-win.col
        owned[y:y+core.height, x:x+core.width] = True

        def capture(decision, _refs, coords, inland):
            raw = decision.features.data
            if raw.scan != scan:
                raise ValueError("Unexpected scan during replay")
            clock = line_midpoints(raw.row_start, raw.row_end)
            for phase, (spec, fitted) in (("day", daytime), ("night", nighttime)):
                a = fields_for_prediction(decision, coords, inland, clear, edge, phase, region)
                footprint = owned if countries is None else owned & catalog_mask(a, countries)
                domain = a["eligible"] & footprint
                panel = a["panel"] & footprint
                stats = dict(eligible=int(domain.sum()), panel=int(panel.sum()), cloudy=int((cloudy & panel).sum()),
                             clm_valid=int((valid & panel).sum()), detections=0)
                tile["support"][phase] = stats
                if not domain.any():
                    continue
                pick = spec["selected"]
                if phase == "day":
                    score, active, support = daylight.detect(a, reflectance(scan, win), daytime)
                    physics = set(np.flatnonzero(domain & (a["hot"] > spec["baseline"]["cutoff"])))
                    optical = set(np.flatnonzero(domain & active))
                    alarms = combine(physics, optical)
                    stats.update(optical_support=int((domain & support).sum()), physical=len(physics),
                                 optical=len(optical), agreement=len(physics & optical),
                                 dense=dense_scene(physics, optical), additional=len(alarms - optical))
                else:
                    score, active = night_consensus.detect(a, pick, fitted)
                    alarms = set(np.flatnonzero(active & domain))
                stats["detections"] = len(alarms)
                for idx in sorted(alarms):
                    i, j = divmod(int(idx), win.width)
                    r, c = i+win.row, j+win.col
                    if not (request.row <= r < request.row+request.height and request.col <= c < request.col+request.width):
                        continue
                    extra = phase == "day" and not active[i, j]
                    value = a["hot"][i, j] if extra else score[i, j]
                    cutoff = spec["baseline"]["cutoff"] if extra else pick["cutoff"]
                    rows.append(dict(scan_utc=scan.start.isoformat(), row_2km=r, col_2km=c,
                                     latitude=round(float(coords[i,j,0]), 6), longitude=round(float(coords[i,j,1]), 6),
                                     phase=phase, method="dense_physical" if extra else pick["name"],
                                     score=float(value), cutoff=cutoff, cloud_edge=int(edge[i,j]),
                                     line_utc=timestamp_text(clock[i]) if np.isfinite(clock[i]) else None))

        try:
            history = replay_window(view, cloud, land, scan, win, callback=capture)
        except ValueError as exc:
            if str(exc) != "Navigation LUTs do not have a shared complete 2 x 2 footprint in this tile":
                raise
            tile["status"] = "outside_navigation_support"
            continue
        tile.update(status="ok", missing_history=[r["nominal_start"] for r in history["read_scan_pairs"]
                                                 if not r["history_ok"]])
    rows.sort(key=lambda r: (r["row_2km"], r["col_2km"]))
    return dict(scan_utc=scan.start.isoformat(), fine=scan.fine.name, coarse=scan.coarse.name, clm=mask.name,
                window=asdict(request), region=region, sources=hashes, alerts=len(rows), detections=rows,
                countries=sha256(countries) if countries else None, tiles=receipts,
                scope="Native research detector. Counts cover whole cores, rows cover the requested crop.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "land-zip", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--root", type=Path, default=ROOT)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--drop", type=Path)
    source.add_argument("--cloud-dir", type=Path)
    cli.add_argument("--detect", type=parse_utc, required=True)
    cli.add_argument("--window", type=int, nargs=4, required=True)
    cli.add_argument("--region", choices=("north", "se_asia"))
    cli.add_argument("--countries", type=Path, help="Optional static ten-country evaluation footprint")
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Use an unused output directory")
    view, cloud, scan = observation_inputs(args.archive, args.cloud_dir, args.drop, args.detect)
    result = infer(view, cloud, args.land_zip, scan, Window(*args.window), load_profiles(args.root),
                   region=args.region, countries=args.countries)
    records = result.pop("detections")
    args.output.mkdir(parents=True, exist_ok=False)
    if records:
        write_records(args.output / "candidates.csv", records)
    save(args.output / "summary.json", result)
    print(result["scan_utc"], result["alerts"], "native alerts")


if __name__ == "__main__":
    main()
