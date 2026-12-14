"""Register geographic tests using FIRMS locations and line timing before reading target imagery."""

import argparse
from dataclasses import asdict
from datetime import datetime, timedelta
import json
from pathlib import Path

import h5py
import numpy as np

from module1.native_sampling import catalog, overlaps
from module1.observations import (FULL_SIZE, Window, clm_scan_key, index_clm, index_scans,
                                  nominal_geometry, read_line_midpoints)
from module1.rule import Thresholds
from module1.viirs_clear_support import sha256

PERIODS = {"calibration": (19, 20), "development": (23, 24, 25), "test": (29, 31)}


def region_mask(lat, lon, region):
    if region == "north":
        return lat >= 50
    if region == "se_asia":
        return (lat >= -10) & (lat <= 23.5) & (lon >= 95) & (lon <= 130)
    raise ValueError(region)


def cloud_fraction(path, window):
    """Confident or probable cloud among valid CLM retrievals, excluding invalid DQF."""
    with h5py.File(path) as h:
        clm = h["CLM"][window.slices(2)]
        dqf = h["DQF"][window.slices(2)]
    valid = (dqf == 1) & (clm >= 0) & (clm <= 3)
    return float((clm[valid] <= 1).mean()) if valid.any() else None


def select(points, phase, region, days, scans, masks, occupied, used, history):
    fire = points.loc[points.slot.dt.day.isin(days) & region_mask(points.latitude, points.longitude, region)]
    local = (fire.utc / 3600 + fire.longitude / 15) % 24
    fire = fire.loc[local.between(7, 17) == (phase == "day")]
    size = 128 if region == "north" else 160
    step = size - 32
    groups = fire.groupby(["slot", (fire.r // step) * step - 16, (fire.c // step) * step - 16], sort=True)
    best = None
    attempts = 0
    for slot, row, col in groups.size().sort_values(ascending=False, kind="stable").index:
        if min(row, col) < 0 or max(row, col) + size > FULL_SIZE:
            continue
        win = Window(int(row), int(col), size, size)
        if any(overlaps(win, reserved) for reserved in occupied):
            continue
        group = groups.get_group((slot, row, col))
        y, x = group.r.to_numpy() - row, group.c.to_numpy() - col
        xy = group[["latitude", "longitude"]].to_numpy()[:, None, :]
        for offset in (0, -15, 15):
            t = slot.to_pydatetime() + timedelta(minutes=offset)
            if t not in scans or t.day not in days or t in used:
                continue
            scan = scans[t]
            mask = masks.get(clm_scan_key(scan))
            if mask is None:
                continue
            clock = read_line_midpoints(scan, win)[y]
            good = np.abs(clock - group.utc.to_numpy()) <= 450
            if not good.any():
                continue
            sza, vza, _ = nominal_geometry(xy, scan, clock)
            good &= ((sza[:, 0] < 90) == (phase == "day")) & (vza[:, 0] < Thresholds().vza_limit)
            cells = len(set(zip(y[good], x[good])))
            if cells < (1 if region == "north" and max(days) <= 25 else 3):
                continue
            # Never inspect current radiance or cloud values to pick a target.
            fractions = []
            if region == "se_asia":
                for d in (9, 11, 13, 15, 16):
                    key = (d, t.hour, t.minute, win)
                    if key not in history:
                        prior = scans.get(t.replace(day=d))
                        p = masks.get(clm_scan_key(prior)) if prior else None
                        history[key] = cloud_fraction(p, win) if p else None
                    if history[key] is not None:
                        fractions.append(history[key])
            hist = float(np.median(fractions)) if fractions else None
            # Prefer historically cloudy areas, without using the verification date's CLM.
            priority = (int(hist is not None and hist >= .4), cells)
            if best is None or priority > best[0]:
                best = (priority, t, win, {
                    "phase": phase, "region": region, "scan_utc": t.isoformat(),
                    "window": asdict(win), "catalog_cells_pre_screen": cells,
                    "history_cloud_median": hist, "history_days": len(fractions),
                    "latitude_range": [float(xy[good, 0, 0].min()), float(xy[good, 0, 0].max())],
                    "fine": scan.fine.name, "coarse": scan.coarse.name, "clm": mask.name})
        attempts += 1
        if best is not None and (attempts >= 10 or (attempts >= 3 and
                                  (region == "north" or best[0][0]))):
            break
        if attempts >= 80:
            break
    if best is None:
        raise ValueError(f"No disjoint catalog support for {phase}, {region}, {days}")
    occupied.append(best[2])
    used.add(best[1])
    return best[3]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "cloud-dir", "registration", "output"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--exclude", nargs="+", type=Path, required=True)
    cli.add_argument("--additional-to", type=Path, help="Register separate geographic replicates before scoring")
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Use a new registration path")
    reg = json.loads(args.registration.read_bytes())
    points = reg["source_point_tables_sha256"]
    if any(sha256(Path(name)) != h for name, h in points.items()):
        raise ValueError("Unexpected VIIRS input")
    occupied = [Window(*r["window_2km"]) for r in reg["targets"] + reg["night_supplement"]["targets"]]
    for path in args.exclude:
        occupied.extend(Window(**r["window"]) for r in json.loads(path.read_bytes())["receipts"])
    scans = {s.start: s for s in index_scans(args.archive)
             if s.subpoint == "1050" and s.start.strftime("%Y%m") == "202603"}
    masks = index_clm(args.cloud_dir)
    fire = catalog(points, next(iter(scans.values())), first="2026-03-19", last="2026-03-31")
    windows, used, history = [], set(), {}
    periods = [("test", (29,)), ("test", (31,))]
    if args.additional_to:
        original = json.loads(args.additional_to.read_bytes())
        occupied.extend(Window(**c["window"]) for c in original["windows"])
        used.update(datetime.fromisoformat(c["scan_utc"]) for c in original["windows"])
    else:
        periods.extend([("calibration", PERIODS["calibration"]), ("development", PERIODS["development"])])
    for cohort, days in periods:
        for phase in ("day", "night"):
            for region in ("north", "se_asia"):
                try:
                    case = select(fire, phase, region, days, scans, masks, occupied, used, history)
                except ValueError as error:
                    if not args.additional_to or not str(error).startswith("No disjoint catalog support"):
                        raise
                    print(error)
                    continue
                windows.append(dict(cohort=cohort, **case))
                print(cohort, case["scan_utc"], phase, region, case["catalog_cells_pre_screen"],
                      case["history_cloud_median"], flush=True)
    record = {"policy": "Spatially disjoint windows, catalog enriched. No target radiance or CLM fields read.",
              "viirs": points, "registry_sha256": sha256(args.registration),
              "excluded_manifests": {p.name: sha256(p) for p in args.exclude},
              "selector_sha256": sha256(Path(__file__)), "windows": windows}
    if args.additional_to:
        record["base_sha256"] = sha256(args.additional_to)
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
