"""Add spatially distinct development windows using only FIRMS, row clocks and CLM."""

import argparse
from dataclasses import asdict
from datetime import timedelta
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .observations import (FULL_SIZE, Window, clm_scan_key, index_clm, index_scans,
                           nominal_geometry, read_clm, read_line_midpoints)
from .reference import project_grid
from .rule import HALO, Thresholds
from .viirs_clear_support import sha256


def overlaps(a: Window, b: Window) -> bool:
    return (a.row < b.row + b.height and b.row < a.row + a.height
            and a.col < b.col + b.width and b.col < a.col + a.width)


def catalog(paths, example, first="2026-03-06", last="2026-03-25"):
    pieces = []
    cols = ["acq_date", "acq_time", "latitude", "longitude", "type", "confidence", "frp"]
    for path in paths:
        for frame in pd.read_csv(path, usecols=cols, dtype={"acq_time": str}, chunksize=50000):
            if not frame.acq_date.is_monotonic_increasing:
                raise ValueError(f"Unsorted FIRMS records: {path}")
            keep = (frame.acq_date.between(first, last)
                    & (frame.type == 0) & frame.confidence.isin(["n", "h"]))
            pieces.append(frame.loc[keep])
            if frame.acq_date.iloc[-1] > last:
                break
    fire = pd.concat(pieces, ignore_index=True)
    r, c = project_grid(fire.longitude.to_numpy(), fire.latitude.to_numpy(), "1050")
    good = (r >= HALO) & (r < FULL_SIZE - HALO) & (c >= HALO) & (c < FULL_SIZE - HALO)
    fire = fire.loc[good].copy()
    fire["r"], fire["c"] = np.floor(r[good]+.5).astype(int), np.floor(c[good]+.5).astype(int)
    stamp = pd.to_datetime(fire.acq_date + fire.acq_time.str.zfill(4), format="%Y-%m-%d%H%M", utc=True)
    fire["utc"] = (stamp - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds() + 30
    fire["slot"] = stamp.dt.floor("15min")
    # The view angle depends on position and the sub-satellite longitude only.
    coords = fire[["latitude", "longitude"]].to_numpy()[:, None, :]
    _, view, _ = nominal_geometry(coords, example, fire.utc.to_numpy())
    fire["vza"] = view[:, 0]
    for axis in ("r", "c"):
        fire[axis+"0"] = (fire[axis] // 160) * 160 - 16
    return fire.loc[fire.vza < Thresholds().vza_limit]


def choose(fire, scans, masks, occupied, phase, days, high_view, limit):
    # Avoid using broad swath negatives or brightness thresholds to choose examples.
    subset = fire.loc[fire.slot.dt.day.between(*days) & ((fire.vza >= 45) == high_view)]
    local_hour = (subset.utc / 3600 + subset.longitude / 15) % 24
    subset = subset.loc[local_hour.between(7, 17) == (phase == "day")]
    grouped = subset.groupby(["slot", "r0", "c0"], sort=True)
    ranking = grouped.size().sort_values(ascending=False, kind="stable")
    chosen = []
    for slot, r, c in ranking.index:
        if min(r, c) < 0 or max(r, c) + 192 > FULL_SIZE:
            continue
        win = Window(int(r), int(c), 192, 192)
        if any(overlaps(win, other) for other in occupied):
            continue
        group = grouped.get_group((slot, r, c))
        rr, cc = (group.r.to_numpy() - r), (group.c.to_numpy() - c)
        possibilities = []
        for minutes in (0, -15, 15):
            stamp = slot.to_pydatetime() + timedelta(minutes=minutes)
            if stamp not in scans or not days[0] <= stamp.day <= days[1]:
                continue
            scan = scans[stamp]
            mask = masks.get(clm_scan_key(scan))
            if mask is None:
                continue
            clocks = read_line_midpoints(scan, win)
            delta = np.abs(clocks[rr] - group.utc.to_numpy())
            if not np.any(delta <= 450):
                continue
            excluded, _ = read_clm(mask, scan, win, offline=True)
            coords = group[["latitude", "longitude"]].to_numpy()[:, None, :]
            sza, _, _ = nominal_geometry(coords, scan, clocks[rr])
            ok = ((delta <= 450) & ~excluded[rr//2, cc//2] &
                  ((sza[:, 0] < 90) == (phase == "day")))
            count = len(set(zip(rr[ok], cc[ok])))
            if count >= 3:
                possibilities.append((count, stamp))
        if possibilities:
            count, stamp = max(possibilities)
            occupied.append(win)
            chosen.append({"window": asdict(win), "start": stamp.isoformat(),
                           "end": (stamp + timedelta(minutes=1)).isoformat(),
                           "vza_bin": ">=45" if high_view else "<45", "screened_catalog_cells": count})
            if len(chosen) == limit:
                break
    return chosen


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "cloud-dir", "registration", "output"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--design", nargs=2, type=Path, required=True)
    args = cli.parse_args()
    reg = json.loads(args.registration.read_bytes())
    designs = [json.loads(path.read_bytes()) for path in args.design]
    occupied = [Window(**r["window"]) for d in designs for r in d["receipts"]]
    occupied.extend(Window(*r["window_2km"]) for r in reg["targets"] + reg["night_supplement"]["targets"])
    scans = {s.start: s for s in index_scans(args.archive)
             if s.subpoint == "1050" and s.start.strftime("%Y%m") == "202603" and s.start.day <= 25}
    masks = index_clm(args.cloud_dir)
    points = reg["source_point_tables_sha256"]
    if any(sha256(Path(p)) != h for p, h in points.items()):
        raise ValueError("FIRMS table changed")
    fire = catalog(points, next(iter(scans.values())))
    for design in designs:
        phase = design["phase"]
        rows = []
        for cohort, days, limit in (("holdout", (22, 25), 1), ("calibration", (19, 19), 1),
                                    ("train", (6, 16), 3)):
            for high in (True, False):
                panels = choose(fire, scans, masks, occupied, phase, days, high, limit)
                rows.extend(dict(cohort=cohort, **p) for p in panels)
                print(phase, cohort, high, [p["screened_catalog_cells"] for p in panels], flush=True)
            if not any(r["cohort"] == cohort for r in rows):
                raise ValueError(f"No catalog support: {phase} {cohort}")
        metadata = {k: design[k] for k in ("phase", "profile_sha256", "land_sha256", "modis_sha256", "viirs_sha256")}
        with (args.output / f"additional_{phase}_windows.json").open("x", encoding="utf-8") as stream:
            json.dump({**metadata, "selection": "catalog-enriched development, no detector scores",
                       "registration_sha256": sha256(args.registration), "receipts": rows}, stream, indent=2)
            stream.write("\n")


if __name__ == "__main__":
    main()
