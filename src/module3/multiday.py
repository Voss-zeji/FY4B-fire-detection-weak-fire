"""FY-only, causal prior-day features for both registered tiles and raw inference."""

from collections import defaultdict
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import os
from pathlib import Path

import h5py
import numpy as np

from module1 import observations as obs
from module1.rule import Thresholds, median, parent_to_child
from module2.fhs_inventory import STAMP, SUBPOINT, inspect_metadata
from .fhs_context import clocks


ARCHIVE = Path("G:/01_FY卫星档案/FY4B/AGRI")
DROP = ARCHIVE.parents[1] / "初始下载"
DEST = ARCHIVE / "03_试验样本与特征/fy4b_fire_expansion"
MONTHS = ("202403", "202404", "202407", "202603")
FIT = frozenset(["2024-04-26", "2024-04-27", "2024-07-05", "2024-07-06"] +
                [f"2026-03-{d:02d}" for d in range(1, 22) if d not in (14, 15, 19)])
POLICY = "Nearest paired slot per prior UTC day (1..10, +/-45 min, earlier tie), age 18h..10d; fit inputs allowlisted"
BANDS = ("c07", "c13", "c07_minus_c13")


def check_time(t, training=False):
    if (t.utcoffset() != timedelta(0) or t.strftime("%Y%m") not in MONTHS
            or t.date().isoformat() >= "2026-03-26" or (training and t.date().isoformat() not in FIT)):
        raise ValueError(f"Disallowed UTC scan {t}")


def index(archive=ARCHIVE, drop=DROP):
    """Filename inventory only. Exclude sealed dates before opening or stat'ing any product."""
    files = defaultdict(lambda: defaultdict(list))
    for base in (archive / "01_L1原始观测/FDI", drop):
        for folder, dirs, names in os.walk(base):
            dirs[:] = [d for d in dirs if d != "Q202612041352295133"]  # superseded FINAL-only CLM
            for name in names:
                match = obs.SCAN_NAME.fullmatch(name) or obs.CLM_NAME.fullmatch(name)
                if not match or match[1] != SUBPOINT:
                    continue
                start, end = match[2], match[3]
                if start[:6] not in MONTHS or start[:8] >= "20260326":
                    continue
                kind = "CLM" if match.re == obs.CLM_NAME else f"FDI_{match[4]}M"
                files[start, end][kind].append(Path(folder) / name)

    def utc(s):
        return datetime.strptime(s, STAMP).replace(tzinfo=timezone.utc)

    scenes, report = {}, {}
    for (start, end), group in sorted(files.items()):
        row = {}
        for kind, paths in group.items():
            if len(paths) > 1:
                paths = [p for p in paths if inspect_metadata(p, kind)["status"] == "metadata_ok"]
            if len(paths) != 1:
                raise ValueError(f"Ambiguous raw product: {start} {kind}")
            row[kind] = paths[0]
        t = utc(start)
        if start in report or t >= utc(end):
            raise ValueError(f"Ambiguous interval {start}")
        report[start] = dict(end=end, **{k: str(v) for k, v in row.items()})
        if len(row) == 3:
            fine, coarse = row["FDI_2000M"], row["FDI_4000M"]
            if obs.SCAN_NAME.fullmatch(fine.name)[5] != obs.SCAN_NAME.fullmatch(coarse.name)[5]:
                raise ValueError(f"Unpaired L1 versions at {start}")
            scenes[t] = obs.Scan(t, utc(end), SUBPOINT, fine, coarse), row["CLM"]
    return scenes, report


def prior_days(t, scenes, training):
    check_time(t, training)
    result = []
    for age in range(1, 11):
        anchor = t - timedelta(days=age)
        for minutes in (0, -15, 15, -30, 30, -45, 45):
            stamp = anchor + timedelta(minutes=minutes)
            if (stamp.date() != anchor.date() or not t - timedelta(days=10) <= stamp <= t - timedelta(hours=18)
                    or (training and stamp.date().isoformat() not in FIT) or stamp not in scenes):
                continue
            result.append(stamp)
            break
    return result


def raw_cache():
    # A single 60 MB compressed full-disk chunk may serve dozens of windows.
    return obs.RegionalDNCache(obs.Window(0, 0, obs.FULL_SIZE, obs.FULL_SIZE), 384 * 1024**2)


def pair(scene, win, cache):
    """Read only the two thermal bands needed for history, preserving row validity."""
    scan, mask = scene
    check_time(scan.start)
    with h5py.File(scan.fine) as fine, h5py.File(scan.coarse) as coarse:
        rows, ready2 = clocks(fine, scan, win, 1, (7,))
        rows4, ready4 = clocks(coarse, scan, win, 2, (13,))
        c07 = obs.read_band(fine, 7, win.slices(), raw_cache=cache)
        c13 = obs.read_band(coarse, 13, win.slices(2), raw_cache=cache)
    for band, clock in ((c07, rows), (c13, rows4)):
        bad = ~np.isfinite(clock[:, 0])
        band.temperature[bad] = band.radiance[bad] = np.nan
    cloud, ready = obs.read_clm(mask, scan, win, offline=True)
    return c07, c13, rows, max(ready2, ready4), cloud, ready


def prior_tile(scene, win, cache, target):
    scan, _ = scene
    if not scan.start < target or scan.nominal_end >= target:
        raise ValueError("Noncausal prior")
    c07, c13, rows, l1, cloud, clm = pair(scene, win, cache)
    t7, t13 = c07.temperature, parent_to_child(c13.temperature)
    clear = (np.isfinite(t7) & ~c07.rail & np.isfinite(t13) & parent_to_child(~cloud & ~c13.rail)
             & (rows[:, 1, None] < target.timestamp()))
    if not np.isfinite(clm) or max(l1, clm) >= target.timestamp():
        clear[:] = False
    # Suppress obvious hot outliers without looking up any fire reports.
    values = np.stack([t7, t13])
    values[:, ~clear | (t7 > Thresholds().day_abs)] = np.nan
    return values


def summarize(planes, shape):
    """Common clear-day count for all three quantities. No support -> zero plus count=0."""
    if planes:
        data = np.stack(planes)
        count = np.isfinite(data[:, 0]).sum(0).astype("u1")
        data = np.stack((data[:, 0], data[:, 1], data[:, 0] - data[:, 1]), axis=1)
        center = median(data, 0)
        spread = 1.4826 * median(np.abs(data - center), 0)
        mean = np.nansum(data, axis=0, dtype="f8") / count.clip(min=1)
    else:
        count = np.zeros(shape, "u1")
        mean = center = spread = np.zeros((3, *shape), "f4")
    return dict(md_count=count, md_mean=mean.astype("f4"), md_median=np.nan_to_num(center).astype("f4"),
                md_robust_std=np.nan_to_num(spread).astype("f4"))


def backgrounds(cases, scenes):
    """Decode each source once per batch. No label or reference argument."""
    needed = defaultdict(set)
    jobs = {}
    for c in cases:
        t, win = datetime.fromisoformat(c["scan_utc"]), obs.Window(**c["window"])
        times = prior_days(t, scenes, c["role"] in ("fit", "ssl"))
        jobs[c["name"]] = t, win, times
        for stamp in times:
            if scenes[stamp][0].start != stamp or stamp >= t:
                raise ValueError("History key mismatch")
            needed[stamp].add((win, t))
    values = {}
    for i, (stamp, requests) in enumerate(sorted(needed.items()), 1):
        cache = raw_cache()
        for win, t in sorted(requests, key=lambda x: (x[1], x[0].row, x[0].col)):
            # Availability can differ by target when a product is delayed.
            values[stamp, win, t] = prior_tile(scenes[stamp], win, cache, t)
        if i % 25 == 0:
            print("prior UTC slots", i, "/", len(needed), stamp.isoformat(), flush=True)
    for name, (t, win, times) in jobs.items():
        planes = [values[s, win, t] for s in times]
        sources = {s.isoformat(): sha256(x.tobytes()).hexdigest() for s, x in zip(times, planes, strict=True)}
        yield name, summarize(planes, (win.height, win.width)), sources


def single_scene(scan, window, scenes):
    check_time(scan.start)
    if scan.subpoint != SUBPOINT:
        raise ValueError("Expected 1050E geometry")
    case = dict(scan_utc=scan.start.isoformat(), name="raw", window=vars(window),
                role="fit" if scan.start.date().isoformat() in FIT else "inference")
    _, arrays, sources = next(backgrounds([case], scenes))
    return arrays, sources
