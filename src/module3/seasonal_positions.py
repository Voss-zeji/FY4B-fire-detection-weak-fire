"""Recover continuous S-NPP VIIRS positions on the registered April and July daytime cores."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from datetime import timedelta
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from module1.daylight_calibration import codes
from module1.event_geometry_audit import matched_group
from module1.native_validation import save
from module1.observations import FULL_SIZE, Window, read_line_midpoints
from module1.reference import load_points
from module1.rule import parse_utc
from module1.viirs_clear_support import sha256
from module2.diagnostic_samples import reviewed_cases
from module2.fhs_inventory import COUNTRIES
from module2.ranking_replay import read
from module2.seasonal_benchmark import frozen_archive

from .position import MATCH_SECONDS, NEAR_SECONDS, _centroids


PANEL = "season_day"
MONTHS = ("2024-04", "2024-07")
CORE_COUNTS = {"train": 12, "calibration": 4, "development": 4}


def _checked_groups(name, points, times, target, native, positive, close, weak):
    groups = {}
    for code in native & points.keys():
        group = matched_group(points[code], times[:, code // FULL_SIZE], target)
        if group is not None:
            groups[code] = group
    if groups.keys() != positive:
        raise ValueError(f"{name}: missing {sorted(positive - groups.keys())}, extra {sorted(groups.keys() - positive)}")
    if {code for code, (dt, _) in groups.items() if abs(dt) <= NEAR_SECONDS} != close:
        raise ValueError(f"{name}: changed near-time cells")
    if {code for code, (_, members) in groups.items() if 0 < sum(members.values()) < 10} != weak:
        raise ValueError(f"{name}: changed weak-FRP cells")
    return groups


def recover(root, refs, archive, drop):
    local = root / "local_evidence"
    cores = root.parent / "module3/data/cores"
    plan, inventory = local / "windows.json", local / "inventory.json"
    targets = refs / "firms_202403_targets.json"
    index = read(cores / "season.json")
    recorded = read(plan)["sources"]
    if (index["inputs"][plan.name] != sha256(plan)
            or index["inputs"][inventory.name] != sha256(inventory)
            or recorded["inventory"] != index["inputs"][inventory.name]
            or recorded["firms"] != sha256(targets)):
        raise ValueError("Changed seasonal plan, L1 inventory or FIRMS manifest")
    tables = {Path(t["path"]): t for t in read(targets)["tables"] if "viirs-snpp_" in t["url"]}
    if ({p.name for p in tables} != {f"viirs-snpp_2024_{c}.csv" for c in COUNTRIES}
            or any(p.stat().st_size != t["bytes"] or sha256(p) != t["sha256"] for p, t in tables.items())):
        raise ValueError("Missing or changed S-NPP FIRMS country tables")

    cases = [c for c in index["cases"] if c["key"] == PANEL]
    expected_counts = {(month, stage): n for month in MONTHS for stage, n in CORE_COUNTS.items()}
    if Counter((c["scan_utc"][:7], c["stage"]) for c in cases) != expected_counts:
        raise ValueError("Expected 40 registered seasonal daytime cores")
    folder = local / "seasonal"
    reviewed = {(c["scan_utc"], Window(**c["window"])): i for i, c, _ in reviewed_cases(folder, plan, "day")}
    scans = sorted(frozen_archive(SimpleNamespace(inventory=inventory, archive=archive, drop=drop,
                                                 verify_bytes=False))[2], key=lambda scan: scan.start)
    by_stamp = {scan.start.isoformat(): scan for scan in scans}
    disk = Window(0, 0, FULL_SIZE, FULL_SIZE)
    clocks = cache(lambda scan: read_line_midpoints(scan, disk))
    positions = {}
    for month in MONTHS:
        monthly = defaultdict(list)
        for case in cases:
            if case["scan_utc"].startswith(month):
                monthly[case["scan_utc"]].append(case)
        start, end = (parse_utc(stamp) for stamp in (min(monthly), max(monthly)))
        points = defaultdict(list)
        for point in load_points(list(tables), disk, "1050", start, end + timedelta(minutes=15), "nominal-high", 0):
            points[point.row * FULL_SIZE + point.col].append(point)
        for stamp, batch in monthly.items():
            scan = by_stamp[stamp]
            target_clock = clocks(scan)
            low = np.nanmin(target_clock) - 2 * MATCH_SECONDS
            high = np.nanmax(target_clock) + 2 * MATCH_SECONDS
            nearby = [s for s in scans if s.subpoint == scan.subpoint and s.start.timestamp() <= high
                      and s.nominal_end.timestamp() >= low]
            times = np.stack([clocks(s) for s in nearby])
            target = nearby.index(scan)
            groups = {}
            for case in batch:
                name, window = case["name"], case["window"]
                key = stamp, Window(**window)
                old = read(folder / "data" / f"{reviewed.pop(key):03d}.json")
                old_case = old["case"]
                if (old["plan"] != index["inputs"][plan.name]
                        or any(old_case[k] != case[k] for k in ("phase", "region", "core", "fine", "coarse"))
                        or scan.subpoint != "1050"
                        or (case["fine"], case["coarse"]) != (scan.fine.name, scan.coarse.name)):
                    raise ValueError(f"{name}: changed L1 or registered checkpoint identity")
                path = cores / (name + ".npz")
                if sha256(path) != case["sha256"]:
                    raise ValueError(f"{name}: changed native cache")
                with np.load(path, allow_pickle=False) as data:
                    native = data["native"]
                    positive = native & data["positive"]
                    subsets = [set(codes(mask, window)) for mask in
                               (native, positive, positive & data["close_time"], positive & data["weak"])]
                baseline = old_case["native"]
                recorded_counts = baseline["methods"]["candidate"]
                if (subsets[1] != set(baseline["positives"])
                        or [len(s) for s in subsets] != [recorded_counts[k] for k in
                            ("eligible", "reference", "close_time_reference", "weak_reference")]):
                    raise ValueError(f"{name}: cache disagrees with scored reference cells or counts")
                selected = _checked_groups(name, points, times, target, *subsets)
                if groups.keys() & selected.keys():
                    raise ValueError(f"{name}: duplicate native reference cells")
                groups.update(selected)
            positions[stamp] = _centroids(groups)
            lag = [abs(dt) for dt, _ in groups.values()]
            print(stamp, len(batch), "cores", len(groups), "positive cells",
                  sum(dt <= NEAR_SECONDS for dt in lag), f"within {NEAR_SECONDS}s",
                  f"max |lag| {max(lag):.3f}s" if lag else "", flush=True)
    if reviewed:
        raise ValueError("Scored daytime cores missing from the seasonal cache")
    return {"panels": {PANEL: positions}}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("root", "refs", "archive", "drop", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output exists: {args.output}")
    save(args.output, recover(args.root, args.refs, args.archive, args.drop))
