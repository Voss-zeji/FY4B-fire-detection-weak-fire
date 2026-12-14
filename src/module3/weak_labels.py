"""Recover continuous VIIRS FRP on the 80 scored seasonal daytime and nighttime cores."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from datetime import timedelta
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from module1.daylight_calibration import codes
from module1.event_geometry_audit import power_bin
from module1.native_validation import save
from module1.night_calibration import seasonal_stage
from module1.observations import FULL_SIZE, Window, read_line_midpoints
from module1.reference import load_points
from module1.rule import parse_utc
from module1.viirs_clear_support import sha256
from module2.diagnostic_samples import reviewed_cases
from module2.fhs_inventory import COUNTRIES
from module2.ranking_replay import read
from module2.seasonal_benchmark import frozen_archive

from .inputs import roster
from .position import MATCH_SECONDS, NEAR_SECONDS
from .seasonal_positions import CORE_COUNTS, MONTHS, _checked_groups
from .strata import POWER_BINS


def _core_labels(case, arrays, points, times, target, previous):
    name, region, window = (case[k] for k in ("name", "region", "window"))
    native, common = arrays["native"], arrays["common"]
    if np.any(common & ~native):
        raise ValueError(f"{name}: FHS domain extends outside native support")
    for domain, section in ((native, "native"), (common, "common")):
        positive = domain & arrays["positive"]
        layers = (domain, positive, *(positive & arrays[k] for k in ("close_time", "weak", "edge")))
        owned, eligible, close, weak, edge = (set(codes(mask, window)) for mask in layers)
        old = previous[section]
        counts = old["methods"]["candidate" if section == "native" else "fhs"]
        metrics = ("eligible", "reference", "close_time_reference", "weak_reference", "edge_reference")
        if eligible != set(old["positives"]) or tuple(map(len, (owned, eligible, close, weak, edge))) != tuple(
                counts[k] for k in metrics):
            raise ValueError(f"{name}: changed scored {section} support")
        if section == "native":
            groups = _checked_groups(name, points, times, target, owned, eligible, close, weak)
            labels = {}
            for code, (offset, members) in sorted(groups.items()):
                frp = sum(members.values())
                labels[code] = dict(frp_mw=frp if frp > 0 else None, frp_bin=POWER_BINS[power_bin(frp)],
                                    offset_s=offset, cloud_edge=code in edge, region=region, common=False)
        else:
            for code in eligible:
                labels[code]["common"] = True
    return labels


def recover(root, refs, archive, drop):
    local = root / "local_evidence"
    folder = local / "seasonal"
    index_path = root.parent / "module3/data/cores/season.json"
    plan, inventory = local / "windows.json", local / "inventory.json"
    targets = refs / "firms_202403_targets.json"
    inputs = {p.name: sha256(p) for p in (plan, inventory, targets, index_path, folder / "audit.json", Path(__file__))}
    index = read(index_path)
    source = read(plan)["sources"]
    if (any(index["inputs"][p.name] != inputs[p.name] for p in (plan, inventory))
            or source["inventory"] != inputs[inventory.name] or source["firms"] != inputs[targets.name]):
        raise ValueError("Changed seasonal plan, L1 inventory, or FIRMS manifest")
    tables = {Path(t["path"]): t for t in read(targets)["tables"] if "viirs-snpp_" in t["url"]}
    if ({p.name for p in tables} != {f"viirs-snpp_2024_{c}.csv" for c in COUNTRIES}
            or any(p.stat().st_size != t["bytes"] or sha256(p) != t["sha256"] for p, t in tables.items())):
        raise ValueError("Missing or changed S-NPP FIRMS country tables")

    phases = ("night", "day")
    counts = {(f"season_{phase}", month, stage): n for phase in phases for month in MONTHS
              for stage, n in CORE_COUNTS.items()}
    cases = index["cases"]
    if (Counter((c["key"], c["scan_utc"][:7], c["stage"]) for c in cases) != counts
            or any(c["stage"] != seasonal_stage(c["scan_utc"]) for c in cases)):
        raise ValueError("Expected the 80 scored April and July cores in their registered splits")

    def identity(c):
        return c["phase"], c["scan_utc"], Window(**c["window"])

    reviewed = {identity(c): i for phase in phases for i, c, _ in reviewed_cases(folder, plan, phase)}
    scans = sorted(frozen_archive(SimpleNamespace(inventory=inventory, archive=archive, drop=drop,
                                                 verify_bytes=False))[2], key=lambda scan: scan.start)
    by_stamp = {scan.start.isoformat(): scan for scan in scans}
    disk = Window(0, 0, FULL_SIZE, FULL_SIZE)
    clocks = cache(lambda scan: read_line_midpoints(scan, disk))

    @cache
    def times_for(stamp):
        scan = by_stamp[stamp]
        clock = clocks(scan)
        low = np.nanmin(clock) - 2 * MATCH_SECONDS
        high = np.nanmax(clock) + 2 * MATCH_SECONDS
        nearby = [s for s in scans if s.subpoint == scan.subpoint and s.start.timestamp() <= high
                  and s.nominal_end.timestamp() >= low]
        return np.stack([clocks(s) for s in nearby]), nearby.index(scan)

    @cache
    def refs_for(month):
        stamps = [c["scan_utc"] for c in cases if c["scan_utc"].startswith(month)]
        start, end = map(parse_utc, (min(stamps), max(stamps)))
        points = defaultdict(list)
        for point in load_points(list(tables), disk, "1050", start, end + timedelta(minutes=15), "nominal-high", 0):
            points[point.row * FULL_SIZE + point.col].append(point)
        return points

    panels = {}
    support = defaultdict(Counter)
    for case, arrays in roster(root, refs, "season"):
        key, stamp, name = (case[k] for k in ("key", "scan_utc", "name"))
        month = stamp[:7]
        scan = by_stamp[stamp]
        i = reviewed.pop(identity(case))
        old = read(folder / "data" / f"{i:03d}.json")
        if (key != "season_" + case["phase"] or old["plan"] != inputs[plan.name] or scan.subpoint != "1050"
                or (case["fine"], case["coarse"]) != (scan.fine.name, scan.coarse.name)
                or any(old["case"][k] != case[k] for k in ("core", "region", "fine", "coarse"))):
            raise ValueError(f"{name}: changed registered target or checkpoint")
        labels = _core_labels(case, arrays, refs_for(month), *times_for(stamp), old["case"])
        saved = panels.setdefault(key, {}).setdefault(stamp, {})
        if saved.keys() & labels.keys():
            raise ValueError(f"{name}: duplicate scored reference cells")
        saved.update(labels)
        group = support[key, month, case["stage"]]
        group["cores"] += 1
        for label in labels.values():
            group.update(["native", "native:" + label["frp_bin"]])
            group["near"] += abs(label["offset_s"]) <= NEAR_SECONDS
            if label["common"]:
                group.update(["common", "common:" + label["frp_bin"]])
                group["common_near"] += abs(label["offset_s"]) <= NEAR_SECONDS
    if reviewed:
        raise ValueError("Scored checkpoints missing from seasonal core index")
    return {"panels": panels, "inputs": inputs}, support


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("root", "refs", "archive", "drop"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    output = args.root.parent / "module3/data/weak_labels.json"
    if output.exists():
        raise FileExistsError(output)
    data, support = recover(**vars(args))
    save(output, data)
    bins = tuple(POWER_BINS.values())
    for (panel, month, stage), group in support.items():
        print(panel, month, stage, "cores", group["cores"], "native", group["native"],
              [group["native:" + label] for label in bins], "near", group["near"], "common", group["common"],
              [group["common:" + label] for label in bins], "near", group["common_near"], flush=True)
    print(output, sha256(output), flush=True)


if __name__ == "__main__":
    main()
