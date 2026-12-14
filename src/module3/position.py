"""Recover continuous VIIRS positions on the scored March daytime cores."""

from __future__ import annotations

from argparse import ArgumentParser
from collections import defaultdict
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from pyproj import Geod, Transformer
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching

from module1.observations import FULL_SIZE, Window, read_line_midpoints
from module1.reference import GEOS_HEIGHT, NOMINAL_GRID_STEP_RAD, nominal_geos_crs, project_grid


Centroid = tuple[float, float, bool, bool]
PANELS = ("S-NPP_day", "NOAA-20_day")
NEAR_SECONDS = 300
BOUNDARY_OFFSET = .35
MATCH_SECONDS = 450


def _centroids(groups):
    if not groups:
        return {}
    lon, lat = np.array([point for _, members in groups.values() for point in members]).T
    projected = np.stack(project_grid(lon, lat, "1050"), axis=1)
    inverse = Transformer.from_crs(nominal_geos_crs("1050"), 4326, always_xy=True)
    center = (FULL_SIZE - 1) / 2
    step = GEOS_HEIGHT * NOMINAL_GRID_STEP_RAD
    centroids = {}
    start = 0
    for code, (offset, members) in groups.items():
        stop = start + len(members)
        row, col = divmod(code, FULL_SIZE)
        delta = projected[start:stop] - (row, col)
        if not np.isfinite(delta).all() or np.any(np.abs(delta) > .500001):
            raise ValueError(f"VIIRS projection inconsistent with scored cell {code}")
        power = list(members.values())
        dy, dx = np.average(delta, axis=0, weights=power if sum(power) else None)
        x, y = (col + dx - center) * step, (center - row - dy) * step
        longitude, latitude = inverse.transform(x, y)
        centroids[code] = (latitude, longitude, len(members) == 1 and abs(offset) <= NEAR_SECONDS,
                           bool(max(abs(dy), abs(dx)) >= BOUNDARY_OFFSET))
        start = stop
    return centroids


def references(root: Path, refs: Path, archive: Path, drop: Path) -> dict[tuple[str, str], dict[int, Centroid]]:
    """Return native-scored cells keyed by panel and scan, including zero-positive scans."""
    from module1.event_geometry_audit import matched_group
    from module1.reference import load_points
    from module1.rule import parse_utc
    from module1.viirs_clear_support import sha256
    from module2 import polar_transfer, ranking_replay, seasonal_benchmark
    from module2.fhs_replay import verified_catalog

    read = ranking_replay.read
    inventory = refs / "march_transfer_inventory.json"
    primary, alternate = (refs / name for name in ("march_transfer_windows.json", "noaa20_march_windows.json"))
    snpp, n20 = (refs / name for name in ("firms_202403_targets.json", "firms_noaa20_2024.json"))
    first, second = read(primary)["sources"]["day"], read(alternate)["sources"]
    if (first["inventory"] != sha256(inventory) or first["firms"] != sha256(snpp)
            or second["parent"] != sha256(primary) or second["registry"] != sha256(n20)):
        raise ValueError("Changed March input manifests")

    cases = defaultdict(list)
    plans = dict(zip(PANELS, (primary, alternate), strict=True))
    for key, plan in plans.items():
        folder = "march" if key == "S-NPP_day" else "noaa20"
        if read(root / "daylight" / folder / "audit.json")["plan_sha256"] != sha256(plan):
            raise ValueError(f"Different scored plan for {key}")
    for key, case, _, _ in ranking_replay.checkpoints(root):
        if key in PANELS:
            stamp = case["scan_utc"]
            if not "2024-03-19" <= stamp[:10] <= "2024-03-28":
                raise ValueError(f"Outside the scored March panel: {stamp}")
            cases[key, stamp].append(case)
    if any(sum(len(c) for (panel, _), c in cases.items() if panel == key) != 80 for key in PANELS):
        raise ValueError("Expected 80 scored March daytime cores per panel")

    scans = sorted(seasonal_benchmark.frozen_archive(SimpleNamespace(
        inventory=inventory, archive=archive, drop=drop, verify_bytes=False))[2], key=lambda s: s.start)
    by_stamp = {s.start.isoformat(): s for s in scans}
    disk = Window(0, 0, FULL_SIZE, FULL_SIZE)
    paths = {"S-NPP_day": [p for p in verified_catalog(read(snpp)["tables"]) if p.name.startswith("viirs-snpp_")],
             "NOAA-20_day": polar_transfer.verified_files(n20, None)}
    dates = parse_utc("2024-03-19T00:00:00Z"), parse_utc("2024-03-29T00:00:00Z")

    @cache
    def clock(scan):
        return read_line_midpoints(scan, disk)

    def recover(key, stamp, batch, points):
        scan = by_stamp[stamp]
        if any((c["fine"], c["coarse"]) != (scan.fine.name, scan.coarse.name) for c in batch):
            raise ValueError(f"Different L1 files at {stamp}")
        target_clock = clock(scan)
        low = np.nanmin(target_clock) - 2 * MATCH_SECONDS
        high = np.nanmax(target_clock) + 2 * MATCH_SECONDS
        nearby = [s for s in scans if s.subpoint == scan.subpoint
                  and s.start.timestamp() <= high and s.nominal_end.timestamp() >= low]
        times = np.stack([clock(s) for s in nearby])
        target = nearby.index(scan)
        codes = [code for c in batch for code in c["native"]["positives"]]
        if len(set(codes)) != len(codes):
            raise ValueError(f"Duplicate native reference cells at {stamp}")
        groups = {}
        for code in codes:
            group = matched_group(points.get(code, []), times[:, code // FULL_SIZE], target)
            if group is None:
                raise ValueError(f"Missing VIIRS reference for {key} at {stamp}, cell {code}")
            groups[code] = group
        for c in batch:
            for domain, method in (("native", "optical"), ("common", "fhs")):
                section = c[domain]
                expected = section["methods"][method]
                selected = [groups[code] for code in section["positives"]]
                observed = (len(selected), sum(abs(offset) <= NEAR_SECONDS for offset, _ in selected),
                            sum(0 < sum(members.values()) < 10 for _, members in selected))
                if observed != tuple(expected[k] for k in ("reference", "close_time_reference", "weak_reference")):
                    raise ValueError(f"Changed {domain} reference, time or FRP counts for {key} at {stamp}")
        return _centroids(groups)

    positions = {}
    for key, files in paths.items():
        needed = {code for (panel, _), batch in cases.items() if panel == key
                  for c in batch for code in c["native"]["positives"]}
        by_cell = defaultdict(list)
        for point in load_points(files, disk, "1050", *dates, "nominal-high", 0):
            code = point.row * FULL_SIZE + point.col
            if code in needed:
                by_cell[code].append(point)
        for (panel, stamp), batch in cases.items():
            if panel == key:
                positions[key, stamp] = recover(key, stamp, batch, by_cell)
    return positions


def match(centroids: dict[int, Centroid], alerts: dict[int, tuple[float, float]]) -> dict[int, float]:
    """Return WGS84 distance in km for maximal one-to-one matches in a one-cell neighborhood."""
    edges = []
    for alert in sorted(alerts):
        row, col = divmod(alert, FULL_SIZE)
        for y in range(max(0, row - 1), min(FULL_SIZE, row + 2)):
            for x in range(max(0, col - 1), min(FULL_SIZE, col + 2)):
                reference = y * FULL_SIZE + x
                if reference in centroids:
                    edges.append((reference, alert))
    if not edges:
        return {}
    refs, alarms = (sorted(set(codes)) for codes in zip(*edges, strict=True))
    r_index = {code: i for i, code in enumerate(refs)}
    a_index = {code: i for i, code in enumerate(alarms)}
    rows = [r_index[r] for r, _ in edges]
    cols = [a_index[a] for _, a in edges]
    lat, lon = np.array([centroids[r][:2] for r, _ in edges]).T
    alat, alon = np.array([alerts[a] for _, a in edges]).T
    km = np.asarray(Geod(ellps="WGS84").inv(lon, lat, alon, alat)[2]) / 1000
    if not np.isfinite(km).all():
        raise ValueError("Continuous positions must provide valid geodetic coordinates")
    size = len(refs)
    # An extra real edge must save more than any possible change in the total real-edge costs.
    cost = km + 1
    unmatched = (min(size, len(alarms)) + 1) * cost.max()
    graph = coo_matrix((np.r_[cost, np.full(size, unmatched)],
                        (rows + list(range(size)), cols + list(range(len(alarms), len(alarms) + size)))),
                       shape=(size, len(alarms) + size)).tocsr()
    chosen_r, chosen_a = min_weight_full_bipartite_matching(graph)
    distances = dict(zip(edges, km, strict=True))
    return {refs[r]: float(distances[refs[r], alarms[a]])
            for r, a in zip(chosen_r, chosen_a, strict=True) if a < len(alarms)}


if __name__ == "__main__":
    from module1.native_validation import save

    parser = ArgumentParser(description=__doc__)
    for name in ("root", "refs", "archive", "drop", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output exists: {args.output}")
    positions = references(args.root, args.refs, args.archive, args.drop)
    panels = {key: {stamp: points for (panel, stamp), points in positions.items() if panel == key} for key in PANELS}
    save(args.output, dict(panels=panels))
    for key, scans in panels.items():
        print(key, len(scans), "scans", sum(map(len, scans.values())), "native VIIRS cells")
