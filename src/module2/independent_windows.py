"""Register independent windows from VIIRS points and AGRI clocks before replay."""

from dataclasses import asdict
from datetime import datetime, timezone
from functools import lru_cache

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.spatial import cKDTree

from module1.observations import (FULL_SIZE, Scan, Window, clm_scan_key,
                                  nominal_geometry, read_line_midpoints)
from module1.reference import (GEOS_HEIGHT, NOMINAL_GRID_STEP_RAD, best_match,
                               nominal_geos_crs)
from module1.rule import Thresholds
from module2.regional_windows import region_mask

CORE = 128
HALO = 16
SIZE = CORE + 2 * HALO
MATCH_SECONDS = 450
SUBPOINT = "1050"


def _fits(row, col):
    return min(row, col) >= HALO and max(row, col) + CORE + HALO <= FULL_SIZE


def _matches(fire, scan, scans, clock):
    target = clock(scan)
    valid = target[np.isfinite(target)]
    if not valid.size:
        return fire.iloc[:0].assign(offset_s=np.nan)
    low, high = valid.min() - MATCH_SECONDS, valid.max() + MATCH_SECONDS
    start = fire.utc.searchsorted(low, side="left")
    stop = fire.utc.searchsorted(high, side="right")
    points = fire.iloc[start:stop]
    if points.empty:
        return points.assign(offset_s=np.nan)

    # A point within 450 s of the target may be closer to another line
    # clock up to 900 s from the target clock.
    nearby = [s for s in scans if s == scan or (s.start.timestamp() <= high + MATCH_SECONDS
              and s.nominal_end.timestamp() >= low - MATCH_SECONDS)]
    target_index = nearby.index(scan)
    clocks = np.stack([clock(s) for s in nearby])
    hits = [best_match(clocks[:, r], utc, MATCH_SECONDS)
            for r, utc in zip(points.r, points.utc)]
    offsets = [hit[1] if hit is not None and hit[0] == target_index else np.nan
               for hit in hits]
    return points.assign(offset_s=offsets).dropna(subset=["offset_s"])


def _panel(coords, scan, times, region, phase):
    lat, lon = np.moveaxis(coords, -1, 0)
    sza, vza, _ = nominal_geometry(coords, scan, times)
    return (region_mask(lat, lon, region)
            & np.isfinite(sza) & ((sza < 90) == (phase == "day"))
            & (vza < Thresholds().vza_limit))


def _control_core(anchors, matched, scan, times, region, phase):
    # ponytail: limit the search to nearby grid cells; skip when no matched
    # geometry is available within two grid steps.
    origins = {(row + dy * CORE, col + dx * CORE)
               for row, col in anchors
               for dy in range(-2, 3) for dx in range(-2, 3)
               if _fits(row + dy * CORE, col + dx * CORE)}
    grid_center = (FULL_SIZE - 1) / 2
    step = GEOS_HEIGHT * NOMINAL_GRID_STEP_RAD
    transformer = Transformer.from_crs(nominal_geos_crs(scan.subpoint), 4326, always_xy=True)

    def priority(origin):
        row, col = origin
        distance = min(abs(row - r) + abs(col - c) for r, c in anchors)
        return distance, row, col

    for row, col in sorted(origins - set(anchors), key=priority):
        if (matched.r.between(row - HALO, row + CORE + HALO - 1)
            & matched.c.between(col - HALO, col + CORE + HALO - 1)).any():
            continue
        rr, cc = row + CORE // 2, col + CORE // 2
        if not np.isfinite(times[row - HALO:row + CORE + HALO]).all():
            continue
        lon, lat = transformer.transform((cc - grid_center) * step, (grid_center - rr) * step)
        if _panel(np.array([[[lat, lon]]]), scan, times[[rr]], region, phase)[0, 0]:
            return row, col
    return None


def select_windows(fire, scans: list[Scan], masks, products, stamps, region, phase, *, limit=3) -> list[dict]:
    """Return up to limit reference windows and one background control per UTC stamp.

    Points must use the nominal 105.0 E 2 km grid from native_sampling.catalog.
    CLM/FHS mappings supply identity only. Missing triplets and stamps without
    eligible reference cells are skipped. Control geometry is checked at its
    center and reference emptiness across the whole expanded window. Missing
    controls are omitted. The weak estimate uses the nearest record's point FRP
    (0 < FRP < 10 MW), since the input need not contain platform identifiers.
    """
    if phase not in ("day", "night") or region not in ("north", "se_asia") or limit < 1:
        raise ValueError("Expected a supported region, phase and positive window limit")
    starts = {datetime.strptime(s, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc) for s in stamps}
    scans = sorted((s for s in scans if s.subpoint == SUBPOINT), key=lambda s: s.start)
    if len({s.start for s in scans}) != len(scans):
        raise ValueError("Ambiguous nominal scan start on the 105.0 E grid")
    fire = fire.sort_values(["utc", "latitude", "longitude", "frp"], kind="stable")
    out = []

    @lru_cache(maxsize=8)
    def clock(scan):
        return read_line_midpoints(scan, Window(0, 0, FULL_SIZE, FULL_SIZE))

    for scan in scans:
        key = clm_scan_key(scan)
        if scan.start not in starts or key not in masks or key not in products:
            continue
        times = clock(scan)
        matched = _matches(fire, scan, scans, clock)
        if matched.empty:
            continue
        coords = matched[["latitude", "longitude"]].to_numpy()[:, None, :]
        panel = _panel(coords, scan, times[matched.r.to_numpy()], region, phase)[:, 0]
        eligible = matched.loc[panel]
        order = np.argsort(eligible.offset_s.abs().to_numpy(), kind="stable")
        nearest = eligible.iloc[order].drop_duplicates(["r", "c"])
        groups = nearest.groupby([(nearest.r // CORE) * CORE, (nearest.c // CORE) * CORE])
        ranked = groups.size().sort_values(ascending=False, kind="stable")
        anchors = []

        def case(row, col, count, weak, control):
            return {
                "window": asdict(Window(row - HALO, col - HALO, SIZE, SIZE)),
                "core": asdict(Window(row, col, CORE, CORE)),
                "region": region, "phase": phase, "scan_utc": scan.start.isoformat(),
                "fine": scan.fine.name, "coarse": scan.coarse.name,
                "clm": masks[key].name, "fhs": products[key].name,
                "catalog_cells_pre_screen": int(count),
                "weak_catalog_cells_pre_screen": int(weak), "control": control,
            }

        for (row, col), count in ranked.items():
            row, col = int(row), int(col)
            if not _fits(row, col):
                continue
            anchors.append((row, col))
            frp = groups.get_group((row, col)).frp
            out.append(case(row, col, count, ((frp > 0) & (frp < 10)).sum(), False))
            if len(anchors) >= limit:
                break
        if anchors:
            control = _control_core(anchors, matched, scan, times, region, phase)
            if control is not None:
                out.append(case(*control, 0, 0, True))
    return out


def validate_isolation(cases, excluded_months, *, proposed_points=None, prior_points=None,
                       radius_cells=1) -> None:
    """Reject excluded UTC months and near repeats against optional prior point rows.

    Pass the matched points for the new and previous splits, with r and c on the
    same nominal grid. The distance is Euclidean 2 km cell units. Callers must
    supply the actual split point sets to check spatial independence.
    """
    months = {case["scan_utc"][:7] for case in cases} & set(excluded_months)
    if months:
        raise ValueError(f"Excluded UTC month present: {', '.join(sorted(months))}")
    if (proposed_points is None) != (prior_points is None):
        raise ValueError("Provide both proposed_points and prior_points")
    if radius_cells < 0:
        raise ValueError("radius_cells must be nonnegative")
    if proposed_points is None or proposed_points.empty or prior_points.empty:
        return
    tree = cKDTree(prior_points[["r", "c"]].drop_duplicates().to_numpy())
    distance, _ = tree.query(proposed_points[["r", "c"]].drop_duplicates().to_numpy())
    if (distance <= radius_cells).any():
        raise ValueError("Spatial near-repeat across the proposed and prior point sets")
