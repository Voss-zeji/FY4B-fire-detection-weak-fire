"""Select nighttime panels using VIIRS fire points, then compare fixed FY-4B candidates."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timedelta, timezone
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .compare import budget_threshold, one_cell_hits
from .observations import FULL_SIZE, Scan, Window, index_scans, nominal_geometry, read_line_midpoints
from .radiance_evidence import radiance_evidence
from .reference import project_grid
from .rule import (NIGHT_ADAPTIVE_VZA_DEG, Decision, Thresholds, interior, parse_utc,
                   read_diurnal_profile, replay, score_fields, vza_routed_night_margin)
from .viirs_clear_support import sha256


FIRST_DAY = "2026-03-01"
LAST_DAY = "2026-03-07"
TILE = 180
PAD = 16
MATCH_S = 300
RATE = 1300
FRP_GROUPS = ("<10", "10-<30", ">=30", "missing")
EARLIER_DEVELOPMENT_TARGETS = {"2026-03-01T00:15:00+00:00", "2026-03-02T06:15:00+00:00"}


def catalog_prefix(path: Path) -> tuple[list[str], list[dict[str, str]], str]:
    """Read the sorted March 1–7 prefix; stop at the first later date."""
    digest = hashlib.sha256()
    points = []
    with path.open("rb") as source:
        header = source.readline()
        fields, = csv.reader([header.decode("utf-8-sig")])
        if not set(("acq_date", "acq_time", "latitude", "longitude", "daynight",
                    "frp", "confidence", "type")) <= set(fields):
            raise ValueError(f"FIRMS columns are missing: {path}")
        digest.update(header)
        previous = FIRST_DAY
        for line in source:
            values, = csv.reader([line.decode("ascii")])
            row = dict(zip(fields, values, strict=True))
            day = row["acq_date"]
            if day < previous:
                raise ValueError(f"FIRMS prefix must be chronological: {path}")
            if day > LAST_DAY:
                break
            previous = day
            digest.update(line)
            if row["daynight"] == "N" and row["type"] == "0" and row["confidence"].lower() in {"n", "h"}:
                points.append(row)
    return fields, points, digest.hexdigest()


def select_panels(points: list[dict[str, str]], scans: dict[int, Scan]) -> list[dict]:
    anchors = [r for r in points if np.isfinite(float(r["frp"])) and float(r["frp"]) >= 10]
    lat = np.array([float(r["latitude"]) for r in anchors])
    lon = np.array([float(r["longitude"]) for r in anchors])
    rows, cols = project_grid(lon, lat, "1050")
    coords = np.column_stack((lat, lon))
    clock_window = Window(0, 0, FULL_SIZE, FULL_SIZE)

    @lru_cache(maxsize=None)
    def clock(stamp: int) -> np.ndarray:
        return read_line_midpoints(scans[stamp], clock_window)

    panels: dict[tuple[int, int, int, str], dict[tuple[int, int], float]] = defaultdict(dict)
    step = TILE - 2 * PAD
    for record, y, x, loc in zip(anchors, rows, cols, coords, strict=True):
        if not (PAD <= y < FULL_SIZE-PAD and PAD <= x < FULL_SIZE-PAD):
            continue
        row, col = int(np.floor(y+.5)), int(np.floor(x+.5))
        time = datetime.strptime(record["acq_date"] + record["acq_time"].zfill(4),
                                 "%Y-%m-%d%H%M").replace(tzinfo=timezone.utc)
        seconds = int(time.timestamp()) + 30
        nominal = seconds // 900 * 900
        choices = []
        for stamp in range(nominal-1800, nominal+901, 900):
            if stamp in scans:
                observed = clock(stamp)[row]
                if np.isfinite(observed):
                    choices.append((abs(observed-seconds), stamp, observed))
        if not choices:
            continue
        lag, stamp, observed = min(choices)
        if lag > MATCH_S:
            continue
        sza, vza, _ = nominal_geometry(loc.reshape(1, 1, 2), scans[stamp], np.array([observed]))
        angle = float(vza[0, 0])
        if sza[0, 0] < 95 or not np.isfinite(angle) or angle >= Thresholds().vza_limit:
            continue
        r0, c0 = row // step * step-PAD, col // step * step-PAD
        if min(r0, c0) < 0 or max(r0+TILE, c0+TILE) > FULL_SIZE:
            continue
        group = "lt45" if angle < NIGHT_ADAPTIVE_VZA_DEG else "ge45"
        locations = panels[(stamp, r0, c0, group)]
        cell = (row, col)
        locations[cell] = max(locations.get(cell, 0), float(record["frp"]))

    selected = []
    days: dict[str, set] = defaultdict(set)
    rank = sorted(panels, key=lambda k: (-sum(f >= 30 for f in panels[k].values()), -len(panels[k]), k))
    for stamp, row, col, group in rank:
        if scans[stamp].start.isoformat() in EARLIER_DEVELOPMENT_TARGETS:
            continue
        day = scans[stamp].start.date()
        if day.isoformat() < FIRST_DAY or len(days[group]) == 4 or day in days[group]:
            continue
        if len(panels[(stamp, row, col, group)]) < 2:
            continue
        if any(abs(row-r["window"][0]) < TILE and abs(col-r["window"][1]) < TILE for r in selected):
            continue
        days[group].add(day)
        powers = panels[(stamp, row, col, group)]
        selected.append({"scan_utc": scans[stamp].start.isoformat(), "selection_vza_band": group,
                         "window": [row, col, TILE, TILE], "anchor_cells_ge10": len(powers),
                         "anchor_cells_ge30": sum(f >= 30 for f in powers.values())})
    return selected


def evaluate(decision: Decision, refs: list[dict], window: Window, peak: float, adaptive: float,
             conditional_high_vza: dict[str, tuple[str, float]] | None = None) -> dict:
    f = decision.features
    valid = f.eligible & interior(decision.space.shape) & (f.sza >= 90)
    valid[:PAD] = valid[-PAD:] = False
    valid[:, :PAD] = valid[:, -PAD:] = False
    scores = score_fields(decision, Thresholds())
    radiance_evidence([decision], [scores])
    grid = np.zeros_like(valid)
    frp_masks = {group: np.zeros_like(valid) for group in FRP_GROUPS}
    n_matched = 0
    n_night = 0
    for ref in refs:
        row, col = int(ref["row_2km"])-window.row, int(ref["col_2km"])-window.col
        if abs(float(ref["agri_line_offset_s"])) > MATCH_S or not (
                PAD <= row < window.height-PAD and PAD <= col < window.width-PAD):
            continue
        n_matched += 1
        n_night += int(f.sza[row, col] >= 90)
        if not valid[row, col]:
            continue
        grid[row, col] = True
        group = str(ref["same_platform_minute_frp_group"])
        if group in frp_masks:
            frp_masks[group][row, col] = True

    strata = {**frp_masks, "lt45": grid & (f.vza < NIGHT_ADAPTIVE_VZA_DEG),
              "ge45": grid & (f.vza >= NIGHT_ADAPTIVE_VZA_DEG),
              "history_ge3_days": grid & (decision.days >= 3),
              "history_lt3_days": grid & (decision.days < 3)}
    methods = {"rule": (scores["rule_margin"], 0.), "peak": (scores["diurnal_peak"], peak),
               "adaptive": (scores["radiance_adaptive"], adaptive)}
    routed = vza_routed_night_margin(f.vza, scores["diurnal_peak"], scores["radiance_adaptive"], peak, adaptive)
    budget = int(valid.sum() * RATE / 1_000_000)
    variants = {"locked_vza_route": valid & (routed > 0)}
    for name, (field, cutoff) in methods.items():
        variants[f"locked_{name}"] = valid & (field > cutoff)
        if budget and np.isfinite(field[valid]).any():
            cutoff = budget_threshold(field[valid], budget)
        else:
            cutoff = np.inf
        variants[f"budget_{name}"] = valid & (field > cutoff)
    def counts(alarms: np.ndarray, references: np.ndarray) -> dict:
        return {"alarms": int(alarms.sum()), "exact": int((alarms & references).sum()),
                "near_one_to_one": one_cell_hits(np.argwhere(references), np.argwhere(alarms)),
                "exact_by_group": {group: int((alarms & mask).sum()) for group, mask in strata.items()}}

    result = {"matched_cells_before_screening": n_matched, "night_matched_cells_before_screening": n_night,
              "eligible_night_cells": int(valid.sum()), "positive_cells": int(grid.sum()),
              "positive_by_group": {k: int(v.sum()) for k, v in strata.items()},
              "budget": budget, "methods": {k: counts(v, grid) for k, v in variants.items()}}
    if conditional_high_vza is not None:
        high = valid & (f.vza >= NIGHT_ADAPTIVE_VZA_DEG)
        references = grid & high
        conditional = {name: counts(high & (methods[method][0] > cutoff), references)
                       for name, (method, cutoff) in conditional_high_vza.items()}
        result["conditional_high_vza"] = {"eligible_night_cells": int(high.sum()),
                                          "positive_cells": int(references.sum()), "methods": conditional}
    return result


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path, required=True)
    cli.add_argument("--points", type=Path, nargs="+", required=True)
    cli.add_argument("--selection", type=Path, required=True)
    cli.add_argument("--profile", type=Path)
    cli.add_argument("--adaptive-report", type=Path)
    cli.add_argument("--conditional-calibration", type=Path,
                     help="Apply the March 10 conditional high-angle cutoffs in an additional diagnostic")
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    if args.output is not None and (args.output.exists() or args.profile is None or args.adaptive_report is None):
        cli.error("A replay needs a new output path and the two locked profiles")
    inventory = {int(s.start.timestamp()):s for s in index_scans(args.archive)
                 if s.subpoint == "1050" and FIRST_DAY <= s.start.date().isoformat() <= LAST_DAY}
    catalogs = [catalog_prefix(path) for path in args.points]
    receipts = {str(path): catalog[2] for path, catalog in zip(args.points, catalogs, strict=True)}
    if args.output is None:
        panels = select_panels([row for _, values, _ in catalogs for row in values], inventory)
        with args.selection.open("x", encoding="utf-8") as stream:
            json.dump({"dates": [FIRST_DAY, LAST_DAY], "source_prefix_sha256": receipts, "cases": panels,
                       "excluded_prior_targets": sorted(EARLIER_DEVELOPMENT_TARGETS),
                       "selection_source_sha256": sha256(Path(__file__))}, stream, indent=2)
            stream.write("\n")
        print(json.dumps(panels))
        return

    selection = json.loads(args.selection.read_bytes())
    if selection["source_prefix_sha256"] != receipts or selection["dates"] != [FIRST_DAY, LAST_DAY]:
        raise ValueError("FIRMS selection does not match the expected non-sealed prefix")
    (day, peak), profile_hash = read_diurnal_profile(args.profile)
    adaptive = float(json.loads(args.adaptive_report.read_bytes())["methods"]["radiance_adaptive"]["develop"]["threshold"])
    conditional_high_vza = None
    if args.conditional_calibration is not None:
        calibration = json.loads(args.conditional_calibration.read_bytes())
        if (calibration["admitted_as_formal_negatives"] or calibration["detector_window_size"] != TILE
                or calibration["diurnal_profile_sha256"] != profile_hash
                or calibration["locked_cutoffs"] != {"peak": peak, "adaptive": adaptive}):
            raise ValueError("The conditional calibration does not match this replay")
        conditional_high_vza = {}
        for item in calibration["vza_ge45"]:
            if item["fit_on"] == "2026-03-10":
                cutoff = item["cutoff"] if item["cutoff"] is not None else np.inf
                conditional_high_vza[f"{item['method']}_{item['rate_per_million']}ppm"] = (item["method"], cutoff)
                conditional_high_vza[f"{item['method']}_locked"] = (item["method"], calibration["locked_cutoffs"][item["method"]])
        if len(conditional_high_vza) != 6:
            raise ValueError("Expected two conditional workpoints and the locked cutoff per method")
    rows = []
    with TemporaryDirectory(prefix="fy4b-night-strength-") as directory:
        scratch = Path(directory)
        point_paths = []
        for i, (fields, points, _) in enumerate(catalogs):
            path = scratch/f"viirs_night_march1_7_{i}.csv"
            with path.open("x", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(output, fieldnames=fields)
                writer.writeheader()
                writer.writerows(points)
            point_paths.append(path)
        for i, panel in enumerate(selection["cases"]):
            if conditional_high_vza is not None and panel["selection_vza_band"] != "ge45":
                continue
            start = parse_utc(panel["scan_utc"])
            if int(start.timestamp()) not in inventory or start.isoformat() in EARLIER_DEVELOPMENT_TARGETS:
                raise ValueError("Selected scan was not in the non-sealed inventory")
            window = Window(*panel["window"])
            record = dict(panel)

            def observe(ds: list[Decision], refs: list[dict]) -> None:
                record.update(evaluate(ds[0], refs, window, peak, adaptive, conditional_high_vza))

            print("Night strength:", panel, flush=True)
            data = replay(args.archive, scratch/f"case_{i}", window, start, start+timedelta(minutes=1),
                          point_paths=point_paths, confidence="nominal-high", diagnostic=True, landcover=None,
                          cloud_dir=None, history_days=10, score_observer=observe, diurnal_cutoffs=(day, adaptive),
                          diurnal_night_method="radiance_adaptive")
            record["replay_source_sha256"] = data["source_sha256"]
            rows.append(record)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump({"selection_sha256": sha256(args.selection), "profiles": {"diurnal": profile_hash,
                   "adaptive": sha256(args.adaptive_report)}, "night_cutoffs": {"peak": peak, "adaptive": adaptive},
                   "entry_source_sha256": sha256(Path(__file__)), "pairs": rows,
                   "conditional_calibration_sha256": sha256(args.conditional_calibration) if args.conditional_calibration else None,
                   "quality": "FY-4B C13 cloud proxy; fire point centers; independent negative labels unavailable"},
                  stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
