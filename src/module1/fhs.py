"""Compare the FY-4B official full-disk FHS product and the diurnal candidate."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import h5py
import numpy as np
from scipy.ndimage import binary_dilation

from .compare import budget_threshold, one_cell_hits
from .negative_support import weather_fire_exclusion
from .observations import (FULL_SIZE, Bool, Float, Scan, Tile, Window, index_clm, line_midpoints,
                           scan_line_time_span, scalar)
from .reference import load_points
from .rule import (NIGHT_ADAPTIVE_VZA_DEG, Decision, Thresholds, diurnal_score, file_identity,
                   interior, parse_utc, read_diurnal_profile, replay)


FHS_NAME = re.compile(r"FY4B-_AGRI--_N_DISK_(\d{4})E_L2-_FHS-_MULT_NOM_"
                      r"(\d{14})_(\d{14})_2000M_V\d+\.NC")
FHS_GOOD_PIXEL = 0  # FY-4B AGRI L2 FHS format V1.0.2, page 9.
BACKGROUND_CLASSES = ("clear_land", "hot_bare_land", "cloud_edge_clear", "persistent_industrial_source")
WEATHER_CELLS = "operational_catalog_absence_background_cells"


def read_verified_background(path: Path, window: Window) -> dict[tuple[datetime, str], np.ndarray]:
    """Read explicitly verified 0-labelled background records in the requested window."""
    fields = {"scan_utc", "subpoint", "row_2km", "col_2km", "label", "background_class"}
    by_scan: dict[tuple[datetime, str], np.ndarray] = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if not fields <= set(rows.fieldnames or ()):
            raise ValueError(f"Verified background CSV requires {sorted(fields)}")
        for row in rows:
            start, subpoint = parse_utc(row["scan_utc"]), row["subpoint"]
            y, x = int(row["row_2km"]), int(row["col_2km"])
            name = row["background_class"]
            if (not re.fullmatch(r"\d{4}", subpoint) or not (0 <= y < FULL_SIZE and 0 <= x < FULL_SIZE)
                    or row["label"] != "0" or name not in BACKGROUND_CLASSES):
                raise ValueError(f"Invalid verified background record at line {rows.line_num}: {path}")
            r, c = y-window.row, x-window.col
            if not (0 <= r < window.height and 0 <= c < window.width):
                continue
            key = (start, subpoint)
            if key not in by_scan:
                by_scan[key] = np.zeros((window.height, window.width), dtype="u1")
            grid = by_scan[key]
            if grid[r, c] != 0:
                raise ValueError(f"Duplicate verified background coordinate at line {rows.line_num}: {path}")
            grid[r, c] = BACKGROUND_CLASSES.index(name)+1
    return by_scan


def read_event_members(path: Path, window: Window) -> dict[tuple[datetime, str], dict[tuple[int, int], str]]:
    """Map pre-registered reference cells to independent fire-event IDs."""
    required = {"scan_utc", "subpoint", "row_2km", "col_2km", "event_id"}
    by_scan: dict[tuple[datetime, str], dict[tuple[int, int], str]] = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if not required <= set(rows.fieldnames or ()):
            raise ValueError(f"Event members CSV requires {sorted(required)}")
        for row in rows:
            scan = parse_utc(row["scan_utc"]), row["subpoint"]
            y, x = int(row["row_2km"]), int(row["col_2km"])
            event = row["event_id"].strip()
            if not (re.fullmatch(r"\d{4}", scan[1]) and 0 <= y < FULL_SIZE and 0 <= x < FULL_SIZE and event):
                raise ValueError(f"Invalid event member at line {rows.line_num}: {path}")
            r, c = y-window.row, x-window.col
            if not (0 <= r < window.height and 0 <= c < window.width):
                continue
            cells = by_scan.setdefault(scan, {})
            if (r, c) in cells:
                raise ValueError(f"Duplicate event member coordinate at line {rows.line_num}: {path}")
            cells[r, c] = event
    return by_scan


def paired_events(scans: list[dict], field: str = "event_hits") -> dict:
    events: dict[str, dict[str, bool]] = {}
    for scan in scans:
        for event, hits in scan.get(field, {}).items():
            pooled = events.setdefault(event, dict.fromkeys(hits, False))
            for method, hit in hits.items():
                pooled[method] |= hit
    pairs = Counter((hits["official_fhs"], hits["candidate"]) for hits in events.values())
    outcomes = {"both": pairs[True, True], "candidate_only": pairs[False, True],
                "fhs_only": pairs[True, False], "neither": pairs[False, False]}
    total = len(events)
    gain = outcomes["candidate_only"] - outcomes["fhs_only"]
    return {"evaluable_events": total, "paired_outcomes": outcomes,
            "additional_candidate_events": gain, "event_detection_difference": gain/total if total else None,
            "hits_by_event": events}


def weather_labels(paths: list[Path], window: Window, tile: Tile, eligible: Bool) -> Bool:
    clock = line_midpoints(tile.row_start, tile.row_end)
    span = scan_line_time_span([tile])
    if span is None:
        return np.zeros_like(eligible)
    points = load_points(paths, window, tile.scan.subpoint, *span, "all", fire_type=None)
    return eligible & np.isfinite(clock)[:, None] & ~weather_fire_exclusion(points, clock, eligible.shape)


def background_metrics(background: np.ndarray, common: Bool, reference: Bool,
                       algorithms: dict[str, Bool], day: Bool, vza: Float, *, weather: bool = False,
                       reference_buffer: Bool | None = None) -> dict:
    """Evaluate errors on shared background support."""
    if reference_buffer is None:
        reference_buffer = binary_dilation(reference, structure=np.ones((3, 3), dtype=bool))
    provided = background > 0
    shared = provided & common
    admitted = shared & ~reference_buffer
    classes = ("clear_land",) if weather else BACKGROUND_CLASSES
    domains = {"all": admitted}
    for category, name in enumerate(classes, start=1):
        domains[name] = admitted & (background == category)
    for phase, phase_mask in (("day", day), ("night", ~day)):
        for angle, angle_mask in (("vza_lt45", vza < NIGHT_ADAPTIVE_VZA_DEG),
                                 ("vza_ge45", vza >= NIGHT_ADAPTIVE_VZA_DEG)):
            name = f"{phase}_{angle}"
            domains[name] = admitted & phase_mask & angle_mask
            for category, label in enumerate(classes, start=1):
                domains[f"{name}_{label}"] = domains[name] & (background == category)

    totals = {}
    for group, support in domains.items():
        total = int(support.sum())
        false_positives = {name: int((support & values).sum()) for name, values in algorithms.items()}
        totals[group] = {(WEATHER_CELLS if weather else "verified_negative_cells"): total,
                         "methods": {name: {"false_positives": fp, "true_negatives": total-fp,
                                            "false_positive_rate": fp/total if total else None}
                                     for name, fp in false_positives.items()}}
    return {"provided_background_cells": int(provided.sum()),
            "excluded_outside_common_support": int((provided & ~common).sum()),
            "excluded_near_reference_fire": int((shared & reference_buffer).sum()), "groups": totals}


def pooled_background(results: list[dict], *, weather: bool = False) -> dict:
    denominator = WEATHER_CELLS if weather else "verified_negative_cells"
    panels = [scan["weather_background" if weather else "verified_background"] for scan in results]
    totals = {}
    for group, first in panels[0]["groups"].items():
        cells = [p["groups"][group] for p in panels]
        n = sum(c[denominator] for c in cells)
        methods = {}
        for key in first["methods"]:
            fp = sum(c["methods"][key]["false_positives"] for c in cells)
            methods[key] = {"false_positives": fp, "true_negatives": n-fp,
                            "false_positive_rate": fp/n if n else None}
        totals[group] = {denominator: n, "methods": methods}
    return totals


def read_fhs(path: Path, scan: Scan, window: Window) -> tuple[Bool, Bool]:
    """Return the documented fire mask and conservative valid fire/land support."""
    match = FHS_NAME.fullmatch(path.name)
    expected = (scan.subpoint, scan.start.strftime("%Y%m%d%H%M%S"),
                scan.nominal_end.strftime("%Y%m%d%H%M%S"))
    if match is None or match.groups() != expected:
        raise ValueError(f"FHS file does not match the scan, footprint or grid: {path}")
    with h5py.File(path) as source:
        fhs, dqf = source["FHS"], source["DQF"]
        if fhs.shape != (FULL_SIZE, FULL_SIZE) or fhs.shape != dqf.shape:
            raise ValueError(f"FHS/DQF do not use matching full-disk 2 km grids: {path}")
        if fhs.dtype.kind not in "iu" or dqf.dtype.kind not in "iu":
            raise ValueError(f"FHS/DQF must contain integer product codes: {path}")
        extent = source.get("geospatial_lat_lon_extent")
        if extent is not None and any(int(scalar(extent.attrs.get(name, value))) != value for name, value in (
            ("begin_line_number", 0), ("begin_pixel_number", 0),
            ("end_line_number", FULL_SIZE - 1), ("end_pixel_number", FULL_SIZE - 1),
        )):
            raise ValueError(f"Unexpected FHS grid bounds: {path}")
        subpoint = source.get("nominal_satellite_subpoint_lon")
        if subpoint is not None and abs(scalar(subpoint[()]) - int(scan.subpoint) / 10) > 0.05:
            raise ValueError(f"FHS subpoint differs from the radiance grid: {path}")
        pixels = window.slices()
        code = fhs[pixels]
        fire = code == 10
        support = (fire | (code == 100)) & (dqf[pixels] == FHS_GOOD_PIXEL)
        return fire, support


def compare_masks(official: Bool, official_valid: Bool, scores: Float, eligible: Bool,
                  reference: Bool, cutoff: Float, *,
                  background: tuple[np.ndarray, Bool, Float] | None = None, weather: bool = False,
                  event_members: dict[tuple[int, int], str] | None = None) -> dict[str, object]:
    """Compare a fixed product and candidate on their shared observation domain."""
    common = official_valid & eligible
    positives = reference & common
    product = official & common
    candidate = (scores > cutoff) & common
    product_count = int(product.sum())
    budget_cutoff = np.inf
    if product_count and np.isfinite(scores[common]).any():
        budget_cutoff = budget_threshold(scores[common], product_count)
    matched_workload = (scores > budget_cutoff) & common

    def metrics(alarms: Bool) -> dict[str, int]:
        return {"alerts": int(alarms.sum()), "same_cell_hits": int((positives & alarms).sum()),
                "one_to_one_neighborhood_hits": one_cell_hits(np.argwhere(positives), np.argwhere(alarms))}

    def event_hits(alarms: Bool) -> dict[str, dict[str, bool]]:
        hits_by_event: dict[str, dict[str, bool]] = {}
        for (r, c), event in (event_members or {}).items():
            if positives[r, c]:
                hits = hits_by_event.setdefault(event, {"official_fhs": False, "candidate": False})
                hits["official_fhs"] |= bool(product[r, c])
                hits["candidate"] |= bool(alarms[r, c])
        return hits_by_event

    result = {"fy4b_eligible_cells": int(eligible.sum()), "common_cells": int(common.sum()),
              "fy4b_eligible_reference_cells": int((eligible & reference).sum()),
              "common_reference_cells": int(positives.sum()),
              "official_fhs": metrics(product), "diurnal_locked": metrics(candidate),
              "diurnal_at_fhs_alert_budget": {**metrics(matched_workload),
                  "cutoff": float(budget_cutoff) if np.isfinite(budget_cutoff) else None},
              "official_and_locked_alert_overlap": int((product & candidate).sum())}
    if background is not None:
        labels, day, vza = background
        buffered = binary_dilation(reference, structure=np.ones((3, 3), dtype=bool))
        result["weather_background" if weather else "verified_background"] = background_metrics(labels, common, reference,
            {"official_fhs": product, "diurnal_locked": candidate, "diurnal_at_fhs_alert_budget": matched_workload},
            day, vza, weather=weather, reference_buffer=buffered)
        admitted = (labels > 0) & common & ~buffered
        result["diurnal_at_fhs_background_budget"] = None
        if admitted.any():
            budget = int((product & admitted).sum())
            margin = scores - cutoff
            finite = margin[admitted & np.isfinite(margin)]
            limit = np.inf
            if finite.size:
                limit = budget_threshold(finite, budget) if budget else float(finite.max())
            matched_background = (margin > limit) & common
            result["diurnal_at_fhs_background_budget"] = {
                **metrics(matched_background), "offset_from_locked_cutoff": limit if np.isfinite(limit) else None,
                "background_cells": int(admitted.sum()), "fhs_background_alerts": budget,
                "candidate_background_alerts": int((matched_background & admitted).sum()),
            }
            if event_members is not None:
                result["event_hits_at_fhs_background_budget"] = event_hits(matched_background)
    if event_members is not None:
        result["event_hits"] = event_hits(candidate)
    return result


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path, required=True)
    cli.add_argument("--fhs", nargs="+", type=Path, required=True)
    cli.add_argument("--points", nargs="+", type=Path, required=True)
    cli.add_argument("--confidence", choices=("high", "nominal-high"), default="high")
    cli.add_argument("--phase", choices=("day", "night"), help="Evaluate only one solar-geometry branch")
    cli.add_argument("--window", nargs=4, type=int, required=True)
    cli.add_argument("--profile", type=Path, required=True)
    cli.add_argument("--radiance-night-cutoff", type=float, help="Use the experimental adaptive radiance night score")
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--cloud-dir", type=Path)
    cli.add_argument("--landcover", type=Path)
    cli.add_argument("--event-members", type=Path, help="Pre-registered event membership by nominal scan and native cell")
    cli.add_argument("--history-cloud-proxy", action="store_true",
                     help="Use C13 for unavailable historical CLM, with official CLM required for every target")
    support = cli.add_mutually_exclusive_group()
    support.add_argument("--weather-background-points", nargs="+", type=Path,
                         help="VIIRS and MODIS FIRMS catalogs for operational clear-land background")
    support.add_argument("--verified-background", type=Path,
                     help="CSV of independently verified 0-labelled background cells on the nominal grid")
    cli.add_argument("--diagnostic", action="store_true")
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Use a new output file")
    if args.verified_background is not None and (args.diagnostic or args.cloud_dir is None or args.landcover is None):
        cli.error("Verified-background evaluation requires CLM and land cover with formal screening")
    weather = args.weather_background_points is not None
    if weather and (args.diagnostic or args.cloud_dir is None or args.landcover is None):
        cli.error("Weather background requires official target CLM and land cover with formal screening")
    if args.history_cloud_proxy and (args.diagnostic or args.cloud_dir is None or args.landcover is None):
        cli.error("Historical cloud proxy requires official target CLM and land cover")
    day, night = read_diurnal_profile(args.profile)[0]
    night_method = "compact_peak"
    if args.radiance_night_cutoff is not None:
        if not np.isfinite(args.radiance_night_cutoff):
            cli.error("The radiance night cutoff must be finite")
        night = args.radiance_night_cutoff
        night_method = "radiance_adaptive"
    window = Window(*args.window)
    require_target_clm = weather or args.history_cloud_proxy
    official_masks = index_clm(args.cloud_dir) if require_target_clm else {}
    backgrounds = read_verified_background(args.verified_background, window) if args.verified_background else {}
    event_members = read_event_members(args.event_members, window) if args.event_members else None
    results = []
    seen = set()
    with TemporaryDirectory(prefix="fy4b-fhs-") as scratch:
        for i, path in enumerate(args.fhs):
            match = FHS_NAME.fullmatch(path.name)
            if match is None or not path.is_file():
                cli.error(f"Expected a full-disk 2 km FY-4B FHS product: {path}")
            start = datetime.strptime(match[2], "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
            if start in seen:
                cli.error(f"Multiple FHS versions for {start.isoformat()}")
            seen.add(start)
            row: dict[str, object] = {"fhs": file_identity(path), "scan_utc": start.isoformat()}
            if require_target_clm:
                target_clm = official_masks.get(match.groups())
                if target_clm is None:
                    cli.error(f"Official CLM matching the FHS scan is missing: {path.name}")
                row["weather_background_target_clm" if weather else "target_clm"] = file_identity(target_clm)

            def capture(decisions: list[Decision], refs: list[dict[str, object]]) -> None:
                decision, = decisions
                official, valid = read_fhs(path, decision.features.data.scan, window)
                ref_mask = np.zeros_like(valid)
                for point in refs:
                    ref_mask[int(point["row_2km"]) - window.row, int(point["col_2km"]) - window.col] = True
                eligible = decision.features.eligible & interior(valid.shape)
                score = diurnal_score(decision, Thresholds(), night_method)
                day_mask = decision.features.sza < 90
                if args.phase is not None:
                    eligible &= day_mask == (args.phase == "day")
                cutoff = np.where(day_mask, day, night)
                background = None
                if args.verified_background is not None:
                    label_key = (decision.features.data.scan.start, decision.features.data.scan.subpoint)
                    labels = backgrounds.get(label_key, np.zeros_like(valid, dtype="u1"))
                    background = (labels, day_mask, decision.features.vza)
                elif weather:
                    labels = weather_labels(args.weather_background_points, window, decision.features.data, eligible)
                    background = (labels, day_mask, decision.features.vza)
                members = None if event_members is None else event_members.get(
                    (decision.features.data.scan.start, decision.features.data.scan.subpoint), {})
                row.update(compare_masks(official, valid, score, eligible, ref_mask, cutoff,
                                         background=background, weather=weather, event_members=members))

            report = replay(args.archive, Path(scratch) / str(i), window, start, start + timedelta(minutes=1),
                            point_paths=args.points, confidence=args.confidence,
                            diagnostic=args.diagnostic or args.history_cloud_proxy,
                            landcover=args.landcover, cloud_dir=args.cloud_dir, history_days=10,
                            score_observer=capture,
                            diurnal_cutoffs=(day, night) if args.radiance_night_cutoff is not None else None,
                            diurnal_night_method=night_method,
                            reference_halo_cells=1 if weather or args.verified_background is not None else 0)
            row["screening"] = report["screening"]
            row["reference_adjacent_scan_clocks"] = report["reference_adjacent_scan_clocks"]
            row["replay_source_sha256"] = report["source_sha256"]
            results.append(row)
    payload = {"reference": "FIRMS vegetation-fire cells; unknown absence",
               "reference_confidence": args.confidence,
               "phase": args.phase,
               "candidate_night_method": night_method, "candidate_day_night_cutoffs": [day, night],
               "fhs_support": f"Fire and land product classes (10/100) with DQF={FHS_GOOD_PIXEL} (good_pixel)",
               "fhs_reader_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "profile": file_identity(args.profile), "point_files": [file_identity(p) for p in args.points],
               "window": vars(window), "scans": results}
    if args.history_cloud_proxy:
        payload["historical_cloud_proxy"] = "Official target CLM; C13 temperature screen where earlier CLM is missing"
    if args.event_members is not None:
        with args.event_members.open("rb") as event_file:
            payload["event_members_file"] = {**file_identity(args.event_members),
                                              "sha256": hashlib.file_digest(event_file, "sha256").hexdigest()}
        event_report = paired_events(results)
        if not event_report["evaluable_events"]:
            cli.error("No registered event member matched the shared reference support")
        payload["paired_events_same_cell"] = event_report
        if weather or args.verified_background is not None:
            payload["paired_events_at_fhs_background_budget_same_cell"] = paired_events(
                results, "event_hits_at_fhs_background_budget")
    if args.verified_background is not None:
        if not any(row["verified_background"]["provided_background_cells"] for row in results):
            cli.error("No verified background cells matched a selected FHS scan, subpoint, and window")
        with args.verified_background.open("rb") as background_file:
            payload["verified_background_file"] = {**file_identity(args.verified_background),
                                                  "sha256": hashlib.file_digest(background_file, "sha256").hexdigest()}
        payload["pooled_verified_background"] = pooled_background(results)
    if weather:
        payload["weather_background"] = {
            "denominator": WEATHER_CELLS,
            "class": "clear_land only (positive land-cover class and official target CLM clear)",
            "selection": "Common FHS/candidate support with finite FY row midpoint; exclude catalog fires "
                         "of all types and confidences within 450 seconds of their FY row midpoint "
                         "and their one-cell neighbors; also exclude buffered evaluation references",
            "catalog_files": [file_identity(p) for p in args.weather_background_points],
            "landcover": file_identity(args.landcover),
            "cloud_dir": str(args.cloud_dir),
        }
        payload["pooled_weather_background"] = pooled_background(results, weather=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
