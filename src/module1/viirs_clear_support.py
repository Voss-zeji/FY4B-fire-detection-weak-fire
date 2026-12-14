"""Audit co-timed official VIIRS FireMask land within the native I-band center mesh."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
from shapely import box, covers, is_valid, polygons, union_all

from .negative_support import trial_window
from .observations import Bool, index_scans, read_line_midpoints
from .reference import project_grid


SCAN_LINES = 32
TAI93_UTC_EPOCH_MARCH_2026 = datetime(1993, 1, 1, tzinfo=timezone.utc).timestamp() - 10
DISALLOWED_FIRE_QA = 0xFF | (1 << 10) | (0x1F << 18)
MARGINS = (("full", 0.0), ("margin_01", 0.1), ("margin_02", 0.2))


def text_attr(value: object) -> str:
    return value.decode("ascii") if isinstance(value, bytes) else str(value)


def valid_clear_land(code: np.ndarray, algorithm_qa: np.ndarray, location_qa: np.ndarray,
                     land_water: np.ndarray) -> Bool:
    return ((code == 5) & ((algorithm_qa & DISALLOWED_FIRE_QA) == 0)
            & (location_qa == 0) & (land_water == 1))


def scan_clock(geo: h5py.File) -> tuple[np.ndarray, np.ndarray, Bool]:
    scans = geo["scan_line_attributes"]
    started = scans["scan_start_time"][:]
    ended = scans["scan_end_time"][:]
    valid = (started > 0) & (ended >= started)
    started = started + TAI93_UTC_EPOCH_MARCH_2026
    ended = ended + TAI93_UTC_EPOCH_MARCH_2026
    meta = datetime.fromisoformat(text_attr(geo.attrs["time_coverage_start"])).timestamp()
    if not valid.any() or abs(float(started[valid].min()) - meta) > 3:
        raise ValueError("VIIRS scan clock contradicts granule UTC metadata")
    # The SCE side bit indicates a normal side selection, not a failed scan.
    nominal = (scans["scan_quality"][:] & ~(1 << 10)) == 0
    return started, ended, valid & nominal


def native_crop(geo: h5py.Group, bounds: list[int], subpoint: str) -> tuple[slice, slice] | None:
    """Localize an ROI by subsampling centers, then read its contiguous native neighborhood."""
    stride = 8
    coarse = np.s_[::stride, ::stride]
    rows, cols = project_grid(geo["longitude"][coarse], geo["latitude"][coarse], subpoint)
    y0, y1, x0, x1 = bounds
    row, col = np.nonzero((rows >= y0 - 6) & (rows < y1 + 6) & (cols >= x0 - 6) & (cols < x1 + 6))
    if not row.size:
        return None
    height, width = geo["latitude"].shape
    low = max(0, (int(row.min()) * stride - 16) // SCAN_LINES * SCAN_LINES)
    high = min(height, ((int(row.max()) * stride + 16) // SCAN_LINES + 1) * SCAN_LINES)
    return (slice(low, high),
            slice(max(0, int(col.min()) * stride - 16), min(width, int(col.max()) * stride + 17)))


def center_mesh(y: np.ndarray, x: np.ndarray, clear: Bool):
    """Union adjacent clear-center quadrangles within one scan only."""
    good = clear[:-1, :-1] & clear[:-1, 1:] & clear[1:, 1:] & clear[1:, :-1]
    if not good.any():
        return union_all([])
    coords = np.stack((x, y), axis=-1)
    corners = np.stack((coords[:-1, :-1][good], coords[:-1, 1:][good],
                        coords[1:, 1:][good], coords[1:, :-1][good]), axis=1)
    # Avoid bridging projection discontinuities or across-grid gaps.
    edges = corners - np.roll(corners, 1, axis=1)
    short_edges = np.max(np.linalg.norm(edges, axis=-1), axis=1) <= 2
    cells = polygons(corners[short_edges])
    return union_all(cells[is_valid(cells)])


def paired_centers(bounds: list[int], fy_times: np.ndarray, started: np.ndarray, ended: np.ndarray,
                   scan_good: Bool, ys: np.ndarray, xs: np.ndarray, code: np.ndarray,
                   clear: Bool, first_scan: int) -> tuple[dict[str, Bool], np.ndarray]:
    y0, y1, x0, x1 = bounds
    shape = (y1-y0, x1-x0)
    masks = {label: np.zeros(shape, dtype=bool) for label, _ in MARGINS}
    counts = np.zeros((*shape, 10), dtype=np.int32)
    columns = np.arange(x0, x1)
    meshes = {}
    fire_centers = {}
    for i in range(ys.shape[0] // SCAN_LINES):
        scan = first_scan + i
        if not scan_good[scan]:
            continue
        section = slice(i * SCAN_LINES, (i+1) * SCAN_LINES)
        y, x = ys[section], xs[section]
        meshes[scan] = center_mesh(y, x, clear[section])
        fire = (code[section] >= 7) & (code[section] <= 9) & np.isfinite(x) & np.isfinite(y)
        fire_centers[scan] = (y[fire], x[fire])
    row_unions = {}
    for i, (row, time) in enumerate(zip(range(y0, y1), fy_times, strict=True)):
        if not np.isfinite(time):
            continue
        included = tuple(s for s in meshes if started[s] >= time - 450 and ended[s] <= time + 450)
        if not included:
            continue
        if included not in row_unions:
            row_unions[included] = union_all([meshes[s] for s in included])
        fire_near = np.zeros(len(columns), dtype=bool)
        for s in included:
            j = s - first_scan
            section = slice(j * SCAN_LINES, (j+1) * SCAN_LINES)
            yy, xx, cc = ys[section], xs[section], code[section]
            current = (abs(yy-row) < .5) & (xx >= x0-.5) & (xx < x1-.5) & (cc < 10)
            if current.any():
                indexes = np.floor(xx[current] + .5).astype(np.intp) - x0
                np.add.at(counts[i], (indexes, cc[current]), 1)
            fy, fx = fire_centers[s]
            for col in fx[abs(fy-row) <= 1.5]:
                fire_near |= abs(columns-col) <= 1.5
        for label, width in MARGINS:
            targets = box(columns-.5-width, row-.5-width, columns+.5+width, row+.5+width)
            masks[label][i] = covers(row_unions[included], targets) & ~fire_near
    return masks, counts


def read_case(geo_path: Path, fire_path: Path, bounds: list[int], subpoint: str,
              times: np.ndarray) -> tuple[dict[str, Bool], np.ndarray]:
    with h5py.File(geo_path) as locator, h5py.File(fire_path) as fire:
        geo = locator["geolocation_data"]
        if geo_path.name not in str(fire.attrs["InputPointer"]):
            raise ValueError("Fire mask does not reference the supplied geolocation granule")
        fire_mix = fire["fire mask"]
        if fire_mix.shape != geo["latitude"].shape or fire_mix.shape != fire["algorithm QA"].shape:
            raise ValueError("Fire mask and IMG geolocation grids differ")
        crop = native_crop(geo, bounds, subpoint)
        if crop is None:
            raise ValueError(f"No nominal swath support in {geo_path.name}")
        started, ended, scan_good = scan_clock(locator)
        y, x = project_grid(geo["longitude"][crop], geo["latitude"][crop], subpoint)
        code = fire_mix[crop]
        clear = valid_clear_land(code, fire["algorithm QA"][crop], geo["quality_flag"][crop],
                                 geo["land_water_mask"][crop])
        clear &= np.isfinite(x) & np.isfinite(y)
        return paired_centers(bounds, times, started, ended, scan_good, y, x, code, clear,
                              crop[0].start // SCAN_LINES)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", required=True, type=Path)
    cli.add_argument("--viirs-input-manifest", required=True, type=Path)
    cli.add_argument("--cloud-window-receipt", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--orders", required=True, nargs="+", type=int)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Use a new output file")
    a, b = args.viirs_input_manifest, args.cloud_window_receipt
    viirs, cloud = (json.loads(f.read_bytes()) for f in (a, b))
    if any(r["role"] != "calibration" or r["final_payloads_read"] for r in (viirs, cloud)):
        raise ValueError("Expected calibration receipts with sealed data excluded")
    by_order = {x["order"]: x for x in viirs["source_cases"]}
    known = {x["queue_order"]: x for x in cloud["windows_in_original_frozen_order"]}
    fy_scans = {s.start: s for s in index_scans(args.archive) if s.subpoint == "1050" and s.start.strftime("%Y%m%d") == "20260321"}
    results = []
    for order in args.orders:
        case = known[order]
        source = by_order[order]
        date = datetime.strptime(case["FY_pair_id"].split("_")[1], "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
        bounds = case["FY_zero_based_window"]
        tile = trial_window(case)
        fy = fy_scans[date]
        times = read_line_midpoints(fy, tile)[bounds[0]-tile.row:bounds[1]-tile.row]
        assets = [Path(source[key]["path"]) for key in ("input_geo", "input_fire")]
        for asset, key in zip(assets, ("input_geo", "input_fire"), strict=True):
            if ".A2026080." not in asset.name or sha256(asset) != source[key]["sha256"]:
                raise ValueError(f"Unexpected March 21 VIIRS calibration input: {asset.name}")
        masks, counts = read_case(*assets, bounds, fy.subpoint, times)
        row = {"order": order, "scan_utc": date.isoformat(), "FY_zero_based_window": bounds,
               "geo": source["input_geo"], "fire": source["input_fire"], "native_fire_class_counts": counts.tolist(),
               "center_mesh_masks": {k: v.tolist() for k, v in masks.items()},
               "center_mesh_cells": {k: int(v.sum()) for k, v in masks.items()}}
        print(order, row["scan_utc"], row["center_mesh_cells"], flush=True)
        results.append(row)
    report = {"role": "calibration", "date": "2026-03-21", "final_payloads_read": False,
              "status": "official_c2_clear_land_qa_and_timed_center_mesh",
              "scientific_negative_admission": False,
              "limits": "Center mesh is a nominal observation support model; optical edge and FY CLM checks are separate",
              "inputs_sha256": {str(p): sha256(p) for p in (a, b)},
              "source_sha256": sha256(Path(__file__)), "scans": results}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
