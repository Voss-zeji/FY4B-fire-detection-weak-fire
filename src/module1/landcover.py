"""Prepare a FY-4B nominal-grid land mask from WorldCover or Natural Earth."""

from __future__ import annotations

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

from .observations import FULL_SIZE, Window, index_scans, nav_tile
from .reference import GEOS_HEIGHT, NOMINAL_GRID_STEP_RAD, nominal_geos_crs, project_grid
from .rule import parse_utc


SUBPIXELS = 8
LAND_GROUPS = ((10, 95), (20, 30, 90, 100), (40,), (60,), (50,))
NON_LAND = (70, 80)


def land_classes(paths: list[Path], window: Window, subpoint: str) -> tuple[np.ndarray, dict]:
    """Map the dominant sampled land group where the full nominal cell is covered."""
    from rasterio import band, open as open_raster
    from rasterio.crs import CRS
    from rasterio.transform import Affine
    from rasterio.warp import Resampling, reproject

    shape = (window.height * SUBPIXELS, window.width * SUBPIXELS)
    sampled = np.zeros(shape, dtype="u1")
    step = GEOS_HEIGHT * NOMINAL_GRID_STEP_RAD
    center = (FULL_SIZE - 1) / 2
    transform = (Affine.translation((window.col - center - .5) * step, (center - window.row + .5) * step)
                 * Affine.scale(step / SUBPIXELS, -step / SUBPIXELS))
    target_crs = CRS.from_wkt(nominal_geos_crs(subpoint).to_wkt())
    valid_codes = (0, *NON_LAND, *(code for group in LAND_GROUPS for code in group))
    for path in paths:
        layer = np.zeros_like(sampled)
        with open_raster(path) as source:
            if source.count != 1 or source.crs != CRS.from_epsg(4326) or source.nodata != 0 or source.dtypes != ("uint8",):
                raise ValueError(f"Expected an EPSG:4326 single-band WorldCover map with NoData 0: {path}")
            reproject(band(source, 1), layer, dst_transform=transform, dst_crs=target_crs,
                      dst_nodata=0, resampling=Resampling.nearest)
        if not np.isin(layer, valid_codes).all():
            raise ValueError(f"Unexpected WorldCover class in {path}")
        covered = layer != 0
        if np.any(covered & (sampled != 0) & (sampled != layer)):
            raise ValueError(f"Conflicting WorldCover classes in overlapping source coverage: {path}")
        sampled[covered] = layer[covered]

    cells = sampled.reshape(window.height, SUBPIXELS, window.width, SUBPIXELS)
    complete = (cells != 0).all(axis=(1, 3))
    grouped = np.stack([np.isin(cells, group).sum(axis=(1, 3)) for group in LAND_GROUPS])
    majority_land = grouped.sum(axis=0) > (SUBPIXELS ** 2) / 2
    tied = (grouped == grouped.max(axis=0)).sum(axis=0) > 1
    classes = np.where(complete & majority_land & ~tied, grouped.argmax(axis=0) + 1, 0).astype("u1")
    return classes, {"complete_sample_coverage": int(complete.sum()),
                     "complete_without_land_majority": int((complete & ~majority_land).sum()),
                     "complete_land_group_ties": int((complete & majority_land & tied).sum()),
                     "eligible_land_cells": int((classes > 0).sum())}


def write_landcover(path: Path, window: Window, classes: np.ndarray) -> None:
    """Write a single window on the full nominal grid consumed by rule.replay."""
    raster = np.zeros((FULL_SIZE, FULL_SIZE), dtype="u1")
    raster[window.slices()] = classes
    with path.open("xb") as stream:
        np.save(stream, raster, allow_pickle=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--scan", type=parse_utc, required=True)
    parser.add_argument("--window", nargs=4, type=int, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--worldcover", nargs="+", type=Path)
    source.add_argument("--natural-earth-land", type=Path, help="Natural Earth 1:10m land ZIP for a binary inland mask")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.suffix != ".npy" or args.output.exists():
        parser.error("Specify a new .npy output path")
    matches = [scan for scan in index_scans(args.archive) if scan.start == args.scan]
    if len(matches) != 1:
        parser.error("The scan must identify one 2 km and 4 km AGRI pair")
    scan, = matches
    window = Window(*args.window)
    lut, coordinates = nav_tile(args.archive, scan, window, 1)
    lat, lon = coordinates[..., 0], coordinates[..., 1]
    inside = (np.abs(lat) <= 90) & (np.abs(lon) <= 360)
    if not inside.any():
        parser.error("The selected window has no valid nominal coordinates")
    row, col = project_grid(lon[inside], lat[inside], scan.subpoint)
    rr, cc = np.nonzero(inside)
    error = float(max(np.max(np.abs(rr + window.row - row)), np.max(np.abs(cc + window.col - col))))
    if error > .15:
        parser.error(f"Nominal land-cover grid fails LUT alignment: {error:.3f} cells")
    if args.natural_earth_land is None:
        classes, summary = land_classes(args.worldcover, window, scan.subpoint)
        summary.update(subsamples_per_axis=SUBPIXELS, land_group_source_codes=LAND_GROUPS)
    else:
        from .inland import inland_mask_from_land_zip

        margin = 2
        classes = inland_mask_from_land_zip(args.natural_earth_land, coordinates, margin).astype("u1")
        with args.natural_earth_land.open("rb") as archive:
            source_hash = file_digest(archive, "sha256").hexdigest()
        summary = {"eligible_land_cells": int(classes.sum()), "inland_margin_cells": margin,
                   "natural_earth_land_sha256": source_hash}
    if not summary["eligible_land_cells"]:
        parser.error("The selected source has no eligible land cells in the window")
    write_landcover(args.output, window, classes)
    print(json.dumps({**summary, "window": vars(window), "source_window_only": True,
                      "counts_0_to_5": np.bincount(classes.ravel(), minlength=6).tolist(),
                      "nominal_grid_lut": str(lut), "alignment_max_cells": error}, ensure_ascii=False))


if __name__ == "__main__":
    main()
