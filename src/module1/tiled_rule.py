"""Run the fixed FY-4B rule or diurnal candidate on non-overlapping output cores."""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from contextlib import ExitStack
import csv
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .observations import FULL_SIZE, RegionalDNCache, Window, index_scans, nominal_geometry, nav_tile
from .rule import ALARMS, Decision, Thresholds, parse_utc, read_diurnal_profile, replay, timestamp_text
from .viirs_clear_support import sha256


CONTEXT = 16


def split_axis(origin: int, length: int, maximum: int) -> list[tuple[int, int]]:
    parts = (length + maximum - 1) // maximum
    step, extra = divmod(length // 2, parts)
    starts_and_sizes = []
    for i in range(parts):
        width = 2 * (step + (i < extra))
        starts_and_sizes.append((origin, width))
        origin += width
    return starts_and_sizes


def plan_tiles(region: Window, max_core_size: int) -> Iterator[tuple[Window, Window]]:
    if max_core_size < 32 or max_core_size % 2:
        raise ValueError("Maximum core size must be an even number of at least 32 native cells")
    for row, height in split_axis(region.row, region.height, max_core_size):
        for col, width in split_axis(region.col, region.width, max_core_size):
            core = Window(row, col, height, width)
            yield core, with_context(core)


def with_context(window: Window) -> Window:
    y0, x0 = max(0, window.row-CONTEXT), max(0, window.col-CONTEXT)
    y1 = min(FULL_SIZE, window.row+window.height+CONTEXT)
    x1 = min(FULL_SIZE, window.col+window.width+CONTEXT)
    return Window(y0, x0, y1-y0, x1-x0)


def published_bounds(core: Window, context: Window) -> tuple[int, int, int, int]:
    return (max(core.row, context.row+CONTEXT),
            min(core.row+core.height, context.row+context.height-CONTEXT),
            max(core.col, context.col+CONTEXT),
            min(core.col+core.width, context.col+context.width-CONTEXT))


def replay_region(archive: Path, output: Path, region: Window, start: datetime, end: datetime, *,
                  core_size: int, history_days: int, diagnostic: bool, cloud_dir: Path | None,
                  landcover: Path | None, profile: Path | None = None,
                  inland_land_zip: Path | None = None, raw_cache_mib: int = 0) -> dict:
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    if end <= start or history_days < 1:
        raise ValueError("End must follow start and history-days must be positive")
    if raw_cache_mib < 0:
        raise ValueError("Raw channel cache size must be nonnegative")
    if not diagnostic and (cloud_dir is None or landcover is None):
        raise ValueError("Pass the CLM directory and nominal land cover, or select a diagnostic run")
    if cloud_dir is not None and not cloud_dir.is_dir():
        raise ValueError(f"Cloud mask directory not found: {cloud_dir}")
    plan = list(plan_tiles(region, core_size))
    raw_cache = RegionalDNCache(with_context(region), raw_cache_mib * 1024**2) if raw_cache_mib else None
    targets = [scan for scan in index_scans(archive) if start <= scan.start < end]
    if not targets or len({scan.subpoint for scan in targets}) != 1:
        raise ValueError("Select one nonempty nominal-grid period")
    cutoffs, profile_hash = read_diurnal_profile(profile) if profile is not None else (None, None)
    candidate = "diurnal_peak" if cutoffs is not None else "rule"
    alarm_names = (*ALARMS, candidate) if cutoffs is not None else ALARMS
    observations = {scan.start.isoformat(): {"nominal_start":scan.start.isoformat(), "eligible_pixels":0,
                    "product_created_utc":None, "alarm_pixels":dict.fromkeys(alarm_names, 0)} for scan in targets}
    tiles = []
    archive_pairs: dict[str, dict] = {}
    written_by_scan = dict.fromkeys(observations, 0)
    source_hashes: dict[str, str] = {}
    screenings = []
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="fy4b-tiled-region-", dir=output.parent) as temp:
        staging = Path(temp) / "completed"
        staging.mkdir()
        with ExitStack() as files:
            writer = None
            for i, (core, context) in enumerate(plan):
                y0, y1, x0, x1 = published_bounds(core, context)
                item = {"core_2km": asdict(core), "read_window_2km": asdict(context),
                        "published_bounds_2km": [y0, y1, x0, x1]}
                tiles.append(item)
                if y1 <= y0 or x1 <= x0:
                    item["status"] = "outside_complete_context"
                    continue
                _, coords = nav_tile(archive, targets[0], core, 1)
                core_view = np.s_[y0-core.row:y1-core.row, x0-core.col:x1-core.col]
                _, vza, _ = nominal_geometry(coords, targets[0], np.zeros(core.height))
                if not (vza[core_view] < Thresholds.vza_limit).any():
                    item["status"] = "outside_admissible_view"
                    continue
                view = np.s_[y0-context.row:y1-context.row, x0-context.col:x1-context.col]

                def observe(ds: list[Decision], _refs: list[dict[str, object]]) -> None:
                    for decision in ds:
                        frame = observations[decision.features.data.scan.start.isoformat()]
                        tile_time = timestamp_text(decision.features.data.available)
                        if frame["product_created_utc"] not in (None, tile_time):
                            raise ValueError("Tiles disagree on the source availability time")
                        frame["product_created_utc"] = tile_time
                        frame["eligible_pixels"] += int(decision.features.eligible[view].sum())
                        for name in alarm_names:
                            frame["alarm_pixels"][name] += int(decision.alarms[name][view].sum())

                with TemporaryDirectory(prefix=f"tile_{i}_", dir=temp) as scratch:
                    tile_output = Path(scratch) / "replay"
                    results = replay(archive, tile_output, context, start, end, point_paths=[], confidence="high",
                                     diagnostic=diagnostic, landcover=landcover, cloud_dir=cloud_dir,
                                     history_days=history_days, inland_land_zip=inland_land_zip,
                                     score_observer=observe, diurnal_cutoffs=cutoffs, diurnal_profile_sha256=profile_hash,
                                     raw_cache=raw_cache)
                    if source_hashes and source_hashes != results["source_sha256"]:
                        raise ValueError("Rule implementation changed during the regional replay")
                    source_hashes = results["source_sha256"]
                    screenings.append(results["screening"])
                    for pair in results["read_scan_pairs"]:
                        previous = archive_pairs.setdefault(pair["nominal_start"], pair)
                        if pair != previous:
                            raise ValueError("Tiles read different products for the same nominal scan")
                    points = tile_output / f"{candidate}_candidates.csv"
                    if points.exists():
                        last_key = None
                        with points.open(newline="", encoding="utf-8") as stream:
                            for point in csv.DictReader(stream):
                                stamp, row, col = point["acquisition_utc"], int(point["row_2km"]), int(point["col_2km"])
                                if not (y0 <= row < y1 and x0 <= col < x1):
                                    continue
                                key = (stamp, row, col)
                                if last_key is not None and key <= last_key:
                                    raise ValueError("A tile produced unordered or duplicate output coordinates")
                                last_key = key
                                if writer is None:
                                    merged = files.enter_context((staging / points.name).open("x", newline="", encoding="utf-8"))
                                    writer = csv.DictWriter(merged, fieldnames=list(point))
                                    writer.writeheader()
                                writer.writerow(point)
                                written_by_scan[stamp] += 1
                item["status"] = "scored"
        if any(n != observations[stamp]["alarm_pixels"][candidate] for stamp, n in written_by_scan.items()):
            raise ValueError("Merged output does not match the number of original core alarms")
        report = {"status": "engineering_diagnostic" if diagnostic else "masked_replay", "grid_subpoint": targets[0].subpoint,
                  "window_2km": asdict(region), "context_cells": CONTEXT, "max_core_size": core_size,
                  "profile_sha256": profile_hash, "day_night_cutoffs": cutoffs, "history_days": history_days,
                  "candidate": candidate, "candidate_order": "tile, scan, native row, native column",
                  "raw_dn_cache": raw_cache.metrics() if raw_cache is not None else None,
                  "cloud_dir": str(cloud_dir) if cloud_dir is not None else None,
                  "landcover": str(landcover) if landcover is not None else None,
                  "inland_land_zip_sha256": sha256(inland_land_zip) if inland_land_zip is not None else None,
                  "cloud_mask_sources": sorted({mask for s in screenings for mask in s["cloud_mask_sources"]}),
                  "eligible_pixel_times": sum(frame["eligible_pixels"] for frame in observations.values()),
                  "alarm_pixel_times": {name: sum(frame["alarm_pixels"][name] for frame in observations.values())
                                        for name in alarm_names},
                  "observations": list(observations.values()),
                  "read_scan_pairs": [archive_pairs[t] for t in sorted(archive_pairs)],
                  "source_sha256": {"tiled_rule.py": sha256(Path(__file__)), **source_hashes}, "tiles": tiles}
        (staging / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n",
                                              encoding="utf-8")
        staging.rename(output)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=parse_utc, required=True, help="Inclusive nominal UTC start")
    parser.add_argument("--end", type=parse_utc, required=True, help="Exclusive nominal UTC end")
    parser.add_argument("--window", type=int, nargs=4, required=True,
                        metavar=("ROW", "COL", "HEIGHT", "WIDTH"), help="Output extent on the native 2 km grid")
    parser.add_argument("--core-size", type=int, default=224)
    parser.add_argument("--history-days", type=int, default=10)
    parser.add_argument("--raw-cache-mib", type=int, default=0,
                        help="Memory budget for reusing compressed channel reads across tiles (0 disables it)")
    parser.add_argument("--cloud-dir", type=Path)
    parser.add_argument("--landcover", type=Path)
    parser.add_argument("--inland-land-zip", type=Path)
    parser.add_argument("--diurnal-profile", type=Path)
    parser.add_argument("--diagnostic", action="store_true")
    args = parser.parse_args()
    result = replay_region(args.archive, args.output, Window(*args.window), args.start, args.end,
                           core_size=args.core_size, history_days=args.history_days, diagnostic=args.diagnostic,
                           cloud_dir=args.cloud_dir, landcover=args.landcover, profile=args.diurnal_profile,
                           inland_land_zip=args.inland_land_zip, raw_cache_mib=args.raw_cache_mib)
    print(json.dumps({key:result[key] for key in ("status", "eligible_pixel_times", "alarm_pixel_times")}))


if __name__ == "__main__":
    main()
