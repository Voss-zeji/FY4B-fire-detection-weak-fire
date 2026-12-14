"""Label-free native AGRI inference on full-disk-anchored cores."""

import argparse
from dataclasses import asdict
from datetime import timedelta
from math import isfinite
from numbers import Integral, Real
from pathlib import Path

import numpy as np

from module2.independent_windows import CORE, HALO, SIZE
from module2.regional_samples import clouds, fields_for_prediction, replay_window

from .input_inventory import thermal_window_quality
from .observations import FULL_SIZE, Scan, Window, clm_scan_key, index_clm, index_scans, line_midpoints
from .rule import parse_utc, timestamp_text, write_records


def core_tiles(request: Window):
    """Yield the owned core and its fixed-size replay context for each intersecting tile."""
    if not isinstance(request, Window) or any(
        not isinstance(value, Integral) for value in asdict(request).values()
    ):
        raise ValueError("Expected an integer native 2 km Window")
    for row in range(request.row // CORE * CORE, request.row + request.height, CORE):
        for col in range(request.col // CORE * CORE, request.col + request.width, CORE):
            core = Window(row, col, min(CORE, FULL_SIZE - row), min(CORE, FULL_SIZE - col))
            # At the disk boundary shift the context inward and retain the normal replay mask.
            expanded = Window(min(max(row - HALO, 0), FULL_SIZE - SIZE),
                              min(max(col - HALO, 0), FULL_SIZE - SIZE), SIZE, SIZE)
            yield core, expanded


def _phase_specs(profile):
    try:
        specs = {phase: (profile["phase"][phase]["model"],
                         profile["phase"][phase]["selected"]["name"],
                         profile["phase"][phase]["selected"]["cutoff"])
                 for phase in ("day", "night")}
    except (KeyError, TypeError) as error:
        raise ValueError("Expected a model, method and cutoff for day and night") from error
    for _, name, cutoff in specs.values():
        if not isinstance(name, str) or not name or isinstance(cutoff, bool) or (
            not isinstance(cutoff, Real) or not isfinite(cutoff)
        ):
            raise ValueError("Expected a named method and finite cutoff for each phase")
    return specs


def infer(archive, cloud_dir, land_zip, scan: Scan, window: Window, profile, region=None) -> dict:
    """Replay one nominal scan using official CLM and return candidates and tile receipts.

    Each pixel belongs to exactly one core. Only candidate records are cropped to
    the request; per-tile support counts describe the complete owned core.
    """
    if region not in (None, "north", "se_asia"):
        raise ValueError(f"Unknown inference region: {region}")
    if not isinstance(scan, Scan) or scan.start.utcoffset() is None or scan.start.utcoffset().total_seconds():
        raise ValueError("Expected a UTC AGRI Scan")
    specs = _phase_specs(profile)
    tiles = list(core_tiles(window))
    mask = index_clm(cloud_dir).get(clm_scan_key(scan))
    if mask is None:
        raise ValueError(f"Missing official CLM for {scan.start.isoformat()}")

    utc = scan.start.isoformat()
    detections, receipts = [], []
    for core, expanded in tiles:
        qc = thermal_window_quality(scan, expanded)
        receipt = dict(core=asdict(core), window=asdict(expanded), qc=qc, support={})
        receipts.append(receipt)
        if qc["zero_dn_window"]:
            receipt["status"] = "unusable_joint_zero"
            continue

        valid, cloudy, clear, edge = clouds(mask, expanded)
        shape = (expanded.height, expanded.width)
        if any(layer.shape != shape for layer in (valid, cloudy, clear, edge)):
            raise ValueError(f"Incomplete official CLM window: {mask}")
        y, x = core.row - expanded.row, core.col - expanded.col
        owned = np.s_[y:y + core.height, x:x + core.width]

        def capture(decision, _refs, coords, land):
            from .local_evidence import scores

            raw = decision.features.data
            if raw.scan != scan:
                raise ValueError("Replay selected a different AGRI scan from the supplied scan")
            clocks = line_midpoints(raw.row_start, raw.row_end)
            for phase, (model, method, cutoff) in specs.items():
                arrays = fields_for_prediction(decision, coords, land, clear, edge, phase, region)
                panel = arrays["panel"][owned]
                eligible = arrays["eligible"][owned]
                support = dict(panel=int(panel.sum()), eligible=int(eligible.sum()),
                               clm_valid=int((panel & valid[owned]).sum()),
                               cloudy=int((panel & cloudy[owned]).sum()),
                               clear=int((panel & clear[owned]).sum()), scored=0, detections=0)
                receipt["support"][phase] = support
                if not eligible.any():
                    continue
                score_map = np.asarray(scores(arrays, phase, model)[method])
                if score_map.shape != shape:
                    raise ValueError(f"Unexpected {phase} {method} score shape: {score_map.shape}")
                score = score_map[owned]
                scored = eligible & np.isfinite(score)
                alert = scored & (score > cutoff)
                support.update(scored=int(scored.sum()), detections=int(alert.sum()))
                for iy, ix in zip(*np.nonzero(alert)):
                    row, col = core.row + int(iy), core.col + int(ix)
                    if not (window.row <= row < window.row + window.height
                            and window.col <= col < window.col + window.width):
                        continue
                    ry, rx = y + iy, x + ix
                    detections.append(dict(acquisition_utc=utc, row_2km=row, col_2km=col,
                                           line_utc=timestamp_text(clocks[ry]) if np.isfinite(clocks[ry]) else None,
                                           latitude=float(coords[ry, rx, 0]), longitude=float(coords[ry, rx, 1]),
                                           score=float(score[iy, ix]), method=method, phase=phase))

        try:
            report = replay_window(archive, cloud_dir, land_zip, scan, expanded, callback=capture)
        except ValueError as error:
            if str(error) != "Navigation LUTs do not have a shared complete 2 x 2 footprint in this tile":
                raise
            receipt["status"] = "outside_navigation_support"
            continue
        receipt.update(status="ok", missing_history=[item["nominal_start"]
                       for item in report["read_scan_pairs"] if not item["history_ok"]])

    detections.sort(key=lambda record: (record["row_2km"], record["col_2km"]))
    return dict(scan_utc=utc, window=asdict(window), region=region, clm=mask.name,
                detections=detections, tiles=receipts)


def observation_inputs(archive, cloud_dir, drop, when):
    """Use either the organized archive or matching batches, never reading FHS or a fire table."""
    if drop:
        from module2.fhs_inventory import STAMP, index_files
        from module2.fhs_replay import ArchiveView, pair_batches

        since = when - timedelta(days=10, hours=3, minutes=15)
        index = {}
        for month in sorted({since.strftime("%Y%m"), when.strftime("%Y%m")}):
            for key, group in index_files([drop], month).items():
                index[key] = {name: paths for name, paths in group.items() if name != "FHS"}
        paths, _ = pair_batches(index, since.strftime(STAMP), when.strftime(STAMP))
        cloud_dir = ArchiveView(archive, paths, "CLM")
        archive = ArchiveView(archive, paths)
    selected = [s for s in index_scans(archive) if s.subpoint == "1050" and s.start == when]
    if len(selected) != 1:
        raise ValueError(f"Expected one 1050E native L1 pair at {when}, found {len(selected)}")
    return archive, cloud_dir, selected[0]


def main():
    from .local_calibration import checked_profile
    from .native_validation import save
    from .viirs_clear_support import sha256

    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "land-zip", "profile", "output"):
        cli.add_argument("--" + name, type=Path, required=True)
    locations = cli.add_mutually_exclusive_group(required=True)
    locations.add_argument("--cloud-dir", type=Path)
    locations.add_argument("--drop", type=Path)
    cli.add_argument("--detect", type=parse_utc, required=True)
    cli.add_argument("--window", nargs=4, type=int, required=True)
    cli.add_argument("--region", choices=("north", "se_asia"))
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Use a new output path")
    profile = checked_profile(args.profile, args.land_zip)
    view, cloud, scan = observation_inputs(args.archive, args.cloud_dir, args.drop, args.detect)
    result = infer(view, cloud, args.land_zip, scan, Window(*args.window), profile, args.region)
    rows = result.pop("detections")
    result.update(profile_sha256=sha256(args.profile), alerts=len(rows), fine=scan.fine.name,
                  coarse=scan.coarse.name, support_scope="Per-tile support is for the entire owned core")
    args.output.mkdir(parents=True, exist_ok=False)
    if rows:
        write_records(args.output / "candidates.csv", rows)
    save(args.output / "summary.json", result)
    print(result["scan_utc"], len(rows), "candidates", len(result["tiles"]), "tiles")


if __name__ == "__main__":
    main()
