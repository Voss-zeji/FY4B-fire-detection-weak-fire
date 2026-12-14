"""Check the native FY-4B 4 km C07 codes against the four co-observed 2 km child codes."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import timedelta
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from .observations import (Scan, Window, block_mean, decode_line_times, geometry, index_scans, line_midpoints,
                           lookup_temperature, nav_tile, read_tile)
from .rule import Decision, Thresholds, interior, parent_to_child, parse_utc, read_diurnal_profile, replay
from .viirs_clear_support import sha256


AUDIT_CASES = (
    ("2026-03-13T07:15:00Z", (1600, 1500, 256, 256), "India daytime"),
    ("2026-03-14T06:15:00Z", (1544, 2320, 256, 256), "western Indochina daytime"),
    ("2026-03-20T04:30:00Z", (1744, 2624, 256, 256), "eastern Indochina daytime"),
    ("2026-03-22T06:00:00Z", (3910, 4530, 256, 256), "Australia daytime"),
    ("2026-03-22T08:15:00Z", (1600, 1500, 180, 180), "India daytime fire comparison"),
    ("2026-03-23T07:00:00Z", (1600, 1500, 180, 180), "India daytime fire comparison"),
    ("2026-03-20T04:30:00Z", (0, 2512, 320, 384), "northern limb and partial coverage"),
)
ALARM_CASES = {"2026-03-04T22:15:00+00:00", "2026-03-03T20:00:00+00:00",
               "2026-03-22T08:15:00+00:00", "2026-03-23T07:00:00+00:00"}


def residual_stats(values: np.ndarray) -> dict:
    if not values.size:
        return {"count": 0, "mean": None, "median": None, "absolute_p95": None, "absolute_max": None}
    return {"count": int(values.size), "mean": float(np.mean(values, dtype="f8")),
            "median": float(np.median(values)), "absolute_p95": float(np.quantile(np.abs(values), .95)),
            "absolute_max": float(np.abs(values).max())}


def audit_tile(archive: Path, scan: Scan, window: Window, context: str) -> dict:
    tile = read_tile(scan, window)
    _, coordinates = nav_tile(archive, scan, window, 1)
    sza, vza, glint = geometry(coordinates, tile)
    with h5py.File(scan.fine) as fine, h5py.File(scan.coarse) as coarse:
        child = fine["Data/NOMChannel07"][window.slices()].astype("i4")
        parent = coarse["Data/NOMChannel07"][window.slices(2)].astype("i4")
        coarse_clock = decode_line_times(coarse["NOMObs/NOMObsTime"][window.slices(2)[0]])
    observed_clock = line_midpoints(tile.row_start, tile.row_end).reshape(-1, 2).mean(axis=1)
    native_clock = line_midpoints(coarse_clock[:, 0], coarse_clock[:, 1])
    clock_error = (observed_clock - native_clock)[np.isfinite(observed_clock) & np.isfinite(native_clock)]
    complete_child = np.isfinite(block_mean(tile.c07.radiance))
    measured_parent = np.isfinite(tile.c07_coarse.radiance)
    common = complete_child & measured_parent
    radiance_delta = (block_mean(tile.c07.radiance) - tile.c07_coarse.radiance)[common]
    source_scale_same = (tile.c07.scale == tile.c07_coarse.scale and tile.c07.offset == tile.c07_coarse.offset)
    dn_sum = child.reshape(window.height//2, 2, window.width//2, 2).sum(axis=(1, 3))
    floor_dn = dn_sum // 4
    rounded_dn = (dn_sum + 2) // 4
    rail = block_mean(tile.c07.rail.astype("f4")) > 0
    values, counts = np.unique((parent-floor_dn)[common], return_counts=True)
    residue = np.bincount((dn_sum[common] % 4), minlength=4).tolist()
    brightness = lookup_temperature(block_mean(tile.c07.radiance), tile.c07)
    brightness_native = tile.c07_coarse.temperature
    common_temperature = common & np.isfinite(brightness) & np.isfinite(brightness_native)
    temp_delta = (brightness-brightness_native)[common_temperature]

    # Count threshold crossings on the same nominal support before any other rule evidence.
    thresholds = Thresholds()
    day = sza < 90
    c13 = tile.c13.temperature
    valid = (parent_to_child(common_temperature & (c13 >= thresholds.cloud_proxy_k))
             & np.isfinite(tile.c07.temperature) & np.isfinite(sza) & (vza < thresholds.vza_limit)
             & (~day | (glint >= thresholds.glint_limit)))
    btd = parent_to_child(brightness-c13)
    native_btd = parent_to_child(brightness_native-c13)
    gates = {"absolute_btd": np.where(day, thresholds.day_btd_abs, thresholds.night_btd_abs),
             "temporal_branch_btd": np.where(day, 4., -1.),
             "fallback_branch_btd": np.where(day, 6., 1.)}
    differences = {}
    for label, gate in gates.items():
        agg = valid & (btd > gate)
        native = valid & (native_btd > gate)
        differences[label] = {"accepted_only_by_continuous_mean": int((agg & ~native).sum()),
                              "accepted_only_by_published_4km": int((native & ~agg).sum())}
    hot_fine = valid & (tile.c07.temperature > np.where(day, thresholds.day_abs, thresholds.night_abs))
    absolute_gate = gates["absolute_btd"]
    return {"scan_utc": scan.start.isoformat(), "subpoint": scan.subpoint, "window": vars(window),
            "context": context, "fine_file": str(scan.fine), "coarse_file": str(scan.coarse),
            "fine_dn_step": tile.c07.scale, "same_radiance_calibration": source_scale_same,
            "same_temperature_lookup": bool(np.array_equal(tile.c07.lut, tile.c07_coarse.lut, equal_nan=True)),
            "all_parent_cells": int(parent.size), "valid_common": int(common.sum()),
            "valid_native_when_child_incomplete": int((measured_parent & ~complete_child).sum()),
            "valid_child_when_native_missing": int((complete_child & ~measured_parent).sum()),
            "common_child_rail_cells": int((common & rail).sum()),
            "published_minus_floor_dn_counts": {str(k): int(n) for k, n in zip(values, counts, strict=True)},
            "dn_sum_mod_4_counts": residue,
            "matches_nearest_round_half_up": int((common & (parent == rounded_dn)).sum()),
            "radiance_difference_in_native_dn_steps": residual_stats(radiance_delta / abs(tile.c07_coarse.scale)),
            "fine_mean_vs_published_c07_brightness_difference_K": residual_stats(temp_delta),
            "fine_mean_vs_native_parent_row_midpoint_difference_s": residual_stats(clock_error),
            "supported_for_btd_gate_child_cells": int(valid.sum()), "btd_gate_differences": differences,
            "absolute_hot_child_branch_changes": int((hot_fine & ((btd > absolute_gate) != (native_btd > absolute_gate))).sum())}


def alarm_impact(archive: Path, cases: Sequence[tuple[str, Sequence[int], str]], profile: Path) -> dict:
    cutoffs, profile_hash = read_diurnal_profile(profile)
    rows = []
    with TemporaryDirectory(prefix="fy4b-c07-quantization-replay-") as temp:
        for i, (stamp, bounds, context) in enumerate(cases):
            utc = parse_utc(stamp)
            if utc.isoformat() not in ALARM_CASES:
                continue
            window = Window(*bounds)
            evidence = []
            provenance = []

            def capture(ds: list[Decision], _refs: list[dict]) -> None:
                d, = ds
                valid = d.features.eligible & interior(d.space.shape)
                evidence.append((valid, d.alarms, d.branches, d.features.btd4, d.spectral))

            for counterfactual in (False, True):
                result = replay(archive, Path(temp)/f"{i}_{int(counterfactual)}",
                                window, utc, utc+timedelta(minutes=1), point_paths=[],
                                confidence="high", diagnostic=True, landcover=None, cloud_dir=None,
                                history_days=10, score_observer=capture, diurnal_cutoffs=cutoffs,
                                compare_published_c07=counterfactual)
                provenance.append(result["source_sha256"])

            (valid, baseline, base_branches, base_btd, base_spectral), alternate = evidence
            alt_valid, variant, variant_branches, variant_btd, variant_spectral = alternate
            if not np.array_equal(valid, alt_valid):
                raise ValueError("The published C07 counterfactual changed observation support")
            scores = {}
            for key, before in {**baseline, **base_branches}.items():
                after = {**variant, **variant_branches}[key]
                scores[key] = {"continuous_alarm_cells": int((before & valid).sum()),
                               "published_alarm_cells": int((after & valid).sum()),
                               "changed_alarm_cells": int(((before != after) & valid).sum())}
            rows.append({"scan_utc": utc.isoformat(), "context": context, "window": vars(window),
                         "common_eligible_child_cells": int(valid.sum()), "methods": scores,
                         "btd_difference_K": residual_stats((variant_btd-base_btd)[np.isfinite(variant_btd) & np.isfinite(base_btd)]),
                         "spectral_context_difference_K": residual_stats((variant_spectral-base_spectral)[
                             np.isfinite(variant_spectral) & np.isfinite(base_spectral)]),
                         "replay_source_sha256": provenance})
    if len(rows) != len(ALARM_CASES):
        raise ValueError("Missing an essential daytime or nighttime replay case")
    return {"scope": "Counterfactual replay substituting published 4 km C07 only where both inputs exist",
            "diurnal_profile_sha256": profile_hash, "windows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--night-selection", type=Path, required=True)
    parser.add_argument("--alarm-profile", type=Path, help="Replay the quantization counterfactual at the locked workpoints")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Select a new output path")
    chosen = json.loads(args.night_selection.read_bytes())
    if chosen["dates"] != ["2026-03-01", "2026-03-07"]:
        parser.error("Use only the prior March 1–7 nighttime selection")
    night = [(item["scan_utc"], item["window"], "registered early-March night window")
             for item in chosen["cases"]]
    if args.alarm_profile is not None:
        report = alarm_impact(args.archive, (*AUDIT_CASES, *night), args.alarm_profile)
        report["entry_source_sha256"] = sha256(Path(__file__))
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
        return
    pairs = {scan.start: scan for scan in index_scans(args.archive) if scan.subpoint == "1050"}
    rows = []
    for stamp, bounds, description in (*AUDIT_CASES, *night):
        utc = parse_utc(stamp)
        if not "2026-03-01" <= utc.date().isoformat() <= "2026-03-25":
            raise ValueError(f"Audit scan is outside the non-sealed archive scope: {utc}")
        result = audit_tile(args.archive, pairs[utc], Window(*bounds), description)
        rows.append(result)
        print(stamp, result["valid_common"], result["published_minus_floor_dn_counts"], flush=True)
    report = {"scope": "Comparison of published AGRI L1 nominal-grid products",
              "night_selection_sha256": sha256(args.night_selection),
              "entry_source_sha256": sha256(Path(__file__)),
              "reader_source_sha256": sha256(Path(__file__).with_name("observations.py")),
              "windows": rows}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
