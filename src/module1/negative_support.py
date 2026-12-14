"""Evaluate alarm behavior on cached VIIRS conditional clear-land controls."""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.ndimage import binary_dilation

from .inland import inland_mask_from_land_zip
from .observations import Bool, Window, clm_scan_key, index_clm, index_scans, line_midpoints, nav_tile, scan_line_time_span
from .reference import ReferencePoint, load_points
from .rule import Decision, Thresholds, classify, interior, parent_to_child, parse_utc, read_diurnal_profile, replay, score_fields


FALLBACK_VARIANTS = {
    f"days{days}_plus{tightening:g}k": replace(Thresholds(), min_history_days=days, fallback_tightening=tightening)
    for days in (3, 5) for tightening in (1.5, 3.)
}
FALLBACK_BASELINE = "days3_plus3k"


def control_masks(cloud: dict, optics: dict | None, fire_support: dict | None = None) -> dict[str, Bool]:
    counts = np.asarray(cloud["actual_750m_center_cloud_class_counts"])
    if counts.ndim != 3 or counts.shape[-1] != 5:
        raise ValueError("Invalid MVCM confidence-count array")
    confident = (counts[..., 4] > 0) & (counts[..., :4].sum(axis=-1) == 0)
    nominal = np.asarray(cloud["original_FY_center_interp_C2_nominal"]) == 2
    if nominal.shape != confident.shape:
        raise ValueError("Nominal land and confidence array grids differ")
    cloud_near = binary_dilation(counts[..., 1:3].sum(axis=-1) > 0,
                                 structure=np.ones((3, 3)), iterations=2)
    center = nominal & confident
    masks = {"nominal_confident_clear": center,
             "nominal_clear_next_to_cloud_centers": center & cloud_near}
    if optics is not None:
        if cloud["FY_zero_based_window"] != optics["FY_window_zero_based"]:
            raise ValueError("Nominal and native-optics grids differ")
        model = optics["native_optics_ideal_cell_masks"]
        for key in ("full", "single_scan", "individual_1m_inset"):
            mask = np.asarray(model[key], dtype=bool)
            if mask.shape != confident.shape:
                raise ValueError(f"Optics mask grid differs: {key}")
            masks[f"conditional_optics_{key}"] = mask & confident
    if fire_support is not None:
        if cloud["FY_zero_based_window"] != fire_support["FY_zero_based_window"]:
            raise ValueError("FireMask support and cloud-control grids differ")
        for key in ("full", "margin_01", "margin_02"):
            mask = np.asarray(fire_support["center_mesh_masks"][key], dtype=bool)
            if mask.shape != confident.shape:
                raise ValueError(f"FireMask center mesh grid differs: {key}")
            masks[f"c2_mesh_{key}"] = mask
            masks[f"c2_mesh_{key}_mvcm"] = mask & confident
            if "conditional_optics_full" in masks:
                masks[f"c2_mesh_{key}_mvcm_optics"] = mask & masks["conditional_optics_full"]
    return masks


def trial_window(case: dict) -> Window:
    y0, y1, x0, x1 = case["FY_zero_based_window"]
    row = max(0, (y0 - 16) // 2 * 2)
    col = max(0, (x0 - 16) // 2 * 2)
    return Window(row, col, ((y1 - row + 17) // 2) * 2, ((x1 - col + 17) // 2) * 2)


def evaluate(d: Decision, case: dict, window: Window, masks: dict[str, Bool],
             day_cut: float, night_rule_cut: float, night_peak_cut: float) -> dict[str, object]:
    fields = score_fields(d, Thresholds())
    day = d.features.sza < 90
    rule_cut = np.where(day, day_cut, night_rule_cut)
    candidate_cut = np.where(day, day_cut, night_peak_cut)
    y0, y1, x0, x1 = case["FY_zero_based_window"]
    view = np.s_[y0-window.row:y1-window.row, x0-window.col:x1-window.col]
    valid = (d.features.eligible & interior(d.space.shape))[view]
    flags = {"default_rule": d.alarms["rule"][view],
             "calibrated_rule": (fields["rule_margin"] > rule_cut)[view],
             "diurnal_candidate": (fields["diurnal_peak"] > candidate_cut)[view]}
    if "diurnal_radiance" in d.alarms:
        flags["radiance_candidate"] = d.alarms["diurnal_radiance"][view]
    result: dict[str, object] = {}
    for name, selected in masks.items():
        support = selected & valid
        result[name] = {"optical_or_center_candidate_cells": int(selected.sum()),
                        "FY4B_eligible_cells": int(support.sum()),
                        "night_cells": int((support & ~day[view]).sum()),
                        "alerts": {k: int((support & v).sum()) for k, v in flags.items()},
                        "night_alerts": {k: int((support & ~day[view] & v).sum()) for k, v in flags.items()}}
    return result


def catalog_fire_centers(points: list[ReferencePoint], row_clock: np.ndarray, shape: tuple[int, int]) -> Bool:
    """Mark catalog fire centers within 450 seconds of their FY row time."""
    center = np.zeros(shape, dtype=bool)
    for p in points:
        if abs(row_clock[p.row] - p.utc) <= 450:
            center[p.row, p.col] = True
    return center


def weather_fire_exclusion(points: list[ReferencePoint], row_clock: np.ndarray, shape: tuple[int, int]) -> Bool:
    """Remove any catalog fire with a compatible line time and its one-cell neighbors."""
    return binary_dilation(catalog_fire_centers(points, row_clock, shape), structure=np.ones((3, 3), dtype=bool))


def recoverable_fire_neighbors(catalog_centers: Bool, positive: Bool, eligible: Bool) -> Bool:
    """Release eligible neighbors of matched positives outside every other catalog center's buffer."""
    admitted = catalog_centers & positive & eligible
    neighborhood = np.ones((3, 3), dtype=bool)
    near_positive = binary_dilation(admitted, structure=neighborhood)
    protected = binary_dilation(catalog_centers & ~admitted, structure=neighborhood)
    return near_positive & ~protected & eligible & ~positive


def history_fallback_case(d: Decision, land: Bool, background: Bool, positive: Bool) -> dict:
    """Compare four decision gates on the same causally generated evidence fields."""
    from .compare import one_cell_hits

    common = d.features.eligible & interior(d.space.shape) & land
    intermediate = np.isfinite(d.temporal) & (d.days >= 3) & (d.days < 5)
    groups = {"all": common, "finite_3_to_4_days": common & intermediate,
              "other_history_support": common & ~intermediate}
    flags = {name: classify(d.features, d.space, d.space_mad, d.temporal, d.days, d.spectral, config)[0]["rule"] & common
             for name, config in FALLBACK_VARIANTS.items()}
    baseline = flags[FALLBACK_BASELINE]
    if not np.array_equal(baseline, d.alarms["rule"] & common):
        raise ValueError("Default fallback variant differs from the archived rule")
    return {
        name: {"eligible": int(domain.sum()), "background": int((domain & background).sum()),
               "reference": int((domain & positive).sum()),
               "variants": {variant: {"alerts": int((domain & alarm).sum()),
                                      "background_alerts": int((domain & background & alarm).sum()),
                                      "exact": int((domain & positive & alarm).sum()),
                                      "added": int((domain & alarm & ~baseline).sum()),
                                      "removed": int((domain & baseline & ~alarm).sum())}
                            for variant, alarm in flags.items()}}
        for name, domain in groups.items()
    } | {"one_cell": {name: one_cell_hits(np.argwhere(positive), np.argwhere(mask)) for name, mask in flags.items()}}


def replay_weather_background(args: argparse.Namespace) -> None:
    from .viirs_clear_support import sha256

    start, end = args.start, args.end
    if end <= start:
        raise ValueError("End must follow start")
    window = Window(*args.window)
    targets = [s for s in index_scans(args.archive) if start <= s.start < end]
    if not targets or len({s.subpoint for s in targets}) != 1:
        raise ValueError("Weather background needs one nonempty nominal-grid period")
    if args.cloud_dir is not None:
        masks = index_clm(args.cloud_dir)
        missing = [s.start.isoformat() for s in targets if clm_scan_key(s) not in masks]
        if missing:
            raise ValueError(f"Official CLM is missing for target scans: {missing[:4]}")
    lut, coordinates = nav_tile(args.archive, targets[0], window, 1)
    land = inland_mask_from_land_zip(args.weather_land_zip, coordinates, margin_cells=2)
    cutoffs, profile_hash = read_diurnal_profile(args.profile)
    rows: list[dict] = []
    reference_paths = args.history_fallback_references or []
    if reference_paths and not (datetime(2026, 3, 1, tzinfo=timezone.utc) <= start < end <=
                                datetime(2026, 3, 26, tzinfo=timezone.utc)):
        raise ValueError("The history fallback comparison uses unsealed March 2026 observations")

    def observe(decisions: list[Decision], references: list[dict]) -> None:
        span = scan_line_time_span([d.features.data for d in decisions])
        points = load_points(args.points, window, targets[0].subpoint, *span, "all", None) if span else []
        by_scan: dict[str, list[tuple[int, int]]] = {}
        for ref in references:
            if ref["eligible"]:
                by_scan.setdefault(ref["scan_utc"], []).append(
                    (int(ref["row_2km"]) - window.row, int(ref["col_2km"]) - window.col))
        for d in decisions:
            f = d.features
            clock = line_midpoints(f.data.row_start, f.data.row_end)
            within = f.eligible & interior(d.space.shape) & land
            excluded = weather_fire_exclusion(points, clock, within.shape)
            background = within & ~excluded
            warm = parent_to_child(f.data.c13.temperature >= 275)
            day = f.sza < 90
            groups = {"all": background, "day": background & day, "night": background & ~day,
                      "c13_at_least_275k": background & warm}
            summary = {}
            for name, domain in groups.items():
                n = int(domain.sum())
                alerts = {m: int((domain & d.alarms[m]).sum()) for m in ("rule", "diurnal_peak")}
                summary[name] = {"cells": n, "alerts": alerts,
                                 "alert_fraction": {m: k/n if n else None for m, k in alerts.items()}}
            stamp = f.data.scan.start.isoformat()
            row = {"scan_utc": stamp, "eligible_weather_land_cells": int(within.sum()),
                   "excluded_known_fire_and_buffer": int((within & excluded).sum()), "groups": summary}
            if reference_paths:
                positive = np.zeros_like(background)
                for y, x in by_scan.get(stamp, []):
                    positive[y, x] = within[y, x]
                if np.any(background & positive):
                    raise ValueError("Reference fire overlaps the clear-weather background")
                row["history_fallback"] = history_fallback_case(d, land, background, positive)
            rows.append(row)

    with TemporaryDirectory(prefix="fy4b-weather-background-") as scratch:
        run = replay(args.archive, Path(scratch)/"replay", window, start, end, point_paths=reference_paths,
                     confidence="nominal-high" if reference_paths else "high", diagnostic=True, landcover=None, cloud_dir=args.cloud_dir,
                     history_days=args.history_days, score_observer=observe, diurnal_cutoffs=cutoffs)
    totals = {}
    for name in rows[0]["groups"]:
        n = sum(row["groups"][name]["cells"] for row in rows)
        alerts = {m: sum(row["groups"][name]["alerts"][m] for row in rows) for m in ("rule", "diurnal_peak")}
        totals[name] = {"cells": n, "alerts": alerts, "alert_fraction": {m: v/n if n else None for m,v in alerts.items()}}
    if not totals["all"]["cells"]:
        raise ValueError("No inland clear-weather cells in the requested interval")
    report = {"status": "clear_weather_without_catalog_fire", "window": vars(window),
              "target_cloud_source": "official_FY4B_CLM" if args.cloud_dir else "C13_270K_proxy",
              "background_rule": "Eligible inland and no catalog fire within 450 s of the FY row; 3x3 fire exclusion",
              "fire_point_sources": {str(p): sha256(p) for p in args.points},
              "land_zip_sha256": sha256(args.weather_land_zip), "navigation_lut": str(lut),
              "profile_sha256": profile_hash, "screening": run["screening"], "replay_source_sha256": run["source_sha256"],
              "entry_sha256": sha256(Path(__file__)), "scans": rows, "totals": totals}
    if reference_paths:
        report["history_fallback"] = {
            "shared_evidence": "Causal replay with the original alert feedback; variants alter only the decision gate",
            "history_lookback_days": args.history_days,
            "positive_reference_sha256": {str(p): sha256(p) for p in reference_paths},
            "variants": {name: {"minimum_clear_days": t.min_history_days, "tightening_kelvin": t.fallback_tightening}
                         for name, t in FALLBACK_VARIANTS.items()},
        }
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(report, out, indent=2, ensure_ascii=False, allow_nan=False)
        out.write("\n")
    print(args.output, totals["all"], flush=True)


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--cloud-receipt", type=Path)
    cli.add_argument("--optics-receipt", type=Path)
    cli.add_argument("--profile", type=Path, required=True)
    cli.add_argument("--night-rule-calibration", type=Path)
    cli.add_argument("--adaptive-calibration-report", type=Path)
    cli.add_argument("--firemask-receipt", type=Path)
    cli.add_argument("--cloud-dir", type=Path)
    cli.add_argument("--orders", type=int, nargs="+")
    cli.add_argument("--weather-land-zip", type=Path, help="Enable the clear-weather/no-catalog-fire background")
    cli.add_argument("--history-fallback-references", type=Path, nargs="+",
                     help="In weather mode, compare four rule fallback gates with these VIIRS fire tables")
    cli.add_argument("--history-days", type=int, default=10, help="Lookback length for the weather replay")
    cli.add_argument("--points", type=Path, nargs="+")
    cli.add_argument("--window", type=int, nargs=4)
    cli.add_argument("--start", type=parse_utc)
    cli.add_argument("--end", type=parse_utc)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Use a new output file")
    if args.history_fallback_references and not args.weather_land_zip:
        cli.error("History fallback comparison requires the clear-weather background mode")
    if args.history_days < 1 or (args.history_days != 10 and not args.weather_land_zip):
        cli.error("A positive custom history length is supported only in clear-weather background mode")
    if args.weather_land_zip is not None:
        if any(v is None for v in (args.points, args.window, args.start, args.end)):
            cli.error("Weather background requires --points, --window, --start and --end")
        replay_weather_background(args)
        return
    if any(v is None for v in (args.cloud_receipt, args.optics_receipt, args.night_rule_calibration)):
        cli.error("VIIRS control mode requires cloud/optics receipts and a night-rule calibration")
    cloud = json.loads(args.cloud_receipt.read_bytes())
    optic = json.loads(args.optics_receipt.read_bytes())
    if (cloud["role"], optic["role"]) != ("calibration", "calibration"):
        raise ValueError("Expected the March 21 calibration receipts")
    if cloud["final_payloads_read"] or optic["final_payloads_read"]:
        raise ValueError("Receipt is not sealed-test safe")
    night_cal = json.loads(args.night_rule_calibration.read_bytes())
    night_rule = float(night_cal["methods"]["rule_margin"]["develop"]["threshold"])
    (day, peak), profile_hash = read_diurnal_profile(args.profile)
    adaptive = None
    extra_inputs = []
    if args.adaptive_calibration_report is not None:
        source = args.adaptive_calibration_report
        adaptive = float(json.loads(source.read_bytes())["methods"]["radiance_adaptive"]["develop"]["threshold"])
        extra_inputs.append(source)
    fire_by_order = {}
    if args.firemask_receipt is not None:
        path = args.firemask_receipt
        raw = json.loads(path.read_bytes())
        if (raw["role"], raw["date"], raw["final_payloads_read"]) != ("calibration", "2026-03-21", False):
            raise ValueError("Unexpected FireMask support receipt scope")
        fire_by_order = {x["order"]: x for x in raw["scans"]}
        extra_inputs.append(path)
    by_order = {x["queue_order"]: x for x in optic["windows_in_frozen_order"]}
    results = []
    with TemporaryDirectory(prefix="fy4b-negative-support-") as tmp:
        for case in cloud["windows_in_original_frozen_order"]:
            order = case["queue_order"]
            if args.orders and order not in args.orders:
                continue
            w = trial_window(case)
            stamp = case["FY_pair_id"].split("_")[1]
            if not stamp.startswith("20260321"):
                raise ValueError("Only March 21 entries are in scope")
            t0 = datetime.strptime(stamp, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
            masks = control_masks(case, by_order.get(order), fire_by_order.get(order))
            record = {"order": order, "scan_utc": t0.isoformat(), "event": case["event_id"],
                      "nominal_confident_clear_cells": int(masks["nominal_confident_clear"].sum())}

            def observe(ds: list[Decision], _: list[dict[str, object]]) -> None:
                if len(ds) != 1:
                    raise ValueError(f"Expected exactly one nominal scan for order {order}")
                record["tiers"] = evaluate(ds[0], case, w, masks, day, night_rule, peak)

            print("clear control", order, t0.isoformat(), flush=True)
            replay_report = replay(args.archive, Path(tmp) / str(order), w, t0, t0 + timedelta(minutes=1),
                   point_paths=[], confidence="high", diagnostic=True, landcover=None, cloud_dir=args.cloud_dir,
                   history_days=10, score_observer=observe,
                   diurnal_cutoffs=(day, adaptive) if adaptive is not None else None,
                   diurnal_night_method="radiance_adaptive" if adaptive is not None else "compact_peak")
            stamp_iso = record["scan_utc"]
            record["FY_cloud_mask_source"] = next(s["cloud_mask"] for s in replay_report["read_scan_pairs"]
                                                  if s["nominal_start"] == stamp_iso)
            results.append(record)
    inputs = (args.cloud_receipt, args.optics_receipt, args.night_rule_calibration, *extra_inputs)
    report = {"status": "conditional_clear_land_controls",
              "geometric_negative_admission": False,
              "reason": "No independent optical footprint-edge uncertainty bound",
              "source_profile": str(args.profile), "profile_sha256": profile_hash,
              "cutoffs": {"day_rule": day, "night_rule": night_rule, "night_peak": peak, "night_radiance": adaptive},
              "shared_warmup_minutes": 15 if adaptive is not None else 0,
              "inputs_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
              "entry_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "scans": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
