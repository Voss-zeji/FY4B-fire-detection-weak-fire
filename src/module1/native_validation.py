"""Freeze development-only choices, then score the registered native windows without FHS."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.stats import rankdata

from .compare import one_cell_hits
from .control_calibration import relative_scores
from .inland import inland_mask_from_land_zip
from .landcover import write_landcover
from .learn import get_frames
from .native_models import METHODS, learned_scores, load_forests, load_networks, load_samples, signal_support
from .negative_support import weather_fire_exclusion
from .observations import (Window, clm_scan_key, index_clm, index_scans, line_midpoints,
                           nav_tile, read_clm, read_line_midpoints, scan_line_time_span)
from .reference import load_points
from .rule import (Thresholds, interior, parse_utc, read_diurnal_profile, reference_matches,
                   replay, score_fields, write_records)
from .supervised import assess, background_cutoffs, clm_edge_scores, encode_temporal_residuals
from .viirs_clear_support import sha256


def choose_candidate(arms: dict, phase: str) -> dict:
    """Rank three fixed buffers on development days only. Never fit on verification data."""
    ranked = []
    support = None
    for radius, method in enumerate(("physical", "clm_edge_1", "clm_edge_2")):
        trial = arms[method]["1000"]
        row = trial["holdout"]["totals"]
        counts = row["background"], row["positive"]
        if min(counts) <= 0 or (support is not None and counts != support):
            raise ValueError("Expected common, nonempty development denominators")
        support = counts
        if trial["cutoff"] is not None and row["false_alerts"] * 1000 <= row["background"]:
            ranked.append((-row["exact"], -row["one_cell"], radius, method))
    _, _, radius, method = min(ranked) if ranked else (0, 0, 0, "physical")
    cross = "compact_peak" if phase == "day" else "rule_margin"
    thresholds = {"selected": arms[method]["1000"]["cutoff"],
                  "sensitivity": arms[method]["5000"]["cutoff"],
                  "spatial": arms["spatial"]["1000"]["cutoff"],
                  "cross": arms[cross]["1000"]["cutoff"],
                  "original": arms["physical"]["existing_locked"]["cutoff"]}
    if any(v is None or not np.isfinite(v) for v in thresholds.values()):
        raise ValueError(f"No finite calibrated cutoff for {phase}")
    return {"method": method, "radius": radius, "cross_method": cross,
            "development_budget_met": bool(ranked), "cutoffs": thresholds}


def guarded_ranks(relative, anomaly, eligible):
    """Rank only from imagery. Require a warm center and a distinct thermal peak."""
    center = relative["relative_consensus"]
    valid = eligible & np.isfinite(center)
    neighborhood = maximum_filter(np.where(valid, anomaly, -np.inf), size=3, mode="constant", cval=-np.inf)
    gate = valid & (anomaly >= 1.5) & (neighborhood >= 3) & (relative["relative_peak"] > 1)
    result = {}
    for name, field in (("center_rank", center), ("local_rank", relative["nearby_consensus"])):
        values = np.full_like(center, -np.inf)
        n = int(valid.sum())
        if n >= 64:
            values[valid] = (rankdata(field[valid], method="average") - .5) / n
            values[~gate] = -np.inf
        result[name] = values
    return result


def calibrate_context(args):
    """Check a second, scene-relative family on development data with existing fixed models."""
    manifests = [args.calibration, *args.additional]
    comparison = json.loads(args.comparison.read_bytes())
    if comparison["manifests"] != {p.name: sha256(p) for p in manifests}:
        raise ValueError("Development manifests do not match the fitted networks")
    datasets, _ = load_samples(zip(manifests, args.sample_dirs, strict=True))
    nets, forests, coefficients = load_detectors(comparison, args.weights)
    report = {"comparison_sha256": sha256(args.comparison),
              "scoring_sha256": sha256(Path(__file__).with_name("control_calibration.py")),
              "mode": "rank" if args.rank_report else "conservative" if args.conservative else "scene", "results": {}}
    for phase, cohorts in datasets.items():
        calibration, holdout = cohorts["calibration"], cohorts["holdout"]
        for s in calibration + holdout:
            scores = learned_scores(s.frame, s.temporal_fine, coefficients[phase], nets, forests[phase])
            scores.update(s.frame.baseline)
            relative = relative_scores(scores, s.frame.eligible, phase)
            if args.rank_report:
                relative = guarded_ranks(relative, s.frame.fine[1] * 8, s.frame.eligible)
            s.frame.baseline.update(scores)
            s.frame.baseline.update(relative)
        methods = (*METHODS, *relative) if report["mode"] == "conservative" else relative
        rates = {"conservative": (250, 500), "scene": (1000, 5000), "rank": (250, 500, 1000, 5000)}[report["mode"]]
        cutoffs = background_cutoffs(calibration, methods, rates)
        phase_result = report["results"][phase] = {}
        for name, levels in cutoffs.items():
            phase_result[name] = {}
            for ppm, cutoff in levels.items():
                result = assess(holdout, name, cutoff)
                phase_result[name][ppm] = {"cutoff": cutoff, "holdout": result["totals"],
                                           "calibration": assess(calibration, name, cutoff)["totals"]}
                if report["mode"] != "conservative":
                    phase_result[name][ppm]["scans"] = result["scans"]
                detail = result["totals"]
                print(phase, name, ppm, detail["exact"], detail["one_cell"], detail["false_alerts"], flush=True)
    save(args.rank_report or args.conservative or args.context, report)


def choose_model(arms, phase, original):
    """Use 0.1%-calibrated thresholds only; do not retune using the development holdout."""
    ranked, support, cutoffs = [], set(), {}
    for priority, name in enumerate((*METHODS, *(n for n in arms if n not in METHODS))):
        trial = arms[name]["1000"]
        row = trial["holdout"]
        support.add((row["positive"], row["background"]))
        if not min(row["positive"], row["background"]) > 0:
            raise ValueError("Missing development support")
        limit = trial["cutoff"]
        if limit is None or not np.isfinite(limit):
            raise ValueError(f"Missing cutoff for {name}")
        cutoffs[name] = limit
        for ppm in ("1000", "500", "250"):
            if ppm not in arms[name]:
                continue
            candidate = arms[name][ppm]
            row = candidate["holdout"]
            support.add((row["positive"], row["background"]))
            if not np.isfinite(candidate["cutoff"]) or candidate["cutoff"] < limit:
                raise ValueError("Invalid conservative cutoff")
            if row["false_alerts"] * 1000 <= row["background"]:
                ranked.append((-row["exact"], -row["one_cell"], row["false_alerts"], priority, name, -int(ppm)))
    if len(support) != 1:
        raise ValueError("Development denominators differ")
    method, budget = min(ranked)[-2:] if ranked else ("physical", -1000)
    relaxed = arms[method]["5000"]["cutoff"]
    if relaxed is None or not np.isfinite(relaxed):
        raise ValueError("Missing sensitivity cutoff")
    cutoffs.update(selected=arms[method][str(-budget)]["cutoff"], sensitivity=relaxed, original=original)
    return {"method": method, "cross_method": "compact_peak" if phase == "day" else "rule_margin",
            "calibration_ppm": -budget, "development_budget_met": bool(ranked), "cutoffs": cutoffs}


def freeze(args, registration: dict) -> dict:
    development = json.loads(args.calibration.read_bytes())
    if (development["experiment"] != "official_clm_edge_buffers"
            or development["cloud_source"] != "official target CLM"
            or development["phase"] != "day_night"):
        raise ValueError("Expected the two-phase official CLM calibration")
    manifests = [args.calibration, *args.additional]
    reports = [development] + [json.loads(p.read_bytes()) for p in args.additional]
    receipts = [r for report in reports for r in report["receipts"]]
    boundary = parse_utc("2026-03-26T00:00:00Z")
    for phase in ("day", "night"):
        rows = [r for r in receipts if r["phase"] == phase]
        if not {"calibration", "holdout"} <= {r["cohort"] for r in rows}:
            raise ValueError("Both calibration and development holdout are required")
        if (max(parse_utc(r["end"]) for r in rows if r["cohort"] == "calibration")
                > min(parse_utc(r["start"]) for r in rows if r["cohort"] == "holdout")):
            raise ValueError("Calibration and holdout overlap")
        for row in rows:
            if not parse_utc(row["start"]) < parse_utc(row["end"]) <= boundary:
                raise ValueError("Development overlaps the independent period")
            if not row["target_scans"] or any(not parse_utc(row["start"]) <= parse_utc(t) <
                                               parse_utc(row["end"]) for t in row["target_scans"]):
                raise ValueError("Missing or misplaced development scans")
    original, profile_hash = read_diurnal_profile(args.profile)
    source = registration["land_and_catalog_preflight"]
    points = registration["source_point_tables_sha256"]
    if (profile_hash != development["profile_sha256"] or profile_hash != registration["profile_sha256"]
            or tuple(registration["trial_day_night_thresholds"]) != original
            or sha256(args.land_zip) != source["land_sha256"] or sha256(args.modis_zip) != source["modis_sha256"]
            or any(development[k] != source[k] for k in ("land_sha256", "modis_sha256"))
            or development["viirs_sha256"] != points or any(sha256(Path(p)) != h for p, h in points.items())):
        raise ValueError("Profile, reference or surface inputs differ from registration")
    modules = ("native_validation", "rule", "observations", "reference", "inland", "landcover",
               "supervised", "negative_support", "compare", "control_calibration",
               "native_models", "network", "learn")
    code = {name: sha256(Path(__file__).with_name(name + ".py")) for name in modules}
    if any(r["entry_sha256"] != code["supervised"] for r in reports) or any(
            h != code[Path(name).stem] for row in receipts for name, h in row["sources"].items()):
        raise ValueError("Development replay code changed")
    if args.comparison:
        evaluation = json.loads(args.comparison.read_bytes())
        if (evaluation["manifests"] != {p.name: sha256(p) for p in manifests}
                or any(code[k] != v for k, v in evaluation["code"].items())
                or any(development[k] != v for k, v in evaluation["inputs"].items())):
            raise ValueError("Model comparison does not match development inputs or code")
        if args.context:
            adaptive = json.loads(args.context.read_bytes())
            if (adaptive["comparison_sha256"] != sha256(args.comparison)
                    or adaptive["scoring_sha256"] != code["control_calibration"]):
                raise ValueError("Scene adjustment uses different models or scoring")
            for phase, methods in adaptive["results"].items():
                if set(methods) != {"relative_peak", "relative_consensus", "nearby_consensus"}:
                    raise ValueError("Unexpected set of scene adjustments")
                evaluation["results"][phase].update(methods)
        if args.conservative:
            controls = json.loads(args.conservative.read_bytes())
            if (controls["mode"] != "conservative" or controls["comparison_sha256"] != sha256(args.comparison)
                    or controls["scoring_sha256"] != code["control_calibration"]):
                raise ValueError("Conservative cutoffs use different models or scoring")
            for phase, methods in controls["results"].items():
                if set(methods) != set(evaluation["results"][phase]):
                    raise ValueError("Mismatched conservative controls")
                for method, rates in methods.items():
                    if set(rates) != {"250", "500"}:
                        raise ValueError("Unexpected calibration levels")
                    evaluation["results"][phase][method].update(rates)
        if args.rank_report:
            ranks = json.loads(args.rank_report.read_bytes())
            if (not args.context or ranks["mode"] != "rank" or ranks["comparison_sha256"] != sha256(args.comparison)
                    or ranks["scoring_sha256"] != code["control_calibration"]):
                raise ValueError("Rank controls do not match this comparison")
            for phase, methods in ranks["results"].items():
                if set(methods) != {"center_rank", "local_rank"}:
                    raise ValueError("Unexpected rank methods")
                evaluation["results"][phase].update(methods)
        return {"scope": "Offline 2 km active-fire candidates. No FHS or latency inference.",
                "source_sha256": code, "registration_sha256": sha256(args.registration),
                "land_sha256": source["land_sha256"], "comparison_sha256": sha256(args.comparison),
                "context_sha256": sha256(args.context) if args.context else None,
                "conservative_sha256": sha256(args.conservative) if args.conservative else None,
                "rank_sha256": sha256(args.rank_report) if args.rank_report else None,
                "networks": evaluation["networks"], "coefficients": evaluation["coefficients"],
                "selection": "Pooled 0.1% development budget, then exact, one-cell, fewer alerts, priority order",
                **{phase: choose_model(evaluation["results"][phase], phase, original[i])
                   for i, phase in enumerate(("day", "night"))}}
    if args.additional:
        raise ValueError("Additional windows require the fitted comparison")
    return {"scope": "Offline native 2 km. No FHS or operational latency inference.",
            "calibration_sha256": sha256(args.calibration), "registration_sha256": sha256(args.registration),
            "source_sha256": code, "profile_sha256": profile_hash,
            "selection": "0.1% calibration budget. Prefer same-cell, then one-cell, then smaller radius. "
                         "If all over budget on development holdout, radius 0 is exploratory.",
            "day": choose_candidate(development["results"]["day"], "day"),
            "night": choose_candidate(development["results"]["night"], "night")}


def measure(alerts: np.ndarray, background: np.ndarray, references: dict) -> dict:
    n = int(background.sum())
    active = np.argwhere(alerts)
    count = int((alerts & background).sum())
    result = {"alerts": len(active), "background": n, "background_alerts": count,
              "background_rate": count / n if n else None, "reference": {}}
    for name, mask in references.items():
        positive = int(mask.sum())
        result["reference"][name] = {
            "positive": positive, "exact": int((alerts & mask).sum()),
            "one_cell": one_cell_hits(np.argwhere(mask), active),
            "supported": bool(n and positive)}
    return result


def registered_cases(registration, scans, masks):
    """Reject substitutions before reading any image values."""
    by_name = {s.fine.name: s for s in scans}
    expected = {(r["phase"], r["nominal_utc"], tuple(r["window_2km"]))
                for r in registration["land_and_catalog_preflight"]["cases"]}
    cases = []
    seen = set()
    for group, targets in (("main", registration["targets"]),
                           ("night_supplement", registration["night_supplement"]["targets"])):
        for target in targets:
            start = parse_utc(target["nominal_utc"])
            phase = target["phase"]
            if (phase, target["nominal_utc"], tuple(target["window_2km"])) not in expected:
                raise ValueError("Window or phase differs from the registered preflight")
            if (start.date().isoformat() not in ("2026-03-28", "2026-03-30") or start in seen
                    or phase not in ("day", "night") or (group == "night_supplement" and phase != "night")):
                raise ValueError("Invalid or repeated evaluation date or phase")
            seen.add(start)
            scan = by_name.get(target["fine_input_name"])
            if (scan is None or scan.start != start or scan.coarse.name != target["coarse_input_name"]
                    or scan.nominal_end != parse_utc(target["nominal_end_utc"]) or scan.subpoint != target["subpoint"]):
                raise ValueError(f"Registered L1 pair missing: {start}")
            mask = masks.get(clm_scan_key(scan))
            if mask is None or mask.name != target["requested_products"]["CLM"]:
                raise ValueError(f"Registered CLM missing: {start}")
            cases.append((group, phase, scan, mask, Window(*target["window_2km"])))
    if len(cases) != 6 or len({(g, p, s.start.date()) for g, p, s, _, _ in cases}) != 6:
        raise ValueError("Expected one day, one night and one supplemental window per date")
    return cases


def load_detectors(lock, weights):
    if "networks" not in lock:
        return None
    import torch
    torch.set_num_threads(3)
    if weights is None:
        raise ValueError("Provide the local checkpoint directory with --weights")
    nets = load_networks(lock["networks"], weights, "cuda" if torch.cuda.is_available() else "cpu")
    return nets, load_forests(lock["coefficients"], weights), lock["coefficients"]


def detector_fields(decision, window, mask, phase, plan, detectors):
    """Label-free path shared by inference and the independent comparison."""
    f = decision.features
    domain = interior(f.eligible.shape) & f.eligible & ((f.sza < 90) == (phase == "day"))
    if not domain.any():
        empty = np.full(domain.shape, -np.inf, dtype="f4")
        return domain, dict.fromkeys(plan["cutoffs"], empty)
    fields = score_fields(decision, Thresholds())
    physical = fields["diurnal_peak"]
    excluded, _ = read_clm(mask, f.data.scan, window, offline=True)
    scores = {"original": physical, "physical": physical, "spatial": fields["spatial"],
              "cross": fields[plan["cross_method"]], **clm_edge_scores(physical, excluded)}
    if detectors is not None:
        nets, forests, coefficients = detectors
        frame, = get_frames([decision], [], window)
        frame.eligible &= domain
        temporal = encode_temporal_residuals(decision.temporal_residuals)
        scores.update(learned_scores(frame, temporal, coefficients[phase], nets, forests[phase]))
        if "relative_peak" in plan["cutoffs"]:
            scores.update(relative_scores(scores, domain, phase))
        if "center_rank" in plan["cutoffs"]:
            scores.update(guarded_ranks(scores, frame.fine[1] * 8, domain))
    scores["selected"] = scores["sensitivity"] = scores[plan["method"]]
    return domain, scores


def selected_rows(decision, domain, scores, phase, plan, window, coordinates):
    cutoff = plan["cutoffs"]["selected"]
    data = decision.features.data
    for r, c in zip(*np.nonzero(domain & (scores["selected"] > cutoff))):
        yield {"scan_utc": data.scan.start.isoformat(), "phase": phase, "method": plan["method"],
               "row_2km": int(r) + window.row, "col_2km": int(c) + window.col,
               "latitude": round(float(coordinates[r, c, 0]), 6), "longitude": round(float(coordinates[r, c, 1]), 6),
               "score": float(scores["selected"][r, c]), "cutoff": cutoff,
               "c07_k": float(data.c07.temperature[r, c])}


def detect(args, lock, scans, masks, detectors):
    scan, = [s for s in scans if s.start == args.detect]
    mask = masks[clm_scan_key(scan)]
    window = Window(*args.window)
    _, coords = nav_tile(args.archive, scan, window, 1)
    detections, valid = [], {}

    def capture(decisions, _):
        decision, = decisions
        for phase in ("day", "night"):
            domain, fields = detector_fields(decision, window, mask, phase, lock[phase], detectors)
            valid[phase] = int(domain.sum())
            detections.extend(selected_rows(decision, domain, fields, phase, lock[phase], window, coords))

    with TemporaryDirectory(prefix="fy4b-inference-") as temp:
        cover = Path(temp) / "land.npy"
        write_landcover(cover, window, inland_mask_from_land_zip(args.land_zip, coords, margin_cells=2))
        report = replay(args.archive, Path(temp) / "replay", window, scan.start, scan.start + timedelta(minutes=1),
                        point_paths=[], confidence="high", diagnostic=False, offline_clm=True,
                        landcover=cover, cloud_dir=args.cloud_dir, history_days=10,
                        include_temporal_residuals=True, score_observer=capture)
    args.output.mkdir(exist_ok=False)
    save(args.output / "summary.json", {"lock_sha256": sha256(args.lock), "scan": scan.start.isoformat(),
         "window": vars(window), "eligible": valid, "candidates": len(detections),
         "observation": report["observations"][0], "cloud": mask.name,
         "excluded_history": [r["nominal_start"] for r in report["read_scan_pairs"] if not r["history_ok"]]})
    if detections:
        write_records(args.output / "candidates.csv", detections)
    print(args.output, valid, len(detections))


def score_case(args, case, plan, scans, points, scratch, detectors):
    group, phase, scan, mask, window = case
    _, coordinates = nav_tile(args.archive, scan, window, 1)
    land = inland_mask_from_land_zip(args.land_zip, coordinates, margin_cells=2)
    cover = scratch / "land.npy"
    write_landcover(cover, window, land)
    row = {"scan_utc": scan.start.isoformat(), "phase": phase, "group": group, "window": vars(window),
           "l1": [scan.fine.name, scan.coarse.name], "clm": mask.name, "clm_sha256": sha256(mask)}
    detections = []

    def capture(decisions, broad):
        decision, = decisions
        f = decision.features
        core = interior(land.shape)
        domain, scores = detector_fields(decision, window, mask, phase, plan, detectors)
        detections.extend(selected_rows(decision, domain, scores, phase, plan, window, coordinates))
        span = scan_line_time_span([f.data])
        if span is None:
            raise ValueError(f"No usable row times for {scan.start}")
        adjacent = {s.start: read_line_midpoints(s, window) for s in scans
                    if s.start != scan.start and s.subpoint == scan.subpoint
                    and s.start <= span[1] + timedelta(seconds=450)
                    and s.nominal_end >= span[0] - timedelta(seconds=450)}

        def matched(paths):
            refs = load_points(paths, window, scan.subpoint, *span, "high", 0)
            return reference_matches(refs, decisions, core, window, adjacent)

        def grid(records):
            cells = np.zeros_like(domain)
            for ref in records:
                cells[ref["row_2km"] - window.row, ref["col_2km"] - window.col] = True
            return cells & domain

        refs = {"viirs_nominal_high": grid(broad), "viirs_high": grid(matched(points)),
                "modis_high": grid(matched([args.modis_zip])),
                "viirs_within_300s": grid(r for r in broad if abs(r["agri_line_offset_s"]) <= 300)}
        for band in ("<10", "10-<30", ">=30", "missing"):
            refs["frp_" + band] = grid(r for r in broad if r["same_platform_minute_frp_group"] == band)
        all_fire = load_points([*points, args.modis_zip], window, scan.subpoint, *span, "all", None)
        clock = line_midpoints(f.data.row_start, f.data.row_end)
        background = domain & ~weather_fire_exclusion(all_fire, clock, land.shape)
        if np.any(background & (refs["viirs_nominal_high"] | refs["modis_high"])):
            raise ValueError("Reference contamination in the background")
        refs["viirs_vza_under45"] = refs["viirs_nominal_high"] & (f.vza < 45)
        refs["viirs_vza_45plus"] = refs["viirs_nominal_high"] & (f.vza >= 45)
        row["c07_spatial_anomaly"] = signal_support(decision.space, domain, background, refs)
        row.update(eligible=int(domain.sum()), valid_history=int((domain & (decision.days >= 3)).sum()),
                   target_clock_valid=f.history_ok, methods={})
        for method, cutoff in plan["cutoffs"].items():
            alarms = domain & (scores[method] > cutoff)
            row["methods"][method] = measure(alarms, background, refs)

    report = replay(args.archive, scratch / "replay", window, scan.start, scan.start + timedelta(minutes=1),
                    point_paths=points, confidence="nominal-high", diagnostic=False, offline_clm=True,
                    landcover=cover, cloud_dir=args.cloud_dir, history_days=10, score_observer=capture,
                    include_temporal_residuals=detectors is not None)
    row["excluded_history"] = [r["nominal_start"] for r in report["read_scan_pairs"] if not r["history_ok"]]
    row["adjacent_clocks"] = [Path(r["path"]).name for r in report["reference_adjacent_scan_clocks"]]
    return row, detections


def save(path, payload):
    data = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(data + "\n")


def comparison_rows(records):
    rows = []
    for result in records:
        for method, metrics in result["methods"].items():
            row = {k: result[k] for k in ("phase", "group", "scan_utc", "eligible", "valid_history")}
            row["method"] = method
            row.update({k: metrics[k] for k in ("alerts", "background", "background_alerts", "background_rate")})
            for group, values in metrics["reference"].items():
                for key in ("positive", "exact", "one_cell"):
                    row[group + "_" + key] = values[key]
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "cloud-dir", "land-zip"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("modis-zip", "profile", "registration", "calibration", "comparison", "weights", "lock",
                 "context", "conservative", "rank-report"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--sample-dirs", type=Path, nargs="+",
                        help="Only calibrate scene-relative scoring from these development tensors")
    parser.add_argument("--additional", type=Path, nargs="+", default=[])
    parser.add_argument("--detect", type=parse_utc, help="Run a nominal UTC scan without reference catalogs")
    parser.add_argument("--window", nargs=4, type=int, metavar=("ROW", "COL", "HEIGHT", "WIDTH"))
    parser.add_argument("--output", type=Path, help="Without this option only create the lock. Use a new directory.")
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1, help="Parallel independent windows")
    args = parser.parse_args()
    if args.sample_dirs:
        if (not all((args.context, args.comparison, args.calibration, args.weights))
                or (args.rank_report or args.conservative or args.context).exists()):
            parser.error("Provide a new context output, fixed comparison, weights and development calibration")
        calibrate_context(args)
        return
    if not args.lock:
        parser.error("--lock is required for freezing, validation or detection")
    if args.detect:
        if not args.window or not args.output or args.output.exists():
            parser.error("--detect needs --window and a new --output directory")
        lock = json.loads(args.lock.read_bytes())
        if lock.get("land_sha256") != sha256(args.land_zip) or any(
                sha256(Path(__file__).with_name(k + ".py")) != v for k, v in lock["source_sha256"].items()):
            parser.error("Land mask or source code differs from the locked detector")
        detect(args, lock, index_scans(args.archive), index_clm(args.cloud_dir), load_detectors(lock, args.weights))
        return
    if not all((args.registration, args.modis_zip, args.profile, args.calibration)):
        parser.error("Registration, MODIS ZIP, profile and calibration required for evaluation")
    registration = json.loads(args.registration.read_bytes())
    lock = freeze(args, registration)
    scans = index_scans(args.archive)
    cases = registered_cases(registration, scans, index_clm(args.cloud_dir))
    detectors = load_detectors(lock, args.weights)
    if args.output is None:
        save(args.lock, lock)
        print(args.lock)
        return
    if json.loads(args.lock.read_bytes()) != lock:
        parser.error("Lock mismatch. Do not evaluate changed settings on registered windows.")
    args.output.mkdir(exist_ok=True)
    digest = sha256(args.lock)
    points = [Path(p) for p in registration["source_point_tables_sha256"]]
    def evaluate_case(case):
        path = args.output / (case[2].start.strftime("%Y%m%d_%H%M") + ".json")
        if path.exists():
            saved = json.loads(path.read_bytes())
            if (saved["lock_sha256"] != digest or saved["scan_utc"] != case[2].start.isoformat()
                    or saved["clm_sha256"] != sha256(case[3]) or saved["window"] != vars(case[4])):
                parser.error(f"Existing result from a different plan: {path}")
            return saved
        with TemporaryDirectory(prefix="fy4b-native-") as temp:
            metrics, detections = score_case(args, case, lock[case[1]], scans, points, Path(temp), detectors)
        result = {"lock_sha256": digest, **metrics, "detections": detections}
        save(path, result)
        print(path, len(detections), flush=True)
        return result

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(evaluate_case, cases))
    candidates = [item for r in records for item in r["detections"]]
    table = args.output / "candidates.csv"
    if candidates and not table.exists():
        write_records(table, candidates)
    comparison = args.output / "comparison.csv"
    if not comparison.exists():
        write_records(comparison, comparison_rows(records))


if __name__ == "__main__":
    main()
