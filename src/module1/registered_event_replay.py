"""Compare frozen fire rankings on a pre-existing registry of VIIRS events."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
from scipy.ndimage import maximum_filter

from .compare import budget_threshold
from .observations import FULL_SIZE, Window, index_scans, line_midpoints, scalar
from .radiance_evidence import radiance_contrast, radiance_evidence
from .reference import project_elevated_grid, project_grid
from .rule import (HALO, Decision, Thresholds, interior, read_diurnal_profile, replay, score_fields,
                   timestamp_text, vza_routed_night_margin)
from .viirs_clear_support import SCAN_LINES, scan_clock, sha256


DATES = {"2026-03-10", "2026-03-21"}
NATIVE_TILE = 180
RATE = 1300


def select_cases(registry: dict, nav: np.ndarray, available_scans: set[str]) -> list[dict]:
    """Select scenes from registered support and nominal geometry only."""
    from math import acos, cos, degrees, radians, sqrt

    groups: dict[tuple[str, int, int], dict] = {}
    for event in registry["events"]:
        candidates: dict[tuple[str, int, int], list[dict]] = defaultdict(list)
        if event["day"] not in DATES:
            continue
        for member in event["members"]:
            if not member.get("joint_raw_preflight_pass") or member.get("raw_fire_mask") not in (8, 9):
                continue
            if max(map(abs, member["scan_delta_seconds"])) > 300:
                continue
            stamp = member["pair_id"].split("_")[1]
            if stamp not in available_scans:
                continue
            row, col = member["nominal_fy_row_col"]
            r, c = row // NATIVE_TILE * NATIVE_TILE, col // NATIVE_TILE * NATIVE_TILE
            if (min(row-r, col-c, r+NATIVE_TILE-1-row, c+NATIVE_TILE-1-col) < HALO
                or max(r, c) + NATIVE_TILE > FULL_SIZE):
                continue
            lat, lon = map(float, nav[row, col])
            if not (-90 <= lat <= 90 and -180 <= lon <= 180):
                continue
            time = datetime.strptime(stamp, "%Y%m%d%H%M%S")
            local = (time.hour + time.minute / 60 + lon / 15) % 24
            cosine = cos(radians(lat)) * cos(radians(lon - 105))
            angle = degrees(acos((cosine - .1513) / sqrt(1 + .1513**2 - 2*.1513*cosine)))
            if not (local < 5 or local > 19) or angle >= 78:
                continue
            candidates[(stamp, r, c)].append({**member, "nominal_vza_deg": angle})
        if candidates:
            key = min(candidates, key=lambda k: (-len(candidates[k]), k))
            stamp, row, col = key
            chosen = groups.setdefault(key, {"date": event["day"], "stamp": stamp,
                                             "window": [row, col, NATIVE_TILE, NATIVE_TILE], "events": {}})
            chosen["events"][event["event_id"]] = candidates[key]

    selected = []
    for day in sorted(DATES):
        pool = [case for case in groups.values() if case["date"] == day]
        by_quality = sorted(pool, key=lambda case: (-len(case["events"]), case["stamp"], case["window"]))
        lower = []
        higher = []
        for case in by_quality:
            angles = [m["nominal_vza_deg"] for members in case["events"].values() for m in members]
            subgroup = higher if np.median(angles) >= 45 else lower
            # Prioritize different geographic tiles; avoid repeat snapshots of the same background.
            if len(subgroup) < 3 and all(previous["window"] != case["window"] for previous in subgroup):
                subgroup.append(case)
        selected.extend(lower + higher)
    return selected


def actual_members(case: dict, sources: dict[str, dict], subpoint: str,
                   verified: set[Path], *, terrain_offsets_m: dict[str, float] | None = None
                   ) -> tuple[dict[str, list[dict]], list[dict]]:
    result = defaultdict(list)
    checks = {}
    grouped = defaultdict(list)
    for event, members in case["events"].items():
        for member in members:
            grouped[tuple(member["files"])].append((event, member))
    for names, records in grouped.items():
        fire_name, geo_name = names
        fire, geo = map(lambda n: Path(sources[n]["path"]), names)
        for path in (fire, geo):
            source = sources[path.name]
            if path not in verified:
                if (not any(day in path.name for day in (".A2026069.", ".A2026080."))
                    or sha256(path) != source["sha256"]):
                    raise ValueError(f"Unregistered calibration file: {path.name}")
                verified.add(path)
            checks[path.name] = source
        with h5py.File(geo) as g, h5py.File(fire) as f:
            if geo_name not in str(f.attrs["InputPointer"]):
                raise ValueError(f"VIIRS geolocation is unrelated to {fire_name}")
            start, end, good_scan = scan_clock(g)
            native = g["geolocation_data"]
            power = {(int(r), int(c)): float(fr) for r, c, fr in zip(f["FP_line"][:], f["FP_sample"][:],
                                                                   f["FP_power"][:], strict=True)}
            for event, m in records:
                r, c = m["viirs_pixel_row_col"]
                index = r // SCAN_LINES
                if (not good_scan[index] or native["quality_flag"][r, c] != 0
                    or int(f["fire mask"][r, c]) != m["raw_fire_mask"]
                    or int(f["algorithm QA"][r, c]) != m["algorithm_QA"]):
                    continue
                lat, lon = float(native["latitude"][r, c]), float(native["longitude"][r, c])
                yg, xg = project_grid(np.array([lon]), np.array([lat]), subpoint)
                if not (np.isfinite(yg[0]) and np.isfinite(xg[0])):
                    continue
                target = [int(np.floor(yg[0]+.5)), int(np.floor(xg[0]+.5))]
                frp = power.get((r, c))
                member = {"point_index": m["point_index"], "row_col": target,
                          "nominal_projected_center": [float(yg[0]), float(xg[0])],
                          "raw_fire_mask": m["raw_fire_mask"],
                          "frp_mw": frp if frp is not None and np.isfinite(frp) and frp > 0 else None,
                          "viirs_scan_utc_seconds": [float(start[index]), float(end[index])]}
                if terrain_offsets_m is not None:
                    height = terrain_height_m(native["height"], r, c)
                    member["viirs_lon_lat"] = [lon, lat]
                    member["viirs_terrain_height_m"] = height
                    member["terrain_scenario_centers"] = {}
                    if height is not None:
                        for name, offset in terrain_offsets_m.items():
                            ty, tx = project_elevated_grid(np.array([lon]), np.array([lat]),
                                                           np.array([height+offset]), subpoint)
                            member["terrain_scenario_centers"][name] = [float(ty[0]), float(tx[0])]
                result[event].append(member)
    return dict(result), list(checks.values())


def terrain_height_m(dataset: h5py.Dataset, row: int, col: int) -> float | None:
    if dataset.attrs["units"] not in (b"meters", "meters"):
        raise ValueError("Unexpected VIIRS terrain height unit")
    raw = float(dataset[row, col])
    if (raw == scalar(dataset.attrs["_FillValue"])
        or not scalar(dataset.attrs["valid_min"]) <= raw <= scalar(dataset.attrs["valid_max"])):
        return None
    return raw * scalar(dataset.attrs["scale_factor"]) + scalar(dataset.attrs["add_offset"])


def registered_anchors(decision, window, members, eligible):
    features = decision.features
    clock = line_midpoints(features.data.row_start, features.data.row_end)
    usable = defaultdict(list)
    ownership: dict[tuple[int,int], set[str]] = defaultdict(set)
    for event, references in members.items():
        for ref in references:
            r, c = (ref["row_col"][0]-window.row, ref["row_col"][1]-window.col)
            start, end = ref["viirs_scan_utc_seconds"]
            if (0 <= r < window.height and 0 <= c < window.width and eligible[r,c]
                and start >= clock[r]-300 and end <= clock[r]+300):
                ownership[(r,c)].add(event)
                usable[event].append((r,c,ref))
    truth = {name: [(r,c,p) for r,c,p in values if len(ownership[(r,c)]) == 1] for name, values in usable.items()}
    return truth, ownership


def evaluate_tile(decision: Decision, window: Window, members: dict[str, list[dict]],
                  old_cutoff: float, new_cutoff: float, *, gate_vza_deg: float | None = None,
                  compare_c07: bool = False) -> dict:
    features = decision.features
    eligible = features.eligible & interior(decision.space.shape) & (features.sza >= 90)
    fields = [score_fields(decision, Thresholds())]
    if eligible.any():
        radiance_evidence([decision], fields)
    scores = {"peak": fields[0]["diurnal_peak"],
              "adaptive": fields[0].get("radiance_adaptive", np.full_like(decision.space, -np.inf))}
    truth, ownership = registered_anchors(decision, window, members, eligible)
    fixed = {"peak": old_cutoff, "adaptive": new_cutoff}
    alert_counts = {}
    by_event: dict[str, dict] = {}
    for event in members:
        accepted = truth.get(event, [])
        powers = [p["frp_mw"] for _,_,p in accepted if p["frp_mw"] is not None]
        by_event[event] = {"reference_members": len(members[event]), "matched_members": len(accepted),
            "matched_cells": len({(r,c) for r,c,_ in accepted}), "max_native_frp_mw": max(powers, default=None),
            "max_vza_deg": max((float(features.vza[r,c]) for r,c,_ in accepted), default=None), "results": {}}
    for mode in ("locked", "frame_budget"):
        rules = {name: (score, fixed[name]) for name, score in scores.items()}
        if mode == "locked" and gate_vza_deg is not None:
            margin = vza_routed_night_margin(features.vza, scores["peak"], scores["adaptive"],
                                             old_cutoff, new_cutoff, boundary_deg=gate_vza_deg)
            rules["vza_gate"] = (margin, 0.0)
        for name, (score, cutoff) in rules.items():
            if mode == "frame_budget":
                quota = int(eligible.sum() * RATE / 1e6)
                cutoff = budget_threshold(score[eligible], quota) if quota and np.isfinite(score[eligible]).any() else np.inf
            alarms = eligible & (score > cutoff)
            near = maximum_filter(alarms, size=3, mode="constant")
            alert_counts[f"{mode}_{name}"] = int(alarms.sum())
            for e, record in by_event.items():
                approved = truth.get(e, [])
                record["results"][f"{mode}_{name}"] = {"same_cell": any(bool(alarms[r,c]) for r,c,_ in approved),
                   "any_neighbor": any(bool(near[r,c]) for r,c,_ in approved)} if approved else None
    result = {"eligible_night_cells": int(eligible.sum()), "ambiguous_same_cells": sum(len(x)>1 for x in ownership.values()),
              "alerts": alert_counts, "events": by_event}
    if compare_c07:
        result["c07_support"] = c07_support(decision, eligible, truth, alert_counts["locked_peak"])
    return result


def c07_support(decision: Decision, eligible: np.ndarray, truth: dict[str, list[tuple[int, int, dict]]],
                quota: int) -> dict:
    """Quantify C07-only signal and detections at the established peak alert count."""
    result = {}
    contrast = radiance_contrast(decision.features.data.c07, decision.space, decision.space_mad)
    for name, score in (("temperature_excess_k", decision.space), ("normalized_radiance_excess", contrast)):
        # A pure excess detector only considers a positive local anomaly.
        finite = eligible & np.isfinite(score)
        field = np.where(finite, score, -np.inf)
        near = maximum_filter(field, size=3, mode="constant", cval=-np.inf)
        cutoff = max(0., budget_threshold(field[finite], quota)) if quota and finite.any() else np.inf
        q99 = float(np.quantile(field[finite], .99)) if finite.any() else np.inf
        events = {}
        for eid, members in truth.items():
            if not members:
                continue
            same = max(float(field[r,c]) for r,c,_ in members)
            nearby = max(float(near[r,c]) for r,c,_ in members)
            events[eid] = {"same_max": same if np.isfinite(same) else None,
                           "one_cell_max": nearby if np.isfinite(nearby) else None,
                           "same_detection": same > cutoff, "one_cell_detection": nearby > cutoff,
                           "same_upper_one_percent": bool(same >= q99 and np.isfinite(same)),
                           "one_cell_upper_one_percent": bool(nearby >= q99 and np.isfinite(nearby))}
        result[name] = {"finite_cells": int(finite.sum()), "matched_peak_alert_budget": quota,
                        "cutoff": cutoff if np.isfinite(cutoff) else None,
                        "scene_99th_percentile": q99 if np.isfinite(q99) else None,
                        "actual_alerts": int((field > cutoff).sum()), "events": events}
    return result


def paired_summary(records: list[dict], mode: str) -> dict[str, int]:
    bins = defaultdict(int)
    for record in records:
        for event in record["events"].values():
            a = event["results"][mode+"_peak"]
            b = event["results"][mode+"_adaptive"]
            if a is None or b is None:
                bins["no_eligible_reference"] += 1
            else:
                outcome = {(True,True): "both", (True,False): "peak_only",
                           (False,True): "adaptive_only", (False,False): "neither"}
                bins[outcome[(a["same_cell"],b["same_cell"])]] += 1
    return {key:bins[key] for key in ("both", "peak_only", "adaptive_only", "neither", "no_eligible_reference")}


POLICIES = ("strong_only", "weak_immediate", "weak_two_frame")
SCOPES = ("same_grid", "within_one_cell")
REGISTERED_SHA256 = "ef613be1102cfd6c541ea5113583e6c7d5071eab609a6b72e45b5704a255106a"


def watch_events(decisions, case, members, window, t0, weak, strong):
    from .sequence import phase_prior_score, weak_alert_policies

    frames = {d.features.data.scan.start: d for d in decisions}
    anchors = {}
    events = {eid: {"anchor_cells": [], "first_product_available_utc": {
        policy: dict.fromkeys(SCOPES) for policy in POLICIES}, "scope_available": []}
        for eid in case["events"]}
    scores = {}
    eligible = {}
    for stamp, d in frames.items():
        eligible[stamp] = d.features.eligible & interior(d.space.shape) & (d.features.sza >= 90)
        scores[stamp] = score_fields(d, Thresholds())["compact_peak"]
    if t0 in frames:
        anchors, _ = registered_anchors(frames[t0], window, members, eligible[t0])
    for eid, record in events.items():
        cells = sorted({(r,c) for r,c,_ in anchors.get(eid, [])})
        record["anchor_cells"] = [[r+window.row,c+window.col] for r,c in cells]
        record["anchor_available"] = bool(cells)

    scans = []
    for minutes in (-15, 0, 15, 30):
        stamp = t0 + timedelta(minutes=minutes)
        d = frames.get(stamp)
        available = timestamp_text(d.features.data.available) if d else None
        scans.append({"nominal_utc": stamp.isoformat(), "product_available_utc": available})
        if d:
            past = stamp - timedelta(minutes=15)
            prior = (phase_prior_score(frames[past], d, np.where(eligible[past], scores[past], -np.inf))
                     if past in frames else np.full_like(scores[stamp], -np.inf))
            masks = weak_alert_policies(scores[stamp], eligible[stamp], prior,
                                        weak_cutoff=weak, strong_cutoff=strong)
        for eid, record in events.items():
            cells = {(r,c) for r,c,_ in anchors.get(eid, [])}
            neighborhood = {(r+dr,c+dc) for r,c in cells for dr in (-1,0,1) for dc in (-1,0,1)}
            observed = {}
            for scope, points in zip(SCOPES, (cells, neighborhood), strict=True):
                observed[scope] = bool(d and any(eligible[stamp][r,c] for r,c in points))
                if observed[scope]:
                    for policy in POLICIES:
                        first = record["first_product_available_utc"][policy]
                        if any(masks[policy][r,c] for r,c in points):
                            if first[scope] is None or datetime.fromisoformat(available) < datetime.fromisoformat(first[scope]):
                                first[scope] = available
            record["scope_available"].append(observed)
    return {"scans": scans, "events": events}


def registered_watches(args):
    cuts, profile_hash = read_diurnal_profile(args.profile)
    raw = args.registered_watches.read_bytes()
    if hashlib.sha256(raw).hexdigest() != REGISTERED_SHA256:
        raise ValueError("Expected the original retained registered-event receipt")
    registry = json.loads(raw)
    calibration_raw = args.weak_confirmation_report.read_bytes()
    calibration = json.loads(calibration_raw)
    if registry["profile_sha256"] != profile_hash or calibration["profile_sha256"] != profile_hash:
        raise ValueError("Registered watches and weak calibration must match the frozen profile")
    if calibration.get("experiment", "weak_only_confirmation") != "weak_only_confirmation":
        raise ValueError("Expected a weak-only confirmation calibration")
    rows = [(datetime.fromisoformat(row["start"]), datetime.fromisoformat(row["end"]))
            for row in calibration["receipts"] if row["cohort"] == "calibration" and row["phase"] == "night"]
    registrations = [datetime.fromisoformat(tile["FY_nominal_scan_utc"]) for tile in registry["tiles"]
                     if tile["case"]["date"] == "2026-03-21"]
    if not rows or not registrations or any(start >= end for start, end in rows):
        raise ValueError("Expected nonempty calibration and registered watch intervals")
    last_calibration = max(end for _, end in rows)
    first_registration = min(registrations)
    if first_registration - last_calibration < timedelta(hours=48):
        raise ValueError("Night calibration must end at least 48 hours before the first registration")
    thresholds = calibration["results"]["night"]["cutoffs"]
    limits = []
    for name in ("weak", "strong"):
        value = thresholds[name]
        if value is not None and (type(value) not in (float, int) or not np.isfinite(value)):
            raise ValueError(f"Invalid {name} cutoff")
        limits.append(np.inf if value is None else value)
    if limits[0] > limits[1]:
        raise ValueError("Weak cutoff exceeds strong cutoff")

    watches = []
    verified = set()
    with TemporaryDirectory(prefix="fy4b-registered-watches-") as tmp:
        for tile in registry["tiles"]:
            case = tile["case"]
            if case["date"] != "2026-03-21":
                continue
            t0 = datetime.fromisoformat(tile["FY_nominal_scan_utc"])
            if t0.strftime("%Y%m%d%H%M%S") != case["stamp"] or t0.date().isoformat() != case["date"]:
                raise ValueError("Inconsistent registration date")
            window = Window(*case["window"])
            sources = {Path(a["path"]).name: a for a in tile["reference_assets"]}
            members, assets = actual_members(case, sources, "1050", verified)
            watch = {"registered_utc": t0.isoformat(), "window": case["window"], "reference_assets": assets}

            def capture(ds, _):
                if any(d.features.data.scan.subpoint != "1050" for d in ds):
                    raise ValueError("Registered watch requires the original 1050 grid")
                watch.update(watch_events(ds, case, members, window, t0, *limits))

            report = replay(args.archive, Path(tmp)/str(len(watches)), window,
                            t0-timedelta(minutes=30), t0+timedelta(minutes=31),
                            point_paths=[], confidence="high", diagnostic=True, landcover=None,
                            cloud_dir=None, history_days=10, score_observer=capture,
                            diurnal_cutoffs=cuts, diurnal_profile_sha256=profile_hash)
            watch["screening"] = report["screening"]
            watch["source_sha256"] = report["source_sha256"]
            watches.append(watch)
    summary = {}
    for policy in POLICIES:
        summary[policy] = {}
        for scope in SCOPES:
            counts = dict.fromkeys(("unavailable_anchor", "no_immediate_alert", "unchanged", "lost", "delayed"), 0)
            for watch in watches:
                for event in watch["events"].values():
                    first = event["first_product_available_utc"]
                    base, candidate = first["weak_immediate"][scope], first[policy][scope]
                    if not event["anchor_available"]:
                        outcome = "unavailable_anchor"
                    elif base is None:
                        outcome = "no_immediate_alert"
                    elif candidate is None:
                        outcome = "lost"
                    else:
                        outcome = "unchanged" if candidate == base else "delayed"
                    counts[outcome] += 1
            summary[policy][scope] = counts
    return {"status": "Retrospective bounded March 21 registered watches; ignition time is unknown",
            "calibration_utc_intervals": [[start.isoformat(), end.isoformat()] for start, end in rows],
            "hours_from_calibration_end_to_first_registration": (first_registration - last_calibration).total_seconds()/3600,
            "profile_sha256": profile_hash,
            "registered_receipt_sha256": REGISTERED_SHA256,
            "sequence_source_sha256": sha256(Path(__file__).with_name("sequence.py")),
            "scope_available_definition": "At least one eligible night cell in the fixed scope, in scans order",
            "weak_confirmation_sha256": hashlib.sha256(calibration_raw).hexdigest(),
            "source_sha256": sha256(Path(__file__)), "night_cutoffs": {k: thresholds[k] for k in ("weak", "strong")}, "warmup_minutes_relative_to_registration": -30,
            "watches": watches, "relative_to_weak_immediate": summary}


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path, required=True)
    cli.add_argument("--preflight", type=Path)
    cli.add_argument("--registered-watches", type=Path)
    cli.add_argument("--weak-confirmation-report", type=Path)
    cli.add_argument("--profile", type=Path, required=True)
    cli.add_argument("--adaptive-report", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Use a new output file")
    if args.registered_watches or args.weak_confirmation_report:
        if not (args.registered_watches and args.weak_confirmation_report) or args.preflight or args.adaptive_report:
            cli.error("Use --registered-watches with --weak-confirmation-report as a separate mode")
        receipt = registered_watches(args)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(receipt, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
        return
    if not (args.preflight and args.adaptive_report):
        cli.error("Legacy replay requires --preflight and --adaptive-report")
    registry = json.loads(args.preflight.read_bytes())
    if registry["final_payloads_read"] or {e["day"] for e in registry["events"]} != DATES:
        raise ValueError("Only the March 10/21 non-sealed event preflight is supported")
    daytime_and_peak, profile_hash = read_diurnal_profile(args.profile)
    adaptive_cutoff = float(json.loads(args.adaptive_report.read_bytes())["methods"]["radiance_adaptive"]["develop"]["threshold"])
    lut, = (args.archive/"03_定位查找表与压缩原件").glob("FY4B-_DISK_1050E_GEO_NOM_LUT_*_2000M_*/*.raw")
    if lut.stat().st_size != FULL_SIZE * FULL_SIZE * 16:
        raise ValueError("Unexpected nominal 2 km lookup table size")
    coordinates = np.memmap(lut, dtype="<f8", mode="r", shape=(FULL_SIZE,FULL_SIZE,2))
    fy = {s.start.strftime("%Y%m%d%H%M%S"):s for s in index_scans(args.archive) if s.subpoint=="1050"}
    cases = select_cases(registry, coordinates, set(fy))
    if not cases:
        raise ValueError("No registered night events could be associated with this archive")
    sources = {Path(asset["path"]).name:asset for item in registry["raw_inputs"] for asset in item.values()}
    results = []
    verified: set[Path] = set()
    with TemporaryDirectory(prefix="fy4b-registered-events-") as tmp:
        for i, case in enumerate(cases):
            scan = fy[case["stamp"]]
            window = Window(*case["window"])
            members, provenance = actual_members(case, sources, scan.subpoint, verified)
            record = {"case":case, "FY_nominal_scan_utc":scan.start.isoformat(),"reference_assets":provenance}
            print(scan.start.isoformat(),case["window"],list(case["events"]),flush=True)
            def capture(decisions: list[Decision], _: list[dict]) -> None:
                d, = decisions
                record.update(evaluate_tile(d,window,{eid:members.get(eid,[]) for eid in case["events"]},
                                            daytime_and_peak[1],adaptive_cutoff))
            report = replay(args.archive,Path(tmp)/str(i),window,scan.start,scan.start+timedelta(minutes=1),
                            point_paths=[],confidence="high",diagnostic=True,landcover=None,cloud_dir=None,
                            history_days=10,score_observer=capture,
                            diurnal_cutoffs=(daytime_and_peak[0],adaptive_cutoff),diurnal_night_method="radiance_adaptive")
            record["screening"] = report["screening"]
            record["source_sha256"] = report["source_sha256"]
            results.append(record)
    reports = {mode: {"all":paired_summary(results,mode), "dates":{
        day:paired_summary([r for r in results if r["case"]["date"] == day],mode) for day in sorted(DATES)}}
        for mode in ("locked","frame_budget")}
    with args.output.open("x",encoding="utf-8") as stream:
        json.dump({"status":"registered event center-based transfer check; not sealed or ground truth",
                   "prefilter":"dates only March 10 and 21; fixed 180-grid tiles, rank by event count before viewing scores",
                   "profile_sha256":profile_hash,"preflight_sha256":sha256(args.preflight),
                   "adaptive_calibration_sha256":sha256(args.adaptive_report),"source_sha256":sha256(Path(__file__)),
                   "fixed_thresholds":{"peak":daytime_and_peak[1],"adaptive":adaptive_cutoff},"budget_per_million":RATE,
                   "paired":reports,"tiles":results},stream,indent=2,ensure_ascii=False,allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
