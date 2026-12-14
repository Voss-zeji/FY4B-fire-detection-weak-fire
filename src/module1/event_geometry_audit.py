"""Replay registered events with terrain-height and night-score routing diagnostics."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import timedelta
import itertools
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .observations import Window, index_scans
from .registered_event_replay import DATES, actual_members, evaluate_tile
from .rule import NIGHT_ADAPTIVE_VZA_DEG, read_diurnal_profile, replay
from .viirs_clear_support import sha256


HEIGHT_SCENARIOS = {"terrain_minus_100m": -100., "terrain": 0., "terrain_plus_100m": 100.}
GATE_VZA_DEG = NIGHT_ADAPTIVE_VZA_DEG


def remap(members: dict[str, list[dict]], scenario: str) -> tuple[dict[str, list[dict]], dict]:
    transformed = {}
    changes = []
    missing = 0
    for eid, values in members.items():
        updated = []
        for m in values:
            exact = m["terrain_scenario_centers"].get(scenario)
            if exact is None or not np.isfinite(exact).all():
                missing += 1
                updated.append(m)
                continue
            row, col = (int(np.floor(v + .5)) for v in exact)
            new = [row, col]
            if new != m["row_col"]:
                changes.append({"event": eid, "point_index": m["point_index"],
                                "nominal_row_col": m["row_col"], "elevated_row_col": new})
            updated.append({**m, "row_col": new})
        transformed[eid] = updated
    return transformed, {"changed_centers": changes, "recorded_height_missing": missing}


def distinct_neighbor_support(members: dict[str, list[dict]], observable: set[str]) -> bool:
    """Conservatively guarantee a one-cell alert cannot support two registered events."""
    for a, b in itertools.combinations(observable, 2):
        for p, q in itertools.product(members[a], members[b]):
            if max(abs(x - y) for x, y in zip(p["row_col"], q["row_col"], strict=True)) <= 2:
                return False
    return True


def summary(scenes: list[dict], scenario: str, method: str) -> dict:
    found = 0
    neighbors = 0
    events = 0
    alarms = 0
    for scene in scenes:
        value = scene["scenarios"][scenario]
        alarms += value["alerts"][method]
        for event in value["events"].values():
            use = event["results"][method]
            if use is not None:
                events += 1
                found += int(use["same_cell"])
                neighbors += int(use["any_neighbor"])
    return {"eligible_events": events, "alarms": alarms, "same_cell_events": found, "neighbor_events": neighbors,
            "distinct_neighbor_support": all(s["scenarios"][scenario]["distinct_neighbor_support"] for s in scenes)}


def summarize_c07(scenes: list[dict]) -> dict:
    items = [scene["scenarios"]["nominal"] for scene in scenes]
    registered = sum(len(item["events"]) for item in items)
    result = {}
    for method in ("temperature_excess_k", "normalized_radiance_excess"):
        counts = [item["c07_support"][method] for item in items]
        events = [event for count in counts for event in count["events"].values()]
        result[method] = {"registered_events": registered, "eligible_events": len(events),
                          "alarms": sum(d["actual_alerts"] for d in counts),
                          "matched_peak_budget": sum(d["matched_peak_alert_budget"] for d in counts),
                          "same_cell_score_unavailable": sum(e["same_max"] is None for e in events),
                          "one_cell_score_unavailable": sum(e["one_cell_max"] is None for e in events),
                          "no_positive_same_cell": sum(e["same_max"] is not None and e["same_max"] <= 0 for e in events),
                          "no_positive_one_cell": sum(e["one_cell_max"] is not None and e["one_cell_max"] <= 0 for e in events),
                          "same_detection": sum(e["same_detection"] for e in events),
                          "one_cell_detection": sum(e["one_cell_detection"] for e in events),
                          "same_at_or_above_pixel_p99": sum(e["same_upper_one_percent"] for e in events),
                          "one_cell_at_or_above_pixel_p99": sum(e["one_cell_upper_one_percent"] for e in events)}
    return result


def matched_group(points, clock, target):
    """Keep the nearest actual scan and one satellite-minute. Preserve source order on ties."""
    from .reference import best_match

    accepted = []
    for p in points:
        match = best_match(clock, p.utc)
        if match and match[0] == target:
            accepted.append((p, match[1]))
    if not accepted:
        return None
    first, offset = min(accepted, key=lambda pair: abs(pair[1]))
    members = {}
    for p, _ in accepted:
        if (p.satellite, p.utc) == (first.satellite, first.utc):
            location = p.longitude, p.latitude
            power = p.frp if np.isfinite(p.frp) and p.frp > 0 else 0.
            members[location] = max(power, members.get(location, 0.))
    return round(offset, 3), members


def peak_offset(contrast, valid, catalog, y, x):
    """A positive row offset points down the image, a positive column offset to the right."""
    around = catalog[y-2:y+3, x-2:x+3]
    if around.shape != (5,5) or not catalog[y, x]:
        raise ValueError("No complete reference neighborhood")
    if around.sum() != 1:
        return "crowded", None
    box = np.s_[y-1:y+2, x-1:x+2]
    if valid[box].shape != (3, 3) or not valid[box].all():
        return "incomplete", None
    values = contrast[box]
    peak = float(values.max())
    if peak < 2.:
        return "below", None
    if (values == peak).sum() != 1:
        return "tie", None
    dy, dx = divmod(int(values.argmax()), 3)
    return "unique", (dy-1, dx-1)


def geometry_summary(rows):
    """Report each date separately. Bootstrap whole dates rather than individual cells."""
    counts = Counter(row["peak"] for row in rows)
    matrix = np.zeros((3, 3), dtype=int)
    daily = defaultdict(lambda: np.zeros(5))
    for r in rows:
        if r["peak"] == "unique":
            y, x = r["shift"]
            matrix[y+1, x+1] += 1
            daily[r["date"]] += (1, y, x, y-r["dy"], x-r["dx"])
    result = dict(reference=len(rows), peaks=dict(counts), matrix=matrix.tolist(),
                  release=sum(r["release"] for r in rows), common=sum(r["common"] for r in rows),
                  fhs=sum(r["fhs"] for r in rows), matched=sum(r["matched"] for r in rows))
    if daily:
        parts = np.stack([daily[k] for k in sorted(daily)])
        total = parts.sum(0)
        result.update(days_with_peak=len(parts), means=(total[1:]/total[0]).tolist(),
                      by_date={d: v.tolist() for d,v in sorted(daily.items())})
        if len(parts)>1:
            weights = np.random.default_rng(0).multinomial(len(parts), np.full(len(parts), 1/len(parts)), size=2000)
            draws = weights @ parts
            result["ci95"] = np.quantile(draws[:,1:]/draws[:,:1], [.025,.975], axis=0).tolist()
    return result


def registration_rows(c, a, references, times, target, cutoff):
    from .__main__ import combine
    from .observations import FULL_SIZE
    from .reference import project_grid

    native, common, w = c["native"], c["common"], c["window"]
    flags = native["alarms"]
    released = (combine(set(flags["baseline"]), set(flags["optical"])) if c["phase"] == "day" else
                {z["row_2km"]*FULL_SIZE+z["col_2km"] for z in c["candidates"] if z["score"]>cutoff})
    matched = common["equal"].get("optical_fhs" if c["phase"] == "day" else "fhs", {}).get("codes", [])
    active = set(common["alarms"]["fhs"])
    domain = a["eligible"] & a["owned"]
    contrast = a["fine"][1]*8
    valid = a["eligible"] & np.isfinite(a["spatial"])
    groups, locations = [], []
    yy, xx = np.nonzero(domain)
    owned = set(((yy+w["row"])*FULL_SIZE+xx+w["col"]).tolist())
    for code in sorted(references.keys() & owned):
        row, col = divmod(code, FULL_SIZE)
        match = matched_group(references[code], times[:,row], target)
        if match is None:
            continue
        delta, members = match
        groups.append((code,row-w["row"],col-w["col"],delta,members))
        locations.extend(members)
    if sorted(g[0] for g in groups) != native["positives"]:
        raise ValueError("Original positive support changed")
    if not groups:
        return []
    coords = np.array(locations)
    continuous = np.stack(project_grid(coords[:,0], coords[:,1], "1050"), axis=1)
    rows, start = [], 0
    for code, y, x, delta, members in groups:
        frac = continuous[start:start+len(members)] - divmod(code, FULL_SIZE)
        start += len(members)
        power = sum(members.values())
        if (not domain[y,x] or not np.isfinite(frac).all() or (np.abs(frac)>.500001).any()
                or (0 < power < 10) != a["weak"][y,x] or (abs(delta)<=300) != a["close_time"][y,x]):
            raise ValueError("Projection, lag or FRP classification changed")
        dy, dx = np.average(frac, axis=0, weights=list(members.values()) if power else None)
        peak, shift = peak_offset(contrast, valid, a["catalog"], y, x)
        rows.append(dict(identity=(c["scan_utc"], code), date=c["scan_utc"][:10], area=c["region"], delta=delta, dy=dy, dx=dx,
                         boundary=max(abs(dy), abs(dx))>=.35, single=len(members)==1, power=power,
                         peak=peak, shift=shift, common=int(a["common"][y,x]), fhs=int(code in active),
                         matched=int(code in matched), release=int(code in released), edge=bool(a["edge"][y,x])))
    return rows


def common_scale(policy):
    """Project directional coefficients onto D4 symmetry without another scale normalization."""
    from copy import deepcopy
    from .response_filter import symmetric

    comparable = deepcopy(policy)
    for kind in comparable["filters"].values():
        for model in kind.values():
            if "directional" in model:
                model["symmetric"] = symmetric(np.array(model["directional"])).tolist()
    return comparable


def power_counts(reference, cases, domain, totals):
    """Join measurement attributes after ranking. A location at another time cannot score a hit."""
    measured = {r["identity"]: r for r in reference}
    if len(measured) != len(reference):
        raise ValueError("Duplicate cell and scan")
    by_group = defaultdict(Counter)
    for case in cases:
        part = case[domain]
        flags = {name:set(alarm) for name,alarm in part["alarms"].items()}
        for code in part["positives"]:
            r = measured[case["scan_utc"], code]
            if domain == "common" and not r["common"]:
                raise ValueError("Reference lies outside the common product domain")
            power = r["power"]
            groups = ["all", power_bin(power)]
            if 0 < power < 10:
                groups.extend(("weak", "weak_"+r["area"],
                               "weak_boundary" if r["boundary"] else "weak_interior",
                               "weak_earlier" if r["delta"]<0 else "weak_later_or_equal"))
                if r["edge"]:
                    groups.append("weak_cloud_edge")
            for label in groups:
                by_group[label]["reference"] += 1
                for name, cells in flags.items():
                    by_group[label][name] += int(code in cells)
    for name, total in totals.items():
        for label, field in (("all", ""), ("weak", "weak_")):
            if (by_group[label]["reference"] != total[field+"reference"] or
                    by_group[label][name] != total[field+"exact"]):
                raise ValueError("Power-bin support differs from the scored panel")
    return dict(by_group)


def power_bin(power):
    if not np.isfinite(power) or power <= 0:
        return "unknown"
    return "under3" if power < 3 else "3to10" if power < 10 else "10to30" if power < 30 else "30plus"


def orientation_audit(root, fixed, references):
    """Secondary contrast on identical fitted weights. No label-based peak displacement."""
    import torch
    from . import operating_audit, response_filter, spectral_change, temporal_inference
    from module2 import night_benchmark, paired_metrics, ranking_replay as replay

    torch.set_num_threads(1)
    engine, policy, models, _, night, digest = temporal_inference.load(root, "response")
    parent = root/"native/response.json"
    prior = replay.read(parent)
    if prior["lock"] != digest or prior["prior"] != sha256(root/"native/spatiotemporal_fixed.json"):
        raise ValueError("Unrelated response run")
    profiles = {phase:common_scale(spec) for phase,spec in policy["response"]["phases"].items()}
    groups = defaultdict(list)
    for key, c, path, expected in replay.checkpoints(root):
        phase = c["phase"]
        a = replay.verified(path, expected)
        if sha256(path) != fixed["cache"][path.name]:
            raise ValueError("Response cache changed")
        old = engine.scores(a, phase, a["frozen_score"], models)
        raw = response_filter.scores(a, old["anchor"], old[policy["phases"][phase]["selected"]], profiles[phase])
        maps = {name:raw[name] for name in ("anchor","joint","current","previous","symmetric","direction")}
        groups[key, "fhs"].append(operating_audit.ranking_case(c, a, maps, tuple(maps)))
        record, _ = spectral_change.released_case(c, a, maps, night[0]["selected"]["cutoff"])
        groups[key, "native"].append(record)
    reports = defaultdict(dict)
    for (key, method), cases in groups.items():
        domain = "common" if method == "fhs" else "native"
        records = night_benchmark.combine(cases, domain)
        stats = paired_metrics.summarize(records, candidate="joint", baseline="symmetric")
        rows = stats["methods"]
        base = prior["panels"][key][method]["methods"]
        if (any(rows[name] != base[name] for name in ("anchor", "joint", "current", "previous"))
                or len({z["alerts"] for z in rows.values()}) != 1):
            raise ValueError("Matched-filter or workload mismatch")
        reports[key][method] = dict(methods=rows, joint_minus_symmetric=stats["paired_differences"]["symmetric"],
                                    power=power_counts(references[key], cases, domain, rows))
    return dict(parent=sha256(parent), panels=reports,
                scope="Common-scale projection on centered patches. Interaction with clipping and ranking remains. "
                      "Contrast only; no refitting and no candidate substitution.")


def registration(args):
    from .observations import FULL_SIZE, read_line_midpoints
    from .reference import load_points
    from .rule import parse_utc
    from module2 import polar_transfer, ranking_replay, seasonal_benchmark
    from module2.fhs_replay import verified_catalog

    root, refs = args.registration_root, args.registration_root.parent/"module2"
    args.inventory = refs/"march_transfer_inventory.json"
    targets, other = refs/"firms_202403_targets.json", refs/"firms_noaa20_2024.json"
    primary = refs/"march_transfer_windows.json"
    source = json.loads(primary.read_bytes())["sources"]["day"]
    alternate = json.loads((refs/"noaa20_march_windows.json").read_bytes())["sources"]
    if (alternate["parent"] != sha256(primary) or source["inventory"] != sha256(args.inventory)
            or source["firms"] != sha256(targets)
            or alternate["registry"] != sha256(other)):
        raise ValueError("Different paired input manifests")
    data = root/"native"
    published = json.loads((data/"paired.json").read_bytes())
    fixed = json.loads((data/"spatiotemporal_fixed.json").read_bytes())
    night_profile = root/"night_consensus/low_background.json"
    if fixed["prior"] != sha256(data/"paired.json") or published["release"]["night"] != sha256(night_profile):
        raise ValueError("Different published baseline")
    cutoff = json.loads(night_profile.read_bytes())["selected"]["cutoff"]
    paths = verified_catalog(json.loads(targets.read_bytes())["tables"], args.catalog_root)
    files = {"S-NPP":[p for p in paths if p.name.startswith("viirs-snpp_")],
             "NOAA-20":polar_transfer.verified_files(other, args.catalog_root)}
    scans = sorted(seasonal_benchmark.frozen_archive(args)[2], key=lambda s:s.start)
    disk = Window(0, 0, FULL_SIZE, FULL_SIZE)
    times = np.stack([read_line_midpoints(s, disk) for s in scans])
    indices = {s.start.isoformat(): i for i,s in enumerate(scans)}
    dates = parse_utc("2024-03-19T00:00:00Z"), parse_utc("2024-03-29T00:00:00Z")
    refs_by_sensor = {}
    for sensor, tables in files.items():
        by_cell = defaultdict(list)
        for point in load_points(tables, disk, "1050", *dates, "nominal-high", 0):
            by_cell[point.row*FULL_SIZE+point.col].append(point)
        refs_by_sensor[sensor] = by_cell
    records = defaultdict(list)
    for key, c, path, digest in ranking_replay.checkpoints(root):
        a = ranking_replay.verified(path, digest)
        if fixed["cache"][path.name] != sha256(path):
            raise ValueError("Unregistered native arrays")
        values = registration_rows(c, a, refs_by_sensor[key.split("_")[0]], times, indices[c["scan_utc"]], cutoff)
        records[key].extend(values)
    reports = {}
    for key, rows in records.items():
        groups = defaultdict(list)
        for row in rows:
            power, offset = row["power"], row["delta"]
            strength = power_bin(power)
            for group in ("all", row["area"], strength, "boundary" if row["boundary"] else "interior",
                          "near_time" if abs(offset)<=300 else "far_time",
                          "fy_earlier" if offset<0 else "fy_later_or_equal",
                          "cloud_edge" if row["edge"] else "not_edge",
                          "one_source" if row["single"] else "multi_source"):
                groups[group].append(row)
            if 0 < power < 10:
                groups["weak"].append(row)
                groups["weak_boundary" if row["boundary"] else "weak_interior"].append(row)
                groups["weak_"+row["area"]].append(row)
            if row["single"] and abs(offset)<=300:
                groups["single_near_time"].append(row)
                groups["single_near_time_"+row["area"]].append(row)
        summaries = {name:geometry_summary(values) for name,values in groups.items()}
        old = fixed["panels"][key]["methods"]["released"]
        common = published["panels"][key]["methods"]
        match = common["optical" if key.endswith("_day") else "candidate"]
        for name, prefix in (("all",""), ("weak","weak_"), ("near_time","close_time_")):
            s = summaries[name]
            if (s["reference"],s["release"],s["common"],s["matched"],s["fhs"]) != (
                    old[prefix+"reference"],old[prefix+"exact"],match[prefix+"reference"],
                    match[prefix+"exact"],common["fhs"][prefix+"exact"]):
                raise ValueError(f"Different denominators or predictions for {key} {name}")
        reports[key] = summaries
        print(key, summaries["all"]["reference"], summaries["all"]["matrix"], flush=True)
    from .native_validation import save
    sensitivity = orientation_audit(root, fixed, records) if args.filter_audit else None
    save(args.output, dict(independent=False, source=sha256(Path(__file__)), inventory=sha256(args.inventory),
         common_scale=sensitivity,
         fixed=sha256(data/"spatiotemporal_fixed.json"), paired=sha256(data/"paired.json"),
         firms=[sha256(targets),sha256(other)], panels=reports, primary=sha256(primary),
         alternate=sha256(refs/"noaa20_march_windows.json"),
         axes=["peak_row_minus_nominal","peak_col_minus_nominal","peak_row_minus_centroid","peak_col_minus_centroid"],
         note="Positive is down/right. Unique 3x3 C07 anomaly maximum >=2 K (cache clipped at +/-96 K), "
              "complete 3x3 neighborhood and one matched panel catalog cell in 5x5. A source is one distinct "
              "coordinate in a platform-minute. Daily bootstrap includes only dates with a qualifying peak. "
              "Counts are conditional, not extra hits. Daily rows hold count and sums. "
              "Matched is optical by day or original night at the official K. No prediction or label moved."))


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path, required=True)
    cli.add_argument("--registration-root", type=Path, help="Reproduce March registrations from the Module 1 result root")
    cli.add_argument("--filter-audit", action="store_true", help="Compare matched filters on the same response scale")
    cli.add_argument("--drop", type=Path)
    cli.add_argument("--catalog-root", type=Path)
    cli.add_argument("--verify-bytes", action="store_true")
    cli.add_argument("--preflight", type=Path)
    cli.add_argument("--profile", type=Path)
    cli.add_argument("--adaptive-report", type=Path)
    cli.add_argument("--event-reports", type=Path, nargs="+")
    cli.add_argument("--compare-c07", action="store_true", help="Check raw C07 contrast at nominal reference centers")
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Use a new output path")
    if args.registration_root:
        if not args.drop or any((args.preflight, args.profile, args.adaptive_report, args.event_reports, args.compare_c07)):
            cli.error("March registration needs --drop and no prior terrain experiment arguments")
        registration(args)
        return
    if args.filter_audit or not all((args.preflight, args.profile, args.adaptive_report, args.event_reports)):
        cli.error("Terrain replay needs --preflight, --profile, --adaptive-report and --event-reports")
    registry = json.loads(args.preflight.read_bytes())
    if registry["final_payloads_read"] or {e["day"] for e in registry["events"]} != DATES:
        raise ValueError("Expected only March 10 and 21 calibration event preflight")
    parents = [json.loads(path.read_bytes()) for path in args.event_reports]
    previous = [t for parent in parents for t in parent["tiles"]]
    ids = [eid for t in previous for eid in t["case"]["events"]]
    if len(set(ids)) != len(ids) or any(t["case"]["date"] not in DATES for t in previous):
        raise ValueError("Unexpected event reuse or date scope")
    (day, peak), profile_hash = read_diurnal_profile(args.profile)
    adaptive = float(json.loads(args.adaptive_report.read_bytes())["methods"]["radiance_adaptive"]["develop"]["threshold"])
    sources = {Path(a["path"]).name: a for entry in registry["raw_inputs"] for a in entry.values()}
    fy = {s.start.strftime("%Y%m%d%H%M%S"): s for s in index_scans(args.archive) if s.subpoint == "1050"}
    verified: set[Path] = set()
    results = []
    scenarios = {} if args.compare_c07 else HEIGHT_SCENARIOS
    with TemporaryDirectory(prefix="fy4b-event-geometry-") as tmp:
        for i, tile in enumerate(previous):
            case = tile["case"]
            scan = fy[case["stamp"]]
            window = Window(*case["window"])
            raw, assets = actual_members(case, sources, scan.subpoint, verified, terrain_offsets_m=scenarios)
            members = {key: raw.get(key, []) for key in case["events"]}
            hypotheses = {name: remap(members, name) for name in scenarios}
            record = {"date": case["date"], "scan": scan.start.isoformat(), "window": case["window"],
                      "reference_assets": assets, "changes": {key: data[1] for key, data in hypotheses.items()},
                      "reference_heights_m": [p["viirs_terrain_height_m"] for points in members.values() for p in points
                                              if p.get("viirs_terrain_height_m") is not None]}
            print(scan.start.isoformat(), case["window"], {k: len(q[1]["changed_centers"]) for k,q in hypotheses.items()},flush=True)

            def capture(decisions, _):
                d, = decisions
                layers = {}
                nominal = evaluate_tile(d, window, members, peak, adaptive, gate_vza_deg=GATE_VZA_DEG,
                                        compare_c07=args.compare_c07)
                for name, saved in tile["alerts"].items():
                    if nominal["alerts"][name] != saved:
                        raise ValueError("Non-geometric alert counts changed during audit")
                for key, e in tile["events"].items():
                    if any(nominal["events"][key]["results"][m] != value for m,value in e["results"].items()):
                        raise ValueError("Nominal registered events did not reproduce historical outcomes")
                layers["nominal"] = nominal
                for name, (candidate, meta) in hypotheses.items():
                    layers[name] = (evaluate_tile(d, window, candidate, peak, adaptive, gate_vza_deg=GATE_VZA_DEG)
                                    if meta["changed_centers"] else {**nominal})
                layers["nominal"]["distinct_neighbor_support"] = distinct_neighbor_support(members, {
                    key for key,e in nominal["events"].items() if e["matched_cells"]})
                for name, (candidate, _) in hypotheses.items():
                    layers[name]["distinct_neighbor_support"] = distinct_neighbor_support(candidate, {
                        key for key,e in layers[name]["events"].items() if e["matched_cells"]})
                record["scenarios"] = layers

            report = replay(args.archive, Path(tmp)/str(i), window, scan.start, scan.start+timedelta(minutes=1),
                            point_paths=[], confidence="high", diagnostic=True, landcover=None, cloud_dir=None,
                            history_days=10, score_observer=capture, diurnal_cutoffs=(day,adaptive),
                            diurnal_night_method="radiance_adaptive")
            record["screening"] = report["screening"]
            record["source_sha256"] = report["source_sha256"]
            results.append(record)
    metrics = {scenario: {method:summary(results,scenario,method)
               for method in ("locked_peak","locked_adaptive","locked_vza_gate","frame_budget_peak","frame_budget_adaptive")}
               for scenario in ("nominal",*scenarios)}
    thermal = {"c07_metrics": {"overall": summarize_c07(results),
                               "by_date": {day: summarize_c07([r for r in results if r["date"] == day])
                                           for day in sorted(DATES)}}} if args.compare_c07 else {}
    status = ("C07 anomaly and same-alert-budget diagnostic at nominal reference centers" if args.compare_c07
              else "Terrain-height and fixed-workpoint routing diagnostics")
    scope = "Prior registered night-event tiles on March 10 and 21 only; main candidates use locked thresholds"
    if args.compare_c07:
        scope += "; C07-only score thresholds use the same-tile peak alert count and retain conservative ties"
    with args.output.open("x",encoding="utf-8") as stream:
        json.dump({"status":status,
                   "scope":scope,
                   "height_reference":"Nominal grid" if args.compare_c07 else
                     "Product terrain height used as approximate ellipsoidal height, with ±100 m sensitivity scenarios",
                   "vza_gate_deg":GATE_VZA_DEG, "profile_sha256":profile_hash,
                   "inputs_sha256":{str(p):sha256(p) for p in (args.preflight,args.adaptive_report,*args.event_reports)},
                   "entry_sha256":sha256(Path(__file__)),"metrics":metrics,"tiles":results,**thermal},
                  stream,indent=2,ensure_ascii=False,allow_nan=False)
        stream.write("\n")
    print(args.output,flush=True)


if __name__ == "__main__":
    main()
