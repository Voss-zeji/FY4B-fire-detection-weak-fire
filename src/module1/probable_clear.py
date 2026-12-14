"""Daytime CLM=2 feasibility analysis, restricted to previously scored seasonal cores."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import joblib
import numpy as np

from .cloud_recovery import recovery_scores
from .control_calibration import fit_threshold
from .daylight import reflection_control
from .daylight_calibration import evaluate
from .negative_support import weather_fire_exclusion
from .native_validation import save
from .night_calibration import fit_models, seasonal_stage
from .observations import (RegionalDNCache, Window, block_mean, geometry, line_midpoints, lookup_temperature,
                           nav_tile, read_line_midpoints, read_tile, scan_line_time_span)
from .reference import load_points
from .rule import Thresholds, glint_allowed, interior, parent_to_child, reference_matches, write_records
from .viirs_clear_support import sha256
from module2 import daylight_channels
from module2.diagnostic_samples import cached_arrays, check_counts, reviewed_cases
from module2.fhs_replay import subset_catalog, verified_catalog
from module2.seasonal_benchmark import frozen_archive


def probable_domain(a, radiometric):
    """The only changed gate is the cloud class. Invalid DQF and CLM=0/1 remain excluded."""
    observable = a["panel"] & radiometric
    if not np.array_equal(observable & a["clear"], a["eligible"]):
        raise ValueError("Cannot reconstruct the strict clear-sky support")
    return observable & a["valid"] & ~a["cloudy"] & ~a["clear"]


def signals(a, raw, coords, optical):
    t = Thresholds()
    sza, vza, glint = geometry(coords, raw)
    bt = raw.c07.temperature
    parent = lookup_temperature(block_mean(raw.c07.radiance), raw.c07)
    btd = parent_to_child(parent - raw.c13.temperature)
    usable = (np.isfinite(bt) & np.isfinite(btd) & (vza < t.vza_limit)
              & glint_allowed(sza, glint, t.glint_limit))
    domain = probable_domain(a, usable)
    # The original fine[11] support still restricts all reference neighbors to strict clear.
    fields = recovery_scores(dict(fine=a["fine"], coarse=a["coarse"], eligible=domain,
                                  spatial=np.full(domain.shape, -np.inf)))
    absolute = np.minimum(bt - t.day_abs, btd - t.day_btd_abs)
    fields["absolute"] = np.where(domain, absolute, -np.inf)
    fields["joint"] = np.minimum(fields["wide"], fields["matched"])
    fine, coarse = a["fine"].copy(), a["coarse"].copy()
    fine[11, domain] = 1.
    coarse[3] = np.isfinite(parent) & np.isfinite(raw.c13.temperature)
    # The clear-control mask in coarse[4] is unchanged. CLM=2 centers never become controls.
    light, optical_ok = reflection_control(dict(fine=fine, coarse=coarse, eligible=domain), optical)
    child = bt - parent_to_child(parent)
    evidence = np.stack(((bt - 300) / 10, btd / 3., child / 2.,
                         (parent_to_child(raw.c13.temperature) - 285) / 10,
                         np.maximum(0., fields["wide"]), np.maximum(0., fields["matched"]),
                         optical_ok), axis=-1)
    x = np.concatenate((np.clip(evidence, -8., 14.), light), axis=-1).astype("f4")
    if not np.isfinite(x[domain]).all():
        raise ValueError("Invalid probable-clear evidence")
    return domain, fields, x


def reference(a, raw, win, scans, tables):
    span = scan_line_time_span([raw])
    if span is None:
        raise ValueError("Missing observation clock")
    clocks = line_midpoints(raw.row_start, raw.row_end)
    points = load_points([tables["viirs-snpp"]], win, raw.scan.subpoint, *span, "nominal-high", 0)
    all_points = load_points(list(tables.values()), win, raw.scan.subpoint, *span, "all", None)
    exclude = weather_fire_exclusion(all_points, clocks, a["eligible"].shape)
    adjacent = {s.start: read_line_midpoints(s, win) for s in scans
                if s.start != raw.scan.start and s.subpoint == raw.scan.subpoint
                and s.start.timestamp() <= span[1].timestamp() + 900
                and s.nominal_end.timestamp() >= span[0].timestamp() - 900}
    decision = SimpleNamespace(features=SimpleNamespace(data=raw, eligible=a["eligible"]),
                               alarms={"rule": a["eligible"] & (a["hot"] > 0)})
    matched = reference_matches(points, [decision], interior(a["eligible"].shape), win, adjacent)
    refs, weak = np.zeros_like(exclude), np.zeros_like(exclude)
    for r in matched:
        loc = r["row_2km"]-win.row, r["col_2km"]-win.col
        refs[loc] = True
        weak[loc] = r["same_platform_minute_frp_group"] == "<10"
    if (not np.array_equal(refs & a["panel"], a["catalog"])
            or not np.array_equal(a["background"], a["eligible"] & ~exclude)
            or not np.array_equal(a["weak"], weak & a["eligible"]) or np.any(refs & ~exclude)):
        raise ValueError("Changed catalog match, weak classification, or exclusion buffer")
    return refs, weak, ~exclude


def collect(args, plan, archive, tables, parent):
    view, _, scans, _, _ = archive
    by_time = {s.start.isoformat(): s for s in scans}
    folder = args.season / "seasonal"
    digest = sha256(plan)
    optical_index = json.loads((args.cache / "index.json").read_bytes())
    if (parent["plan"] != digest or parent["cache"] != sha256(args.cache / "index.json")
            or optical_index["plan"] != digest or optical_index["extractor"] != sha256(Path(daylight_channels.__file__))
            or optical_index["channels"] != list(daylight_channels.CHANNELS)):
        raise ValueError("Mismatched optical controls")
    cases = list(reviewed_cases(folder, plan, "day"))
    batches = []
    with TemporaryDirectory(prefix="fy4-probable-") as tmp:
        subsets = {}
        for stamp in sorted({r["scan_utc"] for _, r, _ in cases}):
            scan = by_time[stamp]
            date = scan.start.date()
            if date not in subsets:
                dest = Path(tmp) / str(date)
                dest.mkdir()
                subsets[date] = subset_catalog(tables, dest, date)
            group = [(i, r) for i, r, _ in cases if r["scan_utc"] == stamp]
            wins = [Window(**r["window"]) for _, r in group]
            top, left = min(w.row for w in wins), min(w.col for w in wins)
            cover = Window(top, left, max(w.row+w.height for w in wins)-top, max(w.col+w.width for w in wins)-left)
            cache = RegionalDNCache(cover, 256 * 1024**2)
            for (i, case), win in zip(group, wins, strict=True):
                if scan.fine.name != case["fine"] or scan.coarse.name != case["coarse"]:
                    raise ValueError("Mismatched L1 observations")
                a = cached_arrays(folder, i, digest)
                identity = parent["inputs"][daylight_channels.cache_key(stamp, case["window"])]
                if (identity["stage"] != seasonal_stage(stamp) or identity["core"] != i or
                        identity["thermal"] != sha256(folder / "data" / f"{i:03d}.npz") or
                        identity["checkpoint"] != sha256(folder / "data" / f"{i:03d}.json")):
                    raise ValueError("Changed daytime development record")
                check_counts(folder, i, digest, case, a)
                raw = read_tile(scan, win, raw_cache=cache)
                optical = daylight_channels.load(args.cache, optical_index, case, thermal_plane=a["fine"][0])
                domain, scores, x = signals(a, raw, nav_tile(view, scan, win, 1)[1], optical)
                refs, weak, background = reference(a, raw, win, scans, subsets[date])
                valid = domain & a["owned"]
                batches.append(dict(scan_utc=stamp, window=case["window"], stage=seasonal_stage(stamp),
                                    region=case["region"], eligible=valid, positive=valid & refs,
                                    background=valid & background, weak=valid & weak, edge=a["edge"], scores=scores, x=x))
            print(stamp, "rechecked", len(group), "cores", flush=True)
    return batches


def learned(x, domain, models):
    scores = {}
    for key, model in models.items():
        score = np.full(domain.shape, -np.inf)
        if domain.any():
            score[domain] = model.decision_function(x[domain])
        scores[key] = score
    return scores


def load_detector(path, day_profile):
    lock = json.loads(path.read_bytes())
    weights = path.parent / "data" / "probable_clear.joblib"
    if (lock["parent"] != sha256(day_profile) or lock["source"] != sha256(Path(__file__)) or
            lock["weights"] != sha256(weights) or lock["domain"] != "day_CLM2_DQF1"):
        raise ValueError("Supplementary detector dependencies changed")
    return lock["thresholds"], joblib.load(weights)


def predict(a, raw, coords, optical, detector):
    """Unlabelled supplemental flags, kept apart from every clear-sky alert."""
    thresholds, models = detector
    domain, fields, x = signals(a, raw, coords, optical)
    fields.update(learned(x, domain, models))
    return domain, {name: domain & np.isfinite(fields[name]) & (fields[name] > cutoff)
                    for name, cutoff in thresholds.items() if cutoff is not None}


def summarize(batches, models):
    rows = []
    for b in batches:
        b["scores"].update(learned(b["x"], b["eligible"], models))
    for method in ("absolute", "wide", "matched", "joint", "logistic", "boosted"):
        cal = [b for b in batches if b["stage"] == "calibration"]
        bg = {area: np.concatenate([b["scores"][method][b["background"]] for b in cal if b["region"] == area])
              for area in ("north", "se_asia")}
        cutoff = 0. if method == "absolute" else max(
            fit_threshold(v, 1000)[0] if v.size else np.inf for v in bg.values())
        for stage in ("train", "calibration", "development", "all"):
            for area in ("north", "se_asia", "all"):
                group = [b for b in batches if (stage == "all" or b["stage"] == stage)
                         and (area == "all" or b["region"] == area)]
                if not group:
                    continue
                measures = evaluate(group, method, cutoff) if np.isfinite(cutoff) else {}
                reachable = sum(int((np.isfinite(b["scores"][method]) & b["positive"]).sum()) for b in group)
                rows.append(dict(stage=stage, region=area, method=method, cores=len(group),
                                 dates=len({b["scan_utc"][:10] for b in group}),
                                 cutoff=cutoff if np.isfinite(cutoff) else None,
                                 reference_with_score=reachable, **measures))
    return rows


def run(args):
    plan = args.season / "windows.json"
    args.inventory = args.season / "inventory.json"
    expected = json.loads(plan.read_bytes())["sources"]
    if sha256(args.targets) != expected["firms"] or sha256(args.inventory) != expected["inventory"]:
        raise ValueError("Published input list changed")
    tables = verified_catalog(json.loads(args.targets.read_bytes())["tables"], args.catalog_root)
    parent = json.loads(args.day_profile.read_bytes())
    batches = collect(args, plan, frozen_archive(args), tables, parent)
    models = fit_models(batches)
    rows = summarize(batches, models)
    weights = args.lock.parent / "data" / "probable_clear.joblib"
    if args.output.exists() or args.lock.exists() or weights.exists():
        raise FileExistsError("Refusing to replace a supplementary detector or its diagnostic")
    weights.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(models, weights, compress=3)
    write_records(args.output, rows)
    thresholds = {r["method"]: r["cutoff"] for r in rows if r["stage"] == "calibration" and r["region"] == "all"}
    save(args.lock, dict(domain="day_CLM2_DQF1", parent=sha256(args.day_profile), plan=sha256(plan),
         source=sha256(Path(__file__)), weights=sha256(weights), table=sha256(args.output), thresholds=thresholds,
         stages={b["scan_utc"]: b["stage"] for b in batches},
         purpose="Exploratory secondary comparison only. Never pool these cells with the strict primary domain."))
    print("Diagnostic only. No change to the clear-sky detector.", len(rows), "rows")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("season", "targets", "archive", "drop", "output", "cache", "day-profile", "lock"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--catalog-root", type=Path)
    cli.add_argument("--verify-bytes", action="store_true")
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Refusing to overwrite prior diagnostic results")
    run(args)
