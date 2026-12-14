"""Compare fixed image, thermal and hybrid detectors on common regional support."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import binary_dilation, maximum_filter, uniform_filter
import torch

from .compare import one_cell_hits
from .control_calibration import fit_threshold, relative_scores
from .fhs import FHS_NAME, read_fhs
from .image_baseline import image_scores, load_models
from .native_models import learned_scores, load_samples
from .native_validation import guarded_ranks, load_detectors, save
from .observations import Window, clm_scan_key, index_clm, index_scans, nav_tile
from .rule import parse_utc, write_records
from .viirs_clear_support import sha256
from module2.reference_events import event_labels
from module2.regional_samples import checked_inputs, clouds, fields_for_prediction, replay_window, sample
from module2.regional_windows import overlaps

FAMILIES = {
    "thermal": ("physical", "spatial", "context", "adaptive_thermal"),
    "image": ("raw_rf", "raw_unet", "raw_swin"),
    "engineered": ("logistic", "forest", "unet", "temporal_unet", "swin_unet"),
    "hybrid": ("fusion", "confirmed", "thermal_rescue", "evidence_union", "bounded_vote",
               "corroborated", "second_pass", "edge_guard"),
}
RATES = (1000, 500, 250, 100, 50)


def local_anomaly(fine):
    """Recover spatial evidence with clear neighbors and two ring sizes."""
    bt = fine[0].astype("f8") * 20 + 295
    clear = fine[11] > 0
    values = np.stack((clear, np.where(clear, bt, 0.), np.where(clear, bt ** 2, 0.)))

    def sums(size):
        return uniform_filter(values, (1, size, size), mode="constant") * size**2

    hole = sums(3)
    z = np.full(bt.shape, np.nan)
    for size in (11, 21):
        count, total, squared = sums(size) - hole
        count = np.rint(count)
        mean = total / np.maximum(count, 1)
        sd = np.sqrt(np.maximum(squared / np.maximum(count, 1) - mean**2, 0))
        use = clear & ~np.isfinite(z) & (count >= 16)
        z[use] = ((bt - mean) / np.maximum(sd, 1.))[use]
    return z.astype("f4")


def thermal_modules(a, scores, phase):
    """Physical evidence anchors the score. Image votes have bounded influence."""
    fine = a["fine"]
    z = local_anomaly(fine)
    temporal = np.where(fine[12] > 0, np.clip(fine[3] * 2, -2., 3.), 0.)
    history, valid = np.split(a["temporal"], 2)
    prior = (np.clip(history * 4., 0., 3.) * valid).sum(0) / np.maximum(valid.sum(0), 1)
    spectral = np.repeat(np.repeat(a["coarse"][2], 2, axis=0), 2, axis=1)
    spectral = np.clip(spectral * 2., -2., 3.)
    # Boost only positive anomalies independently supported by time or spectrum.
    confirm = (temporal > .5) | (spectral > .5) | (prior > .5)
    oblique = np.clip((a["vza"] - 45.) / 30., 0., 1.)
    high = (np.abs(a["lat"]) >= 50.) & confirm & (z > 0.)
    thermal = (z * (1 + .25 * high * oblique) + .35 * spectral + .35 * temporal + .25 * prior
               - a["edge"] * np.where(confirm, .2, 1.))
    thermal = np.where(np.isfinite(thermal), thermal, -np.inf)
    image = np.tanh(scores["temporal_unet"]) + np.tanh(scores["swin_unet"])
    vote = .5 * np.tanh(scores["logistic"] / 4.) + .25 * image
    peak = np.where(a["eligible"], thermal, -np.inf)
    neighbor = maximum_filter(peak, size=3, mode="constant", cval=-np.inf)
    support = .2 * np.clip(neighbor - 2., 0., 4.)
    # No scene-wide candidate quota. Never cancel a strong thermal peak.
    confirmed = thermal + np.where(thermal >= 5., np.maximum(0., vote), vote) + support
    original = scores["physical"]
    rescue = np.maximum(original, np.where((z > 1) & (vote > 0), confirmed - (5 if phase == "day" else 4), -np.inf))
    return {"adaptive_thermal": thermal, "confirmed": confirmed, "thermal_rescue": rescue}


def score(a, phase, bundle):
    lock, (nets, forests, co), images = bundle
    frame = SimpleNamespace(fine=a["fine"], coarse=a["coarse"], eligible=a["eligible"])
    day = phase == "day"
    values = {"physical": a["hot" if day else "peak"], "spatial": a["spatial"],
              "cross": a["peak" if day else "hot"]}
    values.update(learned_scores(frame, a["temporal"], co[phase], nets, forests[phase]))
    values.update(image_scores(frame, images, phase))
    values.update(thermal_modules(a, values, phase))
    rel = relative_scores(values, frame.eligible, phase)
    rel.update(guarded_ranks(rel, frame.fine[1] * 8, frame.eligible))
    values["previous"] = rel[lock[phase]["method"]]
    values["original"] = values["physical"]
    # Preserve the prior candidate as a route, without an upper bound on dense hot pixels.
    previous_margin = (values["previous"] - lock[phase]["cutoffs"]["selected"]) * (1000 if day else 1)
    physical_margin = values["physical"] - lock[phase]["cutoffs"]["original"]
    values["evidence_union"] = np.maximum(previous_margin, np.minimum(physical_margin, values["confirmed"] - 3))
    # A fixed, bounded image correction cannot dominate the full range of the pixel score.
    residual = np.tanh(values["temporal_unet"]) + np.tanh(values["swin_unet"])
    values["bounded_vote"] = values["logistic"] + residual + .4 * np.clip(values["adaptive_thermal"], -3, 3)
    # Penalize isolated cloud-edge votes. Preserve pixels with sustained thermal evidence.
    supported = (a["fine"][3] > .25) | (a["temporal"][:4].max(0) > .25)
    stressed = a["edge"] & ~supported
    oblique = np.clip((a["vza"] - 45.) / 30., 0., 1.)
    values["edge_guard"] = values["bounded_vote"] - 1.5 * stressed + supported * oblique
    values["corroborated"] = values["logistic"] + .4 * np.clip(values["confirmed"], -2., 3.)
    # Earlier detections have priority over supplemental evidence in a separate score tier.
    backup = values["confirmed"] if day else values["corroborated"]
    values["second_pass"] = np.where(previous_margin > 0., 2., np.arctan(backup) * (2. / np.pi))
    return values


def counts(alarms, a, subset=None):
    valid = a["eligible"] if subset is None else a["eligible"] & subset
    positive, background, active = a["positive"] & valid, a["background"] & valid, alarms & valid
    clusters = event_labels(positive)
    return dict(eligible=int(valid.sum()), reference=int(positive.sum()), alerts=int(active.sum()),
                exact=int((positive & active).sum()),
                one_cell=one_cell_hits(np.argwhere(positive), np.argwhere(active)),
                background=int(background.sum()), background_alerts=int((background & active).sum()),
                clusters=int(clusters.max()), detected_clusters=int(np.unique(clusters[positive & active]).size))


def aggregate(records):
    return {k: sum(r[k] for r in records) for k in records[0]}


def choose(metrics, names):
    ranked = []
    for priority, name in enumerate(names):
        for ppm in RATES:
            trial = metrics[name][str(ppm)]
            row = trial["development"]
            if trial["cutoff"] is None or not row["background"] or not row["reference"]:
                continue
            excess = max(0, row["background_alerts"] * 1000 - row["background"])
            ranked.append((excess, -row["exact"], -row["one_cell"], -row["detected_clusters"],
                           row["background_alerts"], priority, -ppm, name))
    if not ranked:
        raise ValueError("No comparable development support")
    best = min(ranked)
    name, rate = best[-1], str(-best[-2])
    return dict(name=name, ppm=int(rate), cutoff=metrics[name][rate]["cutoff"], budget_met=best[0] == 0)


def fit_phase(stages, phase, bundle):
    calibration, development = stages["calibration"], stages["development"]
    metrics = {}
    for name in (n for family in FAMILIES.values() for n in family):
        background = np.concatenate([scores[name][a["background"]] for a, scores in calibration])
        levels = {}
        for ppm in RATES:
            threshold, _ = fit_threshold(background, ppm)
            rows = [counts(scores[name] > threshold, a) for a, scores in development]
            levels[str(ppm)] = {"cutoff": threshold if np.isfinite(threshold) else None,
                                "calibration_background": int(background.size),
                                "calibration_alerts": int((background > threshold).sum()),
                                "development": aggregate(rows)}
        metrics[name] = levels
    picks = {k: choose(metrics, names) for k, names in FAMILIES.items()}
    picks["candidate"] = choose(metrics, [n for family in FAMILIES.values() for n in family])
    for key in ("original", "previous"):
        picks[key] = {"name": key, "cutoff": bundle[0][phase]["cutoffs"]["original" if key == "original" else "selected"]}
    picks["baseline"] = {"name": "physical", "cutoff": metrics["physical"]["1000"]["cutoff"]}
    for name in ("raw_unet", "raw_swin", "unet", "swin_unet", "adaptive_thermal", "edge_guard"):
        picks[name + "_1000"] = {"name": name, "cutoff": metrics[name]["1000"]["cutoff"]}
    return picks, metrics


def development_data(args, phase, bundle):
    """Read only calibrated and development windows, never the old or new independent images."""
    root = args.native
    manifests = [(root / "native_development.json", root / "data"),
                 (root / "additional_development.json", root / "data" / "additional")]
    by_stage = {"calibration": [], "development": []}
    metadata = {}
    for manifest, _ in manifests:
        for row in json.loads(manifest.read_bytes())["receipts"]:
            if row["phase"] == phase and row["cohort"] != "train":
                for info in row["samples"]:
                    key = (info["scan"], info["positives"], info["background"])
                    if key in metadata:
                        raise ValueError("Ambiguous development sample identity")
                    metadata[key] = Window(**row["window"])
    data, _ = load_samples(manifests)
    scans = {s.start: s for s in index_scans(args.archive) if s.subpoint == "1050"}
    masks = index_clm(args.cloud_dir)
    for cohort in ("calibration", "holdout"):
        for s in data[phase][cohort]:
            f = s.frame
            win = metadata[(f.scan, int(f.positive.sum()), int(s.background.sum()))]
            scan = scans[parse_utc(f.scan)]
            _, coords = nav_tile(args.archive, scan, win, 1)
            _, _, _, edge = clouds(masks[clm_scan_key(scan)], win)
            a = dict(eligible=f.eligible, positive=f.positive, background=s.background,
                     fine=f.fine, coarse=f.coarse, temporal=s.temporal_fine, lat=coords[..., 0], vza=f.fine[9]*80,
                     edge=edge, spatial=f.baseline["spatial"], hot=f.baseline["physical" if phase=="day" else "cross"],
                     peak=f.baseline["physical" if phase=="night" else "cross"])
            a["window"], a["scan"] = win, f.scan
            by_stage["development" if cohort == "holdout" else cohort].append((a, score(a, phase, bundle)))
    registry = json.loads(args.regions.read_bytes())
    for case in registry["windows"]:
        if case["phase"] != phase or case["cohort"] == "test":
            continue
        path = args.samples / parse_utc(case["scan_utc"]).strftime("%Y%m%d_%H%M.npz")
        meta = json.loads(path.with_suffix(".json").read_bytes())
        if (meta["plan"] != sha256(args.regions) or meta["sha256"] != sha256(path)
                or meta["code"] != sha256(Path(__file__).parents[1]/"module2"/"regional_samples.py")
                or not all(meta[k] == v for k, v in case.items())):
            raise ValueError(f"Changed regional training inputs: {path}")
        with np.load(path, allow_pickle=False) as src:
            a = dict(src)
        a["window"], a["scan"] = Window(**case["window"]), case["scan_utc"]
        by_stage[case["cohort"]].append((a, score(a, phase, bundle)))
    return by_stage


def fingerprints(args):
    source = Path(__file__).parents[1]
    old = json.loads((args.native / "native_lock.json").read_bytes())
    for name, digest in old["source_sha256"].items():
        if sha256(source / "module1" / (name + ".py")) != digest:
            raise ValueError(f"Previous detector source changed: {name}")
    files = [source / "module1" / f"{name}.py" for name in ("context_detector", "image_baseline", "native_sampling", "fhs")]
    files += [source / "module2" / f"{name}.py" for name in ("regional_windows", "regional_samples", "reference_events")]
    files += [args.native / name for name in ("native_lock.json", "native_development.json", "additional_development.json")]
    files += [args.image_report, args.regions, args.land_zip]
    if args.supplement:
        files.append(args.supplement)
    return {p.name: sha256(p) for p in files}


def load_bundle(args):
    profile = json.loads((args.native / "native_lock.json").read_bytes())
    if profile["land_sha256"] != sha256(args.land_zip):
        raise ValueError("Land source differs from the original detector")
    image = json.loads(args.image_report.read_bytes())
    if any(sha256(args.native / name) != digest for name, digest in image["manifests"].items()):
        raise ValueError("Image fit is not paired to the expected development data")
    learned = load_detectors(profile, args.native / "data" / "expanded_models")
    return profile, learned, load_models(image, args.image_weights, "cuda" if torch.cuda.is_available() else "cpu")


def check_design(args):
    plan = json.loads(args.regions.read_bytes())
    registered = json.loads(args.registration.read_bytes())
    protected = [Window(*r["window_2km"]) for r in registered["targets"] + registered["night_supplement"]["targets"]]
    for name, digest in plan["excluded_manifests"].items():
        path = args.native / name
        if sha256(path) != digest:
            raise ValueError("Development manifest changed")
        protected.extend(Window(**r["window"]) for r in json.loads(path.read_bytes())["receipts"])
    expected = {(day, phase, region) for day in ("2026-03-29", "2026-03-31")
                for phase in ("day", "night") for region in ("north", "se_asia")}
    cases = []
    for r in plan["windows"]:
        window = Window(**r["window"])
        if any(overlaps(other, window) for other in protected):
            raise ValueError("Regional window overlaps another registered area")
        protected.append(window)
        if r["cohort"] == "test":
            expected.remove((r["scan_utc"][:10], r["phase"], r["region"]))
            cases.append(dict(r, panel_set="primary"))
        elif (r["cohort"] not in ("calibration","development") or
              not "2026-03-19" <= r["scan_utc"][:10] <= "2026-03-25"):
            raise ValueError("Invalid regional development date")
    if expected or sha256(args.registration) != plan["registry_sha256"]:
        raise ValueError("Incomplete or altered regional registration")
    if args.supplement:
        more = json.loads(args.supplement.read_bytes())
        if more["base_sha256"] != sha256(args.regions):
            raise ValueError("Incompatible supplemental registration")
        for r in more["windows"]:
            window = Window(**r["window"])
            if (r["cohort"] != "test" or r["scan_utc"][:10] not in ("2026-03-29", "2026-03-31")
                    or any(overlaps(window, w) for w in protected)):
                raise ValueError("Invalid supplemental window")
            protected.append(window)
            cases.append(dict(r, panel_set="supplement"))
    if len({c["scan_utc"] for c in cases}) != len(cases):
        raise ValueError("Repeated independent scan")
    return cases


def temporal_audit(development, plan):
    """Post-scoring sensitivity only. Keep all core background denominators unchanged."""
    rows = []
    for a, fields in development:
        nearby = np.zeros_like(a["eligible"])
        for b, _ in development:
            dt = (parse_utc(b["scan"]) - parse_utc(a["scan"])).total_seconds()
            if a["window"] == b["window"] and 0 < dt <= 3600:
                nearby |= binary_dilation(b["positive"], structure=np.ones((3, 3), bool))
        for key in plan:
            pick = plan[key]
            active = (fields[pick["name"]] > pick["cutoff"]) & a["background"]
            rows.append({"scan": a["scan"], "family": key, "method": pick["name"],
                         "background": int(a["background"].sum()), "alerts": int(active.sum()),
                         "near_later_reference": int((nearby & active).sum()),
                         "background_near_later_reference": int((nearby & a["background"]).sum())})
    return rows


def fit(args, bundle):
    cases = check_design(args)
    policy = {"sources": fingerprints(args), "cases": sha256(args.regions),
              "scans": [r["scan_utc"] for r in cases],
              "comparison": "Original phase-specific physical score calibrated at 1000 per million",
              "target": "Both phases: >=10% relative lift in same-cell hits, one-cell hits no lower, background <=0.1%",
              "phase": {}, "development": {}, "temporal_audit": {}}
    for phase in ("day", "night"):
        stages = development_data(args, phase, bundle)
        picks, metrics = fit_phase(stages, phase, bundle)
        policy["phase"][phase] = picks
        policy["development"][phase] = metrics
        audit = {k: picks[k] for k in ("candidate", "baseline", "previous", "engineered")}
        audit["logistic_250"] = {"name": "logistic", "cutoff": metrics["logistic"]["250"]["cutoff"]}
        policy["temporal_audit"][phase] = temporal_audit(stages["development"], audit)
        for family, pick in picks.items():
            summary = aggregate([counts(fields[pick["name"]] > pick["cutoff"], a)
                                 for a, fields in stages["development"]])
            pick["development"] = summary
            print(phase, family, pick["name"], summary["exact"], summary["one_cell"],
                  summary["background_alerts"], summary["background"], flush=True)
    save(args.lock, policy)


def decisions(a, phase, policy, bundle):
    fields = score(a, phase, bundle)
    return {family: (a["eligible"] & (fields[pick["name"]] > pick["cutoff"]), fields[pick["name"]])
            for family, pick in policy["phase"][phase].items()}


def positions(a, active, values, win, stamp, phase, pick):
    return [{"scan_utc": stamp, "phase": phase, "row_2km": int(y)+win.row, "col_2km": int(x)+win.col,
             "latitude": round(float(a["lat"][y, x]), 6), "longitude": round(float(a["lon"][y, x]), 6),
             "method": pick["name"], "score": float(values[y, x]), "cutoff": pick["cutoff"]}
            for y, x in zip(*np.nonzero(active))]


def verify(args, policy, bundle):
    cases = check_design(args)
    if [r["scan_utc"] for r in cases] != policy["scans"]:
        raise ValueError("Independent scans changed")
    _, points, scans, masks = checked_inputs(args)
    digest = sha256(args.lock)
    args.output.mkdir(parents=True, exist_ok=True)

    def run(case):
        stamp, phase = case["scan_utc"], case["phase"]
        path = args.output / (parse_utc(stamp).strftime("%Y%m%d_%H%M") + ".json")
        if path.exists():
            saved = json.loads(path.read_bytes())
            if saved["lock_sha256"] != digest or not all(saved[k] == v for k, v in case.items()):
                raise ValueError("A result already exists with different settings")
            return saved
        info, a = sample(case, args, points, scans, masks)
        results = {}
        for family, (alarms, fields) in decisions(a, phase, policy, bundle).items():
            row = counts(alarms, a)
            row["edge"] = counts(alarms, a, a["edge"])
            row["interior"] = counts(alarms, a, ~a["edge"])
            for key in ("high", "weak", "close_time", "modis"):
                row[key] = {"reference": int(a[key].sum()), "exact": int((alarms & a[key]).sum())}
            results[family] = row
            if family == "candidate":
                info["detections"] = positions(a, alarms, fields, Window(**case["window"]), stamp, phase,
                                                policy["phase"][phase][family])
        record = dict(info, methods=results, lock_sha256=digest)
        save(path, record)
        print(path.name, info["region"], info["counts"], flush=True)
        return record

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(run, cases))
    candidates = [c for r in records for c in r["detections"]]
    if candidates and not (args.output / "candidates.csv").exists():
        write_records(args.output / "candidates.csv", candidates)
    table = []
    for r in records:
        for family, row in r["methods"].items():
            scalar = {k: v for k, v in row.items() if isinstance(v, int)}
            table.append({k: r[k] for k in ("phase", "region", "panel_set", "scan_utc", "cloud_fraction")} |
                         {"family": family, "catalog": r["counts"]["catalog"], **scalar})
    if not (args.output / "per_scan.csv").exists():
        write_records(args.output / "per_scan.csv", table)


def detect(args, policy, bundle):
    scan, = [s for s in index_scans(args.archive) if s.start == args.detect and s.subpoint == "1050"]
    window = Window(*args.window)
    mask = index_clm(args.cloud_dir)[clm_scan_key(scan)]
    _, _, clear, edge = clouds(mask, window)
    rows, support = [], {}

    def capture(decision, refs, coords, land):
        for phase in ("day", "night"):
            a = fields_for_prediction(decision, coords, land, clear, edge, phase, None)
            support[phase] = int(a["eligible"].sum())
            if support[phase]:
                pick = policy["phase"][phase]["candidate"]
                active, values = decisions(a, phase, policy, bundle)["candidate"]
                rows.extend(positions(a, active, values, window, scan.start.isoformat(), phase, pick))

    replay_window(args.archive, args.cloud_dir, args.land_zip, scan, window, callback=capture)
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "summary.json", dict(scan_utc=scan.start.isoformat(), eligible=support,
                                            alerts=len(rows), window=args.window, lock_sha256=sha256(args.lock)))
    if rows:
        write_records(args.output / "candidates.csv", rows)


def benchmark_fhs(args, policy, bundle):
    """Score an external product at its native operating point, on the same clear land."""
    match = FHS_NAME.fullmatch(args.fhs.name)
    if not match or not args.fhs.is_file():
        raise ValueError("Expected a real full-disk FY-4B 2 km FHS product")
    scans = index_scans(args.archive)
    scan, = [s for s in scans if clm_scan_key(s) == match.groups()]
    if scan.subpoint != "1050":
        raise ValueError("This evaluation requires 105.0E navigation")
    masks = index_clm(args.cloud_dir)
    window = Window(*args.window)
    official, good = read_fhs(args.fhs, scan, window)
    case = dict(phase=args.phase, region=args.region, window=vars(window), scan_utc=scan.start.isoformat(),
                fine=scan.fine.name, coarse=scan.coarse.name, clm=masks[clm_scan_key(scan)].name)
    info, a = sample(case, args, args.points, scans, masks)
    output = {name: counts(flags, a, good) for name, (flags, _) in decisions(a, args.phase, policy, bundle).items()}
    output["fhs"] = counts(official, a, good)
    info.update(fhs=arguments_identity(args.fhs), lock_sha256=sha256(args.lock), methods=output,
                viirs=[arguments_identity(p) for p in args.points], modis=arguments_identity(args.modis_zip),
                supported=bool(output["fhs"]["reference"] and output["fhs"]["background"]),
                screening="DQF=0 and class 10/100, same target CLM, row times and reference support")
    save(args.output, info)


def arguments_identity(path):
    return {"path": str(path), "sha256": sha256(path)}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("native", "archive", "cloud-dir", "land-zip", "image-report", "image-weights", "regions", "lock"):
        cli.add_argument("--" + name, type=Path, required=True)
    for name in ("samples", "registration", "modis-zip", "output", "supplement", "fhs"):
        cli.add_argument("--" + name, type=Path)
    cli.add_argument("--points", nargs="+", type=Path)
    cli.add_argument("--phase", choices=("day", "night"))
    cli.add_argument("--region", choices=("north", "se_asia"))
    cli.add_argument("--detect", type=parse_utc)
    cli.add_argument("--window", type=int, nargs=4)
    cli.add_argument("--workers", type=int, choices=(1, 2), default=1)
    args = cli.parse_args()
    if not args.output:
        if args.lock.exists() or not args.samples or not args.registration or args.detect or args.fhs:
            cli.error("Calibration requires --samples, --registration and a new --lock")
        fit(args, load_bundle(args))
        return
    policy = json.loads(args.lock.read_bytes())
    if policy["sources"] != fingerprints(args):
        cli.error("Locked inputs or code changed")
    if args.fhs:
        if not all((args.points, args.modis_zip, args.phase, args.region, args.window)) or args.detect or args.output.exists():
            cli.error("FHS comparison requires --points --modis-zip --phase --region --window and a new output JSON")
        benchmark_fhs(args, policy, load_bundle(args))
    elif args.detect:
        if not args.window or args.output.exists():
            cli.error("Detection requires a new output directory and --window")
        detect(args, policy, load_bundle(args))
    else:
        if not args.registration or not args.modis_zip:
            cli.error("Evaluation requires --registration and --modis-zip")
        verify(args, policy, load_bundle(args))


if __name__ == "__main__":
    main()
