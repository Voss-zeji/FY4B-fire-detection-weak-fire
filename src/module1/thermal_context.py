"""Native 2 km fire scoring with local spectral contrast and causal temperature changes."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression

from .context_detector import aggregate, counts, development_data, fingerprints, load_bundle, positions
from .control_calibration import fit_threshold
from .input_inventory import thermal_window_quality
from .native_models import load_samples
from .native_validation import save
from .observations import Window, clm_scan_key, index_clm, index_scans
from .rule import parent_to_child, parse_utc, space_background, write_records
from .viirs_clear_support import sha256
from module2.regional_samples import clouds, fields_for_prediction, replay_window


METHODS = ("contrast", "pulse", "learned", "hybrid", "near", "near_rank", "near_norm")
RATES = (1000, 850, 750, 600, 500, 400, 300, 250, 200, 150, 100, 75, 50)
FEATURES = ("heat", "robust_heat", "local_btd", "btd_change", "rise", "new_heat",
            "persistence", "neighbor", "compact", "history")


def evidence(fine, coarse, temporal):
    """Use a 4 km parent as a shared longwave control, without sharpening the image."""
    valid = fine[11] > 0
    bt = fine[0] * 20 + 295
    btd = bt - parent_to_child(coarse[0] * 20 + 285)
    # coarse[4] is the fraction of background-eligible children after the cloud buffer.
    clean = valid & (parent_to_child(coarse[4]) == 1)
    center, mad, quality = space_background(btd, clean, valid)
    local = np.where(quality > 0, (btd - center) / np.maximum(1.4826 * mad, 1.25), 0.)
    delta = fine[1] * 8
    scale = np.maximum(1.4826 * fine[2] * 4, 1.5)
    robust = delta / scale
    history, present = np.split(temporal, 2)
    n = present.sum(axis=0)
    last = (history * present).sum(axis=0) * 8 / np.maximum(1, n)
    change = np.where(n > 0, (delta - last) / scale, 0.)
    sustained = np.minimum(np.maximum(delta, 0), np.maximum(last, 0)) / scale
    ring = np.ones((3, 3), dtype=bool)
    ring[1, 1] = False
    adjacent = maximum_filter(np.where(valid, np.maximum(robust, 0.), 0.), footprint=ring,
                              mode="constant", cval=0.)
    # A neighboring detection alone cannot turn an unremarkable center into a fire.
    neighbor = np.minimum(np.maximum(robust, 0), adjacent)
    rise = np.maximum(fine[4], fine[5] * .65) * 3
    fields = (delta / 3, robust, local, parent_to_child(coarse[2]) * 3,
              rise, change, sustained, neighbor, robust - adjacent,
              np.where(fine[12] > 0, fine[3] * 2, 0.))
    return np.clip(np.stack(fields, axis=-1), -4, 12).astype("f4")


def fit_linear(samples):
    """Each scene contributes its labelled cells. No absolute coordinates or time-of-day proxies."""
    inputs, labels = [], []
    for s in samples:
        f = s.frame
        mask = f.positive | s.background
        inputs.append(evidence(f.fine, f.coarse, s.temporal_fine)[mask])
        labels.append(f.positive[mask])
    X, y = np.concatenate(inputs), np.concatenate(labels)
    model = LogisticRegression(class_weight="balanced", max_iter=500, C=.2, solver="newton-cg").fit(X, y)
    if model.n_iter_[0] >= model.max_iter:
        raise ValueError("Unconverged context regression")
    return dict(weights=dict(zip(FEATURES, model.coef_[0].tolist())), bias=float(model.intercept_[0]),
                train_windows=len(samples), positives=int(y.sum()), background=int((~y).sum()))


def scores(a, model):
    x = evidence(a["fine"], a["coarse"], a["temporal"])
    heat, robust, local, btd, rise, change, sustained, neighbor, compact, history = np.moveaxis(x, -1, 0)
    # Centered differences suppress terrain that is similarly warm in both channels.
    contrast = .4 * heat + .55 * robust + .65 * local + .3 * btd
    support = .35 * change + .25 * rise + .25 * history + .2 * sustained
    weak_edge = a["edge"] & (support < .5) & (btd < 1)
    pulse = contrast + support + .2 * neighbor + .15 * compact - weak_edge * 1.25
    odds = x @ np.array([model["weights"][k] for k in FEATURES], dtype="f4") + model["bias"]
    hybrid = pulse + 2 * np.tanh(odds / 3)
    domain = a["eligible"]
    valid = domain & (heat > 0) & ((local > 0) | (btd > 0) | (change > 0))
    nearby = maximum_filter(np.where(domain, odds, -np.inf), size=3, mode="constant", cval=-np.inf)
    near = .55 * odds + .45 * nearby
    rank = np.full_like(near, -np.inf)
    normalized = np.full_like(near, -np.inf)
    if domain.sum() >= 64:
        # Calibrate ranks on the observable scene, never just the labelled background.
        values = near[domain]
        rank[domain] = (rankdata(values) - .5) / values.size
        med, high = np.percentile(values, (50, 95))
        normalized[domain] = (values - med) / max(high - med, .3)
    confident = (heat > .25) & ((robust > .8) | (local > 1)) & ((local > 0) | (btd > 0))
    rank[~confident] = -np.inf
    return {k: np.where(valid, s, -np.inf) for k, s in
            zip(METHODS, (contrast, pulse, odds, hybrid, near, rank, normalized), strict=True)}


def select(stages, model):
    """Estimate cutoffs only on calibration. Select the route on separate development scans."""
    data = {k: [(a, scores(a, model)) for a, _ in pairs] for k, pairs in stages.items()}
    trials = []
    for method in METHODS:
        background = np.concatenate([v[method][a["background"]] for a, v in data["calibration"]])
        for rate in RATES:
            cutoff, cap = fit_threshold(background, rate)
            if not np.isfinite(cutoff):
                continue
            dev = [counts(v[method] > cutoff, a) for a, v in data["development"]]
            total = aggregate(dev)
            trials.append(dict(name=method, ppm=rate, cutoff=cutoff, calibration_cells=int(background.size),
                               calibration_alerts=int((background > cutoff).sum()), cap=cap, development=total,
                               windows_hit=sum(m["exact"] > 0 for m in dev)))
    valid = [t for t in trials if t["development"]["reference"] and t["development"]["background"]
             and t["development"]["background_alerts"] * 1000 <= t["development"]["background"]]
    if not valid:
        raise ValueError("No development operating point inside the background budget")

    def key(t):
        m = t["development"]
        return m["exact"], m["one_cell"], t["windows_hit"], -m["background_alerts"]

    winner = max(valid, key=key)
    return dict(model=model, selected=winner, trials=trials)


def fit(args):
    policy = json.loads(args.lock.read_bytes())
    if fingerprints(args) != policy["sources"]:
        raise ValueError("Previous model inputs changed")
    datasets, _ = load_samples([(args.native / "native_development.json", args.native / "data"),
                                (args.native / "additional_development.json", args.native / "data/additional")])
    bundle = load_bundle(args)
    report = dict(source_sha256=sha256(Path(__file__)), previous_lock_sha256=sha256(args.lock),
                  land_sha256=sha256(args.land_zip), phase={})
    for phase in ("day", "night"):
        model = fit_linear(datasets[phase]["train"])
        stages = development_data(args, phase, bundle)
        result = select(stages, model)
        prior = {}
        for name in ("baseline", "previous", "candidate", "adaptive_thermal_1000"):
            pick = policy["phase"][phase][name]
            prior[name] = aggregate([counts(v[pick["name"]] > pick["cutoff"], a)
                                     for a, v in stages["development"]])
        result.update(controls=prior, calibration_scans=len(stages["calibration"]),
                      development_scans=len(stages["development"]))
        report["phase"][phase] = result
        print(phase, result["selected"], flush=True)
    args.profile.parent.mkdir(parents=True, exist_ok=True)
    save(args.profile, report)


def checked_profile(profile, land_zip):
    result = json.loads(profile.read_bytes())
    if result["source_sha256"] != sha256(Path(__file__)) or result["land_sha256"] != sha256(land_zip):
        raise ValueError("Detector source or land mask changed since calibration")
    return result


def detect(args):
    """Run on an original FY scan. Catalogues and the old model bundle are unnecessary."""
    profile = checked_profile(args.profile, args.land_zip)
    scan, = [s for s in index_scans(args.archive) if s.start == args.detect and s.subpoint == "1050"]
    win = Window(*args.window)
    qc = thermal_window_quality(scan, win)
    if qc["zero_dn_window"]:
        raise ValueError("Unusable all-zero C07 and C13 target")
    _, _, clear, edge = clouds(index_clm(args.cloud_dir)[clm_scan_key(scan)], win)
    rows, support = [], {}

    def capture(decision, refs, coords, land):
        for phase, spec in profile["phase"].items():
            a = fields_for_prediction(decision, coords, land, clear, edge, phase, args.region)
            support[phase] = int(a["eligible"].sum())
            if not support[phase]:
                continue
            pick = spec["selected"]
            values = scores(a, spec["model"])[pick["name"]]
            rows.extend(positions(a, values > pick["cutoff"], values, win, scan.start.isoformat(), phase, pick))

    replay_window(args.archive, args.cloud_dir, args.land_zip, scan, win, callback=capture)
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "summary.json", dict(scan_utc=scan.start.isoformat(), window=args.window,
         eligible=support, alerts=len(rows), region=args.region, quality=qc, profile_sha256=sha256(args.profile)))
    if rows:
        write_records(args.output / "candidates.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "cloud-dir", "land-zip", "profile"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("native", "image-report", "image-weights", "regions", "supplement", "lock", "samples", "output"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--detect", type=parse_utc)
    parser.add_argument("--window", type=int, nargs=4)
    parser.add_argument("--region", choices=("north", "se_asia"))
    args = parser.parse_args()
    if args.detect:
        if not args.window or not args.output:
            parser.error("Detection requires --window and --output")
        detect(args)
    else:
        if args.profile.exists() or not all((args.native, args.image_report, args.image_weights, args.regions,
                                             args.supplement, args.lock, args.samples)):
            parser.error("Supply the original calibration inputs and a new profile path")
        fit(args)


if __name__ == "__main__":
    main()
