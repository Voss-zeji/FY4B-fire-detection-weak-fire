"""Fit native score maps on the original training dates. Never read March 2024 or FHS here."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
from scipy.ndimage import binary_dilation, maximum_filter, uniform_filter
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier

from . import __main__ as native, daylight, daylight_calibration, local_calibration, night_calibration
from . import night_consensus as night
from .context_detector import counts
from .daylight_calibration import codes
from .native_validation import save
from .rule import parent_to_child
from .viirs_clear_support import sha256
from module2 import daylight_channels, seasonal_benchmark


RATES = {"day": (1000, 3000), "night": (100, 500)}
METHODS = ("original", "center", "siblings", "spread", "spectral", "multiscale", "location", "blend")


def contrasts(temperature, valid):
    """Leave the center out. Use only observable siblings and neighbors."""
    clean = np.where(valid, temperature, 0.).astype("f8")
    weight = valid.astype("f8")

    def delta(total, number):
        available = np.rint(number - weight)
        return np.where(valid & (available > 0), clean - (total-clean) / np.maximum(1, available), 0.)

    def sibling(x):
        h, w = x.shape
        return parent_to_child(x.reshape(h//2, 2, w//2, 2).sum(axis=(1, 3)))

    fields = [delta(sibling(clean), sibling(weight))]
    for size in (3, 5, 9):
        fields.append(delta(*(uniform_filter(x, size, mode="constant") * size**2 for x in (clean, weight))))
    return fields


def evidence(a, phase):
    """The interface intentionally excludes masks derived from a reference catalog or FHS."""
    domain = a["eligible"]
    if phase == "day":
        f = daylight.features(a, a["reflectance"])
        x = f["x"]
        color = np.where(f["optical"], x[..., -1], x[..., night.FEATURES.index("local_btd")])
    else:
        x, _ = night.features(a)
        color = x[..., night.FEATURES.index("local_btd")]
    fine, coarse = a["fine"], a["coarse"]
    heat = fine[0]*20 + 295
    btd = heat - parent_to_child(coarse[0]*20 + 285)
    sibling, local, middle, wide = contrasts(heat, domain)
    color_delta = contrasts(btd, domain)[2]
    z = x[..., night.FEATURES.index("ring_z")]
    rise = x[..., night.FEATURES.index("rise")]
    thermal = .5*middle + .5*local
    peak = np.clip(thermal, -3, 16) + .5*np.clip(color_delta, -3, 12)
    spectral = .5*z + .5*color + .5*rise + .25*peak
    extra = np.stack((sibling, local, middle, wide, color_delta, heat-295, btd, thermal,
                      fine[8], fine[9], fine[10], peak, spectral), axis=-1)
    design = np.concatenate((x, extra), axis=-1).astype("f4")
    if not np.isfinite(design[domain]).all():
        raise ValueError("Non-finite native evidence")
    return design, peak, sibling, spectral


def relative(score, valid):
    """One common scale for combining scores with unrelated units."""
    n = int(valid.sum())
    result = np.zeros(valid.shape)
    if n:
        if not np.isfinite(score[valid]).all():
            raise ValueError("Missing eligible score")
        result[valid] = -np.log((rankdata(-score[valid]) - .5) / n)
    return result


def scores(a, phase, original, models):
    """Rank before any geographic trim, product intersection, budget or label lookup."""
    valid = a["eligible"]
    x, peak, sibling, spectral = evidence(a, phase)
    primary = relative(original, valid)
    ring = np.ones((3, 3), bool)
    ring[1, 1] = False
    neighbor = maximum_filter(primary, footprint=ring, mode="constant")
    center = relative(peak, valid)
    maps = dict(original=original, center=primary + .65*center,
                siblings=primary + .4*relative(sibling, valid),
                spread=primary - .6*np.maximum(neighbor-primary, 0.) + .2*center,
                spectral=primary + relative(spectral, valid))
    for name, model in models.items():
        score = np.zeros_like(primary)
        if valid.any():
            score[valid] = model.decision_function(x[valid])
        maps[name] = score
    maps["blend"] = (primary + relative(maps["location"], valid)
                     + .5*relative(maps["multiscale"], valid) + .5*center)
    return {name: np.where(valid, maps[name], -np.inf) for name in METHODS}


def training_masks(a):
    support = a["eligible"] & a.get("owned", True)
    positive, background = a["positive"] & support, a["background"] & support
    if (positive & background).any():
        raise ValueError("Reference present in background")
    # Neighboring unlabelled cells compete only for exact location, never for background metrics.
    near = binary_dilation(positive, structure=np.ones((3, 3), bool)) & support & ~(positive | background)
    return positive, background, near


def fit(rows):
    x, labels, neighbors = (np.concatenate(items) for items in zip(*rows))
    models = {}
    for name in ("multiscale", "location"):
        use = ~neighbors if name == "multiscale" else np.ones_like(neighbors)
        tree = HistGradientBoostingClassifier(max_iter=90, max_leaf_nodes=12, min_samples_leaf=50,
                    learning_rate=.08, l2_regularization=5., early_stopping=False, random_state=0)
        weights = np.where(labels, 10., np.where(neighbors, .5, 1.))
        models[name] = tree.fit(x[use], labels[use], sample_weight=weights[use])
    return models


def development(records, phase, models):
    by_time = defaultdict(list)
    for case, a, original in records:
        valid = a["eligible"] & a.get("owned", True)
        maps = scores(a, phase, original, models)
        for ppm in RATES[phase]:
            cells = np.flatnonzero(valid)
            k = max(1, len(cells)*ppm//1_000_000) if len(cells) else 0
            result = dict(positives=codes(a["positive"] & valid, case["window"]), alarms={}, methods={})
            for method, score in maps.items():
                selected = cells[np.argsort(-score.flat[cells].astype(float), kind="stable")[:k]]
                flag = np.zeros_like(valid)
                flag.flat[selected] = True
                result["alarms"][method] = codes(flag, case["window"])
                result["methods"][method] = counts(flag, a, valid)
            by_time[case["scan_utc"], ppm].append(dict(scan_utc=case["scan_utc"], phase=phase,
                                                      region="", native=result))
    totals = {method: Counter() for method in METHODS}
    for cases in by_time.values():
        for name, values in seasonal_benchmark.merge_scan(cases, "native")["methods"].items():
            totals[name].update(values)
    selected = max(totals, key=lambda k: (totals[k]["exact"], totals[k]["one_cell"], -totals[k]["background_alerts"]))
    return dict(selected=selected, development=totals, budgets_ppm=RATES[phase])


def train_phase(args, phase, prior, profile):
    is_day = phase == "day"
    lock = profile[0] if is_day else json.loads((args.root / "night_consensus/detector_lock.json").read_bytes())
    loader = daylight_calibration if is_day else night_calibration
    index = json.loads((args.cache / "index.json").read_bytes()) if is_day else None
    training, dev, seen = [], [], set()
    totals = Counter()
    for case, a, stage, identity in loader.samples(args, prior):
        stamp, win = case["scan_utc"], case["window"]
        key = daylight_channels.cache_key(stamp, win) if is_day else identity["sha256"]
        frozen = lock["inputs"][key]
        if (key in seen or stamp[:7] not in ("2026-03", "2024-04", "2024-07")
                or (frozen["stage"], frozen["scan_utc"], frozen["window"]) != (stage, stamp, win)):
            raise ValueError("Unregistered or repeated fitting window")
        seen.add(key)
        if stage == "calibration":
            continue  # This comparison uses fixed budgets, not new operating thresholds.
        if is_day:
            if (frozen["thermal"] != identity["thermal"] or frozen["sha256"] != index["windows"][key]["sha256"]):
                raise ValueError("Different daytime sample")
            a["reflectance"] = daylight_channels.load(args.cache, index, case, thermal_plane=a["fine"][0])
        if stage == "train":
            pos, bg, near = training_masks(a)
            use = pos | bg | near
            training.append((evidence(a, phase)[0][use], pos[use], near[use]))
            totals.update(windows=1, positives=int(pos.sum()), background=int(bg.sum()), neighbors=int(near.sum()))
        elif stage == "development":
            original = (daylight.detect(a, a["reflectance"], profile)[0] if is_day
                        else night.detect(a, profile[0]["selected"], profile[1])[0])
            dev.append((case, a, original))
    if seen != set(lock["inputs"]):
        raise ValueError("Incomplete development archive")
    models = fit(training)
    report = development(dev, phase, models)
    print(phase, totals, report["selected"], flush=True)
    return models, dict(report, training=totals, development_windows=len(dev))


def train(args):
    dest = args.root / "native"
    output = dest / "ranking_lock.json"
    weights = dest / "data/ranking.joblib"
    if output.exists() or weights.exists():
        raise FileExistsError("Ranking run already present")
    args.season, args.cache = args.root / "local_evidence", args.root / "daylight/data"
    prior = local_calibration.checked_profile(args.season / "detector_lock.json", args.land_zip)
    day, night_profile, hashes = native.load_profiles(args.root)
    models, phases = {}, {}
    for key, profile in (("night", night_profile), ("day", day)):
        models[key], phases[key] = train_phase(args, key, prior, profile)
    weights.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=dest) as tmp:
        path = Path(tmp) / weights.name
        joblib.dump(models, path)
        spec = Path(tmp) / output.name
        save(spec, dict(phases=phases, release=hashes, source=sha256(Path(__file__)), weights=sha256(path),
                        night_training=sha256(args.root / "night_consensus/detector_lock.json"),
                        purpose="Native ranking research only. Development budgets overlap and are not pooled recall."))
        path.rename(weights)
        spec.rename(output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "refs", "cloud-dir", "land-zip"):
        cli.add_argument("--" + key, type=Path, required=True)
    train(cli.parse_args())
