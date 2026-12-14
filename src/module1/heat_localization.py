"""Learn where to put an alert within a thermal footprint using training-only pair differences."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter
from sklearn.linear_model import LogisticRegression

from . import __main__ as native, daylight, daylight_calibration, fire_ranking as rank
from . import local_calibration, night_calibration, night_consensus as night
from .native_validation import save
from .rule import parent_to_child
from .viirs_clear_support import sha256
from module2 import daylight_channels


METHODS = ("pulse", "persistent", "color_peak", "patch", "pair_rank", "patch_fusion")


def footprint(a, phase):
    """Directional, unshifted native measurements. Missing neighbors provide no evidence."""
    fine = a["fine"]
    valid = a["eligible"]
    heat = fine[0]*20 + 295
    color = heat - parent_to_child(a["coarse"][0]*20 + 285)
    sibling, local, middle, wide = rank.contrasts(heat, valid)
    history, observed = np.split(a["temporal"], 2)
    count = (observed > 0).sum(0)
    mean = np.where(observed > 0, history*8, 0.).sum(0) / np.maximum(1, count)
    rise = np.maximum(fine[4]*6, fine[5]*3.9)
    spatial = np.where(np.isfinite(a["spatial"]), fine[1]*8, middle)
    signal = np.minimum(spatial, mean)
    if phase == "day":
        light, usable = daylight.reflection_control(a, a["reflectance"])
        corrected = np.where(usable, light[..., -1], middle)
    else:
        corrected = rank.contrasts(color, valid)[2]
    # Keep sign, limit saturated peaks and the influence of unavailable or cloud-edge history.
    pulse = middle + corrected + np.clip(rise, -3, 6)
    persistent = middle + corrected + np.clip(signal, -3, 6)
    peak = np.minimum(local + 2, middle) + .5*color + corrected
    fields = [sibling, local, middle, wide, color, fine[2]*4, fine[3]*8, rise, count, mean,
              corrected, fine[12], a["edge"], signal, np.maximum(0., spatial), np.maximum(0., local)]
    for plane in (spatial, corrected, mean):
        pad = np.pad(np.where(valid, plane, 0.), 1)
        for y in range(3):
            for x in range(3):
                fields.append(pad[y:y+heat.shape[0], x:x+heat.shape[1]])
    design = np.stack(fields, axis=-1).clip(-10, 20).astype("f4")
    if not np.isfinite(design[valid]).all():
        raise ValueError("Non-finite footprint feature")
    return design, pulse, persistent, peak


def pairs(a, phase):
    """Each positive competes with nearby alternatives and a hot catalog-negative in the same window."""
    pos, bg, near = rank.training_masks(a)
    y, x = np.nonzero(pos)
    if not len(y):
        return []
    design, _, _, peak = footprint(a, phase)
    alternatives = np.where(near | bg, peak, -np.inf)
    rows = []
    # Each direction is used once. Never treat another matched positive as an alternative.
    for dy, dx in ((-1,-1), (-1,0), (-1,1), (0,-1), (0,1), (1,-1), (1,0), (1,1)):
        yy, xx = y+dy, x+dx
        keep = (yy >= 0) & (xx >= 0) & (yy < pos.shape[0]) & (xx < pos.shape[1])
        ids = np.flatnonzero(keep)
        take = ids[np.isfinite(alternatives[yy[ids], xx[ids]])]
        if take.size:
            rows.append(design[y[take], x[take]] - design[yy[take], xx[take]])
    if bg.any():
        negatives = design[bg][np.argsort(-peak[bg], kind="stable")[:len(y)]]
        rows.append(design[pos] - negatives[np.arange(len(y)) % len(negatives)])
    return rows


def scores(a, phase, original, coefficients):
    x, pulse, persistent, peak = footprint(a, phase)
    valid = a["eligible"]
    prior = rank.relative(original, valid)
    patch = x @ np.asarray(coefficients, dtype=float)
    rerank = rank.relative(patch, valid)
    # A nearby maximum cannot contribute without local support.
    supported = np.minimum(peak, maximum_filter(np.where(valid, persistent, -np.inf), 3, mode="constant",
                                                cval=-np.inf))
    extra = rank.relative(supported, valid)
    maps = dict(pulse=prior + rank.relative(pulse, valid),
                persistent=prior + rank.relative(persistent, valid),
                color_peak=prior + rank.relative(peak, valid), patch=patch, pair_rank=prior + rerank,
                patch_fusion=prior + .5*rerank + .5*extra)
    return {k: np.where(valid, v, -np.inf) for k, v in maps.items()}


def development_maps(records, phase, coef):
    """Use existing scan-level matching after selecting the same development budget in every core."""
    for case, a, original in records:
        support = a["eligible"] & a.get("owned", True)
        cases = dict(eligible=support, positive=a["positive"] & support, background=a["background"] & support,
                     weak=a["weak"] & support, edge=a["edge"],
                     window=case["window"], scan_utc=case["scan_utc"], scores={})
        cells = np.flatnonzero(support)
        for name, score in scores(a, phase, original, coef).items():
            ordered = cells[np.argsort(-score.flat[cells], kind="stable")]
            ranks = np.zeros_like(score, dtype="f8")
            ranks.flat[ordered] = np.arange(len(cells), 0, -1)
            cases["scores"][name] = ranks
        yield cases


def choose(records, phase, coef):
    cases = list(development_maps(records, phase, coef))
    evaluate = daylight_calibration.evaluate if phase == "day" else night_calibration.measure
    totals = {name: Counter() for name in METHODS}
    for ppm in rank.RATES[phase]:
        for c in cases:
            n = int(c["eligible"].sum())
            k = max(1, n*ppm//1_000_000) if n else 0
            for name in METHODS:
                c["scores"][name + "_quota"] = c["scores"][name] - (n-k)
        for name in METHODS:
            counts = evaluate(cases, name + "_quota", 0.)
            totals[name].update({k: counts[k] for k in ("alerts", "exact", "one_cell", "background_alerts")})
    return totals


def train(args):
    target = args.root / "native/localization_lock.json"
    if target.exists():
        raise FileExistsError("Existing localization fit")
    args.season, args.cache = args.root / "local_evidence", args.root / "daylight/data"
    prior = local_calibration.checked_profile(args.season / "detector_lock.json", args.land_zip)
    day, dark, hashes = native.load_profiles(args.root)
    phases = {}
    index = json.loads((args.cache / "index.json").read_bytes())
    for phase, loader, profile in (("night", night_calibration, dark), ("day", daylight_calibration, day)):
        lock = profile[0] if phase == "day" else json.loads((args.root / "night_consensus/detector_lock.json").read_bytes())
        samples, dev, seen = [], [], set()
        for case, a, stage, source in loader.samples(args, prior):
            stamp, win = case["scan_utc"], case["window"]
            key = daylight_channels.cache_key(stamp, win) if phase == "day" else source["sha256"]
            row = lock["inputs"][key]
            if (key in seen or stamp[:7] not in ("2026-03", "2024-04", "2024-07")
                    or (row["stage"], row["scan_utc"], row["window"]) != (stage, stamp, win)):
                raise ValueError("Changed training identity")
            seen.add(key)
            if stage == "calibration":
                continue
            if phase == "day":
                if source["thermal"] != row["thermal"] or index["windows"][key]["sha256"] != row["sha256"]:
                    raise ValueError("Daylight pair changed")
                a["reflectance"] = daylight_channels.load(args.cache, index, case, thermal_plane=a["fine"][0])
            if stage == "train":
                samples.extend(pairs(a, phase))
            elif stage == "development":
                original = (daylight.detect(a, a["reflectance"], profile)[0] if phase == "day"
                            else night.detect(a, dark[0]["selected"], dark[1])[0])
                dev.append((case, a, original))
        if seen != set(lock["inputs"]):
            raise ValueError("Incomplete fitting windows")
        x = np.concatenate(samples)
        model = LogisticRegression(C=.02, fit_intercept=False, max_iter=500, solver="newton-cg")
        model.fit(np.concatenate((x, -x)), np.repeat([1, 0], len(x)))
        if model.n_iter_[0] >= model.max_iter:
            raise ValueError("Unconverged pairwise ranker")
        coef = model.coef_[0].tolist()
        totals = choose(dev, phase, coef)
        selected = max(totals, key=lambda k: (totals[k]["exact"], totals[k]["one_cell"], -totals[k]["background_alerts"]))
        phases[phase] = dict(selected=selected, pairs=len(x), coefficients=coef, development=totals)
        print(phase, len(x), selected, totals, flush=True)
    save(target, dict(phases=phases, release=hashes, source=sha256(Path(__file__)),
                      parent=sha256(args.root / "native/ranking_lock.json"),
                      purpose="Exploratory localization. No March 2024 data in fitting or development selection."))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "refs", "cloud-dir", "land-zip"):
        cli.add_argument("--" + key, type=Path, required=True)
    train(cli.parse_args())
