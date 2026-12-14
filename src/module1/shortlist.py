"""Select K distinct native alerts from six top-8K lists without polar or product positions."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
import torch

from . import consensus, daylight, fire_ranking, heat_localization, local_calibration
from . import night_consensus, temporal_detection
from .native_validation import save
from .viirs_clear_support import sha256


def propose(maps, domain, k):
    """Return unique row-major flat indices and their full-domain ranks, one column per source."""
    if (domain.ndim != 2 or domain.dtype != bool or type(k) is not int or not 0 <= k <= domain.sum()):
        raise ValueError("Invalid support or core budget")
    ids = np.flatnonzero(domain)
    ranks = np.empty((len(ids), len(consensus.SOURCES)), dtype=np.int32)
    for col, key in enumerate(consensus.SOURCES):
        plane = maps[key]
        if plane.shape != domain.shape or not np.isfinite(plane.flat[ids]).all():
            raise ValueError(f"Missing or misaligned scores: {key}")
        order = np.argsort(-plane.flat[ids].astype(float), kind="stable")
        ranks[order, col] = np.arange(1, len(ids)+1)
    keep = (ranks <= 8*k).any(axis=1)
    return ids[keep], ranks[keep]


def features(a, phase, maps, scale, domain, k):
    ids, ranks = propose(maps, domain, k)
    if not k:
        return ids, ranks, None
    # All local contrasts are computed with the original halo, before product/ownership trimming.
    patch, pulse, steady, peak = heat_localization.footprint(a, phase)
    now, past, seen = temporal_detection.history(a)
    history = temporal_detection.filters(now, past, seen)
    raw = np.column_stack([(maps[key].flat[ids]-scale[key]["center"])/scale[key]["span"]
                           for key in consensus.SOURCES])
    depth = np.log((k+.5)/(ranks-.5)).clip(-5, 5)
    thermal = np.column_stack([x.flat[ids] for x in (pulse, steady, peak, *history.values())])
    design = np.column_stack((depth, raw.clip(-3, 5), (ranks <= k).mean(1), (ranks <= 2*k).mean(1),
                              patch.reshape(domain.size, -1)[ids, :16]/4, thermal.clip(-10, 20)/4))
    if not np.isfinite(design).all():
        raise ValueError("Missing shortlist evidence")
    return ids, ranks, design


def top(ids, scores, k, domain):
    if scores.shape != ids.shape or not np.isfinite(scores).all() or not 0 <= k <= len(ids):
        raise ValueError("Cannot fill the requested shortlist budget")
    selected = ids[np.argsort(-scores, kind="stable")[:k]]
    flag = np.zeros_like(domain)
    flag.flat[selected] = True
    if flag.sum() != k or np.any(flag & ~domain):
        raise ValueError("Duplicate or out-of-domain selection")
    return flag


def scores(ranks, design, k, models):
    """The vote, fitted comparisons and consensus-regularized alternatives share the same pool."""
    if not k:
        return {name: np.empty(0) for name in ("vote", *models, "guarded")}
    vote = np.mean(k/(ranks+k), axis=1)
    result = dict(vote=vote)
    for name, weights in models.items():
        result[name] = design @ np.asarray(weights)
    result["guarded"] = result["weak_pair"] + 3*vote
    return result


def select(a, phase, maps, domain, k, policy):
    spec = policy["shortlist"][phase]
    ids, ranks, x = features(a, phase, maps, policy["phases"][phase]["scale"], domain, k)
    values = scores(ranks, x, k, spec["models"])[spec["selected"]]
    plane = np.full(domain.shape, -np.inf)
    plane.flat[ids] = values
    return top(ids, values, k, domain), plane, len(ids)


def fit_pairs(batches):
    """Compare positives only with competitors in the same list. Nearby unknowns get reduced weight."""
    differences, weights, weak = [], [], []
    for _, ranks, x, k, pos, bg, near, faint in batches:
        competitors = np.flatnonzero(bg | near)
        positives = np.flatnonzero(pos)
        if not len(positives) or not len(competitors):
            continue
        # Limit the influence of long lists. Compare against competitors with the best rank support.
        order = np.argsort(-np.mean(k/(ranks[competitors]+k), axis=1), kind="stable")
        rivals = competitors[order[:16]]
        i, j = np.repeat(positives, len(rivals)), np.tile(rivals, len(positives))
        differences.append(x[i]-x[j])
        weights.append(np.where(bg[j], 1., .35)/len(rivals))
        weak.append(faint[i])
    x, w, faint = map(np.concatenate, (differences, weights, weak))
    reverse = np.vstack((x, -x))
    labels = np.arange(len(reverse)) < len(x)
    models = {}
    for name, weight in (("pair", w), ("weak_pair", w*np.where(faint, 3., 1.))):
        estimator = LogisticRegression(C=.25, fit_intercept=False, max_iter=500)
        estimator.fit(reverse, labels, sample_weight=np.tile(weight, 2))
        models[name] = estimator.coef_[0].tolist()
    return models, dict(pairs=len(x), weak_pairs=int(faint.sum()))


def calibrate(args):
    torch.set_num_threads(1)
    out = args.root/"native/shortlist_lock.json"
    if out.exists():
        raise FileExistsError(out)
    _, policy, models, day, night, digest = consensus.load(args.root)
    args.season, args.cache = args.root/"local_evidence", args.root/"daylight/data"
    prior = local_calibration.checked_profile(args.season/"detector_lock.json", args.land_zip)
    dark = json.loads((args.root/"night_consensus/detector_lock.json").read_bytes())
    phases = {}
    for phase, parent in (("night", dark), ("day", day[0])):
        groups = {"calibration": [], "development": []}
        windows = []
        for case, a, stage in temporal_detection.samples(args, prior, phase, parent):
            if stage == "train":
                continue  # Base scorers have already seen these labels.
            original = (daylight.detect(a, a["reflectance"], day)[0] if phase == "day"
                        else night_consensus.detect(a, night[0]["selected"], night[1])[0])
            maps = consensus.components(a, phase, original, models)
            domain = a["eligible"] & a.get("owned", True)
            windows.append(dict(stage=stage, scan_utc=case["scan_utc"], window=case["window"]))
            if not domain.any():
                continue
            for ppm in fire_ranking.RATES[phase]:
                k = max(1, int(domain.sum())*ppm//1_000_000)
                ids, ranks, x = features(a, phase, maps, policy["phases"][phase]["scale"], domain, k)
                masks = (*fire_ranking.training_masks(a), a["weak"])
                groups[stage].append((ids, ranks, x, k, *(m.flat[ids] for m in masks)))
        weights, support = fit_pairs(groups["calibration"])
        totals = {}
        for ids, ranks, x, k, pos, bg, near, faint in groups["development"]:
            for name, value in scores(ranks, x, k, weights).items():
                take = np.argsort(-value, kind="stable")[:k]
                totals.setdefault(name, Counter()).update(
                    alerts=k, exact=int(pos[take].sum()), weak=int((faint[take] & pos[take]).sum()),
                    background=int(bg[take].sum()))
        def criterion(name):
            t = totals[name]
            return (t["exact"] + (t["weak"] if phase == "night" else 0), t["exact"], -t["background"])
        selected = max(totals, key=criterion)
        phases[phase] = dict(selected=selected, models=weights, calibration=support, windows=windows,
                             development=totals, budgets_ppm=fire_ranking.RATES[phase])
        print(phase, selected, support, totals, flush=True)
    save(out, dict(source=sha256(Path(__file__)), consensus=digest, phases=phases,
         scope="Calibration within-list pairs only. Development uses two proxy quotas per window. "
               "No FHS or March 2024 labels used for fitting or selection."))


def load(root):
    engine, policy, models, day, night, digest = consensus.load(root)
    path = root/"native/shortlist_lock.json"
    lock = json.loads(path.read_bytes())
    if lock["source"] != sha256(Path(__file__)) or lock["consensus"] != digest:
        raise ValueError("Changed shortlist or proposal models")
    return engine, dict(policy, shortlist=lock["phases"]), models, day, night, sha256(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "refs", "cloud-dir", "land-zip"):
        parser.add_argument("--"+key, required=True, type=Path)
    calibrate(parser.parse_args())
