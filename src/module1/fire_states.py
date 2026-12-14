"""Estimate a causal background / weak / other-fire posterior from native C07 contrast."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter, uniform_filter

from . import __main__ as native, fire_ranking as rank, heat_localization, local_calibration
from . import operating_audit, temporal_detection as temporal
from .native_validation import save
from .rule import parent_to_child
from .viirs_clear_support import sha256
from module2 import ranking_replay as replay


EDGES = (-3., -1., 0., .5, 1., 1.5, 2., 3., 4., 6., 9., 14., 22.)
METHODS = ("anchor", "snapshot", "prior_15", "prior_30", "prior_60", "weak_prior",
           "capacity", "capacity_time", "onset_guard")


def fit(args):
    output = args.root / "native/state_lock.json"
    if output.exists():
        raise FileExistsError("Existing state model")
    args.season, args.cache = args.root / "local_evidence", args.root / "daylight/data"
    prior = local_calibration.checked_profile(args.season / "detector_lock.json", args.land_zip)
    day, _, hashes = native.load_profiles(args.root)
    night = args.root / "night_consensus/detector_lock.json"
    phases = {}
    for phase, parent in (("night", replay.read(night)), ("day", day[0])):
        counts = np.zeros((3, len(EDGES)+1), dtype=np.int64)
        windows = 0
        for _, a, stage in temporal.samples(args, prior, phase, parent):
            if stage != "train":
                continue
            windows += 1
            pos, bg, _ = rank.training_masks(a)
            x = a["fine"][1]*8
            valid = np.isfinite(a["spatial"]) & np.isfinite(x)
            for i, mask in enumerate((bg, pos & a["weak"], pos & ~a["weak"])):
                counts[i] += np.bincount(np.digitize(x[valid & mask], EDGES), minlength=counts.shape[1])
        if np.any(counts.sum(axis=1) == 0):
            raise ValueError("No empirical support for a state")
        phases[phase] = dict(counts=counts.tolist(), windows=windows,
                             selected="prior_30" if phase == "night" else "capacity_time")
        print(phase, windows, counts.sum(1), flush=True)
    save(output, dict(phases=phases, release=hashes, night_training=sha256(night), edges=EDGES,
         source=sha256(Path(__file__)), temporal=sha256(Path(temporal.__file__)),
         note="Lag emissions estimated from train-only current contrasts. Retention exp(-15/minutes). "
              "State dwell times are hypotheses. This is not a calibrated fire probability."))


def posterior(a, counts, minutes):
    """Transition through missing lags, never assimilate a missing value as a zero anomaly."""
    sizes = counts.sum(1)
    stationary = (sizes/sizes.sum())[:, None, None]
    emission = (counts+.5)/(sizes[:, None]+.5*counts.shape[1])
    memory = np.exp(-15./minutes)
    valid = a["eligible"]
    raw, seen = np.split(a["temporal"], 2)
    if raw.shape != (4, *valid.shape) or not np.isin(seen, (0, 1)).all():
        raise ValueError("Bad temporal axes or flags")

    def update(state, values, mask):
        likelihood = emission[:, np.digitize(values, EDGES)]
        weighted = state * np.where(mask, likelihood, 1.)
        return weighted/weighted.sum(0)

    state = stationary
    any_history = np.zeros_like(valid)
    for x, flag in zip(raw[::-1], seen[::-1]):
        mask = (flag > 0) & np.isfinite(x) & valid
        any_history |= mask
        state = memory*update(state, 8*x, mask) + (1-memory)*stationary
    current = a["fine"][1]*8
    support = np.isfinite(a["spatial"]) & np.isfinite(current) & valid
    now = update(stationary, current, support)
    filtered = update(state, current, support)
    # Compare posterior log odds to a current-only counterfactual with identical emissions.
    def odds(p):
        return np.log((p[1]+p[2])/p[0])
    effect = np.where(any_history, odds(filtered)-odds(now), 0.)
    weak = np.where(any_history, np.log(filtered[1]/filtered[0])-np.log(now[1]/now[0]), 0.)
    return odds(now), effect, weak, np.where(valid, 1-filtered[0], 0.)


def scores(a, phase, frozen, policy):
    valid = a["eligible"]
    counts = np.asarray(policy["counts"], dtype=float)
    if phase == "day":
        peak = heat_localization.footprint(a, phase)[-1]
        color = a["fine"][0]*20 + 295 - parent_to_child(a["coarse"][0]*20 + 285)
        anchor = rank.relative(frozen, valid) + rank.relative(peak, valid) + .5*rank.relative(color, valid)
    else:
        anchor = frozen
    out = dict(anchor=anchor)
    for duration in (15, 60, 30):
        snapshot, gain, weak, probability = posterior(a, counts, duration)
        out[f"prior_{duration}"] = anchor + .75*np.clip(gain, -1.5, 2.)
    out["snapshot"] = snapshot
    out["weak_prior"] = anchor + .75*np.clip(weak, -1.5, 2.)
    mass = uniform_filter(probability, size=3, mode="constant")*9
    # A dense group can support multiple alerts. Reduce competition mostly around isolated peaks.
    for name, score in (("capacity", anchor), ("capacity_time", out["prior_30"])):
        local = maximum_filter(np.where(valid, score, -np.inf), 3, mode="constant", cval=-np.inf)
        gap = np.where(valid, local, 0.) - np.where(valid, score, 0.)
        out[name] = score - .5*np.minimum(gap, 4.)/(1+mass)
    out["onset_guard"] = np.where((a["fine"][4]*6 > 2.) | (a["fine"][1]*8 > 6.),
                                  anchor, out["prior_30"])
    return {name: np.where(valid, out[name], -np.inf) for name in METHODS}


def evaluate(args):
    from module2.temporal_benchmark import assess

    dest = args.root / "native"
    path = dest / "state_lock.json"
    lock = replay.read(path)
    parent = replay.read(dest / "temporal_equal.json")
    reference = replay.read(dest / "paired.json")
    if (lock["source"] != sha256(Path(__file__)) or lock["release"] != reference["release"]
            or lock["temporal"] != sha256(Path(temporal.__file__)) or lock["edges"] != list(EDGES)
            or lock["night_training"] != sha256(args.root / "night_consensus/detector_lock.json")
            or parent["prior"] != sha256(dest / "paired.json") or parent["mode"] != "equal"):
        raise ValueError("Changed state experiment")
    groups, used = defaultdict(list), set()
    for key, c, cached, digest in replay.checkpoints(args.root):
        a = maps = None
        if c["common"]["alarms"]["fhs"]:
            a = replay.verified(cached, digest)
            if sha256(cached) != parent["cache"][cached.name]:
                raise ValueError("Changed temporal input")
            used.add(cached.name)
            fields = {k: a[k] for k in temporal.FIELDS}
            if c["phase"] == "day":
                fields["reflectance"] = a["reflectance"]
            maps = scores(fields, c["phase"], a["frozen_score"], lock["phases"][c["phase"]])
        groups[key].append(operating_audit.ranking_case(c, a, maps, METHODS))
    if used != set(parent["cache"]):
        raise ValueError("Different core sample")
    result = {}
    for key, cases in groups.items():
        sensor, phase = key.split("_")
        folder = args.root / ("daylight" if phase == "day" else "night_consensus")
        source = replay.read(folder / ("march" if sensor == "S-NPP" else "noaa20") / "audit.json")
        skipped = [c for c in source["cores"] if c["status"] == "joint_zero"]
        selected = lock["phases"][phase]["selected"]
        report = assess(cases, selected, "equal", reference, key, None, skipped)
        anchor = parent["panels"][key]["methods"]["spectral" if phase == "day" else "original"]
        if report["methods"]["anchor"] != anchor:
            raise ValueError("Different anchor ranking")
        result[key] = report
        print(key, {k: (x["exact"], x["one_cell"], x["weak_exact"], x["background_alerts"])
                    for k, x in report["methods"].items()}, flush=True)
    save(args.output, dict(independent=False, mode="equal", lock=sha256(path),
         parent=sha256(dest / "temporal_equal.json"), panels=result))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("fit", "evaluate"))
    cli.add_argument("--root", type=Path, required=True)
    for key in ("output", "refs", "land-zip", "cloud-dir"):
        cli.add_argument("--"+key, type=Path)
    args = cli.parse_args()
    if args.mode == "fit":
        if not all((args.refs, args.cloud_dir, args.land_zip)):
            cli.error("Need the original training sources")
        fit(args)
    else:
        if not args.output or args.output.exists():
            cli.error("Need a new output path")
        evaluate(args)
