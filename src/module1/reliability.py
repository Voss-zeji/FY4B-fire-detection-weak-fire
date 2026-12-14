"""Monotone calibration of frozen source scores for native workload-preserving ranking."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.isotonic import IsotonicRegression
import torch

from . import consensus, daylight, local_calibration, night_consensus, temporal_detection
from .native_validation import save
from .viirs_clear_support import sha256


METHODS = ("calibrated", "prefer_weak")


def curves(blocks):
    """Give each calibration month equal mass among cells with a known proxy class."""
    if {b["month"] for b in blocks} != set(consensus.MONTHS):
        raise ValueError("Expected registered calibration months only")
    month = np.concatenate([np.full(len(b["fire"]), b["month"]) for b in blocks])
    weights = np.zeros(len(month))
    for tag in consensus.MONTHS:
        valid = month == tag
        if not valid.any():
            raise ValueError("No calibration support for a month")
        weights[valid] = 1./valid.sum()
    labels = {k:np.concatenate([b[k] for b in blocks]) for k in ("fire", "weak")}
    if np.any(labels["weak"] & ~labels["fire"]) or any(np.unique(x).size < 2 for x in labels.values()):
        raise ValueError("Inconsistent or empty calibration class")
    out = {}
    for name in consensus.SOURCES:
        x = np.concatenate([b[name] for b in blocks]).astype(float)
        out[name] = {}
        for k,y in labels.items():
            model = IsotonicRegression(increasing=True).fit(x, y, sample_weight=weights)
            out[name][k] = (model.X_thresholds_.tolist(), model.y_thresholds_.tolist())
    return out


def apply(maps, valid, policy):
    estimates = {}
    for target in ("fire", "weak"):
        votes = []
        for name in consensus.SOURCES:
            x, y = policy[name][target]
            values = maps[name][valid]
            if not np.isfinite(values).all():
                raise ValueError("Unscored eligible cell")
            votes.append(np.interp(values, x, y))
        estimates[target] = np.mean(votes, axis=0)
    result = {name:np.full(valid.shape, -np.inf) for name in METHODS}
    result["calibrated"][valid] = estimates["fire"]
    result["prefer_weak"][valid] = .5*(estimates["fire"]+estimates["weak"])
    return result


def load(root, parent):
    path = root / "native/reliability_lock.json"
    lock = json.loads(path.read_bytes())
    if lock["source"] != sha256(Path(__file__)) or lock["parent"] != parent:
        raise ValueError("Reliability calibration does not match its inputs")
    return lock["phases"], sha256(path)


def fit(args):
    output = args.root / "native/reliability_lock.json"
    if output.exists():
        raise FileExistsError("Keep the previous reliability calibration")
    torch.set_num_threads(1)
    _, policy, models, day, night, parent = consensus.load(args.root)
    args.season, args.cache = args.root/"local_evidence", args.root/"daylight/data"
    prior = local_calibration.checked_profile(args.season / "detector_lock.json", args.land_zip)
    dark = json.loads((args.root/"night_consensus/detector_lock.json").read_bytes())
    phases, sample = {}, {}
    for phase, lock in (("night", dark), ("day", day[0])):
        blocks, windows = [], []
        for c, a, role in temporal_detection.samples(args, prior, phase, lock):
            if role != "calibration":
                continue
            valid = a["eligible"] & a.get("owned", True)
            mask = valid & (a["positive"] | a["background"])
            if np.any(mask & a["positive"] & a["background"]):
                raise ValueError("Overlapping reference and background masks")
            original = (daylight.detect(a, a["reflectance"], day)[0] if phase=="day" else
                        night_consensus.detect(a, night[0]["selected"], night[1])[0])
            maps = consensus.components(a, phase, original, models)
            blocks.append(dict(month=c["scan_utc"][:7], fire=a["positive"][mask], weak=a["weak"][mask],
                               **{name:maps[name][mask] for name in consensus.SOURCES}))
            windows.append(dict(scan_utc=c["scan_utc"], window=c["window"],
                                background=int((a["background"] & valid).sum())))
        if windows != policy["phases"][phase]["windows"]:
            raise ValueError("Different calibration cohort")
        phases[phase] = curves(blocks)
        sample[phase] = dict(windows=len(windows), cells=sum(len(b["fire"]) for b in blocks),
                             positive=sum(int(b["fire"].sum()) for b in blocks),
                             weak=sum(int(b["weak"].sum()) for b in blocks))
        print(phase, sample[phase], flush=True)
    save(output, dict(phases=phases, sample=sample, parent=parent, source=sha256(Path(__file__)),
        selected="calibrated", scope="Ranking only. Conditional frequency among eligible labelled controls "
        "and matched references. No independent test or operational probability claim."))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "refs", "cloud-dir", "land-zip"):
        cli.add_argument("--" + key, type=Path, required=True)
    fit(cli.parse_args())
