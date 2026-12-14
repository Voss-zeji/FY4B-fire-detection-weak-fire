"""Calibrate frozen native ranking methods and a robust consensus without fire product input."""

import argparse
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import torch

from . import daylight, fire_ranking, local_calibration, night_consensus, response_filter, temporal_detection
from .control_calibration import fit_threshold
from .native_validation import save
from .viirs_clear_support import sha256


SOURCES = ("anchor", "location", "sequence", "previous", "current", "joint")
METHODS = (*SOURCES, "trimmed", "median")
MONTHS = ("2024-04", "2024-07", "2026-03")


def frozen(root):
    from . import temporal_inference

    engine, base, nets, day, night, parent = temporal_inference.load(root, "response")
    path = root / "native/ranking_lock.json"
    trees = root / "native/data/ranking.joblib"
    spec = json.loads(path.read_bytes())
    if (sha256(trees) != spec["weights"] or spec["source"] != sha256(Path(fire_ranking.__file__))
            or spec["release"] != base["release"] or engine.__name__ != "module1.spatiotemporal"):
        raise ValueError("Different input detectors")
    bindings = dict(response=parent, ranking=sha256(path), source=sha256(Path(__file__)))
    return dict(engine=engine, base=base, nets=nets, trees=joblib.load(trees)), day, night, bindings


def components(a, phase, original, models):
    """All component scores precede ownership, product coverage, budgets and label masks."""
    if phase not in ("day", "night"):
        raise ValueError("Invalid phase")
    fields = {k: a[k] for k in temporal_detection.FIELDS}
    for k in ("physical", "hot", "peak"):
        if k in a:
            fields[k] = a[k]
    if phase == "day":
        fields["reflectance"] = a["reflectance"]
    st = models["engine"].scores(fields, phase, original, models["nets"])
    base = models["base"]
    previous = st[base["phases"][phase]["selected"]]
    filters = response_filter.scores(fields, st["anchor"], previous, base["response"]["phases"][phase])
    tree = fire_ranking.scores(fields, phase, original, models["trees"][phase])["location"]
    return dict(anchor=original, location=tree, sequence=st["series"], previous=previous,
                current=filters["current"], joint=filters["joint"])


def combine(maps, scale, valid):
    values = np.stack([(maps[k][valid]-scale[k]["center"])/scale[k]["span"] for k in SOURCES])
    if not np.isfinite(values).all():
        raise ValueError("Non-finite consensus input on eligible cells")
    values.sort(axis=0)
    result = {}
    for name, middle in (("trimmed", values[1:-1]), ("median", values[2:4])):
        score = np.full(valid.shape, -np.inf)
        score[valid] = middle.mean(axis=0)
        result[name] = score
    return result


def scores(a, phase, original, models):
    maps = components(a, phase, original, models)
    maps.update(combine(maps, models["phases"][phase]["scale"], a["eligible"]))
    return maps


def cutoff(monthly, ppm):
    limits = {}
    for month in MONTHS:
        data = monthly[month]
        if not data.size or not np.isfinite(data).all():
            raise ValueError("Missing monthly background or support")
        value, cap = fit_threshold(data, ppm)
        limits[month] = dict(cutoff=float(value), cap=cap, background=len(data))
    strict = max(row["cutoff"] for row in limits.values())
    for month, row in limits.items():
        row["observed"] = int((monthly[month] > strict).sum())
        if not np.isfinite(strict) or row["observed"] > row["cap"]:
            raise ValueError("Monthly alert ceiling violated")
    return strict, limits


def calibrate(batches, phase):
    ppm = 300 if phase == "night" else 1000
    if set(batches) != set(MONTHS) or any(not group for group in batches.values()):
        raise ValueError("All three calibration months are required")
    blocks = {month: {k:np.concatenate([b[k] for b in data]).astype("f8") for k in SOURCES}
              for month, data in batches.items()}
    scale, cuts, checks = {}, {}, {}
    for name in SOURCES:
        monthly = {m:blocks[m][name] for m in MONTHS}
        cuts[name], checks[name] = cutoff(monthly, ppm)
        center = float(np.median(np.concatenate(list(monthly.values()))))
        if not center < cuts[name]:
            raise ValueError("No measurable background score scale")
        scale[name] = dict(center=center, span=cuts[name]-center)
    for block in blocks.values():
        block.update(combine(block, scale, np.ones_like(block["anchor"], dtype=bool)))
    for name in ("trimmed", "median"):
        cuts[name], checks[name] = cutoff({m:blocks[m][name] for m in MONTHS}, ppm)
    return dict(selected="trimmed", ppm=ppm, scale=scale, cutoff=cuts, monthly=checks)


def fit(args):
    torch.set_num_threads(1)
    output = args.root / "native/consensus_lock.json"
    if output.exists():
        raise FileExistsError("Existing consensus calibration")
    models, day, night, bindings = frozen(args.root)
    args.season, args.cache = args.root/"local_evidence", args.root/"daylight/data"
    prior = local_calibration.checked_profile(args.season/"detector_lock.json", args.land_zip)
    dark = json.loads((args.root/"night_consensus/detector_lock.json").read_bytes())
    phases = {}
    for phase, parent in (("night", dark), ("day", day[0])):
        batches = {month:[] for month in MONTHS}
        windows = []
        for case, a, role in temporal_detection.samples(args, prior, phase, parent):
            if role != "calibration":
                continue
            stamp = case["scan_utc"]
            mask = a["eligible"] & a.get("owned", True) & a["background"]
            if np.any(mask & a["positive"]) or stamp[:7] not in MONTHS:
                raise ValueError("Unsafe calibration support")
            original = (daylight.detect(a, a["reflectance"], day)[0] if phase == "day"
                        else night_consensus.detect(a, night[0]["selected"], night[1])[0])
            maps = components(a, phase, original, models)
            batches[stamp[:7]].append({k:v[mask] for k,v in maps.items()})
            windows.append(dict(scan_utc=stamp, window=case["window"], background=int(mask.sum())))
        phases[phase] = dict(calibrate(batches, phase), windows=windows)
        print(phase, len(windows), phases[phase]["cutoff"], flush=True)
    save(output, dict(bindings=bindings, phases=phases, components=SOURCES,
        scope="Frozen predictors; background calibration only. No March 2024 data in calibration."))


def load(root):
    models, day, night, bindings = frozen(root)
    lock = root / "native/consensus_lock.json"
    policy = json.loads(lock.read_bytes())
    if policy["bindings"] != bindings or policy["components"] != list(SOURCES):
        raise ValueError("Different consensus dependencies")
    return sys.modules[__name__], policy, dict(models, phases=policy["phases"]), day, night, sha256(lock)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "refs", "cloud-dir", "land-zip"):
        cli.add_argument("--"+key, required=True, type=Path)
    fit(cli.parse_args())
