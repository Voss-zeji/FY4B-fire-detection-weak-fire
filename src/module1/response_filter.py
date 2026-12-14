"""Training-only spatial matched filters on native thermal observations, with optional causal lags."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import minimum_filter, uniform_filter
import torch

from . import fire_ranking, local_calibration, operating_audit, spectral_change, temporal_detection
from . import temporal_inference
from .native_validation import save
from .rule import parent_to_child
from .viirs_clear_support import sha256
from module2 import night_benchmark, paired_metrics, ranking_replay as replay, temporal_benchmark


METHODS = ("anchor", "previous", "symmetric", "current", "pooled", "direction", "joint")
VIEWS = ("all", "low", "oblique")


def patches(a):
    """Three registered 3x3 planes: C07 excess, local color contrast and previous anomalies."""
    valid = a["eligible"]
    fine = a["fine"]
    t = fine[0]*20 + 295
    btd = t - parent_to_child(a["coarse"][0]*20+285)
    local = fire_ranking.contrasts(btd, valid)[-1]
    values, flags = np.split(a["temporal"], 2)
    if flags.shape != (4, *valid.shape) or not np.isin(flags, (0, 1)).all():
        raise ValueError("Expected four aligned lags with binary flags")
    present = (flags > 0) & np.isfinite(values)
    weight = present * np.array([1., .65, .4, .25])[:, None, None]
    total = weight.sum(0)
    prior = (weight*np.where(present, values*8., 0.)).sum(0)/np.maximum(.25, total)
    current = valid & np.isfinite(a["spatial"]) & np.isfinite(fine[1]) & np.isfinite(local)
    support = {k: minimum_filter(mask, 3, mode="constant")
               for k, mask in (("current", current), ("joint", current & (total > 0)))}
    planes = np.clip(np.stack([fine[1]*8, local, prior], axis=-1), -6., 14.).astype("f4")
    padded = np.pad(planes, ((1,1),(1,1),(0,0)))
    patches = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(0,1))
    high_view = fine[9]*80 >= 45.
    return patches, support, high_view


def symmetric(weights):
    """Average all eight rotations/reflections without mixing channels."""
    x = weights.reshape(-1, 3, 3)
    return np.mean([np.rot90(view, k, axes=(1,2)) for view in (x, x[:, :, ::-1])
                    for k in range(4)], axis=0).ravel()


def estimate(groups):
    """Whiten the mean signal using background covariance with diagonal shrinkage."""
    counts = {name: sum(len(a) for a in groups[name]) for name in ("positive", "weak", "background")}
    result = dict(counts=counts)
    if counts["positive"] < 32 or counts["weak"] < 12 or counts["background"] < 1000:
        return result
    bg = np.concatenate(groups["background"]).astype(float)
    mu = bg.mean(0)
    cov = np.cov(bg, rowvar=False)
    regular = .75*cov + .25*np.diag(cov.diagonal()) + .25*np.eye(len(mu))
    target = .5*sum(np.concatenate(groups[k]).mean(0, dtype=float) for k in ("positive", "weak"))
    w = np.linalg.solve(regular, target-mu)
    result["mean"] = mu.tolist()
    for name, vector in (("directional", w), ("symmetric", symmetric(w))):
        sd = np.sqrt(vector @ cov @ vector)
        if not np.isfinite(sd) or sd <= 0:
            raise ValueError("Degenerate background response")
        result[name] = (vector/sd).tolist()
    return result


def fit_phase(samples):
    blocks = defaultdict(lambda: defaultdict(list))
    dates = set()
    windows = 0
    for case, a, stage in samples:
        if stage != "train":
            continue
        stamp = case["scan_utc"][:10]
        if stamp[:7] not in ("2026-03", "2024-04", "2024-07"):
            raise ValueError("Out-of-scope training date")
        dates.add(stamp)
        windows += 1
        x, support, high = patches(a)
        positive, background, _ = fire_ranking.training_masks(a)
        isolated = np.rint(uniform_filter(a["positive"].astype(float), 5, mode="constant")*25) == 1
        targets = dict(positive=positive & isolated, weak=positive & isolated & a["weak"], background=background)
        for kind, mask in support.items():
            width = 2 if kind == "current" else 3
            for group, view in (("low", ~high), ("oblique", high)):
                for label, sites in targets.items():
                    arr = x[mask & view & sites][:, :width].reshape(-1, width*9)
                    blocks[kind, group][label].append(arr)
                    blocks[kind, "all"][label].append(arr)
    filters = {kind: {v: estimate(blocks[kind,v]) for v in VIEWS} for kind in ("current", "joint")}
    if "directional" not in filters["current"]["all"]:
        raise ValueError("Insufficient pooled current-frame support")
    return dict(filters=filters, windows=windows, dates=sorted(dates), selected="joint")


def fit(args):
    dest = args.root / "native/response_lock.json"
    if dest.exists():
        raise FileExistsError("Preserve the frozen response model")
    args.season, args.cache = args.root / "local_evidence", args.root / "daylight/data"
    prior = local_calibration.checked_profile(args.season/"detector_lock.json", args.land_zip)
    _, _, _, day, night, parent = temporal_inference.load(args.root, "spatiotemporal")
    dark = replay.read(args.root/"night_consensus/detector_lock.json")
    phases = {}
    for phase, lock in (("night", dark), ("day", day[0])):
        phases[phase] = fit_phase(temporal_detection.samples(args, prior, phase, lock))
        for kind, table in phases[phase]["filters"].items():
            print(phase, kind, {v: (m["counts"], "directional" in m) for v, m in table.items()}, flush=True)
    save(dest, dict(source=sha256(Path(__file__)), parent=parent, phases=phases,
                    night_training=night[0]["primary_profile_sha256"], inputs=sha256(Path(temporal_detection.__file__)),
                    scope="Training dates only. Scores reorder current alerts at a matched workload. "
                          "No March 2024 references, coordinates, FHS or prescribed shifts in the fit."))


def scores(a, anchor, previous, policy):
    x, support, high = patches(a)
    response = {k: np.zeros(anchor.shape) for k in ("current", "joint", "symmetric", "pooled")}
    # Overwrite only where temporal support is complete. Otherwise retain the spatial response.
    for kind, width in (("current", 2), ("joint", 3)):
        table = policy["filters"][kind]
        if "directional" not in table["all"]:
            continue
        for group, view in (("low", ~high), ("oblique", high)):
            mask = support[kind] & view
            if not mask.any():
                continue
            spec = table[group] if "directional" in table[group] else table["all"]
            raw = x[mask][:, :width].reshape(-1, width*9)
            z = raw - spec["mean"]
            response["joint"][mask] = z @ spec["directional"]
            response["symmetric"][mask] = z @ spec["symmetric"]
            response["pooled"][mask] = (raw - table["all"]["mean"]) @ table["all"]["directional"]
        if kind == "current":
            response["current"][:] = response["joint"]
    response["direction"] = response["joint"]-response["symmetric"]
    maps = dict(anchor=anchor, previous=previous)
    for name, field in response.items():
        maps[name] = anchor + .5*np.clip(field, -3., 6.)
    if not all(np.isfinite(v[a["eligible"]]).all() for v in maps.values()):
        raise ValueError("Missing filtered score")
    return {name: np.where(a["eligible"], maps[name], -np.inf) for name in METHODS}


def evaluate(args):
    torch.set_num_threads(1)
    dest = args.root/"native"
    lock = dest/"response_lock.json"
    policy = replay.read(lock)
    engine, base, models, _, night, parent = temporal_inference.load(args.root, "spatiotemporal")
    previous = replay.read(dest/"spatiotemporal_fixed.json")
    previous_equal = replay.read(dest/"spatiotemporal_equal.json")
    control = replay.read(dest/"paired.json")
    if (policy["source"] != sha256(Path(__file__)) or policy["parent"] != parent
            or policy["inputs"] != sha256(Path(temporal_detection.__file__))
            or previous["lock"] != parent or previous_equal["lock"] != parent
            or previous["prior"] != sha256(dest/"paired.json")):
        raise ValueError("Changed response inputs")
    common, native, support = defaultdict(list), defaultdict(list), defaultdict(lambda: defaultdict(int))
    for key, case, path, digest in replay.checkpoints(args.root):
        phase = case["phase"]
        a = replay.verified(path, digest)
        if sha256(path) != previous["cache"][path.name]:
            raise ValueError("Source array differs from the measured control")
        inherited = engine.scores(a, phase, a["frozen_score"], models)
        before = inherited[base["phases"][phase]["selected"]]
        maps = scores(a, inherited["anchor"], before, policy["phases"][phase])
        common[key].append(operating_audit.ranking_case(case, a, maps, METHODS))
        rec, _ = spectral_change.released_case(case, a, maps, night[0]["selected"]["cutoff"])
        native[key].append(rec)
        for condition, mask in patches(a)[1].items():
            support[key][condition] += int((mask & a["owned"]).sum())
            support[key][condition+"_weak"] += int((mask & a["owned"] & a["weak"] & a["positive"]).sum())
    reports = {}
    for key, cases in common.items():
        sensor, phase = key.split("_")
        folder = args.root/("daylight" if phase == "day" else "night_consensus")
        audit = replay.read(folder/("march" if sensor == "S-NPP" else "noaa20")/"audit.json")
        skipped = [c for c in audit["cores"] if c["status"] == "joint_zero"]
        selected = policy["phases"][phase]["selected"]
        equal = temporal_benchmark.assess(cases, selected, "equal", control, key, None, skipped)
        older = previous_equal["panels"][key]
        if (equal["methods"]["anchor"] != older["methods"]["anchor"] or
                equal["methods"]["previous"] != older["methods"][older["selected"]]):
            raise ValueError("Published FHS comparison not reproduced")
        scans = night_benchmark.combine(native[key], "native")
        actual = paired_metrics.summarize(scans, candidate=selected, baseline="released")
        actual.pop("promotion")
        methods = actual["methods"]
        published = previous["panels"][key]["methods"]
        if (methods["previous"] != published["matched_release"] or methods["released"] != published["released"]
                or len({m["alerts"] for m in methods.values()}) != 1):
            raise ValueError("Original native workload not reproduced")
        actual["paired_differences"] = {k: actual["paired_differences"][k] for k in ("released", "previous")}
        actual["competition"] = temporal_benchmark.competition(native[key], "native", methods)
        for region in ("north", "se_asia"):
            subset = night_benchmark.combine([c for c in native[key] if c["region"] == region], "native")
            actual[region] = paired_metrics.summarize(subset, candidate=selected, baseline="released")["methods"]
        reports[key] = dict(fhs=equal, native=actual, support=support[key])
        for scope in ("fhs", "native"):
            print(key, scope, {k:(v["exact"],v["one_cell"],v["weak_exact"],v["background_alerts"])
                               for k,v in reports[key][scope]["methods"].items()}, flush=True)
    save(args.output, dict(independent=False, panels=reports, lock=sha256(lock),
         source=sha256(Path(__file__)), prior=sha256(dest/"spatiotemporal_fixed.json"),
         equal=sha256(dest/"spatiotemporal_equal.json"),
         scope="Retrospective. FHS common budget and original native workload kept separate. "
               "No alert coordinates, eligibility or reference assignments changed before scoring."))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("fit", "evaluate"))
    cli.add_argument("--root", type=Path, required=True)
    for key in ("output", "refs", "cloud-dir", "land-zip"):
        cli.add_argument("--"+key, type=Path)
    args = cli.parse_args()
    if args.mode == "fit":
        if not all((args.refs, args.cloud_dir, args.land_zip)):
            cli.error("Expected original training inputs")
        fit(args)
    else:
        if not args.output or args.output.exists():
            cli.error("Expected unused output JSON")
        evaluate(args)
