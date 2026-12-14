"""Fit and compare native fire detectors on the same development pixels."""

from __future__ import annotations

import argparse
from itertools import chain
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.ndimage import maximum_filter, uniform_filter
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
import torch

from .learn import Frame
from .network import DualScaleFireNet
from .observations import Window
from .rule import parent_to_child, parse_utc
from .supervised import (COHORTS, PHASES, Sample, assess, background_cutoffs,
                         draw_patches, train_patches, training_categories, validate_regions)
from .viirs_clear_support import sha256


NETWORKS = ("unet", "temporal_unet", "swin_unet")
METHODS = ("physical", "clm_edge_1", "clm_edge_2", "spatial", "cross", "context",
           "logistic", "forest", *NETWORKS, "fusion")


def load_samples(manifests):
    datasets = {p: {k: [] for k in COHORTS} for p in PHASES}
    regions = {p: {k: [] for k in COHORTS} for p in PHASES}
    seen = set()
    identities = None
    for manifest, directory in manifests:
        data = json.loads(manifest.read_bytes())
        sources = {k: data[k] for k in ("land_sha256", "modis_sha256", "viirs_sha256", "profile_sha256")}
        if identities is not None and sources != identities:
            raise ValueError("Development inputs disagree")
        identities = sources
        if data["cloud_source"] != "official target CLM" or data["experiment"] != "official_clm_edge_buffers":
            raise ValueError("Expected an official CLM replay")
        if data["entry_sha256"] != sha256(Path(__file__).with_name("supervised.py")):
            raise ValueError("Supervised sample exporter has changed")
        for receipt in data["receipts"]:
            phase, cohort = receipt["phase"], receipt["cohort"]
            win = Window(**receipt["window"])
            start, end = (parse_utc(receipt[t]) for t in ("start", "end"))
            regions[phase][cohort].append((win, (start, end)))
            if any(sha256(Path(__file__).with_name(name)) != digest for name, digest in receipt["sources"].items()):
                raise ValueError("Input processing has changed")
            for row in receipt["samples"]:
                path = directory / row["file"]
                key = (row["scan"], win)
                if key in seen or not start <= parse_utc(row["scan"]) < end or sha256(path) != row["sha256"]:
                    raise ValueError(f"Duplicate, misplaced or changed sample: {path}")
                seen.add(key)
                with np.load(path, allow_pickle=False) as a:
                    scores = {k: a[k] for k in ("physical", "spatial", "clm_edge_1", "clm_edge_2")}
                    scores["cross"] = a["compact_peak" if phase == "day" else "rule_margin"]
                    frame = Frame(row["scan"], a["fine"], a["coarse"], a["eligible"], a["positive"],
                                  a["frp"], a["lag"], scores)
                    sample = Sample(frame, a["background"], a["hard"], high_view=a["high_view"],
                                    temporal_fine=a["temporal"])
                if (np.any(sample.background & frame.positive) or
                        np.any((sample.background | frame.positive) & ~frame.eligible)
                        or int(frame.positive.sum()) != row["positives"]
                        or int(sample.background.sum()) != row["background"]):
                    raise ValueError(f"Invalid reference or background support: {path}")
                datasets[phase][cohort].append(sample)
    validate_regions(regions)
    return datasets, identities


def contrasts(frame, temporal):
    """Use positive contrast, its recent change and valid support without future scans."""
    current = frame.fine[1]
    history, present = np.split(temporal, 2)
    count = present.sum(axis=0)
    prior = history.sum(axis=0) / np.maximum(count, 1)
    change = np.where(count > 0, current - prior, 0.)
    scale = .25 + frame.fine[2]
    return current / scale, change / scale, count / len(history)


def signal_support(anomaly, domain, background, references):
    """Within-scan rank against comparable background. The neighborhood also uses neighborhood controls."""
    current = np.where(domain & np.isfinite(anomaly), anomaly, -np.inf)
    nearby = maximum_filter(current, size=3, mode="constant", cval=-np.inf)
    result = {}
    for field, values in (("center", current), ("peak_3x3", nearby)):
        valid = np.isfinite(values)
        controls = np.sort(values[background & valid])
        groups = {}
        for name, mask in references.items():
            fire = values[mask & valid]
            rank = None
            if fire.size and controls.size:
                left = np.searchsorted(controls, fire, "left")
                right = np.searchsorted(controls, fire, "right")
                rank = float((left + right).mean() / (2 * controls.size))
            groups[name] = {"n": int(fire.size), "median_k": float(np.median(fire)) if fire.size else None,
                            "mean_background_percentile": rank}
        result[field] = {"background_n": int(controls.size), "reference": groups}
    return result


def pixel_inputs(frame, temporal):
    """Avoid coordinates and overpass time as predictors of catalog sampling density."""
    contrast, change, support = contrasts(frame, temporal)
    fine = frame.fine
    # Multi-scale support for thermal signals split across adjacent 2 km footprints.
    valid = fine[11] > 0
    warmth = np.where(valid, np.maximum(fine[1], 0), 0)
    surroundings = []
    for radius in (1, 4):
        size = 2 * radius + 1
        mass = uniform_filter(warmth, size, mode="constant")
        area = uniform_filter(valid.astype("f4"), size, mode="constant")
        surroundings.append(mass / np.maximum(area, 1 / size**2))
    return np.stack((fine[0], fine[1], fine[2], fine[3], fine[4], fine[5], fine[12],
                     parent_to_child(frame.coarse[1]), parent_to_child(frame.coarse[2]),
                     contrast, change, support, warmth * fine[3], *surroundings,
                     fine[1] - surroundings[-1], fine[9]), axis=-1)


def fit_pixel(samples, directory, phase, seed):
    x, y, weights = [], [], []
    for s in samples:
        keep = s.frame.positive | s.background
        x.append(pixel_inputs(s.frame, s.temporal_fine)[keep])
        y.append(s.frame.positive[keep])
        weights.append(np.where(s.hard[keep], 2., 1.))
    model = LogisticRegression(class_weight="balanced", max_iter=500, C=.2)
    x, y, weights = map(np.concatenate, (x, y, weights))
    model.fit(x, y, sample_weight=weights)
    forest = RandomForestClassifier(n_estimators=100, min_samples_leaf=4, max_depth=12, n_jobs=3,
                                    class_weight="balanced_subsample", random_state=seed)
    forest.fit(x, y, sample_weight=weights)
    path = directory / f"{phase}_forest.joblib"
    joblib.dump(forest, path, compress=3)
    return {"weights": model.coef_[0].tolist(), "bias": float(model.intercept_[0]),
            "forest": {"file": path.name, "sha256": sha256(path)}}


def load_forests(coefficients, directory):
    result = {}
    for phase, spec in coefficients.items():
        path = directory / f"{phase}_forest.joblib"
        if path.name != spec["forest"]["file"] or sha256(path) != spec["forest"]["sha256"]:
            raise ValueError(f"Forest model checksum mismatch: {path}")
        result[phase] = joblib.load(path)
    return result


def network(name):
    return DualScaleFireNet(fine_channels=13 if name == "unet" else 21, swin=name == "swin_unet")


def train_networks(datasets, directory, steps, seeds):
    categories = [training_categories(datasets[p]["train"])[1] for p in PHASES]
    report = {}
    for name in NETWORKS:
        logs = []
        for seed in seeds:
            state = np.random.default_rng(seed).bit_generator.state
            streams = [draw_patches(pool, state, steps) for pool in categories]
            torch.manual_seed(seed)
            net = network(name)
            if name != "unet":
                # Preserve identical initial weights in the common backbone.
                torch.manual_seed(seed)
                original = network("unet").state_dict()
                original["fine2.0.weight"] = torch.nn.functional.pad(original["fine2.0.weight"], (0, 0, 0, 0, 0, 8))
                net.load_state_dict({**net.state_dict(), **original})
            model, loss = train_patches(chain.from_iterable(zip(*streams, strict=True)), seed,
                                        model=net, temporal_replace=None if name == "unet" else False)
            path = directory / f"{name}_{seed}.pt"
            with path.open("xb") as stream:
                torch.save(model.cpu().state_dict(), stream)
            logs.append({"seed": seed, "file": path.name, "sha256": sha256(path),
                         "parameters": sum(v.numel() for v in model.parameters()), **loss})
            print(name, seed, loss, flush=True)
        report[name] = logs
    return report


def load_networks(report, directory, device):
    result = {}
    for name, records in report.items():
        result[name] = []
        for row in records:
            path = directory / row["file"]
            if sha256(path) != row["sha256"]:
                raise ValueError(f"Checkpoint checksum mismatch: {path}")
            model = network(name)
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            result[name].append(model.eval().to(device))
    return result


@torch.inference_mode()
def learned_scores(frame, temporal, coefficients, models, forest):
    """This function takes imagery and masks only. No reference points enter the scores."""
    x = pixel_inputs(frame, temporal)
    probabilities = np.zeros_like(frame.fine[0])
    if frame.eligible.any():
        probabilities[frame.eligible] = forest.predict_proba(x[frame.eligible])[:, 1]
    result = {"context": x[..., 9] + .5 * x[..., 10], "forest": probabilities,
              "logistic": (x @ np.asarray(coefficients["weights"], dtype="f4") + coefficients["bias"])}
    for name, ensemble in models.items():
        device = next(ensemble[0].parameters()).device
        fine = frame.fine if name == "unet" else np.concatenate((frame.fine, temporal))
        f = torch.from_numpy(fine[None]).to(device)
        c = torch.from_numpy(frame.coarse[None]).to(device)
        result[name] = torch.stack([model(f, c)[0, 0] for model in ensemble]).mean(0).cpu().numpy()
    # Combine the pixel classifier with image context on bounded logit scales.
    if all(k in result for k in NETWORKS):
        result["fusion"] = (.5 * np.tanh(result["logistic"] / 4)
                            + .25 * np.tanh(result["temporal_unet"]) + .25 * np.tanh(result["swin_unet"]))
    if any(not np.isfinite(v[frame.eligible]).all() for v in result.values()):
        raise ValueError("Nonfinite predictions on eligible pixels")
    return result


def evaluate(datasets, models, coefficients, forests):
    results = {}
    for phase, groups in datasets.items():
        calibration, holdout = groups["calibration"], groups["holdout"]
        for s in calibration + holdout:
            s.frame.baseline.update(learned_scores(s.frame, s.temporal_fine, coefficients[phase], models, forests[phase]))
        cutoffs = background_cutoffs(calibration, METHODS, (1000, 5000))
        results[phase] = {}
        for name, levels in cutoffs.items():
            results[phase][name] = {}
            for ppm, cutoff in levels.items():
                held = assess(holdout, name, cutoff)
                results[phase][name][ppm] = {
                    "cutoff": cutoff if np.isfinite(cutoff) else None,
                    "calibration": assess(calibration, name, cutoff)["totals"],
                    "holdout": held["totals"],
                    "date_counts": [{k: r[k] for k in ("scan_utc", "positive", "exact", "one_cell",
                                                       "alerts", "false_alerts", "background")}
                                    for r in held["scans"]]}
                t = results[phase][name][ppm]["holdout"]
                if ppm == "1000":
                    print(phase, name, t["exact"], t["one_cell"], t["false_alerts"], t["background"], flush=True)
    return results


def check_support(datasets):
    records = []
    for phase, groups in datasets.items():
        for s in groups["holdout"]:
            f = s.frame
            valid = f.eligible & np.isfinite(f.baseline["spatial"])
            refs = {"viirs_nominal_high": f.positive, "frp_<10": f.positive & (f.frp < 10),
                    "frp_>=30": f.positive & (f.frp >= 30), "viirs_vza_45plus": f.positive & s.high_view,
                    "viirs_within_300s": f.positive & (np.abs(f.lag) <= 300)}
            records.append({"phase": phase, "scan": f.scan,
                            **signal_support(f.fine[1] * 8, valid, s.background, refs)})
    return records


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--samples", nargs=2, action="append", type=Path, required=True, metavar=("MANIFEST", "DIR"))
    cli.add_argument("--weights", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--reference-fit", type=Path, nargs=2, metavar=("REPORT", "WEIGHTS"),
                     help="Re-evaluate the pre-expansion fit with the same calibration and holdout pixels")
    cli.add_argument("--steps", type=int, default=300, help="Optimizer steps per phase and seed")
    cli.add_argument("--seeds", nargs="+", type=int, default=[913, 1913])
    args = cli.parse_args()
    if args.output.exists() or args.steps < 1 or len(set(args.seeds)) != len(args.seeds):
        cli.error("Provide a new output path, positive steps and distinct seeds")
    torch.set_num_threads(3)
    data, sources = load_samples(args.samples)
    counts = {p: {k: {"scans": len(group), "positive": sum(int(s.frame.positive.sum()) for s in group),
                      "background": sum(int(s.background.sum()) for s in group)}
                  for k, group in d.items()} for p, d in data.items()}
    print(counts, flush=True)
    args.weights.mkdir(exist_ok=False)
    coefficients = {p: fit_pixel(d["train"], args.weights, p, args.seeds[0]) for p, d in data.items()}
    forests = load_forests(coefficients, args.weights)
    checkpoints = train_networks(data, args.weights, args.steps, args.seeds)
    models = load_networks(checkpoints, args.weights, "cuda")
    report = {"inputs": sources, "counts": counts, "steps_per_phase": args.steps, "torch": torch.__version__,
              "manifests": {p.name: sha256(p) for p, _ in args.samples}, "networks": checkpoints,
              "coefficients": coefficients, "results": evaluate(data, models, coefficients, forests),
              "holdout_c07_clipped_to_96K": check_support(data),
              "code": {name: sha256(Path(__file__).with_name(name + ".py"))
                       for name in ("native_models", "network", "supervised", "learn", "rule", "observations")}}
    if args.reference_fit:
        ref, weights = args.reference_fit
        original = json.loads(ref.read_bytes())
        if (original["code"] != report["code"] or original["inputs"] != sources
                or original["steps_per_phase"] != args.steps
                or [r["seed"] for r in original["networks"]["unet"]] != args.seeds
                or not original["manifests"].items() < report["manifests"].items()):
            raise ValueError("Reference fit must differ only in its smaller training set")
        old_nets = load_networks(original["networks"], weights, "cuda")
        old_forests = load_forests(original["coefficients"], weights)
        report["reference_fit_sha256"] = sha256(ref)
        report["original_training_same_evaluation"] = evaluate(data, old_nets, original["coefficients"], old_forests)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, allow_nan=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
