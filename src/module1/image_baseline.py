"""Paired FY-4B image-only baselines on the native development cache."""

from __future__ import annotations

import argparse
from dataclasses import replace
from itertools import chain
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
import torch

from .learn import Frame
from .native_models import load_samples, network
from .network import DualScaleFireNet
from .supervised import (PHASES, assess, background_cutoffs, draw_patches,
                         train_patches, training_categories)
from .viirs_clear_support import sha256

NETS = ("raw_unet", "raw_swin")
METHODS = ("raw_rf", *NETS)
FINE = [0, 11]
COARSE = [0, 3]


def image_network(name, seed=None):
    swin = name == "raw_swin"
    model = DualScaleFireNet(fine_channels=2, coarse_channels=2, swin=swin)
    if seed is not None:
        # Match native_models.train_networks, including the Swin-specific tensors.
        torch.manual_seed(seed)
        state = network("unet").state_dict()
        if swin:
            torch.manual_seed(seed)
            hybrid = network("swin_unet").state_dict()
            state = {**hybrid, **state}
        state["fine2.0.weight"] = state["fine2.0.weight"][:, FINE]
        state["coarse4.0.weight"] = state["coarse4.0.weight"][:, COARSE]
        model.load_state_dict(state)
    return model


def forest_pixels(frame, mask):
    """Each native 9x9 patch contains the center and the entire inner 3x3."""
    y, x = np.nonzero(mask)
    features = []
    for field, channels, scale in ((frame.fine, FINE, 1), (frame.coarse, COARSE, 2)):
        bt, valid = field[channels]
        # Outside the clipped predictor range [-12, 12], including image padding.
        padded = np.pad(np.where(valid > 0, bt, -13), 4, constant_values=-13)
        windows = np.lib.stride_tricks.sliding_window_view(padded, (9, 9))
        features.append(windows[y // scale, x // scale].reshape(len(y), 81))
    return np.concatenate(features, axis=1)


def fit_forest(samples, seed):
    rows, labels, weights = [], [], []
    for s in samples:
        keep = s.frame.positive | s.background
        rows.append(forest_pixels(s.frame, keep))
        labels.append(s.frame.positive[keep])
        weights.append(np.where(s.hard[keep], 2., 1.))
    forest = RandomForestClassifier(n_estimators=100, min_samples_leaf=4, max_depth=12,
                                    n_jobs=3, class_weight="balanced_subsample", random_state=seed)
    return forest.fit(np.concatenate(rows), np.concatenate(labels), sample_weight=np.concatenate(weights))


def save_forest(forest, path):
    """Store numeric tree tables. Loading never deserializes Python objects."""
    tables = {}
    for i, estimator in enumerate(forest.estimators_):
        t = estimator.tree_
        counts = t.value[:, 0]
        tables[str(i)] = np.column_stack((t.children_left, t.children_right, t.feature,
                                          t.threshold, counts[:, 1] / counts.sum(axis=1)))
    with path.open("xb") as stream:
        np.savez_compressed(stream, **tables)


def forest_scores(rows, trees):
    scores = np.zeros(len(rows))
    for left, right, feature, threshold, probability in trees:
        nodes = np.zeros(len(rows), dtype=np.intp)
        for _ in range(12):
            active = np.flatnonzero(left[nodes] >= 0)
            if not active.size:
                break
            n = nodes[active]
            nodes[active] = np.where(rows[active, feature[n]] <= threshold[n], left[n], right[n])
        scores += probability[nodes]
    return (scores / len(trees)).astype("f4")


def checked_path(directory, record, filename):
    path = (directory / filename).resolve()
    if (record["file"] != filename or path.parent != directory.resolve()
            or sha256(path) != record["sha256"]):
        raise ValueError(f"Invalid checkpoint or checksum: {filename}")
    return path


def load_models(report: dict, directory: Path, device: str):
    records = report["weights"]
    models = {"raw_rf": {}}
    for phase in PHASES:
        path = checked_path(directory, records["raw_rf"][phase], f"raw_rf_{phase}.npz")
        with np.load(path, allow_pickle=False) as archive:
            trees = []
            for key in archive.files:
                left, right, feature, threshold, probability = archive[key].T
                trees.append((left.astype(int), right.astype(int), feature.astype(int), threshold, probability))
            models["raw_rf"][phase] = trees
    for name in NETS:
        models[name] = []
        for row in records[name]:
            path = checked_path(directory, row, f"{name}_{int(row['seed'])}.pt")
            model = image_network(name)
            model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
            models[name].append(model.eval().to(device))
        if not models[name]:
            raise ValueError(f"Empty ensemble: {name}")
    return models


@torch.inference_mode()
def image_scores(frame: Frame, models, phase: str) -> dict:
    trees = models["raw_rf"][phase]
    rf = np.zeros(frame.eligible.shape, dtype="f4")
    if frame.eligible.any():
        rf[frame.eligible] = forest_scores(forest_pixels(frame, frame.eligible), trees)
    scores = {"raw_rf": rf}
    device = next(models["raw_unet"][0].parameters()).device
    fine = torch.from_numpy(frame.fine[FINE][None]).to(device)
    coarse = torch.from_numpy(frame.coarse[COARSE][None]).to(device)
    for name in NETS:
        logits = [net(fine, coarse)[0, 0] for net in models[name]]
        scores[name] = torch.stack(logits).mean(0).cpu().numpy()
    if any(not np.isfinite(v[frame.eligible]).all() for v in scores.values()):
        raise ValueError("Nonfinite image prediction on eligible pixels")
    return scores


def train(data, directory, steps, seeds):
    records = {"raw_rf": {}}
    pools = []
    for phase in PHASES:
        samples = data[phase]["train"]
        path = directory / f"raw_rf_{phase}.npz"
        save_forest(fit_forest(samples, seeds[0]), path)
        records["raw_rf"][phase] = {"file": path.name, "sha256": sha256(path), "seed": seeds[0]}
        raw = [replace(s, frame=replace(s.frame, fine=s.frame.fine[FINE], coarse=s.frame.coarse[COARSE]))
               for s in samples]
        pools.append(training_categories(raw)[1])
    for name in NETS:
        records[name] = []
        for seed in seeds:
            state = np.random.default_rng(seed).bit_generator.state
            streams = [draw_patches(pool, state, steps) for pool in pools]
            model, loss = train_patches(chain.from_iterable(zip(*streams, strict=True)), seed,
                                        model=image_network(name, seed))
            path = directory / f"{name}_{seed}.pt"
            with path.open("xb") as stream:
                torch.save(model.cpu().state_dict(), stream)
            records[name].append({"file": path.name, "seed": seed, "sha256": sha256(path), **loss})
    return records


def evaluate(data, models):
    results = {}
    for phase in PHASES:
        calibration = data[phase]["calibration"]
        holdout = data[phase]["holdout"]
        for s in calibration:
            s.frame.baseline.update(image_scores(s.frame, models, phase))
        cuts = background_cutoffs(calibration, METHODS, (1000, 5000))
        for s in holdout:
            s.frame.baseline.update(image_scores(s.frame, models, phase))
        results[phase] = {}
        for name, levels in cuts.items():
            results[phase][name] = {
                ppm: {"cutoff": float(cut) if np.isfinite(cut) else None,
                      "calibration": assess(calibration, name, cut)["totals"],
                      "holdout": assess(holdout, name, cut)["totals"]}
                for ppm, cut in levels.items()}
    return results


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--samples", type=Path, nargs=2, action="append", required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--weights", type=Path, required=True)
    cli.add_argument("--steps", type=int, default=300)
    cli.add_argument("--seeds", type=int, nargs="+", default=[913, 1913])
    args = cli.parse_args()
    if args.steps < 1 or len(set(args.seeds)) != len(args.seeds) or args.output.exists():
        cli.error("Use positive steps, distinct seeds and a new report path")
    torch.set_num_threads(3)
    data, sources = load_samples(args.samples)
    args.weights.mkdir(parents=True, exist_ok=True)
    report = {"inputs": sources, "manifests": {p.name: sha256(p) for p, _ in args.samples},
              "steps_per_phase": args.steps, "seeds": args.seeds,
              "counts": {p: {k: len(group) for k, group in groups.items()} for p, groups in data.items()},
              "calibration_utc_dates": {p: sorted({s.frame.scan[:10] for s in data[p]["calibration"]})
                                        for p in PHASES},
              "weights": train(data, args.weights, args.steps, args.seeds)}
    report["results"] = evaluate(data, load_models(report, args.weights, "cuda"))
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
