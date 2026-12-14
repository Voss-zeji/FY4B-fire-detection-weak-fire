"""Paired radiance-injection training and real-reference validation for AGRI."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from datetime import timedelta
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.ndimage import binary_dilation, minimum_filter
import torch
from torch.nn import functional as F

from .compare import budget_threshold, interval, score_fields
from .learn import Frame, evaluate, get_frames, predict, predictors
from .network import DualScaleFireNet
from .observations import Band, Bool, Float, Window, block_mean, lookup_temperature
from .rule import Decision, Thresholds, classify, interior, parent_to_child, replay, space_background

# Illustrative point response, unit sum. No measured AGRI PSF is assumed.
KERNEL = np.array([[.02, .07, .02], [.07, .64, .07], [.02, .07, .02]], dtype="f4")
LEVELS = (.025, .075, .2, .6)


@dataclass
class Pair:
    clean: Frame
    injected: Frame
    target: Bool
    far: Bool
    input_amplitude: float
    center_delta: Float


def quantized_injection(band: Band, addition: Float) -> tuple[Band, Bool]:
    if band.radiance.shape != addition.shape:
        raise ValueError("Radiance and increment must share the native grid")
    touched = addition > 0
    proposed = (band.radiance[touched] + addition[touched] - band.offset) / band.scale
    supported = np.flatnonzero(np.isfinite(band.lut))
    if not supported.size:
        raise ValueError("Empty channel calibration")
    rounded = np.rint(proposed)
    clipped = np.clip(rounded, supported[0], supported[-1]).astype(int)
    temperature = band.temperature.copy()
    radiance = band.radiance.copy()
    temperature[touched] = band.lut[clipped]
    radiance[touched] = clipped * band.scale + band.offset
    saturated = np.zeros_like(touched)
    saturated[touched] = ((rounded != clipped) | ~np.isfinite(temperature[touched]))
    # Keep coverage unchanged at a LUT discontinuity, then exclude that injection.
    temperature[saturated] = band.temperature[saturated]
    radiance[saturated] = band.radiance[saturated]
    return replace(band, temperature=temperature, radiance=radiance), saturated


def simulate(d: Decision, rng: np.random.Generator, amplitude: float,
             max_sites: int = 20) -> tuple[Decision, Bool, Bool]:
    f = d.features
    shape = d.space.shape
    coverage = f.eligible & interior(shape)
    candidates = np.argwhere(minimum_filter(coverage, size=3, mode="constant") & (d.space < 3))
    locations: list[tuple[int, int]] = []
    addition = np.zeros(shape, dtype="f4")
    for i in rng.permutation(len(candidates)):
        y, x = map(int, candidates[i])
        if any(max(abs(y-r), abs(x-c)) < 18 for r, c in locations):
            continue
        locations.append((y, x))
        addition[y-1:y+2, x-1:x+2] = KERNEL * amplitude
        if len(locations) >= max_sites:
            break
    band, bad = quantized_injection(f.data.c07, addition)
    for y, x in locations:
        region = np.s_[y-1:y+2, x-1:x+2]
        if bad[region].any():
            addition[region] = 0
    if bad.any():
        band, _ = quantized_injection(f.data.c07, addition)
    target = np.zeros(shape, dtype=bool)
    for y, x in locations:
        target[y, x] = addition[y, x] > 0
    delta = band.temperature - f.data.c07.temperature
    planted = addition > 0
    coarse_delta = (lookup_temperature(block_mean(band.radiance), band)
                    - lookup_temperature(block_mean(f.data.c07.radiance), f.data.c07))
    features = replace(f, data=replace(f.data, c07=band), btd4=f.btd4 + coarse_delta)
    local, mad, _ = space_background(band.temperature, f.background, coverage)
    space = band.temperature - local
    # Historical and weather features retain the unmodified observation history.
    # The coarse contextual reference stays fixed for the paired intervention.
    temporal = d.temporal + delta
    spectral = d.spectral + coarse_delta
    alarms, branches = classify(features, space, mad, temporal, d.days, spectral, Thresholds())
    for alarms_of_kind in (alarms, branches):
        for key in alarms_of_kind:
            alarms_of_kind[key] &= coverage
    new = replace(d, features=features, space=space, space_mad=mad, temporal=temporal,
                  delta15=d.delta15 + delta, delta30=d.delta30 + delta, spectral=spectral,
                  alarms=alarms, branches=branches)
    return new, target, coverage & ~binary_dilation(planted, iterations=8)


def model_frame(d: Decision) -> Frame:
    fine, coarse = predictors(d)
    return Frame(d.features.data.scan.start.isoformat(), fine, coarse,
                 d.features.eligible & interior(d.space.shape), np.zeros_like(d.features.eligible),
                 np.full_like(d.space, np.nan), np.full_like(d.space, np.nan),
                 {k: v for k, v in score_fields(d, Thresholds()).items()
                  if k in ("rule_margin", "compact_peak")})


def make_pairs(ds: list[Decision], seed: int) -> list[Pair]:
    rng = np.random.default_rng(seed)
    pairs = []
    for d in ds:
        if not (d.features.eligible & interior(d.space.shape)).any():
            continue
        clean = model_frame(d)
        for level in LEVELS:
            new, mask, far = simulate(d, rng, level)
            if mask.any():
                delta = (new.features.data.c07.temperature-d.features.data.c07.temperature)[mask]
                pairs.append(Pair(clean, model_frame(new), mask, far, level, delta))
    return pairs


def fit(model: DualScaleFireNet, pairs: list[Pair], steps: int, seed: int) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-3)
    history = []
    torch.cuda.reset_peak_memory_stats()
    for i in range(steps):
        pair = pairs[int(rng.integers(len(pairs)))]
        optimizer.zero_grad(set_to_none=True)
        base = predict(model, pair.clean)
        hot = predict(model, pair.injected)
        # Paired change, with a background consistency constraint. No real
        # unlabelled pixel is assigned a nonfire class.
        gain = hot[pair.target] - base[pair.target]
        quiet = hot[pair.far] - base[pair.far]
        consistency = quiet.square().mean() if quiet.numel() else hot.sum() * 0
        loss = F.softplus(-gain).mean() + .3 * consistency
        if not torch.isfinite(loss).item():
            raise RuntimeError("Injection training produced a nonfinite loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
        optimizer.step()
        history.append(float(loss.detach()))
        if (i + 1) % 40 == 0:
            print("paired training", i + 1, "mean loss", np.mean(history[-40:]), flush=True)
    return {"steps": steps, "first_mean": float(np.mean(history[:20])),
            "last_mean": float(np.mean(history[-20:])),
            "peak_mib": torch.cuda.max_memory_allocated() / 2**20}


def score(model: DualScaleFireNet, f: Frame) -> None:
    if "paired_ranker" in f.baseline:
        return
    with torch.inference_mode():
        logits = predict(model, f).cpu().numpy()
    a, median, b = np.quantile(logits[f.eligible], (.25, .5, .75))
    f.baseline["paired_ranker"] = logits
    f.baseline["peak_paired"] = f.baseline["compact_peak"] + .75 * np.clip(
        (logits - median) / max(.1, b - a), -3, 3)


def paired_gain(pairs: list[Pair], thresholds: dict[str, float]) -> dict[str, object]:
    result = {}
    for level in LEVELS:
        chosen = [pair for pair in pairs if pair.input_amplitude == level]
        delta = np.concatenate([pair.center_delta for pair in chosen]) if chosen else np.empty(0)
        result[str(level)] = {"n": int(delta.size),
                              "median_center_bt_change_k": float(np.median(delta)) if delta.size else None,
                              "new_alarms": {}}
        for name, t in thresholds.items():
            result[str(level)]["new_alarms"][name] = sum(
                int(((p.injected.baseline[name][p.target] > t) &
                     (p.clean.baseline[name][p.target] <= t)).sum()) for p in chosen)
    return result


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--points", type=Path, nargs="+", required=True)
    cli.add_argument("--train-window", type=int, nargs=4, required=True)
    cli.add_argument("--holdout-window", type=int, nargs=4, required=True)
    cli.add_argument("--train", type=interval, nargs="+", required=True)
    cli.add_argument("--calibration", type=interval, nargs="+", required=True)
    cli.add_argument("--holdout", type=interval, nargs="+", required=True)
    cli.add_argument("--steps", type=int, default=120)
    args = cli.parse_args()
    if args.output.exists() or args.steps < 1:
        cli.error("Use a new output and positive training steps")
    if (max(b for _, b in args.train) + timedelta(hours=48) > min(a for a, _ in args.calibration)
            or max(b for _, b in args.calibration) + timedelta(hours=48) > min(a for a, _ in args.holdout)):
        cli.error("Cohorts must be chronological with at least 48 hours between them")
    if not torch.cuda.is_available():
        raise RuntimeError("Paired training requires CUDA")
    torch.manual_seed(742)
    torch.set_num_threads(4)
    bounds = Window(*args.train_window)
    unseen = Window(*args.holdout_window)
    cohort = {}
    with TemporaryDirectory(prefix="fy4b-injection-") as scratch:
        def collect(name: str, window: Window) -> tuple[list[Frame], list[Pair]]:
            frames: list[Frame] = []
            pairs: list[Pair] = []
            for i, (start, end) in enumerate(getattr(args, name)):
                def capture(ds: list[Decision], refs: list[dict[str, object]]) -> None:
                    if name != "train":
                        frames.extend(get_frames(ds, refs, window))
                    if name != "calibration":
                        pairs.extend(make_pairs(ds, (742 if name == "train" else 813) + i))
                print(name, start.isoformat(), end.isoformat(), flush=True)
                replay(args.archive, Path(scratch) / f"{name}-{i}", window, start, end,
                       point_paths=args.points if name == "holdout" else [],
                       confidence="nominal-high", diagnostic=True, landcover=None, cloud_dir=None,
                       history_days=10, score_observer=capture)
            cohort[name] = {"frames": len(frames), "pairs": len(pairs)}
            return frames, pairs

        _, train = collect("train", bounds)
        if not train:
            raise ValueError("No training injections on valid background")
        model = DualScaleFireNet().to("cuda")
        training = fit(model, train, args.steps, 742)
        model.eval()
        calibration, _ = collect("calibration", bounds)
        for f in calibration:
            score(model, f)
        budget = 1300
        n = int(sum(int(f.eligible.sum()) for f in calibration) * budget / 1e6)
        methods = ("rule_margin", "compact_peak", "paired_ranker", "peak_paired")
        thresholds = {key: budget_threshold(np.concatenate([f.baseline[key][f.eligible]
                                                            for f in calibration]), n) for key in methods}
        holdout, test = collect("holdout", unseen)
        for f in holdout:
            score(model, f)
        for p in test:
            score(model, p.clean)
            score(model, p.injected)
    report = {"status": "injection_diagnostic_and_real_holdout",
              "kernel": KERNEL.tolist(), "training_window": asdict(bounds), "holdout_window": asdict(unseen),
              "cohorts_utc": {k: [[a.isoformat(),b.isoformat()] for a,b in getattr(args,k)]
                              for k in ("train","calibration","holdout")},
              "inputs": [str(p) for p in args.points], "cloud": "C13 proxy",
              "radiance_units": "native C07 calibrated radiance increment; no FRP conversion",
              "scope": "synthetic current C07 only; C13 and prior frames held fixed",
              "cohorts": cohort, "seed": 742, "training": training, "device": torch.cuda.get_device_name(0),
              "results_real": {key: {"locked": evaluate(holdout,key,thresholds[key]),
                                     "frame_budget": evaluate(holdout,key,thresholds[key],budget),
                                     "threshold": thresholds[key]} for key in methods},
              "injection_new_alerts_at_locked_cutoff": paired_gain(test,thresholds),
              "entry_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x",encoding="utf-8") as f:
        json.dump(report,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write("\n")
    print(args.output,flush=True)


if __name__ == "__main__":
    main()
