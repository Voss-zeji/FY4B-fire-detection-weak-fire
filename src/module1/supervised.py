"""Compare FY-4B detectors with common fire and clear-weather background labels."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timedelta
from itertools import chain
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import h5py
import numpy as np
import torch
from scipy.ndimage import binary_dilation
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from .compare import VIEW_BANDS, budget_threshold, interval, one_cell_hits
from .control_calibration import fit_threshold, fit_workpoint_policies
from .inland import inland_mask_from_land_zip
from .landcover import write_landcover
from .learn import SCALAR_DELTA_CHANNELS, Frame, get_frames, predict
from .negative_support import catalog_fire_centers, recoverable_fire_neighbors, weather_fire_exclusion
from .network import DualScaleFireNet, masked_focal_loss
from .observations import (Bool, Float, RegionalDNCache, Window, clm_scan_key, index_clm,
                           index_scans, line_midpoints, nav_tile, read_band, read_clm, scan_line_time_span)
from .pu_forest import pixel_features
from .reference import load_points, nominal_cell_area_km2
from .rule import (NIGHT_ADAPTIVE_VZA_DEG, TEMPORAL_RESIDUAL_LAGS, Decision, Thresholds, footprint_compensated_peak,
                   parent_to_child, parse_utc, read_diurnal_profile, replay, rule_evidence_ablations)
from .sequence import phase_prior_score, weak_alert_policies
from .viirs_clear_support import sha256


PATCH = 64
GROUPS = ("<10", "10-<30", ">=30", "unknown")
PHASES = ("day", "night")
COHORTS = ("train", "calibration", "holdout")
Region = tuple[Window, tuple[datetime, datetime]]
CAUSAL_HISTORY_ARMS = {
    "10d_pixel": (10, "pixel"), "7d_pixel": (7, "pixel"),
    "15d_pixel": (15, "pixel"), "10d_no_weather": (10, "none"),
}


@dataclass(frozen=True)
class LossParameters:
    gamma: float = 2.
    hard_weight: float = 2.
    tversky_weight: float = 0.
    alpha_fp: float = .3
    beta_fn: float = .7


LOSS_ARMS = {
    "unet": LossParameters(),
    "unet_gamma1_5": LossParameters(gamma=1.5),
    "unet_gamma3": LossParameters(gamma=3.),
    "unet_hard1": LossParameters(hard_weight=1.),
    "unet_hard4": LossParameters(hard_weight=4.),
    "unet_tversky": LossParameters(tversky_weight=.25),
}

ARCHITECTURE_DEFAULT = {"depth": 3, "width_scale": 1., "fusion": "gated"}
ARCHITECTURE_ARMS = {
    "unet": {},
    "unet_depth2": {"depth": 2},
    "unet_depth4": {"depth": 4},
    "unet_width_half": {"width_scale": .5},
    "unet_width_double": {"width_scale": 2.},
    "unet_concat": {"fusion": "concat"},
    "unet_film": {"fusion": "film"},
}


@dataclass(frozen=True)
class TrainingData:
    patch_size: int = PATCH
    hard_fraction: float = .3
    ring_weight: float = 0.


TRAINING_DATA_ARMS = {
    "unet": TrainingData(),
    "unet_ring_full": TrainingData(ring_weight=1.),
    "unet_ring_soft": TrainingData(ring_weight=.25),
    "unet_patch128": TrainingData(patch_size=128),
    "unet_hard_fraction20": TrainingData(hard_fraction=.2),
    "unet_hard_fraction40": TrainingData(hard_fraction=.4),
}
TEMPORAL_ARMS = {"unet_temporal_replace": True, "unet_temporal_append": False}


@dataclass
class Sample:
    frame: Frame
    background: Bool
    hard: Bool
    auxiliary: dict[int, Float] = field(default_factory=dict)
    fire_neighbors: Bool | None = None
    high_view: Bool | None = None
    temporal_fine: Float | None = None
    preceding_physical: Float | None = None


def frame_labels(sample: Sample) -> np.ndarray:
    labels = np.full(sample.background.shape, -1, dtype="i1")
    labels[sample.background] = 0
    labels[sample.frame.positive] = 1
    return labels


def auxiliary_inputs(decision: Decision, window: Window, channels: list[int]) -> dict[int, Float]:
    features = decision.features
    base = features.data.c13.temperature
    common = np.isfinite(features.btd4)
    result = {}
    with h5py.File(features.data.scan.coarse) as product:
        for channel in channels:
            band = read_band(product, channel, window.slices(2))
            if band.temperature.shape != base.shape:
                raise ValueError("Auxiliary channel must match the native 4 km grid")
            valid = common & np.isfinite(band.temperature) & ~band.rail & ~features.data.c13.rail
            difference = (band.temperature-base)/12 if channel == 8 else (base-band.temperature)/4
            result[channel] = np.stack((np.where(valid, np.clip(difference,-12,12),0), valid)).astype("f4")
    return result


def paired_unet(seed: int, augmented: bool) -> DualScaleFireNet:
    """Use the normal initialization and add only initially inactive auxiliary weights."""
    torch.manual_seed(seed)
    base = DualScaleFireNet()
    if not augmented:
        return base
    auxiliary = DualScaleFireNet(coarse_channels=8)
    state = base.state_dict()
    name = "coarse4.0.weight"
    state[name] = torch.nn.functional.pad(state[name], (0,0,0,0,0,2))
    auxiliary.load_state_dict(state)
    return auxiliary


def paired_architecture(seed: int, settings: dict) -> DualScaleFireNet:
    """Share the starting tensors of branches with the same role and shape."""
    base = paired_unet(seed, False).state_dict()
    model = DualScaleFireNet(**settings)
    compatible = {name: base[name] for name, value in model.state_dict().items()
                  if name in base and base[name].shape == value.shape}
    model.load_state_dict(compatible, strict=False)
    return model


def paired_temporal_unet(seed: int) -> DualScaleFireNet:
    state = paired_unet(seed, False).state_dict()
    first = "fine2.0.weight"
    extra = 2 * len(TEMPORAL_RESIDUAL_LAGS)
    model = DualScaleFireNet(fine_channels=state[first].shape[1] + extra)
    state[first] = torch.nn.functional.pad(state[first], (0, 0, 0, 0, 0, extra))
    model.load_state_dict(state)
    return model


def encode_temporal_residuals(residuals: Float) -> Float:
    present = np.isfinite(residuals)
    values = np.where(present, np.clip(residuals / 8, -12, 12), 0)
    return np.concatenate((values, present)).astype("f4")


def fine_with_temporal(sample: Sample, replace_deltas: bool,
                       pixels: tuple[slice, slice] = (slice(None), slice(None))) -> Float:
    if sample.temporal_fine is None:
        raise ValueError("This model requires replayed causal residuals and their validity masks")
    view = (slice(None), *pixels)
    fine = np.concatenate((sample.frame.fine[view], sample.temporal_fine[view]))
    if replace_deltas:
        fine[SCALAR_DELTA_CHANNELS] = 0
    return fine


def temporal_support(samples: list[Sample]) -> dict:
    count = len(TEMPORAL_RESIDUAL_LAGS)
    totals = {str(lag): {key: [0, 0] for key in ("eligible", "positive", "background")}
              for lag in TEMPORAL_RESIDUAL_LAGS}
    for sample in samples:
        if sample.temporal_fine is None:
            raise ValueError("Missing temporal features in the temporal input experiment")
        masks = {"eligible": sample.frame.eligible, "positive": sample.frame.positive, "background": sample.background}
        for lag, available in zip(TEMPORAL_RESIDUAL_LAGS, sample.temporal_fine[count:].astype(bool), strict=True):
            for key, domain in masks.items():
                row = totals[str(lag)][key]
                row[0] += int((domain & available).sum())
                row[1] += int(domain.sum())
    return totals


def patch_loss(logits: torch.Tensor, truth: torch.Tensor, hard: torch.Tensor,
               params: LossParameters, pixel_weights: torch.Tensor | None = None) -> torch.Tensor:
    """Training samples one patch per optimizer step."""
    positive = truth == 1
    background = masked_focal_loss(logits, torch.where(positive, -1, truth), hard,
                                   gamma=params.gamma, hard_weight=params.hard_weight, pixel_weights=pixel_weights)
    if not bool(positive.any()):
        return background
    fire = masked_focal_loss(logits, torch.where(positive, 1, -1), gamma=params.gamma)
    loss = (fire + background) / 2
    if params.tversky_weight:
        fire_prob = logits[positive].float().sigmoid()
        tp = fire_prob.sum()
        fp = logits[truth == 0].float().sigmoid().sum()
        fn = (1 - fire_prob).sum()
        loss = loss + params.tversky_weight * (1 - tp / (tp + params.alpha_fp * fp + params.beta_fn * fn))
    return loss


def draw_patches(categories: tuple, patch_rng_state: dict, steps: int,
                 data: TrainingData = TRAINING_DATA_ARMS["unet"]) -> Iterator[tuple[Sample, np.ndarray, int, int]]:
    rng = np.random.default_rng()
    rng.bit_generator.state = patch_rng_state
    proportions = (.5, data.hard_fraction, .5 - data.hard_fraction)
    size = data.patch_size
    for _ in range(steps):
        kind = int(rng.choice(3, p=proportions))
        pool = categories[kind]
        patch, mask, *points = pool[int(rng.integers(len(pool)))]
        centers = points[kind]
        y, x = centers[int(rng.integers(len(centers)))]
        i, j = np.clip((np.array((y, x)) - size//2 - rng.integers(-20,21,size=2))//2*2,
                       0, np.array(mask.shape)-size)
        yield patch, mask, int(i), int(j)


def fit_unet(categories: tuple, patch_rng_state: dict, steps: int, seed: int,
             channel: int | None, params: LossParameters = LOSS_ARMS["unet"], *,
             model: DualScaleFireNet | None = None,
             data: TrainingData = TRAINING_DATA_ARMS["unet"],
             temporal_replace: bool | None = None) -> tuple[DualScaleFireNet, dict]:
    return train_patches(draw_patches(categories, patch_rng_state, steps, data), seed, channel, params,
                         model=model, data=data, temporal_replace=temporal_replace)


def train_patches(patches: Iterable[tuple[Sample, np.ndarray, int, int]], seed: int,
                  channel: int | None = None, params: LossParameters = LOSS_ARMS["unet"], *,
                  model: DualScaleFireNet | None = None,
                  data: TrainingData = TRAINING_DATA_ARMS["unet"],
                  temporal_replace: bool | None = None) -> tuple[DualScaleFireNet, dict]:
    net = (paired_unet(seed, channel is not None) if model is None else model).to("cuda")
    optim = torch.optim.AdamW(net.parameters(), lr=8e-4, weight_decay=1e-3)
    losses = []
    exposure = None
    size = data.patch_size
    for patch, mask, i, j in patches:
        pixels = np.s_[i:i+size, j:j+size]
        fine_data = (patch.frame.fine[:, i:i+size, j:j+size] if temporal_replace is None
                     else fine_with_temporal(patch, temporal_replace, pixels))
        fine = torch.from_numpy(fine_data[None]).to("cuda")
        view = np.s_[:,i//2:(i+size)//2,j//2:(j+size)//2]
        coarse_data = patch.frame.coarse[view]
        if channel is not None:
            coarse_data = np.concatenate((coarse_data, patch.auxiliary[channel][view]))
        coarse = torch.from_numpy(coarse_data[None]).to("cuda")
        labels = mask[pixels]
        truth = torch.from_numpy(labels[None, None]).to("cuda")
        hard_patch = torch.from_numpy(patch.hard[pixels][None, None]).to("cuda")
        weights = None
        if patch.fire_neighbors is not None:
            if exposure is None:
                exposure = {"positive_pixel_visits": 0, "original_background_pixel_visits": 0,
                            "eligible_ring_pixel_visits": 0}
            neighbors = patch.fire_neighbors[pixels]
            exposure["positive_pixel_visits"] += int((labels == 1).sum())
            exposure["original_background_pixel_visits"] += int((labels == 0).sum())
            exposure["eligible_ring_pixel_visits"] += int(neighbors.sum())
            if data.ring_weight:
                ring = torch.from_numpy(neighbors[None, None]).to("cuda")
                truth = torch.where(ring, 0, truth)
                if data.ring_weight != 1:
                    weights = torch.where(ring, data.ring_weight, 1.)
        optim.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = net(fine, coarse)
        loss = patch_loss(logits, truth, hard_patch, params, weights)
        if not torch.isfinite(loss):
            raise ValueError("Non-finite focal loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5, error_if_nonfinite=True)
        optim.step()
        losses.append(float(loss.detach()))
    metric = "combined_loss" if params.tversky_weight else "focal_loss"
    report = {f"{metric}_initial": float(np.mean(losses[:20])), f"{metric}_final": float(np.mean(losses[-20:]))}
    if exposure is not None:
        report["patch_exposure"] = exposure
    return net.eval(), report


def training_categories(samples: list[Sample]) -> tuple:
    prepared = [(s, frame_labels(s), np.argwhere(s.frame.positive),
                 np.argwhere(s.hard), np.argwhere(s.background & ~s.hard)) for s in samples]
    categories = tuple([v for v in prepared if len(v[k])] for k in (2, 3, 4))
    if not all(categories):
        raise ValueError("Training requires fire, hard and ordinary weather background samples")
    return prepared, categories


def fit_models(samples: list[Sample], steps: int, seed: int,
               channels: list[int] | None = None, *, loss_ablations: bool = False,
               architecture_ablations: bool = False, training_data_ablations: bool = False,
               temporal_ablations: bool = False) -> tuple[dict, dict]:
    rng = np.random.default_rng(seed)
    prepared, categories = training_categories(samples)
    vectors, labels = [], []
    for s, _, fire, difficult, clear in prepared:
        for kind, rows in enumerate((clear, difficult, fire)):
            limit = min(len(rows), max(256, 4*len(fire))) if kind < 2 else len(rows)
            if not limit:
                continue
            sample_rows = rows[rng.choice(len(rows), limit, replace=False)]
            mask = np.zeros_like(s.background)
            mask[tuple(sample_rows.T)] = True
            vectors.append(pixel_features(s.frame, mask))
            labels.append(np.full(limit, int(kind == 2), dtype="u1"))
    matrix, target = np.concatenate(vectors), np.concatenate(labels)
    forest = RandomForestClassifier(n_estimators=120, max_depth=10, min_samples_leaf=6,
                                    class_weight="balanced", random_state=seed, n_jobs=3)
    logistic = LogisticRegression(class_weight="balanced", max_iter=300, random_state=seed)
    for model in (forest, logistic):
        model.fit(matrix, target)

    patch_rng_state = rng.bit_generator.state
    net, loss = fit_unet(categories, patch_rng_state, steps, seed, None)
    models = {"rf": forest, "logistic": logistic, "unet": net}
    variants = {}
    for channel in channels or []:
        name = f"unet_c{channel:02d}"
        models[name], variants[name] = fit_unet(categories, patch_rng_state, steps, seed, channel)
        print(name, variants[name], flush=True)
    report = {
        "steps": steps, "seed": seed, "patch_size_2km": PATCH, "tabular_positive": int(target.sum()),
        "tabular_background": int((1-target).sum()), **loss, "auxiliary_variants": variants,
        "device": torch.cuda.get_device_name(0)}
    if loss_ablations:
        arms = {}
        for name, params in LOSS_ARMS.items():
            if name != "unet":
                models[name], loss = fit_unet(categories, patch_rng_state, steps, seed, None, params)
            arms[name] = {**asdict(params), **loss}
        report["loss_ablations"] = arms
    if architecture_ablations:
        arms = {}
        for name, changes in ARCHITECTURE_ARMS.items():
            settings = ARCHITECTURE_DEFAULT | changes
            if changes:
                initial = paired_architecture(seed, settings)
                models[name], loss = fit_unet(categories, patch_rng_state, steps, seed, None, model=initial)
            arms[name] = {**settings, **loss, "parameters": sum(p.numel() for p in models[name].parameters())}
            print(name, arms[name], flush=True)
        report["architecture_ablations"] = arms
        report["architecture_source_sha256"] = sha256(Path(__file__).with_name("network.py"))
    if training_data_ablations:
        arms = {}
        for name, training_data in TRAINING_DATA_ARMS.items():
            if name != "unet":
                models[name], loss = fit_unet(categories, patch_rng_state, steps, seed, None, data=training_data)
            if "patch_exposure" not in loss:
                raise ValueError("Training-data ablations require the original and recoverable ring masks")
            arms[name] = {**asdict(training_data), **loss}
            print(name, arms[name], flush=True)
        report["training_data_ablations"] = arms
        report["training_data_source_sha256"] = {name: sha256(Path(__file__).with_name(name))
                                                 for name in ("network.py", "negative_support.py")}
    if temporal_ablations:
        arms = {}
        for name, replace_deltas in TEMPORAL_ARMS.items():
            initial = paired_temporal_unet(seed)
            models[name], loss = fit_unet(categories, patch_rng_state, steps, seed, None,
                                          model=initial, temporal_replace=replace_deltas)
            arms[name] = {"retain_scalar_deltas": not replace_deltas, **loss,
                          "parameters": sum(p.numel() for p in models[name].parameters())}
            print(name, arms[name], flush=True)
        report["temporal_score_inputs"] = arms
    return models, report


def score_models(samples: list[Sample], models: dict, *, suffix: str = "") -> None:
    with torch.inference_mode():
        for s in samples:
            f = s.frame
            if not suffix:
                features = pixel_features(f, f.eligible)
                for name in ("rf","logistic"):
                    model = models[name]
                    values = np.full(f.eligible.shape, -np.inf, dtype="f4")
                    values[f.eligible] = model.predict_proba(features)[:, 1]
                    f.baseline[name] = values
            for name in LOSS_ARMS | ARCHITECTURE_ARMS | TRAINING_DATA_ARMS:
                if name in models:
                    f.baseline[name+suffix] = predict(models[name], f).cpu().numpy()
            for name, replace_deltas in TEMPORAL_ARMS.items():
                if name in models:
                    augmented = replace(f, fine=fine_with_temporal(s, replace_deltas))
                    f.baseline[name+suffix] = predict(models[name], augmented).cpu().numpy()
            for channel, inputs in s.auxiliary.items():
                name = f"unet_c{channel:02d}"
                f.baseline[name+suffix] = predict(models[name], f, np.concatenate((f.coarse,inputs))).cpu().numpy()


def assess(samples: list[Sample], name: str, threshold: float | tuple[float, float], *,
           physical_budget: bool = False) -> dict:
    events = []
    for s in samples:
        f = s.frame
        scores = f.baseline[name]
        cutoff = threshold
        if isinstance(threshold, tuple):
            if s.high_view is None or physical_budget:
                raise ValueError("VZA cutoffs require geometry and a locked threshold evaluation")
            cutoff = np.where(s.high_view, threshold[1], threshold[0])
        if physical_budget and name != "physical":
            n = int((f.eligible & (f.baseline["physical"] > threshold)).sum())
            cutoff = budget_threshold(scores[f.eligible], n) if n and np.isfinite(scores[f.eligible]).any() else np.inf
        alarms = f.eligible & (scores > cutoff)
        positives = f.positive
        frp = f.frp
        strata = (frp<10, (frp>=10)&(frp<30), frp>=30, ~np.isfinite(frp))
        events.append({"scan_utc": f.scan, "positive":int(positives.sum()), "background":int(s.background.sum()),
                       "hard_background":int(s.hard.sum()), "hard_false_alerts":int((alarms & s.hard).sum()),
                       "false_alerts":int((alarms & s.background).sum()), "alerts":int(alarms.sum()),
                       "exact":int((alarms & positives).sum()),
                       "one_cell":one_cell_hits(np.argwhere(positives),np.argwhere(alarms)),
                       "frp": {k:[int((positives & m).sum()),int((positives & m & alarms).sum())]
                               for k,m in zip(GROUPS,strata,strict=True)}})
        if s.high_view is not None:
            counts = {"positive": positives, "background": s.background,
                      "finite_score_positive": positives & np.isfinite(scores),
                      "false_alerts": alarms & s.background, "alerts": alarms, "exact": alarms & positives}
            events[-1]["by_vza"] = {
                band: {key: int((domain & mask).sum()) for key, mask in counts.items()}
                for band, domain in zip(VIEW_BANDS, (~s.high_view, s.high_view), strict=True)}
    totals = {k:sum(r[k] for r in events) for k in
              ("positive","background","false_alerts","alerts","exact","one_cell","hard_background","hard_false_alerts")}
    totals["background_alert_fraction"] = totals["false_alerts"]/totals["background"]
    totals["frp"] = {g:[sum(e["frp"][g][i] for e in events) for i in (0,1)] for g in GROUPS}
    if "by_vza" in events[0]:
        totals["by_vza"] = {
            band: {key: sum(row["by_vza"][band][key] for row in events) for key in events[0]["by_vza"][band]}
            for band in VIEW_BANDS}
    return {"totals": totals, "scans": events}


def background_cutoffs(samples: list[Sample], methods: Iterable[str], rates: tuple[int, ...]) -> dict:
    cutoffs = {}
    for method in methods:
        values = np.concatenate([s.frame.baseline[method][s.background] for s in samples])
        cutoffs[method] = {str(ppm): fit_threshold(values, ppm)[0] for ppm in rates}
    return cutoffs


def evaluate_cutoffs(calibration: list[Sample], holdout: list[Sample], thresholds: dict, physical_cutoff: float) -> dict:
    results = {}
    for method, rates in thresholds.items():
        arm = {ppm: {"cutoff": cutoff if np.isfinite(cutoff) else None,
                     "calibration": assess(calibration, method, cutoff),
                     "holdout": assess(holdout, method, cutoff)} for ppm, cutoff in rates.items()}
        if method in ("rule_margin", "physical"):
            cutoff = physical_cutoff if method == "physical" else 0.
            arm["existing_locked"] = {"cutoff": cutoff, "calibration": assess(calibration, method, cutoff),
                                      "holdout": assess(holdout, method, cutoff)}
        arm["holdout_physical_alert_budget"] = assess(holdout, method, physical_cutoff, physical_budget=True)
        results[method] = arm
    return results


def clm_edge_scores(score: Float, excluded: Bool) -> dict[str, Float]:
    """Suppress alerts near excluded 4 km CLM pixels on an unchanged evaluation domain."""
    if score.shape != (2 * excluded.shape[0], 2 * excluded.shape[1]):
        raise ValueError("The 2 km score and 4 km CLM windows must share a complete footprint")
    neighborhood = np.ones((3, 3), dtype=bool)
    return {f"clm_edge_{radius}": np.where(parent_to_child(binary_dilation(
        excluded, structure=neighborhood, iterations=radius)), -np.inf, score)
        for radius in (1, 2)}


def evaluate_workpoint_policies(calibration: dict[str, list[Sample]], holdout: dict[str, list[Sample]],
                                profile: tuple[float, float]) -> dict:
    background = {}
    for phase, frames in calibration.items():
        if any(s.high_view is None for s in frames):
            raise ValueError("Workpoint calibration requires VZA for every frame")
        background[phase] = (np.concatenate([s.frame.baseline["physical"][s.background] for s in frames]),
                             np.concatenate([s.high_view[s.background] for s in frames]))
    results = {"existing_locked": {
        phase: {"cutoff": cutoff, "calibration": assess(calibration[phase], "physical", cutoff),
                "holdout": assess(holdout[phase], "physical", cutoff)}
        for phase, cutoff in zip(PHASES, profile, strict=True)}}
    for ppm in (1_000, 5_000, 10_000):
        fits = fit_workpoint_policies(background, ppm)
        selections = {
            "global": {phase: dict.fromkeys(VIEW_BANDS, fits["global"]) for phase in PHASES},
            "by_phase": {phase: dict.fromkeys(VIEW_BANDS, fits["by_phase"][phase]) for phase in PHASES},
            "by_phase_vza": fits["by_phase_vza"],
        }
        results[str(ppm)] = {}
        for policy, by_phase in selections.items():
            phases = {}
            for phase, groups in by_phase.items():
                cutoff = tuple(groups[band]["cutoff"] for band in VIEW_BANDS)
                phases[phase] = {
                    "cutoffs": {band: {**receipt, "cutoff": receipt["cutoff"] if np.isfinite(receipt["cutoff"]) else None}
                                for band, receipt in groups.items()},
                    "calibration": assess(calibration[phase], "physical", cutoff),
                    "holdout": assess(holdout[phase], "physical", cutoff),
                }
            results[str(ppm)][policy] = phases
    return results


def evaluate_weak_confirmation(calibration: list[Sample], holdout: list[Sample]) -> dict:
    cutoffs = background_cutoffs(calibration, ("physical",), (1_000, 5_000))["physical"]
    strong, weak = cutoffs["1000"], cutoffs["5000"]
    support = {}
    for name, frames in (("calibration", calibration), ("holdout", holdout)):
        totals = {"eligible": [0, 0], "positive": [0, 0], "background": [0, 0]}
        for sample in frames:
            f = sample.frame
            earlier = sample.preceding_physical
            if earlier is None:
                raise ValueError("Confirmation trials must represent both present and missing preceding scans")
            policies = weak_alert_policies(f.baseline["physical"], f.eligible, earlier,
                                          weak_cutoff=weak, strong_cutoff=strong)
            f.baseline.update({key: mask.astype("f4") for key, mask in policies.items()})
            admitted = np.isfinite(earlier)
            for key, selection in (("eligible", f.eligible), ("positive", f.positive), ("background", sample.background)):
                totals[key][0] += int((admitted & selection).sum())
                totals[key][1] += int(selection.sum())
        support[name] = totals
    return {"cutoffs": {"weak": weak if np.isfinite(weak) else None, "strong": strong if np.isfinite(strong) else None},
            "preceding_score_support": support,
            "policies": {name: {"calibration": assess(calibration, name, 0.), "holdout": assess(holdout, name, 0.)}
                         for name in ("strong_only", "weak_immediate", "weak_two_frame")}}


def phase_receipts(paths: list[Path], inputs: dict, phases: tuple[str, ...] = PHASES) -> dict[str, dict[str, list[Region]]]:
    """Re-use previously evaluated UTC intervals and tiles without reading any archived imagery."""
    design = {}
    for phase, path in zip(phases, paths, strict=True):
        report = json.loads(path.read_bytes())
        if report["phase"] != phase or any(report[key] != value for key, value in inputs.items()):
            raise ValueError(f"The {phase} receipt does not match the selected inputs: {path}")
        regions: dict[str, list[Region]] = {name: [] for name in COHORTS}
        for row in report["receipts"]:
            window = Window(**row["window"])
            period = interval(f'{row["start"]},{row["end"]}')
            regions[row["cohort"]].append((window, period))
        design[phase] = regions
    return design


def validate_regions(design: dict[str, dict[str, list[Region]]], train_patch: int = PATCH, *,
                     calibration_only: bool = False) -> list[Region]:
    cohorts = COHORTS[1:] if calibration_only else COHORTS
    blocks = [[region for plan in design.values() for region in plan[name]] for name in cohorts]
    for phase, plan in design.items():
        for name in cohorts:
            regions = plan[name]
            if not regions or len(set(regions)) != len(regions):
                raise ValueError(f"The {phase} {name} requires unique replay regions")
    first_day = parse_utc("2026-03-01T00:00:00Z")
    first_sealed = parse_utc("2026-03-26T00:00:00Z")
    all_regions = list(chain.from_iterable(blocks))
    for window, (start, end) in all_regions:
        if min(window.height, window.width) < PATCH or not first_day <= start < end <= first_sealed:
            raise ValueError("The comparison needs a patch-sized window in unsealed March 2026")
    if not calibration_only and any(min(window.height, window.width) < train_patch for window, _ in blocks[0]):
        raise ValueError(f"Training windows must admit all {train_patch}-cell patches")
    for earlier, later in zip(blocks, blocks[1:]):
        if max(period[1] for _, period in earlier) + timedelta(hours=48) > min(period[0] for _, period in later):
            raise ValueError("The combined design requires 48 h between train, calibration, and holdout")
    return all_regions


def phase_weights(training: dict[str, list[Sample]], steps: int, seed: int) -> tuple[dict, dict]:
    state = np.random.default_rng(seed).bit_generator.state
    categories = {phase: training_categories(training[phase])[1] for phase in PHASES}
    streams = [draw_patches(categories[phase], state, steps) for phase in PHASES]
    models, training_log = {}, {}
    for phase, patches in zip(PHASES, streams, strict=True):
        models[phase], training_log[phase] = train_patches(patches, seed)
    paired = zip(*(draw_patches(categories[phase], state, steps) for phase in PHASES), strict=True)
    models["shared"], training_log["shared"] = train_patches(chain.from_iterable(paired), seed)
    return models, training_log


def score_phase_weights(samples: dict[str, list[Sample]], models: dict, suffix: str) -> None:
    with torch.inference_mode():
        for phase, frames in samples.items():
            for s in frames:
                for name, model in (("separate", models[phase]), ("shared", models["shared"])):
                    s.frame.baseline[name + suffix] = predict(model, s.frame).cpu().numpy()


def single_phase_regions(args: argparse.Namespace) -> tuple[dict[str, list[Region]], list[Window], list[dict]]:
    windows = [Window(*args.train_window), Window(*(args.calibration_window or args.train_window)),
               Window(*args.holdout_window)]
    regions = {name: [(w, p) for p in getattr(args, name)] for name, w in zip(COHORTS, windows, strict=True)}
    extra = [(Window(*(int(v) for v in row[:4])), interval(row[4])) for row in args.extra_holdout]
    regions["holdout"].extend(extra)
    excluded = []
    if args.additional_night_panels is not None:
        if args.phase != "night":
            raise ValueError("The early-March registration is for night training only")
        selection = json.loads(args.additional_night_panels.read_bytes())
        if selection["dates"] != ["2026-03-01", "2026-03-07"]:
            raise ValueError("Expected the prior early-March night registration")
        added: list[Region] = []
        for panel in selection["cases"]:
            start = parse_utc(panel["scan_utc"])
            w = Window(*panel["window"])
            if start.month != 3 or not 1 <= start.day <= 7 or start >= min(s for s, _ in args.train):
                raise ValueError("The added panel must predate original training")
            if any(w.row < other.row + other.height and other.row < w.row + w.height
                   and w.col < other.col + other.width and other.col < w.col + w.width
                   for other in [*windows[1:], *(v for v, _ in extra)]):
                excluded.append(panel)
            else:
                added.append((w, (start, start + timedelta(minutes=1))))
        if not added:
            raise ValueError("No additional training panel remains outside the evaluation areas")
        regions["train"].extend(added)
    return regions, windows, excluded


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--points", type=Path, nargs="+", required=True)
    cli.add_argument("--land-zip", type=Path, required=True)
    cli.add_argument("--modis-zip", type=Path, required=True)
    cli.add_argument("--phase", choices=PHASES)
    cli.add_argument("--cloud-dir", type=Path)
    cli.add_argument("--sample-dir", type=Path,
                     help="Export derived training, calibration and holdout tensors from the official CLM design")
    cli.add_argument("--train-window", type=int, nargs=4)
    cli.add_argument("--calibration-window", type=int, nargs=4)
    cli.add_argument("--holdout-window", type=int, nargs=4)
    for name in COHORTS:
        cli.add_argument(f"--{name}", type=interval, nargs="+")
    cli.add_argument("--profile", type=Path, required=True)
    variants = cli.add_mutually_exclusive_group()
    variants.add_argument("--auxiliary-bands", action="store_true", help="Compare separate C08 and C14 network variants")
    variants.add_argument("--loss-ablations", action="store_true", help="Compare six paired native-input loss arms")
    variants.add_argument("--architecture-ablations", action="store_true",
                          help="Compare encoder depth, width and coarse-fine fusion using paired patches")
    variants.add_argument("--training-data-ablations", action="store_true",
                          help="Compare positive-ring weighting, patch size and sampling fractions")
    variants.add_argument("--temporal-ablations", action="store_true",
                          help="Compare scalar differences with paired networks using the past four C07 residuals")
    variants.add_argument("--day-night-design", type=Path, nargs=2, metavar=("DAY_RECEIPT", "NIGHT_RECEIPT"),
                          help="Compare shared and separate weights on two existing supervised replay designs")
    variants.add_argument("--rule-evidence-design", type=Path, nargs=2, metavar=("DAY_RECEIPT", "NIGHT_RECEIPT"),
                          help="Compare physical score evidence using existing calibration and holdout receipts")
    variants.add_argument("--workpoint-design", type=Path, nargs=2, metavar=("DAY_RECEIPT", "NIGHT_RECEIPT"),
                          help="Compare global, day/night and day/night with VZA workpoints for fixed physical scores")
    variants.add_argument("--causal-history-design", type=Path, nargs=2, metavar=("DAY_RECEIPT", "NIGHT_RECEIPT"),
                          help="Compare historical lookback and weather correction by rerunning the causal scorer")
    variants.add_argument("--weak-confirmation-design", type=Path, nargs=2, metavar=("DAY_RECEIPT", "NIGHT_RECEIPT"),
                          help="Compare immediate and weak-only confirmation with locked physical scores")
    variants.add_argument("--night-footprint-design", type=Path, metavar="NIGHT_RECEIPT",
                          help="Compare nighttime local peak scores with and without footprint compensation")
    variants.add_argument("--clm-edge-design", type=Path, nargs="+", metavar="PHASE_RECEIPT",
                          help="Compare 0, 1 and 2 native-CLM-cell edge buffers using official target masks")
    cli.add_argument("--workpoint-panel", nargs=7, action="append", default=[],
                     metavar=("PHASE", "COHORT", "ROW", "COL", "HEIGHT", "WIDTH", "UTC_INTERVAL"),
                     help="Add a registered calibration or holdout panel to a workpoint, confirmation or footprint comparison")
    cli.add_argument("--repeat-seed", type=int, help="Repeat all network arms with a different random seed")
    cli.add_argument("--extra-holdout", nargs=5, action="append", default=[],
                     metavar=("ROW","COL","HEIGHT","WIDTH","UTC_INTERVAL"))
    cli.add_argument("--additional-night-panels", type=Path, help="Previously registered early-March training windows")
    cli.add_argument("--steps", type=int, default=200)
    cli.add_argument("--seed", type=int, default=913)
    args = cli.parse_args()
    if args.output.exists() or args.steps < 1:
        cli.error("Use a new output and a positive training step count")
    if args.repeat_seed == args.seed:
        cli.error("The repetition requires a different seed")
    evidence_trial = args.rule_evidence_design is not None
    workpoint_trial = args.workpoint_design is not None
    history_trial = args.causal_history_design is not None
    confirmation_trial = args.weak_confirmation_design is not None
    footprint_trial = args.night_footprint_design is not None
    edge_trial = args.clm_edge_design is not None
    if args.sample_dir and not edge_trial:
        cli.error("--sample-dir requires --clm-edge-design")
    if edge_trial and args.cloud_dir is None:
        cli.error("Cloud-edge evaluation requires official target CLM via --cloud-dir")
    receipt_phases = ("night",) if footprint_trial else PHASES
    if edge_trial:
        receipt_phases = tuple(json.loads(path.read_bytes())["phase"] for path in args.clm_edge_design)
        if len(set(receipt_phases)) != len(receipt_phases) or not set(receipt_phases) <= set(PHASES):
            cli.error("Pass one receipt per requested phase")
    deterministic = evidence_trial or workpoint_trial or history_trial or confirmation_trial or footprint_trial or edge_trial
    receipt_paths = (args.day_night_design or args.rule_evidence_design or args.workpoint_design
                     or args.causal_history_design or args.weak_confirmation_design or args.clm_edge_design)
    if footprint_trial:
        receipt_paths = [args.night_footprint_design]
    warmup = timedelta(minutes=15 if confirmation_trial else 0)
    phase_options = (args.phase, args.train_window, args.holdout_window, *(getattr(args, name) for name in COHORTS))
    if receipt_paths:
        if any(phase_options) or args.calibration_window or args.extra_holdout or args.additional_night_panels:
            cli.error("The receipts define all replay regions in this comparison")
    elif not all(phase_options):
        cli.error("Single-phase mode requires --phase, --train-window, --holdout-window, --train, --calibration and --holdout")
    if args.workpoint_panel and not (workpoint_trial or confirmation_trial or footprint_trial):
        cli.error("Additional panels require a workpoint, confirmation or footprint design")
    if deterministic and args.repeat_seed is not None:
        cli.error("Deterministic rule scores do not need a repetition seed")
    if not deterministic and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the U-Net comparison")
    cuts, profile_hash = read_diurnal_profile(args.profile)
    inputs = {"profile_sha256": profile_hash, "modis_sha256": sha256(args.modis_zip),
              "land_sha256": sha256(args.land_zip), "viirs_sha256": {str(p): sha256(p) for p in args.points}}
    if receipt_paths:
        design = phase_receipts(receipt_paths, inputs, receipt_phases)
    else:
        regions, windows, excluded_panels = single_phase_regions(args)
        design = {args.phase: regions}
    for phase, cohort, row, col, height, width, stamp in args.workpoint_panel:
        if phase not in design or cohort not in COHORTS[1:]:
            cli.error("Workpoint panels require day/night and calibration/holdout")
        design[phase][cohort].append((Window(int(row), int(col), int(height), int(width)), interval(stamp)))
    train_patch = max(data.patch_size for data in TRAINING_DATA_ARMS.values()) if args.training_data_ablations else PATCH
    all_regions = validate_regions(design, train_patch, calibration_only=deterministic and not args.sample_dir)
    inventory = index_scans(args.archive)
    channels = [8,14] if args.auxiliary_bands else []
    have = {}
    if args.cloud_dir is not None:
        have = index_clm(args.cloud_dir)
        for scan in inventory:
            if not any(s-warmup <= scan.start < e for _, (s, e) in all_regions):
                continue
            mask = have.get(clm_scan_key(scan))
            if mask is None:
                cli.error(f"Missing official CLM for {scan.start.isoformat()}")
            if edge_trial:
                try:
                    with h5py.File(mask, "r"):
                        pass  # Check the container before the first radiance replay.
                except OSError as error:
                    cli.error(f"Cannot open target CLM {mask.name} for {scan.start.isoformat()}: {error}")
    receipts = []
    if args.sample_dir:
        args.sample_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    with TemporaryDirectory(prefix="fy4b-supervised-weather-") as temp:
        scratch = Path(temp)
        with ZipFile(args.modis_zip) as z:
            if sum(n.lower().endswith(".csv") for n in z.namelist()) != 1:
                cli.error("Use the March FIRMS MODIS archive")
        fire_paths = [*args.points, args.modis_zip]
        uses = Counter(w for w, _ in all_regions)
        caches = {w: RegionalDNCache(w, 160*1024**2) for w, count in uses.items() if count >= 2 or history_trial}
        footprint_areas: dict[tuple[Window, str], Float] = {}

        def collect(name: str, phase: str, history_arm: str | None = None) -> list[Sample]:
            found = []
            day = phase == "day"
            days, weather = CAUSAL_HISTORY_ARMS[history_arm or "10d_pixel"]
            path_prefix = f"{history_arm}-{phase}-{name}" if history_arm else f"{phase}-{name}"
            for i, (window, (start, end)) in enumerate(design[phase][name]):
                exported = []
                target_scan = next((s for s in inventory if start <= s.start < end), None)
                if target_scan is None:
                    raise ValueError(f"No archive scan in the {phase} {name} interval starting {start.isoformat()}")
                _, coordinates = nav_tile(args.archive, target_scan, window, 1)
                land = inland_mask_from_land_zip(args.land_zip, coordinates, margin_cells=2)
                if footprint_trial:
                    key = (window, target_scan.subpoint)
                    if key not in footprint_areas:
                        rows = np.arange(window.row, window.row + window.height)[:, None]
                        cols = np.arange(window.col, window.col + window.width)[None, :]
                        footprint_areas[key] = nominal_cell_area_km2(rows, cols, target_scan.subpoint)

                def capture(ds: list[Decision], references: list[dict]) -> None:
                    frames = {f.scan:f for f in get_frames(ds, references, window)}
                    span = scan_line_time_span([d.features.data for d in ds])
                    if span is None:
                        return
                    fire = load_points(fire_paths, window, target_scan.subpoint, *span, "all", None)
                    previous = None
                    for d in ds:
                        stamp = d.features.data.scan.start.isoformat()
                        if stamp not in frames:
                            continue
                        frame = frames[stamp]
                        f = d.features
                        clock = line_midpoints(f.data.row_start,f.data.row_end)
                        frame.eligible &= land & ((f.sza < 90) == day)
                        if not frame.eligible.any():
                            continue
                        frame.positive &= frame.eligible
                        frame.baseline["physical"] = frame.baseline["rule_margin" if day else "compact_peak"]
                        if edge_trial:
                            excluded, _ = read_clm(have[clm_scan_key(f.data.scan)], f.data.scan, window, offline=True)
                            frame.baseline.update(clm_edge_scores(frame.baseline["physical"], excluded))
                        if footprint_trial:
                            area = footprint_areas[window, d.features.data.scan.subpoint]
                            frame.baseline["footprint_compensated"] = footprint_compensated_peak(d, Thresholds(), area)
                        prior_score = None
                        if confirmation_trial:
                            score = np.where(frame.eligible, frame.baseline["physical"], -np.inf)
                            prior_score = (phase_prior_score(previous[0], d, previous[1]) if previous is not None
                                           else np.full_like(score, -np.inf))
                            previous = (d, score)
                            if f.data.scan.start < start:
                                continue
                        for ref in references:
                            power = ref["same_platform_minute_frp_mw"]
                            if ref["scan_utc"] == stamp and power != "":
                                row, col = int(ref["row_2km"])-window.row, int(ref["col_2km"])-window.col
                                frame.frp[row,col] = float(power)
                        background = frame.eligible & ~weather_fire_exclusion(fire,clock,land.shape) & ~frame.positive
                        hard = background & ((f.data.c07.temperature >= (306 if day else 295))
                                             | ~f.background)
                        high_view = None
                        if evidence_trial:
                            frame.baseline.update(rule_evidence_ablations(d, Thresholds()))
                        if deterministic:
                            high_view = f.vza >= NIGHT_ADAPTIVE_VZA_DEG
                        inputs = auxiliary_inputs(d, window, channels) if channels else {}
                        fire_neighbors = None
                        if name == "train" and args.training_data_ablations:
                            centers = catalog_fire_centers(fire, clock, land.shape)
                            fire_neighbors = recoverable_fire_neighbors(centers, frame.positive, frame.eligible)
                            if np.any(fire_neighbors & background):
                                raise ValueError("Recoverable fire neighbors must be from the unknown ring")
                        sequence = None
                        if args.temporal_ablations or args.sample_dir:
                            if d.temporal_residuals is None:
                                raise ValueError("The temporal comparison must request prior residual replay")
                            sequence = encode_temporal_residuals(d.temporal_residuals)
                        if args.sample_dir:
                            filename = f"{path_prefix}-{i}-{f.data.scan.start:%Y%m%d%H%M}.npz"
                            path = args.sample_dir / filename
                            arrays = dict(fine=frame.fine, coarse=frame.coarse, temporal=sequence,
                                          eligible=frame.eligible, positive=frame.positive, background=background,
                                          hard=hard, high_view=high_view, frp=frame.frp, lag=frame.lag,
                                          **frame.baseline)
                            if path.exists():
                                with np.load(path, allow_pickle=False) as old:
                                    if set(old.files) != set(arrays) or any(
                                            not np.array_equal(old[k], v, equal_nan=True) for k, v in arrays.items()):
                                        raise ValueError(f"Sample no longer matches the replay: {path}")
                            else:
                                with path.open("xb") as stream:
                                    np.savez_compressed(stream, **arrays)
                            exported.append(dict(file=filename, sha256=sha256(path), scan=stamp,
                                                 positives=int(frame.positive.sum()), background=int(background.sum())))
                        found.append(Sample(frame, background, hard, inputs, fire_neighbors, high_view, sequence, prior_score))

                cover = None
                if edge_trial:
                    # Apply the same land screen to the background history as in module1.fhs.
                    cover = scratch / f"{path_prefix}-{i}.npy"
                    write_landcover(cover, window, land)
                report = replay(args.archive, scratch/f"{path_prefix}-{i}", window, start-warmup,end,
                                point_paths=args.points,confidence="nominal-high", diagnostic=not edge_trial,
                                landcover=cover,cloud_dir=args.cloud_dir,history_days=days,weather_correction=weather,
                                offline_clm=edge_trial,
                                score_observer=capture, include_temporal_residuals=args.temporal_ablations or bool(args.sample_dir),
                                raw_cache=caches.get(window))
                receipt = {"cohort":name,"start":start.isoformat(),"end":end.isoformat(),
                           "window":asdict(window),"sources":report["source_sha256"],"screening":report["screening"]}
                if receipt_paths:
                    receipt["phase"] = phase
                if args.sample_dir:
                    receipt["samples"] = exported
                if edge_trial:
                    receipt["screening"]["surface"] = "Natural Earth land, two-cell inland margin"
                    receipt["target_scans"] = [row["nominal_start"] for row in report["observations"]]
                    receipt["history_missing_clm"] = [row["nominal_start"] for row in report["read_scan_pairs"]
                                                      if row["cloud_mask"] == "missing_clm"]
                    receipt["early_clm_not_used_as_history"] = [
                        row["nominal_start"] for row in report["read_scan_pairs"]
                        if not row["history_ok"] and row["cloud_mask"] != "missing_clm"]
                if history_arm:
                    fields = ("nominal_start", "eligible_pixels", "history_supported_pixels", "scan_weather_adjustment_k")
                    receipt["history_arm"] = history_arm
                    receipt["history_diagnostics"] = [{key: row[key] for key in fields} for row in report["observations"]]
                if args.temporal_ablations:
                    receipt["temporal_residuals"] = report["temporal_residuals"]
                if confirmation_trial:
                    receipt["warmup_start"] = (start-warmup).isoformat()
                receipts.append(receipt)
            if not any(s.frame.positive.any() for s in found) or not any(s.background.any() for s in found):
                raise ValueError(f"{name} requires fire and weather background on the common support")
            print(path_prefix, sum(int(s.frame.positive.sum()) for s in found),
                  sum(int(s.background.sum()) for s in found), flush=True)
            return found

        if edge_trial:
            results = {}
            for phase in receipt_phases:
                methods = ("physical", "clm_edge_1", "clm_edge_2", "spatial",
                           "compact_peak" if phase == "day" else "rule_margin")
                locked = cuts[PHASES.index(phase)]
                if args.sample_dir:
                    collect("train", phase)
                calibration = collect("calibration", phase)
                holdout = collect("holdout", phase)
                cutoffs = background_cutoffs(calibration, methods, (1_000, 5_000))
                results[phase] = evaluate_cutoffs(calibration, holdout, cutoffs, locked)
                for method in methods[1:3]:
                    results[phase][method]["existing_locked"] = {
                        "cutoff": locked, "calibration": assess(calibration, method, locked),
                        "holdout": assess(holdout, method, locked),
                    }
            metadata = {"experiment": "official_clm_edge_buffers", "buffer_unit": "native 4 km CLM cells",
                        "conventions": "Common CLM-clear evaluation domain; edge buffers suppress alerts only",
                        "design_receipt_sha256": {str(p): sha256(p) for p in receipt_paths}}
        elif footprint_trial:
            calibration = collect("calibration", "night")
            holdout = collect("holdout", "night")
            methods = ("physical", "footprint_compensated")
            cutoffs = background_cutoffs(calibration, methods, (1_000, 5_000))
            results = {"night": evaluate_cutoffs(calibration, holdout, cutoffs, cuts[1])}
            metadata = {"experiment": "night_footprint_compensation", "reference_area_km2": 4.,
                        "design_receipt_sha256": {str(p): sha256(p) for p in receipt_paths},
                        "augmentation_panels": args.workpoint_panel,
                        "vza_boundary_deg": NIGHT_ADAPTIVE_VZA_DEG}
        elif confirmation_trial:
            calibration = {phase: collect("calibration", phase) for phase in PHASES}
            holdout = {phase: collect("holdout", phase) for phase in PHASES}
            results = {phase: evaluate_weak_confirmation(calibration[phase], holdout[phase]) for phase in PHASES}
            metadata = {"experiment": "weak_only_confirmation", "vza_boundary_deg": NIGHT_ADAPTIVE_VZA_DEG,
                        "background_rate_per_million": {"strong": 1_000, "weak": 5_000},
                        "design_receipt_sha256": {str(p): sha256(p) for p in receipt_paths},
                        "augmentation_panels": args.workpoint_panel,
                        "sequence_source_sha256": sha256(Path(__file__).with_name("sequence.py"))}
        elif history_trial:
            results = {}
            for name in CAUSAL_HISTORY_ARMS:
                calibration = {phase: collect("calibration", phase, name) for phase in PHASES}
                cutoffs = {phase: background_cutoffs(frames, ("rule_margin", "physical"), (1_000, 5_000, 10_000))
                           for phase, frames in calibration.items()}
                holdout = {phase: collect("holdout", phase, name) for phase in PHASES}
                results[name] = {phase: evaluate_cutoffs(calibration[phase], holdout[phase], cutoffs[phase], cuts[i])
                                 for i, phase in enumerate(PHASES)}
            metadata = {"experiment": "causal_history_sensitivity",
                        "history_arms": {name: {"history_days": days, "weather_correction": mode}
                                         for name, (days, mode) in CAUSAL_HISTORY_ARMS.items()},
                        "feedback": "Each trial reconstructs history and replays its own prior alerts",
                        "design_receipt_sha256": {str(p): sha256(p) for p in receipt_paths}}
        elif workpoint_trial:
            calibration = {phase: collect("calibration", phase) for phase in PHASES}
            holdout = {phase: collect("holdout", phase) for phase in PHASES}
            results = evaluate_workpoint_policies(calibration, holdout, cuts)
            metadata = {
                "experiment": "physical_workpoint_policies", "vza_boundary_deg": NIGHT_ADAPTIVE_VZA_DEG,
                "conventions": "Common physical scores per phase; all thresholds fitted on calibration background only",
                "design_receipt_sha256": {str(p): sha256(p) for p in receipt_paths},
                "augmentation_panels": args.workpoint_panel,
                "workpoint_source_sha256": sha256(Path(__file__).with_name("control_calibration.py")),
            }
        elif evidence_trial:
            calibration = {phase: collect("calibration", phase) for phase in PHASES}
            methods = [name for name in calibration["day"][0].frame.baseline if name not in {"spatial", "compact_peak"}]
            thresholds = {phase: background_cutoffs(frames, methods, (1_000, 5_000, 10_000))
                          for phase, frames in calibration.items()}
            holdout = {phase: collect("holdout", phase) for phase in PHASES}
            results = {phase: evaluate_cutoffs(calibration[phase], holdout[phase], thresholds[phase], cuts[i])
                       for i, phase in enumerate(PHASES)}
            metadata = {
                "experiment": "rule_evidence_ablations", "vza_boundary_deg": NIGHT_ADAPTIVE_VZA_DEG,
                "shared_replay": "All scores use the same cloud/quality support, causal fields and original alert feedback",
                "design_receipt_sha256": {str(p): sha256(p) for p in receipt_paths},
            }
        elif args.day_night_design:
            train = {phase: collect("train", phase) for phase in PHASES}
            calibration = {phase: collect("calibration", phase) for phase in PHASES}
            seeds = (args.seed,) if args.repeat_seed is None else (args.seed, args.repeat_seed)
            names = ["rule_margin", "physical"]
            runs, logs = {}, {}
            for seed in seeds:
                suffix = f"_seed{seed}"
                runs[suffix], logs[str(seed)] = phase_weights(train, args.steps, seed)
                score_phase_weights(calibration, runs[suffix], suffix)
                names.extend(("separate" + suffix, "shared" + suffix))
            thresholds = {phase: background_cutoffs(calibration[phase], names, (1_000, 5_000, 10_000))
                          for phase in PHASES}
            holdout = {phase: collect("holdout", phase) for phase in PHASES}
            for suffix, models in runs.items():
                score_phase_weights(holdout, models, suffix)
            results = {phase: evaluate_cutoffs(calibration[phase], holdout[phase], thresholds[phase], cuts[i])
                       for i, phase in enumerate(PHASES)}
            metadata = {
                "design_receipt_sha256": {str(p): sha256(p) for p in args.day_night_design},
                "training": {"steps_per_phase": args.steps, "shared_steps": args.steps * len(PHASES),
                             "patch_size_2km": PATCH, "device": torch.cuda.get_device_name(0),
                             "phase_positive": {k: sum(int(s.frame.positive.sum()) for s in v) for k, v in train.items()},
                             "phase_background": {k: sum(int(s.background.sum()) for s in v) for k, v in train.items()},
                             "seeds": logs},
            }
        else:
            train = collect("train", args.phase)
            calibration = collect("calibration", args.phase)
            models, training = fit_models(train,args.steps,args.seed,channels,loss_ablations=args.loss_ablations,
                                         architecture_ablations=args.architecture_ablations,
                                         training_data_ablations=args.training_data_ablations,
                                         temporal_ablations=args.temporal_ablations)
            score_models(calibration,models)
            repeated = None
            suffix = ""
            if args.repeat_seed is not None:
                repeated, repeat_training = fit_models(train,args.steps,args.repeat_seed,channels,loss_ablations=args.loss_ablations,
                                                       architecture_ablations=args.architecture_ablations,
                                                       training_data_ablations=args.training_data_ablations,
                                                       temporal_ablations=args.temporal_ablations)
                training["repetition"] = repeat_training
                suffix = f"_seed{args.repeat_seed}"
                score_models(calibration,repeated,suffix=suffix)
            repeated_names = [name+suffix for name in models if name.startswith("unet")] if repeated else []
            thresholds = background_cutoffs(calibration, ("rule_margin", "physical", *models, *repeated_names), (1_000, 5_000))
            holdout = collect("holdout", args.phase)
            score_models(holdout,models)
            if repeated is not None:
                score_models(holdout,repeated,suffix=suffix)
            results = evaluate_cutoffs(calibration, holdout, thresholds, cuts[int(args.phase == "night")])
            metadata = {
                "windows": [asdict(w) for w in windows], "training": training,
                "additional_night_panels_sha256": sha256(args.additional_night_panels) if args.additional_night_panels else None,
                "additional_training_panels_overlapping_evaluation": excluded_panels,
                "auxiliary_available_4km": {cohort: {str(ch): [sum(int(s.auxiliary[ch][1].sum()) for s in samples),
                                                                sum(s.auxiliary[ch][1].size for s in samples)]
                                                     for ch in channels}
                                           for cohort, samples in zip(COHORTS, (train, calibration, holdout), strict=True)},
            }
            if args.temporal_ablations:
                metadata["temporal_residual_support"] = {
                    name: temporal_support(frames) for name, frames in zip(COHORTS, (train, calibration, holdout), strict=True)}
    report = {"scope":"Weather-screened catalog-label comparison on real native FY-4B observations",
              "cloud_source":"official target CLM" if args.cloud_dir is not None else "C13 proxy",
              "phase": args.phase or (receipt_phases[0] if len(receipt_phases) == 1 else "day_night"),
              "labels":"VIIRS nominal/high positive; inland clear plus no VIIRS/MODIS catalog fire within 450 seconds and one cell for background",
              **inputs, "entry_sha256":sha256(Path(__file__)), **metadata, "receipts":receipts, "results":results}
    with args.output.open("x",encoding="utf-8") as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
        stream.write("\n")
    print(args.output,flush=True)


if __name__=="__main__":
    main()
