"""Local fire evidence on aligned native 2 km / 4 km regional sample arrays."""

import numpy as np
from scipy.ndimage import convolve
from sklearn.linear_model import LogisticRegression

from .cloud_recovery import recovery_scores
from .rule import Thresholds, parent_to_child, space_background
from .thermal_context import scores as contextual_scores


METHODS = ("local_contrast", "local_pulse", "local_dense", "local_cloud", "local_learned")
FEATURES = ("heat", "color", "absolute_color", "rise", "new_heat", "prior_heat", "warm_neighbors", "edge")
HALO = 16


def _evidence(a, phase):
    if phase not in ("day", "night"):
        raise ValueError(f"Unknown phase: {phase}")
    day = phase == "day"
    t = Thresholds()
    absolute_bt = t.day_abs if day else t.night_abs
    absolute_btd = t.day_btd_abs if day else t.night_btd_abs
    fine, coarse, temporal = (a[k] for k in ("fine", "coarse", "temporal"))
    bt = fine[0] * 20 + 295
    btd = bt - parent_to_child(coarse[0] * 20 + 285)
    valid = (fine[11] > 0) & parent_to_child(coarse[3] > 0) & np.isfinite(bt) & np.isfinite(btd)
    domain = a["eligible"] & valid
    clean = valid & (parent_to_child(coarse[4]) == 1)

    def anomaly(values, floor):
        middle, mad, quality = space_background(values, clean, domain)
        return (values - middle) / np.maximum(floor, 1.4826 * mad), quality > 0

    heat, heat_ok = anomaly(bt, 1.5)
    color, color_ok = anomaly(btd, 1.25)
    context = heat_ok & color_ok
    heat, color = (np.where(context, field, 0) for field in (heat, color))

    residuals, available = np.split(temporal, 2)
    present = (available > 0) & np.isfinite(residuals)
    # The planes are ordered newest first. Missing planes contribute no evidence.
    prior = np.take_along_axis(residuals, present.argmax(axis=0)[None], axis=0)[0] * 8
    history = present.any(axis=0) & np.isfinite(a["spatial"])
    new_heat = np.where(history, (fine[1] * 8 - prior) / 2, 0)
    prior_heat = np.where(history, np.minimum(fine[1] * 8, prior) / 2, 0)
    rise = np.maximum(fine[4] * 3, fine[5] * 1.95)

    color_floor = absolute_btd - (7 if day else 6)
    absolute_color = (btd - color_floor) / 2
    warm = valid & (btd > color_floor + 2) & (bt > absolute_bt - 12)
    ring = np.ones((3, 3), dtype="u1")
    ring[1, 1] = 0
    warm_neighbors = convolve(warm.astype("u1"), ring, mode="constant", cval=0)
    edge = a["edge"].astype(bool)
    features = np.clip(np.stack((heat, color, absolute_color, rise, new_heat, prior_heat,
                                 warm_neighbors, edge), axis=-1), -8, 14).astype("f4")

    # Use the existing atmospheric absolute gate and retain its full positive margin.
    absolute = np.minimum(bt - absolute_bt, parent_to_child(coarse[1] * 12) - absolute_btd) / 2
    return domain, context, features, absolute, bt - absolute_bt


def scores(a, phase, model=None):
    """Return continuous, full-resolution scores with a 16-cell source halo.

    Inputs follow regional_samples.sample. Inference reads no label planes.
    A 4 km parent is shared by its four native children, so crops must be even-aligned.
    """
    domain, context, x, absolute, bt_margin = _evidence(a, phase)
    heat, color, abs_color, rise, new_heat, prior_heat, neighbors, edge = np.moveaxis(x, -1, 0)
    paired = np.minimum(.55 * heat + .45 * color, np.minimum(heat, color) + 1.5)
    contrast = np.where(context, paired + .15 * abs_color - .65 * edge, -np.inf)
    recent = .30 * np.clip(rise, -2, 6) + .35 * np.clip(new_heat, -2, 6)
    pulse = contrast + recent + .15 * np.clip(prior_heat, 0, 4)

    # A cluster can erase its own annular contrast. Require heat growth, spectral
    # separation and several warm neighbors before bypassing that local contrast.
    growth = np.maximum(rise, new_heat)
    dense = np.minimum.reduce(((bt_margin + 12) / 2, abs_color, growth))
    dense = np.where(context & (neighbors >= 3) & (growth > .5),
                     dense + .20 * neighbors - 1.25 * edge, -np.inf)
    dense = np.maximum(pulse, dense)

    target = domain & (edge > 0) & (~context | ~np.isfinite(a["spatial"]))
    recovery = np.full(domain.shape, -np.inf, dtype="f4")
    if target.any():
        # Temperature-matched controls, with independent temporal or strong spectral support.
        support = target & ((rise > 1) | (abs_color > 2))
        if support.any():
            inputs = {k: a[k] for k in ("fine", "coarse")}
            inputs.update(eligible=support, spatial=np.where(support, -np.inf, 0.))
            matched = recovery_scores(inputs)["matched"]
            recovery = .65 * matched + .15 * abs_color - 1.5
    cloud = np.maximum(dense, recovery)
    learned = cloud
    if model is not None:
        if model["phase"] != phase:
            raise ValueError("Local evidence model and inference phase disagree")
        w = np.array([model["weights"][name] for name in FEATURES], dtype="f4")
        correction = 1.5 * np.tanh((np.einsum("ijk,k->ij", x, w) + model["bias"]) / 3)
        learned = cloud + np.where(cloud > 0, correction, 0.)

    result = {name: np.where(domain, np.maximum(branch, absolute), -np.inf).astype("f4")
              for name, branch in zip(METHODS, (contrast, pulse, dense, cloud, learned), strict=True)}
    if model is not None and "rescue" in model:
        parts = branches(a, phase, model["context"], result["local_contrast"])
        result["protected"] = combined(parts, model["rescue"])
    return result


def branches(a, phase, context, local):
    """Use a fixed replay tile for the supplemental relative score only."""
    t = Thresholds()
    day = phase == "day"
    bt = a["fine"][0] * 20 + 295
    btd = parent_to_child(a["coarse"][1] * 12)
    absolute = np.minimum(bt - (t.day_abs if day else t.night_abs),
                          btd - (t.day_btd_abs if day else t.night_btd_abs))
    features = contextual_scores(a, context)
    domain = a["eligible"]
    current = features["near_norm"]
    finite = domain & np.isfinite(current)
    relative = np.full_like(current, -np.inf)
    if finite.sum() >= 64:
        middle, high = np.percentile(current[finite], [50, 95])
        relative[finite] = (current[finite] - middle) / max(high - middle, .35)
    # Strong joint heat/colour evidence is never subjected to a scene quota.
    anchor = np.where(domain & (absolute > 0), absolute, -np.inf)
    cluster = anchor.copy()
    if day:
        physical = a["physical"] if "physical" in a else a["hot"]
        seed = domain & (((physical > 0) & ~a["edge"]) |
                         ((bt > 319) & (btd > 10) & (local > 1.35) & (features["near"] > 1)))
        neighbors = convolve(seed.astype("u1"), np.ones((5, 5), "u1"), mode="constant", cval=0)
        confirmed = domain & (neighbors >= 9) & (bt > 315) & (btd > 10) & (local > 4)
        cluster = np.maximum(anchor, np.where(confirmed, local - 4, -np.inf))
    return dict(absolute=anchor, cluster=cluster, relative=relative, rank=features["near_rank"],
                wide=recovery_scores(a)["wide"])


def combined(parts, spec):
    """Signed score. Positive anchors outrank all weak additions, with no tied alert tier."""
    anchor = parts[spec["anchor"]]
    weak = parts[spec["weak"]] - spec["threshold"]
    if spec["weak"] == "rank":
        weak = weak / max(1 - spec["threshold"], 1e-6)
    if spec["wide_threshold"] is not None:
        weak = np.maximum(weak, parts["wide"] - spec["wide_threshold"])
    return np.where(anchor > 0, 2 + np.arctan(anchor),
                    np.where(np.isfinite(weak), np.arctan(weak), -np.inf))


def fit(samples, phase):
    """Fit a bounded scoring correction from eligible positive and background cells."""
    examples, labels, weights = [], [], []
    for a in samples:
        domain, _, x, _, _ = _evidence(a, phase)
        positive, background = (domain & a[k] for k in ("positive", "background"))
        if np.any(positive & background):
            raise ValueError("Positive and background training cells overlap")
        for label, mask in ((True, positive), (False, background)):
            count = int(mask.sum())
            if count:
                examples.append(x[mask])
                labels.append(np.full(count, label))
                weights.append(np.full(count, 1 / count))
    if not labels:
        raise ValueError("Training requires eligible positives and background")
    y, weight = np.concatenate(labels), np.concatenate(weights)
    if not (y.any() and (~y).any()):
        raise ValueError("Training requires eligible positives and background")
    # Give each contributing window equal weight within a class, and balance classes.
    weight[y] /= weight[y].sum()
    weight[~y] /= weight[~y].sum()
    model = LogisticRegression(C=5, max_iter=200, solver="newton-cg").fit(
        np.concatenate(examples), y, sample_weight=weight * (2 * len(samples)))
    if model.n_iter_[0] >= model.max_iter:
        raise ValueError("Unconverged local evidence regression")
    return dict(phase=phase, weights=dict(zip(FEATURES, model.coef_[0].tolist(), strict=True)),
                bias=float(model.intercept_[0]))
