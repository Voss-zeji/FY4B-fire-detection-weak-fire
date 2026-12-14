"""Native-grid radiance contrast and short causal support for weak fires."""

from __future__ import annotations

from datetime import timedelta

import numpy as np
from scipy.ndimage import correlate

from .observations import Band, Bool, Float
from .rule import Decision, interior, parent_to_child
from .sequence import prior_neighbors


NEIGHBOR_WEIGHTS = np.array([[1, 2, 1], [2, 0, 2], [1, 2, 1]], dtype="f4") / 12


def radiance_contrast(band: Band, space: Float, mad: Float) -> Float:
    """Compare calibrated C07 excess with the local radiance scale."""
    grid = np.arange(band.lut.size, dtype="f8") * band.scale + band.offset
    good = np.isfinite(band.lut) & (grid >= 0)
    temperature, indices = np.unique(band.lut[good], return_index=True)
    radiance = grid[good][indices]
    if temperature.size < 2 or np.any(np.diff(radiance) <= 0):
        raise ValueError("C07 needs an increasing radiance–temperature relation")
    background = band.temperature - space
    baseline = np.interp(background, temperature, radiance, left=np.nan, right=np.nan)
    robust_scale = np.maximum(1.0, 1.4826 * mad)
    upper = np.interp(background + robust_scale, temperature, radiance, left=np.nan, right=np.nan)
    noise = np.maximum(upper - baseline, 2 * abs(band.scale))
    return np.clip((band.radiance - baseline) / noise, -4, 12).astype("f4")


def contiguous_support(contrast: Float, valid: Bool, day: Bool) -> Float:
    """Measure positive excess in the surrounding 3×3 ring on the same phase."""
    result = np.zeros_like(contrast)
    for phase in (day, ~day):
        use = valid & phase
        strength = correlate(np.where(use, np.clip(contrast, 0, 4), 0), NEIGHBOR_WEIGHTS,
                             mode="constant", cval=0)
        coverage = correlate(use.astype("f4"), NEIGHBOR_WEIGHTS, mode="constant", cval=0)
        enough = use & (coverage >= .75)
        result[enough] = strength[enough] / coverage[enough]
    return result


def normalize_upper_tail(scores: Float, support: Bool) -> Float:
    """Use the supported scene's score spread without imposing an alert quota."""
    usable = support & np.isfinite(scores)
    normalized = np.full(scores.shape, -np.inf, dtype="f4")
    if usable.any():
        center, upper = np.quantile(scores[usable], (.95, .99))
        normalized[usable] = (scores[usable] - center) / max(.5, upper - center)
    return normalized


def radiance_evidence(decisions: list[Decision], fields: list[dict[str, Float]]) -> None:
    """Append three alternative rankings using only available observations."""
    last: Decision | None = None
    last_contrast: Float | None = None
    for decision, scores in zip(decisions, fields, strict=True):
        f = decision.features
        support = f.eligible & interior(decision.space.shape)
        contrast = radiance_contrast(f.data.c07, decision.space, decision.space_mad)
        valid = support & np.isfinite(contrast)
        center = valid & (contrast > 0)
        sigma_k = np.maximum(1, 1.4826 * decision.space_mad)
        history = np.where((decision.days >= 3) & np.isfinite(decision.temporal),
                           np.clip(decision.temporal / sigma_k, -2, 4), 0)
        spectral = np.clip(np.nan_to_num(parent_to_child(decision.spectral), nan=0), -3, 3)
        point = contrast + .25 * history + .1 * spectral
        neighborhood = point + .65 * contiguous_support(contrast, valid, f.sza < 90)
        memory = np.zeros_like(contrast)
        if last is not None and last_contrast is not None and f.data.scan.start - last.features.data.scan.start == timedelta(minutes=15):
            past = prior_neighbors(last, decision, last_contrast, 15)
            memory = np.clip(past - .5, 0, 4)
        absolute = support & decision.branches["absolute"]
        for key, field in (("radiance_point", point), ("radiance_neighbor", neighborhood),
                           ("radiance_causal", neighborhood + .5 * memory)):
            rank = np.where(center, field, -np.inf)
            # Preserve a separately confirmed high-temperature detection.
            rank[absolute] = np.maximum(rank[absolute], 15)
            scores[key] = rank.astype("f4")
        day = f.sza < 90
        radiance_tail = np.fmax(normalize_upper_tail(scores["radiance_point"], support & day),
                                 normalize_upper_tail(scores["radiance_point"], support & ~day))
        peak_tail = np.fmax(normalize_upper_tail(scores["diurnal_peak"], support & day),
                             normalize_upper_tail(scores["diurnal_peak"], support & ~day))
        common = np.isfinite(radiance_tail) & np.isfinite(peak_tail)
        merged = np.fmax(radiance_tail, peak_tail)
        merged[common] = .5 * (radiance_tail[common] + peak_tail[common])
        scores["radiance_adaptive"] = radiance_tail
        scores["radiance_peak_blend"] = merged
        last = decision
        last_contrast = np.where(valid, contrast, -np.inf)
