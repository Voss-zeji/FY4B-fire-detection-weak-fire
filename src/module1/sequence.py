"""Two causal uses of repeated weak native-grid thermal evidence."""

from __future__ import annotations

from datetime import timedelta

import numpy as np
from scipy.ndimage import maximum_filter, maximum_filter1d

from .observations import Bool, Float
from .rule import Decision, interior


def eligible_prior(previous: Decision, current: Decision, lag_minutes: int) -> bool:
    before, now = previous.features.data, current.features.data
    return (now.scan.start - before.scan.start == timedelta(minutes=lag_minutes)
            and before.available <= now.available
            and before.scan.subpoint == now.scan.subpoint)


def prior_neighbors(previous: Decision, current: Decision, field: Float,
                    lag_minutes: int) -> Float:
    """Allow a one-cell association only from observations made before this row."""
    if not eligible_prior(previous, current, lag_minutes):
        return np.full_like(field, -np.inf)
    before, now = previous.features.data, current.features.data
    end = np.where(np.isfinite(before.row_end), before.row_end, -np.inf)
    latest = maximum_filter1d(end, size=3, mode="constant", cval=-np.inf)
    causal = np.isfinite(latest) & np.isfinite(now.row_start) & (latest < now.row_start)
    return np.where(causal[:, None],
                    maximum_filter(field, size=3, mode="constant", cval=-np.inf), -np.inf)


def phase_prior_score(previous: Decision, current: Decision, previous_score: Float) -> Float:
    """Maximum causal prior from neighbors in the current pixel's solar phase."""
    before, now = previous.features.sza, current.features.sza
    scores = np.fmax(previous_score, -np.inf)
    result = np.full_like(scores, -np.inf)
    for source, target in ((before < 90, now < 90), (before >= 90, now >= 90)):
        prior = prior_neighbors(previous, current, np.where(source, scores, -np.inf), 15)
        np.copyto(result, prior, where=target)
    return result


def weak_alert_policies(score: Float, eligible: Bool, previous_score: Float, *,
                        weak_cutoff: float, strong_cutoff: float) -> dict[str, Bool]:
    """Require prior weak evidence only for eligible alerts below or at the strong cutoff."""
    if not weak_cutoff <= strong_cutoff:
        raise ValueError("weak_cutoff must be <= strong_cutoff and neither may be NaN")
    strong = eligible & (score > strong_cutoff)
    immediate = eligible & (score > weak_cutoff)
    return {"strong_only": strong, "weak_immediate": immediate,
            "weak_two_frame": strong | (immediate & (previous_score > weak_cutoff))}


def prior_same_cell(previous: Decision, current: Decision, field: Float, lag_minutes: int) -> Float:
    if not eligible_prior(previous, current, lag_minutes):
        return np.full_like(field, np.nan)
    before, now = previous.features.data, current.features.data
    causal = np.isfinite(before.row_end) & np.isfinite(now.row_start) & (before.row_end < now.row_start)
    return np.where(causal[:, None], field, np.nan)


def coherent_lift(current: Float, priors: list[Float], point: Float, absolute: np.ndarray) -> Float:
    """Accumulate a majority of positive residuals without borrowing from another grid cell."""
    values = np.stack((current, *priors))
    eligible = np.isfinite(values).all(axis=0) & (current > 0) & ((values > 0).sum(axis=0) > len(values)/2)
    safe = np.where(np.isfinite(values), values, 0)
    excess = safe.sum(axis=0) / np.sqrt(len(values)) - safe[0]
    enhanced = np.minimum(point + np.maximum(excess, 0), 14.999)
    return np.where(eligible & ~absolute, np.fmax(point,enhanced), point).astype("f4")


def coherent_radiance_fields(decisions: list[Decision], fields: list[dict[str, Float]]) -> None:
    from .radiance_evidence import radiance_contrast

    cache = {}
    for d, scores in zip(decisions, fields, strict=True):
        stamp = d.features.data.scan.start
        valid = d.features.eligible & interior(d.space.shape) & (d.features.sza >= 90)
        current = radiance_contrast(d.features.data.c07, d.space, d.space_mad)
        current = np.where(valid, current, np.nan)
        cache[stamp] = (d,current)
        priors = []
        for minutes in (15,30,45,60):
            past = cache.get(stamp-timedelta(minutes=minutes))
            priors.append(prior_same_cell(past[0],d,past[1],minutes) if past else np.full_like(current,np.nan))
        for n in (3,5):
            scores[f"coherent_{n}"] = coherent_lift(current,priors[:n-1],scores["radiance_point"],d.branches["absolute"])


def repeated_scores(now: Float, last: Float, older: Float, base: Float) -> tuple[Float, Float]:
    # Past evidence can lift a current signal, but cannot create a fire at a
    # currently invalid or thermally unsupported center.
    confirmed = np.minimum(now, last) + 2.5
    lift = np.clip(.45 * np.maximum(last + 2, 0) + .2 * np.maximum(older + 2, 0), 0, 3)
    accumulated = np.where(np.isfinite(last), now + lift, -np.inf)
    return np.fmax(base, confirmed), np.fmax(base, accumulated)


def sequence_fields(decisions: list[Decision], fields: list[dict[str, Float]]) -> list[float | None]:
    seeds: dict[object, tuple[Decision, Float]] = {}
    waits: list[float | None] = []
    for d, scores in zip(decisions, fields, strict=True):
        tile = d.features.data
        t = tile.scan.start
        support = d.features.eligible & interior(d.space.shape) & (d.space >= 2)
        seed = np.where(support, scores["weighted_evidence"], -np.inf).astype("f4")
        last = seeds.get(t - timedelta(minutes=15))
        older = seeds.get(t - timedelta(minutes=30))
        missing = np.full_like(seed, -np.inf)
        p1 = prior_neighbors(last[0], d, last[1], 15) if last is not None else missing
        p2 = prior_neighbors(older[0], d, older[1], 30) if older is not None else missing
        # No bridging past a missing intervening observation.
        p2 = np.where(np.isfinite(p1), p2, -np.inf)
        scores["weak_confirmed"], scores["short_accumulation"] = repeated_scores(
            seed, p1, p2, scores["rule_margin"])
        waits.append(tile.available - last[0].features.data.available
                     if last is not None and np.isfinite(p1).any() else None)
        seeds[t] = (d, seed)
    return waits
