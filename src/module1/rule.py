"""Replay a native 2 km Rule-2km baseline with causal AGRI observations."""

from __future__ import annotations

import argparse
from collections.abc import Callable
import csv
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta, timezone
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import subprocess
import warnings

import h5py
import numpy as np
from scipy.ndimage import binary_dilation

from .observations import (Bool, Float, RegionalDNCache, Scan, Tile, Window, block_mean, geometry,
                           clm_filename, clm_scan_key, index_clm, index_scans, line_midpoints, lookup_temperature, nav_tile,
                           read_clm, read_line_midpoints, read_tile, scan_line_time_span)
from .reference import ReferencePoint, best_match, counts, frp_group, load_points, project_grid


ALARMS = ("spatial", "spatial_temporal", "spatial_temporal_spectral", "rule")
DIURNAL_NIGHT_METHODS = ("compact_peak", "radiance_adaptive")
WEATHER_CORRECTIONS = ("pixel", "none", "same_land")
NIGHT_ADAPTIVE_VZA_DEG = 45.0
HALO = 14
TEMPORAL_RESIDUAL_LAGS = (15, 30, 45, 60)


@dataclass(frozen=True)
class Thresholds:
    day_abs: float = 340
    night_abs: float = 315
    day_btd_abs: float = 15
    night_btd_abs: float = 8
    day_space: float = 6
    night_space: float = 4
    temporal: float = 3
    mad_multiplier: float = 3
    mad_cap: float = 7
    fallback_tightening: float = 3
    vza_limit: float = 80
    glint_limit: float = 20
    cloud_proxy_k: float = 270
    min_history_days: int = 3


@dataclass(frozen=True)
class Features:
    data: Tile
    sza: Float
    vza: Float
    glint: Float
    eligible: Bool
    background: Bool
    btd4: Float
    history_ok: bool = True


@dataclass(frozen=True)
class Decision:
    features: Features
    alarms: dict[str, Bool]
    branches: dict[str, Bool]
    space: Float
    temporal: Float
    days: np.ndarray
    delta15: Float
    delta30: Float
    spectral: Float
    weather: Float
    space_mad: Float
    local_rise: Float | None = None
    persistence_penalty: Float | None = None
    temporal_residuals: Float | None = None


def observed_in_past(past: Features, current: Features) -> Bool:
    current_time = current.data.row_start
    past_time = past.data.row_end
    return (past.history_ok & (past.data.available <= current.data.available)
            & np.isfinite(past_time)[:, None] & (past_time < current_time)[:, None])


def _temporal_residuals(current: Features, scans: dict[datetime, Scan],
                        features: Callable[[datetime], Features],
                        previous_contrast: Callable[[datetime], Float]) -> Float:
    planes = np.full((len(TEMPORAL_RESIDUAL_LAGS), *current.eligible.shape), np.nan, dtype="f4")
    for plane, minutes in zip(planes, TEMPORAL_RESIDUAL_LAGS):
        stamp = current.data.scan.start - timedelta(minutes=minutes)
        if stamp in scans:
            prior = features(stamp)
            supported = (current.eligible & prior.eligible & observed_in_past(prior, current)
                         & np.isfinite(current.sza) & np.isfinite(prior.sza)
                         & ((prior.sza < 90) == (current.sza < 90)))
            if supported.any():
                contrast = previous_contrast(stamp)
                np.copyto(plane, contrast, where=supported & np.isfinite(contrast))
    return planes


def parent_to_child(array: np.ndarray) -> np.ndarray:
    return array.repeat(2, axis=0).repeat(2, axis=1)


def glint_allowed(sza: Float, glint: Float, limit: float, inland: Bool | None = None) -> Bool:
    allowed = (sza >= 90) | (glint >= limit)
    if inland is not None:
        allowed |= inland & np.isfinite(sza) & np.isfinite(glint)
    return allowed


def median(array: np.ndarray, axis: int) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
        return np.nanmedian(array, axis=axis)


def interior(shape: tuple[int, int], *, halo: int = HALO) -> Bool:
    support = np.zeros(shape, dtype=bool)
    support[halo:shape[0]-halo, halo:shape[1]-halo] = True
    return support


def space_background(temperature: Float, background: Bool, target: Bool,
                     classes: np.ndarray | None = None, *,
                     primary_radius: int = 5, allow_unrestricted: bool = True) -> tuple[Float, Float, np.ndarray]:
    """Compute ring medians/MAD, preserving the reason for each fallback."""
    if primary_radius not in (3, 5, 7):
        raise ValueError("Primary spatial background radius must be 3, 5, or 7 cells")
    base = np.full(temperature.shape, np.nan, dtype="f4")
    mad = np.full_like(base, np.nan)
    quality = np.zeros_like(temperature, dtype="u1")
    clean = np.where(background, temperature, np.nan)
    passes = [(primary_radius, classes is not None, 1)]
    if primary_radius < 7:
        passes.append((7, classes is not None, 2))
    if classes is not None and allow_unrestricted:
        passes.append((7, False, 3))
    for radius, same_class, status in passes:
        rows, cols = np.nonzero(target & (quality == 0))
        if not len(rows):
            break
        width = 2 * radius + 1
        shape = (width, width)
        ring = np.ones(shape, dtype=bool)
        ring[radius - 1:radius + 2, radius - 1:radius + 2] = False
        windows = np.lib.stride_tricks.sliding_window_view(
            np.pad(clean, radius, constant_values=np.nan), shape)
        if same_class and classes is not None:
            land_windows = np.lib.stride_tricks.sliding_window_view(
                np.pad(classes, radius, constant_values=-1), shape)
        for i in range(0, len(rows), 4096):
            r, c = rows[i:i + 4096], cols[i:i + 4096]
            neighbors = windows[r, c][:, ring]
            if same_class:
                neighbors[land_windows[r, c][:, ring] != classes[r, c, None]] = np.nan
            enough = np.isfinite(neighbors).sum(axis=1) >= 16
            if enough.any():
                selected = neighbors[enough]
                center = median(selected, 1)
                base[r[enough], c[enough]] = center
                mad[r[enough], c[enough]] = median(np.abs(selected - center[:, None]), 1)
                quality[r[enough], c[enough]] = status
    return base, mad, quality


def robust_history(values: list[Float], shape: tuple[int, int],
                   trim_hot: bool = True) -> tuple[Float, np.ndarray]:
    if not values:
        return np.full(shape, np.nan, dtype="f4"), np.zeros(shape, dtype="u1")
    stack = np.sort(np.stack(values), axis=0)
    n = np.isfinite(stack).sum(axis=0)
    keep = n - n // 5 if trim_hot else n
    stack[np.arange(len(values))[:, None, None] >= keep[None]] = np.nan
    return median(stack, 0).astype("f4"), n


def recurrence_penalty(history: list[tuple[int, Float]], current: Float,
                       day: Bool, rise: Float | None) -> Float:
    """Weaken recurring point-like heat without a permanent pixel veto."""
    if not history:
        return np.zeros_like(current)
    ages = np.array([age for age, _ in history])[:, None, None]
    values = np.stack([delta for _, delta in history])
    warm = np.isfinite(values) & (values > np.where(day, 4.0, 3.0))
    count = warm.sum(axis=0)
    available = np.isfinite(values).sum(axis=0)
    newest = np.min(np.where(warm, ages, 99), axis=0)
    oldest = np.max(np.where(warm, ages, 0), axis=0)
    recurring = (available >= 5) & (count >= 3) & (count * 2 >= available) & (oldest - newest >= 4)
    active_level = median(np.where(warm, values, np.nan), 0)
    excess = np.nan_to_num(current - active_level, nan=4)
    if rise is not None:
        excess = np.maximum(excess, np.nan_to_num(rise, nan=0))
    return np.where(recurring, 5.0 * np.clip(1.0 - excess / 4.0, 0, 1), 0).astype("f4")


def temporal_match(scans: dict[datetime, Scan], desired: datetime,
                   cutoff: datetime, radius_m: int) -> Scan | None:
    choices = [scans.get(desired + timedelta(minutes=offset))
               for offset in (-15, 0, 15) if abs(offset) <= radius_m]
    available = [scan for scan in choices if scan is not None and scan.start < cutoff]
    return min(available, key=lambda scan: (abs(scan.start - desired), scan.start), default=None)


def weather_offset(residuals: list[Float], shape: tuple[int, int], *,
                   classes: np.ndarray | None = None) -> Float:
    if not residuals:
        return np.full(shape, np.nan, dtype="f4")
    pixel = median(np.stack(residuals), 0).astype("f4")
    if classes is None:
        return pixel
    land = classes > 0
    neighbor, _, quality = space_background(pixel, land, land, classes, allow_unrestricted=False)
    return np.where(quality > 0, neighbor, pixel)


def classify(current: Features, predicted_space: Float,
             predicted_mad: Float, temporal: Float, days: np.ndarray, spectral: Float,
             threshold: Thresholds) -> tuple[dict[str, Bool], dict[str, Bool]]:
    day = current.sza < 90
    btd = parent_to_child(current.btd4)
    eligible = current.eligible
    absolute = (eligible
                & (current.data.c07.temperature > np.where(day, threshold.day_abs, threshold.night_abs))
                & (btd > np.where(day, threshold.day_btd_abs, threshold.night_btd_abs)))
    space_gate = np.maximum(np.where(day, threshold.day_space, threshold.night_space),
                            np.minimum(threshold.mad_multiplier * predicted_mad, threshold.mad_cap))
    spatial = eligible & (predicted_space > space_gate)
    with_history = (days >= threshold.min_history_days) & np.isfinite(temporal)
    rising = with_history & (temporal > threshold.temporal)
    fallback = (~with_history) & eligible & (predicted_space > space_gate + threshold.fallback_tightening)
    supports = (btd > np.where(day, 4, -1)) & (parent_to_child(spectral) > -3)
    fallback_support = (btd > np.where(day, 6, 1)) & (parent_to_child(spectral) > -3)
    joint = spatial & rising & supports
    fallback_pass = fallback & fallback_support
    return ({"spatial": spatial, "spatial_temporal": spatial & rising,
             "spatial_temporal_spectral": joint, "rule": absolute | joint | fallback_pass},
            {"absolute": absolute, "joint": joint, "history_fallback": fallback_pass})


def rule_margins(d: Decision, t: Thresholds) -> tuple[Float, Bool, dict[str, Float], dict[str, Float]]:
    """Signed evidence margins for the absolute and context branches."""
    day = d.features.sza < 90
    btd = parent_to_child(d.features.btd4)
    spectral = parent_to_child(d.spectral)
    gate = np.maximum(np.where(day, t.day_space, t.night_space),
                      np.minimum(t.mad_multiplier * d.space_mad, t.mad_cap))
    space = np.nan_to_num(d.space - gate, nan=-np.inf)
    history = (d.days >= t.min_history_days) & np.isfinite(d.temporal)
    absolute = {"c07_absolute": d.features.data.c07.temperature - np.where(day, t.day_abs, t.night_abs),
                "btd4_absolute": btd - np.where(day, t.day_btd_abs, t.night_btd_abs)}
    context = {"c07_space": np.where(history, space, space - t.fallback_tightening),
               "c07_history": np.where(history, d.temporal - t.temporal, np.inf),
               "btd4": btd - np.where(day, np.where(history, 4, 6), np.where(history, -1, 1)),
               "btd4_context": spectral + 3}
    return space, history, absolute, context


def _peak_support(d: Decision, t: Thresholds, history: Bool) -> tuple[Float, Float, Float]:
    temporal = np.where(history, np.clip(d.temporal - t.temporal, -3, 6), -1)
    spectral_support = np.clip(np.nan_to_num(parent_to_child(d.spectral), nan=0), -3, 3)
    ring = np.ones((3, 3), dtype=bool)
    ring[1, 1] = False
    windows = np.lib.stride_tricks.sliding_window_view(
        np.pad(d.space, 1, constant_values=np.nan), (3, 3))
    prominence = d.space - median(windows[..., ring], -1)
    return np.clip(np.nan_to_num(prominence, nan=0), -3, 6), temporal, spectral_support


def _compact_peak(space, absolute, prominence, temporal, spectral_support):
    return np.fmax(absolute, space + .5 * prominence + .35 * temporal + .15 * spectral_support)


def _baseline(absolute_margins, context_margins):
    absolute = np.minimum.reduce(tuple(absolute_margins.values()))
    context = np.minimum.reduce(tuple(context_margins.values()))
    return absolute, np.fmax(absolute, context)


def _checked_baseline(d, absolute_margins, context_margins):
    absolute, baseline = _baseline(absolute_margins, context_margins)
    if not np.array_equal((baseline > 0) & d.features.eligible & interior(d.space.shape), d.alarms["rule"]):
        raise ValueError("Continuous baseline disagrees with the operational rule")
    return absolute, baseline


def rule_evidence_ablations(d: Decision, t: Thresholds) -> dict[str, Float]:
    """Rank physical evidence on the eligible interior of one causal replay."""
    day = d.features.sza < 90
    space, history, absolute_terms, context = rule_margins(d, t)
    absolute, baseline = _checked_baseline(d, absolute_terms, context)
    prominence, temporal, spectral = _peak_support(d, t, history)
    joint = np.minimum(context["c07_space"], context["c07_history"])
    native = absolute_terms["c07_absolute"]
    peak = _compact_peak(space, absolute, prominence, temporal, spectral)
    fields = {
        "spatial_only": space,
        "space_history": joint,
        "c13_none": np.where(day, np.fmax(native, joint),
                             _compact_peak(space, native, prominence, temporal, 0)),
        "c13_hard": np.where(absolute_terms["btd4_absolute"] > 0, np.where(day, baseline, peak), -np.inf),
    }
    for name, cap in (("mad_uncapped", np.inf), ("mad_4k", 4), ("mad_6k", 6), ("mad_8k", 8)):
        trial_space, _, _, trial_context = rule_margins(d, replace(t, mad_cap=cap))
        _, trial_baseline = _baseline(absolute_terms, trial_context)
        fields[name] = np.where(day, trial_baseline,
                                _compact_peak(trial_space, absolute, prominence, temporal, spectral))
    support = d.features.eligible & interior(space.shape)
    return {name: np.nan_to_num(np.where(support, field, -np.inf), nan=-np.inf, neginf=-np.inf).astype("f4")
            for name, field in fields.items()}


def score_fields(d: Decision, t: Thresholds) -> dict[str, Float]:
    """All scores are computed from one causal replay on the same pixel support."""
    day = d.features.sza < 90
    space, history, absolute_margins, context_margins = rule_margins(d, t)
    absolute, baseline = _checked_baseline(d, absolute_margins, context_margins)
    prominence, temporal, spectral_support = _peak_support(d, t, history)
    additive = np.fmax(absolute, space + .5 * temporal + .2 * spectral_support)
    rise = np.fmax(d.delta15, d.delta30 * .65)
    rapid = np.fmax(additive, space + .65 * np.clip(np.nan_to_num(rise, nan=0) - 2, -2, 8))
    compact_peak = _compact_peak(space, absolute, prominence, temporal, spectral_support)
    return {name: np.nan_to_num(field, nan=-np.inf, neginf=-np.inf).astype("f4")
            for name, field in (("rule_margin", baseline), ("spatial", space),
                                ("weighted_evidence", additive), ("rapid_rise", rapid),
                                ("compact_peak", compact_peak),
                                ("diurnal_peak", np.where(day, baseline, compact_peak)))}


def footprint_compensated_peak(d: Decision, t: Thresholds, area_km2: Float) -> Float:
    """Trial scaling of positive local C07 contrast to a nominal 4 km² footprint."""
    space, history, absolute_terms, context = rule_margins(d, t)
    absolute, _ = _checked_baseline(d, absolute_terms, context)
    prominence, temporal, spectral = _peak_support(d, t, history)
    ratio = np.maximum(np.where(np.isfinite(area_km2), area_km2, 4.) / 4., 1.)
    anomaly = np.maximum(np.where(np.isfinite(d.space), d.space, 0.), 0.)
    score = _compact_peak(space + (ratio - 1.) * anomaly, absolute, prominence, temporal, spectral)
    return np.nan_to_num(score, nan=-np.inf, neginf=-np.inf).astype("f4")


def diurnal_score(d: Decision, threshold: Thresholds, night_method: str) -> Float:
    scores = score_fields(d, threshold)
    if night_method == "compact_peak":
        return scores["diurnal_peak"]
    if night_method != "radiance_adaptive":
        raise ValueError(f"Unknown night method: {night_method}")
    from .radiance_evidence import radiance_evidence

    radiance_evidence([d], [scores])
    return np.where(d.features.sza < 90, scores["rule_margin"], scores["radiance_adaptive"])


def vza_routed_night_margin(vza: Float, peak: Float, adaptive: Float,
                            peak_cutoff: float, adaptive_cutoff: float, *,
                            boundary_deg: float = NIGHT_ADAPTIVE_VZA_DEG) -> Float:
    """Compare each night score with its own locked threshold before routing."""
    return np.where(vza >= boundary_deg, adaptive - adaptive_cutoff, peak - peak_cutoff)


def vza_diurnal_margin(d: Decision, threshold: Thresholds, cutoffs: tuple[float, float],
                       adaptive_cutoff: float) -> Float:
    from .radiance_evidence import radiance_evidence

    scores = score_fields(d, threshold)
    radiance_evidence([d], [scores])
    night = vza_routed_night_margin(d.features.vza, scores["diurnal_peak"], scores["radiance_adaptive"],
                                    cutoffs[1], adaptive_cutoff)
    return np.where(d.features.sza < 90, scores["rule_margin"]-cutoffs[0], night)


def timestamp_text(seconds: float) -> str:
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat()


def scalar_quantiles(array: np.ndarray) -> list[float] | None:
    finite = array[np.isfinite(array)]
    return [float(value) for value in np.quantile(finite, [0, .05, .5, .95, 1])] if finite.size else None


def file_identity(path: Path) -> dict[str, object]:
    return {"path": str(path), "bytes": path.stat().st_size}


def nominal_grid_error(coords: np.ndarray, legal: Bool, window: Window, subpoint: str, scale: int) -> float:
    """Compare LUT positions with expected pixel centers on the common 2 km grid."""
    rows, cols = project_grid(coords[..., 1][legal], coords[..., 0][legal], subpoint)
    rr, cc = np.nonzero(legal)
    center = (scale - 1) / 2
    expected_rows = window.row + scale * rr + center
    expected_cols = window.col + scale * cc + center
    return float(max(np.max(abs(rows - expected_rows)), np.max(abs(cols - expected_cols))))


def replay(archive: Path, output: Path, window: Window, start: datetime, end: datetime,
           *, point_paths: list[Path], confidence: str, diagnostic: bool,
           landcover: Path | None, cloud_dir: Path | None, history_days: int,
           thresholds: Thresholds | None = None,
           score_observer: Callable[[list[Decision], list[dict[str, object]]], None] | None = None,
           local_change: bool = False, persistence: bool = False,
           reference_type: int = 0, inland_mask: Bool | None = None,
           inland_land_zip: Path | None = None,
           diurnal_cutoffs: tuple[float, float] | None = None,
           diurnal_profile_sha256: str | None = None,
           diurnal_night_method: str = "compact_peak",
           vza_radiance_cutoff: float | None = None,
           compare_published_c07: bool = False,
           raw_cache: RegionalDNCache | None = None,
           reference_halo_cells: int = 0,
           offline_clm: bool = False,
           weather_correction: str = "pixel",
           include_temporal_residuals: bool = False,
           ) -> dict[str, object]:
    if weather_correction not in WEATHER_CORRECTIONS:
        raise ValueError(f"Unknown weather_correction: {weather_correction}")
    if weather_correction == "same_land" and landcover is None:
        raise ValueError("same_land weather correction requires a landcover grid")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    if diurnal_cutoffs is not None and (len(diurnal_cutoffs) != 2 or not np.isfinite(diurnal_cutoffs).all()):
        raise ValueError("The diurnal candidate requires finite day and night cutoffs")
    if diurnal_night_method not in DIURNAL_NIGHT_METHODS or (diurnal_night_method != "compact_peak" and diurnal_cutoffs is None):
        raise ValueError("An alternate night method requires explicit finite day and night cutoffs")
    vza_trial = vza_radiance_cutoff is not None
    if vza_trial and (diurnal_cutoffs is None or diurnal_night_method != "compact_peak" or not np.isfinite(vza_radiance_cutoff)):
        raise ValueError("VZA routing requires finite radiance and base diurnal cutoffs, with compact_peak as the base night method")
    if (landcover is None or cloud_dir is None) and not diagnostic:
        raise ValueError("Validated masks required: pass land cover and cloud mask directory, "
                         "or select an explicit thermal-screen diagnostic")
    if compare_published_c07 and not diagnostic:
        raise ValueError("Published 4 km C07 replacement is only for an explicitly diagnostic comparison")
    if min(window.height, window.width) <= 2 * HALO:
        raise ValueError("Tile is too small for the 4 km neighborhood halo")
    if reference_halo_cells not in (0, 1):
        raise ValueError("Reference matching supports the core and its one-cell buffer")
    if inland_mask is not None and (inland_mask.shape != (window.height, window.width)
                                    or inland_mask.dtype != np.bool_):
        raise ValueError("Inland mask must be boolean and use the native window grid")
    inventory = index_scans(archive)
    targets = [scan for scan in inventory if start <= scan.start < end]
    if not targets or len({scan.subpoint for scan in targets}) != 1:
        raise ValueError("Select one nonempty nominal-grid period")
    subpoint = targets[0].subpoint
    scans = {scan.start: scan for scan in inventory if scan.subpoint == subpoint}
    if len(scans) != sum(scan.subpoint == subpoint for scan in inventory):
        raise ValueError("Multiple product versions for the same nominal scan")
    nav_path, coords = nav_tile(archive, targets[0], window, 1)
    coarse_path, coords4 = nav_tile(archive, targets[0], window, 2)
    if inland_land_zip is not None:
        if inland_mask is not None:
            raise ValueError("Choose an inland mask or the source land archive")
        from .inland import inland_mask_from_land_zip

        inland_mask = inland_mask_from_land_zip(inland_land_zip, coords, margin_cells=2)
    legal_coords = (abs(coords[..., 0]) <= 90) & (abs(coords[..., 1]) <= 360)
    legal_coarse = (abs(coords4[..., 0]) <= 90) & (abs(coords4[..., 1]) <= 360)
    if not np.any((block_mean(legal_coords.astype("f4")) == 1) & legal_coarse):
        raise ValueError("Navigation LUTs do not have a shared complete 2 x 2 footprint in this tile")
    nav_error = nominal_grid_error(coords, legal_coords, window, subpoint, 1)
    nav_coarse_error = nominal_grid_error(coords4, legal_coarse, window, subpoint, 2)
    if max(nav_error, nav_coarse_error) > .15:
        raise ValueError(f"Nominal LUT positioning differs by {nav_error:.2f} fine / {nav_coarse_error:.2f} coarse on the 2 km grid")
    classes = None
    if landcover is not None:
        full_cover = np.load(landcover, mmap_mode="r", allow_pickle=False)
        if full_cover.shape != (5496, 5496):
            raise ValueError("Land-cover input must use the complete nominal 2 km grid")
        classes = np.array(full_cover[window.slices()], dtype=np.int32)
        del full_cover
    official_masks = {}
    if cloud_dir is not None:
        official_masks = index_clm(cloud_dir)
        if not diagnostic:
            missing_targets = [clm_filename(scan) for scan in targets if clm_scan_key(scan) not in official_masks]
            if missing_targets:
                raise ValueError(f"Missing official CLM for {len(missing_targets)} target scan(s): {missing_targets[:3]}")
    threshold = thresholds or Thresholds()
    grid_center = interior((window.height, window.width))
    shape4 = (window.height // 2, window.width // 2)
    used_scans: dict[datetime, dict[str, object]] = {}
    known_alerts: dict[datetime, Bool] = {}

    @lru_cache(maxsize=192)
    def features(scan_time: datetime) -> Features:
        scan = scans[scan_time]
        data = read_tile(scan, window, raw_cache=raw_cache)
        sza, vza, glint = geometry(coords, data)
        rad4 = block_mean(data.c07.radiance)
        temp4 = lookup_temperature(rad4, data.c07)
        if compare_published_c07:
            native = data.c07_coarse.temperature
            temp4 = np.where(np.isfinite(temp4) & np.isfinite(native), native, temp4)
        c13 = data.c13.temperature
        valid4 = np.isfinite(temp4) & np.isfinite(c13)
        mask_file = official_masks.get(clm_scan_key(scan))
        history_ok = True
        if mask_file is not None:
            cloud, mask_available = read_clm(mask_file, scan, window, offline=offline_clm)
            history_ok = bool(np.isfinite(mask_available))
            if history_ok:
                data = replace(data, available=max(data.available, mask_available))
            cloud_source = str(mask_file)
        elif diagnostic:
            cloud = c13 < threshold.cloud_proxy_k
            cloud_source = "c13_temperature_proxy"
        else:
            cloud = np.ones_like(valid4)
            cloud_source = "missing_clm"
            history_ok = False
        eligible = (np.isfinite(data.c07.temperature) & parent_to_child(valid4 & ~cloud)
                    & (vza < threshold.vza_limit) & glint_allowed(sza, glint, threshold.glint_limit, inland_mask))
        if classes is not None:
            eligible &= classes > 0
        clear_bg4 = valid4 & ~binary_dilation(cloud | ~valid4, structure=np.ones((3, 3)))
        background = eligible & ~data.c07.rail & parent_to_child(clear_bg4)
        used_scans[scan_time] = {"nominal_start": scan_time.isoformat(),
                                "available_product_created_utc": timestamp_text(data.available),
                                "fine": file_identity(scan.fine), "coarse": file_identity(scan.coarse),
                                "cloud_mask": cloud_source, "history_ok": history_ok}
        return Features(data, sza, vza, glint, eligible, background,
                        np.where(valid4 & ~cloud, temp4 - c13, np.nan), history_ok)

    def background_values(past: Features, current: Features) -> Float:
        mask = past.background & observed_in_past(past, current)
        prior_alarm = known_alerts.get(past.data.scan.start)
        if prior_alarm is not None:
            mask &= ~prior_alarm
        # Historical epochs without a prior replay use an absolute strong-fire veto
        # and a warm-tail trim, keeping the background causal during start-up.
        mask &= past.data.c07.temperature <= np.where(past.sza < 90, threshold.day_abs,
                                                      threshold.night_abs)
        return np.where(mask, past.data.c07.temperature, np.nan)

    @lru_cache(maxsize=16)
    def baseline(scan_time: datetime) -> tuple[Float, np.ndarray, Float]:
        ref = features(scan_time)
        past_bt: list[Float] = []
        past_btd: list[Float] = []
        for age in range(1, history_days + 1):
            past_pair = temporal_match(scans, scan_time - timedelta(days=age), scan_time, 15)
            if past_pair is None:
                continue
            past = features(past_pair.start)
            past_bt.append(background_values(past, ref))
            past_btd.append(np.where(observed_in_past(past, ref).reshape(-1, 2).all(axis=1)[:, None],
                                     past.btd4, np.nan))
        base, days = robust_history(past_bt, grid_center.shape)
        spec, _ = robust_history(past_btd, shape4, trim_hot=False)
        return base, days, spec

    @lru_cache(maxsize=128)
    def previous_contrast(scan_time: datetime) -> Float:
        old = features(scan_time)
        bt = old.data.c07.temperature
        center, _, _ = space_background(bt, old.background, grid_center & old.eligible, classes)
        return bt - center

    def persistent_penalty(now: Features, space: Float, rise: Float | None) -> Float:
        matched = []
        now_time = now.data.scan.start
        day = now.sza < 90
        for age in range(1, history_days + 1):
            pair = temporal_match(scans, now_time - timedelta(days=age), now_time, 15)
            if pair is None:
                continue
            old = features(pair.start)
            aligned = observed_in_past(old, now) & ((old.sza < 90) == day)
            matched.append((age, np.where(aligned, previous_contrast(pair.start), np.nan)))
        return recurrence_penalty(matched, space, day, rise)

    def make_decision(scan: Scan) -> Decision:
        current = features(scan.start)
        if not (current.eligible & grid_center).any():
            missing = np.full(grid_center.shape, np.nan, dtype="f4")
            return Decision(current, dict.fromkeys(ALARMS, np.zeros_like(grid_center)),
                            dict.fromkeys(("absolute", "joint", "history_fallback"),
                                          np.zeros_like(grid_center)),
                            missing, missing, np.zeros_like(grid_center, dtype="u1"),
                            missing, missing, np.full(shape4, np.nan, dtype="f4"), missing, missing)
        baseline_bt, days, baseline_btd = baseline(scan.start)
        offsets: list[Float] = []
        temporal = current.data.c07.temperature - baseline_bt
        if weather_correction == "none":
            weather = np.full(grid_center.shape, np.nan, dtype="f4")
        else:
            for minutes in range(30, 181, 30):
                older = scans.get(scan.start - timedelta(minutes=minutes))
                if older is None or older.start.date() != scan.start.date():
                    continue
                prior = features(older.start)
                older_bt, older_days, _ = baseline(older.start)
                offsets.append(np.where(older_days >= 3, background_values(prior, current) - older_bt, np.nan))
            weather = weather_offset(offsets, grid_center.shape,
                                     classes=classes if weather_correction == "same_land" else None)
            temporal = temporal - np.nan_to_num(weather, nan=0)
        space_base, space_mad, _ = space_background(current.data.c07.temperature, current.background,
                                                   grid_center & current.eligible, classes)
        space = current.data.c07.temperature - space_base
        btd_valid = np.isfinite(current.btd4)
        btd_bg, _, _ = space_background(current.btd4, btd_valid, btd_valid)
        # Combine coarse context and the causal coarse reference when both exist.
        spectral = current.btd4 - np.fmin(btd_bg, baseline_btd)
        alarms, branches = classify(current, space, space_mad, temporal, days, spectral, threshold)
        for flag in [*alarms.values(), *branches.values()]:
            flag &= grid_center
        known_alerts[scan.start] = alarms["rule"]
        # Recompute baselines after a new alert; the tile archive remains cached.
        baseline.cache_clear()
        deltas = []
        local_rise = None
        for minutes in (15, 30):
            earlier = scans.get(scan.start - timedelta(minutes=minutes))
            delta = np.full(grid_center.shape, np.nan, dtype="f4")
            if earlier is not None:
                prior = features(earlier.start)
                delta = np.where(observed_in_past(prior, current),
                                 current.data.c07.temperature - prior.data.c07.temperature, np.nan)
            deltas.append(delta)
            if (local_change or persistence) and earlier is not None:
                paired_clear = current.eligible & prior.eligible
                target = grid_center & paired_clear & np.isfinite(delta)
                around, _, _ = space_background(delta, current.background & prior.background,
                                                 target, classes)
                residual = np.where(target, (delta - around) * (1 if minutes == 15 else .65), np.nan)
                # Use the earliest available lag, with the longer lag as fallback per pixel.
                local_rise = residual if local_rise is None else np.where(
                    np.isfinite(local_rise), local_rise, residual)
        penalty = persistent_penalty(current, space, local_rise) if persistence else None
        return Decision(current, alarms, branches, space, temporal, days, deltas[0], deltas[1],
                        spectral, weather, space_mad, local_rise, penalty,
                        _temporal_residuals(current, scans, features, previous_contrast)
                        if include_temporal_residuals else None)

    radiance_trial = diurnal_night_method == "radiance_adaptive"
    candidate = "diurnal_vza" if vza_trial else "diurnal_radiance" if radiance_trial else "diurnal_peak"
    alarm_names = ALARMS if diurnal_cutoffs is None else (*ALARMS, candidate)
    candidate_kind = alarm_names[-1]
    decisions = []
    summaries = []
    candidate_rows = []
    prior = targets[0].start - timedelta(minutes=15)
    if (radiance_trial or vza_trial) and prior in scans:
        make_decision(scans[prior])
    for scan in targets:
        d = make_decision(scan)
        decisions.append(d)
        eligible = d.features.eligible & grid_center
        raw = d.features.data
        if diurnal_cutoffs is not None:
            if vza_radiance_cutoff is not None:
                selected = vza_diurnal_margin(d, threshold, diurnal_cutoffs, vza_radiance_cutoff)
                d.alarms[candidate_kind] = eligible & (selected > 0)
            else:
                selected = diurnal_score(d, threshold, diurnal_night_method)
                cutoff = np.where(d.features.sza < 90, diurnal_cutoffs[0], diurnal_cutoffs[1])
                d.alarms[candidate_kind] = eligible & (selected > cutoff)
        rows, cols = np.nonzero(d.alarms[candidate_kind])
        c07_diff = block_mean(raw.c07.radiance) - raw.c07_coarse.radiance
        summary = {"nominal_start": scan.start.isoformat(), "product_created_utc": timestamp_text(raw.available),
                   "eligible_pixels": int(eligible.sum()),
                   "rows_with_scan_time": int(np.isfinite(raw.row_start).sum()),
                   "valid_radiometry_c07_2km": int(np.isfinite(raw.c07.temperature).sum()),
                   "valid_radiometry_c13_4km": int(np.isfinite(raw.c13.temperature).sum()),
                   "rule_branches": {name: int(flag.sum()) for name, flag in d.branches.items()},
                   "alarm_pixels": {name: int(flag.sum()) for name, flag in d.alarms.items()},
                   "c07_temperature_k": scalar_quantiles(raw.c07.temperature[eligible]),
                   "space_anomaly_k": scalar_quantiles(d.space[eligible]),
                   "temporal_anomaly_k": scalar_quantiles(d.temporal[eligible]),
                   "scan_weather_adjustment_k": scalar_quantiles(d.weather[eligible]),
                   "short_15min_k": scalar_quantiles(d.delta15[eligible]),
                   "short_30min_k": scalar_quantiles(d.delta30[eligible]),
                   "c07_2x2_vs_official_4km_radiance_abs": scalar_quantiles(abs(c07_diff)),
                   "c07_radiance_dn_step": abs(raw.c07.scale),
                   "btd_4km_k": scalar_quantiles(d.features.btd4),
                   "history_supported_pixels": int((eligible & (d.days >= 3)).sum()),
                   "rail_pixels": int((raw.c07.rail & eligible).sum())}
        summaries.append(summary)
        print(scan.start.isoformat(), "eligible", summary["eligible_pixels"], "alarms", summary["alarm_pixels"],
              flush=True)
        for r, c in zip(rows, cols):
            use_radiance = radiance_trial or (vza_trial and d.features.vza[r, c] >= NIGHT_ADAPTIVE_VZA_DEG)
            night_branch = "night_radiance_adaptive" if use_radiance else "night_peak"
            candidate_rows.append({"acquisition_utc": scan.start.isoformat(),
                                   "row_2km": int(r) + window.row, "col_2km": int(c) + window.col,
                                   "latitude": f"{coords[r, c, 0]:.6f}", "longitude": f"{coords[r, c, 1]:.6f}",
                                   "branch": (("day_rule" if d.features.sza[r, c] < 90 else night_branch)
                                              if diurnal_cutoffs is not None else
                                              "|".join(name for name, flag in d.branches.items() if flag[r, c])),
                                   "c07_k": f"{raw.c07.temperature[r, c]:.3f}",
                                   "btd_4km_k": f"{d.features.btd4[r//2, c//2]:.3f}",
                                   "sza_deg": f"{d.features.sza[r, c]:.3f}",
                                   "vza_deg": f"{d.features.vza[r, c]:.3f}",
                                   "glint_deg": f"{d.features.glint[r, c]:.3f}",
                                   "space_anomaly_k": f"{d.space[r, c]:.3f}",
                                   "temporal_anomaly_k": f"{d.temporal[r, c]:.3f}",
                                   "spectral_context_k": f"{d.spectral[r//2, c//2]:.3f}"})

    reference_span = scan_line_time_span([d.features.data for d in decisions]) if point_paths else None
    references = (load_points(point_paths, window, subpoint, *reference_span, confidence, reference_type)
                  if reference_span else [])
    adjacent = {}
    if references:
        earliest = min(point.utc for point in references) - 450
        latest = max(point.utc for point in references) + 450
        adjacent = {scan.start: read_line_midpoints(scan, window) for scan in scans.values()
                    if not start <= scan.start < end and scan.start.timestamp() <= latest
                    and scan.nominal_end.timestamp() >= earliest}
    reference_support = interior(grid_center.shape, halo=HALO-reference_halo_cells) if reference_halo_cells else grid_center
    ref_records = reference_matches(references, decisions, reference_support, window, adjacent)
    if score_observer is not None:
        score_observer(decisions, ref_records)
    valid_sum = sum(row["eligible_pixels"] for row in summaries)
    alarm_totals = {name: sum(item["alarm_pixels"][name] for item in summaries) for name in alarm_names}
    versions = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, check=True, text=True)
    source_files = [Path(__file__), Path(__file__).with_name("observations.py"),
                    Path(__file__).with_name("reference.py")]
    if radiance_trial or vza_trial:
        source_files.extend(Path(__file__).with_name(name) for name in ("radiance_evidence.py", "sequence.py"))
    report = {"status": "engineering_diagnostic" if diagnostic else "masked_replay",
              "screening": {"cloud": "c13_temperature_proxy" if cloud_dir is None else str(cloud_dir),
                            "cloud_mask_sources": sorted(set(item["cloud_mask"] for item in used_scans.values())),
                            "surface": "no_landcover_screen" if landcover is None else str(landcover),
                            "inland_glint_exemption_pixels": 0 if inland_mask is None else int(inland_mask.sum()),
                            "inland_land_zip_sha256": (None if inland_land_zip is None else
                                                       hashlib.sha256(inland_land_zip.read_bytes()).hexdigest())},
              "window_2km": asdict(window), "grid_subpoint": subpoint,
              "navigation_max_projection_error_pixels": nav_error,
              "navigation_max_coarse_projection_error_2km_pixels": nav_coarse_error,
              "navigation": [file_identity(nav_path), file_identity(coarse_path)],
              "thresholds": asdict(threshold), "history_days": history_days,
              "diurnal_day_night_cutoffs": diurnal_cutoffs,
              "diurnal_profile_sha256": diurnal_profile_sha256,
              "diurnal_night_method": diurnal_night_method if diurnal_cutoffs is not None else None,
              "night_vza_routing": ({"boundary_deg":NIGHT_ADAPTIVE_VZA_DEG,"radiance_cutoff":vza_radiance_cutoff}
                                    if vza_trial else None),
              "targets": len(targets), "paired_archive_frames": len(inventory),
              "eligible_pixel_times": valid_sum, "alarm_pixel_times": alarm_totals,
              "alarms_per_million_eligible": {k: (v * 1e6 / valid_sum if valid_sum else None)
                                              for k, v in alarm_totals.items()},
              "observations": summaries, "read_scan_pairs": list(used_scans.values()),
              "points": [file_identity(path) for path in point_paths],
              "point_time_basis": "Search on observed FY-4B row-midpoint span; FIRMS minute midpoint; ±450 s",
              "point_search_row_span_utc": [t.isoformat() for t in reference_span] if reference_span else None,
              "reference_adjacent_scan_clocks": [file_identity(scans[t].fine) for t in sorted(adjacent)],
              "point_confidence": confidence, "reference_type": reference_type,
              "points_inside_roi_window": len(references),
              "reference": counts(ref_records, alarm_names), "git_head": versions.stdout.strip(),
              "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files},
              "versions": {"numpy": np.__version__, "h5py": h5py.__version__}}
    if include_temporal_residuals:
        report["temporal_residuals"] = {"lags_minutes": list(TEMPORAL_RESIDUAL_LAGS),
                                        "quantity": "prior C07 local contrast (K)",
                                        "axes": ["lag", "row", "col"], "missing": "NaN"}
    if compare_published_c07:
        report["diagnostic_spectral_c07"] = "published_4km_where_both_c07_inputs_are_valid"
    if weather_correction != "pixel":
        report["weather_correction"] = weather_correction
    output.mkdir(parents=True, exist_ok=False)
    if candidate_rows:
        write_records(output / f"{candidate_kind}_candidates.csv", candidate_rows)
    if ref_records:
        write_records(output / "reference_matches.csv", ref_records)
    (output / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                                    allow_nan=False) + "\n", encoding="utf-8")
    return report


def reference_matches(points: list[ReferencePoint], decisions: list[Decision],
                      support: Bool, window: Window,
                      adjacent: dict[datetime, np.ndarray] | None = None) -> list[dict[str, object]]:
    line_times = dict(adjacent or {})
    target_indexes = {}
    for index, decision in enumerate(decisions):
        data = decision.features.data
        line_times[data.scan.start] = line_midpoints(data.row_start, data.row_end)
        target_indexes[data.scan.start] = index
    times = sorted(line_times)
    mid = np.stack([line_times[t] for t in times])
    matches: dict[tuple[int, int, int], tuple[ReferencePoint, float]] = {}
    minute_frp: dict[tuple[int, int, int, str, float], dict[tuple[float, float], float]] = {}
    for point in points:
        if not support[point.row, point.col]:
            continue
        hit = best_match(mid[:, point.row], point.utc)
        if hit is not None and times[hit[0]] in target_indexes:
            index, delta = target_indexes[times[hit[0]]], hit[1]
            key = (index, point.row, point.col)
            previous = matches.get(key)
            if previous is None or abs(delta) < abs(previous[1]):
                matches[key] = point, delta
            if np.isfinite(point.frp) and point.frp > 0:
                # Count identical FIRMS point records once within one platform and minute.
                contributors = minute_frp.setdefault((*key, point.satellite, point.utc), {})
                location = (point.latitude, point.longitude)
                contributors[location] = max(contributors.get(location, 0), point.frp)
    rows = []
    for (index, r, c), (point, dt) in sorted(matches.items()):
        d = decisions[index]
        frp = point.frp
        contributors = minute_frp.get((index, r, c, point.satellite, point.utc), {})
        total = sum(contributors.values()) if contributors else np.nan
        hits = {name: int(flag[r, c]) for name, flag in d.alarms.items()}
        rows.append({"scan_utc": d.features.data.scan.start.isoformat(), "row_2km": r + window.row,
                     "col_2km": c + window.col, "latitude": point.latitude, "longitude": point.longitude,
                     "satellite": point.satellite, "reference_utc_minute_mid": timestamp_text(point.utc),
                     "agri_line_offset_s": round(dt, 3), "frp_mw": frp if np.isfinite(frp) else "",
                     "frp_group": frp_group(frp), "eligible": int(d.features.eligible[r, c]),
                     "rule_one_cell_neighborhood": int(d.alarms["rule"][r-1:r+2, c-1:c+2].any()),
                     **hits, "same_platform_minute_frp_mw": total if contributors else "",
                     "same_platform_minute_frp_points": len(contributors),
                     "same_platform_minute_frp_group": frp_group(total)})
    return rows


def write_records(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parse_utc(text: str) -> datetime:
    value = datetime.fromisoformat(text)
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


def read_diurnal_profile(path: Path) -> tuple[tuple[float, float], str]:
    raw = path.read_bytes()
    payload = json.loads(raw)
    if not isinstance(payload, dict) or (payload.get("schema"), payload.get("day_sza_boundary_deg"),
        payload.get("day_method"), payload.get("night_method")) != (
            "fy4b-diurnal-candidate-v1", 90, "rule_margin", "compact_peak"):
        raise ValueError(f"Incompatible diurnal candidate profile: {path}")
    cutoffs = payload.get("day_night_cutoffs")
    if (not isinstance(cutoffs, list) or len(cutoffs) != 2
        or any(type(v) not in (int, float) or not np.isfinite(v) for v in cutoffs)):
        raise ValueError(f"Expected two finite cutoffs in {path}")
    return (float(cutoffs[0]), float(cutoffs[1])), hashlib.sha256(raw).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", required=True, help="Inclusive nominal UTC start, ISO-8601")
    parser.add_argument("--end", required=True, help="Exclusive nominal UTC end, ISO-8601")
    parser.add_argument("--window", nargs=4, type=int, required=True, metavar=("ROW", "COL", "HEIGHT", "WIDTH"))
    parser.add_argument("--history-days", type=int, default=10)
    parser.add_argument("--day-space", type=float, default=Thresholds.day_space)
    parser.add_argument("--night-space", type=float, default=Thresholds.night_space)
    parser.add_argument("--mad-cap", type=float, default=Thresholds.mad_cap)
    parser.add_argument("--points", nargs="*", type=Path, default=[])
    parser.add_argument("--confidence", choices=("high", "nominal-high"), default="high")
    parser.add_argument("--landcover", type=Path, help="Nominal 2 km .npy, positive integers are land classes")
    parser.add_argument("--weather-correction", choices=WEATHER_CORRECTIONS, default="pixel")
    parser.add_argument("--cloud-dir", type=Path, help="Directory of matching official FY-4B L2 CLM NetCDF files")
    parser.add_argument("--inland-land-zip", type=Path,
                        help="Experimental inland glint exemption using the Natural Earth 1:10m land ZIP")
    parser.add_argument("--diagnostic", action="store_true", help="Permit thermal cloud proxy/missing land-cover")
    diurnal = parser.add_mutually_exclusive_group()
    diurnal.add_argument("--diurnal-cutoffs", type=float, nargs=2, metavar=("DAY", "NIGHT"),
                         help="Experimental daylight rule and nighttime peak score cutoffs")
    diurnal.add_argument("--diurnal-profile", type=Path,
                         help="Read a versioned, provisional daylight/nighttime candidate profile")
    parser.add_argument("--night-method", choices=DIURNAL_NIGHT_METHODS, default="compact_peak",
                        help="Use radiance_adaptive with explicit --diurnal-cutoffs for the experimental branch")
    parser.add_argument("--vza-radiance-cutoff", type=float,
                        help="Experimental radiance threshold for night pixels with VZA of at least 45 degrees")
    args = parser.parse_args()
    start, end = (parse_utc(value) for value in (args.start, args.end))
    if end <= start or args.history_days < 1:
        parser.error("End must follow start and history-days must be positive")
    space_parameters = (args.day_space, args.night_space, args.mad_cap)
    if not np.isfinite(space_parameters).all() or min(space_parameters) <= 0:
        parser.error("Spatial thresholds and the MAD cap must be finite and positive")
    thresholds = Thresholds(day_space=args.day_space, night_space=args.night_space, mad_cap=args.mad_cap)
    cutoffs = tuple(args.diurnal_cutoffs) if args.diurnal_cutoffs is not None else None
    profile_hash = None
    if args.diurnal_profile is not None:
        if args.night_method != "compact_peak":
            parser.error("The compact-peak profile is incompatible with an alternate night score")
        if (args.day_space, args.night_space, args.mad_cap) != (
                Thresholds.day_space, Thresholds.night_space, Thresholds.mad_cap):
            parser.error("A frozen candidate profile uses the default physical thresholds")
        cutoffs, profile_hash = read_diurnal_profile(args.diurnal_profile)
    result = replay(args.archive, args.output, Window(*args.window), start, end,
                    point_paths=args.points, confidence=args.confidence, diagnostic=args.diagnostic,
                    landcover=args.landcover, cloud_dir=args.cloud_dir, history_days=args.history_days,
                    thresholds=thresholds, inland_land_zip=args.inland_land_zip,
                    weather_correction=args.weather_correction,
                    diurnal_cutoffs=cutoffs, diurnal_profile_sha256=profile_hash,
                    diurnal_night_method=args.night_method, vza_radiance_cutoff=args.vza_radiance_cutoff)
    print(json.dumps({k: result[k] for k in ("status", "eligible_pixel_times", "alarm_pixel_times",
                                            "points_inside_roi_window", "reference")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
