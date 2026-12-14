"""Rank native-grid evidence at a common alert budget and test locked thresholds."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
from scipy.ndimage import binary_dilation, label
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree

from .observations import Float, Window, block_mean, read_band
from .radiance_evidence import radiance_evidence
from .sequence import sequence_fields
from .rule import (Decision, Thresholds, classify, interior, parent_to_child, parse_utc, replay,
                   rule_margins, score_fields, space_background)


def physical_ablations(d: Decision, window: Window, fields: dict[str, Float]) -> dict[str, Float]:
    """Test local temporal contrast and separate 4 km band additions."""
    base = fields["compact_peak"]
    if not d.features.eligible.any():
        return dict.fromkeys(("local_change", "c08_context", "c14_context", "local_change_c14"), base)
    local = 0 if d.local_rise is None else .55 * np.clip(np.nan_to_num(d.local_rise, nan=1) - 1, -3, 6)
    with h5py.File(d.features.data.scan.coarse) as product:
        c08 = read_band(product, 8, window.slices(2)).temperature
        c14 = read_band(product, 14, window.slices(2)).temperature
    c13 = d.features.data.c13.temperature
    common = np.isfinite(d.features.btd4)
    background = block_mean(d.features.background.astype("f4")) == 1
    def context(field: Float) -> Float:
        center, _, _ = space_background(field, background, common & np.isfinite(field))
        return parent_to_child(np.nan_to_num(field - center, nan=0))
    c08_support = .3 * np.clip(context(c08 - c13), -3, 4)
    c14_penalty = .6 * np.clip(context(c13 - c14) - .6, 0, 4)
    return {"local_change": base + local, "c08_context": base + c08_support,
            "c14_context": base - c14_penalty, "local_change_c14": base + local - c14_penalty}


def catalog_penalty(d: Decision, catalog: np.ndarray) -> Float:
    """Apply a bounded prior only at previously cataloged locations."""
    strengthen = np.clip(np.nan_to_num(d.temporal, nan=0) / 8, 0, 1)
    if d.local_rise is not None:
        strengthen = np.maximum(strengthen, np.clip(np.nan_to_num(d.local_rise, nan=0) / 4, 0, 1))
    return (5 * catalog * (1 - strengthen)).astype("f4")


def spatial_ablations(d: Decision, classes: np.ndarray | None = None) -> dict[str, Float]:
    """Replace only the primary 2 km C07 ring in the diurnal candidate."""
    threshold = Thresholds()
    support = interior(d.space.shape)
    x = d.features
    result = {}
    for radius in (3, 7):
        background, mad, _ = space_background(x.data.c07.temperature, x.background,
                                               support & x.eligible, classes, primary_radius=radius)
        space = x.data.c07.temperature - background
        flags, branches = classify(x, space, mad, d.temporal, d.days, d.spectral, threshold)
        for flag in [*flags.values(), *branches.values()]:
            flag &= support
        trial = replace(d, alarms=flags, branches=branches, space=space, space_mad=mad)
        result[f"diurnal_ring{2 * radius + 1}"] = score_fields(trial, threshold)["diurnal_peak"]
    return result


def one_cell_hits(reference: np.ndarray, alerts: np.ndarray) -> int:
    """Maximum one-to-one matches within Chebyshev distance one, in one scan."""
    if not len(reference) or not len(alerts):
        return 0
    nearby = cKDTree(alerts).query_ball_point(reference, 1, p=np.inf)
    row = np.repeat(np.arange(len(reference)), [len(links) for links in nearby])
    col = np.fromiter((j for links in nearby for j in links), dtype=np.intp)
    graph = csr_matrix((np.ones(len(col)), (row, col)), shape=(len(reference), len(alerts)))
    return int((maximum_bipartite_matching(graph, perm_type="column") >= 0).sum())


@dataclass
class Block:
    name: str
    pixels: int
    positive_groups: np.ndarray
    offset_s: np.ndarray
    alarm_scores: dict[str, Float]
    positive_scores: dict[str, Float]
    frame_sizes: list[int]
    reference_frame: np.ndarray
    valid_xy: list[np.ndarray] | None = None
    reference_xy: np.ndarray | None = None
    frame_prior_wait_s: list[float | None] | None = None
    reference_minute_groups: np.ndarray | None = None
    eligible_vza: Float | None = None
    reference_vza: Float | None = None


def make_block(name: str, decisions: list[Decision], refs: list[dict[str, object]],
               window: Window, physical: bool = False, persistence: bool = False,
               catalog: np.ndarray | None = None,
               sequence_start: datetime | None = None, *,
               spatial: bool = False, classes: np.ndarray | None = None, view_strata: bool = False,
               radiance: bool = False) -> Block:
    scores = [score_fields(d, Thresholds()) for d in decisions]
    if radiance:
        radiance_evidence(decisions, scores)
    waits = None
    if sequence_start is not None:
        scene_waits = sequence_fields(decisions, scores)
        select = [i for i, d in enumerate(decisions) if d.features.data.scan.start >= sequence_start]
        if not select:
            raise ValueError("No observed target scans after sequence warmup")
        scenes = {decisions[i].features.data.scan.start.isoformat() for i in select}
        refs = [r for r in refs if str(r["scan_utc"]) in scenes]
        decisions = [decisions[i] for i in select]
        scores = [scores[i] for i in select]
        waits = [scene_waits[i] for i in select]
    valid = [d.features.eligible & interior(d.space.shape) for d in decisions]
    positives = [row for row in refs if row["eligible"]]
    by_scan = {d.features.data.scan.start.isoformat(): i for i, d in enumerate(decisions)}
    locations = [(by_scan[str(row["scan_utc"])], int(row["row_2km"]) - window.row,
                  int(row["col_2km"]) - window.col) for row in positives]
    if physical:
        for d, f in zip(decisions, scores):
            f.update(physical_ablations(d, window, f))
    if spatial:
        for d, f in zip(decisions, scores):
            f.update(spatial_ablations(d, classes))
    if persistence:
        for d, f in zip(decisions, scores):
            penalty = 0 if d.persistence_penalty is None else d.persistence_penalty
            f["rule_recurrence"] = f["rule_margin"] - penalty
            f["peak_recurrence"] = f["compact_peak"] - penalty
    if catalog is not None:
        for d, f in zip(decisions, scores):
            penalty = catalog_penalty(d, catalog)
            f["rule_static_catalog"] = f["rule_margin"] - penalty
            f["peak_static_catalog"] = f["compact_peak"] - penalty
    groups = np.array([str(row["frp_group"]) for row in positives])
    minute_groups = np.array([str(row["same_platform_minute_frp_group"]) for row in positives])
    offsets = np.array([float(row["agri_line_offset_s"]) for row in positives])
    alarms = {key: np.concatenate([f[key][m] for f, m in zip(scores, valid)])
              for key in scores[0]}
    positive = {key: np.array([scores[i][key][r, c] for i, r, c in locations], dtype="f4")
                for key in alarms}
    frame_sizes = [int(m.sum()) for m in valid]
    eligible_vza = np.concatenate([d.features.vza[m] for d, m in zip(decisions, valid)]) if view_strata else None
    reference_vza = np.array([decisions[i].features.vza[r, c] for i, r, c in locations],
                             dtype="f4") if view_strata else None
    return Block(name, sum(frame_sizes), groups, offsets, alarms, positive, frame_sizes,
                 np.array([i for i, _, _ in locations], dtype=int),
                 [np.argwhere(mask) for mask in valid],
                 np.array([(r, c) for _, r, c in locations], dtype=int).reshape(-1, 2), waits,
                 minute_groups, eligible_vza, reference_vza)


def budget_threshold(values: Float, budget: int) -> float:
    """Conservative strict cutoff, including in the presence of tied scores."""
    finite = values[np.isfinite(values)]
    if not finite.size or budget < 1:
        raise ValueError("A tested budget needs finite support and at least one allowed alarm")
    if budget >= finite.size:
        return float(np.nextafter(finite.min(), np.float32(-np.inf)))
    index = finite.size - budget - 1
    return float(np.partition(finite, index)[index])


def frp_breakdown(groups: np.ndarray, hits: np.ndarray) -> dict[str, dict[str, int]]:
    return {key: {"n": int((groups == key).sum()), "hits": int((hits & (groups == key)).sum())}
            for key in ("<10", "10-<30", ">=30", "missing")}


VIEW_BANDS = ("<45", ">=45")


def view_budget_cutoffs(blocks: list[Block], method: str, rate: float) -> dict[str, float]:
    """Allocate the development alert-density budget separately in each angle band."""
    if any(block.eligible_vza is None for block in blocks):
        raise ValueError("View-stratified calibration requires view angles from make_block")
    values = np.concatenate([block.alarm_scores[method] for block in blocks])
    views = np.concatenate([block.eligible_vza for block in blocks])
    cutoffs = {}
    for name, selected in zip(VIEW_BANDS, (views < 45, views >= 45)):
        budget = int(selected.sum() * rate / 1e6)
        cutoffs[name] = budget_threshold(values[selected], budget)
    return cutoffs


def measure_view_bands(blocks: list[Block], method: str, rate: float, *,
                       cutoff: float | dict[str, float] | None = None) -> dict[str, object]:
    """Measure VZA strata after selection on the common per-frame or locked workload."""
    results = {name: {"pixel_times": 0, "alarms": 0, "reference_cells": 0, "hits": 0,
                      "within_300s": {"n": 0, "hits": 0}, "frp_at_least_30_mw": {"n": 0, "hits": 0},
                      "vza_min": None, "vza_max": None} for name in VIEW_BANDS}
    for block in blocks:
        if block.eligible_vza is None or block.reference_vza is None:
            raise ValueError("View-stratified evaluation requires view angles from make_block")
        offset = 0
        for i, size in enumerate(block.frame_sizes):
            frame = slice(offset, offset + size)
            offset += size
            values = block.alarm_scores[method][frame]
            views = block.eligible_vza[frame]
            refs = block.reference_frame == i
            scores = block.positive_scores[method][refs]
            ref_views = block.reference_vza[refs]
            tight = np.abs(block.offset_s[refs]) <= 300
            frp = block.reference_minute_groups if block.reference_minute_groups is not None else block.positive_groups
            strong = frp[refs] == ">=30"
            limit = cutoff
            if limit is None:
                budget = int(size * rate / 1e6)
                limit = budget_threshold(values, budget) if budget >= 1 and np.isfinite(values).any() else np.inf
            for name, pixels, points in zip(VIEW_BANDS, (views < 45, views >= 45), (ref_views < 45, ref_views >= 45)):
                use_cut = limit[name] if isinstance(limit, dict) else limit
                hit = points & (scores > use_cut)
                out = results[name]
                out["pixel_times"] += int(pixels.sum())
                out["alarms"] += int((pixels & (values > use_cut)).sum())
                out["reference_cells"] += int(points.sum())
                out["hits"] += int(hit.sum())
                for key, subset in (("within_300s", tight), ("frp_at_least_30_mw", strong)):
                    out[key]["n"] += int((points & subset).sum())
                    out[key]["hits"] += int((hit & subset).sum())
                if pixels.any():
                    lower, upper = float(views[pixels].min()), float(views[pixels].max())
                    out["vza_min"] = lower if out["vza_min"] is None else min(lower, out["vza_min"])
                    out["vza_max"] = upper if out["vza_max"] is None else max(upper, out["vza_max"])
    for out in results.values():
        observations, references = out["pixel_times"], out["reference_cells"]
        out["alarms_per_million"] = out["alarms"] * 1e6 / observations if observations else None
        out["recall"] = out["hits"] / references if references else None
    return results


def strong_reference_diagnostics(decisions: list[Decision], refs: list[dict[str, object]],
                                 window: Window, start: datetime, rate: float) -> list[dict[str, object]]:
    """Read rule evidence at matched >=30 MW reference cells in target scans."""
    def finite(value: float) -> float | None:
        return round(float(value), 4) if np.isfinite(value) else None

    by_scan: dict[str, list[dict[str, object]]] = {}
    for row in refs:
        if row["same_platform_minute_frp_group"] == ">=30":
            by_scan.setdefault(str(row["scan_utc"]), []).append(row)
    output = []
    threshold = Thresholds()
    for decision in decisions:
        scan = decision.features.data.scan.start
        selected = by_scan.get(scan.isoformat(), [])
        if scan < start or not selected:
            continue
        features = decision.features
        valid = features.eligible & interior(decision.space.shape)
        scores = score_fields(decision, threshold)["rule_margin"]
        budget = int(valid.sum() * rate / 1e6)
        cutoff = budget_threshold(scores[valid], budget) if budget and np.isfinite(scores[valid]).any() else np.inf
        alarms = valid & (scores > cutoff)
        _, history, absolute, context = rule_margins(decision, threshold)
        for row in selected:
            r, c = int(row["row_2km"]) - window.row, int(row["col_2km"]) - window.col
            a = {name: float(array[r, c]) for name, array in absolute.items()}
            b = {name: float(array[r, c]) for name, array in context.items() if name != "c07_history" or history[r, c]}
            a_score, b_score = np.min(list(a.values())), np.min(list(b.values()))
            use_context = np.isfinite(b_score) and (not np.isfinite(a_score) or b_score >= a_score)
            branch = ("context_history" if history[r, c] else "context_fallback") if use_context else "absolute"
            gate = min(b, key=b.get) if use_context else min(a, key=a.get) if np.isfinite(a_score) else None
            output.append({**{key: row[key] for key in (
                "scan_utc", "row_2km", "col_2km", "satellite", "reference_utc_minute_mid",
                "agri_line_offset_s", "same_platform_minute_frp_mw", "same_platform_minute_frp_points")},
                "eligible": bool(valid[r, c]), "alert": bool(alarms[r, c]),
                "alert_in_one_cell_neighborhood": bool(alarms[r-1:r+2, c-1:c+2].any()),
                "view_zenith_deg": finite(features.vza[r, c]), "solar_zenith_deg": finite(features.sza[r, c]),
                "c07_k": finite(features.data.c07.temperature[r, c]), "c07_space_k": finite(decision.space[r, c]),
                "c07_history_k": finite(decision.temporal[r, c]), "history_days": int(decision.days[r, c]),
                "btd4_k": finite(features.btd4[r//2, c//2]), "rule_margin_k": finite(scores[r, c]),
                "frame_cutoff_k": finite(cutoff), "higher_margin_branch": branch if gate else None,
                "limiting_gate": gate, "absolute_margins_k": {key: finite(v) for key, v in a.items()},
                "context_margins_k": {key: finite(v) for key, v in b.items()}})
    return output


def measure(blocks: list[Block], method: str, threshold: float) -> dict[str, object]:
    tested = sum(b.pixels for b in blocks)
    alarms = sum(np.count_nonzero(b.alarm_scores[method] > threshold) for b in blocks)
    scores = np.concatenate([b.positive_scores[method] for b in blocks])
    groups = np.concatenate([b.positive_groups for b in blocks])
    offsets = np.concatenate([b.offset_s for b in blocks])
    hits = scores > threshold
    minute = [b.reference_minute_groups for b in blocks if b.reference_minute_groups is not None]
    return {"threshold": threshold, "pixel_times": tested, "alarms": int(alarms),
            "alarms_per_million": float(alarms * 1e6 / tested) if tested else None,
            "matched_positive_cells": int(len(scores)), "hits": int(hits.sum()),
            "recall": float(hits.mean()) if len(scores) else None,
            "frp": frp_breakdown(groups, hits),
            "same_platform_minute_frp": frp_breakdown(np.concatenate(minute), hits)
            if len(minute) == len(blocks) else None,
            "within_300s": {"n": int((np.abs(offsets) <= 300).sum()),
                            "hits": int((hits & (np.abs(offsets) <= 300)).sum())},
            "blocks": {b.name: {"hits": int((b.positive_scores[method] > threshold).sum()),
                                "n": int(len(b.positive_groups)),
                                "alarms": int((b.alarm_scores[method] > threshold).sum()),
                                "pixel_times": b.pixels} for b in blocks}}


def measure_frame_budget(blocks: list[Block], method: str, rate: float) -> dict[str, object]:
    """Diagnostic ranking at the same per-frame workload, independent of labels."""
    alarms = positives = hits = tested = neighbor = tight_n = tight_hits = 0
    all_detected: list[np.ndarray] = []
    track_locations = all(b.valid_xy is not None and b.reference_xy is not None for b in blocks)
    assist_waits: list[float] = []
    assisted_hits = 0
    clusters = cluster_hits = 0
    for block in blocks:
        offset = 0
        region_hits = np.zeros(block.reference_frame.size, dtype=bool)
        for i, size in enumerate(block.frame_sizes):
            values = block.alarm_scores[method][offset:offset + size]
            base = block.alarm_scores.get("rule_margin", block.alarm_scores[method])[offset:offset + size]
            offset += size
            frame_refs = block.reference_frame == i
            scores = block.positive_scores[method][frame_refs]
            timing = np.abs(block.offset_s[frame_refs]) <= 300
            tight_n += int(timing.sum())
            positives += scores.size
            tested += size
            budget = int(size * rate / 1e6)
            if budget < 1 or not np.isfinite(values).any():
                continue
            cutoff = budget_threshold(values, budget)
            alert = values > cutoff
            detected = scores > cutoff
            alarms += int(alert.sum())
            hits += int(detected.sum())
            region_hits[frame_refs] = detected
            tight_hits += int((detected & timing).sum())
            if method in ("weak_confirmed", "short_accumulation") and block.frame_prior_wait_s is not None:
                lag = block.frame_prior_wait_s[i]
                if lag is not None:
                    assist_waits.extend([lag] * int((alert & (base <= cutoff)).sum()))
                    assisted_hits += int((detected & (block.positive_scores["rule_margin"][frame_refs] <= cutoff)).sum())
            if block.reference_xy is not None and block.valid_xy is not None:
                neighbor += one_cell_hits(block.reference_xy[frame_refs], block.valid_xy[i][alert])
        if block.reference_xy is not None and len(block.reference_xy):
            r, c = block.reference_xy.T
            occupied = np.zeros((int(r.max()) + 2, int(c.max()) + 2), dtype=bool)
            occupied[r, c] = True
            components, n = label(binary_dilation(occupied, structure=np.ones((3, 3))),
                                  structure=np.ones((3, 3)))
            clusters += n
            cluster_hits += int(np.unique(components[r[region_hits], c[region_hits]]).size)
        all_detected.append(region_hits)
    detected = np.concatenate(all_detected)
    frp_counts = frp_breakdown(np.concatenate([b.positive_groups for b in blocks]), detected)
    minute = [b.reference_minute_groups for b in blocks if b.reference_minute_groups is not None]
    return {"pixel_times": tested, "alarms": alarms, "matched_positive_cells": positives,
            "hits": hits, "recall": hits / positives if positives else None,
            "one_to_one_neighborhood_hits": neighbor if track_locations else None,
            "within_300s": {"n": tight_n, "hits": tight_hits},
            "frp_under_10_mw": frp_counts["<10"], "frp": frp_counts,
            "same_platform_minute_frp": frp_breakdown(np.concatenate(minute), detected)
            if len(minute) == len(blocks) else None,
            "per_block_spatial_groups": {"n": clusters, "any_same_cell_hit": cluster_hits} if track_locations else None,
            "prior_assisted_alarms": len(assist_waits), "prior_assisted_hits": assisted_hits,
            "median_prior_product_age_s": float(np.median(assist_waits)) if assist_waits else None}


def interval(value: str) -> tuple[datetime, datetime]:
    left, right = value.split(",")
    start, end = parse_utc(left), parse_utc(right)
    if end <= start:
        raise ValueError(f"Empty or reversed interval: {value}")
    return start, end


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--window", nargs=4, type=int, required=True)
    parser.add_argument("--develop", type=interval, nargs="+", required=True)
    parser.add_argument("--holdout", type=interval, nargs="+", required=True)
    parser.add_argument("--points", type=Path, nargs="+", required=True)
    parser.add_argument("--confidence", choices=("high", "nominal-high"), default="nominal-high")
    parser.add_argument("--budget-per-million", type=float, default=1300)
    parser.add_argument("--cloud-dir", type=Path)
    parser.add_argument("--landcover", type=Path)
    parser.add_argument("--physical-ablations", action="store_true")
    parser.add_argument("--spatial-ablations", action="store_true", help="Compare 7/11/15-cell C07 rings")
    parser.add_argument("--view-strata", action="store_true", help="Report hit and alert rates above and below 45 degrees VZA")
    parser.add_argument("--radiance-evidence", action="store_true", help="Evaluate C07 radiance contrast and causal neighborhood rankings")
    parser.add_argument("--persistence", action="store_true")
    parser.add_argument("--sequence", action="store_true", help="Add causal weak thermal confirmation candidates")
    parser.add_argument("--diagnose-strong", action="store_true", help="Record score evidence for matched >=30 MW cells")
    parser.add_argument("--reference-type", type=int, choices=(0, 2), default=0)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    if max(end for _, end in args.develop) + timedelta(hours=48) > min(start for start, _ in args.holdout):
        parser.error("The holdout must follow development with at least 48 hours of separation")
    if not 0 < args.budget_per_million < 1e6:
        parser.error("The alarm budget must be between 0 and 1 million per million pixel-times")
    window = Window(*args.window)
    classes = None
    if args.spatial_ablations and args.landcover is not None:
        classes = np.load(args.landcover, mmap_mode="r", allow_pickle=False)[window.slices()]
    data: dict[str, list[Block]] = {"develop": [], "holdout": []}
    diagnostics: dict[str, list[dict[str, object]]] = {"develop": [], "holdout": []}
    summaries = []
    with TemporaryDirectory(prefix="fy4b-compare-") as scratch:
        for cohort, intervals in (("develop", args.develop), ("holdout", args.holdout)):
            for i, (start, end) in enumerate(intervals):
                label = f"{start.isoformat()}/{end.isoformat()}"
                def capture(decisions: list[Decision], refs: list[dict[str, object]]) -> None:
                    data[cohort].append(make_block(label, decisions, refs, window,
                                                   args.physical_ablations, args.persistence,
                                                   sequence_start=start if args.sequence or args.radiance_evidence else None,
                                                   spatial=args.spatial_ablations, classes=classes,
                                                   view_strata=args.view_strata, radiance=args.radiance_evidence))
                    if args.diagnose_strong:
                        diagnostics[cohort].extend(strong_reference_diagnostics(
                            decisions, refs, window, start, args.budget_per_million))
                print(cohort, label, flush=True)
                warmup = 30 if args.sequence else 15 if args.radiance_evidence else 0
                read_start = start - timedelta(minutes=warmup)
                result = replay(args.archive, Path(scratch) / f"{cohort}-{i}", window, read_start, end,
                                point_paths=args.points, confidence=args.confidence, diagnostic=True,
                                landcover=args.landcover, cloud_dir=args.cloud_dir, history_days=10,
                                score_observer=capture, local_change=args.physical_ablations,
                                persistence=args.persistence, reference_type=args.reference_type)
                summaries.append({"cohort": cohort, "period": label,
                                  "read_scan_pairs": len(result["read_scan_pairs"]),
                                  "screening": result["screening"], "baseline": result["reference"]["all"],
                                  "reference_adjacent_scan_clocks": result["reference_adjacent_scan_clocks"],
                                  "source_sha256": result["source_sha256"]})
    develop, holdout = data["develop"], data["holdout"]
    budget = int(sum(b.pixels for b in develop) * args.budget_per_million / 1e6)
    methods = {}
    for key in develop[0].alarm_scores:
        cutoff = budget_threshold(np.concatenate([b.alarm_scores[key] for b in develop]), budget)
        methods[key] = {"develop": measure(develop, key, cutoff),
                        "holdout_locked": measure(holdout, key, cutoff),
                        "holdout_frame_budget": measure_frame_budget(holdout, key, args.budget_per_million)}
        if args.view_strata:
            methods[key]["view_strata"] = {
                "holdout_locked": measure_view_bands(holdout, key, args.budget_per_million, cutoff=cutoff),
                "holdout_frame_budget": measure_view_bands(holdout, key, args.budget_per_million)}
    result = {"window": asdict(window), "budget_per_million": args.budget_per_million,
              "reference": "reference points of selected type; alert density per eligible FY-4B pixel-time",
              "reference_type": args.reference_type, "persistence": args.persistence,
              "point_confidence": args.confidence, "points": [str(p) for p in args.points],
              "physical_ablations": args.physical_ablations, "sequence": args.sequence,
              "spatial_ablations": args.spatial_ablations,
              "radiance_evidence": args.radiance_evidence,
              "baseline_default": {"develop": measure(develop, "rule_margin", 0),
                                   "holdout_locked": measure(holdout, "rule_margin", 0)},
              "methods": methods, "replays": summaries,
              "compare_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "sequence_sha256": hashlib.sha256(Path(__file__).with_name("sequence.py").read_bytes()).hexdigest()
              if args.sequence or args.radiance_evidence else None,
              "radiance_evidence_sha256": hashlib.sha256(Path(__file__).with_name("radiance_evidence.py").read_bytes()).hexdigest()
              if args.radiance_evidence else None}
    if args.diagnose_strong:
        result["strong_reference_diagnostics"] = diagnostics
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
