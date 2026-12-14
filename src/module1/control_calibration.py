"""Transfer nighttime alert thresholds between existing C2 conditional control dates."""

from __future__ import annotations

import argparse
from datetime import timedelta
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.ndimage import maximum_filter

from .compare import VIEW_BANDS, budget_threshold
from .negative_support import trial_window
from .observations import Bool, Float, Window, index_scans, read_line_midpoints
from .radiance_evidence import radiance_evidence
from .rule import (NIGHT_ADAPTIVE_VZA_DEG, Decision, Thresholds, interior, parse_utc,
                   read_diurnal_profile, replay, rule_evidence_ablations, score_fields)
from .viirs_clear_support import read_case, sha256


SCORE_METHODS = {"peak": "diurnal_peak", "adaptive": "radiance_adaptive"}
RATES_PER_MILLION = (1_000, 5_000)


def relative_scores(fields: dict[str, Float], eligible: Bool, phase: str) -> dict[str, Float]:
    """Normalize per scan using only observable pixels; never rank using reference labels."""
    def scaled(values):
        support = eligible & np.isfinite(values)
        if support.sum() < 64:
            return np.zeros_like(values)
        median, top = np.percentile(values[support], [50, 95])
        if top <= median:
            return np.zeros_like(values)
        return np.where(support, np.clip((values - median) / (top - median), -2, 12), 0).astype("f4")

    heat = fields["cross" if phase == "day" else "physical"]
    peak = scaled(heat)
    combined = .5 * peak + .25 * scaled(fields["logistic"]) + .25 * scaled(fields["fusion"])
    valid = eligible & np.isfinite(heat)
    peak = np.where(valid, peak, -np.inf)
    combined = np.where(valid, combined, -np.inf)
    neighbor = maximum_filter(combined, size=3, mode="constant", cval=-np.inf)
    return {"relative_peak": peak, "relative_consensus": combined,
            "nearby_consensus": .75 * combined + .25 * neighbor}


def fit_threshold(scores: Float, rate_per_million: int) -> tuple[float, int]:
    """Return a strict cutoff and integer alert cap using every admitted score cell."""
    if not scores.size or not 0 <= rate_per_million <= 1_000_000:
        raise ValueError("Calibration requires scores and a valid rate per million")
    if np.isnan(scores).any() or np.isposinf(scores).any():
        raise ValueError("Calibration scores include unknown or positive-infinite values")
    cap = scores.size * rate_per_million // 1_000_000
    finite = scores[np.isfinite(scores)]
    if not finite.size:
        return np.inf, int(cap)
    if not cap:
        return float(finite.max()), int(cap)
    return budget_threshold(finite, cap), int(cap)


def fit_workpoint_policies(background: dict[str, tuple[Float, Bool]], rate_per_million: int) -> dict:
    """Fit global, phase, and phase/VZA cutoffs on the same calibration cells."""
    if set(background) != {"day", "night"}:
        raise ValueError("Calibration requires day and night background")

    def receipt(scores: Float, scope: str) -> dict:
        cutoff, cap = fit_threshold(scores, rate_per_million)
        return {"cutoff": cutoff, "n": int(scores.size), "cap": cap,
                "alerts": int(np.count_nonzero(scores > cutoff)), "scope": scope}

    by_phase, by_phase_vza = {}, {}
    for phase, (scores, high_view) in background.items():
        if scores.ndim != 1 or high_view.shape != scores.shape or high_view.dtype != np.bool_:
            raise ValueError(f"{phase} requires aligned 1D scores and a boolean high_view mask")
        if not scores.size:
            raise ValueError(f"No calibration support for {phase}")
        by_phase[phase] = receipt(scores, phase)
        bands = {}
        for band, mask in zip(VIEW_BANDS, (~high_view, high_view)):
            cells = scores[mask]
            scope = f"{phase}/{band}"
            if cells.size:
                bands[band] = receipt(cells, scope)
            else:
                bands[band] = {"cutoff": by_phase[phase]["cutoff"], "n": 0, "cap": 0,
                               "alerts": 0, "scope": scope, "fallback": phase}
        by_phase_vza[phase] = bands
    pooled = np.concatenate([scores for scores, _ in background.values()])
    return {"global": receipt(pooled, "global"), "by_phase": by_phase, "by_phase_vza": by_phase_vza}


def conditional_scores(d: Decision, window: Window, bounds: list[int], mask: Bool, *,
                       include_rule_evidence: bool = False) -> tuple[dict[str, Float], Float]:
    f = d.features
    y0, y1, x0, x1 = bounds
    view = np.s_[y0-window.row:y1-window.row, x0-window.col:x1-window.col]
    selected = mask & (f.eligible & interior(d.space.shape) & (f.sza >= 90))[view]
    t = Thresholds()
    fields = [score_fields(d, t)]
    radiance_evidence([d], fields)
    scores = {k: fields[0][field] for k, field in SCORE_METHODS.items()}
    if include_rule_evidence:
        scores.update(rule_evidence_ablations(d, t))
    return {key: score[view][selected] for key, score in scores.items()}, f.vza[view][selected]


def transfer(samples: list[tuple[str, dict[str, Float], Float]], high_angle: bool,
             rates: tuple[int, ...] = RATES_PER_MILLION) -> list[dict]:
    dates = sorted({t for t, _, _ in samples})
    methods = samples[0][1]
    blocks = {}
    for date in dates:
        blocks[date] = {method: np.concatenate([
            values[method][vza >= NIGHT_ADAPTIVE_VZA_DEG] if high_angle else values[method]
            for t, values, vza in samples if t == date]) for method in methods}
    rows = []
    for train, test in ((dates[0], dates[1]), (dates[1], dates[0])):
        for method in methods:
            a, b = blocks[train][method], blocks[test][method]
            if not b.size:
                raise ValueError(f"No common control support on {test}")
            for rate in rates:
                cutoff, cap = fit_threshold(a, rate)
                trains = int((a > cutoff).sum())
                tests = int((b > cutoff).sum())
                rows.append({"fit_on": train, "apply_to": test, "method": method,
                             "rate_per_million": rate, "cutoff": cutoff if np.isfinite(cutoff) else None,
                             "training_n": int(a.size), "training_finite_scores": int(np.isfinite(a).sum()),
                             "training_scores_equal_to_cutoff": int((a == cutoff).sum()),
                             "training_cap": cap, "training_alerts": trains,
                             "test_n": int(b.size), "test_alerts": tests,
                             "test_alert_fraction": tests/b.size})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--controls-march10", type=Path, required=True)
    parser.add_argument("--controls-march21", type=Path, required=True)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--detector-window-size", type=int,
                        help="Use a fixed square scoring window with at least 16 cells of context")
    parser.add_argument("--include-rule-evidence", action="store_true",
                        help="Compare physical evidence variants and add a 1 percent trial working point")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Select a new output path")
    old = json.loads(args.controls_march10.read_bytes())
    later = json.loads(args.controls_march21.read_bytes())
    comparison = json.loads(args.comparison.read_bytes())
    if (old["date"], later["date"]) != ("2026-03-10", "2026-03-21") or any(
            item["final_payloads_read"] for item in (old, later)):
        raise ValueError("Expected the existing non-sealed March 10 and 21 analysis")
    if comparison["scientific_negative_admission"]:
        raise ValueError("The replay expects conditional control receipts")
    (day, peak), profile_hash = read_diurnal_profile(args.profile)
    if (day, peak) != (old["cutoffs"]["day"], old["cutoffs"]["night_peak"]):
        raise ValueError("The earlier diagnostic cutoffs do not match")
    adaptive = float(old["cutoffs"]["night_radiance_adaptive"])
    swath_inputs = [item for key, item in old["inputs"].items() if key.endswith(".nc")]
    for item in swath_inputs:
        path = Path(item["path"])
        if path.stat().st_size != item["bytes"] or sha256(path) != item["sha256"]:
            raise ValueError(f"Original March 10 C2 input differs: {path}")
    geo, = [Path(k["path"]) for k in swath_inputs if Path(k["path"]).name.startswith("VJ103IMG.")]
    fire, = [Path(k["path"]) for k in swath_inputs if Path(k["path"]).name.startswith("VJ114IMG.")]
    masks = {(parse_utc(r["scan_utc"]), tuple(r["FY_zero_based_window"])):
             np.asarray(r["center_mesh_masks"]["margin_02"], dtype=bool) for r in later["scans"]}
    scans = {s.start: s for s in index_scans(args.archive) if s.subpoint == "1050"}
    samples, provenance = [], []
    with TemporaryDirectory(prefix="fy4b-control-calibration-") as temp:
        for i, row in enumerate(comparison["tiles"]):
            stamp = parse_utc(row["scan_utc"])
            bounds = row["bounds"]
            new = stamp.date().isoformat() == "2026-03-21"
            if stamp.date().isoformat() not in {"2026-03-10", "2026-03-21"}:
                raise ValueError("Unexpected date in conditional comparison")
            window = trial_window({"FY_zero_based_window": bounds})
            if args.detector_window_size is not None:
                size = args.detector_window_size
                y0, y1, x0, x1 = bounds
                row0, col0 = (y0+y1-size)//4*2, (x0+x1-size)//4*2
                if min(y0-row0, x0-col0, row0+size-y1, col0+size-x1) < 16:
                    raise ValueError("Scoring window lacks the context needed around the C2 control region")
                window = Window(row0, col0, size, size)
            if new:
                mask = masks[(stamp, tuple(bounds))]
            else:
                y0, y1 = bounds[:2]
                clock = read_line_midpoints(scans[stamp], window)[y0-window.row:y1-window.row]
                mask = read_case(geo, fire, bounds, scans[stamp].subpoint, clock)[0]["margin_02"]
            item = {"scan_utc": stamp.isoformat(), "bounds": bounds, "detector_window_2km": vars(window)}

            def record(ds: list[Decision], _refs: list[dict]) -> None:
                d, = ds
                scores, vza = conditional_scores(d, window, bounds, mask, include_rule_evidence=args.include_rule_evidence)
                actual = {"peak": int((scores["peak"] > peak).sum()),
                          "adaptive": int((scores["adaptive"] > adaptive).sum())}
                expected = {"peak": row["peak_alerts"], "adaptive": row["adaptive_alerts"]}
                if (vza.size != row["n_conditional_night_controls"] or actual["peak"] != expected["peak"]
                        or (args.detector_window_size is None and actual != expected)):
                    raise ValueError(f"Conditional support or locked alarm counts changed at {stamp}, {bounds}")
                item.update({"conditional_cells": int(vza.size), "vza_deg_min_max": [float(vza.min()), float(vza.max())],
                             "locked_alarms": actual, "original_small_window_locked_alarms": expected})
                samples.append((stamp.date().isoformat(), scores, vza))

            replay_result = replay(args.archive, Path(temp)/str(i), window, stamp, stamp+timedelta(minutes=1),
                                   point_paths=[], confidence="high", diagnostic=True, landcover=None, cloud_dir=None,
                                   history_days=10, score_observer=record, diurnal_cutoffs=(day, adaptive),
                                   diurnal_night_method="radiance_adaptive")
            item["replay_source_sha256"] = replay_result["source_sha256"]
            provenance.append(item)
    rates = (*RATES_PER_MILLION, 10_000) if args.include_rule_evidence else RATES_PER_MILLION
    subject = "All candidates" if args.include_rule_evidence else "Both candidates"
    report = {"admitted_as_formal_negatives": False, "reference": "C2 clear-land center mesh + expansion 0.2 + FY C13 proxy",
              "comparison_basis": f"{subject} and scoring windows use the same FY-4B control support",
              "detector_window_size": args.detector_window_size,
              "diurnal_profile_sha256": profile_hash, "entry_sha256": sha256(Path(__file__)),
              "input_sha256": {str(p): sha256(p) for p in
                               (args.controls_march10, args.controls_march21, args.comparison)},
              "locked_cutoffs": {"peak": peak, "adaptive": adaptive}, "windows": provenance,
              "vza_ge45": transfer(samples, high_angle=True, rates=rates),
              "all_conditional_night": transfer(samples, high_angle=False, rates=rates)}
    if args.include_rule_evidence:
        report["additional_score_formula_sha256"] = sha256(Path(__file__).with_name("rule.py"))
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
