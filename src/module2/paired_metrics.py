"""Pool comparable native fire decisions and resample whole UTC dates."""

from datetime import datetime, timezone

import numpy as np

from module1.context_detector import counts


STRATA = ("weak", "high", "edge", "close_time", "modis")
RATES = {
    "alert_rate": ("alerts", "eligible"),
    "background_rate": ("background_alerts", "background"),
    "exact_recall": ("exact", "reference"),
    "one_cell_recall": ("one_cell", "reference"),
    "cluster_recall": ("detected_clusters", "clusters"),
    **{f"{key}_recall": (f"{key}_exact", f"{key}_reference") for key in STRATA},
}
BOOTSTRAP_DRAWS = 2000


def equal_alerts(score, comparison, valid):
    """Rank without labels at the comparator's count. Resolve tied scores by row then column."""
    if (valid.dtype != np.bool_ or comparison.dtype != np.bool_
            or score.ndim != 2 or comparison.shape != score.shape or valid.shape != score.shape):
        raise ValueError("Need scores and two aligned masks")
    target = int((comparison & valid).sum())
    locations = np.flatnonzero(valid & np.isfinite(score))
    if target > len(locations):
        return None
    selected = np.zeros_like(valid)
    if target:
        order = np.argsort(-score.ravel()[locations].astype(float), kind="stable")
        selected.flat[locations[order[:target]]] = True
    return selected


def measure(
    flags: dict[str, np.ndarray], a: dict[str, np.ndarray], valid: np.ndarray | None = None
) -> dict[str, dict[str, int]]:
    """Apply one support mask to every method and to every reference stratum."""
    eligible = a["eligible"]

    def checked(mask, name):
        mask = np.asarray(mask)
        if mask.dtype != np.bool_ or mask.ndim != 2 or mask.shape != eligible.shape:
            raise ValueError(f"{name} must be a boolean mask with shape {eligible.shape}")
        return mask

    eligible = checked(eligible, "eligible")
    support = eligible if valid is None else eligible & checked(valid, "valid")
    positive = checked(a["positive"], "positive")
    background = checked(a["background"], "background")
    strata = {name: support & checked(a[name], name) for name in STRATA}
    for name in ("weak", "high", "edge", "close_time"):
        strata[name] &= positive
    for name, reference in {"positive": support & positive, **strata}.items():
        if np.any(reference & background):
            raise ValueError(f"{name} reference overlaps background on common support")

    results = {}
    for method, alarm in flags.items():
        active = checked(alarm, method) & support
        row = counts(active, a, support)
        for name, reference in strata.items():
            row[f"{name}_reference"] = int(reference.sum())
            row[f"{name}_exact"] = int((active & reference).sum())
        results[method] = row
    return results


def _promotion(candidate, baseline):
    if not candidate["reference"] or not candidate["background"] or not baseline["exact"]:
        return {"status": "not_estimable", "relative_exact_lift": None, "checks": None}
    checks = {
        "background_at_most_0_1_percent": candidate["background_alerts"] * 1000 <= candidate["background"],
        "relative_exact_lift_at_least_10_percent": candidate["exact"] * 10 >= baseline["exact"] * 11,
        "one_cell_no_decrease": candidate["one_cell"] >= baseline["one_cell"],
    }
    return {
        "status": "pass" if all(checks.values()) else "fail",
        "relative_exact_lift": (candidate["exact"] - baseline["exact"]) / baseline["exact"],
        "checks": checks,
    }


def _utc_date(stamp):
    time = datetime.fromisoformat(stamp)
    return (time.astimezone(timezone.utc) if time.tzinfo else time).date()


def summarize(records: list[dict], candidate="candidate", baseline="baseline", seed=0) -> dict:
    """Pool scan counts and estimate candidate-minus-comparator rate differences."""
    summary = {
        "n_scans": len(records), "n_dates": 0, "methods": {}, "paired_differences": {},
        "promotion": {"status": "not_estimable", "relative_exact_lift": None, "checks": None},
        "bootstrap": {"unit": "UTC date", "confidence": 0.95, "draws": BOOTSTRAP_DRAWS, "seed": seed},
        "comparison": "Operating-point comparison with observed alert rates",
    }
    if not records:
        return summary

    names = tuple(records[0]["methods"])
    if candidate == baseline or not {candidate, baseline}.issubset(names):
        raise ValueError("Distinct candidate and baseline methods are required")
    keys = tuple(records[0]["methods"][candidate])
    index = {key: i for i, key in enumerate(keys)}
    dates = {}
    for record in records:
        methods = record["methods"]
        if set(methods) != set(names) or any(set(row) != set(keys) for row in methods.values()):
            raise ValueError("Scans must have the same methods and count fields")
        for _, denominator in RATES.values():
            if any(methods[name][denominator] != methods[candidate][denominator] for name in names):
                raise ValueError(f"Methods must have a common {denominator} denominator")
        date = _utc_date(record["scan_utc"])
        counts_by_method = np.array([[methods[name][key] for key in keys] for name in names], dtype=np.int64)
        if date not in dates:
            dates[date] = counts_by_method
        else:
            dates[date] += counts_by_method

    daily = np.stack([dates[date] for date in sorted(dates)])
    summary["n_dates"] = len(daily)
    for name, totals in zip(names, daily.sum(axis=0).tolist()):
        row = dict(zip(keys, totals))
        row.update({key: row[num] / row[denom] if row[denom] else None
                    for key, (num, denom) in RATES.items()})
        summary["methods"][name] = row
    current = summary["methods"][candidate]
    summary["promotion"] = _promotion(current, summary["methods"][baseline])
    if len(daily) > 1:
        # Multinomial date weights reproduce resampling whole dates with replacement.
        weights = np.random.default_rng(seed).multinomial(
            len(daily), np.full(len(daily), 1 / len(daily)), size=BOOTSTRAP_DRAWS)
        pooled = np.tensordot(weights, daily, axes=1)
    for name in names:
        if name == candidate:
            continue
        other = summary["methods"][name]
        comparison = {
            "equal_observed_alert_counts": current["alerts"] == other["alerts"],
            "equal_observed_background_alert_counts": current["background_alerts"] == other["background_alerts"],
            "rates": {},
        }
        for rate, (num, denom) in RATES.items():
            estimate = current[rate] - other[rate] if current[rate] is not None else None
            interval = None
            valid_draws = 0
            reason = "zero_denominator" if estimate is None else "single_date"
            if estimate is not None and len(daily) > 1:
                denominators = pooled[:, names.index(candidate), index[denom]]
                hits = pooled[:, names.index(candidate), index[num]] - pooled[:, names.index(name), index[num]]
                supported = denominators > 0
                valid_draws = int(supported.sum())
                if valid_draws:
                    interval = np.quantile(hits[supported] / denominators[supported], [0.025, 0.975]).tolist()
                    reason = None
                else:
                    reason = "zero_bootstrap_support"
            comparison["rates"][rate] = {
                "estimate": estimate, "ci95": interval, "valid_draws": valid_draws, "reason": reason,
            }
        summary["paired_differences"][name] = comparison
    return summary
