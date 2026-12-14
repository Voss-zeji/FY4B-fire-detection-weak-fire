"""Scan-level weak-fire metrics at equal alert budgets, with paired UTC-day effects."""

from collections import Counter, defaultdict

import numpy as np

from module1.compare import one_cell_hits
from module1.observations import FULL_SIZE
from module1.rule import parse_utc
from . import evaluation, position, report


SUBSETS = ("faint", "low", "edge_weak")
DAILY = ("weak_exact", *(f"{name}_exact" for name in SUBSETS))
FACTORS = {
    **report.FACTORS,
    **{f"{name}_exact": f"{name}_reference" for name in SUBSETS},
    "weak_near": "weak_reference",
}


def _coordinates(cells):
    return np.column_stack(divmod(np.asarray(cells, dtype=np.int64), FULL_SIZE))


def scan(batch, labels, positions=None):
    """Evaluate one scan, with labels and optional positions keyed by scored cell code."""
    arms = set(batch[0]["methods"]) if batch else set()
    if "native" not in arms or any(row["methods"].keys() != arms for row in batch):
        raise ValueError("Incomplete scan or inconsistent comparison arms")
    centroids = None if positions is None else {int(k): value for k, value in positions.items()}
    result = evaluation.scan(batch, centroids)
    if len({row["counts"]["alerts"] for row in result["methods"].values()}) != 1:
        raise ValueError("Unequal scan alert budgets")

    labels = {int(k): value for k, value in labels.items()}
    subsets = {name: set() for name in SUBSETS}
    for cell in result["positive"]:
        label = labels[cell]
        frp = label["frp_mw"]
        if frp is not None and 0 < frp < 10:
            subsets["faint" if frp < 3 else "low"].add(cell)
            if label["cloud_edge"]:
                subsets["edge_weak"].add(cell)
    if (subsets["faint"] | subsets["low"]) != set(result["weak"]):
        raise ValueError("FRP labels disagree with scored weak-fire support")
    result.update({name: sorted(cells) for name, cells in subsets.items()})

    weak_xy = _coordinates(result["weak"])
    if centroids is not None:
        weak_centroids = {cell: centroids[cell] for cell in result["weak"]}
        coords = {cell: xy for row in batch for cell, xy in row["coord"].items()}
    for method in result["methods"].values():
        alarms = method["alarms"]
        alarm_set = set(alarms)
        near = one_cell_hits(weak_xy, _coordinates(alarms))
        counts = {k: int(v) for k, v in method["counts"].items()}
        for name, cells in subsets.items():
            counts[f"{name}_reference"] = len(cells)
            counts[f"{name}_exact"] = len(cells & alarm_set)
        counts["weak_near"] = near
        method["counts"] = counts
        method["weak_km"] = {} if centroids is None else position.match(
            weak_centroids, {cell: coords[cell] for cell in alarms})
        if centroids is not None and len(method["weak_km"]) != near:
            raise ValueError("Nonmaximal weak-fire assignment for centroid distances")
    return result


def summarize(scans, arm, control="native"):
    """Return flat counts, UTC-day contrasts and weak distances paired against native."""
    names = tuple(dict.fromkeys((arm, control, "native")))
    daily = defaultdict(lambda: {name: Counter() for name in names})
    distances = []
    for stamp, record in sorted(scans.items()):
        methods = record["methods"]
        date = parse_utc(stamp).date().isoformat()
        for name in names:
            daily[date][name].update(methods[name]["counts"])
        current, native = ({int(k): value for k, value in methods[name]["weak_km"].items()}
                           for name in (arm, "native"))
        distances.extend((current[cell], native[cell]) for cell in sorted(current.keys() & native.keys()))

    dates = sorted(daily)
    by_date = {name: [daily[date][name] for date in dates] for name in names}
    totals = {}
    for name, days in by_date.items():
        counts = Counter(dict.fromkeys(("alerts", "eligible", *FACTORS, *FACTORS.values()), 0))
        for day in days:
            counts.update(day)
        totals[name] = counts
    result = dict(arm=arm, control=control, scans=len(scans), days=len(dates), **totals[arm])
    result.update({f"control_{k}": v for k, v in totals[control].items()})

    subsets = ("positive", "weak", "modis", *SUBSETS)
    changes = report.turnover(scans, arm, control, subsets=subsets)
    result.update(replaced=changes["replaced"])
    result.update({f"{name}_{key}": changes[f"{name}_{key}"] for name in subsets for key in ("gained", "lost")})

    draws = report.weights(len(dates)) if dates else np.empty((0, 0), dtype=np.int64)
    terms = {arm: 1, control: -1} if arm != control else {}
    effects = report.effect(terms, by_date, draws, factors=FACTORS, leave_one_out=True)
    result.update({k: v.item() if isinstance(v, np.generic) else v for k, v in effects.items()})
    for date in dates:
        current, previous = (daily[date][name] for name in (arm, control))
        prefix = f"daily_{date}_"
        for metric in DAILY:
            den = FACTORS[metric]
            result.update({f"{prefix}{den}": current[den], f"{prefix}{metric}": current[metric],
                           f"{prefix}control_{metric}": previous[metric],
                           f"{prefix}{metric}_delta": current[metric] - previous[metric]})

    result["weak_matched"] = len(distances)
    for i, prefix in enumerate(("weak", "native_weak")):
        median, p90 = (np.quantile(np.asarray(distances)[:, i], [.5, .9]).tolist()
                       if distances else (None, None))
        result[f"{prefix}_median_km"] = median
        result[f"{prefix}_p90_km"] = p90
    return result
