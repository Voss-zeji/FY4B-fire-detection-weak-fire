"""Score matched native-grid alerts on the registered historical windows."""

from collections import Counter, defaultdict

import numpy as np

from module1 import consensus, shortlist
from module1.compare import one_cell_hits
from module1.rule import parse_utc
from module2.ranking_replay import read
from . import dense_evaluation, evaluation, protocol, report, target_cloud, target_metrics, weak_guard


ARMS = (
    "previous", "heat", "full35", "full65", "legacy", "point", "joint", "joint_raw",
    "joint_cubic", "joint_parent", "joint_guide", "image", "focal", "single", "context",
    "ensemble", "selected",
)
PAIRS = (
    ("joint", "joint_cubic"), ("joint", "joint_parent"), ("joint", "joint_guide"),
    ("joint", "image"), ("joint", "point"), ("selected", "previous"), ("selected", "full65"),
    ("full65", "full35"), ("joint", "full65"), ("joint", "previous"),
    ("point", "focal"), ("context", "single"), ("focal", "context"),
)
COUNTS = (
    "cores", "valid_cores", "k_positive", "eligible", "alerts", "uncertain",
    "weak_zero_budget", "full_weak_upper", "pool_weak_upper",
    *dict.fromkeys((*target_metrics.FACTORS.values(), *target_metrics.FACTORS)),
)


def score_batch(c, a, budget, flags):
    """Check the full per-core quota and reproduce the six-source native control."""
    if budget not in ("released", "fhs"):
        raise ValueError("Unknown alert budget")
    domain = a["native" if budget == "released" else "common"]
    original = a[budget]
    if (domain.ndim != 2 or domain.dtype != bool or original.shape != domain.shape
            or original.dtype != bool or (original & ~domain).any()):
        raise ValueError("Invalid scoring support or original quota")
    k = int(original.sum())
    if "native" not in flags or budget not in flags or not np.array_equal(flags[budget], original):
        raise ValueError("Missing native control or changed budget positions")
    for arm, mask in flags.items():
        if mask.shape != domain.shape or mask.dtype != bool or int(mask.sum()) != k or (mask & ~domain).any():
            raise ValueError(f"Invalid support or unequal per-core K for {arm}")
    if any(name not in a for name in consensus.SOURCES):
        raise ValueError("Missing native rank maps")
    b = protocol.proposal(a, domain, k)
    ids = b.ids[b.pool]
    if not np.array_equal(flags["native"], shortlist.top(ids, b.base[b.pool], k, domain)):
        raise ValueError("Changed six-source native positions")

    view = dict(a)
    blank = np.zeros_like(domain)
    for name in ("high", "modis", "close_time"):
        view.setdefault(name, blank)
    if "frp" in view:
        power = view["frp"]
        weak = (power > 0) & (power < 10)
        if "weak" in view and np.any((weak != view["weak"]) & domain & view["positive"]):
            raise ValueError("Inconsistent weak-fire masks")
        view["weak"] = weak
    if ("lat" in a) != ("lon" in a):
        raise ValueError("Incomplete geographic coordinates")
    if "lat" not in a:
        view["lat"] = view["lon"] = blank
    row = dense_evaluation.measure(c, view, budget, None, domain, ids, flags)
    if "lat" not in a:
        row["coord"].clear()
    if "modis" not in a:
        for method in row["methods"].values():
            del method["counts"]["modis_reference"]
    return row


def _transfer_scan(batch):
    row = evaluation.scan(batch, None)
    weak = set(row["weak"])
    edge = {cell for core in batch for cell in core["truth"]["edge"]} & weak
    row["edge_weak"] = sorted(edge)
    weak_xy = target_metrics._coordinates(row["weak"])
    has_modis = all("modis_reference" in core["methods"]["native"]["counts"] for core in batch)
    for method in row["methods"].values():
        alarms = method["alarms"]
        near = one_cell_hits(weak_xy, target_metrics._coordinates(alarms))
        method["counts"].update(weak_near=near, edge_weak_reference=len(edge),
                                edge_weak_exact=len(edge.intersection(alarms)))
        if not has_modis:
            for field in ("modis_reference", "modis_exact", "modis_one_cell"):
                method["counts"].pop(field, None)
        method["weak_km"] = {}
    return row


def align(root, cohort, groups):
    """Score each scan, preserving the historical truth and locked control positions."""
    historical = cohort in ("season", "march")
    if not historical and cohort != "transfer":
        raise ValueError(f"Unknown point-study cohort: {cohort}")
    if historical:
        prior = target_cloud.load(root, cohort)
        _, labels = weak_guard.original(root, cohort)
        data = root.parent / "module3/data"
        position_file = "positions.json" if cohort == "march" else "seasonal_positions.json"
        positions = read(data / position_file)["panels"]
    panels = {}
    for (key, budget), scans in groups.items():
        rows = {}
        for stamp, batch in scans.items():
            if not batch or len({r["stage"] for r in batch}) != 1:
                raise ValueError(f"Inconsistent stage within scan {key} {stamp}")
            arms = batch[0]["methods"].keys()
            if {"native", budget} - arms or any(r["methods"].keys() != arms for r in batch):
                raise ValueError(f"Inconsistent methods within scan {key} {stamp}")
            if historical:
                refs_xy = positions[key][stamp] if key.endswith("_day") else None
                row = target_metrics.scan(batch, labels[key][stamp], refs_xy)
                old = prior[key][budget][stamp]
                if any(v != old.get(name) for name, v in row.items() if name != "methods"):
                    raise ValueError(f"Changed registered references for {key} {budget} {stamp}")
                for arm in ("native", budget):
                    current = row["methods"][arm]
                    control = old["methods"][arm]
                    if (current["alarms"] != control["alarms"]
                            or any(v != current["counts"].get(m) for m, v in control["counts"].items()
                                   if m in current["counts"])):
                        raise ValueError(f"Changed registered {arm} control for {key} {budget} {stamp}")
                previous = old["methods"]["native" if key.endswith("_day") else "edge_cubic"]
                if "previous" in arms and previous["alarms"] != row["methods"]["previous"]["alarms"]:
                    raise ValueError(f"Changed previous positions for {key} {budget} {stamp}")
                row["methods"]["previous"] = dict(previous, **{
                    kind: {int(cell): km for cell, km in previous[kind].items()} for kind in ("km", "weak_km")
                })
            else:
                row = _transfer_scan(batch)
            if len({m["counts"]["alerts"] for m in row["methods"].values()}) != 1:
                raise ValueError(f"Unequal scan alert budgets for {key} {budget} {stamp}")
            rows[stamp] = row
        panels.setdefault(key, {})[budget] = rows
    return panels


def _groups(panels):
    groups = defaultdict(dict)
    cross_year = defaultdict(dict)
    for panel, budgets in panels.items():
        for budget, scans in budgets.items():
            for stamp, row in scans.items():
                date = parse_utc(stamp).date().isoformat()
                stage = row["stage"]
                record = (date, panel, stamp)
                groups[panel, budget, stage][record] = row
                role = stage.rsplit("_", 1)[-1]
                if role in ("train", "calibration"):
                    continue
                phase = panel.rsplit("_", 1)[-1]
                if panel.startswith("year2026_"):
                    groups[f"transfer_{phase}", budget, "combined"][record] = row
                if not (date.startswith("2024") and role == "development"):
                    cross_year[f"cross_year_{phase}", budget, "combined"][record] = row
    for key, scans in cross_year.items():
        if len({date[:4] for date, _, _ in scans}) > 1:
            groups[key] = scans
    return groups


def _summarize(out, tag, scans):
    available = set.intersection(*(set(r["methods"]) for r in scans.values()))
    budget = tag["budget"]
    arms = [name for name in ("native", budget, *ARMS) if name in available]
    contrasts = [(a, b) for a in ARMS for b in ("native", "fhs")]
    pairs = [(a, b) for a, b in (("native", "fhs"), *contrasts, *PAIRS) if a in available and b in available]
    fields = tuple(f for f in COUNTS if all(f in r["methods"]["native"]["counts"] for r in scans.values()))
    factors = {metric: den for metric, den in target_metrics.FACTORS.items() if metric in fields and den in fields}
    dates = sorted({date for date, _, _ in scans})
    by_date = {arm: {date: Counter() for date in dates} for arm in arms}
    for (date, _, _), row in scans.items():
        for arm in arms:
            by_date[arm][date].update(row["methods"][arm]["counts"])
    for arm, daily in by_date.items():
        total = Counter()
        for date, block in daily.items():
            total.update(block)
            out["daily"].append(dict(tag, date=date, arm=arm, **{f: block[f] for f in fields}))
        if total["exact"] + total["background_alerts"] + total["uncertain"] != total["alerts"]:
            raise ValueError("Alert classes do not reconcile")
        rates = {m + "_pct": 100 * total[m] / total[den] if total[den] else None for m, den in factors.items()}
        out["counts"].append(dict(tag, arm=arm, scans=len(scans), days=len(dates),
                                  **{f: total[f] for f in fields}, **rates))
    draws = report.weights(len(dates))
    daily_totals = {arm: list(daily.values()) for arm, daily in by_date.items()}
    subsets = ("positive", "weak", *(s for s in target_metrics.SUBSETS if s + "_reference" in fields))
    for arm, control in pairs:
        effects = report.effect({arm: 1, control: -1}, daily_totals, draws, factors=factors,
                                leave_one_out=True)
        changes = report.turnover(scans, arm, control, subsets=subsets)
        out["effects"].append(dict(tag, arm=arm, control=control, scans=len(scans), days=len(dates),
                                   **effects, **changes))
    if tag["panel"].endswith("_day") and tag["stage"] != "combined":
        loc = {
            parse_utc(stamp).isoformat(): dict(row, methods={
                arm: dict(row["methods"][arm], km=row["methods"][arm]["weak_km"]) for arm in arms
            })
            for (_, _, stamp), row in scans.items()
        }
        designs = {f"{arm}_vs_{control}": (control, arm) for arm, control in pairs}
        for row in report.locations(tag["panel"], budget, loc, dates, draws, designs=designs):
            out["locations"].append(dict(row, stage=tag["stage"]))


def tables(panels):
    """Return CSV rows for registered groups and matched non-training cross-year totals."""
    result = {name: [] for name in ("counts", "effects", "daily", "locations")}
    for (panel, budget, stage), scans in sorted(_groups(panels).items()):
        _summarize(result, dict(panel=panel, budget=budget, stage=stage), scans)
    return result
