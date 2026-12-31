"""Count registered reference associations against FHS at the same per-core budget."""

from collections import defaultdict
from itertools import product
from math import isfinite

import numpy as np

from module1.compare import one_cell_hits
from module1.daylight_calibration import codes
from module1.observations import FULL_SIZE


MARCH_PANELS = frozenset(f"{sensor}_{phase}" for sensor in ("S-NPP", "NOAA-20") for phase in ("day", "night"))
CEILINGS = ("weak_gain_ceiling", "weak_gain_keep_fhs_ceiling", "weak_gain_same_viirs_count_ceiling")


def core(c, a, flags):
    """Bind common-domain selections and reference cells to one registered core."""
    common = a["common"]
    if (not flags or any(name.casefold() == "fhs" for name in flags)
            or common.ndim != 2 or common.dtype != np.dtype(bool)):
        raise ValueError("Require a two-dimensional common mask and research methods only")
    k = int(a["fhs"].sum())
    window = c["window"]
    methods = {}
    for name, selected in {"fhs": a["fhs"], **flags}.items():
        if (selected.shape != common.shape or selected.dtype != common.dtype
                or np.any(selected & ~common) or int(selected.sum()) != k):
            raise ValueError(f"{c['name']}: {name} changed the common domain or FHS budget")
        methods[name] = set(codes(selected, window))
    return dict(name=c["name"], key=c["key"], scan_utc=c["scan_utc"], stage=c["stage"], methods=methods,
                common=set(codes(common, window)), viirs=set(codes(common & a["positive"], window)),
                modis=set(codes(common & a["modis"], window)),
                background=set(codes(common & a["background"], window)))


def _xy(cells):
    row, col = np.divmod(np.fromiter(cells, dtype=np.int64), FULL_SIZE)
    return np.column_stack((row, col))


def _paired(metric, current, official, supported=True):
    both = len(current & official)
    counts = (len(current), len(official), both, len(current) - both,
              len(official) - both, len(current) - len(official))
    suffixes = ("method", "fhs", "shared", "method_only", "fhs_only", "delta")
    return {f"{metric}_{suffix}": count if supported else None for suffix, count in zip(suffixes, counts, strict=True)}


def scan(batch, labels):
    """Count same-cell and one-cell associations after joining the registered cores of a scan."""
    if not batch:
        raise ValueError("Require at least one core")
    key, stamp, stage, methods = (batch[0][field] for field in ("key", "scan_utc", "stage", "methods"))
    if (len({r["name"] for r in batch}) != len(batch)
            or any((r["key"], r["scan_utc"], r["stage"]) != (key, stamp, stage)
                   or r["methods"].keys() != methods.keys() for r in batch)):
        raise ValueError("Different scan identities or method sets")
    common, viirs, modis, background = (
        set().union(*(r[field] for r in batch)) for field in ("common", "viirs", "modis", "background")
    )
    if len(common) != sum(len(r["common"]) for r in batch):
        raise ValueError("Overlapping common-domain cells")
    reference = {int(cell): label for cell, label in labels.items() if label["common"]}
    if reference.keys() != viirs:
        raise ValueError("FRP labels do not match the registered common-domain VIIRS cells")
    faint, low = set(), set()
    for cell, label in reference.items():
        power = label["frp_mw"]
        if power is None or not isfinite(power):
            continue
        if 0 < power < 3:
            faint.add(cell)
        elif 3 <= power < 10:
            low.add(cell)
    weak = faint | low
    weak_edge = {cell for cell in weak if reference[cell]["cloud_edge"]}
    support = dict(cores=len(batch), common_cells=len(common), alerts=0, positive_k_cores=0,
                   weak_reference=len(weak), faint_reference=len(faint), low_reference=len(low),
                   weak_edge_reference=len(weak_edge), viirs_reference=len(viirs), modis_reference=len(modis),
                   background_cells=len(background), weak_reference_at_zero_k=0, modis_reference_at_positive_k=0,
                   **dict.fromkeys(CEILINGS, 0))
    for row in batch:
        fhs = row["methods"]["fhs"]
        k = len(fhs)
        weak_here = weak & row["viirs"]
        fhs_weak = len(fhs & weak_here)
        fhs_viirs = len(fhs & row["viirs"])
        support["alerts"] += k
        support["positive_k_cores"] += int(k > 0)
        if k == 0:
            support["weak_reference_at_zero_k"] += len(weak_here)
        else:
            support["modis_reference_at_positive_k"] += len(row["modis"])
        support["weak_gain_ceiling"] += min(k, len(weak_here)) - fhs_weak
        support["weak_gain_keep_fhs_ceiling"] += min(k - fhs_viirs + fhs_weak, len(weak_here)) - fhs_weak
        support["weak_gain_same_viirs_count_ceiling"] += min(fhs_viirs, len(weak_here)) - fhs_weak
    selections = {arm: set().union(*(r["methods"][arm] for r in batch)) for arm in methods}
    official = selections.pop("fhs")
    subsets = dict(weak_exact=weak, faint_exact=faint, low_exact=low, weak_edge_exact=weak_edge,
                   viirs_exact=viirs, modis_exact=modis, background_alerts=background)
    weak_xy = _xy(weak)
    near_fhs = one_cell_hits(weak_xy, _xy(official))
    comparisons = {}
    for arm, selected in selections.items():
        counts = _paired("alerts", selected, official)
        for metric, cells in subsets.items():
            supported = metric != "modis_exact" or support["modis_reference_at_positive_k"] > 0
            counts.update(_paired(metric, cells & selected, cells & official, supported))
        near_method = one_cell_hits(weak_xy, _xy(selected))
        counts.update(weak_near_method=near_method, weak_near_fhs=near_fhs, weak_near_delta=near_method - near_fhs)
        comparisons[arm] = counts
    return dict(key=key, scan_utc=stamp, stage=stage, support=support, methods=comparisons)


def _total(rows):
    """Add scan or date counts while keeping results with no MODIS support missing."""
    result = {}
    for field in rows[0]:
        present = [row[field] for row in rows if row[field] is not None]
        result[field] = sum(present) if present else None
    return result


def _permutation(differences):
    """Enumerate UTC-day label exchanges with inclusive tails and integer statistics."""
    nonzero = [value for value in differences if value]
    permutations = 2 ** len(nonzero)
    observed = sum(nonzero)
    one_sided, two_sided = 0, 0
    for signs in product((-1, 1), repeat=len(nonzero)):
        contrast = sum(sign * value for sign, value in zip(signs, nonzero, strict=True))
        one_sided += contrast >= observed
        two_sided += abs(contrast) >= abs(observed)
    return one_sided / permutations, two_sided / permutations


def _holm(rows, field):
    previous = 0.0
    for rank, row in enumerate(sorted(rows, key=lambda r: r[field])):
        previous = max(previous, min(1.0, (len(rows) - rank) * row[field]))
        row[field + "_holm"] = previous


def tables(panels):
    """Build count, day, effect and leave-one-UTC-day-out tables for CSV export."""
    out = {table: [] for table in ("counts", "daily", "effects", "leave_one_out")}
    families = defaultdict(list)
    for panel, scans in sorted(panels.items()):
        groups = defaultdict(lambda: defaultdict(list))
        for stamp, record in sorted(scans.items()):
            stage = record["stage"]
            if panel != record["key"] or stamp != record["scan_utc"]:
                raise ValueError("Scan key does not match its registered identity")
            if ((panel in MARCH_PANELS and stage != "retrospective")
                    or (panel not in MARCH_PANELS and (panel not in ("season_day", "season_night")
                                                    or stage not in ("calibration", "development")))):
                raise ValueError("Only the registered retrospective and non-training seasonal stages are supported")
            groups[stage][stamp[:10]].append(record)
        for stage, dates in sorted(groups.items()):
            arm_sets = [record["methods"].keys() for rows in dates.values() for record in rows]
            if any(names != arm_sets[0] for names in arm_sets):
                raise ValueError("Method list changed within an evaluation stage")
            for arm in sorted(arm_sets[0]):
                group = dict(panel=panel, stage=stage, arm=arm, control="fhs")
                by_day = {}
                for date, rows in sorted(dates.items()):
                    support = _total([r["support"] for r in rows])
                    counts = _total([r["methods"][arm] for r in rows])
                    by_day[date] = dict(scans=len(rows), **support, **counts)
                    out["daily"].append(dict(group, date=date, **by_day[date]))
                totals = _total(list(by_day.values()))
                out["counts"].append(dict(group, dates=len(by_day), **totals))
                differences = [row["weak_exact_delta"] for row in by_day.values()]
                observed = sum(differences)
                omitted = [observed - value for value in differences] if len(differences) > 1 else []
                effect = dict(group, dates=len(by_day), weak_exact_delta=observed,
                              weak_exact_positive_days=sum(value > 0 for value in differences),
                              weak_exact_negative_days=sum(value < 0 for value in differences),
                              weak_exact_tied_days=differences.count(0),
                              weak_exact_leave_min=min(omitted, default=None),
                              weak_exact_leave_max=max(omitted, default=None),
                              p_one_sided=None, p_two_sided=None, p_one_sided_holm=None, p_two_sided_holm=None,
                              weak_positive_holm_0_05=None)
                for field in CEILINGS:
                    positive = sum(row[field] > 0 for row in by_day.values())
                    effect.update({field: totals[field], field + "_days": positive,
                                   field + "_p_min_one_sided": 2.0 ** -positive,
                                   field + "_p_min_two_sided": min(1.0, 2.0 ** (1 - positive))})
                for date, contrast in zip(by_day, omitted):
                    out["leave_one_out"].append(dict(group, excluded_date=date, weak_exact_delta=contrast))
                if panel in MARCH_PANELS:
                    effect["p_one_sided"], effect["p_two_sided"] = _permutation(differences)
                    families[arm].append(effect)
                out["effects"].append(effect)
    for family in families.values():
        if {row["panel"] for row in family} == MARCH_PANELS:
            for field in ("p_one_sided", "p_two_sided"):
                _holm(family, field)
            for row in family:
                row["weak_positive_holm_0_05"] = row["weak_exact_delta"] > 0 and row["p_two_sided_holm"] <= 0.05
    return out
