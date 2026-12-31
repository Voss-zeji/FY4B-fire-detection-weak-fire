"""Score per-core FHS budgets and native threshold alerts against pooled VIIRS references."""

from collections import Counter, defaultdict
from itertools import groupby

import numpy as np

from module1.compare import one_cell_hits
from module1.daylight_calibration import codes
from module1.observations import FULL_SIZE
from module1.shortlist import top


ARMS = ("matched", "auto", "fhs")


def _rates(counts):
    result = dict(counts)
    for arm in ARMS:
        hits = result.setdefault(arm + "_exact", 0)
        result[arm + "_recall"] = hits / counts["weak"] if counts["weak"] else None
    return result


def _summary(counts):
    result = _rates(counts)
    for arm in ARMS:
        if not counts["modis_ref"]:
            result[arm + "_modis"] = None
    result["auto_net_excess"] = counts["auto_alerts"] - counts["fhs_alerts"]
    return result


def _coordinates(cells):
    return np.column_stack(divmod(np.asarray(cells, dtype=np.int64), FULL_SIZE))


def evaluate(records):
    """Each scan owns each native cell once. cap and auto_excess are summed per core."""
    totals = {"day": Counter(), "night": Counter()}
    daily = defaultdict(Counter)
    strata = defaultdict(Counter)
    cases = []

    def scan_key(record):
        return record[0]["phase"], record[0]["scan_utc"]

    for (phase, stamp), scan in groupby(sorted(records, key=scan_key), key=scan_key):
        seen = set()
        references = []
        alarms = {arm: [] for arm in ARMS}
        counts = Counter()
        for c, a, score, cutoff in scan:
            native, common, fhs = a["native"], a["common"], a["fhs"]
            if score.shape != common.shape or not np.isfinite(score[native]).all() or np.isnan(cutoff):
                raise ValueError("Invalid native score or cutoff")
            if (common & ~native).any() or (fhs & ~common).any():
                raise ValueError("Invalid FHS support")
            window = c["window"]
            owned = codes(native, window)
            if not seen.isdisjoint(owned):
                raise ValueError("Overlapping native ownership in one scan")
            seen.update(owned)

            issued = native & (score >= cutoff)
            k = int(fhs.sum())
            ids = np.flatnonzero(common)
            flags = dict(matched=top(ids, score.flat[ids], k, common), auto=issued & common, fhs=fhs)
            positive = common & a["positive"]
            weak = positive & a["weak"]
            if not np.array_equal(weak, positive & (a["frp"] > 0) & (a["frp"] < 10)):
                raise ValueError("Weak reference and FRP disagree")
            faint = weak & (a["frp"] < 3)
            low = weak & (a["frp"] >= 3)
            edge = weak & a["edge"]
            background = common & a["background"]
            modis = common & a["modis"]
            n = int(weak.sum())
            auto = int(flags["auto"].sum())
            counts.update(cores=1, weak=n, eligible=int(common.sum()), background=int(background.sum()),
                          reference=int(positive.sum()), modis_ref=int(modis.sum()), cap=min(k, n),
                          faint_ref=int(faint.sum()), low_ref=int(low.sum()), edge_ref=int(edge.sum()),
                          zero_k_weak=0 if k else n, auto_native_alerts=int(issued.sum()),
                          auto_at_zero=0 if k else auto, auto_excess=max(0, auto - k))
            references.extend(codes(weak, window))
            subsets = dict(exact=weak, bg=background, modis=modis, all_exact=positive,
                           faint=faint, low=low, edge=edge)
            for arm, flag in flags.items():
                cells = codes(flag, window)
                alarms[arm].extend(cells)
                counts[arm + "_alerts"] += len(cells)
                for key, mask in subsets.items():
                    counts[arm + "_" + key] += int((flag & mask).sum())

            history = (a["temporal"][4:] > 0).sum(axis=0) >= 2
            groups = (("region", c["region"], weak), ("frp", "faint", faint), ("frp", "low", low),
                      ("cloud", "edge", edge), ("cloud", "interior", weak & ~edge),
                      ("history", ">=2", weak & history), ("history", "<2", weak & ~history))
            for dimension, group, subset in groups:
                row = strata[phase, dimension, group]
                row["weak"] += int(subset.sum())
                for arm, flag in flags.items():
                    row[arm + "_exact"] += int((flag & subset).sum())

            mismatch = weak & ((flags["matched"] != fhs) | (flags["auto"] != fhs))
            for i, j in np.argwhere(mismatch)[:max(0, 12 - len(cases))]:
                row, col = int(i + window["row"]), int(j + window["col"])
                cases.append(dict(phase=phase, scan_utc=stamp, region=c["region"], name=c["name"],
                                  row=row, col=col, cell=row * FULL_SIZE + col, frp=float(a["frp"][i, j]),
                                  score=float(score[i, j]), edge=bool(edge[i, j]),
                                  **{arm: bool(flag[i, j]) for arm, flag in flags.items()}))
        ref = _coordinates(references)
        for arm, cells in alarms.items():
            counts[arm + "_near"] = one_cell_hits(ref, _coordinates(cells))
        totals[phase].update(counts)
        daily[phase, stamp[:10]].update(counts)

    return dict(main={phase: _summary(counts) for phase, counts in totals.items() if counts},
                daily=[dict(phase=phase, date=date, **_summary(counts))
                       for (phase, date), counts in sorted(daily.items())],
                strata=[dict(phase=phase, dimension=dimension, group=group, **_rates(counts))
                        for (phase, dimension, group), counts in sorted(strata.items())],
                cases=cases)
