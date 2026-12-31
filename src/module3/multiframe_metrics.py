"""Stage 5 paired replay on an already restricted domain. No fitting or data loading."""

from collections import Counter, defaultdict

import numpy as np

from module1.compare import one_cell_hits
from . import subpixel_eval as ev

MODELS = ("residual", "subpixel", "diag_r24", "diag_r46_regime", "multiframe_causal",
          "multiframe_confirm", "SubpixelMSSTF", "msstf", "mtg_fta", "leap",
          "dcaf_paper", "dcaf_cal_causal", "asfwda", "guard_net")
TARGET = "multiframe_causal"
BASELINES = ("residual", "subpixel", "diag_r24", "diag_r46_regime", "msstf", "mtg_fta",
             "dcaf_paper", "leap", "asfwda", "guard_net")
AUDIT = ("residual", "subpixel", "diag_r46_regime", TARGET, "msstf", "mtg_fta", "dcaf_paper",
         "leap", "asfwda", "guard_net")
LOOKBACK = ((0, 450), (1, 450), (1, 1800), (1, 3600), (1, 43200), (1, 86400))
SCHEMES = ("fixed", "global", "per_window")


def _ratio(x, y):
    return x / y if y else None


def _difference(x, y):
    return x - y if x is not None and y is not None else None


def _selections(a, pos, bounds):
    parent = a["residual_mask"][pos]
    budget = int(parent.sum())
    for m in MODELS:
        fixed = a[m+"_mask"][pos]
        if fixed.dtype != bool:
            raise ValueError("Non-boolean mask: "+m)
        yield m, "fixed", fixed
        scores = a[m][pos]
        yield m, "global", ev.top(scores, budget)
        selected = np.zeros_like(parent)
        for l, r in zip(bounds[:-1], bounds[1:]):
            selected[l:r] = ev.top(scores[l:r], int(parent[l:r].sum()))
        if selected.sum() != budget:
            raise ValueError("Window budget mismatch")
        yield m, "per_window", selected


def _audit(rows, dataset, model, phase, alerts, a):
    y = a["y"][alerts]
    tp = int((y > 0).sum())
    broad = a["broad"][alerts]
    for group in (phase, "pooled"):
        for stratum, mask in (("unknown", y < 0), ("bg", y == 0)):
            counts = rows[dataset, model, group, stratum]
            counts.update(total=int(mask.sum()), alerts=len(alerts), tp=tp)
            for j, n in enumerate(broad[mask].sum(axis=0)):
                counts[j] += int(n)


def _audit_rows(rows, strict):
    for (dataset, model, phase, stratum), counts in rows.items():
        recall = strict[model, "fixed", phase]["all_recall"]
        for j, (radius, seconds) in enumerate(LOOKBACK):
            hit = sum(rows[dataset, model, phase, s][j] for s in ("unknown", "bg"))
            precision = _ratio(counts["tp"]+hit, counts["alerts"])
            proxy = None
            if recall is not None and precision is not None:
                proxy = 2*precision*recall/(precision+recall) if precision+recall else 0.
            yield dict(dataset=dataset, model=model, scheme="fixed", phase=phase, stratum=stratum,
                       radius=radius, seconds=seconds, total=counts["total"], confirmed=counts[j],
                       rate=_ratio(counts[j], counts["total"]), unconfirmed=counts["total"]-counts[j],
                       alerts=counts["alerts"], strict_tp=counts["tp"], strict_recall=recall,
                       proxy_precision=precision, proxy_f1=proxy)


def _samples(daily, dates, weights, terra):
    keys = list(next(iter(daily.values())))
    matrix = np.array([[daily.get(day, {}).get(k, 0) for k in keys] for day in dates])
    counts = dict(zip(keys, (weights @ matrix).T))
    def ratio(x, y):
        return x / np.where(y, y, np.nan)
    if terra:
        tp, n, alerts = (counts[k] for k in ("tp", "ref", "alerts"))
        return dict(tp=tp, alerts=alerts, precision=ratio(tp, alerts), recall=ratio(tp, n),
                    f1=ratio(2*tp, np.where(n, n+alerts, 0)))
    fp = counts["bg"] + counts["unknown"]
    result = {k:counts[k] for k in ("alerts", "bg", "unknown", "iso_1cell")}
    for g in (*ev.f1.GROUPS, "iso"):
        n, h = counts[g+"_ref"], counts[g+"_tp"]
        result[g+"_tp"] = h
        result[g+"_recall"] = ratio(h, n)
        result[g+"_f1"] = ratio(2*h, np.where(n, n+h+fp, 0))
    result["all_precision"] = ratio(counts["all_tp"], counts["alerts"])
    result["iso_1cell_recall"] = ratio(counts["iso_1cell"], counts["iso_ref"])
    result["joint"] = sum(w*result[g+"_f1"] for g,w in ev.f1.WEIGHTS.items())
    return result


def _intervals(dataset, layer, scheme, radius, observed, daily, dates, weights):
    terra = layer.startswith("terra")
    def draws(model):
        values = {p:_samples(d, dates, weights, terra) for p,d in daily[model].items()}
        if not terra:
            values["macro"] = {
                k:(values["day"][k]+v)/2 if k.endswith(("_f1", "_recall", "_precision")) or k=="joint"
                else values["pooled"][k] for k,v in values["night"].items()}
        return values
    target = draws(TARGET)
    for base in BASELINES:
        for phase, samples in draws(base).items():
            for metric, v in samples.items():
                diff = target[phase][metric]-v
                valid = diff[np.isfinite(diff)]
                lo, hi = np.quantile(valid, [.025,.975]) if len(valid) else (None, None)
                delta = _difference(observed[TARGET, phase][metric], observed[base, phase][metric])
                yield dict(dataset=dataset, layer=layer, model=TARGET, baseline=base, scheme=scheme,
                           phase=phase, radius=radius, metric=metric, dates=len(dates),
                           valid=len(valid), delta=delta, low=lo, high=hi)


def evaluate(dataset, cases, a):
    """Rank once per phase and scheme. UTC-date draws keep both phases and models paired."""
    tables = {k:[] for k in ("comparison", "intervals", "spatial_439", "multisensor_audit",
                              "modis_terra_night")}
    terra = dataset == "final_night_modis_terra"
    phases = ("night",) if terra else ev.PHASES
    window = a["window"]
    if (not cases or not len(window) or window.min()<0 or window.max()>=len(cases)
            or np.any(window[1:] < window[:-1]) or any(c["phase"] not in phases for c in cases)):
        raise ValueError("Invalid window index or phase")
    dates = sorted({c["scan_utc"][:10] for c in cases})
    weights = np.random.default_rng(19).multinomial(len(dates), np.full(len(dates),1/len(dates)), 10000)
    layers = (("terra30",0), ("terra30",1), ("terra80",0), ("terra80",1)) if terra else (
        ("viirs_strict",0), ("multisensor_sync",0))
    daily = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(Counter))))
    audit = defaultdict(Counter)
    for phase in phases:
        ids = np.flatnonzero([c["phase"] == phase for c in cases])
        pos = np.flatnonzero(np.array([c["phase"] == phase for c in cases])[window])
        bounds = np.searchsorted(window[pos], np.append(ids, len(cases)))
        xy = np.column_stack((a["row"][pos], a["col"][pos]))
        stamps, scans = np.unique([cases[i]["scan_utc"] for i in ids], return_inverse=True)
        scan = np.repeat(scans, np.diff(bounds))
        labels = {}
        for layer, radius in layers:
            if layer in labels:
                continue
            if terra:
                labels[layer] = a[layer][pos], None
            else:
                prefix = "sync_" if layer == "multisensor_sync" else ""
                labels[layer] = a[prefix+"y"][pos], a[prefix+"iso"][pos]
        if not terra:
            strict, sync = labels["viirs_strict"][0], labels["multisensor_sync"][0]
            if ((strict > 0) & (sync <= 0)).any():
                raise ValueError("Union dropped strict references")
            added = (strict <= 0) & (sync > 0)
        for m, scheme, flags in _selections(a, pos, bounds):
            if (not terra and scheme=="fixed" and m in AUDIT
                    and dataset in ("march2024","native2026","final_blind")):
                _audit(audit, dataset, m, phase, pos[flags], a)
            for layer, radius in layers:
                y, iso = labels[layer]
                d = daily[layer, radius, scheme][m][phase]
                if terra:
                    refs, alarms = np.flatnonzero(y), np.flatnonzero(flags)
                    for j, stamp in enumerate(stamps):
                        ref, alarm = refs[scan[refs]==j], alarms[scan[alarms]==j]
                        hit = one_cell_hits(xy[ref], xy[alarm]) if radius else int(flags[ref].sum())
                        d[stamp[:10]].update(ref=len(ref), alerts=len(alarm), tp=hit)
                else:
                    near = ev.near_hits(xy, scan, iso, flags)
                    for i, l, r in zip(ids, bounds[:-1], bounds[1:], strict=True):
                        counts = ev.point.measure(y[l:r], iso[l:r], flags[l:r])
                        counts.update(windows=1, iso_1cell=int(near[l:r].sum()),
                                      added_ref=int(added[l:r].sum()),
                                      added_tp=int((added[l:r] & flags[l:r]).sum()))
                        d[cases[i]["scan_utc"][:10]].update(counts)
                    if not d:
                        d[dates[0]].update(ev.point.measure(y, iso, flags), windows=0,
                                           iso_1cell=0, added_ref=0, added_tp=0)
                    for day, counts in d.items():
                        daily[layer, radius, scheme][m]["pooled"][day].update(counts)

    strict_rows = {}
    for layer, radius in layers:
        for scheme in SCHEMES:
            observed = {}
            group = daily[layer, radius, scheme]
            for m in MODELS:
                key = dict(dataset=dataset, layer=layer, model=m, scheme=scheme)
                totals = {}
                for phase in phases:
                    counts = Counter()
                    for row in group[m][phase].values():
                        counts.update(row)
                    totals[phase] = counts
                if terra:
                    h, n, k = counts["tp"], counts["ref"], counts["alerts"]
                    entry = dict(**key, phase="night", radius=radius, **counts,
                                 precision=_ratio(h,k), recall=_ratio(h,n), f1=2*h/(k+n) if n else None)
                    observed[m, "night"] = entry
                    tables["modis_terra_night"].append(entry)
                    continue
                for phase, row in ev.summarize(totals).items():
                    if layer=="viirs_strict":
                        strict_rows[m, scheme, phase] = row
                    ref = strict_rows[m, scheme, phase]
                    entry = dict(**key, phase=phase, **row,
                                 delta_precision=_difference(row["all_precision"],ref["all_precision"]),
                                 delta_f1=_difference(row["all_f1"],ref["all_f1"]))
                    observed[m, phase] = entry
                    tables["comparison"].append(entry)
                    if dataset=="spatial2024" and phase=="night" and layer=="viirs_strict":
                        tables["spatial_439"].append(entry)
            tables["intervals"].extend(_intervals(dataset, layer, scheme, radius, observed,
                                                   group, dates, weights))
    tables["multisensor_audit"].extend(_audit_rows(audit, strict_rows))
    return tables
