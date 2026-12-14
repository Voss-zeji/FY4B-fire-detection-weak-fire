"""Measure fixed native and equal-K alerts. Label-informed upper bounds never feed the detector."""

import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
from itertools import combinations_with_replacement
from math import factorial
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow
import torch

from module1 import consensus, operating_audit, reliability, spectral_change
from module1.daylight_calibration import codes
from module1.native_validation import save
from module1.observations import FULL_SIZE
from module1.viirs_clear_support import sha256
from . import night_benchmark, paired_metrics, ranking_replay as replay, temporal_benchmark


DEPTHS = (1, 2, 4, 8)
RANKS = (*consensus.METHODS, *reliability.METHODS)


@lru_cache(maxsize=2)
def date_weights(n):
    """Enumerate unordered date multisets with the multiplicity of their ordered resamples."""
    if not 1 <= n <= 10:
        raise ValueError("Exact enumeration is scoped to the ten-date retrospective panels")
    combinations = np.array(list(combinations_with_replacement(range(n), n)), dtype=np.int8)
    counts = np.column_stack([(combinations == i).sum(1) for i in range(n)])
    facts = np.array([factorial(k) for k in range(n+1)], dtype=np.int64)
    multiplicity = factorial(n) // facts[counts].prod(axis=1)
    if int(multiplicity.sum()) != n**n:
        raise ValueError("Incomplete date distribution")
    return counts, multiplicity


def date_interval(reference, difference):
    """Exact inverse empirical CDF and the existing seeded simulation, always on the same dates."""
    n = len(reference)
    data = np.column_stack((reference, difference)).astype(np.int64)
    if np.any(data[:, 0] < np.abs(data[:, 1])) or not data[:, 0].sum():
        raise ValueError("Invalid daily support")
    counts, mass = date_weights(n)
    d, delta = (counts @ data).T
    valid = d > 0
    values, weights = delta[valid]/d[valid], mass[valid]
    order = np.argsort(values)
    cdf = weights[order].cumsum()
    total = int(cdf[-1])
    def quantile(k):
        index = np.searchsorted(cdf, (k*total+39)//40)
        return float(values[order[index]])
    draws = np.random.default_rng(0).multinomial(n, np.full(n,1/n), size=paired_metrics.BOOTSTRAP_DRAWS)
    ds, change = (draws @ data).T
    simulated = change[ds>0]/ds[ds>0]
    return dict(estimate=float(data[:,1].sum()/data[:,0].sum()), dates=n, count_vectors=len(mass),
                ordered_draws=n**n, supported_draws=total, zero_mass=int(weights[values==0].sum())/total,
                nonpositive_mass=int(weights[values<=0].sum())/total, exact_ci95=[quantile(1), quantile(39)],
                simulated_ci95=np.quantile(simulated, [.025,.975]).tolist(),
                simulated_valid=len(simulated), simulated_zero=int((simulated==0).sum()))


def core_pools(a, maps, domain, k, window):
    """Only score order and the requested quota enter each source's proposal list."""
    ids = np.flatnonzero(domain)
    if not 0 <= k <= len(ids):
        raise ValueError("Impossible core budget")
    pools = {depth:set() for depth in DEPTHS}
    if k:
        for name in consensus.SOURCES:
            values = maps[name].ravel()[ids]
            if not np.isfinite(values).all():
                raise ValueError("Missing eligible score")
            ordered = ids[np.argsort(-values.astype(float), kind="stable")[:k*max(DEPTHS)]]
            y, x = divmod(ordered, domain.shape[1])
            cells = ((y+window["row"])*FULL_SIZE+x+window["col"]).tolist()
            for depth in DEPTHS:
                pools[depth].update(cells[:depth*k])
    extras = Counter()
    if k:
        for name in ("trimmed", "calibrated"):
            chosen = ids[np.argsort(-maps[name].ravel()[ids], kind="stable")[:k]]
            y, x = divmod(chosen, domain.shape[1])
            selected = set(((y+window["row"])*FULL_SIZE+x+window["col"]).tolist())
            extras[name+"_outside_k1"] = len(selected - pools[1])
    return dict(k=k, pools=pools, extras=extras, truth=set(codes(domain & a["positive"], window)),
                weak=set(codes(domain & a["positive"] & a["weak"], window)),
                background=set(codes(domain & a["background"], window)))


def near_bound(cores, depth):
    """Maximize cross-core matches in one scan with one unit per candidate and reference."""
    refs = set().union(*(c["truth"] for c in cores))
    budget = sum(c["k"] for c in cores)
    if not refs or not budget:
        return 0
    source, sink = 0, 1
    nodes = {code:i for i,code in enumerate(sorted(refs), 2+len(cores))}
    edges = [(node,sink,1) for node in nodes.values()]
    next_node = len(nodes)+len(cores)+2
    for i, core in enumerate(cores, 2):
        if not core["k"]:
            continue
        edges.append((source, i, core["k"]))
        for cell in core["pools"][depth]:
            y, x = divmod(cell, FULL_SIZE)
            adjacent = [nodes[row*FULL_SIZE+col] for row in range(max(0,y-1), min(FULL_SIZE,y+2))
                        for col in range(max(0,x-1), min(FULL_SIZE,x+2)) if row*FULL_SIZE+col in nodes]
            if adjacent:
                edges.append((i,next_node,1))
                edges.extend((next_node,node,1) for node in adjacent)
                next_node += 1
    rows, cols, capacities = zip(*edges)
    graph = csr_matrix((capacities,(rows,cols)), shape=(next_node,next_node), dtype=np.int32)
    return int(maximum_flow(graph, source, sink).flow_value)


def capacity(scans, measurements, comparator):
    """Report separate best cases. No one subset is claimed to attain all bounds."""
    daily = defaultdict(Counter)
    for stamp, cores in scans.items():
        dest = daily[paired_metrics._utc_date(stamp).isoformat()]
        if len(set().union(*(c["truth"] for c in cores))) != sum(len(c["truth"]) for c in cores):
            raise ValueError("Overlapping core references")
        largest = [c["pools"][max(DEPTHS)] for c in cores]
        if len(set().union(*largest)) != sum(map(len, largest)):
            raise ValueError("Overlapping candidate ownership")
        for core in cores:
            k = core["k"]
            dest.update(core["extras"])
            dest.update(reference=len(core["truth"]), weak_reference=len(core["weak"]), alerts=k,
                        all_cells=min(k,len(core["truth"])), all_weak=min(k,len(core["weak"])))
        for depth in DEPTHS:
            fields = Counter()
            for c in cores:
                pool, k = c["pools"][depth], c["k"]
                if len(pool) < k:
                    raise ValueError("Candidate pool cannot fill K")
                fields.update(size=len(pool), exact=min(k,len(pool & c["truth"])),
                              weak=min(k,len(pool & c["weak"])), min_background=max(0,k-len(pool-c["background"])))
            fields["one_cell"] = near_bound(cores, depth)
            dest.update({f"k{depth}_{key}":value for key,value in fields.items()})
    for scan in measurements:
        ref = scan["methods"][comparator]
        date = paired_metrics._utc_date(scan["scan_utc"]).isoformat()
        daily[date].update(control=ref["exact"], **{k:scan["methods"][k]["exact"]
                                                 for k in ("trimmed", *reliability.METHODS)})
    rows = [daily[day] for day in sorted(daily)]
    total = Counter()
    for row in rows:
        total.update(row)
    for metric in ("alerts", "reference", "weak_reference"):
        if total[metric] != sum(s["methods"][comparator][metric] for s in measurements):
            raise ValueError("Pool and comparator have different coverage")
    for name in consensus.SOURCES:
        for k, metric in (("exact","exact"), ("one_cell","one_cell"), ("weak","weak_exact")):
            observed = sum(s["methods"][name][metric] for s in measurements)
            if observed > total["k1_"+k]:
                raise ValueError("Candidate pool upper bound violated")
    intervals = {}
    for name in ("trimmed", *reliability.METHODS, "all_cells", *(f"k{k}_exact" for k in DEPTHS)):
        differences = [v[name]-v["control"] for v in rows]
        intervals[name] = date_interval([v["reference"] for v in rows], differences)
        intervals[name]["gain_dates"] = [d for d in sorted(daily) if daily[d][name] > daily[d]["control"]]
    return dict(totals=total, dates=daily, exact_recall_difference=intervals)


def weak_audit(records, comparator):
    """Retain full UTC dates, including days with zero opportunities, for weak-fire differences."""
    daily = defaultdict(Counter)
    for row in records:
        date = paired_metrics._utc_date(row["scan_utc"]).isoformat()
        daily[date].update(reference=row["methods"][comparator]["weak_reference"])
        for name in (comparator, "trimmed", *reliability.METHODS):
            daily[date][name] += row["methods"][name]["weak_exact"]
    dates = [daily[key] for key in sorted(daily)]
    intervals = {name:date_interval([r["reference"] for r in dates], [r[name]-r[comparator] for r in dates])
                 for name in ("trimmed", *reliability.METHODS)}
    return dict(daily=daily, difference=intervals)


def native_groups(cases):
    """Explain improvements by geography and prior official workload, never used in ranking."""
    groups = defaultdict(list)
    for c in cases:
        for key in (c["region"], c["coverage"]):
            groups[key].append(c)
        if c["dense"]:
            groups["dense"].append(c)
        if c["cloudy"]:
            groups["cloudy_se_asia"].append(c)
    result = {}
    for group, rows in groups.items():
        scans = night_benchmark.combine(rows, "native")
        methods = {}
        for name in ("released", "previous", "joint", "trimmed", "calibrated", "prefer_weak"):
            totals = Counter()
            for s in scans:
                stats = s["methods"][name]
                totals.update({k:stats[k] for k in ("alerts","exact","one_cell","reference","weak_exact",
                              "weak_reference","background","background_alerts","edge_exact","edge_reference")})
            methods[name] = totals
        result[group] = dict(cores=len(rows), methods=methods)
    return result


def evaluate(args):
    torch.set_num_threads(1)
    root = args.root/"native"
    _, policy, models, day, night, digest = consensus.load(args.root)
    curves, calibration = reliability.load(args.root, digest)
    dark = replay.read(args.root/"night_consensus/detector_lock.json")
    paired = replay.read(root/"paired.json")
    fixed = replay.read(root/"spatiotemporal_fixed.json")
    previous = replay.read(root/"response.json")
    if (fixed["prior"] != sha256(root/"paired.json") or previous["prior"] != sha256(root/"spatiotemporal_fixed.json")
            or previous["lock"] != policy["bindings"]["response"]):
        raise ValueError("Different control archives")
    with (root/"review.csv").open(encoding="utf8") as stream:
        published = {r["sensor"]+"_"+r["phase"]:r for r in csv.DictReader(stream) if r["group"]=="all"}
    panels = defaultdict(lambda:defaultdict(list))
    pools = defaultdict(lambda:defaultdict(list))
    for key, case, path, checksum in replay.checkpoints(args.root):
        phase = case["phase"]
        a = replay.verified(path, checksum)
        if fixed["cache"][path.name] != sha256(path):
            raise ValueError("Changed control array")
        maps = consensus.scores(a, phase, a["frozen_score"], models)
        operating, _ = temporal_benchmark.fixed_case(case, a, maps, phase, "trimmed",
            policy["phases"][phase]["cutoff"], (day,night,dark))
        maps.update(reliability.apply(maps, a["eligible"], curves[phase]))
        matched = operating_audit.ranking_case(case, a, maps, RANKS)
        native, released = spectral_change.released_case(case, a, maps, night[0]["selected"]["cutoff"])
        coverage = "positive_k" if a["fhs"].any() else ("zero_k" if a["common"].any() else "no_common")
        native.update(coverage=coverage, dense=case["catalog_cells_pre_screen"] >= 100,
                      cloudy=case["region"] == "se_asia" and (case["cloud_fraction"] or 0) >= .4)
        if native["native"]["alarms"]["trimmed"] != operating["native"]["alarms"]["matched_release"]:
            raise ValueError("Released deployment workload changed")
        panels[key]["fhs"].append(matched)
        panels[key]["native"].append(native)
        panels[key]["fixed"].append(operating)
        for tag, domain, comparator in (("fhs",a["common"],a["fhs"]), ("native",a["eligible"] & a["owned"],released)):
            k = int((domain & comparator).sum())
            pools[key,tag][case["scan_utc"]].append(core_pools(a, maps, domain, k, case["window"]))
    reports = {}
    for key, groups in panels.items():
        sensor, phase = key.split("_")
        folder = args.root/("daylight" if phase=="day" else "night_consensus")/("march" if sensor=="S-NPP" else "noaa20")
        skipped = [c for c in replay.read(folder/"audit.json")["cores"] if c["status"]=="joint_zero"]
        report = {}
        for name in ("fixed", "fhs", "native"):
            cases = groups[name]
            if name != "native":
                mode = "fixed" if name=="fixed" else "equal"
                result = temporal_benchmark.assess(cases, "trimmed", mode, paired, key, published, skipped)
            if name != "fixed":
                domain, comparator = ("common","fhs") if name=="fhs" else ("native","released")
                records = night_benchmark.combine(cases, domain)
                if name == "native":
                    result = paired_metrics.summarize(records, candidate="trimmed", baseline="released")
                    result.pop("promotion")
                    result["paired_differences"] = {"released": result["paired_differences"]["released"]}
                    result["subgroups"] = native_groups(cases)
                old = previous["panels"][key][name]["methods"]
                totals = result["methods"]
                if (any(totals[m] != old[m] for m in (comparator,"previous","current","joint")) or
                        len({x["alerts"] for x in totals.values()}) != 1):
                    raise ValueError("Could not reproduce the registered controls")
                limits = capacity(pools[key,name], records, comparator)
                simulated = limits["exact_recall_difference"]["trimmed"]["simulated_ci95"]
                current = result["paired_differences"][comparator]["rates"]["exact_recall"]["ci95"]
                if not np.allclose(simulated, current, atol=1e-12, rtol=0):
                    raise ValueError("Bootstrap dates do not match the original comparison")
                result["capacity"] = limits
                result["weak"] = weak_audit(records, comparator)
                calibrated = paired_metrics.summarize(records, candidate="calibrated", baseline=comparator)
                result["calibrated_differences"] = calibrated["paired_differences"][comparator]
                if name == "fhs":
                    result["calibrated_status"] = night_benchmark.fhs_status(dict(
                        unmatched_cores=0, methods=dict(candidate=totals["calibrated"], fhs=totals["fhs"]),
                        paired_differences=calibrated["paired_differences"]), result["support"])
            report[name] = result
            print(key, name, {k:(v["alerts"],v["exact"],v["weak_exact"],v["one_cell"],v["background_alerts"])
                  for k,v in result["methods"].items() if k in ("trimmed","median","calibrated","prefer_weak","physical","fhs","released")}, flush=True)
        reports[key] = report
    save(args.output, dict(independent=False, lock=digest, calibration=calibration, source=sha256(Path(__file__)),
         prior=sha256(root/"response.json"), reference=sha256(root/"paired.json"), methods=consensus.SOURCES,
         panels=reports, scope="No labels in prediction. At each depth, pool the top d*K positions from six "
         "frozen sources within each core. Bounds read references after ranking and are not simultaneous or "
         "attainable detector predictions. Full discrete resampling is a sensitivity check, not a new pass rule."))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root","output"):
        cli.add_argument("--"+key, type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Use an unused output JSON")
    evaluate(args)
