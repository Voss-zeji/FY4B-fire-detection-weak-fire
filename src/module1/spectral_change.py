"""Causal 15/30-minute C07 changes with a measured C13 drift control on native cores."""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import timedelta
from pathlib import Path

import h5py
import numpy as np
from scipy.ndimage import find_objects, label, maximum_filter

from . import fire_ranking as rank, heat_localization, operating_audit as audit
from .daylight_calibration import codes
from .native_validation import save
from .observations import (FULL_SIZE, RegionalDNCache, Window, decode_line_times,
                           file_ready_at, read_band)
from .rule import parent_to_child, space_background
from .viirs_clear_support import sha256
from module2 import night_benchmark, paired_metrics, ranking_replay as replay, seasonal_benchmark
from module2.temporal_benchmark import assess, competition


NAMES = ("anchor", "c07", "c13_15", "c13_30", "adjusted", "persistent", "combined",
         "within_spot", "weak_memory", "spot_memory")


def longwave_changes(a, scan, win, scans, cache=None, quality=None):
    """Admit only prior observations already valid for causal same-phase C07 residuals."""
    observed = a["eligible"]
    valid = np.zeros((2, *observed.shape), dtype=bool)
    changes = np.zeros(valid.shape, dtype="f4")
    if not (observed & (a["temporal"][4:6] > 0)).any():
        return changes, valid
    with h5py.File(scan.coarse) as current, h5py.File(scan.fine) as fine:
        current_start = decode_line_times(current["NOMObs/NOMObsTime"][win.slices(2)[0]])[:, 0]
        fine_start = decode_line_times(fine["NOMObs/NOMObsTime"][win.slices()[0]])[:, 0]
        available = max(file_ready_at(current), file_ready_at(fine))
        current_13 = read_band(current, 13, win.slices(2), raw_cache=cache)
        current_07 = read_band(fine, 7, win.slices(), raw_cache=cache)
    current_bt = a["coarse"][0]*20.+285.
    if not np.allclose(parent_to_child(current_bt)[observed], parent_to_child(current_13.temperature)[observed],
                       rtol=0., atol=.0001):
        raise ValueError("Current longwave data differ from cached observations")
    for i, lag in enumerate((15, 30)):
        previous = scans.get(scan.start-timedelta(minutes=lag))
        gate = observed & (a["temporal"][4+i] > 0) & (np.abs(a["fine"][4+i]) < 12)
        if not gate.any():
            continue
        if previous is None or previous.start != scan.start-timedelta(minutes=lag) or previous.subpoint != scan.subpoint:
            raise ValueError("Observed short lag has no matching source")
        with h5py.File(previous.coarse) as source, h5py.File(previous.fine) as prior:
            times = decode_line_times(source["NOMObs/NOMObsTime"][win.slices(2)[0]])
            short_times = decode_line_times(prior["NOMObs/NOMObsTime"][win.slices()[0]])
            ready = file_ready_at(source)
            if max(ready, file_ready_at(prior)) > available:
                continue
            band = read_band(source, 13, win.slices(2), raw_cache=cache)
            prior_07 = read_band(prior, 7, win.slices(), raw_cache=cache)
        ordered = ((times[:, 0] <= times[:, 1]) & (times[:, 1] < current_start) & (times[:, 1] <= ready))
        past = band.temperature
        trusted = (ordered[:, None] & ~band.rail & np.isfinite(past) & np.isfinite(current_bt)
                   & (a["coarse"][3] > 0) & (np.abs(a["coarse"][0]) < 12))
        gate &= parent_to_child(trusted) & (np.repeat(times[:, 1], 2) < fine_start)[:, None]
        gate &= ((short_times[:, 0] <= short_times[:, 1]) & (short_times[:, 1] < fine_start))[:, None]
        delta = current_07.temperature - prior_07.temperature
        if not np.allclose(delta[gate], (a["fine"][4+i]*6)[gate], rtol=0., atol=.0001):
            raise ValueError("Cached C07 difference is inconsistent with the lagged observation")
        rail = current_07.rail | prior_07.rail | parent_to_child(current_13.rail)
        if quality is not None:
            quality["additional_rail_exclusions"] += int((gate & rail).sum())
            quality["verified_pair_cells"] += int((gate & ~rail).sum())
        valid[i] = gate & ~rail
        changes[i] = np.where(valid[i], parent_to_child(current_bt-past), 0.)
    return changes, valid


def correction(a, changes, valid):
    """Compare both wavelengths on the same samples. Missing lags carry zero weight."""
    if (valid.shape != (2, *a["eligible"].shape) or changes.shape != valid.shape
            or valid.dtype != bool or not np.isfinite(changes[valid]).all()
            or np.any(valid & ~(a["eligible"] & (a["temporal"][4:6] > 0)))):
        raise ValueError("Invalid paired lag masks")
    short = np.where(valid, a["fine"][4:6]*6., 0.)
    adjusted = np.where(valid, short-changes, 0.)
    # Remove coherent shifts over the surrounding land. Do not fit at missing centers.
    localized = []
    for d, support in zip(adjusted, valid, strict=True):
        background = space_background(d, support, support)[0]
        localized.append(d - np.where(support & np.isfinite(background), background, 0.))
    weight = valid*np.array([1., .65])[:, None, None]
    mass = np.maximum(weight.sum(0), .65)
    def average(values):
        return (np.clip(values, -3., 5.)*weight).sum(0)/mass

    current = np.where(np.isfinite(a["spatial"]), a["fine"][1]*8., 0.)
    previous = np.where(valid, a["temporal"][:2]*8., 0.)
    repeated = average(np.clip(np.minimum(previous, current), 0., 4.))
    pulse = .5*average(adjusted) + .5*average(localized)
    return dict(c07=.6*average(short), c13_15=.6*np.clip(adjusted[0], -3, 5),
                c13_30=.6*np.clip(adjusted[1], -3, 5), adjusted=.6*average(adjusted),
                persistent=.6*repeated, combined=.5*pulse+.5*repeated)


def within_spot(base, contender, eligible, paired):
    """Exchange score slots only within connected high-scoring, observed areas before clipping."""
    high = rank.relative(base, eligible) >= np.log(100.)
    regions, _ = label(high & paired & eligible, structure=np.ones((3, 3), bool))
    result = base.copy()
    for number, box in enumerate(find_objects(regions), start=1):
        members = np.flatnonzero(regions[box] == number)
        if len(members) > 1:
            order = np.argsort(-contender[box].flat[members], kind="stable")
            result[box].flat[members[order]] = np.sort(base[box].flat[members])[::-1]
    return result


def history_masks(a):
    current = np.isfinite(a["spatial"]) & np.isfinite(a["fine"][1])
    x, seen = np.split(a["temporal"], 2)
    observed = (seen > 0) & np.isfinite(x)
    above = (x*8 >= 2.) & observed
    return current, observed, above


def memory_bonus(a, paired):
    """Require a positive current anomaly and repeated earlier heat, including a recent observation."""
    known, _, above = history_masks(a)
    warm = np.clip(a["fine"][1]*8, 0., 2.)
    recent = (above[:2] & paired).any(0)
    return np.where(known & recent & (above.sum(0) >= 2), .75*warm, 0.)


def scores(a, phase, original, changes, valid):
    if phase not in ("day", "night"):
        raise ValueError("Unrecognized phase")
    domain = a["eligible"]
    if phase == "day":
        peak = heat_localization.footprint(a, phase)[-1]
        color = a["fine"][0]*20+295-parent_to_child(a["coarse"][0]*20+285)
        base = rank.relative(original, domain)+rank.relative(peak, domain)+.5*rank.relative(color, domain)
    else:
        base = original
    adjustments = correction(a, changes, valid)
    if phase == "day":
        candidate = np.where(domain, base+adjustments["combined"], -np.inf)
        local = maximum_filter(candidate, 3, mode="constant", cval=-np.inf)
        gap = np.where(domain, local, 0.)-np.where(domain, candidate, 0.)
        protected = adjustments["combined"] >= 1.
        adjustments["combined"] -= np.where(valid.any(0) & ~protected, .3*np.minimum(gap, 4.), 0.)
    out = dict(anchor=base, **{name: base+effect for name, effect in adjustments.items()})
    out["within_spot"] = within_spot(base, out["c13_15"], domain, valid[0])
    bonus = memory_bonus(a, valid)
    out["weak_memory"] = base + bonus
    out["spot_memory"] = out["within_spot"] + bonus
    if not all(np.isfinite(x[domain]).all() for x in out.values()):
        raise ValueError("Missing score on an eligible cell")
    return {name: np.where(domain, x, -np.inf) for name, x in out.items()}


def rank_support(a, maps, paired, quota):
    """Exact rank bins within each complete native core. No positive affects its own score."""
    domain = a["eligible"] & a["owned"]
    weak = a["weak"] & a["positive"] & domain
    overlap = weak & a["common"]
    available = paired.any(0)
    total = Counter(cores=1, native=int(domain.sum()), weak=int(weak.sum()), common_weak=int(overlap.sum()),
                    max_weak=min(int(overlap.sum()), quota), zero_quota_weak=0 if quota else int(overlap.sum()),
                    lag15=int((weak & paired[0]).sum()), lag30=int((weak & paired[1]).sum()),
                    either=int((weak & available).sum()), no_pair=int((weak & ~available).sum()))
    ids = np.flatnonzero(domain)
    for name, values in maps.items():
        ordered = ids[np.argsort(-values.flat[ids].astype(float), kind="stable")]
        for den in (1000, 100, 10):
            top = ordered[:len(ids)//den]
            total[f"{name}_top_1_in_{den}"] = int(weak.flat[top].sum())
            total[f"{name}_paired_top_1_in_{den}"] = int((weak.flat[top] & available.flat[top]).sum())
    return total


def evidence_groups(a, alarm):
    """Distinguish low observed contrast from missing background in the frozen release's misses."""
    domain = a["owned"] & a["eligible"]
    weak = a["weak"] & a["positive"] & domain
    known, seen, above = history_masks(a)
    current = known & (a["fine"][1]*8 >= 2.)
    past = above.any(0)
    full = known & seen.all(0)
    masks = dict(current=current, past_only=~current & past,
                 below_complete=~current & ~past & full, below_incomplete=~current & ~past & ~full,
                 repeated_only=~current & (above.sum(0) >= 2), past_only_known=~current & past & known)
    return {name: Counter(weak=int((mask & weak).sum()), missed_weak=int((mask & weak & ~alarm).sum()),
                          background=int((mask & a["background"] & domain).sum())) for name, mask in masks.items()}


def released_case(c, a, maps, threshold):
    raw = c["native"]
    domain = a["eligible"] & a["owned"]
    if c["phase"] == "night":
        release = a["frozen_score"] > threshold
    else:
        from .__main__ import combine
        flags = raw["alarms"]
        cells = combine(set(flags["baseline"]), set(flags["optical"]))
        y, x = divmod(np.array(list(cells), dtype=int), FULL_SIZE)
        release = np.zeros_like(domain)
        release[y-c["window"]["row"], x-c["window"]["col"]] = True
    predictions = {name: paired_metrics.equal_alerts(value, release, domain) for name, value in maps.items()}
    if any(v is None or v.sum() != (release & domain).sum() for v in predictions.values()):
        raise ValueError("Different operational budget")
    predictions["released"] = release & domain
    methods = paired_metrics.measure(predictions, a, domain)
    part = dict(methods=methods, positives=raw["positives"],
                alarms={k: codes(v, c["window"]) for k, v in predictions.items()})
    return dict(scan_utc=c["scan_utc"], phase=c["phase"], region=c["region"], native=part), predictions["released"]


def run(args):
    dest = args.root / "native"
    previous = replay.read(dest / "spatiotemporal_fixed.json")
    baseline = replay.read(dest / "paired.json")
    night_file = args.root / "night_consensus/low_background.json"
    args.inventory = args.refs / "march_transfer_inventory.json"
    if (previous["prior"] != sha256(dest / "paired.json") or previous["mode"] != "fixed"
            or baseline["release"]["night"] != sha256(night_file)
            or replay.read(args.refs/"march_transfer_windows.json")["sources"]["day"]["inventory"] != sha256(args.inventory)):
        raise ValueError("Different published input inventory")
    threshold = replay.read(night_file)["selected"]["cutoff"]
    scans = {s.start:s for s in seasonal_benchmark.frozen_archive(args)[2]}
    by_stamp = {s.start.isoformat():s for s in scans.values()}
    # Each native band occupies a compressed full-disk chunk. Reuse it across neighboring cores.
    cache = RegionalDNCache(Window(0, 0, FULL_SIZE, FULL_SIZE), 640*1024**2)
    quality = Counter()
    official, native, ranks = defaultdict(list), defaultdict(list), defaultdict(lambda: defaultdict(Counter))
    evidence = defaultdict(lambda: defaultdict(Counter))
    cases = sorted(replay.checkpoints(args.root), key=lambda row: row[1]["scan_utc"])
    with (dest/"review.csv").open(encoding="utf8") as stream:
        published = {z["sensor"]+"_"+z["phase"]:z for z in csv.DictReader(stream) if z["group"]=="all"}
    for i, (key, c, path, digest) in enumerate(cases, 1):
        a = replay.verified(path, digest)
        if sha256(path) != previous["cache"][path.name]:
            raise ValueError("Different retrospective array")
        scan = by_stamp[c["scan_utc"]]
        if (scan.fine.name,scan.coarse.name) != (c["fine"],c["coarse"]):
            raise ValueError("Different current scan")
        inputs = {k:a[k] for k in ("eligible","fine","coarse","temporal","spatial","edge")}
        if c["phase"] == "day":
            inputs["reflectance"] = a["reflectance"]
        change, valid = longwave_changes(inputs, scan, Window(**c["window"]), scans, cache, quality)
        maps = scores(inputs, c["phase"], a["frozen_score"], change, valid)
        official[key].append(audit.ranking_case(c, a, maps, NAMES))
        record, previous_alarms = released_case(c, a, maps, threshold)
        native[key].append(record)
        for group, support in evidence_groups(a, previous_alarms).items():
            evidence[key][group].update(support)
        k = len(c["common"]["alarms"]["fhs"])
        row = rank_support(a, maps, valid, k)
        for group in ("all", c["region"], "positive_budget" if k else "zero_budget"):
            ranks[key][group].update(row)
        if not k:
            ranks[key]["zero_covered" if a["common"].any() else "outside_fhs"].update(row)
        if i%40 == 0:
            print(i, len(cases), "cores", flush=True)
    reports = {}
    for key, rows in official.items():
        sensor, phase = key.split("_")
        folder = args.root/("daylight" if phase=="day" else "night_consensus")/("march" if sensor=="S-NPP" else "noaa20")
        excluded = [z for z in replay.read(folder/"audit.json")["cores"] if z["status"]=="joint_zero"]
        matched = assess(rows, "combined", "equal", baseline, key, published, excluded)
        original = previous["panels"][key]["methods"]["released"]
        if phase == "day":
            prior = replay.read(dest/"spectral.json")
            if matched["methods"]["anchor"] != prior["panels"][key]["methods"][prior["focus"]]:
                raise ValueError("Different spectral anchor")
        records = night_benchmark.combine(native[key], "native")
        actual = paired_metrics.summarize(records, candidate="combined", baseline="released")
        actual.pop("promotion")
        if actual["methods"]["released"] != original or len({x["alerts"] for x in actual["methods"].values()}) != 1:
            raise ValueError("Original native comparator not reproduced")
        actual["paired_differences"] = {"released": actual["paired_differences"]["released"]}
        actual["competition"] = competition(native[key], "native", actual["methods"])
        reports[key] = dict(fhs=matched, native=actual, ranks=ranks[key], evidence=evidence[key])
        print(key, [(z["exact"], z["weak_exact"], z["one_cell"]) for z in
              (matched["methods"]["fhs"], matched["methods"]["combined"],
               actual["methods"]["released"], actual["methods"]["combined"])], flush=True)
    save(args.output, dict(independent=False, source=sha256(Path(__file__)), parent=sha256(dest/"spatiotemporal_fixed.json"),
         inventory=sha256(args.inventory), quality=quality, panels=reports, scope="Retrospective only. Common FHS and native release "
         "workloads are separate. Spectral support requires causal C07 evidence and on-time C13. Evidence uses "
         "current and past C07 contrasts alone. Repeated_only and past_only_known are subsets of past_only. "
         "Within-spot and memory variants are exploratory, added after inspecting the original results."))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "refs", "archive", "drop", "output"):
        cli.add_argument("--"+key, type=Path, required=True)
    cli.add_argument("--verify-bytes", action="store_true")
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Use an unused output path")
    run(args)
