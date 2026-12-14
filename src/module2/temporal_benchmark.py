"""Same-core FHS comparison and separate fixed-threshold replay on published March dates."""

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path

import joblib
import numpy as np
import torch

from module1 import __main__ as native, operating_audit as audit, temporal_detection as model
from module1.daylight_calibration import codes
from module1.native_validation import save
from module1.observations import FULL_SIZE
from module1.viirs_clear_support import sha256
from . import night_benchmark as night, paired_metrics, ranking_replay as replay


def competition(cases, domain, metrics):
    """Separate alerts with no reference in reach from those competing for the same reference."""
    points = defaultdict(set)
    for c in cases:
        points[c["scan_utc"]].update(c[domain]["positives"])
    reachable = Counter()
    for c in cases:
        ref = points[c["scan_utc"]]
        for name, alarms in c[domain]["alarms"].items():
            for loc in alarms:
                y, x = divmod(loc, FULL_SIZE)
                reachable[name] += any(row*FULL_SIZE+col in ref
                    for row in range(max(0, y-1), min(FULL_SIZE, y+2))
                    for col in range(max(0, x-1), min(FULL_SIZE, x+2)))
    out = {}
    for name, row in metrics.items():
        if not row["one_cell"] <= reachable[name] <= row["alerts"]:
            raise ValueError("Inconsistent one-cell support")
        out[name] = dict(no_nearby_reference=row["alerts"]-reachable[name],
                         competition=reachable[name]-row["one_cell"])
    return out


def history_support(a, domain, prediction, control, *, recover=False):
    """Distinguish available residuals from those admitted by the current-background gate."""
    values, flags = np.split(a["temporal"], 2)
    raw = (flags > 0) & np.isfinite(values) & a["eligible"]
    seen = raw if recover else model.history(a)[2]
    groups = dict(reference=a["positive"], weak=a["weak"] & a["positive"], predicted=prediction,
                  control=control, hits=prediction & a["positive"], weak_hits=prediction & a["weak"])
    counts = Counter()
    for name, subset in groups.items():
        mask = domain & subset
        counts[name] = int(mask.sum())
        counts[name+"_raw_any"] = int((mask & raw.any(0)).sum())
        for lag, valid in zip((15, 30, 45, 60), seen, strict=True):
            counts[f"{name}_{lag}m"] = int((valid & mask).sum())
        counts[name+"_any"] = int((mask & seen.any(0)).sum())
        counts[name+"_full"] = int((mask & seen.all(0)).sum())
    return counts


def fixed_case(c, a, maps, phase, selected, cutoffs, profiles):
    domain = a["eligible"] & a["owned"]
    original = a["frozen_score"]
    if phase == "day":
        profile = profiles[0][0]
        physical = domain & (a["hot"] > profile["baseline"]["cutoff"])
        released = domain & (original > profile["selected"]["cutoff"])
        if native.dense_scene(set(np.flatnonzero(physical)), set(np.flatnonzero(released))):
            released |= physical
    else:
        physical = domain & (a["peak"] > profiles[2]["baseline"])
        released = domain & (original > profiles[1][0]["selected"]["cutoff"])
    old = c["native"]
    if (codes(physical, c["window"]) != old["alarms"]["baseline"]
            or codes(a["positive"] & domain, c["window"]) != old["positives"]):
        raise ValueError("Physical baseline or native reference drift")
    flags = {name: domain & (score > cutoffs[name]) for name, score in maps.items()}
    if "mask_only" in maps:
        flags["mask_same_cut"] = domain & (maps["mask_only"] > cutoffs["series"])
    matched = paired_metrics.equal_alerts(maps[selected], released, domain)
    if matched is None:
        raise ValueError("Insufficient coverage at the prior workload")
    flags.update(physical=physical, released=released, matched_release=matched)
    stats = paired_metrics.measure(flags, a, domain)
    if stats["physical"] != old["methods"]["baseline"]:
        raise ValueError("Different native baseline metrics")
    result = dict(methods=stats, positives=old["positives"],
                  alarms={name: codes(flag, c["window"]) for name, flag in flags.items()})
    case = dict(scan_utc=c["scan_utc"], region=c["region"], phase=phase, control=c["control"], native=result)
    return case, history_support(a, domain, flags[selected], released, recover="series" in maps)


def assess(cases, selected, mode, earlier, panel, published, skipped):
    equal = mode == "equal"
    domain = "common" if equal else "native"
    comparator = "fhs" if equal else "physical"
    records = night.combine(cases, domain)
    report = paired_metrics.summarize(records, candidate=selected, baseline=comparator)
    methods = report["methods"]
    support = [dict(c, status="scored", chosen=dict(methods={"candidate": c[domain]["methods"][selected]}))
               for c in cases] + skipped
    report["support"] = night.support_by_area(support, "chosen")
    if equal:
        report.pop("promotion")
        ref = earlier["panels"][panel]["methods"]
        binding = {"fhs": "fhs"}
        if "optical" in methods:
            binding["optical"] = "optical"
        elif "original" in methods:
            binding["original"] = "candidate"
        elif panel.endswith("_night"):
            binding["anchor"] = "candidate"
        if any(methods[name] != ref[key] for name, key in binding.items()):
            raise ValueError("Previous equal-budget panel changed")
        if len({m["alerts"] for m in methods.values()}) != 1:
            raise ValueError("Different matched alert counts")
        report["fhs_status"] = night.fhs_status(dict(methods=dict(candidate=methods[selected], fhs=methods["fhs"]),
            unmatched_cores=0, paired_differences=report["paired_differences"]), report["support"])
    else:
        row = published[panel]
        if any(methods["released"][name] != int(row[name]) for name in
               ("exact", "one_cell", "alerts", "reference", "background", "background_alerts", "weak_exact")):
            raise ValueError("Published fixed-threshold predictions changed")
        if methods["matched_release"]["alerts"] != methods["released"]["alerts"]:
            raise ValueError("Unequal release workload")
        report["retrospective_checks"] = report.pop("promotion")
    report["paired_differences"] = {comparator: report["paired_differences"][comparator]}
    report["selected"] = selected
    report["competition"] = competition(cases, domain, methods)
    report["regions"] = {}
    for area in ("north", "se_asia"):
        subset = [c for c in cases if c["region"] == area]
        report["regions"][area] = paired_metrics.summarize(night.combine(subset, domain),
                                                           candidate=selected, baseline=comparator)["methods"]
    report["daily"] = {}
    for record in records:
        date = record["scan_utc"][:10]
        day = report["daily"].setdefault(date, {})
        for name, row in record["methods"].items():
            counts = day.setdefault(name, Counter())
            counts.update({k: row[k] for k in ("reference", "alerts", "exact", "one_cell", "weak_exact",
                                               "background_alerts")})
    return report


def run(args):
    if args.output.exists():
        raise FileExistsError("Refusing to replace a completed evaluation")
    torch.set_num_threads(1)
    dest = args.root / "native"
    joint = args.experiment == "spatiotemporal"
    if joint:
        from module1 import spatiotemporal as engine
    else:
        engine = model
    lock = dest / (args.experiment + "_lock.json")
    policy = replay.read(lock)
    earlier = replay.read(dest / "paired.json")
    weights = dest / "data" / (args.experiment + ".joblib")
    training = args.root / "night_consensus/detector_lock.json"
    if (policy["weights"] != sha256(weights) or policy["source"] != sha256(Path(engine.__file__))
            or (joint and policy["temporal"] != sha256(Path(model.__file__)))
            or policy["release"] != earlier["release"] or policy["night_training"] != sha256(training)):
        raise ValueError("Frozen experiment dependencies changed")
    day, dark, bindings = native.load_profiles(args.root)
    if bindings != policy["release"]:
        raise ValueError("Prior detector identity changed")
    navigation = replay.read(args.root.parent / "module2/march_transfer_windows.json")["sources"]["day"]["navigation"]
    if len(navigation) != 2 or any(sha256(args.archive / path) != info["sha256"] for path, info in navigation.items()):
        raise ValueError("Navigation identity changed")
    models = joblib.load(weights)
    profiles = (day, dark, replay.read(training))
    with (dest / "review.csv").open(encoding="utf8") as stream:
        published = {z["sensor"]+"_"+z["phase"]: z for z in csv.DictReader(stream) if z["group"] == "all"}
    panels, history, arrays = defaultdict(list), defaultdict(Counter), {}
    for key, c, path, digest in replay.checkpoints(args.root):
        phase = c["phase"]
        if args.phase and args.phase != phase:
            continue
        section = policy["phases"][phase]
        selected = section["selected"]
        names = engine.METHODS if joint else (model.DAY if phase == "day" else model.NIGHT)
        if args.mode == "equal" and not c["common"]["alarms"]["fhs"]:
            panels[key].append(audit.ranking_case(c, None, None, names))
            continue
        a = replay.verified(path, digest)
        arrays[path.name] = sha256(path)
        maps = engine.scores(a, phase, a["frozen_score"], models)
        if args.mode == "equal":
            record = audit.ranking_case(c, a, maps, names)
            pred = paired_metrics.equal_alerts(maps[selected], a["fhs"], a["common"])
            support = history_support(a, a["common"], pred, a["fhs"], recover=joint)
        else:
            record, support = fixed_case(c, a, maps, phase, selected, section["cutoff"], profiles)
        history[key].update(support)
        panels[key].append(record)
    result = {}
    for key, cases in panels.items():
        sensor, phase = key.split("_")
        selected = policy["phases"][phase]["selected"]
        folder = args.root / ("daylight" if phase == "day" else "night_consensus")
        prior = replay.read(folder / ("march" if sensor == "S-NPP" else "noaa20") / "audit.json")
        skipped = [c for c in prior["cores"] if c["status"] == "joint_zero"]
        if len(skipped)+len(cases) != len(earlier["panels"][key]["checkpoints"]):
            raise ValueError("Different registered case count")
        summary = assess(cases, selected, args.mode, earlier, key, published, skipped)
        if joint and phase == "day" and args.mode == "equal":
            prior = replay.read(dest / "spectral.json")
            if summary["methods"]["anchor"] != prior["panels"][key]["methods"][prior["focus"]]:
                raise ValueError("Daytime spectral anchor changed")
        summary["history"] = history[key]
        result[key] = summary
        print(key, selected, {k: (v["exact"], v["one_cell"], v["weak_exact"], v["background_alerts"])
                              for k, v in summary["methods"].items()}, flush=True)
    save(args.output, dict(mode=args.mode, phase=args.phase, experiment=args.experiment, independent=False, lock=sha256(lock),
         source=sha256(Path(__file__)), prior=sha256(dest / "paired.json"), review=sha256(dest / "review.csv"),
         navigation=navigation, cache=arrays, panels=result,
         history_scope="In equal mode history counts cover only K>0 cores. All scored cores contribute to metrics. "
                       "Fixed mode uses native support, including zero-FHS and out-of-FHS areas. Raw denotes "
                       "available lags; remaining history counts denote admissible lag support for sequence models."))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "archive", "output"):
        cli.add_argument("--"+key, type=Path, required=True)
    cli.add_argument("--mode", choices=("equal", "fixed"), required=True)
    cli.add_argument("--experiment", choices=("temporal", "spatiotemporal"), default="temporal")
    cli.add_argument("--phase", choices=("day", "night"))
    run(cli.parse_args())
