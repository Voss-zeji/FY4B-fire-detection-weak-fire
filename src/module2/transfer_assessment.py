"""Apply frozen scores to the exact, previously published 2026 windows without FHS."""

import argparse
from collections import defaultdict
from pathlib import Path

import torch

from module1 import consensus, daylight, night_consensus, reliability, temporal_inference
from module1.native_validation import save
from module1.observations import index_clm, index_scans
from module1.viirs_clear_support import sha256
from . import paired_metrics, published_windows, ranking_replay


def measure(entry, a, deployment, curves, night_cutoff):
    engine, policy, models, day, night, _ = deployment
    case = entry["case"]
    phase = case["phase"]
    profile = day if phase=="day" else night
    valid = a["eligible"]
    if phase=="day":
        original = daylight.detect(a, a["reflectance"], day)[0]
        physical = valid & (a["hot"] > day[0]["baseline"]["cutoff"])
    else:
        original = night_consensus.detect(a, night[0]["selected"], night[1])[0]
        physical = valid & (a["peak"] > night_cutoff)
    released = temporal_inference.released_mask(a, valid, original, phase, profile[0])
    maps = engine.scores(a, phase, original, models)
    thresholds = policy["phases"][phase]["cutoff"]
    fixed = {k: valid & (v > thresholds[k]) for k,v in maps.items()}
    maps.update(reliability.apply(maps, valid, curves[phase]))
    equal = {k:paired_metrics.equal_alerts(v,released,valid) for k,v in maps.items()}
    if any(flag is None or flag.sum()!=released.sum() for flag in equal.values()):
        raise ValueError("Insufficient valid scores at the original workload")
    groups = {"fixed":dict(fixed, physical=physical, released=released), "equal":dict(equal, released=released)}
    result = dict(group=entry["group"], scan_utc=case["scan_utc"], window=case["window"], region=case["region"],
                  phase=phase, original_physical=entry["check"], methods={})
    for key,flags in groups.items():
        stats = paired_metrics.measure(flags, a, valid)
        if any(row["reference"] != entry["check"]["reference"] or row["background"] != entry["check"]["background"]
               for row in stats.values()):
            raise ValueError("Changed transfer domain")
        result["methods"][key] = stats
    return result


def summarize(records, phase):
    """Never combine repeat locations or supplementary panels with their primary groups."""
    if not records or len({r["scan_utc"] for r in records}) != len(records):
        raise ValueError("Empty or repeated transfer scans")
    if len({(r["phase"], r["group"]) for r in records}) != 1 or records[0]["phase"] != phase:
        raise ValueError("Transfer strata cannot be pooled")
    out = dict(windows=len(records), dates=sorted({r["scan_utc"][:10] for r in records}))
    for mode, reference in (("fixed","physical"), ("equal","released")):
        scans = [dict(scan_utc=r["scan_utc"], methods=r["methods"][mode]) for r in records]
        result = paired_metrics.summarize(scans, candidate="trimmed", baseline=reference)
        # These two-date panels support descriptive counts only.
        totals = result["methods"]
        if mode=="equal" and len({r["alerts"] for r in totals.values()}) != 1:
            raise ValueError("Different matched alert totals")
        out[mode] = {method:{k:v for k,v in measures.items() if not k.endswith(("_rate","_recall"))}
                     for method,measures in totals.items()}
    return out


def evaluate(args):
    torch.set_num_threads(1)
    root = args.root
    cache = root/"native/data/registered_windows"
    refs = root.parent/"module2"
    rows = published_windows.roster(root, refs, index_scans(args.archive), index_clm(args.cloud_dir))
    deployment = consensus.load(root)
    curves, lock = reliability.load(root, deployment[-1])
    night_cutoff = ranking_replay.read(root/"night_consensus/detector_lock.json")["baseline"]
    groups, records, files = defaultdict(list), [], {}
    for entry in rows:
        path = published_windows.filename(cache, entry)
        a = published_windows.verified(path, entry)
        row = measure(entry, a, deployment, curves, night_cutoff)
        files[path.name] = dict(arrays=sha256(path), receipt=sha256(path.with_suffix(".json")))
        groups[row["group"],row["phase"]].append(row)
        records.append(row)
    panels = {}
    for (name,phase), subset in sorted(groups.items()):
        result = summarize(subset, phase)
        panels[name+"_"+phase] = result
        print(name, phase, result["windows"], {k:(v["alerts"],v["reference"],v["exact"],v["one_cell"],v["weak_exact"])
              for k,v in result["equal"].items() if k in ("released","joint","trimmed","prefer_weak")}, flush=True)
    save(args.output, dict(independent=False, fhs_available=False, archive_commit=published_windows.PUBLISHED,
         lock=deployment[-1], reliability=lock, source=sha256(Path(__file__)), extractor=sha256(Path(published_windows.__file__)),
         files=files, records=records, panels=panels,
         scope="Fixed historical extents. Calibration and model training excluded these dates, but they have "
         "already been evaluated. Comparisons retain the original windows and native VIIRS support. "
         "No new date claim, no FHS metric, no extrapolation to full-disk tiling."))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root","archive","cloud-dir","output"):
        cli.add_argument("--"+key,type=Path,required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Use a new assessment file")
    evaluate(args)
