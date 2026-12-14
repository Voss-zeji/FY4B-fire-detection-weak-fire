"""Recover exactly the 31 already scored late-March 2026 windows, at their original extents."""

import argparse
from collections import Counter
import csv
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from module1 import context_detector, native_validation
from module1.observations import Window
from module1.rule import parse_utc
from module1.viirs_clear_support import sha256
from . import daylight_channels, paired_metrics, regional_samples


PUBLISHED = "26a18c376d697aadbb5a1e4b3ba7a0ed86b83f12"
PROJECT = Path(__file__).resolve().parents[2]
GROUPS = {"transfer_primary": 3, "transfer_repeat_area": 8, "native_main": 4,
          "native_night_supplement": 2, "regional_primary": 8, "regional_supplement": 6}


def committed(path):
    relative = path.resolve().relative_to(PROJECT).as_posix()
    original = subprocess.check_output(["git","cat-file","blob",PUBLISHED+":"+relative], cwd=PROJECT)
    if path.read_bytes() != original:
        raise ValueError(f"Different historical registration or receipt: {relative}")
    return original


def require_same(registration, receipt):
    if any(receipt.get(k) != v for k,v in registration.items()):
        raise ValueError("Historical window differs from its registration")


def validate_roster(rows):
    if Counter(r["group"] for r in rows) != Counter(GROUPS):
        raise ValueError("Missing or extra published windows")
    if len({r["case"]["scan_utc"] for r in rows}) != len(rows):
        raise ValueError("Repeated historical scan")
    for row in rows:
        family = row["group"].split("_")[0]
        allowed = {"native": (28,30), "transfer": (26,27), "regional": (29,31)}[family]
        when = parse_utc(row["case"]["scan_utc"])
        if (when.year,when.month) != (2026,3) or when.day not in allowed:
            raise ValueError("Unregistered transfer date")
    return sorted(rows, key=lambda row:row["case"]["scan_utc"])


def roster(root, refs, scans, masks):
    args = argparse.Namespace(native=root/"202603_native", regions=refs/"regional_windows.json",
        supplement=refs/"regional_replicates.json", registration=root/"equal_alarm_holdout/fhs_phase_holdout_preregistered.json")
    registration = json.loads(committed(args.registration))
    for path in (args.regions, args.supplement, refs/"splits.json"):
        committed(path)
    original = args.native/"native_lock.json"
    baseline = json.loads(committed(original))
    if baseline["registration_sha256"] != sha256(args.registration):
        raise ValueError("Unrelated physical calibration")
    compare = root/"physics_comparison"
    lock = compare/"detector_lock.json"
    policy = json.loads(committed(lock))
    rows = []
    for group, phase, scan, clm, window in native_validation.registered_cases(registration, scans, masks):
        path = args.native/"independent"/scan.start.strftime("%Y%m%d_%H%M.json")
        receipt = json.loads(committed(path))
        key = dict(phase=phase, scan_utc=scan.start.isoformat(), window=asdict(window))
        require_same(dict(key, group=group, clm=clm.name, l1=[scan.fine.name,scan.coarse.name],
                          lock_sha256=sha256(original)), receipt)
        old = receipt["methods"]["physical"]
        main = old["reference"]["viirs_nominal_high"]
        weak = old["reference"]["frp_<10"]
        check = dict(eligible=receipt["eligible"], reference=main["positive"], exact=main["exact"],
                     one_cell=main["one_cell"], weak_reference=weak["positive"], weak_exact=weak["exact"],
                     **{k:old[k] for k in ("alerts","background","background_alerts")})
        rows.append(dict(group="native_"+group, case=dict(key, fine=scan.fine.name, coarse=scan.coarse.name,
                         clm=clm.name, region=None), clm=receipt["clm_sha256"], receipt=sha256(path),
                         cutoff=baseline[phase]["cutoffs"]["physical"], check=check))
    for case in context_detector.check_design(args):
        path = compare/"regional_evaluation"/parse_utc(case["scan_utc"]).strftime("%Y%m%d_%H%M.json")
        receipt = json.loads(committed(path))
        require_same(dict(case, lock_sha256=sha256(lock)), receipt)
        old = receipt["methods"]["baseline"]
        check = {k:v for k,v in old.items() if isinstance(v,int)}
        check.update(weak_reference=old["weak"]["reference"], weak_exact=old["weak"]["exact"])
        rows.append(dict(group="regional_"+case["panel_set"], case=case, receipt=sha256(path),
                         clm=receipt["clm_sha256"], counts=receipt["counts"], check=check,
                         cutoff=policy["phase"][case["phase"]]["baseline"]["cutoff"]))
    folder = root/"thermal_context"
    plan = folder/"windows.json"
    windows = json.loads(committed(plan))["windows"]
    record = folder/"transfer/audit.json"
    audit = json.loads(committed(record))
    if audit["plan_sha256"] != sha256(plan):
        raise ValueError("Mismatched March transfer plan")
    table = folder/"transfer/per_scan.csv"
    committed(table)
    with table.open(encoding="utf-8-sig") as stream:
        controls = {r["scan_utc"]:r for r in csv.DictReader(stream) if r["domain"]=="native" and r["method"]=="baseline"}
    for case, receipt in zip(windows, audit["cases"], strict=True):
        if not case["scan_utc"].startswith("2026-03-"):
            continue
        require_same(dict(case, status="scored"), receipt)
        old = controls[case["scan_utc"]]
        check = {k:int(old[k]) for k in ("eligible","reference","exact","one_cell","alerts","background",
                                         "background_alerts","weak_exact","clusters","detected_clusters")}
        check["weak_reference"] = int(old["weak_n"])
        rows.append(dict(group="transfer_"+case["panel"], case=case, receipt=sha256(record), check=check,
                         clm=receipt["clm_sha256"], counts=receipt["counts"], l1=[receipt["fine_sha256"],receipt["coarse_sha256"]],
                         cutoff=policy["phase"][case["phase"]]["baseline"]["cutoff"]))
    return validate_roster(rows)


def validate_result(entry, a):
    field = "hot" if entry["case"]["phase"]=="day" else "peak"
    expected = entry["check"]
    measured = paired_metrics.measure({"base":a[field]>entry["cutoff"]}, a)["base"]
    differences = {k:(v, measured[k]) for k,v in expected.items() if v != measured[k]}
    if differences:
        raise ValueError(f"Historical physical comparator changed: {differences}")
    if "counts" in entry and any(int(a[k].sum()) != count for k,count in entry["counts"].items()):
        raise ValueError("Regional exposure or references changed")


def filename(cache, row):
    return cache/parse_utc(row["case"]["scan_utc"]).strftime("%Y%m%d_%H%M.npz")


def verified(path, entry):
    receipt = json.loads(path.with_suffix(".json").read_bytes())
    if (receipt["entry"] != entry or receipt["archive_commit"] != PUBLISHED
            or receipt["source"] != sha256(Path(__file__)) or receipt["sha256"] != sha256(path)):
        raise ValueError("Published-window cache or registration changed")
    with np.load(path, allow_pickle=False) as z:
        a = dict(z)
    validate_result(entry, a)
    return a


def restore(args):
    refs = args.root.parent/"module2"
    args.regions = refs/"regional_windows.json"
    args.registration = args.root/"equal_alarm_holdout/fhs_phase_holdout_preregistered.json"
    args.modis_zip = Path(json.loads(committed(refs/"splits.json"))["modis"]["path"])
    _, viirs, scans, masks = regional_samples.checked_inputs(args)
    by_time = {s.start.isoformat():s for s in scans if s.subpoint=="1050"}
    rows = roster(args.root, refs, scans, masks)
    cache = args.root/"native/data/registered_windows"
    cache.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="fy4-known-") as tmp:
        selected = [c for c in rows if not args.phase or c["case"]["phase"] == args.phase]
        todo = []
        for entry in selected:
            path = filename(cache, entry)
            if path.with_suffix(".json").exists():
                verified(path, entry)
            else:
                todo.append(entry)
        # Retain all original columns, types, confidence levels and input order.
        dates = sorted({c["case"]["scan_utc"][:10] for c in todo})
        subsets = {d:[] for d in dates}
        for i, source in enumerate(viirs if todo else []):
            for day in dates:
                subsets[day].append(Path(tmp)/f"{day}_{i}.csv")
            for j,chunk in enumerate(pd.read_csv(source, dtype=str, keep_default_na=False, chunksize=150000)):
                for day in dates:
                    chunk[chunk.acq_date==day].to_csv(subsets[day][i], mode="a", index=False, header=j==0)
        for entry in todo:
            case = entry["case"]
            stamp = case["scan_utc"]
            scan = by_time[stamp]
            if not 1 <= scan.start.hour <= 23 or (scan.start.hour==23 and scan.start.minute>15):
                raise ValueError("Date subset does not cover matching perimeter")
            actual = [sha256(scan.fine),sha256(scan.coarse)]
            if "l1" in entry and entry["l1"] != actual:
                raise ValueError("Target L1 changed")
            info, a = regional_samples.sample(case, args, subsets[stamp[:10]], scans, masks)
            if entry["clm"] != info["clm_sha256"]:
                raise ValueError("Target CLM changed")
            validate_result(entry, a)
            if case["phase"]=="day":
                a["reflectance"] = daylight_channels.reflectance(scan, Window(**case["window"]))
            path = filename(cache, entry)
            with TemporaryDirectory(dir=cache) as stage:
                partial = Path(stage)/path.name
                np.savez_compressed(partial, **a)
                receipt = dict(entry=entry, archive_commit=PUBLISHED, source=sha256(Path(__file__)),
                               l1=actual, sha256=sha256(partial))
                partial.with_suffix(".json").write_text(json.dumps(receipt), encoding="utf8")
                partial.rename(path)
                partial.with_suffix(".json").rename(path.with_suffix(".json"))
            print(stamp,entry["group"],"verified",entry["check"]["reference"],flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root","archive","cloud-dir","land-zip"):
        cli.add_argument("--"+key, type=Path, required=True)
    cli.add_argument("--phase", choices=("day","night"))
    restore(cli.parse_args())
