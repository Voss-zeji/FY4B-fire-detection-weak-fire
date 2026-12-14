"""Test the separately frozen corroboration rule on the NOAA-20 March daylight targets."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from module1 import adjacent_support, daylight
from module1.daylight_calibration import codes
from module1.native_validation import save
from module1.observations import Window, clm_scan_key
from module1.viirs_clear_support import sha256
from . import daylight_channels, night_benchmark as shared, paired_metrics, polar_transfer
from . import seasonal_benchmark as season
from .fhs_replay import subset_catalog, verified_catalog


def paired_result(a, win, support, fused, flags, original):
    domain = support & a["eligible"]
    if codes(a["positive"] & domain, win) != original["positives"]:
        raise ValueError("Different NOAA-20 reference cells")
    for key, previous in (("thermal", "candidate"), ("optical", "optical"), ("baseline", "baseline"), ("fhs", "fhs")):
        if key in flags and codes(flags[key] & domain, win) != original["alarms"][previous]:
            raise ValueError(f"Daily replay changed the {key} control")
    metrics = paired_metrics.measure(flags, a, support)
    for key in ("thermal", "optical", "baseline"):
        if metrics[key] != original["methods"]["candidate" if key == "thermal" else key]:
            raise ValueError(f"Different support or counts for {key}")
    equal = {}
    for name in (("fhs",) if "fhs" in flags else ("thermal", "optical", "baseline")):
        matched = paired_metrics.equal_alerts(fused, flags[name], domain)
        if matched is None:
            raise ValueError("Not enough finite scores for matched workload")
        counts = paired_metrics.measure({"candidate": matched}, a, support)["candidate"]
        equal[name] = dict(codes=codes(matched, win), candidate=counts)
    return dict(methods=metrics, positives=original["positives"], equal=equal,
                alarms={name: codes(mask & domain, win) for name, mask in flags.items()})


def evaluate_one(row, previous, scan, archive, args, n20, ancillary, detector, selected):
    view, cloud, scans, masks, products = archive
    win = Window(**row["window"])
    config = SimpleNamespace(archive=view, cloud_dir=cloud, land_zip=args.land_zip,
                             modis_zip=ancillary["modis"])
    info, a = season.sample(row, config, [n20], scans, masks)
    if info["clm_sha256"] != previous["clm_sha256"]:
        raise ValueError("Changed CLM input")
    # Only observation planes enter the scorer. Apply the catalog support after ranking.
    observed = {k: a[k] for k in ("fine", "coarse", "temporal", "spatial", "hot", "peak", "eligible", "edge")}
    light = daylight_channels.reflectance(scan, win)
    fused, active, thermal, optical = adjacent_support.predict(observed, light, detector, selected)
    flags = dict(candidate=active, thermal=thermal > 0, optical=optical > 0,
                 baseline=a["hot"] > detector[0]["baseline"]["cutoff"])
    owned = season.core_domain(a["eligible"].shape, win, Window(**row["core"]))
    a["owned"] = owned & season.catalog_mask(a, args.countries)
    polar_transfer.other_references(a, scan, win, scans, n20, ancillary["viirs-snpp"], ancillary["modis"])
    fhs, good = season.read_fhs(products[clm_scan_key(scan)], scan, win)
    return dict(scan_utc=row["scan_utc"], phase="day", region=row["region"], control=row["control"],
                cloud_fraction=previous["cloud_fraction"], catalog_cells_pre_screen=row["catalog_cells_pre_screen"],
                native=paired_result(a, row["window"], a["owned"], fused, flags, previous["native"]),
                common=paired_result(a, row["window"], a["owned"] & good, fused,
                                     dict(flags, fhs=fhs), previous["common"]))


def report(cases, receipt):
    def compare(domain, control=None):
        stats = paired_metrics.summarize(shared.combine(cases, domain, control), baseline=control or "baseline")
        stats.pop("promotion")
        if control:
            stats["comparison"] = "Rank fused scores at each control's per-core alert count"
            if stats["methods"]["candidate"]["alerts"] != stats["methods"][control]["alerts"]:
                raise ValueError("Unequal matched totals")
        return stats

    groups = dict(north=[r for r in cases if r["region"] == "north"],
                  se_asia=[r for r in cases if r["region"] == "se_asia"],
                  dense=[r for r in cases if r["catalog_cells_pre_screen"] >= 100],
                  cloudy_se_asia=[r for r in cases if r["region"] == "se_asia" and
                                  (r["cloud_fraction"] or 0.) >= .4])
    strata = {}
    for key, rows in groups.items():
        if rows:
            merged = shared.combine(rows, "native")
            strata[key] = {k: season.aggregate([s["methods"][k] for s in merged]) for k in merged[0]["methods"]}
    return dict(independent=False, scope="Supplementary only. NOAA-20 March. No replacement or acceptance.",
                sources=receipt, scored_cores=len(cases), native=compare("native"), common=compare("common"),
                strata=strata, matched={key: compare("common" if key == "fhs" else "native", key)
                                        for key in ("thermal", "optical", "baseline", "fhs")})


def run(args):
    registration = shared.committed_plan(args.plan, args.registration_commit)
    policy_commit = shared.committed_plan(args.policy, args.policy_commit)
    parent_commit = shared.committed_plan(args.primary, args.primary_commit)
    plan = json.loads(args.plan.read_bytes())
    parent = json.loads(args.primary.read_bytes())
    policy = json.loads(args.policy.read_bytes())
    if (plan["independent"] is not False or plan["sources"]["parent"] != sha256(args.primary)
            or plan["sources"]["parent_commit"] != parent_commit
            or plan["sources"]["script"] != sha256(Path(polar_transfer.__file__))
            or plan["sources"]["registry"] != sha256(args.noaa) or policy["transfer_plan"] != sha256(args.plan)
            or policy["parent"] != sha256(args.day_profile)
            or policy["source"] != sha256(Path(adjacent_support.__file__))):
        raise ValueError("Unrelated policy, registration or sensor")
    binding = parent["sources"]["day"]
    for key, file in (("day", args.day_profile), ("inventory", args.inventory), ("admin_0", args.countries),
                      ("firms", args.targets)):
        if sha256(file) != binding[key]:
            raise ValueError(f"Changed {key}")
    archive = season.frozen_archive(args)
    by_time = {s.start.isoformat(): s for s in archive[2]}
    tables = verified_catalog(json.loads(args.targets.read_bytes())["tables"], args.catalog_root)
    files = polar_transfer.verified_files(args.noaa, args.catalog_root)
    detector = daylight.load_detector(args.day_profile)
    if detector[0]["land"] != sha256(args.land_zip):
        raise ValueError("Land mask differs from the daylight model")
    targets = [r for r in plan["cases"] if r["phase"] == "day"]
    receipt = dict(registration=registration, policy_commit=policy_commit, parent_commit=parent_commit,
                   policy_sha256=sha256(args.policy), plan_sha256=sha256(args.plan), source=sha256(Path(__file__)))
    cache = args.report / "data" / "adjacent"
    cache.mkdir(parents=True, exist_ok=True)
    results, omitted = [], []
    with TemporaryDirectory(prefix="fy4-corroboration-") as tmp:
        n20 = Path(tmp) / "viirs-jpss1.csv"
        polar_transfer.period_table(files, n20)
        subsets = {}
        for i, row in enumerate(targets):
            original = cache.parent / f"{i:03d}.json"
            if not original.exists():
                print("Awaiting existing NOAA-20 checkpoint", i, flush=True)
                return
            old = json.loads(original.read_bytes())
            if old["plan"] != receipt["plan_sha256"] or any(old["case"][k] != v for k, v in row.items()):
                raise ValueError("Source core not in the registered panel")
            if old["case"]["status"] == "joint_zero":
                omitted.append(i)
                continue
            if old["case"]["status"] != "scored":
                raise ValueError("Unrecognized source status")
            path = cache / original.name
            identity = dict(**receipt, input_sha256=sha256(original))
            if path.exists():
                saved = json.loads(path.read_bytes())
                if saved["source"] != identity:
                    raise ValueError("Unrelated supplementary result")
                results.append(saved["case"])
                continue
            scan = by_time[row["scan_utc"]]
            date = scan.start.date()
            if date not in subsets:
                folder = Path(tmp) / date.isoformat()
                folder.mkdir()
                subsets[date] = subset_catalog(tables, folder, date)
            result = evaluate_one(row, old["case"], scan, archive, args, n20, subsets[date],
                                  detector, policy["selected"])
            results.append(result)
            with TemporaryDirectory(dir=cache) as pending:
                scratch = Path(pending) / path.name
                save(scratch, dict(source=identity, case=result))
                scratch.rename(path)
            print("adjacent", i+1, "/", len(targets), row["scan_utc"], "verified", flush=True)
    previous = args.report / "audit.json"
    if not previous.exists():
        print("Awaiting original NOAA-20 completion receipt", flush=True)
        return
    primary = json.loads(previous.read_bytes())
    if primary["plan_sha256"] != receipt["plan_sha256"] or len(primary["cores"]) != len(targets):
        raise ValueError("Incomplete original evaluation")
    summary = report(results, dict(receipt, comparator_report=sha256(previous)))
    for domain in ("native", "common"):
        for name, other in (("thermal", "candidate"), ("optical", "optical"), ("baseline", "baseline")):
            if summary[domain]["methods"][name] != primary["primary"][domain]["methods"][other]:
                raise ValueError("Replayed historical totals changed")
    save(args.output, dict(summary, skipped_joint_zero=omitted))
    print("Corroboration check", summary["native"]["methods"]["candidate"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "drop", "land-zip", "countries", "inventory", "targets", "primary", "plan",
                "day-profile", "noaa", "policy", "report", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    for key in ("registration-commit", "primary-commit", "policy-commit"):
        cli.add_argument("--" + key, required=True)
    cli.add_argument("--verify-bytes", action="store_true")
    cli.add_argument("--catalog-root", type=Path)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Do not replace a completed audit")
    run(args)
