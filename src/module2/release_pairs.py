"""Compare frozen native predictions at each published core's official FHS alert count."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from module1 import __main__ as native, daylight
from module1.daylight_calibration import codes
from module1.native_validation import save
from module1.observations import Window, clm_scan_key
from module1.rule import write_records
from module1.viirs_clear_support import sha256
from . import daylight_channels, night_benchmark, paired_metrics, polar_transfer, seasonal_benchmark
from .fhs_replay import verified_catalog


ORDER = ("Order optical alerts by optical score, then additional physical alerts by physical score, "
         "then the remaining cells by optical score. Descending within each tier, ties by row and column. "
         "Night uses the unchanged frozen continuous score. No FHS value or label determines a rank.")


def ordinal(optical, physical, accepted, extra, domain):
    """Create a total order without comparing magnitudes from unrelated score scales."""
    if np.any(accepted & extra & domain):
        raise ValueError("The primary and supplementary tiers must be disjoint")
    ranks = np.full(domain.shape, -np.inf)
    remaining = int(domain.sum())
    for mask, score in ((accepted, optical), (extra, physical), (~(accepted | extra), optical)):
        cells = np.flatnonzero(domain & mask)
        values = score.ravel()[cells]
        if not np.isfinite(values).all():
            raise ValueError("Non-finite eligible ranking value")
        order = np.argsort(-values.astype(float), kind="stable")
        ranks.flat[cells[order]] = np.arange(remaining, remaining-len(cells), -1)
        remaining -= len(cells)
    return ranks


def replay(case, args, archive, scans, detector, tables, n20):
    """Rebuild only triggered scenes. Reproduce the parent masks before making an equal-budget comparison."""
    view, cloud, inventory, masks, products = archive
    scan = scans[case["scan_utc"]]
    win = Window(**case["window"])
    cfg = SimpleNamespace(archive=view, cloud_dir=cloud, land_zip=args.land_zip, modis_zip=tables["modis"])
    info, a = seasonal_benchmark.sample(case, cfg, [n20 or tables["viirs-snpp"]], inventory, masks)
    if info["clm_sha256"] != case["clm_sha256"]:
        raise ValueError("Unexpected CLM")
    features = {k: a[k] for k in ("fine", "coarse", "hot", "peak", "eligible", "spatial", "temporal", "edge")}
    score, optical, _ = daylight.detect(features, daylight_channels.reflectance(scan, win), detector)
    physical = a["hot"] > detector[0]["baseline"]["cutoff"]
    owned = seasonal_benchmark.core_domain(optical.shape, win, Window(**case["core"]))
    a["owned"] = owned & seasonal_benchmark.catalog_mask(a, args.countries)
    valid = a["eligible"] & a["owned"]
    if n20:
        polar_transfer.other_references(a, scan, win, inventory, n20, tables["viirs-snpp"], tables["modis"])
    else:
        night_benchmark.auxiliary_matches(a, scan, win, inventory, tables)
    for method, active in (("optical", optical), ("baseline", physical)):
        if codes(active & valid, case["window"]) != case["native"]["alarms"][method]:
            raise ValueError(f"Native {method} positions changed")
    # The actual decision uses the whole study core, including cells outside FHS coverage.
    ranking = ordinal(score, a["hot"], optical, physical & ~optical, valid)
    fhs, good = seasonal_benchmark.read_fhs(products[clm_scan_key(scan)], scan, win)
    common = valid & good
    old = case["common"]
    if codes(common & a["positive"], case["window"]) != old["positives"]:
        raise ValueError("Common reference cells changed")
    for method, active in (("fhs", fhs), ("optical", optical), ("baseline", physical)):
        if (codes(active & common, case["window"]) != old["alarms"][method]
                or paired_metrics.measure({method: active}, a, common)[method] != old["methods"][method]):
            raise ValueError(f"{method} common support changed")
    original = paired_metrics.equal_alerts(score, fhs, common)
    if codes(original, case["window"]) != old["equal"]["optical_fhs"]["codes"]:
        raise ValueError("Cannot reproduce the original optical ranking")
    matched = paired_metrics.equal_alerts(ranking, fhs, common)
    if matched is None:
        raise ValueError("Insufficient ranked cells")
    return dict(codes=codes(matched, case["window"]),
                candidate=paired_metrics.measure({"candidate": matched}, a, common)["candidate"])


def matched_case(case, release):
    common = case["common"]
    methods = {"fhs": common["methods"]["fhs"]}
    alarms = {"fhs": common["alarms"]["fhs"]}
    entries = {"candidate": release}
    if case["phase"] == "day":
        entries.update(optical=common["equal"]["optical_fhs"], thermal=common["equal"]["fhs"])
    for method, entry in entries.items():
        methods[method], alarms[method] = entry["candidate"], entry["codes"]
    for name, cells in alarms.items():
        if (len(set(cells)) != len(cells) or len(cells) != methods["fhs"]["alerts"]
                or len(cells) != methods[name]["alerts"]
                or len(set(cells) & set(common["positives"])) != methods[name]["exact"]):
            raise ValueError("Inconsistent per-core budget or hit count")
    return dict(scan_utc=case["scan_utc"], phase=case["phase"], region=case["region"],
                control=case["control"], triggered=native.dense_scene(
                    set(case["native"]["alarms"]["baseline"]), set(case["native"]["alarms"].get("optical", []))),
                common=dict(methods=methods, alarms=alarms, positives=common["positives"]))


def compare(cases):
    results = paired_metrics.summarize(night_benchmark.combine(cases, "common"), baseline="fhs")
    results.pop("promotion")
    results.update(comparison=ORDER, scored_cores=len(cases),
                   usable_cores=sum(c["common"]["methods"]["fhs"]["eligible"] > 0 for c in cases),
                   positive_budget_cores=sum(c["common"]["methods"]["fhs"]["alerts"] > 0 for c in cases),
                   triggered=sum(c["triggered"] for c in cases))
    if len({v["alerts"] for v in results["methods"].values()}) > 1:
        raise ValueError("Unequal pooled workload")
    return results


def run(args):
    dest = args.root / "native"
    if (dest / "paired.json").exists() or (dest / "paired.csv").exists():
        raise FileExistsError("Refusing to replace a completed comparison")
    primary = args.refs / "march_transfer_windows.json"
    alternate = args.refs / "noaa20_march_windows.json"
    original, second = (json.loads(path.read_bytes()) for path in (primary, alternate))
    args.inventory = args.refs / "march_transfer_inventory.json"
    targets, other = args.refs / "firms_202403_targets.json", args.refs / "firms_noaa20_2024.json"
    daylight_model, night_model, hashes = native.load_profiles(args.root)
    for name, path in (("inventory", args.inventory), ("firms", targets), ("admin_0", args.countries)):
        if sha256(path) != original["sources"]["day"][name]:
            raise ValueError(f"Different {name} input")
    if (daylight_model[0]["land"] != sha256(args.land_zip) or second["sources"]["registry"] != sha256(other)
            or second["sources"]["parent"] != sha256(primary)):
        raise ValueError("Reference or geography changed")
    tables = verified_catalog(json.loads(targets.read_bytes())["tables"], args.catalog_root)
    files = polar_transfer.verified_files(other, args.catalog_root)
    archive = seasonal_benchmark.frozen_archive(args)
    scans = {s.start.isoformat(): s for s in archive[2]}
    results = dict(independent=False, source=sha256(Path(__file__)), release=hashes, ranking=ORDER,
                   interpretation="Post-selection March comparison only. No independent promotion.", panels={})
    rows = []
    with TemporaryDirectory(prefix="fy4-release-") as tmp:
        by_sensor = {}
        for key, source in (("modis", [p for p in tables if p.name.startswith("modis_")]),
                            ("viirs-snpp", [p for p in tables if p.name.startswith("viirs-snpp_")]),
                            ("n20", files)):
            path = Path(tmp) / (key + ".csv")
            polar_transfer.period_table(source, path)
            by_sensor[key] = path
        for tag, plan, sensor in (("march", primary, "S-NPP"), ("noaa20", alternate, "NOAA-20")):
            for phase, directory in (("day", "daylight"), ("night", "night_consensus")):
                folder = args.root / directory / tag
                receipt = folder / "audit.json"
                audit = json.loads(receipt.read_bytes())
                expected = hashes["day"] if phase == "day" else night_model[0]["primary_profile_sha256"]
                if (audit["detector_sha256"] != expected or audit["plan_sha256"] != sha256(plan)
                        or audit["independent"] or audit["phase"] != phase):
                    raise ValueError("Wrong comparison receipt")
                group, checksums = [], {}
                for i, meta in enumerate(audit["cores"]):
                    path = folder / "data" / f"{i:03d}.json"
                    record = json.loads(path.read_bytes())
                    case = record["case"]
                    if (record["plan"] != audit["plan_sha256"] or meta["stage"] != "retrospective"
                            or any(case[k] != v for k, v in meta.items() if k != "stage")):
                        raise ValueError("Different comparison checkpoint")
                    checksums[path.name] = sha256(path)
                    if case["status"] == "joint_zero":
                        continue
                    flags = case["native"]["alarms"]
                    if phase == "day" and native.dense_scene(set(flags["baseline"]), set(flags["optical"])):
                        pick = replay(case, args, archive, scans, daylight_model, by_sensor,
                                      by_sensor["n20"] if tag == "noaa20" else None)
                        print(sensor, i, case["scan_utc"], "reproduced", flush=True)
                    else:
                        key = "optical_fhs" if phase == "day" else "fhs"
                        pick = case["common"]["equal"][key]
                    group.append(matched_case(case, pick))
                result = compare(group)
                published = audit["matched"]["fhs"]["methods"]
                if (result["methods"]["fhs"] != published["fhs"] or
                        result["methods"]["thermal" if phase == "day" else "candidate"] != published["candidate"]
                        or (phase == "day" and result["methods"]["optical"] != audit["optical_at_fhs"]["methods"]["candidate"])):
                    raise ValueError("Cannot reproduce published matched controls")
                result.update(receipt=sha256(receipt), checkpoints=checksums,
                              regions={area: compare([c for c in group if c["region"] == area])
                                       for area in ("north", "se_asia")})
                results["panels"][sensor + "_" + phase] = result
                for label, data in (("all", result), *result["regions"].items()):
                    for method, metrics in data["methods"].items():
                        rows.append(dict(sensor=sensor, phase=phase, region=label, method=method,
                                         usable_cores=data["usable_cores"], active_cores=data["positive_budget_cores"],
                                         **metrics))
    with TemporaryDirectory(dir=dest) as tmp:
        output = Path(tmp)
        write_records(output / "paired.csv", rows)
        save(output / "paired.json", dict(results, table_sha256=sha256(output / "paired.csv")))
        for name in ("paired.csv", "paired.json"):
            (output / name).rename(dest / name)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "refs", "archive", "drop", "land-zip", "countries"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--verify-bytes", action="store_true")
    cli.add_argument("--catalog-root", type=Path)
    run(cli.parse_args())
