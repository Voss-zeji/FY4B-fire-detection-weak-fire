"""Audit frozen detector transfer to an already visited month. Never issue an acceptance verdict."""

from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from module1.native_sampling import overlaps
from module1.native_validation import save
from module1.observations import FULL_SIZE, Window
from module1.rule import parse_utc, write_records
from module1.viirs_clear_support import sha256
from . import daylight_benchmark as day, night_benchmark as night, seasonal_benchmark as season
from .fhs_inventory import STAMP, PRODUCTS
from .fhs_replay import input_parser, subset_catalog, verified_catalog


DAYS = range(19, 29)
REGIONS = ("north", "se_asia")


def inventory(support, drop, destination):
    """Bind only the March bytes in the original receipt, including the exact duplicate-file choices."""
    previous = json.loads(support.read_bytes())
    expected = previous["archive_sha256"]
    if previous["pairs"] != 240 or len(expected) != 4 * previous["pairs"]:
        raise ValueError("Expected the published March archive")
    if destination.exists():
        raise FileExistsError("Inventory already exists")
    files = {}
    for index, (rel, checksum) in enumerate(sorted(expected.items()), 1):
        path = (drop / rel).resolve()
        if not path.is_relative_to(drop.resolve()) or "_NOM_202403" not in path.name:
            raise ValueError(f"Unexpected file in March receipt: {rel}")
        if "_FDI-" in path.name:
            kind = "FDI_2000M" if "_2000M_" in path.name else "FDI_4000M"
        else:
            kind, = [p for p in ("FHS", "CLM") if f"_{p}-" in path.name]
        before = path.stat()
        if sha256(path) != checksum or (before.st_size, before.st_mtime_ns) != (
                path.stat().st_size, path.stat().st_mtime_ns):
            raise ValueError(f"Changed original observation: {rel}")
        files[rel] = dict(kind=kind, size=before.st_size, modified_ns=before.st_mtime_ns, sha256=checksum)
        if index % 40 == 0:
            print(index, "/", len(expected), "original hashes verified", flush=True)
    if Counter(v["kind"] for v in files.values()) != {k: 240 for k in PRODUCTS}:
        raise ValueError("Unbalanced March inputs")
    save(destination, dict(support_sha256=sha256(support), files=files))


def prior_windows(support, previous, inference):
    """Prior viewing is tagged only after selection. No scores or cloud classes enter ranking."""
    seen = defaultdict(list)
    for row in support["screening"]:
        when = datetime.strptime(row["start"], STAMP).replace(tzinfo=timezone.utc)
        seen[when].append(("coverage", Window(**row["window"])))
    for row in support["cases"] + previous["cases"]:
        when = parse_utc(row["scan_utc"])
        if when.strftime("%Y%m") == "202403":
            seen[when].append(("previous_window", Window(**row["window"])))
    for tile in inference["tiles"]:
        seen[parse_utc(inference["scan_utc"])].append(("example", Window(**tile["window"])))
    return seen


def sampling_context(stamp, times):
    history = [n for n in range(1, 11) if stamp - timedelta(days=n) in times]
    preceding = [n for n in (15, 30, 45, 60) if stamp - timedelta(minutes=n) in times]
    following = stamp + timedelta(minutes=15) in times
    return dict(history_days=len(history), history_offsets=history, preceding_minutes=preceding,
                following_clock=following, complete_context=len(history) >= 3 and len(preceding) == 4 and following)


def take_daily(rows, times, seen):
    groups = defaultdict(list)
    for row in rows:
        groups[parse_utc(row["scan_utc"])].append(row)
    if not groups:
        return []

    def priority(stamp):
        support = sum(r["catalog_cells_pre_screen"] for r in groups[stamp] if not r["control"])
        return -support, stamp

    stamp = min(groups, key=priority)
    context = sampling_context(stamp, times)
    result = []
    for row in groups[stamp]:
        win = Window(**row["window"])
        exposure = sorted({kind for kind, other in seen.get(stamp, ()) if overlaps(win, other)})
        result.append(dict(row, **context, previous_same_scan=exposure,
                           previous_location=any(overlaps(win, other) for items in seen.values() for _, other in items)))
    return result


def sources(args, example):
    return dict(day=day.dependencies(args, example), night=night.sources(args, example),
                support=sha256(args.support), previous=sha256(args.previous), inference=sha256(args.example),
                audit_code=sha256(Path(__file__)))


def register(args, archive, tables):
    _, _, scans, masks, products = archive
    times = {s.start for s in scans}
    if len(times) != 240 or any(s.strftime("%Y%m") != "202403" for s in times):
        raise ValueError("Only the 240 published March 2024 scans may enter this replay")
    seen = prior_windows(*(json.loads(p.read_bytes()) for p in (args.support, args.previous, args.example)))
    viirs = [p for p in tables if p.name.startswith("viirs-snpp_")]
    fire = season.catalog(viirs, scans[0], "2024-03-19", "2024-03-28")
    cases, unavailable = [], []
    for phase in ("day", "night"):
        stamps = [s.strftime(STAMP) for s in sorted(times) if s.day in DAYS and
                  ((s.hour < 12) == (phase == "day")) and sampling_context(s, times)["history_days"] >= 3]
        for region in REGIONS:
            rows = season.select_windows(fire, scans, masks, products, stamps, region, phase)
            for date in DAYS:
                selected = take_daily([r for r in rows if parse_utc(r["scan_utc"]).day == date], times, seen)
                if not selected:
                    unavailable.append(dict(region=region, phase=phase, day=date))
                cases.extend(selected)
    cases.sort(key=lambda r: (r["scan_utc"], r["region"], r["core"]["row"], r["core"]["col"]))
    keys = {(r["scan_utc"], r["core"]["row"], r["core"]["col"]) for r in cases}
    if len(keys) != len(cases) or not cases:
        raise ValueError("Duplicate or empty transfer cores")
    payload = dict(independent=False, sources=sources(args, scans[0]), cases=cases, unavailable=unavailable,
        scope="Retrospective March 2024 stress test. No promotion or official superiority decision. "
              "All designated August/September dates remain excluded.",
        selection="March 19-28, UTC before noon for day and after noon for night. At least three prior days "
                  "at the same nominal scan time. Per phase, region and date, maximize unique S-NPP cells "
                  "in up to three enriched 128-cell cores, ties earlier UTC. Include the assigned empty control. "
                  "Selection uses real line clocks, geometry and S-NPP only. No replacements for zero DN or cloud.",
        diagnostics="Report full cohort, absence of prior expanded-window overlap, complete short history "
                    "plus competing next scan, and exclusion around previously used training, calibration and "
                    "development locations. UTC-date intervals are descriptive; repeated sites can be correlated.")
    save(args.plan, payload)
    print("Registered", Counter((r["phase"], r["region"]) for r in cases), "unavailable", unavailable)


def persistence(cases, *, hours=30):
    """Sensitivity only: link adjacent reference cells observed up to 30 hours apart."""
    keys = [(row["scan_utc"], cell) for row in cases for cell in row["native"]["positives"]]
    if not keys:
        return dict(hours=hours, reference=0, clusters=0, multiple_dates=0, detected={})
    if len(keys) != len(set(keys)):
        raise ValueError("Repeated reference cell at the same scan")
    seconds = np.asarray([parse_utc(t).timestamp() for t, _ in keys])
    y, x = divmod(np.asarray([cell for _, cell in keys], dtype=np.int64), FULL_SIZE)
    points = np.column_stack(((seconds - seconds.min()) / (hours * 3600), y, x))
    pairs = cKDTree(points).query_pairs(1., p=np.inf, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs), dtype=bool), (pairs[:, 0], pairs[:, 1])),
                       shape=(len(keys), len(keys)))
    total, labels = connected_components(graph, directed=False)
    dates = defaultdict(set)
    for label, (stamp, _) in zip(labels, keys, strict=True):
        dates[label].add(stamp[:10])
    detected = {}
    for name in cases[0]["native"]["alarms"]:
        hits = {(c["scan_utc"], n) for c in cases for n in c["native"]["alarms"][name]}
        detected[name] = len({labels[i] for i, key in enumerate(keys) if key in hits})
    return dict(hours=hours, reference=len(keys), clusters=int(total), largest=int(np.bincount(labels).max()),
                multiple_dates=sum(len(v) > 1 for v in dates.values()), detected=detected)


def sensitivity(cases):
    """Pool the same fixed predictions under prespecified support restrictions."""
    subsets = {
        "no_earlier_same_scan_overlap": [r for r in cases if not r["previous_same_scan"]],
        "no_earlier_location_overlap": [r for r in cases if not r["previous_location"]],
        "complete_context": [r for r in cases if r["complete_context"]],
        "incomplete_context": [r for r in cases if not r["complete_context"]],
    }
    rows = []
    for label, subset in subsets.items():
        for domain, comparator in (("native", None), ("common", None), ("common", "fhs")):
            merged = night.combine(subset, domain, comparator)
            if not merged:
                continue
            n = len(subset) if not comparator else sum(comparator in r[domain]["equal"] for r in subset)
            for name in merged[0]["methods"]:
                rows.append(dict(group=label, domain="equal_fhs" if comparator else domain,
                                 method=name, cores=n, scans=len(merged),
                                 **season.aggregate([s["methods"][name] for s in merged])))
    if cases:
        records = night.combine(cases, "novel")
        for name in records[0]["methods"]:
            rows.append(dict(group="outside_fitting_locations", domain="novel", method=name, cores=len(cases),
                             scans=len(records), **season.aggregate([s["methods"][name] for s in records])))
    return rows


def coverage(cases):
    """Distinguish valid paired coverage from the trivial zero-budget match on an empty mask."""
    result = {}
    for area in REGIONS:
        group = [r for r in cases if r["region"] == area]
        scored = [r for r in group if r["status"] == "scored"]
        common = [r for r in scored if r["common"]["methods"]["fhs"]["eligible"]]
        matched = [r for r in common if "fhs" in r["common"]["equal"]]
        result[area] = dict(requested_dates=len(DAYS), dates=len({r["scan_utc"][:10] for r in group}),
                            cores=len(group), status=dict(Counter(r["status"] for r in group)),
                            controls=sum(r["control"] for r in group),
                            complete_context=sum(r["complete_context"] for r in group),
                            earlier_same_scan=sum(bool(r["previous_same_scan"]) for r in group),
                            earlier_location=sum(r["previous_location"] for r in group),
                            empty_common_cores=len(scored) - len(common), nonempty_common_cores=len(common),
                            common_eligible=sum(r["common"]["methods"]["fhs"]["eligible"] for r in common),
                            nonempty_paired_cores=len(matched),
                            active_fhs_cores=sum(r["common"]["methods"]["fhs"]["alerts"] > 0 for r in matched))
    return result


def report(args, cases, plan):
    targets = [r for r in plan["cases"] if r["phase"] == args.phase]
    for case, target in zip(cases, targets, strict=True):
        if case["status"] not in ("scored", "joint_zero") or any(case[k] != v for k, v in target.items()):
            raise ValueError("Unaccounted registered core")
    scored = [r for r in cases if r["status"] == "scored"]
    if not cases:
        raise ValueError("No March windows for this phase")
    with TemporaryDirectory(dir=args.output) as tmp:
        folder = Path(tmp)
        writer = SimpleNamespace(**vars(args))
        writer.output, writer.known = folder, True
        results = [dict({k: v for k, v in r.items() if k not in ("novel", "supplemental")},
                        stage="retrospective") for r in cases]
        (day.report if args.phase == "day" else night.report)(writer, results)
        audit = json.loads((folder / "audit.json").read_bytes())
        if audit["independent"] or "fhs_superiority" in audit or any(
                "eligible_for_promotion" in section or "promotion" in section for section in audit["primary"].values()):
            raise ValueError("Retrospective cases cannot receive an acceptance verdict")
        audit.update(phase=args.phase, scope=plan["scope"], registration_commit=args.registration_commit,
                     unavailable=[r for r in plan["unavailable"] if r["phase"] == args.phase],
                     transfer_sha256=sha256(Path(__file__)), coverage=coverage(cases),
                     persistence=persistence(scored))
        if args.phase == "day":
            audit["supplemental"] = dict(domain="CLM=2 and DQF=1 only, separate from all strict-domain reports",
                                         profile_sha256=sha256(args.probable_profile),
                                         scans=night.combine(scored, "supplemental"))
        for filename, rows in (("sensitivity.csv", sensitivity(scored)),
                               ("candidates.csv", [p for c in scored for p in c["candidates"]])):
            if rows:
                write_records(folder / filename, rows)
                audit["tables_sha256"][filename] = sha256(folder / filename)
        save(folder / "receipt.json", audit)
        for name in (*audit["tables_sha256"], "audit.json"):
            source = folder / ("receipt.json" if name == "audit.json" else name)
            dest = args.output / name
            if dest.exists():
                if sha256(source) != sha256(dest):
                    raise FileExistsError(f"Do not overwrite a different report: {dest}")
            else:
                source.rename(dest)


def evaluate(args, archive, tables, controls, detectors, plan):
    view, cloud, scans, _, _ = archive
    by_time = {s.start.isoformat(): s for s in scans}
    cache = args.output / "data"
    cache.mkdir(parents=True, exist_ok=True)
    digest = sha256(args.plan)
    targets = [r for r in plan["cases"] if r["phase"] == args.phase]
    results = []
    with TemporaryDirectory(prefix="fy4-transfer-") as tmp:
        subsets = {}
        for i, row in enumerate(targets):
            path = cache / f"{i:03d}.json"
            if path.is_file():
                saved = json.loads(path.read_bytes())
                if saved["plan"] != digest or not all(saved["case"][k] == v for k, v in row.items()):
                    raise ValueError("Unrelated checkpoint")
                results.append(saved["case"])
                continue
            scan = by_time[row["scan_utc"]]
            date = scan.start.date()
            if date not in subsets:
                dest = Path(tmp) / date.isoformat()
                dest.mkdir()
                subsets[date] = subset_catalog(tables, dest, date)
            refs = subsets[date]
            if args.phase == "day":
                case = day.fresh_core(row, scan, args, archive, refs, detectors["day"], controls,
                                      detectors["supplemental"])
            else:
                config = SimpleNamespace(archive=view, cloud_dir=cloud, land_zip=args.land_zip,
                                         countries=args.countries, modis_zip=refs["modis"])
                case = night.fresh_core(row, scan, config, refs, archive, detectors["night"], controls)
            with TemporaryDirectory(dir=cache) as scratch:
                pending = Path(scratch) / path.name
                save(pending, dict(plan=digest, case=case))
                pending.rename(path)
            results.append(case)
            print(args.phase, i+1, "/", len(targets), row["scan_utc"], case["status"], flush=True)
    report(args, results, plan)


def main():
    cli = input_parser(__doc__)
    for name in ("profile", "thermal-profile", "night-profile", "day-profile", "probable-profile",
                 "support", "previous", "example", "countries", "inventory", "plan"):
        cli.add_argument("--" + name, type=Path, required=True)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--inventory-only", action="store_true")
    mode.add_argument("--register", action="store_true")
    mode.add_argument("--phase", choices=("day", "night"))
    cli.add_argument("--registration-commit")
    cli.add_argument("--verify-bytes", action="store_true")
    args = cli.parse_args()
    if args.inventory_only:
        inventory(args.support, args.drop, args.inventory)
        return
    if args.register and args.plan.exists():
        cli.error("Registration already exists")
    if args.phase:
        if (args.output / "audit.json").exists():
            cli.error("Use a new output path for an already completed replay")
        args.registration_commit = night.committed_plan(args.plan, args.registration_commit)
    manifest = json.loads(args.inventory.read_bytes())
    receipt = json.loads(args.support.read_bytes())
    if (manifest["support_sha256"] != sha256(args.support)
            or {k: v["sha256"] for k, v in manifest["files"].items()} != receipt["archive_sha256"]
            or receipt["targets_sha256"] != sha256(args.targets)):
        raise ValueError("Different March archive or reference tables")
    archive = season.frozen_archive(args)
    tables = verified_catalog(json.loads(args.targets.read_bytes())["tables"], args.catalog_root)
    profile = season.local_calibration.checked_profile(args.profile, args.land_zip)
    thermal = season.thermal_context.checked_profile(args.thermal_profile, args.land_zip)
    policy = json.loads(args.lock.read_bytes())
    if season.fingerprints(args) != policy["sources"] or thermal["previous_lock_sha256"] != sha256(args.lock):
        raise ValueError("Control models changed")
    detectors = dict(day=day.daylight.load_detector(args.day_profile),
                     night=night.night.load_detector(args.night_profile),
                     supplemental=day.probable_clear.load_detector(args.probable_profile, args.day_profile))
    for phase in ("day", "night"):
        lock = detectors[phase][0]
        if (lock["parent"] != sha256(args.profile) or
                any(r["scan_utc"].startswith("2024-03") for r in lock["inputs"].values())):
            raise ValueError("Parent mismatch or March model fitting overlap")
    controls = (profile, thermal, policy, season.load_bundle(args))
    if args.register:
        register(args, archive, tables)
    else:
        plan = json.loads(args.plan.read_bytes())
        if plan["independent"] is not False or plan["sources"] != sources(args, archive[2][0]):
            raise ValueError("Registration changed or invalid retrospective status")
        evaluate(args, archive, tables, controls, detectors, plan)


if __name__ == "__main__":
    main()
