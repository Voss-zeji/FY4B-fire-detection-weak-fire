"""Freeze non-March comparison windows and replay native FY-4B decisions on fixed cores."""

from collections import Counter, defaultdict
from datetime import timedelta
from functools import lru_cache
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import shapefile
import shapely
from shapely.geometry import shape

from module1 import local_calibration, local_evidence, thermal_context
from module1.compare import one_cell_hits
from module1.context_detector import aggregate, decisions, fingerprints, load_bundle, positions
from module1.fhs import read_fhs
from module1.input_inventory import check_l1, thermal_window_quality
from module1.inland import buffered_land
from module1.native_sampling import catalog
from module1.native_validation import save
from module1.observations import FULL_SIZE, Window, clm_scan_key, nav_tile
from module1.rule import write_records
from module1.viirs_clear_support import sha256
from . import paired_metrics
from .fhs_inventory import COUNTRIES, STAMP, index_files, inspect_metadata
from .fhs_replay import input_parser, pair_batches, paired_inputs, subset_catalog, verified_catalog
from .independent_windows import select_windows, validate_isolation
from .reference_events import group_events
from .regional_samples import sample


# Selected from catalog times and view geometry alone. Earlier days provide causal background.
PERIODS = {
    "202404": ("se_asia", 26, ("0545", "0700", "0645", "0630", "0600"),
               ("1815", "1800", "1915", "1900", "1845")),
    "202407": ("north", 5, ("0400", "0345", "0500", "0445", "0430"),
               ("1745", "1730", "1715", "1830", "1815")),
}
COUNTRY_CODES = {"China": "CHN", "Myanmar": "MMR", "Thailand": "THA", "Mongolia": "MNG",
                 "Kazakhstan": "KAZ", "Russian_Federation": "RUS", "Cambodia": "KHM",
                 "Vietnam": "VNM", "Indonesia": "IDN", "Malaysia": "MYS"}


@lru_cache(maxsize=1)
def catalog_land(countries):
    """Restrict validation only to national tables present for both sensors."""
    if set(COUNTRY_CODES) != set(COUNTRIES):
        raise ValueError("Update the geographic mask to match the registered FIRMS tables")
    with ZipFile(countries) as z, shapefile.Reader(
            shp=BytesIO(z.read("ne_10m_admin_0_countries.shp")),
            dbf=BytesIO(z.read("ne_10m_admin_0_countries.dbf"))) as source:
        footprints = {r.record.ADM0_A3: shape(r.shape.__geo_interface__) for r in source.iterShapeRecords()
                      if r.record.ADM0_A3 in COUNTRY_CODES.values()}
    if set(footprints) != set(COUNTRY_CODES.values()):
        raise ValueError("Missing country polygon")
    polygon = shapely.union_all([g if g.is_valid else shapely.make_valid(g) for g in footprints.values()])
    shapely.prepare(polygon)
    return polygon


def catalog_mask(a, countries):
    # Retain a buffer at the outer boundary of the catalog, including unknown neighboring countries.
    return buffered_land(shapely.contains_xy(catalog_land(countries), a["lon"], a["lat"]), margin_cells=1)


def schedule():
    for month, (region, day, dates, nights) in PERIODS.items():
        for phase, times in (("day", dates), ("night", nights)):
            for offset, hhmm in enumerate(times):
                yield month, region, phase, f"{month}{day+offset:02d}{hhmm}00"


def inventory(drop, dest):
    """Check headers and bind all paired source bytes. No FHS decisions or radiances are decoded."""
    report = {"files": {}, "months": {}}
    for month in PERIODS:
        db = index_files([drop], month)
        totals, invalid = Counter(), []
        for group in db.values():
            for kind, files in group.items():
                for path in files:
                    info = inspect_metadata(path, kind)
                    if info["status"] != "metadata_ok":
                        invalid.append(info)
                    else:
                        totals[kind] += 1
        paths, _ = pair_batches(db, month + "01000000", month + "31235959")
        expected = 136 if month == "202404" else 128
        if any(len(group) != expected for group in paths.values()):
            raise ValueError(f"Incomplete {month} archive: {totals}, {invalid[:3]}")
        report["months"][month] = dict(header_counts=totals, pairs=expected, excluded=invalid)
        for kind, group in paths.items():
            for path in group:
                if kind.startswith("FDI"):
                    fine = kind == "FDI_2000M"
                    check_l1(path, 1 if fine else 2, (7,) if fine else (7, 13))
                stat = path.stat()
                digest = sha256(path)
                if (stat.st_size, stat.st_mtime_ns) != (path.stat().st_size, path.stat().st_mtime_ns):
                    raise ValueError(f"Still downloading: {path}")
                report["files"][path.relative_to(drop).as_posix()] = dict(
                    kind=kind, size=stat.st_size, modified_ns=stat.st_mtime_ns, sha256=digest)
            print(month, kind, len(group), "checksums complete", flush=True)
    save(dest, report)


def frozen_archive(args):
    record = json.loads(args.inventory.read_bytes())
    paths = {}
    for relative, expected in record["files"].items():
        path = (args.drop / relative).resolve()
        if not path.is_relative_to(args.drop.resolve()):
            raise ValueError(f"Outside archive: {relative}")
        stat = path.stat()
        if stat.st_size != expected["size"] or (
                (args.verify_bytes or stat.st_mtime_ns != expected["modified_ns"])
                and sha256(path) != expected["sha256"]):
            raise ValueError(f"Archive input changed: {relative}")
        paths.setdefault(expected["kind"], []).append(path)
    view, cloud, pairs, masks, products = paired_inputs(args.archive, paths)
    if not (pairs.keys() == masks.keys() == products.keys()) or len(pairs) * 4 != len(record["files"]):
        raise ValueError("Different or repeated L1/CLM/FHS identities")
    return view, cloud, list(pairs.values()), masks, products


def digests(args, scan):
    inputs = (args.targets, args.profile, args.thermal_profile, args.lock, args.inventory,
              Path(__file__), Path(paired_metrics.__file__))
    receipt = dict(zip(("firms", "profile", "thermal_context", "control_lock", "inventory",
                        "benchmark", "metrics"), (sha256(p) for p in inputs), strict=True))
    receipt["admin_0"] = sha256(args.countries)
    receipt["navigation"] = {}
    for scale in (1, 2):
        path, _ = nav_tile(args.archive, scan, Window(0, 0, 16, 16), scale)
        receipt["navigation"][path.relative_to(args.archive).as_posix()] = {
            "bytes": path.stat().st_size, "sha256": sha256(path)}
    return receipt


def register(args, tables, archive):
    _, _, scans, masks, products = archive
    by_time = {s.start.strftime(STAMP): s for s in scans}
    viirs = [p for p in tables if p.name.startswith("viirs-snpp_")]
    cases, missing = [], []
    fires = {m: catalog(viirs, scans[0], m[:4] + "-" + m[4:] + "-01", m[:4] + "-" + m[4:] + "-30")
             for m in PERIODS}
    stamps = {s.start for s in scans}
    for month, region, phase, token in schedule():
        scan = by_time.get(token)
        if scan is None:
            raise ValueError(f"Missing target time {token}")
        prior = [m for m in (15, 30, 45, 60) if scan.start - timedelta(minutes=m) in stamps]
        history = sum(scan.start - timedelta(days=n) in stamps for n in range(1, 11))
        selected = select_windows(fires[month], scans, masks, products, [token], region, phase)
        if not selected:
            missing.append(dict(scan=token, reason="no_geometric_reference"))
        for row in selected:
            cases.append(dict(row, history_days=history, preceding_minutes=prior))
        print(token, phase, len(selected), sum(r["catalog_cells_pre_screen"] for r in selected), flush=True)
    validate_isolation(cases, {"2024-03", "2026-03"})
    keys = {(r["scan_utc"], r["core"]["row"], r["core"]["col"]) for r in cases}
    if len(keys) != len(cases) or not cases:
        raise ValueError("Duplicate or empty independent cores")
    save(args.plan, dict(sources=digests(args, scans[0]), cases=cases, unavailable=missing,
         catalog_geography=dict(codes=COUNTRY_CODES, outer_buffer_cells=1,
             source="https://naturalearth.s3.amazonaws.com/10m_cultural/ne_10m_admin_0_countries.zip"),
         calendar=list(schedule()), selection="Fixed 128x128 cores with a 16-pixel halo. Up to 3 VIIRS-enriched "
         "cores and one catalog-empty control per scan. Reference-only preselection. No replacement after scoring.",
         isolation="Training/calibration/development in March 2026. Previously examined March 2024 excluded. "
         "All Apr/Jul 2024 windows are test only. Proxy events within 30 minutes never cross these periods. "
         "Coordinates can recur across seasons. Date clusters can share persistent fire sources.",
         acceptance="By phase across all scheduled native cores, including controls. Background alerts <=0.1%, "
         "exact hits >=110% of the calibrated physical baseline and no loss within one cell. "
         "Require supported references and backgrounds in both regions. FHS paired domain reported separately.",
         equal_work="Secondary diagnostic only. Rank candidate at each comparator's observed alert count "
         "per core, without using reference labels. Skip and count insufficient finite scores."))


def operating_points(a, phase, profile, thermal, policy, bundle):
    spec = profile["phase"][phase]
    pick, base = spec["selected"], spec["baseline"]
    fields = local_evidence.scores(a, phase, spec["model"])
    score = fields[pick["name"]]
    prior = decisions(a, phase, policy, bundle)
    physical = a["hot" if phase == "day" else "peak"]
    baseline = a["eligible"] & (physical > base["cutoff"])
    if not np.array_equal(baseline, prior["baseline"][0]):
        raise ValueError("Recomputed physical baseline differs from the locked comparator")
    other = thermal["phase"][phase]
    previous = thermal_context.scores(a, other["model"])[other["selected"]["name"]]
    flags = dict(candidate=a["eligible"] & (score > pick["cutoff"]), baseline=baseline,
                 thermal_context=previous > other["selected"]["cutoff"],
                 earlier=prior["previous"][0], mixed=prior["candidate"][0],
                 adaptive=prior["adaptive_thermal_1000"][0], image_unet=prior["raw_unet_1000"][0],
                 feature_unet=prior["unet_1000"][0], swin_unet=prior["swin_unet_1000"][0])
    return score, flags, pick


def core_domain(shape, win, core):
    y, x = core.row - win.row, core.col - win.col
    if min(y, x, win.height-y-core.height, win.width-x-core.width) < local_evidence.HALO:
        raise ValueError("Insufficient replay context")
    owned = np.zeros(shape, bool)
    owned[y:y+core.height, x:x+core.width] = True
    return owned


def scored_core(case, scan, config, viirs, archive, models):
    _, _, scans, masks, products = archive
    win = Window(**case["window"])
    core = Window(**case["core"])
    qc = thermal_window_quality(scan, win)
    key = clm_scan_key(scan)
    if products[key].name != case["fhs"]:
        raise ValueError("Unexpected official comparison product")
    if qc["zero_dn_window"]:
        return dict(case, quality=qc, status="joint_zero")
    info, a = sample(case, config, viirs, scans, masks)
    score, flags, pick = operating_points(a, case["phase"], *models)
    fhs, good = read_fhs(products[key], scan, win)
    owned = core_domain(good.shape, win, core)
    coverage = catalog_mask(a, config.countries)
    info["outside_catalog"] = int((owned & a["eligible"] & ~coverage).sum())
    info["outside_catalog_alerts"] = int((owned & flags["candidate"] & ~coverage).sum())
    owned &= coverage
    panel = a["panel"] & owned
    valid = panel & a["valid"]
    cloudy = int((panel & a["cloudy"]).sum())
    # Replace expanded-window support with exactly the owned counts.
    info.update(status="scored", quality=qc, cloud_fraction=cloudy / int(valid.sum()) if valid.any() else None,
                catalog_cloud=int((a["catalog"] & a["cloudy"] & owned).sum()),
                counts={k: int((a[k] & owned).sum()) for k in info["counts"]})
    info["candidates"] = positions(a, flags["candidate"] & owned, score, win,
                                   case["scan_utc"], case["phase"], pick)
    for record in info["candidates"]:
        loc = record["row_2km"]-win.row, record["col_2km"]-win.col
        record.update(region=case["region"], control=case["control"], cloud_edge=int(a["edge"][loc]),
                      weak=int(a["weak"][loc]), viirs=int(a["positive"][loc]),
                      fhs=int(fhs[loc]) if good[loc] else "")

    def codes(mask):
        y, x = np.nonzero(mask)
        return ((y + win.row)*FULL_SIZE + x + win.col).tolist()

    for name, support in (("native", owned), ("common", owned & good)):
        active = flags if name == "native" else dict(flags, fhs=fhs)
        domain = support & a["eligible"]
        controls = ("baseline", "adaptive", "thermal_context", "earlier", "mixed") if name == "native" else ("fhs",)
        equal = {}
        for method in controls:
            match = paired_metrics.equal_alerts(score, active[method], domain)
            if match is not None:
                equal[method] = dict(candidate=paired_metrics.measure({"candidate": match}, a, support)["candidate"],
                                     codes=codes(match))
        info[name] = dict(methods=paired_metrics.measure(active, a, support), equal=equal,
                          positives=codes(domain & a["positive"]),
                          alarms={k: codes(v & domain) for k, v in active.items()})
    return info


def merge_scan(cases, domain, comparator=None):
    """Re-match adjacent core boundaries before computing the one-to-one and cluster counts."""
    first = cases[0]
    if any(c["scan_utc"] != first["scan_utc"] for c in cases):
        raise ValueError("Multiple scan times in one match")
    parts = [c[domain] for c in cases]
    if comparator:
        parts = [dict(positives=d["positives"],
                      alarms={"candidate": d["equal"][comparator]["codes"], comparator: d["alarms"][comparator]},
                      methods={"candidate": d["equal"][comparator]["candidate"],
                               comparator: d["methods"][comparator]}) for d in parts]
    reference = [n for d in parts for n in d["positives"]]
    labels = [dict(scan_utc=first["scan_utc"], phase=first["phase"], cohort="test",
                   row_2km=n//FULL_SIZE, col_2km=n%FULL_SIZE) for n in reference]
    group_events(labels)
    events = {n: r["event_id"] for n, r in zip(reference, labels)}

    def xy(items):
        return np.column_stack(divmod(np.asarray(items, dtype=np.int64), FULL_SIZE))

    methods = {}
    for name in parts[0]["methods"]:
        totals = aggregate([d["methods"][name] for d in parts])
        alarms = [n for d in parts for n in d["alarms"][name]]
        if len(set(alarms)) != totals["alerts"] or len(events) != totals["reference"]:
            raise ValueError("Core duplication or count mismatch")
        totals.update(one_cell=one_cell_hits(xy(reference), xy(alarms)), clusters=len(set(events.values())),
                      detected_clusters=len({events[n] for n in alarms if n in events}))
        methods[name] = totals
    return dict(scan_utc=first["scan_utc"], phase=first["phase"], region=first["region"], methods=methods)


def report(args, cases):
    scored = [r for r in cases if r["status"] == "scored"]
    core_meta = [{k: v for k, v in c.items() if k not in ("native", "common", "candidates")} for c in cases]
    alerts = [p for c in scored for p in c["candidates"]]
    summary = dict(plan_sha256=sha256(args.plan), cores=core_meta, primary={}, matched_workload={})
    rows, groups, workload = [], [], []
    for phase in ("day", "night"):
        batch = [r for r in scored if r["phase"] == phase]
        for domain in ("native", "common"):
            by_scan = defaultdict(list)
            for c in batch:
                by_scan[c["scan_utc"]].append(c)
            records = [merge_scan(items, domain) for items in by_scan.values()]
            for rec in records:
                for method, m in rec["methods"].items():
                    rows.append(dict(scan_utc=rec["scan_utc"], region=rec["region"], phase=phase,
                                     domain=domain, cores=len(by_scan[rec["scan_utc"]]), method=method, **m))
            full = paired_metrics.summarize(records)
            full["number_of_cores"] = len(batch)
            full["regions_with_support"] = sorted({r["region"] for r in records
                if r["methods"]["candidate"]["reference"] and r["methods"]["candidate"]["background"]})
            full["eligible_for_promotion"] = (domain == "native" and len(full["regions_with_support"]) == 2
                                               and full["promotion"]["status"] == "pass")
            summary["primary"][phase + "_" + domain] = full
            subsets = {"all": batch, "north": [c for c in batch if c["region"] == "north"],
                       "se_asia": [c for c in batch if c["region"] == "se_asia"],
                       "cloudy_se_asia": [c for c in batch if c["region"] == "se_asia"
                                            and (c["cloud_fraction"] or 0) >= .4],
                       "control": [c for c in batch if c["control"]],
                       "dense": [c for c in batch if c["catalog_cells_pre_screen"] >= 100]}
            for label, subset in subsets.items():
                if not subset:
                    continue
                stamps = sorted({c["scan_utc"] for c in subset})
                selected = records if label == "all" else [
                    merge_scan([c for c in subset if c["scan_utc"] == stamp], domain) for stamp in stamps]
                for method in selected[0]["methods"]:
                    groups.append(dict(phase=phase, domain=domain, group=label, cores=len(subset),
                                       scans=len(stamps), method=method,
                                       **aggregate([s["methods"][method] for s in selected])))
            comparisons = ("baseline", "adaptive", "thermal_context", "earlier", "mixed") if domain == "native" else ("fhs",)
            for method in comparisons:
                matched = [c for c in batch if method in c[domain]["equal"]]
                pairs = [merge_scan([c for c in matched if c["scan_utc"] == stamp], domain, method)
                         for stamp in sorted({c["scan_utc"] for c in matched})]
                paired = paired_metrics.summarize(pairs, baseline=method)
                paired.pop("promotion")
                paired["matched_cores"] = len(matched)
                paired["unmatched_cores"] = len(batch) - len(matched)
                paired["comparison"] = "Equal total alerts within each core. No labels used for ranking."
                summary["matched_workload"][phase + "_" + method] = paired
                for k, values in paired["methods"].items():
                    workload.append(dict(phase=phase, domain=domain, comparator=method,
                                         method=k, paired_cores=len(matched), **values))
    # Publish the receipt last. Only resume an interrupted publication if the bytes agree.
    with TemporaryDirectory(dir=args.output) as scratch:
        folder = Path(scratch)
        for filename, entries in (("candidates", alerts), ("per_scan", rows), ("pooled", groups),
                                  ("equal_alerts", workload)):
            if entries:
                write_records(folder / (filename + ".csv"), entries)
        summary["tables_sha256"] = {p.name: sha256(p) for p in folder.glob("*.csv")}
        save(folder / "audit.json", summary)
        for name in (*summary["tables_sha256"], "audit.json"):
            target = args.output / name
            if target.exists():
                if sha256(target) != sha256(folder / name):
                    raise FileExistsError(f"Unrelated output: {target}")
            else:
                (folder / name).rename(target)
    print({k: v["promotion"]["status"] for k, v in summary["primary"].items()})


def evaluate(args, profile, thermal, policy, tables, archive):
    plan = json.loads(args.plan.read_bytes())
    if plan["sources"] != digests(args, archive[2][0]):
        raise ValueError("Registration dependencies changed")
    view, cloud, scans, _, _ = archive
    by_time = {s.start.isoformat(): s for s in scans}
    models = profile, thermal, policy, load_bundle(args)
    receipt = sha256(args.plan)
    cache = args.output / "data"
    if (args.output / "audit.json").exists():
        raise FileExistsError("Do not overwrite completed evaluations")
    cache.mkdir(parents=True, exist_ok=True)
    results = []
    with TemporaryDirectory(prefix="fy4-season-") as tmp:
        subsets = {}
        for i, case in enumerate(plan["cases"]):
            scan = by_time[case["scan_utc"]]
            path = cache / f"{i:03d}.json"
            if path.exists():
                saved = json.loads(path.read_bytes())
                if saved["plan"] != receipt or not all(saved["case"][k] == v for k, v in case.items()):
                    raise ValueError(f"Unrelated checkpoint {path}")
                results.append(saved["case"])
                continue
            date = scan.start.date()
            if date not in subsets:
                folder = Path(tmp) / date.isoformat()
                folder.mkdir()
                subsets[date] = subset_catalog(tables, folder, date)
            config = SimpleNamespace(archive=view, cloud_dir=cloud, land_zip=args.land_zip, countries=args.countries,
                                     modis_zip=subsets[date]["modis"])
            result = scored_core(case, scan, config, [subsets[date]["viirs-snpp"]], archive, models)
            results.append(result)
            with TemporaryDirectory(dir=cache) as pending:
                scratch = Path(pending) / path.name
                save(scratch, dict(plan=receipt, case=result))
                scratch.rename(path)
            print(i+1, "/", len(plan["cases"]), case["scan_utc"], result["status"], flush=True)
    report(args, results)


def main():
    cli = input_parser(__doc__)
    for name in ("profile", "thermal-profile", "inventory", "plan", "countries"):
        cli.add_argument("--" + name, type=Path, required=True)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--inventory-only", action="store_true")
    mode.add_argument("--register", action="store_true")
    cli.add_argument("--verify-bytes", action="store_true")
    args = cli.parse_args()
    if args.inventory_only:
        if args.inventory.exists():
            cli.error("Inventory already exists")
        inventory(args.drop, args.inventory)
        return
    profile = local_calibration.checked_profile(args.profile, args.land_zip)
    thermal = thermal_context.checked_profile(args.thermal_profile, args.land_zip)
    policy = json.loads(args.lock.read_bytes())
    if fingerprints(args) != policy["sources"] or thermal["previous_lock_sha256"] != sha256(args.lock):
        raise ValueError("Control detectors changed")
    tables = verified_catalog(json.loads(args.targets.read_bytes())["tables"], args.catalog_root)
    archive = frozen_archive(args)
    if args.register:
        register(args, tables, archive)
    else:
        evaluate(args, profile, thermal, policy, tables, archive)


if __name__ == "__main__":
    main()
