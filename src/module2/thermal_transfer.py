"""Register fresh dates and compare the frozen thermal-context detector with its controls."""

from datetime import datetime
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from module1 import input_inventory
from module1.context_detector import check_design, counts, decisions, fingerprints, load_bundle, positions
from module1.fhs import read_fhs
from module1.native_sampling import catalog, overlaps
from module1.native_validation import save
from module1.observations import Window, clm_scan_key
from module1.rule import write_records
from module1.thermal_context import checked_profile, scores
from module1.viirs_clear_support import sha256
from . import fhs_inventory, fhs_replay
from .fhs_inventory import index_files
from .regional_samples import checked_inputs, sample
from .regional_windows import select


CALENDAR = {2024: (20, 21, 22, 23, 24), 2026: (26, 27)}
CONTROLS = ("baseline", "previous", "candidate", "adaptive_thermal_1000", "raw_unet_1000")


def sources(args):
    locked = json.loads(args.lock.read_bytes())
    profile = checked_profile(args.profile, args.land_zip)
    if profile["previous_lock_sha256"] != sha256(args.lock) or locked["sources"] != fingerprints(args):
        raise ValueError("Previous detector, registration or source changed")
    design, viirs, inventory, masks = checked_inputs(args)
    tables = fhs_replay.verified_catalog(json.loads(args.targets.read_bytes())["tables"], args.catalog_root)
    index = index_files([args.drop], "202403")
    paths, _ = fhs_replay.pair_batches(index, "20240315000000", "20240328195959")
    archive, cloud, pairs, clm, products = fhs_replay.paired_inputs(args.archive, paths)
    if not pairs or not pairs.keys() <= (clm.keys() & products.keys()):
        raise ValueError("Expected matching L1, CLM and FHS")
    batches = {
        2024: (archive, cloud, list(pairs.values()), clm, products,
               [p for p in tables if p.name.startswith("viirs-snpp_")]),
        2026: (args.archive, args.cloud_dir, inventory, masks, {}, viirs),
    }
    return locked, profile, design, tables, batches


def identity(args):
    files = [args.lock, args.profile, args.targets, args.registration, args.regions, args.supplement,
             args.support, args.modis_windows, Path(__file__), Path(fhs_replay.__file__),
             Path(fhs_inventory.__file__), Path(input_inventory.__file__)]
    return {str(p.relative_to(args.root)) if p.is_relative_to(args.root) else str(p): sha256(p)
            for p in (p.resolve() for p in files)}


def register(args, design, batches):
    # Exclusions apply across all 2026 windows, and within each date of the 2024 transfer study.
    old = json.loads(args.registration.read_bytes())
    blocked = [Window(*r["window_2km"]) for r in old["targets"] + old["night_supplement"]["targets"]]
    for name in design["excluded_manifests"]:
        blocked.extend(Window(**r["window"]) for r in json.loads((args.native / name).read_bytes())["receipts"])
    blocked.extend(Window(**r["window"]) for r in design["windows"] if r["cohort"] != "test")
    blocked.extend(Window(**r["window"]) for r in check_design(args))
    blocked.extend(Window(**r["window"]) for r in json.loads(args.modis_windows.read_bytes())["windows"])
    past = [Window(**r["window"]) for r in json.loads(args.support.read_bytes())["cases"]]
    windows, absent = [], []
    for year, days in CALENDAR.items():
        _, _, inventory, masks, _, viirs = batches[year]
        scans = {s.start: s for s in inventory if s.subpoint == "1050"}
        fire = catalog(viirs, next(iter(scans.values())), f"{year}-03-{min(days)}", f"{year}-03-{max(days)}")
        used, history = set(), {}
        for panel in ("primary", "repeat_area"):
            occupied = blocked + past
            strata = [("day", "north"), ("day", "se_asia"), ("night", "north"), ("night", "se_asia")]
            if panel == "repeat_area" and year == 2024:
                strata = [("night", "se_asia")]
            for day in days:
                date = f"{year}-03-{day}"
                if panel == "repeat_area":
                    occupied = [Window(**c["window"]) for c in windows if c["scan_utc"].startswith(date)]
                elif year == 2024:
                    occupied = past.copy()
                for phase, region in strata:
                    try:
                        case = select(fire, phase, region, (day,), scans, masks, occupied, used, history)
                    except ValueError as error:
                        if not str(error).startswith("No disjoint catalog support"):
                            raise
                        absent.append(dict(date=date, phase=phase, region=region, panel=panel))
                        continue
                    win = Window(**case["window"])
                    case["overlap_2026_prior"] = any(overlaps(win, r) for r in blocked)
                    windows.append(dict(case, panel=panel))
                    print(panel, case["scan_utc"], region, phase, case["catalog_cells_pre_screen"], flush=True)
    if not windows:
        raise ValueError("No available targets")
    save(args.plan, dict(sources=identity(args), windows=windows, absent=absent,
        design="2024 temporal transfer, exclude earlier FHS cases, allow locations to recur on different dates. "
               "2026 spatial transfer, exclude previous registered windows. FIRMS-enriched selection. "
               "Separate repeat_area diagnostic permits old locations on fresh dates, never pooled with primary. "
               "No current radiances, FHS codes or target masks used for ranking in this run.",
        acceptance="Per year and phase, native domain. At most 1000 background alerts per million, "
                   "at least 10 percent relative gain in exact hits over baseline and no loss within one cell. "
                   "Require nonzero baseline exact, positive and background counts. FHS comparisons separate."))


def metrics(active, a, domain):
    row = counts(active, a, domain)
    for key in ("weak", "high", "close_time"):
        reference = a[key] & domain & a["positive"]
        row[key + "_n"] = int(reference.sum())
        row[key + "_exact"] = int((active & reference).sum())
    edge = counts(active, a, domain & a["edge"])
    for key in ("reference", "exact", "background", "background_alerts"):
        row["edge_" + key] = edge[key]
    return row


def pooled(rows):
    grouped = {}
    for row in rows:
        groups = ["all", row["region"]]
        if row["region"] == "se_asia" and row["cloud_fraction"] is not None and row["cloud_fraction"] >= .4:
            groups.append("cloudy_se_asia")
        for group in groups:
            key = (row["panel"], row["scan_utc"][:4], row["phase"], group, row["domain"], row["method"])
            if key not in grouped:
                grouped[key] = dict(zip(("panel", "year", "phase", "group", "domain", "method"), key), windows=0)
            total = grouped[key]
            total["windows"] += 1
            for k, v in row.items():
                if isinstance(v, int):
                    total[k] = total.get(k, 0) + v
    for t in grouped.values():
        t["background_ppm"] = round(t["background_alerts"] * 1e6 / t["background"], 2) if t["background"] else None
    return list(grouped.values())


def passes(new, base):
    if (new["reference"], new["background"]) != (base["reference"], base["background"]):
        raise ValueError("Different support across methods")
    if not new["reference"] or not new["background"] or not base["exact"]:
        return None
    return (new["background_alerts"] * 1000 <= new["background"]
            and new["exact"] * 10 >= base["exact"] * 11 and new["one_cell"] >= base["one_cell"])


def evaluate(args, policy, profile, tables, batches):
    plan = json.loads(args.plan.read_bytes())
    if plan["sources"] != identity(args):
        raise ValueError("Plan inputs changed")
    bundle = load_bundle(args)
    results, rows, candidates = [], [], []
    args.output.mkdir(exist_ok=False, parents=True)
    with TemporaryDirectory(prefix="agri-transfer-") as temp:
        catalogs = {}
        for case in plan["windows"]:
            stamp, phase = case["scan_utc"], case["phase"]
            when, win = datetime.fromisoformat(stamp), Window(**case["window"])
            archive, cloud, scans, masks, products, viirs = batches[when.year]
            scan, = [s for s in scans if s.start == when and s.subpoint == "1050"]
            key = clm_scan_key(scan)
            qc = input_inventory.thermal_window_quality(scan, win)
            if qc["zero_dn_window"]:
                results.append(dict(case, qc=qc, status="unusable_joint_zero"))
                continue
            config = SimpleNamespace(archive=archive, cloud_dir=cloud, land_zip=args.land_zip, modis_zip=args.modis_zip)
            if when.year == 2024:
                if when.date() not in catalogs:
                    folder = Path(temp) / when.date().isoformat()
                    folder.mkdir()
                    catalogs[when.date()] = fhs_replay.subset_catalog(tables, folder, when.date())
                viirs = [catalogs[when.date()]["viirs-snpp"]]
                config.modis_zip = catalogs[when.date()]["modis"]
            info, a = sample(case, config, viirs, scans, masks)
            spec = profile["phase"][phase]
            pick = spec["selected"]
            fields = scores(a, spec["model"])
            active = fields[pick["name"]] > pick["cutoff"]
            previous = decisions(a, phase, policy, bundle)
            flags = {k: previous[k][0] for k in CONTROLS}
            flags["thermal_context"] = active
            domains = {"native": a["eligible"]}
            if products:
                flags["fhs"], good = read_fhs(products[key], scan, win)
                domains["common"] = a["eligible"] & good
                info["fhs_sha256"] = sha256(products[key])
            for point in positions(a, active, fields[pick["name"]], win, stamp, phase, pick):
                loc = point["row_2km"] - win.row, point["col_2km"] - win.col
                point.update(panel=case["panel"], region=case["region"], edge=int(a["edge"][loc]),
                             viirs=int(a["positive"][loc]), weak=int(a["weak"][loc]),
                             fhs=int(flags["fhs"][loc]) if products and good[loc] else "")
                candidates.append(point)
            for name, domain in domains.items():
                for method, flagged in flags.items():
                    if method == "fhs" and name == "native":
                        continue
                    rows.append(dict(panel=case["panel"], scan_utc=stamp, phase=phase, region=case["region"],
                                cloud_fraction=info["cloud_fraction"], domain=name, method=method,
                                **metrics(flagged, a, domain)))
            results.append(dict(info, status="scored", qc=qc, alerts=int(active.sum()),
                                fine_sha256=sha256(scan.fine), coarse_sha256=sha256(scan.coarse)))
            print(stamp, "refs", info["counts"]["positive"], "alerts", int(active.sum()), flush=True)
    summary = pooled(rows)
    verdict = {}
    for year in CALENDAR:
        for phase in ("day", "night"):
            lookup = {r["method"]: r for r in summary if r["panel"] == "primary"
                      and r["year"] == str(year) and r["phase"] == phase
                      and r["group"] == "all" and r["domain"] == "native"}
            verdict[f"{year}_{phase}"] = passes(lookup["thermal_context"], lookup["baseline"]) if lookup else None
    save(args.output / "audit.json", dict(plan_sha256=sha256(args.plan), verdict=verdict, cases=results))
    for name, values in (("per_scan", rows), ("pooled", summary), ("candidates", candidates)):
        if values:
            write_records(args.output / (name + ".csv"), values)
    print(verdict)


if __name__ == "__main__":
    cli = fhs_replay.input_parser(__doc__)
    for name in ("profile", "plan", "registration", "modis-zip", "modis-windows", "support", "cloud-dir"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--register", action="store_true")
    args = cli.parse_args()
    args.root = Path(__file__).resolve().parents[2]
    policy, profile, design, tables, batches = sources(args)
    if args.register:
        register(args, design, batches)
    else:
        evaluate(args, policy, profile, tables, batches)
