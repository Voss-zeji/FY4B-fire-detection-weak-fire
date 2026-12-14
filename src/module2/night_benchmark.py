"""Score a reviewed night diagnostic or register and score a separate two-region test."""

from collections import defaultdict
from datetime import timedelta, datetime, timezone
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from module1 import night_consensus as night, night_calibration
from module1.native_validation import save
from module1.observations import FULL_SIZE, Window, clm_scan_key, read_line_midpoints
from module1.reference import best_match, load_points
from module1.rule import write_records
from module1.viirs_clear_support import sha256
from . import diagnostic_samples, paired_metrics, seasonal_benchmark as seasonal
from .fhs_replay import input_parser, subset_catalog, verified_catalog
from . import independent_windows
from .independent_windows import MATCH_SECONDS, select_windows, validate_isolation


# Selected using projected VIIRS counts and nominal line timing only. No FY observations.
SLOTS = {"north": ("1900", "1830", "1815", "1800", "1745", "1900"),
         "se_asia": ("1730", "1845", "1830", "1815", "1745", "1730")}
EXCLUDED = {"2024-03", "2024-04", "2024-07", "2026-03"}
MIN_SUPPORT = {"reference_dates": 4, "control_dates": 2, "reference": 100, "background": 25000}


def requested_times():
    for day in range(5, 14):
        # Include all four short lags of the earliest decision and the latest competing scan.
        start = datetime(2024, 8, day, 16, 30, tzinfo=timezone.utc)
        for offset in range(12):
            yield (start + timedelta(minutes=offset * 15)).strftime(seasonal.STAMP)


def inventory(args):
    wanted = set(requested_times())
    index = {key: group for key, group in seasonal.index_files([args.drop], "202408").items()
             if key[0] in wanted}
    paths, problems = seasonal.pair_batches(index, min(wanted), max(wanted))
    if problems or any(len(group) != len(wanted) for group in paths.values()):
        raise ValueError(f"Need {len(wanted)} matched L1 pairs, CLM and FHS. "
                         f"Found {[(k, len(v)) for k, v in paths.items()]}, issues {problems[:2]}")
    files = {}
    for kind, group in paths.items():
        for path in group:
            if kind.startswith("FDI"):
                fine = kind == "FDI_2000M"
                seasonal.check_l1(path, 1 if fine else 2, (7,) if fine else (7, 13))
            stat = path.stat()
            digest = sha256(path)
            if (stat.st_size, stat.st_mtime_ns) != (path.stat().st_size, path.stat().st_mtime_ns):
                raise ValueError(f"File changed during hashing: {path}")
            files[path.relative_to(args.drop).as_posix()] = dict(kind=kind, size=stat.st_size,
                modified_ns=stat.st_mtime_ns, sha256=digest)
    save(args.inventory, dict(files=files, times=sorted(wanted)))


def sources(args, scan):
    hashes = seasonal.digests(args, scan)
    hashes.update(night_profile=sha256(args.night_profile), night_benchmark=sha256(Path(__file__)),
                  night_calibration=sha256(Path(night_calibration.__file__)),
                  selector=sha256(Path(independent_windows.__file__)))
    return hashes


def register(args, archive, tables):
    _, _, scans, masks, products = archive
    by_time = {s.start.strftime(seasonal.STAMP): s for s in scans}
    if set(by_time) != set(requested_times()):
        raise ValueError("Independent schedule does not match the requested observation times")
    viirs = [p for p in tables if p.name.startswith("viirs-snpp_")]
    fire = seasonal.catalog(viirs, scans[0], "2024-08-05", "2024-08-13")
    cases, missing = [], []
    times = {s.start for s in scans}
    for area, slots in SLOTS.items():
        for day, hhmm in enumerate(slots, 8):
            token = f"202408{day:02d}{hhmm}00"
            scan = by_time[token]
            selected = select_windows(fire, scans, masks, products, [token], area, "night")
            if not selected:
                missing.append(dict(scan=token, region=area, reason="no_geometric_reference"))
            history = sum(scan.start - timedelta(days=n) in times for n in range(1, 11))
            prior = [n for n in (15, 30, 45, 60) if scan.start - timedelta(minutes=n) in times]
            cases.extend(dict(row, history_days=history, preceding_minutes=prior) for row in selected)
    validate_isolation(cases, EXCLUDED)
    identities = {(r["scan_utc"], r["core"]["row"], r["core"]["col"]) for r in cases}
    if (not cases or len(identities) != len(cases) or min(r["history_days"] for r in cases) < 3
            or any(r["preceding_minutes"] != [15, 30, 45, 60] for r in cases)):
        raise ValueError("Invalid, repeated or insufficient-history night cores")
    save(args.plan, dict(sources=sources(args, scans[0]), cases=cases, unavailable=missing, slots=SLOTS,
        excluded_months=sorted(EXCLUDED), catalog_inner_buffer_cells=1, countries=seasonal.COUNTRY_CODES,
        minimum_per_region=MIN_SUPPORT,
        spatial_sensitivity="Report a second native domain excluding all cells within one grid step "
                            "of a train, calibration or development night reference. No change to the primary.",
        selection="Up to three VIIRS-rich fixed cores and one nearby empty control per region and scan. "
                  "No replacement. Both regions in August 2024. Recurrent fire sites across months possible.",
        primary="Pooled eligible native night cells including controls. Both regions require positive and "
                "background support. <=0.1% background, >=10% relative exact gain vs frozen physical, "
                "no decrease in one-cell matches. Minimum support in each region as specified.",
        fhs="Separate secondary comparison on common support. Match all cores at FHS alert totals. "
            "Require higher exact, no fewer one-cell matches, no more background alerts and a positive "
            "lower 95% paired date-bootstrap bound on exact recall to support a superiority claim."))


def committed_plan(path, commit):
    """Bind first scoring and resumption to a separately recorded, pre-scoring Git revision."""
    if not re.fullmatch(r"[0-9a-f]{7,40}", commit or ""):
        raise ValueError("Supply the pre-scoring registration commit")
    root = Path(__file__).resolve().parents[2]
    relative = path.resolve().relative_to(root).as_posix()
    revision = subprocess.check_output(["git", "rev-parse", "--verify", commit + "^{commit}"],
                                       cwd=root, text=True).strip()
    frozen = subprocess.check_output(["git", "cat-file", "blob", revision + ":" + relative], cwd=root)
    if path.read_bytes() != frozen:
        raise ValueError("Registration differs from its pre-scoring commit")
    return revision


def matched_cells(points, clocks, target, shape):
    ordered = sorted(clocks)
    index = ordered.index(target)
    matrix = np.stack([clocks[t] for t in ordered])
    mask = np.zeros(shape, bool)
    for point in points:
        matched = best_match(matrix[:, point.row], point.utc)
        if matched is not None and matched[0] == index:
            mask[point.row, point.col] = True
    return mask


def auxiliary_matches(a, scan, win, scans, tables):
    """Use all possible competing lines for high-confidence and MODIS subsets."""
    target = read_line_midpoints(scan, win)
    low, high = np.nanmin(target), np.nanmax(target)
    span = [datetime.fromtimestamp(t, timezone.utc) for t in (low, high)]
    clocks = {s.start: read_line_midpoints(s, win) for s in scans
              if s.subpoint == scan.subpoint and s.start.timestamp() <= high + 2 * MATCH_SECONDS
              and s.nominal_end.timestamp() >= low - 2 * MATCH_SECONDS}
    changes = {}
    for key, sensor in (("high", "viirs-snpp"), ("modis", "modis")):
        points = load_points([tables[sensor]], win, scan.subpoint, *span, "high", 0)
        cells = matched_cells(points, clocks, scan.start, a["eligible"].shape) & a["eligible"]
        changes[key] = int(np.sum(cells ^ a[key]))
        a[key] = cells
    if np.any(a["high"] & ~a["positive"]):
        raise ValueError("High-confidence VIIRS is not a subset of the primary reference")
    return changes


def score_case(info, a, flags, scan, product, detector, *, reviewed=False):
    win = Window(**info["window"])
    lock, models = detector
    score, candidate = night.detect(a, lock["selected"], models)
    flags = dict(flags, protected=flags["candidate"], candidate=candidate)
    if not np.array_equal(flags["baseline"] & a["owned"],
                          night.alerts(a["peak"], lock["baseline"], a["eligible"] & a["owned"])):
        raise ValueError("Physical comparator changed")
    fhs, good = seasonal.read_fhs(product, scan, win)
    info["outside_catalog_alerts"] = int((candidate & ~a["owned"] &
        seasonal.core_domain(candidate.shape, win, Window(**info["core"]))).sum())
    info["candidates"] = seasonal.positions(a, candidate & a["owned"], score, win,
                                            info["scan_utc"], "night", lock["selected"])
    for row in info["candidates"]:
        loc = row["row_2km"] - win.row, row["col_2km"] - win.col
        row.update(region=info["region"], control=info["control"], cloud_edge=int(a["edge"][loc]),
                   weak=int(a["weak"][loc]), viirs=int(a["positive"][loc]),
                   fhs=int(fhs[loc]) if good[loc] else "")

    def codes(mask):
        y, x = np.nonzero(mask)
        return ((y + win.row) * FULL_SIZE + x + win.col).tolist()

    domains = {"native": a["owned"], "common": a["owned"] & good}
    if not reviewed:
        domains["novel"] = a["owned"] & night_calibration.novel_mask(info["window"], lock["seen_night_cells"], 1)
    for name, support in domains.items():
        active = dict(flags, fhs=fhs) if name == "common" else flags
        domain = support & a["eligible"]
        comparisons = [k for k in active if k != "candidate"] if name == "native" else (
            ["fhs"] if name == "common" else [])
        equal = {}
        for method in comparisons:
            match = paired_metrics.equal_alerts(score, active[method], domain)
            if match is not None:
                metrics = paired_metrics.measure({"candidate": match}, a, support)
                equal[method] = dict(candidate=metrics["candidate"], codes=codes(match))
        info[name] = dict(methods=paired_metrics.measure(active, a, support), equal=equal,
                          positives=codes(domain & a["positive"]),
                          alarms={k: codes(v & domain) for k, v in active.items()})
    return info


def replay_known(args, archive, detector):
    previous = args.plan.parent / "seasonal"
    digest = sha256(args.plan)
    lock = detector[0]
    if (digest != lock["plan"] or sha256(previous / "audit.json") != lock["audit"]
            or json.loads(args.plan.read_bytes())["sources"] != seasonal.digests(args, archive[2][0])):
        raise ValueError("Previous evaluation identity changed")
    by_time = {s.start.isoformat(): s for s in archive[2]}
    for i, case, meta in diagnostic_samples.reviewed_cases(previous, args.plan, "night"):
        a = diagnostic_samples.cached_arrays(previous, i, digest)
        diagnostic_samples.check_counts(previous, i, digest, case, a)
        checkpoint = previous / "data" / f"{i:03d}.json"
        sample = checkpoint.with_suffix(".npz")
        identity = lock["inputs"][sha256(sample)]
        if identity["core"] != i or identity["checkpoint_sha256"] != sha256(checkpoint):
            raise ValueError("Unregistered or changed reviewed sample")
        old = json.loads(checkpoint.read_bytes())["case"]
        win = Window(**case["window"])
        flags = {}
        for name, codes in old["native"]["alarms"].items():
            y, x = divmod(np.asarray(codes, dtype=np.int64), FULL_SIZE)
            mask = np.zeros_like(a["eligible"])
            mask[y-win.row, x-win.col] = True
            flags[name] = mask
        scan = by_time[case["scan_utc"]]
        meta["stage"] = night_calibration.seasonal_stage(case["scan_utc"])
        result = score_case(meta, a, flags, scan, archive[4][clm_scan_key(scan)], detector, reviewed=True)
        for domain in ("native", "common"):
            for method, values in old[domain]["methods"].items():
                name = "protected" if method == "candidate" else method
                if result[domain]["methods"][name] != values:
                    raise ValueError("An earlier score changed during retrospective replay")
        yield result


def fresh_core(case, scan, config, subset, archive, detector, comparators):
    _, _, scans, masks, products = archive
    win = Window(**case["window"])
    product = products[clm_scan_key(scan)]
    if product.name != case["fhs"]:
        raise ValueError("FHS product changed")
    qc = seasonal.thermal_window_quality(scan, win)
    if qc["zero_dn_window"]:
        return dict(case, quality=qc, status="joint_zero")
    info, a = seasonal.sample(case, config, [subset["viirs-snpp"]], scans, masks)
    info["auxiliary_changes"] = auxiliary_matches(a, scan, win, scans, subset)
    core = seasonal.core_domain(a["eligible"].shape, win, Window(**case["core"]))
    a["owned"] = core & seasonal.catalog_mask(a, config.countries)
    owned = a["owned"]
    panel = a["panel"] & owned
    valid = panel & a["valid"]
    info.update(status="scored", quality=qc,
                cloud_fraction=float(a["cloudy"][valid].mean()) if valid.any() else None,
                outside_catalog=int((core & a["eligible"] & ~owned).sum()),
                catalog_cloud=int((a["catalog"] & a["cloudy"] & owned).sum()),
                counts={k: int((a[k] & owned).sum()) for k in info["counts"]})
    _, flags, _ = seasonal.operating_points(a, "night", *comparators)
    return score_case(info, a, flags, scan, product, detector)


def replay_fresh(args, archive, tables, detector, comparators):
    plan = json.loads(args.plan.read_bytes())
    view, cloud, scans, _, _ = archive
    if plan["sources"] != sources(args, scans[0]) or plan["slots"] != {k: list(v) for k, v in SLOTS.items()}:
        raise ValueError("Independent registration or detector dependencies changed")
    if plan["minimum_per_region"] != MIN_SUPPORT:
        raise ValueError("Changed support requirement")
    validate_isolation(plan["cases"], EXCLUDED)
    by_time = {s.start.isoformat(): s for s in scans}
    cache = args.output / "data"
    cache.mkdir(parents=True, exist_ok=True)
    digest = sha256(args.plan)
    with TemporaryDirectory(prefix="fy4-night-") as work:
        subsets = {}
        for i, case in enumerate(plan["cases"]):
            path = cache / f"{i:03d}.json"
            if path.exists():
                saved = json.loads(path.read_bytes())
                if saved["plan"] != digest or not all(saved["case"][k] == v for k, v in case.items()):
                    raise ValueError("Wrong checkpoint")
                yield saved["case"]
                continue
            scan = by_time[case["scan_utc"]]
            date = scan.start.date()
            if date not in subsets:
                folder = Path(work) / date.isoformat()
                folder.mkdir()
                subsets[date] = subset_catalog(tables, folder, date)
            config = SimpleNamespace(archive=view, cloud_dir=cloud, land_zip=args.land_zip,
                                     countries=args.countries, modis_zip=subsets[date]["modis"])
            result = fresh_core(case, scan, config, subsets[date], archive, detector, comparators)
            with TemporaryDirectory(dir=cache) as tmp:
                scratch = Path(tmp) / path.name
                save(scratch, dict(plan=digest, case=result))
                scratch.rename(path)
            print(i+1, "/", len(plan["cases"]), result["status"], flush=True)
            yield result


def combine(cases, domain, comparator=None):
    scans = defaultdict(list)
    for case in cases:
        if comparator is None or comparator in case[domain]["equal"]:
            scans[case["scan_utc"]].append(case)
    records = []
    for items in scans.values():
        merged = seasonal.merge_scan(items, domain, comparator)
        merged["region"] = "+".join(sorted({c["region"] for c in items}))
        records.append(merged)
    return records


def support_by_area(cases, domain):
    areas = {}
    for region in SLOTS:
        registered = [c for c in cases if c["region"] == region]
        scored = [c for c in registered if c["status"] == "scored"]
        counts = [(c, c[domain]["methods"]["candidate"]) for c in scored]
        totals = dict(reference_dates=len({c["scan_utc"][:10] for c, m in counts if m["reference"]}),
                      control_dates=len({c["scan_utc"][:10] for c, m in counts if c["control"] and m["background"]}),
                      reference=sum(m["reference"] for _, m in counts),
                      background=sum(m["background"] for _, m in counts))
        areas[region] = dict(totals, registered_cores=len(registered), scored_cores=len(scored),
                             skipped_cores=len(registered)-len(scored),
                             registered_dates=len({c["scan_utc"][:10] for c in registered}),
                             scored_dates=len({c["scan_utc"][:10] for c in scored}),
                             supported=all(totals[k] >= v for k, v in MIN_SUPPORT.items()))
    return areas


def fhs_status(paired, support):
    if (not paired or paired["unmatched_cores"] or not paired["methods"]
            or not all(v["supported"] for v in support.values())):
        return "insufficient_support"
    candidate, fhs = (paired["methods"][k] for k in ("candidate", "fhs"))
    if candidate["alerts"] != fhs["alerts"]:
        raise ValueError("Unmatched official alert budget")
    ci = paired["paired_differences"]["fhs"]["rates"]["exact_recall"]["ci95"]
    if ci is None:
        return "insufficient_support"
    better = (candidate["exact"] > fhs["exact"] and candidate["one_cell"] >= fhs["one_cell"]
              and candidate["background_alerts"] <= fhs["background_alerts"] and ci[0] > 0)
    return "supported_on_this_panel" if better else "not_established"


def report(args, cases):
    batch = [c for c in cases if c["status"] == "scored"]
    groups = {"all": batch, "north": [c for c in batch if c["region"] == "north"],
              "se_asia": [c for c in batch if c["region"] == "se_asia"],
              "cloudy_se_asia": [c for c in batch if c["region"] == "se_asia" and
                                 (c["cloud_fraction"] or 0.) >= .4],
              "control": [c for c in batch if c["control"]],
              "dense": [c for c in batch if c["catalog_cells_pre_screen"] >= 100]}
    if args.known:
        for stage in ("train", "calibration", "development"):
            groups[stage] = [c for c in batch if c["stage"] == stage]
    summary = dict(plan_sha256=sha256(args.plan), detector_sha256=sha256(args.night_profile),
                   benchmark_sha256=sha256(Path(__file__)), independent=not args.known,
                   cores=[{k: v for k, v in c.items() if k not in ("native", "common", "candidates")}
                          for c in cases], primary={}, matched={})
    if not args.known:
        plan = json.loads(args.plan.read_bytes())
        for c, target in zip(cases, plan["cases"], strict=True):
            if c["status"] not in ("scored", "joint_zero") or any(c[k] != v for k, v in target.items()):
                raise ValueError("Missing or mismatched registered core")
        summary.update(registration_commit=args.registration_commit, unavailable=plan["unavailable"],
                       minimum_per_region=MIN_SUPPORT)
    pooled, per_scan, workload = [], [], []
    for domain in (("native", "common") if args.known else ("native", "common", "novel")):
        records = combine(batch, domain)
        for record in records:
            for name, m in record["methods"].items():
                per_scan.append(dict(domain=domain, scan_utc=record["scan_utc"], region=record["region"],
                                     method=name, **m))
        full = paired_metrics.summarize(records)
        if domain != "native" or args.known:
            full.pop("promotion")
        for label, subset in groups.items():
            if not subset:
                continue
            selected = records if label == "all" else combine(subset, domain)
            for name in selected[0]["methods"]:
                m = seasonal.aggregate([rec["methods"][name] for rec in selected])
                pooled.append(dict(domain=domain, group=label, cores=len(subset), scans=len(selected),
                                   method=name, **m))
        full["area_support"] = support_by_area(cases, domain)
        if "promotion" in full:
            full["physical_checks"] = full.pop("promotion")
            full["eligible_for_promotion"] = (all(r["supported"] for r in full["area_support"].values())
                                               and full["physical_checks"]["status"] == "pass")
        summary["primary"][domain] = full
        if not batch or domain == "novel":
            continue
        comparisons = [name for name in records[0]["methods"] if name != "candidate"] if domain == "native" else ["fhs"]
        for comparator in comparisons:
            pairs = combine(batch, domain, comparator)
            matched = sum(comparator in c[domain]["equal"] for c in batch)
            paired = paired_metrics.summarize(pairs, baseline=comparator)
            paired.pop("promotion")
            paired.update(paired_cores=matched, unmatched_cores=len(batch)-matched,
                          comparison="Equal alert totals per core, stable score ranking, no labels.")
            summary["matched"][comparator] = paired
            for name, m in paired["methods"].items():
                workload.append(dict(domain=domain, comparator=comparator, method=name, paired_cores=matched, **m))
    tables = dict(pooled=pooled, per_scan=per_scan, equal_alerts=workload)
    if not args.known:
        summary["fhs_superiority"] = fhs_status(summary["matched"].get("fhs"),
                                               summary["primary"]["common"]["area_support"])
        tables["candidates"] = [p for c in batch for p in c["candidates"]]
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output) as tmp:
        folder = Path(tmp)
        for name, rows in tables.items():
            if rows:
                write_records(folder / (name + ".csv"), rows)
        summary["tables_sha256"] = {p.name: sha256(p) for p in sorted(folder.glob("*.csv"))}
        save(folder / "audit.json", summary)
        for name in (*summary["tables_sha256"], "audit.json"):
            dest = args.output / name
            if dest.exists():
                if sha256(dest) != sha256(folder / name):
                    raise FileExistsError(f"Different results exist at {dest}")
            else:
                (folder / name).rename(dest)
    print("Retrospective only" if args.known else "Independent", len(batch), "scored cores",
          summary["primary"]["native"]["methods"].get("candidate"), flush=True)


def main():
    cli = input_parser(__doc__)
    for key in ("countries", "profile", "thermal-profile", "night-profile", "inventory", "plan"):
        cli.add_argument("--" + key, type=Path, required=True)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--known", action="store_true")
    mode.add_argument("--register", action="store_true")
    mode.add_argument("--inventory-only", action="store_true")
    cli.add_argument("--verify-bytes", action="store_true")
    cli.add_argument("--registration-commit", help="Required for new test scores. Commit the plan before replay.")
    args = cli.parse_args()
    if args.inventory_only:
        if args.inventory.exists():
            cli.error("Inventory already exists")
        inventory(args)
        return
    if (args.output / "audit.json").exists():
        cli.error("Completed benchmark already exists")
    if not args.known and not args.register:
        args.registration_commit = committed_plan(args.plan, args.registration_commit)
    profile = seasonal.local_calibration.checked_profile(args.profile, args.land_zip)
    detector = night.load_detector(args.night_profile)
    if detector[0]["parent"] != sha256(args.profile):
        raise ValueError("Unexpected parent detector")
    archive = seasonal.frozen_archive(args)
    if args.known:
        cases = replay_known(args, archive, detector)
    else:
        tables = verified_catalog(json.loads(args.targets.read_bytes())["tables"], args.catalog_root)
        thermal = seasonal.thermal_context.checked_profile(args.thermal_profile, args.land_zip)
        policy = json.loads(args.lock.read_bytes())
        if seasonal.fingerprints(args) != policy["sources"] or thermal["previous_lock_sha256"] != sha256(args.lock):
            raise ValueError("Control detector inputs changed")
        if args.register:
            register(args, archive, tables)
            return
        cases = replay_fresh(args, archive, tables, detector, (profile, thermal, policy, seasonal.load_bundle(args)))
    report(args, list(cases))


if __name__ == "__main__":
    main()
