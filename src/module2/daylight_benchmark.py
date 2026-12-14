"""Replay the daylight models on published cores or separately registered September scans."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from module1 import daylight, daylight_calibration as calibration, night_calibration, probable_clear
from module1.context_detector import counts
from module1.native_validation import save
from module1.observations import FULL_SIZE, Window, clm_scan_key, read_tile
from module1.viirs_clear_support import sha256
from . import daylight_channels, diagnostic_samples, night_benchmark as shared
from . import paired_metrics, seasonal_benchmark as seasonal
from .fhs_replay import input_parser, subset_catalog, verified_catalog


SLOTS = {"north": ("0500", "0615", "0600", "0545", "0530", "0500"),
         "se_asia": ("0615", "0600", "0545", "0515", "0500", "0615")}
MONTH = "202409"
EXCLUDED = shared.EXCLUDED | {"2024-08"}


def requested_times():
    for day in range(17, 26):
        for minute in range(4*60, 6*60 + 31, 15):
            yield f"{MONTH}{day:02d}{minute//60:02d}{minute%60:02d}00"


def inventory(args):
    wanted = set(requested_times())
    db = {key: group for key, group in seasonal.index_files([args.drop], MONTH).items() if key[0] in wanted}
    paths, problems = seasonal.pair_batches(db, min(wanted), max(wanted))
    if problems or any(len(group) != len(wanted) for group in paths.values()):
        raise ValueError(f"Require {len(wanted)} complete daytime sets. "
                         f"Available {[(k,len(v)) for k,v in paths.items()]}, issues {problems[:2]}")
    files = {}
    for kind, group in paths.items():
        for path in group:
            before = path.stat()
            if kind.startswith("FDI"):
                fine = kind == "FDI_2000M"
                seasonal.check_l1(path, 1 if fine else 2, (7,) if fine else (7, 13))
            digest = sha256(path)
            if (before.st_size, before.st_mtime_ns) != (path.stat().st_size, path.stat().st_mtime_ns):
                raise ValueError(f"Input changed: {path}")
            files[path.relative_to(args.drop).as_posix()] = dict(
                kind=kind, size=before.st_size, modified_ns=before.st_mtime_ns, sha256=digest)
    save(args.inventory, dict(times=sorted(wanted), files=files))


def dependencies(args, scan):
    return dict(seasonal.digests(args, scan), day=sha256(args.day_profile),
                supplemental=sha256(args.probable_profile) if args.probable_profile else None,
                scoring=sha256(Path(__file__)), reporting=sha256(Path(shared.__file__)),
                calibration=sha256(Path(calibration.__file__)), matched=sha256(Path(night_calibration.__file__)))


def register(args, archive, tables):
    _, _, scans, masks, products = archive
    by_time = {s.start.strftime(seasonal.STAMP): s for s in scans}
    if set(by_time) != set(requested_times()):
        raise ValueError("Unexpected daylight acquisition calendar")
    viirs = [p for p in tables if p.name.startswith("viirs-snpp_")]
    fire = seasonal.catalog(viirs, scans[0], "2024-09-17", "2024-09-25")
    cases, missing = [], []
    for area, slots in SLOTS.items():
        for day, hhmm in enumerate(slots, 20):
            token = f"{MONTH}{day:02d}{hhmm}00"
            selected = seasonal.select_windows(fire, scans, masks, products, [token], area, "day")
            if not selected:
                missing.append(dict(scan=token, region=area, reason="no_geometric_reference"))
            cases.extend(dict(r, history_days=day-17, preceding_minutes=[15, 30, 45, 60]) for r in selected)
    seasonal.validate_isolation(cases, EXCLUDED)
    if not cases or len({(r["scan_utc"], r["core"]["row"], r["core"]["col"]) for r in cases}) != len(cases):
        raise ValueError("Missing or repeated daylight cases")
    save(args.plan, dict(sources=dependencies(args, scans[0]), cases=cases, unavailable=missing,
        slots=SLOTS, minimum_per_region=shared.MIN_SUPPORT, excluded_months=sorted(EXCLUDED),
        countries=seasonal.COUNTRY_CODES, catalog_inner_buffer_cells=1,
        design="First three days for history. No FY radiances or FHS decisions used for selection. "
               "Up to three VIIRS-rich cores and one empty control per region and UTC. No replacement.",
        primary="Fixed selected daylight model only. Pooled native background <=0.1%, exact >=110% of "
                "physical baseline, one-cell no loss. Require both regions to meet minimum support.",
        sensitivity="Exclude prior development reference cells and their immediate neighbors separately. "
                    "The optical comparator cannot replace the primary based on test scores.",
        supplemental="If registered, assess CLM=2, DQF=1 independently. No changes to primary support or alerts.",
        fhs="In the common domain match complete per-core FHS alert budgets. Require more exact hits, "
            "no loss within one cell, no more background and positive lower 95% paired date-bootstrap bound."))


def score_case(info, a, light, flags, scan, product, detector, *, known):
    lock, models = detector
    win = Window(**info["window"])
    owned = a["owned"]
    fields = daylight.features(a, light)
    fields["protected"] = daylight.local_evidence.scores(a, "day", lock["prior_model"])["protected"]
    scores = daylight.score_maps(fields, a["eligible"], models)
    pick = lock["selected"]
    score = scores[pick["name"]]
    candidate = daylight.thermal.alerts(score, pick["cutoff"], a["eligible"])
    flags = dict(flags, protected=flags["candidate"], candidate=candidate)
    comparator = lock["optical_comparator"]
    if comparator:
        flags["optical"] = daylight.thermal.alerts(scores[comparator["name"]], comparator["cutoff"], a["eligible"])
    for key, values in (("baseline", fields["baseline"]), ("protected", fields["protected"])):
        control = daylight.thermal.alerts(values, lock[key]["cutoff"], a["eligible"] & owned)
        if not np.array_equal(flags[key] & owned, control):
            raise ValueError(f"Changed comparator {key}")
    fhs, good = seasonal.read_fhs(product, scan, win)
    core = seasonal.core_domain(good.shape, win, Window(**info["core"]))
    info.update(optical_support=int((fields["optical"] & a["eligible"] & owned).sum()),
                outside_catalog_alerts=int((candidate & ~owned & core).sum()))
    catalog = a["catalog"] & owned
    info["probably_clear"] = int((catalog & a["valid"] & ~a["clear"] & ~a["cloudy"]).sum())
    info["invalid_clm"] = int((catalog & ~a["valid"]).sum())
    info["clear_unusable"] = int((catalog & a["clear"] & ~a["eligible"]).sum())
    info["candidates"] = seasonal.positions(a, candidate & owned, score, win, info["scan_utc"], "day", pick)
    for row in info["candidates"]:
        loc = row["row_2km"] - win.row, row["col_2km"] - win.col
        row.update(region=info["region"], control=info["control"], cloud_edge=int(a["edge"][loc]),
                   weak=int(a["weak"][loc]), viirs=int(a["positive"][loc]),
                   fhs=int(fhs[loc]) if good[loc] else "")
    domains = dict(native=owned, common=owned & good)
    if not known:
        domains["novel"] = owned & night_calibration.novel_mask(info["window"], lock["seen_day_cells"], 1)
    for name, support in domains.items():
        active = dict(flags, fhs=fhs) if name == "common" else flags
        valid = support & a["eligible"]
        equal = {}
        comparisons = [k for k in active if k != "candidate"] if name == "native" else (
            ["fhs"] if name == "common" else [])
        for key in comparisons:
            match = paired_metrics.equal_alerts(score, active[key], valid)
            if match is not None:
                m = paired_metrics.measure({"candidate": match}, a, support)["candidate"]
                equal[key] = dict(candidate=m, codes=calibration.codes(match, info["window"]))
        if name == "common" and comparator:
            match = paired_metrics.equal_alerts(scores[comparator["name"]], fhs, valid)
            if match is not None:
                m = paired_metrics.measure({"candidate": match}, a, support)["candidate"]
                equal["optical_fhs"] = dict(candidate=m, codes=calibration.codes(match, info["window"]))
        info[name] = dict(methods=paired_metrics.measure(active, a, support), equal=equal,
                          positives=calibration.codes(valid & a["positive"], info["window"]),
                          alarms={k: calibration.codes(v & valid, info["window"]) for k, v in active.items()})
    return info


def replay_known(args, archive, detector):
    lock = detector[0]
    folder = args.plan.parent / "seasonal"
    digest = sha256(args.plan)
    index = args.cache / "index.json"
    if (lock["cache"] != sha256(index) or digest != lock["plan"] or lock["audit"] != sha256(folder / "audit.json")
            or json.loads(args.plan.read_bytes())["sources"] != seasonal.digests(args, archive[2][0])):
        raise ValueError("Changed retrospective inputs")
    manifest = json.loads(index.read_bytes())
    by_time = {s.start.isoformat(): s for s in archive[2]}
    for i, r, meta in diagnostic_samples.reviewed_cases(folder, args.plan, "day"):
        a = diagnostic_samples.cached_arrays(folder, i, digest)
        checkpoint = folder / "data" / f"{i:03d}.json"
        entry = lock["inputs"][daylight_channels.cache_key(r["scan_utc"], r["window"])]
        if (i != entry["core"] or entry["thermal"] != sha256(checkpoint.with_suffix(".npz"))
                or sha256(checkpoint) != entry["checkpoint"]):
            raise ValueError("Changed published checkpoint")
        diagnostic_samples.check_counts(folder, i, digest, r, a)
        old = json.loads(checkpoint.read_bytes())["case"]
        light = daylight_channels.load(args.cache, manifest, r, thermal_plane=a["fine"][0])
        scan = by_time[r["scan_utc"]]
        flags = {}
        for method, codes in old["native"]["alarms"].items():
            y, x = divmod(np.asarray(codes, dtype=np.int64), FULL_SIZE)
            mask = np.zeros_like(a["eligible"])
            mask[y-r["window"]["row"], x-r["window"]["col"]] = True
            flags[method] = mask
        meta["stage"] = entry["stage"]
        result = score_case(meta, a, light, flags, scan, archive[4][clm_scan_key(scan)], detector, known=True)
        for domain in ("native", "common"):
            for name, values in old[domain]["methods"].items():
                if result[domain]["methods"]["protected" if name == "candidate" else name] != values:
                    raise ValueError("Historical counts changed")
        yield result


def supplementary_case(case, a, light, raw, coords, scans, subset, supplement):
    win = Window(**case["window"])
    inputs = {k: a[k] for k in ("panel", "fine", "coarse", "valid", "clear", "cloudy", "eligible")}
    domain, flags = probable_clear.predict(inputs, raw, coords, light, supplement)
    if np.any(domain & a["eligible"]):
        raise ValueError("Supplementary and strict support overlap")
    refs, weak, background = probable_clear.reference(a, raw, win, scans, subset)
    valid = a["owned"] & domain
    data = dict(eligible=valid, positive=valid & refs, background=valid & background)
    methods, alarms = {}, {}
    for name, values in flags.items():
        active = valid & values
        methods[name] = dict(counts(active, data), weak=int((weak & valid).sum()),
                             weak_exact=int((active & weak).sum()))
        alarms[name] = calibration.codes(active, case["window"])
    return dict(methods=methods, alarms=alarms,
                positives=calibration.codes(data["positive"], case["window"]))


def fresh_core(r, scan, args, archive, subset, detector, controls, supplement=None):
    view, cloud, scans, masks, products = archive
    win = Window(**r["window"])
    qc = seasonal.thermal_window_quality(scan, win)
    product = products[clm_scan_key(scan)]
    if product.name != r["fhs"]:
        raise ValueError("Wrong official comparison scan")
    if qc["zero_dn_window"]:
        return dict(r, quality=qc, status="joint_zero")
    config = SimpleNamespace(archive=view, cloud_dir=cloud, land_zip=args.land_zip, modis_zip=subset["modis"])
    info, a = seasonal.sample(r, config, [subset["viirs-snpp"]], scans, masks)
    info["auxiliary_changes"] = shared.auxiliary_matches(a, scan, win, scans, subset)
    core = seasonal.core_domain(a["eligible"].shape, win, Window(**r["core"]))
    owned = core & seasonal.catalog_mask(a, args.countries)
    a["owned"] = owned
    valid = owned & a["panel"] & a["valid"]
    info.update(status="scored", quality=qc,
                cloud_fraction=float(a["cloudy"][valid].mean()) if valid.any() else None,
                outside_catalog=int((core & a["eligible"] & ~owned).sum()),
                catalog_cloud=int((a["catalog"] & a["cloudy"] & owned).sum()),
                counts={k: int((a[k] & owned).sum()) for k in info["counts"]})
    _, flags, _ = seasonal.operating_points(a, "day", *controls)
    light = daylight_channels.reflectance(scan, win)
    result = score_case(info, a, light, flags, scan, product, detector, known=False)
    if supplement:
        result["supplemental"] = supplementary_case(r, a, light, read_tile(scan, win),
            seasonal.nav_tile(view, scan, win, 1)[1], scans, subset, supplement)
    return result


def replay_fresh(args, archive, tables, detector, controls, supplement=None):
    plan = json.loads(args.plan.read_bytes())
    if (plan["sources"] != dependencies(args, archive[2][0]) or plan["minimum_per_region"] != shared.MIN_SUPPORT
            or plan["slots"] != {area: list(slots) for area, slots in SLOTS.items()}):
        raise ValueError("Daylight registration dependencies changed")
    seasonal.validate_isolation(plan["cases"], EXCLUDED)
    by_time = {s.start.isoformat(): s for s in archive[2]}
    cache = args.output / "data"
    cache.mkdir(parents=True, exist_ok=True)
    digest = sha256(args.plan)
    with TemporaryDirectory(prefix="fy4-day-") as tmp:
        subsets = {}
        for i, case in enumerate(plan["cases"]):
            checkpoint = cache / f"{i:03d}.json"
            if checkpoint.exists():
                record = json.loads(checkpoint.read_bytes())
                if record["plan"] != digest or not all(record["case"][k] == v for k, v in case.items()):
                    raise ValueError("Unrelated daylight checkpoint")
                yield record["case"]
                continue
            scan = by_time[case["scan_utc"]]
            date = scan.start.date()
            if date not in subsets:
                folder = Path(tmp) / date.isoformat()
                folder.mkdir()
                subsets[date] = subset_catalog(tables, folder, date)
            result = fresh_core(case, scan, args, archive, subsets[date], detector, controls, supplement)
            with TemporaryDirectory(dir=cache) as pending:
                path = Path(pending) / checkpoint.name
                save(path, dict(plan=digest, case=result))
                path.rename(checkpoint)
            print(i+1, "/", len(plan["cases"]), result["status"], flush=True)
            yield result


def report(args, cases):
    """Reuse the locked pooled and matched-workload report, binding both writer and scorer."""
    if not cases or any(r["phase"] != "day" for r in cases):
        raise ValueError("Expected registered daylight windows")
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output) as tmp:
        folder = Path(tmp)
        # This frozen writer uses the historical argument name only to hash the detector.
        writer = SimpleNamespace(known=args.known, plan=args.plan, night_profile=args.day_profile,
                                 registration_commit=args.registration_commit, output=folder)
        shared.report(writer, [{k: v for k, v in r.items() if k != "supplemental"} for r in cases])
        audit = json.loads((folder / "audit.json").read_bytes())
        audit["reporter_sha256"] = audit["benchmark_sha256"]
        audit["benchmark_sha256"] = sha256(Path(__file__))
        scored = [r for r in cases if r["status"] == "scored"]
        if not args.known and args.probable_profile:
            if any("supplemental" not in r for r in scored):
                raise ValueError("Missing registered CLM=2 comparison")
            audit["supplemental"] = dict(domain="CLM=2 and DQF=1 only. Excluded from all primary metrics.",
                profile_sha256=sha256(args.probable_profile), scans=shared.combine(scored, "supplemental"))
        # Preserve the preselected candidate. The optical route is a secondary comparison.
        alternative = []
        for r in scored:
            pair = r["common"]["equal"].get("optical_fhs")
            if pair:
                alternative.append(dict(r, common=dict(r["common"], equal={"fhs": pair})))
        if alternative:
            records = shared.combine(alternative, "common", "fhs")
            secondary = paired_metrics.summarize(records, baseline="fhs")
            secondary.pop("promotion")
            secondary.update(paired_cores=len(alternative), unmatched_cores=len(scored)-len(alternative),
                             comparison="Secondary optical comparator at the FHS count per core.")
            audit["optical_at_fhs"] = secondary
        audit["daylight_support"] = {}
        for region in ("all", "north", "se_asia", "cloudy_se_asia"):
            group = [r for r in scored if region == "all" or r["region"] == region or (
                region == "cloudy_se_asia" and r["region"] == "se_asia" and (r["cloud_fraction"] or 0.) >= .4)]
            totals = {k: sum(r["counts"][k] for r in group) for k in ("catalog", "eligible", "positive", "weak")}
            totals.update(cores=len(group), cloud_obscured=sum(r["catalog_cloud"] for r in group),
                          optical=sum(r["optical_support"] for r in group))
            for key in ("probably_clear", "invalid_clm", "clear_unusable"):
                totals[key] = sum(r[key] for r in group)
            missing = sum(totals[k] for k in ("cloud_obscured", "probably_clear", "invalid_clm", "clear_unusable"))
            if totals["positive"] + missing != totals["catalog"] or totals["optical"] > totals["eligible"]:
                raise ValueError("Inconsistent daylight support")
            audit["daylight_support"][region] = totals
        save(folder / "receipt.json", audit)
        for name in (*audit["tables_sha256"], "audit.json"):
            path = folder / ("receipt.json" if name == "audit.json" else name)
            dest = args.output / name
            if dest.exists():
                if sha256(dest) != sha256(path):
                    raise FileExistsError(f"Existing result differs: {dest}")
            else:
                path.rename(dest)


def main():
    cli = input_parser(__doc__)
    for key in ("countries", "profile", "thermal-profile", "day-profile", "inventory", "plan"):
        cli.add_argument("--" + key, type=Path, required=True)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--inventory-only", action="store_true")
    mode.add_argument("--register", action="store_true")
    mode.add_argument("--known", action="store_true")
    cli.add_argument("--cache", type=Path, help="Reflective development cache for --known only")
    cli.add_argument("--probable-profile", type=Path, help="Separate CLM=2 comparison on new dates only")
    cli.add_argument("--registration-commit")
    cli.add_argument("--verify-bytes", action="store_true")
    args = cli.parse_args()
    if args.inventory_only:
        if args.inventory.exists():
            cli.error("Refusing to replace an inventory")
        inventory(args)
        return
    if args.known != bool(args.cache):
        cli.error("Use --cache only and always with --known")
    if args.probable_profile and args.known:
        cli.error("Use module1.probable_clear for the separate reviewed-date diagnostic")
    if (args.output / "audit.json").exists():
        cli.error("Completed daylight report already exists")
    if not args.known and not args.register:
        args.registration_commit = shared.committed_plan(args.plan, args.registration_commit)
    profile = seasonal.local_calibration.checked_profile(args.profile, args.land_zip)
    detector = daylight.load_detector(args.day_profile)
    if detector[0]["parent"] != sha256(args.profile):
        raise ValueError("Daylight profile uses a different parent model")
    archive = seasonal.frozen_archive(args)
    if args.known:
        cases = replay_known(args, archive, detector)
    else:
        supplement = (probable_clear.load_detector(args.probable_profile, args.day_profile)
                      if args.probable_profile else None)
        thermal = seasonal.thermal_context.checked_profile(args.thermal_profile, args.land_zip)
        policy = json.loads(args.lock.read_bytes())
        if seasonal.fingerprints(args) != policy["sources"] or thermal["previous_lock_sha256"] != sha256(args.lock):
            raise ValueError("Control detector inputs changed")
        tables = verified_catalog(json.loads(args.targets.read_bytes())["tables"], args.catalog_root)
        if args.register:
            register(args, archive, tables)
            return
        cases = replay_fresh(args, archive, tables, detector, (profile, thermal, policy, seasonal.load_bundle(args)),
                             supplement)
    report(args, list(cases))


if __name__ == "__main__":
    main()
