"""Separate NOAA-20 transfer check on other March scans, without changing the S-NPP panel."""

from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from urllib.request import urlopen

import numpy as np
import pandas as pd

from module1.native_validation import save
from module1.negative_support import weather_fire_exclusion
from module1.observations import FULL_SIZE, Window, clm_scan_key, read_line_midpoints
from module1.reference import load_points
from module1.rule import parse_utc, write_records
from module1.viirs_clear_support import sha256
from . import daylight_benchmark as day, independent_windows as grid, month_transfer as march, night_benchmark as night
from . import seasonal_benchmark as season
from .fhs_inventory import COUNTRIES, STAMP, URL
from .fhs_replay import input_parser, subset_catalog, verified_catalog


DIRECTORY = "https://firms.modaps.eosdis.nasa.gov/data/country/yearly_summary_files.txt"
SENSOR = "viirs-jpss1"


def filenames():
    return [URL.format(sensor=SENSOR, country=country) for country in COUNTRIES]


def check_rows(frame):
    times = frame.acq_time
    if (frame.empty or not frame.satellite.eq("N20").all() or not frame.instrument.eq("VIIRS").all()
            or not frame.latitude.between(-90, 90).all() or not frame.longitude.between(-180, 180).all()
            or not frame.acq_date.str.startswith("2024-").all() or not frame.acq_date.is_monotonic_increasing
            or not times.between(0, 2359).all() or not (times % 100 < 60).all()
            or not frame.confidence.isin(("l", "n", "h")).all() or not frame.daynight.isin(("D", "N")).all()):
        raise ValueError("Unexpected NOAA-20 platform, dates, coordinates or quality fields")
    pd.to_datetime(frame.acq_date, format="%Y-%m-%d", errors="raise")


def inventory(downloads, destination):
    """Bind the national annual files in their temporary download location."""
    if destination.exists():
        raise FileExistsError("Do not replace the original reference ledger")
    with urlopen(DIRECTORY, timeout=45) as response:
        listing = {r["filename"]: r for r in csv.DictReader(response.read().decode().splitlines())}
    rows = []
    for url in filenames():
        name = url.rsplit("/", 1)[1]
        path = downloads / name
        size = int(listing[name]["size"])
        if path.stat().st_size != size:
            raise ValueError(f"Unexpected published file size for {name}")
        df = pd.read_csv(path, usecols=["latitude", "longitude", "acq_date", "acq_time", "satellite",
                                       "instrument", "confidence", "version", "daynight", "type", "frp"])
        check_rows(df)
        rows.append(dict(url=url, path=str(path), bytes=size, sha256=sha256(path), rows=len(df),
                         updated=listing[name]["updated"], versions=sorted(df.version.astype(str).unique()),
                         first_date=df.acq_date.iloc[0], last_date=df.acq_date.iloc[-1]))
        print(name, len(df), "rows verified", flush=True)
    save(destination, dict(sensor=SENSOR, platform="N20", year=2024, directory=DIRECTORY, tables=rows,
                           storage="Temporary local country files. Authoritative node archives not yet verified."))


def verified_files(path, root):
    registry = json.loads(path.read_bytes())
    if (registry["sensor"] != SENSOR or registry["platform"] != "N20" or registry["year"] != 2024
            or sorted(r["url"] for r in registry["tables"]) != sorted(filenames())):
        raise ValueError("Incomplete or different NOAA-20 reference inventory")
    files = []
    for row in registry["tables"]:
        name = row["url"].rsplit("/", 1)[1]
        source = root / name if root else Path(row["path"])
        if source.name != name or source.stat().st_size != row["bytes"] or sha256(source) != row["sha256"]:
            raise ValueError(f"Missing or changed NOAA-20 input: {name}")
        files.append(source)
    return files


def sources(args):
    return dict(parent=sha256(args.primary), parent_commit=args.primary_commit,
                registry=sha256(args.noaa), script=sha256(Path(__file__)))


def registration(args, archive, files, original):
    _, _, scans, masks, products = archive
    times = {s.start for s in scans}
    used = {parse_utc(r["scan_utc"]) for r in original["cases"]}
    fire = season.catalog(files, scans[0], "2024-03-19", "2024-03-28")
    fire = fire.sort_values(["utc", "latitude", "longitude", "frp"], kind="stable")
    seen = march.prior_windows(*(json.loads(p.read_bytes()) for p in (args.support, args.previous, args.example)))
    for row in original["cases"]:
        seen[parse_utc(row["scan_utc"])].append(("snpp_transfer", Window(**row["window"])))

    @lru_cache(maxsize=64)
    def clock(scan):
        return read_line_midpoints(scan, Window(0, 0, FULL_SIZE, FULL_SIZE))

    overlap = Counter()
    for scan in scans:
        if scan.start not in used:
            continue
        points = grid._matches(fire, scan, scans, clock).drop_duplicates(["r", "c"])
        for row in original["cases"]:
            if parse_utc(row["scan_utc"]) != scan.start:
                continue
            win = Window(**row["core"])
            inside = (points.r.between(win.row, win.row+win.height-1)
                      & points.c.between(win.col, win.col+win.width-1))
            overlap[row["phase"] + "_" + row["region"]] += int(inside.sum())

    cases, missing = [], []
    for phase in ("day", "night"):
        tokens = [s.strftime(STAMP) for s in sorted(times - used)
                  if s.day in march.DAYS and (s.hour < 12) == (phase == "day")
                  and march.sampling_context(s, times)["history_days"] >= 3]
        for area in march.REGIONS:
            choices = grid.select_windows(fire, scans, masks, products, tokens, area, phase)
            for d in march.DAYS:
                batch = [r for r in choices if parse_utc(r["scan_utc"]).day == d]
                selected = march.take_daily(batch, times, seen)
                if not selected:
                    missing.append(dict(phase=phase, region=area, day=d))
                cases.extend(dict(c, reference_sensor="NOAA-20") for c in selected)
    cases.sort(key=lambda c: (c["scan_utc"], c["region"], c["core"]["row"], c["core"]["col"]))
    validate(cases, used, times)
    save(args.plan, dict(independent=False, sources=sources(args), cases=cases, unavailable=missing,
        sensor="NOAA-20 VIIRS", parent_overlap=dict(overlap),
        scope="Separate retrospective March 2024 NOAA-20 panel. Never pool with S-NPP. No promotion verdict.",
        selection="All target scans used for the S-NPP transfer panel excluded. Same per-region/day ranking, "
                  "clock, geometry and history requirements. No replacements after registration. "
                  "The calendar and physical fire sites may overlap; overpass times differ.",
        background="Exclude all types and confidences of NOAA-20, S-NPP and MODIS within one cell and "
                   "450 seconds of the target line. Only NOAA-20 nominal/high type 0 defines positives."))
    print("Registered", len(cases), "NOAA-20 cores. Same-scan geometric matches on S-NPP cores", dict(overlap))


def validate(cases, excluded_times, available):
    keys = set()
    for r in cases:
        when = parse_utc(r["scan_utc"])
        key = when, r["core"]["row"], r["core"]["col"]
        if (when in excluded_times or when not in available or key in keys
                or when.strftime("%Y%m") != "202403" or when.day not in march.DAYS
                or r["reference_sensor"] != "NOAA-20" or r["history_days"] < 3):
            raise ValueError("NOAA-20 target outside registration or repeated")
        keys.add(key)
    if not keys:
        raise ValueError("No NOAA-20 target cells")


def period_table(files, output):
    """Only a temporary date subset; retain other fire types for background exclusion."""
    with output.open("x", newline="", encoding="utf8") as stream:
        first = True
        for path in files:
            for frame in pd.read_csv(path, chunksize=100000, dtype={"acq_time": str, "confidence": str}):
                selected = frame[frame.acq_date.between("2024-03-18", "2024-03-29")]
                selected.to_csv(stream, index=False, header=first)
                first = False
                if frame.acq_date.iloc[-1] > "2024-03-29":
                    break


def other_references(a, scan, win, scans, n20, snpp, modis):
    """Retain the declared N20 positives and screen additional S-NPP fire neighbors."""
    target = read_line_midpoints(scan, win)
    lo, hi = np.nanmin(target), np.nanmax(target)
    span = [datetime.fromtimestamp(t, timezone.utc) for t in (lo, hi)]
    clocks = {s.start: read_line_midpoints(s, win) for s in scans if s.subpoint == scan.subpoint
              and s.start.timestamp() <= hi+900 and s.nominal_end.timestamp() >= lo-900}
    for key, path in (("high", n20), ("modis", modis)):
        points = load_points([path], win, scan.subpoint, *span, "high", 0)
        a[key] = night.matched_cells(points, clocks, scan.start, a["eligible"].shape) & a["eligible"]
    if np.any(a["high"] & ~a["positive"]):
        raise ValueError("High-confidence NOAA-20 reference outside primary cells")
    snpp_points = load_points([snpp], win, scan.subpoint, *span, "all", None)
    remove = weather_fire_exclusion(snpp_points, target, a["eligible"].shape)
    removed = int((a["background"] & a["owned"] & remove).sum())
    a["background"] &= ~remove
    return removed


def score(row, scan, args, archive, n20, ancillary, models, controls):
    view, cloud, scans, masks, products = archive
    win = Window(**row["window"])
    product = products[clm_scan_key(scan)]
    if product.name != row["fhs"]:
        raise ValueError("Different official product")
    quality = season.thermal_window_quality(scan, win)
    if quality["zero_dn_window"]:
        return dict(row, status="joint_zero", quality=quality)
    config = SimpleNamespace(archive=view, cloud_dir=cloud, land_zip=args.land_zip, modis_zip=ancillary["modis"])
    info, a = season.sample(row, config, [n20], scans, masks)
    core = season.core_domain(a["eligible"].shape, win, Window(**row["core"]))
    owned = core & season.catalog_mask(a, args.countries)
    a["owned"] = owned
    info["snpp_excluded_background"] = other_references(
        a, scan, win, scans, n20, ancillary["viirs-snpp"], ancillary["modis"])
    observed = a["panel"] & owned & a["valid"]
    info.update(status="scored", quality=quality,
                cloud_fraction=float(a["cloudy"][observed].mean()) if observed.any() else None,
                outside_catalog=int((a["eligible"] & core & ~owned).sum()),
                catalog_cloud=int((a["catalog"] & owned & a["cloudy"]).sum()),
                counts={k: int((a[k] & owned).sum()) for k in info["counts"]})
    _, flags, _ = season.operating_points(a, row["phase"], *controls)
    if row["phase"] == "day":
        light = day.daylight_channels.reflectance(scan, win)
        return day.score_case(info, a, light, flags, scan, product, models["day"], known=False)
    return night.score_case(info, a, flags, scan, product, models["night"])


def publish(args, plan, results):
    """The sensor-specific report cannot become a formal promotion decision."""
    expected = [r for r in plan["cases"] if r["phase"] == args.phase]
    for r, original in zip(results, expected, strict=True):
        if r["status"] not in ("joint_zero", "scored") or any(r[k] != v for k, v in original.items()):
            raise ValueError("Incomplete NOAA-20 panel")
    with TemporaryDirectory(dir=args.output) as tmp:
        folder = Path(tmp)
        writer = SimpleNamespace(**vars(args))
        writer.known, writer.output = True, folder
        public = [dict({k: v for k, v in c.items() if k != "novel"}, stage="retrospective") for c in results]
        (day.report if args.phase == "day" else night.report)(writer, public)
        audit = json.loads((folder / "audit.json").read_bytes())
        if audit["independent"] or "fhs_superiority" in audit or any(
                "promotion" in section or "eligible_for_promotion" in section for section in audit["primary"].values()):
            raise ValueError("NOAA-20 cross-check cannot qualify a detector")
        scored = [r for r in results if r["status"] == "scored"]
        audit.update(phase=args.phase, sensor=plan["sensor"], scope=plan["scope"],
                     registration_commit=args.registration_commit, transfer_sha256=sha256(Path(__file__)),
                     coverage=march.coverage(results), persistence=march.persistence(scored),
                     unavailable=[r for r in plan["unavailable"] if r["phase"] == args.phase],
                     snpp_excluded_background=sum(r["snpp_excluded_background"] for r in scored))
        for name, rows in (("sensitivity.csv", march.sensitivity(scored)),
                           ("candidates.csv", [p for c in scored for p in c["candidates"]])):
            if rows:
                write_records(folder / name, rows)
                audit["tables_sha256"][name] = sha256(folder / name)
        for name in audit["tables_sha256"]:
            with (folder / name).open(encoding="utf8", newline="") as stream:
                records = [dict(reference_sensor="NOAA-20", **row) for row in csv.DictReader(stream)]
            labelled = folder / ("polar_" + name)
            write_records(labelled, records)
            audit["tables_sha256"][name] = sha256(labelled)
        save(folder / "receipt.json", audit)
        for name in (*audit["tables_sha256"], "audit.json"):
            path = folder / ("receipt.json" if name == "audit.json" else "polar_" + name)
            dest = args.output / name
            if not dest.exists():
                path.rename(dest)
            elif sha256(dest) != sha256(path):
                raise FileExistsError(f"Different NOAA-20 results at {dest}")


def evaluate(args, plan, archive, files, tables, models, controls):
    by_time = {s.start.isoformat(): s for s in archive[2]}
    cache = args.output / "data"
    cache.mkdir(parents=True, exist_ok=True)
    digest = sha256(args.plan)
    results = []
    cases = [r for r in plan["cases"] if r["phase"] == args.phase]
    if not cases:
        raise ValueError("No assigned alternate scans")
    with TemporaryDirectory(prefix="fy4-n20-") as tmp:
        n20 = Path(tmp) / "viirs-jpss1.csv"
        period_table(files, n20)
        subsets = {}
        for i, row in enumerate(cases):
            file = cache / f"{i:03d}.json"
            if file.exists():
                record = json.loads(file.read_bytes())
                if record["plan"] != digest or any(record["case"][k] != v for k, v in row.items()):
                    raise ValueError("Different prior checkpoint")
                results.append(record["case"])
                continue
            scan = by_time[row["scan_utc"]]
            date = scan.start.date()
            if date not in subsets:
                folder = Path(tmp) / date.isoformat()
                folder.mkdir()
                subsets[date] = subset_catalog(tables, folder, date)
            result = score(row, scan, args, archive, n20, subsets[date], models, controls)
            with TemporaryDirectory(dir=cache) as pending:
                scratch = Path(pending) / file.name
                save(scratch, dict(plan=digest, case=result))
                scratch.rename(file)
            results.append(result)
            print(args.phase, i+1, "/", len(cases), row["scan_utc"], result["status"], flush=True)
    publish(args, plan, results)


def main():
    cli = input_parser(__doc__)
    for key in ("profile", "thermal-profile", "night-profile", "day-profile", "probable-profile", "support",
                "previous", "example", "countries", "inventory", "primary", "plan", "noaa"):
        cli.add_argument("--" + key, type=Path, required=True)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--inventory-only", action="store_true")
    mode.add_argument("--register", action="store_true")
    mode.add_argument("--phase", choices=("night", "day"))
    cli.add_argument("--verify-bytes", action="store_true")
    cli.add_argument("--registration-commit")
    cli.add_argument("--primary-commit", help="Original pre-scoring S-NPP plan commit")
    args = cli.parse_args()
    if args.inventory_only:
        inventory(args.catalog_root or Path.home() / "Downloads", args.noaa)
        return
    if args.phase:
        if (args.output / "audit.json").exists():
            cli.error("Refusing to replace published NOAA-20 results")
        args.registration_commit = night.committed_plan(args.plan, args.registration_commit)
    elif args.plan.exists():
        cli.error("NOAA-20 registration already exists")
    args.primary_commit = night.committed_plan(args.primary, args.primary_commit)
    parent = json.loads(args.primary.read_bytes())
    archive = season.frozen_archive(args)
    if parent["independent"] is not False or parent["sources"] != march.sources(args, archive[2][0]):
        raise ValueError("S-NPP transfer inputs changed")
    files = verified_files(args.noaa, args.catalog_root)
    tables = verified_catalog(json.loads(args.targets.read_bytes())["tables"], args.catalog_root)
    profile = season.local_calibration.checked_profile(args.profile, args.land_zip)
    thermal = season.thermal_context.checked_profile(args.thermal_profile, args.land_zip)
    policy = json.loads(args.lock.read_bytes())
    if season.fingerprints(args) != policy["sources"] or thermal["previous_lock_sha256"] != sha256(args.lock):
        raise ValueError("Controls differ from the original detector")
    models = dict(day=day.daylight.load_detector(args.day_profile), night=night.night.load_detector(args.night_profile))
    controls = profile, thermal, policy, season.load_bundle(args)
    if args.register:
        registration(args, archive, files, parent)
    else:
        plan = json.loads(args.plan.read_bytes())
        if plan["independent"] is not False or plan["sources"] != sources(args):
            raise ValueError("Changed or invalid NOAA-20 plan")
        validate(plan["cases"], {parse_utc(r["scan_utc"]) for r in parent["cases"]},
                 {s.start for s in archive[2]})
        evaluate(args, plan, archive, files, tables, models, controls)


if __name__ == "__main__":
    main()
