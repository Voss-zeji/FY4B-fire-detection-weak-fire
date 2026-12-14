"""Audit archived date availability and check static land support before registration."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from functools import lru_cache
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from module1.inland import inland_mask_from_land_zip
from module1.local_calibration import checked_profile
from module1.native_validation import save
from module1.observations import FULL_SIZE, SCAN_NAME, Scan, Window, nav_tile, read_line_midpoints
from module1.rule import write_records
from module1.viirs_clear_support import sha256
from . import daylight_benchmark as day, independent_windows as grid, night_benchmark as night
from . import seasonal_benchmark as season
from .fhs_replay import verified_catalog
from .fhs_inventory import PRODUCTS, index_files
from .independent_windows import CORE, HALO, SIZE


MIN_LAND = CORE**2 // 4


def available_groups(group):
    """Filename-level upper bound only. Require a common version of both native L1 channels."""
    if not all(group.get(product) for product in PRODUCTS):
        return False
    versions = [{SCAN_NAME.fullmatch(p.name)[5] for p in group[k]} for k in ("FDI_2000M", "FDI_4000M")]
    return bool(versions[0] & versions[1])


def date_support(times, fitted, reviewed, screened):
    """Count dates, not scenes. Three days of prior coverage cannot be borrowed from later scans."""
    totals, usage, remaining = Counter(), defaultdict(Counter), defaultdict(list)
    for t in sorted(times):
        date = t.date().isoformat()
        if date in fitted:
            role = "fitting"
        elif date in reviewed:
            role = "retrospective"
        elif sum(t - timedelta(days=k) in times for k in range(1, 11)) < 3:
            role = "short_history"
        else:
            role = "remaining"
            remaining[date].append(t.strftime("%H:%M"))
        usage[date][role] += 1
        totals[role] += 1
    minimum = night.MIN_SUPPORT["reference_dates"]
    return dict(counts=dict(totals), by_date=dict(usage), remaining_utc=dict(remaining),
                remaining_with_prior_screening=sorted(set(remaining) & screened),
                maximum_possible_dates=len(remaining), minimum_reference_dates_per_region=minimum,
                enough_dates_possible=len(remaining) >= minimum)


def availability(args):
    """Use only local filenames and signed input receipts, without opening the download client."""
    root = args.availability
    refs, models = root / "module2", root / "module1"
    inventory = (refs / "march_transfer_inventory.json", models / "local_evidence/inventory.json")
    profiles = (models / "daylight/model/detector_lock.json", models / "night_consensus/detector_lock.json")
    plans = (refs / "march_transfer_windows.json", refs / "noaa20_march_windows.json")
    earlier = models / "physics_comparison/fhs_202403/support.json"
    windows = models / "local_evidence/windows.json"
    bindings = {p.relative_to(root).as_posix(): sha256(p) for p in (*inventory, *profiles, *plans, earlier, windows)}

    def read(p):
        return json.loads(p.read_bytes())

    primary, polar = map(read, plans)
    if (primary["sources"]["day"]["inventory"] != sha256(inventory[0])
            or polar["sources"]["parent"] != sha256(plans[0])
            or primary["sources"]["day"]["day"] != sha256(profiles[0])
            or primary["sources"]["night"]["night_profile"] != sha256(profiles[1])
            or primary["sources"]["support"] != sha256(earlier)
            or read(windows)["sources"]["inventory"] != sha256(inventory[1])):
        raise ValueError("Mismatched archive or model bindings")
    seen = index_files([args.drop, args.archive], "")
    possible = {k for k, group in seen.items() if available_groups(group)}
    registered, times = set(), set()
    for entry in inventory:
        view = SimpleNamespace(archive=args.archive, drop=args.drop, inventory=entry, verify_bytes=args.verify_bytes)
        for scan in season.frozen_archive(view)[2]:
            if scan.start in times:
                raise ValueError("Duplicate nominal scan in inventory")
            registered.add((scan.start.strftime(season.STAMP), scan.nominal_end.strftime(season.STAMP)))
            times.add(scan.start)
    if registered - possible:
        raise ValueError("Missing paired observation in the declared native directories")
    fitted = {r["scan_utc"][:10] for f in profiles for r in read(f)["inputs"].values()}
    reviewed = {r["scan_utc"][:10] for plan in (primary, polar) for r in plan["cases"]}
    previous = read(earlier)
    screened = {r["scan_utc"][:10] for r in previous["cases"]}
    screened.update(datetime.strptime(r["start"], season.STAMP).date().isoformat() for r in previous["screening"])
    dates = date_support(times, fitted, reviewed, screened)
    months = {}
    for month in sorted({k[0][:6] for k in seen}):
        groups = [g for k, g in seen.items() if k[0].startswith(month)]
        months[month] = {p: sum(bool(g.get(p)) for g in groups) for p in PRODUCTS}
        months[month]["matched"] = sum(available_groups(g) for g in groups)
    status = "needs_input_review" if possible - registered else (
        "insufficient_dates" if not dates["enough_dates_possible"] else "requires_event_and_coverage_review")
    return dict(status=status, independently_accepted=False, registered=len(registered),
                unregistered=sorted(possible - registered), date_support=dates, months=months,
                sources=bindings, code=sha256(Path(__file__)), verify_bytes=args.verify_bytes,
                scope="1050E AGRI only. Counts exclude duplicates. Remaining dates are an upper bound before "
                      "prior screening, event, viewing, cloud and reference requirements; no test scores read.")


def calendar(phase):
    module, first = (day, 20) if phase == "day" else (night, 8)
    month = "202409" if phase == "day" else "202408"
    for region, slots in module.SLOTS.items():
        for date, hhmm in enumerate(slots, first):
            yield region, f"{month}{date:02d}{hhmm}00"


def geometry(args, example):
    """Cache only static masks. No CLM, fire decisions or thermal quality enter the search."""
    @lru_cache(maxsize=96)
    def tile(row, col):
        win = Window(row-HALO, col-HALO, SIZE, SIZE)
        coords = nav_tile(args.archive, example, win, 1)[1]
        a = dict(lat=coords[..., 0].astype("f4"), lon=coords[..., 1].astype("f4"))
        covered = season.catalog_mask(a, args.countries)
        land = inland_mask_from_land_zip(args.land_zip, coords, margin_cells=2) if covered.any() else covered
        return coords, covered & land
    return tile


def support(tile, origin, scan, times, area, phase):
    y, x = origin
    coords, inland = tile(y, x)
    rows = times[y-HALO:y+CORE+HALO]
    if len(rows) != SIZE or not np.isfinite(rows).all():
        return 0
    panel = grid._panel(coords, scan, rows, area, phase)
    if not panel[SIZE//2, SIZE//2]:
        return 0
    return int((inland & panel)[HALO:-HALO, HALO:-HALO].sum())


def choose_control(anchors, matched, original, count):
    """Preserve the original when adequate. Otherwise use the nearest qualifying empty core."""
    if original is None:
        return None, 0, 0
    before = count(original)
    if before >= MIN_LAND:
        return original, before, before
    candidates = {(r + dy*CORE, c + dx*CORE) for r, c in anchors
                  for dy in range(-2, 3) for dx in range(-2, 3)
                  if grid._fits(r + dy*CORE, c + dx*CORE)}

    def priority(origin):
        r, c = origin
        return min(abs(r-y) + abs(c-x) for y, x in anchors), r, c

    for r, c in sorted(candidates - set(anchors) - {original}, key=priority):
        if (matched.r.between(r-HALO, r+CORE+HALO-1) & matched.c.between(c-HALO, c+CORE+HALO-1)).any():
            continue
        cells = count((r, c))
        if cells >= MIN_LAND:
            return (r, c), before, cells
    return original, before, before


def nominal_targets(matched, scan, times, area, phase):
    """Preview only. Never use nominal windows for a scored plan."""
    if matched.empty:
        return [], None
    coords = matched[["latitude", "longitude"]].to_numpy()[:, None, :]
    mask = grid._panel(coords, scan, times[matched.r.to_numpy()], area, phase)[:, 0]
    cells = matched.loc[mask].drop_duplicates(["r", "c"])
    scores = cells.groupby([(cells.r // CORE)*CORE, (cells.c // CORE)*CORE]).size()
    ordered = scores.sort_values(ascending=False, kind="stable").index
    anchors = [(int(r), int(c)) for r, c in ordered if grid._fits(r, c)][:3]
    return anchors, grid._control_core(anchors, matched, scan, times, area, phase) if anchors else None


def identities(args, draft, phase, archive):
    """Enforce the complete original registration before applying the geometry-only rule."""
    if phase not in ("night", "day"):
        raise ValueError("Unknown control phase")
    source = draft["sources"]
    for key, path in (("profile", args.profile), ("inventory", args.inventory),
                      ("admin_0", args.countries), ("firms", args.targets)):
        if sha256(path) != source[key]:
            raise ValueError(f"Changed draft input: {key}")
    checked_profile(args.profile, args.land_zip)
    for scale in (1, 2):
        path, _ = nav_tile(args.archive, archive[2][0], Window(0, 0, 16, 16), scale)
        if sha256(path) != source["navigation"][path.relative_to(args.archive).as_posix()]["sha256"]:
            raise ValueError("Changed navigation LUT")
    module = day if phase == "day" else night
    if ({s.start.strftime(season.STAMP) for s in archive[2]} != set(module.requested_times())
            or draft["slots"] != {r: list(s) for r, s in module.SLOTS.items()}
            or draft["minimum_per_region"] != night.MIN_SUPPORT or "control_design" in draft):
        raise ValueError("Unrecognized or previously processed registration")
    groups = defaultdict(list)
    for case in draft["cases"]:
        if case["phase"] != phase:
            raise ValueError("Unexpected phase")
        stamp = datetime.fromisoformat(case["scan_utc"]).strftime(season.STAMP)
        groups[case["region"], stamp].append(case)
    missing = {(r["region"], r["scan"]) for r in draft["unavailable"]}
    if set(groups) & missing or set(groups) | missing != set(calendar(phase)):
        raise ValueError("Registration dropped or added a scheduled region/scan")
    return groups


def assess(args, phase, tables, draft=None):
    module = day if phase == "day" else night
    if draft is None:
        stamps = [datetime.strptime(t, season.STAMP).replace(tzinfo=timezone.utc) for t in module.requested_times()]
        scans = [Scan(t, t+timedelta(seconds=899), "1050", None, None) for t in stamps]
        offsets = (np.arange(FULL_SIZE) + .5) * 900 / FULL_SIZE

        def clock(scan):
            return scan.start.timestamp() + offsets
    else:
        archive = season.frozen_archive(args)
        _, _, scans, masks, products = archive
        groups = identities(args, draft, phase, archive)

        @lru_cache(maxsize=16)
        def clock(scan):
            return read_line_midpoints(scan, Window(0, 0, FULL_SIZE, FULL_SIZE))

    scans = sorted(scans, key=lambda s: s.start)
    by_time = {s.start.strftime(season.STAMP): s for s in scans}
    viirs = [p for p in tables if p.name.startswith("viirs-snpp_")]
    fire = season.catalog(viirs, scans[0], scans[0].start.date().isoformat(), scans[-1].start.date().isoformat())
    fire = fire.sort_values(["utc", "latitude", "longitude", "frp"], kind="stable")
    tile = geometry(args, scans[0])
    rows = []
    for region, token in calendar(phase):
        scan = by_time[token]
        matched = grid._matches(fire, scan, scans, clock)
        times = clock(scan)
        if draft is None:
            anchors, original = nominal_targets(matched, scan, times, region, phase)
        else:
            assigned = groups[region, token]
            expected = grid.select_windows(fire, scans, masks, products, [token], region, phase)
            if len(expected) != len(assigned) or any(
                    any(row[k] != v for k, v in target.items()) for row, target in zip(assigned, expected)):
                raise ValueError("Draft differs from the original line-clock window selection")
            anchors = [(r["core"]["row"], r["core"]["col"]) for r in assigned if not r["control"]]
            control = next((r for r in assigned if r["control"]), None)
            original = (control["core"]["row"], control["core"]["col"]) if control else None
        chosen, old, new = choose_control(anchors, matched, original,
            lambda origin: support(tile, origin, scan, times, region, phase))
        if draft is not None and control is not None:
            if new < MIN_LAND:
                # Retain the original coordinates in the audit and the untouched draft.
                # A tiny shoreline fragment cannot qualify as a control date.
                draft["cases"].remove(control)
            else:
                r, c = chosen
                control.update(core=asdict(Window(r, c, CORE, CORE)), static_land_cells=new,
                               window=asdict(Window(r-HALO, c-HALO, SIZE, SIZE)))
        row = dict(clock="nominal" if draft is None else "observed", phase=phase, region=region,
                   stamp=token, anchors=len(anchors), original=original, proposed=chosen,
                   static_before=old, static_after=new)
        rows.append(row)
        print(phase, region, token, old, new, flush=True)
    return rows


def check_final(cases, phase, rows):
    module = day if phase == "day" else night
    grid.validate_isolation(cases, module.EXCLUDED)
    keys = {(r["scan_utc"], r["core"]["row"], r["core"]["col"]) for r in cases}
    if not cases or len(keys) != len(cases):
        raise ValueError("Empty selection or repeated core across regions")
    actual = {(c["region"], datetime.fromisoformat(c["scan_utc"]).strftime(season.STAMP)):
              (c["core"]["row"], c["core"]["col"], c["static_land_cells"]) for c in cases if c["control"]}
    expected = {(r["region"], r["stamp"]): (*r["proposed"], r["static_after"]) for r in rows
                if r["static_after"] >= MIN_LAND}
    if (actual != expected or len(actual) != sum(c["control"] for c in cases)
            or any(r["clock"] != "observed" for r in rows)):
        raise ValueError("Control audit does not match the final observed-clock cohort")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    for key in ("catalog-root", "drop", "inventory", "draft", "profile", "countries", "land-zip", "targets"):
        cli.add_argument("--" + key, type=Path)
    cli.add_argument("--verify-bytes", action="store_true")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--forecast", action="store_true")
    mode.add_argument("--availability", type=Path, metavar="RESULTS", help="Check local paired dates only")
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Do not overwrite a registration or forecast")
    if args.availability:
        if not args.drop or args.draft:
            cli.error("Availability requires --drop and cannot process a draft")
        save(args.output, availability(args))
        return
    if not all((args.countries, args.land_zip, args.targets)):
        cli.error("Need --countries, --land-zip and --targets for control geometry")
    tables = verified_catalog(json.loads(args.targets.read_bytes())["tables"], args.catalog_root)
    if args.forecast:
        if args.output.suffix != ".csv" or args.draft:
            cli.error("Forecasts are CSV only and cannot alter a registration")
        write_records(args.output, [r for phase in ("night", "day") for r in assess(args, phase, tables)])
        return
    if not all((args.draft, args.drop, args.inventory, args.profile)):
        cli.error("Need --draft, --drop, --inventory and --profile for registration")
    draft = json.loads(args.draft.read_bytes())
    phase, = {r["phase"] for r in draft["cases"]}
    rows = assess(args, phase, tables, draft)
    check_final(draft["cases"], phase, rows)
    for row in rows:
        row["status"] = "qualified" if row["static_after"] >= MIN_LAND else "no_qualifying_control"
    draft["control_design"] = dict(original_sha256=sha256(args.draft), selector=sha256(Path(__file__)),
        minimum_static_cells=MIN_LAND, controls=rows, rule="Keep adequate original controls. Otherwise take "
        "the nearest core to any anchor by Manhattan distance (ties by row and column). Limit both offsets "
        "to two core widths, require 25% static in-region inland and catalog support, and no matched nominal "
        "or high-confidence S-NPP vegetation fires in the full expanded window. Keep unqualified controls "
        "only in this audit and the original draft. Never replace after registration, even if all cloudy.")
    save(args.output, draft)


if __name__ == "__main__":
    main()
