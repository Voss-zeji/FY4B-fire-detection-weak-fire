"""Audit where FHS permits comparison and export the frozen detector's candidate locations."""

from dataclasses import asdict
from datetime import timedelta
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd

from module1 import input_inventory
from module1.context_detector import counts, decisions, fingerprints, load_bundle, positions
from module1.fhs import read_fhs
from module1.native_validation import save
from module1.observations import FULL_SIZE, Window, clm_scan_key, nominal_geometry, read_line_midpoints
from module1.reference import project_grid
from module1.rule import Thresholds, write_records
from module1.viirs_clear_support import sha256
from . import fhs_inventory, fhs_replay
from .fhs_inventory import STAMP, index_files, read_tables
from .fhs_replay import input_parser, pair_batches, paired_inputs, subset_catalog, verified_catalog
from .regional_samples import clouds, sample


def core_mask(window):
    """The auxiliary northern grid uses a 16-cell border around disjoint 96-cell cores."""
    mask = np.zeros((window.height, window.width), dtype=bool)
    mask[16:-16, 16:-16] = True
    return mask


def northern_screen(points, scans, masks, products):
    """Screen for coverage only. The union of valid FHS land and fire is one class here."""
    north = points[(points.daynight == "N") & (points.sensor == "viirs-snpp") &
                   (points.latitude >= 50)].copy()
    rows, cols = project_grid(north.longitude.to_numpy(), north.latitude.to_numpy(), "1050")
    north["r"], north["c"] = np.floor(rows + .5), np.floor(cols + .5)
    north = north[north.r.between(0, FULL_SIZE - 1) & north.c.between(0, FULL_SIZE - 1)].copy()
    north["seconds"] = (north.utc - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()
    for scan in scans:
        key = clm_scan_key(scan)
        if key not in masks or key not in products or not 17 <= scan.start.hour <= 19:
            continue
        local = north[north.seconds.between(scan.start.timestamp() - 450, scan.nominal_end.timestamp() + 450)]
        for (i, j), group in local.groupby([local.r // 96, local.c // 96]):
            if min(i, j) < 1 or max(i, j) * 96 + 112 > FULL_SIZE:
                continue
            win = Window(int(i) * 96 - 16, int(j) * 96 - 16, 128, 128)
            y, x = group.r.to_numpy(int) - win.row, group.c.to_numpy(int) - win.col
            clock = read_line_midpoints(scan, win)[y]
            xy = group[["latitude", "longitude"]].to_numpy()[:, None, :]
            sza, vza, _ = nominal_geometry(xy, scan, clock)
            match = ((np.abs(clock - group.seconds.to_numpy()) <= 450) &
                     (sza[:, 0] >= 90) & (vza[:, 0] < Thresholds().vza_limit))
            if not match.any():
                continue
            unique = np.zeros((128, 128), dtype=bool)
            unique[y[match], x[match]] = True
            clear = clouds(masks[key], win)[2]
            _, valid = read_fhs(products[key], scan, win)
            yield dict(start=key[1], window=asdict(win), geometric=int(unique.sum()),
                       clear=int((unique & clear).sum()), comparable=int((unique & clear & valid).sum()))


def summarize(case, arrays, flags, fhs, valid, border):
    """Keep candidate coverage independent of whether an official decision exists."""
    common = valid & border
    paired = {name: counts(alarm, arrays, common) for name, (alarm, _) in flags.items()}
    paired["fhs"] = counts(fhs, arrays, common)
    if case is not None and paired != case["methods"]:
        raise ValueError(f"Paired counts changed since the initial replay: {case['scan_utc']}")
    native = {name: counts(flags[name][0], arrays, border)
              for name in ("baseline", "previous", "candidate", "adaptive_thermal_1000")}
    return native, paired


def verify_target(record, scan, mask, product):
    expected = record["target_l1_sha256"]
    if (expected != {p.name: sha256(p) for p in (scan.fine, scan.coarse)}
            or record["clm_sha256"] != sha256(mask) or record["fhs"]["sha256"] != sha256(product)):
        raise ValueError(f"Target observation changed: {scan.start}")


def run(args):
    summary, csv = args.output / "support.json", args.output / "candidates.csv"
    if summary.exists() or csv.exists():
        raise FileExistsError("Use a fresh replay directory for the support audit")
    plan, lock = (json.loads(p.read_bytes()) for p in (args.targets, args.lock))
    if plan["month_utc"] != "202403" or fingerprints(args) != lock["sources"]:
        raise ValueError("Expected the March 2024 registry and the locked detector")
    tables = verified_catalog(plan["tables"], args.catalog_root)
    _, points = read_tables(None, "2024-03", sources={p.name: p for p in tables})
    index = index_files([args.drop], "202403")
    paths, errors = pair_batches(index, "20240301000000", "20240331235959")
    archive, cloud, indexed, masks, products = paired_inputs(args.archive, paths)
    scans = list(indexed.values())
    by_start = {s.start.strftime(STAMP): s for s in scans}
    screen = list(northern_screen(points, scans, masks, products))
    registered = {p.stem: json.loads(p.read_bytes()) for p in args.output.glob("202403????????.json")}
    if not registered or any(r["lock_sha256"] != sha256(args.lock) or r["targets_sha256"] != sha256(args.targets)
                             for r in registered.values()):
        raise ValueError("Missing or mismatched prior paired replay")
    todo = [(stamp, Window(**r["window"]), r) for stamp, r in registered.items()]
    todo += [(s["start"], Window(**s["window"]), None) for s in screen if s["comparable"]]
    bundle = load_bundle(args)
    details, candidates = [], []
    with TemporaryDirectory(prefix="fy-support-") as folder:
        catalogs = {}
        for stamp, win, prior in sorted(todo, key=lambda t: (t[0], t[1].row, t[1].col)):
            scan = by_start[stamp]
            date, key = scan.start.date(), clm_scan_key(scan)
            if prior:
                verify_target(prior, scan, masks[key], products[key])
            quality = input_inventory.thermal_window_quality(scan, win)
            if quality["zero_dn_window"]:
                if prior:
                    raise ValueError(f"Unusable registered target: {stamp}")
                details.append(dict(role="north_night_coverage_only", scan_utc=scan.start.isoformat(),
                                    window=asdict(win), status="excluded_zero_dn", thermal_quality=quality))
                continue
            if date not in catalogs:
                work = Path(folder) / date.isoformat()
                work.mkdir()
                catalogs[date] = subset_catalog(tables, work, date)
            inputs = catalogs[date]
            config = SimpleNamespace(archive=archive, cloud_dir=cloud, land_zip=args.land_zip,
                                     modis_zip=inputs["modis"])
            phase, region = (prior["phase"], prior["region"]) if prior else ("night", "north")
            case = dict(phase=phase, region=region, window=asdict(win), scan_utc=scan.start.isoformat(),
                        fine=scan.fine.name, coarse=scan.coarse.name, clm=masks[key].name)
            info, a = sample(case, config, [inputs["viirs-snpp"]], scans, masks)
            flags = decisions(a, phase, lock, bundle)
            fire, good = read_fhs(products[key], scan, win)
            border = np.ones_like(good) if prior else core_mask(win)
            native, paired = summarize(prior, a, flags, fire, good, border)
            role = "replay" if prior else "north_night_coverage_only"
            active, scores = flags["candidate"]
            for rec in positions(a, active & border, scores, win, case["scan_utc"], phase,
                                 lock["phase"][phase]["candidate"]):
                loc = rec["row_2km"] - win.row, rec["col_2km"] - win.col
                rec.update(region=region, role=role, cloud_edge=int(a["edge"][loc]),
                           viirs=int(a["positive"][loc]), fhs=int(fire[loc]) if good[loc] else "")
                candidates.append(rec)
            days = sum((scan.start - timedelta(days=n)).strftime(STAMP) in by_start for n in range(1, 11))
            details.append(dict(role=role, scan_utc=case["scan_utc"], window=case["window"],
                                status="scored" if paired["fhs"]["reference"] and paired["fhs"]["background"]
                                else "native_only", thermal_quality=quality,
                                region=region, phase=phase, nominal_history_days=days,
                                cloud_fraction=info["cloud_fraction"], fhs_sha256=sha256(products[key]),
                                native=native, paired=paired if not prior else None,
                                replay_sha256=sha256(args.output / (stamp + ".json")) if prior else None))
            print(stamp, role, "reference", native["candidate"]["reference"],
                  "comparable", paired["fhs"]["reference"], flush=True)
    # Record the exact archive available at verification, including potential history and lag inputs.
    inputs = {}
    for key, scan in indexed.items():
        for path in (scan.fine, scan.coarse, masks.get(key), products.get(key)):
            if path:
                inputs[path.relative_to(args.drop).as_posix()] = sha256(path)
    if candidates:
        write_records(csv, candidates)
    save(summary, dict(lock_sha256=sha256(args.lock), targets_sha256=sha256(args.targets),
                       source_sha256=sha256(Path(__file__)), pairs=len(scans), invalid_inputs=errors,
                       helpers_sha256={m.__name__: sha256(Path(m.__file__))
                                       for m in (input_inventory, fhs_inventory, fhs_replay)},
                       archive_sha256=inputs,
                       candidates_sha256=sha256(csv) if candidates else None,
                       screen_scope="Coverage diagnostic only. Northern S-NPP night, March 2024, 17-19 UTC hours. "
                                    "Pre-screen uses 450 s row tolerance. Final scoring uses closest available scan, "
                                    "land and radiance QA. Blank candidate FHS means unavailable.",
                       screening=screen, cases=details))


if __name__ == "__main__":
    run(input_parser(__doc__).parse_args())
