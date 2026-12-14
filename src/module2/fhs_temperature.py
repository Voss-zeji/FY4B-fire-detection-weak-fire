"""Check cold-screen FHS codes at previously evaluated northern nighttime references."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path

import h5py
import numpy as np

from module1.fhs import read_fhs
from module1.native_validation import save
from module1.observations import (FULL_SIZE, RegionalDNCache, Window, block_mean, clm_scan_key,
                                  decode_line_times, line_midpoints, lookup_temperature, read_band, read_tile)
from module1.rule import parse_utc
from module1.viirs_clear_support import sha256
from .seasonal_benchmark import frozen_archive


def l1_clock(source, edge):
    day = source.attrs[f"Observing {edge} Date"].decode("ascii")
    time = source.attrs[f"Observing {edge} Time"].decode("ascii")
    return datetime.fromisoformat(f"{day}T{time}").replace(tzinfo=timezone.utc)


def timing(scan, product):
    with h5py.File(product) as fhs, h5py.File(scan.fine) as fine, h5py.File(scan.coarse) as coarse:
        delta = {}
        for key, edge in (("start", "Beginning"), ("end", "Ending")):
            product_utc = parse_utc(fhs.attrs[f"time_coverage_{key}"].decode("ascii"))
            for label, source in (("fine", fine), ("coarse", coarse)):
                delta[label + "_" + key] = (product_utc - l1_clock(source, edge)).total_seconds()
        lut = fine["Calibration/CALChannel08"]
        return dict(scan_utc=scan.start.isoformat(), fhs=product.name, fine=scan.fine.name, coarse=scan.coarse.name,
                    fhs_minus_l1_seconds=delta, fhs_software=fhs.attrs["Version Of Software"].decode("ascii"),
                    fhs_description=fhs["FHS"].attrs["Description"].decode("ascii"),
                    c08_2km_declared_range=lut.attrs["valid_range"].tolist(),
                    c08_2km_lut_range=[float(lut[:].min()), float(lut[:].max())])


def measurements(scan, product, case, cache):
    win = Window(**case["window"])
    _, good = read_fhs(product, scan, win)
    raw = read_tile(scan, win, raw_cache=cache)
    with h5py.File(product) as source, h5py.File(scan.coarse) as coarse:
        flags, dqf = (source[k][win.slices()] for k in ("FHS", "DQF"))
        low = read_band(coarse, 8, win.slices(2), raw_cache=cache).temperature
        clock = line_midpoints(*decode_line_times(coarse["NOMObs/NOMObsTime"][win.slices(2)[0]]).T)
        low[~np.isfinite(clock)] = np.nan
    derived = lookup_temperature(block_mean(raw.c07.radiance), raw.c07)
    common = set(case["common"]["positives"])
    core = Window(**case["core"])
    for cell in case["native"]["positives"]:
        y, x = divmod(cell, FULL_SIZE)
        i, j = y - win.row, x - win.col
        if not (core.row <= y < core.row+core.height and core.col <= x < core.col+core.width):
            raise ValueError("Reference outside its assigned core")
        if bool(good[i, j]) != (cell in common):
            raise ValueError("FHS support differs from the scored common domain")
        ii, jj = i//2, j//2
        values = dict(c07_2km=raw.c07.temperature[i, j], c07_4km=raw.c07_coarse.temperature[ii, jj],
                      c07_parent=derived[ii, jj], c08_4km=low[ii, jj], c13_4km=raw.c13.temperature[ii, jj])
        yield dict(scan_utc=case["scan_utc"], row_2km=y, col_2km=x, fhs=int(flags[i, j]),
                   dqf=int(dqf[i, j]), common=bool(good[i, j]),
                   **{k: round(float(v), 3) if np.isfinite(v) else None for k, v in values.items()})


def summarize(records):
    counts = Counter((r["fhs"], r["dqf"]) for r in records)
    groups = []
    for (code, quality), n in sorted(counts.items()):
        cells = [r for r in records if (r["fhs"], r["dqf"]) == (code, quality)]
        stats = {}
        for channel in ("c07_2km", "c07_4km", "c07_parent", "c08_4km", "c13_4km"):
            valid = [r[channel] for r in cells if r[channel] is not None]
            stats[channel] = dict(finite=len(valid), below_200=sum(v < 200 for v in valid),
                                  minimum=min(valid) if valid else None, maximum=max(valid) if valid else None,
                                  median=float(np.median(valid)) if valid else None)
        groups.append(dict(fhs=code, dqf=quality, n=n, kelvin=stats))
    return groups


def audit(args):
    plan = json.loads(args.plan.read_bytes())
    registration = json.loads(args.primary.read_bytes())
    report = json.loads((args.report / "audit.json").read_bytes())
    if (report["phase"] != "night" or report["independent"] or report["plan_sha256"] != sha256(args.plan)
            or registration["sources"]["night"]["inventory"] != sha256(args.inventory)
            or (args.primary != args.plan and plan["sources"]["parent"] != sha256(args.primary))
            or any(sha256(args.report / k) != v for k, v in report["tables_sha256"].items())):
        raise ValueError("Expected a completed March nighttime transfer result")
    _, _, scans, _, products = frozen_archive(args)
    by_time = {s.start.isoformat(): s for s in scans}
    groups, digests = defaultdict(list), {}
    expected = [r for r in plan["cases"] if r["phase"] == "night"]
    for i, (reg, meta) in enumerate(zip(expected, report["cores"], strict=True)):
        if reg["region"] != "north" or meta["status"] != "scored":
            continue
        path = args.report / "data" / f"{i:03d}.json"
        record = json.loads(path.read_bytes())
        case = record["case"]
        if record["plan"] != report["plan_sha256"] or any(case[k] != v for k, v in reg.items()):
            raise ValueError("Wrong northern checkpoint")
        if len(case["native"]["positives"]) != meta["counts"]["positive"]:
            raise ValueError("Reference support changed")
        digests[path.name] = sha256(path)
        groups[reg["scan_utc"]].append(case)
    clocks, records = [], []
    for stamp, cases in sorted(groups.items()):
        scan = by_time[stamp]
        product = products[clm_scan_key(scan)]
        if any(r["fhs"] != product.name or r["fine"] != scan.fine.name or r["coarse"] != scan.coarse.name
               for r in cases):
            raise ValueError("Unpaired acquisition")
        clocks.append(timing(scan, product))
        windows = [Window(**r["window"]) for r in cases]
        y, x = min(w.row for w in windows), min(w.col for w in windows)
        cover = Window(y, x, max(w.row+w.height for w in windows)-y, max(w.col+w.width for w in windows)-x)
        cache = RegionalDNCache(cover, 256*1024**2)
        for case in cases:
            if case["native"]["positives"]:
                records.extend(measurements(scan, product, case, cache))
    if len({(r["scan_utc"], r["row_2km"], r["col_2km"]) for r in records}) != len(records):
        raise ValueError("Duplicated northern cell")
    result = dict(sensor=report.get("sensor", "S-NPP VIIRS"), plan=report["plan_sha256"],
                  report=sha256(args.report / "audit.json"), source=sha256(Path(__file__)),
                  scope="Scored northern night reference cells only. Diagnostic of available L1 and FHS "
                        "metadata; no inference about the internal FHS algorithm, no change of common support.",
                  checkpoints=digests, registered_scans=clocks, reference=len(records),
                  common=sum(r["common"] for r in records), groups=summarize(records), cells=records)
    save(args.output, result)
    print(result["sensor"], len(records), "northern night reference cells", result["common"], "common")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "drop", "inventory", "primary", "plan", "report", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--verify-bytes", action="store_true")
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Refusing to replace an existing temperature audit")
    audit(args)
