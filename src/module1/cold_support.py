"""Compare native 4 km spectral evidence on the two completed northern March night panels."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import h5py
import numpy as np

from . import night_consensus
from .daylight_calibration import codes
from .native_validation import save
from .observations import Window, decode_line_times, line_midpoints, read_band
from .rule import parent_to_child, space_background
from .viirs_clear_support import sha256
from module2 import night_benchmark, paired_metrics, polar_transfer, seasonal_benchmark as season
from module2.fhs_replay import subset_catalog, verified_catalog


def parent_evidence(coarse, colors, good):
    """The two middle-wave channels share exactly the same control and center geometry."""
    common = good & (coarse[3] > 0) & np.isfinite(colors).all(axis=0)
    clean = common & (coarse[4] == 1)
    evidence = []
    usable = common.copy()
    for delta in colors:
        base, mad, source = space_background(delta, clean, common)
        usable &= source > 0
        z = (delta - base) / np.maximum(1.5, 1.4826 * mad)
        evidence.append(np.clip(z, -3., 4.))
    return parent_to_child(usable), [parent_to_child(np.where(usable, field, 0.)) for field in evidence]


def score_maps(a, scan, window, detector):
    """Use no labels. Preserve the original ranking if the auxiliary support is missing."""
    lock, models = detector
    score, flags = night_consensus.detect(a, lock["selected"], models)
    grid = window.slices(2)
    with h5py.File(scan.coarse) as source:
        bands = [read_band(source, ch, grid) for ch in (7, 8, 13)]
        times = line_midpoints(*decode_line_times(source["NOMObs/NOMObsTime"][grid[0]]).T)
    good = np.isfinite(times[:, None]) & ~np.logical_or.reduce([b.rail for b in bands])
    colors = np.stack([b.temperature - bands[2].temperature for b in bands[:2]])
    available, (z7, z8) = parent_evidence(a["coarse"], colors, good)
    return dict(baseline=score, c07=score + .5*z7, c08=score + .5*z8,
                corroborated=score + .5*np.minimum(z7, z8)), flags, available


def measure_panel(row, a, masks, support):
    return dict(methods=paired_metrics.measure(masks, a, support),
                positives=codes(a["positive"] & support, row["window"]),
                alarms={name: codes(v & support, row["window"]) for name, v in masks.items()})


def replay_one(row, previous, a, scan, detector):
    inputs = {k: a[k] for k in ("fine", "coarse", "temporal", "spatial", "peak", "eligible", "edge")}
    scores, active, available = score_maps(inputs, scan, Window(**row["window"]), detector)
    support = a["eligible"] & a["owned"]
    original = previous["native"]
    if (codes(active & support, row["window"]) != original["alarms"]["candidate"]
            or codes(a["positive"] & support, row["window"]) != original["positives"]
            or paired_metrics.measure({"candidate": active}, a, support)["candidate"] != original["methods"]["candidate"]):
        raise ValueError("Could not reproduce the locked nighttime detector")
    row_info = dict(scan_utc=row["scan_utc"], phase="night", region="north",
                    auxiliary_cells=int((support & available).sum()),
                    auxiliary_references=int((support & a["positive"] & available).sum()),
                    references_without_original_budget=int(original["methods"]["candidate"]["reference"]
                                                           if not (active & support).any() else 0))
    uniform = np.zeros_like(support)
    uniform.flat[np.flatnonzero(support)[:int(support.sum())//1000]] = True
    for key, target in (("original_budget", active), ("uniform_budget", uniform)):
        masks = {name: paired_metrics.equal_alerts(value, target, support) for name, value in scores.items()}
        if any(m is None for m in masks.values()):
            raise ValueError("Insufficient finite scores for the common workload")
        if key == "original_budget" and not np.array_equal(masks["baseline"], active & support):
            raise ValueError("Original workload does not reproduce original positions")
        row_info[key] = measure_panel(row, a, masks, support)
    return row_info


def summarize(cases):
    results = {}
    for key in ("original_budget", "uniform_budget"):
        by_scan = night_benchmark.combine(cases, key)
        comparison = paired_metrics.summarize(by_scan, candidate="c08", baseline="c07")
        comparison.pop("promotion")
        comparison["comparison"] = "C08 minus C07 on identical support and per-core alert counts"
        if len({v["alerts"] for v in comparison["methods"].values()}) != 1:
            raise ValueError("Control workload mismatch")
        results[key] = comparison
    for key in ("auxiliary_cells", "auxiliary_references", "references_without_original_budget"):
        results[key] = sum(c[key] for c in cases)
    return results


def run(args):
    profile = args.root / "detector_lock.json"
    detector = night_consensus.load_detector(profile)
    refs = args.refs
    args.inventory = refs / "march_transfer_inventory.json"
    plan = refs / ("noaa20_march_windows.json" if args.noaa else "march_transfer_windows.json")
    primary = refs / "march_transfer_windows.json"
    directory = args.root / ("noaa20" if args.noaa else "march")
    report_path = directory / "audit.json"
    report = json.loads(report_path.read_bytes())
    design = json.loads(plan.read_bytes())
    sources = json.loads(primary.read_bytes())["sources"]["night"]
    targets = refs / "firms_202403_targets.json"
    if (report["independent"] or report["phase"] != "night" or report["plan_sha256"] != sha256(plan)
            or sha256(args.inventory) != sources["inventory"] or sha256(profile) != report["detector_sha256"]
            or sha256(args.land_zip) != detector[0]["land"] or sha256(targets) != sources["firms"]
            or sha256(args.countries) != sources["admin_0"]
            or any(sha256(directory / k) != v for k, v in report["tables_sha256"].items())):
        raise ValueError("Cold-signal test requires the completed registered March report")
    tables = verified_catalog(json.loads(targets.read_bytes())["tables"], args.catalog_root)
    view, cloud, scans, masks, _ = season.frozen_archive(args)
    by_time = {s.start.isoformat(): s for s in scans}
    entries = [r for r in design["cases"] if r["phase"] == "night"]
    selected = [(i, r) for i, (r, meta) in enumerate(zip(entries, report["cores"], strict=True))
                if r["region"] == "north" and meta["status"] == "scored"]
    if not selected:
        raise ValueError("No northern observations")
    receipt = dict(plan=sha256(plan), report=sha256(report_path), detector=sha256(profile),
                   diagnostic=sha256(Path(__file__)))
    cache = directory / "data/cold"
    cache.mkdir(exist_ok=True)
    cases = []
    with TemporaryDirectory(prefix="fy4-cold-") as tmp:
        n20 = None
        if args.noaa:
            registry = refs / "firms_noaa20_2024.json"
            if design["sources"]["registry"] != sha256(registry) or design["sources"]["parent"] != sha256(primary):
                raise ValueError("NOAA-20 archive changed")
            n20 = Path(tmp) / "noaa.csv"
            polar_transfer.period_table(polar_transfer.verified_files(registry, args.catalog_root), n20)
        subsets = {}
        for number, (i, row) in enumerate(selected, 1):
            path = cache / f"{i:03d}.json"
            source = cache.parent / path.name
            identity = dict(receipt, checkpoint=sha256(source))
            if path.exists():
                old = json.loads(path.read_bytes())
                if old["source"] != identity:
                    raise ValueError("Different auxiliary experiment")
                cases.append(old["case"])
                continue
            original = json.loads(source.read_bytes())
            if original["plan"] != receipt["plan"] or any(original["case"][k] != v for k, v in row.items()):
                raise ValueError("Different original window")
            scan = by_time[row["scan_utc"]]
            date = scan.start.date()
            if date not in subsets:
                folder = Path(tmp) / str(date)
                folder.mkdir()
                subsets[date] = subset_catalog(tables, folder, date)
            subset = subsets[date]
            config = SimpleNamespace(archive=view, cloud_dir=cloud, land_zip=args.land_zip, modis_zip=subset["modis"])
            _, a = season.sample(row, config, [n20 or subset["viirs-snpp"]], scans, masks)
            win = Window(**row["window"])
            core = season.core_domain(a["eligible"].shape, win, Window(**row["core"]))
            a["owned"] = core & season.catalog_mask(a, args.countries)
            if n20:
                polar_transfer.other_references(a, scan, win, scans, n20, subset["viirs-snpp"], subset["modis"])
            else:
                night_benchmark.auxiliary_matches(a, scan, win, scans, subset)
            result = replay_one(row, original["case"], a, scan, detector)
            with TemporaryDirectory(dir=cache) as work:
                pending = Path(work) / path.name
                save(pending, dict(source=identity, case=result))
                pending.rename(path)
            cases.append(result)
            print("north", number, "/", len(selected), row["scan_utc"], flush=True)
    save(args.output, dict(independent=False, sensor=report.get("sensor", "S-NPP VIIRS"), sources=receipt,
        scope="March high-latitude nighttime ranking only. No threshold change or operational verdict.",
        budgets="Match existing detector count per core, also rank floor(eligible/1000) per core.",
        scores="Base detector plus 0.5 times the clipped native 4 km color anomaly of C07, C08 or their minimum.",
        cores=len(cases), **summarize(cases)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "refs", "archive", "drop", "land-zip", "countries", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--catalog-root", type=Path)
    cli.add_argument("--verify-bytes", action="store_true")
    cli.add_argument("--noaa", action="store_true")
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Existing signal audit")
    run(args)
