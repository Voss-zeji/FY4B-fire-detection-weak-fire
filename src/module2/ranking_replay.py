"""Recover labelled arrays on the published March cores without touching a new date."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from module1 import __main__ as native
from module1.daylight_calibration import codes
from module1.observations import Window, clm_scan_key
from module1.viirs_clear_support import sha256
from . import daylight_channels, night_benchmark, paired_metrics, polar_transfer, seasonal_benchmark as season
from .fhs_replay import verified_catalog


def read(path):
    return json.loads(path.read_bytes())


def checkpoints(root):
    receipt = root / "native/paired.json"
    registered = read(receipt)
    if registered["independent"] or registered["table_sha256"] != sha256(receipt.with_suffix(".csv")):
        raise ValueError("Expected the published retrospective comparison")
    for key, panel in registered["panels"].items():
        sensor, phase = key.split("_")
        folder = root / ("daylight" if phase == "day" else "night_consensus")
        folder /= {"S-NPP": "march", "NOAA-20": "noaa20"}[sensor]
        if sha256(folder / "audit.json") != panel["receipt"]:
            raise ValueError("Different experiment receipt")
        for name, digest in panel["checkpoints"].items():
            path = folder / "data" / name
            if sha256(path) != digest:
                raise ValueError(f"Checkpoint changed: {path}")
            c = read(path)["case"]
            if c["phase"] != phase or c["status"] not in ("scored", "joint_zero"):
                raise ValueError("Different phase or unregistered exclusion")
            if c["status"] == "scored":
                yield key, c, root / "native/data" / f"{key}_{path.stem}.npz", digest


def verified(path, digest):
    binding = read(path.with_suffix(".json"))
    if binding != dict(checkpoint=digest, extractor=sha256(Path(__file__)), cache=sha256(path)):
        raise ValueError(f"Stale ranking arrays: {path}")
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def extract(c, scan, archive, cfg, tables, sensor, profiles):
    _, _, scans, masks, products = archive
    w = Window(**c["window"])
    n20 = sensor == "NOAA-20"
    info, a = season.sample(c, cfg, [tables["n20" if n20 else "viirs-snpp"]], scans, masks)
    if info["clm_sha256"] != c["clm_sha256"]:
        raise ValueError("Different cloud mask")
    core = season.core_domain(a["eligible"].shape, w, Window(**c["core"]))
    a["owned"] = core & season.catalog_mask(a, cfg.countries)
    if n20:
        polar_transfer.other_references(a, scan, w, scans, tables["n20"], tables["viirs-snpp"], tables["modis"])
    else:
        night_benchmark.auxiliary_matches(a, scan, w, scans, tables)
    inputs = {k: a[k] for k in ("fine", "coarse", "temporal", "edge", "eligible", "spatial", "hot", "peak")}
    if c["phase"] == "day":
        a["reflectance"] = daylight_channels.reflectance(scan, w)
        score, _, _ = native.daylight.detect(inputs, a["reflectance"], profiles[0])
        method = "optical_fhs"
    else:
        spec, weights = profiles[1]
        score, _ = native.night_consensus.detect(inputs, spec["selected"], weights)
        method = "fhs"
    fhs, good = season.read_fhs(products[clm_scan_key(scan)], scan, w)
    valid = a["eligible"] & a["owned"]
    domain = valid & good
    old = c["common"]
    matched = paired_metrics.equal_alerts(score, fhs, domain)
    if (codes(valid & a["positive"], c["window"]) != c["native"]["positives"]
            or codes(domain & a["positive"], c["window"]) != old["positives"]
            or codes(domain & fhs, c["window"]) != old["alarms"]["fhs"]
            or paired_metrics.measure({"fhs": fhs}, a, domain)["fhs"] != old["methods"]["fhs"]
            or (domain.any() and (matched is None or codes(matched, c["window"]) != old["equal"][method]["codes"]))):
        raise ValueError("Reference, domain, official product or prior ranking changed")
    return dict(a, common=domain, fhs=fhs & domain, frozen_score=score)


def run(args):
    plan = args.refs / "march_transfer_windows.json"
    source = read(plan)["sources"]["day"]
    args.inventory = args.refs / "march_transfer_inventory.json"
    targets = args.refs / "firms_202403_targets.json"
    polar = args.refs / "firms_noaa20_2024.json"
    other = read(args.refs / "noaa20_march_windows.json")["sources"]
    profiles = native.load_profiles(args.root)
    if (any(sha256(p) != source[k] for k, p in (("inventory", args.inventory), ("firms", targets),
                                               ("admin_0", args.countries)))
            or other["parent"] != sha256(plan) or other["registry"] != sha256(polar)
            or profiles[0][0]["land"] != sha256(args.land_zip)
            or profiles[2] != read(args.root / "native/paired.json")["release"]):
        raise ValueError("Changed March inputs or frozen profiles")
    archive = season.frozen_archive(args)
    scans = {s.start.isoformat(): s for s in archive[2]}
    files = verified_catalog(read(targets)["tables"], args.catalog_root)
    sources = {k: [p for p in files if p.name.startswith(k + "_")] for k in ("modis", "viirs-snpp")}
    sources["n20"] = polar_transfer.verified_files(polar, args.catalog_root)
    with TemporaryDirectory(prefix="fy4-ranked-") as tmp:
        tables = {}
        for k, paths in sources.items():
            tables[k] = Path(tmp) / (k + ".csv")
            polar_transfer.period_table(paths, tables[k])
        cfg = SimpleNamespace(archive=archive[0], cloud_dir=archive[1], land_zip=args.land_zip,
                              countries=args.countries, modis_zip=tables["modis"])
        for key, c, path, digest in sorted(checkpoints(args.root), key=lambda x: x[1]["phase"] == "day"):
            sensor = key.split("_")[0]
            if args.sensor and sensor != args.sensor:
                continue
            if not c["common"]["alarms"]["fhs"] and not args.include_zero:
                continue  # Equal-K predictions must be empty here; keep denominators in the evaluation.
            if path.with_suffix(".json").exists():
                verified(path, digest)
                continue
            a = extract(c, scans[c["scan_utc"]], archive, cfg, tables, sensor, profiles)
            path.parent.mkdir(exist_ok=True)
            with TemporaryDirectory(dir=path.parent) as stage:
                part = Path(stage) / path.name
                np.savez_compressed(part, **a)
                data = dict(checkpoint=digest, extractor=sha256(Path(__file__)), cache=sha256(part))
                part.with_suffix(".json").write_text(json.dumps(data), encoding="utf8")
                part.rename(path)
                part.with_suffix(".json").rename(path.with_suffix(".json"))
            print(path.stem, c["scan_utc"], "verified", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "refs", "archive", "drop", "land-zip", "countries"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--sensor", choices=("S-NPP", "NOAA-20"))
    cli.add_argument("--include-zero", action="store_true")
    cli.add_argument("--verify-bytes", action="store_true")
    cli.add_argument("--catalog-root", type=Path)
    run(cli.parse_args())
