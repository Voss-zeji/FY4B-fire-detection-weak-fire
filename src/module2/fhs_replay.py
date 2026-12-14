"""Pair FYDataService batches in place and run the locked detector against real FHS."""

import argparse
from collections import Counter
from dataclasses import astuple
from datetime import datetime, timedelta
import json
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pandas as pd

from module1.context_detector import benchmark_fhs, fingerprints, load_bundle
from module1.fhs import FHS_NAME
from module1.input_inventory import thermal_window_quality
from module1.native_validation import save
from module1.observations import SCAN_NAME, Window, clm_scan_key, index_clm, index_scans
from module1.rule import TEMPORAL_RESIDUAL_LAGS
from module1.viirs_clear_support import sha256
from .fhs_inventory import COUNTRIES, PRODUCTS, STAMP, SUBPOINT, URL, index_files, inspect_metadata


class ArchiveView:
    """Read-only virtual folders for the existing L1 and CLM index readers."""
    def __init__(self, archive, paths, kind=None):
        self.archive, self.paths, self.kind = archive, paths, kind

    def __truediv__(self, name):
        if name == "03_定位查找表与压缩原件":
            return self.archive / name
        if name in ("01_L1原始观测", "FDI"):
            return self
        if name in ("2000M", "4000M"):
            return ArchiveView(self.archive, self.paths, "FDI_" + name)
        raise ValueError(f"Unexpected archive folder: {name}")

    def is_dir(self):
        return self.kind in self.paths

    def rglob(self, pattern):
        return (p for p in self.paths[self.kind] if p.match(pattern))

    def __str__(self):
        return f"FYDataService {self.kind or 'FDI'} in-place index"


def pair_batches(index, first, last):
    paths = {name: [] for name in PRODUCTS}
    problems = []
    starts = set()
    for (start, _), products in sorted(index.items()):
        if not first <= start <= last or not products.get("FDI_2000M") or not products.get("FDI_4000M"):
            continue
        available = {}
        for kind in paths:
            valid = []
            for p in sorted(products.get(kind, ())):
                info = inspect_metadata(p, kind)
                if info["status"] == "metadata_ok":
                    valid.append(p)
                else:
                    problems.append(info)
            available[kind] = valid
        fine, coarse = [{SCAN_NAME.fullmatch(p.name)[5]: p for p in available["FDI_" + size]}
                        for size in ("2000M", "4000M")]
        versions = set(fine) & set(coarse)
        if not versions:
            continue
        if start in starts:
            raise ValueError(f"Ambiguous L1 scan end for {start}")
        starts.add(start)
        version = max(versions)
        paths["FDI_2000M"].append(fine[version])
        paths["FDI_4000M"].append(coarse[version])
        for key in ("CLM", "FHS"):
            if available[key]:
                paths[key].append(max(available[key], key=lambda p: p.name))
    return paths, problems


def paired_inputs(archive, paths):
    view, cloud = ArchiveView(archive, paths), ArchiveView(archive, paths, "CLM")
    scans = {clm_scan_key(s): s for s in index_scans(view)}
    products = {FHS_NAME.fullmatch(p.name).groups(): p for p in paths["FHS"]}
    return view, cloud, scans, index_clm(cloud), products


def verified_catalog(tables, root=None):
    """Allow a relocated copy only if it is identical to the registered collection."""
    remaining = {URL.format(sensor=s, country=c) for s in ("viirs-snpp", "modis") for c in COUNTRIES}
    paths = []
    for table in tables:
        url = table["url"]
        name = PureWindowsPath(table["path"]).name
        if url not in remaining or url.rsplit("/", 1)[1] != name:
            raise ValueError(f"Unexpected or duplicate FIRMS source: {name}")
        remaining.remove(url)
        path = root / name if root else Path(table["path"])
        if not path.is_file() or path.stat().st_size != table["bytes"] or sha256(path) != table["sha256"]:
            raise ValueError(f"Missing or changed FIRMS country file: {path}")
        paths.append(path)
    if remaining:
        raise ValueError("Incomplete FIRMS inventory")
    return paths


def subset_catalog(tables, work, date):
    """Retain every confidence and type for the background exclusion."""
    selected = {}
    for sensor in ("viirs-snpp", "modis"):
        target = work / (sensor + ".csv")
        files = [path for path in tables if path.name.startswith(sensor + "_")]
        if not files:
            raise ValueError(f"No {sensor} tables")
        first = True
        with target.open("x", encoding="utf8", newline="") as stream:
            for path in files:
                for chunk in pd.read_csv(path, chunksize=100000, dtype={"acq_time": str, "confidence": str}):
                    valid = chunk.acq_date.between((date - timedelta(days=1)).isoformat(),
                                                   (date + timedelta(days=1)).isoformat())
                    chunk.loc[valid].to_csv(stream, index=False, header=first)
                    first = False
        selected[sensor] = target
    return selected


def run(args):
    plan = json.loads(args.targets.read_bytes())
    policy = json.loads(args.lock.read_bytes())
    if fingerprints(args) != policy["sources"]:
        raise ValueError("Code or inputs no longer match the locked detector")
    tables = verified_catalog(plan["tables"], args.catalog_root)
    targets = {}
    for row in plan["targets"]:
        for t in row["priority"]:
            stamp = t["scan_start_utc"]
            if stamp in targets:
                raise ValueError(f"Ambiguous registered window for {stamp}")
            targets[stamp] = (row, t)
    if not all(t in targets for t in args.scans):
        raise ValueError("Only use the previously enumerated FIRMS target times")
    index = index_files([args.drop], plan["month_utc"])
    bundle = load_bundle(args)
    args.output.mkdir(parents=True, exist_ok=True)
    for stamp in args.scans:
        row, target = targets[stamp]
        when = datetime.strptime(stamp, STAMP)
        path = args.output / (stamp + ".json")
        if path.exists():
            raise FileExistsError(path)
        first = (when - timedelta(days=10, hours=3, minutes=15)).strftime(STAMP)
        last = (when + timedelta(minutes=15)).strftime(STAMP)
        paths, errors = pair_batches(index, first, last)
        key = (SUBPOINT, stamp, target["scan_end_utc"])
        if not paths["FDI_2000M"]:
            print(stamp, "No paired L1, not evaluated", flush=True)
            continue
        view, cloud, scans, masks, products = paired_inputs(args.archive, paths)
        if key not in scans or key not in masks or key not in products:
            print(stamp, "Incomplete L1/CLM/FHS, not evaluated", flush=True)
            continue
        win = Window(**target["window"])
        quality = thermal_window_quality(scans[key], win)
        if quality["zero_dn_window"]:
            raise ValueError(f"{stamp}: unusable all-zero C07 and C13 window")
        starts = {k[1] for k in scans}
        complete = {k[1] for k in scans.keys() & masks.keys()}
        previous_days = sum((when - timedelta(days=n)).strftime(STAMP) in complete for n in range(1, 11))
        lags = [n for n in TEMPORAL_RESIDUAL_LAGS if (when - timedelta(minutes=n)).strftime(STAMP) in complete]
        adjacent = [n for n in (-15, 15) if (when + timedelta(minutes=n)).strftime(STAMP) in starts]
        print(stamp, row["phase"], row["region"], "days", previous_days, "lags", lags, flush=True)
        with TemporaryDirectory(prefix="fy-fhs-calendar-") as scratch:
            work = Path(scratch)
            inputs = subset_catalog(tables, work, when.date())
            config = SimpleNamespace(archive=view, cloud_dir=cloud,
                region=row["region"], phase=row["phase"], fhs=products[key], window=astuple(win),
                land_zip=args.land_zip, lock=args.lock, points=[inputs["viirs-snpp"]],
                modis_zip=inputs["modis"], output=work/"case.json")
            benchmark_fhs(config, policy, bundle)
            result = json.loads(config.output.read_bytes())
        result["viirs"][0]["path"] = "three-day S-NPP subset, countries listed in source inventory"
        result["modis"]["path"] = "three-day MODIS subset, countries listed in source inventory"
        result.update(targets_sha256=sha256(args.targets), source_sha256=sha256(Path(__file__)),
                      nominal_history_days=previous_days, present_lags_min=lags, adjacent_l1_min=adjacent,
                      thermal_quality=quality,
                      target_l1_sha256={p.name: sha256(p) for p in (scans[key].fine, scans[key].coarse)},
                      l1_pairs=len(starts), pairs_with_clm=len(complete),
                      input_batches=dict(Counter(p.parent.name for files in paths.values() for p in files)),
                      times_with_clm=sorted(complete), invalid_inputs=errors,
                      reference_scope="S-NPP positives. S-NPP and MODIS background exclusion. 10 countries. "
                                      "History and adjacent scan availability vary.")
        save(path, result)
        print(stamp, "paired support", result["supported"], result["methods"]["fhs"], flush=True)


def input_parser(description):
    parser = argparse.ArgumentParser(description=description)
    for name in ("archive", "native", "image-report", "image-weights", "regions", "supplement",
                 "land-zip", "lock", "targets", "drop", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--catalog-root", type=Path, help="Optional directory of identical FIRMS tables")
    return parser


if __name__ == "__main__":
    parser = input_parser(__doc__)
    parser.add_argument("--scans", nargs="+", required=True)
    run(parser.parse_args())
