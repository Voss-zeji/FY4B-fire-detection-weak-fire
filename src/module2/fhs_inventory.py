"""Rank FIRMS-supported FY-4B windows and inventory scan metadata without reading payloads."""

import argparse
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime
from functools import cache
from hashlib import file_digest
import json
import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from module1.fhs import FHS_NAME
from module1.observations import CLM_NAME, FULL_SIZE, SCAN_NAME, Window
from module1.reference import project_grid
from module2.regional_windows import region_mask

COUNTRIES = ("China Myanmar Thailand Mongolia Kazakhstan Russian_Federation "
             "Cambodia Vietnam Indonesia Malaysia").split()
URL = "https://firms.modaps.eosdis.nasa.gov/data/country/{sensor}/2024/{sensor}_2024_{country}.csv"
PRODUCTS = ("FHS", "CLM", "FDI_2000M", "FDI_4000M")
FIELDS = "latitude longitude acq_date acq_time confidence daynight type".split()
SUBPOINT = "1050"
STAMP = "%Y%m%d%H%M%S"


def read_tables(downloads, month, *, sources=None):
    tables, points = [], []
    for sensor in ("viirs-snpp", "modis"):
        for country in COUNTRIES:
            url = URL.format(sensor=sensor, country=country)
            name = url.rsplit("/", 1)[1]
            path = sources[name] if sources is not None else downloads / name
            table = {"path": str(path), "url": url, "month_records": None, "sha256": None, "bytes": None}
            tables.append(table)
            if not path.is_file():
                continue
            with path.open("rb") as stream:
                table.update(sha256=file_digest(stream, "sha256").hexdigest(), bytes=stream.seek(0, 2),
                             month_records=0)
                stream.seek(0)
                for chunk in pd.read_csv(stream, usecols=FIELDS, dtype={k: str for k in FIELDS[2:]},
                                         chunksize=100_000):
                    rows = chunk[chunk.acq_date.str.startswith(month, na=False)]
                    table["month_records"] += len(rows)
                    confidence = rows.confidence.str.strip().str.lower()
                    good = (confidence.isin(["n", "h"]) if sensor == "viirs-snpp"
                            else pd.to_numeric(confidence, errors="coerce").ge(80))
                    rows = rows[good & rows.type.eq("0") & rows.daynight.isin(["D", "N"])]
                    utc = pd.to_datetime(rows.acq_date + rows.acq_time.str.zfill(4),
                                         format="%Y-%m-%d%H%M", utc=True, errors="coerce")
                    points.append(rows[["latitude", "longitude", "daynight"]].assign(
                        utc=utc + pd.Timedelta(seconds=30), sensor=sensor))
    columns = ["latitude", "longitude", "daynight", "utc", "sensor"]
    return tables, pd.concat(points, ignore_index=True) if points else pd.DataFrame(columns=columns)


def index_files(roots, month):
    scans = defaultdict(lambda: defaultdict(list))
    for root in dict.fromkeys(roots):
        for directory, dirs, names in os.walk(root):
            dirs[:] = [name for name in dirs if name.upper() != "FY4A"]
            for name in names:
                if not name.startswith("FY4B-") or month not in name:
                    continue
                for product, pattern in zip(PRODUCTS, (FHS_NAME, CLM_NAME, SCAN_NAME)):
                    match = pattern.fullmatch(name)
                    if match and match[1] == SUBPOINT and match[2].startswith(month):
                        if match[2] < match[3]:
                            kind = product if pattern != SCAN_NAME else f"FDI_{match[4]}M"
                            scans[match[2], match[3]][kind].append(Path(directory) / name)
                        break
    return scans


@cache
def inspect_metadata(path, product):
    size = FULL_SIZE // 2 if product in ("CLM", "FDI_4000M") else FULL_SIZE
    fields = ({"NOMObs/NOMObsTime": (size, 2), "Data/NOMChannel07": (size, size)}
              if product.startswith("FDI") else {product: (size, size), "DQF": (size, size)})
    if product == "FDI_4000M":
        fields["Data/NOMChannel13"] = (size, size)
    try:
        with h5py.File(path, "r") as source:
            shapes = {}
            for name, expected in fields.items():
                dataset = source[name]
                if not isinstance(dataset, h5py.Dataset) or dataset.shape != expected:
                    raise ValueError(f"{name}: expected shape {expected}, found {getattr(dataset, 'shape', None)}")
                if dataset.dtype.kind not in "iu":
                    raise ValueError(f"{name}: expected integer dataset")
                shapes[name] = dataset.shape
        return {"path": str(path), "status": "metadata_ok", "shapes": shapes}
    except (OSError, KeyError, RuntimeError, ValueError) as error:
        return {"path": str(path), "status": "metadata_error", "error": str(error)}


def scan_groups(points, scans):
    points = points.sort_values("utc")
    covered = np.zeros(len(points), dtype=bool)
    for key in sorted(scans):
        start, end = (pd.Timestamp(datetime.strptime(token, STAMP), tz="UTC") for token in key)
        left = points.utc.searchsorted(start)
        right = points.utc.searchsorted(end, side="right")
        if left < right:
            covered[left:right] = True
            yield key, "filename_interval", points.iloc[left:right]
    remaining = points[~covered]
    for slot, group in remaining.groupby(remaining.utc.dt.floor("15min")):
        nominal = slot.strftime(STAMP), (slot + pd.Timedelta(seconds=899)).strftime(STAMP)
        yield nominal, "utc_15min_estimate", group


def describe(candidate, scans):
    key = candidate["scan_start_utc"], candidate["scan_end_utc"]
    start, end = key
    products = {}
    versions = defaultdict(set)
    for product in PRODUCTS:
        files = [inspect_metadata(path, product) for path in sorted(set(scans.get(key, {}).get(product, [])))]
        status = ("metadata_ok" if any(f["status"] == "metadata_ok" for f in files)
                  else "metadata_error" if files else "missing")
        if product.startswith("FDI"):
            versions[product].update(SCAN_NAME.fullmatch(Path(f["path"]).name)[5]
                                     for f in files if f["status"] == "metadata_ok")
        suffix = {"FHS": "L2-_FHS-_MULT_NOM", "CLM": "L2-_CLM-_MULT_NOM"}.get(
            product, "L1-_FDI-_MULT_NOM")
        size = "2000M" if product in ("FHS", "FDI_2000M") else "4000M"
        ext = "NC" if product in ("FHS", "CLM") else "HDF"
        products[product] = {"status": status, "files": files, "download_pattern":
                             f"FY4B-_AGRI--_N_DISK_{SUBPOINT}E_{suffix}_{start}_{end}_{size}_V*.{ext}"}
    common = sorted(versions["FDI_2000M"] & versions["FDI_4000M"])
    gaps = [name for name, info in products.items() if info["status"] != "metadata_ok"]
    if all(versions.values()) and not common:
        gaps.append("FDI_common_version")
    return dict(candidate, products=products, gaps=gaps, l1_paired_versions=common,
                metadata_pair_complete=not gaps)


def inventory(downloads, fy_root, month):
    tables, points = read_tables(downloads, f"{month[:4]}-{month[4:]}")
    scans = index_files((fy_root, downloads), month)
    points = points.dropna(subset=["utc", "longitude", "latitude"]).reset_index(drop=True)
    if month == "202403":
        points = points[points.utc >= "2024-03-06"]
    rows, cols = project_grid(points.longitude.to_numpy(float), points.latitude.to_numpy(float), SUBPOINT)
    inside = (rows >= -.5) & (cols >= -.5) & (rows < FULL_SIZE - .5) & (cols < FULL_SIZE - .5)
    points = points[inside].assign(row=np.floor(rows[inside] + .5).astype(int),
                                   col=np.floor(cols[inside] + .5).astype(int))
    groups = {(phase, region): [] for phase in ("day", "night") for region in ("north", "se_asia")}
    for (start, end), basis, observations in scan_groups(points, scans) if len(points) else ():
        for (phase, region), candidates in groups.items():
            fire = observations[(observations.daynight == phase[0].upper()) &
                                region_mask(observations.latitude, observations.longitude, region)]
            size = 128 if region == "north" else 160
            origins = [((fire[axis] // (size - 32)) * (size - 32) - 16).clip(0, FULL_SIZE - size)
                       for axis in ("row", "col")]
            for (row, col), tile in fire.groupby(origins):
                cells = tile.drop_duplicates(["sensor", "row", "col"]).sensor.value_counts()
                candidates.append(dict(scan_start_utc=start, scan_end_utc=end, time_basis=basis,
                                       window=asdict(Window(int(row), int(col), size, size)),
                                       viirs_cells=int(cells.get("viirs-snpp", 0)),
                                       modis_cells=int(cells.get("modis", 0))))
    targets = []
    for (phase, region), candidates in groups.items():
        candidates.sort(key=lambda c: (month == "202403" and c["scan_start_utc"][:8] >= "20240317",
                                       c["viirs_cells"], c["modis_cells"]), reverse=True)
        viirs = [c for c in candidates if c["viirs_cells"]]
        modis = [c for c in candidates if not c["viirs_cells"]]
        best = None
        for c in viirs + modis:
            if scans.get((c["scan_start_utc"], c["scan_end_utc"]), {}).get("FHS"):
                entry = describe(c, scans)
                if entry["products"]["FHS"]["status"] == "metadata_ok":
                    best = entry
                    break
        targets.append(dict(phase=phase, region=region,
                            priority=[describe(c, scans) for c in viirs[:3]],
                            priority_shortfall=max(0, 3 - len(viirs)),
                            modis_only=[describe(c, scans) for c in modis[:3]], best_available_fhs=best))
    return dict(month_utc=month, subpoint="1050E", input_url_template=URL, tables=tables, targets=targets,
                timing="FIRMS minute midpoints; filename intervals or nominal 15-minute UTC estimates. "
                       "Final association requires module1.reference and actual L1 row UTC.",
                validation="Read-only HDF metadata checks; payload, row clocks and cloud fraction untested. "
                           "Download patterns leave the catalog version open; confirm estimated times.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("downloads", "fy-root", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--month", default="202403")
    args = parser.parse_args()
    if len(args.month) != 6 or not args.month.startswith("2024") or args.month[4:] not in {
            f"{i:02d}" for i in range(1, 13)}:
        parser.error("--month must be YYYYMM in 2024")
    if not args.downloads.is_dir() or not args.fy_root.is_dir():
        parser.error("--downloads and --fy-root must be existing directories")
    if args.output.exists() or args.output.resolve().is_relative_to(args.downloads.resolve()):
        parser.error("--output must be a new path outside Downloads")
    report = inventory(args.downloads, args.fy_root, args.month)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
