"""Inventory paired AGRI L1/CLM headers and optionally check a target's thermal codes."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
from pathlib import Path

import h5py

from .observations import FULL_SIZE, Scan, Window, clm_scan_key, index_clm, index_scans, scalar


FIELDS = ("scan_start", "scan_end", "subpoint", "l1_version", "pair_status",
          "l1_2km_parent", "l1_2km_bytes", "l1_2km_status", "l1_2km_error",
          "l1_4km_parent", "l1_4km_bytes", "l1_4km_status", "l1_4km_error",
          "clm_parent", "clm_version", "clm_bytes", "clm_status", "clm_error",
          "clm_date_created", "clm_time_coverage_end", "clm_time_status", "clm_time_error")


def thermal_window_quality(scan: Scan, window: Window) -> dict:
    """Reject a joint, whole-window DN-zero plateau. Isolated saturated pixels are retained."""
    with h5py.File(scan.fine, "r") as fine, h5py.File(scan.coarse, "r") as coarse:
        mid = fine["Data/NOMChannel07"][window.slices()]
        longwave = coarse["Data/NOMChannel13"][window.slices(2)]
        if mid.shape != (window.height, window.width) or longwave.shape != (window.height // 2, window.width // 2):
            raise ValueError("Incomplete thermal window")
        return dict(zero_dn_window=not (mid.any() or longwave.any()),
                    c07_zero=int((mid == 0).sum()), c13_zero=int((longwave == 0).sum()),
                    sun_avoidance=int(scalar(fine.attrs["Sun Avoidance Flag"]))
                    if "Sun Avoidance Flag" in fine.attrs else None)


def _dataset(source: h5py.File, name: str, shape: tuple[int, ...], kinds: str) -> None:
    item = source.get(name)
    if not isinstance(item, h5py.Dataset):
        raise ValueError(f"missing dataset {name}")
    if item.shape != shape or item.dtype.kind not in kinds:
        raise ValueError(f"{name}: shape={item.shape}, dtype={item.dtype}; expected {shape}, kinds={kinds}")


def check_l1(path: Path, scale: int, channels: tuple[int, ...]) -> None:
    size = FULL_SIZE // scale
    with h5py.File(path, "r") as source:
        for channel in channels:
            name = f"{channel:02d}"
            _dataset(source, f"Data/NOMChannel{name}", (size, size), "iu")
            lut = source.get(f"Calibration/CALChannel{name}")
            if (not isinstance(lut, h5py.Dataset) or lut.ndim != 1 or not lut.size
                    or lut.dtype.kind not in "iuf"):
                raise ValueError(f"invalid calibration LUT CALChannel{name}")
        _dataset(source, "NOMObs/NOMObsTime", (size, 2), "iu")
        coefficients = source.get("Calibration/CALIBRATION_COEF(SCALE+OFFSET)")
        if (not isinstance(coefficients, h5py.Dataset) or coefficients.ndim != 2
                or coefficients.shape[0] < max(channels) or coefficients.shape[1] != 2
                or coefficients.dtype.kind not in "iuf"):
            raise ValueError("invalid radiance calibration coefficients")
        for name in ("CalQualityFlag", "NavQualityFlag", "L1QualityFlag"):
            qa = source.get(f"QA/{name}")
            if (not isinstance(qa, h5py.Dataset) or qa.ndim != 1
                    or qa.shape[0] < max(channels) or qa.dtype.kind not in "iuf"):
                raise ValueError(f"invalid QA/{name}")


def _time(value: object) -> datetime:
    text = value.decode("ascii") if isinstance(value, bytes) else str(value)
    parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("Time zone missing")
    return parsed.astimezone(timezone.utc)


def check_clm(path: Path, start: datetime) -> tuple[str, str, str, str]:
    with h5py.File(path, "r") as source:
        _dataset(source, "CLM", (2748, 2748), "iu")
        _dataset(source, "DQF", (2748, 2748), "iu")
        created_raw = source.attrs.get("date_created")
        end_raw = source.attrs.get("time_coverage_end")
        if created_raw is None or end_raw is None:
            return str(created_raw or ""), str(end_raw or ""), "缺失", "missing date_created or time_coverage_end"
        created_text = created_raw.decode("ascii") if isinstance(created_raw, bytes) else str(created_raw)
        end_text = end_raw.decode("ascii") if isinstance(end_raw, bytes) else str(end_raw)
        try:
            created, end = _time(created_raw), _time(end_raw)
            status = "早于开始" if created < start else (
                "早于实际结束" if created < end else "时间正常")
            return created_text, end_text, status, ""
        except (TypeError, ValueError) as exc:
            return created_text, end_text, "异常", str(exc)


def build_rows(archive: Path, cloud_dir: Path, month: str, subpoint: str) -> list[dict[str, object]]:
    scans = {}
    for scan in index_scans(archive):
        key = clm_scan_key(scan)
        if key[0] == subpoint and key[1].startswith(month):
            if key in scans:
                raise ValueError(f"Multiple L1 versions for {key}")
            scans[key] = scan
    masks = {key: path for key, path in index_clm(cloud_dir).items()
             if key[0] == subpoint and key[1].startswith(month)}
    rows = []
    for key in sorted(scans.keys() | masks.keys()):
        _, start, end = key
        scan, mask = scans.get(key), masks.get(key)
        row = {"scan_start": start, "scan_end": end, "subpoint": subpoint,
               "pair_status": "clm_only" if not scan else "paired" if mask else "missing_clm"}
        if scan:
            row["l1_version"] = scan.fine.stem.rsplit("_", 1)[1]
        if mask:
            row["clm_version"] = mask.stem.rsplit("_", 1)[1]
        for kind, path in (("l1_2km", scan.fine if scan else None),
                           ("l1_4km", scan.coarse if scan else None), ("clm", mask)):
            if path is None:
                continue
            base = cloud_dir if kind == "clm" else archive
            row[kind + "_parent"] = path.parent.relative_to(base).as_posix()
            try:
                row[kind + "_bytes"] = path.stat().st_size
                if kind == "clm":
                    when = datetime.strptime(start, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
                    timing = check_clm(path, when)
                    row.update(zip(FIELDS[-4:], timing, strict=True))
                elif kind == "l1_2km":
                    check_l1(path, 1, (7,))
                else:
                    check_l1(path, 2, (7, 13))
                row[kind + "_status"] = "ok"
            except (OSError, ValueError) as exc:
                row[kind + "_status"] = "error"
                row[kind + "_error"] = str(exc)
        rows.append(row)
        if len(rows) % 500 == 0:
            print(f"Checked {len(rows)} scan keys", flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--cloud-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--month", default="202603")
    parser.add_argument("--subpoint", default="1050")
    args = parser.parse_args()
    if not args.archive.is_dir():
        parser.error(f"Archive directory not found: {args.archive}")
    if not args.cloud_dir.is_dir():
        parser.error(f"Cloud mask directory not found: {args.cloud_dir}")
    if len(args.month) != 6 or not args.month.isdigit() or not 1 <= int(args.month[4:]) <= 12:
        parser.error("--month must be YYYYMM")
    if len(args.subpoint) != 4 or not args.subpoint.isdigit():
        parser.error("--subpoint must be four digits")
    if args.output.suffix.lower() != ".csv" or args.output.exists():
        parser.error(f"Output must be a new .csv path: {args.output}")
    if not args.output.parent.is_dir():
        parser.error(f"Output parent directory not found: {args.output.parent}")

    rows = build_rows(args.archive, args.cloud_dir, args.month, args.subpoint)
    if not rows:
        parser.error("No matching observations")
    with args.output.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    pairs = Counter(row["pair_status"] for row in rows)
    timing = Counter(row.get("clm_time_status", "unreadable") for row in rows if row.get("clm_parent"))
    structural = Counter(row[f"{kind}_status"] for row in rows for kind in ("l1_2km", "l1_4km", "clm")
                         if row.get(f"{kind}_parent"))
    print(f"Total rows: {len(rows)}; pairing: {dict(pairs)}")
    print(f"Structure: {dict(structural)}")
    print(f"CLM time QC: {dict(timing)}")
    errors = [f"{row['scan_start']} {kind}: {row[f'{kind}_error']}" for row in rows
              for kind in ("l1_2km", "l1_4km", "clm") if row.get(f"{kind}_error")]
    errors += [f"{row['scan_start']} CLM time: {row['clm_time_error']}" for row in rows if row.get("clm_time_error")]
    print("Exceptions:" if errors else "Exceptions: none")
    for error in errors:
        print(f"  {error}")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
