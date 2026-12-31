"""Build Module 2 proxy fire-event references from Module 1 development labels."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
from numbers import Integral
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.ndimage import label

from module1.observations import FULL_SIZE, Window, index_scans, read_line_midpoints
from module1.reference import best_match, project_grid
from module1.rule import interior

START = datetime(2026, 3, 1, tzinfo=timezone.utc)
STOP = datetime(2026, 3, 26, tzinfo=timezone.utc)
MATCH_SECONDS = 450
EVENT_SPAN = timedelta(minutes=30)
SUBPOINT = "1050"
COHORTS = ("train", "calibration", "holdout")
OFFSETS = tuple((dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1))


def event_labels(positive: np.ndarray) -> np.ndarray:
    """Label 8-connected components of a single boolean frame, with zero background."""
    if positive.ndim != 2 or positive.dtype != np.bool_:
        raise ValueError("positive must be a two-dimensional boolean array")
    return label(positive, structure=np.ones((3, 3), dtype=bool))[0]


def _utc(text: str) -> datetime:
    value = datetime.fromisoformat(text)
    if value.tzinfo is None:
        raise ValueError(f"Timestamp requires a UTC offset: {text}")
    return value.astimezone(timezone.utc)


def group_events(rows: list[dict]) -> None:
    """Assign proxy cluster IDs in place after validating all cells and cohorts."""
    cells = {}
    for row in rows:
        stamp = _utc(row["scan_utc"])
        y, x = row["row_2km"], row["col_2km"]
        if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Integral) or v < 0
               for v in (y, x)):
            raise ValueError("Cell coordinates must be nonnegative integers")
        for field in ("cohort", "phase"):
            if not isinstance(row[field], str) or not row[field].strip():
                raise ValueError(f"Invalid {field} for cell {(stamp, y, x)}")
        key = stamp, int(y), int(x)
        if key in cells:
            raise ValueError(f"Duplicate cell: {key}")
        cells[key] = row

    keys = sorted(cells)
    parents = list(range(len(keys)))

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    latest = {}
    for i, (stamp, y, x) in enumerate(keys):
        for dy, dx in OFFSETS:
            j = latest.get((y + dy, x + dx))
            # Earlier cells at the same location inside the lookback already
            # connect to its latest cell, so only that cell needs checking.
            if j is not None and stamp - keys[j][0] <= EVENT_SPAN:
                a, b = root(i), root(j)
                parents[max(a, b)] = min(a, b)
        latest[y, x] = i

    cohorts = {}
    assignments = []
    for i, key in enumerate(keys):
        anchor = root(i)
        cohort = cells[key]["cohort"]
        if cohorts.setdefault(anchor, cohort) != cohort:
            raise ValueError(f"Cross-cohort event anchored at {keys[anchor]}")
        stamp, y, x = keys[anchor]
        assignments.append(f"event-{stamp.isoformat()}-r{y}-c{x}")
    for key, event_id in zip(keys, assignments, strict=True):
        cells[key]["event_id"] = event_id


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _catalog(sources):
    fields = ["acq_date", "acq_time", "latitude", "longitude", "satellite", "confidence", "frp"]
    parts = []
    for kind, source in sources:
        columns = fields + (["type"] if kind == "VIIRS" else [])
        for chunk in pd.read_csv(source, usecols=columns, chunksize=100_000,
                                 dtype={"acq_time": str, "acq_date": str, "confidence": str}):
            qa = chunk.confidence.str.strip().str.lower()
            numeric = pd.to_numeric(qa, errors="coerce")
            high = qa.isin(("h", "high")) | (numeric >= 80)
            keep = chunk.acq_date.between("2026-03-01", "2026-03-25")
            if kind == "VIIRS":
                keep &= (chunk.type == 0) & (high | qa.isin(("n", "nominal")) | (numeric >= 30))
            else:
                keep &= high
            if keep.any():
                parts.append(chunk.loc[keep, fields].assign(kind=kind))
    if not parts:
        return pd.DataFrame(columns=[*fields, "kind", "utc", "row", "col"])
    fire = pd.concat(parts, ignore_index=True)
    stamp = pd.to_datetime(fire.acq_date + fire.acq_time.str.zfill(4),
                           format="%Y-%m-%d%H%M", utc=True)
    fire["utc"] = (stamp - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds() + 30
    r, c = project_grid(fire.longitude.to_numpy(), fire.latitude.to_numpy(), SUBPOINT)
    inside = (r >= -.5) & (r < FULL_SIZE - .5) & (c >= -.5) & (c < FULL_SIZE - .5)
    fire = fire.loc[inside].copy()
    fire["row"], fire["col"] = np.floor(r[inside] + .5).astype(int), np.floor(c[inside] + .5).astype(int)
    return fire.sort_values("utc", kind="stable")


def _matches(fire, window, times, targets):
    matches = defaultdict(list)
    if not times:
        return matches
    stamps = sorted(times)
    clock = np.stack([times[stamp] for stamp in stamps])
    valid = clock[np.isfinite(clock)]
    if not valid.size:
        return matches
    lo = fire.utc.searchsorted(valid.min() - MATCH_SECONDS, side="left")
    hi = fire.utc.searchsorted(valid.max() + MATCH_SECONDS, side="right")
    subset = fire.iloc[lo:hi]
    inside = (subset.row.between(window.row, window.row + window.height - 1)
              & subset.col.between(window.col, window.col + window.width - 1))
    for point in subset.loc[inside].itertuples(index=False):
        hit = best_match(clock[:, point.row - window.row], point.utc, MATCH_SECONDS)
        if hit is not None and stamps[hit[0]] in targets:
            matches[stamps[hit[0]], point.row, point.col, point.kind].append((point, hit[1]))
    return matches


def _reference_minutes(matches):
    """Keep one record per platform/minute and sum FRP across distinct locations."""
    groups = defaultdict(list)
    for point, offset in matches:
        groups[str(point.satellite), point.utc].append((point, offset))
    output = []
    for (platform, minute), members in sorted(groups.items()):
        powers = {}
        for point, _ in members:
            if np.isfinite(point.frp) and point.frp > 0:
                key = point.latitude, point.longitude
                powers[key] = max(powers.get(key, 0), float(point.frp))
        output.append({
            "satellite": platform, "minute_mid_utc": _iso(minute),
            "line_offset_s": round(members[0][1], 3),
            "confidence": sorted({str(point.confidence) for point, _ in members}),
            "frp_mw": sum(powers.values()) if powers else None,
            "frp_points": len(powers),
        })
    return output


def _iso(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat()


def _sample_masks(path, sample, window):
    digest = _sha256(path)
    if digest != sample["sha256"]:
        raise ValueError(f"NPZ SHA-256 mismatch: {path}")
    with np.load(path, allow_pickle=False) as stored:
        positive, background, eligible = (stored[k] for k in ("positive", "background", "eligible"))
    shape = window.height, window.width
    if any(a.shape != shape or a.dtype != np.bool_ for a in (positive, background, eligible)):
        raise ValueError(f"Invalid NPZ label masks: {path}")
    if (np.any(positive & background) or np.any((positive | background) & ~eligible)
            or positive.sum() != sample["positives"] or background.sum() != sample["background"]):
        raise ValueError(f"Inconsistent NPZ labels: {path}")
    return positive, background, eligible


def _window_rows(receipt, manifest, directory, fire, scans, read_clock):
    window = Window(**receipt["window"])
    start, end = _utc(receipt["start"]), _utc(receipt["end"])
    cohort, phase = receipt["cohort"], receipt["phase"]
    if cohort not in COHORTS or phase not in ("day", "night") or not START <= start < end <= STOP:
        raise ValueError(f"Invalid development receipt: {manifest}, {start}, {cohort}, {phase}")
    targets = {_utc(stamp) for stamp in receipt["target_scans"]}
    if any(not start <= stamp < end for stamp in targets):
        raise ValueError(f"Target outside its development interval: {manifest}, {start}")
    times = {}
    gaps = [f"Missing target scan: {stamp.isoformat()}" for stamp in sorted(targets - scans.keys())]
    candidates = [scans[stamp] for stamp in sorted(targets & scans.keys())]
    for scan in candidates:
        try:
            times[scan.start] = read_clock(scan, window)
        except (OSError, KeyError, ValueError) as error:
            gaps.append(f"Unreadable target clock {scan.start.isoformat()}: {error}")
    valid = np.concatenate([a[np.isfinite(a)] for a in times.values()]) if times else np.empty(0)
    if valid.size:
        # A candidate point may be 450 s from a target and another 450 s from a competitor.
        low, high = valid.min() - 2 * MATCH_SECONDS, valid.max() + 2 * MATCH_SECONDS
        for scan in scans.values():
            if start <= scan.start < end or scan.start.timestamp() > high or scan.nominal_end.timestamp() < low:
                continue
            try:
                times[scan.start] = read_clock(scan, window)
                if not np.all(np.isfinite(times[scan.start])):
                    gaps.append(f"Incomplete competitor clock {scan.start.isoformat()}")
            except (OSError, KeyError, ValueError) as error:
                gaps.append(f"Unreadable competitor clock {scan.start.isoformat()}: {error}")
    else:
        gaps.append("No finite target row clocks")
    matches = _matches(fire, window, times, targets)
    support = interior((window.height, window.width))
    for sample in receipt["samples"]:
        stamp = _utc(sample["scan"])
        filename = sample["file"]
        if stamp not in targets or Path(filename).name != filename or Path(filename).suffix != ".npz":
            raise ValueError(f"Invalid NPZ sample receipt: {sample}")
        path = directory / filename
        positive, background, eligible = _sample_masks(path, sample, window)
        clock = times.get(stamp, np.full(window.height, np.nan))
        captured = defaultdict(dict)
        for (matched, y, x, kind), points in matches.items():
            if matched == stamp:
                captured[kind][y - window.row, x - window.col] = points
        reconstructed = np.zeros_like(positive)
        for y, x in captured["VIIRS"]:
            reconstructed[y, x] = eligible[y, x] and support[y, x]
        missing = np.argwhere(positive & ~reconstructed)
        extra = np.argwhere(reconstructed & ~positive)
        frame_gaps = gaps.copy()
        if not np.all(np.isfinite(clock)):
            frame_gaps.append(f"{int((~np.isfinite(clock)).sum())} rows without a valid target clock")
        origin = np.array([window.row, window.col])
        labels = {"1": int(positive.sum()), "0": int(background.sum()),
                  "-1": int(positive.size - positive.sum() - background.sum())}
        scan_utc = stamp.isoformat()
        provenance = {
            "manifest": str(manifest), "sample": str(path), "sample_sha256": sample["sha256"],
            "cohort": cohort, "phase": phase, "scan_utc": scan_utc,
        }
        positives = []
        for y, x in np.argwhere(positive):
            primary = captured["VIIRS"].get((y, x), [])
            positives.append({
                **provenance, "row_2km": int(y + window.row), "col_2km": int(x + window.col),
                "label": 1, "row_mid_utc": _iso(clock[y]) if np.isfinite(clock[y]) else "",
                "reference_status": ("unverified_clock" if frame_gaps else
                                     "matched" if primary else "missing_viirs_match"),
                "viirs": _reference_minutes(primary),
                "modis": _reference_minutes(captured["MODIS"].get((y, x), [])),
            })
        auxiliary = [
            {"row_2km": int(y + window.row), "col_2km": int(x + window.col),
             "row_mid_utc": _iso(clock[y]), "label": int(0 if background[y, x] else -1),
             "modis": _reference_minutes(points)}
            for (y, x), points in sorted(captured["MODIS"].items()) if not positive[y, x]
        ]
        yield {
            **provenance, "window": receipt["window"], "window_start": start.isoformat(),
            "window_end": end.isoformat(), "label_counts": labels, "reference_gaps": frame_gaps,
            "positive_check": ("incomplete" if frame_gaps else
                               "mismatch" if missing.size or extra.size else "exact"),
            "npz_only_positive_cells": (missing + origin).tolist(),
            "recomputed_only_positive_cells": (extra + origin).tolist(),
            "modis_other_cells": auxiliary,
        }, positives


def _write_csv(path, rows, fields):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, list) else v
                             for k, v in row.items()})


def build(archive: Path, registration: Path, modis_zip: Path,
          samples: list[tuple[Path, Path]], output: Path) -> dict:
    """Write the development reference table and return its split/verification metadata."""
    registered = json.loads(registration.read_bytes())["source_point_tables_sha256"]
    if len(registered) != 3:
        raise ValueError("Registration must name three VIIRS source tables")
    modis_digest = _sha256(modis_zip)
    inputs = []
    seen = set()
    for manifest, directory in samples:
        document = json.loads(manifest.read_bytes())
        if (sorted(document["viirs_sha256"].values()) != sorted(registered.values())
                or document["modis_sha256"] != modis_digest):
            raise ValueError(f"Catalog hashes disagree with development manifest: {manifest}")
        for receipt in document["receipts"]:
            for sample in receipt["samples"]:
                path = (directory / sample["file"]).resolve()
                if path in seen:
                    raise ValueError(f"Duplicate NPZ sample: {path}")
                seen.add(path)
            inputs.append((receipt, manifest, directory))
    if len(seen) != 66:
        raise ValueError(f"Expected 66 development window-scans, got {len(seen)}")

    for filename, digest in registered.items():
        if _sha256(Path(filename)) != digest:
            raise ValueError(f"VIIRS SHA-256 mismatch: {filename}")
    with ZipFile(modis_zip) as zipped:
        members = [name for name in zipped.namelist() if name.lower().endswith(".csv")]
        if len(members) != 1:
            raise ValueError("Expected one FIRMS CSV in the MODIS ZIP")
        with zipped.open(members[0]) as stream:
            fire = _catalog([*(("VIIRS", Path(path)) for path in registered), ("MODIS", stream)])

    scans = {}
    for scan in index_scans(archive):
        if scan.subpoint == SUBPOINT and START <= scan.start < STOP:
            if scan.start in scans:
                raise ValueError(f"Duplicate AGRI scan time: {scan.start.isoformat()}")
            scans[scan.start] = scan

    frames, rows = [], []
    for receipt, manifest, directory in inputs:
        for frame, positives in _window_rows(receipt, manifest, directory, fire, scans, read_line_midpoints):
            frames.append(frame)
            rows.extend(positives)
    group_events(rows)
    rows.sort(key=lambda row: (row["scan_utc"], row["row_2km"], row["col_2km"]))
    groups = defaultdict(list)
    for row in rows:
        groups[row["event_id"]].append(row)
    events = [
        {"event_id": event_id, "cohort": members[0]["cohort"],
         "phases": sorted({r["phase"] for r in members}), "first_scan_utc": members[0]["scan_utc"],
         "last_scan_utc": members[-1]["scan_utc"], "positive_cells": len(members),
         "scan_count": len({r["scan_utc"] for r in members}),
         "samples": sorted({r["sample"] for r in members})}
        for event_id, members in groups.items()
    ]
    splits = {
        "event_definition": "Proxy fire-cell clusters, Chebyshev <=1 and scan separation <=30 min per edge",
        "association": "Nearest actual AGRI row midpoint within ±450 s, including neighboring scans",
        "primary_reference": "VIIRS nominal/high type=0, checked against saved NPZ positive mask",
        "auxiliary_reference": "High-confidence MODIS, no effect on labels or event membership",
        "registration": {"path": str(registration), "sha256": _sha256(registration)},
        "viirs_sha256": registered, "modis": {"path": str(modis_zip), "sha256": modis_digest},
        "manifests_sha256": {str(path): _sha256(path) for path, _ in samples},
        "positive_checks": {status: sum(f["positive_check"] == status for f in frames)
                            for status in ("exact", "incomplete", "mismatch")},
        "splits": {
            cohort: {
                "event_ids": [event["event_id"] for event in events if event["cohort"] == cohort],
                "window_scans": sum(f["cohort"] == cohort for f in frames),
                "label_counts": {key: sum(f["label_counts"][key] for f in frames if f["cohort"] == cohort)
                                 for key in ("1", "0", "-1")},
            }
            for cohort in COHORTS
        },
        "windows": frames,
    }
    output.mkdir(parents=True, exist_ok=True)
    paths = [output / name for name in ("positive_cells.csv", "events.csv", "splits.json")]
    if any(path.exists() for path in paths):
        raise FileExistsError(f"Reference outputs already exist in {output}")
    _write_csv(paths[0], rows, (
        "manifest", "sample", "sample_sha256", "cohort", "phase", "scan_utc", "row_2km", "col_2km",
        "label", "row_mid_utc", "reference_status", "viirs", "modis", "event_id"))
    _write_csv(paths[1], events, (
        "event_id", "cohort", "phases", "first_scan_utc", "last_scan_utc", "positive_cells", "scan_count",
        "samples"))
    with paths[2].open("x", encoding="utf-8") as stream:
        json.dump(splits, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    return splits


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "registration", "modis-zip", "output"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--samples", action="append", nargs=2, type=Path, required=True,
                     metavar=("MANIFEST", "DIR"))
    args = cli.parse_args()
    if len(args.samples) != 2:
        cli.error("Provide --samples MANIFEST DIR twice")
    report = build(args.archive, args.registration, args.modis_zip, args.samples, args.output)
    print("Positive reconstruction:", report["positive_checks"])


if __name__ == "__main__":
    main()
