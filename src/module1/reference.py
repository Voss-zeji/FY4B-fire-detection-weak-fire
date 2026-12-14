"""FIRMS positive-point matching and denominators for an AGRI replay."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import CRS, Geod, Transformer

from .observations import FULL_SIZE, Window


GEOS_A = 6378137.0
GEOS_B = 6356752.0
GEOS_HEIGHT = 35786000.0
NOMINAL_GRID_STEP_RAD = np.deg2rad(65536.0 / 20466274.0)


@dataclass(frozen=True)
class ReferencePoint:
    latitude: float
    longitude: float
    utc: float
    row: int
    col: int
    satellite: str
    frp: float


def nominal_geos_crs(subpoint: str) -> CRS:
    return CRS.from_proj4(f"+proj=geos +sweep=y +lon_0={int(subpoint) / 10} "
                         f"+h={GEOS_HEIGHT} +a={GEOS_A} +b={GEOS_B} +units=m")


def nominal_cell_area_km2(rows: np.ndarray, cols: np.ndarray, subpoint: str) -> np.ndarray:
    """Four-corner nominal 2 km cell area on the reference ellipsoid."""
    row, col = np.broadcast_arrays(np.asarray(rows, dtype="f8"), np.asarray(cols, dtype="f8"))
    offsets = np.array([[-.5,-.5],[-.5,.5],[.5,.5],[.5,-.5]], dtype="f8")
    center = (FULL_SIZE - 1) / 2
    step = NOMINAL_GRID_STEP_RAD * GEOS_HEIGHT
    x = (col.ravel()[:, None] + offsets[:, 1] - center) * step
    y = (center - row.ravel()[:, None] - offsets[:, 0]) * step
    inverse = Transformer.from_crs(nominal_geos_crs(subpoint), 4326, always_xy=True)
    lon, lat = inverse.transform(x, y)
    valid = np.isfinite(lon).all(axis=1) & np.isfinite(lat).all(axis=1)
    earth = Geod(a=GEOS_A,b=GEOS_B)
    areas = np.full(row.size, np.nan)
    for k in np.flatnonzero(valid):
        areas[k] = abs(earth.polygon_area_perimeter(lon[k],lat[k])[0]) / 1e6
    return areas.reshape(row.shape)


def project_grid(longitude: np.ndarray, latitude: np.ndarray, subpoint: str) -> tuple[np.ndarray, np.ndarray]:
    geos = nominal_geos_crs(subpoint)
    # PROJ 9.8 treats single-element arrays as scalars on one transform path.
    x, y = Transformer.from_crs(4326, geos, always_xy=True).transform(
        longitude.ravel().tolist(), latitude.ravel().tolist())
    step = NOMINAL_GRID_STEP_RAD * GEOS_HEIGHT
    center = (FULL_SIZE - 1) / 2
    return (center - np.asarray(y).reshape(latitude.shape) / step,
            center + np.asarray(x).reshape(longitude.shape) / step)


def project_elevated_grid(longitude: np.ndarray, latitude: np.ndarray,
                          ellipsoidal_height_m: np.ndarray, subpoint: str) -> tuple[np.ndarray, np.ndarray]:
    """Project a 3-D ground point along the nominal sweep-y geostationary sightline."""
    lat = np.deg2rad(latitude)
    lon = np.deg2rad(longitude - int(subpoint) / 10)
    eccentricity_sq = 1 - (GEOS_B / GEOS_A) ** 2
    normal = GEOS_A / np.sqrt(1 - eccentricity_sq * np.sin(lat)**2)
    radius = GEOS_A + GEOS_HEIGHT
    x0 = normal * np.cos(lat) * np.cos(lon)
    y0 = normal * np.cos(lat) * np.sin(lon)
    z0 = normal * (1 - eccentricity_sq) * np.sin(lat)
    # The diagnostic stays inside the existing zero-height observation domain.
    visible = (radius-x0)*x0 - y0*y0 - z0*z0*(GEOS_A/GEOS_B)**2 >= 0
    x = x0 + ellipsoidal_height_m * np.cos(lat) * np.cos(lon)
    y = y0 + ellipsoidal_height_m * np.cos(lat) * np.sin(lon)
    z = z0 + ellipsoidal_height_m * np.sin(lat)
    base = radius - x
    center = (FULL_SIZE - 1) / 2
    row = center - np.arctan2(z, np.hypot(base, y)) / NOMINAL_GRID_STEP_RAD
    col = center + np.arctan2(y, base) / NOMINAL_GRID_STEP_RAD
    return np.where(visible, row, np.inf), np.where(visible, col, np.inf)


def load_points(paths: list[Path], window: Window, subpoint: str, start: datetime,
                end: datetime, confidence: str, fire_type: int | None = 0) -> list[ReferencePoint]:
    """Read eligible FIRMS detections of the selected source type at minute resolution."""
    points: list[ReferencePoint] = []
    required = {"latitude", "longitude", "acq_date", "acq_time", "confidence",
                "satellite", "frp"}
    start_date = datetime.fromtimestamp(start.timestamp() - 450, timezone.utc).date().isoformat()
    end_date = datetime.fromtimestamp(end.timestamp() + 450, timezone.utc).date().isoformat()
    for path in paths:
        columns = set(pd.read_csv(path, nrows=0).columns)
        if fire_type not in (0, None) and "type" not in columns:
            raise ValueError(f"FIRMS source type is required in {path}")
        if not required <= columns:
            raise ValueError(f"FIRMS fields missing in {path}: {sorted(required - columns)}")
        for chunk in pd.read_csv(path, usecols=lambda key: key in required | {"type"},
                                 dtype={"acq_date": str, "acq_time": str, "confidence": str},
                                 chunksize=100_000):
            subset = chunk[chunk["acq_date"].between(start_date, end_date)]
            if fire_type is not None and "type" in subset:
                subset = subset[subset["type"] == fire_type]
            qa = subset["confidence"].str.strip().str.lower()
            numeric = pd.to_numeric(qa, errors="coerce")
            if confidence == "high":
                subset = subset[qa.isin(("h", "high")) | (numeric >= 80)]
            elif confidence != "all":
                subset = subset[qa.isin(("n", "nominal", "h", "high")) | (numeric >= 30)]
            if subset.empty:
                continue
            utc = pd.to_datetime(subset["acq_date"] + subset["acq_time"].str.zfill(4),
                                 format="%Y-%m-%d%H%M", utc=True, errors="coerce")
            # Format contains minutes. Use the 30 s midpoint in this interval.
            times = (utc - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().to_numpy() + 30
            rows, cols = project_grid(subset["longitude"].to_numpy(),
                                      subset["latitude"].to_numpy(), subpoint)
            inside = (np.isfinite(times) & (times >= start.timestamp() - 450)
                      & (times <= end.timestamp() + 450)
                      & (rows >= window.row - .5) & (rows < window.row + window.height - .5)
                      & (cols >= window.col - .5) & (cols < window.col + window.width - .5))
            for (_, record), row, col, timestamp in zip(subset[inside].iterrows(), rows[inside],
                                                        cols[inside], times[inside]):
                points.append(ReferencePoint(float(record["latitude"]), float(record["longitude"]),
                                             float(timestamp), int(np.floor(row + .5)) - window.row,
                                             int(np.floor(col + .5)) - window.col,
                                             str(record["satellite"]), float(record["frp"])))
    return points


def stationary_catalog(path: Path, window: Window, subpoint: str, before: datetime,
                       minimum_days: int = 5) -> np.ndarray:
    """Select repeat MODIS type-2 cells from dates strictly before the cutoff date."""
    fields = ["latitude", "longitude", "acq_date", "type", "confidence"]
    catalog = pd.read_csv(path, usecols=fields, dtype={"acq_date": str})
    cutoff = before.astimezone(timezone.utc).date().isoformat()
    catalog = catalog[(catalog["type"] == 2) & (catalog["confidence"] >= 30)
                      & (catalog["acq_date"] < cutoff)].copy()
    result = np.zeros((window.height, window.width), dtype=bool)
    if catalog.empty:
        return result
    rows, cols = project_grid(catalog["longitude"].to_numpy(), catalog["latitude"].to_numpy(), subpoint)
    inside = ((rows >= window.row - .5) & (rows < window.row + window.height - .5)
              & (cols >= window.col - .5) & (cols < window.col + window.width - .5))
    selected = catalog.loc[inside].copy()
    selected["row"] = np.floor(rows[inside] + .5).astype(int) - window.row
    selected["col"] = np.floor(cols[inside] + .5).astype(int) - window.col
    days = selected.groupby(["row", "col"])["acq_date"].nunique()
    for row, col in days[days >= minimum_days].index:
        result[row, col] = True
    return result


def best_match(observed: np.ndarray, point_utc: float, limit_s: float = 450) -> tuple[int, float] | None:
    valid = np.flatnonzero(np.isfinite(observed))
    if not valid.size:
        return None
    distances = np.abs(observed[valid] - point_utc)
    best = int(np.argmin(distances))
    index = int(valid[best])
    return (index, float(observed[index] - point_utc)) if distances[best] <= limit_s else None


def frp_group(frp: float) -> str:
    if not np.isfinite(frp):
        return "missing"
    if frp < 10:
        return "<10"
    return "10-<30" if frp < 30 else ">=30"


def counts(records: list[dict[str, object]], alarm_names: tuple[str, ...]) -> dict[str, object]:
    result: dict[str, object] = {"raw_reference_cell_times": len(records)}
    eligible = [record for record in records if record["eligible"]]
    result.update({"eligible_reference_cell_times": len(eligible),
                   "excluded_reference_cell_times": len(records) - len(eligible)})
    for tag, group in [("all", eligible), *[(tag, [r for r in eligible if r["frp_group"] == tag])
                            for tag in ("<10", "10-<30", ">=30", "missing")]]:
        hits = Counter({name: sum(bool(row[name]) for row in group) for name in alarm_names})
        result[tag] = {"reference_cells": len(group), "hits": dict(hits),
                       "hit_rate": {name: hits[name] / len(group) if group else None
                                    for name in alarm_names}}
    return result
