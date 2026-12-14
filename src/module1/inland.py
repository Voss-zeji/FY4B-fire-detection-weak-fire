"""Rasterize a conservative inland mask for an AGRI native-grid window."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.ndimage import binary_erosion
import shapefile
import shapely
from shapely.geometry import shape

from .observations import Bool


def buffered_land(center_land: Bool, margin_cells: int = 2) -> Bool:
    if margin_cells < 0 or center_land.ndim != 2:
        raise ValueError("An inland margin needs a nonnegative radius and a 2D land grid")
    if margin_cells == 0:
        return center_land.copy()
    width = 2 * margin_cells + 1
    return binary_erosion(center_land, structure=np.ones((width, width), dtype=bool))


def inland_mask_from_land_zip(path: Path, coordinates: np.ndarray, margin_cells: int = 2) -> Bool:
    """Use the official Natural Earth 1:10m land layer and erode on native pixels."""
    if coordinates.ndim != 3 or coordinates.shape[-1] != 2:
        raise ValueError("Expected a (row, column, 2) latitude–longitude lookup")
    lat, lon = np.moveaxis(coordinates, -1, 0)
    valid = np.isfinite(lat) & np.isfinite(lon) & (np.abs(lat) <= 90) & (np.abs(lon) <= 360)
    land = np.zeros(lat.shape, dtype=bool)
    if not valid.any():
        return land
    x = (lon[valid] + 180) % 360 - 180
    y = lat[valid]
    west, east = float(x.min()), float(x.max())
    south, north = float(y.min()), float(y.max())
    with ZipFile(path) as source:
        binary = source.read("ne_10m_land.shp")
    geometries = []
    with shapefile.Reader(shp=BytesIO(binary)) as source:
        for item in source.iterShapes():
            lo, bottom, hi, top = item.bbox
            if hi >= west and lo <= east and top >= south and bottom <= north:
                geom = shape(item.__geo_interface__)
                geometries.append(geom if geom.is_valid else shapely.make_valid(geom))
    if geometries:
        polygons = shapely.union_all(geometries)
        shapely.prepare(polygons)
        land[valid] = shapely.contains_xy(polygons, x, y)
    return buffered_land(land, margin_cells)
