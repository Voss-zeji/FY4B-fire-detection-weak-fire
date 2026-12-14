"""Read co-registered FY-4B AGRI 2 km/4 km tiles from the L1 archive."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import re

import h5py
import numpy as np
from numpy.typing import NDArray


FULL_SIZE = 5496
CLM_NAME = re.compile(r"FY4B-_AGRI--_N_DISK_(\d{4})E_L2-_CLM-_MULT_NOM_"
                      r"(\d{14})_(\d{14})_4000M_V\d+\.NC")
SCAN_NAME = re.compile(
    r"FY4B-_AGRI--_N_DISK_(\d{4})E_L1-_FDI-_MULT_NOM_"
    r"(\d{14})_(\d{14})_(2000|4000)M_(V\d+)\.HDF"
)
Float = NDArray[np.float32]
Bool = NDArray[np.bool_]


@dataclass(frozen=True)
class Window:
    row: int
    col: int
    height: int
    width: int

    def __post_init__(self) -> None:
        if min(self.row, self.col) < 0 or min(self.height, self.width) < 16:
            raise ValueError("The tile must be inside the disk and at least 16 x 16")
        if any(value % 2 for value in (self.row, self.col, self.height, self.width)):
            raise ValueError("Tile boundaries must align to complete 4 km footprints")
        if max(self.row + self.height, self.col + self.width) > FULL_SIZE:
            raise ValueError("Tile outside the 2 km full-disk grid")

    def slices(self, scale: int = 1) -> tuple[slice, slice]:
        return (slice(self.row // scale, (self.row + self.height) // scale),
                slice(self.col // scale, (self.col + self.width) // scale))


class RegionalDNCache:
    """Reuse the needed crop when a published channel occupies one compressed HDF chunk."""

    def __init__(self, window: Window, limit_bytes: int):
        if limit_bytes <= 0:
            raise ValueError("Raw channel cache limit must be positive")
        self.window = window
        self.limit_bytes = limit_bytes
        self.arrays: OrderedDict[tuple[str, str], np.ndarray] = OrderedDict()
        self.files: dict[str, tuple[int, int, int]] = {}
        self.resident_bytes = self.peak_bytes = self.hits = self.decodes = self.bypasses = 0

    def check_source(self, path: Path | str) -> None:
        filename = str(path)
        stat = Path(filename).stat()
        identity = (stat.st_size, stat.st_mtime_ns, stat.st_ino)
        if self.files.setdefault(filename, identity) != identity:
            raise ValueError(f"Input archive file changed during cached replay: {filename}")

    def read(self, dataset: h5py.Dataset, slices: tuple[slice, slice]) -> np.ndarray:
        if dataset.shape not in ((FULL_SIZE, FULL_SIZE), (FULL_SIZE // 2, FULL_SIZE // 2)) or (
                dataset.chunks != dataset.shape or dataset.compression is None):
            self.bypasses += 1
            return dataset[slices]
        cover = self.window.slices(FULL_SIZE // dataset.shape[0])
        size = ((cover[0].stop-cover[0].start) * (cover[1].stop-cover[1].start) * dataset.dtype.itemsize)
        contained = all(outer.start <= inner.start <= inner.stop <= outer.stop and inner.step is None
                        for inner, outer in zip(slices, cover, strict=True))
        if not contained or size > self.limit_bytes:
            self.bypasses += 1
            return dataset[slices]

        filename = dataset.file.filename
        self.check_source(filename)
        key = (filename, dataset.name)
        if key in self.arrays:
            self.hits += 1
            self.arrays.move_to_end(key)
            raw = self.arrays[key]
        else:
            while self.resident_bytes + size > self.limit_bytes:
                self.resident_bytes -= self.arrays.popitem(last=False)[1].nbytes
            raw = dataset[cover]
            raw.setflags(write=False)
            self.arrays[key] = raw
            self.decodes += 1
            self.resident_bytes += raw.nbytes
            self.peak_bytes = max(self.peak_bytes, self.resident_bytes)
        relative = tuple(slice(inner.start-outer.start, inner.stop-outer.start)
                         for inner, outer in zip(slices, cover, strict=True))
        return raw[relative]

    def metrics(self) -> dict[str, int]:
        return {"limit_bytes": self.limit_bytes, "peak_bytes": self.peak_bytes, "hits": self.hits,
                "decodes": self.decodes, "bypasses": self.bypasses}


@dataclass(frozen=True)
class Scan:
    start: datetime
    nominal_end: datetime
    subpoint: str
    fine: Path
    coarse: Path


@dataclass(frozen=True)
class Band:
    temperature: Float
    radiance: Float
    rail: Bool
    lut: NDArray[np.float64]
    scale: float
    offset: float


@dataclass(frozen=True)
class Tile:
    scan: Scan
    row_start: NDArray[np.float64]
    row_end: NDArray[np.float64]
    available: float
    c07: Band
    c13: Band
    c07_coarse: Band


def index_scans(archive: Path) -> list[Scan]:
    root = archive / "01_L1原始观测" / "FDI"
    files: dict[tuple[str, str, str, str], dict[str, Path]] = {}
    for size in ("2000", "4000"):
        for file in sorted((root / f"{size}M").rglob("*.HDF")):
            match = SCAN_NAME.fullmatch(file.name)
            if not match or match[4] != size:
                continue
            subpoint, start, end, _, version = match.groups()
            resolutions = files.setdefault((subpoint, start, end, version), {})
            if size in resolutions:
                raise ValueError(f"Duplicate acquisition at {size} m: {file.name}")
            resolutions[size] = file
    scans = [
        Scan(datetime.strptime(start, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc),
             datetime.strptime(end, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc),
             subpoint, pair["2000"], pair["4000"])
        for (subpoint, start, end, _), pair in files.items()
        if len(pair) == 2
    ]
    if not scans:
        raise ValueError(f"No paired 2 km/4 km AGRI scans under {root}")
    return sorted(scans, key=lambda scan: scan.start)


def decode_line_times(values: NDArray[np.integer]) -> NDArray[np.float64]:
    """Decode decimal YYYYMMDDhhmmssfff UTC fields, keeping fill times missing."""
    packed, inverse = np.unique(values, return_inverse=True)
    times = np.full(packed.size, np.nan, dtype=np.float64)
    for i, value in enumerate(packed):
        if 0 <= value <= 9999:
            continue
        token = str(int(value))
        if len(token) != 17:
            raise ValueError(f"Invalid AGRI line timestamp: {token}")
        times[i] = datetime.strptime(token, "%Y%m%d%H%M%S%f").replace(
            tzinfo=timezone.utc).timestamp()
    return times[inverse].reshape(values.shape)


def scalar(value: object) -> float:
    return float(np.asarray(value).item())


def read_band(file: h5py.File, channel: int, slices: tuple[slice, slice], *,
              raw_cache: RegionalDNCache | None = None) -> Band:
    name = f"{channel:02d}"
    dataset = file[f"Data/NOMChannel{name}"]
    lut_dataset = file[f"Calibration/CALChannel{name}"]
    lut = lut_dataset[:].astype(np.float64)
    low, high = lut_dataset.attrs["valid_range"]
    lut[(lut < low) | (lut > high)] = np.nan
    scale, offset = map(float, file["Calibration/CALIBRATION_COEF(SCALE+OFFSET)"][channel - 1])
    if not np.isfinite([scale, offset]).all() or scale == 0:
        raise ValueError(f"Invalid C{name} radiance calibration in {file.filename}")
    dn = dataset[slices] if raw_cache is None else raw_cache.read(dataset, slices)
    lo, hi = dataset.attrs["valid_range"]
    valid = (dn >= lo) & (dn <= hi) & (dn < len(lut))
    for key in ("FillValue", "_FillValue"):
        if key in dataset.attrs:
            valid &= dn != scalar(dataset.attrs[key])
    cal_bad = scalar(file["QA/CalQualityFlag"][channel - 1]) != 0
    nav_bad = scalar(file["QA/NavQualityFlag"][channel - 1]) != 0
    l1_bad = scalar(file["QA/L1QualityFlag"][channel - 1]) >= 2
    global_bad = any(scalar(file.attrs[key]) != 0
                     for key in ("Data Quality", "QA_Pixel_Flag", "QA_Scan_Flag"))
    if cal_bad or nav_bad or l1_bad or global_bad:
        valid[:] = False
    temp = lut[np.where(valid, dn, 0)]
    rad = dn.astype(np.float64) * scale + offset
    valid &= np.isfinite(temp) & (rad >= 0)
    rail = valid & (dn == (lo if scale < 0 else hi))
    return Band(np.where(valid, temp, np.nan).astype("f4"),
                np.where(valid, rad, np.nan).astype("f4"), rail, lut, scale, offset)


def file_ready_at(file: h5py.File) -> float:
    date = file.attrs["Data Creating Date"].decode("ascii")
    time = file.attrs["Data Creating Time"].decode("ascii")
    return datetime.fromisoformat(f"{date}T{time}").replace(tzinfo=timezone.utc).timestamp()


def line_midpoints(start: np.ndarray, end: np.ndarray) -> np.ndarray:
    return np.where(np.isfinite(start) & np.isfinite(end) & (start <= end), (start + end) / 2, np.nan)


def scan_line_time_span(tiles: list[Tile]) -> tuple[datetime, datetime] | None:
    """Find the observed extent of the valid target-row clocks in UTC."""
    if not tiles:
        return None
    mid = np.concatenate([line_midpoints(tile.row_start, tile.row_end) for tile in tiles])
    valid = mid[np.isfinite(mid)]
    if not valid.size:
        return None
    return (datetime.fromtimestamp(float(valid.min()), timezone.utc),
            datetime.fromtimestamp(float(valid.max()), timezone.utc))


def read_line_midpoints(scan: Scan, window: Window) -> np.ndarray:
    """Read the fine-grid timing of a scan used only for reference association."""
    with h5py.File(scan.fine) as fine:
        clock = fine["NOMObs/NOMObsTime"]
        if (clock.shape != (FULL_SIZE, 2)
            or scalar(fine.attrs["NOMCenterLon"]) != int(scan.subpoint) / 10
            or int(scalar(fine.attrs["Begin Line Number"])) != 0):
            raise ValueError(f"Unexpected nominal scan clock for {scan.fine}")
        start, end = decode_line_times(clock[window.slices()[0]]).T
        return line_midpoints(start, end)


def read_tile(scan: Scan, window: Window, *, raw_cache: RegionalDNCache | None = None) -> Tile:
    grid = window.slices()
    grid4 = window.slices(2)
    if raw_cache is not None:
        for path in (scan.fine, scan.coarse):
            raw_cache.check_source(path)
    with h5py.File(scan.fine) as fine, h5py.File(scan.coarse) as coarse:
        for file, size, channel in ((fine, FULL_SIZE, 7), (coarse, FULL_SIZE // 2, 13)):
            if (file[f"Data/NOMChannel{channel:02d}"].shape != (size, size)
                or scalar(file.attrs["NOMCenterLon"]) != int(scan.subpoint) / 10
                or int(scalar(file.attrs["Begin Line Number"])) != 0
                or int(scalar(file.attrs["Begin Pixel Number"])) != 0):
                raise ValueError(f"Unexpected nominal grid for {file.filename}")
        row_start, row_end = decode_line_times(fine["NOMObs/NOMObsTime"][grid[0]]).T
        rows4 = decode_line_times(coarse["NOMObs/NOMObsTime"][grid4[0]])
        row_bad = ~(np.isfinite(row_start) & np.isfinite(row_end) & (row_start <= row_end))
        row_bad4 = ~(np.isfinite(rows4).all(axis=1) & (rows4[:, 0] <= rows4[:, 1]))
        ready = max(file_ready_at(fine), file_ready_at(coarse))
        if np.any(row_end[~row_bad] > ready) or np.any(rows4[~row_bad4, 1] > ready):
            raise ValueError(f"Scan line ends after the recorded product creation time: {scan.start}")
        c07 = read_band(fine, 7, grid, raw_cache=raw_cache)
        c13 = read_band(coarse, 13, grid4, raw_cache=raw_cache)
        c07_coarse = read_band(coarse, 7, grid4, raw_cache=raw_cache)
        for band, mask in ((c07, row_bad), (c13, row_bad4), (c07_coarse, row_bad4)):
            band.temperature[mask] = np.nan
            band.radiance[mask] = np.nan
            band.rail[mask] = False
    if raw_cache is not None:
        for path in (scan.fine, scan.coarse):
            raw_cache.check_source(path)
    return Tile(scan, row_start, row_end, ready, c07, c13, c07_coarse)


def clm_filename(scan: Scan) -> str:
    """Suggest a catalog filename when the L2 and L1 versions coincide."""
    return scan.coarse.name.replace("_L1-_FDI-", "_L2-_CLM-").removesuffix(".HDF") + ".NC"


def clm_scan_key(scan: Scan) -> tuple[str, str, str]:
    return (scan.subpoint, scan.start.strftime("%Y%m%d%H%M%S"), scan.nominal_end.strftime("%Y%m%d%H%M%S"))


def index_clm(cloud_dir: Path) -> dict[tuple[str, str, str], Path]:
    if not cloud_dir.is_dir():
        raise ValueError(f"Cloud mask directory not found: {cloud_dir}")
    products = {}
    for mask in cloud_dir.rglob("*_CLM-*_4000M_*.NC"):
        match = CLM_NAME.fullmatch(mask.name)
        if match is None:
            continue
        key = match.groups()
        if key in products:
            raise ValueError(f"Multiple official CLM files for the same scan: {products[key]}, {mask}")
        products[key] = mask
    return products


def read_clm(path: Path, scan: Scan, window: Window, *, offline: bool = False) -> tuple[Bool, float]:
    """Return the official mask and its availability, or NaN for an early offline timestamp."""
    match = CLM_NAME.fullmatch(path.name)
    if match is None or match.groups() != clm_scan_key(scan):
        raise ValueError(f"CLM file does not match the paired AGRI scan: {path}")
    with h5py.File(path) as source:
        clm, dqf = source["CLM"], source["DQF"]
        if clm.shape != (2748, 2748) or clm.shape != dqf.shape:
            raise ValueError(f"CLM/DQF are not on the nominal full-disk 4 km grid: {path}")
        if clm.dtype.kind not in "iu" or dqf.dtype.kind not in "iu":
            raise ValueError(f"CLM/DQF must contain integer product codes: {path}")
        extent = source.get("geospatial_lat_lon_extent")
        if extent is not None and any(scalar(extent.attrs.get(key, 0)) != 0
                                      for key in ("begin_line_number", "begin_pixel_number")):
            raise ValueError(f"Unexpected CLM grid origin: {path}")
        subpoint = source.get("nominal_satellite_subpoint_lon")
        if subpoint is not None and abs(scalar(subpoint[()]) - int(scan.subpoint) / 10) > 0.05:
            raise ValueError(f"CLM subpoint differs from the radiance grid: {path}")
        raw = source.attrs["date_created"]
        created_text = raw.decode("ascii") if isinstance(raw, bytes) else str(raw)
        created = datetime.fromisoformat(created_text)
        if created.tzinfo is None:
            raise ValueError(f"CLM creation time must be a valid UTC time for this scan: {path}")
        coverage = source.attrs.get("time_coverage_end")
        last = scan.start
        if coverage is not None:
            last = datetime.fromisoformat(coverage.decode() if isinstance(coverage, bytes) else str(coverage))
            if last.tzinfo is None or not scan.start <= last <= scan.nominal_end:
                raise ValueError(f"CLM coverage end does not match the scan: {path}")
        if created < last and not offline:
            raise ValueError(f"CLM creation time precedes observation: {path}")
        pixels = window.slices(2)
        excluded = (clm[pixels] != 3) | (dqf[pixels] != 1)
        return excluded, created.timestamp() if created >= last else np.nan


def nav_tile(archive: Path, scan: Scan, window: Window, scale: int) -> tuple[Path, NDArray[np.float64]]:
    root = archive / "03_定位查找表与压缩原件"
    candidates = sorted(root.glob(f"FY4B-_DISK_{scan.subpoint}E_GEO_NOM_LUT_*_{2000 * scale}M_*/*.raw"))
    if len(candidates) != 1:
        raise ValueError(f"Expected one extracted navigation LUT, got {len(candidates)} in {root}")
    size = FULL_SIZE // scale
    path = candidates[0]
    if path.stat().st_size != size * size * 2 * 8:
        raise ValueError(f"Unexpected latitude/longitude file size: {path}")
    with_values = np.memmap(path, dtype="<f8", mode="r", shape=(size, size, 2))
    return path, np.array(with_values[window.slices(scale)])


def lookup_temperature(radiance: Float, band: Band) -> Float:
    dn = (radiance.astype(np.float64) - band.offset) / band.scale
    return np.interp(dn, np.arange(len(band.lut)), band.lut, left=np.nan, right=np.nan).astype("f4")


def block_mean(array: Float) -> Float:
    rows, cols = array.shape
    return array.reshape(rows // 2, 2, cols // 2, 2).mean(axis=(1, 3))


def geometry(coords: NDArray[np.float64], tile: Tile) -> tuple[Float, Float, Float]:
    return nominal_geometry(coords, tile.scan, (tile.row_start + tile.row_end) * .5)


def nominal_geometry(coords: NDArray[np.float64], scan: Scan,
                     row_midpoints: NDArray[np.float64]) -> tuple[Float, Float, Float]:
    """Nominal geometry using per-row midpoint UTC and the NOAA solar equations."""
    valid = (np.abs(coords[..., 0]) <= 90) & (np.abs(coords[..., 1]) <= 360)
    latitude, longitude = np.moveaxis(np.where(valid[..., None], coords, np.nan), -1, 0)
    lat = np.deg2rad(latitude)
    delta_lon = np.deg2rad(int(scan.subpoint) / 10 - longitude)
    utc = (row_midpoints % 86400.0 / 60.0)[:, None]
    day = scan.start.timetuple().tm_yday
    year_days = 366 if scan.start.replace(month=12, day=31).timetuple().tm_yday == 366 else 365
    g = 2 * np.pi / year_days * (day - 1 + (utc / 60 - 12) / 24)
    eq = 229.18 * (.000075 + .001868 * np.cos(g) - .032077 * np.sin(g)
                    - .014615 * np.cos(2 * g) - .040849 * np.sin(2 * g))
    dec = (.006918 - .399912 * np.cos(g) + .070257 * np.sin(g)
           - .006758 * np.cos(2 * g) + .000907 * np.sin(2 * g)
           - .002697 * np.cos(3 * g) + .00148 * np.sin(3 * g))
    ha = np.deg2rad((utc + eq + 4 * longitude) % 1440 / 4 - 180)
    c, s = np.cos(lat), np.sin(lat)
    sun_e = -np.cos(dec) * np.sin(ha)
    sun_n = c * np.sin(dec) - s * np.cos(dec) * np.cos(ha)
    sun_u = s * np.sin(dec) + c * np.cos(dec) * np.cos(ha)
    # Nominal GRS80 axes and satellite geocentric range used by the archive LUT.
    radius = 42164137.0
    eccentricity_sq = 1 - (6356752.0 / 6378137.0) ** 2
    normal = 6378137.0 / np.sqrt(1 - eccentricity_sq * s * s)
    view_e = radius * np.sin(delta_lon)
    view_n = -radius * s * np.cos(delta_lon) + normal * eccentricity_sq * s * c
    view_u = radius * c * np.cos(delta_lon) - normal * (1 - eccentricity_sq * s * s)
    distance = np.sqrt(view_e * view_e + view_n * view_n + view_u * view_u)
    view_u /= distance
    glint = sun_u * view_u - (sun_e * view_e + sun_n * view_n) / distance
    def angle_in_degrees(cosine: np.ndarray) -> Float:
        return np.rad2deg(np.arccos(np.clip(cosine, -1, 1))).astype("f4")

    return angle_in_degrees(sun_u), angle_in_degrees(view_u), angle_in_degrees(glint)
