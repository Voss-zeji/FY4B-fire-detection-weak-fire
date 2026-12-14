"""Cross-check Australian FY-4B reference footprints with co-observed Himawari-9."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from functools import lru_cache
import importlib.util
import io
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from xml.etree import ElementTree

import h5py
import numpy as np
from pyproj import CRS, Transformer
from shapely import contains_xy
from shapely.geometry import Polygon

from .observations import FULL_SIZE, Window, index_scans, read_line_midpoints
from .reference import GEOS_HEIGHT, NOMINAL_GRID_STEP_RAD, nominal_geos_crs
from .rule import parse_utc
from .viirs_clear_support import sha256


ARCHIVE = "https://noaa-himawari9.s3.amazonaws.com"
ROW_SEGMENT = 550


class RangeReader(io.RawIOBase):
    def __init__(self, url: str, size: int) -> None:
        self.url, self.size, self.position, self.transferred = url,size,0,0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = 0) -> int:
        self.position = (0,self.position,self.size)[whence]+offset
        return self.position

    @lru_cache(maxsize=32)
    def block(self, start: int) -> bytes:
        end = min(start+524288,self.size)-1
        req = Request(self.url,headers={"Range":f"bytes={start}-{end}"})
        with urlopen(req,timeout=25) as response:
            if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{self.size}":
                raise OSError("Unexpected NOAA range response")
            data = response.read()
        if len(data) != end-start+1:
            raise OSError("Incomplete NOAA range response")
        self.transferred += len(data)
        return data

    def readinto(self, buffer) -> int:
        view = memoryview(buffer).cast("B")
        count = max(0,min(len(view),self.size-self.position))
        done = 0
        while done < count:
            start = self.position//524288*524288
            offset = self.position-start
            data = self.block(start)
            n = min(count-done,len(data)-offset)
            view[done:done+n] = data[offset:offset+n]
            done += n
            self.position += n
        return count


def load_hsd_reader(path: Path):
    spec = importlib.util.spec_from_file_location("fy4b_external_hsd_reader",path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def download(url: str, path: Path) -> dict:
    try:
        with urlopen(url,timeout=40) as response,path.open("xb") as out:
            shutil.copyfileobj(response,out)
    except HTTPError as exc:
        if exc.code == 404:
            return {"url":url,"status":404}
        raise
    return {"url":url,"size":path.stat().st_size,"sha256":sha256(path),"status":200}


def hsd_clock(header: dict, row: int) -> float | None:
    anchors = sorted((p["line"],p["unix"]) for p in header["observations"])
    if len(anchors)<2:
        return None
    lines, times = np.asarray(anchors).T
    if not lines[0]<=row<=lines[-1] or (np.diff(lines)<=0).any() or (np.diff(times)<0).any():
        return None
    return float(np.interp(row,lines,times))


def cloud_crop(slot: datetime, rows: slice, cols: slice) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    prefix = f"AHI-L2-FLDK-Clouds/{slot:%Y/%m/%d/%H%M}/AHI-CMSK"
    params = urlencode({"list-type":2,"prefix":prefix,"max-keys":5})
    with urlopen(f"{ARCHIVE}/?{params}",timeout=25) as stream:
        objects = ElementTree.fromstring(stream.read()).findall("{*}Contents")
    if len(objects)!=1:
        raise ValueError(f"Expected one real AHI cloud-mask granule: {prefix}")
    item, = objects
    key,size,etag = (item.findtext(f"{{*}}{label}") for label in ("Key","Size","ETag"))
    reader = RangeReader(f"{ARCHIVE}/{key}",int(size))
    with h5py.File(reader,"r") as cloud:
        mask = cloud["CloudMask"][rows,cols]
        lat,lon = cloud["Latitude"][rows,cols],cloud["Longitude"][rows,cols]
        if tuple(cloud["CloudMask"].attrs["flag_values"]) != (0,1,2,3):
            raise ValueError("Unexpected AHI cloud mask flag meanings")
    details = {"url":reader.url,"etag":etag,"total_bytes":reader.size,"transferred_bytes":reader.transferred}
    reader.block.cache_clear()
    return mask,lat,lon,details


def audit_scene(scene: dict, scan, archive: Path, work: Path, decoder) -> dict:
    window = Window(**scene["window"])
    clock = read_line_midpoints(scan,window)
    origin = parse_utc(scene["footprint_references"][0]["scan_utc"])
    nominal = datetime.fromtimestamp(int(np.nanmedian(clock))//600*600,timezone.utc)
    slots = [nominal+timedelta(minutes=n) for n in (-10,0,10)]
    refs = scene["footprint_references"]
    earth = Transformer.from_crs(nominal_geos_crs(scan.subpoint),4326,always_xy=True)
    ahi_proj = Transformer.from_crs(4326,CRS.from_proj4("+proj=geos +sweep=y +lon_0=140.7 "
                    "+h=35785863 +a=6378137 +b=6356752.3 +units=m"),always_xy=True)
    center = (FULL_SIZE-1)/2
    step = GEOS_HEIGHT*NOMINAL_GRID_STEP_RAD
    corners = np.array([[-.5,-.5],[-.5,.5],[.5,.5],[.5,-.5],[0.,0.]])
    rows = np.array([r["row"] for r in refs])
    cols = np.array([r["col"] for r in refs])
    lon,lat = earth.transform((cols[:,None]+corners[:,1]-center)*step,(center-rows[:,None]-corners[:,0])*step)
    _, y = ahi_proj.transform(lon,lat)
    ahi_lines = 2750.5-y/(35785863*np.deg2rad(65536/20466275))
    segments = range(1+int((ahi_lines.min()-8-1)//ROW_SEGMENT),2+int((ahi_lines.max()+8-1)//ROW_SEGMENT))
    if len(segments)>3 or any(not 1<=segment<=10 for segment in segments):
        raise ValueError("Unexpected AHI footprint segment range")
    loaded, assets = {}, []
    for slot in slots:
        for segment in segments:
            for band in (7,14):
                name = f"HS_H09_{slot:%Y%m%d_%H%M}_B{band:02d}_FLDK_R20_S{segment:02d}10.DAT.bz2"
                url = f"{ARCHIVE}/AHI-L1b-FLDK/{slot:%Y/%m/%d/%H%M}/{name}"
                local = work/name
                asset = download(url,local)
                assets.append(asset)
                if asset["status"]!=200:
                    continue
                hsd = decoder.read_hsd(local)
                if (hsd["band"]!=band or hsd["segment"]!=segment or hsd["segments"]!=10
                    or hsd["rotation"]!=[0.,0.] or any(c["line_shift_px"] or c["column_shift_px"]
                                                      for c in hsd["corrections"])):
                    raise ValueError(f"Unexpected band, segment, or nonzero AHI navigation corrections: {name}")
                loaded[slot,segment,band] = hsd
    if not loaded:
        raise ValueError(f"No AHI L1 data for {origin}")
    forward,inverse = decoder.geometry(next(iter(loaded.values())))
    pairs, crop_cells = [], defaultdict(list)
    for k,record in enumerate(refs):
        polygon_points = [forward(lo,la) for lo,la in zip(lon[k],lat[k],strict=True)]
        poly = Polygon([(x,y) for y,x in polygon_points[:4]])
        row,col = (int(np.floor(v+.5)) for v in polygon_points[4])
        segment = 1+(row-1)//ROW_SEGMENT
        candidates = []
        for slot in slots:
            hsd = loaded.get((slot,segment,7))
            lw = loaded.get((slot,segment,14))
            if hsd is None or lw is None:
                continue
            first,second = hsd_clock(hsd,row),hsd_clock(lw,row)
            if first is not None and second is not None:
                dt = (first+second)/2 - clock[record["row"]-window.row]
                candidates.append((abs(dt),slot,dt,abs(first-second)))
        if not candidates:
            pairs.append({"reference":record,"timing":"not_available"})
            continue
        _,slot,delta,bands_delta = min(candidates)
        y0,x0 = np.floor(np.min(polygon_points[:4],axis=0)).astype(int)
        y1,x1 = np.ceil(np.max(polygon_points[:4],axis=0)).astype(int)
        xx, yy = np.meshgrid(np.arange(x0,x1+1),np.arange(y0,y1+1))
        cells = list(zip(yy[contains_xy(poly,xx,yy)],xx[contains_xy(poly,xx,yy)],strict=True))
        crop_cells[slot].append((row,col))
        pairs.append({"reference":record,"slot":slot,"delta_s":float(delta),"bands_delta_s":bands_delta,
                      "row_col":[row,col],"cells":cells})

    clouds,aux = {},[]
    for slot,coords in crop_cells.items():
        points = np.array(coords)
        y0,x0 = points.min(axis=0)-8
        y1,x1 = points.max(axis=0)+8
        mask,la,lo,asset = cloud_crop(slot,slice(y0-1,y1),slice(x0-1,x1))
        lo0,la0 = inverse(y0,x0)
        if max(abs(la[0,0]-la0),abs(lo[0,0]-lo0)) >= .025:
            raise ValueError("AHI L1B and L2 cloud grids differ at shared pixel")
        aux.append(asset)
        clouds[slot] = (y0,x0,mask)
    for result in pairs:
        if "slot" not in result:
            continue
        slot = result["slot"]
        row,col = result["row_col"]
        cells = set(result.pop("cells"))
        cy,cx,mask = clouds[slot]
        on_footprint, bg, cloud_codes = [], [], []
        for y in range(row-5,row+6):
            for x in range(col-5,col+6):
                if (y,x) not in cells and max(abs(y-row),abs(x-col))<=1:
                    continue
                segment = 1+(y-1)//ROW_SEGMENT
                b07,b14 = (loaded.get((slot,segment,band)) for band in (7,14))
                if b07 is None or b14 is None:
                    continue
                b0,b1 = b07["bt"][y-b07["first_line"],x-1],b14["bt"][y-b14["first_line"],x-1]
                if not np.isfinite([b0,b1]).all():
                    continue
                cloud = int(mask[y-cy,x-cx])
                if (y,x) in cells:
                    cloud_codes.append(cloud)
                    if cloud in (0,1):
                        on_footprint.append((b0,b0-b1))
                elif cloud==0:
                    bg.append((b0,b0-b1))
        result.update({"slot":slot.isoformat(),"footprint_ahi_center_count":len(cells),
                       "footprint_cloud_codes":cloud_codes,"confident_cloudfree_ring_cells":len(bg),
                       "usable_brightness":len(bg)>=16 and bool(on_footprint)})
        if result["usable_brightness"]:
            excess = np.asarray(on_footprint)-np.median(np.asarray(bg),axis=0)
            result["b07_excess_max_k"],result["b07_b14_excess_max_k"] = map(float,excess.max(axis=0))
    return {"fy_scan_utc":origin.isoformat(),"window":scene["window"],"references":pairs,
            "hsd_assets":assets,"cloud_assets":aux}


def main() -> None:
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive",type=Path,required=True)
    cli.add_argument("--footprint-report",type=Path,required=True)
    cli.add_argument("--hsd-reader",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    args=cli.parse_args()
    if args.output.exists():
        cli.error("Use a new output")
    data=json.loads(args.footprint_report.read_bytes())
    if data["area"]!="australia" or len(data["scenes"])!=5:
        cli.error("Expected five registered Australian windows")
    scans = {s.start:s for s in index_scans(args.archive) if s.subpoint=="1050"}
    reader=load_hsd_reader(args.hsd_reader)
    panels=[]
    with TemporaryDirectory(prefix="fy4b-ahi-footprint-") as temp:
        for i,item in enumerate(data["scenes"]):
            stamp=parse_utc(item["footprint_references"][0]["scan_utc"])
            if not "2026-03-23"<=stamp.date().isoformat()<="2026-03-25":
                raise ValueError("Scope is March 23–25 only")
            support=Path(temp)/str(i)
            support.mkdir()
            result=audit_scene(item,scans[stamp],args.archive,support,reader)
            panels.append(result)
            print(stamp.isoformat(),len(result["references"]),sum(bool(r.get("usable_brightness")) for r in result["references"]),flush=True)
    report={"scenes":panels,"reader_path":str(args.hsd_reader),"reader_sha256":sha256(args.hsd_reader),
            "footprint_report_sha256":sha256(args.footprint_report),"source_sha256":sha256(Path(__file__)),
            "meaning":"Nominal 2km footprint cross-check. AHI original B07/B14 and cloud-screened spatial background; no AHI fire product labels."}
    with args.output.open("x",encoding="utf-8") as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
        stream.write("\n")


if __name__=="__main__":
    main()
