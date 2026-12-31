"""Stage 5D multisensor FIRMS catalogues, projection and aligned reference labels."""
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import time
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from module1 import observations as obs, reference, rule
from module1.negative_support import weather_fire_exclusion
from module2.ranking_replay import read
from . import expand_data as data, multiframe_data as mf, multiframe_metrics as metrics

UTC = timezone.utc
DOWNLOADS = Path.home()/"Downloads"
COUNTRIES = ("Cambodia", "China", "Indonesia", "Kazakhstan", "Malaysia", "Mongolia",
             "Myanmar", "Russian_Federation", "Thailand", "Vietnam")
VIIRS2026 = Path("D:/playground/jobs/2026-04/J-20260412-001-fy4b-super-resolution/data/experiments/"
                 "ch07_r1/stage4-20261104-v1/labels/firms/extracted")
EXTRA = mf.STORE/"stage5d_eval/catalog_march2024_extra.npz"
INDEX = mf.OUT/"firms_2024_extra_drive.json"
TOKEN = Path.home()/".gemini/antigravity/plugin_data/gdrive/token.json"
FIELDS = "latitude longitude acq_date acq_time satellite confidence frp daynight type".split()
SATELLITES = {1:"SNPP", 2:"N20", 3:"N21", 4:"Terra", 5:"Aqua"}
DTYPES = dict(row="i2", col="i2", utc="i8", kind="u1", confidence="u1", night="?",
              frp="f4", latitude="f4", longitude="f4", satellite="u1")


def empty():
    return {k:np.empty(0, v) for k,v in DTYPES.items()}


def concatenate(parts):
    parts = [p for p in parts if len(p["utc"])]
    if not parts:
        return empty()
    out = {k:np.concatenate([p[k] for p in parts]) for k in DTYPES}
    order = np.argsort(out["utc"], kind="stable")
    return {k:v[order] for k,v in out.items()}


def parse(stream, source, first, last, viirs):
    pieces = []
    for frame in pd.read_csv(stream, usecols=FIELDS, dtype={"acq_date":str, "acq_time":str},
                             chunksize=100_000):
        frame = frame.loc[frame.acq_date.between(first,last) & (frame.type==0)].copy()
        if frame.empty:
            continue
        qa = frame.confidence.astype(str).str.strip().str.lower()
        numeric = pd.to_numeric(qa, errors="coerce")
        if viirs:
            confidence = numeric.fillna(qa.map({"l":0,"n":30,"h":80,"low":0,"nominal":30,"high":80}))
        else:
            confidence = numeric
        stamp = pd.to_datetime(frame.acq_date+frame.acq_time.str.zfill(4), format="%Y-%m-%d%H%M", utc=True)
        utc = (stamp-pd.Timestamp("1970-01-01",tz="UTC")).dt.total_seconds().to_numpy()+30
        rows, cols = reference.project_grid(frame.longitude.to_numpy(),frame.latitude.to_numpy(),"1050")
        inside = ((rows>=-.5)&(rows<obs.FULL_SIZE-.5)&(cols>=-.5)&(cols<obs.FULL_SIZE-.5)
                  & np.isfinite(utc)&confidence.notna().to_numpy())
        if not inside.any():
            continue
        f = frame.loc[inside]
        sat = f.satellite.astype(str).str.upper()
        satellite = sat.map({"N":1,"SNPP":1,"N20":2,"J1":2,"NOAA-20":2,
                             "N21":3,"J2":3,"NOAA-21":3,"T":4,"TERRA":4,"A":5,"AQUA":5})
        if satellite.isna().any():
            raise ValueError(f"Unknown satellite in {source}: {sorted(sat[satellite.isna()].unique())}")
        kind = np.full(len(f),1 if viirs else 2,dtype="u1")
        kind[satellite.to_numpy()==4] = 3
        pieces.append(dict(row=np.floor(rows[inside]+.5).astype("i2"),
                           col=np.floor(cols[inside]+.5).astype("i2"),
                           utc=utc[inside].astype("i8"),kind=kind,
                           confidence=confidence.loc[inside].to_numpy(dtype="u1"),
                           night=(f.daynight.astype(str).str.upper()=="N").to_numpy(),
                           frp=pd.to_numeric(f.frp,errors="coerce").fillna(0).to_numpy("f4"),
                           latitude=f.latitude.to_numpy("f4"),longitude=f.longitude.to_numpy("f4"),
                           satellite=satellite.to_numpy("u1")))
    return concatenate(pieces)


def path_point(path, first, last, viirs):
    if path.suffix==".zip":
        with ZipFile(path) as z:
            names = [n for n in z.namelist() if n.lower().endswith(".csv")]
            if len(names)!=1:
                raise ValueError(f"Expected one CSV in {path}")
            with z.open(names[0]) as stream:
                return parse(stream,path.name,first,last,viirs)
    with path.open("rb") as stream:
        return parse(stream,path.name,first,last,viirs)


def local2024():
    paths = [DOWNLOADS/f"{sensor}_2024_{country}.csv"
             for sensor in ("modis","viirs-snpp","viirs-jpss1") for country in COUNTRIES]
    return concatenate([path_point(p,"2024-02-28","2024-04-02",p.name.startswith("viirs")) for p in paths]), paths


def local2026():
    paths = [VIIRS2026/"fire_archive_SV-C2_837468.csv",VIIRS2026/"fire_archive_J1V-C2_837466.csv",
             VIIRS2026/"fire_archive_J2V-C2_837467.csv",DOWNLOADS/"DL_FIRE_M-C61_860236.zip"]
    return concatenate([path_point(p,"2026-03-01","2026-04-01",p.name.startswith("fire_archive") and "M-C61" not in p.name)
                        for p in paths]), paths


def drive_session():
    from google.auth.transport.requests import AuthorizedSession, Request
    from google.oauth2.credentials import Credentials
    record = json.loads(TOKEN.read_text(encoding="utf8"))
    info = dict(record["token"],client_id=record["client_id"],client_secret=record["client_secret"],
                scopes=record["scopes"])
    credentials = Credentials.from_authorized_user_info(info,scopes=record["scopes"])
    if not credentials.valid:
        credentials.refresh(Request())
    return AuthorizedSession(credentials)


def drive_extra():
    inventory = sorted(read(INDEX)["files"],key=lambda r:r["id"])
    if EXTRA.with_suffix(".json").exists():
        meta = read(EXTRA.with_suffix(".json"))
        if meta["files"]!=inventory or meta["archive"]!=mf.sha256(EXTRA):
            raise ValueError("Changed Drive catalogue cache")
        with np.load(EXTRA,allow_pickle=False) as a:
            return dict(a)
    if EXTRA.exists():
        raise FileExistsError(EXTRA)
    session, parts = drive_session(), []
    for i, record in enumerate(inventory,1):
        url = f"https://www.googleapis.com/drive/v3/files/{record['id']}"
        for attempt in range(6):
            response = session.get(url,params={"alt":"media"},stream=True,timeout=(20,120))
            if response.status_code not in (403,429,500,502,503,504):
                break
            response.close()
            if attempt==5:
                response.raise_for_status()
            time.sleep(2**attempt)
        response.raise_for_status()
        buf, guard, size = BytesIO(),sha256(),0
        for chunk in response.iter_content(1024**2):
            guard.update(chunk); buf.write(chunk); size += len(chunk)
        response.close()
        if size!=record["bytes"] or guard.hexdigest()!=record["sha256"]:
            raise ValueError(f"Drive byte/hash mismatch: {record['filename']}")
        buf.seek(0)
        parts.append(parse(buf,record["filename"],"2024-02-28","2024-04-02",record["sensor"].startswith("viirs")))
        buf.close()
        print(f"Drive {i}/39 {record['filename']} verified",flush=True)
        time.sleep(1.5)
    arrays = concatenate(parts)
    tmp = EXTRA.with_suffix(".part.npz")
    np.savez_compressed(tmp,**arrays)
    tmp.rename(EXTRA)
    data.save_json(EXTRA.with_suffix(".json"),dict(files=inventory,rows=len(arrays["utc"]),archive=mf.sha256(EXTRA)))
    return arrays


def points2024():
    local, paths = local2024()
    return concatenate([local,drive_extra()]), paths


def nearby(points, case, seconds=90000):
    t = datetime.fromisoformat(case["scan_utc"]).timestamp()
    w = case["window"]
    keep = ((np.abs(points["utc"]-t)<=seconds)
            &(points["row"]>=w["row"]-1)&(points["row"]<w["row"]+w["height"]+1)
            &(points["col"]>=w["col"]-1)&(points["col"]<w["col"]+w["width"]+1))
    return {k:v[keep] for k,v in points.items()}


def align(cases, a, points):
    """Preserve strict cached labels and add synchronous, broad and Terra-night references."""
    n = len(a["window"])
    sync_y, sync_frp = a["y"].copy(),np.zeros(n,"f4")
    broad = np.zeros((n,6),bool)
    terra30,terra80 = np.zeros(n,bool),np.zeros(n,bool)
    bounds = np.searchsorted(a["window"],np.arange(len(cases)+1))
    for i,c in enumerate(cases):
        sl = slice(bounds[i],bounds[i+1]); w = c["window"]
        rows,cols = a["row"][sl]-w["row"],a["col"][sl]-w["col"]
        utc, p = a["utc"][sl],nearby(points,c)
        h,width = w["height"],w["width"]
        dense = np.zeros((h,width),"f4")
        seen = np.zeros((h,width),bool)
        for j in np.flatnonzero(p["confidence"]>=30):
            r,col = int(p["row"][j]-w["row"]),int(p["col"][j]-w["col"])
            if not (0<=r<h and 0<=col<width):
                continue
            hit = ((rows==r)&(cols==col)&(np.abs(utc-p["utc"][j])<=450))
            if hit.any():
                seen[r,col] = True
                dense[r,col] = max(dense[r,col],float(p["frp"][j]))
            if p["kind"][j]==3 and p["night"][j]:
                terra30[sl] |= hit
                if p["confidence"][j]>=80:
                    terra80[sl] |= hit
        added = seen[rows,cols]&(a["y"][sl]<=0)
        sync_frp[sl] = dense[rows,cols]
        sync_y[sl][added] = 1+np.searchsorted([3.,10.],sync_frp[sl][added],side="right")
        cube = np.zeros((6,h,width),bool)
        for j in range(len(p["utc"])):
            grid = np.full((h,width),np.inf)
            grid[rows,cols] = np.abs(utc-p["utc"][j])
            for k,(radius,seconds) in enumerate(metrics.LOOKBACK):
                r,col = int(p["row"][j]-w["row"]),int(p["col"][j]-w["col"])
                r0,r1 = max(0,r-radius),min(h,r+radius+1)
                c0,c1 = max(0,col-radius),min(width,col+radius+1)
                if r0>=r1 or c0>=c1:
                    continue
                cube[k,r0:r1,c0:c1] |= grid[r0:r1,c0:c1]<=seconds
        broad[sl] = cube[:,rows,cols].T
    sync_iso = np.zeros(n,bool)
    absolute = np.column_stack((a["row"],a["col"]))
    for stamp in sorted({c["scan_utc"] for c in cases}):
        ids = [i for i,c in enumerate(cases) if c["scan_utc"]==stamp]
        pos = np.concatenate([np.arange(bounds[i],bounds[i+1]) for i in ids])
        weak = pos[(sync_y[pos]==1)|(sync_y[pos]==2)]
        if not len(weak):
            continue
        count = cKDTree(absolute[weak]).query_ball_point(absolute[weak],2,p=np.inf,return_length=True)
        sync_iso[weak] = (count==1)&(sync_y[weak]==1)
    if ((a["y"]>0)&(sync_y<=0)).any() or (sync_iso&(sync_y!=1)).any():
        raise ValueError("Non-monotone multisensor labels")
    return dict(y=a["y"],iso=a["iso"],sync_y=sync_y,sync_iso=sync_iso,broad=broad,
                terra30=terra30,terra80=terra80)


def strict_labels(case, scan, native, row_start, row_end, adjacent, points):
    """Original VIIRS association for newly unsealed windows; cached strict labels are never rebuilt."""
    w = obs.Window(**case["window"]); p = nearby(points,case)
    all_points,primary = [],[]
    for j in range(len(p["utc"])):
        r,col = int(p["row"][j]-w.row),int(p["col"][j]-w.col)
        if not (0<=r<w.height and 0<=col<w.width):
            continue
        point = reference.ReferencePoint(float(p["latitude"][j]),float(p["longitude"][j]),float(p["utc"][j]),
                                         r,col,SATELLITES[int(p["satellite"][j])],float(p["frp"][j]))
        all_points.append(point)
        if p["kind"][j]==1 and p["confidence"][j]>=30:
            primary.append(point)
    now = SimpleNamespace(data=SimpleNamespace(scan=scan,row_start=row_start,row_end=row_end),eligible=native)
    decision = SimpleNamespace(features=now,alarms={"rule":np.zeros(native.shape,bool)})
    matches = rule.reference_matches(primary,[decision],native,w,adjacent)
    frp = np.zeros(native.shape,"f4")
    for hit in matches:
        power = hit["same_platform_minute_frp_mw"]
        if power:
            frp[hit["row_2km"]-w.row,hit["col_2km"]-w.col] = round(power,6)
    clock = obs.line_midpoints(row_start,row_end)
    background = native & ~weather_fire_exclusion(all_points,clock,native.shape)
    return data.encode_y(native,background,frp)
