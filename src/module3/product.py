"""Assemble native AGRI cell decisions. Keep missing coverage separate from a valid non-alert."""

from pathlib import Path

import numpy as np

from module1.observations import FULL_SIZE
from module1.viirs_clear_support import sha256


class FireGrid:
    def __init__(self,window):
        self.window = window
        shape = (window.height,window.width)
        self.data = dict(fire=np.full(shape,255,dtype="u1"),native_fire=np.full(shape,255,dtype="u1"),
                         phase=np.zeros(shape,dtype="u1"),cloud_edge=np.full(shape,255,dtype="u1"),
                         score=np.full(shape,np.nan),latitude=np.full(shape,np.nan,dtype="f4"),
                         longitude=np.full(shape,np.nan,dtype="f4"),line_time_s=np.full(shape,np.nan))

    def append(self,win,phase,valid,active,native,scores,lat,lon,edge,clock,*,match_native_budget=True):
        if (any(v.shape!=valid.shape for v in (active,native,scores,lat,lon,edge))
                or valid.shape!=(win.height,win.width) or len(clock)!=win.height
                or any(v.dtype!=bool for v in (valid,active,native))
                or np.any((active|native)&~valid) or not np.isfinite(scores[active]).all()
                or (match_native_budget and active.sum()!=native.sum())):
            raise ValueError("Invalid registered product grid, alert domain or core budget")
        y,x = np.nonzero(valid)
        i,j = y+win.row-self.window.row,x+win.col-self.window.col
        keep = (i>=0)&(j>=0)&(i<self.window.height)&(j<self.window.width)
        src,dst = (y[keep],x[keep]),(i[keep],j[keep])
        d = self.data
        if np.any(d["phase"][dst]):
            raise ValueError("Repeated ownership of an AGRI cell")
        if not np.isfinite([lat[src],lon[src],clock[src[0]]]).all():
            raise ValueError("Missing grid coordinates or acquisition time")
        d["fire"][dst] = active[src]
        d["native_fire"][dst] = native[src]
        d["phase"][dst] = {"day":1,"night":2}[phase]
        d["cloud_edge"][dst] = edge[src]
        d["score"][dst] = np.where(active[src],scores[src],np.nan)
        d["latitude"][dst],d["longitude"][dst] = lat[src],lon[src]
        d["line_time_s"][dst] = clock[src[0]]

    def save(self,path,rows,stamp):
        d = self.data
        y,x = np.nonzero(d["fire"]==1)
        cells = list(zip(y+self.window.row,x+self.window.col,strict=True))
        if cells!=[(v["row_2km"],v["col_2km"]) for v in rows]:
            raise ValueError("Table and 2 km raster disagree")
        for record,i,j in zip(rows,y,x,strict=True):
            if (record["score"]!=d["score"][i,j] or record["phase"]!=("day" if d["phase"][i,j]==1 else "night")
                    or any(record[k]!=round(float(d[k][i,j]),6) for k in ("latitude","longitude"))):
                raise ValueError("Different cell center, phase or score")
        with path.open("xb") as stream:
            np.savez_compressed(stream,**d,origin=np.array([self.window.row,self.window.col]),
                                scan_utc=stamp,native_size=FULL_SIZE,nominal_km=2,subpoint_lon=105.)
        return dict(file=path.name,sha256=sha256(path),source=sha256(Path(__file__)),nominal_km=2,
                    valid=int((d["phase"]!=0).sum()),missing=int((d["fire"]==255).sum()),
                    alerts=len(rows),native_alerts=int((d["native_fire"]==1).sum()),
                    changed=int((d["fire"]!=d["native_fire"]).sum()),
                    grid="FY-4B AGRI 105E. Zero-based native (row, col) = origin + array index.",
                    codes="fire/native_fire: 0 observed non-alert, 1 alert, 255 unobserved or out of support. "
                          "phase: 0 missing, 1 day, 2 night. Score only on alerts. line_time_s is UTC epoch seconds.")
