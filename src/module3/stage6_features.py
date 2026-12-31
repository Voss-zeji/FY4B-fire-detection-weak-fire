"""Allowlisted Stage 6A feature bank. The sequence API accepts exactly five causal slots."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import ndimage as ndi
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, auc

from . import multiframe_model as legacy

mf, bank = legacy.mf, legacy.bank
read, sha256 = legacy.read, legacy.sha256
STORE = mf.STORE.parent / "stage6_day_sharpen"
FEATURES = STORE / "features"
OUT = mf.OUT.parent / "stage6_day_sharpen"
LOCK = OUT / "selection_lock.json"
ROSTER = legacy.ROLES
COUNTS = dict(fit=(23547,7066), early=(219,1141), calibration=(787,1671),
              development=(169,1102))
SLOTS = (-60,-45,-30,-15,0)
SIZE = 32
CHANNELS = ("zr","dt","zfire","btd","d07","dbtd","pair","peak_zr","peak_07",
            "cos_sza","sin_sza","vza","optical_contrast","cloud_distance","valid","c07")
DEPENDENCIES = (Path(__file__), Path(mf.__file__), Path(bank.__file__))


def publish(path, write):
    """Commit only complete files, on their destination volume."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        tmp = Path(folder)/path.name
        write(tmp)
        tmp.replace(path)


def save(path, obj):
    publish(path, lambda f: f.write_text(
        __import__("json").dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf8"))


def table(path, rows):
    def write(tmp):
        with tmp.open("w", encoding="utf8", newline="") as f:
            fields = list(dict.fromkeys(key for row in rows for key in row))
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    publish(path, write)


@lru_cache
def registration():
    # Immutable metadata only: no full archive/roster loader.
    manifest = read(mf.MANIFEST)
    if manifest["offsets"] != [-4,-3,-2,-1,0,1]:
        raise ValueError("Unexpected sequence clock")
    for path, key in ((Path(mf.__file__), "source"), (bank.hole.WEIGHTS, "hole3")):
        legacy.ev.verify(path, manifest[key])
    legacy.ev.verify(legacy.BENCH, "eba51cab0531da112b0124044df84e75fdc7cb12564ea54fab39949525429008")
    bench = read(legacy.BENCH)
    legacy.ev.verify(mf.MANIFEST, bench["manifest"])
    return manifest["entries"], bench["training"]["rules"]


@lru_cache
def panel(role, with_extra=True):
    if role not in ROSTER:
        raise ValueError(f"Stage 6A denied role {role}")
    info, raw, meta = legacy.panel(role)
    cases = info["cases"]
    if len(set(c["name"] for c in cases)) != ROSTER[role]:
        raise ValueError("Duplicate window")
    windows = np.asarray(meta["window"])
    if (np.any(windows[1:] < windows[:-1]) or windows.min() != 0
            or windows.max() != len(cases)-1 or not np.isin(meta["y"], [-2,-1,0,1,2,3]).all()):
        raise ValueError("Invalid label roster")
    expected = np.array([c["phase"]=="day" for c in cases])
    np.testing.assert_array_equal(expected[windows], meta["day"])
    if tuple(int(((meta["y"]>0)&(meta["day"]==d)).sum()) for d in (True,False)) != COUNTS[role]:
        raise ValueError("Reference population changed")
    bounds = np.searchsorted(windows, np.arange(len(cases)+1))
    extra = None
    if with_extra:
        keys, matrix = legacy.load_extra(role)
        if tuple(keys[53:]) != ("mf_next_valid", "mf_next_zr", "mf_next_tbd3_zr",
                                "mf_next_stack3_sym", "mf_next_min_sym") or any(
                                    "next" in k for k in info["names"]+keys[:53]):
            raise ValueError("Unexpected Stage 5 columns")
        extra = keys[:53], matrix[:, :53]
    return info, raw, meta, bounds, extra


def sequence(case, role):
    bank.guard(role, case["scan_utc"])
    name = case["name"]
    if Path(name).name != name:
        raise ValueError("Invalid sequence name")
    entry = registration()[0][name]
    path = mf.SEQ/(name+".npz")
    legacy.ev.verify(path, entry["sha256"])
    with np.load(path, allow_pickle=False) as cached:
        seq = {k:cached[k][:5].copy() for k in (*mf.FIELDS,"valid","frame_ok")}
        seq["native"] = cached["native"]
    np.testing.assert_array_equal(seq["frame_ok"], entry["frame_ok"][:5])
    return seq


def spatial(x, valid, size):
    """Neighbour statistics with the centre excluded and missing pixels masked."""
    p = size//2
    a = np.pad(np.where(valid,x,-np.inf), p, constant_values=-np.inf)
    h,w = x.shape
    ring = np.stack([a[r:r+h,c:c+w] for r in range(size) for c in range(size) if (r,c)!=(p,p)])
    top = np.partition(ring, -2, axis=0)[-2:]
    ok = np.isfinite(ring)
    n = ok.sum(0)
    vals = np.where(ok,ring,0)
    mean = vals.sum(0)/n.clip(1)
    sd = np.sqrt(np.maximum((vals**2).sum(0)/n.clip(1)-mean**2,.01))
    cross = np.array([[0,1,0],[1,0,1],[0,1,0]], dtype="f4")
    sum4 = ndi.convolve(np.where(valid,x,0), cross, mode="constant")
    n4 = ndi.convolve(valid.astype("f4"), cross, mode="constant")
    mask = valid & (n>0)
    return dict(max=np.where(mask,x-np.where(n,top[1],0),0),
                second=np.where(valid & (n>1),x-np.where(n>1,top[0],0),0),
                lap=np.where(valid & (n4>0),n4*x-sum4,0),
                rank=np.where(mask,((ring<x)&ok).sum(0)/n.clip(1),0),
                z=np.where(mask,(x-mean)/sd,0), support=mask)


def derivatives(x, valid):
    """Centred spatial differences on the part of the grid with both neighbours."""
    grad = []
    for axis in (0,1):
        a,b = np.roll(x,-1,axis), np.roll(x,1,axis)
        g = np.where(valid & np.roll(valid,1,axis) & np.roll(valid,-1,axis),(a-b)*.5,0)
        if axis == 0:
            g[[0,-1],:] = 0
        else:
            g[:,[0,-1]] = 0
        grad.append(g)
    return grad


def trend(x, valid, quiet, maps, key, day):
    """Window-scale synchronous change measured from eligible, non-hot matched pixels."""
    n = valid.sum(0)
    steps = np.arange(-4,1,dtype="f4")[:,None,None]
    residual = np.zeros_like(x)
    pair = valid & valid[-1]
    for k in range(1,5):
        d = x[-1]-x[-1-k]
        sample = pair[-1-k] & quiet[-1] & quiet[-1-k]
        q = np.quantile(d[sample], [.25,.5,.75]) if day and sample.sum()>=32 else np.zeros(3)
        r = np.where(pair[-1-k],d-q[1],0)
        residual[-1-k] = -r
        for label, value in (("regional",q[1]),("iqr",q[2]-q[0]),
                             ("support",sample.sum()),("delta",r),
                             ("scaled",r/max(q[2]-q[0],.3))):
            maps[f"{key}_{label}{k}"] = np.broadcast_to(value, d.shape)
    centered = steps-(steps*pair).sum(0)/pair.sum(0).clip(1)
    denom = (centered**2*pair).sum(0)
    maps[key+"_slope_per_15m"] = (centered*residual).sum(0)/np.maximum(denom,1)
    maps[key+"_cumulative"] = -residual.sum(0)
    maps[key+"_history_count"] = np.where(valid[-1],n-1,0)
    return residual


def extract(seq, base, names, phase):
    if any(seq[k].shape[0] != 5 for k in (*mf.FIELDS,"valid","frame_ok")):
        raise ValueError("Only t-60..t is accepted")
    native = seq["native"]
    valid = seq["valid"] & seq["frame_ok"][:,None,None]
    t,b,z,d,zf = (np.where(valid,seq[k].astype("f4"),0) for k in mf.FIELDS)
    color = t-b
    cols = {k:names.index(k) for k in ("sza","vza","edge","t07","rail",
                                     *[f"opt{j}" for j in range(4)],
                                     *[f"opt_diff{j}" for j in range(4)])}
    if not np.array_equal(np.maximum(seq["c07"][-1][native],150),base[:,cols["t07"]]):
        raise ValueError("Native sequence/bank misalignment")
    def raster(k):
        value = np.zeros(native.shape, "f4")
        value[native] = base[:,cols[k]]
        return value
    sza, vza = raster("sza"), raster("vza")
    cos,sin = np.cos(np.deg2rad(sza)),np.sin(np.deg2rad(sza))
    edge = raster("edge")>0
    # The Stage 3 bank exposes the dilated cloud edge on native rows only.
    distance = (ndi.distance_transform_edt(~edge).clip(0,32) if edge.any()
                else np.full(native.shape,32,"f4"))
    optics = [raster(f"opt{j}") for j in range(4)]
    blue, red, nir = optics[:3]
    bright = np.maximum.reduce(optics)
    contrast = (nir-red)/(np.abs(nir)+np.abs(red)+.02)
    white = np.maximum(0, np.minimum(blue,red))/(bright+.02)
    maps = dict(cos_sza=cos,sin_sza=sin,cloud_edge_distance=distance,reflect_contrast=contrast,
                reflect_brightness=bright,glint_optical_proxy=white*bright*cos.clip(0,1))
    for j in range(4):
        maps[f"reflect_local{j}"] = raster(f"opt_diff{j}")
    quiet = valid.copy()
    for i in range(5):
        if valid[i].any():
            high_t = np.quantile(t[i][valid[i]], .85)
            high_btd = np.quantile(color[i][valid[i]], .85)
            quiet[i] &= (t[i]<=high_t) & (color[i]<=high_btd) & ~edge
    quiet[-1] &= raster("rail")==0
    r07 = trend(t,valid,quiet,maps,"sun_d07",phase=="day")
    rd = trend(color,valid,quiet,maps,"sun_dbtd",phase=="day")
    for key,x in (("c07",t),("c13",b)):
        pair = valid[1:] & valid[:-1]
        delta = np.diff(x,axis=0)
        n = pair.sum(0).clip(1)
        avg = np.where(pair,delta,0).sum(0)/n
        maps[key+"_jitter"] = np.sqrt(np.where(pair,(delta-avg)**2,0).sum(0)/n)
        ok = pair[1:] & pair[:-1]
        acc = np.where(ok,np.abs(np.diff(delta,axis=0)),0)
        maps[key+"_d2_now"] = np.where(ok[-1],delta[-1]-delta[-2],0)
        maps[key+"_d2_mean"] = acc.sum(0)/ok.sum(0).clip(1)
    for band,(lo,hi) in enumerate(((0,45),(45,65),(65,90))):
        mask = (sza>=lo)&(sza<hi)
        for key in ("glint_optical_proxy","reflect_contrast","sun_d07_delta1",
                    "sun_dbtd_slope_per_15m","c07_d2_mean","c13_jitter"):
            maps[f"sza{band}_{key}"] = np.where(mask,maps[key],0)
    vr,vc = derivatives(vza,native)
    norm = np.hypot(vr,vc)
    ar,ac = -vr/np.maximum(norm,1e-6),-vc/np.maximum(norm,1e-6)
    maps.update(view_grid_azimuth_sin=ac,view_grid_azimuth_cos=ar)
    peak_zr,peak_07 = [],[]
    for key,x in (("p07",t),("pzr",z),("pzf",zf),("pz5",mf.stack(z,valid,5)[None])):
        base_ok = valid[-1]
        for size in (3,5):
            p = spatial(x[-1],base_ok,size)
            maps.update({f"{key}_{size}_{k}":v for k,v in p.items()})
        dr,dc = derivatives(x[-1],base_ok)
        maps[key+"_view_grad"] = (dr*ar+dc*ac)*np.sin(np.deg2rad(vza))
        maps[key+"_cross_grad"] = (dc*ar-dr*ac)*np.sin(np.deg2rad(vza))
        if len(x)==5:
            p = [spatial(f,v,3) if i < 4 else spatial(x[-1],base_ok,3)
                 for i,(f,v) in enumerate(zip(x,valid,strict=True))]
            contrast5 = np.stack([v["max"] for v in p])
            peaks = (contrast5>0)&np.stack([v["support"] for v in p])
            maps[key+"_peak5"] = peaks.sum(0)
            maps[key+"_peak_run"] = np.cumprod(peaks[::-1],axis=0).sum(0)
            if key=="p07":
                peak_07 = contrast5
            elif key=="pzr":
                peak_zr = contrast5
    def static(x):
        return np.broadcast_to(x,t.shape)
    cube = np.stack((np.arcsinh(z),np.arcsinh(d),np.arcsinh(zf),color/5,
                     r07/3,rd/3,valid & valid[-1],peak_zr/3,peak_07/3,
                     static(cos),static(sin),static(vza/75),static(contrast),
                     static(distance/32),valid,(t-285)/20),axis=1)
    cube = np.where(valid[:,None],cube,0).clip(-12,12).astype("f2")
    # Keep tabular values in float32 and round only tensor input, equally at train and replay.
    features = np.column_stack([x[native] for x in maps.values()]).astype("f4")
    if not (np.isfinite(features).all() and np.isfinite(cube).all()):
        raise ValueError("Invalid Stage 6 values")
    return list(maps),features,cube


def window_path(role, i):
    if role not in ROSTER or not 0 <= i < ROSTER[role]:
        raise ValueError((role,i))
    return FEATURES/role/f"{i:04}.npz"


def build_window(role, i, info, raw, meta, bounds, sources):
    case = info["cases"][i]
    path = window_path(role,i)
    receipt = path.with_suffix(".json")
    entry = registration()[0][case["name"]]
    inputs = dict(source=sources, seq=entry["sha256"], stage3=info["sha256"], labels=info["labels"],
                  role=role, name=case["name"], slots=list(SLOTS))
    if receipt.exists():
        old = read(receipt)
        if old["inputs"] == inputs and path.is_file() and sha256(path) == old["sha256"]:
            return old
    s = slice(bounds[i],bounds[i+1])
    seq = sequence(case,role)
    keys,values,cube = extract(seq,raw[s],info["names"],case["phase"])
    native = seq["native"]
    y = np.full(native.shape,-2,"i1")
    y[native] = meta["y"][s]
    publish(path,lambda p: np.savez(p,cube=cube,values=values,native=native,y=y))
    result = dict(inputs=inputs, sha256=sha256(path), names=keys, rows=len(values))
    save(receipt,result)
    return result


def build():
    if LOCK.exists():
        raise FileExistsError(LOCK)
    sources = {str(p):sha256(p) for p in DEPENDENCIES}
    for role in ROSTER:
        info,raw,meta,bounds,_ = panel(role,False)
        registration()
        def run(i):
            return build_window(role,i,info,raw,meta,bounds,sources)
        with ThreadPoolExecutor(3) as workers:
            records = list(workers.map(run,range(len(info["cases"]))))
        if any(r["names"] != records[0]["names"] for r in records):
            raise ValueError("Unstable feature order")
        save(FEATURES/f"{role}.json",dict(names=records[0]["names"], slots=list(SLOTS),
             channels=list(CHANNELS), records=[r["sha256"] for r in records], source=sources))
        print("Features",role,len(records),flush=True)


def audit():
    rows = []
    for role in ("early","calibration","development"):
        info,_,meta,_,_ = panel(role,False)
        header = read(FEATURES/f"{role}.json")
        arrays = []
        for i,digest in enumerate(header["records"]):
            p = window_path(role,i)
            legacy.ev.verify(p,digest)
            with np.load(p,allow_pickle=False) as data:
                arrays.append(data["values"])
        x,y = np.concatenate(arrays),meta["y"]
        for phase in ("day","night"):
            domain = meta["day"] == (phase=="day")
            for group,negative in (("fire_vs_bg",0),("center_vs_unknown", -1)):
                use = domain & ((y>0)|(y==negative))
                target = y[use]>0
                for j,name in enumerate(header["names"]):
                    p,r,_ = precision_recall_curve(target,x[use,j])
                    rows.append(dict(split=role,phase=phase,group=group,signal=name,
                                     pr_auc=auc(r,p),roc_auc=roc_auc_score(target,x[use,j]),
                                     ap=average_precision_score(target,x[use,j]),
                                     n_pos=int(target.sum()),n_neg=int((~target).sum())))
    table(OUT/"stage6_signal_audit.csv",rows)


if __name__ == "__main__":
    build()
    audit()
