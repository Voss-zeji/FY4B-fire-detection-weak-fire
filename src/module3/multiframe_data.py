"""Stage 5A. python -m module3.multiframe_data [build|audit]."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timedelta
import json
from pathlib import Path
import time

import h5py
import numpy as np
from scipy import ndimage as ndi
import torch

from module1 import observations as obs, rule
from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import (bg_predictor as ssl, expand_data as data, multiday as md,
               subpixel_data as bank, subpixel_eval as ev, subpixel_inversion as phys,
               subpixel_review as review, subpixel_ssl as hole)

STORE = md.DEST / "stage5_multiframe"
OUT = data.COVERAGE / "multiframe_bench"
SEQ = STORE / "seq"
MANIFEST = STORE / "manifest_stage5a.json"
OFFSETS = (-4, -3, -2, -1, 0, 1)
FIELDS = ("c07", "c13", "h3_zr", "h3_dt", "h3_zfire")


def slots(case, archive):
    t = ev.guard(case["scan_utc"])
    fit = case["role"] == "fit"
    md.check_time(t, fit)
    if t not in archive:
        raise ValueError("Missing target")
    for j, k in enumerate(OFFSETS):
        s = t + timedelta(minutes=15*k)
        if s.date().isoformat() >= "2026-03-26" or (fit and s.date().isoformat() not in md.FIT):
            continue
        if s in archive:
            md.check_time(s, fit)
            yield j, s


def roster():
    manifest = ssl.protocol()
    ev.verify(md.DEST/"archive.json", manifest["indexes"]["archive.json"])
    archive = ev.scenes()
    original = {c["name"]: c for c in data.registered()}
    rows = ssl.index(data.CACHE) + ssl.index(data.FIT)
    if len(rows) != 985 or len({r["name"] for r in rows}) != 985:
        raise ValueError("Incomplete or duplicated Stage 1 roster")
    cases = {}
    for i, r in enumerate(rows):
        name = r["name"]
        folder = data.CACHE if i < 433 else data.FIT
        path = md.DEST/folder/(name+".npz")
        ev.verify(path.with_suffix(".json"), r["receipt_sha256"])
        receipt = read(path.with_suffix(".json"))
        c = receipt["case"]
        if (any(c[k] != r[k] for k in ("name", "scan_utc", "phase", "role"))
                or (i < 433 and c != original[name]) or (i >= 433 and c["role"] != "fit")):
            raise ValueError(name)
        if c["role"] in bank.COUNTS:
            bank.guard(c["role"], c["scan_utc"])
        data.check_times(c, receipt, archive, c["role"] == "fit")
        cases[name] = c, path, r["sha256"]
    return cases, archive


def initialize(record):
    c, path, digest = record
    ev.verify(path, digest)
    with np.load(path) as a:
        prior = {k:a[k] for k in ("md_count", "md_median", "md_robust_std")}
        shape = prior["md_count"].shape
        seq = {key:np.zeros((6,*shape), "f4" if key in ("c07","c13") else "f2") for key in FIELDS}
        seq.update(valid=np.zeros((6,*shape), bool), frame_ok=np.zeros(6, bool))
        if c["role"] in bank.COUNTS:
            if "native" in a:
                seq["native"] = a["native"]
            else:
                base = data.RESULTS/"module3/data"
                mask = base/"cores"/path.name
                if not mask.exists():
                    mask = base/"point_inputs"/path.name
                with np.load(mask) as z:
                    seq["native"] = z["native"]
    return seq, prior, {}


def frame(c, scene, cache):
    """One scan only. Keep line and product clocks for the later availability check."""
    scan, clm = scene
    md.check_time(scan.start, c["role"] == "fit")
    w = obs.Window(**c["window"])
    b7, b13, rows, ready, cloud, created = md.pair(scene, w, cache)
    tile = obs.Tile(scan, rows[:,0], rows[:,1], np.fmax(ready, created), b7, b13, None)
    xy, land = (x[w.slices()] for x in data.geography())
    sza, vza, glint = obs.geometry(xy, tile)
    limits = rule.Thresholds()
    clear = ~cloud & np.isfinite(obs.lookup_temperature(obs.block_mean(b7.radiance), b7)-b13.temperature)
    eligible = (land & rule.parent_to_child(clear) & (vza < limits.vza_limit)
                & rule.glint_allowed(sza, glint, limits.glint_limit) & rule.interior(land.shape))
    day = c["phase"] == "day"
    eligible &= (sza < 90) == day
    with h5py.File(scan.coarse) as h:
        clock, _ = md.clocks(h, scan, w, 2, (8,14))
        b14 = obs.read_band(h, 14, w.slices(2), raw_cache=cache)
        b14.temperature[~np.isfinite(clock[:,0])] = np.nan
    optical = data.reflectance(scan, w, cache) if day else np.full((4,*land.shape), np.nan, "f4")
    empty = np.zeros((4,*land.shape), "f4")
    a = dict(eligible=eligible, edge=rule.parent_to_child(ndi.binary_dilation(cloud, np.ones((3,3)))),
             sza=np.nan_to_num(sza), vza=np.nan_to_num(vza), area=data.area(w),
             optical=np.nan_to_num(optical), optical_valid=np.isfinite(optical),
             lag_c07=empty, lag_c13=empty, lag_valid=empty.astype(bool), c07_rail=b7.rail)
    for key, band in zip(("c07","c13","c14"), (b7,b13,b14)):
        a[key] = np.nan_to_num(band.temperature)
        a[key+"_valid"] = np.isfinite(band.temperature) & np.isfinite(band.radiance)
    a["c13_valid"] &= ~b13.rail
    return a, (rows, tile.available, bool(np.isfinite(created)))


@torch.inference_mode()
def infer(model, noise, state, j, fields, clocks):
    seq, prior, times = state
    times[j] = clocks
    x = phys.tile({**fields, **prior}, "cuda")
    mu, sd = ssl.predict(model, hole.encode(x, phys.analytical(x, noise)), noshort=True)
    z = phys.invert(x["c07"].clamp_min(150), mu, sd, x["area"], noise)
    seq["c07"][j] = fields["c07"]
    seq["c13"][j] = rule.parent_to_child(fields["c13"])
    valid = seq["valid"][j] = x["valid"].cpu().numpy()
    for name, key in zip(FIELDS[2:], ("z_r","delta_t","z_fire")):
        seq[name][j] = np.where(valid, z[key].cpu().numpy(), 0.)
        if not np.isfinite(seq[name][j]).all():
            raise ValueError("Nonfinite inversion")


def publish(name, state):
    seq, _, times = state
    current, ready, _ = times[4]
    for j, (rows, available, history_ok) in times.items():
        usable = True
        if j < 4:
            usable = history_ok and available <= ready
            seq["valid"][j] &= (rows[:,1] < current[:,0])[:,None]
        elif j == 5:
            usable = history_ok and available <= ready + 900
            seq["valid"][j] &= (current[:,1] < rows[:,0])[:,None]
        seq["frame_ok"][j] = usable
        if not usable:
            seq["valid"][j] = False
            for key in FIELDS:
                seq[key][j] = 0
    path = SEQ/(name+".npz")
    temp = path.with_suffix(".part.npz")
    np.savez_compressed(temp, **seq)
    temp.replace(path)
    return dict(sha256=sha256(path), bytes=path.stat().st_size, frame_ok=seq["frame_ok"].tolist(),
                decoded=len(times), valid=seq["valid"].sum((1,2)).tolist())


def build():
    start = time.monotonic()
    cases, archive = roster()
    SEQ.mkdir(parents=True, exist_ok=True)
    if MANIFEST.exists():
        return verify()
    model, noise = hole.load("cuda")
    jobs = defaultdict(list)
    last, active, done = {}, {}, {}
    for name, (c, _, _) in cases.items():
        for j, stamp in slots(c, archive):
            jobs[stamp].append((name,j))
            last[name] = stamp
    print(len(cases), len(jobs), sum(map(len,jobs.values())), flush=True)
    def decode(stamp):
        cache = md.raw_cache()
        return [(n,j,*frame(cases[n][0], archive[stamp], cache)) for n,j in jobs[stamp]]
    stamps = sorted(jobs, key=lambda t:(t.year==2024 and t.month==3 or t.date().isoformat()>="2026-03-22",t))
    # Keep each window in chronological order even at a cohort boundary.
    order = {t:i for i,t in enumerate(stamps)}
    for t in stamps:
        for n,j in jobs[t]:
            last[n] = t
    data.geography()
    elapsed_gpu = 0.
    with ThreadPoolExecutor(1) as reader, ThreadPoolExecutor(3) as writer:
        future = reader.submit(decode, stamps[0])
        for i, stamp in enumerate(stamps):
            batch = future.result()
            if i+1 < len(stamps):
                future = reader.submit(decode, stamps[i+1])
            for n,j,fields,clocks in batch:
                if n not in active:
                    active[n] = initialize(cases[n])
                tic = time.monotonic()
                infer(model, noise, active[n], j, fields, clocks)
                elapsed_gpu += time.monotonic()-tic
                if last[n] == stamp:
                    done[n] = writer.submit(publish, n, active.pop(n))
            if i % 10 == 0:
                print(i+1, stamp, len(done), "windows", round(time.monotonic()-start,1), "s",
                      round(elapsed_gpu,1), "inversion s", flush=True)
                for f in done.values():
                    if f.done():
                        f.result()
    entries = {n:f.result() for n,f in done.items()}
    if active or entries.keys() != cases.keys():
        raise ValueError("Unfinished windows")
    report = dict(windows=len(entries), registered=433, expanded_fit=552, scans=len(jobs),
                  counts=dict(Counter(c["role"] for c,_,_ in cases.values())), offsets=list(OFFSETS),
                  source=sha256(Path(__file__)), manifest=ssl.MANIFEST, hole3=sha256(hole.WEIGHTS),
                  seconds=time.monotonic()-start, inversion_seconds=elapsed_gpu,
                  prior="Target prior days reused for each frame. No short-history inputs.",
                  entries=entries)
    data.save_json(MANIFEST, report)
    print("Saved", MANIFEST, report["seconds"], flush=True)


def verify():
    report = read(MANIFEST)
    cases, _ = roster()
    if (set(report["entries"]) != set(cases) or report["windows"] != len(cases)
            or report["hole3"] != sha256(hole.WEIGHTS) or report["manifest"] != ssl.MANIFEST):
        raise ValueError("Stage 5A manifest mismatch")
    for name, rec in report["entries"].items():
        ev.verify(SEQ/(name+".npz"), rec["sha256"])
    print("Verified", len(cases), flush=True)



def stack(values, valid, length, decay=1.):
    weights = valid[-length:] * np.power(np.float32(decay), np.arange(length-1,-1,-1,dtype="f4"))[:,None,None]
    norm = np.sqrt((weights**2).sum(0))
    return np.where(valid[-length:], values[-length:]*weights, 0.).sum(0)/np.where(norm, norm, 1.)


def detrend(delta, valid):
    # Chunk rows to bound temporary workspace for masked 15x15 midpoint medians.
    padded = np.pad(np.where(valid, delta, np.nan), 7, constant_values=np.nan)
    patches = np.lib.stride_tricks.sliding_window_view(padded, (15,15))
    out = np.zeros_like(delta)
    for i in range(0,len(delta),32):
        sl = slice(i,i+32)
        ok = valid[sl]
        out[sl][ok] = delta[sl][ok]-rule.median(patches[sl][ok].reshape(-1,225), 1)
    return out


def multiframe_features(seq_arrays, include_next=False):
    """Causal features use only slices 0:5. Zero denotes missing support, exposed separately."""
    def read5(key):
        return np.asarray(seq_arrays[key][:5], dtype="f4")
    valid = np.asarray(seq_arrays["valid"][:5], bool)
    if "frame_ok" in seq_arrays:
        valid = valid & seq_arrays["frame_ok"][:5,None,None]
    t, b, z, dt, zf = [np.where(valid, read5(k), 0.) for k in FIELDS]
    result = {}
    def put(key, x):
        result["mf_"+key] = np.asarray(x, "f4")

    def second(x, v):
        s = np.partition(np.where(v,x,-np.inf), -2, axis=0)[-2]
        return np.where(np.isfinite(s),s,0.)

    def pooled(x,v):
        m = ndi.maximum_filter(np.where(v,x,-np.inf), (1,3,3), mode="constant", cval=-np.inf)
        return np.where(np.isfinite(m),m,0.), np.isfinite(m)

    track, tv = pooled(z, valid)
    track[-1], tv[-1] = z[-1], valid[-1]
    for label, x, v in (("zr",z,valid), ("tbd3",track,tv), ("dt",dt,valid), ("zf",zf,valid)):
        for k in (3,5):
            put(f"{label}_stack{k}", stack(x,v,k))
        if label in ("zr","tbd3"):
            put(label+"_stack2", stack(x,v,2))
            put(label+"_min2", np.where(v[-2:].all(0), x[-2:].min(0), 0.))
            put(label+"_second_max", second(x,v))
    for k in (3,5):
        put(f"zr_exp{k}", stack(z,valid,k,.75))
    put("tbd3_persist15", (track>1.5).sum(0))
    put("zr_min3", np.where(valid[-3:].all(0),z[-3:].min(0),0.))
    n = valid.sum(0)
    prev = valid[:-1].sum(0)
    for key, x in (("zr",z), ("dt",dt)):
        med = np.nan_to_num(rule.median(np.where(valid[:-1], x[:-1], np.nan),0))
        if key == "zr":
            put("zr_median_prev", med)
        put(key+"_onset", np.where(valid[-1] & (prev>0), x[-1]-med, 0.))
        put(key+"_step1", np.where(valid[-2:].all(0),x[-1]-x[-2],0.))
    put("zr_mean_prev", z[:-1].sum(0)/prev.clip(1))
    put("zr_max_prev", np.where(prev, np.where(valid[:-1],z[:-1],-np.inf).max(0), 0.))
    for key, cut in (("1",1.),("15",1.5),("2",2.)):
        put("persist_gt"+key,(z>cut).sum(0))
    put("pos_frac", (z>.5).sum(0)/n.clip(1))
    time_index = np.arange(-4,1,dtype="f4")[:,None,None]
    centered = (time_index-(time_index*valid).sum(0)/n.clip(1))*valid
    put("zr_slope", (centered*z).sum(0)/np.where(n>1,(centered**2).sum(0),1.))
    for key,x,k in (("d07",t,1), ("d07",t,2), ("dbtd",t-b,1)):
        put(f"diurnal_{key}_{k}", detrend(x[-1]-x[-1-k],valid[-1]&valid[-1-k]))

    def other_sum(x):
        return ndi.convolve(x[-3:].sum(0,dtype="f4"),np.ones((3,3)),mode="constant")-x[-1]
    put("cube_cnt15", other_sum(z>1.5))
    put("cube_cnt25", other_sum(z>2.5))
    put("cube_mean_zr", other_sum(z)/other_sum(valid).clip(1))
    footprint = np.ones((3,3,3),bool)
    footprint[2,1,1] = False
    best = ndi.maximum_filter(np.where(valid[-3:],z[-3:],-np.inf),footprint=footprint,
                              origin=(1,0,0),mode="constant",cval=-np.inf)[-1]
    put("cube_max_other",np.where(np.isfinite(best),best,0.))
    for key,x in (("valid_cnt",n),("prev_cnt",prev),("has_m1",valid[-2]),("has_m2",valid[-3])):
        put(key,x)
    if include_next:
        ok = np.asarray(seq_arrays["valid"][5],bool)
        if "frame_ok" in seq_arrays:
            ok = ok & seq_arrays["frame_ok"][5]
        next_z = np.where(ok,seq_arrays["h3_zr"][5],0.).astype("f4")
        put("next_valid",ok)
        put("next_zr",next_z)
        put("next_tbd3_zr",pooled(next_z[None],ok[None])[0][0])
        sym = np.stack((z[-2],z[-1],next_z))
        sv = np.stack((valid[-2],valid[-1],ok))
        put("next_stack3_sym",stack(sym,sv,3))
        put("next_min_sym",np.where(sv.all(0),sym.min(0),0.))
    return result


def write_csv(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/name).open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def audit():
    rows = []
    signals = ("mf_zr_stack3","mf_zr_stack5","mf_tbd3_stack3","mf_zr_second_max")
    for role in ("early","development"):
        info,x,m = bank.load(role)
        y = m["y"]
        values = {"h3_off_z_r": x[:,info["names"].index("h3_off_z_r")]}
        for k in signals:
            values[k] = np.empty(len(y),"f4")
        for i,c in enumerate(info["cases"]):
            bank.guard(role,c["scan_utc"])
            used = m["window"] == i
            with np.load(SEQ/(c["name"]+".npz")) as f:
                v = f["native"]
                np.testing.assert_allclose(f["c07"][4][v],x[used,info["names"].index("t07")],atol=1e-4)
                features = multiframe_features(f)
                for key in signals:
                    values[key][used] = features[key][v]
        for phase, mask in (("day",m["day"]),("night",~m["day"]),("pooled",y>=0)):
            bg = mask & (y==0)
            for group, target in (("all",y>0),("faint",y==1),("isolated",m["iso"])):
                pos = target & mask
                for name, s in values.items():
                    rates = review.ranking(s[pos],s[bg])
                    rows.append(dict(role=role,phase=phase,group=group,signal=name,n_pos=int(pos.sum()),
                                     n_bg=int(bg.sum()),pr_auc=rates["pr_auc"],roc_auc=rates["auc"],ap=rates["ap"]))
        print(role, len(y), flush=True)
    write_csv("multiframe_signal_audit.csv",rows)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build","audit","verify"))
    globals()[parser.parse_args().action]()

