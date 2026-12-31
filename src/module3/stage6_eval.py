"""Stage 6B locked replay and catalogue-only scoring."""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
from scipy.spatial import cKDTree
import torch

from module1.compare import one_cell_hits
from . import multiframe_eval as s5, stage6_anchor as anchor, stage6_features as f
from . import stage6_train as train, stage6_validation as v

STORE = f.STORE/"stage6b_eval"
EVALUATION = f.OUT/"stage6b_evaluation_lock.json"
SELECTION_SHA = "e17bff3f69fca9768db95196dd2812a70474bae437aac44e21959950056b3522"
S5_EVAL = s5.OUT/"evaluation_lock.json"
TARGET = "stage6_causal"
BASELINES = ("multiframe_causal","subpixel","residual","diag_r46_regime",
             "guard_net","msstf","mtg_fta","leap","asfwda","dcaf_paper")
PAIRS = (*BASELINES[:7],"dcaf_paper")
MODELS = (TARGET,*BASELINES)
GROUPS = dict(march=312,holdout=18,final_blind=42,final_night_modis_terra=12)
SETS = dict(march2024="march",spatial2024="march",native2026="holdout",
            final_blind="final_blind",final_night_modis_terra="final_night_modis_terra")
PHASES = ("day","night")
LAYERS = (("viirs_strict",""),("multisensor_sync","sync_"))
CELL = (("all",1),("ge3",2),("ge10",3))
SCHEMES = ("fixed","global")
LOOKBACK = tuple(s5.metrics.LOOKBACK)
REPORTS = ("comparison","intervals","spatial_439","multisensor_audit","modis_terra_night")
CORE = ("joint","all_f1","faint_f1","faint_tp","alerts","cell_all_f1","cell_ge3_f1","cell_ge10_f1")
REPORT_LIMIT = 900_000
OP_F1 = ("2 * cell_precision * cell_ge{3,10}_recall / "
         "(cell_precision + cell_ge{3,10}_recall); missing input is null, zero sum is 0; "
         "macro averages the day and night values.")
verify = s5.ev.verify


@lru_cache
def registered():
    verify(f.LOCK,SELECTION_SHA)
    lock = f.read(f.LOCK)
    if (lock["sealed"] is not True or lock["future_slots"]!=0 or lock["blockers"]
            or lock["dev_used_for_selection"] is not False or lock["latency_min"]!=0):
        raise ValueError("Stage 6A-v2 was not frozen under the expected protocol")
    v.verify_lock()
    old = f.read(S5_EVAL)
    verify(s5.mm.LOCK,old["selection"])
    verify(s5.REG,old["preregistration"])
    s5.verify()
    reg = s5.verify_preregistration()
    if set(old["caches"])!=set(GROUPS):
        raise ValueError("Unexpected Stage 5D archive roster")
    sources = {Path(name):h for name,h in old["sources"].items()}
    sources[Path(s5.__file__)] = old["evaluation_source"]
    for p,h in sources.items():
        verify(p,h)
    for group in GROUPS:
        path = s5.STORE/(group+".npz")
        verify(path,old["caches"][group])
        verify(path.with_suffix(".json"),old["cache_receipts"][group])
    verify(s5.catalog.EXTRA,old["drive_cache"])
    extra = f.read(s5.catalog.EXTRA.with_suffix(".json"))
    if extra["archive"]!=old["drive_cache"] or extra["files"]!=old["drive_files"]:
        raise ValueError("Drive archive receipt changed")
    for name,stamp in old["outputs"].items():
        verify(s5.OUT/name,stamp)
    return lock,old,reg


def sources():
    _,old,_ = registered()
    paths = {f.LOCK:SELECTION_SHA,s5.mm.LOCK:old["selection"],s5.REG:old["preregistration"],
             S5_EVAL:f.sha256(S5_EVAL),s5.catalog.EXTRA:old["drive_cache"],
             s5.catalog.EXTRA.with_suffix(".json"):f.sha256(s5.catalog.EXTRA.with_suffix(".json"))}
    for g in GROUPS:
        paths[s5.STORE/(g+".npz")] = old["caches"][g]
        paths[s5.STORE/(g+".json")] = old["cache_receipts"][g]
    return {str(p):h for p,h in paths.items()}


def archive_group(group):
    _,old,reg = registered()
    if group not in GROUPS:
        raise ValueError("Unregistered evaluation archive")
    cases,a = s5.evaluation_arrays(group,reg,old["preregistration"])
    if len(cases)!=GROUPS[group] or not a["common"].all():
        raise ValueError("Wrong evaluation support")
    receipt = f.read(s5.STORE/(group+".json"))
    if group.startswith("final") and cases!=[c for c in reg["cases"] if c["role"]==group]:
        raise ValueError("FINAL roster differs from preregistration")
    return cases,a,receipt


def five_slots(seq,native=None):
    """Drop the reserved +15 slot at the I/O boundary."""
    result = {k:seq[k][:5].copy() for k in (*s5.mf.FIELDS,"valid","frame_ok")}
    result["native"] = seq["native"] if native is None else native
    if any(result[k].shape[0]!=5 for k in (*s5.mf.FIELDS,"valid","frame_ok")):
        raise ValueError("Incomplete realtime sequence")
    return result


def prereg_archive():
    """Resolve the exact files from the locked preregistration; do not rescan FINAL."""
    _,_,reg = registered()
    result = s5.ev.scenes()
    used = {stamp for v in reg["frames"].values() for stamp in v[:5]}
    for stamp in sorted(used):
        paths = reg["files"][stamp]
        fine,coarse,clm = (Path(paths[k]) for k in ("FDI_2000M","FDI_4000M","CLM"))
        m = s5.obs.SCAN_NAME.fullmatch(fine.name)
        t = datetime.fromisoformat(stamp)
        if not m or t.strftime("%Y%m%d%H%M%S")!=m[2]:
            raise ValueError("Incorrect preregistered scan file")
        end = datetime.strptime(m[3],"%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
        result[t] = (s5.obs.Scan(t,end,"1050",fine,coarse),clm)
    # Prior-day source selection in Stage 5D considered the full inventory. Populate
    # any exact preregistered/receipt prior slot without opening +15 for a target sequence.
    wanted = set()
    for role in ("final_blind","final_night_modis_terra"):
        _,_,receipt = archive_group(role)
        wanted.update(datetime.fromisoformat(s) for rec in receipt["inputs"].values() for s in rec["background"])
    missing = wanted-result.keys()
    if missing:
        final,_ = s5.final_inventory()
        if not missing<=final.keys():
            raise ValueError("Missing locked FINAL background products")
        result.update({t:final[t] for t in missing})
    return result


def prior_files(cases,meta,archive):
    """Build the original causal prior-day context using only recorded input slots."""
    keep = {}
    pending = []
    for c in cases:
        name = c["name"]
        path = STORE/"prior"/(name+".npz")
        header = path.with_suffix(".json")
        keep[name] = path
        if header.exists():
            saved = f.read(header)
            if saved["sources"]!=meta[name]["background"]:
                raise ValueError("Different locked background history")
            verify(path,saved["sha256"])
        else:
            pending.append(c)
    if not pending:
        return keep
    # Restrict each reconstruction to the slots in the receipt. Group by slot so
    # overlapping requested windows share each decoded source chunk.
    requests = defaultdict(list)
    planes = {c["name"]:{} for c in pending}
    for c in pending:
        t = datetime.fromisoformat(c["scan_utc"])
        w = s5.obs.Window(**c["window"])
        for stamp,digest in meta[c["name"]]["background"].items():
            time = datetime.fromisoformat(stamp)
            if not timedelta(hours=18)<=t-time<=timedelta(days=10):
                raise ValueError("Noncausal locked background source")
            requests[time].append((c["name"],w,t,stamp,digest))
    for i,(time,items) in enumerate(sorted(requests.items()),1):
        cache = s5.md.raw_cache()
        for name,w,t,key,digest in items:
            q = s5.md.prior_tile(archive[time],w,cache,t)
            if v.array_hash(q)!=digest:
                raise ValueError(f"Prior source drift {name} {key}")
            planes[name][key] = q
        if i%25==0 or i==len(requests):
            print("Verified FINAL prior-day slots",i,len(requests),flush=True)
    for c in pending:
        name,w = c["name"],c["window"]
        prior = s5.md.summarize([planes[name][s] for s in meta[name]["background"]],(w["height"],w["width"]))
        path = keep[name]
        f.publish(path,lambda p:np.savez_compressed(p,**prior))
        f.save(path.with_suffix(".json"),dict(sha256=f.sha256(path),sources=meta[name]["background"]))
    return keep


def final_five(case,prior,archive,cache,model,noise,registered_stamps):
    target = datetime.fromisoformat(case["scan_utc"])
    stamps = tuple(target+timedelta(minutes=k) for k in f.SLOTS)
    if list(map(datetime.isoformat,stamps))!=registered_stamps[:5] or len(registered_stamps)!=6:
        raise ValueError("Different locked FINAL slot order")
    w = case["window"]
    shape = (w["height"],w["width"])
    seq = {key:np.zeros((5,*shape),"f4" if key in ("c07","c13") else "f2") for key in s5.mf.FIELDS}
    seq.update(valid=np.zeros((5,*shape),bool),frame_ok=np.zeros(5,bool))
    clocks = {}
    for j,stamp in enumerate(stamps):
        fields,clock = s5.mf.frame(case,archive[stamp],cache)
        s5.mf.infer(model,noise,(seq,prior,clocks),j,fields,clock)
    s5.finish_sequence(seq,clocks)
    return seq,clocks[4][0]


def rows_mask(case,row,col):
    w = case["window"]
    r,c = row-w["row"],col-w["col"]
    mask = np.zeros((w["height"],w["width"]),bool)
    if np.any((r<0)|(r>=mask.shape[0])|(c<0)|(c>=mask.shape[1])):
        raise ValueError("Archive rows are outside their analysis window")
    mask[r,c] = True
    np.testing.assert_array_equal(np.column_stack(np.nonzero(mask)),np.column_stack((r,c)))
    return mask


def feature_matrix(raw,background,seq,expected):
    names,x = s5.ev.model.features(raw,background)
    if list(names)!=f.read(s5.mm.LOCK)["names"][:149]:
        raise ValueError("Unexpected physical feature ordering")
    x = x[seq["native"]]
    if v.array_hash(x)!=expected:
        raise ValueError("Stage 3 observation matrix drift from locked Stage 5D")
    return list(names),x


class Frozen:
    def __init__(self):
        lock,_,_ = registered()
        self.phase = lock["selected"][TARGET]["phases"]
        self.net = [anchor.load_images(i) for i in range(train.FOLDS)]
        self.old = [v.restore_stack(f.read(v.TAB/anchor.OLD_STACKS[
            self.phase["night"]["recipe"]["branch"]]/f"fold{i}.json")) for i in range(train.FOLDS)]
        self.rules = f.registration()[1]

    def window(self,case,seq,names,base):
        phase = case["phase"]
        k = self.phase[phase]["recipe"]["branch"]
        keys,values,cube = f.extract(seq,base,names,phase)
        if phase=="night":
            oldnames,extra = s5.mm.extra_features(seq,base[:,names.index("sza")],phase,self.rules)
            if len(oldnames)!=53:
                raise ValueError("Incorrect Stage 5 causal features")
        branch = np.zeros(len(base),"f4")
        probs = np.zeros((len(base),len(anchor.FAMILIES),2),"f4")
        for i,net in enumerate(self.net):
            raw = [train.image_score(net[k],cube,seq["native"],phase) for k in anchor.FAMILIES]
            probs += np.stack([a[:,:2] for a in raw],axis=1)
            if phase=="day":
                phi = [anchor.peaks(seq["native"],s) for s in raw]
                branch += anchor.image_branches(raw,phi,values,keys)[k]
            else:
                x = np.column_stack((base,extra,values,*raw[:2]))
                branch += self.old[i].score(x,False)
        return branch/train.FOLDS,probs/train.FOLDS,keys,values


def feature_path(group,i):
    return STORE/group/f"{i:04}.npz"


def matched_window(path,expected):
    if path.with_suffix(".json").exists():
        header = f.read(path.with_suffix(".json"))
        if header["input"]!=expected:
            raise ValueError(f"Changed window provenance: {path}")
        verify(path,header["sha256"])
        return True
    return False


def window_input(group,i,c):
    _,old,_ = registered()
    return dict(group=group,window=i,name=c["name"],selection=SELECTION_SHA,
                archive=old["caches"][group],slots=list(f.SLOTS),recipe="stage6b_exact_v1")


@torch.inference_mode()
def build_final():
    if EVALUATION.exists():
        raise FileExistsError(EVALUATION)
    registered()
    anchor.cuda_runtime()
    with s5.unsealed():
        archive = prereg_archive()
        _,_,reg = registered()
        group_data = {g:archive_group(g) for g in GROUPS if g.startswith("final")}
        all_cases = [c for cases,_,_ in group_data.values() for c in cases]
        all_inputs = {k:v for _,_,receipt in group_data.values() for k,v in receipt["inputs"].items()}
        priors = prior_files(all_cases,all_inputs,archive)
        hole,noise = s5.ev.hole.load("cuda")
        backgrounds = s5.ev.model.backgrounds("cuda")
        model = Frozen()
        cache = s5.md.raw_cache()
        for group,(cases,a,receipt) in group_data.items():
            bounds = np.searchsorted(a["window"],np.arange(len(cases)+1))
            for i,c in enumerate(cases):
                path = feature_path(group,i)
                provenance = window_input(group,i,c)
                if matched_window(path,provenance):
                    continue
                span = slice(bounds[i],bounds[i+1])
                name = c["name"]
                with np.load(priors[name],allow_pickle=False) as src:
                    prior = dict(src)
                torch.backends.cuda.matmul.allow_tf32 = False
                seq,clock = final_five(c,prior,archive,cache,hole,noise,reg["frames"][name])
                raw = s5.ev.review.observation(c,archive,cache,training=False)
                raw.update(prior)
                seq["native"] = rows_mask(c,a["row"][span],a["col"][span])
                np.testing.assert_array_equal(seq["native"],raw["eligible"])
                w = c["window"]
                np.testing.assert_array_equal(s5.obs.line_midpoints(clock[:,0],clock[:,1])[a["row"][span]-w["row"]],
                                              a["utc"][span])
                sig = receipt["inputs"][name]
                if v.array_hash(seq["native"])!=sig["sequence"]["native"]:
                    raise ValueError("FINAL support drift")
                names,base = feature_matrix(raw,backgrounds,seq,sig["matrix"])
                torch.backends.cuda.matmul.allow_tf32 = True
                branch,probs,keys,values = model.window(c,seq,names,base)
                keep = dict(branch=branch)
                if c["phase"]=="day":
                    audit = ["p07_3_lap",*(f"sun_d07_delta{k}" for k in range(1,5))]
                    keep.update(c07=seq["c07"],h3_zr=seq["h3_zr"],valid=seq["valid"],
                                native=seq["native"],probs=probs,signals=values[:,[keys.index(k) for k in audit]])
                f.publish(path,lambda p:np.savez_compressed(p,**keep))
                f.save(path.with_suffix(".json"),dict(input=provenance,sha256=f.sha256(path),
                       native=len(branch),sequence={k:v.array_hash(x) for k,x in seq.items()},
                       matrix=sig["matrix"]))
                if i%4==0 or i+1==len(cases):
                    print(group,i+1,len(cases),len(branch),flush=True)


def cached_band(h,ch,values):
    """Recover radiance from cached BT and the one-to-one calibration LUT."""
    name = f"{ch:02d}"
    calibration = h[f"Calibration/CALChannel{name}"]
    lut = calibration[:].astype("f8")
    low,high = calibration.attrs["valid_range"]
    lut[(lut<low)|(lut>high)] = np.nan
    scale,offset = map(float,h["Calibration/CALIBRATION_COEF(SCALE+OFFSET)"][ch-1])
    lo,hi = h[f"Data/NOMChannel{name}"].attrs["valid_range"]
    index = np.arange(len(lut))
    valid = np.isfinite(lut)&(index>=lo)&(index<=hi)&(index*scale+offset>=0)
    codes = index[valid]
    temps = lut[codes].astype("f4")
    order = np.argsort(temps)
    temps,codes = temps[order],codes[order]
    if not len(temps) or np.any(np.diff(temps)<=0):
        raise ValueError(f"Noninvertible cached thermal calibration: {h.filename}")
    present = values!=0
    pos = np.searchsorted(temps,values[present])
    if np.any(pos>=len(temps)) or not np.array_equal(temps[pos],values[present]):
        raise ValueError(f"Cached temperatures do not match their calibration: {h.filename}")
    dn = codes[pos]
    rad = np.full(values.shape,np.nan,"f4")
    rad[present] = dn*scale+offset
    rail = np.zeros(values.shape,bool)
    rail[present] = dn==(lo if scale<0 else hi)
    return s5.obs.Band(np.where(present,values,np.nan),rad,rail,lut,scale,offset)


def historical_observation(case,archive,cache,seq):
    """Use Stage 4's observation reader with cached thermal channels in its lag slots."""
    target = s5.ev.guard(case["scan_utc"])
    slots = {target+timedelta(minutes=lag):j for j,lag in enumerate(f.SLOTS[:-1])
             if seq["frame_ok"][j] and target+timedelta(minutes=lag) in archive}
    scenes = {t:archive[t] for t in (*slots,target)}
    current_pair = s5.md.pair
    def pair(scene,win,raw_cache):
        scan,clm = scene
        if scan.start==target:
            return current_pair(scene,win,raw_cache)
        j = slots[scan.start]
        # Prior L1 raster values come from Stage 5A. Only clocks, calibration,
        # and the official CLM quality mask are supplied to the Stage 3 reader.
        with h5py.File(scan.fine) as fine,h5py.File(scan.coarse) as coarse:
            rows,ready2 = s5.md.clocks(fine,scan,win,1,(7,))
            _,ready4 = s5.md.clocks(coarse,scan,win,2,(13,))
            c07 = cached_band(fine,7,seq["c07"][j])
            c13 = cached_band(coarse,13,seq["c13"][j,::2,::2])
        cloud,clm_ready = s5.obs.read_clm(clm,scan,win,offline=True)
        return c07,c13,rows,max(ready2,ready4),cloud,clm_ready
    with patch.object(s5.md,"pair",pair):
        return s5.ev.review.observation(case,scenes,cache,training=False)


@torch.inference_mode()
def build_cached_history(matrix_dir=None):
    """Reconstruct the Stage 3 matrix, or read an exact saved copy."""
    if EVALUATION.exists() and f.read(EVALUATION)["state"]=="complete":
        raise FileExistsError(EVALUATION)
    registered()
    anchor.cuda_runtime()
    net = Frozen()
    names = f.read(s5.mm.LOCK)["names"][:149]
    entries = f.registration()[0]
    if matrix_dir is None:
        index = {r["name"]:r for r in s5.ev.ssl.index(s5.data.CACHE)}
        verify(s5.md.DEST/"archive.json",s5.ev.ssl.protocol()["indexes"]["archive.json"])
        archive = s5.ev.scenes()
        cache = s5.obs.RegionalDNCache(s5.obs.Window(0,0,s5.obs.FULL_SIZE,s5.obs.FULL_SIZE),1024**3)
        torch.backends.cuda.matmul.allow_tf32 = False
        background = s5.ev.model.backgrounds("cuda")
    for group in ("march","holdout"):
        cases,a,receipt = archive_group(group)
        if s5.stage4(group)!=cases:
            raise ValueError(f"Stage 4/5 window roster drift: {group}")
        with np.load(s5.ev.STORE/(group+".npz"),allow_pickle=False) as src:
            rows,cols,windows,common = (src[k] for k in ("row","col","window","common"))
        bounds = np.searchsorted(windows,np.arange(len(cases)+1))
        new_bounds = np.searchsorted(a["window"],np.arange(len(cases)+1))
        for i,c in enumerate(cases):
            path = feature_path(group,i)
            provenance = window_input(group,i,c)
            if matched_window(path,provenance):
                continue
            meta = receipt["inputs"][c["name"]]
            span = slice(bounds[i],bounds[i+1])
            fixed = slice(new_bounds[i],new_bounds[i+1])
            src = s5.mf.SEQ/(c["name"]+".npz")
            if meta["seq"]!=entries[c["name"]]["sha256"]:
                raise ValueError("Different historical sequence binding")
            verify(src,meta["seq"])
            with np.load(src,allow_pickle=False) as z:
                seq = five_slots(z,rows_mask(c,rows[span],cols[span]))
            if matrix_dir is None:
                torch.backends.cuda.matmul.allow_tf32 = False
                record = index[c["name"]]
                if record["sha256"]!=meta["background"]:
                    raise ValueError(f"Stage 5D prior binding drift: {c['name']}")
                prior = s5.ev.sidecar(c,record,archive)
                obs = historical_observation(c,archive,cache,seq)
                obs.update(prior)
                np.testing.assert_array_equal(seq["c07"][4][seq["native"]],obs["c07"][seq["native"]])
                try:
                    _,raw = feature_matrix(obs,background,seq,meta["matrix"])
                except ValueError as exc:
                    raise ValueError(f"Historical Stage 3 matrix verification failed: {group} {i} {c['name']}") from exc
            else:
                matrix = matrix_dir/group/(c["name"]+".npy")
                if not matrix.is_file():
                    continue
                raw = np.load(matrix,allow_pickle=False)
                if raw.dtype!=np.float32 or raw.shape!=(int(seq["native"].sum()),149) or v.array_hash(raw)!=meta["matrix"]:
                    raise ValueError(f"Historical matrix does not match Stage 5D: {matrix}")
            ok = common[span]
            np.testing.assert_array_equal(rows[span][ok],a["row"][fixed])
            np.testing.assert_array_equal(cols[span][ok],a["col"][fixed])
            torch.backends.cuda.matmul.allow_tf32 = True
            branch,*_ = net.window(c,seq,names,raw)
            f.publish(path,lambda p:np.savez_compressed(p,branch=branch[ok]))
            f.save(path.with_suffix(".json"),dict(input=provenance,sha256=f.sha256(path),
                   native=len(raw),sequence=meta["seq"],matrix=meta["matrix"],background=meta["background"]))
            if i==0 or (i+1)%20==0 or i+1==len(cases):
                print(group,i+1,len(cases),len(branch),flush=True)


def scan_groups(cases,a,phase,scope="scan"):
    bounds = np.searchsorted(a["window"],np.arange(len(cases)+1))
    groups = defaultdict(list)
    for i,c in enumerate(cases):
        if c["phase"]==phase:
            groups[c["scan_utc"] if scope=="scan" else c["name"]].append(i)
    return [(cases[ix[0]]["scan_utc"][:10],
             np.concatenate([np.arange(bounds[i],bounds[i+1]) for i in ix])) for ix in groups.values()]


def collect_forecast(group,cases,a):
    shards = []
    lock_inputs = f.read(s5.STORE/(group+".json"))["inputs"]
    for i,c in enumerate(cases):
        p = feature_path(group,i)
        if not matched_window(p,window_input(group,i,c)):
            return None
        header = f.read(p.with_suffix(".json"))
        if header["matrix"]!=lock_inputs[c["name"]]["matrix"]:
            raise ValueError(f"Forecast matrix does not match Stage 5D: {c['name']}")
        shards.append(header["sha256"])
    dest = STORE/(group+".npz")
    provenance = dict(selection=SELECTION_SHA,archive=registered()[1]["caches"][group],shards=shards)
    head = dest.with_suffix(".json")
    if head.exists():
        obj = f.read(head)
        if obj["inputs"]!=provenance:
            raise ValueError("Different frozen forecast inputs")
        verify(dest,obj["sha256"])
        with np.load(dest,allow_pickle=False) as data:
            return dict(data)
    branch = []
    bounds = np.searchsorted(a["window"],np.arange(len(cases)+1))
    for i in range(len(cases)):
        with np.load(feature_path(group,i),allow_pickle=False) as d:
            s = d["branch"]
        if s.shape!=(bounds[i+1]-bounds[i],) or not np.isfinite(s).all():
            raise ValueError("Forecast rows do not match archive domain")
        branch.append(s)
    aux = np.concatenate(branch)
    final = np.empty(len(aux),"f8")
    flags = np.zeros(len(aux),bool)
    xy = np.column_stack((a["row"],a["col"]))
    for phase,r in registered()[0]["selected"][TARGET]["phases"].items():
        for _,rows in scan_groups(cases,a,phase,r["recipe"]["scope"]):
            final[rows],flags[rows] = anchor.acquisition(a["multiframe_causal"][rows],aux[rows],xy[rows],r)
    if not np.isfinite(final).all():
        raise ValueError("Nonfinite frozen fusion scores")
    result = {TARGET:final,TARGET+"_mask":flags}
    f.publish(dest,lambda p:np.savez_compressed(p,**result))
    f.save(head,dict(inputs=provenance,sha256=f.sha256(dest),rows=len(final),alerts=int(flags.sum())))
    return result


@lru_cache
def local_points(year):
    old = registered()[1]
    paths = [Path(s) for s in old["local_catalogs"] if (
             Path(s).suffix==".zip" or "_2024_" not in Path(s).name)==(year==2026)]
    for p in paths:
        verify(p,old["local_catalogs"][str(p)])
    p,actual = s5.catalog.local2026() if year==2026 else s5.catalog.local2024()
    if set(paths)!=set(actual):
        raise ValueError("Different local reference archive")
    if year==2024:
        # Never invoke a Drive connector, even if the normalized cache is missing.
        verify(s5.catalog.EXTRA,old["drive_cache"])
        with np.load(s5.catalog.EXTRA,allow_pickle=False) as extra:
            p = s5.catalog.concatenate([p,dict(extra)])
    return p


def chosen(cases,a,models,scheme):
    phases = np.array([c["phase"] for c in cases])[a["window"]]
    for name in models:
        if scheme=="fixed":
            flags = a[name+"_mask"]
        else:
            flags = np.zeros(len(phases),bool)
            for phase in PHASES:
                domain = phases==phase
                budget = int(a["residual_mask"][domain].sum())
                flags[domain] = s5.ev.top(a[name][domain],budget)
        if flags.dtype!=bool:
            raise ValueError("Non-Boolean issuance mask")
        yield name,flags


def scan_measure(y,iso,xy,alarms):
    """The strict counts use archived rows; radius-one matches use unique scan grid cells."""
    row = s5.ev.point.measure(y,iso,alarms)
    alarm = np.unique(xy[alarms],axis=0)
    row.update(cell_alerts=len(alarm),iso_1cell=one_cell_hits(np.unique(xy[iso],axis=0),alarm))
    for key,bucket in CELL:
        ref = np.unique(xy[y>=bucket],axis=0)
        row.update({f"cell_{key}_ref":len(ref),f"cell_{key}_tp":one_cell_hits(ref,alarm)})
        if key=="all":
            row["cell_near_alerts"] = (int((cKDTree(ref).query(alarm,p=np.inf)[0]<=1).sum())
                                       if len(ref) and len(alarm) else 0)
    return row


def rate(num,den):
    return num/den if den else None


def score_counts(daily):
    count = Counter()
    for x in daily.values():
        count.update(x)
    score = s5.ev.stats(count)
    n = count["cell_alerts"]
    score.update(cell_precision=rate(count["cell_near_alerts"],n),
                 cell_matched_precision=rate(count["cell_all_tp"],n))
    for key,_ in CELL:
        tp,ref = (count[f"cell_{key}_{k}"] for k in ("tp","ref"))
        score[f"cell_{key}_recall"] = rate(tp,ref)
        score[f"cell_{key}_f1"] = rate(2*tp,n+ref) if ref else None
    for key in ("ge3","ge10"):
        p,r = score["cell_precision"],score[f"cell_{key}_recall"]
        score[f"op_{key}_f1"] = None if p is None or r is None else (2*p*r/(p+r) if p+r else 0.)
    return score


def combine_daily(day,night):
    out = {d:Counter(x) for d,x in day.items()}
    for d,x in night.items():
        out.setdefault(d,Counter()).update(x)
    return out


def macro_rates(day,night,pooled):
    counts = ("eligible","alerts","bg","unknown","unmatched","iso_1cell","cell_alerts","cell_near_alerts","windows")
    return {k:x if k in counts or k.endswith(("_tp","_ref")) else
               (day[k]+night[k])*.5 if day[k] is not None and night[k] is not None else None
            for k,x in pooled.items()}


def boot_counts(daily,dates,weights):
    names = ("alerts","unknown","bg",*(g+"_"+s for g in v.J.GROUPS for s in ("tp","ref")),
             "cell_alerts",*(f"cell_{g}_{s}" for g,_ in CELL for s in ("tp","ref")))
    x = np.array([[daily.get(d,{}).get(n,0) for n in names] for d in dates])
    return dict(zip(names,(weights@x).T,strict=True))


def boot_rates(c):
    def div(a,b,present):
        return np.divide(a,b,out=np.full(b.shape,np.nan),where=(b>0)&present)
    out = {k:c[k] for k in ("alerts","faint_tp")}
    fp = c["bg"]+c["unknown"]
    for group in v.J.GROUPS:
        h,n = c[group+"_tp"],c[group+"_ref"]
        out[group+"_f1"] = div(2*h,n+h+fp,n>0)
    out["joint"] = sum(v.J.WEIGHTS[g]*out[g+"_f1"] for g in v.J.GROUPS)
    for key,_ in CELL:
        h,n = (c[f"cell_{key}_{s}"] for s in ("tp","ref"))
        out[f"cell_{key}_f1"] = div(2*h,c["cell_alerts"]+n,n>0)
    return out


def draws(cases):
    dates = sorted({c["scan_utc"][:10] for c in cases})
    return dates,np.random.default_rng(19).multinomial(len(dates),np.full(len(dates),1/len(dates)),10000)


def bounded(x,y):
    values = x-y
    finite = values[np.isfinite(values)]
    lo,hi = np.quantile(finite,[.025,.975]) if len(finite) else (None,None)
    return len(finite),rounded(lo),rounded(hi)


def rounded(x):
    return None if x is None else round(float(x),7)


def intervals(group,layer,scheme,by_model,all_scores,dates,weights):
    if TARGET not in by_model:
        return []
    def values(model):
        data = by_model[model]
        sims = {p:boot_rates(boot_counts(d,dates,weights)) for p,d in data.items()}
        if "day" in sims and "night" in sims:
            sims["macro"] = {k:sims["pooled"][k] if k in ("faint_tp","alerts")
                             else (sims["day"][k]+sims["night"][k])*.5 for k in CORE}
        return sims
    head = values(TARGET)
    out = []
    for model in PAIRS:
        ref = values(model)
        for phase,stats in head.items():
            for k in CORE:
                a,b = all_scores[TARGET][phase][k],all_scores[model][phase][k]
                n,lo,hi = bounded(stats[k],ref[phase][k])
                if a is not None and b is not None and n:
                    out.append(dict(dataset=group,layer=layer,scheme=scheme,phase=phase,baseline=model,
                                    metric=k,dates=len(dates),n=n,delta=rounded(a-b),lo=lo,hi=hi))
    return out


def audit(group,scheme,name,phase,a,flags,strict):
    y = a["y"][flags]
    broad = a["broad"][flags]
    n = len(y)
    tp1h = int(((y>0)|((y<=0)&broad[:,3])).sum())
    precision = rate(tp1h,n)
    recall = strict["all_recall"]
    proxy = None if recall is None or precision is None else (
        2*precision*recall/(precision+recall) if precision+recall else 0.)
    result = []
    for class_name,mask in (("unknown",y<0),("bg",y==0)):
        total = int(mask.sum())
        for j,(radius,seconds) in enumerate(LOOKBACK):
            hit = int(broad[mask,j].sum())
            result.append(dict(dataset=group,scheme=scheme,model=name,phase=phase,stratum=class_name,
                               radius=radius,seconds=seconds,confirmed=hit,total=total,
                               confirmation_rate=rate(hit,total),alerts=n,strict_tp=int((y>0).sum()),
                               strict_recall=recall,matched_1h=tp1h,
                               audited_precision_1h=precision,proxy_f1_1h=proxy))
    return result


def terra(group,scheme,flags_by_name,scans,xy,a,dates,weights):
    out,interval = [],[]
    for layer in ("terra30","terra80"):
        for r in (0,1):
            counts = {}
            for name,flags in flags_by_name.items():
                daily = {}
                for stamp,row in scans:
                    y,active = a[layer][row],flags[row]
                    ref,alarm = np.unique(xy[row][y],axis=0),np.unique(xy[row][active],axis=0)
                    tp = one_cell_hits(ref,alarm) if r else int((y&active).sum())
                    daily.setdefault(stamp,Counter()).update(tp=tp,ref=len(ref),alerts=len(alarm))
                s = Counter()
                for d in daily.values():
                    s.update(d)
                h,n,k = (s[g] for g in ("tp","ref","alerts"))
                values = dict(precision=rate(h,k),recall=rate(h,n),f1=rate(2*h,n+k) if n else None)
                out.append(dict(dataset=group,layer=layer,scheme=scheme,model=name,phase="night",radius=r,**s,**values))
                z = weights@np.array([[daily.get(d,{}).get(k,0) for k in ("tp","ref","alerts")] for d in dates])
                denom = z[:,1]+z[:,2]
                counts[name] = values["f1"],np.divide(2*z[:,0],denom,out=np.full(len(z),np.nan),where=z[:,1]>0)
            if TARGET in counts:
                for base in PAIRS:
                    a0,a1 = counts[TARGET]
                    b0,b1 = counts[base]
                    n,lo,hi = bounded(a1,b1)
                    if n and a0 is not None and b0 is not None:
                        interval.append(dict(dataset=group,layer=f"{layer}_r{r}",scheme=scheme,phase="night",
                                             baseline=base,metric="f1",dates=len(dates),n=n,
                                             delta=rounded(a0-b0),lo=lo,hi=hi))
    return out,interval


def evaluate(group,cases,a):
    days,weights = draws(cases)
    xy = np.column_stack((a["row"],a["col"]))
    phases = {p:scan_groups(cases,a,p) for p in PHASES}
    phases = {p:groups for p,groups in phases.items() if groups}
    models = MODELS if TARGET in a else BASELINES
    out = {k:[] for k in REPORTS}
    for scheme in SCHEMES:
        decisions = dict(chosen(cases,a,models,scheme))
        for layer,prefix in LAYERS:
            y,iso = a[prefix+"y"],a[prefix+"iso"]
            by_model,all_scores = {},{}
            for name,flags in decisions.items():
                daily = {}
                for phase,groups in phases.items():
                    d = {}
                    for day,rows in groups:
                        c = scan_measure(y[rows],iso[rows],xy[rows],flags[rows])
                        c["windows"] = len(np.unique(a["window"][rows]))
                        d.setdefault(day,Counter()).update(c)
                    daily[phase] = d
                daily["pooled"] = combine_daily(daily.get("day",{}),daily.get("night",{}))
                rates = {p:score_counts(d) for p,d in daily.items()}
                if len(phases)==2:
                    rates["macro"] = macro_rates(rates["day"],rates["night"],rates["pooled"])
                by_model[name],all_scores[name] = daily,rates
                for phase,r in rates.items():
                    row = dict(dataset=group,layer=layer,scheme=scheme,model=name,phase=phase,**r)
                    out["comparison"].append(row)
                    if group=="spatial2024" and layer=="viirs_strict" and phase=="night":
                        if r["iso_ref"]!=439:
                            raise ValueError("Frozen spatial set must have 439 isolated night fires")
                        out["spatial_439"].append(row.copy())
                    if layer=="viirs_strict" and phase!="macro":
                        if phase=="pooled":
                            phase_flags = flags
                        else:
                            phase_flags = np.zeros_like(flags)
                            for _,idx in phases[phase]:
                                phase_flags[idx] = flags[idx]
                        out["multisensor_audit"].extend(audit(group,scheme,name,phase,a,phase_flags,r))
            out["intervals"].extend(intervals(group,layer,scheme,by_model,all_scores,days,weights))
        if group=="final_night_modis_terra":
            values,ci = terra(group,scheme,decisions,phases["night"],xy,a,days,weights)
            out["modis_terra_night"].extend(values)
            out["intervals"].extend(ci)
    return out


def alignment(group,cases,a):
    old = registered()[1]
    p = STORE/f"catalogue_alignment_{group}.npz"
    inputs = dict(source=old["caches"][SETS[group]],local=old["local_catalogs"],normalized_drive=old["drive_cache"])
    h = p.with_suffix(".json")
    if h.exists():
        r = f.read(h)
        if r["inputs"]!=inputs:
            raise ValueError("Different catalogue support")
        verify(p,r["sha256"])
        with np.load(p,allow_pickle=False) as z:
            return dict(z)
    pnt = local_points(2024 if group in ("march2024","spatial2024") else 2026)
    values = s5.catalog.align(cases,a,pnt)
    f.publish(p,lambda q:np.savez_compressed(q,**values))
    f.save(h,dict(inputs=inputs,sha256=f.sha256(p)))
    return values


def integral64(mask):
    x = np.pad(mask.astype("i4").cumsum(0).cumsum(1),((1,0),(1,0)))
    return x[64:,64:]-x[:-64,64:]-x[64:,:-64]+x[:-64,:-64]


def showcase(cases,a):
    """Choose a real crop only after all locked FINAL issuance masks exist."""
    dest = STORE/"showcase_day_crop.npz"
    receipt = dest.with_suffix(".json")
    if receipt.exists():
        r = f.read(receipt)
        verify(dest,r["sha256"])
        return r
    bounds = np.searchsorted(a["window"],np.arange(len(cases)+1))
    comparators = ("multiframe_causal","dcaf_paper","msstf")
    best = None
    for i,c in enumerate(cases):
        if c["phase"]!="day":
            continue
        span = slice(bounds[i],bounds[i+1])
        native = rows_mask(c,a["row"][span],a["col"][span])
        y = np.full(native.shape,-2,"i1")
        y[native] = a["y"][span]
        masks = {k:np.zeros(native.shape,bool) for k in (TARGET,*comparators)}
        for k,m in masks.items():
            m[native] = a[k+"_mask"][span]
        counts = {k:np.stack([integral64(m&s) for s in (y>0,y==-1,y==0)]) for k,m in masks.items()}
        change = np.stack([(counts[TARGET]-counts[k])*np.array([1,-1,-1])[:,None,None] for k in comparators])
        minimum = change.min(0)
        hits = counts[TARGET][0]
        qualifies = ((change>=0).all((0,1))&(minimum>0).all(0)&(hits>0))
        # Prefer simultaneous improvement, then the number of strict gains, then
        # balanced true-hit and false-alert reductions. Exact ties use scan/grid order.
        key = [qualifies.astype("i4"),(change>0).sum((0,1)),(change>=0).sum((0,1)),
               minimum[0],minimum[1]+minimum[2],change.sum((0,1)),hits]
        order = np.lexsort(tuple(k.ravel() for k in key[::-1]))
        r,col = np.unravel_index(order[-1],hits.shape)
        rank = (*[int(k[r,col]) for k in key],-i,-r,-col)
        if best is None or rank>best[0]:
            best = rank,i,r,col,{k:q[:,r,col].tolist() for k,q in counts.items()}
    rank,i,r,c,counts = best
    case = cases[i]
    span = slice(bounds[i],bounds[i+1])
    native = rows_mask(case,a["row"][span],a["col"][span])
    cut = (slice(r,r+64),slice(c,c+64))
    with np.load(feature_path("final_blind",i),allow_pickle=False) as q:
        valid = q["valid"]
        s = q["signals"]
        def grid(vector,empty=np.nan):
            out = np.full((*native.shape,*vector.shape[1:]),empty,dtype=vector.dtype)
            out[native] = vector
            return out[cut]
        debt = np.column_stack((-s[:,4:0:-1],np.zeros(len(s),"f4")))
        trend = grid(debt).transpose(2,0,1).copy()
        trend[~(valid[:,cut[0],cut[1]] & valid[4,cut[0],cut[1]])] = np.nan
        z = grid(q["probs"])
        result = dict(c07=q["c07"][(slice(None),*cut)],h3_zr=q["h3_zr"][(slice(None),*cut)],
                      valid=valid[(slice(None),*cut)],sun_d07=trend,p07_3_lap=grid(s[:,0]),
                      p_fire=z[...,0].transpose(2,0,1),p_center=z[...,1].transpose(2,0,1),
                      families=np.array(anchor.FAMILIES),offset_min=np.array(f.SLOTS),
                      native=native[cut],y=grid(a["y"][span],-2),
                      **{k+"_mask":grid(a[k+"_mask"][span],False) for k in (TARGET,*BASELINES)})
    f.publish(dest,lambda p:np.savez_compressed(p,**result))
    record = dict(sha256=f.sha256(dest),selection=SELECTION_SHA,case=case["name"],scan_utc=case["scan_utc"],
                  top_left=[int(case["window"]["row"]+r),int(case["window"]["col"]+c)],
                  dimensions=[64,64],simultaneous_strict_gains=bool(rank[0]),
                  counts={k:dict(zip(("tp","unknown","bg"),val,strict=True)) for k,val in counts.items()})
    f.save(receipt,record)
    return record


def baseline_check(output):
    keys = ("dataset","layer","model","scheme","phase")
    def compare(section,columns,metrics):
        with (s5.OUT/f"stage5d_{section}.csv").open(encoding="utf8",newline="") as handle:
            old = {tuple(r[k] for k in columns):r for r in csv.DictReader(handle)}
        n = 0
        for row in output[section]:
            identity = tuple(str(row[k]) for k in columns)
            previous = old.get(identity)
            if previous is None:
                continue
            for key in metrics:
                if previous[key]=="":
                    if row[key] is not None:
                        raise ValueError(f"Different reference support: {identity} {key}")
                elif row[key] is None or not np.isclose(row[key],float(previous[key]),atol=1e-12,rtol=0):
                    raise ValueError(f"Stage 5D baseline drift: {identity} {key}")
            n += 1
        return n
    counts = dict(comparison=compare("comparison",keys,("joint","all_f1","all_precision","all_recall",
                        "faint_f1","faint_tp","iso_tp","iso_1cell","alerts","unknown","bg")),
                  modis_terra_night=compare("modis_terra_night",(*keys,"radius"),
                                           ("ref","alerts","tp","precision","recall","f1")))
    if not all(counts.values()):
        raise ValueError("No matching records in one or more required Stage 5D tables")
    return counts


def no_extra_csv():
    baseline = registered()[1]
    names = {r["filename"] for r in baseline["drive_files"]}
    dirs = (s5.catalog.DOWNLOADS,STORE,f.OUT)
    present = sorted(str(root/name) for root in dirs for name in names if (root/name).is_file())
    if present:
        raise ValueError(f"Unexpected downloaded supplemental FIRMS CSV: {present}")
    return len(names)


def verify_eval():
    registered()
    rec = f.read(EVALUATION)
    if (rec["stage6_selection_sha256"]!=SELECTION_SHA or rec["bootstrap"]!=dict(draws=10000,seed=19,
                                                                             blocks="paired UTC date")
            or rec["stage5d_final_previously_unsealed"] is not True):
        raise ValueError("Invalid Stage 6B evaluation provenance")
    complete = rec["state"]=="complete"
    if (rec["op_f1"]!=OP_F1 or set(rec["benchmarks"])!=set(SETS)
            or complete!=all(r["stage6"] for r in rec["benchmarks"].values())
            or (complete and (rec["blocked"] or rec["history_matrices"]!={"march":312,"holdout":18}))):
        raise ValueError("Invalid Stage 6B completion or operational metric definition")
    for p in (EVALUATION,*map(Path,rec["outputs"])):
        if p.stat().st_size>=REPORT_LIMIT:
            raise ValueError(f"Stage 6B artifact exceeds size limit: {p}")
    for key in ("inputs","outputs","caches","sources"):
        for name,h in rec[key].items():
            verify(Path(name),h)
    print("Verified Stage 6B",f.sha256(EVALUATION),rec["state"],flush=True)
    return rec


def report(allow_partial=False):
    if EVALUATION.exists() and f.read(EVALUATION)["state"]=="complete":
        return verify_eval()
    registered()
    loaded = {}
    blocked = {}
    for source in GROUPS:
        cases,a,_ = archive_group(source)
        scored = collect_forecast(source,cases,a)
        if scored is None:
            blocked[source] = ("Missing exact Stage 3 observation matrices under the historical HDF reuse constraint"
                               if not source.startswith("final") else "Incomplete or nonidentical FINAL sensor inputs")
            if not allow_partial:
                raise ValueError(blocked[source])
        else:
            a.update(scored)
        loaded[source] = cases,a
    output = {k:[] for k in REPORTS}
    case_results = {}
    for group,source in SETS.items():
        cases,a = loaded[source]
        if group=="spatial2024":
            cases,a = s5.subset_spatial(cases,a)
        a = dict(a)
        a.update(alignment(group,cases,a))
        rates = evaluate(group,cases,a)
        for key in REPORTS:
            output[key].extend(rates[key])
        case_results[group] = dict(windows=len(cases),rows=len(a["y"]),stage6=TARGET in a)
        print("Scored",group,len(cases),len(a["y"]),"stage6",TARGET in a,flush=True)
    baseline_rows = baseline_check(output)
    extra_files = no_extra_csv()
    sample = showcase(*loaded["final_blind"]) if "final_blind" not in blocked else None
    outputs = {}
    for key in REPORTS:
        path = f.OUT/f"stage6b_{key}.csv"
        f.table(path,output[key])
        outputs[str(path)] = f.sha256(path)
    caches = {}
    for source,(cases,_) in loaded.items():
        for p in (STORE/(source+".npz"),STORE/(source+".json")):
            if p.exists():
                caches[str(p)] = f.sha256(p)
        for i,c in enumerate(cases):
            p = feature_path(source,i)
            if p.with_suffix(".json").exists() and matched_window(p,window_input(source,i,c)):
                caches[str(p)] = f.sha256(p)
                caches[str(p.with_suffix(".json"))] = f.sha256(p.with_suffix(".json"))
    for group in SETS:
        for ext in ("npz","json"):
            p = STORE/f"catalogue_alignment_{group}.{ext}"
            caches[str(p)] = f.sha256(p)
    if sample is not None:
        for ext in ("npz","json"):
            p = STORE/f"showcase_day_crop.{ext}"
            caches[str(p)] = f.sha256(p)
    src = (Path(__file__),Path(anchor.__file__),Path(f.__file__),Path(v.__file__),
           Path(s5.__file__),Path(s5.metrics.__file__),Path(s5.catalog.__file__))
    obj = dict(stage="6B",stage6_selection_sha256=SELECTION_SHA,
               stage5d_final_previously_unsealed=True,training_ever_used_final=False,
               note="Locked Stage 6 comparison on the previously unsealed Stage 5D reference benchmark.",
               state="complete" if not blocked else "partial",blocked=blocked,benchmarks=case_results,
               history_matrices={g:len(loaded[g][0]) for g in ("march","holdout") if g not in blocked},
               inputs=sources(),outputs=outputs,caches=caches,sources={str(p):f.sha256(p) for p in src},
               bootstrap=dict(draws=10000,seed=19,blocks="paired UTC date"),showcase=sample,
               baseline_rows_verified=baseline_rows,extra_csv_names_checked=extra_files,
               cell_precision="Fraction of unique alerts within Chebyshev distance one of a confirmed reference.",
               cell_f1="Maximum one-to-one Chebyshev radius-one matching, grouped by scan.",
               op_f1=OP_F1,
               audit_precision="Confirmed synchronous centers plus unmatched alerts with a catalogue hit within one cell and ±1h.",
               global_budget="Offline residual alert count matched separately by phase.")
    f.save(EVALUATION,obj)
    return verify_eval()


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("final","history","report","verify"))
    parser.add_argument("--allow-partial",action="store_true")
    parser.add_argument("--matrices",type=Path)
    action = parser.parse_args()
    if action.action=="final":
        build_final()
    elif action.action=="history":
        build_cached_history(action.matrices)
    elif action.action=="verify":
        verify_eval()
    else:
        report(action.allow_partial)
