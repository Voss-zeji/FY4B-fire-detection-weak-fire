"""Stage 5D. Metadata registration, frozen replay, then catalogue-only scoring."""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import csv
from datetime import datetime, timedelta, timezone
from hashlib import sha256 as digest
from itertools import product
import json
import os
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import torch
from scipy.ndimage import binary_dilation

from module1 import observations as obs, rule
from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from module2.daylight_channels import cache_key
from module2.fhs_inventory import inspect_metadata
from . import (expand_data as data, lit_baselines as lit, multiday as md,
               multiframe_catalog as catalog, multiframe_data as mf, multiframe_metrics as metrics,
               multiframe_model as mm, subpixel_eval as ev)

LOCK = "e5a830046ebb8f7e36bbb8ab999c18e287c210bf036cb9932aa2800d1e2b7eed"
OUT = mf.OUT
STORE = mf.STORE/"stage5d_eval"
REG = OUT/"blind_test_preregistration.json"
ANCHORS = ev.ROOT/"equal_alarm_holdout/fhs_phase_holdout_preregistered.json"
BASE = ("residual", "subpixel", "diag_r24", "diag_r46_regime")
MODES = (mm.CAUSAL, mm.CONFIRM, mm.DEEP)
LIT = (*lit.NETS, "mtg_fta", "asfwda", "dcaf_paper", "dcaf_cal_causal")
MODELS = (*BASE, *MODES, *LIT)
UTC = timezone.utc


def verify():
    lock = mm.verify_lock(expected_sha256=LOCK)
    if len(lock["weights"]) != 38:
        raise ValueError("Incomplete weight inventory")
    return lock


def save(path, arrays, meta):
    receipt = path.with_suffix(".json")
    if receipt.exists() or path.exists():
        raise FileExistsError(path)
    tmp = path.with_suffix(".part.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.rename(path)
    data.save_json(receipt, dict(meta, selection=LOCK, archive=sha256(path)))


def cached(path, cases, prereg=None):
    if not path.with_suffix(".json").exists():
        return False
    meta = read(path.with_suffix(".json"))
    if (meta["selection"] != LOCK or meta["cases"] != cases or meta.get("prereg") != prereg):
        raise ValueError(f"Changed roster {path}")
    ev.verify(path, meta["archive"])
    return True


class Replay:
    def __init__(self):
        self.net = mm.Detector("cuda", LOCK)
        self.net.base.models = ev.model.backgrounds("cuda")
        self.rules = self.net.lock["literature"]
        self.nets = {}
        for name in lit.NETS:
            net = lit.Guard() if name == "guard_net" else lit.Temporal(name == "msstf")
            record = torch.load(mf.STORE/"lit_models"/(name+".pt"), map_location="cpu", weights_only=True)
            net.load_state_dict(record["state"])
            self.nets[name] = net.to("cuda").eval()

    def matrix(self, seq, raw):
        names, full = ev.model.features(raw, self.net.base.models)
        if list(names) != self.net.lock["names"][:149]:
            raise ValueError("Wrong Stage 3 feature order")
        v = seq["native"]
        np.testing.assert_array_equal(seq["c07"][4][v], raw["c07"][v])
        return full[v]

    @torch.inference_mode()
    def score(self, phase, seq, x, margin):
        z = {name:self.net.score(seq, phase, x, margin, name) for name in MODES}
        v = seq["native"]
        fields = np.zeros((len(lit.FIELDS), *v.shape), "f4")
        fields[:, v] = x[:, [self.net.lock["names"].index(k) for k in lit.FIELDS]].T
        t, b, good = (seq[k] for k in ("c07","c13","valid"))
        inputs, asf, fta, evidence, valid = lit.features(t[:5], b[:5], good[:5], fields)
        sym = lit.thermal(t[2:], b[2:], good[2:])[:2]
        maps = lit.rules(asf, fta, evidence, valid, sym, self.rules["training"]["rules"][phase])
        for name, net in self.nets.items():
            maps[name] = lit.predict(net, inputs, "cuda") * valid[-1]
        z.update({k:maps[k][v] for k in LIT})
        for k in (*MODES, *LIT):
            cut = 0. if k in MODES else self.rules["thresholds"][k][phase]
            if not np.isfinite(z[k]).all():
                raise ValueError(k)
            z[k+"_mask"] = z[k] > cut if k == "dcaf_paper" else z[k] >= cut
        return z


def stage4(group):
    bound = read(ev.OUT/"evaluation.json")["archives"]
    for ext in (".npz", ".json"):
        ev.verify(ev.STORE/(group+ext), bound[group+ext])
    return read(ev.STORE/(group+".json"))["cases"]


@torch.inference_mode()
def historical(model):
    archive = ev.scenes()
    entries, _ = mm.registration()
    index = {r["name"]:r for r in ev.ssl.index(data.CACHE)}
    for group in ("holdout", "march"):
        cases = stage4(group)
        dest = STORE/(group+".npz")
        if cached(dest, cases):
            continue
        with np.load(ev.STORE/dest.name) as f:
            old = {k:f[k] for k in ("window","row","col","y","common","iso",*BASE,*(n+"_mask" for n in BASE))}
        bounds = np.searchsorted(old["window"], np.arange(len(cases)+1))
        rows, inputs = [], {}
        cache = obs.RegionalDNCache(obs.Window(0,0,obs.FULL_SIZE,obs.FULL_SIZE), 1024**3)
        for i, c in enumerate(cases):
            name = c["name"]
            t = ev.guard(c["scan_utc"])
            w = obs.Window(**c["window"])
            s = slice(bounds[i], bounds[i+1])
            a = {k:v[s] for k,v in old.items()}
            r, col = a["row"]-w.row, a["col"]-w.col
            seq = mm.sequence(c, entries)
            mask = seq["native"] = np.zeros((w.height,w.width), bool)
            mask[r,col] = True
            np.testing.assert_array_equal(np.nonzero(mask), (r,col))
            raw = ev.review.observation(c, archive, cache, training=False)
            raw.update(ev.sidecar(c, index[name], archive))
            x = model.matrix(seq, raw)
            a.update(model.score(c["phase"],seq,x,a["residual"]))
            a["utc"] = obs.read_line_midpoints(archive[t][0],w)[r]
            rows.append({k:v[a["common"]] for k,v in a.items()})
            inputs[name] = dict(seq=entries[name]["sha256"], background=index[name]["sha256"],
                                matrix=digest(x.tobytes()).hexdigest())
            if i%10 == 0:
                print(group,i+1,len(cases),name,flush=True)
        save(dest, ev.review.concatenate(rows), dict(cases=cases,inputs=inputs))


def final_inventory():
    """Filename/metadata inventory only. No FINAL HDF dataset is opened here."""
    registered = read(md.DEST/"archive.json")["utc"]
    sample = next(p for p in (Path(v["FDI_2000M"]) for v in registered.values() if "FDI_2000M" in v)
                  if "FDI" in p.parts)
    root = next(p for p in sample.parents if p.name=="FDI")
    found = defaultdict(lambda:defaultdict(list))
    for base in (root,md.DROP):
        for folder,dirs,names in os.walk(base):
            dirs[:] = [d for d in dirs if d!="Q202612041352295133"]
            for name in names:
                match = obs.SCAN_NAME.fullmatch(name) or obs.CLM_NAME.fullmatch(name)
                if not match or match[1]!="1050" or not "20260326"<=match[2][:8]<="20260331":
                    continue
                kind = "CLM" if match.re==obs.CLM_NAME else f"FDI_{match[4]}M"
                found[match[2],match[3]][kind].append(Path(folder)/name)
    scenes,files = {},{}
    for (start,end),group in sorted(found.items()):
        paths = {}
        for kind,candidates in group.items():
            if len(candidates)>1:
                candidates = [p for p in candidates if inspect_metadata(p,kind)["status"]=="metadata_ok"]
            if len(candidates)!=1:
                raise ValueError(f"Ambiguous FINAL product {start} {kind}: {len(candidates)}")
            paths[kind] = candidates[0]
        if len(paths)!=3:
            continue
        key = start[:4]+"-"+start[4:6]+"-"+start[6:8]+"T"+start[8:10]+":"+start[10:12]+":"+start[12:14]+"+00:00"
        t = datetime.fromisoformat(key)
        end_t = datetime.strptime(end,"%Y%m%d%H%M%S").replace(tzinfo=UTC)
        scenes[t] = obs.Scan(t,end_t,"1050",paths["FDI_2000M"],paths["FDI_4000M"]),paths["CLM"]
        files[key] = {k:str(v) for k,v in paths.items()}
    return scenes,files


def six_frames(t,scenes):
    return [t+timedelta(minutes=15*k) for k in mf.OFFSETS]


def approximate_candidates(points,scenes,phase):
    groups = defaultdict(lambda:[0,set(),0,0])
    for j in np.flatnonzero((points["confidence"]>=30)&(points["night"]==(phase=="night"))):
        r,col = int(points["row"][j]),int(points["col"][j])
        core_r,core_c = r//128*128,col//128*128
        if min(core_r,core_c)<16 or max(core_r,core_c)+144>obs.FULL_SIZE:
            continue
        slot = int(np.floor((points["utc"][j]-675*r/obs.FULL_SIZE+450)/900)*900)
        t = datetime.fromtimestamp(slot,UTC)
        if not "2026-03-26"<=t.date().isoformat()<="2026-03-31" or any(s not in scenes for s in six_frames(t,scenes)):
            continue
        rec = groups[slot,core_r,core_c]
        rec[0] += 1; rec[1].add((r,col)); rec[2] += points["kind"][j]==1; rec[3] += points["kind"][j]!=1
    rows = []
    for (slot,r,col),(count,cells,viirs,modis) in groups.items():
        t = datetime.fromtimestamp(slot,UTC)
        case = data.make_case(t,r,col,phase,"final_blind")
        rows.append(dict(case=case,score=len(cells)+3*((viirs>0)+(modis>0)),catalog_points=count,
                         viirs_points=int(viirs),modis_points=int(modis)))
    return rows


def approximate_viirs_absent(points,case):
    t = datetime.fromisoformat(case["scan_utc"]); w = case["window"]
    for j in np.flatnonzero(points["kind"]==1):
        r,col = int(points["row"][j]),int(points["col"][j])
        if not (w["row"]<=r<w["row"]+w["height"] and w["col"]<=col<w["col"]+w["width"]):
            continue
        row_clock = t.timestamp()+675*r/obs.FULL_SIZE
        if abs(points["utc"][j]-row_clock)<=450:
            return False
    return True


def disjoint(case,others):
    a = case["window"]
    for other in others:
        if case["scan_utc"]!=other["scan_utc"]:
            continue
        b = other["window"]
        if (a["row"]<b["row"]+b["height"] and b["row"]<a["row"]+a["height"]
                and a["col"]<b["col"]+b["width"] and b["col"]<a["col"]+a["width"]):
            return False
    return True


def take_disjoint(pool,quota,others):
    rows = []
    for r in pool:
        if disjoint(r["case"],others+[x["case"] for x in rows]):
            rows.append(r)
        if len(rows)==quota:
            break
    return rows


def choose_cases(points,scenes):
    chosen = []
    for phase,quota in (("night",4),("day",3)):
        candidates = approximate_candidates(points,scenes,phase)
        for day in (f"2026-03-{d:02d}" for d in range(26,32)):
            pool = [r for r in candidates if r["case"]["scan_utc"][:10]==day]
            pool.sort(key=lambda r:(-r["score"],r["case"]["scan_utc"],r["case"]["window"]["row"],
                                    r["case"]["window"]["col"]))
            selected = take_disjoint(pool,quota,chosen)
            if len(selected)<quota:
                raise ValueError(f"Insufficient {phase} FINAL candidates on {day}: {len(pool)}")
            for r in selected:
                c = dict(r["case"],catalog_points=r["catalog_points"],viirs_points=r["viirs_points"],
                         modis_points=r["modis_points"])
                chosen.append(c)
    terra = []
    candidates = approximate_candidates(points,scenes,"night")
    for day in (f"2026-03-{d:02d}" for d in range(26,32)):
        pool = []
        for r in candidates:
            c = r["case"]; t = datetime.fromisoformat(c["scan_utc"])
            if c["scan_utc"][:10]!=day or not 11<=t.hour<16 or r["modis_points"]<1:
                continue
            p = catalog.nearby(points,c)
            terra_points = int(((p["kind"]==3)&p["night"]&(p["confidence"]>=30)).sum())
            if terra_points and approximate_viirs_absent(p,c):
                pool.append(dict(r,terra_points=terra_points))
        pool.sort(key=lambda r:(-r["terra_points"],r["case"]["scan_utc"],r["case"]["window"]["row"],
                                r["case"]["window"]["col"]))
        selected = take_disjoint(pool,2,chosen+terra)
        if len(selected)<2:
            shifted = {}
            originals = [r for r in candidates if r["case"]["scan_utc"][:10]==day
                         and 11<=datetime.fromisoformat(r["case"]["scan_utc"]).hour<16]
            for r in originals:
                for dr,dc in product((-128,-64,64,128),repeat=2):
                    c = dict(r["case"])
                    c["window"] = dict(c["window"],row=c["window"]["row"]+dr,col=c["window"]["col"]+dc)
                    c["core"] = dict(c["core"],row=c["core"]["row"]+dr,col=c["core"]["col"]+dc)
                    if min(c["window"]["row"],c["window"]["col"])<0 or max(
                            c["window"]["row"]+160,c["window"]["col"]+160)>obs.FULL_SIZE:
                        continue
                    c["name"] = cache_key(c["scan_utc"],c["window"])
                    p = catalog.nearby(points,c)
                    n = int(((p["kind"]==3)&p["night"]&(p["confidence"]>=30)).sum())
                    if n and approximate_viirs_absent(p,c):
                        shifted[c["name"]] = dict(r,case=c,terra_points=n)
            pool = list(shifted.values())
            pool.sort(key=lambda r:(-r["terra_points"],r["case"]["scan_utc"],r["case"]["window"]["row"],
                                    r["case"]["window"]["col"]))
            selected = take_disjoint(pool,2,chosen+terra)
        if len(selected)<2:
            raise ValueError(f"Insufficient Terra FINAL candidates on {day}: {len(pool)}")
        for r in selected:
            c = dict(r["case"],role="final_night_modis_terra",terra_points=r["terra_points"],
                     synchronous_viirs_catalog_detections=0,
                     selection_note="无同期 VIIRS 目录检出; approximate nominal-row preregistration only")
            terra.append(c)
    blind = sorted(chosen,key=lambda c:(c["scan_utc"],c["name"]))
    terra = sorted(terra,key=lambda c:(c["scan_utc"],c["name"]))
    if len({c["name"] for c in blind+terra})!=54:
        raise ValueError("Duplicate FINAL window")
    return blind,terra


def prereg_payload(payload):
    return digest(json.dumps(payload,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()).hexdigest()


def verify_preregistration():
    reg = read(REG)
    blind = [c for c in reg["cases"] if c["role"]=="final_blind"]
    terra = [c for c in reg["cases"] if c["role"]=="final_night_modis_terra"]
    payload = {k:reg[k] for k in ("schema","selection","cases","frames")}
    if (len(blind)!=42 or len(terra)!=12 or prereg_payload(payload)!=reg["payload_sha256"]
            or Counter((c["role"],c["phase"],c["scan_utc"][:10]) for c in reg["cases"])!=Counter(
                {**{("final_blind","night",f"2026-03-{d:02d}"):4 for d in range(26,32)},
                 **{("final_blind","day",f"2026-03-{d:02d}"):3 for d in range(26,32)},
                 **{("final_night_modis_terra","night",f"2026-03-{d:02d}"):2 for d in range(26,32)}})):
        raise ValueError("Invalid FINAL preregistration roster or guard")
    return reg


def preregister():
    if REG.exists():
        return verify_preregistration()
    scenes,files = final_inventory()
    points,_ = catalog.local2026()
    blind,terra = choose_cases(points,scenes)
    cases = blind+terra
    frames = {c["name"]:[s.isoformat() for s in six_frames(datetime.fromisoformat(c["scan_utc"]),scenes)]
              for c in cases}
    payload = dict(schema="stage5d-final-preregistration-v1",
                   selection=dict(final_pixels_read_before_lock=False,clock="filename UTC plus nominal 675 s full-disk row sweep",
                                  final_labels="Observed HDF row midpoints only after lock",lookback_seconds=450,
                                  terra_wording="无同期 VIIRS 目录检出",geometry="Existing 160x160 halo/128x128 core grid",
                                  ordering="Catalog support descending, then UTC/row/column; no detector scores",
                                  terra_fallback="If a UTC date lacks two windows, search 16-cell-aligned translations by +/-64 or +/-128 cells",
                                  independence="No rectangle overlap among windows sharing a nominal UTC scan"),
                   cases=cases,frames=frames)
    reg = dict(payload,payload_sha256=prereg_payload(payload),files={k:files[k] for k in sorted({s for v in frames.values() for s in v})})
    data.save_json(REG,reg)
    print("Preregistered",len(cases),"FINAL windows",mf.sha256(REG),flush=True)
    return reg


@contextmanager
def unsealed():
    original = md.check_time
    def checked(t,training=False):
        if "2026-03-26"<=t.date().isoformat()<="2026-03-31" and t.utcoffset()==timedelta(0):
            return
        original(t,training)
    md.check_time = checked
    try:
        yield
    finally:
        md.check_time = original


def finish_sequence(seq,times):
    current,ready,_ = times[4]
    for j,(rows,available,history_ok) in times.items():
        usable = True
        if j<4:
            usable = history_ok and available<=ready
            seq["valid"][j] &= (rows[:,1]<current[:,0])[:,None]
        elif j==5:
            usable = history_ok and available<=ready+900
            seq["valid"][j] &= (current[:,1]<rows[:,0])[:,None]
        seq["frame_ok"][j] = usable
        if not usable:
            seq["valid"][j] = False
            for key in mf.FIELDS:
                seq[key][j] = 0


def final_sequence(c,prior,archive,cache,model,noise):
    w = obs.Window(**c["window"]); shape = (w.height,w.width)
    seq = {key:np.zeros((6,*shape),"f4" if key in ("c07","c13") else "f2") for key in mf.FIELDS}
    seq.update(valid=np.zeros((6,*shape),bool),frame_ok=np.zeros(6,bool))
    times = {}
    for j,stamp in enumerate(six_frames(datetime.fromisoformat(c["scan_utc"]),archive)):
        fields,clocks = mf.frame(c,archive[stamp],cache)
        mf.infer(model,noise,(seq,prior,times),j,fields,clocks)
    finish_sequence(seq,times)
    clocks = {six_frames(datetime.fromisoformat(c["scan_utc"]),archive)[j]:obs.line_midpoints(v[0][:,0],v[0][:,1])
              for j,v in times.items() if j in (3,4,5)}
    return seq,times[4][0],clocks


class FinalReplay(Replay):
    def __init__(self):
        super().__init__()
        self.detector,_,self.heads,self.stage3 = ev.locked()
        self.hole,self.noise = ev.hole.load("cuda")

    def legacy(self,c,raw,archive,cache):
        view = {k:raw[k] for k in ("eligible","edge","temporal")}
        t = datetime.fromisoformat(c["scan_utc"])
        w = obs.Window(**c["window"])
        with h5py.File(archive[t][0].coarse) as h:
            clock,_ = md.clocks(h,archive[t][0],w,2,(13,))
            band = obs.read_band(h,13,w.slices(2),raw_cache=cache)
        bad = ~np.isfinite(clock[:,0])
        band.temperature[bad] = band.radiance[bad] = np.nan
        view.update(temperature=raw["c07"],**{"c13_"+k:getattr(band,k) for k in obs.Band.__annotations__})
        ctx = ev.fhs_context.thermal(archive[t][0],w,(8,13,14),cache)[0]
        ctx["optical"] = np.where(raw["optical_valid"],raw["optical"],np.nan)
        return self.detector.parent.score([(c,view,ctx)])[0]


def replay_group(model,group,cases,archive,points,prereg):
    dest = STORE/(group+".npz")
    if cached(dest,cases,prereg):
        return
    priors = {name:(a,s) for name,a,s in md.backgrounds(cases,archive)}
    rows,dense,natives,inputs = [],[],[],{}
    cache = obs.RegionalDNCache(obs.Window(0,0,obs.FULL_SIZE,obs.FULL_SIZE),1024**3)
    for i,c in enumerate(cases):
        w = obs.Window(**c["window"]); t = datetime.fromisoformat(c["scan_utc"])
        prior,sources = priors[c["name"]]
        seq,rows_clock,adjacent = final_sequence(c,prior,archive,cache,model.hole,model.noise)
        raw = ev.review.observation(c,archive,cache,training=False)
        raw.update(prior)
        native = raw["eligible"]
        seq["native"] = native
        r,col = np.nonzero(native)
        y = catalog.strict_labels(c,archive[t][0],native,rows_clock[:,0],rows_clock[:,1],adjacent,points)
        x = model.matrix(seq,raw)
        plane = model.legacy(c,raw,archive,cache)
        margin = plane[native]-model.detector.parent.cutoffs[c["phase"]]
        values = ev.score(model.detector,model.heads,model.stage3,c["phase"],x,margin,False)
        values.update(model.score(c["phase"],seq,x,margin))
        record = dict(ev.cells(c,i,native,y),**values,utc=obs.line_midpoints(rows_clock[:,0],rows_clock[:,1])[r])
        rows.append(record); dense.append(y); natives.append(native)
        inputs[c["name"]] = dict(background=sources,matrix=digest(x.tobytes()).hexdigest(),
                                 sequence={k:digest(v.tobytes()).hexdigest() for k,v in seq.items()})
        print(group,i+1,len(cases),c["name"],len(x),flush=True)
    for record,y,native in zip(rows,ev.point.isolated(cases,dense),natives,strict=True):
        record["iso"] = y[native]
    save(dest,ev.review.concatenate(rows),dict(cases=cases,inputs=inputs,prereg=prereg))


def replay():
    reg = verify_preregistration()
    prereg = mf.sha256(REG)
    verify()
    groups = {g:[c for c in reg["cases"] if c["role"]==g] for g in ("final_blind","final_night_modis_terra")}
    if all(cached(STORE/(g+".npz"),cases,prereg) for g,cases in groups.items()):
        return
    final,files = final_inventory()
    archive = {**ev.scenes(),**final}
    points,_ = catalog.local2026()
    with unsealed():
        model = FinalReplay()
        for group,cases in groups.items():
            replay_group(model,group,cases,archive,points,prereg)


def subset_spatial(cases,a):
    ids = np.array([i for i,c in enumerate(cases) if c["role"]=="spatial"])
    bounds = np.searchsorted(a["window"],np.arange(len(cases)+1))
    pos = np.concatenate([np.arange(bounds[i],bounds[i+1]) for i in ids])
    lookup = np.full(len(cases),-1); lookup[ids] = np.arange(len(ids))
    out = {k:v[pos] for k,v in a.items()}
    out["window"] = lookup[a["window"][pos]]
    return [cases[i] for i in ids],out


def evaluation_arrays(group,reg,prereg):
    source = {"march2024":"march","spatial2024":"march","native2026":"holdout"}.get(group,group)
    path = STORE/(source+".npz"); meta = read(path.with_suffix(".json"))
    ev.verify(path,meta["archive"])
    if meta["selection"]!=LOCK or (source.startswith("final") and meta.get("prereg")!=prereg):
        raise ValueError(f"Unlocked evaluation cache {source}")
    cases = meta["cases"]
    with np.load(path,allow_pickle=False) as f:
        a = dict(f)
    if group=="spatial2024":
        cases,a = subset_spatial(cases,a)
    return cases,a


def write_csv(path,rows):
    if not rows:
        raise ValueError(f"Empty output {path}")
    for row in rows:
        if any(isinstance(v,float) and not np.isfinite(v) for v in row.values()):
            raise ValueError(f"Non-finite output {path}")
    tmp = path.with_suffix(".part.csv")
    with tmp.open("x",newline="",encoding="utf8") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    tmp.rename(path)


def evaluate():
    reg = verify_preregistration(); prereg = mf.sha256(REG); verify()
    names = ("stage5d_comparison.csv","stage5d_intervals.csv","stage5d_spatial_439.csv",
             "stage5d_multisensor_audit.csv","stage5d_modis_terra_night.csv")
    lock_path = OUT/"evaluation_lock.json"
    if lock_path.exists():
        locked = read(lock_path)
        for name,h in locked["outputs"].items():
            ev.verify(OUT/name,h)
        return locked
    if any((OUT/name).exists() for name in names):
        raise FileExistsError("Partial Stage 5D outputs")
    p24,paths24 = catalog.points2024(); p26,paths26 = catalog.local2026()
    tables = {k:[] for k in ("comparison","intervals","spatial_439","multisensor_audit","modis_terra_night")}
    caches = {}
    for group in ("march2024","spatial2024","native2026","final_blind","final_night_modis_terra"):
        cases,a = evaluation_arrays(group,reg,prereg)
        a.update(catalog.align(cases,a,p26 if group in ("native2026","final_blind","final_night_modis_terra") else p24))
        result = metrics.evaluate(group,cases,a)
        for key in tables:
            tables[key].extend(result[key])
        source = {"march2024":"march","spatial2024":"march","native2026":"holdout"}.get(group,group)
        caches[source] = mf.sha256(STORE/(source+".npz"))
        print("Evaluated",group,len(cases),len(a["window"]),flush=True)
        del a,result
    refs = {r["iso_ref"] for r in tables["spatial_439"]}
    if refs!={439} or len(tables["spatial_439"])!=42:
        raise ValueError(f"Spatial isolated reference mismatch: {refs}")
    for key,name in zip(tables,names):
        write_csv(OUT/name,tables[key])
    outputs = {name:mf.sha256(OUT/name) for name in names}
    drive_files = read(catalog.EXTRA.with_suffix(".json"))["files"]
    local_files = {str(p):mf.sha256(p) for p in paths24+paths26}
    payload = dict(selection=LOCK,preregistration=prereg,caches=caches,
                   cache_receipts={g:mf.sha256(STORE/(g+".json")) for g in caches},
                   drive_cache=mf.sha256(catalog.EXTRA),drive_files=drive_files,local_catalogs=local_files,
                   outputs=outputs,bootstrap=dict(dates="paired UTC-date blocks",draws=10000,seed=19),
                   sources={str(Path(m.__file__)):mf.sha256(Path(m.__file__)) for m in (catalog,metrics,mm)},
                   evaluation_source=mf.sha256(Path(__file__)))
    data.save_json(lock_path,payload)
    return payload


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("preregister","replay","evaluate","all","historical"))
    args = parser.parse_args()
    if args.action=="historical":
        historical(Replay())
    elif args.action=="all":
        preregister(); replay(); evaluate()
    else:
        globals()[args.action]()

