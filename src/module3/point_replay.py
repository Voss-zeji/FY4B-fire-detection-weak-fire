"""Compare full-grid proposals, center detectors and matched SR at native and FHS quotas."""

import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from module1 import shortlist
from module1.compare import budget_threshold
from module1.native_validation import save
from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import (fusion,guided_background,inputs,joint,point_detector as point,point_inputs,point_study as study,
               protocol,report,target_cloud,weak_target)


CANDIDATES = ("native","legacy","full35","full65","point","joint","joint_cubic","ensemble")
NEURAL = (*point.MODES,"joint_cubic","joint_parent","joint_guide")


def folder(root):
    return root.parent/"module3"


def lock_path(root):
    return folder(root)/"point_lock.json"


def bindings(root):
    out = folder(root)
    names = (Path(__file__),Path(point.__file__),Path(study.__file__),Path(point_inputs.__file__),
             Path(fusion.__file__),Path(shortlist.__file__),Path(weak_target.__file__),out/"point_fit.json",
             out/"target_heat_fit.json",out/"target_cloud_fit.json",out/"target_cloud_pairing.json",
             out/"guide_fit.json",root/"native/shortlist_lock.json")
    return {p.name:sha256(p) for p in names}


def checked(root):
    lock = read(lock_path(root))
    if lock["sources"]!=bindings(root) or lock["primary"]!="joint":
        raise ValueError("Different point comparison")
    return lock


class Models:
    """Feature extraction on the eligible halo precedes all subdomain and quota operations."""
    def __init__(self,root):
        self.new = point.load(root)
        self.guide,self.old = weak_target.load(root,"cloud",deployment=True)

    def features(self,heat,band,a,domain,phase,*,transfer=False):
        ids = np.flatnonzero(domain)
        if not len(ids):
            return {}
        x = point.fields(heat,band,a["eligible"],a["temporal"],a["edge"],phase,"cpu")
        guide = guided_background.reconstruct(band,a["temporal"],self.guide)["guided"]
        guide = np.where(np.isfinite(guide),guide,x["parent"][0].numpy())
        planes = point.predict(self.new,joint.stack([x]),torch.as_tensor(guide,dtype=torch.float32)[None,None])
        values = {key:v[0].flat[ids] for key,v in planes.items()}
        observed = dict(a,temperature=heat)
        if transfer and phase=="night":
            prior = target_cloud.paired(observed,band,self.guide,self.old[phase],ids)
        else:
            heads = {k:v for k,v in self.old[phase].items() if k in ("mix","previous")}
            prior = weak_target.evidence(observed,band,self.guide,heads,ids)
        values.update(prior)
        values["heat"] = heat.flat[ids]
        if not all(np.isfinite(v).all() for v in values.values()):
            raise ValueError("Non-finite point score")
        return values


def ranking(b,scores,edge,transfer=False):
    """A fixed reweighting of native vote and complete-domain reciprocal rank, without FHS locations."""
    names = ("native","heat","legacy","full35","full65",*NEURAL,"joint_raw","ensemble")
    if not b.k:
        return {name:b.base for name in (*names,*(("previous",) if transfer else ()))}
    native = np.where(b.pool,b.base,-np.inf)
    result = dict(native=native,heat=scores["heat"],joint_raw=scores["joint"])
    base = weak_target.ranks(scores["mix_parent"],b.k)
    result["full35"] = .65*b.base+.35*base
    result["full65"] = .35*b.base+.65*base
    legacy = np.full(len(b.ids),-np.inf)
    legacy[b.pool] = .65*b.base[b.pool]+.35*weak_target.ranks(scores["previous_guided"][b.pool],b.k)
    result["legacy"] = legacy
    for name in NEURAL:
        result[name] = .35*b.base+.65*weak_target.ranks(scores[name],b.k)
    result["ensemble"] = .5*(result["full65"]+result["joint"])
    if transfer:
        if "robust_cubic" in scores:
            mask,value = weak_target.options(b,edge,scores,"cloud")["edge_cubic"]
            result["previous"] = np.where(mask,value,-np.inf)
        else:
            result["previous"] = native
    return result


def top(b,values):
    keep = np.isfinite(values)
    return shortlist.top(b.ids[keep],values[keep],b.k,b.domain)


def decisions(a,budget,raw,*,transfer=False):
    domain = a["native" if budget=="released" else "common"]
    b = protocol.proposal(a,domain,int(a[budget].sum()))
    ids = np.flatnonzero(a["native"])
    subset = np.searchsorted(ids,b.ids)
    if not np.array_equal(ids[subset],b.ids):
        raise ValueError("Official mask outside observed cells")
    scores = {k:v[subset] for k,v in raw.items()}
    values = ranking(b,scores,a["edge"].flat[b.ids],transfer)
    flags = {name:top(b,score) for name,score in values.items()}
    flags[budget] = a[budget]
    return flags


def records(root,refs,cohort):
    if cohort=="transfer":
        for c,a in point_inputs.roster(root,refs):
            yield dict(c,key="year2026_"+c["stage"]+"_"+c["phase"],region=c["region"] or "registered"),a
    else:
        yield from inputs.roster(root,refs,cohort)


def pick(scans):
    summaries = {}
    for role in ("calibration","development"):
        rows = [v for v in scans.values() if v["stage"]==role]
        if len(rows)!=2:
            raise ValueError("Unexpected seasonal support")
        summaries[role] = {}
        for arm in CANDIDATES:
            total = Counter()
            for row in rows:
                total.update(row["methods"][arm]["counts"])
            summaries[role][arm] = {m:total[m] for m in ("weak_exact","weak_near","background_alerts")}
    def order(row):
        return (row["weak_exact"],row["weak_near"],-row["background_alerts"])
    admitted = [arm for arm in CANDIDATES if all(
        all(x>=y for x,y in zip(order(t[arm]),order(t["native"]),strict=True)) for t in summaries.values())]
    def merit(name):
        return tuple(map(sum,zip(*(order(t[name]) for t in summaries.values()),strict=True)))
    return dict(totals=summaries,admitted=admitted,night=max(admitted,key=merit),day="native")


def freeze(root,refs,*,output=None):
    dest = lock_path(root) if output is None else output
    if dest.exists():
        raise FileExistsError("Comparison already frozen")
    systems = Models(root)
    batches = defaultdict(lambda:defaultdict(list))
    background = defaultdict(list)
    allowance = Counter()
    for c,a in records(root,refs,"season"):
        if c["stage"]=="train":
            continue
        phase = c["phase"]
        raw = systems.features(a["temperature"],inputs.restore(a,"c13_"),a,a["native"],phase)
        flags = decisions(a,"released",raw)
        row = study.score_batch(c,a,"released",flags)
        batches[c["key"],"released"][c["scan_utc"]].append(row)
        if c["stage"]=="calibration" and raw:
            bg = a["background"][a["native"]]
            background[phase].append(raw["joint"][bg])
            allowance[phase] += int((a["background"]&flags["native"]).sum())
    panels = study.align(root,"season",batches)
    rule = pick(panels["season_night"]["released"])
    cutoff = {p:budget_threshold(np.concatenate(values),allowance[p]) for p,values in background.items()}
    print("Selected:",rule,"Cutoffs:",cutoff,flush=True)
    save(dest,dict(primary="joint",sources=bindings(root),rule=rule,cutoff=cutoff,
         calibration_background=allowance,arms=study.ARMS,scope="Previously observed dates. Full65 identified "
         "retrospectively. Research route uses the two seasonal constraints, retaining all native day positions."))


def threshold_row(c,a,raw,cutoff,native):
    valid = a["native"]
    flags = np.zeros_like(valid)
    if len(raw):
        flags[valid] = raw["joint"]>cutoff
    weak = valid & a["positive"] & a["weak"]
    result = Counter(cores=1,eligible=int(valid.sum()),weak=int(weak.sum()),
                     background=int((valid&a["background"]).sum()),zero_weak=0 if native.any() else int(weak.sum()))
    for name,f in (("native",native),("threshold",flags)):
        for metric,mask in (("alerts",f),("weak_exact",f&weak),("background_alerts",f&a["background"]),
                            ("edge_weak_exact",f&weak&a["edge"])):
            result[name+"_"+metric] = int(mask.sum())
    result["recovered_at_zero"] = 0 if native.any() else int((flags&weak).sum())
    return result


def build(root,refs,cohort,systems,lock):
    groups = defaultdict(lambda:defaultdict(list))
    audit = defaultdict(Counter)
    for i,(c,a) in enumerate(records(root,refs,cohort),1):
        key,phase,t = c["key"],c["phase"],c["scan_utc"]
        transfer = cohort=="transfer"
        raw = systems.features(a["temperature"],inputs.restore(a,"c13_"),a,a["native"],phase,transfer=transfer)
        for budget in (("released",) if transfer else ("released","fhs")):
            flags = decisions(a,budget,raw,transfer=transfer)
            flags["selected"] = flags[lock["rule"][phase]]
            if budget=="released":
                audit[key,c["stage"],t[:10]].update(threshold_row(c,a,raw,lock["cutoff"][phase],flags["native"]))
            groups[key,budget][t].append(study.score_batch(c,a,budget,flags))
        if i%50==0:
            print(cohort,i,flush=True)
    if i!={"season":80,"march":312,"transfer":105}[cohort]:
        raise ValueError("Incomplete registered cohort")
    panels = study.align(root,cohort,groups)
    if cohort=="season" and pick(panels["season_night"]["released"])!=lock["rule"]:
        raise ValueError("Unreproducible selection")
    if cohort!="transfer":
        original = read(folder(root)/"data/strength_{}.json".format(cohort))
        if original["lock"]!=sha256(folder(root)/"weak_strength_lock.json"):
            raise ValueError("Different historical sensitivity test")
        for key,budgets in panels.items():
            for b,scans in budgets.items():
                for t,row in scans.items():
                    if row["methods"]["legacy"]["alarms"]!=original["panels"][key][b][t]["boost_guided"]["alarms"]:
                        raise ValueError(f"Legacy positions differ in {key} at {t}")
    threshold = [dict(panel=key,stage=stage,date=day,**v) for (key,stage,day),v in sorted(audit.items())]
    return dict(lock=sha256(lock_path(root)),independent=False,panels=panels,threshold=threshold)


def install(src,dest):
    if dest.exists():
        if sha256(src)!=sha256(dest):
            raise ValueError(f"Changed result: {dest.name}")
    else:
        src.rename(dest)


def run(root,refs,cohorts):
    lock = checked(root)
    models = Models(root)
    data = folder(root)/"data"
    for cohort in cohorts:
        payload = build(root,refs,cohort,models,lock)
        with TemporaryDirectory(dir=data) as temp:
            file = Path(temp)/f"point_{cohort}.json"
            file.write_text(json.dumps(payload,separators=(",",":"),allow_nan=False),encoding="utf8")
            install(file,data/file.name)
            print(cohort,sha256(data/file.name),flush=True)


def summarize(root):
    out = folder(root)
    lock = checked(root)
    panels,cutoffs,files = {},[],{}
    for cohort in ("season","march","transfer"):
        p = out/"data"/f"point_{cohort}.json"
        part = read(p)
        if part["lock"]!=sha256(lock_path(root)) or part["independent"] is not False:
            raise ValueError("Unpaired results")
        files[p.name] = sha256(p)
        panels.update(part["panels"])
        cutoffs.extend(part["threshold"])
    rows = study.tables(panels)
    rows["threshold"] = cutoffs
    with TemporaryDirectory(dir=out/"data") as tmp:
        folder_ = Path(tmp)
        hashes = {k:report.write(folder_,"point_"+k,v) for k,v in rows.items()}
        save(folder_/"point_summary.json",dict(lock=sha256(lock_path(root)),rule=lock["rule"],independent=False,
             data=files,tables=hashes,scope="Fixed core K and per-phase threshold are distinct experiments."))
        for p in folder_.iterdir():
            install(p,out/p.name)
    print({name:len(values) for name,values in rows.items()})


class Detector:
    """Native-grid inference without reference masks, fire labels or official locations."""
    family = "point"
    def __init__(self,root,mode):
        self.base = protocol.checked(root)
        self.spec = checked(root)
        self.lock = sha256(lock_path(root))
        self.mode = mode
        self.threshold = mode=="threshold"
        self.systems = Models(root)
        if mode not in (*study.ARMS,"threshold","native") or mode=="previous":
            raise ValueError("Unknown point-detection option")

    def select(self,raw,a,maps,domain,k,phase,stats):
        name = self.spec["rule"][phase] if self.mode=="selected" else self.mode
        b = fusion.budget(maps,domain,k)
        native,plane,stats["pool"] = fusion.selection(b,{},"native",0.)
        stats.update(point_lock=self.lock,branch=name)
        if name=="native" or (not k and not self.threshold):
            return native,plane,native
        scores = self.systems.features(raw.c07.temperature,raw.c13,a,domain,phase)
        if self.threshold:
            stats["cutoff"] = self.spec["cutoff"][phase]
            plane.flat[np.flatnonzero(domain)] = scores["joint"]
            stats["pool"] = int(domain.sum())
            return domain & (plane>stats["cutoff"]),plane,native
        values = ranking(b,scores,a["edge"].flat[b.ids])[name]
        plane.flat[b.ids] = values
        stats["pool"] = int(np.isfinite(values).sum())
        return top(b,values),plane,native


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root","refs"):
        cli.add_argument("--"+name,type=Path,required=True)
    cli.add_argument("--action",choices=("freeze","season","march","transfer","summary","replay"),required=True)
    args = cli.parse_args()
    point.configure("cpu")
    if args.action=="freeze":
        freeze(args.root,args.refs)
    elif args.action=="summary":
        summarize(args.root)
    elif args.action=="replay":
        run(args.root,args.refs,("season","march","transfer"))
        summarize(args.root)
    else:
        run(args.root,args.refs,(args.action,))
