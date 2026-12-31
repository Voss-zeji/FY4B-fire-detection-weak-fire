"""Retrospective operating-point sensitivity with no FHS positions or reference inputs at inference."""

import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from module1.native_validation import save
from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import (fusion,inputs,point_replay as base,point_study as study,protocol,report,
               target_cloud,target_metrics,weak_target)


ROUTES = ("phase","adaptive","bounded","protected","sparse")


def path(root):
    return base.folder(root)/"point_policy_lock.json"


def freeze(root,refs):
    base.checked(root)
    counts = []
    for c,a in inputs.roster(root,refs,"season"):
        if c["stage"]=="train" and c["phase"]=="night" and a["fhs"].any():
            counts.append(int(a["fhs"].sum()))
    if not counts:
        raise ValueError("No training support")
    save(path(root),dict(source=sha256(Path(__file__)),parent=sha256(base.lock_path(root)),routes=ROUTES,
                         low_k=int(np.median(counts)),training_counts=counts,
                         scope="Exploratory response to observed 2024 operating-point differences. "
                         "Only the training median is used as a fixed constant. No claim of independent validation."))


def checked(root):
    base.checked(root)
    spec = read(path(root))
    if (spec["source"]!=sha256(Path(__file__)) or spec["parent"]!=sha256(base.lock_path(root))
            or spec["routes"]!=list(ROUTES) or spec["low_k"]!=int(np.median(spec["training_counts"]))):
        raise ValueError("Operating policy changed")
    return spec


def bounded_swap(native,proposal,score):
    """Only exchange separate pairs of adjacent cells, keeping all unchanged decisions."""
    if native.shape!=proposal.shape or native.sum()!=proposal.sum():
        raise ValueError("Equal size and quota required")
    selected = native.copy()
    incoming = np.flatnonzero(proposal & ~native)
    outgoing = np.flatnonzero(native & ~proposal)
    # Prefer the highest proposed score, then the lowest incumbent score among its neighbors.
    outgoing = outgoing[np.argsort(score.flat[outgoing],kind="stable")]
    for i in incoming[np.argsort(-score.flat[incoming],kind="stable")]:
        y,x = divmod(i,native.shape[1])
        yy,xx = divmod(outgoing,native.shape[1])
        pair = np.flatnonzero((abs(y-yy)<=1)&(abs(x-xx)<=1))
        if len(pair):
            j = pair[0]
            selected.flat[outgoing[j]] = False
            selected.flat[i] = True
            outgoing = np.delete(outgoing,j)
    return selected


def branch(mode,phase,k,cutoff):
    if mode not in ROUTES:
        raise ValueError("Unknown policy")
    if phase=="day":
        if mode=="bounded":
            return "near35"
        return "full35" if mode in ("phase","adaptive") else "native"
    if mode=="phase" or k<=cutoff:
        return "full65"
    return "previous" if mode=="sparse" else "legacy"


def branches(b,phase,edge,scores):
    native,plane,_ = fusion.selection(b,{},"native",0.)
    result = dict(native=(native,plane))
    if not b.k:
        return dict.fromkeys(("native","previous","near35","full35","full65","legacy"),result["native"])
    def add(name,values):
        field = np.full(b.domain.shape,-np.inf)
        field.flat[b.ids] = values
        result[name] = base.top(b,values),field
    rank = weak_target.ranks(scores["mix_parent"],b.k)
    add("full35",.65*b.base+.35*rank)
    add("full65",.35*b.base+.65*rank)
    if phase=="day":
        proposal,field = result["full35"]
        result["near35"] = bounded_swap(native,proposal,field),field
        result["previous"] = result["native"]
    else:
        legacy = np.full(len(b.ids),-np.inf)
        legacy[b.pool] = .65*b.base[b.pool]+.35*weak_target.ranks(scores["previous_guided"][b.pool],b.k)
        add("legacy",legacy)
        mask,z = weak_target.options(b,edge,scores,"cloud")["edge_cubic"]
        add("previous",np.where(mask,z,-np.inf))
    return result


class Detector:
    family = "point"
    threshold = False

    def __init__(self,root,mode):
        if mode not in ROUTES:
            raise ValueError("Unknown point policy")
        self.mode = mode
        self.base = protocol.checked(root)
        self.cutoff = checked(root)["low_k"]
        self.lock = sha256(path(root))
        self.guide,self.models = weak_target.load(root,"cloud",deployment=True)

    def features(self,view,band,phase,ids):
        if not len(ids):
            return {}
        if phase=="day":
            return weak_target.evidence(view,band,self.guide,{"mix":self.models[phase]["mix"]},ids)
        return target_cloud.paired(view,band,self.guide,self.models[phase],ids)

    def select(self,raw,a,maps,domain,k,phase,stats):
        b = fusion.budget(maps,domain,k)
        arm = branch(self.mode,phase,k,self.cutoff)
        stats.update(point_lock=self.lock,branch=arm,pool=len(b.ids),sparse_limit=self.cutoff)
        if not k or arm=="native":
            native,values,stats["pool"] = fusion.selection(b,{},"native",0.)
            return native,values,native
        scores = self.features(dict(a,temperature=raw.c07.temperature),raw.c13,phase,b.ids)
        opts = branches(b,phase,a["edge"].flat[b.ids],scores)
        active,field = opts[arm]
        stats["pool"] = int(np.isfinite(field).sum())
        return active,field,opts["native"][0]


def replay(root,refs,cohort):
    detector = Detector(root,"protected")
    batches = defaultdict(lambda:defaultdict(list))
    for i,(c,a) in enumerate(base.records(root,refs,cohort),1):
        phase = c["phase"]
        ids = np.flatnonzero(a["native"])
        scores = detector.features(a,inputs.restore(a,"c13_"),phase,ids) if (
            a["released"].any() or ("fhs" in a and a["fhs"].any())) else {}
        for budget in (("released",) if cohort=="transfer" else ("released","fhs")):
            domain = a["native" if budget=="released" else "common"]
            b = protocol.proposal(a,domain,int(a[budget].sum()))
            ix = np.searchsorted(ids,b.ids)
            if not np.array_equal(ids[ix],b.ids):
                raise ValueError("Coverage changed")
            opts = branches(b,phase,a["edge"].flat[b.ids],{k:v[ix] for k,v in scores.items()})
            flags = {arm:opts[arm][0] for arm in ("native","previous","full35","full65")}
            flags.update({m:opts[branch(m,phase,b.k,detector.cutoff)][0] for m in ROUTES})
            flags[budget] = a[budget]
            row = study.score_batch(c,a,budget,flags)
            batches[c["key"],budget][c["scan_utc"]].append(row)
        if i%80==0:
            print("policy",cohort,i,flush=True)
    result = study.align(root,cohort,batches)
    return dict(independent=False,lock=detector.lock,panels=result)


def store(root,refs,cohort):
    payload = replay(root,refs,cohort)
    data = base.folder(root)/"data"
    with TemporaryDirectory(dir=data) as tmp:
        f = Path(tmp)/f"policy_{cohort}.json"
        f.write_text(json.dumps(payload,allow_nan=False,separators=(",",":")),encoding="utf8")
        base.install(f,data/f.name)
    print(cohort,sha256(data/f.name),flush=True)


def panels(root):
    checked(root)
    grouped = {}
    data = base.folder(root)/"data"
    for name in ("season","march","transfer"):
        source = read(data/f"policy_{name}.json")
        prior = read(data/f"point_{name}.json")
        if (source["lock"]!=sha256(path(root)) or prior["lock"]!=sha256(base.lock_path(root))
                or source["independent"] or prior["independent"]):
            raise ValueError("Policy and point test are not matched")
        for key,groups in source["panels"].items():
            for budget,scans in groups.items():
                for t,row in scans.items():
                    old = prior["panels"][key][budget][t]
                    if any(row[k]!=old[k] for k in row if k!="methods"):
                        raise ValueError("Different scan support")
                    for arm in ("native","previous","full35","full65",budget):
                        if row["methods"][arm]["alarms"]!=old["methods"][arm]["alarms"]:
                            raise ValueError("Different decision for "+arm)
        grouped.update(source["panels"])
    return grouped


def results(root):
    out = base.folder(root)
    all_panels = panels(root)
    tables = defaultdict(list)
    for (panel,budget,stage),scans in sorted(study._groups(all_panels).items()):
        tag = dict(panel=panel,budget=budget,stage=stage)
        dates = sorted({q[0] for q in scans})
        arms = ("native",budget,"previous","full35","full65",*ROUTES)
        seq = {a:[Counter() for _ in dates] for a in arms}
        for (date,_,_),row in scans.items():
            for a in arms:
                seq[a][dates.index(date)].update(row["methods"][a]["counts"])
        fields = set.intersection(*(set(v["methods"]["native"]["counts"]) for v in scans.values()))
        factors = {m:d for m,d in target_metrics.FACTORS.items() if m in fields and d in fields}
        draws = report.weights(len(dates))
        for a in arms:
            u = Counter()
            for day,ct in zip(dates,seq[a],strict=True):
                u.update(ct)
                if stage in ("combined","retrospective"):
                    tables["daily"].append(dict(**tag,date=day,arm=a,**{m:ct[m] for m in
                        ("alerts","weak_reference","weak_exact","weak_near","background_alerts","exact")}))
            keep = {k:u[k] for k in study.COUNTS if k in fields}
            tables["counts"].append(dict(**tag,arm=a,days=len(dates),**keep))
        if stage=="train":
            continue
        for a in ROUTES:
            for control in (("native","previous","fhs") if budget=="fhs" else ("native","previous")):
                eff = report.effect({a:1,control:-1},seq,draws,factors=factors,leave_one_out=True)
                changed = report.turnover(scans,a,control)
                tables["effects"].append(dict(**tag,arm=a,control=control,**changed,**eff))
        if panel.endswith("_day") and stage=="retrospective":
            rows = {stamp:dict(v,methods={a:dict(m,km=m["weak_km"]) for a,m in v["methods"].items()})
                    for (_,_,stamp),v in scans.items()}
            designs = {a:("native",a) for a in ("adaptive","bounded","protected")}
            tables["locations"].extend(report.locations(panel,budget,rows,dates,draws,designs=designs))
    with TemporaryDirectory(dir=out/"data") as tmp:
        files = {k:report.write(Path(tmp),"policy_"+k,rows) for k,rows in tables.items()}
        save(Path(tmp)/"policy_summary.json",dict(independent=False,policy=sha256(path(root)),tables=files,
             data={c:sha256(out/"data"/f"policy_{c}.json") for c in ("season","march","transfer")}))
        for f in Path(tmp).iterdir():
            base.install(f,out/f.name)
    print({k:len(v) for k,v in tables.items()})


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root","refs"):
        cli.add_argument("--"+name,type=Path,required=True)
    cli.add_argument("--action",choices=("freeze","season","march","transfer","replay","summary"),required=True)
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.action=="freeze":
        freeze(args.root,args.refs)
    elif args.action=="summary":
        results(args.root)
    elif args.action=="replay":
        for cohort in ("season","march","transfer"):
            store(args.root,args.refs,cohort)
        results(args.root)
    else:
        store(args.root,args.refs,args.action)
