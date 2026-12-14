"""Freeze each weak-only study before retrospective scoring. Shared scoring and real-scene adapter."""

import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from module1 import consensus, shortlist
from module1.native_validation import save
from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import (dense_evaluation, evaluation, fusion, inputs, position, protocol, target_metrics,
               weak_fire as weak, weak_guard, weak_target as target)


PRIMARY = {"heat":"mix_guided","cloud":"edge_guided"}
CHOICES = {"heat":("native","context_guided","mix_parent","mix_cubic","mix_guided","blend","sensitive"),
           "cloud":("native","edge_parent","edge_cubic","edge_guided","edge_blend","edge_sensitive","robust_guided")}


def path(root,stage):
    return weak.folder(root)/f"target_{stage}_lock.json"


def cache(root,stage,cohort):
    return weak.folder(root)/"data"/f"target_{stage}_{cohort}.json"


def sources(root,stage):
    files = [Path(__file__),Path(target.__file__),Path(target_metrics.__file__),Path(evaluation.__file__),
             Path(position.__file__),Path(shortlist.__file__),Path(dense_evaluation.__file__),
             target.fit_path(root,"heat"),weak_guard.path(root),root/"native/shortlist_lock.json"]
    if stage=="cloud":
        files.extend([path(root,"heat"),target.fit_path(root,"cloud")])
    return {f.name:sha256(f) for f in files}


def checked(root,stage):
    weak_guard.checked(root)
    lock = read(path(root,stage))
    if (lock["sources"]!=sources(root,stage) or lock["stage"]!=stage or lock["primary"]!=PRIMARY[stage]
            or lock["methods"]!=target.methods(stage)):
        raise ValueError("Weak-target experiment changed")
    return lock


def decision_maps(b,a,raw,ids,stage):
    subset = np.searchsorted(ids,b.ids)
    if not np.array_equal(ids[subset],b.ids):
        raise ValueError("Inconsistent evaluation and observation support")
    scores = {key:v[subset] for key,v in raw.items()}
    return target.options(b,a["edge"].flat[b.ids],scores,stage)


def observations(c,a,guide,models):
    ids = np.flatnonzero(a["native"])
    return ids,target.evidence(a,inputs.restore(a,"c13_"),guide,models[c["phase"]],ids)


def measure(c,a,ids,raw,stage,budget):
    domain = a["native" if budget=="released" else "common"]
    b = protocol.proposal(a,domain,int(a[budget].sum()))
    options = decision_maps(b,a,raw,ids,stage)
    flags = {key:target.select(b,op)[0] for key,op in options.items()}
    flags[budget] = a[budget]
    if any(flag.sum()!=b.k for flag in flags.values()):
        raise ValueError("Unequal per-core quota")
    # Truth is used only after all selections, including the external-proposal admission decision.
    row = dense_evaluation.measure(c,a,budget,None,domain,b.ids[b.pool],flags)
    for name,(mask,plane) in options.items():
        candidates = b.ids[mask]
        hit = int(a["weak"].flat[candidates].sum())
        row["methods"][name]["counts"].update(candidate_count=len(candidates),candidate_weak=hit,
                                                candidate_upper=min(hit,b.k))
    return row


def panels(root,refs,stage,cohort,*,choosing=False):
    if choosing and cohort!="season":
        raise ValueError("No retrospective selection")
    out = weak.folder(root)
    data = out/"data"
    guide,models = target.load(root,stage)
    old,labels = weak_guard.original(root,cohort)
    pos = data/("positions.json" if cohort=="march" else "seasonal_positions.json")
    expected = protocol.checked(root)["positions"] if cohort=="march" else read(out/"c13_fit.json")["positions"]
    if sha256(pos)!=expected:
        raise ValueError("Different positions")
    positions = read(pos)["panels"]
    groups = defaultdict(lambda:defaultdict(list))
    for i,(c,a) in enumerate(inputs.roster(root,refs,cohort),1):
        if choosing and (c["stage"]=="train" or c["phase"]!="night"):
            continue
        ids,raw = observations(c,a,guide,models)
        for budget in (("released",) if choosing else ("released","fhs")):
            row = measure(c,a,ids,raw,stage,budget)
            groups[c["key"],budget][c["scan_utc"]].append(row)
        if i%80==0:
            print(stage,cohort,i,flush=True)
    result = {}
    for (key,budget),rows in groups.items():
        scans = {}
        if not choosing and set(rows)!=set(old[key][budget]):
            raise ValueError("Incomplete scan coverage")
        for stamp,batch in rows.items():
            coords = positions[key][stamp] if key.endswith("_day") else None
            row = target_metrics.scan(batch,labels[key][stamp],coords)
            prior = old[key][budget][stamp]
            if any(row[k]!=prior[k] for k in ("weak","positive","modis","stage")):
                raise ValueError("Different reference cells")
            for current,control in (("native","native"),("boost","strong"),(budget,budget)):
                if row["methods"][current]["alarms"]!=prior["methods"][control]["alarms"]:
                    raise ValueError(f"Different {control} baseline at {key} {stamp}")
            scans[stamp] = row
        result.setdefault(key,{})[budget] = scans
    return result


def choose(scans,stage):
    totals = {}
    for part in ("calibration","development"):
        batch = [r for r in scans.values() if r["stage"]==part]
        if len(batch)!=2 or sum(r["methods"]["native"]["counts"]["cores"] for r in batch)!=8:
            raise ValueError("Incomplete seasonal selection")
        totals[part] = {}
        for arm in CHOICES[stage]:
            t = Counter()
            for row in batch:
                t.update(row["methods"][arm]["counts"])
            totals[part][arm] = {m:t[m] for m in ("weak_exact","weak_near","background_alerts",
                                                   "faint_exact","low_exact","edge_weak_exact")}
    def merit(t):
        return t["weak_exact"],t["weak_near"],-t["background_alerts"]
    def accepted(arm):
        return all(all(x>=y for x,y in zip(merit(t[arm]),merit(t["native"]),strict=True))
                   for t in totals.values())
    keep = [arm for arm in CHOICES[stage] if accepted(arm)]
    def overall(arm):
        return tuple(map(sum,zip(*(merit(t[arm]) for t in totals.values()),strict=True)))
    return dict(day="native",night=max(keep,key=overall),admitted=keep,totals=totals)


def freeze(root,refs,stage):
    dest = path(root,stage)
    if dest.exists():
        raise FileExistsError(dest)
    if stage=="cloud":
        checked(root,"heat")
    results = panels(root,refs,stage,"season",choosing=True)
    rule = choose(results["season_night"]["released"],stage)
    print("Chosen",rule["night"],rule["admitted"])
    save(dest,dict(stage=stage,primary=PRIMARY[stage],sources=sources(root,stage),methods=target.methods(stage),
                   policy=rule,scope="Only sub-10 MW positives. Native day route. Retrospective March, no acceptance."))


def replay(root,refs,stage,cohort):
    checked(root,stage)
    output = cache(root,stage,cohort)
    rows = panels(root,refs,stage,cohort)
    if stage=="cloud":
        prev = load(root,"heat",cohort)
        for key,groups in rows.items():
            for budget,scans in groups.items():
                for stamp,row in scans.items():
                    for name,control in prev[key][budget][stamp]["methods"].items():
                        if row["methods"][name]["alarms"]!=control["alarms"]:
                            raise ValueError("Round-one decisions changed in cloud comparison")
    obj = dict(lock=sha256(path(root,stage)),old=sha256(output.parent/f"weak_{cohort}.json"),
               independent=False,panels=rows)
    with TemporaryDirectory(dir=output.parent) as tmp:
        f = Path(tmp)/output.name
        f.write_text(json.dumps(obj,separators=(",",":"),allow_nan=False),encoding="utf8")
        if output.exists():
            if sha256(f)!=sha256(output):
                raise ValueError("Different retrospective output")
        else:
            f.rename(output)
    print(output.name,sha256(output),flush=True)


def load(root,stage,cohort):
    checked(root,stage)
    file = cache(root,stage,cohort)
    obj = read(file)
    if (obj["lock"]!=sha256(path(root,stage)) or obj["independent"] is not False
            or obj["old"]!=sha256(file.parent/f"weak_{cohort}.json")):
        raise ValueError("Unregistered weak-target output")
    return obj["panels"]


class Detector:
    """Observation-only option in the existing fire-2km CLI. No access to reference data."""
    location = None

    def __init__(self,root,mode):
        self.stage = "heat" if mode in ("heat","heat_selected") else "cloud"
        lock = checked(root,self.stage)
        self.base = protocol.checked(root)
        if mode in ("heat_selected","selected"):
            self.routes = {p:lock["policy"][p] for p in ("day","night")}
        elif mode in ("heat","cloud"):
            self.routes = dict(day="native",night=lock["primary"])
        elif mode in lock["methods"]:
            self.routes = dict(day=mode,night=mode)
        else:
            raise ValueError("Unknown target route")
        self.mode = "target_"+mode
        self.lock = sha256(path(root,self.stage))
        self.guide,self.models = target.load(root,self.stage,deployment=True)

    def select(self,raw,a,maps,domain,k,phase,win,stats):
        b = fusion.budget(maps,domain,k)
        arm = self.routes[phase]
        stats.update(target_lock=self.lock,active_branch=arm,round=self.stage)
        if arm=="native" or not k:
            active,plane,stats["pool"] = fusion.selection(b,{},"native",0.)
        else:
            view = dict(a,temperature=raw.c07.temperature)
            scores = target.evidence(view,raw.c13,self.guide,self.models[phase],b.ids)
            opts = target.options(b,view["edge"].flat[b.ids],scores,self.stage)
            active,plane = target.select(b,opts[arm])
            stats["pool"] = int(opts[arm][0].sum())
        return active,plane,{}


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root","refs"):
        cli.add_argument("--"+key,type=Path,required=True)
    cli.add_argument("--round",dest="stage",choices=tuple(PRIMARY),required=True)
    cli.add_argument("--replay",choices=("season","march","both"))
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.replay:
        for cohort in (("season","march") if args.replay=="both" else (args.replay,)):
            replay(args.root,args.refs,args.stage,cohort)
    else:
        freeze(args.root,args.refs,args.stage)
