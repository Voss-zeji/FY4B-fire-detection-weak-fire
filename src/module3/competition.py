"""Exploratory rank repair: monotone evidence, within-core pairs and a bounded C13 tie-breaker."""

import argparse
from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter,uniform_filter
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

from module1.native_validation import save
from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import evaluation, task_rank, task_replay, task_study


NAMES = ("anchor","location","sequence","previous","current","joint",
         "contrast","thermal","rise","duration","adjacent","density")
STRENGTH = .06


def cues(b,e,valid):
    """Higher ranks always support the candidate. Missing history gives no positive boost."""
    def fractional(v):
        return b.k/(b.k+rankdata(-v,method="average"))
    votes = e.x[:,:6]
    image = np.zeros_like(valid,dtype=float)
    image.flat[b.ids] = b.base
    ring = np.ones((3,3),bool)
    ring[1,1]=False
    adjacent = maximum_filter(image,footprint=ring,mode="constant").flat[e.ids]
    density = (uniform_filter(image,5,mode="constant").flat[e.ids]*25-e.native)/24
    # Snapshot local contrast, capped historical persistence and onset in task_rank.observe.
    contrast = e.x[:,8]+e.x[:,9]
    seen = e.x[:,-1]>0
    rise = np.maximum(e.x[:,-3],0.)*seen
    duration = np.maximum(e.x[:,-4],0.)*e.x[:,-2]*seen
    return np.column_stack((votes,fractional(contrast),fractional(e.thermal),
                            rise,duration,adjacent,density))


def constrained(x,w):
    """Regularized weighted logistic comparisons with nonnegative coefficients."""
    w = w/w.sum()
    def loss(beta):
        d = x@beta
        return (float(w@np.logaddexp(0.,-d)+.01*(beta@beta)),
                -x.T@(w*expit(-d))+.02*beta)
    result = minimize(loss,np.zeros(x.shape[1]),jac=True,bounds=[(0,None)]*x.shape[1],
                      method="L-BFGS-B",options={"ftol":1e-12,"gtol":1e-8})
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError("Could not fit monotone evidence")
    if not result.x.sum():
        return np.r_[np.ones(6)/6,np.zeros(x.shape[1]-6)].tolist()
    return (result.x/result.x.sum()).tolist()


def fit(rows,phase):
    x,w,faint = map(np.concatenate,zip(*rows))
    result = {}
    for name in ("positive","uniform","no_history","no_space"):
        data = x.copy()
        if name=="no_history":
            data[:,7:10]=0.
        if name=="no_space":
            data[:,10:]=0.
        weight = w*np.where(faint & (phase=="night") & (name!="uniform"),3.,1.)
        result[name] = constrained(data,weight)
    return result


def variants(b,e,x,models):
    """Twenty to fifty percent bounded blending. The original six directions stay positive."""
    changes = {k:x@np.asarray(v)-e.native for k,v in models.items()}
    local = x[:,10:].mean(1)
    changes["spatial"] = local-e.native
    changes["agreement"] = np.exp(np.log(x[:,:6]).mean(1))-e.native
    return changes


def correction(e,band):
    # Suppress rather than amplify uncertain fine-scale background changes near strong gradients.
    return STRENGTH*e.gate*e.delta[band]


def experiments(e,changes,selected):
    shift = .35*changes["positive"]
    result = {"native":e.native,"mono":e.native+shift}
    for head in ("uniform","no_history","no_space","spatial","agreement"):
        result["mono_"+head] = e.native+.35*changes[head]
    for channel in task_rank.LEVELS:
        field = correction(e,channel)
        result["light_"+channel] = e.native+field
        result["mono_"+channel] = e.native+shift+field
    score = e.native+selected["mix"]*changes[selected["head"]]
    result["safe_ranking"] = score
    for name,band in (("safe","task"),("safe_frozen","frozen"),("safe_cubic","cubic")):
        result[name] = score+selected["use_c13"]*correction(e,band)
    return result


def choices():
    return [dict(head=h,mix=m,use_c13=add) for h in ("positive","agreement","spatial")
            for m in ((0.,.2,.5) if h=="positive" else (.2,.5)) for add in (False,True)]


def metrics(scans,phase):
    result = {}
    for i in range(len(choices())):
        key = str(i)
        items = [r["methods"][key] for r in scans.values()]
        counts = {k:sum(r["counts"][k] for r in items)
                  for k in ("alerts","exact","one_cell","weak_exact","background_alerts")}
        if phase=="day":
            shifts = []
            for record in scans.values():
                reference = record["methods"]["0"]["km"]
                trial = record["methods"][key]["km"]
                shifts.extend(trial[j]-reference[j] for j in sorted(trial.keys() & reference.keys()))
            counts.update(common=len(shifts),mean_change_km=float(np.mean(shifts)) if shifts else None)
        result[key] = counts
    return result


def choose(cal,dev,phase):
    def eligible(group,key):
        v,base = group[key],group["0"]
        return (v["one_cell"]>=base["one_cell"] and v["background_alerts"]<=base["background_alerts"]
                and v["exact"]>=base["exact"] and (phase!="night" or v["weak_exact"]>=base["weak_exact"]))
    keep = [k for k in dev if eligible(cal,k) and eligible(dev,k)]
    if phase=="day":
        keep = [k for k in keep if k=="0" or (dev[k]["mean_change_km"] is not None and dev[k]["mean_change_km"]<=0)]
    def merit(k):
        v = dev[k]
        return v["weak_exact"] if phase=="night" else v["exact"],v["exact"],-v["background_alerts"],v["one_cell"]
    return choices()[int(max(keep,key=merit))],keep


def file(root):
    return root.parent/"module3/competition_lock.json"


def check(root):
    task_study.checked(root)
    spec = read(file(root))
    if spec["source"]!=sha256(Path(__file__)) or spec["parent"]!=sha256(task_study.path(root)):
        raise ValueError("Changed competition policy")
    return spec


def freeze(root,refs):
    if file(root).exists():
        raise FileExistsError(file(root))
    first = task_study.checked(root)
    pts = file(root).parent/"data/seasonal_positions.json"
    if read(file(root).parent/"c13_fit.json")["positions"]!=sha256(pts):
        raise ValueError("Training positions changed")
    phases = {}
    pairs,checkpoints = defaultdict(list),[]
    for c,a,_,temps in task_replay.cases(root,refs,"season"):
        if first["dates"][c["scan_utc"][:10]]!=c["stage"]:
            raise ValueError("Different date roles")
        b,e = task_study.candidates(a,temps,"released")
        x = cues(b,e,a["eligible"])
        if c["stage"]=="train":
            row = task_rank.comparisons(replace(e,x=x),a)
            if row is not None:
                pairs[c["phase"]].append(row)
        else:
            checkpoints.append((c,a,temps,b,e,x))
    for phase in ("day","night"):
        models = fit(pairs[phase],phase)
        groups = defaultdict(lambda:defaultdict(list))
        for c,a,temps,b,e,x in checkpoints:
            if c["phase"]!=phase:
                continue
            changes = variants(b,e,x,models)
            grid = {str(i):e.native+p["mix"]*changes[p["head"]]+p["use_c13"]*correction(e,"task")
                    for i,p in enumerate(choices())}
            r = evaluation.score_core(c,a,None,task_study.support(a,temps),"released",None,ranked=grid)
            groups[c["stage"]][c["scan_utc"]].append(r)
        spec = dict(models=models)
        for role,rows in groups.items():
            positions = read(pts)["panels"]["season_day"] if phase=="day" else {}
            spec[role] = metrics(task_study.align(rows,positions),phase)
        spec["selected"],spec["admitted"] = choose(spec["calibration"],spec["development"],phase)
        print(phase,spec["selected"],spec["admitted"],np.round(models["positive"],3),flush=True)
        phases[phase] = spec
    save(file(root),dict(source=sha256(Path(__file__)),parent=sha256(task_study.path(root)),
         features=NAMES,options=choices(),phases=phases,scope="Exploratory after primary evidence. "
         "Nonnegative weights, fixed membership, native fallback. No training on March."))


def run(root,refs,cohort):
    config = check(root)
    out = file(root).parent/"data"
    positions = read(out/("positions.json" if cohort=="march" else "seasonal_positions.json"))["panels"]
    groups = defaultdict(lambda:defaultdict(list))
    previous = read(out/f"task_{cohort}.json")
    if (previous["lock"]!=sha256(task_study.path(root)) or
            previous["cache"]!=sha256(task_replay.directory(root)/(cohort+".json"))):
        raise ValueError("Primary experiment changed")
    for c,a,_,temps in task_replay.cases(root,refs,cohort):
        spec = config["phases"][c["phase"]]
        for workload in ("released","fhs"):
            b,e = task_study.candidates(a,temps,workload)
            changes = variants(b,e,cues(b,e,a["eligible"]),spec["models"])
            scores = experiments(e,changes,spec["selected"])
            record = evaluation.score_core(c,a,None,task_study.support(a,temps),workload,None,ranked=scores)
            groups[c["key"],workload][c["scan_utc"]].append(record)
    panels = {}
    for (key,workload),rows in groups.items():
        scans = task_study.align(rows,positions.get(key,{}))
        for stamp,row in scans.items():
            old = previous["panels"][key][workload][stamp]
            if (any(row[k]!=old[k] for k in row.keys()-{"methods"}) or
                    any(row["methods"][m]["alarms"]!=old["methods"][m]["alarms"] for m in ("native",workload))):
                raise ValueError("Different scan, alerts or references")
        panels.setdefault(key,{})[workload] = scans
    with (out/f"competition_{cohort}.json").open("x",encoding="utf8") as stream:
        json.dump(dict(lock=sha256(file(root)),panels=panels,independent=False),stream,allow_nan=False,separators=(",",":"))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ("root","refs"):
        cli.add_argument("--"+key,type=Path,required=True)
    cli.add_argument("--evaluate",choices=("season","march"))
    args=cli.parse_args()
    if args.evaluate:
        run(args.root,args.refs,args.evaluate)
    else:
        freeze(args.root,args.refs)
