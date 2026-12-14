"""Matched fixed-head FRP experiment. Lock on registered dates before March replay."""

import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from module1 import shortlist
from module1.native_validation import save
from module1.observations import FULL_SIZE
from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import dense_evaluation, evaluation, inputs, protocol, task_replay, task_study, weak_fire as weak


ARMS = ("snapshot_parent","snapshot_spatial","snapshot_guided","binary_parent","binary_guided",
        "multi_parent","multi_guided",*("priority_"+name for name in weak.BANDS),
        *(f"s{seed}_{name}" for seed in weak.SEEDS for name in ("parent","cubic","guided")))
OPTIONS = {"native":("native",0.),**{f"{band}_{gain}":("priority_"+band,gain)
           for band in ("parent","cubic","spatial","guided") for gain in (.05,.10,.20,.35)}}


def path(root):
    return weak.folder(root)/"weak_lock.json"


def binding(root):
    out = weak.folder(root)
    return {p.name:sha256(p) for p in (Path(__file__),Path(weak.__file__),Path(dense_evaluation.__file__),
           out/"weak_fit.json",out/"guide_fit.json",out/"ranking_lock.json",root/"native/shortlist_lock.json")}


def checked(root):
    spec = read(path(root))
    if spec["inputs"]!=binding(root) or spec["fixed"]!=list(ARMS):
        raise ValueError("Weak detection experiment changed")
    return spec


def arm_scores(a,temps,models,guide,b):
    if not b.k:
        return {name:np.empty(0) for name in ARMS}
    design,width = weak.design(a["temperature"],a["eligible"],a["edge"],a["temporal"],
                               inputs.restore(a,"c13_"),guide,b.ids[b.pool],temps)
    return weak.estimates(design,width,models)


def decide(b,scores,choices):
    ids = b.ids[b.pool]
    flags = {}
    for arm,(method,gain) in choices.items():
        value = weak.mix(b,scores[method],gain) if gain else b.base[b.pool]
        flags[arm] = shortlist.top(ids,value,b.k,b.domain)
    return flags


def paired(c,a,temps,models,guide,labels,budget,choices,previous=None):
    domain = a["native" if budget=="released" else "common"]
    b = protocol.proposal(a,domain,int(a[budget].sum()))
    scores = arm_scores(a,temps,models,guide,b)
    flags = decide(b,scores,choices)
    flags[budget] = a[budget]
    if previous is not None:
        # Reuse exactly the previously frozen allocation. Only its count reaches this scorer.
        win = c["window"]
        codes = np.flatnonzero(domain)
        y,x = divmod(codes,domain.shape[1])
        cells = (y+win["row"])*FULL_SIZE+x+win["col"]
        count = len(set(cells)&set(previous["guard_quota"]["alarms"]))
        other = protocol.proposal(a,domain,count)
        new_scores = scores if b.k==count else arm_scores(a,temps,models,guide,other)
        flags.update(decide(other,new_scores,{"allocation":("native",0.),
                     "allocation_parent":("priority_parent",weak.GAIN),
                     "allocation_cubic":("priority_cubic",weak.GAIN),
                     "allocation_guided":("priority_guided",weak.GAIN)}))
    # No power, reference or position fields enter the scores.
    entry = dense_evaluation.measure(c,a,budget,None,domain,b.ids[b.pool],flags)
    targets = weak.targets(c,a,labels)
    for name,mask in flags.items():
        counts = entry["methods"][name]["counts"]
        for tag,kind in (("faint",1),("low",2)):
            subset = domain & (targets==kind)
            counts[tag+"_reference"] = int(subset.sum())
            counts[tag+"_exact"] = int((mask&subset).sum())
    return entry


def summarize(scans):
    result = {}
    for name in next(iter(scans.values()))["methods"]:
        t = Counter()
        for record in scans.values():
            m = record["methods"][name]["counts"]
            if m["weak_exact"]!=m["faint_exact"]+m["low_exact"]:
                raise ValueError("Non-additive fire power bins")
            t.update(m)
        result[name] = {k:t[k] for k in ("alerts","faint_reference","low_reference","weak_reference","reference",
            "faint_exact","low_exact","weak_exact","exact","one_cell","background_alerts","modis_exact")}
    return result


def admissible(v,u,phase):
    metrics = ["exact","one_cell"]
    if phase=="night":
        metrics.extend(("faint_exact","low_exact"))
    return all(v[k]>=u[k] for k in metrics) and v["background_alerts"]<=u["background_alerts"]


def choose(cal,dev,phase):
    keep = [arm for arm in OPTIONS if all(admissible(t[arm],t["native"],phase) for t in (cal,dev))]
    def criterion(arm):
        total = Counter(cal[arm])+Counter(dev[arm])
        return (total["weak_exact" if phase=="night" else "exact"],total["exact"],total["one_cell"],
                -total["background_alerts"])
    return dict(chosen=OPTIONS[max(keep,key=criterion)],admitted=keep,calibration=cal,development=dev)


def freeze(root,refs):
    out = path(root)
    if out.exists():
        raise FileExistsError(out)
    data = out.parent/"data"
    guide,models = weak.load(root)
    labels = read(data/"weak_labels.json")["panels"]
    coords = read(data/"seasonal_positions.json")["panels"]["season_day"]
    groups = defaultdict(lambda:defaultdict(list))
    dates = task_study.checked(root)["dates"]
    for c,a,_,temps in task_replay.cases(root,refs,"season"):
        if c["stage"]!=dates[c["scan_utc"][:10]]:
            raise ValueError("Mixed date roles")
        if c["stage"]=="train":
            continue
        key,t,p = c["key"],c["scan_utc"],c["phase"]
        row = paired(c,a,temps,models[p],guide,labels[key][t],"released",OPTIONS)
        groups[p,c["stage"]][t].append(row)
    phases = {}
    for p in ("day","night"):
        tables = []
        for stage in ("calibration","development"):
            rows = groups[p,stage]
            if len(rows)!=2 or sum(map(len,rows.values()))!=8:
                raise ValueError("Incomplete selection cohort")
            tables.append(summarize(task_study.align(rows,coords if p=="day" else {})))
        phases[p] = choose(*tables,p)
        print(p,phases[p]["chosen"],phases[p]["admitted"],flush=True)
    save(out,dict(inputs=binding(root),phases=phases,options=OPTIONS,fixed=ARMS,primary="priority_guided",
        fixed_gain=weak.GAIN,scope="Equal-K measurements. A secondary selection preserves both night FRP strata, "
             "total hits, one-cell matches and background burden on calibration AND development."))


def evaluate(root,refs,cohort):
    out = weak.folder(root)
    data = out/"data"
    dest = data/f"weak_{cohort}.json"
    if dest.exists():
        raise FileExistsError(dest)
    lock = checked(root)
    guide,models = weak.load(root)
    archive = read(data/"crossed.json")["panels"]
    if sha256(data/"crossed.json")!=read(out/"crossed_summary.json")["data"]:
        raise ValueError("Different registered allocation")
    march = cohort=="march"
    label_path = data/("strata.json" if march else "weak_labels.json")
    label_file = read(label_path)
    if label_file["inputs"][cohort+".json"]!=sha256(data/"cores"/(cohort+".json")):
        raise ValueError("FRP labels from another cohort")
    if march and sha256(label_path)!=read(out/"dense_summary.json")["strata"]:
        raise ValueError("Different March reference")
    pos = data/("positions.json" if march else "seasonal_positions.json")
    expected = protocol.checked(root)["positions"] if march else read(out/"c13_fit.json")["positions"]
    if sha256(pos)!=expected:
        raise ValueError("Different positions")
    positions = read(pos)["panels"]
    groups = defaultdict(lambda:defaultdict(list))
    for i,(c,a,_,temps) in enumerate(task_replay.cases(root,refs,cohort),1):
        k,t,p = c["key"],c["scan_utc"],c["phase"]
        labels = label_file["panels"][k][t]
        choices = {arm:(arm,weak.GAIN) for arm in ARMS}
        choices.update(native=("native",0.),selected=lock["phases"][p]["chosen"],
                       gentle=("priority_guided",.05),strong=("priority_guided",.35))
        for budget in ("released","fhs"):
            prior = archive[k][budget][t]["methods"]
            row = paired(c,a,temps,models[p],guide,labels,budget,choices,prior)
            groups[k,budget][t].append(row)
        if i%40==0:
            print(cohort,i,flush=True)
    panels = {}
    for (key,budget),rows in groups.items():
        scans = task_study.align(rows,positions.get(key,{}))
        for stamp,record in scans.items():
            old = archive[key][budget][stamp]
            if (any(record[k]!=old[k] for k in ("positive","weak","modis","stage"))
                    or len({m["counts"]["alerts"] for m in record["methods"].values()})!=1):
                raise ValueError("Different K or labels")
            for arm,ref in (("native","native"),("allocation","guard_quota"),(budget,budget)):
                if old["methods"][ref]["alarms"]!=record["methods"][arm]["alarms"]:
                    raise ValueError("Native or allocation control changed")
        panels.setdefault(key,{})[budget] = scans
    with TemporaryDirectory(dir=data) as tmp:
        f = Path(tmp)/dest.name
        payload = dict(independent=False,lock=sha256(path(root)),reference=sha256(label_path),panels=panels)
        f.write_text(json.dumps(payload,allow_nan=False,separators=(",",":")),encoding="utf8")
        f.rename(dest)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("root","refs"):
        cli.add_argument("--"+name,type=Path,required=True)
    cli.add_argument("--evaluate",choices=("season","march"))
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.evaluate:
        evaluate(args.root,args.refs,args.evaluate)
    else:
        freeze(args.root,args.refs)
