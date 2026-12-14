"""Fit the additional rank cues, select on registered dates, and lock before March."""

import argparse
import json
from collections import Counter,defaultdict
from pathlib import Path

import numpy as np

from module1 import consensus
from module1.native_validation import save
from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import evaluation, fusion, protocol, task_rank as rank, task_replay, task_sr


def path(root):
    return root.parent/"module3/ranking_lock.json"


def dependencies(root):
    out = path(root).parent
    files = [Path(module.__file__) for module in (task_sr,task_replay,rank,evaluation)]
    files.extend((Path(__file__),out/"c13_fit.json",out/"lock.json"))
    return {f.name:sha256(f) for f in files}


def checked(root):
    result = read(path(root))
    if result["bindings"]!=dependencies(root):
        raise ValueError("Unregistered task ranking or C13 fit")
    protocol.checked(root)
    return result


def candidates(a,temps,kind):
    domain = a["native" if kind=="released" else "common"]
    b = protocol.proposal(a,domain,int(a[kind].sum()))
    maps = {k:a[k] for k in consensus.SOURCES}
    return b,rank.observe(b,maps,a["temperature"],a["c13_temperature"],a["eligible"],a["temporal"],a["edge"],temps)


def options():
    return [dict(rank=name,mix=m,strength=s)
            for name in ("weak","thermal") for m in ((0.,.15,.35) if name=="weak" else (.15,.35))
            for s in (0.,.04,.12)]


def grid(e,cues):
    return {str(i):rank.score(e,cues,p["rank"],p["mix"],"task",p["strength"])
            for i,p in enumerate(options())}


def support(a,temps):
    return {"07":a["eligible"],"13":a["eligible"] & np.logical_and.reduce([np.isfinite(v) for v in temps.values()])}


def align(rows,positions):
    scans = {}
    for stamp,batch in rows.items():
        refs = positions.get(stamp)
        if positions and stamp not in positions:
            raise ValueError("Missing projected reference")
        scans[stamp] = evaluation.scan(batch,None if refs is None else {int(k):v for k,v in refs.items()})
    return scans


def assess(scans,phase):
    stats = {}
    for i,p in enumerate(options()):
        name = str(i)
        sums = Counter()
        delta = []
        for row in scans.values():
            a = row["methods"][name]
            native = row["methods"]["0"]
            sums.update(a["counts"])
            delta.extend(a["km"][k]-native["km"][k] for k in sorted(a["km"].keys()&native["km"].keys()))
        stats[name] = {k:sums[k] for k in ("alerts","exact","one_cell","weak_exact","background_alerts")}
        if phase=="day":
            stats[name].update(common=len(delta),mean_change_km=float(np.mean(delta)) if delta else None)
    return stats


def choose(cal,dev,phase):
    # The first option is the unaltered native method. Exact ties favor the earlier, smaller step.
    keep = [k for k in dev if all(table[k]["background_alerts"]<=table["0"]["background_alerts"]
                                 and table[k]["one_cell"]>=table["0"]["one_cell"] for table in (cal,dev))]
    if phase=="day":
        keep = [k for k in keep if k=="0" or (dev[k]["mean_change_km"] is not None and dev[k]["mean_change_km"]<=0)]
    def merit(k):
        d = dev[k]
        if phase=="day":
            return d["exact"],-(d["mean_change_km"] or 0.),d["one_cell"],-d["background_alerts"]
        return d["weak_exact"],d["exact"],d["one_cell"],-d["background_alerts"]
    best = max(keep,key=merit)
    return options()[int(best)],keep


def freeze(root,refs):
    out = path(root)
    if out.exists():
        raise FileExistsError(out)
    fit = read(out.parent/"c13_fit.json")
    pts = out.parent/"data/seasonal_positions.json"
    if sha256(pts)!=fit["positions"] or fit["inputs"]!=sha256(out.parent/"data/cores/season.json"):
        raise ValueError("Changed calibration or supervision")
    centroids = read(pts)["panels"]["season_day"]
    training = {r["name"] for r in fit["windows"]}
    pairs,rest = defaultdict(list),[]
    windows = defaultdict(list)
    days = {}
    for c,a,planes,temps in task_replay.cases(root,refs,"season"):
        role = c["stage"]
        if days.setdefault(c["scan_utc"][:10],role)!=role:
            raise ValueError("Date is shared across roles")
        windows[role].append(c["name"])
        b,e = candidates(a,temps,"released")
        if role=="train":
            if c["name"] not in training:
                raise ValueError("Different training dates")
            pair = rank.comparisons(e,a)
            if pair is not None:
                pairs[c["phase"]].append(pair)
        else:
            rest.append((c,a,temps,b,e))
    if (set(windows["train"])!=training or {k:len(v) for k,v in windows.items()}!=dict(train=48,calibration=16,development=16)):
        raise ValueError("Changed cohort")
    phases = {}
    for phase in ("day","night"):
        spec = rank.fit(pairs[phase],phase)
        groups = defaultdict(lambda:defaultdict(list))
        for c,a,temps,b,e in rest:
            if c["phase"]!=phase:
                continue
            cues = rank.rank_cues(e,b.k,spec["models"])
            row = evaluation.score_core(c,a,None,support(a,temps),"released",None,ranked=grid(e,cues))
            groups[c["stage"]][c["scan_utc"]].append(row)
        for stage,rows in groups.items():
            scans = align(rows,centroids if phase=="day" else {})
            spec[stage] = assess(scans,phase)
        spec["selected"],spec["admitted"] = choose(spec["calibration"],spec["development"],phase)
        phases[phase] = spec
        print(phase,spec["pairs"],spec["weak_pairs"],spec["selected"],spec["admitted"],flush=True)
    save(out,dict(bindings=dependencies(root),dates=days,phases=phases,options=options(),
                  season=sha256(task_replay.directory(root)/"season.json"),
                  primary=dict(rank="weak",mix=rank.MIX,strength=rank.STRENGTH,band="task"),
                  scope="Fixed diagnostic factorial plus separately selected deployment candidate. "
                        "Only train pairs fit weights. Calibration and development gate background and one-cell "
                        "counts, development chooses weak hits or exact day location."))


def evaluate(root,refs,cohort):
    lock = checked(root)
    previous = protocol.checked(root)
    data = path(root).parent/"data"
    dest = data/("task_"+cohort+".json")
    if dest.exists():
        raise FileExistsError(dest)
    if (sha256(data/"positions.json")!=previous["positions"]
            or sha256(data/"c13/season.json")!=lock["season"]
            or sha256(data/"seasonal_positions.json")!=read(data.parent/"c13_fit.json")["positions"]):
        raise ValueError("Position or calibration drift")
    old = read(data/"scans.json")
    if (sha256(data/"scans.json")!=read(data.parent/"summary.json")["cohorts"]["scans.json"]
            or old["lock"]!=sha256(data.parent/"lock.json")):
        raise ValueError("Unrecognized published control")
    coordinates = read(data/("positions.json" if cohort=="march" else "seasonal_positions.json"))["panels"]
    groups = defaultdict(lambda:defaultdict(list))
    for i,(c,a,planes,temps) in enumerate(task_replay.cases(root,refs,cohort),1):
        phase = c["phase"]
        signals,_ = protocol.signals(a,planes)
        for budget in ("released","fhs"):
            b,e = candidates(a,temps,budget)
            cues = rank.rank_cues(e,b.k,lock["phases"][phase]["models"])
            gain = previous["gain"][phase]
            scores = rank.diagnostic_scores(e,cues,lock["phases"],phase,gain)
            for arm in ("bicubic","sr"):
                scores[arm] = fusion.score(b,signals,arm,gain)[1]
            row = evaluation.score_core(c,a,None,support(a,temps),budget,None,ranked=scores)
            groups[c["key"],budget][c["scan_utc"]].append(row)
        if i%40==0:
            print(cohort,i,flush=True)
    panels = {}
    for (key,budget),rows in groups.items():
        scans = align(rows,coordinates.get(key,{}))
        for stamp,record in scans.items():
            prior = old["panels"][key][budget][stamp]["methods"]
            methods = record["methods"]
            for arm,control in (("native","native"),("old_c13","bg_sr"),("sr","sr"),("bicubic","bicubic"),(budget,budget)):
                if (methods[arm]["alarms"]!=prior[control]["alarms"] or
                        methods[arm]["counts"]!=prior[control]["counts"]):
                    raise ValueError(f"Failed to recover {arm}, {key}, {stamp}")
        panels.setdefault(key,{})[budget] = scans
    with dest.open("x",encoding="utf8") as stream:
        json.dump(dict(independent=False,lock=sha256(path(root)),panels=panels,
                       cache=sha256(data/"c13"/(cohort+".json"))),stream,allow_nan=False,separators=(",",":"))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ("root","refs"):
        cli.add_argument("--"+key,type=Path,required=True)
    cli.add_argument("--evaluate",choices=("season","march"))
    args = cli.parse_args()
    if args.evaluate:
        evaluate(args.root,args.refs,args.evaluate)
    else:
        freeze(args.root,args.refs)
