"""Second retrospective experiment: constrain which native alerts can trade places."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from module1 import shortlist
from module1.native_validation import save
from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import dense_evaluation, evaluation, inputs, protocol, task_study, weak_fire as weak, weak_study


BANDS = ("parent","cubic","spatial","guided")
RULES = ("agree","persist","adjacent","both")
ARMS = tuple(f"{rule}_{band}" for rule in RULES for band in BANDS)


def path(root):
    return weak.folder(root)/"weak_guard_lock.json"


def specification(root):
    weak_study.checked(root)
    protocol.checked(root)
    return dict(primary="persist_guided",arms=list(ARMS),gain=weak.GAIN,previous_kelvin=1.,
                inputs={p.name:sha256(p) for p in (Path(__file__),weak_study.path(root),Path(evaluation.__file__),
                         Path(shortlist.__file__),Path(task_study.__file__))},
                scope="Additional retrospective hypotheses after the first replay. No model selection.")


def checked(root):
    spec = read(path(root))
    if spec!=specification(root):
        raise ValueError("Changed exchange experiment")
    return spec


def exchange(b,first,second,temporal,rule):
    """Keep disputed native cells. Greedily pair strongest promotions with weakest removals."""
    if rule not in RULES:
        raise ValueError("Unknown agreement condition")
    ids = b.ids[b.pool]
    def chosen(x):
        return shortlist.top(ids,x,b.k,b.domain).ravel()[ids]
    native = chosen(b.base[b.pool])
    left,right = chosen(first),chosen(second)
    incoming = ~native & left & right
    if rule in ("persist","both"):
        raw,seen = np.split(temporal,2)
        prior = ((seen>0) & (raw*8.>1.)).any(axis=0)
        incoming &= prior.flat[ids]
    outgoing = native & ~left & ~right
    def ranked(mask,score):
        pick = np.flatnonzero(mask)
        return pick[np.argsort(score[pick],kind="stable")]
    add = ranked(incoming,-np.minimum(first,second))
    drop = ranked(outgoing,np.maximum(first,second))
    active = np.zeros_like(b.domain)
    active.flat[ids[native]] = True
    if rule in ("adjacent","both"):
        y,x = divmod(ids,b.domain.shape[1])
        for i in add:
            near = (np.abs(y[drop]-y[i])<=1) & (np.abs(x[drop]-x[i])<=1)
            if near.any():
                j = np.flatnonzero(near)[0]
                active.flat[ids[drop[j]]] = False
                active.flat[ids[i]] = True
                drop = np.delete(drop,j)
    else:
        count = min(len(add),len(drop))
        active.flat[ids[drop[:count]]] = False
        active.flat[ids[add[:count]]] = True
    if active.sum()!=b.k or (active & ~b.domain).any():
        raise ValueError("Invalid constrained exchange")
    return active


def decisions(b,scores,temporal,arms=ARMS):
    """Scores are observation-only. No reference, time stamp or geography is used."""
    ids = b.ids[b.pool]
    masks = {"native":shortlist.top(ids,b.base[b.pool],b.k,b.domain)}
    for band in BANDS:
        first,second = (weak.mix(b,scores[mode+"_"+band]) if b.k else np.empty(0)
                        for mode in ("binary","priority"))
        masks["priority_"+band] = shortlist.top(ids,second,b.k,b.domain)
        for rule in RULES:
            name = rule+"_"+band
            if name in arms:
                masks[name] = exchange(b,first,second,temporal,rule)
    return masks


def original(root,cohort):
    data = weak.folder(root)/"data"
    first = read(data/f"weak_{cohort}.json")
    label = data/("strata.json" if cohort=="march" else "weak_labels.json")
    if (first["lock"]!=sha256(weak_study.path(root)) or first["reference"]!=sha256(label)
            or first["independent"] is not False):
        raise ValueError("Wrong reference or first experiment")
    return first["panels"],read(label)["panels"]


def replay(root,refs,cohort):
    checked(root)
    data = weak.folder(root)/"data"
    original_file = data/f"weak_{cohort}.json"
    guide,models = weak.load(root)
    groups = defaultdict(lambda:defaultdict(list))
    for i,(c,a) in enumerate(inputs.roster(root,refs,cohort),1):
        for budget in ("released","fhs"):
            domain = a["native" if budget=="released" else "common"]
            b = protocol.proposal(a,domain,int(a[budget].sum()))
            scores = weak_study.arm_scores(a,None,models[c["phase"]],guide,b)
            flags = decisions(b,scores,a["temporal"])
            entry = dense_evaluation.measure(c,a,budget,None,domain,b.ids[b.pool],flags)
            groups[c["key"],budget][c["scan_utc"]].append(entry)
        if i%80==0:
            print(cohort,i,flush=True)
    previous,labels = original(root,cohort)
    pos = data/("positions.json" if cohort=="march" else "seasonal_positions.json")
    expected = protocol.checked(root)["positions"] if cohort=="march" else read(data.parent/"c13_fit.json")["positions"]
    if sha256(pos)!=expected:
        raise ValueError("Changed positions")
    positions = read(pos)["panels"]
    panels = {}
    for (key,budget),rows in groups.items():
        scans = task_study.align(rows,positions.get(key,{}))
        results = {}
        if set(scans)!=set(previous[key][budget]):
            raise ValueError("Missing scan")
        for stamp,row in scans.items():
            old = previous[key][budget][stamp]
            if any(row[k]!=v for k,v in old.items() if k!="methods"):
                raise ValueError("Changed references")
            faint = {v for v in row["weak"] if labels[key][stamp][str(v)]["frp_mw"]<3}
            low = set(row["weak"])-faint
            for name,arm in row["methods"].items():
                counts = arm["counts"]
                arm["km"] = {str(k):v for k,v in arm["km"].items()}
                for tag,subset in (("faint",faint),("low",low)):
                    counts[tag+"_reference"] = len(subset)
                    counts[tag+"_exact"] = len(subset.intersection(arm["alarms"]))
                if name not in ARMS and arm!=old["methods"][name]:
                    raise ValueError(f"Control changed {name} {stamp}")
            results[stamp] = {k:row["methods"][k] for k in ARMS}
        panels.setdefault(key,{})[budget] = results
    return dict(lock=sha256(path(root)),first=sha256(original_file),independent=False,panels=panels)


def run(root,refs,cohort):
    result = replay(root,refs,cohort)
    dest = weak.folder(root)/"data"/f"guard_{cohort}.json"
    with TemporaryDirectory(dir=dest.parent) as tmp:
        file = Path(tmp)/dest.name
        file.write_text(json.dumps(result,allow_nan=False,separators=(",",":")),encoding="utf8")
        if dest.exists():
            if sha256(file)!=sha256(dest):
                raise ValueError("Replay did not reproduce the registered file")
        else:
            file.rename(dest)
    print(dest.name,sha256(dest))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root","refs"):
        cli.add_argument("--"+key,type=Path,required=True)
    cli.add_argument("--evaluate",choices=("season","march"))
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.evaluate:
        run(args.root,args.refs,args.evaluate)
    elif path(args.root).exists():
        checked(args.root)
    else:
        save(path(args.root),specification(args.root))
