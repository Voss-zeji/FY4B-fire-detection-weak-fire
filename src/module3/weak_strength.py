"""Complete the pre-existing 35% sensitivity arm with matched C13 and pool controls."""

import argparse
from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from module1 import shortlist
from module1.native_validation import save
from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import dense_evaluation, inputs, protocol, task_study, weak_fire as weak, weak_guard as guard, weak_study


GAIN = .35
ARMS = tuple(prefix+"_"+band for prefix in ("boost","confirm","full") for band in guard.BANDS)
EXTRAS = ("pure_guided","wide_guided")


def path(root):
    return weak.folder(root)/"weak_strength_lock.json"


def spec(root):
    guard.checked(root)
    return dict(primary="boost_guided",arms=list(ARMS+EXTRAS),gain=GAIN,source=sha256(Path(__file__)),
                guard=sha256(guard.path(root)),scope="Matched controls added after the 35% sensitivity results. "
                "Confirm requires agreement and a past anomaly. Full and wide use all eligible cells. "
                "Pure and wide are learning-only diagnostics. No selection from March.")


def checked(root):
    target = read(path(root))
    if target!=spec(root):
        raise ValueError("Different strength test")
    return target


def select(b,scores,temporal):
    if not b.k:
        return {name:np.zeros_like(b.domain) for name in ARMS+EXTRAS}
    full = replace(b,pool=np.ones_like(b.pool))
    ids = b.ids[b.pool]
    flags = {}
    for band in guard.BANDS:
        raw = scores["priority_"+band]
        first = weak.mix(b,scores["binary_"+band][b.pool],GAIN)
        second = weak.mix(b,raw[b.pool],GAIN)
        flags["boost_"+band] = shortlist.top(ids,second,b.k,b.domain)
        flags["confirm_"+band] = guard.exchange(b,first,second,temporal,"persist")
        flags["full_"+band] = shortlist.top(b.ids,weak.mix(full,raw,GAIN),b.k,b.domain)
    raw = scores["priority_guided"]
    flags["pure_guided"] = shortlist.top(ids,raw[b.pool],b.k,b.domain)
    flags["wide_guided"] = shortlist.top(b.ids,raw,b.k,b.domain)
    return flags


def measure(c,a,budget,models,guide,labels):
    domain = a["native" if budget=="released" else "common"]
    b = protocol.proposal(a,domain,int(a[budget].sum()))
    all_cells = replace(b,pool=np.ones_like(b.pool))
    scores = weak_study.arm_scores(a,None,models,guide,all_cells)
    flags = select(b,scores,a["temporal"])
    ids = b.ids[b.pool]
    row = dense_evaluation.measure(c,a,budget,None,domain,ids,flags)
    y = weak.targets(c,a,labels)
    for tag,n in (("faint",1),("low",2)):
        target = domain & (y==n)
        total = int(target.sum())
        inside = int(target.flat[ids].sum())
        for name,flag in flags.items():
            counts = row["methods"][name]["counts"]
            counts[tag+"_exact"] = int((flag & target).sum())
            counts[tag+"_reference"] = total
            counts[tag+"_zero"] = 0 if b.k else total
            counts[tag+"_pool"] = inside
            counts[tag+"_pool_upper"] = min(b.k,inside)
            counts[tag+"_full_upper"] = min(b.k,total)
            counts[tag+"_outside_hits"] = int((flag & target).sum())-int((flag.flat[ids]&target.flat[ids]).sum())
    return row


def run(root,refs,cohort):
    checked(root)
    data = weak.folder(root)/"data"
    guide,models = weak.load(root)
    panels,labels = guard.original(root,cohort)
    groups = defaultdict(lambda:defaultdict(list))
    for i,(c,a) in enumerate(inputs.roster(root,refs,cohort),1):
        key,t = c["key"],c["scan_utc"]
        for budget in ("released","fhs"):
            groups[key,budget][t].append(measure(c,a,budget,models[c["phase"]],guide,labels[key][t]))
        if i%80==0:
            print(cohort,i,flush=True)
    pos = data/("positions.json" if cohort=="march" else "seasonal_positions.json")
    expected = protocol.checked(root)["positions"] if cohort=="march" else read(data.parent/"c13_fit.json")["positions"]
    if expected!=sha256(pos):
        raise ValueError("Different locations")
    positions = read(pos)["panels"]
    result = {}
    for (key,budget),rows in groups.items():
        scans = task_study.align(rows,positions.get(key,{}))
        batch = {}
        for stamp,row in scans.items():
            old = panels[key][budget][stamp]
            control = old["methods"]["strong"]
            trial = row["methods"]["boost_guided"]
            if (any(row[k]!=v for k,v in old.items() if k!="methods") or control["alarms"]!=trial["alarms"]
                    or any(trial["counts"][k]!=v for k,v in control["counts"].items())
                    or {str(k):v for k,v in trial["km"].items()}!=control["km"]):
                raise ValueError(f"Different first-pass sensitivity result {key} {stamp} {budget}")
            batch[stamp] = row["methods"]
        result.setdefault(key,{})[budget] = batch
    payload = dict(independent=False,lock=sha256(path(root)),first=sha256(data/f"weak_{cohort}.json"),panels=result)
    target = data/f"strength_{cohort}.json"
    with TemporaryDirectory(dir=data) as tmp:
        file = Path(tmp)/target.name
        file.write_text(json.dumps(payload,allow_nan=False,separators=(",",":")),encoding="utf8")
        if target.exists():
            if sha256(file)!=sha256(target):
                raise ValueError("Different strength replay")
        else:
            file.rename(target)
    print(target.name,sha256(target),flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root","refs"):
        cli.add_argument("--"+k,type=Path,required=True)
    cli.add_argument("--evaluate",choices=("season","march"))
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.evaluate:
        run(args.root,args.refs,args.evaluate)
    elif path(args.root).exists():
        checked(args.root)
    else:
        save(path(args.root),spec(args.root))
