"""Protect recurring native hotspots when trading alerts. No new observations or fit."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from module1.native_validation import save
from module1.observations import FULL_SIZE
from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import dense_evaluation, inputs, protocol, task_study, weak_fire as weak, weak_guard as guard


RULES = ("retain","stronger")
ARMS = tuple(f"{r}_{b}" for r in RULES for b in guard.BANDS)


def path(root):
    return weak.folder(root)/"weak_retention_lock.json"


def spec(root):
    guard.checked(root)
    return dict(primary="retain_guided",arms=list(ARMS),threshold_kelvin=1.,repeats=2,
                guard=sha256(guard.path(root)),source=sha256(Path(__file__)),
                scope="Post hoc retention hypothesis. Do not select from March results.")


def checked(root):
    recorded = read(path(root))
    if recorded!=spec(root):
        raise ValueError("Changed retention rule")
    return recorded


def protect(native,proposal,temporal,rule):
    """Respect both votes. Reclaim a slot only from a proposed removal with observed history."""
    if rule not in RULES or native.sum()!=proposal.sum() or native.shape!=proposal.shape:
        raise ValueError("Expected paired equal-K decisions")
    active = native.copy()
    if np.array_equal(native,proposal):
        return active
    if temporal.shape!=(8,*native.shape):
        raise ValueError("Expected four past observations and validity masks")
    def order(mask,sign):
        ids = np.flatnonzero(mask)
        t = temporal.reshape(8,-1)[:,ids]
        raw,seen = t[:4]*8.,t[4:]>0
        if not np.isin(t[4:],(0,1)).all() or not np.isfinite(raw[seen]).all():
            raise ValueError("Invalid past evidence")
        n = ((raw>1.) & seen).sum(0)
        recent = raw[np.argmax(seen,axis=0),np.arange(len(ids))]
        keep = np.flatnonzero(seen.any(0))
        idx = keep[np.lexsort((sign*recent[keep],sign*n[keep]))]
        return ids[idx],n[idx]

    add,new = order(proposal & ~native,-1)
    drop,old = order(native & ~proposal,1)
    count = min(len(add),len(drop))
    for i in range(count):
        if (old[i]>=2 if rule=="retain" else new[i]<=old[i]):
            break
        active.flat[drop[i]] = False
        active.flat[add[i]] = True
    return active


def previous(root,cohort):
    folder = weak.folder(root)/"data"
    panels,labels = guard.original(root,cohort)
    saved = read(folder/f"guard_{cohort}.json")
    if (saved["first"]!=sha256(folder/f"weak_{cohort}.json") or saved["lock"]!=sha256(guard.path(root))
            or saved["independent"] is not False):
        raise ValueError("Changed guard or input")
    for panel,budgets in panels.items():
        for budget,scans in budgets.items():
            for stamp,row in scans.items():
                extra = saved["panels"][panel][budget][stamp]
                if set(extra)!=set(guard.ARMS):
                    raise ValueError("Incomplete guard results")
                row["methods"].update(extra)
    return panels,labels


def measured(c,a,budget,controls):
    # Only the alert sets and observations enter protect(). Match by AGRI cell, never by reference.
    domain = a["native" if budget=="released" else "common"]
    ids = np.flatnonzero(domain)
    y,x = divmod(ids,domain.shape[1])
    win = c["window"]
    codes = (win["row"]+y)*FULL_SIZE+win["col"]+x
    def mask(name):
        result = np.zeros_like(domain)
        result.flat[ids] = np.isin(codes,controls[name]["alarms"])
        return result
    native = mask("native")
    if native.sum()!=a[budget].sum():
        raise ValueError("Changed core quota")
    flags = {"native":native}
    for band in guard.BANDS:
        proposal = mask("persist_"+band)
        for rule in RULES:
            flags[rule+"_"+band] = protect(native,proposal,a["temporal"],rule)
    b = protocol.proposal(a,domain,int(native.sum()))
    return dense_evaluation.measure(c,a,budget,None,domain,b.ids[b.pool],flags)


def run(root,refs,cohort):
    checked(root)
    folder = weak.folder(root)/"data"
    panels,labels = previous(root,cohort)
    groups = defaultdict(lambda:defaultdict(list))
    for c,a in inputs.roster(root,refs,cohort):
        key,stamp = c["key"],c["scan_utc"]
        for budget,scans in panels[key].items():
            groups[key,budget][stamp].append(measured(c,a,budget,scans[stamp]["methods"]))
    file = folder/("positions.json" if cohort=="march" else "seasonal_positions.json")
    expected = protocol.checked(root)["positions"] if cohort=="march" else read(folder.parent/"c13_fit.json")["positions"]
    if sha256(file)!=expected:
        raise ValueError("Changed positions")
    positions = read(file)["panels"]
    results = {}
    for (key,budget),rows in groups.items():
        scans = task_study.align(rows,positions.get(key,{}))
        batch = {}
        for stamp,row in scans.items():
            old = panels[key][budget][stamp]
            if any(row[k]!=v for k,v in old.items() if k!="methods"):
                raise ValueError("Different scoring sets")
            faint = {v for v in row["weak"] if labels[key][stamp][str(v)]["frp_mw"]<3}
            for name,arm in row["methods"].items():
                counts = arm["counts"]
                n = len(faint.intersection(arm["alarms"]))
                counts.update(faint_reference=len(faint),faint_exact=n,
                              low_reference=len(row["weak"])-len(faint),low_exact=counts["weak_exact"]-n)
                arm["km"] = {str(k):v for k,v in arm["km"].items()}
            if row["methods"].pop("native")!=old["methods"]["native"]:
                raise ValueError("Recovered native mask differs")
            batch[stamp] = row["methods"]
        results.setdefault(key,{})[budget] = batch
    target = folder/f"retention_{cohort}.json"
    payload = dict(lock=sha256(path(root)),guard=sha256(folder/f"guard_{cohort}.json"),
                   independent=False,panels=results)
    with TemporaryDirectory(dir=folder) as tmp:
        file = Path(tmp)/target.name
        file.write_text(json.dumps(payload,allow_nan=False,separators=(",",":")),encoding="utf8")
        if target.exists():
            if sha256(file)!=sha256(target):
                raise ValueError("Different retention replay")
        else:
            file.rename(target)
    print(target.name,sha256(target))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root","refs"):
        cli.add_argument("--"+name,type=Path,required=True)
    cli.add_argument("--evaluate",choices=("season","march"))
    args = cli.parse_args()
    if args.evaluate:
        run(args.root,args.refs,args.evaluate)
    elif path(args.root).exists():
        checked(args.root)
    else:
        save(path(args.root),spec(args.root))
