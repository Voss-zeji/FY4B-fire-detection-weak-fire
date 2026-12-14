"""Pair the two frozen feature spaces without replacing heat features by their rim correction."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from module1.native_validation import save
from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import fusion, inputs, protocol, target_metrics, target_study as study, weak_fire as weak, weak_guard, weak_target as target


def path(root):
    return weak.folder(root)/"target_cloud_pairing.json"


def binding(root):
    study.checked(root,"heat")
    study.checked(root,"cloud")
    return dict(parent=sha256(study.path(root,"cloud")),heat=sha256(study.path(root,"heat")),
                source=sha256(Path(__file__)),stage="cloud",primary="edge_guided",methods=target.methods("cloud"))


def checked(root):
    info = read(path(root))
    if any(info[k]!=v for k,v in binding(root).items()):
        raise ValueError("Changed pairing of frozen backgrounds")
    return info


def paired(a,band,guide,models,ids):
    """Only the robust head sees the robust proxy. The ordinary head generates every proposal."""
    ordinary = {k:v for k,v in models.items() if k!="robust"}
    scores = target.evidence(a,band,guide,ordinary,ids)
    rim = target.evidence(a,band,guide,{"robust":models["robust"]},ids)
    for name in target.BANDS if len(ids) else ():
        key = "robust_"+name
        scores[key] = rim[key]
    return scores


def compute(root,refs,cohort,*,choosing=False):
    if choosing and cohort!="season":
        raise ValueError("Selection is seasonal only")
    reference = study.load(root,"heat",cohort)
    guide,models = target.load(root,"cloud")
    data = weak.folder(root)/"data"
    _,labels = weak_guard.original(root,cohort)
    pos = data/("positions.json" if cohort=="march" else "seasonal_positions.json")
    expected = protocol.checked(root)["positions"] if cohort=="march" else read(data.parent/"c13_fit.json")["positions"]
    if sha256(pos)!=expected:
        raise ValueError("Different day references")
    positions = read(pos)["panels"]
    rows = defaultdict(lambda:defaultdict(list))
    for i,(c,a) in enumerate(inputs.roster(root,refs,cohort),1):
        if choosing and (c["stage"]=="train" or c["phase"]!="night"):
            continue
        ids = np.flatnonzero(a["native"])
        raw = paired(a,inputs.restore(a,"c13_"),guide,models[c["phase"]],ids)
        for budget in (("released",) if choosing else ("released","fhs")):
            item = study.measure(c,a,ids,raw,"cloud",budget)
            rows[c["key"],budget][c["scan_utc"]].append(item)
        if i%80==0:
            print(cohort,i,flush=True)
    panels = {}
    for (key,budget),batch in rows.items():
        scans = {}
        for stamp,items in batch.items():
            previous = reference[key][budget][stamp]
            row = target_metrics.scan(items,labels[key][stamp],positions.get(key,{}).get(stamp))
            # Compare every original method and reference, including both location assignments.
            check = dict(row,methods={name:row["methods"][name] for name in previous["methods"]})
            if json.loads(json.dumps(check,allow_nan=False))!=previous:
                raise ValueError(f"Different first-round record at {key} {stamp} {budget}")
            for method in row["methods"].values():
                u = method["counts"]
                if "candidate_weak" in u and u["candidate_count"]<u["candidate_weak"]:
                    raise ValueError("Impossible proposal support")
            scans[stamp] = row
        if not choosing and set(scans)!=set(reference[key][budget]):
            raise ValueError("Missing scans")
        panels.setdefault(key,{})[budget] = scans
    if not choosing and set(panels)!=set(reference):
        raise ValueError("Missing panels")
    return panels


def freeze(root,refs):
    if path(root).exists():
        raise FileExistsError(path(root))
    entries = compute(root,refs,"season",choosing=True)
    rule = study.choose(entries["season_night"]["released"],"cloud")
    print(rule["night"],rule["admitted"])
    save(path(root),dict(**binding(root),policy=rule,
         scope="The initial cloud preflight failed on seasonal controls. Pair scores, do not share corrected inputs. "
               "Both fits and all earlier locks remain unchanged. No March cloud replay preceded this correction."))


def replay(root,refs,cohort):
    checked(root)
    panels = compute(root,refs,cohort)
    dest = study.cache(root,"cloud",cohort)
    result = dict(panels=panels,lock=sha256(path(root)),heat=sha256(study.cache(root,"heat",cohort)),independent=False)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        f = Path(tmp)/dest.name
        f.write_text(json.dumps(result,separators=(",",":"),allow_nan=False),encoding="utf8")
        if dest.exists():
            if sha256(f)!=sha256(dest):
                raise ValueError("Non-reproducible paired replay")
        else:
            f.rename(dest)
    print(dest.name,sha256(dest),flush=True)


def load(root,cohort):
    checked(root)
    payload = read(study.cache(root,"cloud",cohort))
    if (payload["lock"]!=sha256(path(root)) or payload["heat"]!=sha256(study.cache(root,"heat",cohort))
            or payload["independent"] is not False):
        raise ValueError("Different paired replay")
    return payload["panels"]


class Detector(study.Detector):
    def __init__(self,root,mode):
        super().__init__(root,mode)
        info = checked(root)
        if mode=="selected":
            self.routes["night"] = info["policy"]["night"]
        self.lock = sha256(path(root))

    def select(self,raw,a,maps,domain,k,phase,win,stats):
        arm = self.routes[phase]
        if not k or arm=="native":
            return super().select(raw,a,maps,domain,k,phase,win,stats)
        b = fusion.budget(maps,domain,k)
        view = dict(a,temperature=raw.c07.temperature)
        scores = paired(view,raw.c13,self.guide,self.models[phase],b.ids)
        option = target.options(b,view["edge"].flat[b.ids],scores,"cloud")[arm]
        stats.update(target_lock=self.lock,active_branch=arm,round="cloud",pool=int(option[0].sum()))
        return *target.select(b,option),{}


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root","refs"):
        cli.add_argument("--"+k,type=Path,required=True)
    cli.add_argument("--replay",choices=("season","march","both"))
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.replay:
        for cohort in (("season","march") if args.replay=="both" else (args.replay,)):
            replay(args.root,args.refs,cohort)
    else:
        freeze(args.root,args.refs)
