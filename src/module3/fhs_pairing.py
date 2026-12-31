"""Count-only FY-4B experiments. FHS is the sole comparator; polar products are association sources."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from module1 import consensus,shortlist
from module1.native_validation import save
from module1.observations import clm_scan_key,index_clm,index_scans
from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import fhs_context, fhs_counts, fhs_ranking as ranking, fusion, inputs, protocol, report, weak_target


STAGES = {"pulse":ranking.FIRST,"weather":ranking.SECOND}


def folder(root):
    return root.parent/"module3"


def path(root,stage):
    return folder(root)/f"fhs_{stage}_lock.json"


def signature(root,stage,*,deployment=False):
    out = folder(root)
    paths = [Path(m.__file__) for m in (ranking,weak_target,protocol,fusion,shortlist)]
    paths.extend((Path(__file__),out/"target_heat_fit.json",out/"weak_fit.json",out/"guide_fit.json",
                  root/"native/shortlist_lock.json"))
    if stage=="weather":
        paths.extend((path(root,"pulse"),Path(fhs_context.__file__)))
    if not deployment:
        paths.extend((Path(fhs_counts.__file__),Path(inputs.__file__),out/"data/weak_labels.json",
                      out/"data/strata.json",out/"data/cores/season.json",out/"data/cores/march.json"))
    return {p.name:sha256(p) for p in paths}


def freeze(root,stage):
    protocol.checked(root)
    info = dict(stage=stage,primary=stage,arms=STAGES[stage],source=signature(root,stage),
        reference="VIIRS association 0<FRP<10 MW. MODIS separately where observed. Neither is a truth mask.",
        design="Only against FHS; identical common support and per-core count. Non-training registered windows. "
        "Paired signed counts by UTC day. Two-sided, Holm within each four-panel family. "
        "Earlier views of the windows and multiple candidate analyses make all results retrospective.")
    save(path(root,stage),info)


def checked(root,stage,*,deployment=False):
    info = read(path(root,stage))
    if (info["stage"]!=stage or info["primary"]!=stage or info["arms"]!=list(STAGES[stage])
            or any(info["source"].get(k)!=v for k,v in signature(root,stage,deployment=deployment).items())):
        raise ValueError("Sources changed since registration")
    return info


def choose(b,values):
    good = np.isfinite(values)
    return shortlist.top(b.ids[good],values[good],b.k,b.domain)


def rank_view(a):
    # Explicitly exclude orbital data, evaluation flags and reference locations from model input.
    return {key:a[key] for key in ("eligible","edge","temporal")}


def score(root,refs,stage):
    checked(root,stage)
    ranker = ranking.Ranker(root)
    out = folder(root)
    panels,cache = {},{}
    decisions = []
    for cohort,ncore in (("season",32),("march",312)):
        labels = read(out/"data"/("strata.json" if cohort=="march" else "weak_labels.json"))["panels"]
        grouped = defaultdict(list)
        total = 0
        for c,a in inputs.roster(root,refs,cohort):
            if c["stage"]=="train":
                continue
            total += 1
            key,t = c["key"],c["scan_utc"]
            k = int(a["fhs"].sum())
            b = fusion.budget({n:a[n] for n in consensus.SOURCES},a["common"],k)
            extra = None
            if stage=="weather" and k:
                extra = fhs_context.load(root,c)
                cache[c["name"]] = sha256(fhs_context.cache_path(root,c))
            if k:
                scores = ranker.rank(b,a["temperature"],inputs.restore(a,"c13_"),rank_view(a),c["phase"],extra)
                flags = {name:choose(b,scores[name]) for name in STAGES[stage]}
            else:
                flags = {name:np.zeros_like(a["common"]) for name in STAGES[stage]}
            row = fhs_counts.core(c,a,flags)
            grouped[key,t].append(row)
            decisions.append(dict(core=c["name"],panel=key,stage=c["stage"],scan_utc=t,
                k=k,alerts={n:sorted(v) for n,v in row["methods"].items()}))
        if total!=ncore:
            raise ValueError(f"Missing {cohort} windows")
        for (key,t),batch in grouped.items():
            panels.setdefault(key,{})[t] = fhs_counts.scan(batch,labels[key][t])
        print(stage,cohort,total,"cores",len(grouped),"scans",flush=True)
    if set(panels)!=fhs_counts.MARCH_PANELS|{"season_night","season_day"}:
        raise ValueError("Missing comparison panel")
    return dict(independent=False,lock=sha256(path(root,stage)),panels=panels,cores=decisions,context=cache)


def publish(tmp,out):
    for f in tmp.iterdir():
        dest = out/("data" if f.name.endswith("_scans.json") else "")/f.name
        if dest.exists() and sha256(dest)!=sha256(f):
            raise ValueError("Different result already exists: "+dest.name)
    for f in tmp.iterdir():
        dest = out/("data" if f.name.endswith("_scans.json") else "")/f.name
        if not dest.exists():
            f.rename(dest)


def run(root,refs,stage):
    payload = score(root,refs,stage)
    tables = fhs_counts.tables(payload["panels"])
    out,stem = folder(root),"fhs_"+stage
    with TemporaryDirectory(dir=out/"data") as work:
        tmp = Path(work)
        record = tmp/(stem+"_scans.json")
        record.write_text(json.dumps(payload,separators=(",",":"),allow_nan=False),encoding="utf8")
        files = {name:report.write(tmp,stem+"_"+name,rows) for name,rows in tables.items()}
        save(tmp/(stem+"_summary.json"),dict(lock=payload["lock"],independent=False,tables=files,scans=sha256(record)))
        publish(tmp,out)
    for row in tables["effects"]:
        if row["stage"]=="retrospective" and row["arm"]==stage:
            print(row["panel"],row["weak_exact_delta"],row["p_two_sided_holm"],flush=True)


class Detector:
    """Scene inference has no reference catalog or official-alert input; native K is supplied by the caller."""
    location = None

    def __init__(self,root,mode,archive,cloud):
        self.stage = "pulse" if mode in ranking.FIRST else "weather"
        if mode not in STAGES[self.stage]:
            raise ValueError("Unknown association method")
        self.mode = "association_"+mode
        self.arm = mode
        checked(root,self.stage,deployment=True)
        self.lock = sha256(path(root,self.stage))
        self.base = protocol.checked(root)
        self.ranker = ranking.Ranker(root)
        if self.stage=="weather":
            self.index = {(s.subpoint,s.start):s for s in index_scans(archive)}
            self.masks = index_clm(cloud)

    def select(self,raw,a,maps,domain,k,phase,win,stats):
        b = fusion.budget(maps,domain,k)
        ctx = None
        if k and self.stage=="weather":
            now = raw.scan
            prev = self.index.get((now.subpoint,now.start-fhs_context.LAG))
            mask = self.masks.get(clm_scan_key(prev)) if prev else None
            ctx = fhs_context.observe(now,win,phase,self.masks[clm_scan_key(now)],
                                      previous=prev if mask else None,previous_cloud=mask)
        scores = self.ranker.rank(b,raw.c07.temperature,raw.c13,rank_view(a),phase,ctx) if k else None
        values = scores[self.arm] if k else np.empty(0)
        selected = choose(b,values)
        plane = np.full(domain.shape,-np.inf)
        plane.flat[b.ids] = values
        stats.update(association_lock=self.lock,pool=int(np.isfinite(values).sum()),branch=self.arm)
        return selected,plane,{}


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root","refs"):
        cli.add_argument("--"+name,type=Path,required=True)
    cli.add_argument("--stage",choices=tuple(STAGES),required=True)
    cli.add_argument("--freeze",action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.freeze:
        freeze(args.root,args.stage)
    else:
        run(args.root,args.refs,args.stage)
