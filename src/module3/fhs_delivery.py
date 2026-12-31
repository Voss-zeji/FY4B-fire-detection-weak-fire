"""Assemble an explicitly post-hoc day/night route and a cell-paired FHS audit ledger."""

import argparse
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from module1.observations import FULL_SIZE
from module1.native_validation import save
from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import fhs_counts, fhs_pairing as pairing, fhs_context, inputs, protocol, report, thermal_injection


ROUTE = {"day":"adaptive","night":"unmixed"}


def fingerprint(root):
    return dict(source=sha256(Path(__file__)),pulse=sha256(pairing.path(root,"pulse")),
                injection=sha256(thermal_injection.paths(root)[1]),branches=ROUTE)


class Detector:
    """Use observation-derived K in scene inference; the comparator quota is only for paired replay."""
    mode = "association_diurnal"
    location = None

    def __init__(self,root):
        self.day = pairing.Detector(root,ROUTE["day"],None,None)
        self.night = thermal_injection.Detector(root,ROUTE["night"])
        self.base = self.day.base

    def select(self,raw,a,maps,domain,k,phase,win,stats):
        detector = {"day":self.day,"night":self.night}[phase]
        stats["route"] = self.mode
        return detector.select(raw,a,maps,domain,k,phase,win,stats)

    def predict(self,c,a,domain,k,context):
        b = protocol.proposal(a,domain,int(k))
        view = {key:a[key] for key in thermal_injection.OBSERVED}
        band = inputs.restore(a,"c13_")
        if c["phase"]=="day":
            scores = self.day.ranker.rank(b,view["temperature"],band,pairing.rank_view(view),"day")
        else:
            scores = self.night.scores(b,view,band,"night",context)
        values = scores[ROUTE[c["phase"]]]
        plane = np.full(domain.shape,-np.inf)
        plane.flat[b.ids] = values
        return pairing.choose(b,values),plane


def prior_cells(out,stage,arm):
    summary = read(out/f"fhs_{stage}_summary.json")
    path = out/"data"/f"fhs_{stage}_scans.json"
    if sha256(path)!=summary["scans"] or summary["lock"]!=sha256(out/f"fhs_{stage}_lock.json"):
        raise ValueError("Prior association replay changed")
    return {row["core"]:row["alerts"][arm] for row in read(path)["cores"]}


def position(c,a,y,x):
    return dict(scan_utc=c["scan_utc"],panel=c["key"],stage=c["stage"],region=c["region"],
                core=c["name"],row_2km=int(y+c["window"]["row"]),col_2km=int(x+c["window"]["col"]),
                latitude=round(float(a["lat"][y,x]),6),longitude=round(float(a["lon"][y,x]),6),
                branch=ROUTE[c["phase"]],cloud_edge=int(a["edge"][y,x]))


def assemble(root,refs):
    out = pairing.folder(root)
    detector = Detector(root)
    archived = {"day":prior_cells(out,"pulse","adaptive"),"night":prior_cells(out,"injection","unmixed")}
    panels,pairs,screen = {},[],[]
    for cohort,n in (("season",32),("march",312)):
        labels = read(out/"data"/("strata.json" if cohort=="march" else "weak_labels.json"))["panels"]
        groups = defaultdict(list)
        for c,a in inputs.roster(root,refs,cohort):
            if c["stage"]=="train":
                continue
            key,t = c["key"],c["scan_utc"]
            ctx = fhs_context.load(root,c) if c["phase"]=="night" else None
            # This output never sees the official mask, count or reference positions.
            active,field = detector.predict(c,a,a["native"],a["released"].sum(),ctx)
            for y,x in zip(*np.nonzero(active),strict=True):
                screen.append(dict(**position(c,a,y,x),score=float(field[y,x])))
            # Recompute at the official quota on the common domain. Only now attach associations.
            selected,_ = detector.predict(c,a,a["common"],a["fhs"].sum(),ctx)
            row = fhs_counts.core(c,a,dict(diurnal=selected))
            if sorted(row["methods"]["diurnal"])!=archived[c["phase"]][c["name"]]:
                raise ValueError("A routed decision changed")
            groups[key,t].append(row)
            for y,x in zip(*np.nonzero(selected|a["fhs"]),strict=True):
                loc = position(c,a,y,x)
                cell = loc["row_2km"]*FULL_SIZE+loc["col_2km"]
                ref = labels[key][t].get(str(cell))
                if bool(ref)!=bool(a["positive"][y,x]):
                    raise ValueError("Different orbit registration")
                frp = ref["frp_mw"] if ref else None
                pairs.append(dict(**loc,method=int(selected[y,x]),fhs=int(a["fhs"][y,x]),
                             viirs_associated=int(bool(ref)),viirs_frp_mw=frp,
                             viirs_weak_associated=int(frp is not None and 0<frp<10),
                             modis_association=1 if a["modis"][y,x] else None,
                             catalog_background=int(a["background"][y,x])))
        if sum(len(v) for v in groups.values())!=n:
            raise ValueError("Missing core")
        for (key,t),batch in groups.items():
            panels.setdefault(key,{})[t] = fhs_counts.scan(batch,labels[key][t])
        print(cohort,n,flush=True)
    tables = fhs_counts.tables(panels)
    tables["pairs"] = pairs
    tables["screen"] = screen
    totals = sum(u["alerts"] for u in tables["counts"])
    if any(sum(u[k] for u in pairs)!=totals for k in ("method","fhs")):
        raise ValueError("Cell ledger and matched alert counts disagree")
    with TemporaryDirectory(dir=out/"data") as tmp:
        tmp = Path(tmp)
        files = {name:report.write(tmp,"fhs_diurnal_"+name,rows) for name,rows in tables.items()}
        save(tmp/"fhs_diurnal_summary.json",dict(**fingerprint(root),independent=False,tables=files,
             matched_per_side=totals,union=len(pairs),screen=len(screen),
             scope="Post-hoc phase routing of the observed branches. The screen uses its own quota and is not scored."))
        pairing.publish(tmp,out)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root","refs"):
        cli.add_argument("--"+name,type=Path,required=True)
    args = cli.parse_args()
    torch.set_num_threads(1)
    assemble(args.root,args.refs)
