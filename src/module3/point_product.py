"""Confirm daytime changes and export research masks with an observation-only scoring path."""

import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from module1 import consensus
from module1.native_validation import save
from module1.observations import Window
from module1.rule import timestamp_text
from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import (fusion,inputs,joint,point_detector as point,point_policy as policy,
               point_replay as base,point_study as study,report,target_metrics,weak_target)


MODES = ("protected","adaptive","confirmed")


def lock(root):
    return base.folder(root)/"point_product_lock.json"


def signature(root):
    policy.checked(root)
    return dict(parent=sha256(policy.path(root)),source=sha256(Path(__file__)),modes=list(MODES),
                scope="Confirm 35% day promotions with either the point or legacy head. "
                "Keep native cells supported by both. Retrospective comparison only.")


def confirm(native,proposal,legacy,centers,values):
    """No replacement without support for the incoming point and permission to drop an old one."""
    if any(x.shape!=native.shape or x.sum()!=native.sum() for x in (proposal,legacy,centers)):
        raise ValueError("Confirmation requires matched decisions")
    add = np.flatnonzero(proposal & ~native & (legacy | centers))
    drop = np.flatnonzero(native & ~proposal & ~(legacy & centers))
    n = min(len(add),len(drop))
    retained = native.copy()
    retained.flat[add[np.argsort(-values.flat[add],kind="stable")[:n]]] = True
    retained.flat[drop[np.argsort(values.flat[drop],kind="stable")[:n]]] = False
    return retained


class Detector(policy.Detector):
    def __init__(self,root):
        super().__init__(root,"protected")
        if read(lock(root))!=signature(root):
            raise ValueError("Changed operating rule")
        self.mode = "confirmed"
        self.lock = sha256(lock(root))
        self.centers = {"point":point.load(root)["point"]}

    def evidence(self,view,band,phase,ids):
        heads = {k:self.models[phase][k] for k in ("mix","previous")}
        scores = weak_target.evidence(view,band,self.guide,heads,ids)
        if phase=="day":
            x = point.fields(view["temperature"],band,view["eligible"],view["temporal"],view["edge"],phase,"cpu")
            scores["point"] = point.predict(self.centers,joint.stack([x]))["point"][0].flat[ids]
        return scores

    def decisions(self,b,phase,scores):
        native,plane,_ = fusion.selection(b,{},"native",0.)
        if not b.k:
            return dict.fromkeys(("native",*MODES),native),plane
        # This detector has no access to the identity or coordinates of comparator alerts.
        legacy = np.full(len(b.ids),-np.inf)
        legacy[b.pool] = .65*b.base[b.pool]+.35*weak_target.ranks(scores["previous_guided"][b.pool],b.k)
        rank = weak_target.ranks(scores["mix_parent"],b.k)
        if phase=="night":
            score = .35*b.base+.65*rank if b.k<=self.cutoff else legacy
            plane.flat[b.ids] = score
            result = dict.fromkeys(MODES,base.top(b,score))
        else:
            score = .65*b.base+.35*rank
            plane.flat[b.ids] = score
            broad = base.top(b,score)
            centers = base.top(b,.35*b.base+.65*weak_target.ranks(scores["point"],b.k))
            restricted = confirm(native,broad,base.top(b,legacy),centers,plane)
            result = dict(protected=native,adaptive=broad,confirmed=restricted)
        return dict(result,native=native),plane

    def select(self,raw,a,maps,domain,k,phase,win_stats):
        b = fusion.budget(maps,domain,k)
        scores = self.evidence(dict(a,temperature=raw.c07.temperature),raw.c13,phase,b.ids) if k else {}
        flags,values = self.decisions(b,phase,scores)
        win_stats.update(point_lock=self.lock,pool=int(np.isfinite(values).sum()),branch=self.mode,
                         score_kind="Pre-confirmation ranking score",sparse_limit=self.cutoff)
        return flags[self.mode],values,flags["native"]


class Catalog:
    """Preserve original navigation, support, acquisition time and grid missing-value codes."""
    def __init__(self,out):
        f = out/"data/fire_2km.npz"
        self.geometry = sha256(f)
        if self.geometry!=read(out/"product_2km.json")["files"][f.name]:
            raise ValueError("Different native grid")
        with np.load(f,allow_pickle=False) as src:
            self.data = {k:src[k] for k in src.files if k not in ("fire","score")}
        g = self.data
        self.index = {(t,int(y),int(x)):i for i,(t,(y,x)) in enumerate(zip(g["scan_utc"],g["origin"],strict=True))}
        for name in MODES:
            g[name] = np.where(g["native_fire"]==255,255,0).astype("u1")
        self.points = []

    def append(self,c,flags):
        g = self.data
        core,win = Window(**c["core"]),Window(**c["window"])
        t = c["scan_utc"]
        i = self.index.pop((t,core.row,core.col))
        y,x = core.row-win.row,core.col-win.col
        sl = np.s_[y:y+128,x:x+128]
        if not np.array_equal(flags["native"][sl],g["native_fire"][i]==1):
            raise ValueError("Different native output")
        for name in MODES:
            mask = flags[name][sl]
            if mask.sum()!=flags["native"].sum() or np.any(g[name][i][mask]==255):
                raise ValueError("Moved a point outside its core")
            g[name][i][mask] = 1
        for u,v in zip(*np.nonzero(np.logical_or.reduce([flags[k][sl] for k in MODES])),strict=True):
            j = i,u,v
            self.points.append(dict(scan_utc=t,line_utc=timestamp_text(float(g["line_time_s"][j])),
                row_2km=int(core.row+u),col_2km=int(core.col+v),latitude=round(float(g["latitude"][j]),6),
                longitude=round(float(g["longitude"][j]),6),phase=c["phase"],stage=c["stage"],region=c["region"],
                cloud_edge=int(g["cloud_edge"][j]),also_native=int(g["native_fire"][j]),
                **{k:int(g[k][j]) for k in MODES}))

    def export(self,tmp):
        if self.index or len(self.data["origin"])!=392:
            raise ValueError("Missing registered core")
        n = int((self.data["native_fire"]==1).sum())
        if any(sum(p[k] for p in self.points)!=n for k in MODES):
            raise ValueError("Catalog and raster differ")
        points = sorted(self.points,key=lambda p:(p["scan_utc"],p["row_2km"],p["col_2km"]))
        report.write(tmp,"point_candidates",points)
        np.savez_compressed(tmp/"point_2km.npz",**self.data)
        return dict(geometry=self.geometry,per_mode=n,union=len(points),nominal_km=2,cores=392)


def summarize(panels):
    results = []
    for (panel,budget,stage),rows in sorted(study._groups(panels).items()):
        if stage=="train":
            continue
        dates = sorted({date for date,_,_ in rows})
        compare = ("native","adaptive","fhs") if budget=="fhs" else ("native","adaptive")
        by_date = {k:[Counter() for _ in dates] for k in ("confirmed",*compare)}
        for (date,_,_),row in rows.items():
            for arm,days in by_date.items():
                days[dates.index(date)].update(row["methods"][arm]["counts"])
        metrics = ("weak_exact","weak_near","exact","one_cell","background_alerts","edge_weak_exact")
        factors = {key:target_metrics.FACTORS[key] for key in metrics}
        for baseline in compare:
            u,v = Counter(),Counter()
            for day,control in zip(by_date["confirmed"],by_date[baseline],strict=True):
                u.update(day)
                v.update(control)
            changes = report.effect({"confirmed":1,baseline:-1},by_date,report.weights(len(dates)),
                                    factors=factors,leave_one_out=True)
            results.append(dict(panel=panel,budget=budget,stage=stage,control=baseline,alerts=u["alerts"],
                days=len(dates),weak_reference=u["weak_reference"],**{m:u[m] for m in metrics},
                **{"control_"+m:v[m] for m in metrics},**changes,**report.turnover(rows,"confirmed",baseline)))
    return results


def export(root,refs):
    detector = Detector(root)
    out = base.folder(root)
    old = policy.panels(root)
    catalog = Catalog(out)
    panels = {}
    for cohort in ("season","march","transfer"):
        groups = defaultdict(lambda:defaultdict(list))
        for c,a in base.records(root,refs,cohort):
            phase,key = c["phase"],c["key"]
            ids = np.flatnonzero(a["native"])
            budget_names = ("released",) if cohort=="transfer" else ("released","fhs")
            raw = detector.evidence(a,inputs.restore(a,"c13_"),phase,ids) if any(a[k].any() for k in budget_names) else {}
            for budget in budget_names:
                domain = a["native" if budget=="released" else "common"]
                maps = {k:a[k] for k in consensus.SOURCES}
                b = fusion.budget(maps,domain,int(a[budget].sum()))
                ix = np.searchsorted(ids,b.ids)
                if not np.array_equal(ids[ix],b.ids):
                    raise ValueError("Mismatched domain")
                flags,_ = detector.decisions(b,phase,{k:v[ix] for k,v in raw.items()})
                if budget=="released" and cohort!="transfer":
                    catalog.append(c,flags)
                row = study.score_batch(c,a,budget,dict(flags,**{budget:a[budget]}))
                groups[key,budget][c["scan_utc"]].append(row)
        result = study.align(root,cohort,groups)
        for key,budgets in result.items():
            for budget,scans in budgets.items():
                for t,row in scans.items():
                    for arm in ("native","adaptive","protected",budget):
                        if row["methods"][arm]["alarms"]!=old[key][budget][t]["methods"][arm]["alarms"]:
                            raise ValueError("Policy does not reproduce the locked controls")
        panels.update(result)
        print("Verified",cohort,flush=True)
    with TemporaryDirectory(dir=out/"data") as t:
        tmp = Path(t)
        meta = catalog.export(tmp)
        report.write(tmp,"point_confirmation",summarize(panels))
        payload = dict(independent=False,lock=detector.lock,panels=panels)
        (tmp/"point_confirmed.json").write_text(json.dumps(payload,allow_nan=False,separators=(",",":")),encoding="utf8")
        save(tmp/"point_product.json",dict(**meta,lock=detector.lock,independent=False,
             files={p.name:sha256(p) for p in sorted(tmp.iterdir())}))
        for f in tmp.iterdir():
            dest = (out/"data" if f.suffix==".npz" or f.name=="point_confirmed.json" else out)/f.name
            base.install(f,dest)
    print(meta,flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root","refs"):
        cli.add_argument("--"+k,type=Path,required=True)
    cli.add_argument("--freeze",action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.freeze:
        save(lock(args.root),signature(args.root))
    else:
        export(args.root,args.refs)
