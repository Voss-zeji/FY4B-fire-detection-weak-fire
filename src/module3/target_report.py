"""Report the locked weak-only study and rebuild the selected 2 km product without using reference labels."""

import argparse
from collections import Counter,defaultdict
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

from module1 import consensus
from module1.native_validation import save
from module1.observations import FULL_SIZE, Window
from module1.rule import timestamp_text,write_records
from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import inputs, report, target_cloud as cloud, target_metrics as metrics, target_study as study, weak_fire as weak


PAIRS = (("mix_guided","context_guided"),("context_parent","instant_parent"),
         ("context_guided","instant_guided"),("mix_guided","restricted"),("mix_guided","boost"),
         ("edge_guided","mix_guided"),("edge_cubic","mix_cubic"),("edge_cubic","boost"),
         ("edge_cubic","mix_guided"),("edge_guided","edge_restricted"),
         ("robust_guided","edge_guided"),("edge_guided","edge_parent"),
         ("edge_guided","edge_cubic"),("edge_guided","edge_spatial"),
         ("mix_guided","mix_parent"),("mix_guided","mix_cubic"),("mix_guided","mix_spatial"))
FOCUS = ("native","boost","mix_guided","mix_cubic","edge_cubic","edge_guided")
MEASURES = ("weak_exact","weak_near","faint_exact","low_exact","edge_weak_exact","background_alerts",
            "one_cell","exact","modis_exact")


def collect(tables,key,budget,stage,scans):
    tag = dict(panel=key,budget=budget,stage=stage)
    methods = next(iter(scans.values()))["methods"]
    for arm in methods:
        u = Counter()
        for row in scans.values():
            u.update(row["methods"][arm]["counts"])
        if (u["weak_exact"]!=u["faint_exact"]+u["low_exact"] or
                u["exact"]+u["background_alerts"]+u["uncertain"]!=u["alerts"]):
            raise ValueError("Non-additive support")
        rates = {k+"_pct":100*u[k]/u[v] if u[v] else None for k,v in metrics.FACTORS.items()}
        tables["counts"].append(dict(**tag,arm=arm,**u,**rates))
    if stage=="train":
        return
    shortlist = [(k,"native") for k in methods if k not in ("native",budget)]
    if budget=="fhs":
        shortlist += [(k,budget) for k in FOCUS]
    for arm,control in dict.fromkeys([*shortlist,*PAIRS]):
        t = metrics.summarize(scans,arm,control)
        fields = {k:v for k,v in t.items() if not k.startswith("daily_") and (
                   k.startswith(tuple(m+"_" for m in MEASURES)) or k.endswith(("_lost","_gained","_km"))
                   or k in ("arm","control","replaced","days","scans","weak_matched"))}
        tables["effects"].append(dict(**tag,**fields))
    for day in sorted({t[:10] for t in scans}):
        for arm in (*FOCUS,budget):
            t = Counter()
            for stamp,rec in scans.items():
                if stamp[:10]==day:
                    t.update(rec["methods"][arm]["counts"])
            columns = ("alerts","weak_reference","faint_reference","low_reference","edge_weak_reference",
                       "modis_reference","background","uncertain",*MEASURES)
            tables["daily"].append(dict(**tag,date=day,arm=arm,**{m:t[m] for m in columns}))


def verify_selection(root,panels):
    scans = panels["season_night"]["released"]
    rules = {}
    for trial,info in (("heat",study.checked(root,"heat")),("cloud",cloud.checked(root))):
        rule = study.choose(scans,trial)
        if rule!=info["policy"]:
            raise ValueError("Changed seasonal selection")
        arm = rule["night"]
        amounts = Counter()
        for batch in rule["totals"].values():
            amounts.update(batch[arm])
        rules[trial] = (amounts["weak_exact"],amounts["weak_near"],-amounts["background_alerts"])
    if max(rules,key=rules.get)!="cloud" or cloud.checked(root)["policy"]["night"]!="edge_cubic":
        raise ValueError("Different cross-round decision")
    return rules


def gate(tables,arm,control):
    results = []
    for row in tables["effects"]:
        if (row["arm"]!=arm or row["control"]!=control or row["budget"]!="released" or
                row["stage"]!="retrospective" or not row["panel"].endswith("_night")):
            continue
        passed = (row["weak_exact_delta"]>0 and row["faint_exact_delta"]>=0 and row["low_exact_delta"]>=0
                  and row["weak_near_delta"]>=0 and row["background_alerts_delta"]<=0
                  and row["weak_exact_leave_min"]>0 and row["weak_exact_lo"]>0)
        results.append(bool(passed))
    if len(results)!=2:
        raise ValueError("Incomplete paired test")
    return all(results)


def product(root,refs,panels,folder):
    """Reuse registered line clocks and geometry, then compare the independent CLI adapter to scored masks."""
    out = weak.folder(root)
    base = out/"data/fire_2km.npz"
    if sha256(base)!=read(out/"product_2km.json")["files"][base.name]:
        raise ValueError("Unregistered coordinate grid")
    with np.load(base,allow_pickle=False) as stored:
        grid = {k:stored[k] for k in stored.files if k not in ("score","fire")}
    original = grid["native_fire"]
    mask = np.where(original==255,255,0).astype("u1")
    score = np.full(mask.shape,np.nan)
    grid.update(fire=mask,score=score)
    detector = cloud.Detector(root,"selected")
    index = {(stamp,int(y),int(x)):i for i,(stamp,(y,x)) in enumerate(zip(grid["scan_utc"],grid["origin"],strict=True))}
    expected = {(t,z) for k,b in panels.items() for t,v in b["released"].items()
                for z in v["methods"][detector.routes[k.split("_")[-1]]]["alarms"]}
    observed = set()
    points = []
    for cohort in ("season","march"):
        for c,a in inputs.roster(root,refs,cohort):
            core,win = Window(**c["core"]),Window(**c["window"])
            stamp = c["scan_utc"]
            i = index.pop((stamp,core.row,core.col))
            raw = SimpleNamespace(c07=SimpleNamespace(temperature=a["temperature"]),c13=inputs.restore(a,"c13_"))
            budget = int(a["released"].sum())
            active,values,_ = detector.select(raw,a,{k:a[k] for k in consensus.SOURCES},a["native"],
                                              budget,c["phase"],win,{})
            y,x = np.nonzero(active)
            r,s = y+win.row-core.row,x+win.col-core.col
            if (budget!=len(y) or (original[i]==1).sum()!=budget or np.any(r<0) or np.any(s<0)
                    or np.any(r>=128) or np.any(s>=128) or np.any(original[i,r,s]==255)):
                raise ValueError("Wrong alert count or grid support")
            mask[i,r,s] = 1
            score[i,r,s] = values[y,x]
            for yy,xx in zip(r,s,strict=True):
                j = i,yy,xx
                row,col = int(core.row+yy),int(core.col+xx)
                observed.add((stamp,row*FULL_SIZE+col))
                points.append(dict(scan_utc=stamp,line_utc=timestamp_text(float(grid["line_time_s"][j])),
                    row_2km=row,col_2km=col,latitude=round(float(grid["latitude"][j]),6),
                    longitude=round(float(grid["longitude"][j]),6),phase=c["phase"],region=c["region"],
                    stage=c["stage"],branch=detector.routes[c["phase"]],score=float(score[j]),
                    cloud_edge=int(grid["cloud_edge"][j]),native=int(original[j])))
    if (len(mask)!=392 or index or observed!=expected or len(points)!=len(observed)
            or not np.array_equal(mask==1,np.isfinite(score))
            or not np.array_equal(mask[grid["phase"]==1],original[grid["phase"]==1])):
        raise ValueError("Reconstructed 2 km output differs from the locked route")
    points.sort(key=lambda x:(x["scan_utc"],x["row_2km"],x["col_2km"]))
    csv_path,raster = folder/"target_2km.csv",folder/"target_2km.npz"
    write_records(csv_path,points)
    np.savez_compressed(raster,**grid)
    with np.load(raster,allow_pickle=False) as test,csv_path.open(encoding="utf8") as handle:
        if not np.array_equal(test["fire"],mask) or list(csv.DictReader(handle))!=[
                {k:str(v) for k,v in row.items()} for row in points]:
            raise ValueError("Export did not round-trip")
    return dict(files={p.name:sha256(p) for p in (csv_path,raster)},geometry=sha256(base),branches=detector.routes,
                valid=int(np.sum(mask!=255)),alerts=len(points),replaced=int(np.sum((mask==1)&(original==0))),
                cores=len(mask),scans=len(set(grid["scan_utc"])),independent=False)


def run(root,refs):
    out = weak.folder(root)
    tables = defaultdict(list)
    panels = {}
    for cohort in ("season","march"):
        for key,budgets in cloud.load(root,cohort).items():
            panels[key] = budgets
            for budget,rows in budgets.items():
                for stage in sorted({r["stage"] for r in rows.values()}):
                    collect(tables,key,budget,stage,{stamp:r for stamp,r in rows.items() if r["stage"]==stage})
    selection = verify_selection(root,panels)
    gates = {a+" vs "+b:gate(tables,a,b) for a,b in
             (("edge_cubic","native"),("mix_guided","native"),("edge_guided","native"),
              ("mix_guided","mix_cubic"),("edge_guided","edge_cubic"))}
    with TemporaryDirectory(dir=out/"data") as tmp:
        folder = Path(tmp)
        hashes = {k:report.write(folder,"target_"+k,rows) for k,rows in tables.items()}
        receipt = product(root,refs,panels,folder)
        locks = [study.path(root,k) for k in ("heat","cloud")]+[cloud.path(root)]
        replays = [study.cache(root,k,c) for k in ("heat","cloud") for c in ("season","march")]
        save(folder/"target_summary.json",dict(independent=False,product=receipt,seasonal_merit=selection,
             tables=hashes,requirements=gates,script=sha256(Path(__file__)),
             inputs={p.name:sha256(p) for p in locks+replays},
             note="Second round uses target_cloud_pairing.json. Initial cloud preflight was rejected. "
                  "Both rounds use the same previously examined dates. No independent acceptance."))
        for path in folder.iterdir():
            dest = (out/"data" if path.suffix==".npz" else out)/path.name
            if dest.exists() and sha256(dest)!=sha256(path):
                raise ValueError("Conflicting report "+path.name)
        for path in folder.iterdir():
            dest = (out/"data" if path.suffix==".npz" else out)/path.name
            if not dest.exists():
                path.rename(dest)
    print(receipt,gates)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root","refs"):
        cli.add_argument("--"+k,type=Path,required=True)
    cli.add_argument("--verify-replay",action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.verify_replay:
        for cohort in ("season","march"):
            study.replay(args.root,args.refs,"heat",cohort)
            cloud.replay(args.root,args.refs,cohort)
    run(args.root,args.refs)
