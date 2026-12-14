"""Paired FRP, background, turnover, timing and location checks for the locked replays."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from module1.native_validation import save
from module1.observations import FULL_SIZE
from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import (report, strata, task_replay, task_study, weak_fire as weak, weak_strength as strength,
               weak_guard as guard, weak_retention as retention, weak_study as first)


def verify_replay(root,refs):
    """Recompute decisions and scan matches, leaving the older locks and scored files in place."""
    retention.checked(root)
    guide,models = weak.load(root)
    out = weak.folder(root)
    data = out/"data"
    lock = first.checked(root)
    if sha256(data/"crossed.json")!=read(out/"crossed_summary.json")["data"]:
        raise ValueError("Quota control changed")
    archive = read(data/"crossed.json")["panels"]
    for cohort in ("season","march"):
        panels,labels = guard.original(root,cohort)
        positions = read(data/("positions.json" if cohort=="march" else "seasonal_positions.json"))["panels"]
        groups = defaultdict(lambda:defaultdict(list))
        for c,a,_,temps in task_replay.cases(root,refs,cohort):
            key,t,p = c["key"],c["scan_utc"],c["phase"]
            choices = {name:(name,weak.GAIN) for name in first.ARMS}
            choices.update(native=("native",0.),selected=lock["phases"][p]["chosen"],
                           gentle=("priority_guided",.05),strong=("priority_guided",.35))
            for budget in ("released","fhs"):
                previous = archive[key][budget][t]["methods"]
                row = first.paired(c,a,temps,models[p],guide,labels[key][t],budget,choices,previous)
                groups[key,budget][t].append(row)
        rebuilt = {}
        for (key,budget),rows in groups.items():
            rebuilt.setdefault(key,{})[budget] = task_study.align(rows,positions.get(key,{}))
        if json.loads(json.dumps(rebuilt,allow_nan=False))!=panels:
            raise ValueError("First replay changed")
        print("All first-pass counts, positions, controls and alarms reproduced:",cohort,flush=True)
        guard.run(root,refs,cohort)
        retention.run(root,refs,cohort)
        strength.run(root,refs,cohort)


FACTORS = dict(report.FACTORS,faint_exact="faint_reference",low_exact="low_reference")
STUDIES = ("priority_guided","persist_guided","retain_guided","stronger_guided",
           "boost_guided","confirm_guided","full_guided")
FOCUS = ("native","selected","snapshot_parent","multi_parent","binary_guided","multi_guided",
         "priority_parent","priority_cubic","priority_spatial","priority_frozen","priority_task",
         "agree_guided","persist_parent","persist_cubic","persist_spatial","adjacent_guided","both_guided",
         "allocation","allocation_parent","allocation_cubic","allocation_guided",
         "boost_parent","boost_cubic","boost_spatial","pure_guided","wide_guided","gentle",*STUDIES)
COUNTS = ("cores","eligible","alerts","reference","exact","one_cell","weak_reference","weak_exact",
          "faint_reference","faint_exact","low_reference","low_exact","background","background_alerts",
          "uncertain","modis_reference","modis_exact","modis_one_cell","edge_reference","edge_exact",
          "near_time_reference","near_time_exact","weak_zero_budget","pool_weak","pool_weak_upper","full_weak_upper")


def combine(root,cohort):
    """Join only nested locks. Every comparison uses the very same scan and reference IDs."""
    retention.checked(root)
    strength.checked(root)
    panels,labels = retention.previous(root,cohort)
    folder = weak.folder(root)/"data"
    last = read(folder/f"retention_{cohort}.json")
    if (last["lock"]!=sha256(retention.path(root)) or last["guard"]!=sha256(folder/f"guard_{cohort}.json")
            or last["independent"] is not False):
        raise ValueError("Different retention or guard results")
    more = read(folder/f"strength_{cohort}.json")
    if (more["lock"]!=sha256(strength.path(root)) or more["first"]!=sha256(folder/f"weak_{cohort}.json")
            or more["independent"] is not False):
        raise ValueError("Different matched strength experiment")
    for panel,groups in panels.items():
        for budget,scans in groups.items():
            for stamp,row in scans.items():
                extra = last["panels"][panel][budget][stamp]
                if set(extra)!=set(retention.ARMS):
                    raise ValueError("Incomplete retention replay")
                row["methods"].update(extra)
                matched = more["panels"][panel][budget][stamp]
                if (set(matched)!=set(strength.ARMS+strength.EXTRAS)
                        or matched["boost_guided"]["alarms"]!=row["methods"]["strong"]["alarms"]):
                    raise ValueError("Different fixed sensitivity arm")
                row["methods"].update(matched)
                row["faint"] = [i for i in row["weak"] if labels[panel][stamp][str(i)]["frp_mw"]<3]
                row["low"] = sorted(set(row["weak"])-set(row["faint"]))
                k = row["methods"][budget]["counts"]["alerts"]
                for result in row["methods"].values():
                    u = result["counts"]
                    alarms = set(result["alarms"])
                    if (u["alerts"]!=k or len(alarms)!=k or u["weak_exact"]!=u["faint_exact"]+u["low_exact"]
                            or u["exact"]+u["uncertain"]+u["background_alerts"]!=k
                            or any(u[q+"_reference"]!=len(row[q]) or
                                   u[q+"_exact"]!=len(alarms.intersection(row[q])) for q in ("faint","low","modis"))):
                        raise ValueError(f"Unpaired scan {panel} {stamp} {budget}")
    return panels,labels


def contrasts(budget):
    pairs = [(x,"native") for x in FOCUS if x!="native"] + [
        ("multi_parent","snapshot_parent"),("multi_guided","snapshot_guided"),
        ("multi_guided","binary_guided"),("priority_guided","multi_guided"),
        ("priority_guided","binary_guided"),("snapshot_guided","snapshot_spatial"),
        ("priority_guided","priority_frozen"),("priority_guided","priority_task"),
        ("agree_guided","priority_guided"),("persist_guided","agree_guided"),
        ("persist_guided","priority_guided"),("both_guided","persist_guided"),
        ("retain_guided","persist_guided"),("stronger_guided","persist_guided"),
        ("boost_guided","priority_guided"),("boost_cubic","priority_cubic"),
        ("boost_parent","priority_parent"),("confirm_guided","boost_guided"),
        ("full_guided","boost_guided"),("wide_guided","pure_guided"),("pure_guided","boost_guided"),
        ("allocation_guided","allocation"),("allocation_guided","priority_guided"),
        ("allocation_guided","allocation_parent"),("allocation_guided","allocation_cubic"),
        ("allocation_cubic","priority_cubic"),("allocation_parent","priority_parent")]
    pairs += [(m,m.replace("guided",b)) for m in STUDIES for b in ("parent","cubic","spatial")]
    pairs += [(f"s{s}_guided",f"s{s}_cubic") for s in weak.SEEDS]
    pairs += [(m,"fhs") for m in ("native","selected",*STUDIES,"priority_cubic")] if budget=="fhs" else [
        ("native","released"),("priority_guided","released"),("persist_guided","released")]
    for a,b in pairs:
        yield a,b,{a:1,b:-1}
    yield "interaction_detector_quota","difference_of_differences",dict(
        allocation_parent=1,allocation=-1,priority_parent=-1,native=1)
    yield "interaction_guide_quota","difference_of_differences",dict(
        allocation_guided=1,allocation_cubic=-1,priority_guided=-1,priority_cubic=1)


def rate(n,d):
    return 100*n/d if d else None


def analyze(tables,key,budget,stage,scans):
    dates = sorted({t[:10] for t in scans})
    context = dict(panel=key,budget=budget,stage=stage)
    group = dict(**context,days=len(dates),scans=len(scans))
    draws = report.weights(len(dates))
    methods = next(iter(scans.values()))["methods"]
    by_date = {name:[Counter() for day in dates] for name in methods}
    for stamp,record in scans.items():
        for name in methods:
            by_date[name][dates.index(stamp[:10])].update(record["methods"][name]["counts"])
    for name,series in by_date.items():
        t = Counter()
        for d,value in zip(dates,series,strict=True):
            t.update(value)
            if name in (*FOCUS,budget):
                tables["daily"].append(dict(**context,date=d,arm=name,**{k:value[k] for k in COUNTS[:18]}))
        rates = {k+"_pct":rate(t[k],t[v]) for k,v in FACTORS.items()}
        data = {k:t[k] for k in COUNTS if not name.startswith("allocation") or k not in COUNTS[-4:]}
        if name in strength.ARMS+strength.EXTRAS:
            data.update({k:v for k,v in t.items() if k.startswith(("faint_","low_","outside"))})
        tables["counts"].append(dict(**group,arm=name,**data,**rates,
              background_per_10000=10000*t["background_alerts"]/t["background"] if t["background"] else None,
              matches_per_100_alerts=rate(t["exact"],t["alerts"])))
    if stage=="train":
        return
    for arm,control,terms in contrasts(budget):
        changes = report.turnover(scans,arm,control,subsets=("positive","weak","faint","low","modis")) if len(terms)==2 else {}
        effect = report.effect(terms,by_date,draws,factors=FACTORS,leave_one_out=True)
        tables["effects"].append(dict(**group,arm=arm,control=control,**changes,**effect))
    if key.endswith("_day"):
        designs = {"priority":("native","priority_cubic","priority_guided"),
                   "boost":("native","boost_cubic","boost_guided"),
                   "guard":("native","persist_cubic","persist_guided")}
        if budget=="fhs":
            designs["official"] = ("fhs","native","persist_guided")
        for row in report.locations(key,budget,scans,dates,draws,designs=designs):
            tables["locations"].append(dict(stage=stage,**row))


def decision(effects):
    """Apply the registered no-harm and date stability requirements without ranking variants."""
    night = {(r["panel"],r["stage"],r["arm"],r["control"]):r for r in effects
             if r["budget"]=="released" and r["panel"].endswith("_night")}
    result = {}
    for arm in STUDIES:
        failed = []
        for panel,stage in (("season_night","calibration"),("season_night","development"),
                            ("S-NPP_night","retrospective"),("NOAA-20_night","retrospective")):
            base = night[panel,stage,arm,"native"]
            prefix = f"{panel}/{stage}/"
            for metric in ("faint_exact","low_exact","exact","one_cell","background_alerts"):
                if base[metric+"_delta"]*(1 if metric!="background_alerts" else -1)<0:
                    failed.append(prefix+metric)
            if stage!="retrospective":
                continue
            if base["weak_exact_delta"]<=0:
                failed.append(prefix+"no weak gain")
            for control in ("parent","cubic"):
                diff = night[panel,stage,arm,arm.replace("guided",control)]
                if diff["weak_exact_delta"]<=0:
                    failed.append(prefix+control+"/no gain")
                if diff["weak_exact_leave_min"] is None or diff["weak_exact_leave_min"]<=0:
                    failed.append(prefix+control+"/leave-one-day-out")
                if diff["weak_exact_lo"] is None or diff["weak_exact_lo"]<=0:
                    failed.append(prefix+control+"/interval")
        result[arm] = dict(meets_all=not failed,failed=failed)
    return result


def product_check(root,family,expected):
    """Read both exports back and verify cell, line, phase, score, coordinates and missing values."""
    from . import catalog, deployment, product
    from module1.rule import timestamp_text
    import csv

    out = weak.folder(root)
    receipt = out/f"{family}_product.json"
    manifest = read(receipt)
    lock,mode = (guard.path(root),"night_persist") if family=="weak" else (strength.path(root),"night_boost")
    if (manifest["ranking"]!=sha256(lock) or manifest["source"]!=sha256(Path(catalog.__file__))
            or manifest["adapter"]!=sha256(Path(deployment.__file__)) or manifest["grid"]!=sha256(Path(product.__file__))
            or manifest["independent"] is not False or manifest["method"]!=mode):
        raise ValueError("Unregistered product adapter")
    for name,digest in manifest["files"].items():
        if sha256((out/"data" if name.endswith(".npz") else out)/name)!=digest:
            raise ValueError("Changed product "+name)
    with np.load(out/"data"/f"{family}_2km.npz",allow_pickle=False) as archive:
        fire,native = archive["fire"],archive["native_fire"]
        valid = fire!=255
        phase,score = archive["phase"],archive["score"]
        time,origin = archive["scan_utc"],archive["origin"]
        if (fire.shape!=(392,128,128) or len(set(time))!=91 or not np.isin(fire,(0,1,255)).all()
                or not np.isin(native,(0,1,255)).all() or not np.array_equal(native!=255,valid)
                or not np.array_equal(valid,np.isin(phase,(1,2))) or (fire[phase==1]!=native[phase==1]).any()
                or not np.array_equal(np.isfinite(score),fire==1)
                or np.any((fire==1).sum((1,2))!=(native==1).sum((1,2)))):
            raise ValueError("Unpaired or invalid product raster")
        raster = {}
        lat,lon,edge,clock = (archive[x] for x in ("latitude","longitude","cloud_edge","line_time_s"))
        for i,y,x in zip(*np.nonzero(fire==1),strict=True):
            key = time[i],(origin[i,0]+y)*FULL_SIZE+origin[i,1]+x
            raster[key] = (float(score[i,y,x]),float(lat[i,y,x]),float(lon[i,y,x]),int(edge[i,y,x]),
                           timestamp_text(clock[i,y,x]),"day" if phase[i,y,x]==1 else "night")
    if set(raster)!=expected or len(raster)!=(fire==1).sum():
        raise ValueError("Duplicate or unmatched observed alerts")
    with (out/f"{family}_2km.csv").open(encoding="utf8") as stream:
        for record in csv.DictReader(stream):
            key = record["scan_utc"],int(record["row_2km"])*FULL_SIZE+int(record["col_2km"])
            point = raster.pop(key)
            values = [float(record[k]) for k in ("score","latitude","longitude")]
            if (not np.allclose(values,point[:3],rtol=0,atol=1e-6)
                    or (int(record["cloud_edge"]),record["line_utc"],record["phase"])!=point[3:]):
                raise ValueError("Product table does not reproduce raster")
    if raster:
        raise ValueError("Missing candidate rows")
    return dict(cores=len(time),scans=len(set(time)),alerts=len(expected),valid=int(valid.sum()),
                replacements=int(((fire==1)&(native==0)).sum()),manifest=sha256(receipt))


def run(root):
    out = weak.folder(root)
    tables = defaultdict(list)
    files = {}
    expected = defaultdict(set)
    for cohort in ("season","march"):
        panels,labels = combine(root,cohort)
        for kind in ("weak","guard","retention","strength"):
            f = out/"data"/f"{kind}_{cohort}.json"
            files[f.name] = sha256(f)
        for key,groups in panels.items():
            for budget,rows in groups.items():
                for stage in sorted({v["stage"] for v in rows.values()}):
                    part = {t:v for t,v in rows.items() if v["stage"]==stage}
                    reference = {key:{t:labels[key][t] for t in part}}
                    subsets = strata.summarize({key:{budget:part}},reference)
                    tables["strata"].extend(dict(stage=stage,**s) for s in subsets
                                            if s["method"] in (*FOCUS,budget))
                    analyze(tables,key,budget,stage,part)
                if budget=="released":
                    for family,night in (("weak","persist_guided"),("boost","boost_guided")):
                        arm = "native" if key.endswith("_day") else night
                        expected[family].update((t,i) for t,r in rows.items() for i in r["methods"][arm]["alarms"])
    product = {family:product_check(root,family,cells) for family,cells in expected.items()}
    gates = decision(tables["effects"])
    with TemporaryDirectory(dir=out/"data") as tmp:
        temp = Path(tmp)
        hashes = {k:report.write(temp,"weak_"+k,v) for k,v in tables.items()}
        save(temp/"weak_summary.json",dict(independent=False,unit="Observed scan-cell. Distinct satellites kept apart.",
             march="Ten previously examined UTC dates, grouped paired multinomial bootstrap, seed 0.",
             draws=report.BOOTSTRAP_DRAWS,files=files,tables=hashes,product=product,criteria=gates,
             source={p.name:sha256(p) for p in (Path(__file__),Path(report.__file__),Path(strata.__file__))},
             locks={p.name:sha256(p) for p in (first.path(root),guard.path(root),retention.path(root),strength.path(root))}))
        for path in temp.iterdir():
            target = out/path.name
            if target.exists() and sha256(path)!=sha256(target):
                raise ValueError("Would replace a different result: "+target.name)
        for path in temp.iterdir():
            target = out/path.name
            if not target.exists():
                path.rename(target)
    print(product,{arm:v["meets_all"] for arm,v in gates.items()})
    print({name:len(rows) for name,rows in tables.items()})


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root","refs"):
        cli.add_argument("--"+k,type=Path,required=True)
    cli.add_argument("--verify-replay",action="store_true",help="Recompute all trials before reporting")
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.verify_replay:
        verify_replay(args.root,args.refs)
    run(args.root)
