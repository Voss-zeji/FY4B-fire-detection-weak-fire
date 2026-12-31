"""Paired historical replay of a locked residual update against its actual parent."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import (coverage_data as data, coverage_models as nets, coverage_confirm as legacy,
               fire_f1 as f1, f1_progression as steps, isolated_evaluation as audit,
               isolated_fire as point, isolated_train as train, phase_selection as phase,
               thermal_residual as thermal, report)


def locked(root):
    folder, store = thermal.folders(root)
    model = phase.Detector(root)
    base, pool = phase.registry(root)
    route = read(folder/"phases.json")
    for session in (base,route):
        for key,expected in session["tables"].items():
            if sha256(folder/(key+".csv")) != expected:
                raise ValueError("Changed training table")
    current = base["selected"]
    with (folder/"pairs.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    for i,row in enumerate(rows):
        if i:
            pool = {}
            for j,p in enumerate(f1.PHASES):
                name = f'specialist{base["attempts"]+2*i+j-1:03d}.json'
                if sha256(store/name)!=route["records"][name]:
                    raise ValueError("Changed phase trial")
                result = read(store/name)
                pool[p] = [dict(**h,round=result["round"],file=result["file"],sha256=result["sha256"])
                           for h in result["options"]]
        if not any(pool.values()):
            if row["passed"]!="False":
                raise ValueError("Empty candidate")
            continue
        proposal,decision = steps.choose(current,pool)
        if str(decision["passed"])!=row["passed"] or abs(decision["delta"]-float(row["delta"]))>5.1e-9:
            raise ValueError("Incorrect improvement decision")
        if decision["passed"]:
            current = proposal
    if current!=model.heads:
        raise ValueError("Inconsistent selected phases")
    return model


def raw_checks(root,model,cube):
    _,store = thermal.folders(root)
    checks = {}
    for p in f1.PHASES:
        folder = store/("example_"+p)
        file = folder/"fire_2km.npz"
        record = read(folder/"summary.json")["product"]
        if (record["coverage_lock"]!=model.lock or record["mode"]!="coverage_residual"
                or record["sha256"]!=sha256(file)):
            raise ValueError("Wrong raw replay")
        with np.load(file,allow_pickle=False) as grid:
            row,col = grid["origin"]
            fire = grid["fire"]
            for x in range(0,fire.shape[1],128):
                i, = np.flatnonzero((cube["stamp"]==str(grid["scan_utc"])) & (cube["phase"]==p)
                                    & (cube["row"]==row) & (cube["col"]==col+x))
                sl = np.s_[:,x:x+128]
                hit = fire[sl]==1
                np.testing.assert_array_equal(fire[sl]!=255,cube["native"][i])
                np.testing.assert_array_equal(hit,cube["issued"][i])
                np.testing.assert_array_equal(grid["score"][sl][hit],cube["score"][i][hit])
        checks[p] = {k:record[k] for k in ("valid","alerts","entry","sha256")}
    return checks


def march(root,model,prior):
    _,store = thermal.folders(root)
    _,parent = point.folders(root)
    if sha256(parent/"march.npz")!=prior["archive"]:
        raise ValueError("Changed previous March scores")
    old = audit.read_cube(parent/"march.npz")
    roles = ("march_other","spatial")
    path, log = store/"march.npz",store/"march.json"
    if not log.exists():
        if path.exists():
            raise FileExistsError("Partial March archive")
        records, scores = legacy.predict(root,model,roles)
        legacy.runner.assess(records,scores,model.cutoffs)
        legacy.archive(path,records,scores,model.cutoffs)
        data.write(log,dict(selection=model.lock,archive=sha256(path)))
    else:
        records = data.items(root,roles)
    if read(log)!=dict(selection=model.lock,archive=sha256(path)):
        raise ValueError("Inconsistent March snapshot")
    cube = audit.read_cube(path)
    for name in ("stamp","phase","row","col","common","native"):
        np.testing.assert_array_equal(cube[name],old[name])
    meta = read(data.output(root)/"split.json")
    subset = {z["case"]["name"]:z["role"] for z in meta["windows"] if z["role"] in roles}
    cases, targets, groups = [],[],[]
    for i,(c,a,_) in enumerate(records):
        core = c["core"]
        domain = cube["common"][i]
        sl = np.s_[16:144,16:144]
        if ((c["scan_utc"],core["row"],core["col"])!=(cube["stamp"][i],cube["row"][i],cube["col"][i])
                or not np.array_equal(domain,a["common"][sl])):
            raise ValueError("Mismatched owned domain")
        pos = domain & a["positive"][sl]
        y = np.where(a["background"][sl],0,-1)
        power = a["frp"][sl][pos]
        if not np.isfinite(power).all() or (power<=0).any():
            raise ValueError("Invalid FRP")
        y[pos] = np.searchsorted([3.,10.],power,side="right")+1
        y[~domain] = -2
        cases.append(dict(c,window=core))
        targets.append(y)
        groups.append(("march",subset.pop(c["name"])))
    if subset or len(cases)!=312:
        raise ValueError("Incomplete March dataset")
    results = audit.evaluate_windows(cases,targets,old["issued"],cube["issued"],cube["score"],groups)
    return results,raw_checks(root,model,cube)


def transfer(root,archive,model,prior):
    _,store = thermal.folders(root)
    _,source = point.folders(root)
    meta = read(source/"holdout.json")
    if (sha256(source/"holdout.json")!=prior["holdout"]
            or sha256(source/"holdout.npz")!=meta["archive"]):
        raise ValueError("Changed native reference archive")
    old = audit.read_cube(source/"holdout.npz")
    path, log = store/"holdout.npz",store/"holdout.json"
    if not log.exists():
        states = {}
        stream = train.extra_rows(root,archive,review=True)
        for i,(case,(_,row,y,digest)) in enumerate(zip(meta["cases"],stream,strict=True)):
            if case!=row[0] or meta["inputs"][case["name"]]!=digest:
                raise ValueError("Changed native window")
            np.testing.assert_array_equal(y,old[f"y{i}"])
            states[f"s{i}"] = model.score([row])[0]
        with path.open("xb") as f:
            np.savez_compressed(f,**states)
        data.write(log,dict(selection=model.lock,archive=sha256(path)))
    if read(log)!=dict(selection=model.lock,archive=sha256(path)):
        raise ValueError("Changed transfer replay")
    latest = audit.read_cube(path)
    before,after,targets,scores = [],[],[],[]
    for i,c in enumerate(meta["cases"]):
        p = c["phase"]
        before.append(old[f"s{i}"]>=model.parent_cuts[p])
        after.append(latest[f"s{i}"]>=model.cutoffs[p])
        scores.append(latest[f"s{i}"])
        targets.append(old[f"y{i}"])
    return audit.evaluate_windows(meta["cases"],targets,before,after,scores,[("native2026",)]*len(scores))


def run(root, archive):
    nets.runtime("cpu")
    out,store = thermal.folders(root)
    parent,_ = point.folders(root)
    prior = read(parent/"evaluation.json")
    model = locked(root)
    dest = out/"evaluation.json"
    if prior["decision"]!=sha256(parent/"decision.json"):
        raise ValueError("Previous decision changed")
    if dest.exists():
        doc = read(dest)
        if (doc["selection"]!=model.lock or doc["source"]!=sha256(Path(__file__))
                or any(sha256(out/(name+".csv"))!=value for name,value in doc["tables"].items())
                or any(sha256(store/name)!=value for name,value in doc["archives"].items())
                or doc["raw"]!=raw_checks(root,model,audit.read_cube(store/"march.npz"))):
            raise ValueError("Changed residual results")
        print("Verified",sha256(dest))
        return
    main,examples = march(root,model,prior)
    print("Raw examples verified",examples,flush=True)
    native = transfer(root,archive,model,prior)
    summary, days, pairs = (a+b for a,b in zip(main,native,strict=True))
    intervals = list(audit.uncertainty(days))
    with (parent/"summary.csv").open(encoding="utf8") as f:
        baseline = {(r["scope"],r["phase"]):r for r in csv.DictReader(f) if r["method"]=="isolated"}
    for row in summary:
        if row["method"]=="f1":
            prior_row = baseline[row["scope"],row["phase"]]
            if any(int(prior_row[k])!=row[k] for k in ("eligible","alerts","all_tp","faint_tp","iso_tp",
                                                       "weak_tp","iso_ref","faint_ref","weak_ref","all_ref","bg","unknown")):
                raise ValueError("Prior reference counts differ")
    # The historical helper names its two input arms f1 and isolated, in that order.
    for row in summary+days:
        row["method"] = {"f1":"isolated","isolated":"residual","same_count":"same_count"}[row["method"]]
    comparisons = []
    for r in summary:
        if r["phase"] != "pooled":
            continue
        group = {v["phase"]:v["joint"] for v in summary if v["method"]==r["method"] and v["scope"]==r["scope"]}
        comparisons.append(dict(scope=r["scope"],method=r["method"],macro=(group["day"]+group["night"])/2,
                                **group, **{k:r[k] for k in ("alerts","all_f1","faint_recall","iso_recall")}))
    with TemporaryDirectory(dir=store) as tmp:
        tables = {k:report.write(Path(tmp),k,v) for k,v in
                  (("summary",summary),("daily",days),("paired",pairs),("comparison",comparisons),("intervals",intervals))}
        for name in tables:
            (Path(tmp)/(name+".csv")).rename(out/(name+".csv"))
        data.write(dest,dict(source=sha256(Path(__file__)),selection=model.lock,tables=tables,raw=examples,
                             archives={p:sha256(store/p) for p in ("march.npz","holdout.npz")},
                             independent=False, direction="residual minus isolated, whole UTC days, 10000 draws, seed 19"))
    print(*[r for r in comparisons if r["method"]=="residual"],sep="\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--archive",type=Path,required=True)
    run(**vars(cli.parse_args()))
