"""Paired historical replay of frozen native-budget ranking against thermal residual."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import (budget_fire as fire, budget_train, isolated_rank, fire_f1, coverage_data as data, coverage_models as nets,
               isolated_evaluation as audit, isolated_fire as point, isolated_train as train,
               report, residual_review, thermal_residual as thermal)


CORE = np.s_[16:144,16:144]
COUNTS = ("eligible","alerts","all_tp","faint_tp","iso_tp","weak_tp","iso_ref",
          "faint_ref","weak_ref","all_ref","bg","unknown")


def checked(root):
    model = isolated_rank.Detector(root)
    folder, weights = fire.folders(root)
    if (sha256(folder/"protocol.json")!=model.spec["protocol"]
            or read(folder/"protocol.json")["trainer"]!=sha256(Path(budget_train.__file__))):
        raise ValueError("Changed training protocol")
    for spec in (model.spec,model.extra):
        if (any(sha256(folder/(k+".csv"))!=v for k,v in spec["tables"].items())
                or any(sha256(weights/k)!=v for k,v in spec["records"].items())):
            raise ValueError("Changed budget training records")
    out, store = thermal.folders(root)
    prior = read(out/"evaluation.json")
    if (prior["selection"] != model.parent.lock
            or prior["source"] != sha256(Path(residual_review.__file__))
            or any(sha256(out/(name+".csv")) != digest for name,digest in prior["tables"].items())):
        raise ValueError("Changed residual evaluation")
    for name in ("march","holdout"):
        path = store/(name+".npz")
        receipt = dict(selection=model.parent.lock,archive=sha256(path))
        if prior["archives"][name+".npz"] != receipt["archive"] or read(store/(name+".json")) != receipt:
            raise ValueError("Changed residual "+name+" archive")
    return model


def checked_prediction(new, score, parent, domain, old, core=None):
    if (new.dtype != bool or parent.dtype != bool or new.shape != domain.shape
            or score.shape != domain.shape or parent.shape != domain.shape
            or not np.isfinite(score).all() or (new & ~domain).any() or (parent & ~domain).any()):
        raise ValueError("Invalid budget prediction")
    previous = parent if core is None else parent[core]
    np.testing.assert_array_equal(previous,old)
    if int(new.sum()) > int(parent.sum()):
        raise ValueError("Native alert budget exceeded")


def burden(scope, case, old, new, common, iso, core=None, probe=None):
    sl = np.s_[:,:] if core is None else core
    before, after = old[sl],new[sl]
    return dict(scope=scope,phase=case["phase"],name=case["name"],scan_utc=case["scan_utc"],
                old_native=int(old.sum()),new_native=int(new.sum()),
                old_common=int((before&common).sum()),new_common=int((after&common).sum()),
                iso_ref=int(iso.sum()),iso_old=int((before&iso).sum()),iso_new=int((after&iso).sum()),
                iso_probe=int((probe[sl]&iso).sum()) if probe is not None else None)


def save(path, log, fields, receipt):
    with path.open("xb") as stream:
        np.savez_compressed(stream,**fields)
    data.write(log,dict(**receipt,archive=sha256(path)))


def march(root, model):
    _, old_store = thermal.folders(root)
    _, store = fire.folders(root)
    old = audit.read_cube(old_store/"march.npz")
    path, log = store/"march.npz",store/"march.json"
    creating = not log.exists()
    if creating and path.exists():
        raise FileExistsError("Partial budget March archive")
    if not creating and read(log) != dict(selection=model.lock,archive=sha256(path)):
        raise ValueError("Changed budget March archive")
    latest = None if creating else audit.read_cube(path)
    plan = read(data.output(root)/"split.json")
    subset = {z["case"]["name"]:z["role"] for z in plan["windows"]
              if z["role"] in ("march_other","spatial")}
    cases,targets,groups,scores,new_masks,details = [],[],[],[],[],[]
    fields = {}
    for i,row in enumerate(data.items(root,("march_other","spatial"))):
        c,a,_ = row
        core = c["core"]
        native,common = old["native"][i],old["common"][i]
        if ((c["scan_utc"],core["row"],core["col"],c["phase"])
                != (old["stamp"][i],old["row"][i],old["col"][i],old["phase"][i])
                or not np.array_equal(a["native"][CORE],native)
                or not np.array_equal(a["common"][CORE],common)
                or int(native.sum()) != int(a["native"].sum())):
            raise ValueError("Mismatched owned domain")
        pos = common & a["positive"][CORE]
        power = a["frp"][CORE][pos]
        if not np.isfinite(power).all() or (power<=0).any():
            raise ValueError("Invalid FRP")
        y = np.where(a["background"][CORE],0,-1)
        y[pos] = np.searchsorted([3.,10.],power,side="right")+1
        y[~common] = -2
        if creating:
            new,score,parent = model.predict(row,a["native"])
            fields[f"s{i}"],fields[f"b{i}"],fields[f"p{i}"] = score,new,parent
        else:
            score,new,parent = (latest[f"{k}{i}"] for k in ("s","b","p"))
        checked_prediction(new,score,parent,a["native"],old["issued"][i],CORE)
        probe = None
        if c["phase"]=="night":
            if creating:
                probe = model.predict(row,a["native"],probe=True)[0]
                fields[f"q{i}"] = probe
            else:
                probe = latest[f"q{i}"]
            if probe.sum()!=new.sum() or (probe&~a["native"]).any():
                raise ValueError("Changed specialist quota")
        if int(parent.sum()) != int(old["issued"][i].sum()):
            raise ValueError("Incomplete residual native alerts")
        case = dict(c,window=core)
        scopes = ("march",subset.pop(c["name"]))
        cases.append(case)
        targets.append(y)
        groups.append(scopes)
        scores.append(score[CORE])
        new_masks.append(new[CORE])
        # Post-lock diagnosis only. The same annular C07−C13 contrast as in the FY features.
        contrast = fire_f1.features([row],model.parent.guide)[0,13].numpy()[CORE]*3.
        details.append((case,parent,new,common,scopes,probe,contrast,a["temporal"][4:,16:144,16:144].sum(0)))
    if subset or len(cases)!=312:
        raise ValueError("Incomplete March dataset")
    if creating:
        save(path,log,fields,dict(selection=model.lock))
    outputs = audit.evaluate_windows(cases,targets,old["issued"],new_masks,scores,groups)
    burden_rows = []
    for (case,parent,new,common,scopes,probe,contrast,lags),iso in zip(details,point.isolated(cases,targets),strict=True):
        for scope in scopes:
            record = burden(scope,case,parent,new,common,iso,CORE,probe)
            record.update(iso_no_quota=record["iso_ref"] if not record["old_native"] else 0,
                          iso_cap=min(record["iso_ref"],record["old_native"]),
                          iso_lags_lt2=int((iso&(lags<2)).sum()),
                          iso_nonpositive=int((iso&(contrast<=0)).sum()),
                          iso_excess_gt1K=int((iso&(contrast>1.)).sum()))
            burden_rows.append(record)
    return outputs,burden_rows


def transfer(root, archive, model):
    native_out,native_store = point.folders(root)
    _, old_store = thermal.folders(root)
    _, store = fire.folders(root)
    native_prior = read(native_out/"evaluation.json")
    meta = read(native_store/"holdout.json")
    if (sha256(native_store/"holdout.json") != native_prior["holdout"]
            or sha256(native_store/"holdout.npz") != meta["archive"]):
        raise ValueError("Changed native reference archive")
    native = audit.read_cube(native_store/"holdout.npz")
    old = audit.read_cube(old_store/"holdout.npz")
    path, log = store/"holdout.npz",store/"holdout.json"
    creating = not log.exists()
    receipt = dict(selection=model.lock,cases=meta["cases"],inputs=meta["inputs"])
    if creating and path.exists():
        raise FileExistsError("Partial budget holdout archive")
    if not creating and read(log) != dict(**receipt,archive=sha256(path)):
        raise ValueError("Changed budget holdout archive")
    latest = None if creating else audit.read_cube(path)
    fields = {}
    targets,old_masks,new_masks,scores,details = [],[],[],[],[]
    stream = train.extra_rows(root,archive,review=True)
    for i,(case,(_,row,y,digest)) in enumerate(zip(meta["cases"],stream,strict=True)):
        c,a,_ = row
        if case != c or meta["inputs"][c["name"]] != digest:
            raise ValueError("Changed native window")
        np.testing.assert_array_equal(y,native[f"y{i}"])
        before = old[f"s{i}"] >= model.parent.cutoffs[c["phase"]]
        if creating:
            new,score,parent = model.predict(row,a["native"])
            fields[f"s{i}"],fields[f"b{i}"],fields[f"p{i}"] = score,new,parent
        else:
            score,new,parent = (latest[f"{k}{i}"] for k in ("s","b","p"))
        checked_prediction(new,score,parent,a["native"],before)
        targets.append(y)
        old_masks.append(before)
        new_masks.append(new)
        scores.append(score)
        details.append((case,parent,new,a["native"]))
    if creating:
        save(path,log,fields,receipt)
    outputs = audit.evaluate_windows(meta["cases"],targets,old_masks,new_masks,scores,
                                     [("native2026",)]*len(scores))
    burden_rows = [burden("native2026",case,parent,new,native,iso)
                   for (case,parent,new,native),iso in
                   zip(details,point.isolated(meta["cases"],targets),strict=True)]
    return outputs,burden_rows


def comparisons(summary):
    rows = []
    for r in summary:
        if r["phase"] != "pooled":
            continue
        group = {v["phase"]:v["joint"] for v in summary
                 if v["method"]==r["method"] and v["scope"]==r["scope"]}
        rows.append(dict(scope=r["scope"],method=r["method"],macro=(group["day"]+group["night"])/2,
                         **group,**{k:r[k] for k in ("alerts","all_f1","faint_recall","iso_recall")}))
    return rows


def raw_replay(root, model):
    """Check native decisions and selected scores, including the two-core night example."""
    _, store = fire.folders(root)
    _, old = thermal.folders(root)
    raw = {}
    with np.load(old/"march.npz",allow_pickle=False) as meta, np.load(store/"march.npz",allow_pickle=False) as cube:
        for p in ("day","night"):
            folder = store/("example_"+p)
            file = folder/"fire_2km.npz"
            receipt = read(folder/"summary.json")["product"]
            if (receipt["sha256"]!=sha256(file) or receipt["coverage_lock"]!=model.lock
                    or receipt["mode"]!="coverage_budget" or receipt["parent_lock"]!=model.parent.lock):
                raise ValueError("Different raw detector or grid")
            with np.load(file,allow_pickle=False) as grid:
                row,col = grid["origin"]
                f = grid["fire"]
                for x in range(0,f.shape[1],128):
                    i, = np.flatnonzero((meta["stamp"]==str(grid["scan_utc"])) & (meta["phase"]==p)
                                        & (meta["row"]==row) & (meta["col"]==col+x))
                    sl = np.s_[:,x:x+128]
                    selected = f[sl]==1
                    np.testing.assert_array_equal(f[sl]!=255,meta["native"][i])
                    np.testing.assert_array_equal(selected,cube[f"b{i}"][CORE])
                    np.testing.assert_array_equal(grid["score"][sl][selected],cube[f"s{i}"][CORE][selected])
            raw[p] = {k:receipt[k] for k in ("valid","alerts","sha256","entry")}
    return raw


def result(root, model):
    out,store = fire.folders(root)
    parent_out,_ = thermal.folders(root)
    names = ("summary","daily","paired","intervals","comparison","burden")
    return dict(source=sha256(Path(__file__)),selection=model.lock,parent=model.parent.lock,
                raw=raw_replay(root,model),status=model.spec["status"],
                parent_evaluation=sha256(parent_out/"evaluation.json"),
                tables={name:sha256(out/(name+".csv")) for name in names},
                archives={name:sha256(store/name) for name in ("march.npz","holdout.npz")},
                independent=False,scope="2024 common support and 2026 native windows separately",
                direction="budget minus residual, whole UTC days, 10000 draws, seed 19")


def run(root, archive):
    nets.runtime("cpu")
    model = checked(root)
    out,store = fire.folders(root)
    dest = out/"evaluation.json"
    if dest.exists():
        if read(dest) != result(root,model):
            raise ValueError("Changed budget results")
        print("Verified",sha256(dest))
        return
    if any((out/(name+".csv")).exists()
           for name in ("summary","daily","paired","intervals","comparison","burden")):
        raise FileExistsError("Partial budget output tables")
    main,burden_rows = march(root,model)
    raw_replay(root,model)
    native,native_burden = transfer(root,archive,model)
    burden_rows += native_burden
    summary,days,pairs = (a+b for a,b in zip(main,native,strict=True))
    intervals = list(audit.uncertainty(days))
    old_out,_ = thermal.folders(root)
    with (old_out/"summary.csv").open(encoding="utf8") as stream:
        baseline = {(r["scope"],r["phase"]):r for r in csv.DictReader(stream) if r["method"]=="residual"}
    for row in summary:
        if row["method"]=="f1":
            prior = baseline[row["scope"],row["phase"]]
            if any(int(prior[k])!=row[k] for k in COUNTS):
                raise ValueError("Prior residual counts differ")
    summary = [r for r in summary if r["method"]!="same_count"]
    days = [r for r in days if r["method"]!="same_count"]
    # The historical helpers name their input arms f1 and isolated, in that order.
    for row in summary+days:
        row["method"] = {"f1":"residual","isolated":"budget"}[row["method"]]
    comparison = comparisons(summary)
    with TemporaryDirectory(dir=store) as tmp:
        tables = {k:report.write(Path(tmp),k,v) for k,v in
                  (("summary",summary),("daily",days),("paired",pairs),("intervals",intervals),
                   ("comparison",comparison),("burden",burden_rows))}
        for name in tables:
            (Path(tmp)/(name+".csv")).rename(out/(name+".csv"))
        data.write(dest,result(root,model))
    print(*[r for r in comparison if r["method"]=="budget"],sep="\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--archive",type=Path,required=True)
    run(**vars(cli.parse_args()))
