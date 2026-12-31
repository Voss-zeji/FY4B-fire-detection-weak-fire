"""Freeze optional isolated-only recovery on development data and audit archived predictions."""

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import (coverage_confirm, coverage_data as data, coverage_models as nets,
               fire_f1 as f1, isolated_fire as point, isolated_train as train,
               peak_boost as boost, report)


def checked(root):
    out, store = point.folders(root)
    detector = boost.Detector(root)
    for metadata, protocol in ((detector.spec, "protocol"), (detector.routing,"boost_protocol")):
        if sha256(out / (protocol+".json")) != metadata["protocol"]:
            raise ValueError("Changed development protocol")
        for table,digest in metadata["tables"].items():
            if sha256(out / (table+".csv")) != digest:
                raise ValueError(f"Changed {table}")
        for name,digest in metadata["records"].items():
            if sha256(store / name) != digest:
                raise ValueError(f"Changed {name}")
            row = read(store / name)
            if row["improved"] and sha256(store / row["file"]) != row["sha256"]:
                raise ValueError("Changed model weights")
    return detector


def fixed_scores(panel, phase, detector):
    record = detector.routing["selected"][phase]
    if record["method"] == "baseline":
        return panel.prior
    if record["method"] == "heads":
        cfg = detector.spec["selected"][phase]
        values = point.combine(panel.predict(detector.models[phase]),panel.prior,cfg)
    else:
        margins = boost.margin(detector.boost[phase],panel,record["config"])
        values = boost.combine(margins,panel.prior,record["policy"])
    return values - detector.cutoffs[phase]


def rescue_cutoff(y, iso, active, score, baseline):
    """Only accept a real extra isolated match with <=25% additional calibration alerts."""
    available = ~active
    cut = np.unique(score[available & iso])[::-1]
    if not cut.size:
        return None
    def extra(mask):
        v = np.sort(score[available & mask])
        return len(v) - np.searchsorted(v,cut)
    before = point.statistics(point.measure(y,iso,active))
    fp = before["unmatched"] + extra(y<=0)
    joint = np.zeros(len(cut))
    for name,limit in f1.GROUPS.items():
        hits = before[name+"_tp"] + extra((y>0)&(y<=limit))
        fscore = 2*hits / (before[name+"_ref"]+hits+fp)
        if name=="all":
            ok = (hits+fp <= before["alerts"]*1.25) & (fscore >= max(baseline["all_f1"],before["all_f1"]-.01))
        joint += f1.WEIGHTS[name]*fscore
    ok &= joint >= max(baseline["joint"],before["joint"]-.01)
    if not ok.any():
        return None
    rank = extra(iso) + joint
    return float(cut[np.where(ok, rank, -np.inf).argmax()])


def recover(root, archive):
    out, store = point.folders(root)
    dest = out / "recovery.json"
    if dest.exists():
        raise FileExistsError(dest)
    detector = checked(root)
    panels, saved = train.panels(root,archive,detector.previous,"cpu")
    protocol = read(out / "protocol.json")
    if saved != protocol["extra"] or sha256(Path(train.__file__)) != protocol["trainer"]:
        raise ValueError("Changed inputs")
    cal, dev = panels["calibration"], panels["development"]
    fixed, chosen, rows = {}, {}, []
    for phase in f1.PHASES:
        for panel in (cal, dev):
            fixed[panel.role,phase] = fixed_scores(panel,phase,detector)[panel.masks[phase]] >= 0
        if dev.measure(phase,fixed["development",phase]) != detector.routing["selected"][phase]["dev"]:
            raise ValueError("Development replay drift")
    for name in sorted(detector.spec["records"]):
        trial = read(store / name)
        if not trial["improved"]:
            continue
        net = point.PointHeads(trial["config"])
        net.load_state_dict(torch.load(store / trial["file"],map_location="cpu",weights_only=True))
        aux_cal, aux_dev = cal.predict(net)[:,1], dev.predict(net)[:,1]
        for phase in f1.PHASES:
            start = detector.routing["selected"][phase]["dev"]
            m = cal.masks[phase]
            cut = rescue_cutoff(cal.y[m],cal.iso[m],fixed["calibration",phase],aux_cal[m],cal.baseline[phase])
            entry = dict(phase=phase,round=trial["round"],cutoff=cut,accepted=False)
            rows.append(entry)
            if cut is None:
                continue
            active = fixed["development",phase] | (aux_dev[dev.masks[phase]] >= cut)
            r = dev.measure(phase,active)
            ok = (r["iso_tp"]>start["iso_tp"] and r["alerts"] <= start["alerts"]*1.25
                  and all(r[k] > dev.baseline[phase][k] and r[k] >= start[k]-.01 for k in ("all_f1","joint")))
            entry.update(accepted=ok,**r)
            if ok and (phase not in chosen or (r["iso_tp"],r["joint"]) >
                       (chosen[phase]["iso_tp"],chosen[phase]["joint"])):
                chosen[phase] = entry
    table = report.write(out,"recovery",rows)
    data.write(dest,dict(decision=detector.lock, selected=chosen, table=table,
                         rule="No test input. Require an additional isolated hit, at most 25% more alerts and F1 guardrails."))
    print("Calibration passed",sum(r["cutoff"] is not None for r in rows),"of",len(rows),"selected",chosen)


def examples(root, detector, cube):
    _, store = point.folders(root)
    raw = {}
    for phase in f1.PHASES:
        folder = store / ("example_" + phase)
        file = folder / "fire_2km.npz"
        receipt = read(folder / "summary.json")["product"]
        if (receipt["coverage_lock"] != detector.lock or receipt["mode"] != "coverage_isolated"
                or receipt["sha256"] != sha256(file)):
            raise ValueError("Changed raw image replay")
        with np.load(file,allow_pickle=False) as grid:
            row, col = grid["origin"]
            fire = grid["fire"]
            for x in range(0,fire.shape[1],128):
                i, = np.flatnonzero((cube["stamp"]==str(grid["scan_utc"])) & (cube["phase"]==phase)
                                    & (cube["row"]==row) & (cube["col"]==col+x))
                block = np.s_[:,x:x+128]
                chosen = fire[block] == 1
                np.testing.assert_array_equal(fire[block]!=255,cube["native"][i])
                np.testing.assert_array_equal(chosen,cube["issued"][i])
                np.testing.assert_array_equal(grid["score"][block][chosen],cube["score"][i][chosen])
        raw[phase] = {k:receipt[k] for k in ("valid","alerts","sha256","entry")}
    return raw


def evaluate_windows(cases, targets, old_masks, new_masks, scores, scopes):
    """Same-cell association on a fixed domain. Equal volume is diagnostic only."""
    iso = point.isolated(cases, targets)
    totals, daily, pairs = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    for c,y,m,old,new,s,groups in zip(cases,targets,iso,old_masks,new_masks,scores,scopes,strict=True):
        phase, date = c["phase"],c["scan_utc"][:10]
        v = y != -2
        before, after = old[v], new[v]
        rank = np.zeros(before.size,bool)
        rank[np.argsort(-s[v],kind="stable")[:int(before.sum())]] = True
        if not np.isfinite(s[v]).all() or int(rank.sum()) != int(before.sum()):
            raise ValueError("Invalid matched workload")
        for name,flag in (("f1",before),("isolated",after),("same_count",rank)):
            counts = point.measure(y[v],m[v],flag)
            for scope in groups:
                for part in (phase,"pooled"):
                    totals[scope,part,name].update(counts)
                daily[scope,phase,date,name].update(counts)
        for group,mask in (("all", y>0),("faint",y==1),("isolated",m)):
            left, right = old[mask],new[mask]
            changes = dict(n=int(mask.sum()),both=int((left & right).sum()),
                           gained=int((~left & right).sum()),lost=int((left & ~right).sum()))
            for scope in groups:
                for part in (phase,"pooled"):
                    pairs[scope,part,group].update(changes)
    results = [dict(scope=s,phase=p,method=k,**point.statistics(row)) for (s,p,k),row in totals.items()]
    by_date = [dict(scope=s,phase=p,date=d,method=k,**point.statistics(row))
               for (s,p,d,k),row in sorted(daily.items())]
    changes = [dict(scope=s,phase=p,group=g,net=row["gained"]-row["lost"],**row)
               for (s,p,g),row in pairs.items()]
    return results,by_date,changes


def read_cube(file):
    with np.load(file,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def march(root, detector):
    old_out, old_store = f1.folders(root)
    _, store = point.folders(root)
    previous = old_store / "march.npz"
    if sha256(previous) != read(old_out / "evaluation.json")["archive"]:
        raise ValueError("Prior F1 archive changed")
    past = read_cube(previous)
    path, log = store/"march.npz",store/"march.json"
    roles = ["march_other","spatial"]
    if not log.exists():
        if path.exists():
            raise FileExistsError("Incomplete March archive")
        records, scores = coverage_confirm.predict(root,detector,roles)
        coverage_confirm.runner.assess(records,scores,detector.cutoffs)
        coverage_confirm.archive(path,records,scores,detector.cutoffs)
        data.write(log,dict(decision=detector.lock, archive=sha256(path)))
    else:
        records = list(data.items(root,roles))
    receipt = read(log)
    if receipt != dict(decision=detector.lock,archive=sha256(path)):
        raise ValueError("Different decision or replay")
    cube = read_cube(path)
    for k in ("stamp","phase","row","col","common","native"):
        np.testing.assert_array_equal(cube[k],past[k])
    raw = examples(root,detector,cube)
    plan = read(data.output(root) / "split.json")
    roles = {z["case"]["name"]:z["role"] for z in plan["windows"] if z["role"] in roles}
    cases, targets, scopes = [],[],[]
    for i,(c,a,_) in enumerate(records):
        core = c["core"]
        case = dict(c,window=core)
        sl = np.s_[16:144,16:144]
        if ((core["row"],core["col"],c["scan_utc"]) != (cube["row"][i],cube["col"][i],cube["stamp"][i])
                or not np.array_equal(a["common"][sl],cube["common"][i])):
            raise ValueError("Cropped support mismatch")
        y = np.where(a["background"][sl],0,-1)
        pos, frp = a["positive"][sl], a["frp"][sl]
        if np.any(cube["common"][i] & pos & (~np.isfinite(frp) | (frp<=0))):
            raise ValueError("Invalid power")
        y[pos] = 1 + np.searchsorted([3.,10.],frp[pos],side="right")
        y[~cube["common"][i]] = -2
        cases.append(case)
        targets.append(y)
        scopes.append(("march",roles.pop(c["name"])))
    if roles or len(cases)!=312:
        raise ValueError("Missing windows")
    outputs = evaluate_windows(cases,targets,past["issued"],cube["issued"],cube["score"],scopes)
    with (old_out / "summary.csv").open(encoding="utf8") as f:
        refs = {(r["scope"],r["phase"]):r for r in csv.DictReader(f) if r["method"]=="f1"}
    for r in outputs[0]:
        if r["method"] == "f1":
            ref = refs[r["scope"],r["phase"]]
            if any(int(ref[k]) != r[k] for k in ("eligible","alerts","all_tp","weak_tp","faint_tp","bg","unknown")):
                raise ValueError("Different original F1 counts")
    return outputs, dict(**receipt,raw=raw)


def holdout(root, archive, detector):
    out, store = point.folders(root)
    dates = {d for panel in read(out/"protocol.json")["panels"].values() for d in panel["dates"]}
    path, log = store / "holdout.npz", store / "holdout.json"
    if not log.exists():
        fields, cases, keys = {}, [], {}
        for i, (_,row,y,digest) in enumerate(train.extra_rows(root,archive,review=True)):
            c = row[0]
            if c["scan_utc"][:10] in dates or c["stage"] != "holdout":
                raise ValueError("Holdout overlap")
            cases.append(c)
            keys[c["name"]] = digest
            phase = c["phase"]
            fields[f"y{i}"] = y
            fields[f"old{i}"] = detector.previous.score([row])[0] >= detector.previous.cutoffs[phase]
            fields[f"s{i}"] = detector.score([row])[0]
        if len(keys) != 18 or len(cases) != 18:
            raise ValueError("Incomplete registered transfer sample")
        with path.open("xb") as stream:
            np.savez_compressed(stream,**fields)
        data.write(log,dict(decision=detector.lock,archive=sha256(path),cases=cases,inputs=keys))
    meta = read(log)
    if meta["decision"] != detector.lock or meta["archive"] != sha256(path):
        raise ValueError("Different temporal review archive")
    cases = meta["cases"]
    fields = read_cube(path)
    targets, before, scores = [[fields[f"{k}{i}"] for i in range(len(cases))] for k in ("y","old","s")]
    after = [s >= detector.cutoffs[c["phase"]] for c,s in zip(cases,scores,strict=True)]
    return evaluate_windows(cases,targets,before,after,scores,[("native2026",)]*len(cases)),sha256(log)


def uncertainty(daily):
    """Paired whole-date draws, preserving days with no predictions and no references."""
    rows = [r for r in daily if r["scope"] == "march"]
    dates = sorted({r["date"] for r in rows})
    n = len(dates)
    boot = np.random.default_rng(19).multinomial(n,np.full(n,1/n),size=10000)
    draws = {}
    for method in ("f1","isolated"):
        for phase in ("day","night","pooled"):
            table = defaultdict(Counter)
            for r in rows:
                if r["method"]==method and phase in (r["phase"],"pooled"):
                    table[r["date"]].update({k:v for k,v in r.items() if isinstance(v,int)})
            def counts(k):
                return boot @ np.array([table[d][k] for d in dates])
            fp = counts("bg")+counts("unknown")
            joint = np.zeros(len(boot))
            for g in (*f1.GROUPS,"iso"):
                ref,hits = counts(g+"_ref"),counts(g+"_tp")
                score = 2 * hits / np.where(ref>0,ref+hits+fp,np.nan)
                if g in f1.GROUPS:
                    joint += f1.WEIGHTS[g] * score
                if g=="all":
                    draws[method,phase,"all_f1"] = score
                if g in ("faint","iso"):
                    draws[method,phase,g+"_recall"] = hits/np.where(ref>0,ref,np.nan)
            draws[method,phase,"joint"] = joint
        draws[method,"macro","joint"] = (draws[method,"day","joint"] + draws[method,"night","joint"])/2
    for (method,phase,metric),values in draws.items():
        if method=="isolated":
            delta = values - draws["f1",phase,metric]
            valid = delta[np.isfinite(delta)]
            lo,hi = np.quantile(valid,[.025,.975])
            yield dict(phase=phase,metric=metric,valid=len(valid),low=lo,high=hi)


def review(root,archive):
    out,store = point.folders(root)
    dest = out / "evaluation.json"
    model = checked(root)
    recovery = read(out/"recovery.json")
    if (recovery["decision"] != model.lock or recovery["selected"]
            or recovery["table"] != sha256(out/"recovery.csv")):
        raise ValueError("Check the optional recovery decision before release")
    if dest.exists():
        log = read(dest)
        if (log["decision"]!=model.lock or log["source"]!=sha256(Path(__file__))
                or log["archive"]!=sha256(store/"march.npz") or log["holdout"]!=sha256(store/"holdout.json")
                or read(store/"holdout.json")["archive"]!=sha256(store/"holdout.npz")
                or log["raw"]!=examples(root,model,read_cube(store/"march.npz"))
                or any(v!=sha256(out/(name+".csv")) for name,v in log["tables"].items())):
            raise ValueError("Changed results")
        print("Verified",model.lock,sha256(dest))
        return
    main, receipt = march(root,model)
    transfer, digest = holdout(root,archive,model)
    summary,days,paired = (a+b for a,b in zip(main,transfer,strict=True))
    comparisons = []
    for r in summary:
        if r["phase"] != "pooled":
            continue
        group = {v["phase"]:v["joint"] for v in summary if v["method"]==r["method"] and v["scope"]==r["scope"]}
        comparisons.append(dict(scope=r["scope"],method=r["method"],macro=(group["day"]+group["night"])/2,
                                **group, **{k:r[k] for k in ("alerts","all_f1","faint_recall","iso_recall")}))
    with TemporaryDirectory(dir=store) as tmp:
        tables = {k:report.write(Path(tmp),k,v) for k,v in
                  (("summary",summary),("daily",days),("paired",paired),("comparison",comparisons),
                   ("intervals",list(uncertainty(days))))}
        for name in tables:
            (Path(tmp)/(name+".csv")).rename(out/(name+".csv"))
        data.write(dest,dict(**receipt,source=sha256(Path(__file__)),holdout=digest,tables=tables,
                             independent=False, scope="2024 common support and 2026 native windows separately",
                             intervals="March 2024 paired UTC dates, 10000 draws, seed 19. Descriptive only."))
    for r in comparisons:
        print(r)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--archive",type=Path,required=True)
    cli.add_argument("--action",choices=("recover","review"),required=True)
    args = cli.parse_args()
    nets.runtime("cpu")
    (recover if args.action=="recover" else review)(args.root,args.archive)
