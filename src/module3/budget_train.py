"""Optimize native-budget ranking without using any review windows for selection."""

import argparse
import hashlib
from pathlib import Path
import time

import numpy as np
import xgboost as xgb

from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import (budget_fire as budget, coverage_data as data, coverage_models as nets,
               f1_progression as steps, f1_train, fire_f1 as f1, isolated_fire as point,
               isolated_train as train, peak_boost as boost, report, residual_review, weak_fire)


def seasonal(root,role):
    path = data.storage(root).parent/"weak_labels.json"
    if sha256(path)!=read(data.output(root)/"split.json")["inputs"][path.name]:
        raise ValueError("Changed seasonal reference")
    labels = read(path)["panels"]
    for c,a,ctx in data.items(root,[role]):
        if role in ("fit","early"):
            if c["stage"]!="train":
                raise ValueError("Invalid seasonal training window")
            with np.load(path.parent/"cores"/(c["name"]+".npz"),allow_pickle=False) as file:
                a.update({k:file[k] for k in ("common","positive","background","weak")})
        y = weak_fire.targets(c,a,labels[c["key"]][c["scan_utc"]])
        y[~a["native" if role=="fit" else "common"]] = -2
        yield (c,a,ctx),y


class Panel:
    def __init__(self, role, tiles, parent):
        self.role = role
        cases = [row[0] for row,_ in tiles]
        self.names = [c["name"] for c in cases]
        self.dates = sorted({c["scan_utc"][:10] for c in cases})
        iso = point.isolated(cases,[y for _,y in tiles])
        x,yields,margins,flags = [],[],[],[]
        self.windows = {p:[] for p in f1.PHASES}
        start = 0
        for (row,y),i in zip(tiles,iso,strict=True):
            c,a,_ = row
            p = c["phase"]
            v = a["native"]
            if "common" in a and (a["common"] & ~v).any():
                raise ValueError("Support exceeds ownership")
            if ((y!=-2)&~v).any():
                raise ValueError("Target outside native support")
            x.append(budget.features(row,parent.guide)[v])
            margins.append(parent.score([row])[0][v]-parent.cutoffs[p])
            yields.append(y[v])
            flags.append(i[v])
            stop = start+int(v.sum())
            self.windows[p].append(slice(start,stop))
            start = stop
        self.x = np.concatenate(x)
        self.parent = np.concatenate(margins)
        self.y = np.concatenate(yields)
        self.iso = np.concatenate(flags)
        self.masks = {}
        self.baseline = {}
        for p,windows in self.windows.items():
            m = np.zeros(len(self.y),bool)
            for sl in windows:
                m[sl] = self.y[sl]!=-2
            self.masks[p] = m
            self.baseline[p] = self.measure(p,self.parent>=0)
            if role=="development":
                expected = parent.heads[p]["dev"]
                if any(self.baseline[p][k]!=expected[k] for k in expected):
                    raise ValueError("Parent predictions not reproduced")

    def measure(self,phase,selected):
        m = self.masks[phase]
        stats = point.statistics(point.measure(self.y[m],self.iso[m],selected[m]))
        stats["native_alerts"] = sum(int(selected[sl].sum()) for sl in self.windows[phase])
        return stats

    def evaluate(self,p,margin,policy):
        selected = np.zeros(len(self.y),bool)
        for sl in self.windows[p]:
            selected[sl] = budget.decide(self.parent[sl],margin[sl],self.x[sl],policy)[0]
        return self.measure(p,selected)


def prepare(root,archive,parent):
    prior = read(point.folders(root)[0]/"protocol.json")
    groups = {role:list(seasonal(root,role)) for role in prior["panels"]}
    for role,row,y,digest in train.extra_rows(root,archive):
        z = f1.features([row],parent.guide)
        if prior["extra"][row[0]["name"]]!=dict(role=role,cache=digest,
                features=hashlib.sha256(z.numpy().tobytes()).hexdigest()):
            raise ValueError("Changed native inputs")
        groups[role].append((row,y))
    panels = {}
    for role,tiles in groups.items():
        q = panels[role] = Panel(role,tiles,parent)
        if prior["panels"][role]["windows"]!=q.names or prior["panels"][role]["dates"]!=q.dates:
            raise ValueError("Different registration")
        print(role,q.x.shape,[(p,r["alerts"],r["iso_tp"],r["iso_ref"]) for p,r in q.baseline.items()],flush=True)
    return panels


VIEWS = ("full","relative","shape","center","lag","optical")
FIXED = dict(prior=0., peak=0., fraction=1., reserve=0.)


def fit(panels, config, seed):
    fit,early = panels["fit"],panels["early"]
    if fit.role!="fit" or early.role!="early":
        raise ValueError("Unexpected training data")
    known = fit.y>=0
    y = fit.y[known]
    X = budget.matrix(fit.x,config["view"])[known]
    v = xgb.DMatrix(budget.matrix(early.x,config["view"]),nthread=3)
    params = dict(tree_method="hist",device="cuda",nthread=3,max_bin=128,seed=seed,
                  colsample_bytree=.8,max_depth=config["depth"],min_child_weight=4.,reg_lambda=8.)
    if config["ranking"]:
        # Form one query per window. The label is never used to choose the native budget.
        sizes = [int(known[s].sum()) for s in sorted(sum(fit.windows.values(),[]),key=lambda s:s.start)]
        grade = (y>0).astype(int) + (y==1) + fit.iso[known].astype(int)
        x = xgb.DMatrix(X,label=grade,group=[k for k in sizes if k],nthread=3)
        params.update(objective="rank:ndcg",lambdarank_num_pair_per_sample=config["pairs"])
    else:
        weights = np.where(y>0,config["positive"],1.)
        weights[y==1] *= 1.5
        weights[fit.iso[known]] *= config["boost"]
        weights[(y==0)&(fit.parent[known] > -1.)] *= config["hard"]
        x = xgb.DMatrix(X,label=y>0,weight=weights,nthread=3)
        params.update(objective="binary:logistic",base_score=.5,subsample=.85)
    eta = .09
    net = xgb.Booster(dict(params,eta=eta),[x,v])
    best,anchor,state,stale,curve = -1.,-1.,None,0,[]
    while True:
        for _ in range(5):
            net.update(x,net.num_boosted_rounds())
        values = net.predict(v,output_margin=True)
        by_phase = {p:early.evaluate(p,values,FIXED) for p in f1.PHASES}
        j = float(steps.objective(by_phase))
        value = j + .125*sum(r["iso_f1"] for r in by_phase.values())
        curve.append(dict(trees=net.num_boosted_rounds(),eta=eta,joint=j,merit=value,
                          **{p:r["iso_tp"] for p,r in by_phase.items()}))
        if value > best:
            best,state,index = value,net.save_raw(raw_format="ubj"),net.num_boosted_rounds()
        if value >= anchor+.001:
            anchor,stale = value,0
        else:
            stale += 1
        if stale >= 5:
            if eta < .09:
                break
            eta,stale = .025,0
            net.set_param({"eta":eta})
    return state,dict(curve=curve,best_trees=index,trees=curve[-1]["trees"])


def policies(cal,p,values,ranking):
    """Choose the trade-off only on calibration, preserving the exact zero-budget masks."""
    if cal.role!="calibration":
        raise ValueError("Only calibration can set an operating policy")
    best = {}
    scale = .35 if ranking else 1.
    for prior in (0.,.25,1.):
        for peak in (0.,.6):
            for fraction,reserve in ((1.,0.),(.85,0.),(.65,0.),(1.,.15),(1.,.35)):
                policy = dict(prior=scale*prior,peak=scale*peak,fraction=fraction,reserve=reserve)
                row = cal.evaluate(p,values,policy)
                key = ("reserve" if reserve else "trim" if fraction<1 else "full")
                merit = (row["joint"]+.25*row["iso_f1"],row["iso_tp"],-row["alerts"])
                if key not in best or merit>best[key][0]:
                    best[key] = (merit,policy,row)
    return best


def proposal(history):
    i = len(history)
    config = dict(view=VIEWS[i%len(VIEWS)],depth=5,ranking=False,positive=10.,boost=3.,hard=1.,pairs=8)
    if i < 12:
        config["ranking"] = i>=6
        return config,"rank within each window" if i>=6 else "point likelihood"
    phase = f1.PHASES[i%2]
    parent = max(history,key=lambda r:max(o["dev"]["joint"] for o in r["options"][phase]))
    config = dict(parent["config"])
    config["depth"] = (4,6,3,7)[((i-12)//2)%4]
    if config["ranking"]:
        config["pairs"] = (16,32,64,4)[((i-12)//2)%4]
    else:
        config["positive"] = (6.,18.,8.,12.)[((i-12)//2)%4]
        config["boost"] = (7.,1.,10.,4.)[((i-12)//2)%4]
        config["hard"] = 2. if i%4==0 else 1.
    if any(r["config"]==config for r in history):
        config.update(view=VIEWS[i%len(VIEWS)],depth=3+i%5)
    return config,f'{phase} refine R{parent["round"]} depth and training weights'


def trial(samples,config,i,path):
    started = time.perf_counter()
    seed = 48000+i
    state,summary = fit(samples,config,seed)
    with path.open("xb") as f:
        f.write(state)
    model = boost.load(path)
    cal,dev = samples["calibration"],samples["development"]
    c,d = [model.inplace_predict(budget.matrix(t.x,config["view"]),predict_type="margin") for t in (cal,dev)]
    meta = dict(round=i,file=path.name,sha256=sha256(path),config=config)
    options = {p:[dict(**meta,rule=kind,policy=policy,cal=row,dev=dev.evaluate(p,d,policy))
                  for kind,(_,policy,row) in policies(cal,p,c,config["ranking"]).items()] for p in f1.PHASES}
    return dict(**meta,seed=seed,options=options,**summary,seconds=round(time.perf_counter()-started,3))


def route(current,pool):
    # A prior accepted cut in volume cannot be undone by an unqualified new candidate.
    options = {p:[h for h in pool[p] if all(h["dev"][k]<=current[p]["dev"][k]
                                              for k in ("alerts","native_alerts"))] for p in f1.PHASES}
    if any(options.values()):
        return steps.choose(current,options)
    j = float(steps.objective({p:h["dev"] for p,h in current.items()}))
    return current,dict(start=j,threshold=j+float(steps.GAIN),candidate=None,delta=None,
                        passed=False,retained=j,reason="budget")


def run(root,archive):
    nets.runtime("cpu")
    out,store = budget.folders(root)
    if (out/"selection.json").exists():
        raise FileExistsError("Budget campaign is frozen")
    parent = residual_review.locked(root)
    panels = prepare(root,archive,parent)
    start = {p:dict(round=0,dev=m) for p,m in panels["development"].baseline.items()}
    plan = dict(parent=parent.lock,source=sha256(Path(budget.__file__)),trainer=sha256(Path(__file__)),
                xgboost=xgb.__version__,gain=float(steps.GAIN),initial=12,plateau=f1_train.PLATEAU,
                controls=start, support={tag:dict(names=q.names,dates=q.dates,baseline=q.baseline)
                                         for tag,q in panels.items()},
                scope="Within-window cap from residual on FY native support. No holdout tuning."
                      " Additional cross-trial phase pairing uses calibration-frozen policies.")
    out.mkdir(exist_ok=True)
    store.mkdir(exist_ok=True)
    protocol = out/"protocol.json"
    if not protocol.exists():
        data.write(protocol,plan)
    if plan!=read(protocol):
        raise ValueError("Budget experiment changed")
    current,stale,promotions = start,0,0
    history,ledger,curves,scores = [],[],[],[]
    pool = {p:[] for p in f1.PHASES}
    best_probe,probe_score = None,-1.
    while len(history)<plan["initial"] or stale<plan["plateau"]:
        i = len(history)+1
        config,reason = proposal(history)
        path = store/f"model{i:03d}.json"
        if path.exists():
            r = read(path)
            if r["round"]!=i or r["config"]!=config or r["sha256"]!=sha256(store/r["file"]):
                raise ValueError("Changed trial")
        else:
            print("Training",i,config,flush=True)
            r = trial(panels,config,i,path.with_suffix(".ubj"))
            data.write(path,r)
        history.append(r)
        curves.extend(dict(round=i,**entry) for entry in r["curve"])
        for p in f1.PHASES:
            pool[p].extend(r["options"][p])
            for h in r["options"][p]:
                for split in ("cal","dev"):
                    scores.append(dict(round=i,phase=p,split=split,rule=h["rule"],**h["policy"],**h[split]))
        # Evaluate one complete pair against the previous accepted pair, never add gains across rounds.
        _,check = route(current,r["options"])
        candidate,decision = route(current,pool)
        if decision["passed"]:
            current,promotions = candidate,promotions+1
        if decision["reason"] in ("below_gain","accepted") and decision["candidate"] > probe_score:
            best_probe,probe_score = candidate,decision["candidate"]
        stale = 0 if i<=plan["initial"] or decision["passed"] else stale+1
        ledger.append(dict(round=i,**config,reason_for_trial=reason,**decision,
                           day=candidate["day"]["round"],night=candidate["night"]["round"],
                           kept_day=current["day"]["round"],kept_night=current["night"]["round"],
                           per_trial=check["candidate"],**{k:r[k] for k in ("seed","trees","best_trees","seconds")}))
        print(i,decision["reason"],decision["delta"],"kept",decision["retained"],
              [(h["round"],h["dev"]["iso_tp"],h["dev"]["alerts"]) for h in current.values()],
              "plateau",stale,flush=True)
    tables = {k:report.write(out,k,rows) for k,rows in
              (("rounds",ledger),("curves",curves),("scores",scores))}
    # A failed gate must not replace the incumbent or be advertised as an upgrade.
    selected = current if promotions else (best_probe or start)
    data.write(out/"selection.json",dict(parent=parent.lock,source=plan["source"],protocol=sha256(protocol),
                tables=tables,attempts=len(history),promotions=promotions,selected=selected,
                status="accepted" if promotions else "diagnostic_only",
                records={p.name:sha256(p) for p in sorted(store.glob("model*.json"))}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--archive",type=Path,required=True)
    run(**vars(cli.parse_args()))
