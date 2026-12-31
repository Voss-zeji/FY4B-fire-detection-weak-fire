"""Fit a weak-center specialist and test exchanges inside the accepted alert cap."""

import argparse
from pathlib import Path

import numpy as np

from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import (budget_fire as fire, budget_train as train, coverage_data as data,
               coverage_models as nets, f1_progression as steps, f1_train,
               fire_f1 as f1, peak_boost as boost, report)


def exchange(x, scores, chosen, margins, fraction, weight):
    """Spend at most the nominal reserve; retaining a specialist's top-ranked cells is allowed."""
    if not chosen.any():
        return chosen
    strength = x[:,15] + .5*x[:,44] + .35*x[:,122] + .3*x[:,53]
    # Fractional slots are rounded up only on sparse windows with at least one alert.
    k = int(chosen.sum())
    slots = int(np.ceil(k*fraction)) if k < .005*chosen.size else int(k*fraction)
    if not slots:
        return chosen
    first = np.flatnonzero(chosen)
    keep = np.zeros_like(chosen)
    keep[first[np.argsort(-scores[first],kind="stable")[:k-slots]]] = True
    bonus = margins + weight * strength
    ids = np.flatnonzero(~keep)
    keep[ids[np.argsort(-bonus[ids],kind="stable")[:slots]]] = True
    return keep


def base_scores(panel,detector,p):
    active = panel.parent >= 0
    scores = panel.parent.copy()
    if p in detector.models:
        r = detector.spec["selected"][p]
        h = detector.models[p].inplace_predict(fire.matrix(panel.x,r["config"]["view"]),predict_type="margin")
        for s in panel.windows[p]:
            active[s],scores[s] = fire.decide(panel.parent[s],h[s],panel.x[s],r["policy"])
    if panel.role=="development" and panel.measure(p,active)!=detector.spec["selected"][p]["dev"]:
        raise ValueError("Different starting model")
    return active,scores


def evaluate(panel,p,base,h,policy):
    active,scores = base
    chosen = active.copy()
    for s in panel.windows[p]:
        chosen[s] = exchange(panel.x[s],scores[s],active[s],h[s],**policy)
        if chosen[s].sum()!=active[s].sum():
            raise ValueError("Changed budget")
    return panel.measure(p,chosen)


def proposal(history):
    i = len(history)
    if i<12:
        return dict(view=("center","shape","full","relative")[i%4],depth=(3,5,4)[i//4],
                    isolated_only=i<4,positive=(120.,45.,16.)[i//4],boost=(1.,4.,12.)[i//4],
                    ranking=False,hard=1.)
    parent = max(history,key=lambda r:max((q["dev"]["iso_tp"],q["dev"]["joint"]) for q in r["options"]["night"]))
    cfg = dict(parent["config"])
    cfg.update(depth=3+(i-12)%5,hard=3. if i%2 else 1.,positive=cfg["positive"]*.8)
    return cfg


def trial(samples,bases,cfg,i,store):
    fit = samples["fit"]
    # Only the fitting mask is narrowed. Early/calibration/development always retain all powers.
    from copy import copy
    narrow = copy(fit)
    narrow.y = fit.y.copy()
    target = fit.iso if cfg["isolated_only"] else fit.y==1
    narrow.y[(fit.y>0)&~target] = -1
    seed = 49100+i
    state,record = train.fit(dict(samples,fit=narrow),cfg,seed)
    path = store/f"specialist{i:03d}.ubj"
    with path.open("xb") as f:
        f.write(state)
    net = boost.load(path)
    cal,dev = samples["calibration"],samples["development"]
    c,d = [net.inplace_predict(fire.matrix(t.x,cfg["view"]),predict_type="margin") for t in (cal,dev)]
    head = dict(round=i,config=cfg,file=path.name,sha256=sha256(path))
    options = {}
    for p in f1.PHASES:
        best = {}
        for fraction in (.025,.06,.12,.2):
            for weight in (0.,.5,1.5):
                policy = dict(fraction=fraction,weight=weight)
                r = evaluate(cal,p,bases["calibration",p],c,policy)
                for name,value in (("balanced",r["joint"]+.25*r["iso_f1"]),
                                   ("isolated",r["iso_tp"]+r["joint"])):
                    if name not in best or value>best[name][0]:
                        best[name] = value,policy,r
        options[p] = [dict(**head,rule=k,policy=policy,cal=r,
                           dev=evaluate(dev,p,bases["development",p],d,policy))
                      for k,(_,policy,r) in best.items()]
    return dict(**head,**record,options=options,seed=seed)


def run(root,archive):
    nets.runtime("cpu")
    out,store = fire.folders(root)
    dest = out/"specialist.json"
    if dest.exists():
        raise FileExistsError("Specialist decisions frozen")
    base = fire.Detector(root)
    panels = train.prepare(root,archive,base.parent)
    bases = {(name,p):base_scores(panels[name],base,p) for name in ("calibration","development") for p in f1.PHASES}
    current = {p:dict(round=0,dev=base.spec["selected"][p]["dev"]) for p in f1.PHASES}
    history,ledger,scored = [],[],[]
    promotions,stale = 0,0
    # Fix a single night stress probe before review, regardless of whether it earns promotion.
    probe = None
    def stress(h):
        dev = h["dev"]
        return dev["iso_tp"],dev["joint"],h["cal"]["iso_tp"]
    while len(history)<12 or stale<f1_train.PLATEAU:
        i = len(history)+1
        config = proposal(history)
        path = store/f"specialist{i:03d}.json"
        if not path.exists():
            data.write(path,trial(panels,bases,config,i,store))
        row = read(path)
        if row["config"]!=config or row["sha256"]!=sha256(store/row["file"]):
            raise ValueError("Different specialist record")
        history.append(row)
        for p,options in row["options"].items():
            for opt in options:
                scored.append(dict(round=i,phase=p,rule=opt["rule"],**opt["policy"],**opt["dev"]))
                if p=="night" and (probe is None or stress(opt)>stress(probe)):
                    probe = opt
        candidate,decision = train.route(current,row["options"])
        if decision["passed"]:
            current,promotions = candidate,promotions+1
        stale = 0 if i<=12 or decision["passed"] else stale+1
        ledger.append(dict(round=i,**config,**decision,seed=row["seed"],trees=row["trees"],best_trees=row["best_trees"],
                           day=current["day"]["round"],night=current["night"]["round"]))
        print("S",i,decision["reason"],decision["delta"],"best night isolated",probe["dev"]["iso_tp"],flush=True)
    tables = {k:report.write(out,k,rows) for k,rows in (("specialist_rounds",ledger),("specialist_scores",scored))}
    data.write(dest,dict(base=base.lock,source=sha256(Path(__file__)),tables=tables,
                         selected=current,probe=probe,promotions=promotions,attempts=len(history),
                         records={p.name:sha256(p) for p in sorted(store.glob("specialist*.json"))}))


class Detector(fire.Detector):
    def __init__(self,root):
        super().__init__(root)
        out,store = fire.folders(root)
        file = out/"specialist.json"
        self.extra = read(file)
        if self.extra["base"]!=self.lock or self.extra["source"]!=sha256(Path(__file__)):
            raise ValueError("Specialist provenance drift")
        self.lock = sha256(file)
        self.estimators = {}
        for h in [*self.extra["selected"].values(),self.extra["probe"]]:
            if h["round"]:
                path = store/h["file"]
                if sha256(path)!=h["sha256"]:
                    raise ValueError("Changed specialist state")
                self.estimators[h["round"]] = boost.load(path)

    def predict(self,row,domain,*,probe=False):
        active,score,parent = super().predict(row,domain)
        p = row[0]["phase"]
        h = self.extra["probe"] if probe and p=="night" else self.extra["selected"][p]
        if h["round"] and active.any():
            x = fire.features(row,self.parent.guide)[domain]
            s = self.estimators[h["round"]].inplace_predict(fire.matrix(x,h["config"]["view"]),predict_type="margin")
            active[domain] = exchange(x,score[domain],active[domain],s,**h["policy"])
        return active,score,parent


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--archive",type=Path,required=True)
    run(**vars(cli.parse_args()))
