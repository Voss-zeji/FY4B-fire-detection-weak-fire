"""Attempt thermal residual updates against the last accepted development detector."""

import argparse
from fractions import Fraction
from itertools import product
from pathlib import Path
import time

import numpy as np
import xgboost as xgb

from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import (coverage_data as data, coverage_models as nets, f1_train, fire_f1 as f1,
               isolated_fire as point, isolated_train as train, isolated_evaluation as audit,
               peak_boost as boost, report, thermal_residual as thermal)


GAIN = Fraction("0.005")
VIEWS = ("spectral","temporal","support","combined","relative","local")
INITIAL = 2 * len(VIEWS)


def objective(rows):
    """Compute the promotion boundary with integer counts, never rounded CSV values."""
    def score(r):
        fp = r["bg"] + r["unknown"]
        return sum(Fraction(str(w)) * Fraction(2*r[k+"_tp"], r[k+"_ref"] + r[k+"_tp"] + fp)
                   for k,w in f1.WEIGHTS.items())
    return sum(score(rows[p]) for p in f1.PHASES)/2


def protected(before, after):
    for phase in f1.PHASES:
        a,b = before[phase], after[phase]
        if any(a[k] != b[k] for k in ("all_ref","weak_ref","faint_ref","iso_ref","eligible")):
            raise ValueError("Changed development denominators")
        if any(b[k] < a[k] for k in ("all_f1","faint_tp","iso_tp","joint")):
            return False
    def pooled(rows):
        return Fraction(2*sum(v["all_tp"] for v in rows.values()),
                        sum(v["all_ref"] + v["alerts"] for v in rows.values()))
    return pooled(after) >= pooled(before)


def promote(before, after):
    return protected(before,after) and objective(after) - objective(before) >= GAIN


def fit(panels,config,seed,device):
    fit,early = panels["fit"], panels["early"]
    if fit.role != "fit" or early.role != "early":
        raise ValueError("Incorrect fitting roles")
    keep = fit.y >= 0
    y = fit.y[keep]
    weight = np.where(y>0,config["positive"],1.)
    weight[y==1] *= 1.6
    weight[fit.iso[keep]] *= config["boost"]
    if config["hard"]:
        # Only catalog background is eligible for increased negative weight.
        weight[(y==0) & (fit.reference[keep] > -1.)] *= config["hard"]
    def matrix(panel):
        return thermal.design(panel.x,config["view"])
    x = xgb.DMatrix(matrix(fit)[keep], label=y>0, weight=weight, nthread=3)
    v = xgb.DMatrix(matrix(early),nthread=3)
    eta = .08
    params = dict(objective="binary:logistic", tree_method="hist",device=device,nthread=3,
                  seed=seed, base_score=.5, max_depth=config["depth"], eta=eta, max_bin=128,
                  reg_lambda=10., min_child_weight=5., subsample=.9, colsample_bytree=.75)
    model = xgb.Booster(params,[x,v])
    def score(s):
        values = {p:f1.optimum(early.y[m],s[m])[1] for p,m in early.masks.items()}
        return dict(trees=model.num_boosted_rounds(),eta=eta,mean=sum(values.values())/2,**values)
    curve = [score(np.zeros_like(early.prior))]
    best, stale, checkpoint, anchor = 0, 0, None, curve[0]["mean"]
    while True:
        for _ in range(5):
            model.update(x,model.num_boosted_rounds())
        vscore = score(model.predict(v,output_margin=True))
        curve.append(vscore)
        if vscore["mean"] > curve[best]["mean"]:
            best, checkpoint = len(curve)-1, model.save_raw(raw_format="ubj")
        if vscore["mean"] >= anchor+.001:
            anchor, stale = vscore["mean"], 0
        else:
            stale += 1
        if stale == 5:
            if eta < .08:
                break
            eta, stale = .02, 0
            model.set_param({"eta":eta})
    return checkpoint, dict(curve=curve,best_trees=curve[best]["trees"], trees=curve[-1]["trees"])


def candidates(model, config, samples, phase):
    cal, dev = samples["calibration"], samples["development"]
    if cal.role != "calibration" or dev.role != "development":
        raise ValueError("Invalid selection partitions")
    m, d = cal.masks[phase], dev.masks[phase]
    y, iso = cal.y[m], cal.iso[m]
    control = cal.measure(phase,cal.reference[m]>=0)
    policies = {}
    c = model["calibration"][m]
    for previous, parent in ((0.,0.), (1.,0.), (0.,1.), (.5,.5), (0.,2.)):
        base = dict(previous=previous,parent=parent)
        s = thermal.combine(c,cal.prior[m],cal.reference[m],base)
        threshold, j = f1.optimum(y,s)
        gates, quality, constrained = train.operating_point(y,iso,s,control)
        for name, merit, cut in (("joint",(j,),threshold),("protected",(gates,quality),constrained)):
            if name not in policies or merit > policies[name][0]:
                policies[name] = merit, dict(**base,rule=name,cutoff=cut)
    for _,recipe in policies.values():
        def measure(panel,valid):
            s = thermal.combine(model[panel.role][valid], panel.prior[valid], panel.reference[valid], recipe)
            return panel.measure(phase,s>=recipe["cutoff"])
        yield dict(policy=recipe,config=config,cal=measure(cal,m),dev=measure(dev,d))


def choose(incumbent, options):
    """Only this attempt's models and the last accepted phase heads can be routed."""
    before = {p:h["dev"] for p,h in incumbent.items()}
    viable = []
    for pair in product(*[[incumbent[p],*options[p]] for p in f1.PHASES]):
        if all(h is incumbent[p] for p,h in zip(f1.PHASES,pair)):
            continue
        rows = {p:h["dev"] for p,h in zip(f1.PHASES,pair)}
        viable.append((protected(before,rows),objective(rows),-sum(h["alerts"] for h in rows.values()),pair))
    safe, value, _, pair = max(viable,key=lambda t:t[:3])
    delta = value-objective(before)
    selected = dict(zip(f1.PHASES,pair))
    accepted = promote(before,{p:h["dev"] for p,h in selected.items()})
    return selected, dict(start=float(objective(before)),candidate=float(value),delta=float(delta),
                          passed=accepted, reason="accepted" if accepted else ("below_gain" if safe else "regression"),
                          threshold=float(objective(before)+GAIN),retained=float(value if accepted else objective(before)))


def propose(history):
    i = len(history)
    if i < INITIAL:
        return dict(view=VIEWS[i%len(VIEWS)],positive=12. if i<6 else 6.,depth=6 if i<6 else 5,
                    boost=3. if i<6 else 7.,hard=0.), "paired feature comparison"
    p = f1.PHASES[i%2]
    parent = max(history,key=lambda r:max((h["dev"]["joint"] for h in r["options"][p]),default=0))
    best = max(parent["options"][p],key=lambda h:h["dev"]["joint"])
    cfg = dict(parent["config"])
    strategy = (i-INITIAL)//2%3
    if strategy == 0:
        cfg["hard"] = 2.
        reason = "emphasize high-margin catalog negatives"
    elif strategy == 1:
        cfg.update(positive=cfg["positive"]*1.3,boost=cfg["boost"]*1.5)
        reason = "increase weak and isolated weights"
    else:
        cfg.update(depth=max(3,cfg["depth"]-2),positive=cfg["positive"]*.7)
        reason = "reduce depth and false alarms"
    if any(cfg == r["config"] for r in history):
        cfg.update(view=VIEWS[i%len(VIEWS)],depth=3+i%5)
    return cfg,f'{p} R{parent["round"]} (J={best["dev"]["joint"]:.5f}): {reason}'


def run_trial(samples,config,seed,path):
    start = time.perf_counter()
    state,record = fit(samples,config,seed,"cuda")
    options = {p:[] for p in f1.PHASES}
    if state is not None:
        with path.open("xb") as f:
            f.write(state)
        model = boost.load(path)
        values = {name:model.inplace_predict(thermal.design(samples[name].x,config["view"]),predict_type="margin")
                  for name in ("calibration","development")}
        for p in f1.PHASES:
            options[p] = list(candidates(values,config,samples,p))
        record.update(file=path.name,sha256=sha256(path))
    return dict(**record,options=options,seconds=round(time.perf_counter()-start,3))


def run(root,archive):
    nets.runtime("cpu")
    out,store = thermal.folders(root)
    if (out/"selection.json").exists():
        raise FileExistsError("Already selected")
    detector = audit.checked(root)
    samples = thermal.prepare(root,archive,detector)
    incumbent = {p:dict(round=0,dev=detector.routing["selected"][p]["dev"]) for p in f1.PHASES}
    plan = dict(incumbent=detector.lock,source=sha256(Path(thermal.__file__)),trainer=sha256(Path(__file__)),
                xgboost=xgb.__version__,device="cuda",gain=float(GAIN),initial=INITIAL,
                plateau=f1_train.PLATEAU,weights=f1.WEIGHTS,baseline=incumbent,
                rule="Development mean of day and night weighted F1. Strictly frozen denominator. "
                     "At least +0.005 versus last accepted. No per-phase J, all F1, faint or isolated recall "
                     "regression. No pooled all F1 regression. No review data in optimization.")
    out.mkdir(exist_ok=True)
    store.mkdir(exist_ok=True)
    protocol = out/"protocol.json"
    if not protocol.exists():
        data.write(protocol,plan)
    if read(protocol)!=plan:
        raise ValueError("Different protocol")
    history, ledger, curves, options = [],[],[],[]
    stale, accepted = 0,0
    while len(history)<INITIAL or stale<plan["plateau"]:
        i = len(history)+1
        config,diagnosis = propose(history)
        file = store / f"trial{i:03d}.json"
        if file.exists():
            r = read(file)
            if (r["round"] != i or r["config"] != config or
                    ("file" in r and sha256(store/r["file"]) != r["sha256"])):
                raise ValueError("Changed attempt")
        else:
            trial = run_trial(samples,config,18500+i,file.with_suffix(".ubj"))
            r = dict(round=i,seed=18500+i,config=config,diagnosis=diagnosis,**trial)
            data.write(file,r)
        history.append(r)
        for p in f1.PHASES:
            for h in r["options"][p]:
                h.update(round=i,file=r["file"],sha256=r["sha256"])
                for key in ("cal","dev"):
                    options.append(dict(round=i,phase=p,split=key,**h["policy"],**h[key]))
        if not r["options"]["day"]:
            value = objective({p:h["dev"] for p,h in incumbent.items()})
            candidate = incumbent
            decision = dict(start=float(value),threshold=float(value+GAIN),candidate=None,delta=None,
                            passed=False,reason="no_checkpoint",retained=float(value))
        else:
            candidate,decision = choose(incumbent,r["options"])
        if decision["passed"]:
            incumbent, accepted = candidate, accepted+1
        stale = 0 if i<=INITIAL or decision["passed"] else stale+1
        ledger.append(dict(round=i,**decision,**config,day=candidate["day"]["round"],night=candidate["night"]["round"],
                           kept_day=incumbent["day"]["round"],kept_night=incumbent["night"]["round"],
                           **{k:r[k] for k in ("seed","trees","best_trees","seconds","diagnosis")}))
        curves.extend(dict(round=i,**v) for v in r["curve"])
        print("R",i,config["view"],decision["reason"],"score",decision["candidate"],
              "gain",decision["delta"],"retained",decision["retained"],"plateau",stale,flush=True)
    tables = {name:report.write(out,name,rows) for name,rows in
              (("rounds",ledger),("curves",curves),("scores",options))}
    data.write(out/"selection.json",dict(source=plan["source"],incumbent=detector.lock,selected=incumbent,
               protocol=sha256(protocol),tables=tables,attempts=len(history),promotions=accepted,
               trials={p.name:sha256(p) for p in sorted(store.glob("trial*.json"))}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--archive",type=Path,required=True)
    run(**vars(cli.parse_args()))
