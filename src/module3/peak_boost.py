"""Boosted point evidence with calibration-only thresholds and phase-specific routing."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch
import xgboost as xgb

from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import (coverage_data as data, coverage_models as nets, f1_train, fire_f1 as f1,
               isolated_fire as point, isolated_train as train, report)


def columns(view):
    if view == "complete":
        return list(range(58))
    if view == "instant":
        return [*range(21),32,*range(37,53),57]
    if view == "contrast":
        return [3,4,6,7,8,*range(13,58)]
    if view == "center":
        return [2,3,4,6,7,*range(13,32),*range(43,58)]
    raise ValueError(view)


def load(path):
    booster = xgb.Booster()
    booster.load_model(path)
    booster.set_param({"device":"cpu","nthread":2})
    return booster


def matrix(x, config):
    return np.ascontiguousarray(x.numpy()[:, columns(config["view"])])


def combine(tree, prior, recipe):
    return tree + recipe["weight"] * prior


def phase_metrics(panel, phase, scores, threshold):
    m = panel.masks[phase]
    return panel.measure(phase, scores[m] >= threshold)


def margin(net, panel, config):
    return net.inplace_predict(matrix(panel.x,config), predict_type="margin")


def calibrate(panel, phase, values):
    """Compare two prespecified policies, with and without explicit recall floors."""
    if panel.role != "calibration":
        raise ValueError("Fusion and cutoffs require the calibration set")
    take = panel.masks[phase]
    y, iso = panel.y[take], panel.iso[take]
    policies = {}
    for weight in (0., 1., 3.):
        s = values[take] + weight * panel.prior[take]
        gates, utility, cutoff = train.operating_point(y,iso,s,panel.baseline[phase])
        peak, objective = f1.optimum(y,s)
        for name, key, cut in (("protected",(gates,utility),cutoff),("joint",(objective,),peak)):
            if name not in policies or key > policies[name][0]:
                policies[name] = (key,dict(rule=name, weight=weight, cutoff=cut))
    return [v[1] for v in policies.values()]


def fit(samples, config, seed, device):
    train_set, early = samples["fit"], samples["early"]
    known = train_set.y >= 0
    y = train_set.y[known]
    weight = np.where(y > 0,config["positive"],1.)
    weight[y == 1] *= 1.6
    weight[train_set.iso[known]] *= config["boost"]
    dtrain = xgb.DMatrix(matrix(train_set.x,config)[known],label=y>0,weight=weight,nthread=3)
    deval = xgb.DMatrix(matrix(early.x,config),nthread=3)
    params = dict(objective="binary:logistic", tree_method="hist", max_bin=128, device=device,
                  base_score=.5, max_depth=config["depth"], min_child_weight=6., reg_lambda=8.,
                  subsample=.85, colsample_bytree=.8, seed=seed, nthread=3, eta=.09)
    model = xgb.Booster(params, [dtrain,deval])
    def check(values):
        scores = {p:f1.optimum(early.y[m], values[m])[1] for p,m in early.masks.items()}
        return dict(**scores,mean=sum(scores.values())/2)
    # The untrained margin for base_score=0.5 is exactly zero.
    curve = [dict(trees=0,eta=.09,**check(np.zeros_like(early.prior)))]
    anchor, best, state, stale = curve[0]["mean"], 0, None, 0
    eta = .09
    while True:
        for _ in range(5):
            model.update(dtrain,model.num_boosted_rounds())
        result = check(model.predict(deval,output_margin=True))
        curve.append(dict(trees=model.num_boosted_rounds(),eta=eta,**result))
        if result["mean"] > curve[best]["mean"]:
            best, state = len(curve)-1, model.save_raw(raw_format="ubj")
        if result["mean"] >= anchor + .001:
            anchor, stale = result["mean"], 0
        else:
            stale += 1
        if stale < 5:
            continue
        if eta < .09:
            break
        eta, stale = .025, 0
        model.set_param({"eta":eta})
    gain = curve[best]["mean"] - curve[0]["mean"]
    return state, dict(curve=curve, best_trees=curve[best]["trees"], trees=curve[-1]["trees"],
                       gain=gain, improved=gain>=f1_train.GAIN, stop="plateau_after_lr_decay")


def proposal(history, selected):
    i = len(history)
    views = ("complete","contrast","center","instant")
    if i < 12:
        family = i//4
        return dict(view=views[i%4], depth=(4,6,5)[family], positive=(16.,12.,6.)[family],
                    boost=(1.,3.,7.)[family]), "feature and isolation ablation"
    phase = f1.PHASES[i%2]
    best = selected[phase]
    cfg = dict(best.get("config",history[-1]["config"]))
    if best["dev"]["iso_tp"] <= best["base"]["iso_tp"]:
        cfg["boost"] = min(16.,cfg["boost"]*1.6)
        reason = "increase isolated weight"
    elif best["dev"]["all_f1"] <= best["base"]["all_f1"]:
        cfg["positive"] = max(1.,cfg["positive"]*.65)
        reason = "reduce background burden"
    else:
        cfg["depth"] = 4 if cfg["depth"] >= 7 else cfg["depth"]+1
        reason = "change interaction depth"
    if any(r["config"] == cfg for r in history):
        cfg.update(view=views[i%4], depth=(3,5,7)[i%3])
    return cfg, phase + " " + reason


def compare(net, samples, config):
    cal, dev = samples["calibration"], samples["development"]
    c, d = margin(net,cal,config), margin(net,dev,config)
    results = []
    for phase in f1.PHASES:
        for policy in calibrate(cal,phase,c):
            results.append(dict(phase=phase,policy=policy,
                cal=phase_metrics(cal, phase, combine(c,cal.prior,policy),policy["cutoff"]),
                dev=phase_metrics(dev, phase, combine(d,dev.prior,policy),policy["cutoff"])))
    return results


def key(candidate):
    row, base = candidate["dev"], candidate["base"]
    # Keep the incumbent if increasing recall would cost all-fire F1 or weighted F1.
    safe = (row["all_f1"] >= base["all_f1"] and row["joint"] >= base["joint"]
            and row["iso_tp"] >= base["iso_tp"] and row["faint_tp"] >= base["faint_tp"])
    return (safe, *train.priority(row,base))


def starting_points(samples, out, store):
    dev = samples["development"]
    dual = read(out / "selection.json")
    start = {}
    for p, base in dev.baseline.items():
        r = dual["selected"][p]
        trial = read(store / Path(r["file"]).with_suffix(".json"))
        options = [dict(method="baseline",round=0,dev=base,base=base),
                   dict(method="heads",round=r["round"],dev=trial["dev"][p],base=base)]
        start[p] = max(options,key=key)
    return start


def run(root, archive, device):
    out, store = point.folders(root)
    if (out / "decision.json").exists():
        raise FileExistsError("Final routing is locked")
    nets.runtime("cpu")
    dual = point.Detector(root)
    samples, caches = train.panels(root,archive,dual.previous,"cpu")
    plan = read(out / "protocol.json")
    if (plan["extra"] != caches or plan["trainer"] != sha256(Path(train.__file__))
            or dual.spec["protocol"] != sha256(out / "protocol.json")
            or any(plan["panels"][p]["baseline"] != panel.baseline for p,panel in samples.items())):
        raise ValueError("Different point training cohort")
    spec = dict(heads=dual.lock,source=sha256(Path(__file__)),xgboost=xgb.__version__,device=device,
                target="Prefer simultaneous development gains, otherwise no regression vs previous F1",
                policies=["protected","joint"],initial=12,plateau=plan["plateau"],gain=plan["gain"])
    lock = out / "boost_protocol.json"
    if not lock.exists():
        data.write(lock,spec)
    if read(lock) != spec:
        raise ValueError("Different boosting campaign")
    winners = starting_points(samples,out,store)
    good, stale, anchor, level = 0,0,0.,(-1,-1)
    history, curves, ledger, scores = [],[],[],[]
    while True:
        i = len(history)+1
        prefix = store / f"boost{i:03d}"
        path, params = prefix.with_suffix(".json"), prefix.with_suffix(".ubj")
        config, reason = proposal(history,winners)
        if path.exists():
            row = read(path)
            if row["config"] != config or (row["improved"] and row["sha256"] != sha256(params)):
                raise ValueError("Inconsistent saved booster")
        else:
            start = time.perf_counter()
            print(f"B{i:02d}",config,reason,flush=True)
            state, info = fit(samples,config,9200+i,device)
            row = dict(round=i,config=config,seed=9200+i,reason=reason,results=[],**info)
            if row["improved"]:
                with params.open("xb") as f:
                    f.write(state)
                row.update(file=params.name,sha256=sha256(params),results=compare(load(params),samples,config))
            row["seconds"] = round(time.perf_counter()-start,3)
            data.write(path,row)
        history.append(row)
        curves.extend(dict(round=i,**x) for x in row["curve"])
        ledger.append(dict(**config,**{k:row[k] for k in ("round","seed","gain","trees","best_trees",
                                                            "reason","improved","stop","seconds")}))
        if not row["improved"]:
            continue
        good += 1
        for trial in row["results"]:
            p = trial["phase"]
            for name in ("cal","dev"):
                scores.append(dict(round=i,phase=p,split=name,**trial["policy"],**trial[name]))
            candidate = dict(method="boost",round=i,base=samples["development"].baseline[p],
                             config=config,file=row["file"],sha256=row["sha256"],
                             policy=trial["policy"],dev=trial["dev"])
            if key(candidate) > key(winners[p]):
                winners[p] = candidate
        grade = tuple(sum(key(w)[j] for w in winners.values()) for j in (1,2))
        best = sum(w["dev"]["joint"] for w in winners.values())/2
        if i <= spec["initial"] or grade>level or best >= anchor+spec["gain"]:
            anchor, level, stale = best,grade,0
        else:
            stale += 1
        print("trees",row["trees"],"gain",round(row["gain"],5),"plateau",stale,
              [(w["method"],w["round"],round(w["dev"]["all_f1"],4),w["dev"]["faint_tp"],
                w["dev"]["iso_tp"]) for w in winners.values()],flush=True)
        if good >= plan["minimum"] and stale >= spec["plateau"]:
            break
    tables = {name:report.write(out,name,rows) for name,rows in
              (("boost_rounds",ledger),("boost_curves",curves),("boost_development",scores))}
    data.write(out / "decision.json",dict(**spec,protocol=sha256(lock),selected=winners,tables=tables,
               successes=good,stale=stale,records={p.name:sha256(p) for p in store.glob("boost*.json")}))


class Detector(point.Detector):
    """The point-source pipeline uses the validated routing decision for each phase."""

    def __init__(self,root):
        super().__init__(root)
        out,store = point.folders(root)
        file = out / "decision.json"
        self.routing = read(file)
        if self.routing["source"] != sha256(Path(__file__)) or self.routing["heads"] != self.lock:
            raise ValueError("Different routing or point model")
        self.lock = sha256(file)
        self.boost = {}
        for phase,r in self.routing["selected"].items():
            if r["method"] == "boost":
                path = store / r["file"]
                if sha256(path) != r["sha256"]:
                    raise ValueError("Different booster")
                self.boost[phase] = load(path)
                self.cutoffs[phase] = r["policy"]["cutoff"]
            elif r["method"] == "baseline":
                self.cutoffs[phase] = self.previous.cutoffs[phase]
            elif r["method"] != "heads":
                raise ValueError("Unknown routing")
        self.index = self.routing["selected"]["night"]["round"]
        self.day = dict(index=self.routing["selected"]["day"]["round"])

    def select(self,raw,a,maps,domain,k,phase,stats,*,window):
        stats["branch"] = self.routing["selected"][phase]["method"]
        return super().select(raw,a,maps,domain,k,phase,stats,window=window)

    @torch.inference_mode()
    def score(self,rows):
        result = []
        for row in rows:
            p = row[0]["phase"]
            record = self.routing["selected"][p]
            if record["method"] == "baseline":
                result.extend(self.previous.score([row]))
            elif record["method"] == "heads":
                result.extend(super().score([row]))
            else:
                z = f1.features([row],self.guide)
                x = point.evidence(z)[0].flatten(1).T.contiguous()
                prior = self.previous.models[p](z)[0].numpy()-self.previous.cutoffs[p]
                raw = self.boost[p].inplace_predict(matrix(x,record["config"]),predict_type="margin")
                s = combine(raw.reshape(prior.shape),prior,record["policy"])
                if not np.isfinite(s).all():
                    raise ValueError("Invalid boosted detection score")
                result.append(s.astype("f8"))
        return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--archive",type=Path,required=True)
    cli.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    run(**vars(cli.parse_args()))
