"""Route separately calibrated heads, then test phase-specific fits against the accepted pair."""

import argparse
from copy import copy
from pathlib import Path

from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import (coverage_data as data, coverage_models as nets, f1_progression as steps, f1_train,
               fire_f1 as f1, isolated_evaluation as audit, peak_boost as boost,
               report, thermal_residual as thermal)


def registry(root):
    folder,store = thermal.folders(root)
    base = read(folder/"selection.json")
    plan = read(folder/"protocol.json")
    if (base["protocol"]!=sha256(folder/"protocol.json") or plan["trainer"]!=sha256(Path(steps.__file__))
            or base["source"]!=sha256(Path(thermal.__file__))):
        raise ValueError("Different trial protocol")
    pool = {p:[] for p in f1.PHASES}
    for name,digest in sorted(base["trials"].items()):
        if sha256(store/name)!=digest:
            raise ValueError("Changed trial")
        trial = read(store/name)
        for p in f1.PHASES:
            for h in trial["options"][p]:
                pool[p].append(dict(**h, **{k:trial[k] for k in ("round","file","sha256")}))
    return base, pool


def phase_samples(samples,phase):
    """Keep complete validation support. The active phase supplies half the early objective."""
    fit, early = copy(samples["fit"]), copy(samples["early"])
    m = fit.masks[phase]
    fit.x,fit.y,fit.iso,fit.reference = fit.x[m],fit.y[m],fit.iso[m],fit.reference[m]
    early.masks = {phase:early.masks[phase]}
    return dict(samples,fit=fit,early=early)


def propose(phase, parent, i):
    # Start from the selected shared model's settings and train on that phase alone.
    config = dict(parent.get("config",dict(view="combined",positive=6.,depth=5,boost=7.,hard=0.)))
    sweep = i % 5
    if sweep == 1:
        config.update(view="combined" if phase=="day" else "temporal", depth=4)
    elif sweep == 2:
        config.update(view="relative" if phase=="day" else "support",depth=6,boost=4.)
    elif sweep == 3:
        config.update(hard=2.,depth=5,positive=12.)
    elif sweep == 4:
        config.update(view="local",depth=4,positive=8.,boost=10.)
    return config


def run(root,archive):
    nets.runtime("cpu")
    folder,store = thermal.folders(root)
    dest = folder/"phases.json"
    if dest.exists():
        raise FileExistsError("Phase routing already frozen")
    base,pool = registry(root)
    previous = audit.checked(root)
    if previous.lock != base["incumbent"]:
        raise ValueError("Changed incumbent")
    samples = thermal.prepare(root,archive,previous)
    incumbent = base["selected"]
    summary, traces, records = [],[],{}
    stale = 0
    while stale < f1_train.PLATEAU:
        i = len(summary)
        if i:
            pool = {}
            for j,p in enumerate(f1.PHASES):
                number = base["attempts"]+2*i+j-1
                seed = 7300+number
                cfg = propose(p,incumbent[p],i-1)
                name = f"specialist{number:03d}"
                file = store/(name+".json")
                if not file.exists():
                    trial = steps.run_trial(phase_samples(samples,p),cfg,seed,store/(name+".ubj"))
                    trial["options"] = trial["options"][p]
                    data.write(file,dict(**trial,config=cfg,phase=p,seed=seed,round=number))
                trial = read(file)
                if trial["config"]!=cfg or trial["phase"]!=p or trial["seed"]!=seed:
                    raise ValueError("Changed specialist training")
                records[file.name] = sha256(file)
                pool[p] = [dict(**h,round=number,file=trial["file"],sha256=trial["sha256"])
                           for h in trial["options"]]
                traces.extend(dict(round=number,phase=p,trees=v["trees"],eta=v["eta"],early_j=v[p])
                              for v in trial["curve"])
        if any(pool.values()):
            candidate,decision = steps.choose(incumbent,pool)
        else:
            candidate = incumbent
            value = steps.objective({p:h["dev"] for p,h in incumbent.items()})
            decision = dict(start=float(value),threshold=float(value+steps.GAIN),candidate=None,delta=None,
                            passed=False,reason="no_checkpoint",retained=float(value))
        if decision["passed"]:
            incumbent,stale = candidate,0
        else:
            stale += 1
        summary.append(dict(stage="pair" if not i else "specialist",attempt=i,**decision,
                            day=candidate["day"]["round"],night=candidate["night"]["round"],
                            kept_day=incumbent["day"]["round"],kept_night=incumbent["night"]["round"]))
        print(summary[-1],flush=True)
    tables = {k:report.write(folder,k,rows) for k,rows in (("pairs",summary),("specialists",traces))}
    data.write(dest,dict(source=sha256(Path(__file__)),selection=sha256(folder/"selection.json"),
                         selected=incumbent,records=records,tables=tables))


class Detector(thermal.Detector):
    def __init__(self,root):
        super().__init__(root)
        folder,store = thermal.folders(root)
        file = folder/"phases.json"
        plan = read(file)
        if plan["selection"] != self.lock or plan["source"]!=sha256(Path(__file__)):
            raise ValueError("Changed phase routing")
        self.heads, self.lock = plan["selected"],sha256(file)
        for p,h in self.heads.items():
            if not h["round"]:
                continue
            path = store/h["file"]
            if sha256(path)!=h["sha256"]:
                raise ValueError("Changed phase-specific weights")
            self.residual[p] = boost.load(path)
            self.cutoffs[p] = h["policy"]["cutoff"]
        self.index = self.heads["night"]["round"]
        self.day = dict(index=self.heads["day"]["round"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--archive",type=Path,required=True)
    run(**vars(cli.parse_args()))
