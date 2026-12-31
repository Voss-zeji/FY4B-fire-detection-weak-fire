"""Run a registered round on the fixed validation split without evaluating March."""
import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch

from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import coverage_data as data, coverage_figure, coverage_metrics as metrics, coverage_models as nets


PLAN = (
    "An equivalent radiant fraction isolates subpixel excess without a learned classifier.",
    "Adjacent-scale thermal support can reduce false responses at heterogeneous edges.",
    "Linear discrimination can learn how much evidence to give each band without orbital labels.",
    "Bounded trees can separate nonlinear spectral thresholds and handle missing observations.",
    "A shallow pixel MLP can combine the same center features without hard splits.",
    "The spatial footprint of an imposed increment should transfer to a 3x3 convolution.",
    "The four masked lags should help separate transient anomalies from local background.",
    "Pairing heated and original scores in the loss should preserve the source ordering.",
    "A larger receptive field should control local confounding around weak targets.",
    "Radiance-conserving C13 guidance learned only on the fit partition can improve neighborhood scores.",
    "Shared optical glint and broad warming should penalize reliance on reflection cues.",
    "A pooled feature pathway and a center skip can represent extended, warm clusters.",
    "Extend the tree budget where early loss was still falling at the previous cap.",
    "Spatially clustered anomalous radiance may support weak neighbors missed by isolated synthetic targets.",
    "Earlier warm support in a cluster should distinguish persistent fire-like patterns from a single warm frame.",
    "A wider history-conditioned field may recover low-intensity neighbors while rejecting isolated warming.",
    "A bounded residual from the frozen skip encoder may improve spatial discrimination in extended clusters.",
    "Correct the phase index and verify that daytime scores reproduce the frozen skip encoder.",
)
TARGETS = (.30,.40,.50,.55,.60,.65,.70,.75,.80)
CODE = (data,nets,metrics,coverage_figure)


def version():
    files = [Path(__file__),*(Path(k.__file__) for k in CODE)]
    return dict(git=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                sources={p.name:sha256(p) for p in files},torch=str(torch.__version__),numpy=np.__version__)


def phases(rows,scores,phase):
    return [(c,a,y) for (c,a,ctx),y in zip(rows,scores,strict=True) if c["phase"]==phase]


def cutoff(rows,scores,goal=.60):
    """A reference target is used only on calibration dates. Keep all ties at the chosen threshold."""
    night = phases(rows,scores,"night")
    weak = np.concatenate([s[a["positive"]&a["weak"]&a["common"]] for c,a,s in night])
    day = phases(rows,scores,"day")
    bg = np.concatenate([s[a["background"]&a["common"]] for c,a,s in day])
    n = sum(int((a["background"]&a["fhs"]).sum()) for c,a,s in day)
    if not len(weak) or not len(bg) or not (0<goal<=1):
        raise ValueError("Calibration needs observed reference and background support")
    # Do not admit tied scores if doing so would exceed the background allowance.
    day_cut = np.nextafter(np.sort(bg)[-n-1],np.inf) if n<len(bg) else bg.min()
    return {"night":float(np.sort(weak)[-int(np.ceil(goal*len(weak)))]),"day":float(day_cut)}


def assess(rows,scores,thresholds):
    return metrics.evaluate([(c,a,s,thresholds[c["phase"]]) for (c,a,_),s in zip(rows,scores,strict=True)])


def curve(valid,values,thresholds):
    items = phases(valid,values,"night")
    out = []
    for target,threshold in thresholds:
        n = count = total = bg = 0
        for c,a,score in items:
            domain = a["common"]
            selected = (score>=threshold)&domain
            weak = a["weak"]&a["positive"]&domain
            count += int(selected.sum())
            n += int((selected&weak).sum())
            total += int(weak.sum())
            bg += int((selected&a["background"]).sum())
        out.append(dict(target=target,threshold=threshold,alerts=count,recall=n/total if total else None,
                        exact=n,weak=total,bg=bg))
    return out


def sensitivity(cal,cs,val,vs):
    thresholds = [(t,cutoff(cal,cs,t)["night"]) for t in TARGETS]
    # Fixed thresholds for low background burdens estimated exclusively on calibration dates.
    bg = np.sort(np.concatenate([s[a["common"]&a["background"]] for c,a,s in phases(cal,cs,"night")]))
    constrained = [(t,float(np.nextafter(bg[-int(t*len(bg))-1],np.inf))) for t in (.001,.01,.05,.10)]
    return curve(val,vs,thresholds),curve(val,vs,constrained)


def records(root,index,tag=""):
    path = data.output(root)
    stem = f"round{index:02d}"+tag
    return path/(stem+".json"),path/(stem+".png")


def print_line(q):
    v = q["validation"]["main"]["night"]
    d = q["validation"]["main"]["day"]
    print(q["round"],q["name"],"steps",[(t["steps"],t["best_step"],t["seconds"]) for t in q["seeds"]],
          "night",*(v[k] for k in ("weak","matched_exact","auto_recall","auto_alerts","auto_bg","auto_near")),
          "day bg,weak",d["auto_bg"],d["auto_exact"],"cost",q["cost"],flush=True)
    print("subgroups",[(t["group"],t["weak"],t["auto_exact"]) for t in q["validation"]["strata"]
                        if t["phase"]=="night"],flush=True)
    print("dates",[(t["date"],t["auto_exact"],t["weak"],t["auto_alerts"]) for t in
                    q["validation"]["daily"] if t["phase"]=="night"],flush=True)
    print("bounded",[(u["target"],u["recall"],u["alerts"]) for u in q["bounded"]],flush=True)


def run(root,refs,index,device,diagnosis,*,extra=False):
    if not 1<=index<=len(PLAN) or not diagnosis.strip():
        raise ValueError("Need a defined round and prior diagnosis")
    destination = data.output(root)
    if (destination/"selection.json").exists():
        raise ValueError("Selection is already frozen")
    if index==17:
        raise ValueError("Round 17 was rejected for a phase-index error. Use 18 or git 603a59c for the original record.")
    if index>1 and index!=18 and not records(root,index-1)[0].exists():
        raise ValueError("Finish preceding experiment first")
    meta,fig = records(root,index,"_replicate" if extra else "")
    if meta.exists() or fig.exists():
        raise FileExistsError(meta)
    nets.runtime(device)
    since = time.perf_counter()
    manifest = destination/"split.json"
    if data.split(root,refs)!=read(manifest):
        raise ValueError("Dataset changed")
    fit = list(data.items(root,["fit"]))
    spec = data.refit_background(fit)
    cal = list(data.items(root,["calibration"]))
    val = list(data.items(root,["development"]))
    kind = "guided" if 10<=index<=12 or index==18 else "cubic"
    x = nets.features(nets.stack(cal+val,spec,kind,device))
    log = dict(round=index,name=nets.NAMES[index-1],diagnosis=diagnosis,hypothesis=PLAN[index-1],
               version=version(),split=sha256(manifest),background=kind,
               guide={k:v.tolist() for k,v in spec.items()},seeds=[],independent=False,
               budget=dict(batch=nets.BATCH,base=nets.BASE,max_steps=nets.LIMIT,patience=nets.PATIENCE,
                           minimum=nets.MINIMUM,check=nets.CHECK,min_delta=nets.EPS,device=device,
                           tree_max=nets.TREE_LIMIT.get(index,240),tree_min=100,tree_check=20,tree_pairs=32000))
    predictions = []
    if index<=2 or index in (14,15,16):
        predictions.append(nets.score(index,None,x))
    elif index==18:
        prior = records(root,12,"_replicate")[0]
        log["reused"] = dict(round=12,file=prior.name,sha256=sha256(prior))
        log["budget"] = dict(training_steps=0,device=device,scope="Reused frozen weights; curves from R12")
        for seed in read(prior)["seeds"]:
            prediction = nets.score(index,nets.load(index,seed,root,device),x)
            predictions.append(prediction)
            a,b = prediction[:len(cal)],prediction[len(cal):]
            th = cutoff(cal,a)
            info = dict(seed,cutoffs=th,night=assess(val,b,th)["main"]["night"],
                        stop="reused R12",steps=0,seconds=0.,pairs=0,curve=[],best_step=0,
                        unique_centers=0,used_windows=0)
            log["seeds"].append(info)
    else:
        banks = [data.patches(root,rows,spec,device) for rows in (fit,list(data.items(root,["early"])))]
        log["early"] = dict(windows=banks[1][2],available_centers=len(banks[1][1]),pairs=40*nets.BATCH)
        log["fit_windows"] = banks[0][2]
        previous = read(records(root,index)[0])["seeds"] if extra else []
        for seed in (nets.SEEDS if extra else nets.SEEDS[:2]):
            prefix = data.storage(root)/f"r{index:02d}_s{seed}"
            if seed in [x["seed"] for x in previous]:
                info = next(x for x in previous if x["seed"]==seed)
                net = nets.load(index,info,root,device)
            else:
                net,info = nets.train(index,seed,banks,device,prefix)
            prediction = nets.score(index,net,x)
            predictions.append(prediction)
            a,b = prediction[:len(cal)],prediction[len(cal):]
            th = cutoff(cal,a)
            info["cutoffs"] = th
            info["night"] = assess(val,b,th)["main"]["night"]
            log["seeds"].append(info)
            print("seed",seed,info["steps"],info["best_step"],round(info["night"]["auto_recall"],4),flush=True)
    mean = np.mean(predictions,axis=0)
    cs,vs = mean[:len(cal)],mean[len(cal):]
    log["cutoffs"] = cutoff(cal,cs)
    log["sweep"],log["bounded"] = sensitivity(cal,cs,val,vs)
    log["calibration"] = assess(cal,cs,log["cutoffs"])["main"]
    log["validation"] = assess(val,vs,log["cutoffs"])
    if index==18:
        ref = read(records(root,12,"_replicate")[0])
        if (log["cutoffs"]["day"]!=ref["cutoffs"]["day"] or
                log["validation"]["main"]["day"]!=ref["validation"]["main"]["day"]):
            raise ValueError("Phase-gated daytime mismatch")
    night = log["validation"]["main"]["night"]
    log["cost"] = night["auto_bg"]/max(night["auto_exact"],1)
    log["elapsed"] = round(time.perf_counter()-since,3)
    image = coverage_figure.render(log)
    with TemporaryDirectory(dir=data.storage(root)) as work:
        png = Path(work)/fig.name
        png.write_bytes(image)
        log["figure"] = sha256(png)
        record = Path(work)/meta.name
        data.write(record,log)
        png.rename(fig)
        record.rename(meta)
    print_line(log)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root","refs"):
        cli.add_argument("--"+key,type=Path,required=True)
    cli.add_argument("--round",dest="index",type=int,required=True)
    cli.add_argument("--diagnosis",required=True)
    cli.add_argument("--device",default="cuda",choices=("cpu","cuda"))
    cli.add_argument("--extra",action="store_true")
    run(**vars(cli.parse_args()))
