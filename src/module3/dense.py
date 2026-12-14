"""All observable 2 km cells, separate spatial/temporal models and frozen operating points."""

import argparse
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
from scipy.ndimage import binary_dilation, uniform_filter
from sklearn.ensemble import HistGradientBoostingClassifier

from module1 import consensus, fire_ranking, shortlist
from module1.compare import budget_threshold
from module1.native_validation import save
from module1.rule import parent_to_child
from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import fusion, inputs


TREES = ("space","time","position")
MODES = ("trimmed",*TREES,"blend","guard")
# Use the spatial background under the same instantaneous support at training and inference.
def ring(values,valid):
    def total(x):
        return (uniform_filter(x,11,mode="constant")*121-uniform_filter(x,3,mode="constant")*9)
    n = np.maximum(0,np.rint(total(valid.astype(float))))
    filtered = np.where(valid,values,0.).astype(float)
    mean = total(filtered)/np.maximum(n,1.)
    variance = total(filtered**2)/np.maximum(n,1.)-mean**2
    excess = np.where(n>=8,values-mean,0.)
    return excess,excess/np.sqrt(np.maximum(variance,.25)),n/112


def design(heat,parent,valid,edge,history):
    """Physical inputs only. The thermal tree never observes the incumbent ranking or K."""
    if (valid.dtype!=bool or parent.shape!=(valid.shape[0]//2,valid.shape[1]//2)
            or heat.shape!=valid.shape or edge.shape!=valid.shape or history.shape!=(8,*valid.shape)):
        raise ValueError("Misaligned sensor inputs")
    t13 = parent_to_child(parent)
    if not np.isfinite(heat[valid]).all() or not np.isfinite(t13[valid]).all():
        raise ValueError("Missing valid radiometry")
    btd = heat-t13
    d,z,f = ring(heat,valid)
    color,zc,_ = ring(btd,valid)
    spatial = [*fire_ranking.contrasts(heat,valid), *fire_ranking.contrasts(btd,valid)[1:],
               d,z,color,zc,f,edge,heat-295,t13-285,btd]
    raw,observed = np.split(history,2)
    if not np.isin(observed,(0,1)).all() or not np.isfinite(raw[observed>0]).all():
        raise ValueError("Invalid temporal support")
    past = np.where(observed>0,raw*8,0.)
    weights = observed*np.array([1.,.65,.4,.25])[:,None,None]
    mass = weights.sum(0)
    mean = (past*weights).sum(0)/np.maximum(mass,.25)
    variation = np.sqrt((((past-mean)**2)*weights).sum(0)/np.maximum(mass,.25))
    departure = np.where(mass>0,d-mean,0.)
    # Absolute change and persistence have separate channels, including validity through gaps.
    dynamic = [mean,variation,departure,departure/np.maximum(variation,.75),np.minimum(d,mean),
               np.where(observed[0]>0,d-past[0],0.),(observed*(past>1.)).sum(0),mass]
    x = np.stack([v[valid] for v in spatial+dynamic],axis=1).astype("f4")
    if not np.isfinite(x).all():
        raise ValueError("Missing full-grid features")
    return x,len(spatial)


def training(records):
    blocks = []
    counts = Counter()
    for c,a in records:
        if c["stage"]!="train":
            raise ValueError("Training dates required")
        valid = a["eligible"]
        x,n = design(a["temperature"],a["c13_temperature"],valid,a["edge"],a["temporal"])
        p = a["native"] & a["positive"]
        b = a["native"] & a["background"]
        if np.any(p & b):
            raise ValueError("Reference within background")
        near = binary_dilation(p,np.ones((3,3),bool)) & a["native"] & ~(p|b)
        sel = p|b|near
        blocks.append((x[sel[valid]],p[sel],near[sel]))
        counts.update(windows=1,positive=int(p.sum()),background=int(b.sum()),adjacent=int(near.sum()),
                      zero_quota_positive=int(p.sum()) if not a["released"].any() else 0)
    features,positive,adjacent = map(np.concatenate,zip(*blocks))
    models = {}
    for mode in TREES:
        take = ~adjacent if mode!="position" else np.ones_like(adjacent)
        # Adjacent unlabelled cells are weak competitors only in the location ablation.
        w = np.where(positive,12.,np.where(adjacent,.35,1.))
        model = HistGradientBoostingClassifier(max_iter=90,max_leaf_nodes=9,learning_rate=.075,
                    l2_regularization=6.,min_samples_leaf=45,early_stopping=False,random_state=17)
        model.fit(features[take,:n] if mode=="space" else features[take],positive[take],sample_weight=w[take])
        models[mode] = model
    return models,counts


def compute(heat,parent,valid,edge,history,maps,models,scale):
    x,n = design(heat,parent,valid,edge,history)
    scores = {"trimmed":consensus.combine(maps,scale,valid)["trimmed"]}
    for name in TREES:
        plane = np.full(valid.shape,-np.inf)
        if valid.any():
            plane[valid] = models[name].decision_function(x[:,:n] if name=="space" else x)
        scores[name] = plane
    return scores


def fuse(scores,normal):
    base,extra = (scores[k] for k in ("trimmed","position"))
    for name,w in (("blend",.5),("guard",.15)):
        a,b = normal["trimmed"],normal["position"]
        scores[name] = (1-w)*(base-a[0])/a[1]+w*(extra-b[0])/b[1]
    return scores


def take(scores,valid,k):
    cells = np.flatnonzero(valid)
    return shortlist.top(cells,scores.flat[cells],k,valid)


def prior(maps,valid,k):
    b = fusion.budget(maps,valid,k)
    old = fusion.selection(b,{},"native",0.)[0]
    return old,b.ids[b.pool]


def observations(a):
    return a["temperature"],a["c13_temperature"],a["eligible"],a["edge"],a["temporal"],{k:a[k] for k in consensus.SOURCES}


def calibrate(data):
    bg = {key:np.concatenate([scores[key][a["background"] & a["native"]] for a,scores in data])
          for key in ("trimmed",*TREES)}
    normal = {}
    for key in ("trimmed","position"):
        low,high = np.quantile(bg[key],[.5,.999])
        if high<=low:
            raise ValueError("Constant calibration distribution")
        normal[key] = [float(low),float(high-low)]
    fuse(bg,normal)
    cap = sum(int((prior(a,a["native"],int(a["released"].sum()))[0]&a["background"]).sum()) for a,_ in data)
    cut = {k:budget_threshold(v,cap) for k,v in bg.items()}
    counts = {k:int((bg[k]>cut[k]).sum()) for k in cut}
    if any(i>cap for i in counts.values()):
        raise ValueError("Calibration ceiling violated")
    return dict(normal=normal,cutoff=cut,cap=cap,background=len(bg["space"]),observed=counts)


def choose(data,phase,cal):
    checks = {key:Counter() for key in ("native",*MODES)}
    for a,scores in data:
        domain = a["native"]
        k = int(a["released"].sum())
        flags = {key:take(v,domain,k) for key,v in fuse(scores,cal["normal"]).items()}
        flags["native"] = prior(a,domain,k)[0]
        for key,flag in flags.items():
            hits = flag & a["positive"]
            checks[key].update(alerts=k,exact=int(hits.sum()),weak=int((hits&a["weak"]).sum()),
                               background=int((flag&a["background"]).sum()))
    base = checks["native"]
    eligible = [k for k,v in checks.items() if v["background"]<=base["background"]
                and v["exact"]>=base["exact"] and (phase=="day" or v["weak"]>=base["weak"])]
    def merit(key):
        v = checks[key]
        return (v["weak"] if phase=="night" else v["exact"],v["exact"],-v["background"])
    return dict(development=checks,eligible=eligible,selected=max(eligible,key=merit))


def path(root):
    return root.parent/"module3/dense_lock.json"


def freeze(root,refs):
    dest = path(root)
    model_file = dest.parent/"data/dense.joblib"
    if dest.exists() or model_file.exists():
        raise FileExistsError("Existing detector")
    cohort = list(inputs.roster(root,refs,"season"))
    previous = read(dest.parent/"ranking_lock.json")
    if any(previous["dates"][c["scan_utc"][:10]]!=c["stage"] for c,_ in cohort):
        raise ValueError("Changed date split")
    policy = read(root/"native/consensus_lock.json")
    phases,trees = {},{}
    for phase in ("day","night"):
        records = [(c,a) for c,a in cohort if c["phase"]==phase]
        split = {s:[(c,a) for c,a in records if c["stage"]==s] for s in ("train","calibration","development")}
        if [len(v) for v in split.values()]!=[24,8,8]:
            raise ValueError("Missing registered windows")
        models,train = training(split["train"])
        scale = policy["phases"][phase]["scale"]
        def scored(stage):
            return [(a,compute(*observations(a),models,scale)) for c,a in split[stage]]
        cal = calibrate(scored("calibration"))
        phases[phase] = dict(training=train,calibration=cal,**choose(scored("development"),phase,cal))
        trees[phase] = models
        print(phase,train,cal["cap"],phases[phase]["selected"],phases[phase]["development"],flush=True)
    with TemporaryDirectory(dir=model_file.parent) as tmp:
        p = Path(tmp)/model_file.name
        joblib.dump(trees,p,compress=3)
        p.rename(model_file)
    save(dest,dict(source=sha256(Path(__file__)),model=sha256(model_file),dates=previous["dates"],
          season=sha256(model_file.parent/"cores/season.json"),phases=phases,
          consensus=sha256(root/"native/consensus_lock.json"),
          scope="Train on all labelled valid cells, even in zero-quota cores. Calibration sets background "
                "caps. Development selection only for equal native K. All March data retrospective."))


def load(root):
    spec = read(path(root))
    model_file = path(root).parent/"data/dense.joblib"
    if (spec["source"]!=sha256(Path(__file__)) or spec["model"]!=sha256(model_file)
            or spec["consensus"]!=sha256(root/"native/consensus_lock.json")):
        raise ValueError("Different full-grid detector")
    return spec,joblib.load(model_file),read(root/"native/consensus_lock.json")["phases"]


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root","refs"):
        cli.add_argument("--"+name,type=Path,required=True)
    args=cli.parse_args()
    freeze(args.root,args.refs)
