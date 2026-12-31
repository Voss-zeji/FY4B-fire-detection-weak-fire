"""Stage 6A-v2: reuse frozen caches, train the exact-halo head, then calibrate the anchor."""

import argparse
import csv
from hashlib import sha256
from inspect import getsource
from pathlib import Path
from functools import lru_cache

import numpy as np
from scipy import ndimage as ndi
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score
import torch

from . import stage6_features as f, stage6_models as models, stage6_train as train
from . import stage6_validation as v

STORE = f.STORE/"anchored"
PRESELECT = STORE/"calibration_selection.json"
PHASES = v.PHASES
LEARN = ("fit","early","calibration")
FAMILIES = ("A","B","C")


def cuda_runtime():
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True


def subject(role,extra=False):
    if role not in LEARN and (role!="development" or not PRESELECT.is_file()):
        raise ValueError(f"Stage 6A-v2 cannot open {role} before calibration freeze")
    return train.dataset(role,extra)


def assignment(fit):
    rec = f.read(train.STATE/"folds.json")
    if rec["inputs"]!=fit.provenance() or len(rec["dates"])!=22:
        raise ValueError("Different Stage 6A fold roster")
    return np.array([rec["dates"][c["scan_utc"][:10]] for c in fit.cases])


class HaloPatches(train.Dataset):
    """Train the centre head on catalogue background and same-scan adjacent unknowns."""
    def __init__(self,source):
        super().__init__(source.role,source.info,source.raw,source.meta,source.bounds,source.extra,source.header)
        metric = v.Metrics(source)
        self.exact = metric.halo("day")|metric.halo("night")

    def window(self,i,*keys):
        cube,y,native = super().window(i,"cube","y","native")
        hard = np.zeros(native.shape,bool)
        hard[native] = self.exact[self.span(i)]
        # Unresolved pixels outside the verified one-cell ring have no hard-negative label.
        y[(y==-1)&~hard] = -2
        if keys!=("cube","y"):
            raise ValueError("The exact-halo training view is patch-only")
        return cube,y


def c_scores(net,role,fold,rows=None):
    data = subject(role)
    use = np.arange(len(data.cases)) if rows is None else rows
    file = train.SCORES/f"C_{fold}_{role}.npz"
    weights = train.STATE/f"C_{fold}_ema.pt"
    inputs = dict(weights=f.sha256(weights),features=data.provenance(),windows=use.tolist())
    receipt = file.with_suffix(".json")
    if receipt.exists():
        info = f.read(receipt)
        if info["inputs"]!=inputs:
            raise ValueError("Changed C inference inputs")
        f.legacy.ev.verify(file,info["sha256"])
        return
    out = []
    for i in use:
        cube,native = data.window(i,"cube","native")
        out.append(train.image_score(net,cube,native,data.cases[i]["phase"]))
    f.publish(file,lambda p:np.savez(p,scores=np.concatenate(out)))
    f.save(receipt,dict(inputs=inputs,sha256=f.sha256(file)))


def train_c():
    cuda_runtime()
    fit,early = (subject(r) for r in ("fit","early"))
    groups = assignment(fit)
    halo_fit,halo_early = map(HaloPatches,(fit,early))
    val = train.patches(halo_early,range(len(early.cases)),False,train.SEED)
    code = sha256((getsource(HaloPatches)+getsource(train_c)).encode()).hexdigest()
    for k in range(train.FOLDS):
        tag = f"C_{k}"
        weights = train.STATE/f"{tag}_ema.pt"
        ids = np.flatnonzero((groups!=k)&(groups!=(k+1)%train.FOLDS))
        cfg = dict(fold=k,family="C",seed=train.SEED+500+k,fit=fit.provenance(),early=early.provenance(),
                   train_windows=ids.tolist(),exact_halo=True,patch_source=code,
                   model_source=f.sha256(Path(models.__file__)),trainer=f.sha256(Path(train.__file__)))
        torch.manual_seed(cfg["seed"])
        net = models.CausalConvNeXt2DT().cuda()
        if weights.exists():
            rec = torch.load(weights,weights_only=True,map_location="cpu")
            if rec["recipe"]!=cfg:
                raise ValueError("Changed C recipe")
        else:
            patches = train.patches(halo_fit,ids,True,cfg["seed"])
            state = train.optimize(net,patches,val,train.image_forward,train.STATE/f"{tag}.pt",cfg,
                                   batch_size=20,lr=.00115,bg=.14,halo=.60)
            rec = dict(recipe=cfg,weights=state["weights"],history=state["history"],best_epoch=state["best_epoch"])
            f.publish(weights,lambda p:torch.save(rec,p))
            del state,patches
        net.load_state_dict(rec["weights"])
        net.eval()
        c_scores(net,"fit",k,np.flatnonzero((groups==k)|(groups==(k+1)%train.FOLDS)))
        for role in ("early","calibration"):
            c_scores(net,role,k)
        f.save(train.STATE/f"{tag}.json",dict(recipe=cfg,weights=f.sha256(weights),
              best_epoch=rec["best_epoch"],epochs=len(rec["history"])))
        print(tag,"checkpoint and permitted predictions verified",flush=True)
        del net
    print("C exact-halo training complete",flush=True)


OLD_STACKS = dict(legacy_zero="tree_shared_000",legacy_sza35="tree_sza_035",
                  legacy_sza60="tree_sza_060",legacy_sza100="tree_sza_100")
PEAK_NAMES = ("fire","center","fire_ratio","center_ratio","fire_gap","center_gap",
              "energy","product","product_rank","product_lap")
STATIC = ("pz5_3_lap","pz5_5_z","p07_3_lap","sun_dbtd_slope_per_15m")


def peaks(native,scores):
    """All neighbours are from this window and scan. The centre is excluded in the gaps."""
    grid = np.zeros((*native.shape,2),"f4")
    grid[native] = scores[:,:2]
    fire,center = grid.transpose(2,0,1)
    ring = np.ones((3,3),bool)
    ring[1,1] = False
    support = ndi.maximum_filter(native,footprint=ring,mode="constant")
    def gap(p):
        best = ndi.maximum_filter(p,footprint=ring,mode="constant")
        return np.where(support,p-best,0)[native]
    total = ndi.convolve(fire,np.ones((3,3),"f4"),mode="constant")
    product = fire*center
    shape = f.spatial(product,native,3)
    return np.column_stack((scores,gap(fire),gap(center),(center/(total+1e-4))[native],
                            product[native],shape["rank"][native],shape["lap"][native])).astype("f4")


def raster_scores(data,fold):
    records = [v.load_deep(data,fold,k) for k in FAMILIES]
    windows = records[0][0]
    if any(ix!=windows for ix,_ in records):
        raise ValueError("A/B/C scores are not on the same native windows")
    return windows,[s for _,s in records]


def view(data,fold,wanted):
    windows,families = raster_scores(data,fold)
    extra = data.extra[1]
    offset = 0
    for i in windows:
        span = data.span(i)
        n = span.stop-span.start
        if wanted[i]:
            native,values = data.window(i,"native","values")
            raw = [s[offset:offset+n] for s in families]
            phi = [peaks(native,s) for s in raw]
            bottom = (data.raw[span],extra[span],values)
            yield i, np.column_stack((*bottom,*phi)), raw, phi, values
        offset += n
    if any(offset!=len(family) for family in families):
        raise ValueError("Native probability length changed")


def sampling(data,fold,allowed,exact):
    rng = np.random.default_rng(train.SEED+710+fold)
    x,y,day = [],[],[]
    for i,values,*_ in view(data,fold,allowed):
        span = data.span(i)
        label = data.meta["y"][span].copy()
        label[(label==-1)&~exact[span]] = -2
        use = (label>0)|(label==-1)|((label==0)&(rng.random(len(label))<.055))
        x.append(values[use])
        y.append(label[use])
        day.append(data.meta["day"][span][use])
    return np.concatenate(x),np.concatenate(y),np.concatenate(day)


def peak_experts(fold,fit,early,groups,exact_fit,exact_early):
    directory = STORE/"experts"
    receipt = directory/f"fold{fold}.json"
    paths = {k:f.sha256(train.STATE/f"{k}_{fold}_ema.pt") for k in FAMILIES}
    config = dict(fold=fold,features=[fit.provenance(),early.provenance()],deep=paths,
                  code=sha256("".join(getsource(x) for x in (peaks,view,sampling,peak_experts)).encode()).hexdigest(),
                  split=f.sha256(train.STATE/"folds.json"),predictions=prediction_inputs((fit,early),fold))
    if receipt.exists():
        existing = f.read(receipt)
        if existing["inputs"]!=config:
            raise ValueError("Changed peak expert provenance")
        return {k:v.restore_stack(r) for k,r in existing["models"].items()}
    tr = sampling(fit,fold,groups==(fold+1)%train.FOLDS,exact_fit)
    va = sampling(early,fold,np.ones(len(early.cases),bool),exact_early)
    x,y,d = tr
    ex,ey,ed = va
    sza = fit.info["names"].index("sza")
    rec = {}
    live = {}
    for tag,halo,depth,gated in (("peak_tree",.45,4,True),("peak_tree_hard",1.,5,False)):
        wt = np.where(y>0,np.where(y==1,1.55,1.25),np.where(y==-1,halo,1.))
        ve = np.where(ey>0,np.where(ey==1,1.55,1.25),np.where(ey==-1,halo,1.))
        specs = [("day",d,ed),("night",~d,~ed)]
        if gated:
            for band in range(3):
                a,b = d&(v.sza_weights(x[:,sza])[:,band]>0),ed&(v.sza_weights(ex[:,sza])[:,band]>0)
                if ((y>0)&a).sum()>=30 and ((ey>0)&b).sum()>=10:
                    specs.append((f"day{band}",a,b))
        trees,weights = {},{}
        for phase,a,b in specs:
            path = directory/f"{tag}_{fold}_{phase}.ubj"
            tree = v.tree_fit(x[a],y[a]>0,wt[a],ex[b],ey[b]>0,ve[b],depth,path)
            trees[phase] = tree
            weights[phase] = dict(file=str(path),sha256=f.sha256(path),trees=tree.num_boosted_rounds())
        rec[tag] = dict(config=dict(trial=[tag,"tree"],sza=sza),models=weights)
        live[tag] = v.Stack("tree",trees,sza)
    tag = "peak_mlp"
    seed = train.SEED+730+fold
    torch.manual_seed(seed)
    net = models.ResidualMLP(x.shape[1]).cuda()
    path = directory/f"{tag}_{fold}.pt"
    cfg = dict(config,seed=seed)
    state = train.optimize(net,*(tuple(torch.from_numpy(a) for a in sample) for sample in (tr,va)),
                           lambda m,a,_:m(a),path,cfg,batch_size=2048,lr=.0008,bg=1.,halo=.60)
    net.load_state_dict(state["weights"])
    rec[tag] = dict(config=dict(trial=[tag,"mlp"],sza=sza),models={"shared":dict(
        file=str(path),sha256=f.sha256(path),channels=x.shape[1],epochs=len(state["history"]),
        best_epoch=state["best_epoch"])})
    live[tag] = v.Stack("mlp",{"shared":net.eval()},sza)
    f.save(receipt,dict(inputs=config,models=rec))
    return live


def prediction_inputs(panels,fold):
    return {str(p):f.sha256(p) for d in panels for k in FAMILIES
            for p in (train.SCORES/f"{k}_{fold}_{d.role}.json",)}


def restores(fold):
    rec = f.read(STORE/"experts"/f"fold{fold}.json")
    return {k:v.restore_stack(r) for k,r in rec["models"].items()}


def old_models(fold):
    return {new:v.restore_stack(f.read(v.TAB/name/f"fold{fold}.json"))
            for new,name in OLD_STACKS.items()}


BRANCHES = (*OLD_STACKS,"peak_tree","peak_tree_hard","peak_mlp",
            "deep_abc","deep_ab","deep_c","paired_peak","astro_peak")


def image_branches(raw,phi,values,keys):
    avg = np.mean(raw,axis=0)
    product = np.mean([p[:,7] for p in phi],axis=0)
    center_gap = np.mean([p[:,5] for p in phi],axis=0)
    energy = np.mean([p[:,6] for p in phi],axis=0)
    diffuse = .35*avg[:,0]+.65*avg[:,1]
    q = {k:values[:,keys.index(k)] for k in STATIC}
    physical = (.42*np.tanh(q["pz5_3_lap"]/5)+.26*np.tanh(q["p07_3_lap"]/8)+
                .20*np.tanh(q["pz5_5_z"]/4)+.12*np.tanh(q["sun_dbtd_slope_per_15m"]/1.5))
    return dict(deep_abc=diffuse,deep_ab=v.deep_blend(np.mean(raw[:2],0),.65),
                deep_c=v.deep_blend(raw[2],.65),
                paired_peak=.55*diffuse+.20*np.sqrt(product.clip(0,1))+.16*center_gap+.09*energy,
                astro_peak=.76*diffuse+.24*physical)


def fold_branches(data,fold,wanted,new,old):
    scores = {k:np.zeros(len(data.raw),"f4") for k in BRANCHES}
    for i,x,raw,phi,values in view(data,fold,wanted):
        phase = data.cases[i]["phase"]=="day"
        span = data.span(i)
        for name,score in image_branches(raw,phi,values,data.header["names"]).items():
            scores[name][span] = score
        legacy_x = np.column_stack((x[:,:202+values.shape[1]],*raw[:2]))
        for key,m in old.items():
            scores[key][span] = m.score(legacy_x,phase)
        for key,m in new.items():
            scores[key][span] = m.score(x,phase)
    return scores


def fold_cache(fold,data,wanted,new,old):
    path = STORE/"probabilities"/f"fold{fold}_{data.role}.npz"
    head = path.with_suffix(".json")
    recipe = dict(inputs=data.provenance(),predictions=prediction_inputs((data,),fold),
                  wanted=np.flatnonzero(wanted).tolist(),expert=f.sha256(STORE/"experts"/f"fold{fold}.json"),
                  legacy={k:f.sha256(v.TAB/name/f"fold{fold}.json") for k,name in OLD_STACKS.items()},
                  code=sha256("".join(getsource(x) for x in (
                      fold_branches,image_branches,view,peaks)).encode()).hexdigest())
    if head.exists():
        r = f.read(head)
        if r["recipe"]!=recipe:
            raise ValueError("Changed cached peak probabilities")
        f.legacy.ev.verify(path,r["sha256"])
    else:
        scores = fold_branches(data,fold,wanted,new,old)
        f.publish(path,lambda p:np.savez(p,**scores))
        f.save(head,dict(recipe=recipe,sha256=f.sha256(path)))
    with np.load(path,allow_pickle=False) as cache:
        return dict(cache)


def learned():
    cuda_runtime()
    fit,early,cal = (subject(role,True) for role in LEARN)
    groups = assignment(fit)
    exact_fit,exact_early = (HaloPatches(x).exact for x in (fit,early))
    oof = {k:np.zeros(len(fit.raw),"f4") for k in BRANCHES}
    cal_folds = []
    for fold in range(train.FOLDS):
        new = peak_experts(fold,fit,early,groups,exact_fit,exact_early)
        old = old_models(fold)
        oof_fold = fold_cache(fold,fit,groups==fold,new,old)
        for k in BRANCHES:
            oof[k] += oof_fold[k]
        cal_folds.append(fold_cache(fold,cal,np.ones(len(cal.cases),bool),new,old))
        print("Peak experts and predictions",fold,flush=True)
    return oof,cal_folds


def mean_folds(folds):
    return {k:sum(p[k] for p in folds)/len(folds) for k in folds[0]}


def robust_scale(x):
    p90,p99 = np.quantile(x,[.90,.99])
    return float(p99),float(max(p99-p90,1e-8))


def phase_groups(data,phase,scope):
    ids = [i for i,c in enumerate(data.cases) if c["phase"]==phase]
    groups = {}
    for i in ids:
        case = data.cases[i]
        key = case["scan_utc"] if scope=="scan" else case["name"]
        groups.setdefault(key,[]).append(i)
    return [(data.cases[ix[0]]["scan_utc"][:10],v.point_rows(data,ix)) for ix in groups.values()]


def tail_ranks(a):
    return -np.log1p(-rankdata(a,method="average")/(len(a)+1.))


def blend(anchor,branch,recipe,norm):
    if recipe["weight"]==0:
        return anchor.copy()
    if recipe["scale"]=="rank":
        aa,bb = tail_ranks(anchor),tail_ranks(branch)
    else:
        ca,sa,cb,sb = norm
        aa = np.clip((anchor-ca)/sa,-25,8)
        bb = np.clip((branch-cb)/sb,-25,8)
    w = recipe["weight"]
    return (1-w)*aa+w*bb


def issue(anchor,score,recipe,xy):
    """Rank this acquisition with its frozen Stage 5 alert count and optional core guard."""
    previous = anchor>=0
    w = recipe["weight"]
    slots = int(previous.sum())
    if w==0 or slots==0:
        return previous
    keep = int(np.floor(slots*recipe["guard"]))
    flags = f.legacy.ev.top(anchor,keep)
    if recipe["policy"]=="relocate":
        # Limit substitutions to one cell around their anchor detection, with a one-to-one
        # allocation and strongest-anchor order. No threshold from the target date.
        from scipy.spatial import cKDTree
        old = np.flatnonzero(previous & ~flags)
        options = np.flatnonzero(~flags)
        tree = cKDTree(xy[options])
        prefer = {j:options[ix] for j,ix in zip(old,tree.query_ball_point(xy[old],1,p=np.inf),strict=True)}
        for j in old[np.argsort(-anchor[old],kind="stable")]:
            neighbors = prefer[j]
            free = neighbors[~flags[neighbors] & (~previous[neighbors] | (neighbors==j))]
            if not len(free):
                flags[j] = True
                continue
            best = free[np.argmax(score[free])]
            flags[best] = True
        if flags.sum()!=slots:
            raise ValueError("One-cell relocation changed the anchor budget")
        return flags
    limit = min(int(np.floor(slots*recipe["budget"]+.5)),len(anchor))
    free = np.flatnonzero(~flags)
    flags[free] = f.legacy.ev.top(score[free],limit-keep)
    return flags


def acquisition(anchor,branch,xy,policy):
    """Return the live margins and issued cells for one current window or scan."""
    recipe = policy["recipe"]
    score = blend(anchor,branch,recipe,policy["normal"])
    return score,issue(anchor,score,recipe,xy)


def prep_norm(data,anchor,branch,phase,excluded):
    use = data.meta["day"]==(phase=="day")
    for i,c in enumerate(data.cases):
        if c["scan_utc"][:10]==excluded:
            use[data.span(i)] = False
    if not use.any():
        raise ValueError("No calibration dates left for robust normalization")
    return (*robust_scale(anchor[use]),*robust_scale(branch[use]))


def pred(panel,anchor,branch,phase,recipe,normal):
    flags = np.zeros(len(anchor),bool)
    score = np.zeros(len(anchor),"f8")
    for date,rows in phase_groups(panel.data,phase,recipe["scope"]):
        a,b = anchor[rows],branch[rows]
        score[rows],flags[rows] = acquisition(a,b,panel.xy[rows],
                                             dict(recipe=recipe,normal=normal.get(date,normal["all"])))
    return score,flags


def deltas(current,baseline):
    keys = ("all_f1","joint","faint_f1","cell_all_f1","cell_ge3_f1","cell_ge10_f1",
            "cell_all_recall","cell_ge3_recall","cell_ge10_recall","unknown_fraction","alerts","unknown","bg")
    return {f"delta_multiframe_causal_{k}":current[k]-baseline[k] for k in keys
            if current[k] is not None and baseline[k] is not None}


def cal_quality(metrics,base,ood_ap,peak_ap):
    d = {k:metrics[k]-base[k] for k in (
        "all_f1","joint","cell_all_f1","cell_ge3_f1","cell_all_recall","cell_ge3_recall")}
    score = .30*d["joint"]+.29*d["all_f1"]+.18*d["cell_all_f1"]+.17*d["cell_ge3_f1"]
    score += .06*min(d["cell_all_recall"],d["cell_ge3_recall"],.02)
    score -= .30*max(0.,-d["cell_all_recall"]-.005,-d["cell_ge3_recall"]-.005)
    # OOF is an anchor-free prior for choosing a complementary expert.
    score += .007*(ood_ap-peak_ap)
    return score


def oof_quality(fit,oof):
    y = fit.meta["y"]
    d = fit.meta["day"]
    out = {}
    for phase in PHASES:
        use = (d==(phase=="day"))&(y!=-2)
        out[phase] = {k:float(average_precision_score(y[use]>0,s[use])) for k,s in oof.items()}
    return out


def options(names,weights,scales=("robust","rank"),scopes=("scan","window"),guard=(0.,),budget=(1.,),
            policy=("rank",)):
    from itertools import product
    for k,w,z,s,g,b,p in product(names,weights,scales,scopes,guard,budget,policy):
        yield dict(branch=k,weight=float(w),scale=z,scope=s,guard=float(g),budget=float(b),policy=p)


def calibrate(cal, anchor, hints, aps):
    """Search only the three calendar dates of calibration; no development arguments."""
    dates = sorted({c["scan_utc"][:10] for c in cal.data.cases})
    prior = {p:cal.rates(cal.daily(p,anchor>=0)) for p in PHASES}
    seen = {p:set() for p in PHASES}
    tested,rounds,cache = [],[],{}
    selected = {}
    stale = 0
    incumbent = 0.

    def evaluate(phase,recipe,round_id):
        param_hash = f.legacy.order_hash(str(recipe).split())
        if param_hash in seen[phase]:
            return
        seen[phase].add(param_hash)
        key = recipe["branch"]
        p = hints[key]
        if (phase,key) not in cache:
            cache[phase,key] = {date:prep_norm(cal.data,anchor,p,phase,date)
                                for date in ("all",*dates)}
        norm = cache[phase,key]
        _,flags = pred(cal,anchor,p,phase,recipe,norm)
        daily = cal.daily(phase,flags)
        m = cal.rates(daily)
        b = prior[phase]
        ap = aps[phase][key]
        value = cal_quality(m,b,ap,aps[phase]["deep_ab"]) if recipe["weight"] else 0.
        tested.append(dict(round=round_id,phase=phase,objective=value,oof_ap=ap,**recipe,**m,**deltas(m,b)))
        if phase not in selected or value>selected[phase]["objective"]+1e-12:
            selected[phase] = dict(recipe=recipe,normal=norm["all"],loo_norm={day:norm[day] for day in dates},
                                   objective=value,date_metrics=daily,trial=round_id)

    for phase in PHASES:
        evaluate(phase,next(options(["legacy_sza60" if phase=="day" else "legacy_zero"],[0.])),0)
    discovery = [
        ("frozen_stage6",list(options(tuple(OLD_STACKS),(.15,.30,.45)))),
        ("three_deep_and_peak_experts",list(options(BRANCHES[4:],(.20,.35,.50)))),
        ("preserve_anchor_core",list(options(BRANCHES,(.25,.40),("robust",),("scan","window"),(.25,.55)))),
        ("one_cell_relocation",list(options(BRANCHES,(.30,.55),("robust",),("scan","window"),
                                            (0.,.35),policy=("relocate",)))),
        ("tight_budget",list(options(BRANCHES,(.23,.38),("robust",),("scan",),(.10,),(.95,1.03)))),
    ]
    for label,recipes in discovery:
        round_id = len(rounds)+1
        count = len(tested)
        for p in PHASES:
            for recipe in recipes:
                evaluate(p,recipe,round_id)
        utility = float(np.mean([r["objective"] for r in selected.values()]))
        gain = utility-incumbent
        incumbent = utility
        rounds.append(dict(version="6A-v2",candidate=label,trial=round_id,n=len(tested)-count,
                           objective=utility,delta_objective=gain,plateau_rounds=0,
                           **round_details(selected)))
        print(label,round(gain,6),flush=True)
    # Each pass tries a still-untested change to relative strength, budget, or placement.
    while stale<3:
        round_id = len(rounds)+1
        kind = (round_id-len(discovery)-1)%3
        scale = .10/(1+(round_id-len(discovery)-1)//3)
        count = len(tested)
        for phase in PHASES:
            ref = selected[phase]["recipe"].copy()
            if not ref["weight"]:
                ref["weight"] = .15
            if kind==0:
                variants = [dict(ref,weight=float(np.clip(ref["weight"]+a*scale,.01,.8))) for a in (-2,-1,1,2)]
                label = "blend_weight"
            elif kind==1:
                variants = [dict(ref,policy="rank",budget=b,guard=min(ref["guard"],.6))
                            for b in (1-scale*.65,1-scale*.20,1+scale*.15,1+scale*.33)]
                label = "controlled_budget"
            else:
                variants = [dict(ref,scope=s,scale=z,policy=m,guard=min(.8,ref["guard"]+scale))
                            for s,z,m in (("scan","rank","rank"),("window","robust","relocate"),
                                          ("scan","robust","relocate"),("window","rank","rank"))]
                label = "peak_placement"
            for recipe in variants:
                evaluate(phase,recipe,round_id)
        utility = float(np.mean([r["objective"] for r in selected.values()]))
        gain = utility-incumbent
        stale = stale+1 if gain<.002 else 0
        incumbent = utility
        rounds.append(dict(version="6A-v2",candidate=label,trial=round_id,n=len(tested)-count,
                           objective=utility,delta_objective=gain,plateau_rounds=stale,
                           **round_details(selected)))
        print(label,round(gain,6),"plateau",stale,flush=True)
    f.table(STORE/"fusion_trials.csv",tested)
    return selected,rounds


def round_details(selected):
    cols = ("all_f1","joint","faint_f1","cell_all_f1","cell_ge3_f1","cell_ge10_f1",
            "cell_all_recall","cell_ge3_recall","alerts","unknown_fraction","bg")
    rates = {phase:v.Metrics.rates(rec["date_metrics"]) for phase,rec in selected.items()}
    rates["macro"] = v.macro([rates[p] for p in PHASES])
    return dict(day=str(selected["day"]["recipe"]),night=str(selected["night"]["recipe"]),
                **{f"cal_loo_{p}_{k}":r[k] for p,r in rates.items() for k in cols})


def write_rounds(rounds):
    dest = f.OUT/"stage6_rounds.csv"
    with dest.open(encoding="utf8",newline="") as file:
        old = [r for r in csv.DictReader(file) if r.get("version")!="6A-v2"]
    f.table(dest,old+rounds)


def search_freeze():
    if f.LOCK.exists():
        raise FileExistsError(f.LOCK)
    if PRESELECT.exists():
        print("Reusing calibrated recipe",f.sha256(PRESELECT),flush=True)
        return
    oof,cal_folds = learned()
    fit,cal = (subject(role) for role in ("fit","calibration"))
    cal_panel = v.Metrics(cal)
    anchor = v.baseline(cal)["multiframe_causal"]
    hints = mean_folds(cal_folds)
    aps = oof_quality(fit,oof)
    picked,rounds = calibrate(cal_panel,anchor,hints,aps)
    dest = STORE/"frozen_inputs.npz"
    oof_view = {k:oof[k] for k in {p["recipe"]["branch"] for p in picked.values()}}
    f.publish(dest,lambda p:np.savez(p,anchor=anchor,**{f"cal_{k}":hints[k] for k in oof_view},
                                    **{f"fit_{k}":s for k,s in oof_view.items()},
                                    **{f"cal_folds_{k}":[a[k] for a in cal_folds] for k in oof_view}))
    write_rounds(rounds)
    f.save(PRESELECT,dict(stage="6A-v2",calibration=cal.provenance(),fit=fit.provenance(),
                         candidate=picked,oof_ap=aps,rounds=rounds,score_sha256=f.sha256(dest),
                         trial_sha256=f.sha256(STORE/"fusion_trials.csv"),
                         anchor_lock=f.sha256(f.legacy.LOCK),folds=f.sha256(train.STATE/"folds.json"),
                         comparison="fit OOF rates are anchor-free; no archived fit residual margins",
                         dev_used_for_selection=False))
    print("Recipe frozen before development","sha256",f.sha256(PRESELECT),flush=True)


def c_dev():
    data = subject("development")
    for fold in range(train.FOLDS):
        receipt = train.STATE/f"C_{fold}.json"
        path = train.STATE/f"C_{fold}_ema.pt"
        f.legacy.ev.verify(path,f.read(receipt)["weights"])
        net = models.CausalConvNeXt2DT().cuda()
        net.load_state_dict(torch.load(path,weights_only=True,map_location="cpu")["weights"])
        c_scores(net.eval(),data.role,fold)


def load_images(fold):
    networks = {}
    for family,builder in (*models.FAMILIES.items(),("C",models.CausalConvNeXt2DT)):
        tag = f"{family}_{fold}"
        rec = f.read(train.STATE/f"{tag}.json")
        path = train.STATE/f"{tag}_ema.pt"
        f.legacy.ev.verify(path,rec["weights"])
        net = builder().cuda()
        net.load_state_dict(torch.load(path,weights_only=True,map_location="cpu")["weights"])
        networks[family] = net.eval()
    return networks


def score_selected(data,picked,recompute_images=False):
    """Same operational recipe for a scene; use only that scene's Stage 3 and causal Stage 5 rows."""
    result = {k:np.zeros(len(data.raw),"f4") for k in {r["recipe"]["branch"] for r in picked.values()}}
    for fold in range(train.FOLDS):
        old = old_models(fold)
        new = restores(fold)
        if recompute_images:
            network = load_images(fold)
        else:
            windows,family_scores = raster_scores(data,fold)
            if windows!=list(range(len(data.cases))):
                raise ValueError("Incomplete evaluation score bank")
        for i,case in enumerate(data.cases):
            span = data.span(i)
            phase = case["phase"]
            key = picked[phase]["recipe"]["branch"]
            if recompute_images:
                cube,native,values = data.window(i,"cube","native","values")
                raw = [train.image_score(network[k],cube,native,phase) for k in FAMILIES]
            else:
                native,values = data.window(i,"native","values")
                raw = [a[span] for a in family_scores]
            phi = [peaks(native,a) for a in raw]
            if key in old:
                x = np.column_stack((data.raw[span],data.extra[1][span],values,*raw[:2]))
                s = old[key].score(x,phase=="day")
            elif key in new:
                x = np.column_stack((data.raw[span],data.extra[1][span],values,*phi))
                s = new[key].score(x,phase=="day")
            else:
                s = image_branches(raw,phi,values,data.header["names"])[key]
            result[key][span] += s
    return {k:s/train.FOLDS for k,s in result.items()}


def panel_result(panel,anchor,branch,picked,loo=False):
    scores,issued,rates,counts = {},{},{},{}
    for phase,r in picked.items():
        normalization = dict(all=r["normal"])
        if loo:
            normalization.update(r["loo_norm"])
        key = r["recipe"]["branch"]
        scores[phase],issued[phase] = pred(panel,anchor,branch[key],phase,r["recipe"],normalization)
        counts[phase] = panel.daily(phase,issued[phase])
        rates[phase] = panel.rates(counts[phase])
    rates["macro"] = v.macro([rates[p] for p in PHASES])
    return rates,counts,scores,issued


def oof_report(fit,cal,frozen,picked):
    """Use each single-fold model's score scale from independent calibration windows."""
    box = v.Metrics(fit)
    groups = assignment(fit)[fit.meta["window"]]
    rows = []
    metrics = []
    for phase,r in picked.items():
        key = r["recipe"]["branch"]
        use = (cal.meta["day"]==(phase=="day"))&(cal.meta["y"]!=-2)
        cuts = np.array([v.J.optimum(cal.meta["y"][use],s[use])[0] for s in frozen[f"cal_folds_{key}"]])
        flags = frozen[f"fit_{key}"]>=cuts[groups]
        m = box.rates(box.daily(phase,flags))
        metrics.append(m)
        rows.append(dict(version="6A-v2",candidate="oof_branch_only",split="oof",phase=phase,
                         branch=key,threshold="|".join(map(str,cuts)),**m,
                         notes="Anchor-free branch; frozen residual margins are unavailable on fit"))
    rows.append(dict(version="6A-v2",candidate="oof_branch_only",split="oof",phase="macro",
                     **v.macro(metrics),notes="Anchor-free branch; no frozen baseline on fit"))
    return rows


def survey(panel,branch,anchor,policy,result,split):
    rates,counts,_,_ = result
    old = {p:panel.daily(p,anchor>=0) for p in PHASES}
    baseline = {p:panel.rates(old[p]) for p in PHASES}
    baseline["macro"] = v.macro([baseline[p] for p in PHASES])
    rows = []
    for phase in (*PHASES,"macro"):
        row = dict(version="6A-v2",candidate="stage6_anchored_candidate",split=split,phase=phase,
                   **rates[phase],**deltas(rates[phase],baseline[phase]))
        if phase in PHASES:
            row.update(policy[phase]["recipe"])
            for key in ("all_f1","joint"):
                lo,hi = v.relative_interval(counts[phase],old[phase],key,train.SEED)
                row[f"delta_{key}_lo"],row[f"delta_{key}_hi"] = lo,hi
        rows.append(row)
    return baseline,rows


def promotion(reports,replay):
    issues = []
    for split,(rates,base) in reports.items():
        for k in ("joint","all_f1"):
            if rates["macro"][k]<=base["macro"][k]:
                issues.append(f"{split} macro {k} did not improve")
            if rates["night"][k]<base["night"][k]-1e-12:
                issues.append(f"{split} night {k} regressed")
            if rates["day"][k]<=base["day"][k]:
                issues.append(f"{split} day {k} did not improve")
        for k in ("cell_all_f1","cell_ge3_f1"):
            if rates["macro"][k]<base["macro"][k]-1e-12:
                issues.append(f"{split} macro {k} regressed")
        for p in PHASES:
            if rates[p]["alerts"]>1.05*base[p]["alerts"]:
                issues.append(f"{split} {p} exceeded 105% of baseline alerts")
            if any(rates[p][k]<base[p][k]-.01 for k in ("cell_all_recall","cell_ge3_recall")):
                issues.append(f"{split} {p} one-cell recall decreased by more than 1 pp")
    new,old = reports["development"]
    if new["macro"]["joint"]-old["macro"]["joint"]<.005:
        issues.append("development macro J gain is below 0.005")
    if any(r["score_drift"]!=0 or r["changed_alerts"]!=0 for r in replay.values()):
        issues.append("Nonzero calibration or development replay drift")
    return issues


def audit_constants(panels):
    path = f.OUT/"stage6_signal_audit.csv"
    with path.open(encoding="utf8",newline="") as file:
        rows = list(csv.DictReader(file))
    lookup = {}
    for p in panels:
        data = p.data
        x = np.concatenate([data.window(i,"values")[0] for i in range(len(data.cases))])
        for phase in PHASES:
            use = p.day==(phase=="day")
            groups = {"fire_vs_bg":(p.y==0)&use,"center_vs_unknown":(p.y==-1)&use,
                      "center_vs_exact_1cell_halo":p.halo(phase)}
            for group,negative in groups.items():
                ids = negative|((p.y>0)&use)
                found = np.ptp(x[ids],axis=0)
                lookup[data.role,phase,group] = {k for k,z in zip(data.header["names"],found,strict=True) if z==0}
    for r in rows:
        constant = r["signal"] in lookup[r["split"],r["phase"],r["group"]]
        r["constant"] = constant
        if constant:
            r.update(pr_auc="NaN",roc_auc="NaN",ap="NaN")
    rows.sort(key=lambda r:(r["split"],r["phase"],r["group"],r["constant"],
                            0 if r["constant"] else -float(r["pr_auc"])))
    f.table(path,rows)
    return sum(r["constant"] for r in rows)


def weights_inventory():
    inventory = {}
    for fold in range(train.FOLDS):
        for family in FAMILIES:
            tag = f"{family}_{fold}"
            p = train.STATE/f"{tag}_ema.pt"
            h = f.read(train.STATE/f"{tag}.json")["weights"]
            f.legacy.ev.verify(p,h)
            inventory[str(p)] = h
        new = f.read(STORE/"experts"/f"fold{fold}.json")["models"]
        old = [f.read(v.TAB/name/f"fold{fold}.json") for name in OLD_STACKS.values()]
        for rec in [*new.values(),*old]:
            for r in rec["models"].values():
                f.legacy.ev.verify(Path(r["file"]),r["sha256"])
                inventory[r["file"]] = r["sha256"]
    # Verify and bind the Stage 5 model weights used in the real-time anchor.
    locked = f.read(f.legacy.LOCK)
    names = set()
    for rule in locked["selected"]["multiframe_causal"].values():
        names.update(t["name"] for i in ("poor","rich") for t in rule["policy"][i])
    for key in names-{"subpixel"}:
        rec = locked["records"][key]
        path = f.legacy.STORE/rec["file"]
        f.legacy.ev.verify(path,rec["sha256"])
        inventory[str(path)] = rec["sha256"]
    sub = f.legacy.sp.Detector(f.legacy.ev.ROOT,"cpu")
    for name,r in sub.weights.items():
        path = f.bank.hole.STORE/name
        f.legacy.ev.verify(path,r["sha256"])
        inventory[str(path)] = r["sha256"]
    # Stage 5's own binding covers the residual and feature-generator weights.
    for name,digest in locked["weights"].items():
        f.legacy.ev.verify(Path(name),digest)
        inventory[name] = digest
    return inventory


def review():
    if f.LOCK.exists():
        raise FileExistsError(f.LOCK)
    cuda_runtime()
    policy = f.read(PRESELECT)
    if policy.get("dev_used_for_selection") is not False or policy["stage"]!="6A-v2":
        raise ValueError("Missing calibration freeze")
    f.legacy.ev.verify(f.legacy.LOCK,policy["anchor_lock"])
    f.legacy.ev.verify(STORE/"fusion_trials.csv",policy["trial_sha256"])
    f.legacy.ev.verify(train.STATE/"folds.json",policy["folds"])
    dest = STORE/"frozen_inputs.npz"
    f.legacy.ev.verify(dest,policy["score_sha256"])
    fit,early,cal,dev = (subject(role,True) for role in (*LEARN,"development"))
    if cal.provenance()!=policy["calibration"] or fit.provenance()!=policy["fit"]:
        raise ValueError("Changed study roster after freeze")
    with np.load(dest,allow_pickle=False) as cache:
        frozen = dict(cache)
    picked = policy["candidate"]
    c_dev()
    ca = v.Metrics(cal)
    de = v.Metrics(dev)
    rows = oof_report(fit,cal,frozen,picked)
    calibrate_scores = {r["recipe"]["branch"]:frozen[f"cal_{r['recipe']['branch']}"] for r in picked.values()}
    packed = [(ca,frozen["anchor"],calibrate_scores),(de,v.baseline(dev)["multiframe_causal"],
                                                    score_selected(dev,picked))]
    reports,replay = {},{}
    for panel,anchor,hints in packed:
        split = panel.data.role
        reference = panel_result(panel,anchor,hints,picked)
        rates,_,scores,flags = reference
        base,out = survey(panel,hints,anchor,picked,reference,split)
        rows.extend(out)
        reports[split] = rates,base
        if split=="calibration":
            cross = panel_result(panel,anchor,hints,picked,True)
            base,out = survey(panel,hints,anchor,picked,cross,"cal_utc_loo")
            rows.extend(out)
            reports["cal_utc_loo"] = cross[0],base
        actual_base = v.baseline(panel.data)["multiframe_causal"]
        actual_hints = score_selected(panel.data,picked,True)
        _,_,score2,flag2 = panel_result(panel,actual_base,actual_hints,picked)
        x,a = (np.stack([d[k] for k in PHASES]) for d in (scores,flags))
        xx,aa = (np.stack([d[k] for k in PHASES]) for d in (score2,flag2))
        replay[split] = dict(score_drift=float(np.max(np.abs(xx-x))),changed_scores=int((xx!=x).sum()),
                             changed_alerts=int((aa!=a).sum()),score_sha256=v.array_hash(x),
                             replay_sha256=v.array_hash(xx),alerts_sha256=v.array_hash(a))
        print("Review",split,replay[split],flush=True)
    path = f.OUT/"stage6_val_summary.csv"
    with path.open(encoding="utf8",newline="") as file:
        old = [r for r in csv.DictReader(file) if r.get("version")!="6A-v2"]
    f.table(path,old+rows)
    constants = audit_constants((v.Metrics(early),ca,de))
    issues = promotion(reports,replay)
    lock = dict(stage="6A-v2",sealed=not issues,heldout_never_opened=True,future_slots=0,
                dev_used_for_selection=False,latency_min=0,review_only_development=dev.provenance(),
                cal_frozen_recipe=f.sha256(PRESELECT),parameters_sha256=f.legacy.order_hash(
                    [str(picked[k]["recipe"])+str(picked[k]["normal"]) for k in PHASES]),
                selected={"stage6_causal":dict(phases=picked,replay=replay)} if not issues else {},
                candidate=picked,replay=replay,blockers=issues,audited_constants=constants,
                context="Five timestamped inputs with inherited causal prior-day backgrounds.",
                scores=f.sha256(dest),anchor_lock=f.sha256(f.legacy.LOCK),
                sources={str(p):f.sha256(p) for p in (
                         Path(__file__),Path(models.__file__),Path(train.__file__),Path(v.__file__),
                         *f.DEPENDENCIES,Path(f.legacy.__file__),Path(v.J.__file__))},
                weights=weights_inventory(),
                tables={str(p):f.sha256(p) for p in (f.OUT/"stage6_rounds.csv",path,f.OUT/"stage6_signal_audit.csv")})
    f.save(STORE/"review.json",lock)
    if not issues:
        f.save(f.LOCK,lock)
    print("Stage 6A-v2 review",issues,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("train-c","search","review","run"))
    action = parser.parse_args().action
    if action in ("train-c","run"):
        train_c()
    if action in ("search","run"):
        search_freeze()
    if action in ("review","run"):
        review()
