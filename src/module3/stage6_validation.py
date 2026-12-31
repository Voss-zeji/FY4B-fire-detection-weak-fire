"""Stage 6A grouped stacking, fixed-domain scoring and replay."""

import argparse
from collections import Counter
from hashlib import sha256
from inspect import getsource
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score
import torch
import xgboost as xgb

from module1.compare import one_cell_hits
from . import stage6_features as f, stage6_models as models, stage6_train as train

# Use the bank as feature provenance. Both h3 caches and the full Stage 5 view inherit
# prior-day background context; therefore a candidate from this recipe cannot certify
# a literal five-raw-frame receptive field.
INHERITED_PRIOR = True
PHASES = ("day","night")
BASES = ("multiframe_causal","subpixel","residual")
MIN_GAIN = .002
J = f.legacy.ev.f1
TRIALS = [
    ("tree_shared_000", "tree", .0, False, 4),
    ("tree_sza_015", "tree", .15, True, 4),
    ("tree_sza_035", "tree", .35, True, 4),
    ("tree_sza_060", "tree", .6, True, 4),
    ("tree_sza_100", "tree", 1., True, 4),
    ("mlp_halo_035", "mlp", .35, False, 0),
    ("mlp_halo_060", "mlp", .6, False, 0),
    ("tree_shared_035_deeper", "tree", .35, False, 6),
]
TAB = f.STORE/"stack"
FIRST_STACK_SOURCE = "aeda87b923060eb40658eea35ff959d32459bd5da9b056ed3e2118f0f3cce292"


def training_source():
    functions = (tree_fit, raw5_columns, stack_data, iter_tab, tabular, sza_weights)
    return sha256("".join(getsource(fn) for fn in functions).encode()).hexdigest()


def check_recipe(saved, current, field):
    if saved!=current and not (saved[field]==FIRST_STACK_SOURCE and
                               dict(saved,**{field:current[field]})==current):
        raise ValueError("Changed stack recipe")


def point_rows(data,indices):
    return np.concatenate([np.arange(data.bounds[i],data.bounds[i+1]) for i in indices])


class Metrics:
    def __init__(self,data):
        self.data = data
        self.y = data.meta["y"]
        self.day = data.meta["day"]
        stamps = [c["scan_utc"] for c in data.cases]
        xy = np.empty((len(self.y),2),"i4")
        for i,c in enumerate(data.cases):
            native, = data.window(i,"native")
            xy[data.span(i)] = np.argwhere(native)+[c["window"]["row"],c["window"]["col"]]
        self.xy = xy
        self.stamps = np.array(stamps)
        self.groups = {}
        for phase in PHASES:
            groups = []
            for stamp in sorted({s for s,c in zip(stamps,data.cases) if c["phase"]==phase}):
                rows = point_rows(data,np.flatnonzero(self.stamps==stamp))
                rows = rows[(self.y[rows]!=-2) & (self.day[rows]==(phase=="day"))]
                groups.append((stamp[:10],rows))
            self.groups[phase] = groups

    def halo(self,phase):
        """Subset of unresolved pixels with a same-scan reference at Chebyshev radius one."""
        out = np.zeros(len(self.y),bool)
        for _,rows in self.groups[phase]:
            y = self.y[rows]
            unknown, positive = rows[y==-1], rows[y>0]
            if len(positive):
                distance = cKDTree(self.xy[positive]).query(self.xy[unknown],p=np.inf)[0]
                out[unknown] = distance<=1
        return out

    def daily(self,phase,flags):
        days = {}
        for date,rows in self.groups[phase]:
            y,alarms = self.y[rows],flags[rows]
            counts = J.counts(y,alarms)
            xy = self.xy[rows]
            alert = np.unique(xy[alarms],axis=0)
            counts["cell_alerts"] = len(alert)
            for k,key in enumerate(("all","ge3","ge10"),1):
                ref = np.unique(xy[y>=k],axis=0)
                counts[f"cell_{key}_ref"] = len(ref)
                counts[f"cell_{key}_tp"] = one_cell_hits(ref,alert)
            days.setdefault(date,Counter()).update(counts)
        return days

    @staticmethod
    def rates(totals):
        counts = Counter()
        for row in totals.values():
            counts.update(row)
        result = dict(**counts,**J.metrics(counts))
        result["unknown_fraction"] = counts["unknown"]/max(1,counts["alerts"])
        for key in ("all","ge3","ge10"):
            n,tp = counts[f"cell_{key}_ref"],counts[f"cell_{key}_tp"]
            result[f"cell_{key}_recall"] = tp/n if n else None
            result[f"cell_{key}_f1"] = 2*tp/(n+counts["cell_alerts"]) if n else None
        return result


def exact_halo_audit(panels):
    path = f.OUT/"stage6_signal_audit.csv"
    import csv
    with path.open(encoding="utf8",newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["group"]!="center_vs_exact_1cell_halo"]
    for panel in panels:
        data = panel.data
        x = np.concatenate([data.window(i,"values")[0] for i in range(len(data.cases))])
        for phase in PHASES:
            halo = panel.halo(phase)
            use = halo | ((panel.y>0)&(panel.day==(phase=="day")))
            target = panel.y[use]>0
            for j,name in enumerate(data.header["names"]):
                s = x[use,j]
                p,r,_ = precision_recall_curve(target,s)
                rows.append(dict(split=data.role,phase=phase,group="center_vs_exact_1cell_halo",
                                 signal=name,pr_auc=auc(r,p),roc_auc=roc_auc_score(target,s),
                                 ap=average_precision_score(target,s),n_pos=int(target.sum()),
                                 n_neg=int((~target).sum())))
    f.table(path,rows)


def baseline(data):
    """Replay the archived Stage 5 causal policy using only the allowed role's scores."""
    if data.role not in ("calibration","development"):
        raise ValueError("Fit has no frozen residual margin")
    mm = f.legacy
    lock = f.read(mm.LOCK)
    if lock["latency_min"][mm.CAUSAL]!=0:
        raise ValueError("Different Stage 5 causal policy")
    sub = mm.sp.Detector(mm.ev.ROOT,"cpu")
    if sub.spec["names"]!=data.info["names"]:
        raise ValueError("Different Stage 3 inputs")
    margin = data.meta["margin"]
    result = dict(residual=margin,subpixel=np.empty(len(margin)),multiframe_causal=np.empty(len(margin)))
    extra_names,extra = f.panel(data.role)[4]
    features = mm.order_hash(data.info["names"]+f.read(mm.STORE/f"{data.role}.json")["names"])
    for phase in PHASES:
        use = data.meta["day"]==(phase=="day")
        z = sub.score_matrix(phase,data.raw[use],margin[use])
        result["subpixel"][use] = z-sub.cutoffs[phase]
        policy = lock["selected"][mm.CAUSAL][phase]["policy"]
        terms = {t["name"] for t in policy["poor"]+policy["rich"]}
        scores = dict(subpixel=z[:,None])
        for name in terms-{"subpixel"}:
            with np.load(mm.STORE/f"{data.role}_{name}.npz",allow_pickle=False) as cached:
                if cached["weights"].item()!=lock["records"][name]["sha256"] or cached["features"].item()!=features:
                    raise ValueError(f"Changed Stage 5 predictions {name}")
                scores[name] = cached["scores"][use]
        poor = extra[use,extra_names.index("mf_prev_cnt")]<2
        result[mm.CAUSAL][use] = mm.combine(scores,policy,poor)
    return result


def load_deep(data,fold,family):
    tag = f"{family}_{fold}"
    path = train.SCORES/f"{tag}_{data.role}.npz"
    rec = f.read(path.with_suffix(".json"))
    if (rec["inputs"]["features"]!=data.provenance()
            or rec["inputs"]["weights"]!=f.sha256(train.STATE/f"{tag}_ema.pt")):
        raise ValueError("Stale family predictions")
    f.legacy.ev.verify(path,rec["sha256"])
    with np.load(path,allow_pickle=False) as cache:
        values = cache["scores"]
    return rec["inputs"]["windows"],values


def tabular(data,i,a,b):
    values, = data.window(i,"values")
    extra = f.panel(data.role)[4][1]
    out = np.column_stack((data.raw[data.span(i)],extra[data.span(i)],values,a,b))
    if out.shape[1] != 202+len(data.header["names"])+8:
        raise ValueError("Unexpected tabular views")
    return out


def iter_tab(data,fold,wanted=None):
    ix,a = load_deep(data,fold,"A")
    bx,b = load_deep(data,fold,"B")
    if ix!=bx:
        raise ValueError("Family OOF alignment failed")
    offset = 0
    for i in ix:
        size = data.bounds[i+1]-data.bounds[i]
        if wanted is None or wanted[i]:
            yield i,tabular(data,i,a[offset:offset+size],b[offset:offset+size])
        offset += size
    if offset!=len(a) or offset!=len(b):
        raise ValueError("Missing family predictions")


def sza_weights(sza):
    lo = np.clip((51-sza)/12,0,1)
    hi = np.clip((sza-59)/12,0,1)
    return np.stack((lo,1-lo-hi,hi),1)


def tree_fit(x,y,weight,ex,ey,ew,depth,path):
    check = xgb.QuantileDMatrix(x,label=y,weight=weight,max_bin=128,nthread=3)
    early = xgb.QuantileDMatrix(ex,label=ey,weight=ew,max_bin=128,nthread=3,ref=check)
    net = xgb.train(dict(objective="binary:logistic",tree_method="hist",device="cuda",
                         max_depth=depth,max_bin=128,eta=.065,reg_lambda=18.,
                         min_child_weight=8,subsample=.9,colsample_bytree=.8,nthread=3,
                         seed=train.SEED,eval_metric="logloss"),
                    check,num_boost_round=900,evals=[(early,"early")],
                    early_stopping_rounds=30,verbose_eval=False)
    net = net[:net.best_iteration+1]
    f.publish(path,net.save_model)
    net.set_param(dict(device="cpu",nthread=3))
    return net


def raw5_columns(data):
    """Control of measured channels and current geometry only, with no h3 or prior-day terms."""
    base = ("t07","t13","sza","vza","edge","rail","split","area",
            *[f"opt{i}" for i in range(4)], *[f"opt_diff{i}" for i in range(4)])
    keys = data.header["names"]
    derived = ("cos_sza","sin_sza","cloud_edge_distance","reflect","glint_optical","sun_",
               "c07_","c13_","sza0_","sza1_","sza2_","p07_","view_grid_azimuth")
    return ([data.info["names"].index(k) for k in base],
            [i for i,k in enumerate(keys) if k.startswith(derived)])


def raw5_control(fit,early,cal,dev,assignment):
    base_cols,new_cols = raw5_columns(fit)
    def matrix(d,i):
        if raw5_columns(d)!=(base_cols,new_cols):
            raise ValueError("Inconsistent measured feature schema")
        values, = d.window(i,"values")
        return np.column_stack((d.raw[d.span(i),base_cols],values[:,new_cols]))
    def sample(d,windows):
        rng = np.random.default_rng(train.SEED)
        x,y,day = [],[],[]
        for i in windows:
            yy = d.meta["y"][d.span(i)]
            take = (yy!=0)&(yy!=-2) | ((yy==0)&(rng.random(len(yy))<.04))
            x.append(matrix(d,i)[take])
            y.append(yy[take])
            day.append(d.meta["day"][d.span(i)][take])
        return np.concatenate(x),np.concatenate(y),np.concatenate(day)
    ex,ey,ed = sample(early,range(len(early.cases)))
    scores = {s:np.zeros(len(d.raw),"f4") for s,d in (("oof",fit),("calibration",cal),("development",dev))}
    fold_cal = []
    records = []
    for fold in range(train.FOLDS):
        path = TAB/"raw5_control"/f"fold{fold}.json"
        config = dict(trial=["raw5_control","tree",.35,False,4],fold=fold,
                      sza=base_cols.index(fit.info["names"].index("sza")),inputs=fit.provenance(),
                      early=early.provenance(),base_cols=base_cols,new_cols=new_cols,
                      groups=f.sha256(train.STATE/"folds.json"),source=training_source())
        if path.exists():
            rec = f.read(path)
            check_recipe(rec["config"],config,"source")
            stack = restore_stack(rec)
        else:
            x,y,d = sample(fit,np.flatnonzero(assignment!=fold))
            members,weights = {},{}
            for phase in PHASES:
                m,v = d==(phase=="day"),ed==(phase=="day")
                dest = path.parent/f"fold{fold}_{phase}.ubj"
                wt = np.where(y[m]==-1,.35,np.where(y[m]>0,1.5,1.))
                et = np.where(ey[v]==-1,.35,np.where(ey[v]>0,1.5,1.))
                net = tree_fit(x[m],y[m]>0,wt,ex[v],ey[v]>0,et,4,dest)
                members[phase] = net
                weights[phase] = dict(file=str(dest),sha256=f.sha256(dest),trees=net.num_boosted_rounds())
            stack = Stack("tree",members,config["sza"])
            rec = dict(config=config,models=weights)
            f.save(path,rec)
        for split,data in (("oof",fit),("calibration",cal),("development",dev)):
            windows = np.flatnonzero(assignment==fold) if split=="oof" else range(len(data.cases))
            fold_scores = np.zeros_like(scores[split])
            for i in windows:
                fold_scores[data.span(i)] = stack.score(matrix(data,i),data.cases[i]["phase"]=="day")
            scores[split] += fold_scores
            if split=="calibration":
                fold_cal.append(fold_scores)
        records.append(rec)
        print("Frame-only control, fold",fold,flush=True)
    for split in ("calibration","development"):
        scores[split] /= train.FOLDS
    return scores,fold_cal,records


class Stack:
    def __init__(self,kind,members,sza):
        self.kind,self.members,self.sza = kind,members,sza

    @torch.inference_mode()
    def score(self,x,day):
        if self.kind=="mlp":
            logits = []
            for part in np.array_split(x,max(1,(len(x)+8191)//8192)):
                p = self.members["shared"](torch.from_numpy(part).cuda()).sigmoid().cpu().numpy()
                logits.append(.25*p[:,0]+.75*p[:,1])
            return np.concatenate(logits)
        phase = "day" if day else "night"
        base = self.members[phase].inplace_predict(x)
        if day:
            out = base.copy()
            weights = sza_weights(x[:,self.sza])
            for j in range(3):
                member = self.members.get(f"day{j}")
                use = weights[:,j]>0
                if member is not None and use.any():
                    out[use] += .70*weights[use,j]*(member.inplace_predict(x[use])-base[use])
            return out
        return base


def stack_data(data,fold,assignment=None):
    rng = np.random.default_rng(train.SEED+fold)
    y,x,d = [],[],[]
    wanted = None if assignment is None else assignment==(fold+1)%train.FOLDS
    for i,values in iter_tab(data,fold,wanted):
        label = data.meta["y"][data.span(i)]
        use = (label>0)|(label==-1)|((label==0)&(rng.random(len(label))<.065))
        x.append(values[use])
        y.append(label[use])
        d.append(data.meta["day"][data.span(i)][use])
    return np.concatenate(x),np.concatenate(y),np.concatenate(d)


def stack_model(trial,fold,fit,early,assignment,samples):
    name,kind,halo,gated,depth = trial
    folder = TAB/name
    receipt = folder/f"fold{fold}.json"
    sza = fit.info["names"].index("sza")
    config = dict(seed=train.SEED+fold, trial=list(trial), fold=fold, sza=sza,
                  fold_recipe=f.sha256(train.STATE/"folds.json"),
                  inputs=[fit.provenance(),early.provenance()],
                  image_weights={k:f.sha256(train.STATE/f"{k}_{fold}_ema.pt") for k in models.FAMILIES},
                  code=training_source())
    if receipt.exists():
        rec = f.read(receipt)
        check_recipe(rec["config"],config,"code")
        return restore_stack(rec),rec
    (x,y,d),(ex,ey,ed) = samples
    members,paths = {},{}
    if kind=="mlp":
        path = folder/f"fold{fold}.pt"
        torch.manual_seed(config["seed"])
        net = models.ResidualMLP(x.shape[1]).cuda()
        args = [tuple(torch.from_numpy(a) for a in panel) for panel in samples]
        state = train.optimize(net,*args,lambda m,v,_:m(v),path,config,
                               batch_size=2048,lr=.001,bg=1.,halo=halo)
        net.load_state_dict(state["weights"])
        members["shared"] = net.eval()
        paths["shared"] = dict(file=str(path),sha256=f.sha256(path),channels=x.shape[1],
                               epochs=len(state["history"]),best_epoch=state["best_epoch"])
    else:
        specs = [("day",d,ed),("night",~d,~ed)]
        if gated:
            for j in range(3):
                use,valid = d&(sza_weights(x[:,sza])[:,j]>0),ed&(sza_weights(ex[:,sza])[:,j]>0)
                if (y[use]>0).sum()>=30 and (ey[valid]>0).sum()>=10:
                    specs.append((f"day{j}",use,valid))
        for key,use,valid in specs:
            path = folder/f"fold{fold}_{key}.ubj"
            weight = np.where(y>0,np.where(y==1,1.6,1.2),np.where(y==-1,halo,1.))
            val_weight = np.where(ey>0,np.where(ey==1,1.6,1.2),np.where(ey==-1,halo,1.))
            members[key] = tree_fit(x[use],y[use]>0,weight[use],ex[valid],ey[valid]>0,
                                    val_weight[valid],depth,path)
            paths[key] = dict(file=str(path),sha256=f.sha256(path),trees=members[key].num_boosted_rounds())
    rec = dict(config=config,models=paths)
    f.save(receipt,rec)
    return Stack(kind,members,sza),rec


def restore_stack(rec):
    kind = rec["config"]["trial"][1]
    members = {}
    for key,r in rec["models"].items():
        path = Path(r["file"])
        f.legacy.ev.verify(path,r["sha256"])
        if kind=="mlp":
            net = models.ResidualMLP(r["channels"]).cuda()
            net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["weights"])
            members[key] = net.eval()
        else:
            members[key] = f.legacy.peak_boost.load(path)
    return Stack(kind,members,rec["config"]["sza"])


def deep_options(data,fold,family,assignment):
    windows,arr = load_deep(data,fold,family)
    result = np.zeros((len(data.raw),4),"f4")
    rows = point_rows(data,windows)
    result[rows] = arr
    if assignment is not None:
        result[assignment[data.meta["window"]]!=fold] = 0
    return result


def stack_scores(data,fold,model,assignment):
    score = np.zeros(len(data.raw),"f4")
    wanted = None if assignment is None else assignment==fold
    for i,x in iter_tab(data,fold,wanted):
        score[data.span(i)] = model.score(x,data.cases[i]["phase"]=="day")
    return score


def macro(parts):
    """Macro rates are phase means. Absolute counts are the pooled counts."""
    return {key:(None if v is None or parts[1][key] is None else
                 (v+parts[1][key])/2 if isinstance(v,float) else v+parts[1][key])
            for key,v in parts[0].items()}


def calibrate(panel,scores,baseline_daily,protect):
    cutoffs = {}
    for phase in PHASES:
        use = (panel.day==(phase=="day")) & (panel.y!=-2)
        y,x = panel.y[use],scores[use]
        cut,best = J.optimum(y,x)
        if protect:
            reference = panel.rates(baseline_daily[phase])
            keys = [f"cell_{k}_recall" for k in ("all","ge3","ge10")]
            around = np.quantile(x[y>0],np.linspace(.01,.96,23))
            top = np.sort(x)
            budget = min(max(reference["alerts"],1),len(top))
            choices = np.unique(np.r_[cut,around,top[-budget]])
            best_rank = None
            for candidate in choices:
                rates = panel.rates(panel.daily(phase,scores>=candidate))
                gaps = [rates[k]-reference[k] for k in keys if reference[k] is not None]
                rank = (min(gaps)>=0, min(min(gaps),0),rates["joint"]+.15*rates["cell_all_f1"],candidate)
                if best_rank is None or rank>best_rank:
                    cut,best_rank = candidate,rank
        cutoffs[phase] = float(cut)
    return cutoffs


def relative_interval(new,base,key,seed):
    if new.keys()!=base.keys():
        raise ValueError("Paired dates disagree")
    union = list(new)
    if len(union)<2:
        return None,None
    metric = "joint" if key=="joint" else "all_f1"
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(len(union),np.full(len(union),1/len(union)),size=5000)
    def sample(daily):
        fields = ["bg","unknown",*(g+"_tp" for g in J.GROUPS),*(g+"_ref" for g in J.GROUPS)]
        tab = np.array([[daily[date][k] for k in fields] for date in union])
        size = len(J.GROUPS)
        ns = len(draws)
        sums = draws@tab
        fp = sums[:,0]+sums[:,1]
        tp,ref = sums[:,2:2+size],sums[:,2+size:]
        rates = np.divide(2*tp,ref+tp+fp[:,None],out=np.full((ns,size),np.nan),where=ref>0)
        return rates@np.array(list(J.WEIGHTS.values())) if metric=="joint" else rates[:,0]
    distribution = sample(new)-sample(base)
    finite = distribution[np.isfinite(distribution)]
    return tuple(map(float,np.quantile(finite,[.025,.975]))) if len(finite) else (None,None)


def notes(split):
    if split=="oof":
        return ("UTC-date held-out with fold-specific cutoffs from calibration. "
                "Frozen baselines unavailable: fit has no residual margin.")
    return "Thresholds calibrated on calibration. Both panels used for iterative selection."


def evaluation(panels,scores,cuts,fold_cuts,assignment,bases,tag):
    rows = []
    gates = []
    for split,panel in panels.items():
        phases = []
        for phase in PHASES:
            if split=="oof":
                by_fold = [r[phase] for r in fold_cuts]
                cutoff = np.asarray(by_fold)[assignment[panel.data.meta["window"]]]
                label = "|".join(f"{t:.9g}" for t in by_fold)
            else:
                cutoff = label = cuts[phase]
            daily = panel.daily(phase,scores[split]>=cutoff)
            rates = panel.rates(daily)
            phases.append(rates)
            row = dict(candidate=tag,split=split,phase=phase,threshold=label,
                       dates=len(daily),**rates,notes=notes(split))
            for baseline,parts in bases.get(split,{}).items():
                ref = panel.rates(parts[phase])
                for metric in ("all_f1","joint","faint_f1","cell_all_f1","cell_ge3_f1","cell_ge10_f1",
                               "cell_all_recall","cell_ge3_recall","cell_ge10_recall"):
                    a,b = rates[metric],ref[metric]
                    row[f"delta_{baseline}_{metric}"] = a-b if a is not None and b is not None else None
                for key in ("all_f1","joint"):
                    delta = row[f"delta_{baseline}_{key}"]
                    if delta is not None and delta>0:
                        low,high = relative_interval(daily,parts[phase],key,train.SEED)
                    else:
                        low,high = None,None
                    row[f"delta_{baseline}_{key}_lo"],row[f"delta_{baseline}_{key}_hi"] = low,high
                    gates.append(low is not None and low>0)
                gates.extend(row[f"delta_{baseline}_cell_{key}_recall"] is not None and
                             row[f"delta_{baseline}_cell_{key}_recall"]>=0
                             for key in ("all","ge3","ge10"))
            rows.append(row)
        rows.append(dict(candidate=tag,split=split,phase="macro",**macro(phases),notes=notes(split)))
    return rows,all(gates)


def deep_blend(pred,power,ratio=0.):
    p = (1-power)*pred[:,0]+power*pred[:,1]
    return p*(1-ratio+ratio*np.sqrt(pred[:,3].clip(0,1)))


def summarize_baselines(cal,dev):
    bases,rows = {},[]
    for d in (cal,dev):
        split = d.data.role
        assert split in ("calibration","development")
        b = baseline(d.data)
        bases[split] = {}
        for key,score in b.items():
            base_daily = {phase:d.daily(phase,score>=0) for phase in PHASES}
            bases[split][key] = base_daily
            rates = [d.rates(base_daily[phase]) for phase in PHASES]
            rows.extend(dict(candidate=key,split=split,phase=phase,threshold=0.,**rate)
                        for phase,rate in zip(PHASES,rates,strict=True))
            rows.append(dict(candidate=key,split=split,phase="macro",**macro(rates)))
    return bases,rows


def array_hash(a):
    from hashlib import sha256
    return sha256(np.ascontiguousarray(a)).hexdigest()


def recipe_weights(recipe):
    if "phase_routes" in recipe:
        return {p:h for r in recipe["phase_routes"].values() for p,h in recipe_weights(r).items()}
    paths = ([] if recipe.get("raw5") else
             [train.STATE/f"{family}_{k}_ema.pt" for family in models.FAMILIES for k in range(train.FOLDS)])
    for stack in recipe.get("records",[]):
        paths.extend(Path(r["file"]) for r in stack["models"].values())
    return {str(p):f.sha256(p) for p in paths}


class Detector:
    """Zero-future inference from five-slot sequence and aligned Stage 3 rows."""

    def __init__(self,recipe):
        self.recipe = recipe
        if "phase_routes" in recipe:
            self.routes = {key:Detector(r) for key,r in recipe["phase_routes"].items()}
            return
        self.stack = [restore_stack(rec) for rec in recipe.get("records",[])]
        if recipe.get("raw5"):
            return
        self.net = {}
        for family,builder in models.FAMILIES.items():
            for k in range(train.FOLDS):
                path = train.STATE/f"{family}_{k}_ema.pt"
                rec = torch.load(path,map_location="cpu",weights_only=True)
                net = builder().cuda()
                net.load_state_dict(rec["weights"])
                self.net[family,k] = net.eval()
        self.rules = f.registration()[1]

    def score(self,seq,base,names,phase):
        if "phase_routes" in self.recipe:
            return self.routes[phase].score(seq,base,names,phase)
        if self.recipe.get("raw5"):
            # Reconstruct just the measured part of the view, independent of the cached h3 values.
            seq = {**seq, **{k:np.zeros_like(seq[k]) for k in ("h3_zr","h3_dt","h3_zfire")}}
        _,values,cube = f.extract(seq,base,names,phase)
        if self.recipe.get("raw5"):
            cfg = self.recipe["records"][0]["config"]
            x = np.column_stack((base[:,cfg["base_cols"]],values[:,cfg["new_cols"]]))
            return sum((member.score(x,phase=="day") for member in self.stack))/train.FOLDS
        later = None
        if self.stack:
            keys,later = f.legacy.extra_features(seq,base[:,names.index("sza")],phase,self.rules)
            if len(keys)!=53:
                raise ValueError("Different causal features")
        output = np.zeros(len(base),"f4")
        stacked = np.zeros_like(output)
        for k in range(train.FOLDS):
            a,b = (train.image_score(self.net[family,k],cube,seq["native"],phase)
                   for family in models.FAMILIES)
            output += design(self.recipe,a,b)
            if self.stack:
                stacked += self.stack[k].score(np.column_stack((base,later,values,a,b)),phase=="day")
        output /= train.FOLDS
        if self.stack:
            weight = np.float64(self.recipe["stack_day"] if phase=="day" else self.recipe["stack_night"])
            # Match the vector arithmetic used by the selected-score path.
            output = ((1-weight)*output.astype("f8")+weight*(stacked/train.FOLDS).astype("f8")).astype("f4")
        return output


def design(recipe,a,b):
    return (recipe["alpha"]*deep_blend(a,recipe["power"],recipe["ratio"])+
            (1-recipe["alpha"])*deep_blend(b,recipe["power"],recipe["ratio"]))


def replay(data,detector,expected,cutoffs):
    actual = np.empty(len(data.raw),"f4")
    for i,case in enumerate(data.cases):
        span = data.span(i)
        seq = f.sequence(case,data.role)
        actual[span] = detector.score(seq,data.raw[span],data.info["names"],case["phase"])
    cut = np.where(data.meta["day"],cutoffs["day"],cutoffs["night"])
    drift = np.abs(actual-expected)
    return dict(score_sha256=array_hash(actual),cached_score_sha256=array_hash(expected),
                max_abs_score_drift=float(drift.max()),changed_scores=int((drift!=0).sum()),
                changed_alerts=int(((actual>=cut)!=(expected>=cut)).sum()))


def verify_lock():
    lock = f.read(f.LOCK)
    if lock["future_slots"]!=0 or lock["sealed"] is not True or lock["blockers"]:
        raise ValueError("Different lock protocol")
    for group in ("sources","weights","tables"):
        for file,digest in lock[group].items():
            f.legacy.ev.verify(Path(file),digest)
    for rec in lock["selected"].values():
        if any(r["changed_scores"] or r["changed_alerts"] for r in rec["replay"].values()):
            raise ValueError("Replay drift")
    print(f.sha256(f.LOCK),flush=True)


def search(fit,early,cal,dev,assignment):
    """Run mandatory variants and then distinct refinements until three successive stalls."""
    panels = dict(oof=Metrics(fit),calibration=Metrics(cal),development=Metrics(dev))
    bases,base_rows = summarize_baselines(panels["calibration"],panels["development"])
    exact_halo_audit((Metrics(early),panels["calibration"],panels["development"]))
    results,rounds,recipes = [],[],{}
    best = np.array([0.,0.])
    stale = 0
    scopes = dict(oof=fit,calibration=cal,development=dev)
    winner = {"main":None,"balanced":None}
    phase_best = {}

    def record(name,recipe,scores,cal_by_fold,protect,mandatory):
        nonlocal best,stale
        cuts = calibrate(panels["calibration"],scores["calibration"],
                         bases["calibration"]["multiframe_causal"],protect)
        # Never apply the score cutoff of five averaged models to a single fold model.
        # Fold cutoffs use the independent calibration windows and preserve OOF labels.
        fold_cuts = [calibrate(panels["calibration"],s,bases["calibration"]["multiframe_causal"],protect)
                     for s in cal_by_fold]
        rows,gates = evaluation(panels,scores,cuts,fold_cuts,assignment,bases,name)
        macro_rows = [r for r in rows if r["phase"]=="macro"]
        trace = {f'{r["split"]}_{k}':r[k] for r in macro_rows for k in ("all_f1","joint","cell_all_f1")}
        pair = np.mean([[r["joint"],r["all_f1"]] for r in macro_rows],0)
        improvement = pair-best
        stale = stale+1 if not mandatory and (improvement<MIN_GAIN).all() else 0
        best = np.maximum(best,pair)
        summary = dict(candidate=name,threshold_mode="protected" if protect else "joint",
                       alpha=recipe["alpha"],power=recipe["power"],ratio=recipe["ratio"],
                       stack_day=recipe["stack_day"],stack_night=recipe["stack_night"],
                       macro_gain_J=float(improvement[0]),macro_gain_F1=float(improvement[1]),
                       plateau_rounds=stale,known_split_tests=gates,**trace)
        if "trial" in recipe:
            summary.update(halo_weight=recipe["trial"][2], stack=recipe["trial"][1],
                           sza_experts=recipe["trial"][3])
        rounds.append(summary)
        results.extend(rows)
        recipes[name] = dict(recipe=recipe,cuts=cuts,fold_cuts=fold_cuts)
        if "phase_routes" not in recipe:
            for phase in PHASES:
                parts = [r for r in rows if r["phase"]==phase]
                coverage = min(r.get("delta_multiframe_causal_cell_all_recall",0) for r in parts)
                utility = np.mean([.45*r["joint"]+.40*r["all_f1"]+.15*r["cell_all_f1"] for r in parts])
                rank = (coverage>=0,float(utility))
                if phase not in phase_best or rank>phase_best[phase]["rank"]:
                    phase_best[phase] = dict(rank=rank, recipe=recipe, name=name, scores={
                        s:scores[s][d.meta["day"]==(phase=="day")] for s,d in scopes.items()},
                        fold_cal=[s[cal.meta["day"]==(phase=="day")] for s in cal_by_fold])
        for key,score in (("main",float(pair.mean())),
                          ("balanced",float(np.mean([r["cell_all_f1"] for r in macro_rows])))):
            rank = (gates,score)
            if winner[key] is None or rank>winner[key]["rank"]:
                dest = f.STORE/f"provisional_{key}.npz"
                f.publish(dest,lambda p:np.savez(p,**scores))
                winner[key] = dict(name=name,rank=rank,path=str(dest))
        f.table(f.OUT/"stage6_rounds.csv",rounds)
        f.table(f.OUT/"stage6_val_summary.csv",base_rows+results)
        f.save(f.STORE/"search.json",dict(trials=recipes,winner=winner,stale=stale))
        print(name, {k:round(v,5) for k,v in trace.items()}, "stalls",stale,flush=True)

    # Score each family with its own date-held model, preserving an untouched stack fold.
    deep = {}
    for split,data in scopes.items():
        deep[split] = tuple([deep_options(data,k,family,assignment if split=="oof" else None)
                             for k in range(train.FOLDS)] for family in models.FAMILIES)
    def scores_for(recipe,stack=None,stack_weight=None,fold_stack=None):
        result = {}
        for split,(af,bf) in deep.items():
            score = sum((design(recipe,a,b) for a,b in zip(af,bf,strict=True)))
            if split!="oof":
                score /= train.FOLDS
            if stack is not None:
                w = np.where(scopes[split].meta["day"],*stack_weight)
                score = ((1-w)*score+w*stack[split]).astype("f4")
            result[split] = score.astype("f4",copy=False)
        a,b = deep["calibration"]
        fold_cal = [design(recipe,x,y) for x,y in zip(a,b,strict=True)]
        if fold_stack is not None:
            w = np.where(cal.meta["day"],*stack_weight)
            fold_cal = [((1-w)*s+w*t).astype("f4") for s,t in zip(fold_cal,fold_stack,strict=True)]
        return result,fold_cal

    for k,alpha in (("unet",1.),("transformer",0.),("deep_mean",.5)):
        recipe = dict(alpha=alpha,power=.65,ratio=0.,stack_day=0.,stack_night=0.)
        record(k,recipe,*scores_for(recipe),False,True)

    raw_scores,raw_cal,raw_records = raw5_control(fit,early,cal,dev,assignment)
    raw_recipe = dict(alpha=0.,power=0.,ratio=0.,stack_day=1.,stack_night=1.,
                      records=raw_records,trial=raw_records[0]["config"]["trial"],raw5=True)
    record("raw5_control",raw_recipe,raw_scores,raw_cal,False,True)

    samples = {}
    for trial in TRIALS:
        key = trial[0]
        records = []
        stack = {s:np.zeros(len(d.raw),"f4") for s,d in scopes.items()}
        fold_cal = []
        for fold in range(train.FOLDS):
            if fold not in samples:
                samples[fold] = (stack_data(fit,fold,assignment),stack_data(early,fold))
            model,rec = stack_model(trial,fold,fit,early,assignment,samples[fold])
            records.append(rec)
            for split,d in scopes.items():
                values = stack_scores(d,fold,model,assignment if split=="oof" else None)
                stack[split] += values
                if split=="calibration":
                    fold_cal.append(values)
        for split in ("calibration","development"):
            stack[split] /= train.FOLDS
        recipe = dict(alpha=.5,power=.65,ratio=0.,stack_day=1.,stack_night=1.,records=records,trial=list(trial))
        record(key,recipe,*scores_for(recipe,stack,(1.,1.),fold_cal),False,True)
        if trial[2]==.35 or trial[2]==.6:
            f.publish(TAB/f"{key}_blend.npz",lambda p:np.savez(p,**stack,fold_cal=fold_cal))

    day,night = (phase_best[p] for p in PHASES)
    if day["name"]!=night["name"]:
        routed = {}
        for split,data in scopes.items():
            routed[split] = np.empty(len(data.raw),"f4")
            use = data.meta["day"]
            routed[split][use],routed[split][~use] = day["scores"][split],night["scores"][split]
        recipe = dict(alpha=.5,power=.65,ratio=0.,stack_day=0.,stack_night=0.,
                      phase_routes={p:phase_best[p]["recipe"] for p in PHASES})
        raw = [np.empty(len(cal.raw),"f4") for _ in range(train.FOLDS)]
        for i in range(train.FOLDS):
            use = cal.meta["day"]
            raw[i][use],raw[i][~use] = day["fold_cal"][i],night["fold_cal"][i]
        record(f"route_{day['name']}_day_{night['name']}_night",recipe,routed,raw,True,False)

    # Refine the centre-head strength, local-maximum score, phase fusion and recall floor.
    ideas = [
        ("peak_consensus",.50,.85,.2,0.,0.,None,False),
        ("high_recall",.65,.25,0.,0.,0.,None,True),
        ("phase_blend",.40,.55,.10,.85,.55,"tree_sza_035",True),
        ("mlp_fusion",.60,.65,.18,.55,.65,"mlp_halo_035",False),
        ("tree_centre",.50,.90,.35,.80,.50,"tree_shared_035_deeper",False),
        ("adaptive_halo",.35,.70,.08,.85,.80,"tree_sza_060",False),
        ("retain_heat",.75,.35,.05,.40,.60,"mlp_halo_060",True),
        ("deep_peak",.70,.70,.30,0.,0.,None,False),
    ]
    for name,a,b,c,day,night,key,protect in ideas:
        recipe = dict(alpha=a,power=b,ratio=c,stack_day=day,stack_night=night)
        stack = None
        fold_cal = None
        if key is not None:
            recipe.update(records=recipes[key]["recipe"]["records"],trial=recipes[key]["recipe"]["trial"])
            with np.load(TAB/f"{key}_blend.npz",allow_pickle=False) as cache:
                stack = dict(cache)
                fold_cal = stack.pop("fold_cal")
        record(name,recipe,*scores_for(recipe,stack,(day,night),fold_cal),protect,False)
        if stale>=3:
            break

    selected = {}
    for mode,key in (("stage6_causal","main"),("stage6_balanced","balanced")):
        win = winner[key]
        if any(r["candidate"]==win["name"] for r in selected.values()):
            continue
        candidate = recipes[win["name"]]
        detector = Detector(candidate["recipe"])
        with np.load(win["path"],allow_pickle=False) as saved:
            checks = {d.role:replay(d,detector,saved[d.role],candidate["cuts"]) for d in (cal,dev)}
        selected[mode] = dict(candidate=win["name"],**candidate,replay=checks)
        del detector
    blockers = ["Frozen residual, subpixel and multiframe_causal do not have fit OOF comparators."]
    def measured_only(recipe):
        if "phase_routes" in recipe:
            return all(measured_only(r) for r in recipe["phase_routes"].values())
        return recipe.get("raw5",False)
    if INHERITED_PRIOR and any(not measured_only(item["recipe"]) for item in selected.values()):
        blockers.append("The requested cached h3/Stage 5 channels inherit prior-day background inputs.")
    if stale<3:
        blockers.append("The measured improvement did not meet the three-round plateau rule.")
    if not winner["main"]["rank"][0]:
        blockers.append("The provisional main candidate did not clear all cal/dev improvement and recall gates.")
    if any(r["changed_scores"] or r["changed_alerts"] for item in selected.values() for r in item["replay"].values()):
        blockers.append("Replayed margins or alerts differ from the stored calibration/development predictions.")
    lock = dict(stage="6A",sealed=False,heldout_never_opened=True,future_slots=0,selected=selected,
                fit_folds=f.read(train.STATE/"folds.json"),plateau_rounds=stale,blockers=blockers,
                sources={str(p):f.sha256(p) for p in (*f.DEPENDENCIES,Path(models.__file__),
                          Path(train.__file__),Path(__file__),Path(f.legacy.__file__),
                          Path(f.legacy.lit.__file__),Path(J.__file__))},
                weights={p:h for item in selected.values() for p,h in recipe_weights(item["recipe"]).items()},
                tables={str(f.OUT/p):f.sha256(f.OUT/p) for p in (
                           "stage6_rounds.csv","stage6_val_summary.csv","stage6_signal_audit.csv")})
    f.save(f.STORE/"provisional_selection.json",lock)
    if not blockers:
        f.save(f.LOCK,dict(lock,sealed=True))
    print("Stage 6A decision",blockers,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",nargs="?",choices=("baseline","search"),default="baseline")
    if parser.parse_args().action=="search":
        if f.LOCK.exists():
            raise FileExistsError(f.LOCK)
        torch.set_num_threads(1)
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        fit,early,cal,dev = (train.dataset(r) for r in f.ROSTER)
        search(fit,early,cal,dev,train.folds(fit))
    else:
        early,cal,dev = (Metrics(train.dataset(k)) for k in ("early","calibration","development"))
        _,rows = summarize_baselines(cal,dev)
        exact_halo_audit((early,cal,dev))
        f.table(f.OUT/"stage6_val_summary.csv",rows)
