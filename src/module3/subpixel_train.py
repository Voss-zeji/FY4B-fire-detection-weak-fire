"""Adaptive, calibration-frozen Stage 3 search. Run python -m module3.subpixel_train."""

import csv
import gc
from fractions import Fraction
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch
from torch.nn import functional as F
import xgboost as xgb

from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import (bg_predictor as ssl, expand_data as data, f1_progression as steps, fire_f1 as f1,
               isolated_fire as point, subpixel_data as bank, subpixel_model as model, subpixel_ssl as hole)

OUT, STORE = ssl.OUT, hole.STORE
PHASES = f1.PHASES
DENOM = ("eligible","all_ref","weak_ref","faint_ref","iso_ref")
DEV = dict(day=(37397,169,91,21,16), night=(110135,1102,772,411,142))
LIMIT = dict(day=(164,165), night=(993,995))
STAGE3, LEGACY, MINIMUM, PLATEAU = 27, 45, 18, 8
PREVIOUS_SELECTION = "ec3914b2153d4a710156e90d9c0341a463df76f9adddc71f05fa9aad84392f63"
HEADS = ([.8,.15,.05], [.65,.25,.1], [.5,.3,.2], [1.,0.,0.])
PRIORS = ((0.,), (.2,.35,.5,.65,.8))
BIASES = (-.20,0.,.20,.40)
BATCH = 16384


def joint(row):
    fp = row["bg"] + row["unknown"]
    return sum(Fraction(str(w))*Fraction(2*row[g+"_tp"], row[g+"_ref"]+row[g+"_tp"]+fp)
               for g,w in f1.WEIGHTS.items())


def pooled(rows):
    return Fraction(2*sum(r["all_tp"] for r in rows.values()),
                    sum(r["all_ref"]+r["alerts"] for r in rows.values()))


def cap(row, limits):
    return row["alerts"]<=limits[0] and row["native_alerts"]<=limits[1]


def calibration_cap(ref):
    return tuple(21*ref[k]//20 for k in ("alerts","native_alerts"))


def gate(before, after, cal, reference):
    """All comparisons use integer counts. Rounded CSV metrics never control promotion."""
    reasons = []
    for phase in PHASES:
        a,b = before[phase],after[phase]
        for r, expected in ((a,DEV[phase]),(b,DEV[phase]),(cal[phase],tuple(reference[phase][k] for k in DENOM))):
            if tuple(r[k] for k in DENOM)!=expected:
                raise ValueError("Changed denominators")
        if not cap(b,LIMIT[phase]):
            reasons.append(phase+"_dev_volume")
        if not cap(cal[phase],calibration_cap(reference[phase])):
            reasons.append(phase+"_cal_volume")
        for key, fn in (("joint",joint), ("all_f1",lambda r:pooled({"phase":r})),
                        ("faint_tp",lambda r:r["faint_tp"]), ("iso_tp",lambda r:r["iso_tp"])):
            if fn(b)<fn(a):
                reasons.append(phase+"_"+key)
    if pooled(after)<pooled(before):
        reasons.append("pooled_all_f1")
    start, end = steps.objective(before), steps.objective(after)
    if end-start < steps.GAIN:
        reasons.append("below_gain")
    return dict(passed=not reasons, reason=",".join(reasons) or "accepted",
                start=str(start), candidate=str(end), delta=str(end-start), macro_J=float(end))


class Panel:
    def __init__(self, role):
        self.role = role
        self.info, self.x, m = bank.load(role)
        self.names = self.info["names"]
        self.y, self.iso, self.window = m["y"], m["iso"], m["window"]
        self.native = dict(day=m["day"],night=~m["day"])
        self.masks = {p:v & (self.y!=-2) for p,v in self.native.items()}
        if role!="fit":
            self.margin = m["margin"]
            self.baseline = {p:self.measure(p,self.margin>=0) for p in PHASES}
            self.scores = {}
        else:
            self.x = np.array(self.x)
            self.balance = balance(self.info["cases"],self.window)
            self.hard = {}

    def measure(self, p, issued):
        v = self.masks[p]
        row = point.statistics(point.measure(self.y[v],self.iso[v],issued[v]))
        row["native_alerts"] = int(issued[self.native[p]].sum())
        return row

    def misses(self,p,issued):
        v = self.masks[p]
        poor = self.x[:,self.names.index("lag_count")] < 2
        iso = v & self.iso
        return dict(iso_missing_ref=int((iso & poor).sum()), iso_missing_tp=int((iso & poor & issued).sum()),
                    missed_faint=int((v & (self.y==1) & ~issued).sum()), missed_iso=int((iso & ~issued).sum()),
                    missing_bg_alerts=int((v & poor & (self.y==0) & issued).sum()),
                    missing_unknown_alerts=int((v & poor & (self.y==-1) & issued).sum()))


def balance(cases, window):
    from collections import Counter
    # Equalize repeated locations and scan contributions without making a tiny crop dominate.
    stamps = [c["scan_utc"] for c in cases]
    sites = [(c["window"]["row"]//64,c["window"]["col"]//64) for c in cases]
    scans, locations = Counter(stamps), Counter(sites)
    n = np.bincount(window)
    w = np.array([(scans[s]*locations[l]*max(1,n[i])/1e4)**(-.5)
                  for i,(s,l) in enumerate(zip(stamps,sites))], dtype="f4")
    return np.clip(w/np.average(w,weights=n), .2, 5.)


def policy(cal, p, members, prior, bias=0.):
    """Stage 3C only. Historical replay uses the recorded scales verbatim."""
    if cal.role!="calibration":
        raise ValueError("Only calibration can fit a policy")
    mask = cal.native[p]
    frac = cal.baseline[p]["native_alerts"]/mask.sum()
    usable = model.usable_history(cal.x,cal.names)
    result = []
    for file, heads, weight, gate_kind in members:
        use, rate, lower = mask, frac, .90
        if gate_kind in ("poor","rich"):
            subset = mask & (usable if gate_kind=="rich" else ~usable)
            n = int(subset.sum())
            if n>=500:
                use = subset
                hits = int((use & (cal.margin>=0)).sum())
                rate = np.clip(max(hits,4)/n,1e-4,.05)
                lower = .95 if gate_kind=="poor" else .90
        raw = (cal.scores[file][use].astype("f8")*heads).sum(1)
        low, center = np.quantile(raw, [lower,1-rate])
        result.append(dict(file=file, heads=heads, weight=weight, gate=gate_kind,
                           center=float(center), scale=max(float(center-low),1.e-5)))
        if gate_kind=="poor":
            result[-1]["bias"] = bias
    return dict(members=result,prior=prior,parent_scale=max(.1,-float(np.quantile(cal.margin[mask],.90))))


def cutoffs(cal, p, value, *, extended=True):
    """Maximize calibration J within fixed phase budgets. Atomic score ties include all native cells."""
    if cal.role!="calibration" or not np.isfinite(value).all():
        raise ValueError("Invalid calibration")
    native = cal.native[p]
    limit, top = calibration_cap(cal.baseline[p])
    ids = np.flatnonzero(native)
    # Keep one cell beyond the cap to reject a tie spanning the boundary.
    if top<len(ids):
        ids = ids[np.argpartition(-value[ids],top)[:top+1]]
    ids = ids[np.argsort(-value[ids],kind="stable")]
    s, yy, iso = value[ids],cal.y[ids],cal.iso[ids]
    end = np.flatnonzero(np.r_[s[:-1]!=s[1:],True]) + 1
    end = end[end<=top]
    if not len(end):
        return {"joint":float(np.nextafter(s[0],np.inf))}
    def count(mask):
        return np.cumsum(mask[:top])[end-1]
    fp = count((yy==0)|(yy==-1))
    eligible = count(yy!=-2)
    merit = np.zeros(len(end))
    for g,k in f1.GROUPS.items():
        tp = count((yy>0)&(yy<=k))
        den = cal.baseline[p][g+"_ref"]+tp+fp
        merit += f1.WEIGHTS[g]*2*tp/den
        if g=="faint":
            faint_f1 = 2*tp/den
    hits = count(iso)
    iso_f1 = 2*hits/(cal.baseline[p]["iso_ref"]+hits+fp)
    result = {}
    objectives = dict(joint=merit,conservative=merit,isolated=merit+.6*iso_f1)
    if extended:
        objectives.update(faint=merit+.5*faint_f1+.5*iso_f1,budget=merit)
    for tag, scores in objectives.items():
        scale = .72 if tag=="conservative" else 1.
        valid = (end<=int(scale*top)) & (eligible<=int(scale*limit))
        if tag=="budget":
            valid &= (10*end>=9*cal.baseline[p]["native_alerts"]) & (10*eligible>=9*cal.baseline[p]["alerts"])
        if valid.any():
            idx = np.where(valid,scores,-1.).argmax()
            cut = float(s[end[idx]-1])
            if extended or cut not in result.values():
                result[tag] = cut
    if not result:
        result["joint"] = float(np.nextafter(s[0],np.inf))
    return result


def evaluate(cal, p, members, priors, i):
    """Freeze one policy per calibration objective, with no development panel in scope."""
    if i<=LEGACY:
        raise ValueError("Legacy trials are replay-only")
    frozen = {}
    heads = HEADS if len(members)==1 and len(members[0][1])==3 else (members[0][1],)
    biases = BIASES if any(m[3]=="poor" for m in members) else (0.,)
    for head,bias in product(heads,biases):
        first = (members[0][0],head,*members[0][2:])
        base = policy(cal,p,[first,*members[1:]],0.,bias)
        for prior in priors:
            rule = dict(base,prior=prior)
            values = model.combine(cal.scores,rule,cal.x,cal.names,cal.margin)
            for objective,cut in cutoffs(cal,p,values).items():
                row = cal.measure(p,values>=cut)
                score = row["joint"]
                if objective=="isolated":
                    score += .6*row["iso_f1"]
                if objective=="faint":
                    score += .5*row["faint_f1"]+.5*row["iso_f1"]
                if objective not in frozen or score>frozen[objective][0]:
                    frozen[objective] = score,rule,cut,row
    for objective,(_,rule,cut,row) in frozen.items():
        yield dict(round=i, policy=rule, objective=objective, cutoff=cut, cal=row)


def metrics(pair, split):
    return {p:h[split] for p,h in pair.items()}


def choose(current, options, reference):
    """Reuse an accepted phase unchanged. A new pair must pass as a single promotion."""
    before = metrics(current,"dev")
    def evaluate_pair(day,night):
        pair = dict(day=day,night=night)
        return pair,gate(before,metrics(pair,"dev"),metrics(pair,"cal"),reference)
    pairs = [evaluate_pair(day,night) for day,night in product(*(options[p]+[current[p]] for p in PHASES))
             if day is not current["day"] or night is not current["night"]]
    def merit(entry):
        pair, status = entry
        # Preserve historic tie-breaking for replay. In 3C development only gates frozen pairs.
        legacy = max(h["round"] for h in pair.values())<=LEGACY
        return (status["passed"], status["reason"]=="below_gain", Fraction(status["candidate"]) if legacy else 0,
                steps.objective(metrics(pair,"cal")))
    return max(pairs, key=merit)



def inputs(fit, cfg, phase, seed, hard):
    if fit.role!="fit":
        raise ValueError("Not a training panel")
    rng = np.random.default_rng(seed)
    # Keep every positive and all 600 scans/tiles represented, sample only known background.
    valid = fit.y>=0
    if phase!="shared":
        valid &= fit.native[phase]
    take = valid & ((fit.y>0) | (rng.random(len(valid),dtype="f4")<cfg["background"]))
    if hard is not None:
        take |= valid & hard
    # A sparse background-only window can lose every cell under Bernoulli thinning.
    for window in np.setdiff1d(fit.window[valid],fit.window[take]):
        take[rng.choice(np.flatnonzero(valid & (fit.window==window)))] = True
    ids = np.flatnonzero(take)
    w = fit.window[ids]
    if not np.array_equal(np.unique(w),np.unique(fit.window[valid])):
        raise ValueError("Missed training windows")
    cols = model.columns(fit.names, cfg["view"])
    names = [fit.names[j] for j in cols]
    x = fit.x[np.ix_(ids, cols)]
    y, iso = fit.y[ids], fit.iso[ids]
    weight = fit.balance[w].copy()
    if hard is not None:
        weight[hard[ids]] *= cfg["hard"]
    if cfg["kind"]!="net" and cfg["drop"]:
        model.mask_history(x,names,rng.random(len(x))<cfg["drop"])
    return x, y, iso, w, weight, cols


def poor_metrics(panel, p, score):
    if panel.role not in ("early","calibration"):
        raise ValueError("Invalid specialist ranking panel")
    m = panel.masks[p] & ~model.usable_history(panel.x,panel.names)
    cut, j = f1.optimum(panel.y[m],score[m])
    iso = panel.iso & m
    recall = float((score[iso]>=cut).mean()) if iso.any() else 0.
    return dict(poor_J=j,poor_iso_recall=recall,poor_merit=j+.2*recall)


def monitor(early, phase, score, specialist=False):
    if early.role!="early":
        raise ValueError("Wrong early stop panel")
    phases = PHASES if phase=="shared" else (phase,)
    values = {}
    for p in phases:
        m = early.masks[p]
        values[p] = f1.optimum(early.y[m],score[m])[1]
    row = dict(value=sum(values.values())/len(values),**values)
    if specialist:
        parts = [poor_metrics(early,p,score) for p in phases]
        row.update({k:sum(d[k] for d in parts)/len(parts) for k in parts[0]})
        row["value"] = .25*row["value"]+.75*row["poor_merit"]
    return row


def focal(margin, matrix):
    """Gamma=1 focal logistic gradient, positive diagonal curvature approximation."""
    y = matrix.get_label()
    sign = 2*y-1
    p = 1/(1+np.exp(np.clip(-sign*margin,-30.,30.)))
    weight = matrix.get_weight()*(1-p-p*np.log(p.clip(1e-12)))
    return -sign*(1-p)*weight, np.maximum(p*(1-p)*weight,1e-6)


def tree(dataset, fit, early, cfg, phase, seed, path):
    x,y,iso,w,weight,cols = dataset
    params = dict(tree_method="hist",device="cuda",seed=seed,nthread=4,max_bin=64,
                  colsample_bytree=cfg["colsample"], max_depth=cfg["depth"], reg_lambda=cfg["reg"],
                  min_child_weight=cfg["min_child_weight"],subsample=cfg.get("subsample",.88),eta=.12)
    if cfg["kind"]=="rank":
        groups, sizes = np.unique(w,return_counts=True)
        target = (y>0).astype("f4")+(y==1)+iso
        matrix = xgb.DMatrix(x,label=target,group=sizes,weight=fit.balance[groups],nthread=4)
        params.update(objective=cfg.get("objective","rank:ndcg"),lambdarank_num_pair_per_sample=cfg["pairs"])
    else:
        weight[y>0] *= cfg["positive"]
        weight[(y>0)&(y<=2)] *= cfg["weak"]
        weight[y==1] *= cfg["faint"]
        weight[iso] *= cfg["boost"]
        matrix = xgb.DMatrix(x,label=y>0,weight=weight,nthread=4)
        params.update(objective="binary:logistic",base_score=.5)
    valid = xgb.DMatrix(np.ascontiguousarray(early.x[:,cols]),nthread=3)
    booster = xgb.Booster(params,[matrix,valid])
    curve, stale, best, anchor = [], 0, -1., -1.
    eta = params["eta"]
    while True:
        for _ in range(5):
            booster.update(matrix,booster.num_boosted_rounds(),fobj=focal if cfg["kind"]=="focal" else None)
        score = booster.predict(valid,output_margin=True)
        row = monitor(early,phase,score,cfg["view"]=="off")
        curve.append(dict(step=booster.num_boosted_rounds(),lr=eta,**row))
        if row["value"]>best:
            best,at,state = row["value"],curve[-1]["step"],booster.save_raw(raw_format="ubj")
        if row["value"]>=anchor+.001:
            anchor,stale = row["value"],0
        else:
            stale += 1
        if stale>=4:
            if eta<=.025:
                break
            eta,stale = max(.025,eta*.4),0
            booster.set_param({"eta":eta})
    path.write_bytes(state)
    return dict(curve=curve,best=at,trees=curve[-1]["step"],epochs=0,params=params)


def multitask(logits, y, iso, weights, cfg):
    targets = torch.stack((y>0,y==1,iso),1)
    active = targets | (y==0)[:,None]
    boost = torch.where(y==1,cfg["faint"],torch.where(y==2,cfg["weak"],1.))
    boost *= torch.where(iso,cfg["boost"],1.)
    weights = weights[:,None]*active
    truth = targets.float()
    bce = F.binary_cross_entropy_with_logits(logits,truth,reduction="none")
    prob = logits.sigmoid()
    w = weights*torch.where(targets,(boost*cfg["positive"])[:,None],1.)
    l = ((1-(-bce).exp()).pow(cfg["gamma"])*bce*w).sum(0)/w.sum(0).clamp_min(1.)
    f = 2*(weights*prob*truth).sum(0)/((weights*(prob+truth)).sum(0)+1e-6)
    return (l+cfg["soft"]*(1-f)).mean()


def net(dataset, fit, early, cfg, phase, seed, path):
    torch.manual_seed(seed)
    x,y,iso,_,weight,cols = dataset
    names = [fit.names[j] for j in cols]
    device = "cuda"
    raw, target, flags, weight = [torch.as_tensor(z, device=device) for z in (x,y,iso,weight)]
    network = model.FireHeads(cfg["width"],len(cols),cfg["gated"],cfg["blocks"],cfg["dropout"]).to(device)
    sd, center = torch.std_mean(raw, dim=0)
    network.center.copy_(center)
    network.scale.copy_(sd.clamp_min(1.e-9))
    valid = torch.as_tensor(np.ascontiguousarray(early.x[:,cols]),device=device)
    # Map full to measured no-lag predictions and zero every lag/mask column coherently.
    replace = [names.index(k.replace("_full_","_off_")) for k in names]
    keep = torch.tensor([not k.startswith("lag_") for k in names],device=device)
    opt = torch.optim.AdamW(network.parameters(), lr=.0025, weight_decay=cfg["decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode="max",factor=.35,patience=3,
                                                         threshold=.001,threshold_mode="abs",min_lr=.0001)
    curve, stale, best, anchor = [],0,-1.,-1.
    while True:
        network.train()
        total = torch.zeros((),device=device)
        lr = opt.param_groups[0]["lr"]
        for ids in torch.randperm(len(x),device=device).split(BATCH):
            batch = raw.index_select(0,ids)
            if cfg["drop"]:
                missing = torch.rand((len(batch),1),device=device)<cfg["drop"]
                batch = torch.where(missing,batch[:,replace]*keep,batch)
            opt.zero_grad(set_to_none=True)
            loss = multitask(network(batch),target[ids],flags[ids],weight[ids],cfg)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(),2.)
            opt.step()
            total += loss.detach()*len(ids)
        network.eval()
        with torch.no_grad():
            score = torch.cat([network(b) for b in valid.split(BATCH)]).cpu().numpy()
        row = monitor(early,phase,(score*np.array(HEADS[0])).sum(1),cfg["view"]=="off")
        curve.append(dict(step=len(curve)+1,lr=lr,loss=float(total/len(x)),**row))
        if row["value"]>best:
            best,at = row["value"],len(curve)
            torch.save(network.state_dict(),path)
        if row["value"]>=anchor+.001:
            anchor,stale = row["value"],0
        else:
            stale += 1
        scheduler.step(row["value"])
        if stale>=10 and lr<=.0001:
            break
    return dict(curve=curve,best=at,trees=0,epochs=len(curve),batch=BATCH)


def train_one(panels, cfg, i, phase, seed, hard):
    start = time.perf_counter()
    fit = panels["fit"]
    training = inputs(fit,cfg,phase,seed,hard)
    neural = cfg["kind"]=="net"
    path = STORE/(f"r{i:03d}_{phase}"+(".pt" if neural else ".ubj"))
    if i<=LEGACY or path.exists():
        raise FileExistsError(f"Preserve existing model {path}")
    fn = net if neural else tree
    summary = fn(training,fit,panels["early"],cfg,phase,seed,path)
    r = dict(round=i, file=path.name, sha256=sha256(path), config=cfg, phase=phase, seed=seed,
             examples=len(training[1]), positives=int((training[1]>0).sum()), isolated=int(training[2].sum()),
             windows=int(len(np.unique(training[3]))), cols=training[-1], seconds=time.perf_counter()-start, **summary)
    del training
    gc.collect()
    torch.cuda.empty_cache()
    return r



# R46 is fixed in advance. The 16-round cycle after the opening two rounds
# keeps both phases and all families active if a promotion extends the search.
SWEEP = (
    ("both","ensemble","opening"), ("shared","net","compact"),
    ("shared","tree","compact"), ("shared","rank","off"), ("both","ensemble","blend"),
    ("shared","net","relative"), ("both","rank","new"), ("shared","focal","all"),
    ("both","ensemble","blend"), ("shared","net","new"), ("shared","net","off"),
    ("both","tree","all"), ("both","ensemble","blend"), ("shared","net","compact"),
    ("shared","tree","off"), ("both","focal","compact"), ("both","ensemble","blend"),
    ("shared","rank","new"),
)


def proposal(i):
    j = i-LEGACY-1
    if j<0:
        raise ValueError("Legacy trials are replay-only")
    phase,kind,view = SWEEP[j if j<2 else 2+(j-2)%(len(SWEEP)-2)]
    if kind=="ensemble":
        return dict(family=3,phase=phase,kind=kind,scheme=view,cycle=j//4)
    k = (j-1)%3
    cfg = dict(family=4 if view=="off" else 2 if kind=="net" else 1,phase=phase,
               kind=kind,view=view,dedicated=phase!="shared",background=(.10,.12,.14)[k],
               positive=(2.,3.,2.5)[k],weak=1.3,faint=(1.4,2.,2.4)[k],boost=(3.,4.,2.5)[k],
               hard=(2.,1.5,2.5)[k],hard_quantile=.99)
    if kind=="net":
        cfg.update(width=(96,128,96)[k],blocks=3,dropout=(.10,.15,.12)[k],
                   gated=True,gamma=(1.,1.5,1.)[k],soft=(.15,.35,.25)[k],decay=(.005,.01,.0075)[k],
                   drop=0. if view=="off" else (.50,.45,.55)[k])
    else:
        cfg.update(depth=(4,5,4)[k],reg=(14.,24.,30.)[k],min_child_weight=(8.,12.,15.)[k],
                   colsample=(.8,.7,.6)[k],subsample=(.9,.85,.95)[k],
                   drop=0. if view=="off" else (.35,.4,.5)[k])
        if kind=="rank":
            cfg.update(objective="rank:ndcg",pairs=6+j%5)
    return cfg


def cache_scores(record, panel):
    if record["file"] not in panel.scores:
        head = model.read_head(record)
        panel.scores[record["file"]] = model.predict(head,record,panel.x)
    return panel.scores[record["file"]]


def rank_member(r, p, options, early, cal):
    """Rank shared nets and trees on calibration only. Off specialists use both allowed panels."""
    if early.role!="early" or cal.role!="calibration":
        raise ValueError("Wrong ranking panels")
    file, cfg = r["file"],r["config"]
    off = cfg["view"]=="off"
    if r["phase"]!="shared" and (cfg["kind"]=="net" or (not off and cfg["reg"]<14)):
        return None
    single = [o for o in options if len(o["policy"]["members"])==1
              and o["policy"]["members"][0]["file"]==file]
    best = max(single,key=lambda o:o["cal"]["joint"])
    item = dict(file=file,heads=best["policy"]["members"][0]["heads"],joint=best["cal"]["joint"],
                kind=cfg["kind"],off=off)
    if off:
        scores = [cache_scores(r,q).astype("f8") for q in (early,cal)]
        def merit(heads):
            parts = [poor_metrics(q,p,(s*heads).sum(1)) for q,s in zip((early,cal),scores)]
            return sum(m["poor_merit"] for m in parts)/2
        item["poor"],item["poor_heads"] = max((merit(h),h) for h in (HEADS if r["epochs"] else ([1.],)))
    return item


def add_member(r, pools, options, early, cal):
    for p in PHASES if r["phase"]=="shared" else (r["phase"],):
        item = rank_member(r,p,options[p],early,cal)
        if item:
            pools[p][r["file"]] = item


def recipes(pool, p, cfg, trained):
    def member(r, weight=1., gate=""):
        return (r["file"],r["poor_heads" if gate=="poor" else "heads"],weight,gate)
    def split(core, specialists):
        return [(f,h,w,"rich") for f,h,w,_ in core]+[member(r,1.,"poor") for r in specialists]
    rich = sorted((r for r in pool.values() if not r["off"]),key=lambda r:r["joint"],reverse=True)
    off = sorted((r for r in pool.values() if r["off"]),key=lambda r:r["poor"],reverse=True)
    nets = [r for r in rich if r["kind"]=="net"]
    trees = [r for r in rich if r["kind"]!="net"]
    if trained:
        new = pool[trained["file"]]
        if new["off"]:
            yield split([member(nets[0],2.),member(trees[0])],[new])
        else:
            yield split([member(new)],off[:2])
        return
    if cfg["scheme"]=="opening":
        net = pool["r024_shared.pt"]
        shared = pool["r003_shared.ubj"]
        if p=="night":
            first, second = pool["r025_night.ubj"],pool["r007_night.ubj"]
            cores = ([member(net,2.),member(first)],
                     [member(net,2.),member(first),member(second)],
                     [member(net),member(first),member(second)])
            rank = pool["r041_night.ubj"]
            specialists = ([rank],[shared],[rank,shared])
        else:
            cores = ([member(pool["r021_shared.ubj"]),member(pool["r002_shared.ubj"]),
                      member(net),member(pool["r005_shared.ubj"])],)
            specialists = ([shared],off[:2])
        for core in cores:
            yield core
            for group in specialists:
                yield split(core,group)
        return
    nets, trees = nets[:2+cfg["cycle"]%2], trees[:2]
    for a,b in ((2,1),(1,1),(1,2)):
        core = [member(r,a/len(nets)) for r in nets]+[member(r,b/len(trees)) for r in trees]
        yield core
        yield split(core,off[:2])


def hard_background(fit, records, cfg, pools):
    """Reuse a fit-only mask until the phase's calibration leader or mining quantile changes."""
    if fit.role!="fit":
        raise ValueError("Invalid mining panel")
    hard = np.zeros(len(fit.y),bool)
    cfg["miner"] = {}
    for p in PHASES:
        leader = max(pools[p].values(),key=lambda r:r["joint"])
        r = records[leader["file"]]
        key = (r["file"],tuple(leader["heads"]),cfg["hard_quantile"])
        if p not in fit.hard or fit.hard[p][0]!=key:
            ids = np.flatnonzero(fit.native[p] & (fit.y==0))
            head = model.read_head(r,"cuda")
            score = np.concatenate([(model.predict(head,r,fit.x[ids[i:i+65536]])*leader["heads"]).sum(1)
                                    for i in range(0,len(ids),65536)])
            fit.hard[p] = key,ids[score>=np.quantile(score,cfg["hard_quantile"])]
        selected = fit.hard[p][1]
        hard[selected] = True
        cfg["miner"][p] = dict(file=r["file"],heads=leader["heads"],cal_J=leader["joint"],mined=len(selected))
    cfg["mined"] = int(hard.sum())
    return hard


def trial(panels, cfg, i, records, pools):
    if i<=LEGACY or set(panels)!={"fit","early","calibration"}:
        raise ValueError("Invalid Stage 3C training inputs")
    start,seed = time.perf_counter(),83000+i*10
    cal,early = panels["calibration"],panels["early"]
    options = {p:[] for p in PHASES}
    models = []
    trained = {}
    if cfg["kind"]!="ensemble":
        hard = hard_background(panels["fit"],records,cfg,pools)
        phases = PHASES if cfg["dedicated"] else ("shared",)
        for offset,phase in enumerate(phases):
            r = train_one(panels,cfg,i,phase,seed+offset,hard)
            models.append(r)
            cache_scores(r,cal)
            solo = [(r["file"],HEADS[0] if r["epochs"] else [1.],1.,"")]
            for p in PHASES if phase=="shared" else (phase,):
                trained[p] = r
                options[p] = [h for priors in PRIORS for h in evaluate(cal,p,solo,priors,i)]
            add_member(r,pools,options,early,cal)
    for p in PHASES:
        for members in recipes(pools[p],p,cfg,trained.get(p)):
            for priors in PRIORS:
                options[p].extend(evaluate(cal,p,members,priors,i))
    artifact = STORE/f"r{i:03d}_policy.json"
    files = {m["file"] for arm in options.values() for h in arm for m in h["policy"]["members"]}
    spec = dict(config=cfg,seed=seed,weights={r["file"]:r["sha256"] for r in models},
                dependencies={f:records[f]["sha256"] for f in sorted(files) if f in records},
                policies={p:[{k:h[k] for k in ("policy","objective","cutoff")} for h in arm]
                          for p,arm in options.items()})
    # Persist every calibration decision before any development prediction for this trial.
    data.save_json(artifact,spec)
    return dict(round=i,seed=seed,config=cfg,models=models,options=options,trainer=sha256(Path(__file__)),
                artifact=artifact.name,sha256=sha256(artifact),trees=sum(r["trees"] for r in models),
                epochs=sum(r["epochs"] for r in models),seconds=round(time.perf_counter()-start,3))


def initialize():
    ssl.runtime()
    torch.cuda.set_per_process_memory_fraction(.45)
    protocol = read(bank.PROTOCOL)
    panels = {k:Panel(k) for k in ("early","calibration","development","fit")}
    for role,q in panels.items():
        if (sha256(bank.CACHE/(role+".json"))!=protocol["cache"][role]
                or q.names!=panels["calibration"].names or len(q.names)!=149
                or q.info["residual"]!=panels["fit"].info["residual"]):
            raise ValueError("Mismatched feature bank")
        for case in q.info["cases"]:
            bank.guard(role,case["scan_utc"])
    if len(panels["fit"].info["cases"])!=600 or protocol["gain"]!=str(steps.GAIN):
        raise ValueError("Changed cohort or promotion gain")
    current = protocol["baseline"]
    for role,key in (("calibration","cal"),("development","dev")):
        if panels[role].baseline!=metrics(current,key):
            raise ValueError("Residual replay disagreement")
    return panels,protocol


def continuation(protocol):
    path = OUT/"selection.json"
    if "continuation_3c" in protocol:
        info = protocol["continuation_3c"]
        if path.exists() and sha256(path)!=PREVIOUS_SELECTION:
            raise FileExistsError("Frozen Stage 3C selection")
        if (info["previous_selection"]!=PREVIOUS_SELECTION or info["trainer"]!=sha256(Path(__file__))
                or info["model"]!=sha256(Path(model.__file__))):
            raise ValueError("Changed Stage 3C continuation")
        return info
    lock = read(path)
    if (sha256(path)!=PREVIOUS_SELECTION or lock["continuation"]!="3B" or lock["source"]!=sha256(Path(model.__file__))
            or lock["rounds"]!=LEGACY or lock["promotions"]!=[1,2,21] or lock["protocol"]!=sha256(bank.PROTOCOL)
            or lock["dev_J"]!="34366702230101/173100725403480"
            or any(sha256(OUT/k)!=digest for k,digest in lock["tables"].items())):
        raise ValueError("Not the verified pre-holdout Stage 3B freeze")
    return dict(stage="3C",start=LEGACY+1,minimum_new=MINIMUM,plateau=PLATEAU,
                previous_selection=sha256(path),previous_protocol=lock["protocol"],previous_trainer=lock["trainer"],
                previous_trials=lock["trials"],previous_tables=lock["tables"],previous_dev_J=lock["dev_J"],
                trainer=sha256(Path(__file__)),model=sha256(Path(model.__file__)),
                ranking="Calibration J for shared models and dedicated trees with reg >= 14. "
                        "Off trees and shared off nets use mean early/calibration poor J + 0.2 isolated recall.",
                scaling="Native calibration residual rate per regime, max(hits,4)/n clipped to [0.0001,0.05]. "
                        "Rich requires both lag counts >= 2. Poor q95, rich q90. Phase fallback below 500.",
                mining="Per-phase calibration leader, fit y=0 only, q99",
                ensembles="R46 preset, then every fourth round. Top 2 or 3 shared nets and top 2 trees "
                          "at 2:1, 1:1, 1:2, unified or split with the top two off heads.",
                selection="Freeze all policies before development. Gate complete pairs, prefer calibration macro J.",
                heads=HEADS,priors=PRIORS,poor_bias=BIASES,
                calibration="Original objectives plus J + 0.5*(faintF1 + isoF1) and J at 90-105% residual volume",
                sweep=SWEEP,stopping="At least 18 new rounds then 8 consecutive nonpromotions, no round or epoch cap")


def replay(result, panels, records):
    """Check the immutable policy artifact and recover counts without refitting any parameter."""
    file = STORE/result["artifact"]
    if sha256(file)!=result["sha256"]:
        raise ValueError("Changed policy artifact")
    spec = read(file)
    for name,digest in {**spec["dependencies"],**spec["weights"]}.items():
        if digest!=records[name]["sha256"]:
            raise ValueError("Wrong model dependency")
    for p,arm in result["options"].items():
        if spec["policies"][p]!=[{k:h[k] for k in ("policy","objective","cutoff")} for h in arm]:
            raise ValueError("Unfrozen policy")
        for h in arm:
            rule = h["policy"]
            for role,key in (("calibration","cal"),("development","dev")):
                panel = panels[role]
                for m in rule["members"]:
                    cache_scores(records[m["file"]],panel)
                values = model.combine(panel.scores,rule,panel.x,panel.names,panel.margin)
                issued = values>=h["cutoff"]
                row = panel.measure(p,issued)
                if h.setdefault(key,row)!=row:
                    raise ValueError(f"Different {role} counts at round {result['round']}")
                if key=="dev":
                    misses = panel.misses(p,issued)
                    if h.setdefault("diagnostics",misses)!=misses:
                        raise ValueError("Different missing-history counts")


def run():
    panels,protocol = initialize()
    info = continuation(protocol)
    current = protocol["baseline"]
    records,history,stale = {},[],0
    pools = {p:{} for p in PHASES}
    cal = panels["calibration"]
    training = {k:panels[k] for k in ("fit","early","calibration")}
    while len(history)<LEGACY+MINIMUM or stale<PLATEAU:
        i = len(history)+1
        path = STORE/f"trial{i:03d}.json"
        if i in (STAGE3+1,LEGACY+1):
            stale = 0
        if i==LEGACY+1:
            lock = OUT/"selection.json"
            if lock.exists():
                if sha256(lock)!=PREVIOUS_SELECTION or read(lock)["selected"]!=current:
                    raise ValueError("Stage 3B replay mismatch")
            if "continuation_3c" not in protocol:
                if not lock.exists() or sha256(bank.PROTOCOL)!=info["previous_protocol"]:
                    raise ValueError("Missing Stage 3B lock or changed protocol")
                with TemporaryDirectory(dir=OUT) as tmp:
                    dest = Path(tmp)/bank.PROTOCOL.name
                    data.save_json(dest,dict(protocol,continuation_3c=info))
                    dest.replace(bank.PROTOCOL)
            if lock.exists():
                lock.unlink()
            print("Verified immutable R01-R45 trials, policies, models and replay",flush=True)
        if i<=LEGACY and sha256(path)!=info["previous_trials"][path.name]:
            raise ValueError("Changed legacy trial")
        existing = path.exists()
        if existing:
            result = read(path)
            if result["round"]!=i or (i>LEGACY and any(result["config"][k]!=v for k,v in proposal(i).items())):
                raise ValueError("Changed trial")
        else:
            cfg = proposal(i)
            print("start",i,cfg,flush=True)
            result = trial(training,cfg,i,records,pools)
        for r in result["models"]:
            records[r["file"]] = r
            cache_scores(r,cal)
            if existing:
                add_member(r,pools,result["options"],panels["early"],cal)
        replay(result,panels,records)
        candidate,decision = choose(current,result["options"],cal.baseline)
        if decision["passed"]:
            current = candidate
        stale = 0 if decision["passed"] or i<17 else stale+1
        entry = dict(result,candidate=candidate,decision=decision,retained=current,stale=stale)
        if existing:
            if result!=entry:
                raise ValueError("Different promotion")
        else:
            data.save_json(path,entry)
        history.append(entry)
        print("R",i,decision["reason"],round(decision["macro_J"],7),"delta",float(Fraction(decision["delta"])),
              "kept",[(h["round"],h["dev"]["alerts"],h["dev"]["iso_tp"]) for h in current.values()],
              "stale",stale,result["trees"],result["epochs"],result["seconds"],flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    return history,records,current



def freeze(history, records, selected):
    from . import subpixel_review as review
    protocol = read(bank.PROTOCOL)
    campaign = protocol["continuation_3c"]
    if (campaign["trainer"]!=sha256(Path(__file__)) or campaign["model"]!=sha256(Path(model.__file__))
            or any(sha256(STORE/name)!=digest for name,digest in campaign["previous_trials"].items())):
        raise ValueError("Stage 3C source or legacy trial changed")
    current = protocol["baseline"]
    promotions, ledger, scores, curves = [], [], [], []
    for r in history:
        pair = r["candidate"]
        d = gate(metrics(current,"dev"),metrics(pair,"dev"),metrics(pair,"cal"),metrics(protocol["baseline"],"cal"))
        if r["decision"]!=d or r["retained"]!=(pair if d["passed"] else current):
            raise ValueError("Inconsistent promotion")
        if d["passed"]:
            promotions.append(r["round"])
            current = pair
        ledger.append(dict(round=r["round"],family=r["config"]["family"],kind=r["config"]["kind"],seed=r["seed"],
                           trees=r["trees"],epochs=r["epochs"],seconds=r["seconds"],**d,
                           cal_J=float(steps.objective(metrics(pair,"cal"))),dev_pooled=float(pooled(metrics(pair,"dev"))),
                           kept_J=float(steps.objective(metrics(current,"dev"))),day=current["day"]["round"],
                           night=current["night"]["round"],artifact=r["artifact"],sha256=r["sha256"]))
        for p,h in pair.items():
            for split in ("cal","dev"):
                scores.append(dict(round=r["round"],phase=p,split=split,head=h["round"],cutoff=h["cutoff"],
                                   prior=h["policy"]["prior"],objective=h["objective"],**h[split]))
        for info in r["models"]:
            if sha256(STORE/info["file"])!=info["sha256"]:
                raise ValueError("Changed model")
            for step in info["curve"]:
                curves.append(dict(round=r["round"],phase=info["phase"],step=step["step"],lr=step["lr"],
                                   early_J=step.get(info["phase"],step["value"]),day=step.get("day"),night=step.get("night"),
                                   monitor=step["value"],poor_J=step.get("poor_J"),poor_iso_recall=step.get("poor_iso_recall"),
                                   loss=step.get("loss"),best=step["step"]==info["best"]))
    if (current!=selected or len(ledger)<LEGACY+MINIMUM or history[-1]["stale"]<PLATEAU
            or {r["family"] for r in ledger[LEGACY:]}!={1,2,3,4}
            or promotions[:3]!=[1,2,21] or any(r["decision"]["passed"] for r in history[-PLATEAU:])):
        raise ValueError("Incomplete campaign")
    files = {}
    for name, rows in (("stage3_rounds.csv",ledger),("stage3_scores.csv",scores),("stage3_curves.csv",curves)):
        with TemporaryDirectory(dir=OUT) as tmp:
            pending = Path(tmp)/name
            review.write_csv(pending,rows)
            with pending.open(encoding="utf8") as f:
                if list(csv.DictReader(f))!=[{k:"" if v is None else str(v) for k,v in row.items()} for row in rows]:
                    raise ValueError("Ledger mismatch")
            if sha256(OUT/name) not in (campaign["previous_tables"][name],sha256(pending)):
                raise ValueError("Unexpected existing ledger")
            pending.replace(OUT/name)
        files[name] = sha256(OUT/name)
    needed = {m["file"] for r in current.values() for m in r["policy"]["members"]}
    weights = {k:{j:v for j,v in records[k].items() if j!="curve"} for k in sorted(needed)}
    spec = dict(stage=3,continuation="3C",protocol=sha256(bank.PROTOCOL),source=sha256(Path(model.__file__)),
                trainer=sha256(Path(__file__)),sampling="Uniform single-cell fallback for empty thinned windows from R6",
                ssl_source=sha256(Path(hole.__file__)),raw_source=sha256(Path(review.__file__)),
                hole1=sha256(ssl.WEIGHTS),hole3=sha256(hole.WEIGHTS),residual=read(bank.CACHE/"early.json")["residual"],
                names=read(bank.CACHE/"fit.json")["names"],selected=current,weights=weights,
                promotions=promotions,rounds=len(history),tables=files,trees=sum(r["trees"] for r in history),
                epochs=sum(r["epochs"] for r in history),seconds=sum(r["seconds"] for r in history),
                trials={p.name:sha256(p) for p in (STORE/f"trial{r['round']:03d}.json" for r in history)},
                dev_J=str(steps.objective(metrics(current,"dev"))),cal_J=str(steps.objective(metrics(current,"cal"))),
                status="promoted" if promotions else "retained_residual",
                scope="Development-selected. Independent holdouts remain sealed. No independent acceptance.")
    data.save_json(OUT/"selection.json",spec)
    detector = model.Detector(bank.ROOT)
    for split,role in (("cal","calibration"),("dev","development")):
        panel = Panel(role)
        for p in PHASES:
            value = detector.score_matrix(p,panel.x,panel.margin)
            issued = value>=detector.cutoffs[p]
            if (panel.measure(p,issued)!=selected[p][split]
                    or split=="dev" and panel.misses(p,issued)!=selected[p]["diagnostics"]):
                raise ValueError("Frozen detector failed replay")
    print("verified",detector.lock,promotions,spec["dev_J"],flush=True)
    del detector
    gc.collect()
    torch.cuda.empty_cache()


if __name__=="__main__":
    freeze(*run())
