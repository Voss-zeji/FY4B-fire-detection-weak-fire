"""Stage 5C. python -m module3.multiframe_train"""
import json
import time
from pathlib import Path

import numpy as np
import torch

from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import (multiframe_model as mm, multiframe_data as mf, subpixel_train as st,
               subpixel_model as sp, subpixel_eval as ev, lit_baselines as lit)

STORE, PHASES = mm.STORE, ev.PHASES


def patches(role, rng, size=16):
    if role not in ("fit","early"):
        raise ValueError(role)
    info,_,m = mm.panel(role)
    entries,_ = mm.registration()
    bounds = np.searchsorted(m["window"], np.arange(len(info["cases"])+1))
    xs,ys,days = [],[],[]
    for i,c in enumerate(info["cases"]):
        seq = mm.sequence(c,entries)
        mask = seq["native"]
        rows = slice(bounds[i],bounds[i+1])
        x = mm.cube(seq)
        y = np.full(mask.shape,-2,"i1")
        y[mask] = np.where(m["iso"][rows],4,m["y"][rows])
        if role=="fit":
            starts = []
            for active,k in ((y>0,3),(y==4,1),(y==0,2)):
                ix = np.argwhere(active)
                for a in rng.choice(len(ix),min(k,len(ix)),replace=False):
                    starts.append(np.clip(ix[a]-rng.integers(4,12,2),0,np.array(y.shape)-size))
            if not starts:
                raise ValueError("Unrepresented fit window")
        else:
            starts = [(r,s) for r in range(0,len(y),size) for s in range(0,y.shape[1],size)]
        for r,s in starts:
            tile = y[r:r+size,s:s+size]
            if not (tile>=0).any():
                continue
            pad = [(0,size-n) for n in tile.shape]
            xs.append(np.pad(x[:,:,r:r+size,s:s+size],[(0,0),(0,0),*pad]))
            ys.append(np.pad(tile,pad,constant_values=-2))
            days.append(c["phase"]=="day")
    return [torch.as_tensor(np.asarray(a),device="cuda") for a in (xs,ys,days)]


def train_deep():
    path = STORE/"physical.pt"
    receipt = path.with_suffix(".json")
    if receipt.exists():
        return read(receipt)
    start = time.monotonic()
    seed = 509
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    fit,early = (patches(k,rng) for k in ("fit","early"))
    net = mm.SubpixelMSSTF().cuda()
    opt = torch.optim.AdamW(net.parameters(),lr=.0015)
    cfg = dict(kind="msstf",faint=1.8,weak=1.2,boost=2.,positive=4.,gamma=2.,soft=.05)
    def loss(batch,ids):
        x,y,d = (a[ids] for a in batch)
        target = y.flatten()
        logits = net(x,d).reshape(-1,3)
        iso = target==4
        return st.multitask(logits,torch.where(iso,1,target),iso,(target>=0).float(),cfg)
    best,curve = float("inf"),[]
    for epoch in range(1,19):
        net.train()
        for idx in torch.randperm(len(fit[0]),device="cuda").split(32):
            opt.zero_grad(set_to_none=True)
            value = loss(fit,idx)
            value.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
            opt.step()
        net.eval()
        with torch.inference_mode():
            val = float(sum(loss(early,b)*len(b) for b in torch.arange(len(early[0]),device="cuda").split(32))/len(early[0]))
        if not np.isfinite(val):
            raise ValueError("Invalid early loss")
        curve.append(val)
        print("physical",epoch,val,flush=True)
        if val < best:
            best,at = val,epoch
            torch.save(net.state_dict(),path)
        elif epoch-at>=4:
            break
    record = dict(file=path.name,sha256=sha256(path),config=cfg,best=at,curve=curve,seed=seed,
                  windows=600,patches=len(fit[0]),seconds=time.monotonic()-start)
    mf.data.save_json(receipt,record)
    return record



class Panel(st.Panel):
    """Use the original 149-column bank by reference. Materialize only sampled fit rows."""
    def __init__(self,role):
        self.role = role
        self.info,self.base,m = mm.panel(role)
        self.m = m
        self.y,self.iso,self.window = m["y"],m["iso"],m["window"]
        self.native = dict(day=m["day"],night=~m["day"])
        self.masks = {p:v & (self.y!=-2) for p,v in self.native.items()}
        keys,self.extra = mm.load_extra(role)
        self.names = self.info["names"]+keys
        self.poor = self.extra[:,keys.index("mf_prev_cnt")]<2
        self.next_ok = self.extra[:,keys.index("mf_next_valid")]>0
        if role=="fit":
            self.balance = st.balance(self.info["cases"],self.window)
        else:
            self.x = np.column_stack((self.base,self.extra))
            self.margin = m["margin"]
            self.baseline = {p:self.measure(p,self.margin>=0) for p in PHASES}
            self.scores = {}


# Each tuple fixes kind, physical view, fit cohort, depth, L2, faint and isolated boosts.
PLAN = [
    ("tree","spatial","shared",4,24,1.6,3.),
    ("tree","all","shared",4,18,1.5,2.),
    ("tree","compact","shared",5,28,2.,3.),
    ("net","compact","shared",3,0,1.7,3.),
    ("tree","relative","night",4,35,2.5,4.),
    ("focal","all","shared",5,20,1.5,2.),
    ("tree","physical","shared",3,32,2.,3.),
    ("net","all","shared",3,0,2.,3.5),
    ("tree","all","day",4,25,1.6,2.),
    ("tree","compact","night",6,42,1.25,2.),
    ("tree","relative","shared",5,14,1.,1.),
    ("tree","confirm","shared",4,24,1.6,2.5),
    ("tree","confirm","night",5,30,2.,3.),
    ("rank","all","shared",4,18,1.,1.),
    ("rank","compact","night",5,24,1.,1.),
    ("rank","relative","day",4,12,1.,1.),
    ("tree","physical","night",5,12,3.,5.),
]


def columns(names, view):
    base = names[:149]
    if view=="spatial":
        return sp.columns(base,"off")+[i for i,k in enumerate(names[149:],149)
                                       if k.startswith(("fta_","asf_")) or k in ("dcaf_p2","dcaf_p3","dcaf_p4")]
    legacy = "compact" if view=="physical" else "all" if view=="confirm" else view
    cols = sp.columns(base,legacy)
    if view=="physical":
        cols = [i for i in cols if base[i].startswith(("h3_off","z_md","fy_","md_","opt_diff"))]
    return cols+[i for i,k in enumerate(names[149:],149) if view=="confirm" or not k.startswith("mf_next_")]


def fit_tabular(i, fit, early):
    path = STORE/f"trial{i:02d}.json"
    kind,view,phase,depth,reg,faint,boost = PLAN[i-1]
    seed = 5100+i
    cfg = dict(kind=kind,view=view,phase=phase,depth=depth,reg=reg,faint=faint,boost=boost,
               background=.09 if kind=="net" else .125,positive=2.5,weak=1.3,drop=0.)
    if kind=="net":
        cfg.update(width=96,gated=True,blocks=depth,dropout=.12,decay=.007,soft=.25,gamma=1.5)
    else:
        cfg.update(colsample=.75,min_child_weight=12,subsample=.9)
        if kind=="rank":
            cfg.update(pairs=8,objective="rank:ndcg")
    cols = columns(fit.names,view)
    if path.exists():
        rec = read(path)
        if rec["config"]!=cfg or rec["cols"]!=cols or rec["seed"]!=seed:
            raise ValueError("Stale trial")
        ev.verify(STORE/rec["file"],rec["sha256"])
        return rec
    tic = time.monotonic()
    rng = np.random.default_rng(seed)
    valid = fit.y>=0
    if phase!="shared":
        valid &= fit.native[phase]
    take = valid & ((fit.y>0)|(rng.random(len(valid),dtype="f4")<cfg["background"]))
    for w in np.setdiff1d(fit.window[valid],fit.window[take]):
        take[rng.choice(np.flatnonzero(valid & (fit.window==w)))] = True
    ids = np.flatnonzero(take)
    w = fit.window[ids]
    features = np.column_stack((fit.base[ids],fit.extra[ids,:58 if view=="confirm" else 53]))
    x = np.ascontiguousarray(features[:,cols])
    del features
    dataset = x,fit.y[ids],fit.iso[ids],w,fit.balance[w].copy(),cols
    weight = path.with_suffix(".pt" if kind=="net" else ".ubj")
    train = st.net if kind=="net" else st.tree
    result = train(dataset,fit,early,cfg,phase,seed,weight)
    record = dict(file=weight.name,sha256=sha256(weight),config=cfg,seed=seed,cols=cols,
                  windows=len(np.unique(w)),examples=len(w),seconds=time.monotonic()-tic,**result)
    mf.data.save_json(path,record)
    print(i,kind,phase,view,record["best"],round(record["seconds"],1),flush=True)
    return record


def train():
    if mm.LOCK.exists():
        raise FileExistsError("Stage 5C already sealed")
    for role in mm.ROLES:
        if not (STORE/(role+".json")).exists():
            mm.prepare(role)
    deep = train_deep()
    torch.cuda.empty_cache()
    fit,early = Panel("fit"),Panel("early")
    records = {mm.DEEP:deep}
    for i in range(1,len(PLAN)+1):
        records[f"r{i:02d}"] = fit_tabular(i,fit,early)
        torch.cuda.empty_cache()
    return records



def predictions(records, q):
    if q.role not in ("calibration","development"):
        raise ValueError("No stacking on fit or early predictions")
    entries,_ = mm.registration()
    frozen,cuts = lit.frozen(q.info,q.base,q.m)
    q.scores.update({k:v[:,None] for k,v in frozen.items()})
    for name,rec in records.items():
        path = STORE/f"{q.role}_{name}.npz"
        if path.exists():
            with np.load(path) as f:
                if str(f["weights"])!=rec["sha256"] or str(f["features"])!=mm.order_hash(q.names):
                    raise ValueError("Stale validation scores")
                z = f["scores"]
        else:
            model = mm.read_model(rec,"cuda")
            if name==mm.DEEP:
                z = np.concatenate([mm.deep_logits(model,mm.sequence(c,entries),c["phase"]) for c in q.info["cases"]])
            else:
                z = sp.predict(model,rec,q.x)
            np.savez(path,weights=rec["sha256"],features=mm.order_hash(q.names),scores=z)
        if len(z)!=len(q.y) or not np.isfinite(z).all():
            raise ValueError(name)
        q.scores[name] = z
    return frozen,cuts



LIMIT = dict(day=164,night=993)
GAIN = .005
METRICS = ("alerts","native_alerts","all_tp","all_f1","weak_f1","faint_f1","faint_tp","iso_tp","joint")


def detail(q,p,margin):
    active = margin>=0
    row = q.measure(p,active)
    result = {k:row[k] for k in METRICS}
    for k,group in (("poor",q.poor),("rich",~q.poor)):
        use = q.masks[p] & group
        r = ev.point.statistics(ev.point.measure(q.y[use],q.iso[use],active[use]))
        result[k] = {key:r[key] for key in ("eligible","all_ref","faint_ref","iso_ref",*METRICS)
                     if key in r}
    return result


def normalize(cal, p, name, heads, cut=None):
    if cal.role!="calibration":
        raise ValueError("Calibration required")
    use = cal.native[p]
    z = (cal.scores[name][use]*np.array(heads)).sum(1)
    rate = cal.baseline[p]["native_alerts"]/len(z)
    low,center = np.quantile(z,[.90,1-rate])
    return dict(name=name,heads=heads,center=float(center if cut is None else cut),
                scale=max(.01,float(center-low)),weight=1.)


def calibrated_heads(cal,p,cuts):
    terms = {}
    for name,raw in cal.scores.items():
        if name in cuts:
            terms[name] = normalize(cal,p,name,[1.],cuts[name][p])
        else:
            use = cal.masks[p]
            heads = st.HEADS if raw.shape[1]==3 else ([1.],)
            def merit(h):
                z = (raw[use]*h).sum(1)
                return ev.f1.optimum(cal.y[use],z)[1]
            terms[name] = normalize(cal,p,name,max(heads,key=merit))
    return terms


def option(cal,dev,p,policy,tag):
    entry = dict(tag=tag,policy=policy)
    for q,k in ((cal,"cal"),(dev,"dev")):
        z = mm.combine(q.scores,policy,q.poor,q.next_ok)
        entry[k] = detail(q,p,z)
    return entry


def calibrate(cal,p,terms,proposal,prior):
    """Select mixture weights and score cutoffs on calibration alone."""
    if cal.role!="calibration":
        raise ValueError("Wrong role")
    def mix(names,mass):
        return [dict(terms[n],weight=mass/len(names)) for n in names]
    choices = {}
    for w in (.15,.35,.6,.85,1.):
        rich = mix(proposal,w)+mix([prior],1-w)
        for fallback in (0.,.35,1.):
            poor = mix(["r01"],fallback)+mix([prior],1-fallback)
            policy = dict(rich=[t for t in rich if t["weight"]],poor=[t for t in poor if t["weight"]],cutoff=0.)
            z = mm.combine(cal.scores,policy,cal.poor)
            thresholds = st.cutoffs(cal,p,z)
            # Zero is the mixture of the component calibration margins.
            thresholds["anchor"] = 0.
            for obj,cut in thresholds.items():
                r = cal.measure(p,z>=cut)
                if not st.cap(r,st.calibration_cap(cal.baseline[p])):
                    continue
                merit = r["joint"]
                if obj in ("isolated","faint"):
                    merit += .6*r["iso_f1"]+.3*r["faint_f1"]
                if obj not in choices or merit>choices[obj][0]:
                    choices[obj] = merit,dict(policy,cutoff=float(cut))
    unique = {}
    for tag,(_,policy) in choices.items():
        unique.setdefault(json.dumps(policy), (tag,policy))
    return list(unique.values())


def eligible(candidate,base,p):
    r,b = candidate["dev"],base["dev"]
    return (r["alerts"]<=LIMIT[p] and r["native_alerts"]<=LIMIT[p]+(1 if p=="day" else 2)
            and all(r[k]>=b[k] for k in ("all_f1","joint","faint_tp","iso_tp"))
            and r["poor"]["all_tp"]>=b["poor"]["all_tp"])


def refine(cal,p,terms,prior,names):
    """Conservative updates to the incumbent's rich-history branch; preserve fallback."""
    if cal.role!="calibration":
        raise ValueError("Calibration required")
    choices = {}
    for w in (.05,.10,.20,.30):
        rich = [dict(t,weight=t["weight"]*(1-w)) for t in prior["rich"]]
        rich += [dict(terms[k],weight=w/len(names)) for k in names]
        policy = dict(prior,rich=rich)
        z = mm.combine(cal.scores,policy,cal.poor)
        r = cal.measure(p,z>=0)
        if not st.cap(r,st.calibration_cap(cal.baseline[p])):
            continue
        for key,value in (("joint",r["joint"]),("faint",r["faint_f1"]+r["iso_f1"]),
                          ("stable",r["joint"]-.05*w)):
            if key not in choices or value>choices[key][0]:
                choices[key] = value,policy
    return [(k,a[1]) for k,a in choices.items()]


def macro(pair,part="dev"):
    return sum(pair[p][part]["joint"] for p in PHASES)/2


def ledger(i,config,seconds,candidate,decision,incumbent,delta):
    row = dict(round=i,config=json.dumps(config,separators=(",",":")),seconds=round(seconds,3),
               decision=decision,delta_J=delta,accepted_macro_J=macro(incumbent))
    for p in PHASES:
        row[p+"_policy"] = candidate[p]["tag"]
        row[p+"_cut"] = candidate[p]["policy"]["cutoff"]
    for part in ("cal","dev"):
        for p in PHASES:
            r = candidate[p][part]
            for k in METRICS:
                row[f"{part}_{p}_{k}"] = r[k]
            for regime in ("poor","rich"):
                for k in ("alerts","all_tp","all_f1","joint","faint_tp","iso_tp"):
                    row[f"{part}_{p}_{regime}_{k}"] = r[regime][k]
        for k in METRICS:
            total = sum(candidate[p][part][k] for p in PHASES)
            row[f"{part}_macro_{k}"] = total/2 if k.endswith("_f1") or k=="joint" else total
    print(i,decision,[(p,candidate[p]["tag"],candidate[p]["dev"]["alerts"],
                      round(candidate[p]["dev"]["joint"],5)) for p in PHASES],round(macro(candidate),6),flush=True)
    return row


def search(cal,dev,records,cuts):
    terms = {p:calibrated_heads(cal,p,cuts) for p in PHASES}
    current,deep = {},{}
    for p in PHASES:
        for name,pair in (("subpixel",current),(mm.DEEP,deep)):
            term = terms[p][name]
            policy = dict(rich=[term],poor=[term],cutoff=0.)
            if name==mm.DEEP:
                z = mm.combine(cal.scores,policy,cal.poor)
                policy["cutoff"] = st.cutoffs(cal,p,z)["joint"]
            pair[p] = option(cal,dev,p,policy,name)
    rounds = [ledger(0,{"kind":"baseline"},0,current,"start",current,0.)]
    trials = []
    pool = {p:[current[p]] for p in PHASES}
    proposals = [[mm.DEEP]]+[[f"r{i:02d}"] for i in range(1,12)]
    proposals += [["r02","r03","r04"],["r03","r04",mm.DEEP],["r06","r08",mm.DEEP],
                  ["r02","r06","r11",mm.DEEP],["r04","r08","r11"],["r03","r07","r08"]]
    proposals.extend([[f"r{i:02d}"] for i in range(14,18)])
    refinements = [["r14"],["r03","r04"],["r06","r11"],[mm.DEEP,"r14"],["r08"],
                   ["r02","r07","r14"],["r16"],["r15","r17"],["r01",mm.DEEP]]
    proposals.extend(refinements)
    for i,names in enumerate(proposals,1):
        tic = time.monotonic()
        attempted = {}
        for p in PHASES:
            opts = []
            applicable = all(records[n]["config"].get("phase","shared") in (p,"shared") for n in names)
            incremental = i>len(proposals)-len(refinements)
            if applicable and incremental:
                for tag,policy in refine(cal,p,terms[p],current[p]["policy"],names):
                    opts.append(option(cal,dev,p,policy,f"{i}.refine.{tag}"))
            elif applicable:
                for prior in (["subpixel"] if p=="day" else ["subpixel","diag_r24","diag_r46_regime"]):
                    for tag,policy in calibrate(cal,p,terms[p],names,prior):
                        opts.append(option(cal,dev,p,policy,f"{i}.{prior}.{tag}"))
            trials.append(dict(round=i,phase=p,models=names,options=opts))
            pool[p].extend(opts)
            valid = [o for o in opts if eligible(o,current[p],p)]
            attempted[p] = max(valid or opts or [current[p]],key=lambda o:o["dev"]["joint"])
        best = {p:max((o for o in pool[p] if eligible(o,current[p],p)),key=lambda o:o["dev"]["joint"])
                for p in PHASES}
        if macro(best)-macro(current)>=GAIN:
            decision = "accepted"
            attempted = best
        elif all(eligible(attempted[p],current[p],p) for p in PHASES):
            decision = "below_gain"
        else:
            decision = "guard"
        gain = macro(attempted)-macro(current)
        if decision=="accepted":
            current = attempted
        config = (dict(kind="refine",models=names) if incremental else
                  records[names[0]]["config"] if len(names)==1 else dict(kind="blend",models=names))
        runtime = (records[names[0]]["seconds"] if len(names)==1 and not incremental else 0.)+time.monotonic()-tic
        rounds.append(ledger(i,config,runtime,attempted,decision,current,gain))
    confirm = {}
    for p in PHASES:
        choices = []
        for name in ("r12","r13"):
            if name=="r13" and p=="day":
                continue
            for w in (.15,.35,.6,.85):
                policy = dict(current[p]["policy"],confirmation=dict(terms[p][name],weight=w))
                z = mm.combine(cal.scores,policy,cal.poor,cal.next_ok)
                r = cal.measure(p,z>=0)
                choices.append((st.cap(r,st.calibration_cap(cal.baseline[p])),r["joint"],name,policy))
        _,_,name,policy = max(choices,key=lambda a:a[:2])
        confirm[p] = option(cal,dev,p,policy,f"confirm.{name}")
    rounds.append(ledger(len(rounds),dict(kind="confirm",models=["r12","r13"]),
                         records["r12"]["seconds"]+records["r13"]["seconds"],confirm,
                         "diagnostic_only",current,macro(confirm)-macro(current)))
    (STORE/"candidates.json").write_text(json.dumps(trials,allow_nan=False),encoding="utf8")
    mf.write_csv("stage5c_rounds.csv",rounds)
    return {mm.CAUSAL:current,mm.CONFIRM:confirm,mm.DEEP:deep}



def finish():
    """Seal the saved selection without fitting, recalibrating or rerunning the search."""
    import csv
    import subprocess
    if mm.LOCK.exists():
        mm.verify_lock()
        print("Already frozen",sha256(mm.LOCK))
        return
    ledger_path = mf.OUT/"stage5c_rounds.csv"
    with ledger_path.open(encoding="utf8") as f:
        rounds = list(csv.DictReader(f))
    selected = read(STORE/"provisional.json")
    if ([int(r["round"]) for r in rounds]!=list(range(33)) or
            abs(float(rounds[-1]["accepted_macro_J"])-macro(selected[mm.CAUSAL]))>1e-10):
        raise ValueError("Selection does not match the 32 completed rounds")
    records = {mm.DEEP:read(STORE/"physical.json")}
    records.update({f"r{i:02d}":read(STORE/f"trial{i:02d}.json") for i in range(1,18)})
    for rec in records.values():
        ev.verify(STORE/rec["file"],rec["sha256"])
    dev = Panel("development")
    for name in records:
        if not (STORE/f"development_{name}.npz").is_file():
            raise ValueError("Missing saved dev logits")
    scores,cuts = predictions(records,dev)
    bench = read(mm.BENCH)
    for name,pair in selected.items():
        z = np.empty(len(dev.y),"f8")
        for p,o in pair.items():
            v = dev.native[p]
            values = mm.combine(dev.scores,o["policy"],dev.poor,dev.next_ok if name==mm.CONFIRM else None)
            if detail(dev,p,values)!=o["dev"]:
                raise ValueError(f"Provisional score drift: {name} {p}")
            z[v] = values[v]
        scores[name] = z
        cuts[name] = dict(day=0.,night=0.)
    rows = lit.evaluate(scores,cuts,dev.info["cases"],dev.m)
    # The two frozen literature rows already use exactly the same dev support and quotas.
    rows.extend(r.copy() for r in bench["rows"] if r["model"] in ("msstf","mtg_fta"))
    if len({(r["model"],r["ranking"],r["phase"]) for r in rows})!=108:
        raise ValueError("Missing dev rows")
    for r in rows:
        if r["model"]==mm.CONFIRM:
            r["latency_min"] = 15
        peers = [s for s in rows if (r["ranking"],r["phase"])==(s["ranking"],s["phase"])]
        for k in ("joint","all_f1"):
            r[k+"_rank"] = 1+sum(s[k]>r[k] for s in peers)
        if r["ranking"]!="fixed" and r["alerts"]!=dict(day=164,night=993,pooled=1157,macro=1157)[r["phase"]]:
            raise ValueError("Budget mismatch")
    mf.write_csv("stage5c_dev_summary.csv",rows)
    weights = [STORE/r["file"] for r in records.values()]
    weights += [mf.STORE/"lit_models"/f for f in bench["weights"]]
    weights += [ev.hole.WEIGHTS,ev.ssl.WEIGHTS]
    inputs = [mm.BENCH,mf.MANIFEST,mf.data.SPLIT,mm.bank.PROTOCOL,STORE/"provisional.json",
              STORE/"candidates.json",ev.OUT/"selection.json",ev.OUT/"evaluation.json",
              mf.data.COVERAGE/"selection.json"]
    for role in mm.ROLES:
        inputs.extend([mm.bank.CACHE/(role+".json"),STORE/(role+".json")])
    for folder,filename in (("f1","selection"),("isolated","selection"),("isolated","decision"),
                            ("thermal_residual","selection"),("thermal_residual","phases")):
        path = mf.data.COVERAGE/folder/(filename+".json")
        inputs.append(path)
        for rec in read(path)["selected"].values():
            if rec.get("file"):
                wt = ev.data.storage(ev.ROOT)/folder/rec["file"]
                ev.verify(wt,rec["sha256"])
                weights.append(wt)
    legacy = read(ev.OUT/"selection.json")
    prior = read(ev.OUT/"evaluation.json")
    for file in set(legacy["weights"]) | set(prior["weights"]):
        weights.append(ev.hole.STORE/file)
    files = [Path(__file__),*(Path(mod.__file__) for mod in
             (mm,mf,lit,st,sp,ev,mm.bank,ev.f1,ev.point,ev.hole,ev.ssl,mm.peak_boost,
              mm.bank.phase_selection,mm.bank.phase_selection.thermal))]
    def hashes(paths):
        return {str(p.resolve()):sha256(p) for p in paths}
    lock = dict(stage="5C",final_sealed=True,roster=mm.ROLES,
                git_base=subprocess.check_output(["git","rev-parse","HEAD"],cwd=mf.data.ROOT,text=True).strip(),
                names=dev.names,feature_hash=mm.order_hash(dev.names),causal_feature_hash=mm.order_hash(dev.names[:202]),
                cube=list(mm.CUBE),offsets=[-4,-3,-2,-1,0],poor_history="mf_prev_cnt < 2",
                latency_min={mm.CAUSAL:0,mm.CONFIRM:15,mm.DEEP:0},selected=selected,
                thresholds=cuts,decision="score >= 0 after phase-specific calibration and cutoff subtraction",
                gain=GAIN,limits=LIMIT,rounds=32,weights=hashes(weights),sources=hashes(files),inputs=hashes(inputs),
                tables=hashes([ledger_path,mf.OUT/"stage5c_dev_summary.csv"]),
                records={k:{a:v for a,v in r.items() if a!="curve"} for k,r in records.items()},
                literature={k:bench[k] for k in ("thresholds","training","scope","doi","weights")},
                baseline=legacy["selected"],diagnostics=prior["diagnostic_companion"])
    # Verify the entire dependency graph before publishing the immutable lock.
    pending = STORE/"pending_lock.json"
    pending.write_text(json.dumps(lock,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf8")
    mm.verify_lock(pending)
    mf.data.save_json(mm.LOCK,lock)
    pending.unlink()
    print("Frozen",sha256(mm.LOCK))


if __name__=="__main__":
    finish()

