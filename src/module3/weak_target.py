"""Two registered rounds of weak-only ranking. No thresholds on observed VIIRS power at inference."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.special import logsumexp
import torch
from torch.nn import functional as F

from module1 import shortlist
from module1.native_validation import save
from module1.rule import parent_to_child
from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import guided_background, inputs, task_study, weak_fire as weak


BANDS = ("parent","cubic","spatial","guided")
HEADS = {"heat":("instant","context","mix"), "cloud":("robust",)}
STEPS = 550
ALPHA = .35


def annulus(values,weight):
    """11 by 11 pixels excluding the central 3 by 3. Only observable same-frame support."""
    def total(x):
        return 121*uniform_filter(x,11,mode="constant")-9*uniform_filter(x,3,mode="constant")
    w = np.asarray(weight,float)
    n = np.maximum(total(w),0.)
    v = np.where(w>0,values,0.)
    return total(v*w)/np.maximum(n,1.),n


def equivalent(temperature,background):
    """Monochromatic two-endmember excess at 3.75 um. Signed ppm is a contrast proxy."""
    def planck(t):
        return 1./np.expm1((14387.77/3.75)/np.clip(t,150.,650.))
    ambient = planck(background)
    return 1e6*(planck(temperature)-ambient)/np.maximum(planck(650.)-ambient,1e-8)


def residuals(temperature,t13,valid,edge,cloud):
    """Paired features at the same coordinates, never use a current pixel to fit its background."""
    contrast = np.where(valid,temperature-t13,0.).astype(float)
    local,n = annulus(contrast,valid)
    base = np.where(n>=7.99,local,contrast)
    if cloud:
        # Downweight the immediate cloud rim. A second pass suppresses neighboring thermal outliers.
        weight = valid*np.where(edge,.25,1.)
        reference = np.where(valid,np.clip(contrast,base-2.5,base+2.5),0.)
        spread = np.minimum(1.,2.5/np.maximum(abs(contrast-base),.01))
        corrected,support = annulus(reference,weight*spread)
        base = np.where(support>=6.,corrected,base)
    bg = np.where(valid,t13+base,285.)
    proxy = np.where(valid,equivalent(temperature,bg),0.)
    compressed = np.arcsinh(proxy/40.)
    avg = uniform_filter(compressed,3,mode="constant")*9
    size = uniform_filter(valid.astype(float),3,mode="constant")*9
    flux = np.maximum(0.,compressed)
    strength = uniform_filter(flux,3,mode="constant")*9
    # Central excess, point concentration and spread over a PSF-sized neighborhood.
    extra = [compressed,compressed-(avg-compressed)/np.maximum(1.,size-1.),
             strength/5.,flux/np.maximum(strength,.1),np.clip((temperature-bg)/4.,-5.,5.)]
    if cloud:
        edge_count = uniform_filter((valid & edge).astype(float),7,mode="constant")
        extra.extend([edge_count,np.minimum(support/60.,1.),(base-local)/2,compressed*edge_count])
    return np.stack(extra,axis=-1)


def design(a,band,guide,ids,cloud):
    t,v,e,h = (a[k] for k in ("temperature","eligible","edge","temporal"))
    x,width = weak.design(t,v,e,h,band,guide,ids)
    parent = parent_to_child(band.temperature)
    planes = dict(parent=parent,**guided_background.reconstruct(band,h,guide))
    out = {}
    for name in BANDS:
        t13 = np.where(np.isfinite(planes[name]),planes[name],parent)
        z = residuals(t,t13,v,e,cloud).reshape(v.size,-1)[ids]
        out[name] = np.column_stack((x[name],np.clip(z,-5.,5.))).astype("f4")
        if not np.isfinite(out[name]).all():
            raise ValueError("Invalid observed feature")
    return out,dict(instant=width,context=x["parent"].shape[1],mix=x["parent"].shape[1]+5,
                    robust=x["parent"].shape[1]+9)


def fit_phase(rows,device):
    features = torch.as_tensor(np.concatenate([x for x,y in rows],axis=1),device=device)
    y = np.concatenate([v for x,v in rows])
    if not np.isin(y,[0,1,2]).all():
        raise ValueError("Only verified backgrounds and sub-10 MW positives are allowed")
    groups = weak.sample_indices(y,device)[:3]
    if any(not len(g) for g in groups):
        raise ValueError("Incomplete weak training strata")
    return features,groups


def fit_ensemble(features,groups,width,device):
    ensemble = []
    for seed in weak.SEEDS:
        torch.manual_seed(seed)
        rng = torch.Generator(device=device).manual_seed(seed)
        learner = weak.network(width,2).to(device)
        optimizer = torch.optim.AdamW(learner.parameters(),lr=.003,weight_decay=.01)
        label = (torch.arange(768,device=device)>=384).long()
        for _ in range(STEPS):
            idx = torch.cat([g[torch.randint(len(g),(n,),device=device,generator=rng)]
                             for g,n in zip(groups,(384,192,192),strict=True)])
            band = torch.randint(len(BANDS),idx.shape,device=device,generator=rng)
            loss = F.cross_entropy(learner(features[band,idx,:width]),label)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(learner.parameters(),2.,error_if_nonfinite=True)
            optimizer.step()
        ensemble.append(learner.cpu().state_dict())
    return ensemble


def fit_path(root,round_name):
    return weak.folder(root)/f"target_{round_name}_fit.json"


def weights(root,round_name):
    return weak.folder(root)/"data"/f"target_{round_name}.pt"


def bindings(root):
    out = weak.folder(root)
    return {f.name:sha256(f) for f in (Path(__file__),Path(weak.__file__),out/"guide_fit.json",
        out/"weak_fit.json",out/"weak_lock.json",out/"data/weak_labels.json",out/"data/cores/season.json")}


def train(root,refs,round_name,device):
    out = weak.folder(root)
    dest,record = weights(root,round_name),fit_path(root,round_name)
    if dest.exists() or record.exists():
        raise FileExistsError("Do not replace a registered target fit")
    guide = guided_background.load(root)
    weak.load(root)
    if round_name=="cloud":
        if not (out/"data/target_heat_march.json").is_file():
            raise ValueError("Complete the first registered replay before the second fit")
    dates = task_study.checked(root)["dates"]
    labels = read(out/"data/weak_labels.json")["panels"]
    by_phase = {"day":[],"night":[]}
    windows = []
    for c,a in inputs.roster(root,refs,"season"):
        if c["stage"]!=dates[c["scan_utc"][:10]]:
            raise ValueError("Changed window role")
        if c["stage"]!="train":
            continue
        windows.append(c["name"])
        y = weak.targets(c,a,labels[c["key"]][c["scan_utc"]])
        ids = np.flatnonzero((y>=0)&(y<=2))
        if not len(ids):
            continue
        x,widths = design(a,inputs.restore(a,"c13_"),guide,ids,round_name=="cloud")
        by_phase[c["phase"]].append((np.stack([x[k] for k in BANDS]),y.flat[ids]))
    if len(windows)!=48:
        raise ValueError("Changed training core count")
    payload,stats = {},{}
    for phase,rows in by_phase.items():
        features,groups = fit_phase(rows,device)
        payload[phase] = {}
        stats[phase] = [len(g) for g in groups]
        for head in HEADS[round_name]:
            payload[phase][head] = fit_ensemble(features,groups,widths[head],device)
            print(phase,head,stats[phase],flush=True)
        del features
    with TemporaryDirectory(dir=dest.parent) as temp:
        f = Path(temp)/dest.name
        torch.save(payload,f)
        f.rename(dest)
    save(record,dict(round=round_name,weights=sha256(dest),sources=bindings(root),counts=stats,
                     widths={h:widths[h] for h in HEADS[round_name]},windows=windows,bands=BANDS,
                     seeds=weak.SEEDS,steps=STEPS,device=device,classes=["catalog background","(0,3)","[3,10)"]))


def load(root,round_name,*,deployment=False):
    guide,previous = weak.load(root,deployment=deployment)
    trained = {phase:{"previous":models["multi"]} for phase,models in previous.items()}
    for stage in (("heat","cloud") if round_name=="cloud" else ("heat",)):
        meta = read(fit_path(root,stage))
        file = weights(root,stage)
        if (meta["weights"]!=sha256(file) or meta["round"]!=stage or
                meta["sources"][Path(__file__).name]!=sha256(Path(__file__)) or
                (not deployment and bindings(root)!=meta["sources"])):
            raise ValueError("Changed weak-only detector")
        for phase,heads in torch.load(file,map_location="cpu",weights_only=True).items():
            for head,states in heads.items():
                trained[phase][head] = []
                for state in states:
                    model = weak.network(meta["widths"][head],2)
                    model.load_state_dict(state,strict=True)
                    trained[phase][head].append(model.eval())
    return guide,trained


@torch.inference_mode()
def evidence(a,band,guide,models,ids):
    if not len(ids):
        return {}
    x,widths = design(a,band,guide,ids,"robust" in models)
    scores = {}
    for name,features in x.items():
        for head,ensemble in models.items():
            if head=="previous" and name!="guided":
                continue
            width = widths["context" if head=="previous" else head]
            tensor = torch.from_numpy(features[:,:width])
            logits = np.stack([m(tensor).numpy() for m in ensemble])
            if head=="previous":
                positive = logsumexp(logits[:,:,1:]+np.log([2.,1.4,1.]),axis=2)
            else:
                positive = logits[:,:,1]
            scores[head+"_"+name] = (positive-logits[:,:,0]).mean(0)
        if name=="parent":
            scores["excess"] = features[:,widths["context"]]
    return scores


def ranks(x,k):
    if not np.isfinite(x).all():
        raise ValueError("Invalid score")
    rank = np.empty(len(x),int)
    rank[np.argsort(-x,kind="stable")] = np.arange(1,len(x)+1)
    return k/(k+rank)


def methods(round_name):
    first = ["native","boost","context_parent","context_guided","instant_parent","instant_guided",
             *("mix_"+b for b in BANDS),"restricted","sensitive","blend"]
    if round_name=="cloud":
        first.extend([*("robust_"+b for b in BANDS),*("edge_"+b for b in BANDS),
                      "edge_restricted","edge_sensitive","edge_blend"])
    return first


def options(b,edge,scores,round_name):
    """All paired background/head tests share a proposal independent of the reconstructed C13."""
    if not b.k:
        return {name:(b.pool,b.base) for name in methods(round_name)}
    k = b.k
    base = b.base
    extended = b.pool.copy()
    for source,n in (("mix_parent",4),("excess",2)):
        extended[np.argsort(-scores[source],kind="stable")[:n*k]] = True
    old = base.copy()
    old[b.pool] = .65*base[b.pool]+.35*ranks(scores["previous_guided"][b.pool],k)
    old[~b.pool] *= .65
    result = {"native":(b.pool,base),"boost":(b.pool,old)}
    def learned(raw):
        return ranks(raw[extended],k)
    def fuse(raw,alpha=ALPHA,prior=base):
        plane = np.full(len(base),-np.inf)
        plane[extended] = (1-alpha)*prior[extended]+alpha*learned(raw)
        return extended,plane
    for head in ("instant","context","mix"):
        for band in BANDS if head=="mix" else ("parent","guided"):
            name = head+"_"+band
            result[name] = fuse(scores[name])
    result["restricted"] = (b.pool,result["mix_guided"][1])
    result["sensitive"] = fuse(scores["mix_guided"],.55)
    result["blend"] = fuse(scores["mix_guided"],.25,old)
    if round_name=="cloud":
        for band in BANDS:
            raw = scores["robust_"+band]
            result["robust_"+band] = fuse(raw)
            # Keep the nonrim score unchanged. Both heads use the same rank scale.
            _,plane = result["mix_"+band]
            result["edge_"+band] = (extended,np.where(edge,fuse(raw)[1],plane))
        result["edge_restricted"] = (b.pool,result["edge_guided"][1])
        result["edge_sensitive"] = (extended,np.where(edge,fuse(scores["robust_guided"],.55)[1],
                                                       result["sensitive"][1]))
        result["edge_blend"] = (extended,np.where(edge,fuse(scores["robust_guided"],.25,old)[1],
                                                   result["blend"][1]))
    if set(result)!=set(methods(round_name)):
        raise ValueError("Incomplete arms")
    return result


def select(b,option):
    mask,plane = option
    ids = b.ids[mask]
    active = shortlist.top(ids,plane[mask],b.k,b.domain)
    values = np.full(b.domain.shape,-np.inf)
    values.flat[ids] = plane[mask]
    return active,values


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root","refs"):
        cli.add_argument("--"+key,type=Path,required=True)
    cli.add_argument("--round",dest="round_name",choices=tuple(HEADS),required=True)
    cli.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.device=="cuda":
        torch.cuda.set_per_process_memory_fraction(.25)
        torch.backends.cuda.matmul.allow_tf32 = False
    train(**vars(args))
