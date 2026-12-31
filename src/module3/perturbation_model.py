"""Paired perturbations in native FY-4B samples. No polar or official fire labels."""

import argparse
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F

from module1.native_validation import save
from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import fhs_context, guided_background, inputs, thermal_injection as old


SEEDS = (19,43)
MODES = ("instant","sequence","nuisance")
STEPS = 420
BANDS = ("parent","cubic","guided")
LAGS = (15,30,45,60)


def footprint(shape,center,width):
    """Area integral of a separable Gaussian over each pixel, including fractional displacements."""
    result = []
    for j,n in enumerate(shape):
        edges = torch.arange(n+1,device=center.device,dtype=center.dtype)-.5
        cdf = .5*torch.erf((edges[None]-center[:,j,None])/(2.**.5*width[:,j,None]))
        result.append(cdf.diff(dim=1))
    weights = result[0][:,:,None]*result[1][:,None,:]
    return (weights/weights.sum((1,2),keepdim=True).clamp_min(1.e-8))[:,None]


def increment(bt,fraction,hot,wave):
    # Work in radiance differences to avoid a spurious nonzero increment far from the source.
    return (old.mixed(bt,fraction,hot,wave)-bt).clamp_min(0.)


def lag_change(past,added,seen,loc):
    """Approximate the old annular-median response on the head's 5x5 receptive field."""
    n,l,h,w = past.shape
    centers = torch.arange(-2,3,device=past.device)
    cy = loc[:,0,None,None]+centers[None,:,None]
    cx = loc[:,1,None,None]+centers[None,None,:]
    ids = cy*w+cx
    grid = torch.arange(-5,6,device=past.device)
    yy,xx = torch.meshgrid(grid,grid,indexing="ij")
    ring = (yy*w+xx)[torch.maximum(yy.abs(),xx.abs())>1]
    neighborhood = (ids[:,:,:,None]+ring).reshape(n,1,-1).expand(-1,l,-1)
    def median(z):
        windows = z.flatten(2).gather(2,neighborhood).view(n,l,25,-1)
        return torch.nanmedian(windows,dim=-1).values
    before = past.masked_fill(~seen,float("nan"))
    change = (median(before+added)-median(before)).nan_to_num()
    bias = torch.zeros_like(added).flatten(2)
    bias.scatter_(2,ids.view(n,1,25).expand(-1,l,-1),change)
    return (added-bias.view_as(added))*seen


def simulate(patches,loc,rng,*,nuisance):
    """Augment both copies identically before adding the synthetic hot source to just one."""
    n,_,h,w = patches.shape
    device = patches.device
    def uniform(lo,hi,channels=1):
        return torch.empty((n,channels,1,1),device=device).uniform_(lo,hi,generator=rng)
    x = patches[:,:20].clone()
    past = patches[:,20:24]
    area = patches[:,24:25]
    observed = x[:,4:5].bool()
    i = torch.arange(n,device=device)
    # A common head sees all backgrounds, paired identically across the two copies.
    variants = torch.cat([x[:,1:2],patches[:,25:27]],dim=1)
    index = torch.randint(3,(n,),generator=rng,device=device)
    x[:,1] = variants[i,index]
    center = loc.float()+uniform(-.48,.48,2).view(n,2)
    width = uniform(.31,.82,2).view(n,2)
    psf = footprint((h,w),center,width)
    coarse = footprint((h,w),center+uniform(-.32,.32,2).view(n,2),width*1.4)
    coarse = F.interpolate(F.avg_pool2d(coarse,2),scale_factor=2,mode="nearest")
    # Balance the two physical power ranges. These are simulation inputs, not retrieved FRP.
    mw = torch.where(uniform(0.,1.)<.55,uniform(.35,3.),uniform(3.,9.99))
    hot = uniform(530.,930.)
    origin = x[i,1,loc[:,0],loc[:,1]].view(n,1,1,1)
    square_m = area[i,0,loc[:,0],loc[:,1]].view(n,1,1,1)
    fraction = mw*1.e6/(square_m*5.670374419e-8*(hot**4-origin**4))
    # Sample compact glint and broad thermal changes as shared daylight nuisances.
    glare = footprint((h,w),center,uniform(1.4,3.5,2).view(n,2))
    glare = glare/glare.amax((2,3),keepdim=True).clamp_min(1.e-8)
    amplitude = uniform(.5,5.)*(uniform(0.,1.)<.5)*x[:,6:7]*observed
    if nuisance:
        x[:,0:1] += glare*amplitude
        x[:,2:3] += F.interpolate(F.avg_pool2d(glare*amplitude,2),scale_factor=2,mode="nearest")*observed
        x[:,8:12] += .016*glare*amplitude
    changed = x.clone()
    for j,wave in enumerate((3.75,10.8,3.75,12.0)):
        spread = psf if not j else coarse
        valid = observed if j<2 else observed & x[:,7:8].bool()
        changed[:,j:j+1] += increment(x[:,j:j+1],fraction*spread,hot,wave)*valid
    # Each lag has its own temperature, power profile, support mask and local-background change.
    lag = torch.arange(1,5,device=device)[None,:,None,None]
    kind = uniform(0.,1.)
    growth = torch.exp(-uniform(.12,.8)*lag)
    decay = torch.minimum(torch.exp(uniform(.05,.4)*lag),9.99/mw)
    steady = uniform(.72,1.12,4)
    profile = torch.where(kind<.25,0.,torch.where(kind<.50,growth,torch.where(kind<.75,decay,steady)))
    profile = torch.minimum(profile,9.99/mw)
    seen = x[:,16:20].bool()
    history_increment = increment(past,profile*fraction*psf,hot,3.75)
    changed[:,12:16] += lag_change(past,history_increment,seen,loc)
    return x,changed


def backgrounds(a,band,guide):
    planes = guided_background.reconstruct(band,a["temporal"],guide)
    parent = np.repeat(np.repeat(band.temperature,2,0),2,1)
    return {name:np.where(np.isfinite(planes[name]),planes[name],parent) for name in BANDS[1:]}


def prepare(root,device):
    from . import perturbation_history
    guide = guided_background.load(root)
    archive = root.parent/"module3/data/cores"
    data,centers,manifest = [],[],[]
    support = Counter()
    for case in read(archive/"season.json")["cases"]:
        if case["stage"]!="train":
            continue
        f = archive/(case["name"]+".npz")
        if sha256(f)!=case["sha256"]:
            raise ValueError("Changed FY training core")
        with np.load(f,allow_pickle=False) as z:
            a = {k:z[k] for k in z.files if k in old.OBSERVED or k.startswith("c13_")}
        phase = case["phase"]
        ctx = fhs_context.load(root,case)
        past = perturbation_history.load(root,case)
        raw = old.observed(a,ctx,phase)
        bg = backgrounds(a,inputs.restore(a,"c13_"),guide)
        area = past["area"]
        ok = np.isfinite(area)&(area>0)
        seen = raw[16:20].bool().numpy()
        available = seen & np.isfinite(past["past"])
        raw[16:20] = torch.from_numpy(available)
        raw[12:16] *= raw[16:20]
        valid = a["eligible"]
        support["usable_lags"] += int(available.sum())
        support["requested_lags"] += int(seen.sum())
        support["no_area"] += int((valid&~ok).sum())
        aux = np.stack([*np.where(available,past["past"],290.),np.where(ok,area,4.e6),
                        *(np.where(valid,bg[k],290.) for k in BANDS[1:])]).astype("f4")
        y,x = np.nonzero(valid&ok)
        m = (y>=16)&(x>=16)&(y+16<valid.shape[0])&(x+16<valid.shape[1])
        manifest.append(dict(name=case["name"],scan=case["scan_utc"],phase=phase,centers=int(m.sum()),
                             source=case["sha256"],context=sha256(fhs_context.cache_path(root,case)),
                             past=sha256(perturbation_history.cache_path(root,case))))
        if m.any():
            pos = np.column_stack((np.full(m.sum(),len(data)),y[m],x[m]))
            centers.append(pos)
            data.append(torch.cat([raw,torch.from_numpy(aux)]))
            support[phase] += int(m.sum())
    if len(manifest)!=48:
        raise ValueError("Expected 48 training windows")
    tensor = torch.stack(data).to(device)
    if not torch.isfinite(tensor).all():
        raise ValueError("Missing simulation input")
    return tensor,torch.tensor(np.vstack(centers),device=device),manifest,support


def fit(mode,seed,data,centers):
    torch.manual_seed(seed)
    rng = torch.Generator(device=data.device).manual_seed(seed)
    net = old.Perturbation().to(data.device)
    opt = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
    traces = []
    for i in range(STEPS):
        X,loc = old.draw(data,centers,rng)
        unchanged,heated = simulate(X,loc,rng,nuisance=mode=="nuisance")
        before,after = net(torch.cat([unchanged,heated]),mode!="instant").chunk(2)
        idx = (torch.arange(len(loc),device=data.device),loc[:,0],loc[:,1])
        negative,positive = before[idx],after[idx]
        objective = F.softplus(negative)+F.softplus(-positive)+.5*F.softplus(.5+negative-positive)
        if mode=="nuisance":
            # Teach the heat increment, not the real unlabelled scene, to peak near the source.
            response = after-before
            neighbor = old.local(response[:,None],unchanged[:,4:5],5)[:,0][idx]
            objective = objective+.25*F.softplus(.2-neighbor)
        loss = objective.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        if i in (0,STEPS//2,STEPS-1):
            traces.append(float(loss.detach()))
    return net.cpu().state_dict(),traces


def files(root):
    out = root.parent/"module3"
    return out/"data/perturbation.pt",out/"perturbation_fit.json"


def sources(root):
    out = root.parent/"module3"
    return {p.name:sha256(p) for p in (Path(__file__),Path(old.__file__),Path(guided_background.__file__),
        Path(fhs_context.__file__),out/"guide_fit.json",out/"data/cores/season.json")}


def train(root,device):
    from . import perturbation_history
    weight,meta = files(root)
    if weight.exists() or meta.exists():
        raise FileExistsError("Preserve the registered simulation")
    data,centers,records,support = prepare(root,device)
    print("Training support",support,flush=True)
    state,traces = {},{}
    for mode in MODES:
        state[mode],traces[mode] = [],[]
        for seed in SEEDS:
            params,v = fit(mode,seed,data,centers)
            print(mode,seed,v,flush=True)
            state[mode].append(params)
            traces[mode].append(v)
    with TemporaryDirectory(dir=weight.parent) as tmp:
        part = Path(tmp)/weight.name
        torch.save(state,part)
        part.rename(weight)
    save(meta,dict(weights=sha256(weight),sources=sources(root),support=dict(support),
                   history=sha256(Path(perturbation_history.__file__)),samples=records,steps=STEPS,
                   seeds=SEEDS,training=traces,scope="Counterfactual training on FY-only backgrounds."))


def load(root):
    weight,meta = files(root)
    info = read(meta)
    if info["weights"]!=sha256(weight) or info["sources"]!=sources(root):
        raise ValueError("Different simulation or training identity")
    result = {}
    for mode,group in torch.load(weight,map_location="cpu",weights_only=True).items():
        result[mode] = []
        for state in group:
            net = old.Perturbation()
            net.load_state_dict(state,strict=True)
            result[mode].append(net.eval())
    return result


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.device=="cuda":
        torch.cuda.set_per_process_memory_fraction(.22)
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
    train(args.root,args.device)
