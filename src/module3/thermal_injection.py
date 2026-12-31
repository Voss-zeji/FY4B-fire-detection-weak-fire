"""Learn imposed thermal perturbations from FY measurements without orbit or FHS supervision."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from module1.native_validation import save
from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import (fhs_context, fhs_counts, fhs_pairing as pair, fhs_ranking as ranking, fusion,
               inputs, protocol, report, weak_target)


SEEDS = (19,43)
STEPS = 500
SIDE,BATCH = 24,40
MODES = ("snapshot","sequence")
ARMS = ("injection","snapshot","intensive","unmixed")
OBSERVED = ("temperature","c13_temperature","eligible","edge","temporal")


def observed(a,context,phase):
    valid = a["eligible"]
    temp = a["temperature"]
    parent = np.repeat(np.repeat(a["c13_temperature"],2,0),2,1)
    if not np.isfinite(temp[valid]).all() or not np.isfinite(parent[valid]).all():
        raise ValueError("Missing supported temperature")
    def expanded(k):
        return np.repeat(np.repeat(context[k],2,0),2,1)
    def layer(x,fill=0.):
        return np.where(valid & np.isfinite(x),x,fill)
    optical = context["optical"]
    lag,seen = np.split(a["temporal"],2)
    if not np.isin(seen,(0,1)).all() or not np.isfinite(lag[seen>0]).all():
        raise ValueError("Invalid history")
    x = np.stack([layer(temp,290.),layer(parent,290.),layer(expanded("t08"),layer(parent,290.)),
                  layer(expanded("t14"),layer(parent,290.)),valid,a["edge"],np.full_like(temp,phase=="day"),
                  layer(np.isfinite(expanded("t08")) & np.isfinite(expanded("t14"))),*(layer(x) for x in optical),
                  *(np.where(seen>0,lag,0.)*8.),*seen])
    return torch.from_numpy(x.astype("f4"))


def planck(t,wave):
    return torch.reciprocal(torch.expm1((14387.77/wave)/t))


def mixed(t,fraction,hot,wave):
    ambient = planck(t,wave)
    radiance = torch.lerp(ambient,planck(hot,wave),fraction)
    new = (14387.77/wave)/torch.log1p(radiance.reciprocal())
    return torch.where(fraction>0,torch.maximum(new,t),t)


def inject(x,centers,rng):
    """Point spread integrates to one; heating power is a simulation setting, not retrieved FRP."""
    n,_,h,w = x.shape
    def uniform(lo,hi,shape=(1,1,1)):
        return torch.empty((n,*shape),device=x.device).uniform_(lo,hi,generator=rng)
    power = uniform(.5,9.99)*1.e6
    hot = uniform(550.,900.)
    center = centers.float()+uniform(-.44,.44,(2,))
    sigma = uniform(.42,.93)
    dy = torch.arange(h,device=x.device).view(1,1,h,1)-center[:,0,None,None,None]
    dx = torch.arange(w,device=x.device).view(1,1,1,w)-center[:,1,None,None,None]
    footprint = torch.exp(-.5*(dy.square()+dx.square())/sigma.square())
    footprint = footprint/footprint.sum((2,3),keepdim=True)
    fraction = power*footprint/(4.e6*5.670374419e-8*(hot.pow(4)-290.**4))
    block = F.interpolate(F.avg_pool2d(fraction,2),scale_factor=2,mode="nearest")
    result = x.clone()
    for j,(fraction0,wave) in enumerate(((fraction,3.75),(block,10.8),(block,3.75),(block,12.0))):
        result[:,j:j+1] = mixed(x[:,j:j+1],fraction0,hot,wave)
    lag = torch.arange(1,5,device=x.device)[None,:,None,None]
    profile = torch.exp(-lag*uniform(.0,1.1))
    profile = torch.where(lag<=uniform(.0,5.),profile,0.)
    result[:,12:16] += (result[:,:1]-x[:,:1])*profile*x[:,16:20]
    return torch.where(x[:,4:5].bool(),result,x)


def local(x,v,size):
    scale = size*size
    def total(y):
        return scale*F.avg_pool2d(y,size,1,size//2)-y
    count = total(v).round()
    return torch.where(count>=3,x-total(x*v)/count.clamp_min(1.),0.)


class Perturbation(nn.Module):
    """Learn the signature of injected heating separately from the unknown state of the source scene."""
    def __init__(self):
        super().__init__()
        self.center = nn.Sequential(nn.Conv2d(27,24,1),nn.SiLU(),nn.Conv2d(24,16,1),nn.SiLU())
        self.near = nn.Conv2d(16,12,3,padding=1)
        self.wide = nn.Conv2d(16,12,3,padding=2,dilation=2)
        self.decision = nn.Sequential(nn.Conv2d(40,16,1),nn.SiLU(),nn.Conv2d(16,1,1))

    def forward(self,x,sequence):
        t,l,low,split,v = x[:,:1],x[:,1:2],x[:,2:3],x[:,3:4],x[:,4:5]
        lag,seen = x[:,12:16],x[:,16:]
        if not sequence:
            lag,seen = torch.zeros_like(lag),torch.zeros_like(seen)
        features = [(t-295.)/20.,(l-285.)/20.,(t-l)/5.,(low-l)/5.,l-split,
                    v,x[:,5:8],x[:,8:12]*4.,lag/3.,seen]
        for scale in (3,7,11):
            features += [local(t,v,scale)/3.,local(t-l,v,scale)/3.]
        feature = torch.cat(features,1).clamp(-6.,6.)*v
        hidden = self.center(feature)*v
        fused = torch.cat((hidden,F.silu(self.near(hidden)),F.silu(self.wide(hidden))),1)
        return self.decision(fused)[:,0]


def patches(root,device):
    """Whitelist the five FY arrays: never deserialize reference, budget or product masks here."""
    folder = pair.folder(root)/"data/cores"
    data,centers,manifest = [],[],[]
    for c in read(folder/"season.json")["cases"]:
        if c["stage"]!="train":
            continue
        f = folder/(c["name"]+".npz")
        if sha256(f)!=c["sha256"]:
            raise ValueError("Changed training core")
        with np.load(f,allow_pickle=False) as fields:
            view = {k:fields[k] for k in OBSERVED}
        context = fhs_context.load(root,c)
        raw = observed(view,context,c["phase"])
        manifest.append(dict(name=c["name"],source=c["sha256"],scan=c["scan_utc"],
                             context=sha256(fhs_context.cache_path(root,c))))
        y,x = np.nonzero(view["eligible"])
        valid = (y>=16)&(x>=16)&(y<raw.shape[1]-16)&(x<raw.shape[2]-16)
        if valid.any():
            centers.append(np.column_stack((np.full(valid.sum(),len(data)),y[valid],x[valid])))
            data.append(raw)
    if len(manifest)!=48 or not centers:
        raise ValueError("Incomplete training inventory")
    return torch.stack(data).to(device),torch.tensor(np.vstack(centers),device=device),manifest


def draw(data,centers,rng):
    selected = centers[torch.randint(len(centers),(BATCH,),generator=rng,device=data.device)]
    origins = selected[:,1:]-torch.randint(8,16,(BATCH,2),device=data.device,generator=rng)
    origins = origins//2*2
    axes = torch.arange(SIDE,device=data.device)
    y = origins[:,0,None,None]+axes[None,:,None]
    x = origins[:,1,None,None]+axes[None,None,:]
    column = data.permute(0,2,3,1)[selected[:,0,None,None],y,x]
    return column.permute(0,3,1,2).contiguous(),selected[:,1:]-origins


def fit(mode,seed,data,centers):
    torch.manual_seed(seed)
    rng = torch.Generator(device=data.device).manual_seed(seed)
    net = Perturbation().to(data.device)
    opt = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
    trace = []
    for i in range(STEPS):
        original,loc = draw(data,centers,rng)
        changed = inject(original,loc,rng)
        before,after = net(torch.cat((original,changed)),mode=="sequence").chunk(2)
        idx = (torch.arange(len(loc),device=data.device),loc[:,0],loc[:,1])
        s0,s1 = before[idx],after[idx]
        # Paired intervention ranking plus discrimination of injected vs unmodified locations.
        loss = (F.softplus(s0)+F.softplus(-s1)+.5*F.softplus(.5+s0-s1)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        if i in (0,STEPS//2,STEPS-1):
            trace.append(float(loss.detach()))
    return net.cpu().state_dict(),trace


def paths(root):
    out = pair.folder(root)
    return out/"data/injected_heat.pt",out/"fhs_injection_lock.json"


def sources(root):
    return {f.name:sha256(f) for f in (Path(__file__),Path(pair.__file__),Path(fhs_counts.__file__),
                                       Path(fhs_context.__file__),pair.path(root,"weather"))}


def train(root,device,*,output=None):
    pair.checked(root,"weather")
    weights,lock = paths(root)
    if output is not None:
        weights,lock = output/weights.name,output/lock.name
    if weights.exists() or lock.exists():
        raise FileExistsError("Keep the fitted injection branch")
    data,centers,source = patches(root,device)
    state,losses = {},{}
    for mode in MODES:
        state[mode],losses[mode] = [],[]
        for seed in SEEDS:
            params,trace = fit(mode,seed,data,centers)
            state[mode].append(params)
            losses[mode].append(trace)
            print(mode,seed,trace,flush=True)
    with TemporaryDirectory(dir=weights.parent) as tmp:
        file = Path(tmp)/weights.name
        torch.save(state,file)
        file.rename(weights)
    save(lock,dict(source=sources(root),weights=sha256(weights),primary="injection",arms=ARMS,
        usable_windows=len(data),eligible_centers=len(centers),
        steps=STEPS,seeds=SEEDS,windows=source,losses=losses,
        scope="FY images and inserted sources only in perturbation training. Fixed legacy rank prior for fusion. "
              "Historical comparisons with FHS only. No independent validation."))


class Detector:
    mode = "association_injection"
    location = None

    def __init__(self,root,arm="injection"):
        weights,lock = paths(root)
        info = read(lock)
        pair.checked(root,"weather",deployment=True)
        if (info["source"]!=sources(root) or info["weights"]!=sha256(weights) or arm not in ARMS
                or info["arms"]!=list(ARMS) or info["primary"]!="injection"):
            raise ValueError("Different synthetic intervention fit")
        self.arm = arm
        self.mode = "association_"+arm
        self.lock = sha256(lock)
        self.base = protocol.checked(root)
        self.ranker = ranking.Ranker(root)
        self.nets = {}
        for mode,states in torch.load(weights,map_location="cpu",weights_only=True).items():
            self.nets[mode] = []
            for state in states:
                net = Perturbation()
                net.load_state_dict(state,strict=True)
                self.nets[mode].append(net.eval())

    @torch.inference_mode()
    def scores(self,b,view,band,phase,context):
        if not b.k:
            return dict.fromkeys(ARMS,np.empty(0))
        anchor = self.ranker.rank(b,view["temperature"],band,pair.rank_view(view),phase)["adaptive"]
        x = observed(view,context,phase)[None]
        result = {}
        for mode,nets in self.nets.items():
            score = torch.stack([net(x,mode=="sequence")[0] for net in nets]).mean(0).numpy()
            rank = weak_target.ranks(score.flat[b.ids],b.k)
            if mode=="sequence":
                result.update(injection=.85*anchor+.15*rank,intensive=.65*anchor+.35*rank,unmixed=rank)
            else:
                result["snapshot"] = .85*anchor+.15*rank
        return result

    def select(self,raw,a,maps,domain,k,phase,win,stats):
        b = fusion.budget(maps,domain,k)
        if phase=="day" and k:
            optical = a["reflectance"]
        else:
            optical = np.full((4,*domain.shape),np.nan)
        ctx = fhs_context.thermal(raw.scan,win,(8,13,14),None)[0] if k else {}
        ctx.update(optical=optical)
        view = dict(pair.rank_view(a),temperature=raw.c07.temperature,c13_temperature=raw.c13.temperature)
        score = self.scores(b,view,raw.c13,phase,ctx)[self.arm]
        field = np.full(domain.shape,-np.inf)
        field.flat[b.ids] = score
        stats.update(association_lock=self.lock,branch=self.arm,pool=int(np.isfinite(score).sum()))
        return pair.choose(b,score),field,{}


def evaluate(root,refs):
    pair.checked(root,"weather")
    model = Detector(root)
    out = pair.folder(root)
    panels,cases = {},[]
    for cohort,size in (("season",32),("march",312)):
        groups = defaultdict(list)
        labels = read(out/"data"/("strata.json" if cohort=="march" else "weak_labels.json"))["panels"]
        for c,a in inputs.roster(root,refs,cohort):
            if c["stage"]=="train":
                continue
            b = protocol.proposal(a,a["common"],int(a["fhs"].sum()))
            ctx = fhs_context.load(root,c) if b.k else None
            view = {k:a[k] for k in OBSERVED}
            scores = model.scores(b,view,inputs.restore(a,"c13_"),c["phase"],ctx)
            flags = {name:pair.choose(b,score) for name,score in scores.items()}
            row = fhs_counts.core(c,a,flags)
            key,t = c["key"],c["scan_utc"]
            cases.append(dict(core=c["name"],panel=key,stage=c["stage"],scan_utc=t,k=b.k,
                              alerts={name:sorted(v) for name,v in row["methods"].items()}))
            groups[key,t].append(row)
        if sum(map(len,groups.values()))!=size:
            raise ValueError("Incomplete evaluation")
        for (key,t),items in groups.items():
            panels.setdefault(key,{})[t] = fhs_counts.scan(items,labels[key][t])
        print(cohort,size,"cores",flush=True)
    tables = fhs_counts.tables(panels)
    with TemporaryDirectory(dir=out/"data") as tmp:
        tmp = Path(tmp)
        stem = "fhs_injection_"
        scans = tmp/(stem+"scans.json")
        payload = dict(independent=False,lock=model.lock,panels=panels,cores=cases)
        scans.write_text(json.dumps(payload,allow_nan=False,separators=(",",":")),encoding="utf8")
        hashes = {name:report.write(tmp,stem+name,rows) for name,rows in tables.items()}
        save(tmp/(stem+"summary.json"),dict(lock=model.lock,independent=False,tables=hashes,scans=sha256(scans)))
        pair.publish(tmp,out)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root","refs"):
        cli.add_argument("--"+key,type=Path,required=True)
    cli.add_argument("--train",action="store_true")
    cli.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.train:
        if args.device=="cuda":
            torch.cuda.set_per_process_memory_fraction(.20)
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.deterministic = True
        train(args.root,args.device)
    else:
        evaluate(args.root,args.refs)
