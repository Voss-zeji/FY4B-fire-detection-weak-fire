"""A 2 km detector with a differentiable C13 super-resolution path and a fixed native prior."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from module1 import fire_ranking, shortlist
from module1.rule import parent_to_child
from . import task_sr


ARMS = ("parent","cubic","frozen","detached","joint","no_aux","no_weak","no_location")
LEARNED = ("detached","joint","no_aux","no_weak","no_location")
SEED = 17
EPOCHS = 12
MIX = (0.,.25,.5,1.)


class Detector(nn.Module):
    """Every ablation has the same input widths, initialization and detector."""
    def __init__(self):
        super().__init__()
        self.center = nn.Sequential(nn.Conv2d(21,16,1),nn.SiLU())
        self.context = nn.Sequential(nn.Conv2d(16,12,3,padding=1),nn.SiLU())
        self.logit = nn.Sequential(nn.Conv2d(28,12,1),nn.SiLU(),nn.Conv2d(12,1,1))

    def forward(self,batch,temperature):
        valid = batch["valid"]
        # Invalid cells neither seed anomalies nor contribute to adjacent convolutions.
        fine = torch.where(valid,temperature,batch["parent"])
        extra = torch.cat(((batch["parent"]-fine)/1.5,(batch["heat"]-fine)/5.),1)
        z = torch.cat((batch["static"],torch.tanh(extra)),1)
        features = self.center(z)*valid
        offset = self.logit(torch.cat((features,self.context(features)),1))
        return 1.5*torch.tanh(offset/1.5)*valid


def observed(heat,band,valid,temporal,edge,phase,device):
    """No catalog or budget input. All contrasts retain the native halo."""
    if phase not in ("day","night") or temporal.shape!=(8,*valid.shape):
        raise ValueError("Invalid phase or lag grid")
    t13 = parent_to_child(band.temperature)
    support = np.isfinite(band.radiance) & (band.radiance>=0) & np.isfinite(band.temperature)
    if (not np.isfinite(heat[valid]).all() or not parent_to_child(support)[valid].all()
            or not np.isfinite(band.lut).all() or not np.isfinite(band.scale) or band.scale==0):
        raise ValueError("Invalid native calibration or missing input")
    past,seen = np.split(temporal,2)
    if not np.isin(seen,(0,1)).all() or not np.isfinite(past[seen>0]).all():
        raise ValueError("Invalid history")
    past = np.where(seen>0,past*8.,0.)
    w = seen*np.array([1.,.65,.4,.25])[:,None,None]
    history = (w*past).sum(0)/np.maximum(.25,w.sum(0))
    siblings,near,middle,wide = fire_ranking.contrasts(heat,valid)
    static = np.stack([np.full(valid.shape,phase=="night"),valid,edge,
                       (heat-295.)/20.,(t13-285.)/20.,siblings/4,near/4,middle/4,wide/5,
                       history/4,np.where(w.sum(0)>0,(middle-history)/4,0),*(past/4),*seen])
    def tensor(x):
        return torch.as_tensor(x,device=device,dtype=torch.float32)
    return dict(static=tensor(np.where(valid,np.clip(static,-4,4),0.)),valid=tensor(valid[None]).bool(),
                heat=tensor(np.where(valid,heat,0.)[None]),parent=tensor(np.where(valid,t13,0.)[None]),
                raw=tensor(np.where(support,band.radiance,0.)[None]),ok=tensor(support[None]).bool(),
                scale=tensor(float(band.scale)),offset=tensor(float(band.offset)),lut=tensor(band.lut))


def stack(examples):
    return {key:torch.stack([row[key] for row in examples]) for key in examples[0]}


def prior(b):
    """The native skip connects the same score to training, assessment and inference."""
    s = np.zeros_like(b.domain,dtype=np.float32)
    v = np.clip(b.base,1e-6,1-1e-6)
    s.flat[b.ids] = np.log(v)-np.log1p(-v)
    return s


def supervised(x,b,a):
    pool = np.zeros_like(b.domain)
    pool.flat[b.ids[b.pool]] = True
    if np.any(a["positive"] & a["background"] & pool):
        raise ValueError("Ambiguous supervision")
    def plane(z):
        return torch.as_tensor(z[None],device=x["raw"].device)
    return dict(x,pool=plane(pool),skip=plane(prior(b)),truth=plane(a["positive"] & pool),
                weak=plane(a["positive"] & a["weak"] & pool),bg=plane(a["background"] & pool))


def project(raw,parent):
    """Apply the locked 2x2 radiance constraint without detaching the SR graph."""
    return torch.stack([task_sr.project(y[0],p[0]) for y,p in zip(raw,parent,strict=True)])[:,None]


def to_bt(value,batch):
    return torch.stack([task_sr.temperature(y,k,b,lut) for y,k,b,lut in
                        zip(value,batch["scale"],batch["offset"],batch["lut"],strict=True)])


def super_resolve(net,batch,coarse=False):
    raw,ok = batch["raw"],batch["ok"]
    if coarse:
        raw,ok = F.avg_pool2d(raw,2),F.avg_pool2d(ok.float(),2)==1
    # FP32 for every arm. The same full 80x80 LR halo is used in training and replay.
    output = net((raw-net.lower)/net.span,ok)*net.span+net.lower
    return project(output,raw)


def background(method,net,batch):
    raw = batch["raw"]
    if method=="parent":
        return batch["parent"],None
    if method=="cubic":
        # Only interpolate positions with a complete interpolation footprint.
        value = F.interpolate(raw,scale_factor=2,mode="bicubic",align_corners=False)
        value = project(value,raw)
    else:
        value = super_resolve(net,batch)
    local = F.max_pool2d((~batch["ok"]).float(),5,stride=1,padding=2)==0
    good = F.interpolate(local.float(),scale_factor=2,mode="nearest").bool()
    value = torch.where(good,value,F.interpolate(raw,scale_factor=2,mode="nearest"))
    return to_bt(value,batch),value


def auxiliary(net,batch):
    pred = super_resolve(net,batch,coarse=True)
    valid = F.avg_pool2d(batch["ok"].float(),2)==1
    mask = F.interpolate(valid.float(),scale_factor=2,mode="nearest").bool()
    mask = mask[:,:,8:-8,8:-8]
    err = (pred-batch["raw"])[:,:,8:-8,8:-8][mask]
    return err.abs().mean()/.08,err.square().mean().sqrt()


def objective(offset,batch,method):
    """Train final logits, with catalog-negative and adjacent-location terms kept separate."""
    score = batch["skip"]+offset
    pos,neg = batch["truth"],batch["bg"]
    night = batch["static"][:,0:1]>.5
    boost = 1. if method=="no_weak" else 2.
    weight = 1.+(boost-1.)*(night & batch["weak"]).float()
    # Average within each core first to avoid domination by large fire clusters.
    def pooled(value,mask):
        weights = mask.float().flatten(1)
        count = weights.sum(1)
        mean = (value.flatten(1)*weights).sum(1)/count.clamp_min(1.)
        return mean.sum()/(count>0).sum().clamp_min(1)
    detection = pooled(F.softplus(-score),pos*weight)+pooled(F.softplus(score),neg)
    # Unlabelled immediate neighbours can compete for exact location but are not background.
    competitors = batch["pool"] & ~pos
    best = F.max_pool2d(torch.where(competitors,score,-100.),3,1,1)
    location = pooled(F.softplus(best-score+.35),(pos & (best > -90.))*weight)
    task = detection + (0. if method=="no_location" else .6)*location
    return task+.015*pooled(offset.square(),batch["pool"]),detection,location


def ranked(b,offset,gain):
    ids = b.ids[b.pool]
    if gain==0:
        return b.base[b.pool]
    if offset.shape!=b.domain.shape or not np.isfinite(offset.flat[ids]).all():
        raise ValueError("Invalid detection field")
    return prior(b).flat[ids]+gain*offset.flat[ids]


def select(b,offset,gain):
    values = ranked(b,offset,gain)
    ids = b.ids[b.pool]
    flag = shortlist.top(ids,values,b.k,b.domain)
    scores = np.full(b.domain.shape,-np.inf)
    scores.flat[ids] = values
    return flag,scores,len(ids)
