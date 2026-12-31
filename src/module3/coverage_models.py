"""Full-frame and center-patch models for FY-only simulated innovations."""
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from module1.viirs_clear_support import sha256
from . import coverage_data as data, perturbation_model as sim, thermal_injection as thermal, inputs


NAMES = ("Radiance excess","Local contrast","Logistic","Boosted trees","Pixel MLP",
         "Spatial CNN","Lag CNN","Pair ranking","Dilated context","Guided C13",
         "Nuisance training","Skip encoder","Tree extension","Spatial evidence","Persistent evidence",
         "Wide heat field","Hybrid context","Phase hybrid")
SEEDS = (19,43,71)
BATCH = thermal.BATCH
LIMIT = 1200
BASE = 800
CHECK = 50
MINIMUM = 400
PATIENCE = 4
EPS = .001
TREE_LIMIT = {4:240,13:600}


def runtime(device):
    torch.set_num_threads(1)
    if device=="cuda":
        torch.cuda.set_per_process_memory_fraction(.26)
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.deterministic = True


def stack(rows,spec,kind,device):
    fields = []
    for c,a,ctx in rows:
        x = thermal.observed(a,ctx,c["phase"])
        if kind!="parent":
            planes = sim.backgrounds(a,inputs.restore(a,"c13_"),spec)
            x[1] = torch.from_numpy(np.where(a["eligible"],planes[kind],290.).astype("f4"))
        fields.append(x)
    return torch.stack(fields).to(device)


def features(x):
    t,b,low,split,v = (x[:,i:i+1] for i in range(5))
    color = t-b
    def ring(f,size):
        return F.avg_pool2d(f,size,1,size//2)*size**2-9*F.avg_pool2d(f,3,1,1)
    n = ring(v,11).round().clamp_min(0.)
    def residual(y):
        mu = ring(y*v,11)/n.clamp_min(1.)
        return torch.where(n>=8,y-mu,0.)
    delta = residual(color)
    # Signed hot-component proxy uses exactly the same window and units across all learned arms.
    def radiance(u):
        return torch.reciprocal(torch.expm1((14387.77/3.75)/u.clamp(150.,650.)))
    ambient = radiance(t-delta)
    proxy = (radiance(t)-ambient)/(.00274-ambient).clamp_min(1.e-6)*1.e6
    spatial = [(t-295.)/15.,(b-285.)/20.,color/6.,(low-b)/5.,b-split,
               v,x[:,5:8],x[:,8:12]*4.,delta/3.,residual(t)/3.,torch.asinh(proxy/40.),n/112.]
    for size in (3,7):
        spatial.extend((thermal.local(t,v,size)/3.,thermal.local(color,v,size)/3.))
    lag,seen = x[:,12:16],x[:,16:20]
    count = seen.sum(1,keepdim=True)
    mean = (lag*seen).sum(1,keepdim=True)/count.clamp_min(1.)
    onset = torch.where(count>0,residual(t)-mean,0.)
    dynamic = [lag/3.,seen,mean/3.,onset/3.,torch.minimum(mean,residual(t))/3.]
    z = torch.cat(spatial+dynamic,dim=1).clamp(-6.,6.)*v
    if z.shape[1]!=32:
        raise ValueError("Unexpected spectral design")
    return z


def physical(z,index):
    if index==1:
        return z[:,15]
    if index==2:
        # Multi-scale signed temperature response, attenuated near low-support edges.
        return (.5*z[:,15]+.25*z[:,18]+.25*z[:,20])*(.5+.5*z[:,16])
    if index in (14,15,16):
        v = z[:,5:6]
        q = z[:,15:16]
        peak = F.relu(q-.65).clamp_max(3.)
        if index in (15,16):
            lag = F.relu(z[:,21:25]-.35).clamp_max(2.)
            history = (lag*z[:,25:29]).sum(1,keepdim=True)/z[:,25:29].sum(1,keepdim=True).clamp_min(1.)
            peak = peak+.8*history
        def cluster(k):
            support = F.avg_pool2d(v,k,1,k//2)
            return F.avg_pool2d(peak*v,k,1,k//2)/support.clamp_min(.25)
        if index==16:
            score = .55*q+torch.log1p(5.*cluster(5))+.7*torch.log1p(6.*cluster(11))+.45*torch.log1p(7.*cluster(21))
        else:
            score = q+.8*torch.log1p(5.*cluster(5))+.6*torch.log1p(6.*cluster(11))
        return score[:,0]
    raise ValueError(index)


class Head(nn.Module):
    def __init__(self,index):
        super().__init__()
        self.index = index
        width = 21 if index<=6 else 32
        if index==3:
            self.logit = nn.Conv2d(width,1,1)
        else:
            self.encoder = nn.Sequential(nn.Conv2d(width,24,1),nn.SiLU(),nn.Conv2d(24,16,1),nn.SiLU())
            if index>=6:
                self.local = nn.Conv2d(16,12,3,padding=1)
            if index>=9:
                self.wide = nn.Conv2d(16,12,3,padding=3,dilation=3)
            if index==12:
                self.coarse = nn.Sequential(nn.AvgPool2d(2),nn.Conv2d(16,12,3,padding=1),nn.SiLU())
            outputs = 16+12*int(index>=6)+12*int(index>=9)+12*int(index==12)
            self.logit = nn.Sequential(nn.Conv2d(outputs,16,1),nn.SiLU(),nn.Conv2d(16,1,1))

    def forward(self,x):
        if self.index<=6:
            x = x[:,:21]
        if self.index==3:
            return self.logit(x)[:,0]
        c = self.encoder(x)*x[:,5:6]
        pieces = [c]
        if self.index>=6:
            pieces.append(F.silu(self.local(c)))
        if self.index>=9:
            pieces.append(F.silu(self.wide(c)))
        if self.index==12:
            pieces.append(F.interpolate(self.coarse(c),size=c.shape[-2:],mode="nearest"))
        return self.logit(torch.cat(pieces,1))[:,0]


def perturb(bank,points,gen,index):
    # Same sampling, radiometry and nuisance draws across arms for every seed and step.
    ids = torch.randint(len(points),(BATCH,),device=bank.device,generator=gen)
    which = points[ids]
    origins = which[:,1:]-torch.randint(8,16,(BATCH,2),device=bank.device,generator=gen)
    origins = origins//2*2
    axis = torch.arange(thermal.SIDE,device=bank.device)
    y = origins[:,0,None,None]+axis[None,:,None]
    x = origins[:,1,None,None]+axis[None,None,:]
    samples = bank.permute(0,2,3,1)[which[:,0,None,None],y,x].permute(0,3,1,2).contiguous()
    loc = which[:,1:]-origins
    band = 26 if index>=10 else 25
    samples[:,1] = samples[:,band]
    samples[:,25:27] = samples[:,1:2].clone()
    a,b = sim.simulate(samples,loc,gen,nuisance=index>=11)
    both = features(torch.cat([a,b]))
    if index<=5:
        xx = both[torch.arange(2*BATCH,device=bank.device),:,loc[:,0].repeat(2),loc[:,1].repeat(2)]
        return xx[:,:,None,None].contiguous(),ids,None
    # Even aligned crops preserve pooling parity between training and whole-image inference.
    center = loc//2*2
    offsets = torch.arange(-4,6,device=bank.device)
    y = center[:,0,None,None]+offsets[None,:,None]
    x = center[:,1,None,None]+offsets[None,None,:]
    result = both.permute(0,2,3,1)[torch.arange(2*BATCH,device=bank.device)[:,None,None],
                                    y.repeat(2,1,1),x.repeat(2,1,1)]
    return result.permute(0,3,1,2).contiguous(),ids,loc-center+4


def criterion(net,batch,loc,rank):
    v = net(batch)
    a,b = v.chunk(2)
    if loc is None:
        a,b = a[:,0,0],b[:,0,0]
    else:
        ix = (torch.arange(len(loc),device=batch.device),loc[:,0],loc[:,1])
        a,b = a[ix],b[ix]
    loss = F.softplus(a)+F.softplus(-b)
    if rank:
        loss = loss+.5*F.softplus(.5+a-b)
    return loss.mean()


def save_model(model,prefix):
    file = Path(str(prefix)+".pt")
    with file.open("xb") as f:
        torch.save(model,f)
    return dict(file=file.name,sha256=sha256(file))


def duration(start,device):
    if device=="cuda":
        torch.cuda.synchronize()
    return round(time.perf_counter()-start,3)


def train(index,seed,banks,device,prefix,*,smoke=False):
    start = time.perf_counter()
    (bank,points,names),(early,hold,_) = banks
    gen = torch.Generator(device=device).manual_seed(seed)
    vg = torch.Generator(device=device).manual_seed(917)
    # An identical, fixed panel of 1,600 paired synthetic interventions for early stopping.
    held = [perturb(early,hold,vg,4 if index in TREE_LIMIT else index) for _ in range(2 if smoke else 40)]
    torch.manual_seed(seed)
    curve = []
    seen = torch.zeros(len(points),dtype=torch.bool,device=device)
    if index in TREE_LIMIT:
        return trees(seed,banks,held,gen,seen,device,prefix,start,smoke,TREE_LIMIT[index])
    net = Head(index).to(device)
    opt = torch.optim.AdamW(net.parameters(),lr=.01 if index==3 else .002,weight_decay=.01)
    best_step,stale,best,checkpoint = 0,0,float("inf"),None
    losses = []
    steps = 2 if smoke else BASE
    reason = "budget"
    for step in range(1,(2 if smoke else LIMIT)+1):
        block,ids,loc = perturb(bank,points,gen,index)
        seen[ids] = True
        loss = criterion(net,block,loc,index>=8)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        losses.append(loss.detach())
        if step%CHECK and step!=steps:
            continue
        net.eval()
        with torch.inference_mode():
            val = torch.stack([criterion(net,x,l,index>=8) for x,_,l in held]).mean().item()
        net.train()
        curve.append(dict(step=step,loss=float(torch.stack(losses).mean()),val_loss=val))
        losses = []
        if val<best-EPS:
            best,stale,best_step = val,0,step
            checkpoint = {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
        else:
            stale += 1
        if step>=MINIMUM and stale>=PATIENCE:
            reason = "plateau"
            break
        if step==steps:
            if steps==BASE and (curve[-5]["val_loss"]-best)>.003:
                steps = LIMIT
                reason = "extended"
            else:
                break
    result = dict(seed=seed,steps=step,best_step=best_step,stop=reason,curve=curve,
                  seconds=duration(start,device),**sampling(seen,points,names,step))
    if not smoke:
        result.update(save_model(checkpoint,prefix))
    net.load_state_dict(checkpoint)
    return net.eval(),result


def sampling(seen,points,names,step):
    return dict(pairs=step*BATCH,available=int(len(points)),unique_centers=int(seen.sum()),
                used_windows=int(torch.unique(points[seen,0]).numel()),windows=len(names))


def trees(seed,banks,held,gen,seen,device,prefix,start,smoke,limit):
    from sklearn.ensemble import HistGradientBoostingClassifier
    import joblib
    bank,points,names = banks[0]
    def flatten(batch):
        return torch.cat(batch)[:,:21,0,0].cpu().numpy()
    valid = flatten([v[0] for v in held])
    blocks = []
    for _ in range(3 if smoke else BASE):
        block,ids,_ = perturb(bank,points,gen,4)
        seen[ids] = True
        blocks.append(block)
    train_x = flatten(blocks)
    def target(x):
        return np.tile(np.repeat([0,1],BATCH),len(x)//(2*BATCH))
    y,vy = target(train_x),target(valid)
    tree = HistGradientBoostingClassifier(learning_rate=.07,max_leaf_nodes=15,l2_regularization=3.,
                min_samples_leaf=40,early_stopping=False,warm_start=True,random_state=seed)
    curve = []
    best,best_step,stale = np.inf,0,0
    import copy
    for j in ([2] if smoke else range(20,limit+1,20)):
        tree.set_params(max_iter=j).fit(train_x,y)
        def error(x,y):
            z = tree.decision_function(x)
            return float(2*np.logaddexp(0.,(1-2*y)*z).mean())
        value = error(valid,vy)
        curve.append(dict(step=j,loss=error(train_x,y),val_loss=value))
        if value<best-EPS:
            best,best_step,stale,checkpoint = value,j,0,copy.deepcopy(tree)
        else:
            stale += 1
        if j>=100 and stale>=4:
            break
    row = dict(seed=seed,steps=j,best_step=best_step,stop="plateau" if stale>=4 else "budget",curve=curve,
               seconds=duration(start,device),**sampling(seen,points,names,len(blocks)))
    if not smoke:
        file = Path(str(prefix)+".joblib")
        with file.open("xb") as f:
            joblib.dump(checkpoint,f,compress=3)
        row.update(file=file.name,sha256=sha256(file))
    return checkpoint,row


@torch.inference_mode()
def score(index,net,z):
    if index==18:
        learned = net(z)
        field = physical(z,16)+.40*torch.tanh(learned/1.5)
        value = torch.where(z[:,7]>0,learned,field).cpu().numpy()
    elif index<=2 or index in (14,15,16):
        value = physical(z,index).cpu().numpy()
    elif index in TREE_LIMIT:
        v = z[:,:21].permute(0,2,3,1).reshape(-1,21).cpu().numpy()
        value = net.decision_function(v).reshape(len(z),*z.shape[-2:])
    else:
        value = net(z).cpu().numpy()
    return value.astype("f8")


def load(index,meta,root,device):
    file = data.storage(root)/meta["file"]
    if sha256(file)!=meta["sha256"]:
        raise ValueError("Different model state")
    if index in TREE_LIMIT:
        import joblib
        return joblib.load(file)
    obj = Head(12 if index==18 else index).to(device)
    obj.load_state_dict(torch.load(file,map_location=device,weights_only=True))
    return obj.eval()
