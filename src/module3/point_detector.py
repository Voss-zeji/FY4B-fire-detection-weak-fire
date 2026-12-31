"""Full-grid weak-fire centers and a trainable, radiance-conserving thermal background."""

import argparse
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from module1.native_validation import save
from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import guided_background, inputs, joint, task_sr, weak_target


MODES = ("single","context","focal","point","image","joint")
SEEDS = (17,41)
STEPS = 400
SIDE = 40
BATCH = 8


def fields(temperature,band,valid,temporal,edge,phase,device):
    # The same observed halo is used before all budget and label operations.
    x = joint.observed(temperature,band,valid,temporal,edge,phase,device)
    parent = np.repeat(np.repeat(band.temperature,2,axis=0),2,axis=1)
    offset = weak_target.residuals(temperature,parent,valid,edge,False)
    # NaN * 0 propagates into neighboring convolutions. Mask before any patch is sampled.
    offset[~valid] = 0.
    if not np.isfinite(offset).all():
        raise ValueError("Invalid thermal anomaly at a supported cell")
    x["excess"] = torch.as_tensor(np.moveaxis(np.clip(offset,-5,5),2,0).copy(),
                                  dtype=torch.float32,device=device)
    return x


def prepare(a,phase,device):
    return fields(a["temperature"],inputs.restore(a,"c13_"),a["eligible"],a["temporal"],a["edge"],phase,device)


def up(x):
    return F.interpolate(x,scale_factor=2,mode="nearest")


def conserve(pred,raw):
    """Vectorized equivalent of task_sr.project with a shared scale within every footprint."""
    diff = pred-up(F.avg_pool2d(pred,2))
    scale = raw.clamp(0,task_sr.DETAIL_LIMIT)/F.max_pool2d(diff.abs(),2).clamp_min(1.e-7)
    return up(raw)+diff*up(scale.clamp_max(1.))


def inverse_lut(value,x):
    scale = x["scale"][:,None,None,None]
    dn = ((value-x["offset"][:,None,None,None])/scale).clamp(0,x["lut"].shape[1]-1)
    index = dn.floor().long().clamp_max(x["lut"].shape[1]-2)
    def gather(j):
        return torch.gather(x["lut"],1,j.flatten(1)).reshape_as(value)
    return torch.lerp(gather(index),gather(index+1),dn-index)


class ThermalDetail(nn.Module):
    """The SR residual sees measured C13 and past C07 texture, never the current hot target."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(4,12,3,padding=1),nn.SiLU(),
                                 nn.Conv2d(12,12,3,padding=1),nn.SiLU(),nn.Conv2d(12,1,1))

    def forward(self,x,*,coarse=False,learn=True):
        raw,ok = x["raw"],x["ok"]
        texture = x["static"][:,9:10].clamp(-1.,1.)
        if coarse:
            raw,ok = F.avg_pool2d(raw,2),F.avg_pool2d(ok.float(),2)==1
            texture = F.avg_pool2d(texture,2)
        valid = up(F.max_pool2d((~ok).float(),5,1,2))==0
        base = up(raw)
        cubic = F.interpolate(raw,scale_factor=2,mode="bicubic",align_corners=False)
        if learn:
            local = F.avg_pool2d(base,5,1,2,count_include_pad=False)
            features = torch.cat(((cubic-base)/.2,(base-local)/.4,texture,
                                  texture-up(F.avg_pool2d(texture,2))),1)
            cubic = cubic+.20*torch.tanh(self.net(features.clamp(-4.,4.)*valid))
        return torch.where(valid,conserve(cubic,raw),base),valid


class PointNet(nn.Module):
    """Keep the native center and learn adjacent responses at two receptive-field scales."""
    def __init__(self):
        super().__init__()
        self.center = nn.Sequential(nn.Conv2d(28,24,1),nn.SiLU(),nn.Conv2d(24,16,1),nn.SiLU())
        self.small = nn.Conv2d(16,12,3,padding=1)
        self.wide = nn.Conv2d(16,12,3,padding=3,dilation=3)
        self.out = nn.Sequential(nn.Conv2d(40,20,1),nn.SiLU(),nn.Conv2d(20,2,1))
        self.sr = ThermalDetail()

    def forward(self,x,mode,background=None):
        bg = x["parent"]
        if isinstance(background,torch.Tensor):
            bg = background
        elif background!="parent":
            learned = background!="cubic" and mode in ("image","joint")
            rad,_ = self.sr(x,learn=learned)
            bg = inverse_lut(rad.detach() if mode=="image" else rad,x)
        valid = x["valid"]
        static = x["static"]
        if mode=="single":
            static = torch.cat((static[:,:9],torch.zeros_like(static[:,9:])),1)
        # Subtract an annulus of valid observations, excluding the center 3 x 3.
        color = (x["heat"]-bg)*valid
        def ring(t):
            return F.avg_pool2d(t,11,1,5)*121-F.avg_pool2d(t,3,1,1)*9
        count = ring(valid.float()).round().clamp_min(0.)
        delta = torch.where(count>=8,color-ring(color)/count.clamp_min(1.),0.)
        z = torch.cat((static,x["excess"],color/5.,delta/3.,(x["parent"]-bg)/1.5,count/112.),1)
        center = self.center(z.clamp(-5.,5.)*valid)*valid
        features = torch.cat((center,F.silu(self.small(center)),F.silu(self.wide(center))),1)
        return self.out(features)


def loss(model,batch,mode):
    logits = model(batch,mode)
    exact,near = logits[:,0:1],logits[:,1:2]
    pos,bg = batch["positive"],batch["negative"]
    def average(value,mask):
        return (value*mask).sum()/mask.sum().clamp_min(1)
    def penalty(s):
        return F.softplus(-s)*(1. if mode in ("single","context") else torch.sigmoid(-s).square())
    cls = average(penalty(exact),pos)+average(penalty(-exact),bg)
    if mode in ("point","image","joint"):
        # An auxiliary head learns a soft neighborhood. Adjacent unknowns are not exact negatives.
        support = batch["domain"]
        soft = F.max_pool2d(pos.float(),3,1,1)*.5+pos.float()*.5
        mask = ((soft>0)&support&~batch["strong"])
        aux = F.binary_cross_entropy_with_logits(near,soft,reduction="none")
        cls = cls+.3*(average(aux,mask)+average(aux,bg))
        # The largest verified background responses in the current patch compete with true centers.
        hardest = exact.masked_fill(~bg,-30).flatten(1).topk(12).values.mean(1)
        use = pos & (bg.sum((2,3),keepdim=True)>=12)
        cls = cls+.20*average(F.softplus(hardest[:,None,None,None]+.5-exact),use)
    rec = cls.new_zeros(())
    if mode in ("joint","image"):
        pred,ok = model.sr(batch,coarse=True)
        residual = (pred-batch["raw"])[:,:,4:-4,4:-4]
        rec = average(residual.abs(),ok[:,:,4:-4,4:-4])
    return cls,rec


def examples(root,refs,device):
    from . import point_inputs

    groups = Counter()
    patches = []
    sources = []
    for year,stream in ((2024,inputs.roster(root,refs,"season")),(2026,point_inputs.roster(root,refs,train_only=True))):
        for c,a in stream:
            if c["stage"]!="train":
                continue
            phase = c["phase"]
            groups[year,phase] += 1
            domain = a["native"]
            pos = domain & a["positive"] & a["weak"]
            bg = domain & a["background"]
            if (bg & a["positive"]).any():
                raise ValueError("Contradictory calibration masks")
            sources.append(dict(window=c["name"],scan=c["scan_utc"],phase=phase,weak=int(pos.sum()),
                                background=int(bg.sum()),strong_excluded=int((domain&a["positive"]&~pos).sum())))
            if not (pos|bg).any():
                continue
            x = prepare(a,phase,device)
            for key,v in (("positive",pos),("negative",bg),("domain",domain),("strong",a["positive"]&~pos)):
                x[key] = torch.as_tensor(v[None],device=device)
            patches.append((x,np.argwhere(pos),np.argwhere(pos|bg)))
    if groups!={(2024,"day"):24,(2024,"night"):24,(2026,"day"):15,(2026,"night"):21}:
        raise ValueError("Expected only the 84 registered training cores")
    return patches,sources


def batch_at(patches,rich,rng):
    items = []
    for i in range(BATCH):
        x,p,valid = (rich if i%2 else patches)[rng.integers(len(rich) if i%2 else len(patches))]
        points = p if i%2 else valid
        ij = points[rng.integers(len(points))]-rng.integers(9,SIDE-9,2)
        ij = np.clip(ij,0,np.asarray(x["heat"].shape[-2:])-SIDE)//4*4
        item = {}
        for key,value in x.items():
            if value.ndim!=3:
                item[key] = value
                continue
            s = 2 if key in ("raw","ok") else 1
            y,z = ij//s
            item[key] = value[:,y:y+SIDE//s,z:z+SIDE//s]
        items.append(item)
    batch = joint.stack(items)
    dims = [axis for axis in (2,3) if rng.random()<.5]
    if dims:
        batch = {k:t.flip(dims) if t.ndim==4 else t for k,t in batch.items()}
    for k in ("positive","negative","domain"):
        batch[k] = F.pad(batch[k][:,:,6:-6,6:-6],(6,6,6,6))
    return batch


def configure(device):
    torch.set_num_threads(1)
    if device=="cuda":
        torch.cuda.set_per_process_memory_fraction(.22)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True


def fit(patches,mode,seed,device):
    rich = [p for p in patches if len(p[1])]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = PointNet().to(device)
    opt = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
    trace = []
    for i in range(STEPS):
        batch = batch_at(patches,rich,rng)
        cls,rec = loss(model,batch,mode)
        opt.zero_grad(set_to_none=True)
        grad = None
        if i==0 and mode in ("image","joint"):
            g = torch.autograd.grad(cls,model.sr.net[-1].weight,retain_graph=True,allow_unused=True)[0]
            grad = 0. if g is None else float(g.norm().detach())
        (cls+.25*rec/.08).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        if i in (0,STEPS//2,STEPS-1):
            trace.append(dict(step=i+1,classification=float(cls.detach()),reconstruction=float(rec.detach()),
                              detection_to_sr=grad))
    return model.cpu().state_dict(),trace


def files(root):
    out = root.parent/"module3"
    return out/"data/point_models.pt",out/"point_fit.json"


def identity():
    return {p.name:sha256(p) for p in (Path(__file__),Path(joint.__file__),Path(task_sr.__file__),
                                      Path(weak_target.__file__),Path(guided_background.__file__))}


def train(root,refs,device,*,output=None):
    dest,meta = files(root)
    if output is not None:
        dest,meta = output/dest.name,output/meta.name
    if dest.exists() or meta.exists():
        raise FileExistsError("Preserve registered fits")
    patches,sources = examples(root,refs,device)
    models,diagnostics = {},{}
    for mode in MODES:
        models[mode],diagnostics[mode] = [],[]
        for seed in SEEDS:
            state,trace = fit(patches,mode,seed,device)
            print(mode,seed,trace[0],trace[-1],flush=True)
            models[mode].append(state)
            diagnostics[mode].append(trace)
    if not all(t[0]["detection_to_sr"]>0 for t in diagnostics["joint"]):
        raise ValueError("Disconnected detection objective")
    with TemporaryDirectory(dir=dest.parent) as tmp:
        f = Path(tmp)/dest.name
        torch.save(models,f)
        f.rename(dest)
    save(meta,dict(inputs=identity(),weights=sha256(dest),samples=sources,diagnostics=diagnostics,
                   steps=STEPS,seeds=SEEDS,device=device,torch=str(torch.__version__)))


def load(root,device="cpu"):
    file,meta = files(root)
    fit = read(meta)
    if (fit["inputs"]!=identity() or fit["weights"]!=sha256(file) or fit["seeds"]!=list(SEEDS)):
        raise ValueError("Point weights or implementation changed")
    models = {}
    for name,group in torch.load(file,map_location="cpu",weights_only=True).items():
        models[name] = []
        for state in group:
            model = PointNet()
            model.load_state_dict(state,strict=True)
            models[name].append(model.to(device).eval())
    return models


@torch.inference_mode()
def predict(models,x,guide_bt=None):
    planes = {}
    for mode,networks in models.items():
        options = [(mode,None)]
        if mode=="joint":
            options.extend([("joint_parent","parent"),("joint_cubic","cubic")])
            if guide_bt is not None:
                options.append(("joint_guide",guide_bt))
        for label,bg in options:
            z = torch.stack([net(x,mode,bg) for net in networks]).mean(0)
            score = z[:,0]+(.15*z[:,1] if mode in ("point","image","joint") else 0.)
            planes[label] = score.cpu().numpy()
    return planes


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root","refs"):
        cli.add_argument("--"+key,type=Path,required=True)
    cli.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    args = cli.parse_args()
    configure(args.device)
    train(**vars(args))
