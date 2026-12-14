"""Fixed-head, FRP-stratified 2 km detection and a causal C13 background comparison."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.ndimage import maximum_filter, uniform_filter
from scipy.special import logsumexp
import torch
from torch import nn

from module1 import fire_ranking, shortlist
from module1.native_validation import save
from module1.observations import FULL_SIZE
from module1.rule import parent_to_child
from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import dense, guided_background as guide, inputs, task_replay, task_study


BANDS = ("parent","cubic","spatial","guided","frozen","task")
MODES = ("snapshot","binary","multi")
SEEDS = (17,29,41)
GAIN = .20
STEPS = 650


def targets(c,a,labels):
    """0 verified catalog background, 1/2/3 positive power strata, -1 unresolved."""
    domain = a["native"]
    positive = domain & a["positive"]
    y,x = np.nonzero(positive)
    ids = (y+c["window"]["row"])*FULL_SIZE+x+c["window"]["col"]
    power = np.asarray([labels[str(v)]["frp_mw"] for v in ids],float)
    if not np.isfinite(power).all() or np.any(power<=0) or np.any(a["background"] & positive):
        raise ValueError("Missing FRP or conflicting training support")
    if not np.array_equal(power<10,a["weak"][y,x]):
        raise ValueError("Weak label disagrees with original reference")
    t = np.full(domain.shape,-1,dtype=np.int8)
    t[a["background"] & domain] = 0
    t[y,x] = 1+(power>=3).astype(int)+(power>=10).astype(int)
    return t


def fields(heat,valid,edge,temporal):
    if (valid.dtype!=bool or temporal.shape!=(8,*valid.shape)
            or not np.isfinite(heat[valid]).all() or not np.isin(temporal[4:],(0,1)).all()):
        raise ValueError("Invalid current image or history")
    d,z,coverage = dense.ring(heat,valid)
    sibling,near,mid,wide = fire_ranking.contrasts(heat,valid)
    peak = np.where(valid,heat,-np.inf)
    ring = np.ones((3,3),bool)
    ring[1,1] = False
    neighbour = maximum_filter(peak,footprint=ring,mode="constant",cval=-np.inf)
    gap = np.where(np.isfinite(neighbour),heat-neighbour,0.)
    static = [sibling/3,near/3,mid/4,wide/5,d/5,z/4,coverage,edge,(heat-295.)/25,gap/3]
    raw,seen = np.split(temporal,2)
    if not np.isfinite(raw[seen>0]).all():
        raise ValueError("Missing a reported lag")
    past = np.where(seen>0,raw*8.,0.)
    w = seen*np.array([1.,.65,.4,.25])[:,None,None]
    mass = w.sum(0)
    mean = (w*past).sum(0)/np.maximum(mass,.25)
    variation = np.sqrt((w*(past-mean)**2).sum(0)/np.maximum(mass,.25))
    onset = np.where(mass>0,d-mean,0.)
    support = uniform_filter((valid & (mean>1)).astype(float),3,mode="constant")
    dynamic = [mean/4,variation/3,onset/3,onset/(2+variation),np.minimum(mean,d)/4,
               (w*(past>1.)).sum(0)/2.3,mass/2.3,support,*(past/4),*seen]
    return np.stack(static,axis=-1),np.stack(dynamic,axis=-1)


def design(heat,valid,edge,temporal,band,guide_model,ids,other=None):
    """Observed fields only. All backgrounds use the same support and frozen weights."""
    parent = parent_to_child(band.temperature)
    planes = dict(parent=parent,**guide.reconstruct(band,temporal,guide_model))
    if other is not None:
        planes.update(frozen=other["projected_frozen"],task=other["task"])
    static,dynamic = fields(heat,valid,edge,temporal)
    if not np.isfinite(parent[valid]).all():
        raise ValueError("Missing parent on valid support")
    def at(x):
        return x.reshape(valid.size,-1)[ids]
    designs = {}
    for source,plane in planes.items():
        background = np.where(np.isfinite(plane),plane,parent)
        color = heat-background
        d,z,_ = dense.ring(color,valid)
        sib,local,mid,_ = fire_ranking.contrasts(color,valid)
        spectral = np.stack((color/6,d/4,z/4,sib/3,local/3,mid/4,(background-285)/20),axis=-1)
        x = np.column_stack((at(static),at(spectral),at(dynamic)))
        if not np.isfinite(x).all():
            raise ValueError("Invalid candidate input")
        designs[source] = np.clip(x,-5,5).astype("f4")
    return designs,static.shape[-1]+spectral.shape[-1]


def network(width,classes):
    return nn.Sequential(nn.Linear(width,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,classes))


def sample_indices(labels,device):
    return [torch.as_tensor(np.flatnonzero(labels==i),device=device) for i in range(4)]


def train_phase(records,labels,guide_model,device):
    xs,ys = [],[]
    for c,a,t in records:
        if c["stage"]!="train":
            raise ValueError("No calibration or development labels in optimizer")
        y = targets(c,a,labels[c["scan_utc"]])
        ids = np.flatnonzero(y>=0)
        if not len(ids):
            continue
        v,base = design(a["temperature"],a["eligible"],a["edge"],a["temporal"],
                        inputs.restore(a,"c13_"),guide_model,ids,t)
        # Fit one detector with paired exposure to parent, interpolation and spatial reconstruction.
        # Guidance and the task-tuned network are withheld from detector fitting.
        xs.append(np.stack([v[k] for k in ("parent","cubic","spatial","frozen")]))
        ys.append(y.flat[ids])
    x = torch.as_tensor(np.concatenate(xs,axis=1),device=device)
    y = np.concatenate(ys)
    buckets = sample_indices(y,device)
    if not all(len(g)>0 for g in buckets):
        raise ValueError("Every reference stratum needs training support")
    target = torch.as_tensor(y,device=device,dtype=torch.long)
    models,losses = {},{}
    for mode in MODES:
        width = base if mode=="snapshot" else x.shape[2]
        models[mode],losses[mode] = [],[]
        for seed in SEEDS:
            torch.manual_seed(seed)
            rng = torch.Generator(device=device).manual_seed(seed)
            model = network(width,2 if mode=="binary" else 4).to(device)
            opt = torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01)
            # 1/2 background and equal sampling of the three positive power strata.
            trail = []
            for i in range(STEPS):
                idx = torch.cat([g[torch.randint(len(g),(size,),generator=rng,device=device)]
                                 for g,size in zip(buckets,(384,128,128,128),strict=True)])
                bands = torch.randint(x.shape[0],idx.shape,device=device,generator=rng)
                pred = model(x[bands,idx,:width])
                label = target[idx]
                loss = nn.functional.cross_entropy(pred,(label>0).long() if mode=="binary" else label)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
                opt.step()
                if i in (0,STEPS//2,STEPS-1):
                    trail.append(float(loss.detach()))
            losses[mode].append(trail)
            models[mode].append(model.cpu().state_dict())
    support = dict(counts=[len(v) for v in buckets],width=x.shape[2],base=base,loss=losses)
    print(records[0][0]["phase"],support["counts"],support["loss"]["multi"],flush=True)
    return models,support


def folder(root):
    return root.parent/"module3"


def bindings(root,*,deployment=False):
    out = folder(root)
    names = (Path(__file__),Path(dense.__file__),Path(guide.__file__),out/"guide_fit.json")
    if not deployment:
        names += (out/"data/cores/season.json",out/"data/c13/season.json",
                  out/"data/weak_labels.json",out/"ranking_lock.json")
    return {str(p.name if p.name!="season.json" else p.parent.name+"/"+p.name):sha256(p) for p in names}


def train(root,refs,device):
    out = folder(root)
    weights = out/"data/weak_fire.pt"
    lock = out/"weak_fit.json"
    if lock.exists() or weights.exists():
        raise FileExistsError("Preserve the registered fit")
    guide_model = guide.load(root)
    previous = task_study.checked(root)
    labels = read(out/"data/weak_labels.json")
    if labels["inputs"]["season.json"]!=sha256(out/"data/cores/season.json"):
        raise ValueError("Wrong seasonal reference")
    cohorts = {"day":[],"night":[]}
    windows = []
    for c,a,_,t in task_replay.cases(root,refs,"season"):
        if previous["dates"][c["scan_utc"][:10]]!=c["stage"]:
            raise ValueError("Unexpected phase of evaluation")
        if c["stage"]=="train":
            cohorts[c["phase"]].append((c,a,t))
            windows.append(c["name"])
    state,phases = {},{}
    for phase,rows in cohorts.items():
        if len(rows)!=24:
            raise ValueError("Incomplete training set")
        state[phase],phases[phase] = train_phase(rows,labels["panels"]["season_"+phase],guide_model,device)
    with TemporaryDirectory(dir=weights.parent) as tmp:
        file = Path(tmp)/weights.name
        torch.save(state,file)
        file.rename(weights)
    save(lock,dict(inputs=bindings(root),weights=sha256(weights),phases=phases,windows=windows,
        device=device,torch=str(torch.__version__),steps=STEPS,seeds=SEEDS,
        classes=["catalog background","0<FRP<3","3<=FRP<10","FRP>=10"],gain=GAIN,
        scope="Labels from training dates only. Three seeds. Scores are not area-calibrated probabilities."))


def load(root,*,deployment=False):
    out = folder(root)
    lock = read(out/"weak_fit.json")
    file = out/"data/weak_fire.pt"
    bound = bindings(root,deployment=deployment)
    if (any(lock["inputs"].get(k)!=v for k,v in bound.items()) or lock["weights"]!=sha256(file)
            or lock["seeds"]!=list(SEEDS)):
        raise ValueError("Different spectral or temporal fit")
    states = torch.load(file,map_location="cpu",weights_only=True)
    models = {}
    for phase,spec in lock["phases"].items():
        models[phase] = {}
        for mode in MODES:
            ensemble = []
            for state in states[phase][mode]:
                model = network(spec["base"] if mode=="snapshot" else spec["width"],2 if mode=="binary" else 4)
                model.load_state_dict(state,strict=True)
                ensemble.append(model.eval())
            models[phase][mode] = ensemble
    return guide.load(root),models


@torch.inference_mode()
def estimates(designs,width,models):
    scores = {}
    for name,x in designs.items():
        for mode,ensemble in models.items():
            tensor = torch.from_numpy(x[:,:width] if mode=="snapshot" else x)
            logits = np.stack([m(tensor).numpy() for m in ensemble])
            raw = logsumexp(logits[:,:,1:],axis=2)-logits[:,:,0]
            scores[mode+"_"+name] = raw.mean(0)
            if mode=="multi":
                weight = np.log([2.,1.4,1.])
                priority = logsumexp(logits[:,:,1:]+weight,axis=2)-logits[:,:,0]
                scores["priority_"+name] = priority.mean(0)
                if name in ("parent","cubic","guided"):
                    for seed,v in zip(SEEDS,priority,strict=True):
                        scores[f"s{seed}_"+name] = v
    return scores


def mix(b,score,gain=GAIN):
    if score.shape!=(int(b.pool.sum()),) or not np.isfinite(score).all() or not 0<=gain<=1:
        raise ValueError("Invalid weak ranking")
    order = np.argsort(-score,kind="stable")
    rank = np.empty(len(order))
    rank[order] = np.arange(1,len(order)+1)
    return (1-gain)*b.base[b.pool] + gain*b.k/(rank+b.k)


def select(b,score,gain):
    ids = b.ids[b.pool]
    values = mix(b,score,gain)
    plane = np.full(b.domain.shape,-np.inf)
    plane.flat[ids] = values
    return shortlist.top(ids,values,b.k,b.domain),plane,len(ids)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ("root","refs"):
        cli.add_argument("--"+key,type=Path,required=True)
    cli.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    args=cli.parse_args()
    torch.set_num_threads(1)
    if args.device=="cuda":
        torch.cuda.set_per_process_memory_fraction(.25)
        torch.backends.cuda.matmul.allow_tf32 = False
    train(**vars(args))
