"""Stage 6A runner. python -m module3.stage6_train [run|deep|verify]"""

import argparse
import copy
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import time

import numpy as np
from scipy import ndimage as ndi
from sklearn.model_selection import StratifiedGroupKFold
import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from . import stage6_features as f, stage6_models as models

STATE = f.STORE/"checkpoints"
SCORES = f.STORE/"predictions"
SEED = 602611
FOLDS = 5
PATIENCE = 7
COSINE_EPOCHS = 30
HALO_WEIGHT = .35


@dataclass
class Dataset:
    role: str
    info: dict
    raw: np.ndarray
    meta: dict
    bounds: np.ndarray
    extra: tuple | None
    header: dict

    @property
    def cases(self):
        return self.info["cases"]

    def span(self,i):
        return slice(self.bounds[i],self.bounds[i+1])

    def window(self,i,*keys):
        with np.load(f.window_path(self.role,i),allow_pickle=False) as data:
            return tuple(data[k] for k in keys)

    def provenance(self):
        return dict(role=self.role,panel=self.info["sha256"],labels=self.info["labels"],
                    features=f.sha256(f.FEATURES/f"{self.role}.json"))


@lru_cache
def dataset(role,extra=False):
    args = f.panel(role,extra)
    header = f.read(f.FEATURES/f"{role}.json")
    if (len(header["records"])!=len(args[0]["cases"]) or header["channels"]!=list(f.CHANNELS)
            or header["slots"]!=list(f.SLOTS) or header["source"]!={
                str(p):f.sha256(p) for p in f.DEPENDENCIES}):
        raise ValueError("Stale feature bank")
    for i,digest in enumerate(header["records"]):
        f.legacy.ev.verify(f.window_path(role,i),digest)
        rec = f.read(f.window_path(role,i).with_suffix(".json"))
        if (rec["sha256"] != digest or rec["inputs"]["role"] != role
                or rec["inputs"]["name"] != args[0]["cases"][i]["name"]
                or rec["inputs"]["stage3"] != args[0]["sha256"]
                or rec["inputs"]["labels"] != args[0]["labels"]
                or rec["inputs"]["seq"] != f.registration()[0][args[0]["cases"][i]["name"]]["sha256"]):
            raise ValueError("Feature bank provenance does not match roster")
    return Dataset(role,*args,header)


def folds(data):
    dates = np.array([c["scan_utc"][:10] for c in data.cases])
    y,day,w = (data.meta[k] for k in ("y","day","window"))
    pos = y>0
    group = dates[w[pos]]
    for seed in range(SEED,SEED+50):
        out = np.full(len(dates),-1)
        cv = StratifiedGroupKFold(n_splits=FOLDS,shuffle=True,random_state=seed)
        for k,(_,va) in enumerate(cv.split(np.zeros(pos.sum()),day[pos],group)):
            out[np.isin(dates,np.unique(group[va]))] = k
        if (out>=0).all() and all(
            np.sum(pos & (out[w]==k) & (day==d))>=100 for k in range(FOLDS) for d in (True,False)
        ):
            receipt = dict(seed=seed, dates={date:int(out[dates==date][0]) for date in sorted(set(dates))},
                           groups=[dict(test=k,stack=(k+1)%FOLDS,
                                        deep=[j for j in range(FOLDS) if j not in (k,(k+1)%FOLDS)])
                                   for k in range(FOLDS)], inputs=data.provenance())
            f.save(STATE/"folds.json",receipt)
            return out
    raise ValueError("Cannot form five phase-covered UTC folds")


def patches(data,indices,training,seed):
    rng = np.random.default_rng(seed)
    size = f.SIZE
    xs,ys,ds = [],[],[]
    for i in indices:
        cube,y = data.window(i,"cube","y")
        h,w = y.shape
        if training:
            starts = set()
            near = ndi.maximum_filter(y>0, 3)
            for mask,k in ((y>0,2),((y==-1)&near,1),((y==0)&(cube[-1,7]>0),1)):
                points = np.argwhere(mask)
                if mask is not None:
                    for j in rng.choice(len(points),min(k,len(points)),replace=False):
                        row,col = np.clip(points[j]-rng.integers(8,24,2),0,
                                          np.maximum((h-size,w-size),0))
                        starts.add((row,col))
            if not starts:
                points = np.argwhere(y>=0)
                if not len(points):
                    continue
                starts.add(tuple(np.clip(points[rng.integers(len(points))]-size//2,0,
                                         np.maximum((h-size,w-size),0))))
        else:
            starts = [(r,c) for r in range(0,h,size) for c in range(0,w,size)]
        for r,c in sorted(starts):
            target = y[r:r+size,c:c+size]
            if not (target!=-2).any():
                continue
            pad = [(0,size-n) for n in target.shape]
            xs.append(np.pad(cube[:,:,r:r+size,c:c+size],((0,0),(0,0),*pad)))
            ys.append(np.pad(target,pad,constant_values=-2))
            ds.append(data.cases[i]["phase"]=="day")
    return tuple(torch.from_numpy(np.stack(a)) for a in (xs,ys,ds))


def amp():
    return torch.autocast("cuda",dtype=torch.float16)


def optimize(net, train, early, forward, path, config, *, batch_size, lr, bg, halo):
    """Write optimizer, EMA, and best inference weights atomically after every epoch."""
    opt = torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.008)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,COSINE_EPOCHS,eta_min=lr*.06)
    ema = AveragedModel(net,multi_avg_fn=get_ema_multi_avg_fn(.97),use_buffers=True)
    scaler = torch.amp.GradScaler("cuda")
    history,best,best_epoch,best_weights = [],float("inf"),0,None
    config = dict(config,batch=batch_size,lr=lr,background=bg,halo=halo,patience=PATIENCE,
                  cosine_epochs=COSINE_EPOCHS,torch=str(torch.__version__))
    if path.exists():
        state = torch.load(path,map_location="cpu",weights_only=True)
        if state["config"]!=config:
            raise ValueError(f"Checkpoint recipe changed: {path}")
        if state["complete"]:
            return state
        net.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        opt.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        history,best,best_epoch,best_weights = (state[k] for k in ("history","best","best_epoch","weights"))
        del state
    while True:
        epoch = len(history)+1
        torch.manual_seed(config["seed"]+epoch)
        net.train()
        epoch_train = torch.zeros((),device="cuda")
        order = torch.randperm(len(train[0]))
        for ids in order.split(batch_size):
            x,y,*rest = [a[ids].to("cuda") for a in train]
            opt.zero_grad(set_to_none=True)
            with amp():
                output = forward(net,x,rest)
            loss = models.objective(output,y,halo,bg)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
            scaler.step(opt)
            scaler.update()
            ema.update_parameters(net)
            epoch_train += loss.detach()*len(ids)
        if epoch<=COSINE_EPOCHS:
            schedule.step()
        ema.eval()
        with torch.inference_mode():
            early_scores = []
            for d in (True,False):
                ix = torch.where(early[-1]==d)[0]
                totals = torch.zeros((),device="cuda")
                for ids in ix.split(batch_size):
                    x,y,*rest = [a[ids].to("cuda") for a in early]
                    with amp():
                        output = forward(ema.module,x,rest)
                    totals += models.objective(output,y,halo,bg)*len(ids)
                early_scores.append(float(totals/len(ix)))
        value = float(np.mean(early_scores))
        if not np.isfinite(value):
            raise ValueError(f"Nonfinite early metric at {path}, epoch {epoch}")
        history.append(dict(epoch=epoch,loss=float(epoch_train/len(train[0])),
                            early=value,early_day=early_scores[0],early_night=early_scores[1]))
        if value<best-1e-5:
            best,best_epoch = value,epoch
            best_weights = {k:v.detach().cpu().clone() for k,v in ema.module.state_dict().items()}
        complete = epoch-best_epoch>=PATIENCE
        state = dict(config=config,model=net.state_dict(),ema=ema.state_dict(),optimizer=opt.state_dict(),
                     scheduler=schedule.state_dict(),scaler=scaler.state_dict(),history=history,
                     best=best,best_epoch=best_epoch,weights=best_weights,complete=complete)
        f.publish(path,lambda p:torch.save(state,p))
        print(path.stem,"epoch",epoch,"early",round(value,6),"best",best_epoch,flush=True)
        if complete:
            return state


def image_forward(net,x,rest):
    return net(x,*rest).permute(0,2,3,1)


@torch.inference_mode()
def image_score(net,cube,native,phase):
    # Score 32x32 interiors of 48x48 blocks, retaining an eight-cell context margin.
    h,w = native.shape
    pad = ((0,0),(0,0),(8,8+(-h)%32),(8,8+(-w)%32))
    x = np.pad(cube,pad)
    sites = [(r,c) for r in range(0,h,32) for c in range(0,w,32)
             if native[r:r+32,c:c+32].any()]
    logits = np.zeros((h,w,2),"f4")
    for i in range(0,len(sites),16):
        batch = sites[i:i+16]
        t = torch.from_numpy(np.stack([x[:,:,r:r+48,c:c+48] for r,c in batch])).cuda()
        phase_input = torch.full((len(batch),),phase=="day",device="cuda")
        with amp():
            v = image_forward(net,t,[phase_input])[:,8:40,8:40]
        a = v.float().cpu().numpy()
        for (r,c),tile in zip(batch,a,strict=True):
            logits[r:r+32,c:c+32] = tile[:min(32,h-r),:min(32,w-c)]
    prob = (1/(1+np.exp(-logits.clip(-40,40)))).astype("f4")
    prob[~native] = 0
    peak = ndi.maximum_filter(prob,(3,3,1),mode="constant")
    return np.column_stack((prob[native],(prob/np.maximum(peak,1e-8))[native]))


def deep_config(fold,family,fit,early,assignment):
    train = np.flatnonzero((assignment!=fold)&(assignment!=(fold+1)%FOLDS))
    config = dict(fold=fold, family=family, seed=SEED+fold+(family=="B")*100,
                  fit=fit.provenance(), early=early.provenance(), train_windows=train.tolist(),
                  code={p.name:f.sha256(p) for p in (Path(__file__),Path(models.__file__))})
    return train,config


def image_predictions(fit,early,assignment,panels):
    for fold in range(FOLDS):
        for family,builder in models.FAMILIES.items():
            started = time.monotonic()
            ids,cfg = deep_config(fold,family,fit,early,assignment)
            tag = f"{family}_{fold}"
            checkpoint,weights = STATE/f"{tag}.pt",STATE/f"{tag}_ema.pt"
            torch.manual_seed(cfg["seed"])
            net = builder().cuda()
            if weights.exists():
                rec = torch.load(weights,map_location="cpu",weights_only=True)
                if rec["recipe"]!=cfg:
                    raise ValueError(f"Weight recipe changed: {weights}")
            else:
                train = patches(fit,ids,True,cfg["seed"])
                valid = patches(early,range(len(early.cases)),False,SEED)
                print(tag,"training/early patches",len(train[0]),len(valid[0]),flush=True)
                state = optimize(net,train,valid,image_forward,checkpoint,cfg,
                                 batch_size=20,lr=.0012,bg=.14,halo=HALO_WEIGHT)
                rec = dict(recipe=cfg,weights=state["weights"],history=state["history"],
                           best_epoch=state["best_epoch"])
                f.publish(weights,lambda p:torch.save(rec,p))
                del train,valid,state
            net.load_state_dict(rec["weights"])
            net.eval()
            receipts = {}
            for data in panels:
                use = (np.flatnonzero((assignment==fold)|(assignment==(fold+1)%FOLDS))
                       if data.role=="fit" else np.arange(len(data.cases)))
                dest = SCORES/f"{tag}_{data.role}.npz"
                inputs = dict(weights=f.sha256(weights),features=data.provenance(),windows=use.tolist())
                if dest.with_suffix(".json").exists() and dest.exists():
                    old = f.read(dest.with_suffix(".json"))
                    if old["inputs"]==inputs and old["sha256"]==f.sha256(dest):
                        receipts[data.role] = old
                        continue
                result = []
                for i in use:
                    cube,native = data.window(i,"cube","native")
                    result.append(image_score(net,cube,native,data.cases[i]["phase"]))
                f.publish(dest,lambda p:np.savez(p,scores=np.concatenate(result)))
                receipts[data.role] = dict(inputs=inputs,sha256=f.sha256(dest))
                f.save(dest.with_suffix(".json"),receipts[data.role])
            f.save(STATE/f"{tag}.json",dict(weights=f.sha256(weights),recipe=cfg,
                   best_epoch=rec["best_epoch"],epochs=len(rec["history"]),predictions=receipts))
            print(tag,"OOF and evaluation predictions",round(time.monotonic()-started,1),"s",flush=True)
            del net
            torch.cuda.empty_cache()


def run(action):
    if action=="verify":
        from .stage6_validation import verify_lock
        return verify_lock()
    if f.LOCK.exists():
        raise FileExistsError(f.LOCK)
    if not torch.cuda.is_available():
        raise RuntimeError("Stage 6A requires the configured CUDA runtime")
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if not all((f.FEATURES/f"{r}.json").is_file() for r in f.ROSTER):
        f.build()
    if not (f.OUT/"stage6_signal_audit.csv").exists():
        f.audit()
    fit,early,cal,dev = (dataset(r) for r in f.ROSTER)
    assignment = folds(fit)
    image_predictions(fit,early,assignment,(fit,early,cal,dev))
    if action=="run":
        from .stage6_validation import search
        search(fit,early,cal,dev,assignment)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",nargs="?",choices=("run","deep","verify"),default="run")
    run(parser.parse_args().action)
