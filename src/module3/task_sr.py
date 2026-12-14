"""Adapt the final C13 EDSR convolution with a conservative radiance projection."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from module1.native_validation import save
from module1.observations import FULL_SIZE, block_mean
from module1.reference import project_grid
from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import inputs, protocol, reconstruction as frozen, replay


DETAIL_LIMIT = .32  # W m-2 sr-1 um-1
STEPS = 12
HEADS = ("radiometric","task")


def project(y, coarse):
    """Preserve each measured parent and bound the maximum child departure in radiance."""
    h,w = coarse.shape
    if y.shape != (2*h,2*w):
        raise ValueError("Nonaligned C13 child image")
    blocks = y.reshape(h,2,w,2)
    detail = blocks-blocks.mean((1,3),keepdim=True)
    parent = coarse[:,None,:,None]
    ratio = parent.clamp(0,DETAIL_LIMIT)/detail.abs().amax((1,3),keepdim=True).clamp_min(1e-7)
    return (parent + detail*ratio.clamp_max(1.)).reshape_as(y)


class Emitter:
    """An FP32 increment to the 1×64×3×3 output kernel on a frozen BF16 backbone."""

    def __init__(self,source,followup,lock,device):
        source,followup = source.resolve(),followup.resolve()
        config = lock["models"]["13_edsr-s17"]
        manifest = frozen._read(followup/frozen._MULTIBAND,frozen._MULTIBAND_SHA)
        weight = frozen._checkpoint_path(manifest["frozen_checkpoints"]["13"]["path"],followup)
        if sha256(weight)!=config["checkpoint_sha256"]:
            raise ValueError("C13 backbone changed")
        self.device = device
        self.lower, self.upper = config["normalization"]
        self.span = self.upper-self.lower
        with frozen._source_imports(source,followup):
            original = frozen._import("fy4b_sr.sota_models",source/"src/fy4b_sr/sota_models.py")
            self.tiler = frozen._import("stage4_full_disk",followup/"stage4_full_disk.py")
            self.controls = frozen._import("stage4_fire",followup/"stage4_fire.py")
            for mod in (original,self.tiler,self.controls):
                file = Path(mod.__file__)
                if sha256(file)!=config["code_sha256"][file.name]:
                    raise ValueError("Different frozen model dependency")
            recipe = original.SOTARecipe("edsr","B0",17,"C")
            model = original.build_sota_model(recipe,lower=self.lower,upper=self.upper,q=1.)
        if (recipe.sha256!=config["recipe_sha256"] or model.provenance!=config["architecture_source"]
                or model.precision!="bf16"):
            raise ValueError("Different C13 architecture or training recipe")
        # This legacy payload is checked against the immutable upstream SHA before unpickling.
        model.load_state_dict(torch.load(weight,map_location="cpu",weights_only=False)["model"],strict=True)
        self.model = model.to(device).eval().requires_grad_(False)
        self.last = self.model.backbone.tail[-1]
        if tuple(self.last.weight.shape)!=(1,64,3,3):
            raise ValueError("Expected the EDSR reconstruction convolution")

    @torch.no_grad()
    def encode(self,normalized,valid):
        features = []
        hook = self.last.register_forward_pre_hook(lambda layer, args: features.append(args[0].detach()))
        try:
            base = self.model(normalized,valid)
        finally:
            hook.remove()
        return features[0],base

    def radiance(self,encoded,delta):
        hidden,base = encoded
        result = base if delta is None else base + F.conv2d(hidden.float(),delta,padding=1)
        return result[0,0]*self.span+self.lower

    def full(self,radiance):
        ok = torch.isfinite(radiance) & (radiance>=0)
        return self.encode(((radiance-self.lower)/self.span)[None,None],ok[None,None])

    @torch.inference_mode()
    def predict(self,band,deltas):
        """Evaluate the same Hann-blended windows for all kernels. No fine input or label."""
        from scipy.ndimage import binary_erosion
        raw = band.radiance
        valid = np.isfinite(raw) & (raw>=0) & np.isfinite(band.temperature)
        supported = binary_erosion(valid,iterations=2,border_value=1).repeat(2,0).repeat(2,1)
        base_cache = []
        raw_out = {}
        for arm,delta in {"frozen":None,**deltas}.items():
            index = 0
            def tile(values,mask):
                nonlocal index
                if arm=="frozen":
                    base_cache.append(self.encode(values.to(self.device),mask.to(self.device)))
                hidden,base = base_cache[index]
                index += 1
                if delta is None:
                    return base
                return base+F.conv2d(hidden.float(),delta,padding=1)
            prediction,ok,_ = self.tiler.infer_tiled(tile,raw,valid,lower=self.lower,upper=self.upper,core=48,halo=8)
            raw_out[arm] = np.where(ok & supported,prediction,np.nan)
        bic,ok = self.controls.bicubic_x2(raw,valid)
        raw_out["cubic"] = np.where(ok,bic,np.nan)
        temps = {}
        qa = {}
        for arm,raw_pred in raw_out.items():
            if arm in ("frozen","cubic"):
                temps[arm] = frozen._temperature(raw_pred,np.isfinite(raw_pred),band)
            pred = project(torch.from_numpy(raw_pred),torch.from_numpy(raw)).numpy()
            error = np.abs(block_mean(pred)-raw)
            qa[arm] = float(np.nanmax(error)) if np.isfinite(error).any() else None
            if qa[arm] is not None and qa[arm]>4e-6:
                raise ValueError("Broken C13 radiance conservation")
            temps["projected_"+arm if arm in ("frozen","cubic") else arm] = frozen._temperature(
                pred,np.isfinite(pred),band)
        return temps,qa


def competition(c,a,positions):
    """Train only on registered fires vs valid non-positive neighbors in the owned area."""
    eligible = a["native"]
    positive = a["positive"] & eligible
    y,x = np.nonzero(positive)
    w = eligible.shape[1]
    dy,dx = np.zeros((2,len(y)))
    if c["phase"]=="day" and len(y):
        refs = positions[c["scan_utc"]]
        yy,xx = y+c["window"]["row"], x+c["window"]["col"]
        lat,lon = np.array([refs[str(cell)][:2] for cell in yy*FULL_SIZE+xx]).T
        ry,rx = project_grid(lon,lat,"1050")
        dy,dx = ry-yy,rx-xx
        if np.max(np.abs([dy,dx]))>.50001:
            raise ValueError("VIIRS centroid outside training cell")
    pairs = []
    for sy,sx in ((0,1),(1,0),(0,-1),(-1,0),(1,1),(1,-1),(-1,1),(-1,-1)):
        ny,nx = y+sy,x+sx
        i = np.flatnonzero((ny>=0)&(ny<eligible.shape[0])&(nx>=0)&(nx<w))
        i = i[eligible[ny[i],nx[i]] & ~positive[ny[i],nx[i]]]
        # Unknown neighbors compete for position only, never counted as confirmed negatives.
        weight = np.where(a["weak"][y[i],x[i]] & (c["phase"]=="night"),3.,1.)
        weight *= np.clip(1.-(sy*dy[i]+sx*dx[i])*2/(sy**2+sx**2),.05,2.)
        pairs.append((y[i]*w+x[i],ny[i]*w+nx[i],weight))
    return tuple(np.concatenate(col) for col in zip(*pairs))


def temperature(radiance,scale,offset,lut):
    """Piecewise-linear differentiable counterpart to the registered LUT interpolation."""
    dn = ((radiance-offset)/scale).clamp(0,len(lut)-1)
    idx = dn.floor().long().clamp_max(len(lut)-2)
    return lut[idx]+(dn-idx)*(lut[idx+1]-lut[idx])


def sample(net,c,a,positions):
    if c["stage"]!="train" or c["scan_utc"][:10] not in {
            "2024-04-26","2024-04-27","2024-04-28","2024-07-05","2024-07-06","2024-07-07"}:
        raise ValueError("C13 optimization only accepts the six registered training dates")
    def tensor(x):
        return torch.as_tensor(x,device=net.device)
    rad = a["c13_radiance"]
    cold = block_mean(rad)
    valid = np.isfinite(cold).repeat(2,0).repeat(2,1)
    valid[:8] = valid[-8:] = False
    valid[:,:8] = valid[:,-8:] = False
    if not valid.any() or not np.isfinite(a["c13_lut"]).all():
        raise ValueError("Missing training support")
    y,x,w = competition(c,a,positions)
    return dict(low=net.full(tensor(cold)),current=net.full(tensor(rad)),mask=tensor(valid),
                observed=tensor(np.nan_to_num(rad)),raw07=tensor(a["temperature"]),
                pos=tensor(y),rival=tensor(x),weight=tensor(w.astype("f4")),
                lut=tensor(a["c13_lut"].astype("f4")),scale=float(a["c13_scale"]),offset=float(a["c13_offset"]))


def losses(net,s,delta):
    recon = net.radiance(s["low"],delta)
    truth = s["observed"]
    fidelity = ((recon-truth)[s["mask"]].abs().mean())/.08
    image = project(net.radiance(s["current"],delta),truth)
    fixed = project(net.radiance(s["current"],None),truth)
    drift = ((image-fixed)/.10).square().mean()
    ranking = image.new_zeros(())
    if s["pos"].numel():
        btd = (s["raw07"]-temperature(image,s["scale"],s["offset"],s["lut"])).flatten()
        margin = (btd[s["pos"]]-btd[s["rival"]])/2.
        ranking = (F.softplus(.5-margin)*s["weight"]).sum()/s["weight"].sum()
    return fidelity+.1*drift,ranking


def fit(net,train,strength):
    delta = torch.nn.Parameter(torch.zeros_like(net.last.weight))
    opt = torch.optim.Adam([delta],lr=.00025)
    rng = np.random.default_rng(17)
    history = []
    for epoch in range(STEPS):
        totals = []
        for indices in rng.permutation(len(train)).reshape(-1,4):
            opt.zero_grad(set_to_none=True)
            for idx in indices:
                reconstruction,ranking = losses(net,train[idx],delta)
                loss = reconstruction + strength*ranking
                (loss/len(indices)).backward()
                totals.append(torch.stack((reconstruction.detach(),ranking.detach())))
            torch.nn.utils.clip_grad_norm_([delta],1.,error_if_nonfinite=True)
            opt.step()
        history.append(torch.stack(totals).mean(0).cpu().tolist())
    if not delta.abs().sum().item():
        raise ValueError("No learned output adjustment")
    print("task weight",strength,"loss",history[0],"->",history[-1],flush=True)
    return delta.detach().cpu().numpy(),history


def train(root,refs,source,followup,device):
    out = root.parent/"module3"
    file = out/"data/c13_kernel.npz"
    if file.exists() or (out/"c13_fit.json").exists():
        raise FileExistsError("Preserve existing C13 fit")
    pos = out/"data/seasonal_positions.json"
    positions = read(pos)["panels"]["season_day"]
    net = Emitter(source,followup,protocol.checked(root),device)
    train_set,windows = [],[]
    for c,a in inputs.roster(root,refs,"season"):
        if c["stage"]=="train":
            example = sample(net,c,a,positions)
            train_set.append(example)
            windows.append(dict(name=c["name"],utc=c["scan_utc"],pairs=example["pos"].numel()))
    if len(train_set)!=48:
        raise ValueError("Missing registered training windows")
    weights,curves = {},{}
    for name,strength in zip(HEADS,(0.,1.5),strict=True):
        weights[name],curves[name] = fit(net,train_set,strength)
    with file.open("xb") as f:
        np.savez_compressed(f,**weights)
    save(out/"c13_fit.json",dict(source=sha256(Path(__file__)),native=sha256(out/"lock.json"),
         inputs=sha256(out/"data/cores/season.json"),positions=sha256(pos),weights=sha256(file),
         shape=list(net.last.weight.shape),windows=windows,losses=curves,
         recipes=dict(seed=17,epochs=STEPS,batch=4,lr=.00025,task_weight=1.5,limit=DETAIL_LIMIT),
         norm={k:float(np.linalg.norm(w)) for k,w in weights.items()},device=device,
         scope="Output weights only. Synthetic 8-to-4 km supervision and native task pairs from train only."))


def load(root,source,followup,device):
    out = root.parent/"module3"
    spec = read(out/"c13_fit.json")
    file = out/"data/c13_kernel.npz"
    if (spec["source"]!=sha256(Path(__file__)) or spec["weights"]!=sha256(file)
            or spec["native"]!=sha256(out/"lock.json")):
        raise ValueError("Changed output kernel, code or base")
    net = Emitter(source,followup,protocol.checked(root),device)
    with np.load(file,allow_pickle=False) as weights:
        deltas = {k:torch.as_tensor(weights[k],device=device) for k in HEADS}
    return net,deltas


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ("root","refs","source","followup"):
        cli.add_argument("--"+key,type=Path,required=True)
    cli.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    args=cli.parse_args()
    torch.set_num_threads(1)
    if args.device=="cuda":
        torch.cuda.set_per_process_memory_fraction(.24)
    train(**vars(args))
