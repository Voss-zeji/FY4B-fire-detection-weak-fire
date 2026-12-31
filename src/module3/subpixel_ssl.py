"""Stage 3A. Train and audit the outer-ring SSL model with python -m module3.subpixel_ssl."""

import csv
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import bg_predictor as ssl, expand_data as data, subpixel_inversion as phys, subpixel_review as review

STORE = data.DEST / "stage3_subpixel"
WEIGHTS = STORE / "background_hole3.pt"
REPORT = ssl.OUT / "hole3_validation.json"
CURVE = ssl.OUT / "hole3_training.csv"
SEED = 314159
MD, LAG = 26, 39
WIDTH = LAG + 16


def encode(x, context=None):
    """No current C07 or derived spatial statistic inside Chebyshev radius one."""
    b, t = x["c13"], x["c07"]
    c = context if context is not None else phys.analytical(x)
    anchor = c["spatial"]
    day = x["sza"] < 90
    obs = x["optical_valid"] & day
    valid = phys.neighbors(x["valid"], 21, 3)
    color = phys.neighbors(t-b, 21, 3)
    wide = phys._mean((color-(anchor-b)[..., None]).clamp(-4, 4), valid)
    env = [day, x["edge"], (b-285)/20, (x["c14"]-285)/20, (b-x["c14"])/3,
           (x["sza"]-90)/45, x["vza"]/60, x["area"]/8e6, x["c14_valid"],
           obs.float().mean(0), *(x["optical"]*obs*4),
           (anchor-b)/5, (b-c["ring13"])/3, c["ring_split"]/3, c["n5"]/16, c["n11"]/112,
           c["n21"]/432, (c["ring11"]-anchor)/4, c["sigma_ring"]/3,
           (c["trimmed"]-anchor)/3, c["sigma_spatial"]/2, wide]
    m7, m13, mc = x["md_median"]
    days = x["md_count"]
    prior = [(m7-anchor)/4, (m13-b)/4, (mc-anchor+b)/3, *(x["md_robust_std"]/3),
             c["md_n11"]/112, c["md_n21"]/432, c["md_offset"]/3, c["md_color_offset"]/3,
             (c["bg"]-anchor)/2, c["sigma_bg"]/2, days/5]
    md = torch.stack(prior, -1) * (days > 0)[..., None]
    seen, past = x["lag_valid"].float(), x["lag_c07"]
    base = F.avg_pool2d(past*seen, 7, 1, 3)/F.avg_pool2d(seen, 7, 1, 3).clamp_min(1/49)
    lag = torch.stack([(past-anchor)/3, (x["lag_c13"]-b)/3, (past-base)/2, seen], -1)
    lag = (lag*seen[..., None]).permute(1, 2, 0, 3).flatten(2)
    return torch.cat((anchor[..., None], torch.cat((torch.stack(env, -1), md, lag), -1).clamp(-6, 6)), -1)


class BlindSpotHole3(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(WIDTH-1, 64), nn.SiLU(), nn.Linear(64, 48),
                                 nn.SiLU(), nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 4))

    def forward(self, x, *, noshort=False):
        if self.training:
            # The caller supplies a fresh shuffled minibatch. Drop masks together with values.
            edge, prior, short = torch.rand(3, len(x), 1, device=x.device).unbind()
            x[:, 2:3] = torch.where(edge < .1, 1., x[:, 2:3])
            x[:, 16:MD] *= edge >= .1
            x[:, MD:LAG] *= prior >= .2
            lag = x[:, LAG:].view(-1, 4, 4)
            one = (torch.rand_like(lag[..., 3])+lag[..., 3]).argmax(1, keepdim=True)
            lag *= ((short >= .6) | ((short >= .4) & (torch.arange(4, device=x.device) == one)))[..., None]
        if noshort:
            x = x.clone()
            x[..., LAG:] = 0
        dm, dv, nm, nv = self.net(x[..., 1:]).unbind(-1)
        day = x[..., 1].bool()
        return x[..., 0] + torch.where(day, dm, nm), torch.where(day, dv, nv).clamp(-10, 6)


def load(device="cpu"):
    if read(REPORT)["sha256"] != sha256(WEIGHTS):
        raise ValueError("Changed hole3 weights")
    state = torch.load(WEIGHTS, map_location=device, weights_only=True)
    model = BlindSpotHole3().to(device)
    model.load_state_dict(state["state"])
    return model.eval().requires_grad_(False), state["noise"]


def bank(rows, noise):
    values = torch.empty((sum(r["ssl_target"] for r in rows), WIDTH+1), device="cuda")
    start = 0
    for row in rows:
        with np.load(ssl.source(row), allow_pickle=False) as a:
            x = phys.tile(a, "cuda")
            mask = torch.as_tensor(a["ssl_target"], device="cuda")
            end = start + row["ssl_target"]
            f = encode(x, phys.analytical(x, noise))
            values[start:end] = torch.cat((f, x["c07"][..., None]), -1)[mask]
            start = end
    if not values.isfinite().all():
        raise ValueError("Invalid SSL bank")
    print("SSL", len(rows), start, flush=True)
    return values


def loss(model, batch, noise, off=False):
    mu, sd = ssl.predict(model, batch[:, :-1], noshort=off)
    return ssl.nll(batch[:, -1]-mu, torch.hypot(sd, phys.nedt(mu, noise))).mean()


def train(groups, noise):
    if WEIGHTS.exists() or CURVE.exists():
        raise FileExistsError("Preserve existing training run")
    samples = bank(groups["ssl_train"], noise)
    val = bank(groups["ssl_val"], noise)
    model = BlindSpotHole3().cuda()
    optim = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.0001)
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optim, factor=.4, patience=4, threshold=.0005, threshold_mode="abs", min_lr=.00003)
    best = reference = math.inf
    epoch = stale = 0
    with CURVE.open("x", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(("epoch", "lr", "train_nll", "val_full", "val_noshort", "val_nll", "seconds"))
        while True:
            start = time.monotonic()
            epoch += 1
            lr = optim.param_groups[0]["lr"]
            model.train()
            total = torch.zeros((), device="cuda")
            for idx in torch.randperm(len(samples), device="cuda").split(ssl.BATCH):
                optim.zero_grad(set_to_none=True)
                value = loss(model, samples.index_select(0, idx), noise)
                value.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 3.)
                optim.step()
                total += value.detach()*len(idx)
            model.eval()
            with torch.no_grad():
                full, off = [float(sum(loss(model, b, noise, m)*len(b) for b in val.split(ssl.BATCH))/len(val))
                             for m in (False, True)]
            score = (full+off)/2
            row = [epoch, lr, float(total/len(samples)), full, off, score, time.monotonic()-start]
            if not np.isfinite(row).all():
                raise FloatingPointError(row)
            writer.writerow(row)
            f.flush()
            print(epoch, lr, score, flush=True)
            if score < best:
                best = score
                torch.save(dict(state=model.state_dict(), noise=noise, epoch=epoch, manifest=ssl.MANIFEST), WEIGHTS)
            stale += 1
            if score < reference-.0005:
                reference, stale = score, 0
            schedule.step(score)
            if stale >= 15 and lr <= .00003:
                return


def groups():
    split = ssl.split()
    with (ssl.OUT/"ssl_split.csv").open(encoding="utf8") as f:
        frozen = [(r["group"], r["name"], int(r["targets"])) for r in csv.DictReader(f)]
    if frozen != [(g, r["name"], r["ssl_target"]) for g, rows in split.items() for r in rows]:
        raise ValueError("Changed SSL roster")
    return split


@torch.inference_mode()
def audit(split, noise):
    state = torch.load(WEIGHTS, map_location="cuda", weights_only=True)
    model = BlindSpotHole3().cuda().eval()
    model.load_state_dict(state["state"])
    records = {"full": [], "noshort": []}
    tested = 0
    for row in split["ssl_val"]:
        with np.load(ssl.source(row), allow_pickle=False) as a:
            x = phys.tile(a, "cuda")
            target = torch.as_tensor(a["ssl_target"], device="cuda")
        def predict(tile):
            f = encode(tile, phys.analytical(tile, noise))
            return {mode: ssl.predict(model, f, noshort=mode=="noshort") for mode in records}
        ref = predict(x)
        for mode, (mu, sd) in ref.items():
            err = (x["c07"]-mu)[target]
            total = torch.hypot(sd[target], phys.nedt(mu[target], noise))
            records[mode].append(torch.stack((err, sd[target], total, ssl.nll(err, total)), 1).cpu().numpy())
        mask = torch.zeros_like(target)
        mask[18:144:13, 18:144:13] = True
        mask &= target
        tested += int(mask.sum())
        for i in range(-1, 2):
            for j in range(-1, 2):
                changed = predict(dict(x, c07=x["c07"] + 5*torch.roll(mask, (i,j), (0,1))))
                for mode in ref:
                    for before, after in zip(ref[mode], changed[mode], strict=True):
                        if not torch.equal(before[mask], after[mask]):
                            raise ValueError(f"C07 leak at {i},{j} in {mode}")
        if not torch.equal(ref["noshort"][0], predict(dict(x, lag_valid=x["lag_valid"] & False))["noshort"][0]):
            raise ValueError("History leak")
    overall, bins = {}, []
    for mode, values in records.items():
        z = np.concatenate(values).astype("f8")
        overall[mode] = review.metrics(*z.T)
        for lo, hi in zip((0,.2,.4,.6,1.,1.5,2.), (.2,.4,.6,1.,1.5,2.,np.inf)):
            use = (z[:, 2]>=lo) & (z[:, 2]<hi)
            if use.any():
                bins.append(dict(mode=mode, low=lo, high=hi if np.isfinite(hi) else "open",
                                 **review.metrics(*z[use].T)))
    with CURVE.open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    best = min(rows, key=lambda r: float(r["val_nll"]))
    replay = sum(r["nll"] for r in overall.values())/2
    if not tested or int(best["epoch"]) != state["epoch"] or abs(replay-float(best["val_nll"])) > 1e-5:
        raise ValueError("Validation mismatch")
    report = dict(seed=SEED, epochs=len(rows), best_epoch=state["epoch"], noise=noise,
                  seconds=sum(float(r["seconds"]) for r in rows), batch=ssl.BATCH, device=torch.cuda.get_device_name(),
                  torch=str(torch.__version__), source=sha256(Path(__file__)), sha256=sha256(WEIGHTS),
                  manifest=ssl.MANIFEST, curve=sha256(CURVE), split=sha256(ssl.OUT/"ssl_split.csv"),
                  windows={g:len(r) for g,r in split.items()}, pixels={g:sum(i["ssl_target"] for i in r)
                  for g,r in split.items()}, blind_spot=dict(centers=tested, offsets=9, kelvin=5,
                  modes=2, max_abs_mu=0., max_abs_sigma=0.), overall=overall, calibration=bins)
    data.save_json(REPORT, report)
    print(overall, report["blind_spot"], flush=True)


def run():
    ssl.runtime()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.cuda.set_per_process_memory_fraction(.48)
    STORE.mkdir(exist_ok=True)
    split = groups()
    noise = ssl.load()[1]
    if not WEIGHTS.exists():
        train(split, noise)
    torch.cuda.empty_cache()
    audit(split, noise)


if __name__ == "__main__":
    run()
