"""Stage 2 blind-spot SSL. Train with python -m module3.bg_predictor, then run subpixel_review."""

import csv
from datetime import datetime, timedelta
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import expand_data as data, multiday, subpixel_inversion as phys


MANIFEST = "cbf4f40ee46707a053b5d24ba619c51a4d73d5f77255903e4b5e8473d3bf0af1"
OUT = data.COVERAGE / "subpixel_bg"
STORE = data.DEST / "stage2_bg"
WEIGHTS = STORE / "background.pt"
SEED = 2718
BATCH = 32768
# Per cell: anchor, day, edge, 16 environmental features, 19 close neighbors/statistics,
# 7 multi-day fields and 4 lags x (temperature, longwave, local contrast, availability).
NEAR, MD, LAG = 19, 38, 45
WIDTH = LAG + 16


def encode(x):
    """[H,W,features]. The only current C07 reads are two explicit annuli."""
    t, b, valid = x["c07"], x["c13"], x["valid"]
    split = b - x["c14"]
    v = phys.neighbors(valid, 11, 3)
    q = phys.neighbors(t-b, 11, 3)
    mid = phys.median(q, v)
    residual = (q - mid[..., None]).clamp(-4, 4) * v
    count = v.sum(-1)
    mean = residual.sum(-1) / count.clamp_min(1)
    anchor = b + mid + mean
    spread = (residual.square().sum(-1)/count.clamp_min(1) - mean.square()).clamp_min(0).sqrt()
    bw = (phys.neighbors(b, 11, 3) * v).sum(-1)/count.clamp_min(1)
    day = (x["sza"] < 90).float()
    obs = x["optical_valid"] & day.bool()
    env = [(b-285)/20, (x["c14"]-285)/20, split/3, (anchor-b)/5,
           (x["sza"]-90)/45, x["vza"]/60, x["area"]/8e6, count/112,
           spread/2, torch.where(count>0, (b-bw)/3, 0.), x["c14_valid"],
           obs.float().mean(0), *(x["optical"]*obs*4)]
    n = phys.neighbors(valid, 3, 1)
    near = phys.neighbors(t, 3, 1) - anchor[..., None]
    med = phys.median(near, n)
    # Bound any one adjacent fire. Expose the outer 3x3-hole branch even when all eight are masked.
    local = (near - med[..., None]).clamp(-2, 2) * n
    close = [med.clamp(-6, 6), local.abs().sum(-1)/n.sum(-1).clamp_min(1), n.float().mean(-1),
             *local.unbind(-1), *n.unbind(-1)]
    m7, m13, mc = x["md_median"]
    days = x["md_count"]
    md = torch.stack([(m7-anchor)/4, (m13-b)/4, (mc-anchor+b)/3, *(x["md_robust_std"]/3), days/5], -1)
    md = md * (days > 0)[..., None]
    seen, past = x["lag_valid"].float(), x["lag_c07"]
    support = F.avg_pool2d(seen, 7, 1, 3)
    baseline = F.avg_pool2d(past*seen, 7, 1, 3)/support.clamp_min(1/49)
    history = torch.stack([(past-anchor)/3, (x["lag_c13"]-b)/3, (past-baseline)/2, seen], -1)
    history = (history*seen[..., None]).permute(1, 2, 0, 3).flatten(2)
    features = torch.cat((torch.stack([day, x["edge"], *env, *close], -1), md, history), -1)
    return torch.cat((anchor[..., None], features.clamp(-6, 6)), -1)


def augment(batch):
    """All history fields, including masks, disappear together. Input is a fresh indexed batch."""
    edge, prior, short = torch.rand(3, len(batch), 1, device=batch.device).unbind()
    batch[:, 2:3] = torch.where(edge < .1, 1., batch[:, 2:3])
    batch[:, NEAR:MD] *= edge >= .1
    md = batch[:, MD:LAG]
    md *= prior >= .2
    noisy = (prior < .4) & (md[:, -1:] > 0)
    md[:, :3] += noisy*torch.randn_like(md[:, :3])*.35
    md[:, -1:] *= torch.where(noisy, .5, 1.)
    lag = batch[:, LAG:].view(-1, 4, 4)
    # Uniform among available lags, even when only one actual slot is usable.
    selected = (torch.rand_like(lag[..., 3]) + lag[..., 3]).argmax(1, keepdim=True)
    one = torch.arange(4, device=batch.device) == selected
    lag *= ((short >= .6) | ((short >= .4) & one))[..., None]


class BlindSpot(nn.Module):
    """Only pointwise operations after encode(). Outputs mean and log intrinsic variance."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(WIDTH-1, 64), nn.SiLU(), nn.Linear(64, 48),
                                 nn.SiLU(), nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 4))

    def forward(self, x, *, noshort=False):
        if noshort:
            x = x.clone()
            x[..., LAG:] = 0
        day_mu, day_log, night_mu, night_log = self.net(x[..., 1:]).unbind(-1)
        day = x[..., 1].bool()
        mu = x[..., 0] + torch.where(day, day_mu, night_mu)
        return mu, torch.where(day, day_log, night_log).clamp(-10, 6)


def predict(model, features, *, noshort=False):
    mu, log_var = model(features, noshort=noshort)
    return mu, (.5*log_var).exp()


def nll(error, sd):
    """Student t(5), parametrized by standard deviation (scale = sd * sqrt(3/5))."""
    return sd.log() + 3*torch.log1p((error/sd).square()/3) + math.log(3*math.pi*math.sqrt(3)/8)


def protocol():
    if sha256(data.DEST / "manifest.json") != MANIFEST:
        raise ValueError("Stage 1 manifest changed")
    meta = read(data.DEST / "manifest.json")
    if sha256(data.SPLIT) != meta["inputs"]["split.json"] or sorted(multiday.FIT) != meta["fit_dates"]:
        raise ValueError("Changed fit calendar or registration")
    return meta


def index(folder):
    file = data.DEST / (folder + ".json")
    if sha256(file) != protocol()["indexes"][file.name]:
        raise ValueError(f"Changed index {file}")
    return read(file)


def split():
    """Chronological holdback plus a spatial embargo, chosen from dates/coordinates/phase only."""
    rows = index(data.SSL)
    dates = []
    for r in rows:
        t = datetime.fromisoformat(r["scan_utc"])
        multiday.check_time(t, True)
        if r["role"] != "ssl" or not r["name"].startswith(t.strftime("%Y-%m-%d_%H%M_")):
            raise ValueError("Non-SSL input")
        dates.append(r["scan_utc"][:10])
    xy = np.array([list(map(int, r["name"].split("_")[2:4])) for r in rows])
    overlap = (abs(xy[:, None] - xy[None, :]) < 160 + 16).all(-1)
    phase = np.array([r["phase"] for r in rows])
    recent = np.array(dates) >= "2026-03-18"
    train = ~recent
    val = recent & ~overlap[train].any(0)
    # Add the least conflicting location first. Purge both temporal and spatial crossovers.
    for n in range(1, 17):
        for p in ("day", "night"):
            if (val & (phase == p)).sum() >= n:
                continue
            pool = np.flatnonzero(recent & (phase == p) & ~val)
            def cost(i):
                return ((overlap[i] & train).sum()+1) / (xy[pool] == xy[i]).all(1).sum()
            train &= ~overlap[min(pool, key=cost)]
            val = recent & ~overlap[train].any(0)
    if overlap[train][:, val].any() or (train & recent).any() or (val & ~recent).any():
        raise ValueError("SSL leakage")
    return {k: [r for r, keep in zip(rows, mask, strict=True) if keep]
            for k, mask in (("ssl_train", train), ("ssl_val", val), ("embargo", ~(train | val)))}


def source(row, folder=data.SSL):
    """Verify identities before opening the NPZ. Only SSL, fit and early are reachable."""
    roles = {data.SSL: ("ssl",), data.CACHE: ("early", "fit"), data.FIT: ("fit",)}
    t = datetime.fromisoformat(row["scan_utc"])
    multiday.check_time(t, row["role"] != "early")
    if row["role"] not in roles[folder] or (row["role"] == "early" and t.date().isoformat()
                                           not in ("2024-04-28", "2024-07-07")):
        raise ValueError("Disallowed role/date")
    path = data.DEST / folder / (row["name"] + ".npz")
    if sha256(path.with_suffix(".json")) != row["receipt_sha256"] or sha256(path) != row["sha256"]:
        raise ValueError(f"Changed tile {path}")
    receipt = read(path.with_suffix(".json"))
    if any(receipt["case"][k] != row[k] for k in ("phase", "role", "scan_utc", "name")):
        raise ValueError("Receipt mismatch")
    for key in (*receipt["days"], *receipt.get("lags", ())):
        stamp = datetime.fromisoformat(key)
        multiday.check_time(stamp, row["role"] != "early")
        age = t - stamp
        if not (timedelta(hours=18) <= age <= timedelta(days=10) if key in receipt["days"]
                else age.total_seconds()/60 in data.LAGS):
            raise ValueError("Noncausal input")
    return path


def noise_estimate(a):
    """Nighttime 2x2 diagonal double difference cancels a plane. Each coefficient is +/-1/2."""
    valid = a["ssl_target"].reshape(80, 2, 80, 2).all((1, 3))
    r = phys.planck(a["c07"].clip(min=150).astype("f8")).reshape(80, 2, 80, 2)
    high = ((r[:, 0, :, 0] - r[:, 0, :, 1]) - (r[:, 1, :, 0] - r[:, 1, :, 1]))[valid]/2
    return 1.4826 * np.median(abs(high - np.median(high)))


def bank(rows, training):
    bank = torch.empty((sum(r["ssl_target"] for r in rows), WIDTH+1), device="cuda")
    start, estimates = 0, []
    for row in rows:
        with np.load(source(row), allow_pickle=False) as a:
            if training and row["phase"] == "night":
                estimates.append(noise_estimate(a))
            x = phys.tile(a, "cuda")
            target = torch.as_tensor(a["ssl_target"], device="cuda")
            end = start + row["ssl_target"]
            bank[start:end] = torch.cat((encode(x), x["c07"][..., None]), -1)[target]
            start = end
    if not bank.isfinite().all():
        raise ValueError("Nonfinite SSL bank")
    print("SSL bank", len(rows), start, flush=True)
    return bank, estimates



def runtime():
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(.35)


def objective(model, samples, noise, noshort=False):
    x, target = samples[:, :-1], samples[:, -1]
    if model.training:
        augment(x)
    mu, sigma = predict(model, x, noshort=noshort)
    total = (sigma.square() + phys.nedt(mu, noise).square()).sqrt()
    return nll(target-mu, total).mean()


def train():
    runtime()
    groups = split()
    OUT.mkdir(exist_ok=True)
    STORE.mkdir(exist_ok=True)
    if WEIGHTS.exists() or (STORE / "receipt.json").exists():
        raise FileExistsError("Preserve existing weights and receipt")
    train_data, estimates = bank(groups["ssl_train"], True)
    # Reduce texture contamination by using the lower quintile across night tiles.
    noise = min(float(np.quantile(estimates, .2)), phys.SPEC_NOISE)
    if not 0 < noise <= phys.SPEC_NOISE:
        raise ValueError("Invalid sensor noise")
    val, _ = bank(groups["ssl_val"], False)
    model = BlindSpot().cuda()
    optim = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.0001)
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optim, factor=.4, patience=4, threshold=.0005, threshold_mode="abs", min_lr=.00003)
    best = reference = math.inf
    epoch = best_epoch = stale = 0
    print("sensor noise", noise, "equivalent NEDT at 315 K", phys.nedt(315., noise), flush=True)
    with (OUT / "training.csv").open("x", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(("epoch", "lr", "train_nll", "val_full", "val_noshort", "val_nll", "seconds"))
        while True:
            start = time.monotonic()
            epoch += 1
            lr = optim.param_groups[0]["lr"]
            model.train()
            total = torch.zeros((), device="cuda")
            for idx in torch.randperm(len(train_data), device="cuda").split(BATCH):
                optim.zero_grad(set_to_none=True)
                loss = objective(model, train_data.index_select(0, idx), noise)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 3.)
                optim.step()
                total += loss.detach() * len(idx)
            model.eval()
            with torch.no_grad():
                full, off = [float(sum(objective(model, batch, noise, mode)*len(batch)
                                       for batch in val.split(BATCH))/len(val)) for mode in (False, True)]
            score = (full+off)/2
            row = [epoch, lr, float(total/len(train_data)), full, off, score, time.monotonic()-start]
            if not np.isfinite(row).all():
                raise FloatingPointError(row)
            writer.writerow(row)
            f.flush()
            print("epoch %d lr %.6f train %.5f full %.5f noshort %.5f val %.5f %.2fs" % tuple(row), flush=True)
            if score < best:
                best, best_epoch = score, epoch
                torch.save(dict(state=model.state_dict(), noise=noise, epoch=epoch, manifest=MANIFEST), WEIGHTS)
            stale += 1
            if score < reference - .0005:
                reference, stale = score, 0
            schedule.step(score)
            if stale >= 15 and lr <= .00003:
                break
    data.save_json(STORE / "receipt.json", dict(
        file=WEIGHTS.name, sha256=sha256(WEIGHTS), manifest=MANIFEST, predictor=sha256(Path(__file__)),
        seed=SEED, batch=BATCH, device=torch.cuda.get_device_name(), torch=str(torch.__version__),
        peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20, noise=noise,
        noise_tiles=len(estimates), nedt315=phys.nedt(315., noise), epochs=epoch, best_epoch=best_epoch,
        best_val_nll=best, stopping="joint full/noshort NLL, min_delta=0.0005, 15 stale epochs at LR floor or later",
        curves=sha256(OUT / "training.csv")))
    print("frozen", best_epoch, best, sha256(WEIGHTS), flush=True)


def load(device="cpu"):
    receipt = read(STORE / "receipt.json")
    if receipt["sha256"] != sha256(WEIGHTS) or receipt["manifest"] != MANIFEST:
        raise ValueError("Inconsistent SSL weights")
    checkpoint = torch.load(WEIGHTS, map_location=device, weights_only=True)
    model = BlindSpot().to(device)
    model.load_state_dict(checkpoint["state"])
    return model.eval().requires_grad_(False), checkpoint["noise"]


if __name__ == "__main__":
    train()
