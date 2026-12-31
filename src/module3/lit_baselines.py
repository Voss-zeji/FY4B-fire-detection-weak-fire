"""FY-4B adaptations on registered windows. Run python -m module3.lit_baselines."""

import json
from pathlib import Path
import numpy as np
from scipy.ndimage import uniform_filter, maximum_filter
from scipy.special import expit
import torch
from torch import nn
from torch.nn import functional as F

from . import subpixel_data as bank
from . import multiframe_data as mf, subpixel_eval as ev
from module1.viirs_clear_support import sha256
from module2.ranking_replay import read

FIELDS = ("sza", "vza", "area", "split", "opt0", "opt1", "opt2", "opt3",
          "dt_md", "md_count", "md_sd0", "md_sd1", "z_md")
PAPER = [.30, .30, .15, .25]
NETS = ("guard_net", "leap", "msstf")


def local(a, valid, size=15, exclude=True):
    """Masked square moments. Center temperatures before squaring to reduce roundoff."""
    def total(z):
        s = uniform_filter(z, (1, size, size), mode="constant", output=np.float64)*size**2
        return s-z if exclude else s

    n = total(valid.astype("f4"))
    z = np.where(valid, a, 0.).astype("f8")
    mean = total(z)/n.clip(1)
    sd = np.sqrt((total(z*z)/n.clip(1)-mean**2).clip(0))
    return np.where(valid & (n > .5), a-mean, 0).astype("f4"), sd.astype("f4")


def thermal(t, b, valid):
    valid = valid & np.isfinite(t) & np.isfinite(b)
    t, b = (np.where(valid, a-290., 0.).astype("f4") for a in (t, b))
    d = t-b
    a, st = local(t, valid)
    c, sd = local(d, valid)
    delta = np.zeros_like(t)
    delta[1:] = np.where(valid[1:] & valid[:-1], t[1:]-t[:-1]-2.5, 0.)
    z = a/np.where(st > 0, st, 1e-6)
    evidence = np.stack((delta, z-3, c-1.5*sd, a-2*st), -1)
    return evidence, valid, (t, b, d, a, c, a/st.clip(.1), c/sd.clip(.1))


def features(t, b, valid, fields):
    ev, v, (t, b, d, a, c, z, zd) = thermal(t, b, valid)
    seq = np.stack((t/20, b/20, d/8, a/3, c/3, v), 1)*v[:, None]
    sza, vza, area, split, *other = fields
    guard = np.stack((t[-1]/20, b[-1]/20, (b[-1]-split)/20, d[-1]/8,
                      a[-1]/3, c[-1]/3, z[-1]/4, zd[-1]/4, (sza-90)/45,
                      vza/60, area/8e6, *(x*4 for x in other[:4]),
                      *(x/k for x,k in zip(other[4:], (5, 7, 4, 4, 4))), v[-1]))
    guard *= v[-1]
    # ASFWDA adaptation: joint contextual evidence and consecutive-frame persistence.
    joint = np.minimum(z, zd)
    history = np.where(v[-2], joint[-2].clip(-5, 8), 0)
    asf = np.stack((z[-1], zd[-1], joint[-1], history, np.cos(np.deg2rad(sza))), -1)
    ds = local(t[-1:], v[-1:], 3, False)[1]-local(b[-1:], v[-1:], 3, False)[1]
    fta = np.stack((a[-1], c[-1], ds[0]), -1)
    return np.concatenate((guard, seq.reshape(-1, *sza.shape))).clip(-20, 20), asf, fta, ev, v


def dcaf(ev, valid, weights=PAPER, offsets=(0.,)*4, center=1):
    """Three frames. Thresholding min(center, max(other 26)) implements the veto."""
    p = expit(ev-np.asarray(offsets, "f4")) @ np.asarray(weights, "f4")
    p[~valid] = 0
    footprint = np.ones((3, 3, 3), bool)
    footprint[center, 1, 1] = False
    adjacent = maximum_filter(p, footprint=footprint, origin=(center-1, 0, 0), mode="constant")
    return np.minimum(p[center], adjacent[center])


def windows(role, symmetric=False):
    if role not in bank.COUNTS or (symmetric and role not in ("calibration","development")):
        raise ValueError(role)
    ev.verify(bank.CACHE/(role+".json"), read(bank.PROTOCOL)["cache"][role])
    manifest = read(mf.MANIFEST)
    if manifest["manifest"] != bank.ssl.MANIFEST or manifest["hole3"] != sha256(ev.hole.WEIGHTS):
        raise ValueError("Different registration or background weights")
    info, x, m = bank.load(role)
    cols = [info["names"].index(k) for k in FIELDS]
    start = 0
    for i, case in enumerate(info["cases"]):
        bank.guard(role, case["scan_utc"])
        path = mf.SEQ/(case["name"]+".npz")
        ev.verify(path, manifest["entries"][case["name"]]["sha256"])
        with np.load(path, allow_pickle=False) as f:
            mask = f["native"].astype(bool)
            t, b, v = (f[k] for k in ("c07", "c13", "valid"))
        stop = start+int(mask.sum())
        rows = slice(start, stop)
        if (not np.all(m["window"][rows] == i) or t.shape != (6, *mask.shape)
                or not np.allclose(t[4][mask], x[rows, info["names"].index("t07")])):
            raise ValueError(case["name"])
        fields = np.zeros((len(cols), *mask.shape), "f4")
        fields[:, mask] = x[rows][:, cols].T
        y = np.full(mask.shape, -1, "i2")
        y[mask] = m["y"][rows]
        inputs, asf, fta, evidence, valid = features(t[:5], b[:5], v[:5].astype(bool), fields)
        sym = thermal(t[2:], b[2:], v[2:].astype(bool))[:2] if symmetric else None
        yield case["phase"], mask, y, inputs, asf, fta, evidence, valid, sym
        start = stop
    if start != len(m["y"]):
        raise ValueError("Incomplete window mapping")


def adaptive(a, coef):
    """Linear cos(SZA) modulation of the two local sigma thresholds, plus persistence."""
    solar = a[...,4]
    heat = a[...,0]-coef[4]*solar
    color = a[...,1]-coef[5]*solar
    minimum = torch.minimum if torch.is_tensor(a) else np.minimum
    return coef[0]*heat+coef[1]*color+coef[2]*minimum(heat,color)+coef[3]*a[...,3]+coef[6]


def fit_rules(sample):
    """Fit DCAF and ASFWDA on fit. Keep FTA ramps wide enough for bright fires."""
    x = torch.from_numpy(np.concatenate(sample)).float()
    y, ev, a, f = x[:, 0], x[:, 1:5], x[:, 5:10], x[:, 10:]
    if not (y.min() == 0 and y.max() == 1):
        raise ValueError("Both classes required for contextual fitting")
    w = torch.tensor(PAPER).log().requires_grad_()
    offsets = torch.zeros(4, requires_grad=True)
    coef = torch.tensor([.5, .5, .3, .1, 1., 1., -3.], requires_grad=True)
    opt = torch.optim.Adam([w, offsets, coef], lr=.045)
    pos = (len(y)-y.sum())/y.sum()
    for _ in range(100):
        p = (ev-offsets).sigmoid() @ w.softmax(0)
        q = adaptive(a,coef)
        pred = torch.stack((p, q.sigmoid()), 1).clamp(1e-6, 1-1e-6)
        loss = F.binary_cross_entropy(pred, y[:, None].expand_as(pred),
                                      weight=torch.where(y > 0, pos, 1.)[:, None])
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            coef[:4].clamp_(.01)
    lo = torch.quantile(f[y==0],.5,dim=0)
    hi = torch.quantile(f[y>0],.98,dim=0)
    return dict(weights=w.softmax(0).tolist(), offsets=offsets.tolist(), asfwda=coef.tolist(),
                lower=lo.tolist(), upper=torch.maximum(hi,lo+.1).tolist(),
                fit_positive=int(y.sum()), fit_background=int((y==0).sum()))


def rules(asf, fta, ev, valid, sym, par):
    coef, low, high = (np.asarray(par[k], "f4") for k in ("asfwda", "lower", "upper"))
    args = par["weights"], par["offsets"]
    return dict(dcaf_paper=dcaf(sym[0][1:], sym[1][1:]),
                dcaf_cal_causal=dcaf(ev[-3:], valid[-3:], *args, center=2),
                dcaf_cal_3x3x3=dcaf(sym[0][1:], sym[1][1:], *args),
                asfwda=expit(adaptive(asf,coef))*valid[-1],
                mtg_fta=((fta-low)/(high-low)).clip(0, 1).prod(-1)*valid[-1])


class Guard(nn.Module):
    def __init__(self):
        super().__init__()
        self.entry = nn.Conv2d(21, 24, 1)
        self.blocks = nn.ModuleList(nn.Sequential(
            nn.Conv2d(24, 12, 1), nn.SiLU(), nn.Conv2d(12, 12, 3, padding=1),
            nn.SiLU(), nn.Conv2d(12, 24, 1)) for _ in range(3))
        self.head = nn.Conv2d(24, 1, 1)

    def forward(self, x):
        h = shallow = F.silu(self.entry(x[:, :21]))
        for block in self.blocks:
            h = h+block(h)
        reg = 0.
        if self.training:
            # HWDA approximation with spatial channel moment matching.
            for fn in (torch.mean, torch.std):
                reg = reg+(fn(h, (2, 3))-fn(shallow, (2, 3))).square().mean()
        return self.head(h)[:, 0], reg


class AttnConvBlock(nn.Module):
    """MSSTF 2+2+2 local heads and two pooled global heads, d_model=16."""
    def __init__(self, kernels):
        super().__init__()
        self.embed = nn.Conv2d(4, 16, 1, bias=False)
        self.mix = nn.ModuleList(nn.Sequential(
            nn.Conv2d(16, 12, 1), nn.Conv2d(12, 12, k, padding=k//2,
                                            groups=12, padding_mode="replicate")) for k in kernels)
        self.maps = nn.ModuleList(nn.Sequential(nn.Conv2d(4,4,1), nn.SiLU(),
                                                nn.Conv2d(4,4,1)) for _ in kernels)
        self.query = nn.Conv2d(16,4,1)
        self.kv = nn.Conv2d(16,8,1)
        self.out = nn.Sequential(nn.Conv2d(16,16,1), nn.Dropout(.1))

    def forward(self, x):
        x = self.embed(x)
        n, _, h, w = x.shape
        parts = []
        for mix, gate in zip(self.mix,self.maps):
            q,k,v = mix(x).chunk(3,1)
            parts.append(v*F.dropout(torch.tanh(gate(q*k)/2**.5), .1, self.training))
        def heads(z):
            return z.reshape(n,2,2,-1).transpose(2,3)
        q = heads(self.query(x))
        k,v = self.kv(F.avg_pool2d(x,8,8,ceil_mode=True)).chunk(2,1)
        context = F.scaled_dot_product_attention(q, heads(k), heads(v), dropout_p=.1 if self.training else 0.)
        parts.append(context.transpose(2,3).reshape(n,4,h,w))
        return self.out(torch.cat(parts,1))


class Temporal(nn.Module):
    def __init__(self, multi):
        super().__init__()
        self.multi = multi
        self.position = nn.Parameter(torch.randn(1, 5, 16)*.02)
        self.long = nn.TransformerEncoderLayer(16, 4, 64, .1, "gelu", batch_first=True, norm_first=True)
        if multi:
            self.local = AttnConvBlock((3,3,3))
            self.wide = AttnConvBlock((7,5,3))
            self.short = nn.TransformerEncoderLayer(16, 4, 64, .1, "gelu", batch_first=True, norm_first=True)
            self.entry = nn.Sequential(nn.LayerNorm(16),nn.Linear(16,16),nn.LayerNorm(16))
        else:
            self.entry = nn.Linear(6,16)
        width = 48 if multi else 16
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))

    def forward(self, x):
        n, _, h, w = x.shape
        seq = x[:, 21:].reshape(n*5, 6, h, w)
        missing = seq[:, 5].reshape(n, 5, h*w).transpose(1, 2).reshape(-1, 5) == 0
        missing[:, -1] = False  # avoid all-masked softmax, invalid outputs are discarded
        def tokens(a, length):
            z = a.reshape(n,length,-1,h,w).permute(0,3,4,1,2).reshape(n*h*w,length,-1)
            return self.entry(z)+self.position[:,:length]
        if self.multi:
            seq = seq[:, [3,4,2,5]]
            z = tokens(self.local(seq),5)
        else:
            z = tokens(seq,5)
        long = self.long(z, src_key_padding_mask=missing)[:, -1]
        if self.multi:
            # The official sliding-window reassembly uses only the last triplet for t.
            recent = seq.reshape(n,5,4,h,w)[:,-3:].reshape(n*3,4,h,w)
            local = z[:,-3:]-self.position[:,-3:]+self.position[:,:3]
            wide = tokens(self.wide(recent),3)
            short = self.short(torch.cat((local,wide)), src_key_padding_mask=missing[:,-3:].repeat(2,1))
            long = torch.cat((long, *short[:,-1].chunk(2)), 1)
        return self.head(long).reshape(n, h, w), 0.

def sample_tiles(role, rng, side=16):
    xs, ys, samples = [], [], {"day": [], "night": []}
    for phase, mask, y, inputs, asf, fta, ev, valid, _ in windows(role):
        known = mask & (y >= 0) & valid[-1]
        pos, bg = np.where(known & (y > 0)), np.where(known & (y == 0))
        if role == "fit":
            neg = rng.choice(len(bg[0]), min(len(bg[0]), 384), replace=False)
            idx = tuple(np.r_[a, b[neg]] for a,b in zip(pos, bg))
            samples[phase].append(np.column_stack((y[idx] > 0, ev[-1][idx], asf[idx], fta[idx])))
            starts = []
            for group, limit in ((pos, 4), (bg, 2)):
                for i in rng.choice(len(group[0]), min(len(group[0]), limit), replace=False):
                    starts.append(tuple(int(np.clip(axis[i]-rng.integers(4, side-4), 0, size-side))
                                        for axis,size in zip(group, y.shape)))
        else:
            starts = [(i,j) for i in range(0, y.shape[0], side) for j in range(0, y.shape[1], side)]
        target = np.where(known, (y > 0).astype("i1"), -1)
        for i,j in starts:
            tile = target[i:i+side, j:j+side]
            if not (tile >= 0).any():
                continue
            pad = [(0, side-k) for k in tile.shape]
            ys.append(np.pad(tile, pad, constant_values=-1))
            xs.append(np.pad(inputs[:, i:i+side, j:j+side], [(0,0), *pad]))
    return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys)), samples


def focal(logits, y, alpha):
    label = (y > 0).float()
    ce = F.binary_cross_entropy_with_logits(logits, label, reduction="none")
    loss = torch.where(label > 0, alpha, 1-alpha)*(1-(-ce).exp()).square()*ce
    return (loss*(y >= 0)).sum()/(y >= 0).sum().clamp_min(1)


def fit_net(net, train, early, device, epochs=16, batch=32):
    tx, ty = train
    prevalence = float((ty > 0).sum()/(ty >= 0).sum())
    alpha = float(np.clip(1-prevalence, .5, .995))
    opt = torch.optim.AdamW(net.parameters(), lr=.002)
    best, track = float("inf"), []
    for epoch in range(epochs):
        net.train()
        for idx in torch.randperm(len(tx)).split(batch):
            x, y = tx[idx].to(device), ty[idx].to(device)
            pred, reg = net(x)
            loss = focal(pred, y, alpha)+.0001*reg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.)
            opt.step()
        net.eval()
        with torch.no_grad():
            total = torch.zeros((), device=device)
            for x,y in zip(early[0].split(batch), early[1].split(batch)):
                y = y.to(device)
                total += focal(net(x.to(device))[0], y, alpha)*(y >= 0).sum()
            value = float(total/int((early[1] >= 0).sum()))
        if not np.isfinite(value):
            raise ValueError("Nonfinite early loss")
        track.append(value)
        print(type(net).__name__, epoch+1, value, flush=True)
        if value < best:
            best, at = value, epoch+1
            state = {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
        elif epoch+1-at >= 3:
            break
    net.load_state_dict(state)
    return dict(state=state, meta=dict(early_loss=track, best_epoch=at, patience=3,
                                      alpha=alpha, gamma=2, patches=len(tx)))


@torch.inference_mode()
def predict(net, inputs, device):
    # Bound the pooled spatial attention matrix, keeping an eight-pixel halo.
    _, h, w = inputs.shape
    result = np.empty((h,w), "f4")
    for i in range(0, h, 64):
        for j in range(0, w, 64):
            a, b = max(0,i-8), max(0,j-8)
            x = torch.from_numpy(inputs[None, :, a:i+72, b:j+72]).to(device)
            z = net(x)[0][0].sigmoid().cpu().numpy()
            result[i:i+64, j:j+64] = z[i-a:i-a+64, j-b:j-b+64]
    return result


def train_predict():
    store = mf.STORE/"lit_models"
    store.mkdir(exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(704)
    torch.set_float32_matmul_precision("high")
    rng = np.random.default_rng(704)
    params = store/"rules.json"
    receipt = mf.OUT/"lit_dev_benchmark.json"
    if receipt.exists():
        previous = read(receipt)
        ev.verify(mf.MANIFEST, previous["manifest"])
        for filename, digest in previous["weights"].items():
            ev.verify(store/filename, digest)
    if not params.exists() or any(not (store/(name+".pt")).exists() for name in NETS):
        tx, ty, samples = sample_tiles("fit", rng)
        ex, ey, _ = sample_tiles("early", rng)
        if not params.exists():
            fitted = {phase:fit_rules(sample) for phase,sample in samples.items()}
            params.write_text(json.dumps(fitted, indent=2), encoding="utf8")
    fitted = read(params)
    meta = dict(rules=fitted, seed=704, dcaf_paper=dict(weights=PAPER, threshold=.5, comparison=">"),
                device=torch.cuda.get_device_name() if device=="cuda" else device, torch=str(torch.__version__))
    models = {}
    for i,name in enumerate(NETS):
        torch.manual_seed(704+i)
        net = (Guard() if name == "guard_net" else Temporal(name == "msstf")).to(device)
        path = store/(name+".pt")
        if path.exists():
            record = torch.load(path, map_location="cpu", weights_only=True)
            net.load_state_dict(record["state"])
        else:
            record = fit_net(net, (tx,ty), (ex,ey), device)
            torch.save(record, path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)
        models[name] = net.eval()
        meta[name] = record["meta"]
    scores = {}
    for role in ("calibration", "development"):
        panel = {}
        for phase, mask, _, inputs, asf, fta, evidence, valid, sym in windows(role, symmetric=True):
            out = rules(asf, fta, evidence, valid, sym, fitted[phase])
            for name,net in models.items():
                out[name] = predict(net, inputs, device)*valid[-1]
            for name,z in out.items():
                panel.setdefault(name, []).append(z[mask])
        scores[role] = {name:np.concatenate(parts) for name,parts in panel.items()}
    return scores, meta


def frozen(info, x, m):
    """Replay just the registered dev bank and two predeclared diagnostic companions."""
    ev.verify(ev.OUT/"evaluation.json", "b01bc748a691a66f24fbf0f5c01ee6301bff539456c583010d047e9ddc511e3a")
    lock = read(ev.OUT/"evaluation.json")
    ev.verify(ev.OUT/"selection.json", ev.SELECTION)
    detector = ev.model.Detector(ev.ROOT, "cpu")
    if info["names"] != detector.spec["names"] or lock["selection"] != detector.lock:
        raise ValueError("Changed frozen detector")
    rules = {k:lock["diagnostic_companion"][k] for k in ("diag_r24","diag_r46_regime")}
    required = {member["file"] for r in rules.values() for member in r["policy"]["members"]}
    heads = {}
    for name in required:
        trial = "trial"+name[1:4]+".json"
        path = ev.hole.STORE/trial
        ev.verify(path, detector.spec["trials"][trial])
        record = next(r for r in read(path)["models"] if r["file"] == name)
        if record["sha256"] != lock["weights"][name]:
            raise ValueError(name)
        heads[name] = ev.model.read_head(record),record
    cuts = {"residual": dict(day=0.,night=0.), "subpixel":detector.cutoffs}
    cuts.update({k:dict(day=detector.cutoffs["day"], night=r["cutoff"]) for k,r in rules.items()})
    scores = {k:np.empty(len(x),"f8") for k in cuts}
    for phase in ev.PHASES:
        v = m["day"] == (phase=="day")
        result = ev.score(detector, heads, {"diagnostic_companion":rules}, phase, x[v], m["margin"][v], False)
        for name in scores:
            scores[name][v] = result[name]
    return scores, cuts


def evaluate(scores, cuts, cases, m):
    import csv
    coords = []
    for i,c in enumerate(cases):
        bank.guard("development",c["scan_utc"])
        with np.load(mf.SEQ/(c["name"]+".npz")) as f:
            row,col = np.nonzero(f["native"])
        if len(row) != (m["window"]==i).sum():
            raise ValueError(c["name"])
        coords.append(np.column_stack((row+c["window"]["row"],col+c["window"]["col"])))
    xy = np.concatenate(coords)
    stamps = np.array([c["scan_utc"] for c in cases])[m["window"]]
    rows = []
    for name, score in scores.items():
        if not np.isfinite(score).all() or score.shape != m["y"].shape:
            raise ValueError(name)
        for scheme in ("fixed","global","per_window"):
            parts = {}
            for phase in ev.PHASES:
                use = m["day"] == (phase=="day")
                common = m["y"][use] != -2
                idx = np.flatnonzero(use)[common]
                origin = m["margin"][use] >= 0
                def select(v):
                    s = score[use][v]
                    ref = origin[v]
                    if scheme == "fixed":
                        return s > .5 if name=="dcaf_paper" else s >= cuts[name][phase]
                    if scheme == "global":
                        return ev.top(s,int(ref.sum()))
                    windows = m["window"][use][v]
                    return np.concatenate([ev.top(s[windows==i], int(ref[windows==i].sum()))
                                           for i in np.unique(windows)])
                native = select(slice(None))
                flags = select(common)
                if scheme != "fixed" and (native.sum()!=origin.sum() or flags.sum()!=origin[common].sum()):
                    raise ValueError("Mismatched residual budget")
                iso = m["iso"][idx]
                counts = ev.point.measure(m["y"][idx],iso,flags)
                near = ev.near_hits(xy[idx],stamps[idx],iso,flags)
                counts.update(iso_1cell=int(near.sum()),native_alerts=int(native.sum()),
                              native_rank_common_alerts=int(native[common].sum()),
                              windows=sum(c["phase"]==phase for c in cases))
                parts[phase] = counts
            for phase,r in ev.summarize(parts).items():
                rows.append(dict(dataset="dev",model=name,ranking=scheme,phase=phase,
                                 latency_min=15 if name in ("dcaf_paper","dcaf_cal_3x3x3") else 0,
                                 cutoff=cuts[name].get(phase) if scheme=="fixed" else None,**r))
    # Match every metric of the four frozen systems against the previous signed tables.
    lock = read(ev.OUT/"evaluation.json")
    indexed = {(r["model"],r["ranking"],r["phase"]):r for r in rows}
    checked = 0
    for table in ("summary","equal_budget"):
        path = ev.OUT/(table+".csv")
        ev.verify(path,lock["tables"][table])
        with path.open(encoding="utf8") as f:
            for ref in csv.DictReader(f):
                key = ref["model"],ref.get("ranking","fixed"),ref["phase"]
                if ref["dataset"]!="dev" or key not in indexed:
                    continue
                for k,v in ref.items():
                    if k not in ("dataset","ranking","model","phase") and v:
                        np.testing.assert_allclose(indexed[key][k],float(v),rtol=1e-10,err_msg=str((key,k)))
                checked += 1
    if checked != 48:
        raise ValueError("Missing Stage 4 comparison")
    for row in rows:
        peers = [r for r in rows if (r["phase"],r["ranking"])==(row["phase"],row["ranking"])]
        row["joint_rank"] = 1+sum(r["joint"]>row["joint"] for r in peers)
        row["all_f1_rank"] = 1+sum(r["all_f1"]>row["all_f1"] for r in peers)
    return rows


def benchmark():
    import subprocess
    scores, meta = train_predict()
    _,_,cal = bank.load("calibration")
    cuts = {}
    for name,s in scores["calibration"].items():
        cuts[name] = {}
        for p in ev.PHASES:
            mask = (cal["day"]==(p=="day")) & (cal["y"]!=-2)
            cuts[name][p] = .5 if name=="dcaf_paper" else ev.f1.optimum(cal["y"][mask],s[mask])[0]
    info,x,m = bank.load("development")
    ours, frozen_cuts = frozen(info,x,m)
    cuts.update(frozen_cuts)
    rows = evaluate({**ours,**scores["development"]},cuts,info["cases"],m)
    store = mf.STORE/"lit_models"
    weights = {p.name:sha256(p) for p in [store/"rules.json",*(store/(k+".pt") for k in NETS)]}
    payload = dict(git_base=subprocess.check_output(["git","rev-parse","HEAD"],cwd=mf.data.ROOT,text=True).strip(),
                   source=sha256(Path(__file__)), manifest=sha256(mf.MANIFEST), weights=weights,
                   roster=dict(fit=600,early=14,calibration=20,development=21), thresholds=cuts,
                   frozen_dev_rows_verified=48, training=meta, separate_final_evaluation=False,
                   split_sha256=sha256(mf.data.SPLIT), signal_audit_sha256=sha256(mf.OUT/"multiframe_signal_audit.csv"),
                   fit_sampling="Up to four fire and two background 16x16 patches per fit window. "
                                "Rules use all fit positives and up to 384 sampled backgrounds per window. "
                                "FTA lower/upper bounds: background median and fire p98, minimum width 0.1 K.",
                   protocol="Fixed joint optimum on calibration per phase except frozen methods and paper S>0.5. "
                            "Global and per-window ranks independently match residual on common and native domains. "
                            "Stable raster tie break. Macro averages phase rates. Unknown alerts count as unmatched.",
                   scope="FY-4B adaptations. DCAF equations with paired AGRI channels, shared masks and 15 min cadence. "
                         "ASFWDA and FTA use fitted surrogates. GUARD uses moment alignment without target-domain transfer. "
                         "LEAP and MSSTF use compact attention and 5 observed slots with missing masks. "
                         "MSSTF uses the terminal sliding triplet for t only. Scores are retrospective dev diagnostics.",
                   doi=["10.1016/j.rse.2026.115524","10.1109/TGRS.2026.3661762","10.1016/j.srs.2026.100366",
                        "10.1016/j.rse.2026.115702","10.1109/TGRS.2026.3681799","10.1016/j.jag.2025.104416"],
                   msstf_source_blob="ab36f024517b2dca431e83dddf790faa77360e28",rows=rows)
    content = json.dumps(payload,indent=2,allow_nan=False)
    mf.write_csv("lit_dev_benchmark.csv",rows)
    (mf.OUT/"lit_dev_benchmark.json").write_text(content+"\n",encoding="utf8")
    for r in rows:
        if r["phase"]=="macro":
            print(r["model"], r["ranking"], r["alerts"], r["all_f1"], r["joint"], flush=True)


if __name__=="__main__":
    benchmark()

