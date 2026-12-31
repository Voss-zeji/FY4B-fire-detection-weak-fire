"""Label-free dual blind-spot inversion, morphology, and frozen 2 km inference."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import bg_predictor as ssl, subpixel_inversion as phys, subpixel_ssl as hole


def backgrounds(device):
    one, noise = ssl.load(device)
    three, other = hole.load(device)
    if noise != other:
        raise ValueError("Inconsistent noise floor")
    return one, three, noise


def morphology(z, valid):
    v = phys.neighbors(valid, 3, 1)
    q = phys.neighbors(z, 3, 1)
    n = v.sum(-1)
    cross = [1, 3, 4, 6]
    diag = [0, 2, 5, 7]
    saddle = q.masked_fill(~v, -torch.inf).amax(-1)
    peaks = dict(rank=((q < z[..., None]) & v).sum(-1)/n.clamp_min(1),
                 cross=phys._mean(q[..., cross], v[..., cross])-phys._mean(q[..., diag], v[..., diag]),
                 saddle=torch.where(n>0, z-saddle, 0.), local=z-phys._mean(q, v))
    heat = z.relu()*valid
    for size in (5, 13):
        mass = F.avg_pool2d(heat[None], size, 1, size//2)[0]*size**2
        peaks[f"iso{size}"] = heat/(mass+.1)
        peaks[f"mean{size}"] = mass/size**2
    return peaks


@torch.inference_mode()
def features(a, models):
    """H x W x F. The classifier receives observation fields only, before ownership masking."""
    one, three, noise = models
    device = next(three.parameters()).device
    x = phys.tile(a, device)
    t, b, v = x["c07"].clamp_min(150.), x["c13"], x["valid"]
    c = phys.analytical(x, noise)
    maps = {}
    for tag, model, f in (("h3", three, hole.encode(x, c)), ("h1", one, ssl.encode(x))):
        for mode in ("off", "full"):
            mu, sd = ssl.predict(model, f, noshort=mode=="off")
            inversion = phys.invert(t, mu, sd, x["area"], noise)
            inversion["nedt"] = phys.nedt(mu, noise)
            maps.update({f"{tag}_{mode}_{k}":z for k,z in inversion.items()})
    for mode in ("off", "full"):
        for name, field, sign in (("mu", "bg", -1), ("z", "z_fire", 1), ("dt", "delta_t", 1)):
            maps[f"contrast_{mode}_{name}"] = sign*(maps[f"h3_{mode}_{field}"]-maps[f"h1_{mode}_{field}"])
    maps.update(phys.discrimination(x, a, c, maps["h3_off_delta_r"]))
    maps.update(c)
    maps.update(md_count=x["md_count"], dt_md=t-c["bg"], dt_space=t-c["spatial"],
                z_space=(t-c["spatial"])/torch.hypot(c["sigma_spatial"], phys.nedt(c["spatial"],noise)),
                t07=t, t13=b, split=b-x["c14"], area=x["area"], sza=x["sza"], vza=x["vza"],
                edge=x["edge"], rail=x["c07_rail"], valid=v, lag_count=x["lag_valid"].sum(0))
    for j, sd in enumerate(x["md_robust_std"]):
        maps[f"md_sd{j}"] = sd
    for j, band in enumerate(x["optical"]):
        ok = x["optical_valid"][j] & v
        mean = phys._mean(phys.neighbors(band, 11, 3), phys.neighbors(ok, 11, 3))
        maps[f"opt{j}"] = band*ok
        maps[f"opt_diff{j}"] = (band-mean)*ok
    for key in ("h3_off_z_fire", "h3_off_z_r", "z_md"):
        maps.update({f"{key}_{k}":s for k,s in morphology(maps[key],v).items()})
    # Compact FY-only view shared by expansion and raw tiles, with no fitted legacy margin.
    for name, field in (("color", t-b), ("heat", t)):
        for size in (3, 7, 11):
            hole_size = 3 if size==11 else 1
            valid = phys.neighbors(v, size, hole_size)
            ring = phys._mean(phys.neighbors(field, size, hole_size), valid)
            maps[f"fy_{name}{size}"] = torch.where(valid.any(-1), field-ring, 0.)
    old = torch.as_tensor(a["temporal"], device=device).float()
    seen = old[4:] > 0
    values = torch.where(seen, old[:4]*8, 0.)
    mean = values.sum(0)/seen.sum(0).clamp_min(1)
    maps.update(lag_fy_count=seen.sum(0), lag_fy_mean=mean,
                lag_fy_sd=(((values-mean).square()*seen).sum(0)/seen.sum(0).clamp_min(1)).sqrt(),
                lag_fy_onset=(maps["fy_heat11"]-mean)*seen.any(0))
    for j in range(4):
        maps[f"lag_fy_{j}"] = values[j]
        maps[f"lag_raw_{j}"] = (t-x["lag_c07"][j])*x["lag_valid"][j]
    result = torch.stack(list(maps.values()), -1).float()
    if not result.isfinite().all():
        raise ValueError("Nonfinite FY inputs")
    return tuple(maps), result.cpu().numpy()


def mask_history(x, names, rows):
    """Replace *all* short-history channels in-place with their actual ablated values."""
    for j, key in enumerate(names):
        if "_full_" in key:
            x[rows, j] = x[rows, names.index(key.replace("_full_", "_off_"))]
        elif key.startswith("lag_"):
            x[rows, j] = 0



class FireHeads(nn.Module):
    """Gated residual network with all, faint and isolated-faint logits."""

    def __init__(self, width, n, gated, blocks=3, dropout=.1):
        super().__init__()
        self.register_buffer("center", torch.zeros(n))
        self.register_buffer("scale", torch.ones(n))
        self.entry = nn.Linear(n, width)
        self.blocks = nn.ModuleList(nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Dropout(dropout),
                                                  nn.Linear(width, width)) for _ in range(blocks))
        self.gates = nn.ModuleList(nn.Linear(width, width) for _ in self.blocks) if gated else None
        self.out = nn.Linear(width, 3)

    def forward(self, x):
        h = F.silu(self.entry(((x-self.center)/self.scale).clamp(-8, 8)))
        for i, block in enumerate(self.blocks):
            y = block(h)
            if self.gates is not None:
                y = self.gates[i](h).sigmoid()*y
            h = h + y
        return self.out(h)


def columns(names, view):
    """Keep no-history views strictly free of time-lag channels."""
    def include(k):
        if view=="new":
            return not k.startswith(("fy_", "lag_fy_"))
        if view=="off":
            return "_full_" not in k and not k.startswith("lag_")
        if view=="relative":
            return k not in ("sza","vza","t07","t13","area","bg","spatial","ring13","ring11","trimmed") and not k.endswith("_bg")
        if view=="compact":
            return (k.startswith(("contrast_","fy_","lag_","opt_diff","h3_off_z_","z_md"))
                    or k.endswith(("_z_fire","_z_r","_delta_t","_sigma_bg")) or
                    k in ("c08_mismatch","sibling_excess","md_count","split_anomaly","edge","sza","ratio13","z_space"))
        if view=="all":
            return True
        raise ValueError(view)
    return [i for i,k in enumerate(names) if include(k)]


def read_head(record, device="cpu"):
    from module1.viirs_clear_support import sha256
    from . import peak_boost
    path = hole.STORE/record["file"]
    if sha256(path)!=record["sha256"]:
        raise ValueError("Changed subpixel weights")
    if path.suffix==".ubj":
        return peak_boost.load(path)
    cfg = record["config"]
    model = FireHeads(cfg["width"], len(record["cols"]), cfg["gated"],
                      cfg.get("blocks",3), cfg.get("dropout",.1))
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.to(device).eval()


@torch.inference_mode()
def predict(head, record, x):
    data = np.ascontiguousarray(x[:,record["cols"]])
    if isinstance(head, FireHeads):
        device = next(head.parameters()).device
        z = torch.cat([head(batch.to(device)) for batch in torch.from_numpy(data).split(32768)])
        return z.cpu().numpy()
    return head.inplace_predict(data, predict_type="margin")[:,None]


def usable_history(x, names):
    return (x[:,names.index("lag_count")]>=2) & (x[:,names.index("lag_fy_count")]>=2)


def combine(scores, policy, x, names, parent=None):
    """Combine calibration-scaled margins only. No spatial quota or tile percentile."""
    if not policy["members"]:
        return parent
    usable = usable_history(x,names)
    total, mass = 0., 0.
    for member in policy["members"]:
        values = scores[member["file"]].astype("f8")
        score = (values*np.asarray(member["heads"])).sum(1)
        weight = member["weight"]
        gate = member["gate"]
        scaled = (score-member["center"])/member["scale"]
        if gate in ("poor","rich"):
            weight = weight*(usable if gate=="rich" else ~usable)
            if gate=="poor":
                scaled += member.get("bias",0.)
        elif gate in ("missing","full"):
            short = x[:,names.index("lag_count")]
            days = x[:,names.index("md_count")]
            lack = (1-short/4)*(.6+.4*np.minimum(days/3,1))
            weight = weight*(.15+(lack if gate=="missing" else 1-lack))
        elif gate:
            raise ValueError("Unknown history gate")
        total = total + weight*scaled
        mass = mass + weight
    if np.any(mass<=0):
        raise ValueError("Uncovered history regime")
    value = total/mass
    if policy["prior"]:
        w = usable * policy["prior"]
        value = (1-w)*value + w*np.where(usable,parent,0.)/policy["parent_scale"]
    if not np.isfinite(value).all():
        raise ValueError("Invalid model score")
    return value



class Detector:
    """Frozen, autonomous phase thresholds. The native count only describes the comparison layer."""

    family = "coverage"
    mode = "subpixel"
    threshold = True

    def __init__(self, root, device=None):
        from pathlib import Path
        from module1.viirs_clear_support import sha256
        from module2.ranking_replay import read
        from . import coverage_data, phase_selection, subpixel_review as review
        path = coverage_data.output(root)/"subpixel_bg"/"selection.json"
        self.spec, self.lock = read(path), sha256(path)
        if (self.spec["source"]!=sha256(Path(__file__)) or self.spec["ssl_source"]!=sha256(Path(hole.__file__))
                or self.spec["raw_source"]!=sha256(Path(review.__file__))
                or self.spec["hole1"]!=sha256(ssl.WEIGHTS) or self.spec["hole3"]!=sha256(hole.WEIGHTS)):
            raise ValueError("Changed frozen subpixel pipeline")
        self.selected = self.spec["selected"]
        self.cutoffs = {p:r["cutoff"] for p,r in self.selected.items()}
        self.parent = None
        if any(h["policy"]["prior"] for h in self.selected.values()):
            self.parent = phase_selection.Detector(root)
            if self.parent.lock!=self.spec["residual"]:
                raise ValueError("Residual dependency changed")
        self.weights = self.spec["weights"]
        self.heads = {k:read_head(r) for k,r in self.weights.items()}
        self.models = backgrounds(device or ("cuda" if torch.cuda.is_available() else "cpu")) if self.heads else None

    def score_matrix(self, phase, x, margin=None):
        rule = self.selected[phase]["policy"]
        if rule["prior"] and margin is None:
            raise ValueError("Missing frozen residual input")
        scores = {r["file"]:predict(self.heads[r["file"]],self.weights[r["file"]],x)
                  for r in rule["members"]}
        return combine(scores,rule,x,self.spec["names"],margin)

    def score_tile(self, phase, fields, legacy=None):
        shape = fields["eligible"].shape
        margin = None
        if self.selected[phase]["policy"]["prior"]:
            if legacy is None or legacy[0]["phase"]!=phase:
                raise ValueError("Missing FY reference view")
            margin = (self.parent.score([legacy])[0]-self.parent.cutoffs[phase]).ravel()
        if not self.selected[phase]["policy"]["members"]:
            return margin.reshape(shape)
        keys,x = features(fields,self.models)
        if list(keys)!=self.spec["names"]:
            raise ValueError("Different FY columns")
        return self.score_matrix(phase,x.reshape(-1,len(keys)),margin).reshape(shape)

    def select(self,raw,a,maps,domain,k,phase,stats,*,window,scenes):
        from . import fhs_context, fusion, multiday as md, subpixel_review as review
        if not scenes or raw.scan.start not in scenes or scenes[raw.scan.start][0].fine.name!=raw.scan.fine.name:
            raise ValueError("Unregistered raw scene")
        case = dict(phase=phase,window=vars(window),scan_utc=raw.scan.start.isoformat())
        cache = md.raw_cache()
        fields = review.observation(case,scenes,cache,training=case["scan_utc"][:10] in md.FIT)
        fields.update({key:a[key] for key in ("md_count","md_median","md_robust_std")})
        if not np.array_equal(fields["c07"][domain],raw.c07.temperature[domain]):
            raise ValueError("Raw C07 mismatch")
        legacy = None
        if self.selected[phase]["policy"]["prior"]:
            ctx = fhs_context.thermal(raw.scan,window,(8,13,14),cache)[0]
            ctx["optical"] = a["reflectance"] if phase=="day" else np.full((4,*domain.shape),np.nan)
            view = {key:a[key] for key in ("eligible","edge","temporal")}
            view["temperature"] = raw.c07.temperature
            view.update({"c13_"+key:v for key,v in vars(raw.c13).items()})
            legacy = case,view,ctx
        plane = self.score_tile(phase,fields,legacy)
        cutoff = self.cutoffs[phase]
        stats.update(coverage_lock=self.lock,pool=int(domain.sum()),cutoff=cutoff,
                     selected_round=self.selected[phase]["round"])
        native = fusion.selection(fusion.budget(maps,domain,k),{},"native",0.)[0]
        return domain & (plane>=cutoff),plane,native

