"""Rank FY thermal peaks inside the last accepted detector's native alert budget."""

from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import (coverage_data as data, fhs_context, fire_f1 as f1, fusion,
               isolated_fire as point, peak_boost as boost, thermal_residual as thermal,
               residual_review)


def folders(root):
    return data.output(root)/"budget", data.storage(root)/"budget"


def footprint(z):
    """Compare center and shifted thermal footprints in current and preceding scans."""
    v = z[:,5:6]
    lag,seen = z[:,21:25],z[:,25:29]*v
    n = seen.sum(1,keepdim=True)
    history = (lag*seen).sum(1,keepdim=True)/n.clamp_min(1)
    fields = torch.cat([z[:,13:15],history],1)
    ok = torch.cat((v,v,(n>0).float()),1)
    # Relative location within the point spread matters when two adjacent cells compete.
    ring = []
    valid = []
    pad = F.pad(fields,(1,1,1,1))
    mask = F.pad(ok,(1,1,1,1))
    for dy,dx in ((0,1),(1,0),(1,2),(2,1),(0,0),(0,2),(2,0),(2,2)):
        ring.append(pad[:,:,dy:dy+z.size(2),dx:dx+z.size(3)])
        valid.append(mask[:,:,dy:dy+z.size(2),dx:dx+z.size(3)])
    a,w = torch.stack(ring),torch.stack(valid)
    def avg(sl):
        return (a[sl]*w[sl]).sum(0)/w[sl].sum(0).clamp_min(1)
    cross, diag = avg(slice(4)),avg(slice(4,None))
    opposing = torch.minimum(a[:4],a[:4].flip(0))
    support = (w[:4]*w[:4].flip(0))
    saddle = torch.where(support.bool(),opposing,0.).amax(0)
    rank = (((fields>a)*w).sum(0)+.5*((fields==a)*w).sum(0))/w.sum(0).clamp_min(1)
    features = [fields-cross,cross-diag,fields-saddle,rank,fields+.5*cross+.25*diag]
    for size in (5,13):
        def pool(x):
            return F.avg_pool2d(x,size,1,size//2)*size**2
        count = (pool(ok)-ok).round()
        h = F.relu(fields-.15)*ok
        surroundings = (pool(h)-h)/count.clamp_min(1)
        fraction = (pool((h>.3).float())-(h>.3).float())/count.clamp_min(1)
        features.extend((h/(.15+surroundings.clamp_min(0)),fraction))
    signals = [value*ok for value in features]
    # A causal lag profile gives separate persistence, cooling and sudden-onset signals.
    current = fields[:,1:2]
    delta = (current-lag)*seen
    signals.extend((delta,torch.minimum(current,lag)*seen,torch.maximum(delta, -delta).sum(1,keepdim=True)/n.clamp_min(1)))
    return torch.cat(signals,1).clamp(-6.,6.)*v


@torch.inference_mode()
def features(row, guide):
    z = f1.features([row],guide)
    x = torch.cat((point.evidence(z),thermal.residuals(z),footprint(z)),1)
    if x.size(1)!=158 or not torch.isfinite(x).all():
        raise ValueError("Changed or nonfinite observed fields")
    return x[0].permute(1,2,0).contiguous().numpy()


def matrix(x,view):
    if view=="full":
        return x
    keep = {"shape": [*range(43,58),*range(122,158)],
            "relative": [*boost.columns("contrast"),*range(58,158)],
            "center": [*boost.columns("center"),*range(58,84),*range(122,158)],
            "lag": [*range(13,32),*range(84,98),*range(122,158)],
            "optical": [*range(21),*range(43,84),*range(122,158)]}
    return np.ascontiguousarray(x[:,keep[view]])


def select_budget(parent, score, fraction=1., reserve=0., peaks=None):
    """Stable native-domain selection. Reserve a fraction for independently ranked peaks."""
    if (parent.dtype!=bool or parent.ndim!=1 or score.shape!=parent.shape
            or not np.isfinite(score).all() or not 0 < fraction <= 1 or not 0 <= reserve <= 1):
        raise ValueError("Invalid alert budget or rank")
    k = int(np.ceil(fraction*int(parent.sum())))
    chosen = np.zeros_like(parent)
    if k:
        slots = int(k*reserve)
        chosen[np.argsort(-score,kind="stable")[:k-slots]] = True
        if slots:
            if peaks is None or peaks.shape != parent.shape or not np.isfinite(peaks).all():
                raise ValueError("Missing specialist evidence")
            ids = np.flatnonzero(~chosen)
            chosen[ids[np.argsort(-peaks[ids],kind="stable")[:slots]]] = True
    return chosen


def decide(parent, margin, x, policy):
    # The independent score favors compact color and C07 peaks rather than broad hot surfaces.
    strength = x[:,15] + .35*x[:,44] + .4*x[:,122] + .25*x[:,53]
    score = margin + policy["prior"]*parent + policy["peak"]*strength
    specialist = .6*margin + strength + .35*x[:,45] - .3*x[:,33]
    flags = select_budget(parent>=0, score, policy["fraction"],policy["reserve"],specialist)
    return flags,score


class Detector:
    family = "coverage"
    mode = "budget"
    threshold = True

    def __init__(self,root):
        out, store = folders(root)
        path = out/"selection.json"
        self.spec = read(path)
        self.lock = sha256(path)
        self.parent = residual_review.locked(root)
        if self.spec["parent"]!=self.parent.lock or self.spec["source"]!=sha256(Path(__file__)):
            raise ValueError("Budget model provenance mismatch")
        self.models = {}
        for p,r in self.spec["selected"].items():
            if r["round"]:
                file = store/r["file"]
                if sha256(file)!=r["sha256"]:
                    raise ValueError("Changed budget model")
                self.models[p] = boost.load(file)

    def predict(self,row,domain):
        p = row[0]["phase"]
        score = self.parent.score([row])[0]
        old = domain & (score>=self.parent.cutoffs[p])
        if p not in self.models or not old.any():
            return old.copy(),score,old
        head = self.spec["selected"][p]
        x = features(row,self.parent.guide)[domain]
        margin = self.models[p].inplace_predict(matrix(x,head["config"]["view"]),predict_type="margin")
        mask, value = decide(score[domain]-self.parent.cutoffs[p],margin,x,head["policy"])
        out = np.zeros_like(domain)
        out[domain],score[domain] = mask,value
        return out,score,old

    def select(self,raw,a,maps,domain,k,phase,stats,*,window):
        ctx = fhs_context.thermal(raw.scan,window,(8,13,14),None)[0]
        ctx["optical"] = a["reflectance"] if phase=="day" else np.full((4,*domain.shape),np.nan)
        view = {key:a[key] for key in ("eligible","edge","temporal")}
        view["temperature"] = raw.c07.temperature
        view.update({"c13_"+key:value for key,value in vars(raw.c13).items()})
        active,plane,old = self.predict((dict(phase=phase),view,ctx),domain)
        stats.update(coverage_lock=self.lock, pool=int(domain.sum()),cutoff="",
                     parent_alerts=int(old.sum()), selected_round=self.spec["selected"][phase]["round"])
        native = fusion.selection(fusion.budget(maps,domain,k),{},"native",0.)[0]
        return active,plane,native
