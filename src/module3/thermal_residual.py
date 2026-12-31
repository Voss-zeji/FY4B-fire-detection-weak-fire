"""Causal, locally standardized thermal residuals for the frozen point detector."""

from pathlib import Path
import hashlib

import numpy as np
import torch
from torch.nn import functional as F

from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import (coverage_data as data, f1_train, fire_f1 as f1, isolated_fire as point,
               isolated_train as train, isolated_evaluation as review, peak_boost as boost)


def folders(root):
    return data.output(root)/"thermal_residual", data.storage(root)/"thermal_residual"


def local(x, valid, side, gap=1):
    """Masked outer box, excluding the inner gap x gap square."""
    def box(a, n):
        return a if n == 1 else F.avg_pool2d(a, n, 1, n//2) * n**2
    def ring(a):
        return box(a, side) - box(a, gap)
    count = ring(valid).round().clamp_min(0)
    mean = ring(x*valid)/count.clamp_min(1)
    sd = (ring(x.square()*valid)/count.clamp_min(1) - mean.square()).clamp_min(.025).sqrt()
    ok = (count >= side) & valid.bool()
    delta = torch.where(ok, x-mean, 0.)
    return delta, delta/sd


def residuals(z):
    """Input is the same 43 observed FY fields at fitting and raw inference."""
    v = z[:, 5:6]
    hot = z[:, 13:15]
    # Estimate local noise around, but not inside, a potential fire footprint.
    instant = torch.cat((hot, z[:, 3:5], z[:, 9:13]),1)
    gap, noise = local(instant,v,11,3)
    clipped = instant - gap + gap.clamp(-.6,.6)
    bias, _ = local(clipped,v,11,3)
    clean = instant - clipped + bias
    # Siblings have the same parent radiance, but distinct measured C07.
    valid = F.avg_pool2d(v,2,2)
    sibling = F.avg_pool2d(hot*v,2,2)/valid.clamp_min(.25)
    detail = hot - F.interpolate(sibling,scale_factor=2,mode="nearest")
    # Contrast with the same footprint in earlier scans, masking missing lags.
    seen = z[:,25:29]*v
    lag = z[:,21:25]*seen
    past, scaled = local(lag,seen,9,3)
    mass = seen.sum(1,keepdim=True)
    def average(x):
        return (x*seen).sum(1,keepdim=True)/mass.clamp_min(1)
    previous = average(past)
    variation = average((past-previous).square()).clamp_min(.025).sqrt()
    onset = torch.where(mass>0, gap[:,1:2]-previous, 0.)
    persistent = torch.where(mass>0,torch.minimum(previous,gap[:,1:2]),0.)
    history = [past,scaled,previous,average(scaled),onset,onset/variation,
               persistent,(past>.2).float().sum(1,keepdim=True)]
    # Neighborhood support for both a single hot cell and a diffuse thermal patch.
    maps = torch.cat((F.relu(hot), F.relu(average(lag)), F.relu(onset)),1)
    context = []
    for side in (3,7,15):
        total = F.avg_pool2d(maps*v,side,1,side//2)*side**2
        count = F.avg_pool2d(v,side,1,side//2)*side**2
        context.extend((total/count.clamp_min(1),maps/(total+.1)))
    return torch.cat([gap,noise,clean,detail,*history,*context],1).clamp(-6.,6.)*v


def design(x, kind):
    """Feature families share a fixed ordering, independent of the evaluation domain."""
    base = boost.columns("complete")
    compact = boost.columns("contrast")
    spatial, time, context = list(range(58,84)),list(range(84,98)),list(range(98,122))
    indices = {"spectral":base+spatial, "temporal":base+time, "support":compact+context,
               "combined":base+spatial+time+context, "relative":compact+spatial+time+context,
               "local":boost.columns("center")+spatial+time}
    if x.shape[1] != 122:
        raise ValueError("Changed FY input channels")
    return np.ascontiguousarray(x.numpy()[:,indices[kind]])


def combine(new, previous, parent, recipe):
    return new + recipe["previous"]*previous + recipe["parent"]*parent


class Detector(boost.Detector):
    """Route each phase through its accepted residual or the unchanged point branch."""

    def __init__(self,root):
        super().__init__(root)
        out,store = folders(root)
        lock = out/"selection.json"
        spec = read(lock)
        if spec["source"] != sha256(Path(__file__)) or spec["incumbent"] != self.lock:
            raise ValueError("Changed residual or incumbent")
        self.lock, self.mode = sha256(lock),"residual"
        self.heads = spec["selected"]
        self.residual = {}
        self.parent_cuts = dict(self.cutoffs)
        for p,h in self.heads.items():
            if not h["round"]:
                continue
            path = store/h["file"]
            if sha256(path) != h["sha256"]:
                raise ValueError("Residual weight drift")
            self.residual[p] = boost.load(path)
            self.cutoffs[p] = h["policy"]["cutoff"]
        self.day = dict(index=self.heads["day"]["round"])
        self.index = self.heads["night"]["round"]

    def select(self,raw,a,maps,domain,k,phase,stats,*,window):
        selected = super().select(raw,a,maps,domain,k,phase,stats,window=window)
        if phase in self.residual:
            stats["branch"] = "thermal_residual"
        return selected

    @torch.inference_mode()
    def score(self, rows):
        result = []
        for row in rows:
            p = row[0]["phase"]
            old = super().score([row])[0]
            if p not in self.residual:
                result.append(old)
                continue
            record = self.heads[p]
            z = f1.features([row],self.guide)
            x = torch.cat((point.evidence(z),residuals(z)),1)[0].flatten(1).T
            prior = self.previous.models[p](z)[0].numpy()-self.previous.cutoffs[p]
            parent = old.astype("f4")-self.parent_cuts[p]
            values = self.residual[p].inplace_predict(design(x,record["config"]["view"]),predict_type="margin")
            s = combine(values.reshape(old.shape),prior,parent,record["policy"])
            if not np.isfinite(s).all():
                raise ValueError("Invalid residual score")
            result.append(s.astype("f8"))
        return result


def prepare(root, archive, detector):
    """Reuse the original target loader, ordered masks and checked training windows."""
    out, _ = point.folders(root)
    prior = read(out/"protocol.json")
    split = read(data.output(root)/"split.json")
    if prior["split"] != sha256(data.output(root)/"split.json") or prior["trainer"] != sha256(Path(train.__file__)):
        raise ValueError("Changed registered base")
    groups = {}
    for role in ("fit","early","calibration","development"):
        old = f1_train.Panel(root,role,detector.guide,"cpu")
        cases = [z["case"] for z in split["windows"] if z["role"] == role]
        groups[role] = list(zip(cases,old.x.split(1),old.y,strict=True))
    for role,row,y,digest in train.extra_rows(root,archive):
        z = f1.features([row],detector.guide)
        expected = prior["extra"][row[0]["name"]]
        if expected != dict(role=role,cache=digest,features=hashlib.sha256(z.numpy().tobytes()).hexdigest()):
            raise ValueError("Changed registered observations")
        groups[role].append((row[0],z,y))
    result = {}
    for role,tiles in groups.items():
        p = train.Panel(role,tiles,detector.previous)
        if prior["panels"][role] != dict(dates=p.dates,windows=p.names,baseline=p.baseline):
            raise ValueError("Changed cohort or scoring support")
        p.reference = np.zeros_like(p.prior)
        for phase,m in p.masks.items():
            p.reference[m] = review.fixed_scores(p,phase,detector)[m]
            if role=="development" and p.measure(phase,p.reference[m]>=0) != detector.routing["selected"][phase]["dev"]:
                raise ValueError("Incumbent result changed")
        additional = [residuals(z)[0].permute(1,2,0)[y!=-2] for _,z,y in tiles]
        p.x = torch.cat((p.x,torch.cat(additional)),1)
        if not torch.isfinite(p.x).all():
            raise ValueError("Missing residuals")
        result[role] = p
        print(role, len(p.names), len(p.y), p.x.shape[1],flush=True)
    return result
