"""Native FY point-source evidence and a detector with a separate weak-center head."""

from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch import nn
from torch.nn import functional as F

from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import coverage_data as data, fire_f1 as f1


def folders(root):
    return data.output(root) / "isolated", data.storage(root) / "isolated"


def isolated(cases, labels):
    """Count 0–10 MW neighbors across owned tiles in each scan, including the center."""
    scans = {}
    result = [np.zeros(y.shape, bool) for y in labels]
    for i, (case, y) in enumerate(zip(cases, labels, strict=True)):
        rows, cols = np.nonzero((y == 1) | (y == 2))
        win = case["window"]
        group = scans.setdefault((case["scan_utc"], case["phase"]), {})
        for r, c in zip(rows, cols, strict=True):
            key = (win["row"] + r, win["col"] + c)
            if key in group:
                raise ValueError("Duplicate weak reference in one scan")
            group[key] = (i, r, c)
    for group in scans.values():
        if not group:
            continue
        xy = list(group)
        neighbors = cKDTree(xy).query_ball_point(xy, 2, p=np.inf, return_length=True)
        for (i, r, c), n in zip(group.values(), neighbors, strict=True):
            result[i][r, c] = n == 1 and labels[i][r, c] == 1
    return result


def measure(y, iso, active):
    result = f1.counts(y, active)
    if iso.dtype != bool or iso.shape != y.shape or (iso & (y != 1)).any():
        raise ValueError("Invalid isolated weak-center targets")
    result.update(iso_ref=int(iso.sum()), iso_tp=int((iso & active).sum()))
    return result


def statistics(counts):
    n, h = counts["iso_ref"], counts["iso_tp"]
    rates = f1.metrics(counts)
    return dict(**counts, **rates, iso_recall=h/n if n else None,
                iso_f1=2*h/(n+h+rates["unmatched"]) if n else None,
                known_joint=f1.metrics(counts, known=True)["joint"])


def evidence(z):
    """Add leave-center-out point contrast, optical residuals and masked lag consistency."""
    valid = z[:, 5:6]
    heat, color = z[:, 14:15], z[:, 13:14]
    lag, seen = z[:, 21:25], z[:, 25:29]
    count = seen.sum(1, keepdim=True)
    extra = []
    for size in (3, 9):
        def ring(value):
            return F.avg_pool2d(value, size, 1, size//2) * size**2 - value
        support = ring(valid).round().clamp_min(0)
        x = torch.cat((heat, color), 1)
        avg = ring(x) / support.clamp_min(1)
        var = ring(x.square()) / support.clamp_min(1) - avg.square()
        extra.append(torch.where(support >= size, (x-avg)/var.clamp_min(.035).sqrt(), 0.))
        if size == 3:
            # Exclude the center when testing whether a hotter neighbor dominates it.
            masked = torch.where(valid.bool(), color, -20.)
            pad = F.pad(masked, (1,1,1,1), value=-20.)
            peak = torch.stack([pad[:, :, i:i+z.size(2), j:j+z.size(3)]
                                for i in range(3) for j in range(3) if (i,j) != (1,1)]).amax(0)
            extra.extend([torch.where(support > 0, color-peak, 0.), F.relu(peak)])
        else:
            opt = z[:, 9:13]
            extra.append(torch.where(support >= 8, opt - ring(opt)/support.clamp_min(1), 0.))
    mean = z[:, 29:30]
    variance = ((lag-mean).square()*seen).sum(1, keepdim=True) / count.clamp_min(1)
    trend = (lag[:, :3]-lag[:, 1:])*seen[:, :3]*seen[:, 1:]
    extra += [torch.where(count >= 2, (heat-mean)/variance.clamp_min(.04).sqrt(), 0.),
              ((lag > .25)*seen).sum(1, keepdim=True)/4, (heat-lag[:, :1])*seen[:, :1],
              trend.mean(1, keepdim=True), (color-heat)]
    return torch.cat((z, torch.cat(extra, 1).clamp(-5, 5)*valid), 1)


class PointHeads(nn.Module):
    """Score any fire and a low-power center separately using a shared FY representation."""

    def __init__(self, config):
        super().__init__()
        w = config["width"]
        self.kind = config["kind"]
        self.base = nn.Sequential(nn.Linear(58, w), nn.SiLU(), nn.Linear(w, w), nn.SiLU())
        self.all = nn.Linear(w, 1)
        self.point = nn.Sequential(nn.Linear(w+15, w//2), nn.SiLU(), nn.Linear(w//2, 1))
        if self.kind == "gated":
            self.gate = nn.Linear(15, w)
        if self.kind == "residual":
            self.skip = nn.Linear(58, w, bias=False)

    def forward(self, x):
        h = self.base(x)
        if self.kind == "residual":
            h = h + self.skip(x)
        a = self.all(h)
        if self.kind == "gated":
            h = h * (2 * self.gate(x[:, 43:]).sigmoid())
        b = self.point(torch.cat((h, x[:, 43:]), 1))
        return torch.cat((a,b), 1)


def combine(logits, prior, policy):
    mix = policy["mix"]
    return (1-mix)*logits[:, 0] + mix*logits[:, 1] + policy["prior"] * prior


class Detector(f1.Detector):
    """Share the locked FY feature extraction, native selection and product grid."""

    def __init__(self, root):
        self.previous = f1.Detector(root)
        self.guide = self.previous.guide
        out, store = folders(root)
        lock = out / "selection.json"
        self.spec, self.lock, self.mode = read(lock), sha256(lock), "isolated"
        if self.spec["baseline"] != self.previous.lock or self.spec["source"] != sha256(Path(__file__)):
            raise ValueError("Different baseline or point model code")
        self.models, self.cutoffs = {}, {}
        for phase, record in self.spec["selected"].items():
            path = store / record["file"]
            if sha256(path) != record["sha256"]:
                raise ValueError("Changed point weights")
            net = PointHeads(record["config"])
            net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            self.models[phase] = net.eval()
            self.cutoffs[phase] = record["cutoff"]
        self.index = self.spec["selected"]["night"]["round"]
        self.day = dict(index=self.spec["selected"]["day"]["round"])

    @torch.inference_mode()
    def score(self, rows):
        result = []
        for c, a, ctx in rows:
            p = c["phase"]
            z = f1.features([(c,a,ctx)], self.guide)
            x = evidence(z)[0].flatten(1).T.contiguous()
            old = self.previous.models[p](z)[0].flatten().numpy() - self.previous.cutoffs[p]
            logits = self.models[p](x).numpy()
            score = combine(logits, old, self.spec["selected"][p])
            if not np.isfinite(score).all():
                raise ValueError("Missing point-source scores")
            result.append(score.reshape(a["eligible"].shape).astype("f8"))
        return result
