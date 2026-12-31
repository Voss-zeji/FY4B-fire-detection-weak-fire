"""One FY-only alert map, evaluated against nested VIIRS power groups."""

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import coverage_confirm as coverage, coverage_data as data, coverage_models as nets


PHASES = ("day", "night")
GROUPS = {"all": 3, "weak": 2, "faint": 1}
WEIGHTS = {"all": .4, "weak": .3, "faint": .3}


def counts(y, issued):
    """-1 unresolved, 0 catalog background, 1/2/3 the three positive FRP bins."""
    y, issued = np.asarray(y), np.asarray(issued)
    if y.shape != issued.shape or issued.dtype != bool or not np.isin(y, [-1, 0, 1, 2, 3]).all():
        raise ValueError("Invalid support or power bins")
    hits = y[issued]
    row = dict(eligible=y.size, alerts=hits.size, bg=int((hits == 0).sum()),
               unknown=int((hits < 0).sum()))
    for group, limit in GROUPS.items():
        row[group+"_ref"] = int(((y > 0) & (y <= limit)).sum())
        row[group+"_tp"] = int(((hits > 0) & (hits <= limit)).sum())
    return row


def metrics(row, *, known=False):
    """Confirmed higher-power matches are excluded, not errors in a lower-power group."""
    fp = row["bg"] + (0 if known else row["unknown"])
    if row["alerts"] != row["all_tp"] + row["bg"] + row["unknown"]:
        raise ValueError("Inconsistent alarm counts")
    values = dict(unmatched=fp)
    for group in GROUPS:
        n, hit = row[group+"_ref"], row[group+"_tp"]
        values[group+"_precision"] = hit / (hit + fp) if hit + fp else None
        values[group+"_recall"] = hit / n if n else None
        values[group+"_f1"] = 2 * hit / (n + hit + fp) if n else None
    values["joint"] = (sum(w * values[g+"_f1"] for g, w in WEIGHTS.items())
                       if all(row[g+"_ref"] for g in GROUPS) else None)
    return values


def optimum(y, scores):
    """Exact descending sweep. Only thresholds admitting a positive can improve F1."""
    if (y.ndim != 1 or y.shape != scores.shape or not np.isfinite(scores).all()
            or not np.isin(y, [-1, 0, 1, 2, 3]).all() or not (y == 1).any()):
        raise ValueError("Calibration requires finite scores and support for all groups")
    positive = y > 0
    cut = np.unique(scores[positive])[::-1]
    other = np.sort(scores[~positive])
    fp = other.size - np.searchsorted(other, cut)
    value = np.zeros_like(cut, dtype=float)
    for group, limit in GROUPS.items():
        ref = np.sort(scores[positive & (y <= limit)])
        hit = ref.size - np.searchsorted(ref, cut)
        value += WEIGHTS[group] * (2 * hit / (ref.size + hit + fp))
    best = value.argmax()  # more conservative cutoff for an exact tie
    return float(cut[best]), float(value[best])


def features(rows, guide):
    """AGRI radiances, masked causal history and local evidence. No target masks."""
    z = nets.features(nets.stack(rows, guide, "cubic", "cpu"))
    q, valid = z[:, 15:16], z[:, 5:6]
    lag, seen = z[:, 21:25], z[:, 25:29]
    mean = z[:, 29:30]
    spread = ((lag - mean).square() * seen).sum(1, keepdim=True) / seen.sum(1, keepdim=True).clamp_min(1)
    context = [nets.physical(z, index)[:, None] for index in (14, 15, 16)]
    context += [spread.sqrt(), F.relu(lag * seen).amax(1, keepdim=True)]
    for size in (3, 9):
        def avg(t):
            return F.avg_pool2d(t, size, 1, size // 2)
        support = avg(valid).clamp_min(.1)
        local = avg(q) / support
        contrast = q - local
        sd = (avg(q.square()) / support - local.square()).clamp_min(0).sqrt()
        context += [contrast, contrast / (.25 + sd), avg(F.relu(q - .5)) / support]
    return torch.cat([z, torch.cat(context, 1).clamp(-6, 6) * valid], 1)


class FireNet(nn.Module):
    """Per-cell evidence with optional convolution or learned spatial gate."""

    def __init__(self, kind, width):
        super().__init__()
        self.kind = kind
        channels = {"spectral": 21, "history": 32, "context": 43, "gated": 43}[kind]
        self.center = nn.Sequential(nn.Conv2d(channels, width, 1), nn.SiLU(),
                                    nn.Conv2d(width, width, 1), nn.SiLU())
        if kind == "gated":
            self.spatial = nn.Conv2d(width, width, 3, padding=1)
            self.gate = nn.Conv2d(width, width, 1)
        self.out = nn.Conv2d(width, 1, 1)

    def forward(self, z):
        h = self.center(z[:, :self.center[0].in_channels]) * z[:, 5:6]
        if self.kind == "gated":
            h = h + self.gate(h).sigmoid() * F.silu(self.spatial(h))
        return self.out(h)[:, 0]


def model(config):
    if config["kind"] in ("local", "dilated", "skip"):
        index = {"local": 7, "dilated": 9, "skip": 12}[config["kind"]]
        return nn.Sequential(SpectralInput(), nets.Head(index))
    return FireNet(config["kind"], config["width"])


class SpectralInput(nn.Module):
    def forward(self, z):
        return z[:, :32]


def folders(root):
    return data.output(root) / "f1", data.storage(root) / "f1"


def guide_for(root):
    frozen = coverage.read_lock(root)
    return {k: np.asarray(v, dtype="f4") for k, v in frozen["guide"].items()}


class Detector(coverage.Detector):
    """Use the existing raw AGRI selector and grid assembly with locked F1 heads."""

    def __init__(self, root):
        out, store = folders(root)
        lock = out / "selection.json"
        self.spec = read(lock)
        self.mode, self.lock = "f1", sha256(lock)
        if (self.spec["model_source"] != sha256(Path(__file__))
                or self.spec["coverage"] != sha256(data.output(root) / "selection.json")):
            raise ValueError("Changed F1 scoring pipeline")
        self.guide = guide_for(root)
        self.cutoffs, self.models = {}, {}
        for phase in PHASES:
            record = self.spec["selected"][phase]
            path = store / record["file"]
            if sha256(path) != record["sha256"]:
                raise ValueError("Changed F1 state")
            net = model(record["config"])
            net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            self.models[phase] = net.eval()
            self.cutoffs[phase] = record["cutoff"]
        self.index = self.spec["selected"]["night"]["round"]
        self.day = dict(index=self.spec["selected"]["day"]["round"])

    @torch.inference_mode()
    def score(self, rows):
        z = features(rows, self.guide)
        return [self.models[c["phase"]](field[None])[0].numpy().astype("f8")
                for (c, _, _), field in zip(rows, z, strict=True)]
