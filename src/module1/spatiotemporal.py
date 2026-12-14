"""Localize native fire evidence with a chronological five-step filter and a spatial head."""

import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import __main__ as native, daylight, daylight_calibration, fire_ranking, heat_localization
from . import local_calibration, night_calibration, night_consensus, temporal_detection as temporal
from .control_calibration import fit_threshold
from .native_validation import save
from .rule import parent_to_child
from .viirs_clear_support import sha256


METHODS = ("anchor", "single", "series", "mask_only", "joint", "increment", "recovered", "focused")


def signals(a, phase):
    """The five lags use the same pixel. Space convolutions see current imagery only."""
    valid = a["eligible"]
    current = temporal.night_inputs(a)[0]
    fine = a["fine"]
    t = fine[0]*20 + 295
    local = fire_ranking.contrasts(t, valid)[2]
    # Only approximate current contrast if its normal ring is insufficient. Retain the missing flag.
    anomaly = np.where(np.isfinite(a["spatial"]), fine[1]*8, local)
    if phase == "day":
        optical, usable = daylight.reflection_control(a, a["reflectance"])
        current = np.concatenate((current, optical, usable[..., None]), axis=-1)
    past, available = np.split(a["temporal"], 2)
    observed = valid & np.isfinite(past) & (available > 0)
    history = np.where(observed, past*8, 0.)
    series = np.concatenate((history[::-1], np.where(valid, anomaly, 0.)[None]))
    flags = np.concatenate((observed[::-1], valid[None]))
    seq = np.stack((np.clip(series/4, -4, 6), flags), axis=1).astype("f4")
    features = np.concatenate((current, valid[..., None]), axis=-1)
    return np.where(valid[None], features.transpose(2, 0, 1), 0.).astype("f4"), seq


class HeatMap(nn.Module):
    """Two valid 1-D convolutions ending at the current sample, without future padding."""

    def __init__(self, width):
        super().__init__()
        self.center = nn.Sequential(nn.Conv2d(width, 16, 1), nn.SiLU())
        self.context = nn.Sequential(nn.Conv2d(16, 16, 3, padding=1), nn.SiLU(),
                                     nn.Conv2d(16, 8, 3, padding=1), nn.SiLU())
        self.time = nn.Sequential(nn.Conv1d(2, 8, 3), nn.SiLU(), nn.Conv1d(8, 8, 3), nn.SiLU())
        self.head = nn.Sequential(nn.Conv2d(32, 16, 1), nn.SiLU(), nn.Conv2d(16, 1, 1))

    def forward(self, image, sequence, mode):
        hidden = self.center(image[None])
        height, width = image.shape[1:]
        if mode == "single":
            state = image.new_zeros(1, 8, height, width)
        else:
            track = sequence.permute(2, 3, 1, 0).reshape(height*width, 2, 5)
            if mode == "mask_only":
                track = track.clone()
                track[:, 0, :-1] = 0.
            elif mode != "series":
                raise ValueError("Unexpected temporal input")
            state = self.time(track).reshape(height, width, 8).permute(2, 0, 1)[None]
        return self.head(torch.cat((hidden, self.context(hidden), state), 1))[0, 0]


def location_loss(logits, valid, positive, background, weak):
    """A multi-positive spot can assign mass to any confirmed cell. Unknowns are not background."""
    admitted = positive | background
    weight = 1. + 9.*positive + 6.*weak
    bce = F.binary_cross_entropy_with_logits(logits, positive.float(), reduction="none")
    detection = (bce*weight*admitted).sum()/((weight*admitted).sum().clamp_min(1))
    strength = logits.clamp(-15, 15).exp()

    def mass(mask):
        return F.avg_pool2d((strength*mask)[None, None], 3, 1, 1)[0, 0].clamp_min(1e-10)

    competition = (mass(valid).log()-mass(positive).log())*positive
    return detection + .06*competition.sum()/positive.sum().clamp_min(1)


def fit(training, device):
    tensors = [[torch.from_numpy(arr).to(device) for arr in sample] for sample in training]
    output = {}
    for mode in ("single", "series"):
        torch.manual_seed(27)
        rng = np.random.default_rng(27)
        net = HeatMap(tensors[0][0].shape[0]).to(device)
        optimizer = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.01)
        for _ in range(12):
            for idx in rng.permutation(len(tensors)):
                x, track, valid, pos, bg, weak = tensors[idx]
                if not (pos | bg).any():
                    continue
                optimizer.zero_grad(set_to_none=True)
                loss = location_loss(net(x, track, mode), valid, pos, bg, weak)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 2.)
                optimizer.step()
        output[mode] = {key: v.cpu().numpy() for key, v in net.state_dict().items()}
    return output


def scores(a, phase, original, models):
    if phase not in ("day", "night"):
        raise ValueError("Invalid phase")
    fields = {name: a[name] for name in temporal.FIELDS}
    if phase == "day":
        fields["reflectance"] = a["reflectance"]
    valid = fields["eligible"]
    image, seq = signals(fields, phase)
    result = {}
    with torch.inference_mode():
        net = HeatMap(image.shape[0])
        for key in ("single", "series", "mask_only"):
            weights = models[phase]["series" if key == "mask_only" else key]
            net.load_state_dict({k: torch.from_numpy(v) for k, v in weights.items()})
            result[key] = net(torch.from_numpy(image), torch.from_numpy(seq), key).numpy()
    if phase == "day":
        peak = heat_localization.footprint(fields, phase)[-1]
        btd = fields["fine"][0]*20+295-parent_to_child(fields["coarse"][0]*20+285)
        anchor = (fire_ranking.relative(original, valid) + fire_ranking.relative(peak, valid)
                  + .5*fire_ranking.relative(btd, valid))
    else:
        anchor = original
    result["anchor"] = anchor
    delta = np.clip(result["series"]-result["mask_only"], -2, 2)
    result["increment"] = anchor + delta
    result["recovered"] = anchor + np.where(np.isfinite(fields["spatial"]), 0., delta)
    result["joint"] = fire_ranking.relative(anchor, valid) + fire_ranking.relative(result["series"], valid)
    result["focused"] = anchor + .5*np.clip(result["series"], -5, 5) + .5*delta
    if not all(np.isfinite(score[valid]).all() for score in result.values()):
        raise ValueError("Nonfinite score in eligible cells")
    return {k: np.where(valid, result[k], -np.inf) for k in METHODS}


def develop(batches, phase):
    """Compare both frozen proxy budgets in each window, matching across core boundaries."""
    measure = daylight_calibration.evaluate if phase == "day" else night_calibration.measure
    dev = [b for b in batches if b["stage"] == "development"]
    ppm = 1000 if phase == "day" else 300
    cuts, metrics = {}, {name: Counter() for name in METHODS if name != "mask_only"}
    for name in METHODS:
        thresholds = []
        for month in ("2026-03", "2024-04", "2024-07"):
            bg = np.concatenate([b["scores"][name][b["background"]] for b in batches
                                 if b["stage"] == "calibration" and b["scan_utc"].startswith(month)])
            threshold, cap = fit_threshold(bg, ppm)
            if not np.isfinite(threshold) or (bg > threshold).sum() > cap:
                raise ValueError("Invalid monthly cutoff")
            thresholds.append(threshold)
        cuts[name] = max(thresholds)
        if name == "mask_only":
            continue
        for rate in fire_ranking.RATES[phase]:
            for b in dev:
                valid = b["eligible"]
                cells = np.flatnonzero(valid)
                k = max(1, len(cells)*rate//1_000_000)
                ordered = cells[np.argsort(-b["scores"][name].flat[cells].astype(float), kind="stable")]
                flag = np.zeros(valid.shape)
                flag.flat[ordered[:k]] = 1.
                b["scores"]["quota"] = flag
            row = measure(dev, "quota", .5)
            metrics[name].update({k: row[k] for k in ("alerts","weak_exact","exact","one_cell","background_alerts")})

    def criterion(name):
        row = metrics[name]
        primary = row["weak_exact"] if phase == "night" else row["exact"] + row["one_cell"]
        return primary, row["exact"], row["one_cell"], -row["background_alerts"]

    return dict(selected=max(metrics, key=criterion), development=metrics, cutoff=cuts, ppm=ppm)


def train(args):
    torch.set_num_threads(1)
    dest = args.root / "native"
    output, weight = dest / "spatiotemporal_lock.json", dest / "data/spatiotemporal.joblib"
    if output.exists() or weight.exists():
        raise FileExistsError("Preserve existing spatiotemporal fit")
    device = "cuda" if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > 2**30 else "cpu"
    day, dark, hashes = native.load_profiles(args.root)
    args.season, args.cache = args.root / "local_evidence", args.root / "daylight/data"
    prior = local_calibration.checked_profile(args.season / "detector_lock.json", args.land_zip)
    night_file = args.root / "night_consensus/detector_lock.json"
    policies, models = {}, {}
    for phase, lock in (("night", json.loads(night_file.read_bytes())), ("day", day[0])):
        train_data, batches = [], []
        for c, a, stage in temporal.samples(args, prior, phase, lock):
            positive, bg, _ = fire_ranking.training_masks(a)
            valid = a["eligible"] & a.get("owned", True)
            weak = positive & a["weak"]
            if stage == "train":
                train_data.append((*signals(a, phase), valid, positive, bg, weak))
                continue
            score = (daylight.detect(a, a["reflectance"], day)[0] if phase == "day" else
                     night_consensus.detect(a, dark[0]["selected"], dark[1])[0])
            batches.append(dict(scan_utc=c["scan_utc"], window=c["window"], stage=stage, eligible=valid,
                positive=positive, background=bg, weak=weak, edge=a["edge"], raw=a, original=score))
        print(phase, device, len(train_data), "training windows", flush=True)
        models[phase] = fit(train_data, device)
        for b in batches:
            b["scores"] = scores(b.pop("raw"), phase, b.pop("original"), models)
        policies[phase] = develop(batches, phase)
        print(phase, policies[phase]["selected"], policies[phase]["development"], flush=True)
    with TemporaryDirectory(dir=dest) as tmp:
        path, lock = Path(tmp)/weight.name, Path(tmp)/output.name
        joblib.dump(models, path)
        save(lock, dict(phases=policies, device=device, torch=torch.__version__, source=sha256(Path(__file__)),
                        temporal=sha256(Path(temporal.__file__)), release=hashes, weights=sha256(path),
                        night_training=sha256(night_file), purpose="Training and development exclude March 2024. "
                        "Temporal ablation zeroes only earlier contrast values and retains observed masks."))
        path.rename(weight)
        lock.rename(output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "refs", "land-zip", "cloud-dir"):
        cli.add_argument("--"+key, type=Path, required=True)
    train(cli.parse_args())
