"""Causal 2 km fire ranking with masked AGRI histories and daylight peak separation."""

import argparse
from collections import Counter
import heapq
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
from scipy.ndimage import maximum_filter
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
import torch
from torch import nn

from . import fire_ranking as rank, heat_localization
from .context_detector import local_anomaly
from .control_calibration import fit_threshold
from .native_validation import save
from .rule import parent_to_child
from .viirs_clear_support import sha256


NIGHT = ("original", "ewma", "cusum", "step", "kalman", "onset", "snapshot_tree",
         "sequence_tree", "snapshot_gru", "sequence_gru", "tree_fusion", "gru_fusion", "consensus")
DAY = ("optical", "spectral", "spaced", "peak_safe", "onset", "trail", "trail_separated")
FIELDS = ("fine", "coarse", "temporal", "eligible", "spatial", "edge")


def history(a):
    """Current anomaly and four strictly earlier residuals, newest first, in K."""
    fine = a["fine"]
    valid = a["eligible"] & np.isfinite(a["spatial"]) & np.isfinite(fine[1])
    raw, seen = np.split(a["temporal"], 2)
    if raw.shape != (4, *valid.shape) or not np.isin(seen, (0, 1)).all():
        raise ValueError("Expected four residuals and four validity masks")
    seen = (seen > 0) & np.isfinite(raw) & valid
    now = np.where(valid, fine[1]*8., 0.)
    values = np.where(seen, raw*8., 0.)
    return now, values, seen


def filters(now, past, present):
    """Decay across gaps for state estimates. Restart contiguous runs at a gap."""
    n = present.sum(0)
    weights = present * np.array([1., .65, .65**2, .65**3])[:, None, None]
    mean = (weights*past).sum(0) / np.maximum(weights.sum(0), .01)
    state, var = np.zeros_like(now), np.full_like(now, 4.)
    run = np.zeros_like(now)
    for x, ok in zip(past[::-1], present[::-1]):
        var = var + .64
        gain = var / (var + 2.25)
        state = np.where(ok, state + gain*np.clip(x-state, -6, 6), state)
        var = np.where(ok, (1-gain)*var, var)
        run = np.where(ok, np.clip(run+x-.75, 0, 12), 0.)
    # Unknown onset: maximize a positive standardized sum over consecutive suffixes ending now.
    best, total = np.maximum(now, 0.), now.copy()
    consecutive = np.ones_like(now, bool)
    for length, (x, ok) in enumerate(zip(past, present), 2):
        consecutive &= ok
        total += x
        best = np.where(consecutive, np.maximum(best, total/np.sqrt(length)), best)
    warm = np.maximum(now, 0.)
    return dict(ewma=np.minimum(warm, np.maximum(mean, 0.)),
                cusum=np.minimum(warm, run), step=np.minimum(warm, best-warm),
                kalman=np.minimum(warm, np.maximum(state, 0.)),
                onset=np.where((n > 0) & (warm > 0), np.clip((now-state)/np.sqrt(var+2.25), -2, 4), 0.))


def night_inputs(a):
    """No location, acquisition date, catalog signal or product flags enter either design."""
    valid = a["eligible"]
    now, past, seen = history(a)
    summaries = filters(now, past, seen)
    fine, coarse = a["fine"], a["coarse"]
    t = fine[0]*20 + 295
    btd = t - parent_to_child(coarse[0]*20 + 285)
    sibling, local, middle, wide = rank.contrasts(t, valid)
    ring = np.nan_to_num(local_anomaly(fine), nan=0.)
    static = np.stack((fine[0], parent_to_child(coarse[1]), btd/5., now/4., fine[2], ring/3.,
                       sibling/3., local/3., middle/3., wide/3., fine[9], a["edge"],
                       ~np.isfinite(a["spatial"])), axis=-1)
    static = np.clip(static, -8., 8.).astype("f4")
    sequence = np.stack((past/4., seen), axis=-1).transpose(1, 2, 0, 3).astype("f4")
    extra = np.stack((*summaries.values(), seen.sum(0)), axis=-1)
    features = np.concatenate((static, sequence.reshape(*valid.shape, 8), extra), axis=-1).astype("f4")
    if not np.isfinite(features[valid]).all():
        raise ValueError("Non-finite thermal predictors")
    return static, sequence, features, summaries


class MaskedHistory(nn.Module):
    """Decay the hidden state every 15 minutes. Only update with observed samples."""

    def __init__(self, width):
        super().__init__()
        self.cell = nn.GRUCell(1, 12)
        self.head = nn.Sequential(nn.Linear(width+12, 24), nn.SiLU(), nn.Linear(24, 1))

    def forward(self, static, history, use_history):
        state = static.new_zeros((len(static), 12))
        if use_history:
            for t in (3, 2, 1, 0):
                state = .8*state
                value, valid = history[:, t].split(1, dim=1)
                state = torch.where(valid > 0, self.cell(value, state), state)
        return self.head(torch.cat((static, state), dim=1)).squeeze(-1)


def fit_night(rows, device):
    """Paired ablations use identical training rows, weights, seed and optimization schedules."""
    x, seq, full, label, weak = (np.concatenate(items) for items in zip(*rows))
    weight = np.where(weak, 16., np.where(label, 10., 1.)).astype("f4")
    models = {}
    for name, inputs in (("snapshot_tree", x), ("sequence_tree", full)):
        tree = HistGradientBoostingClassifier(max_iter=90, max_leaf_nodes=12, min_samples_leaf=50,
                    learning_rate=.08, l2_regularization=5., early_stopping=False, random_state=0)
        models[name] = tree.fit(inputs, label, sample_weight=weight)
    tensors = [torch.as_tensor(v, dtype=torch.float32, device=device) for v in (x, seq, label, weight)]
    for use, name in ((False, "snapshot_gru"), (True, "sequence_gru")):
        torch.manual_seed(17)
        rng = np.random.default_rng(17)
        net = MaskedHistory(x.shape[1]).to(device)
        optimizer = torch.optim.AdamW(net.parameters(), lr=.003)
        for _ in range(16):
            for batch in np.array_split(rng.permutation(len(x)), max(1, len(x)//4096)):
                i = torch.as_tensor(batch, device=device)
                current, past, y, w = (v[i] for v in tensors)
                loss = nn.functional.binary_cross_entropy_with_logits(net(current, past, use), y, weight=w)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 2.)
                optimizer.step()
        models[name] = {k: v.cpu().numpy() for k, v in net.state_dict().items()}
    return models


def night_scores(a, frozen, models):
    valid = a["eligible"]
    x, seq, full, summaries = night_inputs(a)
    out = {"original": frozen}
    for name, bonus in summaries.items():
        out[name] = frozen + .75*np.clip(bonus, -2., 4.)
    for name, raw in (("snapshot_tree", x), ("sequence_tree", full)):
        out[name] = np.zeros(valid.shape)
        if valid.any():
            out[name][valid] = models[name].decision_function(raw[valid])
    with torch.inference_mode():
        for use, name in ((False, "snapshot_gru"), (True, "sequence_gru")):
            net = MaskedHistory(x.shape[-1])
            net.load_state_dict({k: torch.from_numpy(v) for k, v in models[name].items()})
            out[name] = np.zeros(valid.shape)
            out[name][valid] = net(torch.from_numpy(x[valid]), torch.from_numpy(seq[valid]), use).numpy()
    # Keep the original thermal evidence when the previous hour is unavailable.
    available = seq[..., 1].sum(-1) > 0
    for key in ("tree", "gru"):
        gain = out["sequence_"+key] - out["snapshot_"+key]
        out[key+"_fusion"] = frozen + np.where(available, np.clip(gain, -2, 2), 0.)
    out["consensus"] = .5*(out["tree_fusion"] + out["gru_fusion"]) + .4*summaries["kalman"]
    return {name: np.where(valid, out[name], -np.inf) for name in NIGHT}


def separate(score, evidence, valid, penalty, protect):
    """Greedy suppression only after selecting a stronger adjacent peak, independent of K."""
    out = np.where(valid, score, -np.inf).astype("f8")
    if not np.isfinite(out[valid]).all():
        raise ValueError("Invalid eligible score")
    strength = np.where(valid, evidence, -np.inf)
    peaks = (strength >= maximum_filter(strength, 3, mode="constant", cval=-np.inf)) & (strength > 0)
    # No penalty can promote the unmodified tail above this threshold. Keep low scores unchanged.
    floor = 6.
    pool = np.flatnonzero(out > floor)
    heap = [(-out.flat[i], int(i)) for i in pool]
    heapq.heapify(heap)
    done = np.zeros_like(valid)
    height, width = out.shape
    while heap:
        neg, i = heapq.heappop(heap)
        y, x = divmod(i, width)
        if done[y, x] or -neg != out[y, x]:
            continue
        done[y, x] = True
        for yy in range(max(y-1, 0), min(height, y+2)):
            for xx in range(max(x-1, 0), min(width, x+2)):
                if done[yy, xx] or out[yy, xx] <= floor or (protect and peaks[yy, xx]):
                    continue
                cost = penalty * (.65 if yy != y and xx != x else 1.)
                out[yy, xx] = max(floor, out[yy, xx] - cost)
                if out[yy, xx] > floor:
                    heapq.heappush(heap, (-out[yy, xx], yy*width+xx))
    return out


def day_scores(a, frozen):
    valid = a["eligible"]
    _, _, _, peak = heat_localization.footprint(a, "day")
    t = a["fine"][0]*20 + 295
    color = t - parent_to_child(a["coarse"][0]*20 + 285)
    base = rank.relative(frozen, valid) + rank.relative(peak, valid) + .5*rank.relative(color, valid)
    now, past, seen = history(a)
    temporal = filters(now, past, seen)
    onset = base + .4*temporal["onset"]
    trail = base + .45*np.minimum(temporal["step"], 4.)
    maps = dict(optical=frozen, spectral=base, spaced=separate(base, peak, valid, 1.5, False),
                peak_safe=separate(base, peak, valid, 1.5, True), onset=onset, trail=trail,
                trail_separated=separate(trail, peak, valid, 1.5, True))
    return {name: np.where(valid, maps[name], -np.inf) for name in DAY}


def scores(a, phase, original, models):
    """Whitelist observation inputs and never use K or auxiliary labels to construct a map."""
    if phase not in ("day", "night"):
        raise ValueError("Invalid solar phase")
    inputs = {k: a[k] for k in FIELDS}
    if phase == "day":
        inputs["reflectance"] = a["reflectance"]
        return day_scores(inputs, original)
    return night_scores(inputs, original, models)


def samples(args, prior, phase, lock):
    from . import daylight_calibration, night_calibration
    from module2 import daylight_channels

    loader = daylight_calibration if phase == "day" else night_calibration
    index = json.loads((args.cache / "index.json").read_bytes()) if phase == "day" else None
    seen, days = set(), {}
    for case, a, stage, identity in loader.samples(args, prior):
        stamp, window = case["scan_utc"], case["window"]
        key = daylight_channels.cache_key(stamp, window) if index else identity["sha256"]
        row = lock["inputs"][key]
        if (key in seen or days.setdefault(stamp[:10], stage) != stage or
                stamp[:7] not in ("2026-03", "2024-04", "2024-07") or
                (row["stage"], row["scan_utc"], row["window"]) != (stage, stamp, window)):
            raise ValueError("Unregistered window or overlapping training and evaluation date")
        seen.add(key)
        if index:
            if identity["thermal"] != row["thermal"] or index["windows"][key]["sha256"] != row["sha256"]:
                raise ValueError("Changed optical training pair")
            a["reflectance"] = daylight_channels.load(args.cache, index, case, thermal_plane=a["fine"][0])
        yield case, a, stage
    if seen != set(lock["inputs"]):
        raise ValueError("Missing training or development windows")


def choose(batches, phase):
    """Use scene-size budgets on development dates only. Calibration determines fixed cutoffs."""
    from . import daylight_calibration, night_calibration

    day = phase == "day"
    names, ppm = (DAY, 1000) if day else (NIGHT, 300)
    measure = daylight_calibration.evaluate if day else night_calibration.measure
    calibration = [b for b in batches if b["stage"] == "calibration"]
    dev = [b for b in batches if b["stage"] == "development"]
    if {b["scan_utc"][:7] for b in calibration} != {"2026-03", "2024-04", "2024-07"}:
        raise ValueError("Incomplete calibration months")
    totals, cuts, fixed, monthly = {}, {}, {}, {}
    for name in names:
        per_month = {}
        for month in ("2026-03", "2024-04", "2024-07"):
            values = np.concatenate([b["scores"][name][b["background"]]
                                     for b in calibration if b["scan_utc"].startswith(month)])
            threshold, cap = fit_threshold(values, ppm)
            if not np.isfinite(threshold) or np.count_nonzero(values > threshold) > cap:
                raise ValueError("Invalid calibration cutoff")
            per_month[month] = dict(threshold=threshold, cap=cap, support=len(values))
        monthly[name] = per_month
        cuts[name] = max(x["threshold"] for x in per_month.values())
        fixed[name] = measure(dev, name, cuts[name])
        tally = Counter()
        for rate in rank.RATES[phase]:
            for b in dev:
                idx = np.flatnonzero(b["eligible"])
                k = max(1, len(idx)*rate//1_000_000) if len(idx) else 0
                top = idx[np.argsort(-b["scores"][name].flat[idx].astype(float), kind="stable")[:k]]
                active = np.zeros_like(b["eligible"], dtype=float)
                active.flat[top] = 1.
                b["scores"]["quota"] = active
            result = measure(dev, "quota", .5)
            tally.update({metric: result[metric] for metric in ("alerts", "exact", "one_cell", "weak_exact",
                                                               "edge_exact", "background_alerts")})
        totals[name] = tally

    def priority(name):
        row = totals[name]
        first = row["exact"] + row["one_cell"] if day else row["weak_exact"]
        return first, row["exact"], row["one_cell"], -row["background_alerts"]

    return dict(selected=max(names, key=priority), development=totals, fixed_development=fixed,
                calibration=monthly, ppm=ppm, cutoff=cuts, budgets=rank.RATES[phase])


def train(args):
    from . import __main__ as native, daylight, local_calibration, night_consensus

    dest = args.root / "native"
    lock, weight = dest / "temporal_lock.json", dest / "data/temporal.joblib"
    if lock.exists() or weight.exists():
        raise FileExistsError("Refusing to overwrite a temporal experiment")
    torch.set_num_threads(1)
    device = "cuda" if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > 2**30 else "cpu"
    args.season, args.cache = args.root / "local_evidence", args.root / "daylight/data"
    prior = local_calibration.checked_profile(args.season / "detector_lock.json", args.land_zip)
    day, dark, hashes = native.load_profiles(args.root)
    night_file = args.root / "night_consensus/detector_lock.json"
    policy = json.loads(night_file.read_bytes())
    training, counts, phases = [], Counter(), {}
    for phase, parent in (("night", policy), ("day", day[0])):
        batches = []
        for c, a, stage in samples(args, prior, phase, parent):
            pos, bg, _ = rank.training_masks(a)
            if stage == "train":
                if phase == "night":
                    use = pos | bg
                    x, seq, full, _ = night_inputs(a)
                    training.append((x[use], seq[use], full[use], pos[use], (pos & a["weak"])[use]))
                    counts.update(windows=1, positive=int(pos.sum()), weak=int((pos & a["weak"]).sum()),
                                  background=int(bg.sum()))
                continue
            original = (daylight.detect(a, a["reflectance"], day)[0] if phase == "day" else
                        night_consensus.detect(a, dark[0]["selected"], dark[1])[0])
            batches.append(dict(stage=stage, scan_utc=c["scan_utc"], window=c["window"], raw=a, original=original,
                positive=pos, background=bg, weak=pos & a["weak"], edge=a["edge"],
                eligible=a["eligible"] & a.get("owned", True)))
        if phase == "night":
            print(device, counts, flush=True)
            models = fit_night(training, device)
            training.clear()
            for name in ("snapshot_tree", "sequence_tree"):
                if models[name].n_iter_ != 90:
                    raise ValueError("Unexpected tree count")
        for b in batches:
            b["scores"] = scores(b.pop("raw"), phase, b.pop("original"), models)
        phases[phase] = choose(batches, phase)
        print(phase, phases[phase]["selected"], phases[phase]["development"], flush=True)
    weight.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=dest) as tmp:
        path = Path(tmp) / weight.name
        joblib.dump(models, path)
        receipt = Path(tmp) / lock.name
        save(receipt, dict(training=counts, phases=phases, release=hashes, weights=sha256(path),
             source=sha256(Path(__file__)), night_training=sha256(night_file), device=device, torch=torch.__version__,
             sklearn=sklearn.__version__, numpy=np.__version__, objective="Night weak exact first, day exact plus "
             "one-cell first. Two overlapping development budgets. March 2024 excluded from fitting and selection."))
        path.rename(weight)
        receipt.rename(lock)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "refs", "land-zip", "cloud-dir"):
        cli.add_argument("--"+key, type=Path, required=True)
    train(cli.parse_args())
