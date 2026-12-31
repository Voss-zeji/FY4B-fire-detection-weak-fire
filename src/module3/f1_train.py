"""Adaptive training on the registered April/July windows only."""

import argparse
from copy import deepcopy
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import coverage_data as data, coverage_models as nets, coverage_run, fire_f1 as f1, report, weak_fire


GAIN = .005
MIN_SUCCESS = 11
PLATEAU = 5
PHASES = f1.PHASES

# Change one source of evidence or one loss component at a time where possible.
TRIALS = (
    ("spectral", "bce", "Instantaneous radiometric and optical evidence"),
    ("history", "bce", "Include four masked lags"),
    ("context", "bce", "Include thermal clusters, normalized peaks and lag variation"),
    ("context", "focal", "Reduce the gradient of easy background"),
    ("context", "joint", "Add differentiable nested F1 to weighted BCE"),
    ("local", "joint", "Learn local spatial support by convolution"),
    ("dilated", "joint", "Add a dilated spatial path"),
    ("skip", "joint", "Fuse pooled context with fine resolution"),
    ("gated", "joint", "Gate the spatial response using central evidence"),
    ("gated", "hard", "Mine high-scoring catalog negatives"),
    ("context", "hard", "Test the same mining without spatial gating"),
    ("skip", "focal", "Test pooled context with focal suppression"),
)


class Panel:
    """Keep FY inputs separate from supervision and target masks."""

    def __init__(self, root, role, guide, device):
        if role not in ("fit", "early", "calibration", "development"):
            raise ValueError("Only registered seasonal training and selection dates are allowed")
        rows = list(data.items(root, [role]))
        labels = data.storage(root).parent / "weak_labels.json"
        plan = read(data.output(root) / "split.json")
        if sha256(labels) != plan["inputs"][labels.name] or len(rows) != plan["counts"][role]:
            raise ValueError("Changed power labels or missing seasonal windows")
        lookup = read(labels)["panels"]
        target = []
        for c, a, _ in rows:
            if role in ("fit", "early"):
                if c["stage"] != "train":
                    raise ValueError("Incorrect training partition")
                # coverage_data intentionally returns only FY fields on these roles.
                path = labels.parent / "cores" / (c["name"] + ".npz")
                with np.load(path, allow_pickle=False) as cache:
                    masks = {k: cache[k] for k in ("native", "positive", "weak", "background", "common")}
            else:
                masks = a
            y = weak_fire.targets(c, masks, lookup[c["key"]][c["scan_utc"]])
            domain = masks["native"] if role == "fit" else masks["common"]
            if (domain & ~masks["native"]).any():
                raise ValueError("Reference outside native ownership")
            y[~domain] = -2
            target.append(y)
        self.role = role
        self.x = f1.features(rows, guide).to(device)
        self.y = np.stack(target)
        phase = np.array([c["phase"] for c, _, _ in rows])
        self.masks = {p: (phase[:, None, None] == p) & (self.y != -2) for p in PHASES}
        self.support = {p: np.bincount(self.y[m] + 1, minlength=5).tolist() for p, m in self.masks.items()}
        if not torch.isfinite(self.x).all() or any(not n[2] for n in self.support.values()):
            raise ValueError("Missing FY features or insufficient power support")

    @torch.inference_mode()
    def scores(self, net):
        net.eval()
        # Deployment scores each observed tile on CPU, with the same batch shape.
        batch = 4 if self.role == "early" else 1
        return torch.cat([net(part).cpu() for part in self.x.split(batch)]).numpy()

    def calibrate(self, scores):
        if self.role not in ("early", "calibration"):
            raise ValueError("The development set cannot set a threshold")
        return {p: f1.optimum(self.y[m], scores[m]) for p, m in self.masks.items()}

    def evaluate(self, scores, cuts):
        result = {}
        for p, m in self.masks.items():
            if not np.isfinite(scores[m]).all():
                raise ValueError("Non-finite detection scores")
            row = f1.counts(self.y[m], scores[m] >= cuts[p])
            result[p] = dict(cutoff=cuts[p], **row, **f1.metrics(row))
        return result


def loss(logits, target, config):
    """Only matched positives and catalog background take part in gradients."""
    keep = target >= 0
    y, s = target[keep].long(), logits[keep]
    positive = y > 0
    error = F.binary_cross_entropy_with_logits(s, positive.float(), reduction="none")
    weights = torch.where(positive, config["positive"], 1.)
    weights = torch.where(y == 1, weights * config["faint"], weights)
    kind = config["loss"]
    if kind == "focal":
        error = error * (1 - torch.exp(-error)).square()
    value = (weights * error).sum() / weights.sum().clamp_min(1.)
    if kind == "hard":
        background = error[y == 0]
        if background.numel():
            value = value + .25 * background.topk(max(1, background.numel() // 50)).values.mean()
    if kind in ("joint", "hard"):
        prob = s.sigmoid()
        extra = (prob * ~positive).sum()
        for g, limit in f1.GROUPS.items():
            mask = positive & (y <= limit)
            hits = (prob * mask).sum()
            soft = 2 * hits / (mask.sum() + hits + extra).clamp_min(1.e-6)
            value = value - config["mix"] * f1.WEIGHTS[g] * soft
    return value


def early_scores(net, early):
    # This sweep measures ranking progress only. None of its cutoffs are deployed.
    panel = early.calibrate(early.scores(net))
    day, night = (panel[p][1] for p in PHASES)
    return dict(day=day, night=night, mean=(day + night) / 2)


def train_one(config, seed, fit, early):
    if fit.role != "fit" or early.role != "early":
        raise ValueError("Unexpected training roles")
    device = fit.x.device
    torch.manual_seed(seed)
    net = f1.model(config).to(device)
    target = torch.as_tensor(fit.y, device=device)
    opt = torch.optim.AdamW(net.parameters(), lr=config["lr"], weight_decay=.01)
    start = early_scores(net, early)
    curve = [dict(epoch=0, lr=config["lr"], loss=None, **start)]
    best, anchor, stale, reduced = 0, start["mean"], 0, False
    state = deepcopy(net.state_dict())
    while True:
        net.train()
        losses = []
        for ix in torch.randperm(len(target), device=device).split(4):
            value = loss(net(fit.x[ix]), target[ix], config)
            opt.zero_grad(set_to_none=True)
            value.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2., error_if_nonfinite=True)
            opt.step()
            losses.append(value.detach())
        trial = early_scores(net, early)
        epoch = len(curve)
        curve.append(dict(epoch=epoch, lr=opt.param_groups[0]["lr"],
                          loss=torch.stack(losses).mean().item(), **trial))
        if trial["mean"] > curve[best]["mean"]:
            best = epoch
            state = deepcopy(net.state_dict())
        if trial["mean"] >= anchor + .001:
            anchor, stale = trial["mean"], 0
        else:
            stale += 1
        if stale < 8:
            continue
        if reduced:
            break
        # Recover the best weights before searching more locally.
        net.load_state_dict(state)
        opt = torch.optim.AdamW(net.parameters(), lr=config["lr"] * .25, weight_decay=.01)
        stale, reduced = 0, True
    net.load_state_dict(state)
    gain = curve[best]["mean"] - start["mean"]
    return net.cpu().eval(), dict(epochs=epoch, best_epoch=best, initial=start["mean"],
                                early=curve[best]["mean"], gain=gain, improved=gain >= GAIN,
                                stop="plateau_after_lr_decay", curve=curve)


def candidates(history):
    return {p: max((r for r in history if r["improved"]),
                   key=lambda r: (r["dev"][p]["joint"], -r["dev"][p]["alerts"]), default=None)
            for p in PHASES}


def progress(history):
    """Compare cumulative improvements from a moving anchor, not adjacent trials."""
    high = {p: 0. for p in PHASES}
    anchor, stale, successes = 0., 0, 0
    for i, r in enumerate(history):
        if not r["improved"]:
            continue
        successes += 1
        for p in PHASES:
            high[p] = max(high[p], r["dev"][p]["joint"])
        score = sum(high.values()) / 2
        if i < len(TRIALS) or score >= anchor + GAIN:
            anchor, stale = score, 0
        else:
            stale += 1
    return successes, stale, sum(high.values()) / 2


def proposal(history):
    i = len(history)
    config = dict(width=24, lr=.004, positive=24., faint=1.8, mix=.7)
    if i < len(TRIALS):
        kind, objective, diagnosis = TRIALS[i]
        return dict(config, kind=kind, loss=objective), diagnosis
    winners = candidates(history)
    if not any(winners.values()):
        return dict(config, kind="spectral", loss="bce", lr=.002), "Re-establish the supervised baseline"
    # Alternate between the two phases. Correct the larger error in the weaker group.
    phase = PHASES[(i - len(TRIALS)) % 2]
    parent = winners[phase]
    row = parent["dev"][phase]
    group = min(f1.GROUPS, key=lambda g: row[g+"_f1"])
    missed = row[group+"_ref"] - row[group+"_tp"]
    child = dict(parent["config"])
    balance = missed > row["unmatched"]
    if balance:
        key = "faint" if group == "faint" else "positive"
        child[key] = min(child[key] * 1.5, 5. if key == "faint" else 64.)
        child["loss"] = "joint"
    else:
        child.update(loss="hard", positive=max(4., child["positive"] * .6))
    kinds = ["gated", "context", "skip", "dilated", "history", "local"]
    if not history[-1]["improved"] or any(r["config"] == child for r in history):
        child["kind"] = next(k for k in kinds[i % len(kinds):] + kinds[:i % len(kinds)]
                             if k != history[-1]["config"]["kind"])
        child["lr"] = .002 if i % 3 else .003
    diagnosis = (f'{phase} round {parent["round"]}, {group}: {missed} missed, '
                 f'{row["unmatched"]} unmatched; ' + ("upweight positives" if balance else "mine catalog background"))
    return child, diagnosis


def run_round(history, panels, store):
    number = len(history) + 1
    config, reason = proposal(history)
    seed = 20261230 + number
    start = time.perf_counter()
    print(f"R{number:02} {config['kind']} {config['loss']} | {reason}", flush=True)
    net, result = train_one(config, seed, panels["fit"], panels["early"])
    cal, dev = panels["calibration"], panels["development"]
    values = cal.scores(net)
    cuts = {p: t for p, (t, _) in cal.calibrate(values).items()}
    calibration = cal.evaluate(values, cuts)
    development = dev.evaluate(dev.scores(net), cuts)
    row = dict(round=number, seed=seed, config=config, diagnosis=reason, **result,
               calibration=calibration, dev=development, seconds=round(time.perf_counter()-start, 3))
    if result["improved"]:
        row.update(nets.save_model(net.state_dict(), store / f"fit{number:03d}"))
    data.write(store / f"fit{number:03d}.json", row)
    print(f"  epochs {row['epochs']} best {row['best_epoch']} gain {row['gain']:+.5f}"
          f" dev {development['day']['joint']:.5f}/{development['night']['joint']:.5f}"
          f" {row['seconds']}s", flush=True)
    return row


def freeze(out, history, plan):
    winners = candidates(history)
    rounds, epochs, scores = [], [], []
    for r in history:
        key = r["round"]
        rounds.append(dict(round=key, seed=r["seed"], **r["config"],
                           **{k: r[k] for k in ("epochs", "best_epoch", "initial", "early", "gain",
                                                "improved", "stop", "seconds", "diagnosis")},
                           **{p: r["dev"][p]["joint"] for p in PHASES},
                           picked=",".join(p for p in PHASES if winners[p] is r)))
        epochs.extend(dict(round=key, **entry) for entry in r["curve"])
        for split in ("calibration", "dev"):
            for p in PHASES:
                scores.append(dict(round=key, split=split, phase=p, **r[split][p]))
    tables = {name: report.write(out, name, rows)
              for name, rows in (("rounds", rounds), ("epochs", epochs), ("development", scores))}
    selected = {p: dict(cutoff=r["dev"][p]["cutoff"],
                        **{k:r[k] for k in ("round", "config", "file", "sha256")})
                for p,r in winners.items()}
    successes, stale, best = progress(history)
    data.write(out / "selection.json", dict(selected=selected, tables=tables,
               plan=sha256(out / "protocol.json"), model_source=plan["model_source"],
               coverage=plan["coverage"], attempts=len(history), successes=successes,
               plateau=stale, development_macro=best, independent=False))
    print("Selected", {p:r["round"] for p,r in winners.items()}, best, flush=True)


def run(root, device):
    nets.runtime(device)
    out, store = f1.folders(root)
    if (out / "selection.json").exists():
        raise FileExistsError("F1 selection already frozen")
    guide = f1.guide_for(root)
    panels = {k: Panel(root, k, guide, device if k in ("fit","early") else "cpu")
              for k in ("fit", "early", "calibration", "development")}
    plan = dict(version=coverage_run.version(), weights=f1.WEIGHTS, gain=GAIN,
                initial_trials=list(map(list,TRIALS)), minimum=MIN_SUCCESS, plateau=PLATEAU,
                device=device, model_source=sha256(Path(f1.__file__)), trainer=sha256(Path(__file__)),
                labels=sha256(Path(weak_fire.__file__)), split=sha256(data.output(root) / "split.json"),
                coverage=sha256(data.output(root) / "selection.json"),
                bins=["unresolved","catalog_background","0-3","3-10","10+"],
                support={k: v.support for k,v in panels.items()},
                scope="Registered April/July only. Early cutoffs discarded. Calibration sets final cutoffs."
                      " Phase selection on development only. Historical March review after freeze.")
    out.mkdir(exist_ok=True)
    store.mkdir(exist_ok=True)
    protocol = out / "protocol.json"
    if not protocol.exists():
        data.write(protocol, plan)
    if plan != read(protocol):
        raise ValueError("Different campaign or inputs")
    history = []
    for path in sorted(store.glob("fit*.json"), key=lambda p: int(p.stem[3:])):
        r = read(path)
        if (r["round"] != len(history)+1 or r["config"] != proposal(history)[0]
                or (r["improved"] and sha256(store / r["file"]) != r["sha256"])):
            raise ValueError("Changed training record")
        history.append(r)
    while True:
        good, stale, best = progress(history)
        print(f"Improved {good}, adaptive plateau {stale}, best macro {best:.5f}", flush=True)
        if good >= MIN_SUCCESS and stale >= PLATEAU:
            break
        history.append(run_round(history, panels, store))
    freeze(out, history, plan)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = cli.parse_args()
    run(args.root, args.device)
