"""Learn isolated point sources on the buffered two-year development sample."""

import argparse
from copy import deepcopy
import hashlib
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from module1.observations import Window, index_scans
from module1.viirs_clear_support import sha256
from module2.daylight_channels import reflectance
from module2.ranking_replay import read
from . import (coverage_data as data, coverage_models as nets, coverage_run, f1_train,
               fhs_context, fire_f1 as f1, isolated_fire as point, point_inputs, report)


def extra_rows(root, archive, *, review=False):
    """Only published native windows; no labels or images from other rectangles."""
    refs = root.parent / "module2"
    plan = read(data.output(root) / "split.json")
    east = [z["case"] for z in plan["windows"] if z["role"] == "spatial"]
    inputs = point_inputs.binding(root, refs)
    scans = {s.start.isoformat(): s for s in index_scans(archive)
             if s.subpoint == "1050" and s.start.strftime("%Y%m") == "202603"}
    for c, _, digest, _ in point_inputs.registered(root, refs):
        stage, stamp = c["stage"], c["scan_utc"]
        if stage not in (("holdout",) if review else ("train", "calibration")):
            continue
        if not review and any(data.intersects(c, q) for q in east):
            continue
        role = stage
        if stage == "train":
            role = "development" if stamp[8:10] in ("14","15") else "fit"
        path = point_inputs.folder(root) / (c["name"]+".npz")
        a = point_inputs.checked(path, c, digest, inputs)
        pos = a["native"] & a["positive"]
        frp = a["frp"]
        if (np.any(pos & (a["background"] | ~np.isfinite(frp) | (frp <= 0)))
                or not np.array_equal(pos & a["weak"], pos & (frp < 10))):
            raise ValueError("Unsupported positive power or background overlap")
        y = np.where(a["background"], 0, -1).astype("i1")
        y[pos] = 1 + np.searchsorted([3., 10.], frp[pos], side="right")
        y[~a["native"]] = -2
        scan, win = scans[stamp], Window(**c["window"])
        ctx = fhs_context.thermal(scan, win, (8,13,14), None)[0]
        ctx["optical"] = (reflectance(scan,win) if c["phase"] == "day"
                          else np.full((4,*y.shape), np.nan))
        yield role, (c,a,ctx), y, sha256(path)


class Panel:
    """Concatenate native training cells or the support of each comparison."""

    def __init__(self, role, tiles, previous):
        self.role = role
        cases, fields, targets = zip(*tiles)
        self.names = [c["name"] for c in cases]
        self.dates = sorted({c["scan_utc"][:10] for c in cases})
        iso = point.isolated(cases, targets)
        xs, ys, isolated, margins, days = [], [], [], [], []
        for c,z,y,m in zip(cases, fields, targets, iso, strict=True):
            valid = y != -2
            phase = c["phase"]
            with torch.no_grad():
                old = previous.models[phase](z)[0].numpy() - previous.cutoffs[phase]
                x = point.evidence(z)[0].permute(1,2,0)
            xs.append(x[valid])
            margins.append(old[valid])
            ys.append(y[valid])
            isolated.append(m[valid])
            days.append(np.full(valid.sum(), phase == "day"))
        self.x = torch.cat(xs)
        self.y = np.concatenate(ys)
        self.iso = np.concatenate(isolated)
        self.prior = np.concatenate(margins)
        day = np.concatenate(days)
        self.masks = {"day":day, "night":~day}
        if not torch.isfinite(self.x).all() or not np.isfinite(self.prior).all():
            raise ValueError("Nonfinite FY fields")
        self.baseline = {p: self.measure(p, self.prior[v] >= 0) for p,v in self.masks.items()}

    def measure(self, phase, active):
        m = self.masks[phase]
        return point.statistics(point.measure(self.y[m], self.iso[m], active))

    @torch.inference_mode()
    def predict(self, net):
        net.eval()
        return torch.cat([net(x) for x in self.x.split(32768)]).cpu().numpy()


def panels(root, archive, previous, device):
    groups, saved = {}, {}
    plan = read(data.output(root) / "split.json")
    for role in ("fit", "early", "calibration", "development"):
        p = f1_train.Panel(root, role, previous.guide, "cpu")
        cases = [z["case"] for z in plan["windows"] if z["role"] == role]
        groups[role] = list(zip(cases,p.x.split(1),p.y,strict=True))
    for role, row, y, digest in extra_rows(root, archive):
        z = f1.features([row], previous.guide)
        saved[row[0]["name"]] = dict(role=role, cache=digest,
                                    features=hashlib.sha256(z.numpy().tobytes()).hexdigest())
        groups[role].append((row[0],z,y))
    result = {}
    for role, tiles in groups.items():
        result[role] = panel = Panel(role, tiles, previous)
        if role in ("fit", "early"):
            panel.x = panel.x.to(device)
        print(role, len(tiles), [(p, b["faint_ref"],b["iso_ref"],b["iso_tp"]) for p,b in panel.baseline.items()],flush=True)
    dates = [d for p in result.values() for d in p.dates]
    if len(set(dates)) != len(dates) or [len(p.names) for p in result.values()] != [48,14,20,21]:
        raise ValueError("Training date overlap or changed cohort")
    return result, saved


def loss(outputs, y, iso, config):
    """Exact center supervision. Unresolved cells are dropped before batching."""
    all_fire, faint = y > 0, y == 1
    weight = torch.where(all_fire, config["positive"], 1.)
    weight = torch.where(faint, weight * 1.6, weight)
    weight = torch.where(iso, weight * config["boost"], weight)
    main, point_score = outputs.unbind(1)
    def binary(logit, positive, w):
        err = F.binary_cross_entropy_with_logits(logit, positive.float(), reduction="none")
        if config["focal"]:
            err = err * (1 - torch.exp(-err)).square()
        return (err * w).sum() / w.sum().clamp_min(1)
    value = binary(main, all_fire, weight)
    # Do not teach the specialist to reject a known, stronger fire.
    active = iso if config["isolated_only"] else faint
    aux_weight = torch.where(active, 140., (y == 0).float())
    value = value + .45 * binary(point_score, active, aux_weight)
    probability = main.sigmoid()
    fp = (probability * ~all_fire).sum()
    for g, limit in f1.GROUPS.items():
        ref = all_fire & (y <= limit)
        hits = (probability * ref).sum()
        value = value - config["joint"] * f1.WEIGHTS[g] * 2 * hits / (ref.sum()+hits+fp).clamp_min(1.e-6)
    return value


def operating_point(y, iso, score, baseline):
    """Sweep tied thresholds on calibration only. Prefer simultaneous improvements."""
    if not np.isfinite(score).all() or not iso.any() or (iso & (y != 1)).any():
        raise ValueError("Missing calibration support")
    cut = np.unique(score[y > 0])[::-1]
    def hits(which):
        values = np.sort(score[which])
        return len(values) - np.searchsorted(values, cut)
    fp = hits(y <= 0)
    tp, fs = {}, {}
    for g, limit in f1.GROUPS.items():
        member = (y > 0) & (y <= limit)
        tp[g] = hits(member)
        fs[g] = 2*tp[g] / (member.sum() + tp[g] + fp)
    joint = sum(f1.WEIGHTS[g] * fs[g] for g in f1.GROUPS)
    found = hits(iso)
    iso_f1 = 2 * found / (iso.sum() + found + fp)
    gate = ((fs["all"] >= baseline["all_f1"]).astype(int) +
            (tp["faint"] >= baseline["faint_tp"] + np.ceil(.01 * baseline["faint_ref"])) +
            (found > baseline["iso_tp"]))
    utility = joint + .25 * iso_f1
    i = (2 * gate + utility).argmax()
    return int(gate[i]), float(utility[i]), float(cut[i])


def choose_policy(panel, output, phase):
    if panel.role != "calibration":
        raise ValueError("Only calibration dates can set the fusion and threshold")
    m = panel.masks[phase]
    y, iso, prior = panel.y[m], panel.iso[m], panel.prior[m]
    best = None
    for mix in (0., .25, .5, .75):
        for gain in (0., 1.):
            policy = dict(mix=mix, prior=gain)
            scores = point.combine(output[m], prior, policy)
            gates, utility, cutoff = operating_point(y, iso, scores, panel.baseline[phase])
            if best is None or (gates, utility) > best[0]:
                best = ((gates, utility), dict(**policy, cutoff=cutoff, gates=gates))
    return best[1]


def evaluate(panel, output, phase, policy):
    m = panel.masks[phase]
    new = point.combine(output[m], panel.prior[m], policy)
    return panel.measure(phase, new >= policy["cutoff"])


def early_score(net, panel):
    if panel.role != "early":
        raise ValueError("Unexpected checkpoint split")
    output = panel.predict(net)
    # Neither these cutoffs nor these fusion weights set the deployment policy.
    rank = .75 * output[:, 0] + .25 * output[:, 1]
    scores = {p:f1.optimum(panel.y[m], rank[m])[1] for p,m in panel.masks.items()}
    return dict(**scores, mean=sum(scores.values())/2)


def fit(config, seed, train, early):
    if train.role != "fit":
        raise ValueError("Only fitting windows may update the weights")
    torch.manual_seed(seed)
    device = train.x.device
    net = point.PointHeads(config).to(device)
    valid = np.flatnonzero(train.y >= 0)
    x = train.x[torch.as_tensor(valid, device=device)]
    y = torch.as_tensor(train.y[valid], device=device)
    iso = torch.as_tensor(train.iso[valid], device=device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=config["lr"])
    curve = [dict(epoch=0, loss=None, lr=config["lr"], **early_score(net, early))]
    best = 0
    state = deepcopy(net.state_dict())
    anchor, stale, reduced = curve[0]["mean"], 0, False
    while True:
        losses = []
        net.train()
        for batch in torch.randperm(len(y), device=device).split(16384):
            value = loss(net(x[batch]), y[batch], iso[batch], config)
            optimizer.zero_grad(set_to_none=True)
            value.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2., error_if_nonfinite=True)
            optimizer.step()
            losses.append(value.detach())
        epoch = len(curve)
        stats = early_score(net, early)
        curve.append(dict(epoch=epoch, loss=torch.stack(losses).mean().item(),
                          lr=optimizer.param_groups[0]["lr"], **stats))
        if stats["mean"] > curve[best]["mean"]:
            state, best = deepcopy(net.state_dict()), epoch
        if stats["mean"] >= anchor + .001:
            anchor, stale = stats["mean"], 0
        else:
            stale += 1
        if stale < 8:
            continue
        if reduced:
            break
        net.load_state_dict(state)
        optimizer = torch.optim.AdamW(net.parameters(), lr=config["lr"] / 4)
        reduced, stale = True, 0
    net.load_state_dict(state)
    gain = curve[best]["mean"] - curve[0]["mean"]
    return net.cpu().eval(), dict(curve=curve, best_epoch=best, epochs=epoch, gain=gain,
                                  improved=gain >= f1_train.GAIN, stop="plateau_after_lr_decay")


def priority(row, base):
    # Never count an increase in alerts alone as a successful update.
    gains = sum(row[k] > base[k] for k in ("iso_tp","faint_tp","all_f1"))
    return (gains == 3 and row["joint"] >= base["joint"], gains,
            row["joint"] + .25*row["iso_f1"], -row["alerts"])


def selection(history, base):
    winners = {}
    good, stale, anchor, level = 0, 0, 0., (-1,-1)
    for r in history:
        if not r["improved"]:
            continue
        good += 1
        for p in f1.PHASES:
            if p not in winners or priority(r["dev"][p],base[p]) > priority(winners[p]["dev"][p],base[p]):
                winners[p] = r
        best = sum(winners[p]["dev"][p]["joint"] for p in f1.PHASES)/2
        keys = [priority(winners[p]["dev"][p],base[p]) for p in f1.PHASES]
        gate = tuple(sum(k[j] for k in keys) for j in (0,1))
        if r["round"] <= 12 or gate > level or best >= anchor + f1_train.GAIN:
            anchor, level, stale = best, gate, 0
        else:
            stale += 1
    return winners, good, stale


def propose(history, winners, baseline):
    i = len(history)
    kinds = ("plain","residual","gated")
    if i < 12:
        regime = i // 3
        return dict(kind=kinds[i%3], width=32, positive=32., boost=(1.,3.,4.,6.)[regime],
                    focal=regime==2, isolated_only=regime in (1,3), joint=(0.,.7,.7,1.)[regime],
                    lr=.003), ("faint head", "isolated head", "focal faint head",
                                "stronger isolated weighting")[regime]
    phase = f1.PHASES[(i-12)%2]
    parent = winners.get(phase,history[-1])
    config = dict(parent["config"])
    row = parent["dev"][phase]
    if row["iso_tp"] <= baseline[phase]["iso_tp"] or row["faint_tp"] <= baseline[phase]["faint_tp"]:
        config.update(boost=min(12.,config["boost"]*1.6), isolated_only=True)
        focus = "isolation misses"
    elif row["all_f1"] <= baseline[phase]["all_f1"]:
        config.update(positive=max(8.,config["positive"]*.7), focal=True)
        focus = "all-fire precision"
    else:
        config.update(joint=config["joint"]+.3, boost=config["boost"]*1.1)
        focus = "joint refinement"
    if not history[-1]["improved"] or any(r["config"] == config for r in history):
        config.update(kind=kinds[(i+1)%3], width=(24,48)[i%2], lr=.002)
    return config, f'{phase} R{parent["round"]} {focus}'


def iteration(panels, store, history, winners):
    dev, cal = panels["development"], panels["calibration"]
    number = len(history)+1
    config, reason = propose(history, winners, dev.baseline)
    start = time.perf_counter()
    seed = 3701 + number
    print(f"R{number:02d} {config['kind']} {reason}", flush=True)
    net, info = fit(config, seed, panels["fit"], panels["early"])
    valid = cal.predict(net)
    policies = {p:choose_policy(cal,valid,p) for p in f1.PHASES}
    val = dev.predict(net)
    record = dict(round=number, config=config, reason=reason, seed=seed, **info, policies=policies,
                  cal={p:evaluate(cal,valid,p,policies[p]) for p in f1.PHASES},
                  dev={p:evaluate(dev,val,p,policies[p]) for p in f1.PHASES},
                  seconds=round(time.perf_counter()-start,3))
    if info["improved"]:
        record.update(nets.save_model(net.state_dict(), store / f"fit{number:03d}"))
    data.write(store / f"fit{number:03d}.json", record)
    print(" epochs",info["epochs"],"gain",round(info["gain"],4),"dev J, all F1, faint, iso",
          [(round(q["joint"],4), round(q["all_f1"],4), q["faint_tp"], q["iso_tp"])
           for q in record["dev"].values()], flush=True)
    return record


def freeze(out, store, plan, history, winners, good, stale):
    epochs, scores, ledger = [], [], []
    for r in history:
        n = r["round"]
        epochs.extend(dict(round=n, **v) for v in r["curve"])
        for split in ("cal","dev"):
            for p in f1.PHASES:
                scores.append(dict(round=n, phase=p, split=split, **r["policies"][p], **r[split][p]))
        ledger.append(dict(round=n, **r["config"], **{k:r[k] for k in
                           ("seed","reason","epochs","best_epoch","gain","improved","seconds","stop")},
                           **{p:r["dev"][p]["joint"] for p in f1.PHASES},
                           selected=",".join(p for p in f1.PHASES if winners[p] is r)))
    tables = {k:report.write(out,k,rows) for k,rows in
              (("rounds",ledger),("epochs",epochs),("development",scores))}
    selected = {p:dict(**r["policies"][p], **{k:r[k] for k in ("round","config","file","sha256")})
                for p,r in winners.items()}
    data.write(out / "selection.json", dict(source=plan["source"], baseline=plan["baseline"],
               protocol=sha256(out/"protocol.json"), selected=selected, tables=tables, successes=good,
               plateau=stale, records={p.name:sha256(p) for p in sorted(store.glob("fit*.json"))}))
    print("Frozen", {p:r["round"] for p,r in winners.items()}, flush=True)


def run(root, archive, device):
    nets.runtime(device)
    out, store = point.folders(root)
    if (out / "selection.json").exists():
        raise FileExistsError("Already frozen")
    previous = f1.Detector(root)
    samples, saved = panels(root, archive, previous, device)
    base = samples["development"].baseline
    protocol = dict(baseline=previous.lock, version=coverage_run.version(), device=device,
                    source=sha256(Path(point.__file__)), trainer=sha256(Path(__file__)),
                    split=sha256(data.output(root)/"split.json"), extra=saved,
                    registration=point_inputs.binding(root,root.parent/"module2"),
                    panels={k:dict(dates=v.dates,windows=v.names,baseline=v.baseline) for k,v in samples.items()},
                    initial=12, gain=f1_train.GAIN, minimum=f1_train.MIN_SUCCESS, plateau=f1_train.PLATEAU,
                    target="Improve all F1, faint recall and isolated recall while retaining day/night weighted J",
                    review="Frozen retrospective 2024 March common support and separately 2026 holdout native support")
    out.mkdir(exist_ok=True)
    store.mkdir(exist_ok=True)
    path = out / "protocol.json"
    if not path.exists():
        data.write(path, protocol)
    if read(path) != protocol:
        raise ValueError("Changed inputs or training program")
    history = []
    while True:
        winners, good, stale = selection(history,base)
        print("Effective",good,"plateau",stale,"leaders",[r["round"] for r in winners.values()],flush=True)
        if good >= protocol["minimum"] and stale >= protocol["plateau"]:
            break
        file = store / f"fit{len(history)+1:03d}.json"
        if file.exists():
            record = read(file)
            if (record["round"] != len(history)+1 or record["config"] != propose(history,winners,base)[0]
                    or (record["improved"] and sha256(store / record["file"]) != record["sha256"])):
                raise ValueError("Changed training record")
        else:
            record = iteration(samples,store,history,winners)
        history.append(record)
    freeze(out,store,protocol,history,winners,good,stale)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--archive", type=Path, required=True)
    cli.add_argument("--device", choices=("cuda","cpu"), default="cuda")
    run(**vars(cli.parse_args()))
