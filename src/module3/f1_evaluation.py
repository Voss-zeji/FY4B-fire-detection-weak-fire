"""Audit the frozen F1 selection, then compare it on the registered March replay."""

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import coverage_confirm as old, coverage_data as data, f1_train, fire_f1 as f1, report


def verify_training(root):
    out, store = f1.folders(root)
    model = f1.Detector(root)
    protocol = read(out / "protocol.json")
    if (sha256(out / "protocol.json") != model.spec["plan"]
            or sha256(Path(f1_train.__file__)) != protocol["trainer"]
            or sha256(Path(f1_train.weak_fire.__file__)) != protocol["labels"]
            or sha256(data.output(root) / "split.json") != protocol["split"]):
        raise ValueError("Training protocol changed")
    for name, checksum in model.spec["tables"].items():
        if sha256(out / (name+".csv")) != checksum:
            raise ValueError("Changed training ledger")
    history = []
    for i in range(1, model.spec["attempts"] + 1):
        trial = read(store / f"fit{i:03d}.json")
        curve = trial["curve"]
        best = max(curve, key=lambda r: r["mean"])
        gain = best["mean"] - curve[0]["mean"]
        if (trial["config"] != f1_train.proposal(history)[0] or trial["round"] != i
                or trial["epochs"] != len(curve)-1 or trial["best_epoch"] != best["epoch"]
                or trial["gain"] != gain or trial["improved"] != (gain >= protocol["gain"])
                or (trial["improved"] and sha256(store / trial["file"]) != trial["sha256"])):
            raise ValueError(f"Changed trial {i}")
        history.append(trial)
    winners = f1_train.candidates(history)
    good, stale, value = f1_train.progress(history)
    if (good < protocol["minimum"] or stale < protocol["plateau"]
            or value != model.spec["development_macro"] or good != model.spec["successes"]):
        raise ValueError("Unfinished campaign")
    for p, winner in winners.items():
        if winner["round"] != model.spec["selected"][p]["round"]:
            raise ValueError("Selection drift")
    return model, winners


def check_cutoffs(root, model, winners):
    """Calibrate the previous score with the identical objective before March scoring."""
    cal = list(data.items(root, ["calibration"]))
    baseline = old.Detector(root)
    panel = f1_train.Panel(root, "calibration", model.guide, "cpu")
    cuts = panel.calibrate(np.stack(model.score(cal)))
    if any(cuts[p][0] != model.cutoffs[p] for p in f1.PHASES):
        raise ValueError("Calibration drift")
    reference = panel.calibrate(np.stack(baseline.score(cal)))
    dev = list(data.items(root, ["development"]))
    panel = f1_train.Panel(root, "development", model.guide, "cpu")
    actual = panel.evaluate(np.stack(model.score(dev)), model.cutoffs)
    if any(actual[p] != winners[p]["dev"][p] for p in f1.PHASES):
        raise ValueError("Deployment does not reproduce development scores")
    return {p: reference[p][0] for p in f1.PHASES}


def check_examples(root, model, cube):
    """Check raw-image replay tiles against the same registered scans and positions."""
    _, store = f1.folders(root)
    result = {}
    for p in f1.PHASES:
        folder = store / ("example_" + p)
        receipt = read(folder / "summary.json")["product"]
        file = folder / "fire_2km.npz"
        if (receipt["coverage_lock"] != model.lock or receipt["mode"] != "coverage_f1"
                or receipt["sha256"] != sha256(file)):
            raise ValueError("Different raw replay")
        with np.load(file, allow_pickle=False) as grid:
            row, col = grid["origin"]
            stamp, fire = str(grid["scan_utc"]), grid["fire"]
            for x in range(0, fire.shape[1], 128):
                i, = np.flatnonzero((cube["stamp"] == stamp) & (cube["phase"] == p)
                                    & (cube["row"] == row) & (cube["col"] == col + x))
                sl = np.s_[:, x:x+128]
                issued = fire[sl] == 1
                np.testing.assert_array_equal(fire[sl] != 255, cube["native"][i])
                np.testing.assert_array_equal(issued, cube["issued"][i])
                np.testing.assert_array_equal(grid["score"][sl][issued], cube["score"][i][issued])
        result[p] = {k: receipt[k] for k in ("entry", "valid", "alerts", "sha256")}
    return result


def monitor_locations(root):
    dest = data.output(root)
    path = dest.parent / "perturbation_monitor_pairs.csv"
    if sha256(path) != read(dest / "diagnostics.json")["monitor"]:
        raise ValueError("Changed Monitor file")
    hits = defaultdict(list)
    with path.open(encoding="utf8") as stream:
        for r in csv.DictReader(stream):
            if r["stage"] == "retrospective" and int(r["method"]):
                hits[r["core"]].append((r["scan_utc"], int(r["row_2km"]), int(r["col_2km"])))
    return hits


def summarize(key, row):
    extras = f1.metrics(row, known=True)
    return dict(**key, **row, **f1.metrics(row),
                **{"known_"+k: v for k, v in extras.items() if k.endswith("_f1") or k == "joint"})


def compare(root, records, cube, recalibrated):
    archive = data.storage(root) / "march_scores.npz"
    baseline = data.output(root)
    if sha256(archive) != read(baseline / "confirmation.json")["archive"]:
        raise ValueError("Previous March archive changed")
    with np.load(archive, allow_pickle=False) as saved:
        previous = {k: saved[k] for k in saved.files}
    for k in ("native","common","stamp","row","col","phase"):
        np.testing.assert_array_equal(previous[k], cube[k])
    locations = monitor_locations(root)
    plan = read(baseline / "split.json")
    roles = {z["case"]["name"]: z["role"] for z in plan["windows"] if z["role"] in ("spatial","march_other")}
    limited = old.Detector(root, "limited").cutoffs
    totals, daily = defaultdict(Counter), defaultdict(Counter)
    for i, (c, a, _) in enumerate(records):
        phase, stamp = c["phase"], c["scan_utc"]
        role = roles.pop(c["name"])
        sl = np.s_[16:144, 16:144]
        common, official = a["common"][sl], a["fhs"][sl]
        np.testing.assert_array_equal(common, cube["common"][i])
        picked = np.zeros_like(common)
        for scan, row, col in locations.pop(c["name"], []):
            y, x = row - c["core"]["row"], col - c["core"]["col"]
            if scan != stamp or not (0 <= y < 128 and 0 <= x < 128 and common[y, x]):
                raise ValueError("Unexpected Monitor location")
            picked[y, x] = True
        flags = dict(fhs=official, monitor=picked, screen=previous["issued"][i],
                     limited=previous["score"][i] >= limited[phase],
                     recalibrated=previous["score"][i] >= recalibrated[phase],
                     old_matched=previous["matched"][i], f1_matched=cube["matched"][i],
                     f1=cube["issued"][i])
        if any(flags[k].sum() != official.sum() for k in ("monitor", "old_matched", "f1_matched")):
            raise ValueError("Unequal fixed budgets")
        frp = a["frp"][sl]
        positive = a["positive"][sl] & common
        if np.any(positive & (a["background"][sl] | ~np.isfinite(frp) | (frp <= 0))):
            raise ValueError("Conflicting reference or missing power")
        labels = np.where(a["background"][sl], 0, -1)
        labels[positive] = 1 + np.searchsorted([3.,10.], frp[positive], side="right")
        for method, mask in flags.items():
            counts = f1.counts(labels[common], mask[common])
            for scope in ("march", role):
                totals[scope, phase, method].update(counts)
                totals[scope, "pooled", method].update(counts)
            daily[stamp[:10], phase, method].update(counts)
    if roles or locations:
        raise ValueError("Incomplete March inventory")
    score = [summarize(dict(scope=s, phase=p, method=m), row) for (s,p,m),row in totals.items()]
    days = [summarize(dict(date=d, phase=p, method=m), row) for (d,p,m),row in sorted(daily.items())]
    return score, days


def contrasts(scores, days):
    """Paired UTC-day resampling. The same sampled dates apply to both phases."""
    dates = sorted({d["date"] for d in days})
    n = len(dates)
    weights = np.random.default_rng(19).multinomial(n, np.full(n, 1/n), size=10000)
    draws = {}
    macro = []
    for r in scores:
        if r["phase"] != "pooled":
            continue
        scope, method = r["scope"], r["method"]
        group = {v["phase"]: v for v in scores if v["scope"] == scope and v["method"] == method}
        macro.append(dict(scope=scope, method=method, pooled=r["joint"],
                          macro=sum(group[p]["joint"] for p in f1.PHASES) / 2,
                          **{p: group[p]["joint"] for p in f1.PHASES}))
        if scope != "march":
            continue
        for p in f1.PHASES:
            rows = [d for d in days if d["method"] == method and d["phase"] == p]
            if [d["date"] for d in rows] != dates:
                raise ValueError("Incomplete paired dates")
            def pooled(key):
                return weights @ np.asarray([d[key] for d in rows])
            fp = pooled("unmatched")
            joint = np.zeros(len(weights))
            for g in f1.GROUPS:
                tp, ref = pooled(g+"_tp"), pooled(g+"_ref")
                joint += f1.WEIGHTS[g] * 2 * tp / np.where(ref > 0, ref + tp + fp, np.nan)
            draws[method, p] = joint
        draws[method, "macro"] = (draws[method, "day"] + draws[method, "night"]) / 2
    intervals = []
    for comparator in ("screen", "limited", "recalibrated", "fhs"):
        for p in (*f1.PHASES, "macro"):
            diff = draws["f1", p] - draws[comparator, p]
            valid = diff[np.isfinite(diff)]
            low, high = np.quantile(valid, [.025, .975])
            intervals.append(dict(phase=p, comparator=comparator, valid=len(valid), low=low, high=high))
    return macro, intervals


def run(root):
    old.nets.runtime("cpu")
    out, store = f1.folders(root)
    model, winners = verify_training(root)
    dest = out / "evaluation.json"
    path = store / "march.npz"
    receipt = store / "replay.json"
    if dest.exists():
        evidence = read(dest)
        if (evidence["selection"] != model.lock or evidence["archive"] != sha256(path)
                or evidence["source"] != sha256(Path(__file__))
                or any(sha256(out / (k+".csv")) != v for k,v in evidence["tables"].items())):
            raise ValueError("Changed evaluation inputs or outputs")
        with np.load(path, allow_pickle=False) as saved:
            examples = check_examples(root, model, {k: saved[k] for k in saved.files})
        if examples != evidence["examples"]:
            raise ValueError("Raw replay changed")
        print("Verified", model.lock, sha256(dest))
        return
    cutoffs = check_cutoffs(root, model, winners)
    print("Locked old-score calibration", cutoffs, flush=True)
    roles = ["march_other", "spatial"]
    if not receipt.exists():
        if path.exists():
            raise FileExistsError("Incomplete replay archive")
        records, values = old.predict(root, model, roles)
        old.runner.assess(records, values, model.cutoffs)  # ownership and support checks
        old.archive(path, records, values, model.cutoffs)
        data.write(receipt, dict(selection=model.lock, archive=sha256(path), recalibrated=cutoffs))
    else:
        records = list(data.items(root, roles))
    identity = read(receipt)
    if identity != dict(selection=model.lock, archive=sha256(path), recalibrated=cutoffs):
        raise ValueError("Different replay")
    with np.load(path, allow_pickle=False) as saved:
        cube = {k: saved[k] for k in saved.files}
    examples = check_examples(root, model, cube)
    scores, days = compare(root, records, cube, cutoffs)
    macro, intervals = contrasts(scores, days)
    with TemporaryDirectory(dir=store) as folder:
        tmp = Path(folder)
        tables = {k: report.write(tmp, k, v) for k, v in
                  (("summary", scores), ("daily", days), ("comparison", macro), ("paired", intervals))}
        for name in tables:
            (tmp / (name+".csv")).rename(out / (name+".csv"))
        data.write(dest, dict(**identity, source=sha256(Path(__file__)), tables=tables, examples=examples,
                              bootstrap=dict(unit="UTC day", seed=19, draws=10000), independent=False,
                              scope="Same-cell reference association on shared support. Historical data only."))
    print("March", [v for v in macro if v["scope"] == "march"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    run(cli.parse_args().root)
