"""Reproduce cutoff sensitivity from scored March cores without running either model."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from module1.daylight_calibration import codes
from module1.shortlist import top
from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import joint, report, task_rank, task_study


COMPARISONS = {
    "task": ("rank_task", "rank_projected_frozen", "rank_radiometric"),
    "joint": ("joint", "fix_frozen", "detached", "native"),
}


def verified(path, digest):
    if sha256(path) != digest:
        raise ValueError(f"Scored input changed: {path}")
    return path


def distribution(parts):
    if not parts:
        return None
    values = np.concatenate(parts)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite candidate difference")
    median, p95 = np.quantile(values, [.5, .95])
    return dict(n=len(values), mean=float(values.mean()), median=float(median),
                p95=float(p95), max=float(values.max()), nonzero=int(np.count_nonzero(values)))


def differences(samples, primary, control, control_order, k, counts):
    delta = primary - control
    samples["absolute_score_delta"].append(abs(delta))
    if k == len(delta):
        return
    ordered = control[control_order]
    gap = ordered[k-1] - ordered[k]
    treatment_order = np.argsort(-primary, kind="stable")
    samples["control_cutoff_gap"].append([gap])
    samples["treatment_cutoff_gap"].append([primary[treatment_order[k-1]]-primary[treatment_order[k]]])
    baseline_rank = np.empty(len(delta), dtype=int)
    baseline_rank[control_order] = np.arange(1, len(delta)+1)
    selected = treatment_order[:k]
    entered = baseline_rank[selected] > k
    counts["changed_cores"] += int(entered.any())
    if entered.any():
        samples["control_cutoff_gap_in_changed_cores"].append([gap])
        samples["entered_control_rank_below_k"].append(baseline_rank[selected[entered]]-k)
        removed = np.setdiff1d(control_order[:k], selected, assume_unique=True)
        samples["removed_control_rank_above_k"].append(k-baseline_rank[removed])
    counts["possible_change_cores"] += int(gap <= 2*abs(delta).max())


def net_hits(scans, arm, control):
    result = report.turnover(scans, arm, control)
    for key in ("exact", "weak_exact", "one_cell", "background_alerts"):
        result[key+"_delta"] = sum(r["methods"][arm]["counts"][key]
                                   - r["methods"][control]["counts"][key] for r in scans.values())
    return dict(result)


def analyze(folder):
    data = folder/"data"
    cohort_file = data/"cores/march.json"
    cases = read(cohort_file)["cases"]
    summary = read(folder/"task_summary.json")
    task_file = verified(data/"task_march.json", summary["replay"]["task_march.json"])
    joint_file = data/"joint_march.json"
    replay = {"task": read(task_file), "joint": read(joint_file)}
    task_lock = verified(folder/"ranking_lock.json", replay["task"]["lock"])
    joint_lock = verified(folder/"joint_lock.json", replay["joint"]["lock"])
    models = read(task_lock)["phases"]
    temps_file = verified(data/"c13/march.json", replay["task"]["cache"])
    temps_manifest = read(temps_file)["files"]
    old_effects = folder/"task_effects.csv"
    with old_effects.open(encoding="utf8", newline="") as f:
        effects = {(r["panel"], r["arm"], r["control"]): r for r in csv.DictReader(f) if r["budget"] == "released"}

    counts = defaultdict(Counter)
    samples = defaultdict(lambda: defaultdict(list))
    pair_counts = defaultdict(Counter)
    alerts = defaultdict(set)
    for case in cases:
        name, key, phase, stamp = (case[s] for s in ("name", "key", "phase", "scan_utc"))
        with np.load(verified(data/"cores"/(name+".npz"), case["sha256"]), allow_pickle=False) as core:
            with np.load(verified(data/"c13"/(name+".npz"), temps_manifest[name]), allow_pickle=False) as cache:
                temps = dict(cache)
            b, evidence = task_study.candidates(core, temps, "released")
            ids, k = evidence.ids, b.k
            weak = core["positive"] & core["weak"] & b.domain
            counts[key].update(cores=1, alerts=k, candidates=len(ids), zero_budget=int(k==0),
                               reference=int((core["positive"] & b.domain).sum()),
                               candidate_reference=int(core["positive"].flat[ids].sum()),
                               weak_reference=int(weak.sum()), candidate_weak_reference=int(weak.flat[ids].sum()))
        cues = task_rank.rank_cues(evidence, k, models[phase]["models"])
        task_scores = {arm: task_rank.score(evidence, cues, "weak", task_rank.MIX, arm.removeprefix("rank_"),
                                           task_rank.STRENGTH) for arm in COMPARISONS["task"]}
        offsets = verified(data/"joint/march"/(name+".npz"), replay["joint"]["cache"][name])
        with np.load(offsets, allow_pickle=False) as fields:
            joint_scores = {arm: joint.ranked(b, fields[arm], 1.) for arm in COMPARISONS["joint"][:-1]}
        joint_scores["native"] = b.base[b.pool]
        native_logit = joint.prior(b).flat[ids]
        for experiment, scores in (("task", task_scores), ("joint", joint_scores)):
            primary, *controls = COMPARISONS[experiment]
            for arm, values in scores.items():
                flags = top(ids, values, k, b.domain)
                alerts[experiment, key, stamp, arm].update(codes(flags, case["window"]))
            if not k:
                continue
            for arm in controls:
                pair = key, experiment, arm
                order = np.argsort(-scores[arm], kind="stable")
                comparison = native_logit if arm == "native" else scores[arm]
                differences(samples[pair], scores[primary], comparison, order, k, pair_counts[pair])
                if experiment == "task":
                    temp_delta = temps["task"].flat[ids].astype(float)-temps[arm.removeprefix("rank_")].flat[ids]
                    samples[pair]["absolute_candidate_bt_delta_K"].append(abs(temp_delta))

    output = {}
    verified_alerts = set()
    for key, count in counts.items():
        quality = replay["joint"]["quality"][key]
        cells = sum(q["bt_cells"] for q in quality)
        if len(quality) != count["cores"] or not cells:
            raise ValueError(f"Missing C13 quality records for {key}")
        output[key] = dict(count, joint_c13_vs_frozen_valid_K=dict(cells=cells,
                           mean_abs=sum(q["bt_abs_sum"] for q in quality)/cells))
        for experiment, (primary, *controls) in COMPARISONS.items():
            scans = replay[experiment]["panels"][key]["released"]
            for stamp, row in scans.items():
                for arm in (primary, *controls):
                    index = experiment, key, stamp, arm
                    if alerts[index] != set(row["methods"][arm]["alarms"]):
                        raise ValueError(f"Scored alert mismatch: {index}")
                    verified_alerts.add(index)
            result = {}
            for arm in controls:
                turnover = net_hits(scans, primary, arm)
                if experiment == "task" and any(int(effects[key, primary, arm][k]) != v for k,v in turnover.items()):
                    raise ValueError(f"Published treatment effects changed: {key}, {arm}")
                pair = key, experiment, arm
                if sum(len(x) for x in samples[pair].get("entered_control_rank_below_k", [])) != turnover["replaced"]:
                    raise ValueError(f"Cutoff crossings do not match alert changes: {pair}")
                result[arm] = dict(turnover, **pair_counts[pair],
                                   **{field: distribution(parts) for field, parts in samples[pair].items()})
            output[key][experiment] = result
    if verified_alerts != alerts.keys():
        raise ValueError("Incomplete scored scan coverage")
    return dict(independent=False, budget="released", panels=output,
                verification=dict(cores=len(cases), scan_arms=len(verified_alerts),
                    sha256={path.relative_to(folder).as_posix(): sha256(path) for path in
                            (cohort_file, task_file, joint_file, task_lock, joint_lock, temps_file, old_effects)}),
                scope="Retrospective March windows only. Per-core candidate pool is the union of the six native top-8K lists. "
                      "References outside that pool cannot be recovered, including references in K=0 cores. "
                      "Turnover counts replacements at fixed K. Cutoff gap is the score at rank K minus that at K+1. "
                      "Possible change cores have gaps no greater than twice their largest absolute score change. "
                      "The task ranking scale and the joint logit scale are separate. The joint native comparison uses the "
                      "logit of the native vote for score differences and the original vote for selection. "
                      "The joint cache stores score offsets and a valid-mask C13 summary against the frozen model. "
                      "It cannot resolve candidate-only brightness or joint-versus-detached brightness differences.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--module3", type=Path, default=Path("results/module3"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = analyze(args.module3)
    if args.output is None:
        print(json.dumps(result, indent=2, allow_nan=False))
    elif args.output.exists():
        if read(args.output) != result:
            raise ValueError(f"Different result already exists: {args.output}")
        print(f"Verified {args.output}")
    else:
        with args.output.open("x", encoding="utf8") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
