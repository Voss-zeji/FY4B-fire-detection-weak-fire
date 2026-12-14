"""Calibrate window-independent native fire detectors from the verified March development caches."""

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import local_evidence, thermal_context
from .context_detector import aggregate, counts
from .control_calibration import fit_threshold
from .native_validation import save
from .observations import Window, index_clm
from .rule import parse_utc
from .viirs_clear_support import sha256
from module2.reference_events import group_events
from module2.regional_samples import clouds


def development_arrays(refs, cloud_dir, *, include_train=True):
    """The original cache calls the development cohort holdout. It is not a final test."""
    cohorts = ("calibration", "holdout", "train") if include_train else ("calibration", "holdout")
    splits = json.loads((refs / "splits.json").read_bytes())
    cells = {}
    with (refs / "positive_cells.csv").open(encoding="utf-8-sig", newline="") as stream:
        for r in csv.DictReader(stream):
            if r["cohort"] in cohorts:
                records = json.loads(r["viirs"])
                closest = min(records, key=lambda v: abs(v["line_offset_s"]))
                cells.setdefault(r["sample_sha256"], []).append(
                    (int(r["row_2km"]), int(r["col_2km"]), closest["frp_mw"]))
    masks = index_clm(cloud_dir)
    windows = [(r, Path(r["sample"]), r["sample_sha256"]) for r in splits["windows"]
               if r["cohort"] in cohorts]
    for meta in sorted((refs / "data/regions").glob("*.json")):
        r = json.loads(meta.read_bytes())
        if r["cohort"] in ("calibration", "development"):
            windows.append((r, meta.with_suffix(".npz"), r["sha256"]))
    for r, path, digest in windows:
        if sha256(path) != digest:
            raise ValueError(f"Development sample changed: {path}")
        with np.load(path, allow_pickle=False) as f:
            a = dict(f)
        when = parse_utc(r["scan_utc"])
        pos = a["positive"]
        if "sample_sha256" in r:
            win = Window(**r["window"])
            mask, = [v for (sub, t, _), v in masks.items() if sub == "1050" and t == when.strftime("%Y%m%d%H%M%S")]
            a["edge"] = clouds(mask, win)[-1]
            restored = np.zeros_like(pos)
            a["weak"] = np.zeros_like(pos)
            for y, x, frp in cells.get(digest, []):
                loc = y - win.row, x - win.col
                restored[loc] = True
                a["weak"][loc] = frp is not None and 0 < frp < 10
            if not np.array_equal(restored, pos):
                raise ValueError("Reference reconstruction mismatch")
        allowed = {"train": range(1, 17), "calibration": range(19, 21),
                   "holdout": range(22, 26), "development": range(22, 26)}
        if when.strftime("%Y-%m") != "2026-03" or when.day not in allowed[r["cohort"]]:
            raise ValueError("Observation outside the registered cohort dates")
        if np.any((pos & a["background"]) | ((pos | a["background"]) & ~a["eligible"])):
            raise ValueError("Unexpected overlap in cached labels")
        yield r, digest, a


RATES = (1000, 850, 750, 600, 500, 400, 300, 250, 200, 150, 100, 75, 50)


def trial_table(stages, phase, model):
    def evaluate(a):
        scores = local_evidence.scores(a, phase, model)
        key = "physical" if "physical" in a else ("hot" if phase == "day" else "peak")
        scores["baseline"] = a[key]
        scores.update(local_evidence.branches(a, phase, model["context"], scores["local_contrast"]))
        return scores

    calibration = [(a, evaluate(a)) for a in stages["calibration"]]
    development = [(a, evaluate(a)) for a in stages["development"]]
    trials = []
    def statistics(score, cutoff):
        checks = []
        for a, s in development:
            active = score(s) > cutoff
            m = counts(active, a)
            m["weak_exact"] = int((a["weak"] & active).sum())
            m["weak_n"] = int(a["weak"].sum())
            m["edge_exact"] = int((a["edge"] & active & a["positive"]).sum())
            m["hit_windows"] = int(m["exact"] > 0)
            checks.append(m)
        return aggregate(checks)

    for method in (*local_evidence.METHODS, "baseline"):
        controls = np.concatenate([s[method][a["background"]] for a, s in calibration])
        for rate in RATES:
            threshold, cap = fit_threshold(controls, rate)
            if not np.isfinite(threshold):
                continue
            total = statistics(lambda fields: fields[method], threshold)
            trials.append(dict(name=method, ppm=rate, cutoff=threshold,
                               calibration_alerts=int((controls > threshold).sum()),
                               calibration_background=len(controls), cap=cap, development=total))
    # Allocate the remaining background budget after protecting stronger detections.
    methods = ("rank", "relative") if phase == "day" else ("relative",)
    anchors = ("absolute", "cluster") if phase == "day" else ("absolute",)
    bg = {k: np.concatenate([s[k][a["background"]] for a, s in calibration])
          for k in (*anchors, "wide", *methods)}
    n = len(bg["wide"])
    for anchor in anchors:
        for reserve in (0, 5, 50):
            wide = fit_threshold(bg["wide"], reserve)[0] if reserve else np.inf
            fixed = (bg[anchor] > 0) | (bg["wide"] > wide)
            available = int(n // 1000 - fixed.sum())
            if available < 1:
                continue
            for method in methods:
                values = bg[method][~fixed]
                last_cap = None
                for rate in RATES:
                    cap = min(n * rate // 1_000_000, available)
                    if cap == last_cap:
                        continue
                    last_cap = cap
                    threshold = float(np.partition(values, -cap-1)[-cap-1])
                    if not np.isfinite(threshold):
                        continue
                    spec = dict(anchor=anchor, weak=method, threshold=threshold,
                                wide_threshold=float(wide) if np.isfinite(wide) else None)
                    alarms = int((local_evidence.combined(bg, spec) > 0).sum())
                    if alarms > n // 1000:
                        raise ValueError("Joint budget exceeded")
                    total = statistics(lambda fields: local_evidence.combined(fields, spec), 0)
                    trials.append(dict(name="protected", ppm=rate, cutoff=0., calibration_alerts=alarms,
                                       cap=n // 1000, calibration_background=n, rescue=spec,
                                       reserve_ppm=reserve, development=total))
    return trials


def choose(trials):
    """Select by development only. Use the frozen 0.1% physical reference as comparator."""
    base, = [t for t in trials if t["name"] == "baseline" and t["ppm"] == 1000]
    eligible = [t for t in trials if t["name"] != "baseline" and t["development"]["reference"]
                and t["development"]["background"] > 0
                and t["development"]["background_alerts"] * 1000 <= t["development"]["background"]]
    if not eligible:
        raise ValueError("No candidate within the development background budget")

    def priority(t):
        m = t["development"]
        return (m["exact"], m["one_cell"], m["weak_exact"], m["hit_windows"], -m["background_alerts"])

    return max(eligible, key=priority), base


def source_hashes():
    source = Path(__file__).resolve().parents[1]
    names = ("module1/local_calibration", "module1/local_evidence", "module1/cloud_recovery",
             "module1/rule", "module1/observations", "module1/learn", "module1/supervised",
             "module1/landcover", "module1/inland", "module1/input_inventory",
             "module1/core_inference", "module1/compare", "module1/context_detector",
             "module1/thermal_context", "module1/reference", "module1/negative_support",
             "module1/control_calibration", "module1/native_models", "module1/native_validation",
             "module2/regional_samples", "module2/regional_windows", "module2/independent_windows",
             "module2/fhs_inventory", "module2/fhs_replay", "module2/reference_events")
    return {name: sha256(source / (name + ".py")) for name in names}


def checked_profile(path, land_zip):
    config = json.loads(path.read_bytes())
    if config["sources"] != source_hashes() or config["land_sha256"] != sha256(land_zip):
        raise ValueError("Profile dependencies or land mask have changed")
    return config


def fit(refs, cloud_dir, land_zip):
    stages = {phase: {k: [] for k in ("train", "calibration", "development")} for phase in ("day", "night")}
    seen, inputs, events = {}, {}, []
    for r, digest, a in development_arrays(refs, cloud_dir):
        cohort = "development" if r["cohort"] == "holdout" else r["cohort"]
        day = r["scan_utc"][:10]
        if digest in inputs or seen.setdefault(day, cohort) != cohort:
            raise ValueError("Duplicate sample or date crosses cohorts")
        inputs[digest] = dict(scan_utc=r["scan_utc"], window=r["window"], phase=r["phase"], stage=cohort)
        stages[r["phase"]][cohort].append(a)
        for y, x in zip(*np.nonzero(a["positive"])):
            events.append(dict(scan_utc=r["scan_utc"], row_2km=r["window"]["row"] + int(y),
                               col_2km=r["window"]["col"] + int(x), phase=r["phase"], cohort=cohort))
    group_events(events)
    report = dict(sources=source_hashes(), inputs=inputs, land_sha256=sha256(land_zip),
                  proxy_events=len({r["event_id"] for r in events}), cohort_by_date=seen,
                  references={p: sha256(refs / p) for p in ("positive_cells.csv", "splits.json", "regional_windows.json")},
                  phase={})
    for phase, groups in stages.items():
        model = local_evidence.fit(groups["train"], phase)
        linear = [SimpleNamespace(frame=SimpleNamespace(fine=a["fine"], coarse=a["coarse"],
                                  positive=a["positive"]), background=a["background"],
                                  temporal_fine=a["temporal"]) for a in groups["train"]]
        model["context"] = thermal_context.fit_linear(linear)
        trials = trial_table(groups, phase, model)
        pick, base = choose(trials)
        if "rescue" in pick:
            model["rescue"] = pick["rescue"]
        verified = []
        for sample in groups["development"]:
            values = local_evidence.scores(sample, phase, model)[pick["name"]]
            verified.append(counts(values > pick["cutoff"], sample))
        if any(pick["development"][k] != value for k, value in aggregate(verified).items()):
            raise ValueError("Inference path did not reproduce the selected detector")
        report["phase"][phase] = dict(selected=pick, baseline=base, trials=trials, model=model,
                                      windows={k: len(v) for k, v in groups.items()})
        print(phase, "selected", pick, "baseline", base["development"], flush=True)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("refs", "cloud-dir", "land-zip", "profile"):
        cli.add_argument("--" + name, type=Path, required=True)
    args = cli.parse_args()
    if args.profile.exists():
        cli.error("Profile already exists")
    report = fit(args.refs, args.cloud_dir, args.land_zip)
    args.profile.parent.mkdir(parents=True, exist_ok=True)
    save(args.profile, report)
