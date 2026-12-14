"""Fit matched thermal-only and multispectral daylight models on reviewed UTC dates."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import scipy
import sklearn

from . import daylight, local_calibration, local_evidence, night_calibration as shared
from .context_detector import aggregate, counts
from .control_calibration import fit_threshold
from .native_validation import save
from .observations import FULL_SIZE, index_clm
from .rule import parse_utc, write_records
from .viirs_clear_support import sha256
from module2 import daylight_channels as channels, diagnostic_samples as reviewed
from module2.paired_metrics import equal_alerts
from module2.reference_events import group_events
from module2.seasonal_benchmark import merge_scan


MONTHS = ("2026-03", "2024-04", "2024-07")
RATES = (1000, 700, 400, 150)


def samples(args, prior):
    masks = index_clm(args.cloud_dir)
    if any(sha256(args.refs / f) != h for f, h in prior["references"].items()):
        raise ValueError("March reference input changed")
    for r, digest, a in local_calibration.development_arrays(args.refs, args.cloud_dir):
        if r["phase"] != "day":
            continue
        stage = "development" if r["cohort"] == "holdout" else r["cohort"]
        if prior["inputs"][digest] != dict(scan_utc=r["scan_utc"], window=r["window"], phase="day", stage=stage):
            raise ValueError("Mismatched March sample")
        stamp = parse_utc(r["scan_utc"]).strftime("%Y%m%d%H%M%S")
        cloud, = [p for (sub, utc, _), p in masks.items() if sub == "1050" and utc == stamp]
        clm = sha256(cloud)
        if r.get("clm_sha256", clm) != clm:
            raise ValueError("March cloud mask changed")
        yield r, a, stage, dict(thermal=digest, clm=clm)
    folder, plan = args.season / "seasonal", args.season / "windows.json"
    digest = sha256(plan)
    for i, r, meta in reviewed.reviewed_cases(folder, plan, "day"):
        stage = shared.seasonal_stage(r["scan_utc"])
        a = reviewed.cached_arrays(folder, i, digest)
        reviewed.check_counts(folder, i, digest, r, a)
        path = folder / "data" / f"{i:03d}.json"
        old = json.loads(path.read_bytes())["case"]["native"]
        if codes(a["positive"] & a["owned"], r["window"]) != old["positives"]:
            raise ValueError("Seasonal reference location changed")
        yield r, a, stage, dict(thermal=sha256(path.with_suffix(".npz")), clm=meta["clm_sha256"],
                                checkpoint=sha256(path), core=i)


def codes(mask, window):
    y, x = np.nonzero(mask)
    return ((y + window["row"]) * FULL_SIZE + x + window["col"]).tolist()


def prepare(args, prior):
    index = json.loads((args.cache / "index.json").read_bytes())
    if (index["parent"] != sha256(args.season / "detector_lock.json") or
            index["plan"] != sha256(args.season / "windows.json") or
            index["extractor"] != sha256(Path(channels.__file__)) or index["channels"] != list(channels.CHANNELS)):
        raise ValueError("Daylight extraction identity changed")
    batches, inputs, dates, events = [], {}, {}, []
    for r, a, stage, identity in samples(args, prior):
        stamp, win = r["scan_utc"], r["window"]
        key = channels.cache_key(stamp, win)
        if key in inputs or dates.setdefault(stamp[:10], stage) != stage:
            raise ValueError("Duplicate daylight input or date crosses partitions")
        optical = channels.load(args.cache, index, r, thermal_plane=a["fine"][0])
        fields = daylight.features(a, optical)
        valid = a["eligible"] & a.get("owned", True)
        masks = {k: valid & a[k] for k in ("positive", "background", "weak", "edge")}
        if (np.any(masks["positive"] & masks["background"]) or np.any(masks["weak"] & ~masks["positive"])
                or ("high" in a and np.any(a["high"] & ~a["positive"]))):
            raise ValueError("Invalid daylight reference support")
        for code in codes(masks["positive"], win):
            events.append(dict(scan_utc=stamp, phase="day", cohort=stage,
                               row_2km=code // FULL_SIZE, col_2km=code % FULL_SIZE))
        inputs[key] = dict(stage=stage, **index["windows"][key], **identity)
        if stage != "train":
            spec = prior["phase"]["day"]
            fields["protected"] = local_evidence.scores(a, "day", spec["model"])[spec["selected"]["name"]]
        batches.append(dict(scan_utc=stamp, window=win, stage=stage, eligible=valid,
                            observable=a["eligible"], **masks, **fields))
    if set(inputs) != set(index["windows"]):
        raise ValueError("Incomplete thermal and reflective pairing")
    group_events(events)
    return batches, dict(inputs=inputs, dates=dates, scans=index["scans"],
                         proxy_events=len({r["event_id"] for r in events}))


def train(batches):
    models = {}
    for group in ("thermal", "matched", "optical"):
        subset = []
        for b in batches:
            if b["stage"] != "train":
                continue
            use = b["eligible"] if group == "thermal" else b["eligible"] & b["optical"]
            x = b["x"] if group == "optical" else b["x"][..., :len(daylight.THERMAL)]
            subset.append(dict(stage="train", x=x, positive=use & b["positive"], background=use & b["background"]))
        models[group] = shared.fit_models(subset)
    return models


def evaluate(batches, name, cutoff, *, exclude=None, radius=0):
    by_time = defaultdict(list)
    for b in batches:
        valid = b["eligible"]
        if exclude is not None:
            valid = valid & shared.novel_mask(b["window"], exclude, radius)
        active = daylight.thermal.alerts(b["scores"][name], cutoff, valid)
        pos = valid & b["positive"]
        m = counts(active, b, valid)
        for key in ("weak", "edge"):
            mask = pos & b[key]
            m[key] = int(mask.sum())
            m[key + "_exact"] = int((mask & active).sum())
        m["hit_cores"] = int(m["exact"] > 0)
        row = dict(methods={name: m}, positives=codes(pos, b["window"]),
                   alarms={name: codes(active, b["window"])})
        by_time[b["scan_utc"]].append(dict(scan_utc=b["scan_utc"], phase="day", region="", native=row))
    return aggregate([merge_scan(cases, "native")["methods"][name] for cases in by_time.values()])


def trials(batches, models, prior):
    cal = [b for b in batches if b["stage"] == "calibration"]
    dev = [b for b in batches if b["stage"] == "development"]
    for b in cal + dev:
        b["scores"] = daylight.score_maps(b, b["observable"], models)
        b["scores"]["baseline"] = b["baseline"]
        if b["stage"] == "development":
            b["scores"]["protected"] = b["protected"]
    rows = []

    def add(name, ppm, cutoff, monthly=None):
        metrics = evaluate(dev, name, cutoff)
        for month in MONTHS:
            group = [b for b in dev if b["scan_utc"].startswith(month)]
            metrics[month + "_background"] = sum(int(b["background"].sum()) for b in group)
            metrics[month + "_alarms"] = sum(int((b["scores"][name][b["background"]] > cutoff).sum())
                                              for b in group)
            metrics[month + "_cap"] = len(monthly[month])*ppm//1000000 if monthly else None
            metrics[month + "_cal"] = int((monthly[month] > cutoff).sum()) if monthly else None
        rows.append(dict(name=name, ppm=ppm, cutoff=cutoff, **metrics))

    add("baseline", None, prior["baseline"]["cutoff"])
    add("protected", None, prior["selected"]["cutoff"])
    for name in cal[0]["scores"]:
        if name == "baseline":
            continue
        backgrounds = {month: np.concatenate([b["scores"][name][b["background"]] for b in cal
                                               if b["scan_utc"].startswith(month)]) for month in MONTHS}
        for ppm in RATES:
            cutoff = max(fit_threshold(values, ppm)[0] for values in backgrounds.values())
            if not np.isfinite(cutoff) or cutoff >= 2.:
                continue  # Reaching the budget would suppress protected thermal anchors.
            add(name, ppm, cutoff, backgrounds)
    return rows


def choose(rows, *, optical=False):
    baseline, = [r for r in rows if r["name"] == "baseline"]
    candidates = [r for r in rows if r["ppm"] is not None and (not optical or r["name"].startswith("optical_")) and all(
        r[m + "_cal"] <= r[m + "_cap"] and r[m + "_background"] > 0
        and 1000 * r[m + "_alarms"] <= r[m + "_background"] for m in MONTHS)]
    if not candidates:
        if optical:
            return None
        raise ValueError("No candidate respected each monthly background budget")
    def eligible(r):
        return (baseline["exact"] > 0 and 10*r["exact"] >= 11*baseline["exact"]
                and all(r[k] >= baseline[k] for k in ("one_cell", "weak_exact", "edge_exact")))
    def priority(r):
        objective = (r["exact"], r["one_cell"], r["weak_exact"]) if optical else (
            r["weak_exact"], r["edge_exact"], r["exact"], r["one_cell"])
        return (eligible(r), *objective, -r["background_alerts"])
    selected = max(candidates, key=priority)
    return dict(selected, development_checks=eligible(selected))


def ablation(dev):
    """Match training support, development support and per-window alert counts."""
    pairs = [name for name in dev[0]["scores"] if name.startswith(("optical_", "matched_"))
             and name != "optical_rule"]
    cohort = []
    for b in dev:
        valid = b["eligible"] & b["optical"]
        budget = np.zeros_like(valid)
        budget.flat[np.flatnonzero(valid)[:int(valid.sum()) // 1000]] = True
        scores = {name: equal_alerts(b["scores"][name], budget, valid) for name in pairs}
        if any(v is None for v in scores.values()):
            raise ValueError("Incomplete optical ablation ranking")
        cohort.append(dict(b, eligible=valid, scores=scores))
    return {name: evaluate(cohort, name, .5) for name in pairs}


def run(args):
    if args.output.exists():
        raise FileExistsError("Use an unused daylight model directory")
    parent = args.season / "detector_lock.json"
    prior = local_calibration.checked_profile(parent, args.land_zip)
    batches, lock = prepare(args, prior)
    dev = [b for b in batches if b["stage"] == "development"]
    print(len(batches), "windows", len(dev), "development", lock["proxy_events"], "events", flush=True)
    models = train(batches)
    rows = trials(batches, models, prior["phase"]["day"])
    selected = choose(rows)
    optical = choose(rows, optical=True)
    print("Development selection", selected, flush=True)
    seen = shared.reference_cells(b for b in batches if b["stage"] != "development")
    sensitivity = []
    for radius in (0, 1, 5, 10):
        subset = {r["name"]: evaluate(dev, r["name"], r["cutoff"], exclude=seen, radius=radius)
                  for r in (rows[0], rows[1], selected, optical) if r is not None}
        sensitivity.append(dict(radius=radius, methods=subset))
    support = {}
    for stage in ("train", "calibration", "development"):
        group = [b for b in batches if b["stage"] == stage]
        support[stage] = dict(windows=len(group), eligible=sum(int(b["eligible"].sum()) for b in group),
            optical=sum(int((b["eligible"] & b["optical"]).sum()) for b in group),
            positive=sum(int(b["positive"].sum()) for b in group), background=sum(int(b["background"].sum()) for b in group))
    lock.update(phase="day", sources=daylight.sources(), parent=sha256(parent), land=sha256(args.land_zip),
                prior_model=prior["phase"]["day"]["model"],
                ablation=ablation(dev), ablation_protocol="Same optical-supported train and development cells. "
                "Within each development window rank the top floor(eligible optical cells / 1000) scores.",
                plan=sha256(args.season / "windows.json"), audit=sha256(args.season / "seasonal/audit.json"),
                cache=sha256(args.cache / "index.json"), calibration=sha256(Path(__file__)),
                shared=sha256(Path(shared.__file__)), extractor=sha256(Path(reviewed.__file__)),
                features=daylight.THERMAL + daylight.OPTICAL, selected=selected, support=support,
                optical_comparator=optical, calibration_ppm=RATES,
                selection="Per-month background guard. Require physical gain and preserve weak, edge and "
                          "one-cell hits for development checks. Rank primary by weak then edge hits. "
                          "Rank secondary optical comparator by exact hits only after these same checks.",
                baseline=rows[0], protected=rows[1], spatial_sensitivity=sensitivity,
                seen_day_cells=shared.reference_cells(batches),
                environment=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                                 sklearn=sklearn.__version__, joblib=joblib.__version__),
                purpose="Development only. March 2026, April and July 2024 are excluded from independent testing.")
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        folder = Path(tmp) / "model"
        (folder / "data").mkdir(parents=True)
        weights = folder / "data/day.joblib"
        joblib.dump(models, weights, compress=3)
        write_records(folder / "development.csv", rows)
        lock.update(weights_sha256=sha256(weights), trials_sha256=sha256(folder / "development.csv"))
        save(folder / "detector_lock.json", lock)
        _, restored = daylight.load_detector(folder / "detector_lock.json")
        for b in dev:
            maps = daylight.score_maps(b, b["observable"], restored)
            for policy in (selected, optical):
                if policy and not np.array_equal(maps[policy["name"]], b["scores"][policy["name"]]):
                    raise ValueError("Serialized daylight model disagrees with development")
        folder.rename(args.output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("season", "refs", "cloud-dir", "land-zip", "cache", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    run(cli.parse_args())
