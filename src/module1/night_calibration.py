"""Train a nighttime heat ranker on reviewed dates and lock a fixed operating point."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import scipy
from scipy.ndimage import maximum_filter
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from . import local_calibration, night_consensus as night
from .context_detector import aggregate, counts
from .control_calibration import fit_threshold
from .native_validation import save
from .observations import FULL_SIZE, index_clm
from .rule import parse_utc, write_records
from .viirs_clear_support import sha256
from module2 import diagnostic_samples as reviewed
from module2.reference_events import group_events
from module2.seasonal_benchmark import merge_scan


def seasonal_stage(stamp):
    date = parse_utc(stamp).date()
    first = {"2024-04": 26, "2024-07": 5}.get(str(date)[:7])
    if first is None or not 0 <= date.day - first < 5:
        raise ValueError("Only reviewed April and July dates can enter this development cycle")
    return ("train", "train", "train", "calibration", "development")[date.day - first]


def samples(args, prior):
    masks = index_clm(args.cloud_dir)
    if any(sha256(args.refs / f) != digest for f, digest in prior["references"].items()):
        raise ValueError("Earlier March references changed")
    for r, digest, a in local_calibration.development_arrays(args.refs, args.cloud_dir):
        if r["phase"] != "night":
            continue
        stage = "development" if r["cohort"] == "holdout" else r["cohort"]
        if prior["inputs"][digest] != dict(scan_utc=r["scan_utc"], window=r["window"],
                                          phase="night", stage=stage):
            raise ValueError("Changed March date, phase or sample")
        stamp = parse_utc(r["scan_utc"]).strftime("%Y%m%d%H%M%S")
        path, = [p for (sub, t, _), p in masks.items() if sub == "1050" and t == stamp]
        mask = sha256(path)
        if mask != r.get("clm_sha256", mask):
            raise ValueError("Changed March CLM")
        yield r, a, stage, dict(sha256=digest, clm_sha256=mask, clm=path.name)
    folder, plan = args.season / "seasonal", args.season / "windows.json"
    digest = sha256(plan)
    if json.loads(plan.read_bytes())["sources"]["profile"] != sha256(args.season / "detector_lock.json"):
        raise ValueError("Wrong parent model for reviewed windows")
    for i, r, meta in reviewed.reviewed_cases(folder, plan, "night"):
        a = reviewed.cached_arrays(folder, i, digest)
        reviewed.check_counts(folder, i, digest, r, a)
        checkpoint = folder / "data" / f"{i:03d}.json"
        old = json.loads(checkpoint.read_bytes())["case"]["native"]
        y, x = np.nonzero(a["positive"] & a["owned"])
        cells = ((y + r["window"]["row"]) * FULL_SIZE + x + r["window"]["col"]).tolist()
        if cells != old["positives"] or np.any(a["high"] & ~a["positive"]):
            raise ValueError("Reviewed reference locations or confidence subset changed")
        source = dict(sha256=sha256(folder / "data" / f"{i:03d}.npz"), core=i,
                      checkpoint_sha256=sha256(checkpoint), clm_sha256=meta["clm_sha256"], clm=r["clm"])
        yield r, a, seasonal_stage(r["scan_utc"]), source


def prepare(args, prior):
    batches = []
    inputs, days, events = {}, {}, []
    for r, a, stage, source in samples(args, prior):
        stamp, win = r["scan_utc"], r["window"]
        digest = source.pop("sha256")
        if digest in inputs or days.setdefault(stamp[:10], stage) != stage:
            raise ValueError("Duplicate input or date crossing partitions")
        x, thermal = night.features(a)
        valid = a["eligible"].copy()
        if "owned" in a:
            valid &= a["owned"]
        masks = {k: valid & a[k] for k in ("positive", "background", "weak", "edge")}
        if np.any(masks["positive"] & masks["background"]) or np.any(masks["weak"] & ~masks["positive"]):
            raise ValueError("Invalid reference partition")
        for y, z in zip(*np.nonzero(masks["positive"])):
            events.append(dict(scan_utc=stamp, row_2km=win["row"]+int(y), col_2km=win["col"]+int(z),
                               cohort=stage, phase="night"))
        inputs[digest] = dict(scan_utc=stamp, window=win, stage=stage, **source)
        base = a["physical"] if "physical" in a else a["peak"]
        batches.append(dict(eligible=valid, x=x, thermal=thermal, stage=stage, scan_utc=stamp,
                            window=win, baseline=base, **masks))
    group_events(events)
    print(len(batches), "night windows", len(days), "dates", len(events), "reference cells", flush=True)
    return batches, dict(inputs=inputs, stages=days, proxy_events=len({r["event_id"] for r in events}))


def fit_models(batches):
    training = [b for b in batches if b["stage"] == "train"]
    x, y = [], []
    for b in training:
        mask = b["positive"] | b["background"]
        x.append(b["x"][mask])
        y.append(b["positive"][mask])
    x, y = np.concatenate(x), np.concatenate(y)
    if not y.any() or y.all():
        raise ValueError("Both training classes are required")
    linear = LogisticRegression(C=.2, class_weight="balanced", max_iter=300, solver="newton-cg")
    # No internal pixel-level validation split. Calibration is by disjoint dates only.
    tree = HistGradientBoostingClassifier(max_iter=90, max_leaf_nodes=12, min_samples_leaf=50,
                                         learning_rate=.08, l2_regularization=5., early_stopping=False,
                                         random_state=0)
    linear.fit(x, y)
    if linear.n_iter_[0] >= linear.max_iter:
        raise ValueError("Night regression did not converge")
    tree.fit(x, y, sample_weight=np.where(y, 10., 1.))
    return {"logistic": linear, "boosted": tree}


def measure(batches, name, cutoff):
    """Match one-to-one across adjacent cores within a scan, including zero-hit cores."""
    scans = defaultdict(list)
    for b in batches:
        active = night.alerts(b["scores"][name], cutoff, b["eligible"])
        m = counts(active, b)
        m.update(weak=int(b["weak"].sum()), weak_exact=int((b["weak"] & active).sum()),
                 edge=int((b["positive"] & b["edge"]).sum()),
                 edge_exact=int((b["positive"] & b["edge"] & active).sum()))
        def codes(mask):
            y, x = np.nonzero(mask)
            return ((y+b["window"]["row"])*FULL_SIZE + x+b["window"]["col"]).tolist()

        row = dict(methods={name: m}, positives=codes(b["positive"]), alarms={name: codes(active)})
        scans[b["scan_utc"]].append(dict(scan_utc=b["scan_utc"], phase="night", region="", native=row))
    return aggregate([merge_scan(cases, "native")["methods"][name] for cases in scans.values()])


def trials(batches, models, baseline):
    calibration = [b for b in batches if b["stage"] == "calibration"]
    dev = [b for b in batches if b["stage"] == "development"]
    for b in calibration + dev:
        b["scores"] = night.score_maps(b["x"], b["thermal"], b["eligible"], models)
        b["scores"]["baseline"] = b["baseline"]
    # Protect each month's observed background rather than allowing a populous
    # low-angle sample to dominate the cutoff for sparse high-angle scenes.
    months = sorted({b["scan_utc"][:7] for b in calibration})
    if months != ["2024-04", "2024-07", "2026-03"]:
        raise ValueError("Incomplete monthly calibration support")
    rows = []
    for name in calibration[0]["scores"]:
        backgrounds = {month: np.concatenate([b["scores"][name][b["background"]] for b in calibration
                                              if b["scan_utc"].startswith(month)]) for month in months}
        background = np.concatenate(list(backgrounds.values()))
        for ppm in ((1000,) if name == "baseline" else (700, 500, 300, 150)):
            cuts = {month: fit_threshold(v, ppm)[0] for month, v in backgrounds.items()}
            cutoff = baseline if name == "baseline" else max(cuts.values())
            if not np.isfinite(cutoff):
                continue
            cap = sum(len(v) * ppm // 1000000 for v in backgrounds.values())
            if name != "baseline" and any((v > cutoff).sum() > len(v) * ppm // 1000000
                                          for v in backgrounds.values()):
                raise ValueError("Monthly calibration budget exceeded")
            m = measure(dev, name, cutoff)
            support = {}
            for month in months:
                group = [b for b in dev if b["scan_utc"].startswith(month)]
                support[month + "_background"] = sum(int(b["background"].sum()) for b in group)
                support[month + "_alarms"] = sum(int((b["scores"][name][b["background"]] > cutoff).sum())
                                                  for b in group)
            rows.append(dict(name=name, ppm=ppm, cutoff=cutoff, cap=cap, calibration_background=len(background),
                             calibration_alerts=int((background > cutoff).sum()), **m, **support))
    return rows


def choose(rows):
    eligible = [r for r in rows if r["name"] != "baseline" and r["reference"] and r["background"]
                and r["calibration_alerts"] <= r["cap"] and r["background_alerts"] * 1000 <= r["background"]
                and all(r[m + "_alarms"] * 1000 <= r[m + "_background"] and r[m + "_background"] > 0
                        for m in ("2024-04", "2024-07", "2026-03"))]
    if not eligible:
        raise ValueError("No development model passed the background budget")
    return max(eligible, key=lambda r: (r["exact"], r["one_cell"], r["weak_exact"], r["edge_exact"],
                                        -r["background_alerts"]))


def reference_cells(batches):
    codes = set()
    for b in batches:
        y, x = np.nonzero(b["positive"])
        codes.update(((y + b["window"]["row"]) * FULL_SIZE + x + b["window"]["col"]).tolist())
    return sorted(codes)


def novel_mask(window, cells, radius):
    """Exclude prior reference neighborhoods on the native grid, including across core seams."""
    y, x = divmod(np.asarray(cells, dtype=np.int64), FULL_SIZE)
    h, w = window["height"], window["width"]
    y, x = y - window["row"] + radius, x - window["col"] + radius
    inside = (y >= 0) & (y < h + 2*radius) & (x >= 0) & (x < w + 2*radius)
    seen = np.zeros((h + 2*radius, w + 2*radius), bool)
    seen[y[inside], x[inside]] = True
    return ~maximum_filter(seen, size=2*radius+1, mode="constant")[radius:radius+h, radius:radius+w]


def location_sensitivity(batches, selected, baseline):
    """After selection, measure transfer away from training and calibration fire cells."""
    seen = reference_cells(b for b in batches if b["stage"] != "development")
    rows = []
    for radius in (0, 1, 5, 10, 25, 64):
        subset = []
        for b in batches:
            if b["stage"] == "development":
                include = novel_mask(b["window"], seen, radius)
                masks = {k: b[k] & include for k in ("weak", "positive", "eligible", "background")}
                subset.append(dict(b, **masks))
        rows.append(dict(radius_cells=radius, candidate=measure(subset, selected["name"], selected["cutoff"]),
                         baseline=measure(subset, "baseline", baseline)))
    return rows


def run(args):
    parent = args.season / "detector_lock.json"
    prior = local_calibration.checked_profile(parent, args.land_zip)
    batches, lock = prepare(args, prior)
    models = fit_models(batches)
    baseline = prior["phase"]["night"]["baseline"]["cutoff"]
    rows = trials(batches, models, baseline)
    selected = choose(rows)
    print("Selected on development", selected, flush=True)
    lock.update(selected=selected, baseline=baseline, features=night.FEATURES,
                development_sensitivity=location_sensitivity(batches, selected, baseline),
                seen_night_cells=reference_cells(batches),
                calibration_rule="Maximum of three monthly calibration cutoffs, <=700 per million in each. "
                                 "Require <=0.1% on each development month. Physical comparator unchanged.",
                sources=local_calibration.source_hashes(), detector=sha256(Path(night.__file__)),
                calibration=sha256(Path(__file__)), extractor=sha256(Path(reviewed.__file__)),
                parent=sha256(parent), plan=sha256(args.season / "windows.json"),
                audit=sha256(args.season / "seasonal" / "audit.json"), land=sha256(args.land_zip),
                environment=dict(python=platform.python_version(), sklearn=sklearn.__version__,
                                 numpy=np.__version__, scipy=scipy.__version__, joblib=joblib.__version__),
                purpose="Night development only. March 2026, April and July 2024 cannot be independent again.")
    if args.output.exists():
        raise FileExistsError("Refusing to replace a model")
    with TemporaryDirectory(dir=args.output.parent) as temp:
        folder = Path(temp) / "model"
        (folder / "data").mkdir(parents=True)
        weights = folder / "data" / "night.joblib"
        joblib.dump(models, weights, compress=3)
        write_records(folder / "development.csv", rows)
        lock.update(weights_sha256=sha256(weights), trials_sha256=sha256(folder / "development.csv"))
        save(folder / "detector_lock.json", lock)
        _, restored = night.load_detector(folder / "detector_lock.json")
        for b in batches:
            if b["stage"] == "development":
                scores = night.score_maps(b["x"], b["thermal"], b["eligible"], restored)
                if not np.array_equal(scores[selected["name"]], b["scores"][selected["name"]]):
                    raise ValueError("Reloading the model changed development decisions")
        folder.rename(args.output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("season", "refs", "cloud-dir", "land-zip", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    run(cli.parse_args())
