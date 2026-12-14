"""Fit a C13-only spatial model and a causal C07 history correction on seasonal C13 radiances."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from module1.native_validation import save
from module1.observations import block_mean
from module1.rule import parent_to_child
from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import inputs, reconstruction, task_sr


ARMS = ("cubic", "spatial", "guided")
SPATIAL = ("cubic_detail", "linear_detail", "cubic_detail_by_c13_texture")
GUIDE = ("c07_history_detail", "c07_history_detail_by_c13_texture")
TRAIN_DATES = {"2024-04-26", "2024-04-27", "2024-04-28", "2024-07-05", "2024-07-06", "2024-07-07"}
QUIET_K, RIDGE = 6., .02


def children(values):
    h, w = values.shape[-2:]
    return values.reshape(*values.shape[:-2], h//2, 2, w//2, 2)


def center(values):
    return values - parent_to_child(block_mean(values))


def history(temporal, shape, degradation):
    """Take the median sibling contrast over valid, quiet and strictly earlier scans."""
    if temporal.shape != (8, shape[0]*degradation, shape[1]*degradation):
        raise ValueError("C07 history does not match the reconstruction grid")
    raw, seen = np.split(temporal, 2)
    values = raw * 8.
    valid = (seen == 1) & np.isfinite(values) & (np.abs(values) <= QUIET_K)
    values = np.where(valid, values, 0.)
    if degradation == 2:
        values = children(values).mean((-3, -1))
        valid = children(valid).all((-3, -1))
    blocks = children(values)
    detail = blocks - blocks.mean((-3, -1), keepdims=True)
    # Every sibling must share a usable lag, avoiding differences caused by missing coverage.
    usable = children(valid).all((-3, -1), keepdims=True)
    masked = np.ma.array(detail, mask=np.broadcast_to(~usable, detail.shape))
    typical = np.ma.median(masked, axis=0).filled(0.)
    return np.where(usable.sum(axis=0) >= 2, typical, 0.).reshape(shape).astype("f4")


def features(coarse, temporal, degradation=1):
    valid = np.isfinite(coarse) & (coarse >= 0)
    # Every sibling shares one support mask, including the complete bicubic footprint.
    support = (F.max_pool2d(torch.from_numpy(~valid).float()[None, None], 5, 1, 2)[0, 0] == 0).numpy()
    raw = torch.as_tensor(np.where(valid, coarse, 0.), dtype=torch.float32)[None, None]
    cubic = F.interpolate(raw, scale_factor=2, mode="bicubic", align_corners=False)[0, 0].numpy()
    linear = F.interpolate(raw, scale_factor=2, mode="bilinear", align_corners=False)[0, 0].numpy()
    local = F.avg_pool2d(F.pad(raw, (1, 1, 1, 1), mode="replicate"), 3, 1)
    texture = (raw-local).abs()[0, 0].numpy()
    texture = parent_to_child(texture/(texture + .15))
    cubic = center(cubic)
    spatial = np.stack((cubic, center(linear), cubic*texture), axis=-1)
    historic = history(temporal, cubic.shape, degradation)
    guide = np.stack((historic, historic*texture), axis=-1)
    return parent_to_child(support), spatial, guide


def radiance(coarse, f, spec):
    support, spatial, guide = f
    learned = spatial @ spec["spatial"]
    parent = parent_to_child(coarse)
    out = {}
    for arm, delta in zip(ARMS, (spatial[..., 0], learned, learned + guide @ spec["guided"]), strict=True):
        raw = np.where(support, parent + delta, np.nan).astype("f4")
        out[arm] = task_sr.project(torch.from_numpy(raw), torch.from_numpy(coarse)).numpy()
    return out


def measured(band):
    return np.where(np.isfinite(band.temperature) & (band.radiance >= 0), band.radiance, np.nan).astype("f4")


def reconstruct(band, temporal, spec):
    """Return aligned 2 km C13 brightness temperature in K using the observed LUT."""
    coarse = measured(band)
    return {arm: reconstruction._temperature(values, np.isfinite(values), band)
            for arm, values in radiance(coarse, features(coarse, temporal), spec).items()}


def bindings(root):
    sources = (Path(__file__), Path(task_sr.__file__), Path(reconstruction.__file__))
    return {path.name: sha256(path) for path in (*sources, root.parent/"module3/data/cores/season.json")}


def load(root):
    root = Path(root)
    fit = read(root.parent/"module3/guide_fit.json")
    if fit["bindings"] != bindings(root):
        raise ValueError("Different C13 guide code or seasonal registry")
    spec = {arm: np.asarray(fit["coefficients"][arm], dtype="f4") for arm in ARMS[1:]}
    if any(spec[arm].shape != (len(names),) or not np.isfinite(spec[arm]).all()
           for arm, names in zip(ARMS[1:], (SPATIAL, GUIDE), strict=True)):
        raise ValueError("Invalid C13 guide coefficients")
    return spec


def core_slice(case, resolution):
    window, core = case["window"], case["core"]
    row, col = core["row"]-window["row"], core["col"]-window["col"]
    h, w = core["height"], core["width"]
    if any(i % resolution for i in (row, col, h, w)):
        raise ValueError("C13 benchmark core is not aligned to the synthesis grid")
    return np.s_[row//resolution:(row+h)//resolution, col//resolution:(col+w)//resolution]


def ridge(x, y):
    gram = x.T @ x
    return np.linalg.solve(gram + np.diag(RIDGE*np.diag(gram) + 1e-6), x.T @ y).astype("f4")


def check_projection(parent, output, core, report):
    for arm, value in output.items():
        child = value[core]
        p = parent[tuple(slice(s.start//2, s.stop//2) for s in core)]
        diff = np.abs(block_mean(child) - p)
        limit = np.abs(child - parent_to_child(p))
        for tag, array, tolerance in (("projection", diff, 4e-6),
                                      ("detail", limit, task_sr.DETAIL_LIMIT + 2e-6)):
            key = f"{arm}_{tag}_max"
            error = float(np.nanmax(array)) if np.isfinite(array).any() else 0.
            if error > tolerance:
                raise ValueError(f"C13 {tag} violation in {arm}: {error}")
            report[key] = max(report[key], error)


def train(root, refs):
    out = root.parent/"module3/guide_fit.json"
    if out.exists():
        raise FileExistsError(f"Preserve frozen C13 guide: {out}")
    torch.set_num_threads(1)
    rows, designs, targets, dates = [], [], [], set()
    qa = defaultdict(Counter)
    for case, a in inputs.roster(root, refs, "season"):
        stage, phase = case["stage"], case["phase"]
        if stage not in ("train", "calibration"):
            continue
        day = datetime.fromisoformat(case["scan_utc"]).astimezone(timezone.utc).date().isoformat()
        c13 = measured(inputs.restore(a, "c13_"))
        coarse = block_mean(c13)
        f = features(coarse, a["temporal"], degradation=2)
        core = core_slice(case, 2)
        support = f[0][core]
        if not support.any():
            raise ValueError(f"No C13 support for {case['name']}")
        if stage == "train":
            if day not in TRAIN_DATES:
                raise ValueError(f"Unregistered C13 training date: {day}")
            dates.add(day)
            designs.append([x[core][support] for x in f[1:]])
            targets.append((c13 - parent_to_child(coarse))[core][support])
        elif day in TRAIN_DATES:
            raise ValueError("C13 calibration overlaps the training dates")
        rows.append((case, a["temporal"], c13, coarse, f, core))
        report = qa[stage, phase]
        report["cores"] += 1
        report["synthetic_children"] += int(support.sum())
        report["history_children"] += int(np.count_nonzero(f[2][core][..., 0][support]))
    if dates != TRAIN_DATES or any(qa[stage, phase]["cores"] != count
                                  for stage, count in (("train", 24), ("calibration", 8))
                                  for phase in ("day", "night")):
        raise ValueError("Incomplete C13 guide train/calibration roster")
    xs, xg = [np.concatenate(x).astype("f8") for x in zip(*designs, strict=True)]
    y = np.concatenate(targets).astype("f8")
    spatial = ridge(xs, y)
    spec = {"spatial": spatial, "guided": ridge(xg, y-xs@spatial)}
    for case, temporal, c13, coarse, f, core in rows:
        report = qa[case["stage"], case["phase"]]
        synthetic = radiance(coarse, f, spec)
        synth_projection, real_projection = Counter(), Counter()
        check_projection(coarse, synthetic, core, synth_projection)
        fine = radiance(c13, features(c13, temporal), spec)
        check_projection(c13, fine, core_slice(case, 1), real_projection)
        for scale, metrics in (("synthetic", synth_projection), ("actual", real_projection)):
            for key, value in metrics.items():
                report[f"{scale}_{key}"] = max(report[f"{scale}_{key}"], value)
        for arm, value in synthetic.items():
            supported = f[0][core]
            err = value[core][supported].astype("f8") - c13[core][supported]
            report[f"{arm}_sse"] += float(err@err)
    metrics = {}
    for (stage, phase), report in qa.items():
        for arm in ARMS:
            report[f"{arm}_rmse"] = (report.pop(f"{arm}_sse") / report["synthetic_children"])**.5
        metrics.setdefault(stage, {})[phase] = dict(report)
    windows = [{key: case[key] for key in ("name", "stage", "phase", "scan_utc", "sha256")}
               for case, *_ in rows]
    save(out, dict(bindings=bindings(root), features={"spatial": SPATIAL, "guided": GUIDE},
                   units="W m-2 sr-1 um-1", ridge=RIDGE, quiet_abs_residual_K=QUIET_K,
                   limit=task_sr.DETAIL_LIMIT, train_utc_dates=sorted(dates), windows=windows,
                   coefficients={k: v.tolist() for k, v in spec.items()}, metrics=metrics))
    print(out, metrics, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--refs", type=Path, required=True)
    args = parser.parse_args()
    train(args.root, args.refs)
