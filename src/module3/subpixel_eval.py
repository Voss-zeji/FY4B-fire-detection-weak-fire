"""Locked FY-4B replay. Run python -m module3.subpixel_eval. Never train on review windows."""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import torch

from module1 import observations as obs
from module1.compare import one_cell_hits
from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import (bg_predictor as ssl, budget_review as budget, coverage_data as data,
               expand_data as expansion, fhs_context, fire_f1 as f1, isolated_evaluation as audit,
               isolated_fire as point, multiday as md, subpixel_data as bank,
               subpixel_model as model, subpixel_review as review, subpixel_ssl as hole)

ROOT, OUT, STORE = review.ROOT, ssl.OUT, md.DEST/"stage4_eval"
SELECTION = "502613e133e6b322c9966a652bc43f908da3db38ba2ee5e1c738765abb719015"
BUDGET = "928001e629c3b36adb3370856c3660fb8769ae09cefa7ed5ea4c6e08ce8922ae"
# Zero-based trial options, fixed before opening any holdout. First joint option wins an exact tie.
OPTIONS = dict(diag_r24=(24, 2), diag_r46_regime=(46, 25), diag_r46_poor_iso=(46, 65))
MODELS = ("residual", "budget", "subpixel", *OPTIONS)
SIGNALS = ("h3_off_delta_t", "h3_off_z_fire", "h3_off_z_r", "z_md", "h3_off_p600",
           "h3_off_frp_proxy_mw", "contrast_off_z", "md_count", "lag_count", "lag_fy_count")
SCENES = dict(day="2024-03-27T05:45:00+00:00", night="2024-03-25T19:00:00+00:00")
PHASES = ("day", "night")
PAIRS = [(k,"residual") for k in MODELS[1:]] + [("subpixel","budget")]
SIZES = dict(dev=21, march=312, march_other=241, spatial=71, native2026=18)
TABLES = ("comparison","summary","daily","paired","intervals","burden","equal_budget",
          "spatial_439_audit","spatial_439_signals")


def guard(stamp):
    if isinstance(stamp, datetime):
        stamp = stamp.isoformat()
    if stamp[:10] >= "2026-03-26":
        raise ValueError(f"Sealed FINAL date {stamp}")
    t = datetime.fromisoformat(stamp)
    md.check_time(t)
    return t


def verify(path, digest):
    if sha256(path) != digest:
        raise ValueError(f"Changed frozen input {path}")


def locked():
    verify(OUT/"selection.json", SELECTION)
    spec = read(OUT/"selection.json")
    verify(bank.PROTOCOL, spec["protocol"])
    verify(ssl.WEIGHTS, spec["hole1"])
    verify(hole.WEIGHTS, spec["hole3"])
    for name, digest in spec["tables"].items():
        verify(OUT/name, digest)
    records, options = {}, {}
    for name, digest in spec["trials"].items():
        path = hole.STORE/name
        verify(path, digest)
        trial = read(path)
        verify(hole.STORE/trial["artifact"], trial["sha256"])
        for r in trial["models"]:
            verify(hole.STORE/r["file"], r["sha256"])
            records[r["file"]] = r
        for key, (number, index) in OPTIONS.items():
            if trial["round"] == number:
                choices = trial["options"]["night"]
                options[key] = choices[index]
                if key == "diag_r46_poor_iso":
                    pool = [v for v in choices if v["diagnostics"]["iso_missing_tp"] == 1]
                    if len(pool) != 16 or max(pool, key=lambda v:v["cal"]["joint"]) != options[key]:
                        raise ValueError("Different frozen poor-history diagnostic")
    if (len(spec["trials"]) != 63 or len(spec["names"]) != 149 or len(options) != 3
            or [spec["selected"][p]["round"] for p in PHASES] != [21, 0]):
        raise ValueError("Incomplete Stage 3 freeze")
    detector = model.Detector(ROOT, "cuda")
    files = {m["file"] for o in options.values() for m in o["policy"]["members"]} | {"r041_night.ubj"}
    heads = {f:(model.read_head(records[f]), records[f]) for f in sorted(files)}
    folder, store = budget.fire.folders(ROOT)
    verify(folder/"evaluation.json", BUDGET)
    prior = read(folder/"evaluation.json")
    verify(budget.thermal.folders(ROOT)[0]/"evaluation.json", prior["parent_evaluation"])
    verify(Path(budget.__file__), prior["source"])
    base = budget.checked(ROOT)
    if base.lock != prior["selection"] or prior["parent"] != detector.parent.lock:
        raise ValueError("Mismatched residual or budget selection")
    for name, digest in prior["tables"].items():
        verify(folder/(name+".csv"), digest)
    for name, digest in prior["archives"].items():
        verify(store/name, digest)
        receipt = read((store/name).with_suffix(".json"))
        if receipt["selection"] != base.lock or receipt["archive"] != digest:
            raise ValueError("Changed budget receipt")
    manifest = ssl.protocol()
    for source in (md, expansion, data, point, obs, fhs_context):
        path = Path(source.__file__)
        verify(path, manifest["sources"][path.name])
    for path in (expansion.EXTRA, expansion.HOLDOUT, expansion.LAND, expansion.COUNTRIES):
        verify(path, manifest["inputs"][path.name])
    for name in ("archive.json", "multiday_cache.json"):
        verify(md.DEST/name, manifest["indexes"][name])
    verify(bank.CACHE/"development.json", read(bank.PROTOCOL)["cache"]["development"])
    meta = read(expansion.HOLDOUT)
    for case in meta["cases"]:
        guard(case["scan_utc"])
    verify(expansion.HOLDOUT.with_suffix(".npz"), meta["archive"])
    log = read(store/"holdout.json")
    if any(log[k] != meta[k] for k in ("cases", "inputs")):
        raise ValueError("Changed native registration")
    lock = dict(selection=SELECTION, budget=BUDGET, residual=prior["parent_evaluation"],
                manifest=ssl.MANIFEST, cache=manifest["indexes"]["multiday_cache.json"],
                primary=spec["selected"], diagnostic_companion=options,
                option_indices={k:list(v) for k,v in OPTIONS.items()},
                weights={f:r["sha256"] for f, (_, r) in heads.items()})
    return detector, base, heads, lock


def scenes():
    """Rehydrate only registered L1/CLM paths, without walking the live archive."""
    result = {}
    for key, entry in read(md.DEST/"archive.json")["utc"].items():
        if len(entry) != 4:
            continue
        t = guard(datetime.strptime(key, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc).isoformat())
        end = datetime.strptime(entry["end"], "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
        fine, coarse, clm = (Path(entry[k]) for k in ("FDI_2000M", "FDI_4000M", "CLM"))
        if any(key not in p.name for p in (fine, coarse, clm)):
            raise ValueError("Mismatched raw archive key")
        result[t] = obs.Scan(t, end, "1050", fine, coarse), clm
    return result


def sidecar(c, record, archive):
    guard(c["scan_utc"])
    guard(record["scan_utc"])
    if any(record[k] != c[k] for k in ("name", "role", "scan_utc", "phase")):
        raise ValueError("Different cache registration")
    path = md.DEST/expansion.CACHE/(c["name"]+".npz")
    receipt = path.with_suffix(".json")
    verify(receipt, record["receipt_sha256"])
    verify(path, record["sha256"])
    meta = read(receipt)
    if (meta["case"] != c or meta["sha256"] != record["sha256"]
            or meta["algorithm"] != sha256(Path(md.__file__))):
        raise ValueError("Wrong prior-day window")
    expansion.check_times(c, meta, archive, c["role"] == "fit")
    with np.load(path, allow_pickle=False) as file:
        values = dict(file)
    expansion.validate(c, values, len(meta["days"]))
    return values


def registry(archive):
    cases = expansion.registered()
    index = ssl.index(expansion.CACHE)
    by_name = {r["name"]:r for r in index}
    if len(index) != 433 or set(by_name) != {c["name"] for c in cases}:
        raise ValueError("Different Stage 1 roster")
    cache = {}
    for c in cases:
        name = c["name"]
        arrays = sidecar(c, by_name[name], archive)
        if c["role"] in ("march_other", "spatial", "native2026"):
            cache[name] = c, arrays
    return cache


def check_domain(c, legacy, raw):
    from module2.regional_windows import region_mask
    from module2.seasonal_benchmark import catalog_mask

    eligible = raw["eligible"].copy()
    if c["region"]:
        xy = expansion.geography()[0][obs.Window(**c["window"]).slices()]
        eligible &= region_mask(xy[..., 0], xy[..., 1], c["region"])
    eq = np.testing.assert_array_equal
    eq(eligible, legacy["eligible"], err_msg=c["name"]+" eligible")
    eq(raw["c07"], np.nan_to_num(legacy["temperature"]), err_msg=c["name"]+" C07")
    native = eligible
    if "core" in c:
        native = eligible & expansion.rule.interior(eligible.shape, halo=16) & catalog_mask(legacy, expansion.COUNTRIES)
    eq(native, legacy["native"], err_msg=c["name"]+" native")
    return native


def native_rows():
    meta = read(expansion.HOLDOUT)
    for c in meta["cases"]:
        guard(c["scan_utc"])
    labels = audit.read_cube(expansion.HOLDOUT.with_suffix(".npz"))
    for i, c in enumerate(meta["cases"]):
        path = data.storage(ROOT).parent/"point_inputs"/(c["name"]+".npz")
        verify(path, meta["inputs"][c["name"]])
        if read(path.with_suffix(".json"))["case"] != c:
            raise ValueError("Wrong native window")
        a = audit.read_cube(path)
        y = targets(a, a["native"])
        np.testing.assert_array_equal(y, labels[f"y{i}"])
        yield c, a, None


def targets(a, domain):
    pos = domain & a["positive"]
    y = expansion.encode_y(domain, domain & a["background"], np.where(pos, a["frp"], 0.))
    np.testing.assert_array_equal(pos, y > 0)
    return y


def score(detector, heads, lock, phase, x, margin, spatial):
    rules = lock["diagnostic_companion"]
    scores = dict(residual=margin, subpixel=detector.score_matrix(phase, x, margin))
    if phase == "night":
        predictions = {k:model.predict(h, r, x) for k, (h, r) in heads.items()
                       if spatial or k != "r041_night.ubj"}
        for key, option in rules.items():
            scores[key] = model.combine(predictions, option["policy"], x, detector.spec["names"], margin)
        if spatial:
            scores["r041_night"] = predictions["r041_night.ubj"][:, 0]
    else:
        scores.update({k:scores["subpixel"] for k in rules})
    cuts = dict(residual=0., subpixel=detector.cutoffs[phase])
    cuts.update({k:r["cutoff"] if phase == "night" else cuts["subpixel"] for k, r in rules.items()})
    return dict(**scores, **{k+"_mask":scores[k] >= v for k, v in cuts.items()})


def cells(c, i, native, y):
    row, col = np.nonzero(native)
    return dict(window=np.full(len(row), i, "i2"), row=(row+c["window"]["row"]).astype("i2"),
                col=(col+c["window"]["col"]).astype("i2"), y=y[native], common=y[native] != -2)


@torch.inference_mode()
def replay(group, archive, cache, detector, heads, lock):
    march = group == "march"
    old = audit.read_cube(budget.thermal.folders(ROOT)[1]/(group+".npz"))
    fixed = audit.read_cube(budget.fire.folders(ROOT)[1]/(group+".npz"))
    rows = data.items(ROOT, ("march_other", "spatial")) if march else native_rows()
    cases, records, labels, valid, signals = [], [], [], [], []
    previous = None
    sl = budget.CORE if march else np.s_[:,:]
    eq = np.testing.assert_array_equal
    for i, (c, a, ctx) in enumerate(rows):
        t = guard(c["scan_utc"])
        window, prior = cache[c["name"]]
        if any(window[k] != c[k] for k in window if k != "role"):
            raise ValueError("Changed registered geometry")
        if t != previous:
            raw_cache, previous = md.raw_cache(), t
        raw = review.observation(c, archive, raw_cache, training=False)
        raw.update(prior)
        v = check_domain(c, a, raw)
        p = c["phase"]
        if march:
            if ((c["scan_utc"], p, c["core"]["row"], c["core"]["col"])
                    != tuple(old[k][i] for k in ("stamp", "phase", "row", "col"))):
                raise ValueError("Residual registration mismatch")
            eq(v[sl], old["native"][i])
            domain = a["common"]
            eq(domain[sl], old["common"][i])
            if (domain & ~v).any():
                raise ValueError("Common support outside native domain")
        else:
            domain = v
            ctx = fhs_context.thermal(archive[t][0], obs.Window(**c["window"]), (8,13,14), raw_cache)[0]
            ctx["optical"] = np.where(raw["optical_valid"], raw["optical"], np.nan)
        row = c, a, ctx
        y = targets(a, domain)
        ref = old["score"][i] if march else old[f"s{i}"]
        plane = detector.parent.score([row])[0]
        eq(plane[sl], ref, err_msg=c["name"]+" residual")
        margin = plane[v] - detector.parent.cutoffs[p]
        parent, ranked, other = (fixed[f"{k}{i}"] for k in ("p","s","b"))
        budget.checked_prediction(other, ranked, parent, v, old["issued"][i] if march else
                                  ref >= detector.parent.cutoffs[p], sl)
        eq(parent[v], margin >= 0.)
        names, x = model.features(raw, detector.models)
        if list(names) != detector.spec["names"] or x.shape != (*v.shape, 149):
            raise ValueError("Unexpected FY feature matrix")
        x = x[v]
        spatial = window["role"] == "spatial" and p == "night"
        values = score(detector, heads, lock, p, x, margin, spatial)
        if spatial:
            z = f1.features([row], detector.parent.guide)[0].numpy()
            signal = {k:x[:,names.index(k)].copy() for k in SIGNALS}
            signal.update(old_contrast=3*z[13][v], old_count=a["temporal"][4:].sum(0)[v],
                          r041_night=values.pop("r041_night"))
            signals.append(signal)
        records.append(dict(**cells(c, i, v, y), **values, budget=ranked[v], budget_mask=other[v]))
        cases.append(window)
        labels.append(y)
        valid.append(v)
        if i < 2 or (i+1) % 10 == 0:
            print(group, i+1, c["name"], "aligned", flush=True)
    if len(records) != (312 if march else 18):
        raise ValueError("Missing registered windows")
    for rec, iso, v in zip(records, point.isolated(cases, labels), valid, strict=True):
        rec["iso"] = iso[v]
    result = review.concatenate(records)
    if signals:
        result.update({"signal_"+k:v for k, v in review.concatenate(signals).items()})
    return cases, result


def archives(detector, heads, lock):
    archive = scenes()
    cache = registry(archive)
    STORE.mkdir(exist_ok=True)
    expansion.save_json(STORE/"lock.json", lock)
    for group in ("march", "holdout"):
        path = STORE/(group+".npz")
        log = path.with_suffix(".json")
        digest = sha256(STORE/"lock.json")
        if log.exists():
            meta = read(log)
            for c in meta["cases"]:
                guard(c["scan_utc"])
            roster = [c for c, _ in cache.values() if (c["role"]=="native2026") == (group=="holdout")]
            if meta["lock"] != digest or meta["cases"] != roster or meta["channels"] != 149:
                raise ValueError("Mismatched Stage 4 lock")
            verify(path, meta["archive"])
            continue
        if path.exists():
            raise FileExistsError("Partial Stage 4 archive")
        cases, values = replay(group, archive, cache, detector, heads, lock)
        budget.save(path, log, values, dict(lock=digest, cases=cases, channels=149,
                    alignment=["c07", "eligible", "native", "common" if group=="march" else "native_labels",
                               "residual_score", "residual_mask"]))
        print(group, "verified and archived", len(cases), sha256(path), flush=True)


@torch.inference_mode()
def development(detector, base, heads, lock):
    """Replay dev from the frozen Stage 3 bank; the budget detector needs its own FY view."""
    info, x, meta = bank.load("development")
    cases, records = [], []
    if info["names"] != detector.spec["names"]:
        raise ValueError("Changed development features")
    for i, (c, _, v, y, iso, row) in enumerate(bank.registered("development")):
        subset = meta["window"] == i
        if info["cases"][i] != {k:c[k] for k in info["cases"][i]}:
            raise ValueError("Development order changed")
        for key, values in (("y", y), ("iso", iso)):
            np.testing.assert_array_equal(meta[key][subset], values[v])
        margin = meta["margin"][subset]
        other, ranked, parent = base.predict(row, v)
        np.testing.assert_array_equal(parent[v], margin >= 0)
        values = score(detector, heads, lock, c["phase"], x[subset], margin, False)
        records.append(dict(**cells(c, i, v, y), iso=iso[v], **values, budget=ranked[v], budget_mask=other[v]))
        cases.append(dict(info["cases"][i], role="dev"))
    return cases, review.concatenate(records)


def cli_inputs(folder, archive, t):
    """NTFS links isolate the actual CLI's directory walks to registered, causal 2024 scans."""
    guard(t.isoformat())
    if t.year != 2024:
        raise ValueError("Unregistered CLI replay")
    l1 = folder/"01_L1原始观测/FDI"
    cloud = folder/"CLM"
    stamps = [t, *md.prior_days(t, archive, False)]
    stamps.extend(t-timedelta(minutes=m) for m in expansion.LAGS if t-timedelta(minutes=m) in archive)
    for stamp in stamps:
        guard(stamp.isoformat())
        scan, mask = archive[stamp]
        for src, dest in ((scan.fine, l1/"2000M"), (scan.coarse, l1/"4000M"), (mask, cloud)):
            dest.mkdir(parents=True, exist_ok=True)
            (dest/src.name).hardlink_to(src)
    for path in (md.ARCHIVE/"03_定位查找表与压缩原件").glob("FY4B-_DISK_1050E_GEO_NOM_LUT_*/*.raw"):
        link = folder/path.relative_to(md.ARCHIVE)
        link.parent.mkdir(parents=True, exist_ok=True)
        link.hardlink_to(path)
    return cloud


def raw_replay(detector, cases, cube):
    from module1 import temporal_inference as cli
    from .product import FireGrid

    result, archive = {}, scenes()
    for phase, stamp in SCENES.items():
        t = guard(stamp)
        i = next(i for i,c in enumerate(cases) if c["scan_utc"] == stamp and c["phase"] == phase)
        case = cases[i]
        core = obs.Window(**case["core"])
        subset = cube["window"] == i
        row, col = cube["row"][subset]-core.row, cube["col"][subset]-core.col
        flags = np.full((core.height,core.width), 255, "u1")
        flags[row,col] = cube["subpixel_mask"][subset]
        valid, issued = flags != 255, flags == 1
        expected = np.full(flags.shape, np.nan)
        expected[row,col] = cube["subpixel"][subset]
        history = read(md.DEST/expansion.CACHE/(case["name"]+".json"))["days"]
        with TemporaryDirectory(dir=STORE) as tmp:
            root = Path(tmp)
            cloud = cli_inputs(root, archive, t)
            args = [sys.executable, "-B", "-m", "module1.temporal_inference", "--experiment", "fire-2km",
                    "--coverage-mode", "subpixel", "--root", ROOT, "--archive", root, "--cloud-dir", cloud,
                    "--land-zip", expansion.LAND, "--countries", expansion.COUNTRIES, "--region", "se_asia",
                    "--detect", stamp.replace("+00:00", "Z"), "--window", *map(str, vars(core).values())]
            for mode in ("auto", "multiday"):
                dest = root/mode
                subprocess.run([*args, "--output", dest, *(["--multiday"] if mode=="multiday" else [])],
                               cwd=expansion.ROOT, check=True)
                log = read(dest/"summary.json")
                product = log["product"]
                path = dest/"fire_2km.npz"
                verify(path, product["sha256"])
                if (product["mode"] != "coverage_subpixel" or product["coverage_lock"] != SELECTION
                        or log["tiles"][0]["multiday"]["sources"] != history):
                    raise ValueError("CLI detector or causal history drift")
                with np.load(path, allow_pickle=False) as z:
                    np.testing.assert_array_equal(z["origin"], [core.row, core.col])
                    np.testing.assert_array_equal(z["fire"], flags)
                    np.testing.assert_array_equal(z["score"], np.where(issued, expected, np.nan))
            # The product stores only alert scores. Also observe the untruncated plane at the grid boundary.
            class CheckGrid(FireGrid):
                def append(self, win, p, mask, active, native, scores, *args, **kwargs):
                    np.testing.assert_array_equal(mask[budget.CORE], valid)
                    np.testing.assert_array_equal(active[budget.CORE], issued)
                    np.testing.assert_array_equal(scores[budget.CORE][valid], expected[valid])
                    super().append(win, p, mask, active, native, scores, *args, **kwargs)

            grid = CheckGrid(core)
            cli.infer(*cli.observation_inputs(root, cloud, None, t), core, cli.load(ROOT, "shortlist"),
                      expansion.LAND, "se_asia", expansion.COUNTRIES, workload="released", grid=grid,
                      dense_detector=detector, multiday_scenes=md.index(root, cloud)[0])
            np.testing.assert_array_equal(grid.data["fire"], flags)
            result[phase] = dict(name=case["name"], scan_utc=stamp, window=case["core"], entry=product["entry"],
                                 modes=["auto", "--multiday"], prior_slots=len(history), valid=int(valid.sum()),
                                 alerts=int(issued.sum()), cells=flags.size, full_scores=int(valid.sum()),
                                 mask_differences=0, max_abs_score_error=0., product_sha256=product["sha256"])
            print("Raw CLI verified", result[phase], flush=True)
    return result


def top(scores, k):
    result = np.zeros(len(scores), bool)
    if not 0 <= k <= len(scores) or not np.isfinite(scores).all():
        raise ValueError("Invalid ranking")
    if k:
        result[np.argsort(-scores, kind="stable")[:k]] = True
    return result


def near_hits(xy, scan, iso, flags):
    """Isolated centres are >2 cells apart, so their radius-one boxes are disjoint."""
    from scipy.spatial import cKDTree

    hit = np.zeros(len(iso), bool)
    refs, alarms = np.flatnonzero(iso), np.flatnonzero(flags)
    for stamp in np.unique(scan[refs]):
        idx = refs[scan[refs] == stamp]
        fires = xy[idx]
        alerts = xy[alarms[scan[alarms] == stamp]]
        hit[idx] = cKDTree(alerts).query_ball_point(fires, 1, p=np.inf, return_length=True) > 0
        if hit[idx].sum() != one_cell_hits(fires, alerts):
            raise ValueError("Conflicting one-cell matches")
    return hit


def stats(counts):
    r = point.statistics(counts)
    r["iso_1cell_recall"] = r["iso_1cell"]/r["iso_ref"] if r["iso_ref"] else None
    return r


def summarize(parts):
    pooled = Counter()
    for part in parts.values():
        pooled.update(part)  # Counter addition would silently drop zero hits.
    result = {k:stats(v) for k,v in parts.items()}
    result["pooled"] = stats(pooled)
    # Phase macro applies to rates. Counts always refer to the whole sample.
    result["macro"] = {k:v if k in pooled or k=="unmatched" else
                       (result["day"][k]+result["night"][k])/2 if all(result[p][k] is not None for p in PHASES)
                       else None for k,v in result["pooled"].items()}
    return result


def compare(dataset, cases, cube, tables):
    chosen = [i for i,c in enumerate(cases) if dataset == "march" or c["role"] == dataset]
    if len(chosen) != SIZES[dataset]:
        raise ValueError("Incomplete cohort "+dataset)
    totals, pairs = defaultdict(Counter), defaultdict(Counter)
    bounds = np.searchsorted(cube["window"], np.arange(len(cases)+1))
    for phase in PHASES:
        ids = [i for i in chosen if cases[i]["phase"] == phase]
        use = np.concatenate([np.arange(bounds[i], bounds[i+1]) for i in ids])
        support = cube["common"][use]
        pos = use[support]
        y, iso = cube["y"][pos], cube["iso"][pos]
        xy = np.column_stack((cube["row"][pos], cube["col"][pos]))
        stamp = np.array([c["scan_utc"] for c in cases])[ids]
        _, scans = np.unique(stamp, return_inverse=True)
        per_win = np.diff(bounds)[ids]
        scan = np.repeat(scans, per_win)[support]
        origin = cube["residual_mask"][use]
        reference = origin[support]
        windows = []
        start = common = 0
        for i, count in zip(ids, per_win, strict=True):
            native = slice(start, start+count)
            n = int(support[native].sum())
            windows.append((i, native, slice(common, common+n)))
            start += count
            common += n
        masks = {m:cube[m+"_mask"][pos] for m in MODELS}
        for left,right in PAIRS:
            for group, source in (("all",y>0),("weak",(y>0)&(y<=2)),("faint",y==1),("iso",iso)):
                a,b = masks[left][source], masks[right][source]
                change = dict(n=len(a), both=int((a&b).sum()), gained=int((a&~b).sum()), lost=int((b&~a).sum()))
                for p in (phase,"pooled"):
                    pairs[left,right,p,group].update(change)
        spatial = dataset=="spatial" and phase=="night"
        if spatial:
            details = {}
        for key in MODELS:
            scores = cube[key][use]
            ranks = scores[support]
            for scheme in ("fixed", "global", "per_window"):
                if scheme == "fixed":
                    native, flags = cube[key+"_mask"][use], masks[key]
                elif scheme == "global":
                    native = top(scores, int(origin.sum()))
                    flags = top(ranks, int(reference.sum()))
                else:
                    native = np.concatenate([budget.fire.select_budget(origin[w], scores[w]) for _,w,_ in windows])
                    flags = np.concatenate([budget.fire.select_budget(reference[v], ranks[v])
                                            for _,_,v in windows])
                if scheme != "fixed" and (flags.sum()!=reference.sum() or native.sum()!=origin.sum()):
                    raise ValueError("Unmatched ranking budget")
                nearby = near_hits(xy, scan, iso, flags)
                if spatial:
                    details[key,scheme] = flags, nearby, native
                if scheme != "fixed":
                    counts = point.measure(y,iso,flags)
                    counts.update(iso_1cell=int(nearby.sum()), native_alerts=int(native.sum()),
                                  native_rank_common_alerts=int(native[support].sum()), windows=len(ids))
                    totals[key,scheme,phase].update(counts)
                    continue
                daily = defaultdict(Counter)
                for i,w,v in windows:
                    c = cases[i]
                    counts = point.measure(y[v],iso[v],flags[v])
                    counts.update(iso_1cell=int(nearby[v].sum()), native_alerts=int(native[w].sum()), windows=1)
                    totals[key,scheme,phase].update(counts)
                    daily[c["scan_utc"][:10]].update(counts)
                    if dataset not in ("spatial","march_other"):
                        tables["burden"].append(dict(dataset=dataset, role=c["role"], name=c["name"],
                            phase=phase, scan_utc=c["scan_utc"], model=key, native=w.stop-w.start, **counts))
                tables["daily"].extend(dict(dataset=dataset,model=key,phase=phase,date=d,**stats(v))
                                       for d,v in sorted(daily.items()))
        if spatial:
            signals = {k.removeprefix("signal_"):v[support] for k,v in cube.items() if k.startswith("signal_")}
            signals.update({k:cube[k][pos] for k in MODELS})
            spatial_audit(tables, cases, cube["window"][pos], xy, scan, y, iso, details, signals)
    for key in MODELS:
        for scheme in ("fixed","global","per_window"):
            rows = summarize({p:totals[key,scheme,p] for p in PHASES})
            for phase, row in rows.items():
                entry = dict(dataset=dataset,model=key,phase=phase,**row)
                if scheme == "fixed":
                    tables["summary"].append(entry)
                else:
                    tables["equal_budget"].append(dict(ranking=scheme,**entry))
    for (key,baseline,phase,group), counts in pairs.items():
        tables["paired"].append(dict(dataset=dataset, model=key, baseline=baseline, phase=phase,
                                     group=group, net=counts["gained"]-counts["lost"], **counts))


def spatial_audit(tables, cases, window, xy, scan, y, iso, details, signals):
    audit_rows = tables["spatial_439_audit"]
    bg = y == 0
    lag, raw, days = signals["old_count"], signals["lag_count"], signals["md_count"]
    contrast, zr = signals["old_contrast"], signals["h3_off_z_r"]
    groups = dict(lag_lt2=lag<2, lag_ge2=lag>=2, raw_lag_lt2=raw<2, raw_lag_ge2=raw>=2,
                  md_ge1=days>=1, md_ge3=days>=3, md_zero=days==0, md_lt3=days<3,
                  contrast_gt1=contrast>1, contrast_le1=contrast<=1, zr_gt2=zr>2, zr_gt3=zr>3)
    ref = int(details["residual","fixed"][0].sum())
    registered = sum(c["phase"] == "night" and c["role"] == "spatial" for c in cases)
    if (registered, len(np.unique(window)), int(iso.sum()), int((iso & groups["lag_lt2"]).sum()),
            int((iso & groups["contrast_gt1"]).sum()), ref) != (37,25,439,250,12,494):
        raise ValueError("Spatial night registration drift")
    for key, values in signals.items():
        ranks = review.ranking(values[iso], values[bg])
        full = review.ranking(values[iso], values[~iso])
        ranks.update(full_pr_auc=full["pr_auc"],full_auc=full["auc"],full_ap=full["ap"])
        for group, mask in (("iso",iso),("bg",bg),("lag_lt2",iso&(lag<2)),("lag_ge2",iso&(lag>=2))):
            q = np.quantile(values[mask],[.05,.25,.50,.75,.95,.99])
            tables["spatial_439_signals"].append(dict(signal=key,group=group,n=int(mask.sum()),
                q05=q[0],q25=q[1],q50=q[2],q75=q[3],q95=q[4],q99=q[5],
                **(ranks if group=="iso" else {})))
    fires = []
    for j in np.flatnonzero(iso):
        c = cases[window[j]]
        fires.append(dict(kind="fire", name=c["name"], scan_utc=c["scan_utc"], row=xy[j,0], col=xy[j,1],
                          **{k:v[j] for k,v in signals.items()}))

    def record(kind, key, scheme, flag, nearby, native, group="all", multiple=None):
        mask = iso if group=="all" else iso & groups[group]
        n, count = int(mask.sum()), int(flag.sum())
        hits, near = int((mask & flag).sum()), int((mask & nearby).sum())
        audit_rows.append(dict(kind=kind,model=key,ranking=scheme,group=group,n=n,iso_tp=hits,iso_1cell=near,
            recall=hits/n if n else None, recall_1cell=near/n if n else None, multiple=multiple,
            alerts=count, alerts_per_window=count/37, native_alerts=native,
            native_per_window=native/37 if native is not None else None,
            group_alerts=int((flag & groups[group]).sum()) if group!="all" else count))
    for (key,scheme),(flags,nearby,native) in details.items():
        record("fixed" if scheme=="fixed" else "equal", key,scheme,flags,nearby,int(native.sum()))
        for group in groups:
            record("stratum" if scheme=="fixed" else "equal_stratum",key,scheme,flags,nearby,int(native.sum()),group)
        for fire,hit,near in zip(fires, flags[iso], nearby[iso], strict=True):
            fire[key+"_"+scheme+"_exact"] = int(hit)
            fire[key+"_"+scheme+"_near"] = int(near)
    for key in (*MODELS, "h3_off_z_r", "z_md", "r041_night"):
        for multiple in (.5,1.,1.5,2.,3.,5.):
            mask = top(signals[key], round(ref*multiple))
            nearby = near_hits(xy,scan,iso,mask)
            for group in ("all","lag_lt2","lag_ge2"):
                record("curve",key,"global",mask,nearby,None,group,multiple)
    audit_rows.extend(fires)


def intervals(dataset, daily, summary):
    """Same whole-UTC-date multinomial draws as isolated_evaluation.uncertainty."""
    daily = [r for r in daily if r["dataset"] == dataset]
    dates = sorted({r["date"] for r in daily})
    n = len(dates)
    boot = np.random.default_rng(19).multinomial(n, np.full(n,1/n), size=10000)
    observed = {(r["model"],r["phase"]):r for r in summary if r["dataset"] == dataset}
    draws = {}
    for key in MODELS:
        for phase in (*PHASES,"pooled"):
            entries = defaultdict(Counter)
            for row in daily:
                if row["model"] == key and phase in (row["phase"],"pooled"):
                    entries[row["date"]].update({k:v for k,v in row.items() if isinstance(v,int)})
            def count(k):
                return boot @ np.array([entries[d][k] for d in dates])
            bg, unknown = count("bg"), count("unknown")
            fp = bg + unknown
            values = dict(alerts=count("alerts"),native_alerts=count("native_alerts"),bg=bg,unknown=unknown)
            for g in (*f1.GROUPS, "iso"):
                ref, tp = count(g+"_ref"), count(g+"_tp")
                values[g+"_tp"] = tp
                values[g+"_recall"] = tp / np.where(ref,ref,np.nan)
                if g in f1.GROUPS:
                    values[g+"_f1"] = 2*tp / np.where(ref,ref+tp+fp,np.nan)
                if g == "iso":
                    values["iso_1cell"] = count("iso_1cell")
                    values["iso_1cell_recall"] = values["iso_1cell"]/np.where(ref,ref,np.nan)
            values["joint"] = sum(w*values[g+"_f1"] for g,w in f1.WEIGHTS.items())
            draws[key,phase] = values
        draws[key,"macro"] = dict(joint=(draws[key,"day"]["joint"] + draws[key,"night"]["joint"])/2)
    for key,baseline in PAIRS:
        for phase in (*PHASES,"macro","pooled"):
            for metric, sample in draws[key,phase].items():
                diff = sample - draws[baseline,phase][metric]
                valid = diff[np.isfinite(diff)]
                lo,hi = np.quantile(valid,[.025,.975]) if len(valid) else (None,None)
                delta = observed[key,phase][metric] - observed[baseline,phase][metric]
                yield dict(dataset=dataset,model=key,baseline=baseline,phase=phase,metric=metric,
                           dates=n,valid=len(valid),delta=delta,low=lo,high=hi)


def check_tables(tables, lock):
    folder = budget.fire.folders(ROOT)[0]
    def rows(name):
        with (folder/(name+".csv")).open(encoding="utf8", newline="") as stream:
            return list(csv.DictReader(stream))
    results = {(r["dataset"],r["model"],r["phase"]):r for r in tables["summary"]}
    if len(results) != 4*len(SIZES)*len(MODELS):
        raise ValueError("Incomplete summary")
    for row in rows("summary"):
        r = results[row["scope"], row["method"], row["phase"]]
        if any(int(row[k]) != r[k] for k in budget.COUNTS):
            raise ValueError(f"Historical counts differ {row}")
    for r in rows("comparison"):
        for p in (*PHASES,"macro","pooled"):
            if round(results[r["scope"],r["method"],p]["joint"],8) != float(r[p]):
                raise ValueError("Historical J differs")
    protocol = read(bank.PROTOCOL)
    for k in MODELS:
        for p in PHASES:
            if k in ("residual","budget"):
                target = protocol["baseline" if k=="residual" else k][p]
            elif k in OPTIONS and p=="night":
                target = lock["diagnostic_companion"][k]
            else:
                target = lock["primary"][p]
            obs_dev = results["dev",k,p]
            if any(target["dev"][f] != obs_dev[f] for f in (*budget.COUNTS,"native_alerts")):
                raise ValueError(f"Changed dev replay {k} {p}")
    for r in tables["equal_budget"]:
        ref = results[r["dataset"],"residual",r["phase"]]
        if any(r[k] != ref[k] for k in ("alerts","native_alerts","eligible","iso_ref","faint_ref")):
            raise ValueError("Ranking budget drift")
    checked = {(r["phase"],r["metric"]):r for r in tables["intervals"]
               if r["dataset"]=="march" and r["model"]=="budget"}
    for row in rows("intervals"):
        r = checked[row["phase"], row["metric"]]
        if any(round(r[k],8)!=float(row[k]) for k in ("low","high","valid")):
            raise ValueError("Bootstrap differs from historical analysis")


def summarize_all(fixed):
    tables = defaultdict(list)
    compare("dev", *development(*fixed), tables)
    for name, cohorts in (("march",("march","march_other","spatial")),("holdout",("native2026",))):
        path = STORE/(name+".npz")
        receipt = read(path.with_suffix(".json"))
        verify(path, receipt["archive"])
        cases = receipt["cases"]
        for c in cases:
            guard(c["scan_utc"])
        data_cube = audit.read_cube(path)
        if name=="march" and not (STORE/"raw.json").exists():
            expansion.save_json(STORE/"raw.json", raw_replay(fixed[0],cases,data_cube))
        for dataset in cohorts:
            compare(dataset,cases,data_cube,tables)
            print("Scored", dataset, SIZES[dataset], flush=True)
    for dataset in SIZES:
        tables["intervals"].extend(intervals(dataset,tables["daily"],tables["summary"]))
    check_tables(tables,fixed[-1])
    fields = ("dataset","model","phase","windows","joint","all_f1","weak_f1","faint_f1","faint_recall",
              "all_tp","weak_tp","faint_tp","faint_ref","iso_tp","iso_ref","iso_1cell","alerts","native_alerts",
              "bg","unknown","known_joint")
    tables["comparison"] = [{k:r[k] for k in fields} for r in tables["summary"]]
    return tables


def save_tables(tables):
    from io import StringIO

    for name in TABLES:
        rows = tables[name]
        buffer = StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
        content = buffer.getvalue().encode("utf8")
        path = OUT/(name+".csv")
        if path.exists():
            if path.read_bytes() != content:
                raise ValueError(f"Changed Stage 4 table {name}")
        else:
            with path.open("xb") as stream:
                stream.write(content)


def receipt():
    from module1 import temporal_inference
    from . import subpixel_figures

    lock = read(STORE/"lock.json")
    raw = read(STORE/"raw.json")
    for p, stamp in SCENES.items():
        r = raw[p]
        if (r["entry"] != sha256(Path(temporal_inference.__file__)) or stamp != r["scan_utc"]
                or r["valid"] != r["full_scores"] or r["mask_differences"] or r["max_abs_score_error"]):
            raise ValueError("Different CLI replay")
    figures = {}
    for name in ("progression","holdout_comparison","spatial_439_audit"):
        path = OUT/("subpixel_"+name+".png")
        with Image.open(path) as im:
            dpi = im.info["dpi"]
            if im.format != "PNG" or max(abs(v-600) for v in dpi) > .01:
                raise ValueError(f"Unexpected figure {path}")
            figures[path.name] = dict(size_px=list(im.size),dpi=list(dpi),bytes=path.stat().st_size,sha256=sha256(path))
            im.verify()
    return dict(stage=4,source=sha256(Path(__file__)),figure_source=sha256(Path(subpixel_figures.__file__)),
                git_base=read(md.DEST/"manifest.json")["git"], manifest=ssl.MANIFEST, selection=SELECTION,
                backgrounds={p.name:sha256(p) for p in (ssl.WEIGHTS,hole.WEIGHTS)},
                figure_inputs={n:sha256(OUT/n) for n in ("validation.csv","hole3_early.csv","hole3_validation.json")},
                primary="subpixel", phases=dict(day="R21",night="residual"), **{
                    k:lock[k] for k in ("budget","residual","diagnostic_companion","option_indices","weights","cache")},
                windows=SIZES, registered_cache=433, channels=149, independent=False, final_opened=False,
                archive_root=str(STORE), archives={n:sha256(STORE/n) for n in
                    ("lock.json","march.npz","march.json","holdout.npz","holdout.json","raw.json")},
                tables={n:sha256(OUT/(n+".csv")) for n in TABLES}, raw=raw, figures=figures,
                method=dict(support="March common, 2026 native, dev registered mixed. Macro averages phase rates "
                            "and reports total counts. Pooled recomputes rates from totals.",
                            archive="Native rows in window and raster order. signal_* arrays use spatial night only. "
                            "C07 and eligibility checked against locked inputs, scores and masks against prior archives.",
                            matching="Isolated within registered 5x5 weak references before subdivision. "
                            "One-to-one Chebyshev <=1 within scan, phase and reported support.",
                            bootstrap="Paired whole UTC dates, seed 19, 10000 multinomial draws per dataset. "
                            "Percentiles over defined differences only. Descriptive, including selected dev.",
                            ranking="Stable descending native row order within phase or window. Native and common "
                            "quotas independently matched to residual. Budget score excludes reserved slots.",
                            signals="old_count is archived short residual support. lag_count counts valid raw pairs. "
                            "Z_md is zero without history. AUC and trapezoidal PR vs y=0, full_* vs all other "
                            "common cells. Curves rank all common cells. Stratum burden covers all 37 windows."))


def run(raw=False):
    ssl.runtime()
    fixed = locked()
    detector, _, heads, lock = fixed
    archives(detector,heads,lock)
    dest = OUT/"evaluation.json"
    if raw:
        result = raw_replay(detector,read(STORE/"march.json")["cases"],audit.read_cube(STORE/"march.npz"))
        expansion.save_json(STORE/"raw.json",result)
    if not dest.exists():
        from . import subpixel_figures
        save_tables(summarize_all(fixed))
        subpixel_figures.main()
    expansion.save_json(dest, receipt())
    print("Stage 4 verified", sha256(dest))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", action="store_true", help="Repeat both raw CLI scenes and check against the receipts")
    run(**vars(cli.parse_args()))
