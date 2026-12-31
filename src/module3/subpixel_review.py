"""Frozen Stage 2 validation and early-only diagnostics. Run python -m module3.subpixel_review."""

import csv
from datetime import datetime, timedelta, timezone
from itertools import product
import json
import mmap
from pathlib import Path
import subprocess

import h5py
import numpy as np
from scipy.ndimage import binary_dilation
import torch

from module1 import observations as obs, rule
from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import bg_predictor as ssl, expand_data as data, multiday as md, subpixel_inversion as phys


ROOT = data.RESULTS / "module1"
EARLY = {"2024-04-28", "2024-07-07"}


def scenes():
    """Rehydrate paths from the verified archive inventory without scanning the disk."""
    file = data.DEST / "archive.json"
    if sha256(file) != ssl.protocol()["indexes"][file.name]:
        raise ValueError("Changed archive index")
    result = {}
    def utc(s):
        return datetime.strptime(s, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
    for name, row in read(file)["utc"].items():
        t = utc(name)
        if t.date().isoformat() not in md.FIT | EARLY or len(row) != 4:
            continue
        scan = obs.Scan(t, utc(row["end"]), "1050", Path(row["FDI_2000M"]), Path(row["FDI_4000M"]))
        result[t] = scan, Path(row["CLM"])
    return result


def raw_fields(case, archive, cache):
    """Independent inference reader for the same FY fields as expand_data, without a target mask."""
    t = datetime.fromisoformat(case["scan_utc"])
    early = case["role"] == "early"
    md.check_time(t, not early)
    if case["role"] not in ("early", "ssl", "fit") or (early and t.date().isoformat() not in EARLY):
        raise ValueError("Not a Stage 2 scene")
    return observation(case, archive, cache, training=not early)


def observation(case, archive, cache, *, training):
    """Label-free FY reader shared by registered windows and raw deployment."""
    t = datetime.fromisoformat(case["scan_utc"])
    md.check_time(t, training)
    win = obs.Window(**case["window"])
    xy, land = (field[win.slices()] for field in data.geography())
    limits = rule.Thresholds()

    def snapshot(stamp):
        scene = archive[stamp]
        if scene[0].start != stamp or stamp > t:
            raise ValueError("Unregistered or future raw scan")
        c7, c13, rows, ready, cloud, created = md.pair(scene, win, cache)
        tile = obs.Tile(scene[0], rows[:, 0], rows[:, 1], float(np.fmax(ready, created)), c7, c13, None)
        sza, vza, glint = obs.geometry(xy, tile)
        btd = obs.lookup_temperature(obs.block_mean(c7.radiance), c7) - c13.temperature
        clear = ~cloud & np.isfinite(btd)
        eligible = (land & rule.parent_to_child(clear) & (vza < limits.vza_limit)
                    & rule.glint_allowed(sza, glint, limits.glint_limit))
        bg = eligible & ~c7.rail & ~rule.parent_to_child(binary_dilation(~clear, np.ones((3, 3))))
        return rule.Features(tile, sza, vza, glint, eligible, bg, btd, bool(np.isfinite(created))), cloud

    now, cloud = snapshot(t)
    scan = now.data.scan
    day = case["phase"] == "day"
    valid = now.eligible & rule.interior(now.eligible.shape) & ((now.sza < 90) == day)
    a = dict(eligible=valid, edge=rule.parent_to_child(binary_dilation(cloud, np.ones((3, 3)))),
             sza=np.nan_to_num(now.sza), vza=np.nan_to_num(now.vza), area=data.area(win))
    bands = {"c07": now.data.c07, "c13": now.data.c13}
    with h5py.File(scan.coarse) as h:
        clock, _ = md.clocks(h, scan, win, 2, (8, 14))
        for ch in (8, 14):
            band = obs.read_band(h, ch, win.slices(2), raw_cache=cache)
            bad = ~np.isfinite(clock[:, 0])
            band.temperature[bad] = band.radiance[bad] = np.nan
            bands[f"c{ch:02d}"] = band
    for k, band in bands.items():
        a[k] = np.nan_to_num(band.temperature)
        a[k+"_valid"] = np.isfinite(band.temperature) & np.isfinite(band.radiance)
        a[k+"_rail"] = band.rail & a[k+"_valid"]
    optical = data.reflectance(scan, win, cache) if day else np.full((4, *valid.shape), np.nan, "f4")
    a.update(optical=np.nan_to_num(optical), optical_valid=np.isfinite(optical))
    past = {}
    for minutes in data.LAGS:
        stamp = t-timedelta(minutes=minutes)
        if stamp in archive and (stamp.date().isoformat() in md.FIT or (not training and stamp.date() == t.date())):
            past[stamp] = snapshot(stamp)[0]
    a.update(data.short_history(now, past))
    return a


def write_csv(name, rows):
    path = ssl.OUT / name
    with path.open("x", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if path.stat().st_size >= 1_000_000:
        raise ValueError("Oversized local diagnostic")
    return sha256(path)


def concatenate(rows):
    return {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}


def metrics(error, sigma, total, loss):
    z = error / total
    rmse = float(np.mean(error**2)**.5)
    rms_sd = float(np.mean(total**2)**.5)
    return dict(n=len(z), rmse=rmse, mae=float(abs(error).mean()), bias_obs_minus_bg=float(error.mean()),
                nll=float(loss.mean()), sigma_bg=float(sigma.mean()), rms_total=rms_sd,
                rmse_over_rms_total=rmse/rms_sd, rms_z=float(np.mean(z**2)**.5),
                tail2=float((abs(z)>2).mean()), tail3=float((abs(z)>3).mean()))


def validation(model, noise, rows):
    records, checks = [], []
    methods = ("ring11", "spatial", "analytical", "full", "noshort")
    device = next(model.parameters()).device
    for row in rows:
        with np.load(ssl.source(row), allow_pickle=False) as a:
            x = phys.tile(a, device)
            target = torch.as_tensor(a["ssl_target"], device=device)
            context = phys.analytical(x, noise)
            f = ssl.encode(x)
            full, off = (ssl.predict(model, f, noshort=mode) for mode in (False, True))
            pairs = [(context["ring11"], context["sigma_ring"]),
                     (context["spatial"], context["sigma_spatial"]),
                     (context["bg"], context["sigma_bg"]), full, off]
            rec = dict(day=(x["sza"] < 90)[target], poor=(x["lag_valid"].sum(0)<2)[target],
                       prior=(x["md_count"]>0)[target], edge=x["edge"][target])
            for name, (mu, sd) in zip(methods, pairs, strict=True):
                error = (x["c07"]-mu)[target]
                sigma = sd[target]
                total = (sigma.square()+phys.nedt(mu[target], noise).square()).sqrt()
                rec[name] = torch.stack((error, sigma, total, ssl.nll(error, total)), -1)
            records.append({k: v.cpu().numpy() for k, v in rec.items()})
            # Grid points have disjoint neighborhoods. Every direct perturbation is checked separately
            # from the same perturbation shifted by one pixel.
            mask = torch.zeros_like(target)
            mask[20:144:12, 20:144:12] = True
            mask &= target
            changed = dict(x, c07=x["c07"]+mask*5.)
            adj = dict(x, c07=x["c07"]+torch.roll(mask, 1, 1)*5.)
            center, neighbor = ssl.encode(changed), ssl.encode(adj)
            removed = dict(x, lag_valid=x["lag_valid"] & False,
                           lag_c07=x["lag_c07"]+15, lag_c13=x["lag_c13"]+10)
            def difference(base, other):
                return torch.stack([(a-b)[mask].abs() for a, b in zip(base, other, strict=True)], 1)
            for noshort, ref in ((False, full), (True, off)):
                diff = difference(ref, ssl.predict(model, center, noshort=noshort))
                shifted = difference(ref, ssl.predict(model, neighbor, noshort=noshort))
                checks.append(torch.cat((diff, shifted), 1).cpu().numpy())
            if difference(off, ssl.predict(model, ssl.encode(removed), noshort=True)).count_nonzero():
                raise ValueError("Short-history dependence in noshort")
    check = np.concatenate(checks)
    if not np.isfinite(check).all() or check[:, :2].any():
        raise ValueError("Center leak")
    audit = dict(samples_per_mode=len(check)//2, center_max_abs=check[:, :2].max(0).tolist(),
                 noshort_lag_max_abs=0., neighbor_abs_mu_p50_p95_max=np.quantile(check[:, 2], [.5,.95,1]).tolist(),
                 neighbor_abs_sigma_p50_p95_max=np.quantile(check[:, 3], [.5,.95,1]).tolist())
    values = concatenate(records)
    summary, bins = [], []
    for name in methods:
        scores = values[name].astype("f8")
        if not np.isfinite(scores).all():
            raise ValueError(f"Nonfinite validation {name}")
        factors = (("all", "night", "day"), ("all", "ge2", "lt2"), ("all", "zero", "ge1"),
                   ("all", "interior", "edge"))
        for phase, lag, days, cloud in product(*factors):
            mask = np.ones(len(scores), bool)
            for k, choice, labels in zip(("day", "poor", "prior", "edge"), (phase, lag, days, cloud), factors):
                if choice != "all":
                    mask &= values[k] == (choice == labels[2])
            if mask.any():
                summary.append(dict(method=name, phase=phase, short_lags=lag, md_count=days, cloud=cloud,
                                    **metrics(*scores[mask].T)))
        for lo, hi in zip((0,.2,.4,.6,1.,1.5,2.), (.2,.4,.6,1.,1.5,2.,np.inf)):
            chosen = (scores[:, 2]>=lo) & (scores[:, 2]<hi)
            if chosen.any():
                bins.append(dict(method=name, total_sd_low=lo, total_sd_high=hi if np.isfinite(hi) else "open",
                                 **metrics(*scores[chosen].T)))
    return summary, bins, audit



def ranking(positive, background):
    """Exact tie groups. PR has vertical steps at negative-only thresholds."""
    if not len(positive) or not len(background):
        return dict(auc=None, pr_auc=None, ap=None, mean_bg_percentile=None)
    bg = np.sort(background)
    thresholds, freq = np.unique(positive, return_counts=True)
    below = np.searchsorted(bg, thresholds)
    through = np.searchsorted(bg, thresholds, side="right")
    auc = float(np.average((below + through) / (2*len(bg)), weights=freq))
    tp = np.cumsum(freq[::-1])[::-1]
    after = tp/(tp+len(bg)-below)
    denom = tp-freq+len(bg)-through
    before = np.divide(tp-freq, denom, where=denom>0, out=np.ones(len(tp)))
    return dict(auc=auc, pr_auc=float(np.average(.5*(before+after), weights=freq)),
                ap=float(np.average(after, weights=freq)), mean_bg_percentile=100*auc)


def early_labels(path, stamps):
    """Decode only the four registered scan objects in the hash-locked, indented seasonal JSON."""
    if len(stamps) != 4 or {s[:10] for s in stamps} != EARLY:
        raise ValueError("Changed early scans")
    labels = {}
    with path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as buf:
        for stamp in stamps:
            key = f'\n      "{stamp}": '.encode()
            start = buf.find(key)
            if start < 0 or buf.find(key, start + 1) >= 0:
                raise ValueError("Missing or ambiguous early scan")
            start += len(key)
            end = buf.find(b"\n      }", start)
            if end < 0:
                raise ValueError("Incomplete early scan")
            labels[stamp] = json.loads(buf[start:end] + b"}")
    return labels


def early_inputs(model, noise):
    from . import coverage_data, fire_f1, isolated_fire, weak_fire

    split = read(data.SPLIT)
    plan = [r["case"] for r in split["windows"] if r["role"] == "early"]
    if len(plan) != 14 or any(c["stage"] != "train" or c["scan_utc"][:10] not in EARLY for c in plan):
        raise ValueError("Changed early dates")
    registry = {r["name"]: r for r in ssl.index(data.CACHE) if r["role"] == "early"}
    if set(registry) != {c["name"] for c in plan}:
        raise ValueError("Mismatched early roster")
    path = coverage_data.storage(ROOT).parent / "weak_labels.json"
    if sha256(path) != split["inputs"][path.name]:
        raise ValueError("Changed seasonal reference")
    panels = early_labels(path, {c["scan_utc"] for c in plan})
    rows = list(coverage_data.items(ROOT, ["early"]))
    cases = [c for c, _, _ in rows]
    if cases != plan:
        raise ValueError("Changed early order")
    ys = []
    for c, legacy, _ in rows:
        with np.load(path.parent / "cores" / (c["name"] + ".npz"), allow_pickle=False) as core:
            masks = {k: core[k] for k in ("common", "positive", "background", "weak")}
        y = weak_fire.targets(c, dict(masks, native=legacy["native"]), panels[c["scan_utc"]])
        y[~masks["common"]] = -2
        ys.append(y)
    iso = isolated_fire.isolated(cases, ys)
    # Reconstruct the original fit-only C13 coefficients without opening any model-selection results.
    guide = coverage_data.refit_background(coverage_data.items(ROOT, ["fit"]))
    archive, records = scenes(), []
    previous = None
    for row, labels, isolated in zip(rows, ys, iso, strict=True):
        c, legacy, _ = row
        if c["scan_utc"] != previous:
            cache = md.raw_cache()
            previous = c["scan_utc"]
        case = dict(role="early", **{k: c[k] for k in ("name", "scan_utc", "phase", "window", "core")})
        path = ssl.source(registry[c["name"]], data.CACHE)
        if read(path.with_suffix(".json"))["case"] != case:
            raise ValueError("Unregistered geometry")
        a = raw_fields(case, archive, cache)
        with np.load(path, allow_pickle=False) as sidecar:
            a.update(dict(sidecar))
        keep = labels >= 0
        if not np.array_equal(a["c07"][keep], legacy["temperature"][keep]):
            raise ValueError("C07 registration drift")
        old = fire_f1.features([row], guide)[0].numpy()
        maps = phys.features(a, model, noise)
        signals = dict(old_z13=old[13], old_z15=old[15], z_md=maps["context"]["z_md"])
        for mode in ("analytical", "full", "noshort"):
            for name in ("z_fire", "delta_r", "z_r", "p600", "p800", "frp_proxy_mw", "asinh_frp"):
                signals[mode+"_"+name] = maps[mode][name]
        values = {k: (v.cpu().numpy() if torch.is_tensor(v) else v)[keep] for k, v in signals.items()}
        if not all(np.isfinite(v).all() for v in values.values()):
            raise ValueError("Invalid early evidence")
        records.append(dict(y=labels[keep], iso=isolated[keep], day=np.full(keep.sum(), c["phase"]=="day"),
                            legacy_lags=old[25:29].sum(0)[keep], raw_lags=a["lag_valid"].sum(0)[keep],
                            md=a["md_count"][keep], eligible=a["eligible"][keep], **values))
        print("early", c["name"], int(keep.sum()), int(isolated.sum()), flush=True)
    return concatenate(records), tuple(signals)


def diagnostics(model, noise):
    data, signals = early_inputs(model, noise)
    legacy = data["legacy_lags"] < 2
    short = data["raw_lags"] < 2
    low = 3*data["old_z13"] < 1
    any_cell = np.ones(len(low), bool)
    results, support = [], []
    for phase, mask in (("pooled", any_cell), ("day", data["day"]), ("night", ~data["day"])):
        bg = (data["y"] == 0) & mask
        iso = data["iso"] & mask
        support.append(dict(phase=phase, background=int(bg.sum()), positive=int(((data["y"]>0)&mask).sum()),
                            faint=int(((data["y"]==1)&mask).sum()), isolated=int(iso.sum()),
                            isolated_old_lt2=int((iso & legacy).sum()), isolated_raw_lt2=int((iso & short).sum()),
                            isolated_raw_zero=int((iso & (data["raw_lags"]==0)).sum()),
                            isolated_md_zero=int((iso & (data["md"]==0)).sum()),
                            isolated_low=int((iso & low).sum()), outside_expansion_mask=int((~data["eligible"]&mask).sum())))
        for group, positives, condition in (
            ("all", data["y"]>0, any_cell), ("faint", data["y"]==1, any_cell),
            ("isolated", iso, any_cell), ("iso_short_lt2", iso, legacy), ("iso_raw_lt2", iso, short),
            ("iso_low", iso, low), ("iso_short_or_low", iso, legacy|low), ("iso_short_and_low", iso, legacy&low),
            ("iso_raw_or_low", iso, short|low), ("iso_raw_and_low", iso, short&low),
            ("iso_md_ge1", iso, data["md"]>0), ("iso_short_md_ge1", iso, legacy & (data["md"]>0))):
            pos = positives & mask & condition
            for comparison, negatives in (("phase", bg), ("matched", bg & condition)):
                if comparison == "matched" and condition is any_cell:
                    continue
                for key in signals:
                    v = data[key]
                    results.append(dict(phase=phase, group=group, background=comparison, signal=key,
                                        n_pos=int(pos.sum()), n_bg=int(negatives.sum()),
                                        **ranking(v[pos], v[negatives])))
    return results, support


@torch.inference_mode()
def run():
    ssl.runtime()
    model, noise = ssl.load("cuda")
    receipt = read(ssl.STORE/"receipt.json")
    if receipt["curves"] != sha256(ssl.OUT/"training.csv") or receipt["predictor"] != sha256(Path(ssl.__file__)):
        raise ValueError("Changed training code or curves")
    groups = ssl.split()
    summary, bins, audit = validation(model, noise, groups["ssl_val"])
    overall = [r for r in summary if all(r[k]=="all" for k in ("phase","short_lags","md_count","cloud"))]
    replay = np.mean([r["nll"] for r in overall if r["method"] in ("full", "noshort")])
    if abs(replay - receipt["best_val_nll"]) > 1e-5:
        raise ValueError("Frozen validation NLL mismatch")
    print("blind spot", audit, "validation NLL", replay, flush=True)
    signals, support = diagnostics(model, noise)
    print(support, flush=True)
    assignment = [dict(name=r["name"], phase=r["phase"], utc=r["scan_utc"], group=k, targets=r["ssl_target"])
                  for k, rows in groups.items() for r in rows]
    files = {"training.csv": receipt["curves"]}
    for name, rows in (("ssl_split.csv", assignment), ("validation.csv", summary),
                       ("calibration.csv", bins), ("early_signals.csv", signals)):
        files[name] = write_csv(name, rows)
    counts = {k: dict(windows=len(v), pixels=sum(r["ssl_target"] for r in v),
                      locations=len({tuple(r["name"].split("_")[2:4]) for r in v}),
                      dates=sorted({r["scan_utc"][:10] for r in v})) for k, v in groups.items()}
    sources = [Path(p) for p in (__file__, ssl.__file__, phys.__file__, data.__file__, md.__file__)]
    report = dict(stage=2, git_base=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=data.ROOT,
                  text=True).strip(), sources={p.name: sha256(p) for p in sources},
                  model=str(ssl.WEIGHTS), training=receipt, outputs=files, split=counts,
                  sampling="Latest 3 SSL fit dates, >=16 windows per phase. Disjoint 160x160 windows + 16 cell gap. "
                  "Crossovers embargoed. Fixed physical scaling, no validation normalization.",
                  architecture="11x11 minus 3x3 color anchor, 3x3 minus center robust details, pointwise "
                  "60-64-48-32-4 SiLU and phase heads. Student t5 with intrinsic and sensor variances.",
                  dropout=dict(lag_none_one_actual=[.4,.2,.4], md_none_degraded_actual=[.2,.2,.6], near_hole=.1),
                  blind_spot=audit, overall=overall, early=support,
                  early_definition="14 early common windows, 2024-04-28 and 2024-07-07, 4 scans. "
                  "Positive ranking vs y=0 only. Exclude unknowns and other fire groups. "
                  "Short uses old z25:29, raw uses measured lag_valid, low is 3*z13 < 1 K. "
                  "Only early scan labels decoded. Legacy C13 guide recomputed from fit only. "
                  "Phase background includes all y=0, matched applies the same lag/contrast restriction. "
                  "Midrank percentile = 100*AUC. PR-AUC trapezoidal, AP step-wise. Empty samples have blank metrics.",
                  sensor="Lower quintile of robust 2x2 diagonal high-pass radiance SD in night ssl_train. "
                  "Effective noise proxy capped by NSMC 0.7 K at 315 K. NEDT evaluated at predicted background.",
                  physics=dict(wavelength_um=[3.75,10.8,12.0], beta=.75, c_mir=phys.MIR,
                               proxy="MW, WGS84 cell area, monochromatic 650-1300 K fit, unit transmission",
                               nsmc="https://www.nsmc.org.cn/nsmc/en/theme/FY4B_instrument.html?type=1",
                               mir_method="https://doi.org/10.1029/2005JD006318"),
                  validation="Mean t5 NLL in nats per pixel. Sigma_bg excludes sensor noise. Tails use total SD. "
                  "Analytical switches to spatial when md_count=0, standalone Z_md is then zero. "
                  "Ring11 is untrimmed C07 mean excluding 3x3, C13 if empty.",
                  scope="Research diagnostics only. No threshold selection or independent acceptance.")
    data.save_json(ssl.OUT / "stage2_summary.json", report)
    print("Stage 2", files, flush=True)


if __name__ == "__main__":
    run()
