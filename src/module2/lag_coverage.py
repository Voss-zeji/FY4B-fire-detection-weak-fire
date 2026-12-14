"""Audit missing nighttime lags and test measured same-parent contrasts in clear observation gaps."""

import argparse
from collections import Counter, defaultdict
from datetime import timedelta
from pathlib import Path

import h5py
import numpy as np
import torch

from module1 import operating_audit, spectral_change, temporal_detection, temporal_inference
from module1.native_validation import save
from module1.observations import (FULL_SIZE, RegionalDNCache, Window, block_mean, clm_scan_key, geometry,
                                  lookup_temperature, nav_tile, read_clm, read_tile, scalar)
from module1.rule import Thresholds, parent_to_child
from module1.viirs_clear_support import sha256
from . import night_benchmark as night, paired_metrics, ranking_replay as replay, seasonal_benchmark


def sibling_excess(temperature, valid):
    """Compare a 2 km cell only with the other three measured cells in its 4 km parent."""
    trusted = valid & np.isfinite(temperature)
    complete = parent_to_child(block_mean(trusted.astype("f4")) == 1)
    mean = parent_to_child(block_mean(temperature))
    return np.where(complete, (temperature-mean)*(4./3.), np.nan)


def classify(eligible, known, exclusions, contrast):
    """First failed check, in declared order. Denominators are current native cells."""
    remaining = eligible.copy()
    reasons = {}
    for name, failed in exclusions.items():
        reasons[name] = remaining & failed
        remaining &= ~failed
    if np.any(eligible & known & ~remaining):
        raise ValueError("Previously accepted history contradicts the raw observation gate")
    reasons["available"] = remaining & known
    additions = remaining & ~known & np.isfinite(contrast)
    reasons["clear_no_siblings"] = remaining & ~known & ~additions
    reasons["clear_with_siblings"] = additions
    return reasons


def invalid_samples(raw, win, cache, invalid, cloud):
    """Separate the stored DN from the overlapping product flag and coarse support observations."""
    with h5py.File(raw.scan.fine) as source:
        band = source["Data/NOMChannel07"]
        dn = cache.read(band, win.slices())
        lo, hi = band.attrs["valid_range"]
        fill = [scalar(band.attrs[k]) for k in ("FillValue", "_FillValue") if k in band.attrs]
        quality = (scalar(source["QA/CalQualityFlag"][6]) != 0 or scalar(source["QA/NavQualityFlag"][6]) != 0
                   or scalar(source["QA/L1QualityFlag"][6]) >= 2 or any(
                       scalar(source.attrs[k]) != 0 for k in ("Data Quality", "QA_Pixel_Flag", "QA_Scan_Flag")))
        avoidance = scalar(source.attrs["Sun Avoidance Flag"]) if "Sun Avoidance Flag" in source.attrs else None
    zero = dn == 0
    missing = np.isin(dn, fill) & ~zero
    out = ~zero & ~missing & ((dn < lo) | (dn > hi) | (dn >= len(raw.c07.lut)))
    other = ~zero & ~missing & ~out
    coarse = (np.isfinite(raw.c07_coarse.temperature) & np.isfinite(raw.c13.temperature)
              & ~raw.c07_coarse.rail & ~raw.c13.rail)
    diagnostics = dict(dn_zero=zero, nonzero_fill=missing, outside_range=out,
                       flagged=other & bool(quality), calibration_or_radiance=other & (not quality),
                       product_flag=bool(quality), sun_flag_present=avoidance is not None,
                       sun_flag_nonzero=avoidance is not None and avoidance != 0,
                       paired_4km=parent_to_child(coarse), clear_paired_4km=parent_to_child(coarse & ~cloud))
    return {k: invalid & mask for k, mask in diagnostics.items()}


def recover(a, scan, win, scans, masks, archive, cache):
    available = a["eligible"]
    original = a["temporal"]
    added = np.zeros_like(original[:4], bool)
    measured = original.copy()
    diagnostics = {}
    if not available.any():
        return measured, added, {}, diagnostics
    coords = nav_tile(archive, scan, win, 1)[1]
    current = read_tile(scan, win, raw_cache=cache)
    _, created = read_clm(masks[clm_scan_key(scan)], scan, win, offline=True)
    ready = max(current.available, created) if np.isfinite(created) else current.available
    reasons = {}
    for i, lag in enumerate((15, 30, 45, 60)):
        past = scans.get(scan.start - timedelta(minutes=lag))
        known = original[4+i] > 0
        if past is None:
            if (known & available).any():
                raise ValueError("Missing lag with accepted observations")
            reasons[str(lag)] = {"missing_scan": available}
            continue
        raw = read_tile(past, win, raw_cache=cache)
        cloud, made = read_clm(masks[clm_scan_key(past)], past, win, offline=True)
        row = np.isfinite(raw.row_start) & np.isfinite(raw.row_end) & (raw.row_start <= raw.row_end)
        radiance = block_mean(raw.c07.radiance)
        valid4 = np.isfinite(lookup_temperature(radiance, raw.c07)) & np.isfinite(raw.c13.temperature)
        sza, vza, _ = geometry(coords, raw)
        failed = dict(unavailable_product=not np.isfinite(made) or max(made, raw.available)>ready,
                      invalid_clock=~row[:, None], not_earlier=~(raw.row_end < current.row_start)[:, None],
                      invalid_c07=~np.isfinite(raw.c07.temperature), invalid_parent=~parent_to_child(valid4),
                      cloud_or_invalid_clm=parent_to_child(cloud),
                      geometry_or_phase=~((sza >= 90) & (vza < Thresholds().vza_limit)))
        failed["unavailable_product"] = np.full_like(available, failed["unavailable_product"])
        trusted = available & ~raw.c07.rail & ~parent_to_child(raw.c13.rail)
        for exclusion in failed.values():
            trusted &= ~exclusion
        # Even the latest sibling in the two fine rows must precede both target row starts.
        end = raw.row_end.reshape(-1, 2).max(axis=1)
        start = current.row_start.reshape(-1, 2).min(axis=1)
        trusted &= np.repeat(end < start, 2)[:, None]
        contrast = sibling_excess(raw.c07.temperature, trusted)
        audit = classify(available, known, failed, contrast)
        reasons[str(lag)] = audit
        if audit["invalid_c07"].any():
            diagnostics[str(lag)] = invalid_samples(raw, win, cache, audit["invalid_c07"], cloud)
        take = audit["clear_with_siblings"]
        added[i] = take
        measured[i, take] = np.clip(contrast[take]/8, -12., 12.)
        measured[4+i, take] = 1.
    return measured, added, reasons, diagnostics


def run(args):
    torch.set_num_threads(1)
    dest = args.root/"native"
    engine, _, models, _, prior, digest = temporal_inference.load(args.root, "spatiotemporal")
    fixed, equal = (replay.read(dest/f"spatiotemporal_{mode}.json") for mode in ("fixed", "equal"))
    args.inventory = args.refs/"march_transfer_inventory.json"
    source = replay.read(args.refs/"march_transfer_windows.json")["sources"]["night"]
    if (fixed["lock"] != digest or equal["lock"] != digest or source["inventory"] != sha256(args.inventory)
            or any(sha256(args.archive/p) != meta["sha256"] for p, meta in fixed["navigation"].items())):
        raise ValueError("Different fit or source observations")
    _, _, scans, masks, _ = seasonal_benchmark.frozen_archive(args)
    by_time = {s.start:s for s in scans}
    by_stamp = {s.start.isoformat():s for s in scans}
    cache = RegionalDNCache(Window(0, 0, FULL_SIZE, FULL_SIZE), 720*1024**2)
    cases = sorted((r for r in replay.checkpoints(args.root) if r[1]["phase"] == "night"),
                   key=lambda r: r[1]["scan_utc"])
    counts = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))
    invalid = defaultdict(lambda: defaultdict(Counter))
    coverage = defaultdict(Counter)
    groups = defaultdict(list)
    for i, (key, c, path, checkpoint) in enumerate(cases, 1):
        a = replay.verified(path, checkpoint)
        if sha256(path) != fixed["cache"][path.name]:
            raise ValueError("Different native input")
        fields = {k:a[k] for k in temporal_detection.FIELDS}
        scan = by_stamp[c["scan_utc"]]
        measured, added, reasons, failures = recover(fields, scan, Window(**c["window"]), by_time, masks, args.archive, cache)
        zero = measured.copy()
        zero[:4][added] = 0.
        maps = {}
        for name, sequence in (("original", fields["temporal"]), ("mask_only", zero), ("sibling", measured)):
            if name != "original" and not added.any():
                maps[name] = maps["original"]
            else:
                inputs = dict(fields, temporal=sequence)
                maps[name] = engine.scores(inputs, "night", a["frozen_score"], models)["increment"]
        domain = a["eligible"] & a["owned"]
        weak = domain & a["weak"] & a["positive"]
        coverage[key].update(cores=1, eligible=int(domain.sum()), weak=int(weak.sum()),
                             extra_cell=int((domain & added.any(0)).sum()), extra_weak=int((weak & added.any(0)).sum()),
                             new_history_weak=int((weak & added.any(0) & ~(a["temporal"][4:]>0).any(0)).sum()))
        for lag, flags in reasons.items():
            for target, mask in (("weak", weak), ("background", domain & a["background"])):
                counts[key][lag][target].update({label:int((flag & mask).sum()) for label,flag in flags.items()})
            for label, flag in failures.get(lag, {}).items():
                invalid[key][lag][label] += int((weak & flag).sum())
        groups[key, "common"].append(operating_audit.ranking_case(c, a, maps, tuple(maps)))
        record, _ = spectral_change.released_case(c, a, maps, prior[0]["selected"]["cutoff"])
        groups[key, "native"].append(record)
        if i%40 == 0:
            print(i, len(cases), "night cores", flush=True)
    results = defaultdict(dict)
    bins = ("dn_zero", "nonzero_fill", "outside_range", "flagged", "calibration_or_radiance")
    for (key, domain), records in groups.items():
        stats = paired_metrics.summarize(night.combine(records, domain), candidate="sibling", baseline="original")
        stats.pop("promotion")
        old = (equal["panels"][key]["methods"]["increment"] if domain == "common"
               else fixed["panels"][key]["methods"]["matched_release"])
        if stats["methods"]["original"] != old or len({v["alerts"] for v in stats["methods"].values()}) != 1:
            raise ValueError("Changed original detections or unequal alert counts")
        if any(sum(z["weak"].values()) != coverage[key]["weak"] for z in counts[key].values()):
            raise ValueError("Lag denominator mismatch")
        for lag, z in counts[key].items():
            if sum(invalid[key][lag][k] for k in bins) != z["weak"]["invalid_c07"]:
                raise ValueError("Invalid C07 breakdown mismatch")
        results[key][domain] = stats
        print(key, domain, {k:(v["exact"],v["weak_exact"],v["one_cell"],v["background_alerts"])
                           for k,v in stats["methods"].items()}, flush=True)
    save(args.output, dict(independent=False, source=sha256(Path(__file__)), lock=digest,
         inventory=sha256(args.inventory), fixed=sha256(dest/"spatiotemporal_fixed.json"),
         equal=sha256(dest/"spatiotemporal_equal.json"), counts=counts, coverage=coverage, panels=results,
         invalid_c07_weak=invalid, dn_bins=bins,
         scope="First failed observation gate per lag, not a causal assignment. Sibling contrast is used only "
               "in clear, original-background gaps. Native and common use release and FHS budgets respectively."))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "refs", "archive", "drop", "output"):
        cli.add_argument("--"+name, type=Path, required=True)
    cli.add_argument("--verify-bytes", action="store_true")
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Use an unused result file")
    run(args)
