"""Native daylight fire ranking with a local shortwave-reflection control."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.ndimage import maximum_filter, uniform_filter
from scipy.stats import rankdata

from . import local_calibration, local_evidence, night_consensus as thermal
from .context_detector import positions
from .core_inference import core_tiles, observation_inputs
from .input_inventory import thermal_window_quality
from .native_validation import save
from .observations import Window, clm_scan_key, index_clm, line_midpoints
from .rule import Thresholds, parent_to_child, parse_utc, timestamp_text, write_records
from .viirs_clear_support import sha256
from module2 import daylight_channels as channels
from module2.regional_samples import clouds, fields_for_prediction, replay_window


THERMAL = tuple("day_rule" if k == "peak" else k for k in thermal.FEATURES) + ("child_excess",)
OPTICAL = ("red_z", "nir_z", "cirrus_z", "swir_z", "vegetation_delta", "corrected_btd_z")


def reflection_control(a, optical):
    """Estimate expected C07-C13 given local C06, excluding the inner 3 x 3 cells."""
    fine, coarse = a["fine"], a["coarse"]
    if optical.shape != (len(channels.CHANNELS), *a["eligible"].shape):
        raise ValueError("Expected four co-registered 2 km reflective channels")
    cosine = fine[8]
    valid = ((fine[11] > 0) & (cosine > .15) & parent_to_child(coarse[3] > 0)
             & np.isfinite(optical).all(0) & (optical >= 0).all(0) & (optical > 0).any(0))
    # Use the calibrated LUT directly. Solar geometry is a support check, not another scale factor.
    reflectance = np.where(valid[None], optical, 0.).astype("f8")
    red, nir, cirrus, swir = reflectance
    vegetation = (nir - red) / np.maximum(nir + red, .03)
    btd = fine[0] * 20 + 295 - parent_to_child(coarse[0] * 20 + 285)
    clean = valid & (parent_to_child(coarse[4]) == 1)

    def ring(v):
        v = np.where(clean, v, 0.).astype("f8")
        return (uniform_filter(v, 27, mode="constant") * 729
                - uniform_filter(v, 3, mode="constant") * 9)

    count = np.rint(ring(1.))
    available = valid & (count >= 24)
    n = np.maximum(count, 1.)
    fields = []
    for plane, floor in zip((red, nir, cirrus, swir, vegetation), (.02, .025, .01, .02, .1), strict=True):
        mean = ring(plane) / n
        variance = np.maximum(0., ring(plane**2) / n - mean**2)
        fields.append((plane - mean) / np.sqrt(np.maximum(variance, floor**2)))
    # Bound the local regression with a variance floor and a slope limit. The SWIR
    # term is evidence only, never a reason to open cloudy or off-disk centers.
    mean_swir, mean_btd = ring(swir) / n, ring(btd) / n
    var_swir = np.maximum(0., ring(swir**2) / n - mean_swir**2)
    var_btd = np.maximum(0., ring(btd.astype("f8")**2) / n - mean_btd**2)
    cov = ring(swir * btd) / n - mean_swir * mean_btd
    slope = np.clip(cov / (var_swir + .02**2), 0., 100.)
    error = np.maximum(1.5**2, var_btd - 2 * slope * cov + slope**2 * var_swir)
    fields.append((btd - mean_btd - slope * (swir - mean_swir)) / np.sqrt(error))
    x = np.stack(fields, axis=-1)
    return np.where(available[..., None], np.clip(x, -8., 14.), 0.).astype("f4"), available


def features(a, optical):
    """Shared thermal features plus paired detector/reflective contrasts. No labels."""
    fine, coarse = a["fine"], a["coarse"]
    if np.any(a["eligible"] & (fine[8] <= 0)):
        raise ValueError("Nighttime cell in daylight support")
    rule = a["physical"] if "physical" in a else a["hot"]
    heat, physical = thermal.features(dict(a, physical=rule))
    bt = fine[0] * 20 + 295
    btd = parent_to_child(coarse[1] * 12)
    child = np.clip((bt - parent_to_child(coarse[0] * 20 + 285) - btd) / 2., -8., 14.)
    if optical is None:
        light = np.zeros((*bt.shape, len(OPTICAL)), dtype="f4")
        available = np.zeros_like(a["eligible"])
    else:
        light, available = reflection_control(a, optical)
    x = np.concatenate((heat, child[..., None], light), axis=-1)
    if not np.isfinite(x[a["eligible"]]).all():
        raise ValueError("Non-finite evidence for eligible daylight centers")
    t = Thresholds()
    anchor = np.minimum(bt - t.day_abs, btd - t.day_btd_abs)
    return dict(x=x, optical=available, physical=physical, anchor=anchor, baseline=rule)


def score_maps(fields, domain, models):
    """Bounded supplementary scores always rank below a positive absolute thermal anchor."""
    x = fields["x"]
    z = x[..., THERMAL.index("ring_z")]
    usable = domain & fields["optical"]
    scores = {}

    def add(name, value):
        anchor = fields["anchor"]
        ranked = np.where(anchor > 0., 4 + np.arctan(anchor), np.arctan(value / 3))
        scores[name] = np.where(domain & np.isfinite(value), ranked, -np.inf)

    def reinforce(name, evidence, gain, use_previous):
        # Rank on the fixed observation window before trimming the halo or applying
        # catalog coverage. There is no fixed number of alarms per scene.
        additional = np.zeros_like(evidence)
        if domain.any():
            percentile = (rankdata(evidence[domain]) - .5) / domain.sum()
            additional[domain] = np.clip(-np.log1p(-percentile) - 4., -2., 6.)
        previous = fields["protected"]
        if use_previous:
            additional += np.clip(previous, -1.5, 1.5)
        add(name, evidence + gain * additional)
        # Retain strong absolute and dense-cluster evidence from the earlier method.
        scores[name] = np.where(domain & (previous > 2.), previous, scores[name])

    add("thermal_rule", fields["physical"])
    corrected = np.where(usable, x[..., -1], z)
    add("optical_rule", fields["physical"] + .5 * (corrected - z))
    for kind, model in models["thermal"].items():
        thermal_odds = np.zeros(domain.shape, dtype="f8")
        if domain.any():
            thermal_odds[domain] = model.decision_function(x[..., :len(THERMAL)][domain])
        fallback = maximum_filter(np.where(domain, thermal_odds, -np.inf), 3, mode="constant", cval=-np.inf)
        for group in models:
            odds = thermal_odds.copy()
            support = z
            if group != "thermal" and usable.any():
                inputs = x if group == "optical" else x[..., :len(THERMAL)]
                odds[usable] = models[group][kind].decision_function(inputs[usable])
            if group == "optical":
                support = (z + corrected) / 2.
            add(group + "_" + kind, odds)
            add(group + "_" + kind + "_heat", odds + support)
            # A sub-pixel fire can fall near a cell boundary. Keep center evidence
            # dominant and never admit a cloudy center through a neighboring score.
            nearby = fallback
            if group != "thermal":
                observed = maximum_filter(np.where(domain, odds, -np.inf), 3, mode="constant", cval=-np.inf)
                nearby = np.where(usable, observed, fallback)
            contextual = .6 * odds + .4 * nearby
            add(group + "_" + kind + "_near", contextual)
            add(group + "_" + kind + "_near_heat", contextual + .5 * support)
            if kind == "boosted" and "protected" in fields:
                reinforce(group + "_rank", contextual, 1.5, False)
                reinforce(group + "_combined", contextual + .5 * support, 2., True)
    return scores


def detect(a, optical, detector):
    lock, models = detector
    pick = lock["selected"]
    fields = features(a, optical)
    fields["protected"] = local_evidence.scores(a, "day", lock["prior_model"])["protected"]
    if pick["name"].startswith("thermal_"):
        models = {"thermal": models["thermal"]}
    score = score_maps(fields, a["eligible"], models)[pick["name"]]
    return score, thermal.alerts(score, pick["cutoff"], a["eligible"]), fields["optical"]


def sources():
    return dict(parent=local_calibration.source_hashes(), detector=sha256(Path(__file__)),
                thermal=sha256(Path(thermal.__file__)), optical=sha256(Path(channels.__file__)))


def load_detector(path):
    lock = json.loads(path.read_bytes())
    if lock["sources"] != sources() or lock["phase"] != "day" or lock["features"] != list(THERMAL + OPTICAL):
        raise ValueError("Daylight detector dependencies changed")
    weights = path.parent / "data" / "day.joblib"
    if sha256(weights) != lock["weights_sha256"]:
        raise ValueError("Daylight model weights changed")
    return lock, joblib.load(weights)


def infer(view, cloud, land, scan, request, detector, region=None, *, night_detector=None):
    """One replay per fixed core for daylight and, when supplied, the locked night detector."""
    if region not in (None, "north", "se_asia"):
        raise ValueError("Invalid inference region")
    models = {"day": detector}
    if night_detector is not None:
        models["night"] = night_detector
    land_hash = sha256(land)
    if any(lock["land"] != land_hash for lock, _ in models.values()):
        raise ValueError("Wrong land mask")
    mask = index_clm(cloud).get(clm_scan_key(scan))
    if mask is None:
        raise ValueError("Missing official CLM")
    rows, tiles = [], []
    for core, win in core_tiles(request):
        qc = thermal_window_quality(scan, win)
        tile = dict(core=asdict(core), window=asdict(win), quality=qc, support={})
        tiles.append(tile)
        if qc["zero_dn_window"]:
            tile["status"] = "unusable_joint_zero"
            continue
        valid, cloudy, clear, edge = clouds(mask, win)
        if valid.shape != (win.height, win.width):
            raise ValueError("Incomplete official CLM window")
        y, x = core.row - win.row, core.col - win.col
        owned = np.zeros_like(valid)
        owned[y:y+core.height, x:x+core.width] = True

        def capture(decision, _refs, coords, inland):
            raw = decision.features.data
            if raw.scan != scan:
                raise ValueError("Unexpected target scan")
            clocks = line_midpoints(raw.row_start, raw.row_end)
            for phase, (lock, weights) in models.items():
                a = fields_for_prediction(decision, coords, inland, clear, edge, phase, region)
                panel, domain = owned & a["panel"], owned & a["eligible"]
                counts = dict(panel=int(panel.sum()), clm_valid=int((panel & valid).sum()),
                              cloudy=int((panel & cloudy).sum()), eligible=int(domain.sum()), detections=0)
                tile["support"][phase] = counts
                if not domain.any():
                    continue
                pick = lock["selected"]
                if phase == "day":
                    light = None if pick["name"].startswith("thermal_") else channels.reflectance(scan, win)
                    score, active, optical = detect(a, light, detector)
                    counts["optical_support"] = int((domain & optical).sum()) if light is not None else None
                else:
                    score, active = thermal.detect(a, pick, weights)
                counts["detections"] = int((domain & active).sum())
                for row in positions(a, active & domain, score, win, scan.start.isoformat(), phase, pick):
                    r, c = row["row_2km"], row["col_2km"]
                    if (request.row <= r < request.row + request.height and
                            request.col <= c < request.col + request.width):
                        t = clocks[r-win.row]
                        row["line_utc"] = timestamp_text(t) if np.isfinite(t) else None
                        rows.append(row)

        try:
            report = replay_window(view, cloud, land, scan, win, callback=capture)
        except ValueError as error:
            if str(error) != "Navigation LUTs do not have a shared complete 2 x 2 footprint in this tile":
                raise
            tile["status"] = "outside_navigation_support"
            continue
        tile.update(status="ok", missing_history=[h["nominal_start"]
                    for h in report["read_scan_pairs"] if not h["history_ok"]])
    rows.sort(key=lambda r: (r["row_2km"], r["col_2km"]))
    return dict(scan_utc=scan.start.isoformat(), region=region, window=asdict(request), tiles=tiles,
                detections=rows, fine=scan.fine.name, coarse=scan.coarse.name, clm=mask.name)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("profile", "archive", "land-zip", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--night-profile", type=Path, help="Include native night detections in the same replay")
    cli.add_argument("--optical-comparator", action="store_true", help="Run the secondary daylight model")
    locations = cli.add_mutually_exclusive_group(required=True)
    locations.add_argument("--cloud-dir", type=Path)
    locations.add_argument("--drop", type=Path)
    cli.add_argument("--detect", type=parse_utc, required=True)
    cli.add_argument("--window", type=int, nargs=4, required=True)
    cli.add_argument("--region", choices=("north", "se_asia"))
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Use an unused output directory")
    lock, fitted = load_detector(args.profile)
    if args.optical_comparator:
        if not lock["optical_comparator"]:
            cli.error("This calibration did not identify an optical comparator")
        lock = dict(lock, selected=lock["optical_comparator"])
    archive, cloud_dir, target = observation_inputs(args.archive, args.cloud_dir, args.drop, args.detect)
    result = infer(archive, cloud_dir, args.land_zip, target, Window(*args.window),
                   (lock, fitted), args.region,
                   night_detector=thermal.load_detector(args.night_profile) if args.night_profile else None)
    records = result.pop("detections")
    result.update(day_profile=sha256(args.profile), day_method=lock["selected"]["name"],
                  optical_comparator=args.optical_comparator,
                  night_profile=sha256(args.night_profile) if args.night_profile else None, alerts=len(records),
                  support_scope="Per-tile counts cover the full core. Detections are cropped to the request.")
    args.output.mkdir(parents=True, exist_ok=False)
    if records:
        write_records(args.output / "candidates.csv", records)
    save(args.output / "summary.json", result)
    print(result["scan_utc"], len(records), "candidates")
