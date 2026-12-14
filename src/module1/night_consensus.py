"""Rank native nighttime heat anomalies without a fire catalog or an image quota."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.ndimage import maximum_filter, uniform_filter

from . import thermal_context
from .context_detector import local_anomaly, positions
from .core_inference import core_tiles, observation_inputs
from .input_inventory import thermal_window_quality
from .native_validation import save
from .observations import Window, clm_scan_key, index_clm, line_midpoints
from .rule import parent_to_child, parse_utc, timestamp_text, write_records
from .viirs_clear_support import sha256
from module2.regional_samples import clouds, fields_for_prediction, replay_window


FEATURES = (*thermal_context.FEATURES, "peak", "ring_z", "btd", "btd_parent", "spatial_mad",
            "time_count", "recent_peak", "above_neighbor", "hot_fraction", "clear_fraction",
            "warm_persistence", "spectral_minus_temporal", "edge", "oblique", "context_missing")


def features(a):
    """Continuous local evidence. Neither coordinates nor date identify a fire scene."""
    fine, coarse, temporal = (a[k] for k in ("fine", "coarse", "temporal"))
    clear = fine[11] > 0
    if np.any(a["eligible"] & ~(clear & parent_to_child(coarse[3] > 0))):
        raise ValueError("Observable pixel lacks clear parent or radiometry")
    heat = fine[0] * 20 + 295
    longwave = parent_to_child(coarse[0] * 20 + 285)
    btd = heat - longwave
    peak = a["physical"] if "physical" in a else a["peak"]
    history, observed = np.split(temporal, 2)
    history = np.where(observed > 0, history, 0.)
    context = thermal_context.evidence(fine, coarse, np.concatenate((history, observed)))
    z = np.nan_to_num(local_anomaly(fine), nan=0.)
    recent = (history * 4.).max(axis=0)
    rise = np.maximum(fine[4] * 3, fine[5] * 1.95)
    # Leave the center out of the neighborhood maximum. Do not propagate heat across cloud.
    ring = np.ones((3, 3), bool)
    ring[1, 1] = False
    nearby = maximum_filter(np.where(clear, z, 0.), footprint=ring, mode="constant")
    hot = clear & (z > 1.5) & (btd > 2)
    density = uniform_filter(hot.astype("f4"), size=5, mode="constant")
    coverage = uniform_filter(clear.astype("f4"), size=5, mode="constant")
    support = np.minimum(z, recent)
    spectral = parent_to_child(coarse[2]) * 3.
    prior = np.where(fine[12] > 0, fine[3] * 2, 0.)
    fields = (peak, z, btd / 2., parent_to_child(coarse[1]) * 6, fine[2] * 2,
              observed.sum(0), recent, z - nearby, density * 10, coverage, support,
              spectral - prior, a["edge"], np.clip((fine[9] * 80 - 45) / 30, 0., 1.),
              ~np.isfinite(a["spatial"]))
    x = np.concatenate((context, np.stack(fields, axis=-1)), axis=-1)
    x = np.clip(x, -8, 14).astype("f4")
    if x.shape[-1] != len(FEATURES) or not np.isfinite(x[a["eligible"]]).all():
        raise ValueError("Invalid nighttime evidence on observable pixels")
    # Transparent comparator. Look for a thermal peak with independent temporal or color support.
    corroboration = np.maximum.reduce((rise, recent, spectral, prior))
    physical = (.6 * z + .4 * np.clip(peak, -4, 8) + .4 * np.clip(corroboration, -2, 5)
                + .2 * np.clip(btd, -2, 8) - .75 * (a["edge"] & (corroboration < 1)))
    return x, physical


def score_maps(x, physical, domain, models):
    """Keep the signed score continuous for equal-alert comparisons."""
    scores = {"thermal": np.where(domain, physical, -np.inf)}
    for name, model in models.items():
        odds = np.full_like(physical, -np.inf, dtype="f8")
        if domain.any():
            odds[domain] = model.decision_function(x[domain])
        scores[name] = odds
        # A bounded correction cannot reverse arbitrarily strong physical evidence.
        scores[name + "_hybrid"] = scores["thermal"] + 2 * np.tanh(odds / 3)
        if name == "boosted":
            for key, field in (("thermal", physical), ("ring_z", x[..., FEATURES.index("ring_z")]),
                               ("peak", x[..., FEATURES.index("peak")])):
                # Limit the leverage of one physical measurement on the learned ranking.
                for gain in (.05, .1, .2, .35, .5, 1.):
                    scores[f"boosted_{key}_{gain:g}"] = odds + gain * np.clip(field, -4, 25)
    return scores


def alerts(score, cutoff, domain):
    if not np.isfinite(cutoff) or domain.dtype != np.bool_ or score.shape != domain.shape:
        raise ValueError("Expected an aligned boolean support and a finite threshold")
    return domain & np.isfinite(score) & (score > cutoff)


def detect(a, pick, models):
    score = score_maps(*features(a), a["eligible"], models)[pick["name"]]
    return score, alerts(score, pick["cutoff"], a["eligible"])


def load_detector(path):
    """Load the locally fitted weights only after validating the registered bytes."""
    from .local_calibration import source_hashes
    lock = json.loads(path.read_bytes())
    if (lock["sources"] != source_hashes() or lock["detector"] != sha256(Path(__file__))
            or lock["features"] != list(FEATURES)):
        raise ValueError("Night detector dependencies disagree with the lock")
    weights = path.parent / "data" / "night.joblib"
    if sha256(weights) != lock["weights_sha256"]:
        raise ValueError("Night weights changed")
    return lock, joblib.load(weights)


def infer(view, cloud, land, scan, request, detector, region=None):
    """Run only the night panel, using the same full-disk core origins as the day detector."""
    if region not in (None, "north", "se_asia"):
        raise ValueError("Invalid inference region")
    lock, models = detector
    pick = lock["selected"]
    if lock["land"] != sha256(land):
        raise ValueError("Land mask differs from calibration")
    mask = index_clm(cloud).get(clm_scan_key(scan))
    if mask is None:
        raise ValueError("Missing official CLM")
    rows, tiles = [], []
    for core, win in core_tiles(request):
        qc = thermal_window_quality(scan, win)
        tile = dict(core=asdict(core), window=asdict(win), quality=qc)
        tiles.append(tile)
        if qc["zero_dn_window"]:
            tile["status"] = "unusable_joint_zero"
            continue
        valid, cloudy, clear, edge = clouds(mask, win)
        if valid.shape != (win.height, win.width):
            raise ValueError("Incomplete official CLM window")

        def capture(decision, _refs, coords, inland):
            raw = decision.features.data
            if raw.scan != scan:
                raise ValueError("Unexpected target scan")
            a = fields_for_prediction(decision, coords, inland, clear, edge, "night", region)
            score, active = detect(a, pick, models)
            y, x = core.row-win.row, core.col-win.col
            owned = np.zeros_like(valid)
            owned[y:y+core.height, x:x+core.width] = True
            panel = owned & a["panel"]
            tile.update(panel=int(panel.sum()), clm_valid=int((panel & valid).sum()),
                        cloudy=int((panel & cloudy).sum()), eligible=int((owned & a["eligible"]).sum()),
                        detections=int((owned & active).sum()))
            clocks = line_midpoints(raw.row_start, raw.row_end)
            for row in positions(a, active & owned, score, win, scan.start.isoformat(), "night", pick):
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
    locations = cli.add_mutually_exclusive_group(required=True)
    locations.add_argument("--cloud-dir", type=Path)
    locations.add_argument("--drop", type=Path)
    cli.add_argument("--detect", type=parse_utc, required=True)
    cli.add_argument("--window", type=int, nargs=4, required=True)
    cli.add_argument("--region", choices=("north", "se_asia"))
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Use an unused output directory")
    archive, cloud_dir, target = observation_inputs(args.archive, args.cloud_dir, args.drop, args.detect)
    result = infer(archive, cloud_dir, args.land_zip, target, Window(*args.window),
                   load_detector(args.profile), args.region)
    records = result.pop("detections")
    result.update(profile_sha256=sha256(args.profile), alerts=len(records),
                  support_scope="Night only. Per-tile counts cover each full owned core.")
    args.output.mkdir(parents=True, exist_ok=False)
    if records:
        write_records(args.output / "candidates.csv", records)
    save(args.output / "summary.json", result)
    print(result["scan_utc"], len(records), "night candidates")
