"""Prepare regional development samples and retain the reference support lost to clouds."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
from scipy.ndimage import binary_dilation

from module1.inland import inland_mask_from_land_zip
from module1.landcover import write_landcover
from module1.learn import predictors
from module1.negative_support import weather_fire_exclusion
from module1.observations import (Window, clm_scan_key, index_clm, index_scans, line_midpoints,
                                  nav_tile, read_line_midpoints, scan_line_time_span)
from module1.reference import load_points
from module1.rule import Thresholds, interior, parse_utc, reference_matches, replay, score_fields
from module1.supervised import encode_temporal_residuals
from module1.viirs_clear_support import sha256
from .regional_windows import region_mask


def clouds(mask, win):
    with h5py.File(mask) as h:
        classes, quality = (h[k][win.slices(2)] for k in ("CLM", "DQF"))
    reliable = (quality == 1) & (classes >= 0) & (classes <= 3)
    return tuple(np.repeat(np.repeat(a, 2, 0), 2, 1) for a in
                 (reliable, reliable & (classes <= 1), reliable & (classes == 3),
                  binary_dilation(~reliable | (classes != 3), structure=np.ones((3, 3)))))


def replay_window(archive, cloud_dir, land_zip, scan, win, viirs=(), callback=None):
    """No reference inputs required for detector inference."""
    _, coords = nav_tile(archive, scan, win, 1)
    land = inland_mask_from_land_zip(land_zip, coords, margin_cells=2)
    with TemporaryDirectory(prefix="fy4b-region-") as scratch:
        path = Path(scratch)
        write_landcover(path / "land.npy", win, land)
        return replay(archive, path / "replay", win, scan.start, scan.start + timedelta(minutes=1),
                      point_paths=list(viirs), confidence="nominal-high", diagnostic=False, offline_clm=True,
                      landcover=path / "land.npy", cloud_dir=cloud_dir, history_days=10,
                      include_temporal_residuals=True,
                      score_observer=lambda decisions, refs: callback(decisions[0], refs, coords, land))


def fields_for_prediction(decision, coords, land, clear, edge, phase, region):
    f = decision.features
    core = interior(land.shape)
    panel = core & land & ((f.sza < 90) == (phase == "day")) & (f.vza < Thresholds().vza_limit)
    if region:
        panel &= region_mask(coords[..., 0], coords[..., 1], region)
    domain = panel & f.eligible
    if np.any(domain & ~clear):
        raise ValueError("Inconsistent CLM domain")
    fine, coarse = predictors(decision)
    temporal = (encode_temporal_residuals(decision.temporal_residuals)
                if decision.temporal_residuals is not None else np.zeros((8, *domain.shape), dtype="f4"))
    physical = score_fields(decision, Thresholds())
    return {"fine": fine, "coarse": coarse, "temporal": temporal, "eligible": domain,
            "panel": panel, "edge": edge, "hot": physical["rule_margin"], "peak": physical["compact_peak"],
            "spatial": physical["spatial"], "lat": coords[..., 0].astype("f4"),
            "lon": coords[..., 1].astype("f4"), "vza": f.vza.astype("f4")}


def checked_inputs(args):
    reg = json.loads(args.registration.read_bytes())
    plan = json.loads(args.regions.read_bytes())
    if (plan["registry_sha256"] != sha256(args.registration)
            or plan["viirs"] != reg["source_point_tables_sha256"]
            or any(sha256(Path(p)) != digest for p, digest in plan["viirs"].items())
            or sha256(args.modis_zip) != reg["land_and_catalog_preflight"]["modis_sha256"]
            or sha256(args.land_zip) != reg["land_and_catalog_preflight"]["land_sha256"]):
        raise ValueError("Reference inputs do not match the registered sources")
    return plan, [Path(p) for p in plan["viirs"]], index_scans(args.archive), index_clm(args.cloud_dir)


def sample(case, args, viirs, scans, masks):
    win = Window(**case["window"])
    start = parse_utc(case["scan_utc"])
    scan, = [s for s in scans if s.start == start and s.fine.name == case["fine"]]
    mask = masks[clm_scan_key(scan)]
    if scan.coarse.name != case["coarse"] or mask.name != case["clm"]:
        raise ValueError("Mismatched L1/CLM triplet")
    valid, cloudy, clear, edge = clouds(mask, win)
    arrays = {}

    def capture(d, refs, coords, land):
        arrays.update(fields_for_prediction(d, coords, land, clear, edge, case["phase"], case["region"]))
        domain, panel = arrays["eligible"], arrays["panel"]
        tile = d.features.data
        span = scan_line_time_span([tile])
        if span is None:
            raise ValueError(f"Invalid scan clock {start}")
        clocks = line_midpoints(tile.row_start, tile.row_end)
        adjacent = {s.start: read_line_midpoints(s, win) for s in scans
                    if s.start != start and s.subpoint == scan.subpoint
                    and s.start <= span[1] + timedelta(seconds=450)
                    and s.nominal_end >= span[0] - timedelta(seconds=450)}

        def matched(paths):
            points = load_points(paths, win, scan.subpoint, *span, "high", 0)
            return reference_matches(points, [d], interior(domain.shape), win, adjacent)

        def cells(rows):
            a = np.zeros_like(domain)
            for rec in rows:
                a[rec["row_2km"]-win.row, rec["col_2km"]-win.col] = True
            return a & panel

        broad = cells(refs)
        fire = load_points([*viirs, args.modis_zip], win, scan.subpoint, *span, "all", None)
        bg = domain & ~weather_fire_exclusion(fire, clocks, domain.shape)
        if np.any(bg & broad):
            raise ValueError("Reference cells in the operational background")
        arrays.update(positive=broad & domain, background=bg, catalog=broad, high=cells(matched(viirs)) & domain,
                      modis=cells(matched([args.modis_zip])) & domain, cloudy=cloudy, clear=clear, valid=valid,
                      weak=cells(r for r in refs if r["same_platform_minute_frp_group"] == "<10") & domain,
                      close_time=cells(r for r in refs if abs(r["agri_line_offset_s"]) <= 300) & domain)

    report = replay_window(args.archive, args.cloud_dir, args.land_zip, scan, win, viirs, capture)
    panel = arrays["panel"]
    denom = int((panel & valid).sum())
    status = dict(case, cloud_fraction=float((panel & cloudy).sum()) / denom if denom else None,
                  catalog_cloud=int((arrays["catalog"] & cloudy).sum()),
                  counts={k: int(arrays[k].sum()) for k in ("panel", "catalog", "eligible", "positive",
                                                           "background", "high", "modis", "weak", "close_time")},
                  missing_history=[r["nominal_start"] for r in report["read_scan_pairs"] if not r["history_ok"]],
                  clm_sha256=sha256(mask))
    return status, arrays


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "cloud-dir", "land-zip", "modis-zip", "registration", "regions", "output"):
        cli.add_argument("--"+name, type=Path, required=True)
    cli.add_argument("--workers", type=int, choices=(1, 2), default=1)
    args = cli.parse_args()
    plan, viirs, scans, masks = checked_inputs(args)
    cases = [c for c in plan["windows"] if c["cohort"] in ("calibration", "development")]
    if not cases or any(not "2026-03-01" <= c["scan_utc"][:10] <= "2026-03-25" for c in cases):
        cli.error("Only unsealed development windows are accepted")
    args.output.mkdir(parents=True, exist_ok=True)
    code_hash = sha256(Path(__file__))
    digest = sha256(args.regions)

    def extract(case):
        filename = parse_utc(case["scan_utc"]).strftime("%Y%m%d_%H%M")
        path = args.output / (filename + ".npz")
        receipt = path.with_suffix(".json")
        if receipt.exists():
            meta = json.loads(receipt.read_bytes())
            if meta["plan"] != digest or meta["code"] != code_hash or meta["sha256"] != sha256(path):
                raise ValueError(f"Incompatible cached sample: {path}")
            return
        info, values = sample(case, args, viirs, scans, masks)
        with path.open("xb") as stream:
            np.savez_compressed(stream, **values)
        with receipt.open("x", encoding="utf8") as stream:
            json.dump(dict(info, plan=digest, code=code_hash, sha256=sha256(path)), stream, indent=2)
        print(filename, case["region"], info["cloud_fraction"], info["counts"], flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(extract, cases))


if __name__ == "__main__":
    main()
