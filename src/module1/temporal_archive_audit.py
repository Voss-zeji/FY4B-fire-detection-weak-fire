"""Compare causal C07 evidence on registered night panels and audit lag-value sensitivity."""

from __future__ import annotations

import argparse
from datetime import timedelta
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.ndimage import maximum_filter

from .compare import budget_threshold, one_cell_hits
from .inland import inland_mask_from_land_zip
from .negative_support import weather_fire_exclusion
from .observations import RegionalDNCache, Window, index_scans, line_midpoints, nav_tile
from .radiance_evidence import radiance_evidence
from .reference import load_points, nominal_cell_area_km2
from .rule import Decision, Thresholds, interior, parse_utc, read_diurnal_profile, replay, score_fields
from .sequence import coherent_radiance_fields, eligible_prior, sequence_fields
from .viirs_clear_support import sha256


METHODS = ("diurnal_peak","radiance_point","radiance_adaptive","short_accumulation","coherent_3","coherent_5")


def footprint_metrics(decisions: list[Decision], refs: list[dict], targets: set, window: Window) -> list[dict]:
    frames = {d.features.data.scan.start.isoformat():d
              for d in decisions if d.features.data.scan.start in targets}
    records = []
    for stamp, d in frames.items():
        f = d.features
        matched = [r for r in refs if r["scan_utc"]==stamp and r["eligible"]
                   and f.sza[int(r["row_2km"])-window.row,int(r["col_2km"])-window.col]>=90]
        if not matched:
            continue
        row = np.array([int(r["row_2km"]) for r in matched])
        col = np.array([int(r["col_2km"]) for r in matched])
        areas = nominal_cell_area_km2(row,col,f.data.scan.subpoint)
        if not np.isfinite(areas).all() or not (areas>0).all():
            raise ValueError(f"Cannot determine nominal ground area for a registered reference at {stamp}")
        ys, xs = row-window.row,col-window.col
        valid = f.eligible & interior(d.space.shape) & np.isfinite(d.space)
        spatial = np.where(valid,d.space,-np.inf)
        nearest = maximum_filter(spatial,size=3,mode="constant",cval=-np.inf)
        for k,record in enumerate(matched):
            y,x = ys[k],xs[k]
            power = record["same_platform_minute_frp_mw"]
            frp = float(power) if power!="" else None
            records.append({"scan_utc":stamp,"row":int(row[k]),"col":int(col[k]),"subpoint":f.data.scan.subpoint,
                            "vza_deg":float(f.vza[y,x]),"area_km2":float(areas[k]),
                            "frp_same_platform_minute_mw":frp,
                            "frp_mw_per_nominal_km2":frp/float(areas[k]) if frp is not None else None,
                            "reference_line_offset_s":float(record["agri_line_offset_s"]),
                            "c07_center_excess_k":float(spatial[y,x]) if np.isfinite(spatial[y,x]) else None,
                            "c07_within_one_cell_max_excess_k":float(nearest[y,x]) if np.isfinite(nearest[y,x]) else None})
    return records


def panel_metrics(decisions: list[Decision], refs: list[dict], targets: set,
                  window: Window, land: np.ndarray, fire_paths: list[Path], peak: float) -> list[dict]:
    scores = [score_fields(d,Thresholds()) for d in decisions]
    radiance_evidence(decisions,scores)
    sequence_fields(decisions,scores)
    coherent_radiance_fields(decisions,scores)
    stamps = {d.features.data.scan.start:i for i,d in enumerate(decisions)}
    stage = []
    for t in sorted(targets):
        i = stamps[t]
        d, fields = decisions[i], scores[i]
        f = d.features
        actual = line_midpoints(f.data.row_start,f.data.row_end)
        points = load_points(fire_paths,window,f.data.scan.subpoint,t,t+timedelta(minutes=15),"all",None)
        known = weather_fire_exclusion(points,actual,d.space.shape)
        support = f.eligible & interior(d.space.shape) & (f.sza>=90)
        background = support & land & ~known
        observed = np.zeros_like(support)
        for r in refs:
            if r["scan_utc"]==t.isoformat():
                observed[int(r["row_2km"])-window.row,int(r["col_2km"])-window.col] = True
        observed &= support
        controls = {"locked_peak_budget": int((support & (fields["diurnal_peak"]>peak)).sum()),
                    "1300_per_million": int(support.sum()*1300/1_000_000)}
        options = {}
        for label,limit in controls.items():
            options[label] = {}
            for method in METHODS:
                score = fields[method]
                threshold = (peak if method=="diurnal_peak" and label=="locked_peak_budget" else
                             budget_threshold(score[support],limit)
                             if limit and np.isfinite(score[support]).any() else np.inf)
                selected = support & (score>threshold)
                options[label][method] = {"alerts":int(selected.sum()),
                                          "background_alerts":int((selected & background).sum()),
                                          "exact":int((selected & observed).sum()),
                                          "near":one_cell_hits(np.argwhere(observed),np.argwhere(selected))}

        prior_thermal = []
        for minutes in (0,15,30,45,60):
            j = stamps.get(t-timedelta(minutes=minutes))
            if j is None or (minutes and not eligible_prior(decisions[j],d,minutes)):
                continue
            past = decisions[j]
            spatial = past.space.copy()
            shape = spatial.shape
            valid = past.features.eligible & interior(shape) & (past.features.sza>=90) & np.isfinite(spatial)
            if minutes:
                row_end = past.features.data.row_end
                valid &= (np.isfinite(row_end) & (row_end < f.data.row_start))[:,None]
            spatial = np.where(valid,spatial,-np.inf)
            values = spatial[observed]
            nearby = maximum_filter(spatial,size=3,mode="constant",cval=-np.inf)[observed]
            prior_thermal.append({"minutes_before_matched_frame":minutes,
                                  "reference_cells_with_finite_c07_anomaly":int(np.isfinite(values).sum()),
                                  "exact_c07_anomaly_at_least_2k":int((values>=2).sum()),
                                  "neighborhood_c07_anomaly_at_least_2k":int((nearby>=2).sum()),
                                  "exact_c07_anomaly_median_k":float(np.median(values[np.isfinite(values)]))
                                  if np.isfinite(values).any() else None})
        stage.append({"scan_utc":t.isoformat(),"reference_cells":int(observed.sum()),
                      "eligible_cells":int(support.sum()),"weather_background_cells":int(background.sum()),
                      "potential_thermal_evidence":prior_thermal,
                      "budgets":controls,"methods_by_budget":options})
    return stage


def retain_lags(sequence, steps):
    """Suppress earlier values but preserve flags and the current observation."""
    if sequence.shape[:2] != (5, 2) or steps not in range(5):
        raise ValueError("Expected five time steps and 0 to 4 retained lags")
    result = sequence.copy()
    result[:4-steps, 0] = 0
    return result


def lag_values(root):
    """Fixed weights, actual availability, unchanged masks and two distinct workload controls."""
    from collections import defaultdict
    import torch
    from . import operating_audit as audit, spatiotemporal as network, temporal_inference
    from .daylight_calibration import codes
    from module2 import night_benchmark as night, paired_metrics as metrics, ranking_replay as frozen

    torch.set_num_threads(1)
    _, _, models, _, prior, digest = temporal_inference.load(root, "spatiotemporal")
    previous = root / "native/spatiotemporal_equal.json"
    reference = frozen.read(previous)
    if reference["lock"] != digest:
        raise ValueError("Spatiotemporal audit mismatch")
    views, hashes = defaultdict(list), {}
    names = tuple(f"minutes_{15*i}" for i in range(5))
    net = None
    for key, c, path, checkpoint in frozen.checkpoints(root):
        if c["phase"] != "night":
            continue
        a = frozen.verified(path, checkpoint)
        hashes[path.name] = sha256(path)
        if c["common"]["alarms"]["fhs"] and reference["cache"][path.name] != hashes[path.name]:
            raise ValueError("Changed input for a positive-budget window")
        image, seq = network.signals({k: a[k] for k in network.temporal.FIELDS}, "night")
        if net is None:
            net = network.HeatMap(image.shape[0])
            net.load_state_dict({k: torch.from_numpy(v) for k, v in models["night"]["series"].items()})
            net.eval()
        maps = {}
        with torch.inference_mode():
            for i, name in enumerate(names):
                inputs = torch.from_numpy(retain_lags(seq, i))
                score = net(torch.from_numpy(image), inputs, "series").numpy()
                maps[name] = np.where(a["eligible"], score, -np.inf)
        domain = a["eligible"] & a["owned"]
        anchor = a["frozen_score"]
        release = domain & (anchor > prior[0]["selected"]["cutoff"])
        enhanced = {name: anchor + np.clip(np.where(domain, value, 0.) -
                                          np.where(domain, maps[names[0]], 0.), -2, 2)
                    for name, value in maps.items()}
        for kind, scores in (("series", maps), ("increment", enhanced)):
            views[key, kind, "common"].append(audit.ranking_case(c, a, scores, names))
            flags = {k: metrics.equal_alerts(score, release, domain) for k, score in scores.items()}
            if any(v is None or v.sum() != release.sum() for v in flags.values()):
                raise ValueError("Different release budget")
            part = dict(methods=metrics.measure(flags, a, domain), positives=c["native"]["positives"],
                        alarms={k: codes(v, c["window"]) for k, v in flags.items()})
            views[key, kind, "native"].append(dict(scan_utc=c["scan_utc"], phase="night",
                                                    region=c["region"], native=part))
    result = defaultdict(dict)
    for (key, kind, domain), cases in views.items():
        records = night.combine(cases, domain)
        summary = metrics.summarize(records, candidate=names[-1], baseline=names[0])
        rows = summary["methods"]
        if len({v["alerts"] for v in rows.values()}) != 1:
            raise ValueError("Unequal counts in lag comparison")
        if domain == "common":
            old = reference["panels"][key]["methods"]
            start = "mask_only" if kind == "series" else "anchor"
            if rows[names[0]] != old[start] or rows[names[-1]] != old[kind]:
                raise ValueError("Endpoint predictions differ from the frozen comparison")
        result[key][kind+"_"+domain] = dict(methods=rows, minutes_60_vs_0=summary["paired_differences"][names[0]])
        print(key, kind, domain, [(v["exact"], v["weak_exact"], v["one_cell"]) for v in
                                  (rows[name] for name in names)], flush=True)
    return dict(independent=False, lock=digest, parent=sha256(previous), cache=hashes, panels=dict(result),
                source=sha256(Path(__file__)), budgets=dict(common="FHS K per core", native="default K per core"),
                scope="The mask and current frame stay fixed. Increment retains the original detector, which "
                      "already uses time. Zeroed lags test their added numerical evidence, not data availability.")


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--lag-values", type=Path, metavar="MODULE1_ROOT")
    cli.add_argument("--archive",type=Path)
    cli.add_argument("--registration",type=Path)
    cli.add_argument("--profile",type=Path)
    cli.add_argument("--points",type=Path,nargs="+")
    cli.add_argument("--modis",type=Path)
    cli.add_argument("--land-zip",type=Path)
    cli.add_argument("--area",choices=("india","australia"))
    cli.add_argument("--footprints",action="store_true",help="Audit nominal ground size and instantaneous contrast")
    cli.add_argument("--output",type=Path,required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Use a new result path")
    if args.lag_values:
        if any((args.archive, args.registration, args.profile, args.points, args.area, args.footprints,
                args.modis, args.land_zip)):
            cli.error("Use --lag-values with --output alone")
        from .native_validation import save
        save(args.output, lag_values(args.lag_values))
        return
    if not all((args.archive, args.registration, args.profile, args.points, args.area)):
        cli.error("Archive replay requires --archive --registration --profile --points --area")
    if not args.footprints and (args.modis is None or args.land_zip is None):
        cli.error("Temporal alert comparisons require the MODIS archive and land boundary")
    locs = json.loads(args.registration.read_bytes())
    cases = [r for r in locs["tiles"] if r["region"].startswith(args.area)]
    if len(cases) != (5 if args.area=="australia" else 1):
        cli.error("Unexpected panel registration")
    scans = index_scans(args.archive)
    (_,peak), profile_sha = read_diurnal_profile(args.profile)
    rows = []
    with TemporaryDirectory(prefix="fy4b-temporal-night-") as scratch:
        caches = {}
        for i,case in enumerate(cases):
            start,end = parse_utc(case["start_utc"]),parse_utc(case["stop_utc"])
            if not "2026-03-23" <= start.date().isoformat() <= "2026-03-25" or end.date() != start.date():
                raise ValueError("Registered targets must stay in non-sealed March 23–25 night trials")
            w = Window(**case["window"])
            targets = [s for s in scans if start<=s.start<end]
            _, coord = nav_tile(args.archive,targets[0],w,1)
            land = None if args.footprints else inland_mask_from_land_zip(args.land_zip,coord,margin_cells=2)
            record = {"region":case["region"],"window":vars(w)}
            target_set = {s.start for s in targets}

            def capture(ds: list[Decision], refs: list[dict]) -> None:
                if args.footprints:
                    record["footprint_references"] = footprint_metrics(ds,refs,target_set,w)
                else:
                    record["frames"] = panel_metrics(ds,refs,target_set,w,land,[*args.points,args.modis],peak)

            if w not in caches:
                caches[w] = RegionalDNCache(w,160*1024**2)
            warmup = 0 if args.footprints else 60
            run = replay(args.archive,Path(scratch)/str(i),w,start-timedelta(minutes=warmup),end,
                         point_paths=args.points,confidence="nominal-high",diagnostic=True,landcover=None,cloud_dir=None,
                         history_days=10,score_observer=capture,raw_cache=caches[w])
            expected = case["peak"]["n"]
            actual = (len(record["footprint_references"]) if args.footprints else
                      sum(r["reference_cells"] for r in record["frames"]))
            if actual != expected:
                raise ValueError(f"Original reference denominator changed: {expected} versus {actual} for {start}")
            record["sources"] = run["source_sha256"]
            rows.append(record)
            print(args.area,start.isoformat(),"validated references",actual,flush=True)
    report = {"scope":"Previously registered FY4B L1 panels before sealed dates; C13 weather proxy",
              "area":args.area,"registration_sha256":sha256(args.registration),"profile_sha256":profile_sha,
              "modis_sha256":sha256(args.modis) if args.modis is not None else None,
              "land_sha256":sha256(args.land_zip) if args.land_zip is not None else None,
              "entry_sha256":sha256(Path(__file__)),
              "temporal_source_sha256":sha256(Path(__file__).with_name("sequence.py")),
              "reference_files":[str(path) for path in args.points],"scenes":rows}
    with args.output.open("x",encoding="utf-8") as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
        stream.write("\n")


if __name__=="__main__":
    main()
