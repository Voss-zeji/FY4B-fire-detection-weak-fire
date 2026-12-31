"""Run a locked temporal research candidate on AGRI and CLM without a reference or alert quota."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import joblib
import numpy as np
import torch

from . import __main__ as native, daylight, night_consensus, spatiotemporal, temporal_detection
from .context_detector import positions
from .core_inference import core_tiles, observation_inputs
from .input_inventory import thermal_window_quality
from .native_validation import save
from .observations import Window, clm_scan_key, index_clm, line_midpoints
from .rule import parse_utc, timestamp_text, write_records
from .viirs_clear_support import sha256
from module2.daylight_channels import reflectance
from module2.paired_metrics import equal_alerts
from module2.regional_samples import clouds, fields_for_prediction, replay_window
from module2.seasonal_benchmark import catalog_mask


def load(root, experiment):
    if experiment == "shortlist":
        from . import shortlist
        return shortlist.load(root)
    if experiment == "reliability":
        from . import consensus, reliability
        engine, base, models, day, night, parent = consensus.load(root)
        curves, digest = reliability.load(root, parent)
        return engine, dict(base, reliability=curves), models, day, night, digest
    if experiment == "consensus":
        from . import consensus
        return consensus.load(root)
    if experiment == "response":
        from . import response_filter

        engine, base, models, day, night, parent = load(root, "spatiotemporal")
        lock = root / "native/response_lock.json"
        policy = json.loads(lock.read_bytes())
        if (policy["source"] != sha256(Path(response_filter.__file__)) or policy["parent"] != parent
                or policy["inputs"] != sha256(Path(temporal_detection.__file__))
                or policy["night_training"] != night[0]["primary_profile_sha256"]):
            raise ValueError("Different matched response fit")
        return engine, dict(base, response=policy), models, day, night, sha256(lock)
    engine = {"temporal": temporal_detection, "spatiotemporal": spatiotemporal}[experiment]
    lock = root / "native" / (experiment + "_lock.json")
    weights = root / "native/data" / (experiment + ".joblib")
    policy = json.loads(lock.read_bytes())
    day, night, hashes = native.load_profiles(root)
    if (sha256(weights) != policy["weights"] or policy["source"] != sha256(Path(engine.__file__))
            or hashes != policy["release"] or policy["night_training"] != night[0]["primary_profile_sha256"]
            or (engine is spatiotemporal and policy["temporal"] != sha256(Path(temporal_detection.__file__)))):
        raise ValueError("Research detector dependencies differ from the registered fit")
    return engine, policy, joblib.load(weights), day, night, sha256(lock)


def released_mask(a, valid, original, phase, profile):
    """Reproduce the reference detector's core workload using only native measurements."""
    alarms = valid & (original > profile["selected"]["cutoff"])
    if phase == "day":
        physical = valid & (a["hot"] > profile["baseline"]["cutoff"])
        if native.dense_scene(set(np.flatnonzero(physical)), set(np.flatnonzero(alarms))):
            alarms |= physical
    return alarms


def multiday_background(scan, window, scenes=None):
    """Rebuild label-free Stage 1 fields on demand. An empty archive yields zero counts."""
    from module3 import multiday
    multiday.check_time(scan.start)
    if scenes is None:
        scenes = multiday.index()[0]
    return multiday.single_scene(scan, window, scenes)


def infer(view, cloud, scan, request, detector, land, region=None, countries=None, *, workload="fixed",
          response_mode=None, component=None, enhancement=None, task=None, grid=None, dense_detector=None,
          multiday_scenes=None):
    if workload not in ("fixed", "released"):
        raise ValueError("Unknown alert workload")
    engine, policy, models, day, night, digest = detector
    if grid is not None and ("shortlist" not in policy or grid.window!=request):
        raise ValueError("Final product requires the registered native grid and shortlist")
    if dense_detector is not None and (grid is None or task is not None or enhancement is not None):
        raise ValueError("Full-grid detection requires the native product without other optional arms")
    dense_threshold = dense_detector is not None and dense_detector.threshold
    if task and (enhancement or "shortlist" not in policy or digest!=task.base["native_sha256"]):
        raise ValueError("Task routing requires a registered native shortlist")
    if enhancement:
        from module3 import fusion, parent
        arm, reconstruct, lock, sr_digest = enhancement
        if ("shortlist" not in policy or arm not in fusion.ARMS+parent.ARMS or lock["native_sha256"] != digest):
            raise ValueError("Super-resolution requires the registered shortlist")
    if "shortlist" in policy and (workload != "released" or component is not None):
        raise ValueError("Shortlist ranking requires the released workload and its locked selector")
    if "response" in policy and workload != "released":
        raise ValueError("Response ranking requires the released workload")
    if "reliability" in policy and (workload != "released" or component not in (None, "calibrated", "prefer_weak")):
        raise ValueError("Reliability ranking requires the released workload and a reliability component")
    if response_mode is not None and ("response" not in policy or response_mode not in ("joint", "current")):
        raise ValueError("Unknown or incompatible response mode")
    if component is not None and "reliability" not in policy and (
            "components" not in policy or component not in ("trimmed","median","joint","current")):
        raise ValueError("Unknown or incompatible consensus component")
    if sha256(land) != day[0]["land"]:
        raise ValueError("Different land archive")
    clm = index_clm(cloud).get(clm_scan_key(scan))
    if clm is None:
        raise ValueError("Missing target CLM")
    stamp = scan.start.isoformat()
    rows, receipts = [], []
    for core, win in core_tiles(request):
        quality = thermal_window_quality(scan, win)
        tile = dict(core=asdict(core), window=asdict(win), quality=quality, support={})
        receipts.append(tile)
        if quality["zero_dn_window"]:
            tile["status"] = "unusable_joint_zero"
            continue
        _, _, clear, edge = clouds(clm, win)
        if clear.shape != (win.height, win.width):
            raise ValueError("Incomplete cloud mask")
        y, x = core.row-win.row, core.col-win.col
        owned = np.zeros_like(clear)
        owned[y:y+core.height, x:x+core.width] = True

        prior = {}
        if multiday_scenes is not None:
            prior, days = multiday_background(scan, win, multiday_scenes)
            tile["multiday"] = dict(sources=days, supported=int((prior["md_count"] > 0).sum()))

        def capture(decision, _refs, coords, inland):
            raw = decision.features.data
            if raw.scan != scan:
                raise ValueError("Wrong target scan")
            clock = line_midpoints(raw.row_start, raw.row_end)
            for phase, definition in policy["phases"].items():
                a = fields_for_prediction(decision, coords, inland, clear, edge, phase, region)
                a.update(prior)
                valid = owned & a["eligible"]
                if countries:
                    valid &= catalog_mask(a, countries)
                method = definition["selected"] if "reliability" in policy else component or definition["selected"]
                spec = dict(name=method, cutoff=definition["cutoff"][method])
                if "shortlist" in policy:
                    spec["name"] = "shortlist_" + policy["shortlist"][phase]["selected"]
                if enhancement:
                    spec["name"] = "module3_" + arm
                if task:
                    spec["name"] = "module3_" + task.mode
                if dense_detector is not None:
                    spec["name"] = "module3_" + getattr(dense_detector,"family","dense") + "_" + dense_detector.mode
                if "reliability" in policy:
                    spec["name"] = component or "calibrated"
                if "response" in policy:
                    response = policy["response"]["phases"][phase]
                    which = response_mode or response["selected"]
                    spec["name"] = "response_" + which
                stats = dict(eligible=int(valid.sum()), detections=0, name=spec["name"])
                if workload == "fixed":
                    stats["cutoff"] = spec["cutoff"]
                tile["support"][phase] = stats
                if not valid.any():
                    continue
                if phase == "day":
                    a["reflectance"] = reflectance(scan, win)
                    frozen = daylight.detect(a, a["reflectance"], day)[0]
                else:
                    frozen = night_consensus.detect(a, night[0]["selected"], night[1])[0]
                maps = engine.scores(a, phase, frozen, models)
                scores = maps[method]
                if "reliability" in policy:
                    from .reliability import apply as apply_curves
                    scores = apply_curves(maps, a["eligible"], policy["reliability"][phase])[spec["name"]]
                if "response" in policy:
                    from .response_filter import scores as filter_maps
                    scores = filter_maps(a, maps["anchor"], scores, response)[which]
                if workload == "released":
                    earlier = released_mask(a, valid, frozen, phase, day[0] if phase == "day" else night[0])
                    k = int(earlier.sum())
                    if dense_detector is not None:
                        extra = {"window":win} if getattr(dense_detector,"family",None)=="coverage" else {}
                        if dense_detector.mode=="subpixel":
                            extra["scenes"] = multiday_scenes
                        active,scores,reference = dense_detector.select(raw,a,maps,valid,k,phase,stats,**extra)
                    elif task:
                        active,scores,offsets = task.select(raw,a,maps,valid,k,phase,win,stats)
                    elif enhancement:
                        planes = reconstruct(raw.c07_coarse,raw.c13)
                        evidence, support = fusion.evidence(raw.c07.temperature,raw.c13.temperature,
                                                            a["eligible"],a["temporal"],planes)
                        budget = fusion.budget(maps,valid,k)
                        selector = parent.select if arm in parent.ARMS else fusion.selection
                        active,scores,stats["pool"] = selector(budget,evidence,arm,lock["gain"][phase])
                        if arm in parent.ARMS:
                            stats["parent_source"] = sha256(Path(parent.__file__))
                        stats["sr_valid"] = {band:int((valid & ok).sum()) for band,ok in support.items()}
                        stats["sr_lock"] = sr_digest
                    elif "shortlist" in policy:
                        from .shortlist import select
                        active, scores, stats["pool"] = select(a, phase, maps, valid, k, policy)
                    else:
                        active = equal_alerts(scores, earlier, valid)
                    if active is None or (not dense_threshold and active.sum() != k):
                        raise ValueError("Unable to reproduce the frozen alert count")
                    stats["release_count"] = k
                    stats["retained_positions"] = int((active & earlier).sum())
                    spec["cutoff"] = stats["cutoff"] if dense_threshold else ""
                else:
                    active = night_consensus.alerts(scores, spec["cutoff"], valid)
                stats["detections"] = int(active.sum())
                if grid is not None:
                    if dense_detector is None:
                        from .shortlist import select
                        reference = select(a,phase,maps,valid,k,policy)[0] if (task or enhancement) else active
                    grid.append(win,phase,valid,active,reference,scores,a["lat"],a["lon"],edge,clock,
                                match_native_budget=not dense_threshold)
                stats["available_lag_cells"] = [int((valid & (flag > 0)).sum()) for flag in a["temporal"][4:]]
                for row in positions(a, active, scores, win, stamp, phase, spec):
                    i, j = row["row_2km"], row["col_2km"]
                    if (request.row <= i < request.row+request.height and
                            request.col <= j < request.col+request.width):
                        row.update(line_utc=timestamp_text(clock[i-win.row]), cloud_edge=int(edge[i-win.row,j-win.col]))
                        if task and task.location:
                            extra = offsets.get((i,j),("","","",""))
                            row.update(zip(("estimated_latitude","estimated_longitude","offset_row","offset_col"),extra))
                        rows.append(row)

        try:
            replay_window(view, cloud, land, scan, win, callback=capture)
        except ValueError as error:
            if str(error) != "Navigation LUTs do not have a shared complete 2 x 2 footprint in this tile":
                raise
            tile["status"] = "outside_navigation_support"
            continue
        tile["status"] = "ok"
    rows.sort(key=lambda row: (row["row_2km"], row["col_2km"]))
    return dict(scan_utc=stamp, fine=scan.fine.name, coarse=scan.coarse.name, clm=clm.name,
                window=asdict(request), region=region, countries=sha256(countries) if countries else None,
                lock=digest, workload=workload, tiles=receipts, alerts=len(rows), detections=rows,
                scope="Research only. Per-core support precedes cropping. Lag counts ordered 15/30/45/60 minutes.")


if __name__ == "__main__":
    from module3.dense import MODES as DENSE_MODES

    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "land-zip", "output"):
        cli.add_argument("--"+key, type=Path, required=True)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--drop", type=Path)
    source.add_argument("--cloud-dir", type=Path)
    cli.add_argument("--root", type=Path, default=native.ROOT)
    cli.add_argument("--experiment", choices=("temporal", "spatiotemporal", "response", "consensus", "reliability", "shortlist", "fire-2km"), required=True)
    cli.add_argument("--component", choices=("trimmed", "median", "joint", "current", "calibrated", "prefer_weak"),
                     help="Consensus defaults to trimmed. Reliability defaults to calibrated.")
    cli.add_argument("--response-mode", choices=("joint", "current"), help="Matched filter at the native workload")
    cli.add_argument("--workload", choices=("fixed", "released"))
    method = cli.add_mutually_exclusive_group()
    method.add_argument("--sr-mode", help="Optional registered Module 3 arm, e.g. sr, bicubic, res_sr or sr_open")
    method.add_argument("--task-mode",help="Use a locked C13/ordering arm, e.g. selected, rank_task, mono_uniform or native")
    method.add_argument("--joint-mode",help="End-to-end detector arm. Examples: joint, quota_joint, features_joint, selected")
    method.add_argument("--weak-mode",help="FRP detector with native K, e.g. priority_guided, boost_guided, night_boost, night_persist or selected")
    method.add_argument("--target-mode",help="Sub-10 MW research. heat/cloud retain native days, selected uses the seasonal policy")
    method.add_argument("--dense-mode",choices=(*DENSE_MODES,"selected"),help="Rank all eligible 2 km cells")
    method.add_argument("--point-mode",help="Point detector: selected, joint, threshold, phase, adaptive, confirmed, bounded, protected or sparse")
    method.add_argument("--coverage-mode",choices=("screen","limited","sensitive","broad","f1","isolated","residual","budget","subpixel"),
                        help="Frozen FY detectors. Subpixel uses dual blind spots and causal prior days.")
    method.add_argument("--association-mode",choices=("adaptive","direction","history","pulse","optical","split","weather",
                                                      "guided","physics","snapshot","injection","intensive","unmixed","diurnal"),
                        help="Causal FY-only scoring using the native observation-derived alert count")
    method.add_argument("--thermal-mode",choices=("integrated","parent","cubic","simulation","instant","unassisted",
                                                 "compact","balanced","fusion","replicated","interpolated","coherent",
                                                 "solar","localized","robust","tempered","route","nearest","bicubic",
                                                 "diffuse","spatial","radiant","transient","fixed","monitor","nominal","veto"),
                        help="Thermal intervention research branch")
    cli.add_argument("--dense-threshold",action="store_true",help="Issue alerts strictly above the locked cutoff")
    cli.add_argument("--locate",choices=("c07","parent","cubic","frozen","radiometric","task"),
                     help="Append estimated daytime coordinates. Requires --task-mode native")
    cli.add_argument("--sr-source",type=Path)
    cli.add_argument("--sr-followup",type=Path)
    cli.add_argument("--sr-device",choices=("cuda","cpu"),default="cpu")
    cli.add_argument("--detect", type=parse_utc, required=True)
    cli.add_argument("--multiday", action="store_true", help="Compute causal prior-day fields and report support")
    cli.add_argument("--window", type=int, nargs=4, required=True)
    cli.add_argument("--region", choices=("north", "se_asia"))
    cli.add_argument("--countries", type=Path)
    args = cli.parse_args()
    if args.weak_mode is not None and args.experiment!="fire-2km":
        cli.error("--weak-mode requires --experiment fire-2km")
    if args.target_mode is not None and args.experiment!="fire-2km":
        cli.error("--target-mode requires --experiment fire-2km")
    if args.dense_mode and args.experiment!="fire-2km":
        cli.error("--dense-mode requires --experiment fire-2km")
    if args.point_mode is not None and args.experiment!="fire-2km":
        cli.error("--point-mode requires --experiment fire-2km")
    if args.coverage_mode and args.experiment!="fire-2km":
        cli.error("--coverage-mode requires --experiment fire-2km")
    if args.association_mode is not None and args.experiment!="fire-2km":
        cli.error("--association-mode requires --experiment fire-2km")
    if args.thermal_mode is not None and args.experiment!="fire-2km":
        cli.error("--thermal-mode requires --experiment fire-2km")
    if args.dense_threshold and args.dense_mode in (None,"selected"):
        cli.error("--dense-threshold requires an explicit full-grid scoring arm")
    request = Window(*args.window)
    grid = None
    if args.experiment=="fire-2km":
        from module3.product import FireGrid
        if args.workload=="fixed":
            cli.error("fire-2km uses the observation-derived native workload")
        grid = FireGrid(request)
        args.experiment,args.workload = "shortlist","released"
    args.workload = args.workload or "fixed"
    if args.experiment in ("response", "reliability", "shortlist") and args.workload != "released":
        cli.error("Use --workload released for a ranking-only method")
    if args.response_mode and args.experiment != "response":
        cli.error("--response-mode only applies to --experiment response")
    if args.component:
        choices = {"consensus": ("trimmed", "median", "joint", "current"),
                   "reliability": ("calibrated", "prefer_weak")}
        if args.component not in choices.get(args.experiment, ()):
            cli.error("Incompatible experiment and component")
    if args.output.exists():
        cli.error("Use a new output directory")
    torch.set_num_threads(1)
    task = None
    dense_detector = None
    if args.coverage_mode:
        if args.coverage_mode == "subpixel":
            from module3.subpixel_model import Detector
            dense_detector = Detector(args.root)
        elif args.coverage_mode == "budget":
            from module3.isolated_rank import Detector
            dense_detector = Detector(args.root)
        elif args.coverage_mode == "residual":
            from module3.phase_selection import Detector
            dense_detector = Detector(args.root)
        elif args.coverage_mode == "isolated":
            from module3.peak_boost import Detector
            dense_detector = Detector(args.root)
        elif args.coverage_mode == "f1":
            from module3.fire_f1 import Detector
            dense_detector = Detector(args.root)
        else:
            from module3.coverage_confirm import Detector
            dense_detector = Detector(args.root,args.coverage_mode)
    if args.thermal_mode is not None:
        from module3 import perturbation_fusion, perturbation_route, perturbation_study
        if args.thermal_mode in ("monitor","nominal","veto"):
            from module3 import perturbation_monitor as entry
        elif args.thermal_mode in perturbation_route.ARMS:
            entry = perturbation_route
        elif args.thermal_mode in perturbation_fusion.ARMS:
            entry = perturbation_fusion
        else:
            entry = perturbation_study
        task = entry.Detector(args.root,args.thermal_mode)
    if args.weak_mode is not None:
        from module3.deployment import WeakDetector
        task = WeakDetector(args.root,args.weak_mode)
    if args.target_mode is not None:
        if args.target_mode in ("heat","heat_selected"):
            from module3.target_study import Detector
        else:
            from module3.target_cloud import Detector
        task = Detector(args.root,args.target_mode)
    if args.dense_mode:
        from module3.deployment import DenseDetector
        dense_detector = DenseDetector(args.root,args.dense_mode,args.dense_threshold)
    if args.point_mode is not None:
        from module3 import point_policy, point_replay
        if args.point_mode=="confirmed":
            from module3.point_product import Detector
            dense_detector = Detector(args.root)
        else:
            entry = point_policy if args.point_mode in point_policy.ROUTES else point_replay
            dense_detector = entry.Detector(args.root,args.point_mode)
    if args.locate and args.task_mode!="native":
        cli.error("Daytime position refinement was evaluated only on --task-mode native")
    if args.task_mode:
        from module3.deployment import TaskDetector
        if args.experiment!="shortlist":
            cli.error("Use --experiment shortlist --workload released for task routing")
        task = TaskDetector(args.root,args.task_mode,args.locate,args.sr_source,args.sr_followup,args.sr_device)
    if args.joint_mode:
        from module3.deployment import JointDetector
        if args.experiment!="shortlist":
            cli.error("Joint detection requires fire-2km or shortlist with the released workload")
        task = JointDetector(args.root,args.joint_mode,args.sr_source,args.sr_followup,args.sr_device)
    enhancement = None
    if args.sr_mode:
        from module3 import fusion, parent, protocol, reconstruction
        if (args.experiment != "shortlist" or args.sr_mode not in fusion.ARMS+parent.ARMS or
                not args.sr_source or not args.sr_followup):
            cli.error("Use --experiment shortlist with a registered --sr-mode, --sr-source and --sr-followup")
        if args.sr_device == "cuda":
            torch.cuda.set_per_process_memory_fraction(.24)
        lock = protocol.checked(args.root)
        reconstruct, models = reconstruction.load(args.sr_source,args.sr_followup,args.sr_device)
        protocol.verify_models(models,lock)
        enhancement = (args.sr_mode,reconstruct,lock,sha256(protocol.path(args.root)))
    multiday_scenes = None
    if args.multiday or args.coverage_mode=="subpixel":
        from module3 import multiday
        multiday.check_time(args.detect)
        multiday_scenes = multiday.index(args.archive, args.drop or args.cloud_dir)[0]
    sources = observation_inputs(args.archive, args.cloud_dir, args.drop, args.detect)
    if args.association_mode is not None:
        from module3 import fhs_pairing, thermal_injection
        if args.association_mode=="diurnal":
            from module3.fhs_delivery import Detector
            task = Detector(args.root)
        elif args.association_mode in thermal_injection.ARMS:
            task = thermal_injection.Detector(args.root,args.association_mode)
        else:
            task = fhs_pairing.Detector(args.root,args.association_mode,sources[0],sources[1])
    receipt = infer(*sources, request, load(args.root, args.experiment),
                    args.land_zip, args.region, args.countries, workload=args.workload, response_mode=args.response_mode,
                    component=args.component, enhancement=enhancement, task=task, grid=grid,
                    dense_detector=dense_detector, multiday_scenes=multiday_scenes)
    predictions = receipt.pop("detections")
    args.output.mkdir(parents=True, exist_ok=False)
    if grid is not None:
        receipt["product"] = grid.save(args.output/"fire_2km.npz",predictions,receipt["scan_utc"])
        receipt["product"].update(mode=task.mode if args.target_mode or args.association_mode or args.thermal_mode else args.weak_mode or args.joint_mode or args.task_mode or args.sr_mode or "native",locator=args.locate,
                                  entry=sha256(Path(__file__)))
        if args.coverage_mode:
            receipt["product"].update(mode="coverage_"+args.coverage_mode,coverage_lock=dense_detector.lock,
                                      operating_point="calibrated_threshold")
            if args.coverage_mode=="budget":
                receipt["product"].update(operating_point="native_residual_cap",
                                          parent_lock=dense_detector.parent.lock,
                                          selection_status=dense_detector.spec["status"])
        elif args.point_mode is not None:
            receipt["product"].update(mode="point_"+dense_detector.mode,point_lock=dense_detector.lock,
                                      operating_point="threshold" if dense_detector.threshold else "native_k")
        elif dense_detector is not None:
            receipt["product"].update(mode="dense_"+dense_detector.mode,dense_lock=dense_detector.lock,
                                      operating_point="threshold" if args.dense_threshold else "native_k")
    if predictions:
        write_records(args.output / "candidates.csv", predictions)
    elif grid is not None:
        (args.output/"candidates.csv").write_text("scan_utc,phase,row_2km,col_2km,latitude,longitude,"
            "method,score,cutoff,line_utc,cloud_edge" +
            (",estimated_latitude,estimated_longitude,offset_row,offset_col" if args.locate else "") + "\n",
            encoding="utf8")
    save(args.output / "summary.json", receipt)
    print(receipt["scan_utc"], receipt["alerts"], "experimental detections")
