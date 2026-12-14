"""A separate MODIS-timed transfer check. Never refit a model or open a selection-stage image."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import numpy as np

from module1.context_detector import check_design, counts, decisions, fingerprints, load_bundle
from module1.native_sampling import overlaps
from module1.native_validation import save
from module1.observations import (Window, FULL_SIZE, clm_scan_key, nominal_geometry, read_line_midpoints)
from module1.reference import load_points
from module1.rule import Thresholds, write_records
from module1.viirs_clear_support import sha256
from .regional_samples import checked_inputs, sample
from .regional_windows import region_mask


def select_modis(args, design, scans, masks):
    registration = json.loads(args.registration.read_bytes())
    used = [Window(*r["window_2km"]) for r in registration["targets"] + registration["night_supplement"]["targets"]]
    for name in design["excluded_manifests"]:
        used.extend(Window(**r["window"]) for r in json.loads((args.native / name).read_bytes())["receipts"])
    panels = check_design(args)
    used.extend(Window(**r["window"]) for r in design["windows"] + panels)
    reserved = {r["scan_utc"] for r in panels}
    inventory = {s.start: s for s in scans if s.subpoint == "1050" and s.start.isoformat() not in reserved}
    chosen, unavailable = [], []
    for day in (29, 31):
        date = datetime(2026, 3, day, tzinfo=timezone.utc)
        points = load_points([args.modis_zip], Window(0, 0, FULL_SIZE, FULL_SIZE), "1050", date,
                             date + timedelta(days=1), "high", 0)
        for region in ("north", "se_asia"):
            size = 96 if args.compact else (128 if region == "north" else 160)
            step = size - 32
            groups = defaultdict(list)
            for p in points:
                if not region_mask(p.latitude, p.longitude, region):
                    continue
                y, x = (v // step * step - 16 for v in (p.row, p.col))
                if min(y, x) < 0 or max(y, x) + size > FULL_SIZE:
                    continue
                win = Window(y, x, size, size)
                nominal = datetime.fromtimestamp(int(p.utc)//900*900, timezone.utc)
                for minutes in (0, -15, 15):
                    t = nominal + timedelta(minutes=minutes)
                    if t in inventory and date <= t < date+timedelta(days=1):
                        groups[t, win].append(p)
            for phase in ("day", "night"):
                best = None
                for (t, win), rows in sorted(groups.items(), key=lambda entry: -len(entry[1])):
                    if best and len(rows) < best[0]:
                        break
                    if t.isoformat() in reserved or any(overlaps(win, w) for w in used):
                        continue
                    scan = inventory[t]
                    clm = masks.get(clm_scan_key(scan))
                    if clm is None:
                        continue
                    clock = read_line_midpoints(scan, win)
                    observed = np.array([clock[p.row-win.row] for p in rows])
                    xy = np.array([(p.latitude, p.longitude) for p in rows])[:, None, :]
                    sza, vza, _ = nominal_geometry(xy, scan, observed)
                    ok = ((np.abs(observed - [p.utc for p in rows]) <= 450)
                          & ((sza[:, 0] < 90) == (phase == "day")) & (vza[:, 0] < Thresholds().vza_limit))
                    n = len({(p.row, p.col) for p, good in zip(rows, ok) if good})
                    if n and (best is None or n > best[0]):
                        best = n, win, dict(region=region, phase=phase, scan_utc=t.isoformat(),
                            window=asdict(win), fine=scan.fine.name, coarse=scan.coarse.name,
                            clm=clm.name, pre_screen_modis_cells=n)
                if best is None:
                    unavailable.append([date.date().isoformat(), region, phase])
                else:
                    chosen.append(best[2])
                    reserved.add(best[2]["scan_utc"])
                    used.append(best[1])
    return {"sensor": "MODIS type 0, confidence >=80, FIRMS minute midpoint", "compact": args.compact,
            "lock_sha256": sha256(args.lock), "modis_sha256": sha256(args.modis_zip),
            "source_sha256": sha256(Path(__file__)), "windows": chosen, "unavailable": unavailable}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("native", "archive", "cloud-dir", "land-zip", "modis-zip", "image-report", "image-weights",
                 "regions", "supplement", "registration", "lock", "plan"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--compact", action="store_true", help="Use 96-cell windows when original extents overlap")
    args = cli.parse_args()
    policy = json.loads(args.lock.read_bytes())
    if policy["sources"] != fingerprints(args):
        cli.error("Locked detector changed")
    design, points, scans, masks = checked_inputs(args)
    if not args.output:
        if args.plan.exists():
            cli.error("Use a new plan")
        save(args.plan, select_modis(args, design, scans, masks))
        return
    plan = json.loads(args.plan.read_bytes())
    if (plan["lock_sha256"] != sha256(args.lock) or plan["source_sha256"] != sha256(Path(__file__))
            or plan["modis_sha256"] != sha256(args.modis_zip)):
        cli.error("Source or plan changed")
    bundle = load_bundle(args)
    args.output.mkdir(parents=True, exist_ok=True)

    def run(case):
        path = args.output / (case["fine"].split("_")[-4] + ".json")
        if path.exists():
            result = json.loads(path.read_bytes())
            if result["plan_sha256"] != sha256(args.plan):
                raise ValueError("Changed MODIS plan")
            return result
        meta, a = sample(case, args, points, scans, masks)
        if (a["modis"] & a["background"]).any():
            raise ValueError("MODIS reference in the background")
        preds = decisions(a, case["phase"], policy, bundle)
        reference = dict(a, positive=a["modis"])
        metrics = {family: counts(pair[0], reference) for family, pair in preds.items()}
        result = dict(meta, methods=metrics, plan_sha256=sha256(args.plan))
        save(path, result)
        print(case["scan_utc"], case["region"], meta["counts"]["modis"], flush=True)
        return result

    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(run, plan["windows"]))
    rows = [dict(phase=r["phase"], region=r["region"], scan_utc=r["scan_utc"], family=k, **v)
            for r in results for k, v in r["methods"].items()]
    if rows and not (args.output / "modis.csv").exists():
        write_records(args.output / "modis.csv", rows)


if __name__ == "__main__":
    main()
