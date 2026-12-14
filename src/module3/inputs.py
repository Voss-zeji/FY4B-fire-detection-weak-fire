"""Restore only already scored cores, unchanged native rankings and actual 4 km radiances."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from module1 import consensus, shortlist, temporal_inference
from module1.native_validation import save
from module1.observations import Band, Window, RegionalDNCache, FULL_SIZE, read_tile
from module1.viirs_clear_support import sha256
from module2 import ranking_replay, seasonal_benchmark, shortlist_evaluation


def bindings(root, refs):
    files = [root/"native"/f for f in ("shortlist_lock.json", "shortlist.json", "spatiotemporal_fixed.json",
                                       "paired.json", "consensus_lock.json")]
    files.extend((root/"local_evidence/inventory.json", root/"local_evidence/windows.json",
                  refs/"march_transfer_inventory.json", Path(__file__), Path(shortlist_evaluation.__file__)))
    return {f.name:sha256(f) for f in files}


def restore(a, prefix):
    return Band(**{field:a[prefix+field] for field in Band.__annotations__})


def check_window(a, tile):
    # The published snapshot is encoded with the transforms in module1.learn.predictors.
    valid = a["eligible"]
    expected = np.clip((tile.c07.temperature-295)/20, -12, 12)
    parent = valid.reshape(valid.shape[0]//2, 2, valid.shape[1]//2, 2).any((1,3))
    thermal = np.clip((tile.c13.temperature-285)/20, -12, 12)
    if (not np.array_equal(a["fine"][0][valid], expected[valid]) or
            not np.array_equal(a["coarse"][0][parent], thermal[parent]) or
            not np.isin(a["temporal"][4:], (0, 1)).all() or
            not np.isfinite(a["temporal"][:4][a["temporal"][4:]>0]).all()):
        raise ValueError("Misaligned native radiometry or invalid history")
    if np.any(a["common"] & ~(valid & a["owned"])) or np.any(a["fhs"] & ~a["common"]):
        raise ValueError("Inconsistent native and official domains")


def inputs(args):
    torch.set_num_threads(1)
    dest = args.root.parent/"module3/data/cores"
    dest.mkdir(parents=True, exist_ok=True)
    binding = bindings(args.root, args.refs)
    _, policy, models, day, night, lock = shortlist.load(args.root)
    if lock != binding["shortlist_lock.json"] or any(s["selected"] != "vote" for s in policy["shortlist"].values()):
        raise ValueError("Require the published native vote")
    previous = ranking_replay.read(args.root/"native/shortlist.json")
    if previous["lock"] != lock or previous["source"] != binding["shortlist_evaluation.py"]:
        raise ValueError("Different registered native benchmark")
    if sha256(args.refs/"march_transfer_inventory.json") != ranking_replay.read(
            args.refs/"march_transfer_windows.json")["sources"]["day"]["inventory"]:
        raise ValueError("Different March file inventory")
    args.verify_bytes = False
    for cohort, records, inventory in (
            ("season", shortlist_evaluation.reviewed_seasons(args, day, night), args.root/"local_evidence/inventory.json"),
            ("march", shortlist_evaluation.march(args.root), args.refs/"march_transfer_inventory.json")):
        args.inventory = inventory
        scans = {s.start.isoformat():s for s in seasonal_benchmark.frozen_archive(args)[2]}
        # The cache is in memory only. Full HDF chunks are released on a change of scan.
        cache = None
        last = None
        rows = []
        for i,(key,c,a) in enumerate(records):
            stamp = c["scan_utc"]
            ident = f"{key}_{i:03d}"
            path = dest/(ident+".npz")
            meta = path.with_suffix(".json")
            scan = scans[stamp]
            if (scan.fine.name, scan.coarse.name) != (c["fine"],c["coarse"]):
                raise ValueError("Different L1 scene")
            case = {k:c[k] for k in ("phase","region","scan_utc","window","core","fine","coarse")}
            case.update(key=key, stage=c.get("stage","retrospective"), name=ident)
            if meta.exists():
                receipt = ranking_replay.read(meta)
                if receipt != dict(inputs=binding, case=case, cache=sha256(path)):
                    raise ValueError(f"Stale cache: {ident}")
            else:
                if last != stamp:
                    last = stamp
                    cache = RegionalDNCache(Window(0,0,FULL_SIZE,FULL_SIZE), 140*1024**2)
                tile = read_tile(scan, Window(**case["window"]), raw_cache=cache)
                check_window(a, tile)
                valid = a["eligible"] & a["owned"]
                phase = case["phase"]
                raw = a["frozen_score"]
                release = temporal_inference.released_mask(a, valid, raw, phase, (day if phase=="day" else night)[0])
                maps = consensus.components(a, phase, raw, models)
                arrays = {k:a[k] for k in ("eligible","temporal","lat","lon","positive","weak","modis","edge",
                                           "background","common","fhs","close_time","high")}
                arrays.update(maps, released=release, native=valid, temperature=tile.c07.temperature)
                for prefix,band in (("c07_",tile.c07_coarse), ("c13_",tile.c13)):
                    arrays.update({prefix+k:v for k,v in vars(band).items()})
                with TemporaryDirectory(dir=dest) as tmp:
                    source = Path(tmp)/path.name
                    np.savez_compressed(source, **arrays)
                    source.rename(path)
                save(meta, dict(inputs=binding, case=case, cache=sha256(path)))
            rows.append(dict(**case, sha256=ranking_replay.read(meta)["cache"]))
            if len(rows)%20==0:
                print(cohort,len(rows),key,stamp,flush=True)
        if len(rows) != (80 if cohort=="season" else 312):
            raise ValueError("Incomplete registered benchmark")
        index = dest/(cohort+".json")
        payload = dict(inputs=binding, cases=rows)
        if not index.exists():
            save(index,payload)
        if ranking_replay.read(index) != payload:
            raise ValueError("Input index changed")
        print(cohort,len(rows),"verified",flush=True)


def roster(root, refs, cohort):
    folder = root.parent/"module3/data/cores"
    index = ranking_replay.read(folder/(cohort+".json"))
    if index["inputs"] != bindings(root, refs):
        raise ValueError("Changed native data or source code")
    for c in index["cases"]:
        path = folder/(c["name"]+".npz")
        if sha256(path) != c["sha256"]:
            raise ValueError("Changed native cache")
        with np.load(path, allow_pickle=False) as data:
            a = dict(data)
        yield c, a


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root","refs","archive","drop","cloud-dir","land-zip"):
        parser.add_argument("--"+name, type=Path, required=True)
    inputs(parser.parse_args())
