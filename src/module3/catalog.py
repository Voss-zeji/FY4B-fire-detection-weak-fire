"""Export the registered-window 2 km C13 product and its native control at native quotas."""

import argparse
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from module1.daylight_calibration import codes
from module1.native_validation import save
from module1.observations import FULL_SIZE, Window, read_line_midpoints
from module1.rule import timestamp_text,write_records
from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from module2.seasonal_benchmark import frozen_archive
from . import inputs, joint, joint_study, joint_train, product, protocol, task_rank, task_replay, task_study


def cross_catalog(root):
    """Recover the exploratory decisions using only catalog geometry, cell IDs and scan times."""
    out = root.parent/"module3"
    data = out/"data"
    path = out/"crossed_2km.csv"
    if path.exists():
        raise FileExistsError(path)
    raster = data/"fire_2km.npz"
    if (sha256(raster)!=read(out/"product_2km.json")["files"][raster.name]
            or sha256(data/"crossed.json")!=read(out/"crossed_summary.json")["data"]):
        raise ValueError("Different grid or allocation")
    panels = read(data/"crossed.json")["panels"]
    by_time = {(stamp,cell):(key,rec["methods"]) for key,groups in panels.items()
               for stamp,rec in groups["released"].items() for cell in rec["methods"]["both"]["alarms"]}
    count = sum(len(row["methods"]["both"]["alarms"]) for groups in panels.values()
                for row in groups["released"].values())
    if len(by_time)!=count:
        raise ValueError("Duplicate alert in the same scan")
    regions = {(c["scan_utc"],c["core"]["row"],c["core"]["col"]):c["region"]
               for cohort in ("season","march") for c in read(data/"cores"/(cohort+".json"))["cases"]}
    rows = []
    with np.load(raster,allow_pickle=False) as f:
        index = {(stamp,int(row),int(col)):i for i,(stamp,(row,col)) in
                 enumerate(zip(f["scan_utc"],f["origin"],strict=True))}
        if set(index)!=set(regions):
            raise ValueError("Different core coverage")
        grid = {name:f[name] for name in ("phase","latitude","longitude","line_time_s","cloud_edge")}
        for (stamp,cell),(key,methods) in sorted(by_time.items()):
            y,x = divmod(cell,FULL_SIZE)
            tile = (stamp,y-y%128,x-x%128)
            loc = index[tile],y%128,x%128
            phase = {1:"day",2:"night"}[int(grid["phase"][loc])]
            if not key.endswith("_"+phase):
                raise ValueError("Invalid observation")
            rows.append(dict(scan_utc=stamp,line_utc=timestamp_text(float(grid["line_time_s"][loc])),
                             row_2km=y,col_2km=x,latitude=round(float(grid["latitude"][loc]),6),
                             longitude=round(float(grid["longitude"][loc]),6),phase=phase,region=regions[tile],
                             cloud_edge=int(grid["cloud_edge"][loc]),also_native=int(cell in methods["native"]["alarms"]),
                             also_features=int(cell in methods["features"]["alarms"]),
                             also_allocation=int(cell in methods["guard_quota"]["alarms"])))
    write_records(path,rows)
    print(len(rows),"registered-scan experimental alerts",sha256(path))


def joint_rows(root,refs,cohort,index,models=None):
    """Use only label-free offsets and the observation-derived budget for product generation."""
    for c,a in inputs.roster(root,refs,cohort):
        if models is not None:
            x = joint_train.prepare(a,c["phase"],models.device)
            fields,_ = models.forward(x)
            yield c,a,None,fields["joint"]
            continue
        path = joint_train.folder(root)/cohort/(c["name"]+".npz")
        if sha256(path)!=index["cache"][c["name"]]:
            raise ValueError("Changed joint field")
        with np.load(path,allow_pickle=False) as fields:
            yield c,a,None,fields["joint"]


def run(args):
    root = args.root
    out = root.parent/"module3"
    family = "features" if args.features else "joint" if args.joint else "task"
    if args.weak:
        family = "weak" if args.weak=="night_persist" else "boost"
    stem = family+"_2km" if family!="task" else "fire_2km"
    destination = out/"data"/(stem+".npz")
    receipt = out/(family+"_product.json" if family!="task" else "product_2km.json")
    guard = [destination,receipt,out/(stem+".csv")]
    if family=="task":
        guard.append(out/"native_2km.csv")
    if any(p.exists() for p in guard):
        raise FileExistsError("Preserve the previous product")
    models = None
    if args.weak:
        import torch
        from . import weak_guard, weak_retention, weak_strength
        from .deployment import WeakDetector
        torch.set_num_threads(1)
        detector = WeakDetector(root,args.weak)
        lock = weak_guard.path(root) if family=="weak" else weak_strength.path(root)
    elif args.features:
        from . import feature_path
        joint_train.configure(args.device)
        feature_path.locked(root)
        models = feature_path.Models(root,args.source,args.followup,args.device,methods=("joint",))
        lock = feature_path.lock_file(root)
    else:
        engine = joint_study if args.joint else task_study
        engine.checked(root)
        lock = engine.path(root)
    branch = args.weak or ("joint" if family!="task" else "bg_task")
    stats = defaultdict(Counter)
    stack,origin,times = defaultdict(list),[],[]
    tables = {"fire":[],"native_fire":[]}
    coverage = set()
    args.verify_bytes = False
    for cohort,inventory in (("march",args.refs/"march_transfer_inventory.json"),
                             ("season",root/"local_evidence/inventory.json")):
        args.inventory = inventory
        archive = frozen_archive(args)
        scans = {s.start.isoformat():s for s in archive[2]}
        @lru_cache(maxsize=4)
        def time_rows(stamp):
            return read_line_midpoints(scans[stamp],Window(0,0,FULL_SIZE,FULL_SIZE))
        pools = defaultdict(set)
        if args.weak:
            cases = ((c,a,None,None) for c,a in inputs.roster(root,args.refs,cohort))
        else:
            index = read(out/"data"/f"{family}_{cohort}.json")
            if index["lock"]!=sha256(lock):
                raise ValueError("Different product lock")
            cases = (joint_rows(root,args.refs,cohort,index,models) if family!="task"
                     else task_replay.cases(root,args.refs,cohort))
        for c,a,_,temps in cases:
            stamp = c["scan_utc"]
            if scans[stamp].fine.name!=c["fine"] or scans[stamp].coarse.name!=c["coarse"]:
                raise ValueError("Unexpected archive pair")
            core,win = Window(**c["core"]),Window(**c["window"])
            if (stamp,core) in coverage or core.height!=128 or core.width!=128 or core.row%128 or core.col%128:
                raise ValueError("Expected distinct, aligned native cores")
            coverage.add((stamp,core))
            if family!="task":
                b = protocol.proposal(a,a["native"],int(a["released"].sum()))
                if args.weak:
                    raw = SimpleNamespace(c07=SimpleNamespace(temperature=a["temperature"]),c13=inputs.restore(a,"c13_"))
                    maps = {key:a[key] for key in protocol.consensus.SOURCES}
                    fire,score,_ = detector.select(raw,a,maps,b.domain,b.k,c["phase"],win,{})
                else:
                    fire,score,_ = joint.select(b,temps,1.)
                native,base,_ = joint.select(b,None,0.)
            else:
                b,e = task_study.candidates(a,temps,"released")
                enhanced = task_rank.score(e,{},band="task",strength=task_rank.STRENGTH)
                fire,score,_ = task_rank.select(e,b,enhanced)
                native,base,_ = task_rank.select(e,b,e.native)
            clock = time_rows(stamp)[win.row:win.row+win.height]
            grid = product.FireGrid(core)
            grid.append(win,c["phase"],b.domain,fire,native,score,a["lat"],a["lon"],a["edge"],clock)
            if np.count_nonzero(grid.data["fire"]==1)!=b.k:
                raise ValueError("Alerts outside the owned area")
            origin.append([core.row,core.col])
            times.append(stamp)
            for key,arr in grid.data.items():
                stack[key].append(arr)
            stats[c["key"]].update(cores=1,valid=int(b.domain.sum()),alerts=b.k,
                common=int((fire & native).sum()),replaced=int((fire & ~native).sum()))
            for name,selected,values in (("fire",fire,score),("native_fire",native,base)):
                listed = codes(selected,c["window"])
                if pools[stamp,name].intersection(listed):
                    raise ValueError("Duplicate cell across cores")
                pools[stamp,name].update(listed)
                for y,x in zip(*np.where(selected),strict=True):
                    tables[name].append(dict(scan_utc=stamp,line_utc=timestamp_text(clock[y]),
                        row_2km=int(y)+win.row,col_2km=int(x)+win.col,latitude=round(float(a["lat"][y,x]),6),
                        longitude=round(float(a["lon"][y,x]),6),phase=c["phase"],region=c["region"],
                        score=float(values[y,x]),cloud_edge=int(a["edge"][y,x])))
        # Compare decisions only after assembly. The archive scorer does not supply ranks or quotas.
        panels = weak_retention.previous(root,cohort)[0] if args.weak else index["panels"]
        if family=="boost":
            matched = read(out/"data"/f"strength_{cohort}.json")
            if (matched["first"]!=sha256(out/"data"/f"weak_{cohort}.json") or matched["lock"]!=sha256(lock)
                    or matched["independent"] is not False):
                raise ValueError("Changed 35% controls")
        for key,panel in panels.items():
            selected = detector.routes[key.split("_")[-1]][0] if args.weak else branch
            for stamp,record in panel["released"].items():
                if family=="boost" and selected!="native":
                    record["methods"][selected] = matched["panels"][key]["released"][stamp][selected]
                for layer,arm in (("fire",selected),("native_fire","native")):
                    if pools[stamp,layer]!=set(record["methods"][arm]["alarms"]):
                        raise ValueError("Catalog differs from the scored candidate set")
        print(cohort,len(origin),"cumulative cores",flush=True)
    if len(coverage)!=392 or len(set(times))!=91:
        raise ValueError("Incomplete target coverage")
    with destination.open("xb") as stream:
        np.savez_compressed(stream,**{k:np.stack(v) for k,v in stack.items()},origin=origin,
                            scan_utc=times,nominal_km=2,subpoint_lon=105.,native_size=FULL_SIZE)
    hashes = {destination.name:sha256(destination)}
    for layer,rows in tables.items():
        path = out/(stem+".csv" if layer=="fire" else "native_2km.csv")
        rows.sort(key=lambda v:(v["scan_utc"],v["row_2km"],v["col_2km"]))
        if family!="task" and layer=="native_fire" and path.exists():
            if sha256(path)!=read(out/"product_2km.json")["files"][path.name]:
                raise ValueError("Native catalog changed")
        else:
            write_records(path,rows)
        hashes[path.name] = sha256(path)
    extra = {}
    if args.weak:
        from . import deployment
        extra = dict(routes=detector.routes,adapter=sha256(Path(deployment.__file__)),
                     interpretation="Post-replay research routing. Scores are not probabilities. "
                     "For night_persist, night scores precede constrained exchange.")
    save(receipt,dict(source=sha256(Path(__file__)),grid=sha256(Path(product.__file__)),**extra,
        ranking=sha256(lock),method="features_joint" if models else branch,control="native",counts=stats,groups=len(set(times)),
        files=hashes,shape=[len(times),128,128],nominal_km=2,independent=False,
        scope="Registered 2024 native windows only. Two separate candidate tables at native quotas. "
              "Cells are 0-based row/col on the FY-4B 105E grid. Add origin per slice. "
              "fire and native_fire: 0 observed non-alert, 1 candidate, 255 unavailable. "
              "phase: 1 day, 2 night, 0 missing. Score is the task candidate ranking score, not probability. "
              "Line timestamps in raster use UTC epoch seconds."))
    print("Per method:",len(tables["fire"]),"observed candidate cell-times.")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--joint",action="store_true",help="Export the full-strength joint detection experiment")
    mode.add_argument("--features",action="store_true",help="Export the centered feature pathway")
    mode.add_argument("--crossed",action="store_true",help="Export the registered-scan allocation experiment")
    mode.add_argument("--weak",nargs="?",choices=("night_persist","night_boost"),const="night_persist",
                      help="Export native days with the experimental 20%% confirmed or 35%% priority night arm")
    cli.add_argument("--source",type=Path)
    cli.add_argument("--followup",type=Path)
    cli.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    cli.add_argument("--root",type=Path,required=True)
    for key in ("refs","archive","drop"):
        cli.add_argument("--"+key,type=Path)
    args = cli.parse_args()
    if args.features and not (args.source and args.followup):
        cli.error("Feature export requires --source and --followup model paths")
    if args.crossed:
        cross_catalog(args.root)
    else:
        if not all((args.refs,args.archive,args.drop)):
            cli.error("Core export requires --refs, --archive and --drop")
        run(args)
