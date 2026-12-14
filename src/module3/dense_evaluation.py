"""Audit support, natural alert burden, event proxies and matched-K ranking without opening a new window."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from module1 import shortlist
from module1.daylight_calibration import codes
from module1.native_validation import save
from module1.viirs_clear_support import sha256
from module2 import month_transfer, ranking_replay
from module2.ranking_replay import read
from . import dense, evaluation, inputs, report, strata


def decisions(a,scores,calibration,selected,budget):
    """Matched and independent issuance are separate, including on the product intersection."""
    support = a["native" if budget=="released" else "common"]
    k = int(a[budget].sum())
    original,pool = dense.prior(a,support,k)
    flags = {"native":original,budget:a[budget]}
    for name,s in scores.items():
        flags[name] = dense.take(s,support,k)
        flags[name+"_pool"] = shortlist.top(pool,s.flat[pool],k,support)
    flags["selected"] = flags[selected]
    if any(int(v.sum())!=k or np.any(v & ~support) for v in flags.values()):
        raise ValueError("Unequal per-core K")
    # The native and threshold arms are run first on FY support, then clipped to the scoring mask.
    if budget=="fhs":
        auto,_ = dense.prior(a,a["native"],int(a["released"].sum()))
        flags["issued"] = auto & support
    for name,s in scores.items():
        flags[name+"_fixed"] = a["native"] & (s>calibration["cutoff"][name]) & support
    return support,flags,pool


def core(c,a,scores,phase,budget,control,extras=None):
    domain,flags,ids = decisions(a,scores,phase["calibration"],phase["selected"],budget)
    if extras is not None:
        flags = {k:v for k,v in flags.items() if k in ("native",budget,*SCANNED)}
        flags.update(extras)
    return measure(c,a,budget,control,domain,ids,flags)


def measure(c,a,budget,control,domain,ids,flags):
    """Attach reference labels after decisions. Pool diagnostics always use the original K."""
    base = np.zeros_like(domain)
    base.flat[ids] = True
    k = int(a[budget].sum())
    win = c["window"]
    pos = domain & a["positive"]
    weak = pos & a["weak"]
    bg = domain & a["background"]
    truth = {}
    for label in evaluation.SUBSETS:
        mask = domain & a[label] if label in ("positive","modis") else pos & a[label]
        truth[label] = codes(mask,win)
    p,w = int(pos.sum()),int(weak.sum())
    stats = dict(cores=1,valid_cores=int(domain.any()),k_positive=int(k>0),no_support=int(not domain.any()),
                 zero_supported=int(domain.any() and not k),eligible=int(domain.sum()),reference=p,
                 weak_reference=w,background=int(bg.sum()),edge_reference=len(truth["edge"]),
                 near_time_reference=len(truth["close_time"]),modis_reference=len(truth["modis"]),
                 weak_zero_budget=0 if k else w,pool=len(ids),pool_hits=int((pos&base).sum()),
                 pool_weak=int((weak&base).sum()),full_upper=min(k,p),pool_upper=min(k,int((pos&base).sum())),
                 full_weak_upper=min(k,w),pool_weak_upper=min(k,int((weak&base).sum())))
    methods,coords = {},{}
    for name,flag in flags.items():
        if (flag&~domain).any():
            raise ValueError("Decision outside evaluation support")
        loc = codes(flag,win)
        coords.update({code:(float(lat),float(lon)) for code,lat,lon in
                       zip(loc,a["lat"][flag],a["lon"][flag],strict=True)})
        counts = dict(stats,alerts=len(loc),background_alerts=int((flag&bg).sum()),
                      uncertain=int((flag&~(pos|bg)).sum()),outside=int((flag&~base).sum()),
                      outside_hits=int((flag&~base&pos).sum()),outside_weak=int((flag&~base&weak).sum()),
                      zero_k_hits=0 if k else int((flag&pos).sum()),
                      zero_k_alarms=0 if k else int(flag.sum()))
        methods[name] = dict(counts=counts,alarms=loc)
    return dict(methods=methods,coord=coords,truth=truth,region=c["region"],stage=c["stage"],control=control)


def rate(n,d):
    return n/d if d else None


def cluster_counts(scans):
    rows = [dict(scan_utc=stamp,native=dict(positives=v["positive"],
                 alarms={k:t["alarms"] for k,t in v["methods"].items()})) for stamp,v in scans.items()]
    return month_transfer.persistence(rows,hours=30)


SCANNED = ("trimmed","blend","guard","time")


def allocate(batch,budget,methods=SCANNED):
    """Redistribute counts using observable scores only. No reference-based transfer across times."""
    if len({(c["scan_utc"],c["key"]) for c,a,s,ctrl in batch})!=1:
        raise ValueError("A single panel and scan are required")
    domains = [a["native" if budget=="released" else "common"] for c,a,s,ctrl in batch]
    k = sum(int(a[budget].sum()) for _,a,_,_ in batch)
    ids = [np.flatnonzero(valid) for valid in domains]
    cells = np.concatenate([codes(valid,c["window"]) for valid,(c,_,_,_) in zip(domains,batch,strict=True)])
    if k>len(cells) or len(cells)!=len(np.unique(cells)):
        raise ValueError("Invalid allocation or overlapping cores")
    flags = [dict() for _ in batch]
    for method in methods:
        values = np.concatenate([scores[method].flat[index] for index,(_,_,scores,_) in zip(ids,batch,strict=True)])
        if not np.isfinite(values).all():
            raise ValueError("Incomplete allocation scores")
        order = np.lexsort((cells,-values))
        selected = np.zeros(len(cells),bool)
        selected[order[:k]] = True
        offset = 0
        for i,(index,mask,(_,a,_,_)) in enumerate(zip(ids,domains,batch,strict=True)):
            active = np.zeros_like(mask)
            active.flat[index] = selected[offset:offset+len(index)]
            offset += len(index)
            flags[i][method+"_scan"] = active
            flags[i][method+"_quota"] = dense.prior(a,mask,int(active.sum()))[0]
    return flags


def summarize(key,budget,scans,table,scan_level=False,crossed=False):
    dates = sorted({t[:10] for t in scans})
    names = tuple(next(iter(scans.values()))["methods"])
    events = cluster_counts(scans)
    per_day = {name:[Counter() for _ in dates] for name in names}
    fields = ("alerts","reference","exact","one_cell","weak_reference","weak_exact","background","background_alerts")
    for stamp,record in scans.items():
        for name in names:
            per_day[name][dates.index(stamp[:10])].update(record["methods"][name]["counts"])
    for name,days in per_day.items():
        t = Counter()
        for date,counts in zip(dates,days,strict=True):
            t.update(counts)
            table["daily"].append(dict(panel=key,budget=budget,arm=name,date=date,**{k:counts[k] for k in fields}))
        if t["exact"]+t["background_alerts"]+t["uncertain"]!=t["alerts"]:
            raise ValueError("Unreconciled alert classes")
        table["counts"].append(dict(panel=key,budget=budget,arm=name,**t,
            pod=rate(t["exact"],t["reference"]),weak_pod=rate(t["weak_exact"],t["weak_reference"]),
            near_pod=rate(t["one_cell"],t["reference"]),per_alert=rate(t["exact"],t["alerts"]),
            near_per_alert=rate(t["one_cell"],t["alerts"]),background_ppm=1e6*t["background_alerts"]/t["background"],
            clusters=events["clusters"],cross_date=events["multiple_dates"],detected=events["detected"][name],
            reference_days=sum(x["reference"]>0 for x in days)))
    draws = report.weights(len(dates))
    comparisons = [(name,"native") for name in names if name!="native"]
    comparisons += [(name,name+"_pool") for name in dense.MODES]
    comparisons += [("time","space"),("position","time"),("blend","trimmed"),("blend","position"),
                    ("time_fixed","space_fixed"),("blend_fixed","trimmed_fixed")]
    if budget=="fhs":
        comparisons += [(arm,"fhs") for arm in ("native","issued","selected","time","blend","blend_fixed")]
    if scan_level:
        comparisons = [(m,"native") for m in names if m!="native"]
        for method in SCANNED:
            comparisons.extend(((method+"_scan",method),(method+"_scan",method+"_quota")))
            if budget=="fhs":
                comparisons.append((method+"_scan","fhs"))
    if crossed:
        comparisons = [("guard_quota","native"),("features","native"),("both","native"),
                       ("both","features"),("both","guard_quota")]
        if budget=="fhs":
            comparisons.extend((m,"fhs") for m in ("native","features","guard_quota","both"))
        table["effects"].append(dict(panel=key,budget=budget,arm="interaction",control="factorial",
            **report.effect({"native":1,"guard_quota":-1,"features":-1,"both":1},per_day,draws)))
    for arm,base in comparisons:
        effect = report.effect({arm:1,base:-1},per_day,draws)
        change = report.turnover(scans,arm,base)
        extra = {}
        for metric in ("exact","one_cell","weak_exact","alerts","background_alerts"):
            differences = [u[metric]-v[metric] for u,v in zip(per_day[arm],per_day[base],strict=True)]
            extra[metric+"_net"] = sum(differences)
            extra[metric+"_drop_one_min"] = sum(differences)-max(differences)
            extra[metric+"_drop_one_max"] = sum(differences)-min(differences)
        table["effects"].append(dict(panel=key,budget=budget,arm=arm,control=base,**effect,**change,**extra))
    if key.endswith("_day"):
        designs = {"selection":("native","selected"),"blend":("native","blend"),
                   "temporal":("space","time"),"full_vs_pool":("blend_pool","blend")}
        if budget=="fhs":
            designs["official"] = ("native","selected","fhs")
        if scan_level:
            designs = {m:("native",m,m+"_quota",m+"_scan") for m in SCANNED}
        if crossed:
            designs = {"crossed":("native","features","guard_quota","both"),
                       "allocation":("native","guard_quota"),"combined":("native","both")}
        table["distances"].extend(report.locations(key,budget,scans,dates,draws,designs=designs))


def run(root,refs,scan_level=False):
    spec,models,scales = dense.load(root)
    out = dense.path(root).parent
    data = out/"data"
    prefix = "allocation" if scan_level else "dense"
    dest = data/(prefix+"_march.json")
    if dest.exists():
        raise FileExistsError(dest)
    positions = read(data/"positions.json")["panels"]
    if sha256(data/"positions.json")!=read(out/"lock.json")["positions"]:
        raise ValueError("Different VIIRS centers")
    prior = read(root/"native/shortlist.json")["panels"]
    controls = {(key,c["scan_utc"],c["core"]["row"],c["core"]["col"]):c["control"]
                for key,c,_,_ in ranking_replay.checkpoints(root)}
    groups,subsets = defaultdict(lambda:defaultdict(list)),defaultdict(Counter)
    batches = defaultdict(list)
    for i,(c,a) in enumerate(inputs.roster(root,refs,"march"),1):
        key,phase = c["key"],c["phase"]
        ctrl = controls[key,c["scan_utc"],c["core"]["row"],c["core"]["col"]]
        calibration = spec["phases"][phase]["calibration"]
        scores = dense.fuse(dense.compute(*dense.observations(a),models[phase],scales[phase]["scale"]),
                            calibration["normal"])
        batches[key,c["scan_utc"]].append((c,a,scores,ctrl))
        if i%40==0:
            print(i,flush=True)
    for (key,stamp),batch in batches.items():
        for budget in ("released","fhs"):
            extras = allocate(batch,budget) if scan_level else [None]*len(batch)
            rows = groups[key,budget][stamp]
            for (c,a,scores,ctrl),extra in zip(batch,extras,strict=True):
                row = core(c,a,scores,spec["phases"][c["phase"]],budget,ctrl,extra)
                rows.append(row)
                for name,v in row["methods"].items():
                    subsets[key,budget,name,c["region"],ctrl].update(v["counts"])
            if scan_level and len({sum(r["methods"][name]["counts"]["alerts"] for r in rows)
                                   for name in rows[0]["methods"]})!=1:
                raise ValueError("Changed per-scan quota")
    del batches
    results = {}
    table = defaultdict(list)
    for (key,budget),batches in groups.items():
        parts = {}
        for stamp,items in batches.items():
            points = {int(k):v for k,v in positions[key][stamp].items()} if key in positions else None
            parts[stamp] = evaluation.scan(items,points)
        evaluation.check_control(parts,prior[key][budget],budget)
        results.setdefault(key,{})[budget] = parts
        summarize(key,budget,parts,table,scan_level)
    for (key,budget,name,region,ctrl),v in subsets.items():
        table["support"].append(dict(panel=key,budget=budget,arm=name,region=region,control=ctrl,**v))
    labels = read(data/"strata.json")["panels"]
    table["strata"] = strata.summarize(results,labels)
    with TemporaryDirectory(dir=data) as tmp:
        path = Path(tmp)/dest.name
        path.write_text(json.dumps(dict(panels=results,independent=False),allow_nan=False,
                                  separators=(",",":")),encoding="utf8")
        path.rename(dest)
    files = {k:report.write(out,prefix+"_"+k,rows) for k,rows in table.items()}
    save(out/(prefix+"_summary.json"),dict(lock=sha256(dense.path(root)),source=sha256(Path(__file__)),
        inputs=sha256(data/"cores/march.json"),strata=sha256(data/"strata.json"),reference=sha256(data/"positions.json"),
        data=sha256(dest),independent=False,files=files,scan_level=scan_level,scope="Registered scan K" if scan_level else "Core-specific K or independent cutoffs. "
        "Fixed outputs use native support before optional common-domain clipping. Repeated observations."))
    print({k:len(v) for k,v in table.items()})


def cross(root,refs,source,followup):
    """Post-hoc factorial. Hold the registered scene footprint and scan total fixed."""
    from . import feature_path, joint, joint_train, protocol
    if not source or not followup:
        raise ValueError("Supply the original and follow-up model directories")
    out = dense.path(root).parent
    data = out/"data"
    destination = data/"crossed.json"
    if destination.exists():
        raise FileExistsError(destination)
    spec,trees,scales = dense.load(root)
    joint_train.configure("cuda")
    models = feature_path.Models(root,source,followup,"cuda",methods=("joint",))
    earlier = read(data/"allocation_march.json")["panels"]
    tables = defaultdict(list)
    result = {}
    for cohort in ("season","march"):
        previous = read(data/f"features_{cohort}.json")
        if previous["lock"]!=sha256(feature_path.lock_file(root)):
            raise ValueError("Unmatched feature lock")
        pos = data/("positions.json" if cohort=="march" else "seasonal_positions.json")
        coords = read(pos)["panels"]
        records = defaultdict(list)
        for c,a in inputs.roster(root,refs,cohort):
            phase = c["phase"]
            scores = dense.fuse(dense.compute(*dense.observations(a),trees[phase],scales[phase]["scale"]),
                                spec["phases"][phase]["calibration"]["normal"])
            fields,_ = models.forward(joint_train.prepare(a,phase,models.device))
            records[c["key"],c["scan_utc"]].append((c,a,{"guard":scores["guard"]},fields["joint"]))
        for (key,stamp),batch in records.items():
            for budget in ("released","fhs"):
                extra = allocate(batch,budget,("guard",))
                blocks = []
                for (c,a,scores,field),flags in zip(batch,extra,strict=True):
                    domain = a["native" if budget=="released" else "common"]
                    k = int(a[budget].sum())
                    b = protocol.proposal(a,domain,k)
                    shifted = protocol.proposal(a,domain,int(flags["guard_quota"].sum()))
                    selected = {"native":joint.select(b,None,0.)[0],"features":joint.select(b,field,1.)[0],
                                "guard_quota":flags["guard_quota"],"both":joint.select(shifted,field,1.)[0],
                                budget:a[budget]}
                    blocks.append(measure(c,a,budget,None,domain,b.ids[b.pool],selected))
                centroids = {int(k):v for k,v in coords[key][stamp].items()} if key in coords else None
                row = evaluation.scan(blocks,centroids)
                arms = row["methods"]
                if len({v["counts"]["alerts"] for v in arms.values()})!=1:
                    raise ValueError("Scan budget changed")
                ref = previous["panels"][key][budget][stamp]["methods"]
                for name,control in (("native","native"),("features","joint"),(budget,budget)):
                    if arms[name]["alarms"]!=ref[control]["alarms"]:
                        raise ValueError("Changed matched detector")
                if cohort=="march" and arms["guard_quota"]["alarms"]!=earlier[key][budget][stamp]["methods"]["guard_quota"]["alarms"]:
                    raise ValueError("Changed allocation")
                result.setdefault(key,{}).setdefault(budget,{})[stamp] = row
        print(cohort,"verified",flush=True)
    for key,budgets in result.items():
        for budget,scans in budgets.items():
            summarize(key,budget,scans,tables,crossed=True)
    labels = read(data/"strata.json")["panels"]
    tables["strata"] = strata.summarize({k:v for k,v in result.items() if k in labels},labels)
    with destination.open("x",encoding="utf8") as f:
        json.dump(dict(panels=result,independent=False),f,allow_nan=False,separators=(",",":"))
    files = {k:report.write(out,"crossed_"+k,rows) for k,rows in tables.items()}
    save(out/"crossed_summary.json",dict(dense=sha256(dense.path(root)),joint=sha256(feature_path.lock_file(root)),
        source=sha256(Path(__file__)),data=sha256(destination),files=files,independent=False,
        scope="Exploratory allocation after seeing March. Equal totals only within registered portions of each scan."))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root","refs"):
        cli.add_argument("--"+name,type=Path,required=True)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--scan-level",action="store_true")
    mode.add_argument("--cross",action="store_true")
    cli.add_argument("--source",type=Path)
    cli.add_argument("--followup",type=Path)
    args = cli.parse_args()
    if args.cross:
        cross(args.root,args.refs,args.source,args.followup)
    else:
        run(args.root,args.refs,args.scan_level)
