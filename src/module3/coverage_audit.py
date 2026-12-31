"""Post-lock diagnostics. No fitting, selection or March model inference."""
import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial import cKDTree

from module1.shortlist import top
from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import coverage_confirm as frozen, report
from .coverage_confirm import data, nets, runner


def fixed_workload(root,device):
    """Compare rankings at identical per-core workloads on development dates only."""
    nets.runtime(device)
    val = list(data.items(root,["development"]))
    spec = frozen.read_lock(root)
    guide = {key:np.asarray(value,dtype="f4") for key,value in spec["guide"].items()}
    features = {kind:nets.features(nets.stack(val,guide,kind,device)) for kind in ("guided","cubic")}
    field = nets.score(spec["selected"],None,features[spec["background"]])
    tests = dict(limited=spec["burden"]["0.01"],screen=spec["cutoffs"]["night"],
                 sensitive=spec["sensitivity"]["0.7"])
    table = []
    for q in frozen.rows(root):
        idx = q["round"]
        z = features[q["background"]]
        scores = [nets.score(idx,nets.load(idx,s,root,device),z) for s in q["seeds"]]
        avg = np.mean(scores,axis=0) if scores else nets.score(idx,None,z)
        counts = defaultdict(Counter)
        for j,(c,a,_) in enumerate(val):
            if c["phase"]!="night":
                continue
            domain = a["common"]
            ids = np.flatnonzero(domain)
            ref = a["weak"]&a["positive"]&domain
            budgets = {"fhs":int(a["fhs"].sum())}
            budgets.update({p:int((domain&(field[j]>=t)).sum()) for p,t in tests.items()})
            for mode,k in budgets.items():
                take = top(ids,avg[j].flat[ids],k,domain)
                match = take&ref
                counts[mode].update(alerts=k,exact=int(match.sum()),weak=int(ref.sum()),
                    faint=int((match&(a["frp"]<3)).sum()),bg=int((take&a["background"]).sum()),
                    edge=int((match&a["edge"]).sum()),**{c["region"]:int(match.sum())})
        if counts["fhs"]["exact"]!=q["validation"]["main"]["night"]["matched_exact"]:
            raise ValueError("Development ranking drift")
        for mode,u in counts.items():
            table.append(dict(round=idx,method=q["name"],quota=mode,**u,recall=u["exact"]/u["weak"]))
    for mode in ("fhs",*tests):
        if len({u["alerts"] for u in table if u["quota"]==mode})!=1:
            raise ValueError("Unequal workload")
    return table


def check_raw(root,cube):
    result = {}
    for phase in ("night","day"):
        folder = data.storage(root)/("example_"+phase)
        receipt = read(folder/"summary.json")["product"]
        file = folder/"fire_2km.npz"
        if (receipt["sha256"]!=sha256(file) or receipt["coverage_lock"]!=sha256(data.output(root)/"selection.json")
                or receipt["mode"]!="coverage_screen"):
            raise ValueError("Unregistered raw replay")
        with np.load(file) as grid:
            origin,col = grid["origin"]
            stamp = str(grid["scan_utc"])
            fire,score = grid["fire"],grid["score"]
            for start in range(0,fire.shape[1],128):
                i, = np.flatnonzero((cube["stamp"]==stamp)&(cube["phase"]==phase)
                                  &(cube["row"]==origin)&(cube["col"]==col+start))
                s = np.s_[:,start:start+128]
                issued = fire[s]==1
                for left,right in ((fire[s]!=255,cube["native"][i]),(issued,cube["issued"][i]),
                                   (score[s][issued],cube["score"][i][issued])):
                    np.testing.assert_array_equal(left,right)
        result[phase] = dict(scan=stamp,row=int(origin),col=int(col),shape=list(fire.shape),
                             valid=receipt["valid"],alerts=receipt["alerts"],product=receipt["sha256"])
    return result


def inspect_march(root,cube):
    """Pair saved predictions, references and the pre-existing Monitor at their actual locations."""
    dest = data.output(root)
    plan = read(dest/"split.json")
    confirmations = read(dest/"confirmation.json")
    windows = [z for z in plan["windows"] if z["role"] in ("march_other","spatial")]
    locations = defaultdict(list)
    with (dest.parent/"perturbation_monitor_pairs.csv").open(encoding="utf8") as f:
        for z in csv.DictReader(f):
            if z["stage"]=="retrospective":
                locations[z["core"]].append(z)
    totals = defaultdict(Counter)
    daily = defaultdict(Counter)
    samples = defaultdict(list)
    for i,((c,a,_),meta) in enumerate(zip(data.items(root,["march_other","spatial"]),windows,strict=True)):
        phase,stamp = c["phase"],c["scan_utc"]
        row,col = c["core"]["row"],c["core"]["col"]
        if (meta["case"]!=c or (stamp,phase,row,col)!=tuple(cube[k][i] for k in ("stamp","phase","row","col"))):
            raise ValueError("Different archive order")
        sl = np.s_[16:144,16:144]
        common = a["common"][sl]
        np.testing.assert_array_equal(cube["common"][i],common)
        ref = common&a["weak"][sl]&a["positive"][sl]
        fhs = a["fhs"][sl]
        monitor = np.zeros_like(common)
        official = np.zeros_like(common)
        for item in locations.pop(c["name"],[]):
            y,x = int(item["row_2km"])-row,int(item["col_2km"])-col
            if item["scan_utc"]!=stamp or min(y,x)<0 or max(y,x)>=128 or not common[y,x]:
                raise ValueError("Monitor support mismatch")
            monitor[y,x] = int(item["method"])
            official[y,x] = int(item["fhs"])
        np.testing.assert_array_equal(official,fhs)
        if monitor.sum()!=fhs.sum():
            raise ValueError("Monitor budget mismatch")
        arms = dict(monitor=monitor,fhs=fhs,matched=cube["matched"][i],screen=cube["issued"][i]&common)
        day = daily[phase,stamp[:10]]
        day.update(weak=int(ref.sum()))
        for arm,mask in arms.items():
            day[arm] += int((mask&ref).sum())
        for scope in ("march",meta["role"]):
            for method,flag in arms.items():
                totals[scope,phase,method].update(alerts=int(flag.sum()),exact=int((flag&ref).sum()),
                    weak=int(ref.sum()),bg=int((a["background"][sl]&flag).sum()),
                    all_reference=int((flag&a["positive"][sl]).sum()),faint=int((ref&flag&(a["frp"][sl]<3)).sum()),
                    edge=int((ref&flag&a["edge"][sl]).sum()),weak_at_zero=0 if fhs.any() else int((flag&ref).sum()))
        if phase!="night":
            continue
        y,x = np.nonzero(ref)
        history = (a["temporal"][4:,16:144,16:144]>0).sum(0)
        for iy,ix in zip(y,x,strict=True):
            samples[stamp].append(dict(row=int(row+iy),col=int(col+ix),role=meta["role"],
                weak_bin="<3" if a["frp"][iy+16,ix+16]<3 else "3-10",
                lags=">=2" if history[iy,ix]>=2 else "<2",
                cloud="edge" if a["edge"][iy+16,ix+16] else "interior",
                hit=int(arms["screen"][iy,ix]),score=float(cube["score"][i,iy,ix])))
    if locations:
        raise ValueError("Unpaired historical cores")
    outcomes = [dict(scope=k[0],phase=k[1],method=k[2],**v) for k,v in totals.items()]
    for phase,values in confirmations["march"]["main"].items():
        for arm,method in (("fhs","fhs"),("auto","screen"),("matched","matched")):
            if any(totals["march",phase,method][k]!=values[arm+"_"+k] for k in ("exact","alerts","bg","faint","edge")):
                raise ValueError("Different pooled statistics")
    groups = defaultdict(list)
    for obs in samples.values():
        coordinates = [(v["row"],v["col"]) for v in obs]
        counts = cKDTree(coordinates).query_ball_point(coordinates,2,p=np.inf,return_length=True)
        for sample,n in zip(obs,counts,strict=True):
            density = "isolated" if n==1 else ("2-4" if n<5 else ">=5")
            for factor,level in (("all","all"),("density",density),("frp",sample["weak_bin"]),
                            ("lags",sample["lags"]),("cloud",sample["cloud"]),
                            ("density_frp",density+" "+sample["weak_bin"]),
                            ("frp_lags_cloud",sample["weak_bin"]+" "+sample["lags"]+" "+sample["cloud"])):
                groups[sample["role"],factor,level].append(sample)
    transfer = []
    for (scope,factor,level),obs in sorted(groups.items()):
        matches = sum(v["hit"] for v in obs)
        transfer.append(dict(scope=scope,factor=factor,level=level,weak=len(obs),exact=matches,recall=matches/len(obs),
                             median_score=float(np.median([v["score"] for v in obs]))))
    dates = [dict(phase=phase,date=date,**u) for (phase,date),u in sorted(daily.items())]
    return outcomes,transfer,dates


def monitor_differences(dates,phase):
    values = [v for v in dates if v["phase"]==phase]
    n = len(values)
    diff = np.array([v["monitor"]-v["fhs"] for v in values])
    signs = 2*((np.arange(2**n)[:,None]>>np.arange(n))&1)-1
    return dict(added=int(diff.sum()),days=n,positive=int((diff>0).sum()),negative=int((diff<0).sum()),
                p_two_sided=float(np.mean(abs(signs@diff)>=abs(diff.sum()))))



def standardize(transfer):
    """Weight the remaining windows to match the held-out reference mixture, without modifying decisions."""
    result = {}
    for factor in ("all","frp","lags","cloud","density","density_frp","frp_lags_cloud"):
        rows = {(q["scope"],q["level"]):q for q in transfer if q["factor"]==factor}
        sample = [v for (scope,_),v in rows.items() if scope=="spatial"]
        support = [v for v in sample if ("march_other",v["level"]) in rows]
        n = sum(v["weak"] for v in support)
        if not n:
            continue
        result[factor] = dict(covered=n,excluded=sum(v["weak"] for v in sample)-n,
                held=sum(v["exact"] for v in support)/n,
                other_adjusted=sum(rows["march_other",v["level"]]["recall"]*v["weak"] for v in support)/n)
    return result


def run(root,refs,device):
    out = data.output(root)
    dest = out/"diagnostics.json"
    if dest.exists():
        raise FileExistsError(dest)
    frozen.verify(root,refs)
    with np.load(data.storage(root)/"march_scores.npz") as archive:
        cube = {k:archive[k] for k in archive.files}
    result = dict(confirmation=sha256(out/"confirmation.json"),raw=check_raw(root,cube),
                  monitor=sha256(out.parent/"perturbation_monitor_pairs.csv"),device=device,
                  code=sha256(Path(__file__)),snapshot=runner.version(),
                  scope="Post-lock diagnostics only. No March selection, fitted changes or inference.")
    methods,transfer,dates = inspect_march(root,cube)
    result["historical_monitor"] = {phase:monitor_differences(dates,phase) for phase in ("night","day")}
    result["historical_daily"] = dates
    result["standardized"] = standardize(transfer)
    work = fixed_workload(root,device)
    with TemporaryDirectory(dir=data.storage(root)) as scratch:
        tmp = Path(scratch)
        result["tables"] = {k:report.write(tmp,k,v) for k,v in dict(methods=methods,transfer=transfer,workload=work).items()}
        data.write(tmp/dest.name,result)
        for table in result["tables"]:
            (tmp/(table+".csv")).rename(out/(table+".csv"))
        (tmp/dest.name).rename(dest)
    print("Audited",sha256(dest))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root","refs"):
        cli.add_argument("--"+key,type=Path,required=True)
    cli.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    run(**vars(cli.parse_args()))
