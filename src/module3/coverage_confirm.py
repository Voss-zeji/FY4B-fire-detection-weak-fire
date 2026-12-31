"""Validation ledger, frozen single March evaluation and native autonomous screening."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from itertools import islice
import time

import numpy as np

from module1 import shortlist
from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import (coverage_data as data, coverage_figure, coverage_metrics as metrics,
               coverage_models as nets, coverage_run as runner, fhs_context,
               fusion, inputs, perturbation_model as sim, report)


def choose(results):
    def merit(q):
        u = q["validation"]["main"]["night"]
        value = u["auto_recall"]
        return (value<=.50, q["cost"] if value>.50 else -value, u["auto_alerts"],q["round"])
    return min(results,key=merit)


def choose_day(results):
    keep = []
    for row in results:
        v = row["validation"]["main"]["day"]
        if v["auto_bg"]<=v["fhs_bg"] and v["auto_exact"]>=v["fhs_exact"] and v["auto_near"]>=v["fhs_near"]:
            keep.append((-v["auto_exact"],-v["auto_near"],v["auto_alerts"],row["round"]))
    if not keep:
        raise ValueError("No autonomous day method passes the validation safeguards")
    index = min(keep)[3]
    return next(row for row in results if row["round"]==index)


def rows(root):
    out = data.output(root)
    result = []
    for i in range(1,len(nets.NAMES)+1):
        if i==17:
            continue  # retained for audit only, 603a59c used edge rather than the prescribed phase
        path,fig = runner.records(root,i)
        if not path.exists():
            break
        extra,extra_image = runner.records(root,i,"_replicate")
        if extra.exists():
            path,fig = extra,extra_image
        row = read(path)
        if (row["figure"]!=sha256(fig) or row["split"]!=sha256(out/"split.json")
                or row["round"]!=i or row["name"]!=nets.NAMES[i-1]):
            raise ValueError("Unregistered validation")
        for seed in row["seeds"]:
            if seed["sha256"]!=sha256(data.storage(root)/seed["file"]):
                raise ValueError("Changed weights")
        result.append(row)
    return result


def ledger(root,results,tmp):
    by_round,by_stratum,traces,seed_rows,sweeps = [],[],[],[],[]
    for row in results:
        e = row["validation"]
        tag = dict(round=row["round"],method=row["name"],background=row["background"])
        for phase,u in e["main"].items():
            by_round.append(dict(**tag,phase=phase,elapsed=row["elapsed"],cutoff=row["cutoffs"][phase],
                  **{k:u[k] for k in ("weak","eligible","cap","zero_k_weak","fhs_alerts","fhs_exact",
                     "fhs_recall","matched_exact","matched_recall","matched_bg","auto_alerts","auto_exact",
                     "auto_recall","auto_near","auto_bg","auto_at_zero","faint_ref","auto_faint","low_ref",
                     "auto_low","edge_ref","auto_edge","auto_native_alerts")}))
        for s in e["strata"]:
            by_stratum.append(dict(**tag,**s))
        for seed in row["seeds"]:
            seed_rows.append(dict(**tag,**{k:v for k,v in seed.items() if k not in ("curve","night","cutoffs")},
                              night_recall=seed["night"]["auto_recall"],night_bg=seed["night"]["auto_bg"]))
            for point in seed["curve"]:
                traces.append(dict(**tag,seed=seed["seed"],**point))
        for name in ("sweep","bounded"):
            for point in row[name]:
                sweeps.append(dict(**tag,calibration_target=name,**point))
    return {k:report.write(tmp,k,v) for k,v in (("ledger",by_round),("strata",by_stratum),
                  ("curves",traces),("seeds",seed_rows),("operating_points",sweeps))}


def identity():
    modules = (data,nets,metrics,runner,sim,fhs_context,inputs)
    return {p.name:sha256(p) for p in (Path(__file__),*(Path(m.__file__) for m in modules))}


def select(root,refs):
    out = data.output(root)
    dest = out/"selection.json"
    if dest.exists() or len(rows(root))!=len(nets.NAMES)-1:
        raise ValueError("Check the existing lock and all registered rounds")
    if data.split(root,refs)!=read(out/"split.json"):
        raise ValueError("Changed inputs")
    records = rows(root)
    for record in records:
        if record["round"]==13:
            early = read(runner.records(root,4)[0])
            for old,new in zip(early["seeds"],record["seeds"]):
                if old["curve"]!=new["curve"][:len(old["curve"])]:
                    raise ValueError("The extension did not use identical early data and hyperparameters")
    winner = choose(records)
    day = choose_day(records)
    index = winner["round"]
    if day["guide"]!=winner["guide"]:
        raise ValueError("Different background fits")
    if any(v["seeds"] and len(v["seeds"])!=3 for v in (day,winner)):
        raise ValueError("Replicate the best learned candidate with seed 71 before selection")
    with TemporaryDirectory(dir=data.storage(root)) as work:
        tmp = Path(work)
        tables = ledger(root,records,tmp)
        image = tmp/"overview.png"
        image.write_bytes(coverage_figure.overview(records,index))
        policies = {str(s["target"]):s["threshold"] for s in winner["sweep"]}
        small = {str(s["target"]):s["threshold"] for s in winner["bounded"]}
        plan = dict(selected=index,method=winner["name"],background=winner["background"],
                    day=dict(index=day["round"],method=day["name"],background=day["background"],weights=day["seeds"]),
                    guide=winner["guide"],cutoffs=dict(day=day["cutoffs"]["day"],night=winner["cutoffs"]["night"]),sensitivity=policies,
                    burden=small,weights=winner["seeds"],snapshot=runner.version(),tables=tables,
                    train_eval_split=sha256(out/"split.json"),sources=identity(),figure=sha256(image),
                    rounds={p.name:sha256(p) for p in sorted(out.glob("round*.json"))},
                    threshold_goal=.60,success="night auto_recall > 0.50 on the full common domain",
                    scope="Historical confirmation only; no claim of independent generalization.")
        for f in tmp.iterdir():
            f.rename(out/f.name)
        data.write(dest,plan)
    print("Frozen",index,day["round"],plan["cutoffs"],sha256(dest),flush=True)


def read_lock(root):
    out = data.output(root)
    spec = read(out/"selection.json")
    if (spec["sources"]!=identity() or spec["train_eval_split"]!=sha256(out/"split.json")
            or spec["rounds"]!={p.name:sha256(p) for p in sorted(out.glob("round*.json"))}):
        raise ValueError("Changed decision rule")
    return spec


class Detector:
    family = "coverage"
    threshold = True

    def __init__(self,root,mode="screen"):
        self.mode = mode
        self.spec = read_lock(root)
        self.index = self.spec["selected"]
        self.lock = sha256(data.output(root)/"selection.json")
        self.day = self.spec["day"]
        self.models = {}
        for p in ("day","night"):
            branch = self.day if p=="day" else self.spec
            index = self.day["index"] if p=="day" else self.index
            self.models[p] = [nets.load(index,v,root,"cpu") for v in branch["weights"]] or [None]
        self.guide = {k:np.array(v,dtype="f4") for k,v in self.spec["guide"].items()}
        self.cutoffs = dict(self.spec["cutoffs"])
        if mode=="limited":
            self.cutoffs["night"] = self.spec["burden"]["0.01"]
        elif mode in ("sensitive","broad"):
            self.cutoffs["night"] = self.spec["sensitivity"]["0.7" if mode=="sensitive" else "0.8"]
        elif mode!="screen":
            raise ValueError("Unknown operating point")

    def score(self,rows):
        result = [None]*len(rows)
        for phase in ("day","night"):
            index = self.day["index"] if phase=="day" else self.index
            kind = self.day["background"] if phase=="day" else self.spec["background"]
            ids = [j for j,(c,_,_) in enumerate(rows) if c["phase"]==phase]
            for start in range(0,len(ids),8):
                part = ids[start:start+8]
                z = nets.features(nets.stack([rows[j] for j in part],self.guide,kind,"cpu"))
                mean = np.mean([nets.score(index,net,z) for net in self.models[phase]],axis=0)
                for j,v in zip(part,mean,strict=True):
                    result[j] = v
        return result

    def select(self,raw,a,maps,domain,k,phase,stats,*,window):
        ctx = fhs_context.thermal(raw.scan,window,(8,13,14),None)[0]
        ctx["optical"] = a["reflectance"] if phase=="day" else np.full((4,*domain.shape),np.nan)
        view = {key:a[key] for key in ("eligible","edge","temporal")}
        view["temperature"] = raw.c07.temperature
        view.update({"c13_"+name:value for name,value in vars(raw.c13).items()})
        plane = self.score([({"phase":phase},view,ctx)])[0]
        b = fusion.budget(maps,domain,k)
        native = fusion.selection(b,{},"native",0.)[0]
        cut = self.cutoffs[phase]
        stats.update(coverage_lock=self.lock,pool=int(domain.sum()),cutoff=cut,
                     selected_round=self.day["index"] if phase=="day" else self.index)
        return domain & (plane>=cut),plane,native



def by_date(daily,phase):
    """Paired UTC-day bootstrap. Resample whole dates, then divide total hits by total references."""
    rows = [d for d in daily if d["phase"]==phase]
    def field(key):
        return np.array([d[key] for d in rows],dtype="i8")
    n = len(rows)
    if n<2 or not field("weak").sum():
        return dict(days=n,interval=None)
    weights = np.random.default_rng(19).multinomial(n,np.full(n,1/n),size=10000)
    support = weights@field("weak")
    take = support>0
    def ci(numerator):
        return np.quantile((weights@numerator)[take]/support[take],[.025,.975]).tolist()
    hits,weak = field("auto_exact"),field("weak")
    denom = weak.sum()-weak
    leave = (hits.sum()-hits)[denom>0]/denom[denom>0]
    return dict(days=n,dates_with_support=int((weak>0).sum()),seed=19,draws=len(weights),
                valid=int(take.sum()),auto=ci(hits),matched_minus_fhs=ci(field("matched_exact")-field("fhs_exact")),
                leave_one_day_out=[float(leave.min()),float(leave.max())])


def predict(root,detector,roles):
    """Stream the high-dimensional inputs, keeping only compact evaluation fields."""
    stream = data.items(root,roles)
    records,values = [],[]
    while batch:=list(islice(stream,8)):
        for (c,a,_),s in zip(batch,detector.score(batch),strict=True):
            b = {k:a[k] for k in ("native","common","positive","weak","fhs","frp","edge","background","modis")}
            b["temporal"] = a["temporal"]>0
            records.append((c,b,None))
            values.append(s)
    return records,values


def validate(root,refs):
    nets.runtime("cpu")
    detector = Detector(root)
    records,values = predict(root,detector,["development"])
    result = runner.assess(records,values,detector.cutoffs)
    registered = rows(root)
    for phase,winner in (("day",choose_day(registered)),("night",choose(registered))):
        u = result["main"][phase]
        expected = winner["validation"]["main"][phase]
        delta = {k:(v,expected[k]) for k,v in u.items() if v!=expected[k]}
        print(phase,"CPU validation versus training device",delta,flush=True)
        if delta:
            raise ValueError("Inspect device drift before confirmation")
    return result


def screen_cases(records,values,thresholds):
    """One reproducible closest-to-threshold miss or gain per type, phase and scan."""
    cases = {}
    for (c,a,_),score in zip(records,values,strict=True):
        cut = thresholds[c["phase"]]
        ref = a["common"]&a["positive"]&a["weak"]
        masks = {"miss":ref&(score<cut),"gain":ref&(score>=cut)&~a["fhs"],
                 "lost_fhs":ref&(score<cut)&a["fhs"],"background":a["common"]&a["background"]&(score>=cut)}
        for kind,mask in masks.items():
            if not mask.any():
                continue
            key = c["scan_utc"],c["phase"],kind
            indices = np.flatnonzero(mask)
            i,j = np.unravel_index(indices[np.argmin(abs(score.flat[indices]-cut))],mask.shape)
            distance = abs(float(score[i,j])-cut)
            if key in cases and cases[key]["margin"]<=distance:
                continue
            cases[key] = dict(scan=key[0],phase=key[1],kind=kind,region=c["region"],
                              row=int(i+c["window"]["row"]),col=int(j+c["window"]["col"]),
                              frp_mw=float(a["frp"][i,j]) if ref[i,j] else None,edge=bool(a["edge"][i,j]),
                              past=int(a["temporal"][4:,i,j].sum()),fhs=bool(a["fhs"][i,j]),
                              score=float(score[i,j]),threshold=cut,margin=distance)
    return list(cases.values())


def archive(path,records,values,cuts):
    cells = {k:[] for k in ("score","native","common","issued","matched","stamp","phase","row","col")}
    for (c,a,_),score in zip(records,values,strict=True):
        ids = np.flatnonzero(a["common"])
        k = int(a["fhs"].sum())
        match = shortlist.top(ids,score.flat[ids],k,a["common"])
        sl = np.s_[16:144,16:144]
        for field,array in (("score",score),("native",a["native"]),("common",a["common"]),
                            ("issued",a["native"]&(score>=cuts[c["phase"]])),("matched",match)):
            cells[field].append(array[sl])
        if a["native"][sl].sum()!=a["native"].sum() or match.sum()!=k:
            raise ValueError("Incomplete core")
        for key,value in (("stamp",c["scan_utc"]),("phase",c["phase"]),("row",c["core"]["row"]),("col",c["core"]["col"])):
            cells[key].append(value)
    with path.open("xb") as f:
        np.savez_compressed(f,**cells)


def confirm(root,refs):
    dest = data.output(root)
    lock = dest/"confirmation.json"
    score_file = data.storage(root)/"march_scores.npz"
    if lock.exists() or score_file.exists():
        raise FileExistsError("Confirmation already evaluated. Use --action verify.")
    start = time.perf_counter()
    detector = Detector(root)
    spec = detector.spec
    plan = read(dest/"split.json")
    if data.split(root,refs)!=plan:
        raise ValueError("Frozen inputs changed")
    validate(root,refs)
    spatial = {z["case"]["name"] for z in plan["windows"] if z["role"]=="spatial"}
    records,values = predict(root,detector,["spatial","march_other"])
    subset = [i for i,(c,_,_) in enumerate(records) if c["name"] in spatial]
    if len(records)!=312 or len(subset)!=71:
        raise ValueError("Incomplete evaluation")
    result = dict(selection=detector.lock,snapshot=runner.version(),device="cpu",independent=False,
                  cutoffs=detector.cutoffs)
    tables = {name:[] for name in ("summary","thresholds","daily","breakdown")}
    tables["cases"] = screen_cases(records,values,detector.cutoffs)
    for group,ix in (("march",range(len(records))),("spatial",subset)):
        examples,scores = [records[i] for i in ix],[values[i] for i in ix]
        res = runner.assess(examples,scores,detector.cutoffs)
        for phase,u in res["main"].items():
            if u["matched_alerts"]!=u["fhs_alerts"] or u["matched_exact"]>u["cap"]:
                raise ValueError("Invalid matched budget")
            tables["summary"].append(dict(scope=group,phase=phase,**u))
        for table,field in (("daily","daily"),("breakdown","strata")):
            tables[table].extend(dict(scope=group,**u) for u in res[field])
        res["bootstrap"] = {p:by_date(res["daily"],p) for p in res["main"]}
        for policy in ("sensitivity","burden"):
            sequence = [(float(t),q) for t,q in spec[policy].items()]
            for entry in runner.curve(examples,scores,sequence):
                tables["thresholds"].append(dict(scope=group,calibration=policy,**entry))
        result[group] = res
    with TemporaryDirectory(dir=data.storage(root)) as work:
        tmp = Path(work)
        result["tables"] = {k:report.write(tmp,k,v) for k,v in tables.items()}
        cube = tmp/score_file.name
        archive(cube,records,values,detector.cutoffs)
        result["archive"] = sha256(cube)
        result["seconds"] = round(time.perf_counter()-start,2)
        data.write(tmp/lock.name,result)
        cube.rename(score_file)
        for table in tables:
            (tmp/(table+".csv")).rename(dest/(table+".csv"))
        (tmp/lock.name).rename(lock)
    print("Completed",sha256(lock),result["seconds"],flush=True)


def verify(root,refs):
    dest = data.output(root)
    spec = read_lock(root)
    result = read(dest/"confirmation.json")
    if (data.split(root,refs)!=read(dest/"split.json") or result["selection"]!=sha256(dest/"selection.json")
            or result["archive"]!=sha256(data.storage(root)/"march_scores.npz")
            or spec["figure"]!=sha256(dest/"overview.png") or len(rows(root))!=len(nets.NAMES)-1):
        raise ValueError("Changed dataset, decisions or outputs")
    for name,checksum in (spec["tables"]|result["tables"]).items():
        if sha256(dest/(name+".csv"))!=checksum:
            raise ValueError("Changed table "+name)
    print("Verified",result["selection"],sha256(dest/"confirmation.json"))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    actions = dict(init=data.freeze,select=select,validate=validate,confirm=confirm,verify=verify)
    cli.add_argument("--action",required=True,choices=actions)
    for key in ("root","refs"):
        cli.add_argument("--"+key,type=Path,required=True)
    args = cli.parse_args()
    actions[args.action](args.root,args.refs)
