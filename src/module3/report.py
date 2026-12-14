"""Paired effects in cells and percentage points. Resample the same UTC dates in all arms."""

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path

import numpy as np

from module1.native_validation import save
from module1.viirs_clear_support import sha256
from module2.paired_metrics import BOOTSTRAP_DRAWS
from module2.ranking_replay import read
from . import evaluation, fusion, parent, protocol


FACTORS = {
    "exact":"reference", "weak_exact":"weak_reference","one_cell":"reference",
    "background_alerts":"background", "modis_exact":"modis_reference",
}
COMPARISONS = (
    ("sr","bicubic"),("res_sr","res_bc"),("bg_sr","bg_bc"),
    ("res_sr_bg_bc","bicubic"),("res_bc_bg_sr","bicubic"),
    ("sr","res_sr_bg_bc"),("sr","res_bc_bg_sr"),("sr_open","sr"),
    ("bicubic_open","bicubic"),("sr_open","bicubic_open"),
    ("sr_time","sr"),("bicubic_time","bicubic"),("sr_time","bicubic_time"),
    ("heat_edsr-s17","heat_bicubic"),("heat_edsr-s17","heat_native"),
    ("parent_sr","parent_bicubic"),("parent_sr","sr"),("parent_bicubic","bicubic"),
    ("parent_res_sr","parent_res_bc"),("parent_bg_sr","parent_bg_bc"),
    ("seed_edsr-s29","sr"),("seed_edsr-s41","sr"),("seed_plksr-s17","sr"),
)
INTERACTIONS = {
    "sr_interaction":{"sr":1,"res_sr":-1,"bg_sr":-1,"native":1},
    "bicubic_interaction":{"bicubic":1,"res_bc":-1,"bg_bc":-1,"native":1},
    "sr_over_bicubic_interaction":{"sr":1,"res_sr_bg_bc":-1,"res_bc_bg_sr":-1,"bicubic":1},
    "parent_sr_interaction":{"parent_sr":1,"parent_res_sr":-1,"parent_bg_sr":-1,"native":1},
}


def join(root):
    path = root.parent/"module3"
    data = path/"data"
    main,local = (read(data/f) for f in ("scans.json","within.json"))
    if (main["independent"] or local["independent"] or main["lock"]!=local["lock"]
            or main["lock"]!=sha256(path/"lock.json") or main["indexes"]!=local["indexes"]
            or local["parent"]!=sha256(Path(parent.__file__))):
        raise ValueError("Unpaired replay")
    for key,panels in main["panels"].items():
        for workload,scans in panels.items():
            for stamp,entry in scans.items():
                follow = local["panels"][key][workload][stamp]
                if any(v!=follow[k] for k,v in entry.items() if k!="methods"):
                    raise ValueError("Different reference universe")
                for arm in ("native",workload):
                    if entry["methods"][arm]!=follow["methods"][arm]:
                        raise ValueError("Native or comparator changed across iterations")
                entry["methods"].update(follow["methods"])
    return main


def weights(n):
    return np.random.default_rng(0).multinomial(n,np.full(n,1/n),size=BOOTSTRAP_DRAWS)


def median_draws(values,date_index,draws):
    """Pooled medians with each matched cell repeated its date's integer multiplicity."""
    order = np.argsort(values)
    data = np.asarray(values)[order]
    cumulative = np.cumsum(draws[:,np.asarray(date_index)[order]], axis=1)
    n = cumulative[:,-1]
    left = np.argmax(cumulative > ((n-1)//2)[:,None],axis=1)
    right = np.argmax(cumulative > (n//2)[:,None],axis=1)
    return np.where(n>0,(data[left]+data[right])/2,np.nan)


def locations(key,workload,scans,dates,draws,*,designs=None):
    # A match is specific to both the VIIRS cell and the actual scan.
    sets = {"primary":("native","bicubic","sr"),
            "within":("native","parent_bicubic","parent_sr"),
            "background":("native","bg_bc","bg_sr"),
            "residual":("native","res_bc","res_sr"),
            "expansion":("native","sr","sr_open"),
            "temporal":("native","sr","sr_time")}
    if designs is not None:
        sets = designs
    elif workload=="fhs":
        sets["official"] = (*sets["primary"],"fhs")
    for design,arms in sets.items():
        rows = []
        for stamp,r in scans.items():
            dst = [r["methods"][arm]["km"] for arm in arms]
            common = sorted(set.intersection(*(set(t) for t in dst)))
            single,boundary = set(r["single"]), set(r["boundary"])
            rows.extend((dates.index(stamp[:10]),int(cell) in single,int(cell) in boundary,
                         *[v[cell] for v in dst]) for cell in common)
        for group,col in (("all",0),("single_300s",1),("boundary",2)):
            selected = [v for v in rows if not col or v[col]]
            if not selected:
                continue
            data = np.array(selected)
            index = data[:,0].astype(int)
            med = np.median(data[:,3:],axis=0)
            boot = [median_draws(values,index,draws) for values in data[:,3:].T]
            for i,arm in enumerate(arms):
                vals = data[:,3+i]
                for j in range(i):
                    diff = vals-data[:,3+j]
                    variation = boot[i]-boot[j]
                    valid = variation[np.isfinite(variation)]
                    lo,hi = np.quantile(valid,[.025,.975])
                    yield dict(panel=key,budget=workload,design=design,subset=group,arm=arm,control=arms[j],
                               matched=len(index),dates=len(set(index)),median_km=med[i],baseline_km=med[j],
                               p90_km=np.quantile(vals,.9),baseline_p90_km=np.quantile(data[:,3+j],.9),
                               delta_km=med[i]-med[j],low=lo,high=hi,draws=len(valid),
                               paired_median_km=np.median(diff),paired_mean_km=diff.mean(),
                               closer=int((diff<0).sum()),farther=int((diff>0).sum()),unchanged=int((diff==0).sum()))


def effect(terms,by_date,draws,*,factors=FACTORS,leave_one_out=False):
    baseline = by_date["native"]
    result = {}
    for metric,den in factors.items():
        delta = np.array([sum(w*by_date[m][i][metric] for m,w in terms.items())
                          for i in range(len(baseline))],dtype=np.int64)
        reference = np.array([r[den] for r in baseline])
        support = draws@reference
        keep = support>0
        values = 100*(draws@delta)[keep]/support[keep]
        lo,hi = np.quantile(values,[.025,.975]) if len(values) else (None,None)
        result.update({metric+"_delta":int(delta.sum()),
            metric+"_pp":100*delta.sum()/reference.sum() if reference.sum() else None,
            metric+"_lo":lo,metric+"_hi":hi,metric+"_draws":len(values),
            metric+"_up":int((delta>0).sum()),metric+"_down":int((delta<0).sum())})
        if leave_one_out:
            result[metric+"_leave_min"] = int(delta.sum()-delta.max()) if len(delta)>1 else None
            result[metric+"_leave_max"] = int(delta.sum()-delta.min()) if len(delta)>1 else None
    return result


def turnover(scans,arm,control,*,subsets=("positive","weak","modis")):
    changes = Counter()
    for row in scans.values():
        current,previous = (set(row["methods"][k]["alarms"]) for k in (arm,control))
        changes["replaced"] += len(current-previous)
        for name in subsets:
            truth = set(row[name])
            changes[name+"_gained"] += len((current-previous)&truth)
            changes[name+"_lost"] += len((previous-current)&truth)
    return changes


def write(folder, name, rows):
    path = folder/(name+".csv")
    fields = list(dict.fromkeys(field for row in rows for field in row))
    with path.open("x",encoding="utf-8",newline="") as stream:
        table = csv.DictWriter(stream, fieldnames=fields)
        table.writeheader()
        for row in rows:
            table.writerow({k:round(float(v),8) if isinstance(v,(float,np.floating)) else v for k,v in row.items()})
    return sha256(path)


def task_records(root):
    """Join two locked passes only when their reference sets and native decisions agree."""
    from . import competition, task_study, task_replay
    competition.check(root)
    folder = root.parent/"module3"
    data = folder/"data"
    merged = dict(panels={},lock=sha256(task_study.path(root)),indexes={},reconstruction={})
    for cohort in ("season","march"):
        first = data/f"task_{cohort}.json"
        second = data/f"competition_{cohort}.json"
        a,b = read(first),read(second)
        index = task_replay.directory(root)/(cohort+".json")
        if (a["lock"]!=merged["lock"] or b["lock"]!=sha256(competition.file(root))
                or a["cache"]!=sha256(index) or a["independent"] or b["independent"]):
            raise ValueError("Unpaired task studies")
        merged["indexes"].update({p.name:sha256(p) for p in (first,second,index)})
        for key,budgets in a["panels"].items():
            for mode,rows in budgets.items():
                for stamp,row in rows.items():
                    other = b["panels"][key][mode][stamp]
                    if (any(row[k]!=other[k] for k in row.keys()-{"methods"}) or
                            any(row["methods"][m]!=other["methods"][m] for m in ("native",mode))):
                        raise ValueError("Competition changed the reference or comparator")
                    row["methods"].update(other["methods"])
            merged["panels"][key] = budgets
        qa = read(index)
        merged["reconstruction"][cohort] = {k:qa[k] for k in ("synthetic_rmse","max_parent_error")}
    return merged


def task_comparisons():
    pairs = [
        ("rank_weak","rank_uniform"),("rank_weak","rank_snapshot"),
        ("rank_task","rank_weak"),("rank_task","bg_task"),("rank_task","task_ungated"),
        ("rank_task","sr"),("rank_task","bicubic"),("bg_task","old_c13"),
        ("mono_uniform","rank_uniform"),("mono","mono_uniform"),("mono","mono_no_history"),
        ("mono","mono_no_space"),("mono_task","mono"),("mono_task","rank_task"),
        ("selected","selected_cubic"),("selected","selected_frozen"),("selected","selected_ranking"),
        ("selected","sr"),("selected","bicubic"),("safe","selected"),
        ("safe","safe_frozen"),("safe","safe_cubic"),("safe","safe_ranking"),
    ]
    for level in ("bg","rank","mono","light"):
        for a,b in (("frozen","cubic"),("projected_frozen","frozen"),("projected_cubic","cubic"),
                    ("task","projected_frozen"),("task","projected_cubic"),("task","radiometric"),
                    ("radiometric","projected_frozen")):
            pairs.append((level+"_"+a,level+"_"+b))
    return pairs


def joint_records(root):
    from . import joint_study, quota, feature_path
    joint_study.checked(root)
    quota.locked(root)
    feature_path.locked(root)
    data = root.parent/"module3/data"
    locks = {"joint":joint_study.path(root),"quota":quota.lock_file(root),"features":feature_path.lock_file(root)}
    result = dict(panels={},indexes={},reconstruction={},lock={k:sha256(p) for k,p in locks.items()})
    for cohort in ("season","march"):
        for prefix in locks:
            path = data/f"{prefix}_{cohort}.json"
            doc = read(path)
            if doc["independent"] or doc["lock"]!=result["lock"][prefix]:
                raise ValueError("Different joint replay identity")
            result["indexes"][path.name] = sha256(path)
            for panel,rows in doc["quality"].items():
                stats = {}
                for key in rows[0]:
                    values = [r[key] for r in rows if r[key] is not None]
                    if key.startswith("bt_"):
                        continue
                    stats[key] = dict(cores=len(values),missing=len(rows)-len(values),
                        mean=float(np.mean(values)),maximum=float(np.max(values)))
                if "bt_cells" in rows[0]:
                    total = sum(r["bt_cells"] for r in rows)
                    stats["mean_abs_bt_change_K"] = sum(r["bt_abs_sum"] for r in rows)/total
                result["reconstruction"][prefix+"_"+panel] = stats
            for panel,groups in doc["panels"].items():
                if prefix=="joint":
                    result["panels"][panel] = groups
                    continue
                for mode,scans in groups.items():
                    prior = result["panels"][panel][mode]
                    if scans.keys()!=prior.keys():
                        raise ValueError("Different scan roster")
                    for stamp,row in scans.items():
                        old = prior[stamp]
                        if (any(row[k]!=old[k] for k in row.keys()-{"methods"}) or
                                any(old["methods"][m]!=row["methods"][m] for m in ("native",mode))):
                            raise ValueError("Different native controls, cells or coverage")
                        old["methods"].update({prefix+"_"+k:v for k,v in row["methods"].items()
                                               if k not in ("native",mode)})
    return result


def joint_pairs():
    pairs = []
    for prefix in ("","quota_","features_"):
        for name in ("parent","cubic","frozen","detached","fix_frozen","selected"):
            pairs.append((prefix+"joint",prefix+name))
    pairs.extend(("joint",arm) for arm in ("fix_parent","fix_cubic","fix_detached","no_weak",
                                           "no_location","no_aux","quarter","half"))
    pairs.extend(("features_joint",arm) for arm in ("joint","features_only_feature","features_only_center",
                 "features_fix_off","features_fix_latent","features_fix_radiance","quota_joint"))
    return pairs+[("quota_joint","joint"),("quota_joint","no_location"),
                  ("features_only_center","joint"),("features_only_feature","joint")]


def summarize(root,task=False,combined=False):
    protocol.checked(root)
    manifest = joint_records(root) if combined else task_records(root) if task else join(root)
    folder = root.parent/"module3"
    comparisons = task_comparisons() if task else COMPARISONS
    controls = (("native","sr","bicubic","old_c13","bg_task","rank_task","selected","mono_uniform","safe")
                if task else ("native","bicubic","sr","parent_sr","bg_sr","res_sr"))
    interactions = {
        "ranking_task_interaction":{"rank_task":1,"rank_weak":-1,"bg_task":-1,"native":1},
        "pure_task_interaction":{"rank_task":1,"rank_radiometric":-1,"bg_task":-1,"bg_radiometric":1},
        "mono_task_interaction":{"mono_task":1,"mono":-1,"light_task":-1,"native":1},
    } if task else INTERACTIONS
    if combined:
        controls = ("native","joint","selected","quota_joint","features_joint","features_selected")
        comparisons = joint_pairs()
        interactions = {"centering_x_features":{"features_joint":1,"features_only_center":-1,
                                                "features_only_feature":-1,"joint":1}}
    tables = defaultdict(list)
    for key,panels in manifest["panels"].items():
        for budget,scans in panels.items():
            dates = sorted({s[:10] for s in scans})
            weights_by_date = weights(len(dates))
            methods = tuple(next(iter(scans.values()))["methods"])
            by_date = {m:[Counter() for _ in dates] for m in methods}
            for stamp,row in scans.items():
                values = row["methods"]
                for col in ("eligible","background","reference","weak_reference","modis_reference","alerts"):
                    if len({values[m]["counts"][col] for m in methods})!=1:
                        raise ValueError(f"Different {col} in {key}")
                for arm in methods:
                    by_date[arm][dates.index(stamp[:10])].update(values[arm]["counts"])
            for arm,group in by_date.items():
                total = Counter()
                for date,counts in zip(dates,group,strict=True):
                    total.update(counts)
                    tables["daily"].append(dict(panel=key,budget=budget,arm=arm,date=date,**{k:counts[k] for k in
                        ("alerts","reference","exact","weak_reference","weak_exact","one_cell",
                         "background","background_alerts","modis_reference","modis_exact")}))
                tables["counts"].append(dict(panel=key,budget=budget,arm=arm,**total))
            pairs = [(arm,"native") for arm in methods if arm!="native"]+list(comparisons)
            pairs.extend((arm,budget) for arm in controls)
            for arm,control in pairs:
                difference = effect({arm:1,control:-1},by_date,weights_by_date)
                swaps = turnover(scans,arm,control)
                if (swaps["positive_gained"]-swaps["positive_lost"]!=difference["exact_delta"]
                        or swaps["weak_gained"]-swaps["weak_lost"]!=difference["weak_exact_delta"]):
                    raise ValueError("Alert attribution disagreement")
                tables["effects"].append(dict(panel=key,budget=budget,arm=arm,control=control,
                                             **difference,**swaps))
            for name,terms in interactions.items():
                tables["effects"].append(dict(panel=key,budget=budget,arm=name,control="factorial",
                                              **effect(terms,by_date,weights_by_date)))
            if combined and key.endswith("_day"):
                designs = {
                    "primary":("native","parent","cubic","frozen","detached","joint"),
                    "paired":("native","joint"),"secondary":("native","quota_joint","features_joint"),
                    "features":("native","features_parent","features_cubic","features_frozen","features_detached","features_joint"),
                    "feature_pair":("native","features_joint"),"gradient":("features_detached","features_joint"),
                    "swapped":("features_fix_frozen","features_joint"),
                }
                if budget=="fhs":
                    designs["official"] = ("native","joint","features_joint","fhs")
                tables["distances"].extend(locations(key,budget,scans,dates,weights_by_date,designs=designs))
            elif task and key.endswith("_day"):
                designs = {"selected":("native","selected","selected_ranking","selected_cubic","selected_frozen"),
                           "matched":("rank_projected_cubic","rank_projected_frozen","rank_radiometric","rank_task"),
                           "main":("native","bg_task","rank_weak","rank_task"),
                           "safe":("native","safe","mono_uniform")}
                if budget=="fhs":
                    designs["official"] = ("native","bicubic","sr","selected","fhs")
                tables["distances"].extend(locations(key,budget,scans,dates,weights_by_date,designs=designs))
            elif key in ("S-NPP_day","NOAA-20_day"):
                tables["distances"].extend(locations(key,budget,scans,dates,weights_by_date))
    if task or combined:
        prefix = "joint_" if combined else "task_"
        outputs = {prefix+name:write(folder,prefix+name,rows) for name,rows in tables.items()}
        save(folder/(prefix+"summary.json"),dict(independent=False,lock=manifest["lock"],replay=manifest["indexes"],
             reconstruction=manifest["reconstruction"],effects=interactions,files=outputs,
             bootstrap=dict(draws=BOOTSTRAP_DRAWS,unit="UTC date",seed=0),
             report=sha256(Path(__file__)),evaluator=sha256(Path(evaluation.__file__))))
        print({k:len(v) for k,v in tables.items()})
        return
    for key,qa in manifest["reconstruction"].items():
        for method in ("bicubic",fusion.SR):
            n = qa["common07"]
            tables["thermal"].append(dict(panel=key,method=method,n=n,native=qa["native"],
                rmse_K=(qa[method+"_sse"]/n)**.5,bias_K=qa[method+"_bias"]/n))
    outputs = {name:write(folder,name,rows) for name,rows in tables.items()}
    save(folder/"summary.json",dict(independent=False,lock=manifest["lock"],replay=manifest["indexes"],
        cohorts={f:sha256(folder/"data"/f) for f in ("scans.json","within.json")},
        effects=INTERACTIONS,files=outputs,bootstrap=dict(draws=BOOTSTRAP_DRAWS,unit="UTC date",seed=0),
        report=sha256(Path(__file__)),evaluator=sha256(Path(evaluation.__file__)),
        scope="All counts are per native cell per scan. Paired denominators, not independent validation. "
              "Distance intervals are differences of pooled medians on joint matches within each design."))
    print({k:len(v) for k,v in tables.items()})


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,required=True)
    study = cli.add_mutually_exclusive_group()
    study.add_argument("--task",action="store_true")
    study.add_argument("--joint",action="store_true")
    args=cli.parse_args()
    summarize(args.root,args.task,args.joint)
