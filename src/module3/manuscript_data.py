"""Read-only derivations for the CPST-Fire manuscript."""

from collections import Counter, defaultdict
from datetime import datetime
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from pyproj import Transformer
import shapefile
from shapely.geometry import Point, shape
from shapely.ops import unary_union

from module1 import fhs, observations, reference
from . import multiframe_figures as pub, stage6_eval as ev


OUT = ev.f.OUT.parent.parent/"manuscript/data"
SOURCE = ev.f.OUT
SUBPIXEL = SOURCE.parent/"subpixel_bg"
FILES = ("fhs_march2024_benchmark.csv","spatial_accuracy_summary.csv","ablation_summary.csv")
CPST, BASE, SSB, CTA, FHS = ev.TARGET,"residual","subpixel",pub.CAUSAL,"official_fhs"
MODULES = (BASE,SSB,CTA,CPST)
PAPERS = ("guard_net","dcaf_paper","asfwda","leap","msstf","mtg_fta")
MODELS = (CPST,BASE,SSB,CTA,*PAPERS)
LABELS = dict(zip((BASE,SSB,CTA,CPST,FHS,*PAPERS),
    ("Baseline","+ SSB","+ CTA","CPST-Fire","FY-4B FHS","GUARD-Net","DCAF (+15 min)",
     "ASFWDA","LEAP","MSSTF","MTG-FTA"),strict=True))
PROGRESSION = ("Baseline","+ SSB","+ CTA","+ SD-SPS & Halo-Aware (CPST-Fire)")
REGIONS = ("Northern Mid-Latitude (2024)","Southeast Asia Mainland (2024)",
           "Spatial Holdout (2024)","Independent Blind (2026)")
SHORT = {CPST:"cpst",BASE:"baseline","guard_net":"guard","leap":"leap","msstf":"msstf",FHS:"fhs"}
METRICS = ("all_precision","all_recall","all_f1","joint","cell_precision","cell_all_f1",
           "cell_ge3_recall","cell_ge10_recall","op_ge3_f1","op_ge10_f1","alerts","unknown","bg",
           "all_ref","all_tp","eligible")
SPATIAL = ("all_f1","cell_all_f1","all_precision","all_recall","op_ge3_f1","op_ge10_f1")
AUDIT_FEATURES = {
    "p07_3_lap":"C07 spatial Laplacian",
    "p07_3_z":"C07 local contrast",
    "pzr_5_z":"Residual local contrast",
    "sun_dbtd_slope_per_15m":"Detrended BTD slope",
    "sun_d07_scaled1":"Detrended C07 change",
}
PANEL_GROUPS = ("final_blind","march2024","spatial2024","native2026")
NUMERIC_LIMIT = 500_000


@lru_cache
def lock():
    doc = ev.f.read(ev.EVALUATION)
    if doc["state"]!="complete" or not all(item["stage6"] for item in doc["benchmarks"].values()):
        raise ValueError("Complete locked evaluation required")
    ev.verify(ev.f.LOCK,doc["stage6_selection_sha256"])
    for path,digest in doc["outputs"].items():
        ev.verify(Path(path),digest)
    return doc


@lru_cache
def comparison():
    lock()
    return pub.index_rows(pub.read_table(SOURCE,"stage6b_comparison.csv"),
                          "dataset","layer","scheme","model","phase")


def score(dataset,model,phase="macro",scheme="fixed",layer=pub.STRICT):
    return comparison()[dataset,layer,scheme,model,phase]


@lru_cache
def corpus(group):
    cases,a,_ = ev.archive_group(group)
    path = ev.STORE/f"{group}.npz"
    ev.verify(path,lock()["caches"][str(path)])
    with np.load(path,allow_pickle=False) as z:
        a[CPST],a[CPST+"_mask"] = z[CPST],z[CPST+"_mask"]
    if a[CPST+"_mask"].shape!=a["y"].shape:
        raise ValueError(f"Different prediction support: {group}")
    return cases,a


def fhs_mask(cases,a,drop=ev.s5.md.DROP):
    # Exact start/end/grid pairs. No closest-time substitutions.
    scenes = ev.s5.ev.scenes()
    by_scan = defaultdict(list)
    for i,c in enumerate(cases):
        by_scan[datetime.fromisoformat(c["scan_utc"])].append(i)
    needed = {}
    for stamp in by_scan:
        scan = scenes[stamp][0]
        needed[(scan.subpoint,stamp.strftime("%Y%m%d%H%M%S"),
                scan.nominal_end.strftime("%Y%m%d%H%M%S"))] = scan
    files = {}
    for path in drop.rglob("*FHS*2000M*.NC"):
        parsed = fhs.FHS_NAME.fullmatch(path.name)
        if parsed and parsed.groups() in needed:
            key = parsed.groups()
            if key in files:
                raise ValueError(f"Duplicate official FHS for {key}")
            files[key] = path
    if needed.keys()!=files.keys():
        raise ValueError(f"Official FHS coverage {len(files)}/{len(needed)} registered scans")
    fire,valid = (np.zeros(len(a["y"]),bool) for _ in range(2))
    bounds = np.searchsorted(a["window"],np.arange(len(cases)+1))
    for key,scan in needed.items():
        for i in by_scan[scan.start]:
            win = observations.Window(**cases[i]["window"])
            mask,support = fhs.read_fhs(files[key],scan,win)
            sl = slice(bounds[i],bounds[i+1])
            y,x = a["row"][sl]-win.row,a["col"][sl]-win.col
            fire[sl],valid[sl] = mask[y,x],support[y,x]
    print(f"FY-4B FHS: {len(files)}/{len(needed)} scan pairs, {len(cases)} windows, "
          f"{int(valid.sum()):,}/{len(valid):,} common cells.",flush=True)
    return fire & valid,valid,len(files)


class Panel:
    def __init__(self,cases,arrays):
        self.cases,self.arrays = cases,arrays
        self.xy = np.column_stack((arrays["row"],arrays["col"]))
        self.bounds = np.searchsorted(arrays["window"],np.arange(len(cases)+1))

    def daily(self,indices,methods,support=None):
        blocks = defaultdict(list)
        for i in indices:
            c = self.cases[i]
            blocks[c["phase"],c["scan_utc"]].append(i)
        a = self.arrays
        out = {m:{"day":{},"night":{}} for m in methods}
        for (phase,stamp),windows in blocks.items():
            rows = np.concatenate([np.arange(self.bounds[i],self.bounds[i+1]) for i in windows])
            if support is not None:
                rows = rows[support[rows]]
            y,iso,xy = a["y"][rows],a["iso"][rows],self.xy[rows]
            for m in methods:
                count = ev.scan_measure(y,iso,xy,a[m+"_mask"][rows])
                out[m][phase].setdefault(stamp[:10],Counter()).update(count)
        return out


def rates(daily,phase):
    pooled = ev.score_counts(ev.combine_daily(daily["day"],daily["night"]))
    if phase=="pooled":
        return pooled
    if phase=="macro":
        return ev.macro_rates(*(ev.score_counts(daily[p]) for p in ev.PHASES),pooled)
    return ev.score_counts(daily[phase])


def paired(daily,base,cases,phase,fields=("all_f1","cell_all_f1")):
    dates,weights = ev.draws(cases)
    def sample(data,k):
        if phase=="macro":
            return sum(ev.boot_rates(ev.boot_counts(data[p],dates,weights))[k] for p in ev.PHASES)/2
        return ev.boot_rates(ev.boot_counts(data[phase],dates,weights))[k]
    row = {"bootstrap_dates":len(dates),"bootstrap_draws":len(weights)}
    for k in fields:
        n,lo,hi = ev.bounded(sample(daily,k),sample(base,k))
        a,b = rates(daily,phase)[k],rates(base,phase)[k]
        row.update({f"delta_{k}":a-b if None not in (a,b) else None,
                    f"{k}_lo":lo,f"{k}_hi":hi,f"{k}_draws_valid":n})
    return row


def fhs_benchmark(panel,support,n_files):
    out = []
    for dataset,ids in (
        ("march2024",range(len(panel.cases))),
        ("spatial2024",[i for i,c in enumerate(panel.cases) if c["role"]=="spatial"]),
    ):
        cases = [panel.cases[i] for i in ids]
        scans = len({c["scan_utc"] for c in cases})
        if scans>n_files:
            raise ValueError(f"Unverified official coverage in {dataset}")
        for domain,use in (("common_fhs",support),("locked",None)):
            daily = panel.daily(ids,(*MODELS,FHS),use)
            for phase in ("day","night","macro"):
                pair = paired(daily[CPST],daily[FHS],cases,phase) if domain=="common_fhs" else {}
                for m,d in daily.items():
                    s = rates(d,phase)
                    out.append(dict(dataset=dataset,domain=domain,phase=phase,model=LABELS[m],
                                    windows=len(cases),scans=scans,**{k:s[k] for k in METRICS},
                                    **(pair if m==CPST else {})))
    return out


def centers(cases):
    rc = np.array([(c["window"]["row"]+(c["window"]["height"]-1)/2,
                    c["window"]["col"]+(c["window"]["width"]-1)/2) for c in cases])
    mid = (reference.FULL_SIZE-1)/2
    step = reference.GEOS_HEIGHT*reference.NOMINAL_GRID_STEP_RAD
    inv = Transformer.from_crs(reference.nominal_geos_crs("1050"),4326,always_xy=True)
    lon,lat = inv.transform((rc[:,1]-mid)*step,(mid-rc[:,0])*step)
    return np.column_stack((lon,lat))


@lru_cache
def southeast_mainland():
    """Natural Earth national polygons for the mainland Southeast Asian grouping."""
    path = ev.s5.data.DOWNLOADS/"ne_10m_admin_0_countries.zip"
    with ZipFile(path) as z:
        shp,dbf = (BytesIO(z.read(next(n for n in z.namelist() if n.lower().endswith(ext))))
                   for ext in (".shp",".dbf"))
    with shapefile.Reader(shp=shp,dbf=dbf,encoding="utf8") as src:
        land = [shape(r.shape.__geo_interface__) for r in src.iterShapeRecords()
                if r.record.as_dict()["ADM0_A3"] in {"KHM","LAO","MMR","THA","VNM"}]
    if len(land)!=5:
        raise ValueError("Unexpected Natural Earth mainland country roster")
    return unary_union(land)


def region(c,lon,lat):
    role = c["role"]
    if role=="spatial":
        return REGIONS[2]
    if role=="native2026":
        return "Native 2026"
    if "final" in role:
        return REGIONS[3]
    if lat>=23.5:
        return REGIONS[0]
    return REGIONS[1] if southeast_mainland().covers(Point(lon,lat)) else "Other March 2024"


def spatial_row(panel,ix,xy,unit,group,domain,support,has_fhs):
    # The rollup is over counts on each registered scan, including one-to-one matching.
    names = (*MODELS,FHS) if has_fhs else MODELS
    value = {m:rates(counts,"pooled") for m,counts in panel.daily(ix,names,support).items()}
    g = value[CPST]
    best = max(PAPERS,key=lambda k:-1 if value[k]["all_f1"] is None else value[k]["all_f1"])
    pick = max(PAPERS,key=lambda k:-1 if value[k]["cell_all_f1"] is None else value[k]["cell_all_f1"])
    loc = xy[list(ix)].mean(0)
    row = dict(unit=unit,group=group,domain=domain,windows=len(ix),lon=loc[0],lat=loc[1],
               references=g["all_ref"],cells=g["eligible"],best_paper=LABELS[best],
               best_cell_paper=LABELS[pick])
    for m,prefix in SHORT.items():
        if m in value:
            row.update({f"{prefix}_{k}":value[m][k] for k in SPATIAL})
    row.update({f"best_paper_{k}":value[pick][k] for k in SPATIAL})
    for k,m in (("baseline",BASE),("best_paper",best),("fhs",FHS)):
        if m in value and None not in (g["all_f1"],value[m]["all_f1"]):
            row[f"delta_f1_{k}"] = g["all_f1"]-value[m]["all_f1"]
    return row


def spatial_summary(panels,support):
    out = []
    for dataset,archive in (("march2024","march"),("spatial2024","march"),
                            ("native2026","holdout"),("final_blind","final_blind")):
        panel = panels[archive]
        xy = centers(panel.cases)
        ids = [i for i,c in enumerate(panel.cases) if dataset!="spatial2024" or c["role"]=="spatial"]
        labels,grids = defaultdict(list),defaultdict(list)
        for i in ids:
            c = panel.cases[i]
            lon,lat = xy[i]
            label = region(c,lon,lat)
            cell = tuple((2*np.floor(xy[i]/2)).astype(int))
            labels[label].append(i)
            grids[cell].append(i)
            row = spatial_row(panel,(i,),xy,"window",label,"locked",None,archive=="march")
            row.update(dataset=dataset,window=c["name"],scan_utc=c["scan_utc"],phase=c["phase"],
                       grid_west=cell[0],grid_south=cell[1])
            out.append(row)
        for unit,groups in (("region",labels),("grid",grids)):
            for key,ix in sorted(groups.items()):
                for domain,use in (("locked",None),("common_fhs",support)) if archive=="march" else (("locked",None),):
                    name = str(key) if unit=="grid" else key
                    row = spatial_row(panel,ix,xy,unit,name,domain,use,archive=="march")
                    row["dataset"] = dataset
                    if unit=="grid":
                        row.update(grid_west=key[0],grid_south=key[1])
                    out.append(row)
    return out


def mechanism_rows():
    data = pub.index_rows((r for r in pub.read_table(SUBPIXEL,"validation.csv")
        if all(r[k]=="all" for k in ("phase","short_lags","md_count","cloud"))),"method")
    second = ev.f.read(SUBPIXEL/"hole3_validation.json")["overall"]
    for label,method in (("Ring11","ring11"),("SSB narrow blind spot","full"),("SSB wide blind spot","full")):
        for mode,key in (("lags_enabled","full"),("lags_disabled","noshort")):
            r = second[key] if label.endswith("wide blind spot") else data[method if method=="ring11" else key,]
            yield dict(type="rmse",dataset="clear_sky_validation",phase="pooled",model=label,mode=mode,
                       n=int(r["n"]),value=float(r["rmse"]))
    for r in pub.read_table(SOURCE,"stage6_signal_audit.csv"):
        if (r["split"],r["phase"],r["signal"])[:2]==("calibration","day") and (
            r["signal"] in AUDIT_FEATURES and r["group"] in ("center_vs_exact_1cell_halo","fire_vs_bg")
            and r["constant"]=="False"
        ):
            yield dict(type="pr_auc",dataset="calibration",phase="day",model=AUDIT_FEATURES[r["signal"]],
                       mode=r["group"],n=int(r["n_pos"]),n_negative=int(r["n_neg"]),value=float(r["pr_auc"]))


def ablation(final_panel):
    out = []
    for dataset in ("final_blind","march2024"):
        for phase in ("day","night","macro"):
            initial = score(dataset,BASE,phase)
            previous = None
            fixed = [score(dataset,m,phase) for m in MODULES]
            for label,r in zip(PROGRESSION,fixed,strict=True):
                line = dict(type="progression",dataset=dataset,phase=phase,model=label,
                            **{key:float(r[key]) if r[key] else None for key in METRICS})
                line["background_reduction"] = 1-float(r["bg"])/float(initial["bg"])
                if previous:
                    for key in ("all_f1","cell_all_f1","joint"):
                        line[f"step_delta_{key}"] = float(r[key])-float(previous[key])
                out.append(line)
                previous = r
    for r in pub.read_table(SOURCE,"stage6_val_summary.csv"):
        if r["candidate"] in MODULES or r["candidate"]=="stage6_anchored_candidate":
            if r["split"] not in ("calibration","development","cal_utc_loo"):
                continue
            name = r["candidate"] if r["candidate"] in MODULES else CPST
            if name==CPST and r["version"]!="6A-v2":
                continue
            out.append(dict(type="selection_support",dataset=r["split"],phase=r["phase"],
                            model=LABELS[name],**{k:float(r[k]) for k in METRICS if k in r and r[k]}))
    out.extend(mechanism_rows())
    ci = [r for r in pub.read_table(SOURCE,"stage6b_intervals.csv") if r["dataset"]=="final_blind"
          and r["scheme"]=="fixed" and r["phase"]=="macro" and r["layer"]==pub.STRICT
          and r["metric"] in ("all_f1","cell_all_f1") and r["baseline"] in MODELS]
    for r in ci:
        out.append(dict(type="paired_ci",dataset="final_blind",phase="macro",model=LABELS[r["baseline"]],
                        mode=r["metric"],value=float(r["delta"]),lo=float(r["lo"]),hi=float(r["hi"]),n=int(r["n"])))
    # LEAP and ASFWDA are absent from the frozen interval export. Supplement them from locked masks.
    missing = tuple(p for p in (*PAPERS,BASE,SSB,CTA) if p not in {r["baseline"] for r in ci})
    if missing:
        daily = final_panel.daily(range(len(final_panel.cases)),(CPST,*missing))
        for m in missing:
            bounds = paired(daily[CPST],daily[m],final_panel.cases,"macro")
            for key in ("all_f1","cell_all_f1"):
                out.append(dict(type="paired_ci",dataset="final_blind",phase="macro",model=LABELS[m],mode=key,
                                value=bounds[f"delta_{key}"],lo=bounds[f"{key}_lo"],hi=bounds[f"{key}_hi"],
                                n=bounds[f"{key}_draws_valid"]))
    return out


def write(name,rows):
    # Undefined rates stay blank; the CSV retains distinct zero-valued observations.
    compact = [{k:(f"{v:.6f}".rstrip("0").rstrip(".") if np.isfinite(v) else None)
                if isinstance(v,(float,np.floating)) else v for k,v in row.items()} for row in rows]
    path = OUT/name
    ev.f.table(path,compact)
    if not rows or not 0<path.stat().st_size<NUMERIC_LIMIT:
        raise ValueError(f"Manuscript data outside the byte limit: {path}")
    print(name,len(rows),path.stat().st_size,flush=True)


def main():
    panels = {group:Panel(*corpus(group)) for group in ("march","holdout","final_blind")}
    p = panels["march"]
    flags,support,scans = fhs_mask(p.cases,p.arrays)
    p.arrays[FHS+"_mask"] = flags
    write(FILES[0],fhs_benchmark(p,support,scans))
    write(FILES[1],spatial_summary(panels,support))
    write(FILES[2],ablation(panels["final_blind"]))


if __name__=="__main__":
    main()
