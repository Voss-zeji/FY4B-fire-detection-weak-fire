"""Paired replay on frozen support. References are applied after all arms have selected K cells."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from module1 import shortlist
from module1.compare import one_cell_hits
from module1.daylight_calibration import codes
from module1.observations import FULL_SIZE
from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import fusion, parent, position, protocol, replay


ARMS = (*fusion.ARMS, "seed_edsr-s29","seed_edsr-s41","seed_plksr-s17")
SUBSETS = ("positive","weak","modis","edge","close_time","high")


def predict(b, fields, gain, local=False):
    """Proposals, explicit quota and ranked outputs only. No catalog argument."""
    original = b.ids[b.pool]
    results = {}
    if local:
        for arm in parent.ARMS:
            results[arm] = parent.select(b,fields,arm,gain)[0],original
        results["native"] = fusion.selection(b,fields,"native",gain)[0],original
        return results
    for arm in ARMS:
        ids, values = fusion.score(b,fields,arm,gain)
        selected = shortlist.top(ids,values,b.k,b.domain)
        if arm.endswith("_open"):
            if not np.isin(original,ids).all():
                raise ValueError("Expansion removed native proposals")
        elif not np.array_equal(original,ids):
            raise ValueError("Unexpected change in the fixed union")
        results[arm] = selected, ids
    return results


def score_core(c,a,fields,support,workload,gain,local=False,*,ranked=None):
    domain = a["common" if workload=="fhs" else "native"]
    k = int(a[workload].sum())
    b = protocol.proposal(a,domain,k)
    if ranked is None:
        flags = predict(b,fields,gain,local)
    else:
        original = b.ids[b.pool]
        flags = {arm:(shortlist.top(original,scores,k,domain),original) for arm,scores in ranked.items()}
    flags[workload] = a[workload], None
    base = np.zeros_like(domain)
    base.flat[b.ids[b.pool]] = True
    win,truth = c["window"],{}
    for key in SUBSETS:
        mask = domain & a[key]
        if key not in ("positive","modis"):
            mask &= a["positive"]
        truth[key] = codes(mask,win)
    positive = domain & a["positive"]
    weak = positive & a["weak"]
    stats = dict(cores=1, alerts=k, eligible=int(domain.sum()), background=int((a["background"] & domain).sum()),
                 reference=len(truth["positive"]), weak_reference=len(truth["weak"]),
                 modis_reference=len(truth["modis"]), edge_reference=len(truth["edge"]),
                 near_time_reference=len(truth["close_time"]), zero_budget=int(k==0),
                 weak_zero_budget=0 if k else len(truth["weak"]), native_pool=int(base.sum()),
                 valid07=int((domain & support["07"]).sum()), valid13=int((domain & support["13"]).sum()),
                 valid_history=int((domain & (a["temporal"][4:]>0).any(0)).sum()))
    outputs, coord = {}, {}
    for name,(chosen,ids) in flags.items():
        if np.any(chosen & ~domain) or chosen.sum()!=k:
            raise ValueError("Unmatched alert budget")
        row = dict(stats,background_alerts=int((chosen & a["background"]).sum()))
        if ids is not None:
            row.update(pool=len(ids),pool_hits=int(positive.flat[ids].sum()),pool_weak=int(weak.flat[ids].sum()),
                       outside=int((chosen & ~base).sum()),outside_hits=int((chosen & ~base & positive).sum()),
                       outside_weak=int((chosen & ~base & weak).sum()))
        alarms = codes(chosen,win)
        coord.update({code:(float(lat),float(lon)) for code,lat,lon in
                      zip(alarms,a["lat"][chosen],a["lon"][chosen],strict=True)})
        outputs[name] = dict(counts=row,alarms=alarms)
    return dict(truth=truth,methods=outputs,coord=coord,region=c["region"],stage=c["stage"])


def scan(items,centroids):
    """Recompute cardinality and distances on the full scan, including K=0 cores."""
    truth = {key:set(v for row in items for v in row["truth"][key]) for key in SUBSETS}
    xy = lambda cells: np.column_stack(divmod(np.array(sorted(cells),dtype=np.int64),FULL_SIZE))
    ref = truth["positive"]
    if centroids is not None:
        centroids = {cell:centroids[cell] for cell in ref}
    coord = {cell:pair for row in items for cell,pair in row["coord"].items()}
    result = {}
    for name in items[0]["methods"]:
        blocks = [r["methods"][name] for r in items]
        alerts = {v for row in blocks for v in row["alarms"]}
        stats = Counter()
        for row in blocks:
            stats.update(row["counts"])
        if stats["alerts"]!=len(alerts) or stats["reference"]!=len(ref) or stats["modis_reference"]!=len(truth["modis"]):
            raise ValueError("Duplicate core or missing support")
        near = one_cell_hits(xy(ref),xy(alerts))
        stats.update(dict(exact=len(ref & alerts),one_cell=near, weak_exact=len(truth["weak"] & alerts),
            modis_exact=len(truth["modis"] & alerts),modis_one_cell=one_cell_hits(xy(truth["modis"]),xy(alerts)),
            edge_exact=len(truth["edge"] & alerts), near_time_exact=len(truth["close_time"] & alerts)))
        distances = {}
        if centroids is not None:
            distances = position.match(centroids,{cell:coord[cell] for cell in alerts})
            if len(distances) != near:
                raise ValueError("Nonmaximal assignment for centroid distances")
        result[name] = dict(counts=dict(stats),alarms=sorted(alerts),km=distances)
    return dict(methods=result, positive=sorted(ref), weak=sorted(truth["weak"]),modis=sorted(truth["modis"]),
                region="+".join(sorted({r["region"] for r in items})),stage=items[0]["stage"],
                single=[v for v,p in (centroids or {}).items() if p[2]],
                boundary=[v for v,p in (centroids or {}).items() if p[3]])


def check_control(rows,prior,workload):
    for arm in ("native",workload):
        old = prior["methods"]["vote" if arm=="native" else workload]
        for metric in ("eligible","background","alerts","reference","exact","one_cell","weak_reference",
                       "weak_exact","edge_exact","modis_reference","modis_exact","modis_one_cell","background_alerts"):
            n = sum(rec["methods"][arm]["counts"][metric] for rec in rows.values())
            if n!=old[metric]:
                raise ValueError(f"Original {arm} changed for {metric}: {n} vs {old[metric]}")


def run(root,refs,local=False):
    lock = protocol.checked(root)
    data = root.parent/"module3/data"
    output = data/("within.json" if local else "scans.json")
    if output.exists():
        raise FileExistsError(output)
    if (sha256(data/"positions.json") != lock["positions"] or sha256(data/"temperatures/season.json")!=lock["season"]
            or sha256(root/"native/shortlist.json")!=lock["native_record"]):
        raise ValueError("Changed training, reference or baseline")
    centroids = read(data/"positions.json")["panels"]
    prior = read(root/"native/shortlist.json")["panels"]
    index = {k:sha256(data/"temperatures"/(k+".json")) for k in ("season","march")}
    protocol.verify_models(read(data/"temperatures/march.json")["bindings"]["models"],lock)
    panels,qa = {},defaultdict(Counter)
    for cohort in ("season","march"):
        group = defaultdict(lambda:defaultdict(list))
        for i,(c,a,planes) in enumerate(replay.cases(root,refs,cohort),1):
            key = c["key"]
            fields, support = protocol.signals(a,planes)
            mask = a["native"] & support["07"]
            for name in ("bicubic",fusion.SR):
                diff = planes["07_"+name][mask].astype(float)-a["temperature"][mask]
                qa[key].update({name+"_sse":float(diff@diff),name+"_bias":float(diff.sum())})
            qa[key].update(common07=int(mask.sum()),native=int(a["native"].sum()))
            for kind in ("fhs","released"):
                row = score_core(c,a,fields,support,kind,lock["gain"][c["phase"]],local)
                group[key,kind][c["scan_utc"]].append(row)
            if i%40==0:
                print(cohort,i,flush=True)
        for (key,kind),scans in group.items():
            rows = {}
            for stamp,items in scans.items():
                refs_xy = None
                if key in position.PANELS:
                    refs_xy = {int(k):v for k,v in centroids[key][stamp].items()}
                rows[stamp] = scan(items,refs_xy)
            if kind in prior[key]:
                check_control(rows,prior[key][kind],kind)
            panels.setdefault(key,{})[kind] = rows
            print(key,kind,len(rows),"scans",flush=True)
    payload = dict(lock=sha256(protocol.path(root)),source=sha256(Path(__file__)),indexes=index,panels=panels,
                   reconstruction=qa,independent=False)
    if local:
        payload["parent"] = sha256(Path(parent.__file__))
    with output.open("x",encoding="utf-8") as stream:
        json.dump(payload, stream, separators=(",",":"), allow_nan=False)
    print("scans",sha256(output),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("root","refs"):
        cli.add_argument("--"+name,type=Path,required=True)
    cli.add_argument("--within-parent",action="store_true")
    args=cli.parse_args()
    run(args.root,args.refs,args.within_parent)
