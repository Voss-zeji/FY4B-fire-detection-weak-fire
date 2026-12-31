"""Optional day reflection-stability check with the registered spatial night route."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F

from module1 import consensus
from module1.native_validation import save
from module1.observations import FULL_SIZE
from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import (fhs_context, fhs_counts, fhs_pairing as pair, fusion, inputs, perturbation_model as model,
               perturbation_route as route, perturbation_study as first, report, thermal_injection as old, weak_target)


ARMS = ("monitor","nominal","veto")


def lock(root):
    return pair.folder(root)/"perturbation_monitor_lock.json"


def signature(root):
    if read(route.path(root))!=route.signature(root):
        raise ValueError("Unregistered fusion route")
    return dict(parent=sha256(route.path(root)),source=sha256(Path(__file__)),arms=list(ARMS),
                primary="monitor",night="spatial",independent=False,
                scope="After viewing the three trials; all options use the same preselected night head.")


def shade(view,ctx):
    """Daytime stress test. Apply the reverse of a bounded optical nuisance, not a physical retrieval."""
    red,nir,_,swir = ctx["optical"]
    valid = view["eligible"] & np.isfinite(red) & np.isfinite(nir) & np.isfinite(swir)
    surface = .5*(red+swir)
    local,n = weak_target.annulus(surface,valid)
    amount = np.clip((surface-local)/.016,0.,5.)
    return np.where(valid & (n>=16),amount,0.).astype("f4")


def counterfactual(x,amount):
    result = x.clone()
    y = torch.as_tensor(amount,dtype=x.dtype,device=x.device)[None,None]
    result[:,0:1] -= y
    result[:,2:3] -= F.interpolate(F.avg_pool2d(y,2),scale_factor=2,mode="nearest")*x[:,4:5]
    result[:,8:12] = (x[:,8:12]-.016*y).clamp_min(0.)
    return result


def objectives(daily):
    """One paired observation per UTC day and one family per method."""
    results = []
    for arm in ARMS:
        family = []
        for key in sorted(fhs_counts.MARCH_PANELS):
            rows = [t for t in daily if t["arm"]==arm and t["panel"]==key]
            if len({row["date"] for row in rows})!=10 or len(rows)!=10:
                raise ValueError("Expected exactly ten days")
            day = key.endswith("_day")
            d = [-r["background_alerts_delta"] if day else r["weak_exact_delta"] for r in rows]
            one,two = fhs_counts._permutation(d)
            family.append(dict(panel=key,arm=arm,control="fhs",objective="background_reduction" if day else "weak_gain",
                advantage=sum(d),weak_delta=sum(t["weak_exact_delta"] for t in rows),
                increase=sum(v>0 for v in d),ties=d.count(0),decrease=sum(v<0 for v in d),
                delete_min=sum(d)-max(d),delete_max=sum(d)-min(d),p_one_sided=one,p_two_sided=two))
        for field in ("p_one_sided","p_two_sided"):
            fhs_counts._holm(family,field)
        for row in family:
            row["meets_goal"] = row["advantage"]>0 and row["weak_delta"]>=0 and row["p_two_sided_holm"]<.05
        results.extend(family)
    return results


class Detector(route.Detector):
    def __init__(self,root,mode="monitor"):
        super().__init__(root,"spatial")
        if read(lock(root))!=signature(root) or mode not in ARMS:
            raise ValueError("Invalid monitoring route")
        self.mode = "thermal_"+mode
        self.arm = mode
        self.lock = sha256(lock(root))

    @torch.inference_mode()
    def scores(self,b,phase,view,band,ctx):
        if not b.k:
            return dict.fromkeys(ARMS,np.empty(0))
        if phase=="night":
            return dict.fromkeys(ARMS,super().scores(b,phase,view,band,ctx)["spatial"])
        x = old.observed(view,ctx,phase)[None]
        bg = model.backgrounds(view,band,self.guide)["guided"]
        x[0,1] = torch.as_tensor(np.where(view["eligible"],bg,290.))
        amount = shade(view,ctx)
        test = torch.cat([x,counterfactual(x,amount)])
        raw = torch.stack([net(test,True) for net in self.current["nuisance"]]).mean(0).numpy()
        original,shaded = (weak_target.ranks(v.flat[b.ids],b.k) for v in raw)
        stable = np.minimum(original,shaded)
        loss = np.clip((original-stable)/np.maximum(original,1.e-6),0.,1.)
        quality = np.exp(-.50*loss-.35*first.reflection(ctx["optical"],view["edge"]).flat[b.ids])
        # Retain a nonzero vote floor. A single optical outlier cannot erase an alert.
        return dict(monitor=(.90*b.base+.10*stable)*quality,
                    nominal=.90*b.base+.10*original,veto=b.base*(.5+.5*quality))


def run(root,refs):
    net = Detector(root)
    out = pair.folder(root)
    ledger,screen,panels,records = [],[],{},[]
    prior = out/"data/perturbation_route_scans.json"
    if sha256(prior)!=read(out/"perturbation_route_summary.json")["scans"]:
        raise ValueError("Unregistered night comparison")
    recorded = {z["core"]:z["cells"]["spatial"] for z in read(prior)["cores"]}
    for cohort,n in (("season",32),("march",312)):
        groups = defaultdict(list)
        labels = read(out/"data"/("strata.json" if cohort=="march" else "weak_labels.json"))["panels"]
        for c,a in inputs.roster(root,refs,cohort):
            if c["stage"]=="train":
                continue
            key,t = c["key"],c["scan_utc"]
            view = {k:a[k] for k in old.OBSERVED}
            ctx = fhs_context.load(root,c)
            band = inputs.restore(a,"c13_")
            maps = {k:a[k] for k in consensus.SOURCES}
            def location(y,x):
                return dict(scan_utc=t,stage=c["stage"],panel=key,region=c["region"],core=c["name"],
                            row_2km=int(c["window"]["row"]+y),col_2km=int(c["window"]["col"]+x),
                            latitude=round(float(a["lat"][y,x]),6),longitude=round(float(a["lon"][y,x]),6),
                            cloud_edge=int(a["edge"][y,x]))
            auto = fusion.budget(maps,a["native"],int(a["released"].sum()))
            if auto.k:
                s = net.scores(auto,c["phase"],view,band,ctx)["monitor"]
                selected = pair.choose(auto,s)
                values = np.full(auto.domain.shape,-np.inf)
                values.flat[auto.ids] = s
                for y,x in zip(*np.nonzero(selected),strict=True):
                    screen.append(dict(**location(y,x),score=float(values[y,x])))
            b = fusion.budget(maps,a["common"],int(a["fhs"].sum()))
            flags = {k:pair.choose(b,v) for k,v in net.scores(b,c["phase"],view,band,ctx).items()}
            row = fhs_counts.core(c,a,flags)
            if c["phase"]=="night" and any(sorted(row["methods"][k])!=recorded[c["name"]] for k in ARMS):
                raise ValueError("Night decisions no longer match the locked branch")
            groups[key,t].append(row)
            records.append(dict(core=c["name"],stamp=t,panel=key,k=b.k,
                                cells={k:sorted(v) for k,v in row["methods"].items()}))
            for y,x in zip(*np.nonzero(flags["monitor"]|a["fhs"]),strict=True):
                loc = location(y,x)
                ref = labels[key][t].get(str(loc["row_2km"]*FULL_SIZE+loc["col_2km"]))
                power = ref["frp_mw"] if ref else None
                ledger.append(dict(**loc,method=int(flags["monitor"][y,x]),fhs=int(a["fhs"][y,x]),
                                   viirs_association=int(bool(ref)),viirs_frp_mw=power,
                                   viirs_weak_association=int(power is not None and 0<power<10),
                                   modis_association=1 if a["modis"][y,x] else None,
                                   catalog_background=int(a["background"][y,x])))
        if sum(len(v) for v in groups.values())!=n:
            raise ValueError("Missing windows")
        for (key,t),batch in groups.items():
            panels.setdefault(key,{})[t] = fhs_counts.scan(batch,labels[key][t])
        print(cohort,n,flush=True)
    tables = fhs_counts.tables(panels)
    tables.update(objectives=objectives(tables["daily"]),pairs=ledger,screen=screen)
    n = sum(t["alerts"] for t in tables["counts"] if t["arm"]=="monitor")
    if any(sum(t[k] for t in ledger)!=n for k in ("method","fhs")):
        raise ValueError("Ledger does not reconcile")
    with TemporaryDirectory(dir=out/"data") as tmp:
        tmp = Path(tmp)
        f = tmp/"perturbation_monitor_scans.json"
        f.write_text(json.dumps(dict(lock=net.lock,panels=panels,cores=records,independent=False),
                                allow_nan=False,separators=(",",":")),encoding="utf8")
        tables = {k:report.write(tmp,"perturbation_monitor_"+k,v) for k,v in tables.items()}
        save(tmp/"perturbation_monitor_summary.json",dict(lock=net.lock,scans=sha256(f),tables=tables,
            screen=len(screen),union=len(ledger),matched_per_side=n,independent=False,
            scope="Exploratory post-replay route. No independent acceptance."))
        pair.publish(tmp,out)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root","refs"):
        cli.add_argument("--"+k,type=Path,required=True)
    cli.add_argument("--freeze",action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.freeze:
        save(lock(args.root),signature(args.root))
    else:
        run(args.root,args.refs)
