"""Consolidated disturbance inference, seasonal sensitivity and official matched-count ledgers."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.ndimage import maximum_filter, uniform_filter
import torch

from module1 import consensus
from module1.native_validation import save
from module1.observations import FULL_SIZE
from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import (fhs_context, fhs_counts, fhs_pairing as pair, fusion, inputs, perturbation_model as model,
               perturbation_study as first, perturbation_fusion as second, report, thermal_injection as old,
               weak_target)


ARMS = ("route","nearest","bicubic","diffuse","spatial","radiant","transient","fixed")


def path(root):
    return pair.folder(root)/"perturbation_route_lock.json"


def signature(root):
    if second.signature(root)!=read(second.path(root)):
        raise ValueError("Changed fusion study")
    return dict(source=sha256(Path(__file__)),parent=sha256(second.path(root)),primary="route",
                arms=list(ARMS),scope="Exploratory only. No optimization by sensor, date or individual site.")


def neighborhood(x,valid,size):
    """Estimate evidence in a ring excluding the center, with low support shrunk toward zero."""
    def ring(field):
        return uniform_filter(field,size,mode="constant")*size**2-uniform_filter(field,3,mode="constant")*9
    return ring(np.where(valid,x,0.).astype(float))/np.maximum(16.,ring(valid.astype(float)))


def components(b,view,ctx,prior):
    valid,t = view["eligible"],view["temperature"].astype(float)
    red,nir,cirrus,swir = ctx["optical"]
    ok = np.isfinite(ctx["optical"]).all(0) & valid
    # Estimate a local reflected component, in observed band units and within one core.
    reflect = np.where(ok,.6*swir+.4*red,0.)
    t13 = np.repeat(np.repeat(view["c13_temperature"],2,0),2,1)
    color = np.where(valid,t-t13,0.)
    mean,n = weak_target.annulus(reflect,ok)
    cov,_ = weak_target.annulus(reflect*color,ok)
    mu,_ = weak_target.annulus(color,ok)
    m2,_ = weak_target.annulus(reflect**2,ok)
    slope = np.clip((cov-mu*mean)/(np.maximum(m2-mean**2,0.)+.001),0.,65.)
    reflected = np.where(ok & (n>=16),slope*np.maximum(0.,reflect-mean),0.)
    corrected = t-reflected
    signal = weak_target.ranks(corrected.flat[b.ids],b.k)
    # Support comes from local maxima outside the 3x3 center and from other same-frame sites.
    local,n = weak_target.annulus(t,valid)
    d = np.where(valid & (n>=16),corrected-local,0.)
    seen = view["temporal"][4:]>0
    hist = np.where(seen,view["temporal"][:4]*8.,0.)
    memory = np.clip(np.max(hist,axis=0),0.,8.)
    density = np.clip(d/6.,0.,1.)*(.50+.50*memory/8.)
    broader = neighborhood(density,valid,11).flat[b.ids]
    t_max = maximum_filter(np.where(valid,corrected,-np.inf),3,mode="constant",cval=-np.inf)
    peaks = neighborhood(np.where(corrected>=t_max,density,0.),valid,11).flat[b.ids]
    nearby = first.support(b,prior)
    group = 1.-np.exp(-8.*broader-25.*peaks)
    cost = (.10*reflected+.5*first.reflection(ctx["optical"],view["edge"])).flat[b.ids]
    return signal,nearby,group,np.exp(-cost)


def day(prior,stimulus,cues):
    hot,near,group,light = cues
    center = .70*prior+.15*stimulus+.15*hot
    local = .5+.5*near
    surround = .40+.60*group
    return dict(route=center*local*surround*light, diffuse=center*local*light,
                spatial=(.85*prior+.15*stimulus)*local*surround,
                radiant=(.5*prior+.5*hot)*surround*light,
                transient=center*light, fixed=(.9*prior+.1*stimulus)*(.20+.8*group)*light)


def night(instant,sequence,nuisance,historical,coverage):
    # Missing lag observations should not vote against a new source.
    history = .7*historical+.3*sequence
    immediate = .65*instant+.35*nuisance
    weight = .25+.5*coverage
    return dict(route=weight*history+(1.-weight)*immediate,
                diffuse=.5*historical+.5*instant, spatial=.60*historical+.40*nuisance,
                radiant=.65*instant+.35*historical,
                transient=np.maximum(historical,instant),fixed=.5*history+.5*immediate)


class Detector(first.Detector):
    def __init__(self,root,mode="route"):
        super().__init__(root)
        if mode not in ARMS or read(path(root))!=signature(root):
            raise ValueError("Unregistered routing experiment")
        self.arm = mode
        self.mode = "thermal_"+mode
        self.lock = sha256(path(root))

    @torch.inference_mode()
    def scores(self,b,phase,view,band,ctx):
        if not b.k:
            return dict.fromkeys(ARMS,np.empty(0))
        x = old.observed(view,ctx,phase)
        batch = x[None].repeat(3,1,1,1)
        planes = model.backgrounds(view,band,self.guide)
        for i,name in enumerate(model.BANDS[1:],1):
            bg = np.where(view["eligible"],planes[name],290.).astype("f4")
            batch[i,1] = torch.from_numpy(bg)
        def ranks(nets,sequence):
            z = torch.stack([n(batch,sequence) for n in nets]).mean(0).numpy()
            return [weak_target.ranks(a.flat[b.ids],b.k) for a in z]
        nuisance = ranks(self.current["nuisance"],True)
        if phase=="day":
            raw = weak_target.evidence(view,band,self.guide,self.day,b.ids)
            prior = .65*b.base+.35*weak_target.ranks(raw["mix_parent"],b.k)
            cues = components(b,view,ctx,prior)
            results = [day(prior,s,cues) for s in nuisance]
        else:
            previous = ranks(self.past,True)[0]
            coverage = view["temporal"][4:].mean(axis=0).flat[b.ids]
            instant = ranks(self.current["instant"],False)
            seq = ranks(self.current["sequence"],True)
            results = [night(i,s,n,previous,coverage) for i,s,n in zip(instant,seq,nuisance,strict=True)]
        return dict(results[2],nearest=results[0]["route"],bicubic=results[1]["route"])

    def select(self,raw,a,maps,domain,k,phase,win,stats):
        result = super().select(raw,a,maps,domain,k,phase,win,stats)
        stats["c13_source"] = {"nearest":"parent","bicubic":"cubic"}.get(self.arm,"guided")
        if phase=="day" and self.arm=="radiant":
            stats["c13_source"] = "parent"
        return result


def run(root,refs):
    net = Detector(root)
    out = pair.folder(root)
    rows,panels,positions,ledger,screen = [],{},[],[],[]
    for cohort,count in (("season",32),("march",312)):
        labels = read(out/"data"/("strata.json" if cohort=="march" else "weak_labels.json"))["panels"]
        groups = defaultdict(list)
        for c,a in inputs.roster(root,refs,cohort):
            if c["stage"]=="train":
                continue
            views = {k:a[k] for k in old.OBSERVED}
            ctx = fhs_context.load(root,c)
            maps = {k:a[k] for k in consensus.SOURCES}
            t,key = c["scan_utc"],c["key"]
            band = inputs.restore(a,"c13_")
            def location(y,x):
                return dict(core=c["name"],stage=c["stage"],panel=key,scan_utc=t,region=c["region"],
                            row_2km=int(y+c["window"]["row"]),col_2km=int(x+c["window"]["col"]),
                            latitude=round(float(a["lat"][y,x]),6),longitude=round(float(a["lon"][y,x]),6),
                            cloud_edge=int(a["edge"][y,x]))
            # Deployment route: inference only, no comparison or use of an official quota.
            auto = fusion.budget(maps,a["native"],int(a["released"].sum()))
            if auto.k:
                plane = np.full(auto.domain.shape,-np.inf)
                scores = net.scores(auto,c["phase"],views,band,ctx)["route"]
                plane.flat[auto.ids] = scores
                alerts = pair.choose(auto,scores)
                for y,x in zip(*np.nonzero(alerts),strict=True):
                    screen.append(dict(**location(y,x),score=float(plane[y,x])))
            # Paired audit: position and reference layers are used only after choosing every arm.
            b = fusion.budget(maps,a["common"],int(a["fhs"].sum()))
            scores = net.scores(b,c["phase"],views,band,ctx)
            flags = {name:pair.choose(b,v) for name,v in scores.items()}
            row = fhs_counts.core(c,a,flags)
            groups[key,t].append(row)
            positions.append(dict(core=c["name"],panel=key,stamp=t,k=b.k,
                                  cells={k:sorted(v) for k,v in row["methods"].items()}))
            rows.append(dict(core=c["name"],input=c["sha256"],context=sha256(fhs_context.cache_path(root,c))))
            for y,x in zip(*np.nonzero(flags["route"]|a["fhs"]),strict=True):
                rec = location(y,x)
                cell = rec["row_2km"]*FULL_SIZE+rec["col_2km"]
                ref = labels[key][t].get(str(cell))
                power = ref["frp_mw"] if ref else None
                ledger.append(dict(**rec,route=int(flags["route"][y,x]),fhs=int(a["fhs"][y,x]),
                                   viirs_association=int(bool(ref)),viirs_frp_mw=power,
                                   viirs_weak_association=int(power is not None and 0<power<10),
                                   modis_association=1 if a["modis"][y,x] else None,
                                   catalog_background=int(a["background"][y,x])))
        if sum(len(batch) for batch in groups.values())!=count:
            raise ValueError("Incomplete registered inputs")
        for (key,t),batch in groups.items():
            panels.setdefault(key,{})[t] = fhs_counts.scan(batch,labels[key][t])
        print(cohort,count,flush=True)
    tables = fhs_counts.tables(panels)
    names = dict(zip(ARMS,first.MODES,strict=True))
    back = {v:k for k,v in names.items()}
    tests = first.objectives({"daily":[dict(v,arm=names[v["arm"]]) for v in tables["daily"]]})
    tables["objectives"] = [dict(t,arm=back[t["arm"]]) for t in tests]
    tables.update(pairs=ledger,screen=screen)
    total = sum(t["alerts"] for t in tables["counts"] if t["arm"]=="route")
    if any(sum(t[k] for t in ledger)!=total for k in ("route","fhs")):
        raise ValueError("Different issued counts")
    with TemporaryDirectory(dir=out/"data") as temp:
        tmp = Path(temp)
        f = tmp/"perturbation_route_scans.json"
        payload = dict(cores=positions,panels=panels,lock=net.lock,independent=False,inputs=rows)
        f.write_text(json.dumps(payload,separators=(",",":"),allow_nan=False),encoding="utf8")
        hashes = {k:report.write(tmp,"perturbation_route_"+k,v) for k,v in tables.items()}
        save(tmp/"perturbation_route_summary.json",dict(lock=net.lock,independent=False,tables=hashes,
             scans=sha256(f),matched_per_side=total,screen=len(screen),union=len(ledger),
             all_scenes=all(t["meets_goal"] for t in tables["objectives"] if t["arm"]=="route")))
        pair.publish(tmp,out)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root","refs"):
        cli.add_argument("--"+name,type=Path,required=True)
    cli.add_argument("--freeze",action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.freeze:
        save(path(args.root),signature(args.root))
    else:
        run(args.root,args.refs)
