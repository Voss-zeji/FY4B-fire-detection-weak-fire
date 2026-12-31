"""Fixed sensitivity tests for simulated infrared responses and daytime spatial corroboration."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.ndimage import maximum_filter
import torch

from module1 import consensus
from module1.native_validation import save
from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import (fhs_counts, fhs_context, fhs_pairing as pair, fusion, inputs, perturbation_model as model,
               perturbation_study as first, report, thermal_injection as old, weak_target)


ARMS = ("fusion","replicated","interpolated","coherent","solar","localized","robust","tempered")


def path(root):
    return pair.folder(root)/"perturbation_fusion_lock.json"


def signature(root):
    first.validate(root)
    return dict(parent=sha256(first.lock(root)),code=sha256(Path(__file__)),modes=list(ARMS),
                primary="fusion",scope="Exploratory thermal disturbances; only against common-domain, equal-quota FHS.")


def daylight_cues(temp,band,ctx,view,b,prior):
    """Local consistency downweights isolated peaks. No official locations or reference fields."""
    valid,edge = view["eligible"],view["edge"]
    red,nir,cirrus,swir = ctx["optical"]
    good = np.isfinite(ctx["optical"]).all(0) & valid
    def deviation(layer):
        mean,n = weak_target.annulus(layer,good)
        return np.where(good & (n>=8),layer-mean,0.)
    red_delta,swir_delta = deviation(red),deviation(swir)
    surface = np.clip((red_delta+swir_delta)/.10,0.,1.)
    thin = np.where(good,np.clip((cirrus-.015)/.05,0.,1.),0.)
    # Bounded quality modifier, not a cloud classification.
    penalty = .50*surface+.4*thin+.25*first.reflection(ctx["optical"],edge)
    parent = np.repeat(np.repeat(band.temperature,2,0),2,1)
    color = np.where(valid,temp-parent,0.)
    expected,n = weak_target.annulus(color,valid)
    local = np.where(n>=8,color-expected,0.)
    salience = (temp+.5*local-4.*penalty).flat[b.ids]
    brightness = weak_target.ranks(salience,b.k)
    # Independent sites in a 5 x 5 stencil, with an additional single-neighbor term.
    corroboration = np.sqrt(prior*brightness)
    evidence = first.support(b,corroboration)
    mapped = np.zeros_like(temp,dtype=float)
    mapped.flat[b.ids] = corroboration
    ring = np.ones((3,3),bool)
    ring[1,1] = False
    neighbor = maximum_filter(mapped,footprint=ring,mode="constant").flat[b.ids]
    strength = .65*evidence+.35*np.minimum(1.,neighbor*2.)
    return brightness,penalty.flat[b.ids],strength


def daytime(prior,sim,brightness,penalty,support):
    proposal = .7*prior+.15*sim+.15*brightness
    clear = np.exp(-penalty)
    return {
        "fusion":proposal*clear*(.35+.65*support),
        "solar":proposal*clear,
        "coherent":proposal*(.10+.90*support),
        "localized":(.6*prior+.4*brightness)*clear*(.15+.85*support),
        "robust":prior*clear*(.1+.9*support)**2,
        "tempered":(.9*prior+.1*sim)*np.sqrt(clear)*(.60+.40*support),
    }


def night(instant,sequence,nuisance,thermal):
    transient = .5*instant+.25*sequence+.25*nuisance
    # Geometric consensus limits compensation by one exceptionally strong signal.
    agreement = np.cbrt(instant*sequence*nuisance)
    return {
        "fusion":.85*transient+.15*thermal,
        "solar":.75*instant+.25*nuisance,
        "coherent":agreement,
        "localized":.6*nuisance+.4*thermal,
        "robust":.5*agreement+.5*thermal,
        "tempered":.5*instant+.5*sequence,
    }


class Detector(first.Detector):
    def __init__(self,root,mode="fusion"):
        super().__init__(root)
        if mode not in ARMS or read(path(root))!=signature(root):
            raise ValueError("Changed fusion or unknown branch")
        self.arm = mode
        self.mode = "thermal_"+mode
        self.lock = sha256(path(root))

    @torch.inference_mode()
    def scores(self,b,phase,view,band,ctx):
        if not b.k:
            return dict.fromkeys(ARMS,np.empty(0))
        parent = old.observed(view,ctx,phase)
        batch = parent[None].repeat(3,1,1,1)
        planes = model.backgrounds(view,band,self.guide)
        for i,name in enumerate(model.BANDS[1:],1):
            values = np.where(view["eligible"],planes[name],290.).astype("f4")
            batch[i,1] = torch.from_numpy(values)
        def run(head):
            nets = self.current[head]
            maps = torch.stack([net(batch,head!="instant") for net in nets]).mean(0).numpy()
            return [weak_target.ranks(x.flat[b.ids],b.k) for x in maps]
        nuisance = run("nuisance")
        if phase=="day":
            raw = weak_target.evidence(view,band,self.guide,self.day,b.ids)
            prior = .65*b.base+.35*weak_target.ranks(raw["mix_parent"],b.k)
            cues = daylight_cues(view["temperature"],band,ctx,view,b,prior)
            trials = [daytime(prior,s,*cues) for s in nuisance]
        else:
            heat = weak_target.ranks(view["temperature"].flat[b.ids],b.k)
            trials = [night(i,s,n,heat) for i,s,n in zip(run("instant"),run("sequence"),nuisance,strict=True)]
        return dict(trials[2],replicated=trials[0]["fusion"],interpolated=trials[1]["fusion"])

    def select(self,raw,a,maps,domain,k,phase,win,stats):
        result = super().select(raw,a,maps,domain,k,phase,win,stats)
        stats["c13_source"] = {"replicated":"parent","interpolated":"cubic"}.get(self.arm,"guided")
        if phase=="day" and self.arm in ("localized","robust"):
            stats["c13_source"] = "parent"
        return result


def objectives(tables):
    # Reuse the exact pre-registered test with a transparent one-to-one renaming of the eight arms.
    aliases = dict(zip(ARMS,first.MODES,strict=True))
    names = {v:k for k,v in aliases.items()}
    days = [dict(v,arm=aliases[v["arm"]]) for v in tables["daily"]]
    return [dict(row,arm=names[row["arm"]]) for row in first.objectives({"daily":days})]


def evaluate(root,refs):
    net = Detector(root)
    out = pair.folder(root)
    panels,decisions,cache = {},[],{}
    for cohort,total in (("season",32),("march",312)):
        groups = defaultdict(list)
        for c,a in inputs.roster(root,refs,cohort):
            if c["stage"]=="train":
                continue
            b = fusion.budget({k:a[k] for k in consensus.SOURCES},a["common"],int(a["fhs"].sum()))
            ctx = fhs_context.load(root,c) if b.k else None
            if b.k:
                cache[c["name"]] = sha256(fhs_context.cache_path(root,c))
            view = {name:a[name] for name in old.OBSERVED}
            values = net.scores(b,c["phase"],view,inputs.restore(a,"c13_"),ctx)
            flags = {arm:pair.choose(b,v) for arm,v in values.items()}
            row = fhs_counts.core(c,a,flags)
            groups[c["key"],c["scan_utc"]].append(row)
            decisions.append(dict(core=c["name"],panel=c["key"],stage=c["stage"],stamp=c["scan_utc"],k=b.k,
                                  cells={name:sorted(v) for name,v in row["methods"].items()}))
        if sum(len(v) for v in groups.values())!=total:
            raise ValueError("Missing registered windows")
        labels = read(out/"data"/("strata.json" if cohort=="march" else "weak_labels.json"))["panels"]
        for (key,t),batch in groups.items():
            panels.setdefault(key,{})[t] = fhs_counts.scan(batch,labels[key][t])
        print(cohort,total,flush=True)
    tables = fhs_counts.tables(panels)
    tables["objectives"] = objectives(tables)
    with TemporaryDirectory(dir=out/"data") as directory:
        tmp = Path(directory)
        f = tmp/"perturbation_fusion_scans.json"
        payload = dict(panels=panels,cores=decisions,independent=False,lock=net.lock,contexts=cache)
        f.write_text(json.dumps(payload,allow_nan=False,separators=(",",":")),encoding="utf8")
        hashes = {k:report.write(tmp,"perturbation_fusion_"+k,v) for k,v in tables.items()}
        save(tmp/"perturbation_fusion_summary.json",dict(lock=net.lock,independent=False,scans=sha256(f),
             tables=hashes,all_scenes=all(r["meets_goal"] for r in tables["objectives"] if r["arm"]=="fusion")))
        pair.publish(tmp,out)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root","refs"):
        cli.add_argument("--"+key,type=Path,required=True)
    cli.add_argument("--freeze",action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.freeze:
        save(path(args.root),signature(args.root))
    else:
        evaluate(args.root,args.refs)
