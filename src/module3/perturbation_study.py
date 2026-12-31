"""Only paired FHS counts. Two objectives: more night weak associations and fewer day background alerts."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.ndimage import convolve
import torch

from module1 import consensus
from module1.native_validation import save
from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import (fhs_context, fhs_counts, fhs_pairing as pair, fusion, guided_background,
               inputs, perturbation_model as model, protocol, report, thermal_injection as old,
               weak_target)


MODES = ("integrated","parent","cubic","simulation","instant","unassisted","compact","balanced")
PRIMARY = "integrated"


def source(root):
    out = pair.folder(root)
    files = [Path(__file__),Path(model.__file__),Path(old.__file__),Path(fhs_counts.__file__),
             out/"perturbation_fit.json",out/"fhs_injection_lock.json",out/"fhs_weather_lock.json",
             out/"target_heat_fit.json",out/"guide_fit.json",root/"native/shortlist_lock.json"]
    return {f.name:sha256(f) for f in files}


def lock(root):
    return pair.folder(root)/"perturbation_lock.json"


def protocol_record(root):
    pair.checked(root,"weather",deployment=True)
    return dict(source=source(root),primary=PRIMARY,arms=list(MODES),bands=list(model.BANDS),
                scope="Only FHS paired comparisons; exploratory registered-date replays. "
                "Day: fewer catalog-background alerts with no decrease in weak associations. "
                "Night: more sub-10 MW associations. Exact two-sided day sign flips with Holm over four panels.")


def validate(root):
    if read(lock(root))!=protocol_record(root):
        raise ValueError("Changed simulation design")


def support(b,values):
    """Evidence from other locations only, never from catalog or corroborating sensor coordinates."""
    signal = np.zeros(b.domain.shape,float)
    signal.flat[b.ids] = values
    kernel = np.outer([.5,1.,1.,1.,.5],[.5,1.,1.,1.,.5])
    kernel[2,2] = 0.
    local = convolve(signal,kernel,mode="constant")
    available = convolve(b.domain.astype(float),kernel,mode="constant")
    # Bound the effect and limit amplification in thin swaths of valid pixels.
    return (1.-np.exp(-local*kernel.sum()/np.maximum(available,6.)))[b.domain]


def reflection(optical,edge):
    """Shortwave and visible signals are indicators of possible reflection, not fire labels."""
    red,nir,cirrus,swir = optical
    present = np.isfinite(optical).all(axis=0)
    bright = np.clip((red+.5*swir-.26)/.35,0.,1.)
    glint = np.clip((swir-.24)/.28,0.,1.)
    haze = np.clip((cirrus-.03)/.07,0.,1.)
    vegetation = np.clip((nir-red)/.18,0.,1.)
    return np.where(present,np.maximum(bright,glint)*(.85-.35*vegetation)+.35*haze+.15*edge,0.)


def day_score(b,prior,trigger,optical_penalty,coherence):
    # Stage 1 is a frozen daytime vote. Stage 2 requires independent local support.
    center = .85*prior+.15*trigger
    if not coherence:
        return center
    multiplier = (1.-coherence)+coherence*support(b,prior)
    return center*multiplier*np.exp(-.4*optical_penalty)


def night_score(physical,historical,new_weight):
    return new_weight*physical+(1.-new_weight)*historical


def old_models(root):
    file,meta = old.paths(root)
    info = read(meta)
    if info["source"]!=old.sources(root) or sha256(file)!=info["weights"]:
        raise ValueError("Changed intervention weights")
    result = []
    for state in torch.load(file,map_location="cpu",weights_only=True)["sequence"]:
        net = old.Perturbation()
        net.load_state_dict(state,strict=True)
        result.append(net.eval())
    return result


class Detector:
    location = None

    def __init__(self,root,mode=PRIMARY):
        validate(root)
        if mode not in MODES:
            raise ValueError("Unknown disturbance mode")
        self.arm = mode
        self.mode = "thermal_"+mode
        self.base = protocol.checked(root)
        self.lock = sha256(lock(root))
        self.guide = guided_background.load(root)
        self.current = model.load(root)
        self.past = old_models(root)
        _,frozen = weak_target.load(root,"heat",deployment=True)
        self.day = {"mix":frozen["day"]["mix"]}

    @torch.inference_mode()
    def scores(self,b,phase,view,band,ctx):
        if not b.k:
            return dict.fromkeys(MODES,np.empty(0))
        parent = old.observed(view,ctx,phase)
        planes = model.backgrounds(view,band,self.guide)
        batch = parent[None].repeat(3,1,1,1)
        for i,name in enumerate(model.BANDS[1:],1):
            good = np.where(view["eligible"],planes[name],290.).astype("f4")
            batch[i,1] = torch.from_numpy(good)
        def ranked(nets,seq=True):
            y = torch.stack([net(batch,seq) for net in nets]).mean(0).numpy()
            if not np.isfinite(y[:,b.domain]).all():
                raise ValueError("Non-finite detector score")
            return {key:weak_target.ranks(field.flat[b.ids],b.k)
                    for key,field in zip(model.BANDS,y,strict=True)}
        def branch(net):
            return ranked(self.current[net],net!="instant")
        instant = branch("instant")["guided"]
        regular = branch("sequence")
        nuisance = branch("nuisance")
        if phase=="night":
            prior = ranked(self.past)["parent"]
            def score(name):
                return night_score(regular[name],prior,.7)
            return dict(integrated=score("guided"),parent=score("parent"),cubic=score("cubic"),
                        simulation=regular["guided"],instant=instant,unassisted=nuisance["guided"],
                        compact=night_score(nuisance["guided"],prior,.7),
                        balanced=night_score(regular["guided"],prior,.45))
        # Fix the prior across all C13 interventions. It uses the repeated parent.
        raw = weak_target.evidence(view,band,self.guide,self.day,b.ids)
        prior = .65*b.base+.35*weak_target.ranks(raw["mix_parent"],b.k)
        light = reflection(ctx["optical"],view["edge"]).flat[b.ids]
        def score(name,weight=.65):
            return day_score(b,prior,nuisance[name],light,weight)
        return dict(integrated=score("guided"),parent=score("parent"),cubic=score("cubic"),
                    simulation=nuisance["guided"],instant=instant,unassisted=score("guided",0.),
                    compact=score("guided",.9),balanced=day_score(b,prior,regular["guided"],light,.65))

    def select(self,raw,a,maps,domain,k,phase,win,stats):
        b = fusion.budget(maps,domain,k)
        ctx = fhs_context.thermal(raw.scan,win,(8,13,14),None)[0] if k else {}
        ctx["optical"] = a["reflectance"] if phase=="day" and k else np.full((4,*domain.shape),np.nan)
        view = dict(pair.rank_view(a),temperature=raw.c07.temperature,c13_temperature=raw.c13.temperature)
        score = self.scores(b,phase,view,raw.c13,ctx)[self.arm]
        plane = np.full(domain.shape,-np.inf)
        plane.flat[b.ids] = score
        stats.update(perturbation_lock=self.lock,pool=len(b.ids),branch=self.arm,
                     c13_source=self.arm if self.arm in ("parent","cubic") else "guided")
        return pair.choose(b,score),plane,{}


def objectives(tables):
    """Freeze one endpoint per phase. Zero-difference dates stay in day totals and deletion checks."""
    output = []
    for arm in MODES:
        rows = []
        for key in sorted(fhs_counts.MARCH_PANELS):
            data = [v for v in tables["daily"] if v["arm"]==arm and v["panel"]==key]
            if len(data)!=10:
                raise ValueError("Incomplete dates")
            day = key.endswith("_day")
            delta = [-r["background_alerts_delta"] if day else r["weak_exact_delta"] for r in data]
            ceiling = sum(r["background_alerts_fhs" if day else "weak_gain_ceiling"]>0 for r in data)
            weak = sum(r["weak_exact_delta"] for r in data)
            N = sum(delta)
            one,two = fhs_counts._permutation(delta)
            rows.append(dict(panel=key,arm=arm,control="fhs",objective="background_reduction" if day else "weak_gain",
                             advantage=N,weak_delta=weak,increase=sum(v>0 for v in delta),ties=delta.count(0),
                             decrease=sum(v<0 for v in delta),delete_min=N-max(delta),delete_max=N-min(delta),
                             possible_days_upper=ceiling,best_two_sided_lower_bound=min(1.,2.**(1-ceiling)),
                             p_one_sided=one,p_two_sided=two))
        for test in ("p_one_sided","p_two_sided"):
            fhs_counts._holm(rows,test)
        for v in rows:
            v["meets_goal"] = v["advantage"]>0 and v["weak_delta"]>=0 and v["p_two_sided_holm"]<.05
        output.extend(rows)
    return output


def evaluate(root,refs):
    net = Detector(root)
    out = pair.folder(root)
    panels,selected,contexts = {},[],{}
    for cohort,n in (("season",32),("march",312)):
        labels = read(out/"data"/("strata.json" if cohort=="march" else "weak_labels.json"))["panels"]
        groups = defaultdict(list)
        for c,a in inputs.roster(root,refs,cohort):
            if c["stage"]=="train":
                continue
            k = int(a["fhs"].sum())
            b = fusion.budget({s:a[s] for s in consensus.SOURCES},a["common"],k)
            ctx = None
            if k:
                ctx = fhs_context.load(root,c)
                contexts[c["name"]] = sha256(fhs_context.cache_path(root,c))
            x = {s:a[s] for s in old.OBSERVED}
            scores = net.scores(b,c["phase"],x,inputs.restore(a,"c13_"),ctx)
            flags = {arm:pair.choose(b,score) for arm,score in scores.items()}
            row = fhs_counts.core(c,a,flags)
            groups[c["key"],c["scan_utc"]].append(row)
            selected.append(dict(core=c["name"],panel=c["key"],stamp=c["scan_utc"],k=k,
                                 cells={name:sorted(cells) for name,cells in row["methods"].items()}))
        if sum(len(batch) for batch in groups.values())!=n:
            raise ValueError("Changed scoring inventory")
        for (key,t),batch in groups.items():
            panels.setdefault(key,{})[t] = fhs_counts.scan(batch,labels[key][t])
        print(cohort,n,flush=True)
    tables = fhs_counts.tables(panels)
    tables["objectives"] = objectives(tables)
    payload = dict(lock=net.lock,independent=False,panels=panels,cores=selected,contexts=contexts)
    with TemporaryDirectory(dir=out/"data") as folder:
        tmp = Path(folder)
        record = tmp/"perturbation_scans.json"
        record.write_text(json.dumps(payload,allow_nan=False,separators=(",",":")),encoding="utf8")
        hashes = {k:report.write(tmp,"perturbation_"+k,v) for k,v in tables.items()}
        save(tmp/"perturbation_summary.json",dict(lock=net.lock,independent=False,tables=hashes,
             scans=sha256(record),all_scenes=all(r["meets_goal"] for r in tables["objectives"] if r["arm"]==PRIMARY)))
        pair.publish(tmp,out)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root","refs"):
        cli.add_argument("--"+key,type=Path,required=True)
    cli.add_argument("--freeze",action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.freeze:
        save(lock(args.root),protocol_record(args.root))
    else:
        evaluate(args.root,args.refs)
