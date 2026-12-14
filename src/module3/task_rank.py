"""Within-core competition on the native top-8K union, with separate C13 treatments."""

from dataclasses import dataclass
import numpy as np
from scipy.ndimage import binary_dilation
from sklearn.linear_model import LogisticRegression

from module1 import fire_ranking, shortlist
from module1.rule import parent_to_child
from . import fusion


LEVELS = ("cubic","frozen","projected_cubic","projected_frozen","radiometric","task")
RANKS = ("uniform","weak","snapshot","thermal")
MIX = .35
STRENGTH = .12


@dataclass
class Evidence:
    ids: np.ndarray
    native: np.ndarray
    x: np.ndarray
    thermal: np.ndarray
    delta: dict
    gate: np.ndarray


def observe(b,maps,temperature,parent13,valid,temporal,edge,temps):
    """Use only current measurements and observed preceding anomalies, including the halo."""
    ids,order = shortlist.propose(maps,b.domain,b.k)
    ranks = b.k/(b.k+order)
    if (not np.array_equal(ids,b.ids[b.pool]) or
            not np.array_equal(ranks.mean(axis=1),b.base[b.pool])):
        raise ValueError("Registration differs from frozen native ranks")
    t13 = parent_to_child(parent13)
    if any(plane.shape!=valid.shape for plane in [temperature,edge,t13,*temps.values()]):
        raise ValueError("Misregistered inputs")
    if not np.all(np.isfinite(temperature[valid]) & np.isfinite(t13[valid])):
        raise ValueError("Invalid native observation")
    heat = fire_ranking.contrasts(temperature,valid)
    color = fusion.contrasts(temperature-t13,valid)
    now = (heat[1]+heat[2])/2.
    past,seen = np.split(temporal,2)
    if (temporal.shape!=(8,*valid.shape) or not np.isin(seen,(0,1)).all()
            or not np.isfinite(past[seen>0]).all()):
        raise ValueError("Invalid history")
    w = seen*np.array([1.,.65,.4,.25])[:,None,None]
    weight = w.sum(0)
    history = np.where(seen>0,past*8,0.)
    mean = (w*history).sum(0)/np.maximum(weight,.25)
    steady = np.maximum(0,np.minimum(mean,now))
    onset = np.where(weight>0,now-mean,0.)
    prior = (w*(history>.75)).sum(0)/np.maximum(weight,.25)
    # Common predictors are computed before switching on C13 detail. No fitted score depends on
    # a product identifier, latitude, date, or reference position.
    values = [*np.tanh(np.stack(heat)/4.),np.tanh(color/4.),np.tanh((temperature-t13)/7.),
              np.tanh((t13-285.)/20.),edge.astype(float),np.clip(now/15.,0,1),
              np.tanh(mean/3.),np.tanh(steady/3.),np.tanh(onset/4.),prior,weight/2.3]
    x = np.column_stack((ranks,ranks.std(axis=1),*(v.flat[ids] for v in values)))
    thermal = (.6*now+.4*color+.5*np.minimum(steady,5.)).flat[ids]
    delta = {}
    support = valid & np.isfinite(temps["cubic"]) & np.isfinite(temps["frozen"])
    for k in LEVELS:
        ok = support & np.isfinite(temps[k])
        raw = fusion.contrasts(t13-temps[k],ok)
        delta[k] = np.tanh(raw.flat[ids]/1.5)
    # Temper both signs of the correction at cloud edges and sharp parent-grid boundaries.
    texture = abs(fusion.contrasts(t13,valid).flat[ids])
    gate = np.where(edge.flat[ids],.5,1.)/(1.+(texture/2.)**2)
    if not np.isfinite(x).all() or not np.isfinite(gate).all():
        raise ValueError("Nonfinite candidate evidence")
    return Evidence(ids,b.base[b.pool],x,thermal,delta,gate)


def comparisons(e,a):
    """Hard background negatives and local alternatives on the same list. Unknowns are not confirmed background."""
    y = a["positive"] & a["native"]
    bg = a["background"] & a["native"]
    pos = np.flatnonzero(y.flat[e.ids])
    if not len(pos):
        return None
    if (y & bg).any():
        raise ValueError("Overlapping supervision")
    rivals = np.flatnonzero(bg.flat[e.ids])
    rivals = rivals[np.argsort(-e.native[rivals],kind="stable")[:12]]
    neighbor = binary_dilation(y,np.ones((3,3),bool)) & a["native"] & ~(bg|y)
    other = np.flatnonzero(neighbor.flat[e.ids])
    xy = np.column_stack(divmod(e.ids,y.shape[1]))
    pairs = []
    for i in pos:
        near = other[np.max(np.abs(xy[other]-xy[i]),axis=1)<=1]
        for js,confidence in ((rivals,1.),(near,.35)):
            if not len(js):
                continue
            pairs.append((e.x[i]-e.x[js],np.full(len(js),confidence/len(js)),
                          np.full(len(js),a["weak"].flat[e.ids[i]],bool)))
    return tuple(np.concatenate(v) for v in zip(*pairs)) if pairs else None


def fit(pairs,phase):
    x,w,faint = (np.concatenate(v) for v in zip(*pairs))
    models = {}
    for name in RANKS[:-1]:
        feature = x[:,:-5] if name=="snapshot" else x
        weights = w*np.where(faint & (phase=="night") & (name!="uniform"),3.,1.)
        weights *= w.sum()/weights.sum()
        # Balance the two directions to remove the intercept from a pair comparison.
        model = LogisticRegression(solver="liblinear",fit_intercept=False,C=.12,random_state=17,max_iter=500)
        model.fit(np.vstack((feature,-feature)),np.arange(2*len(x))<len(x),sample_weight=np.tile(weights,2))
        if model.n_iter_.max()>=500:
            raise ValueError("Pairwise optimizer did not converge")
        models[name] = model.coef_[0].tolist()
    return dict(models=models,pairs=len(x),weak_pairs=int(faint.sum()))


def rank_cues(e,k,models):
    def transform(value):
        ranks = np.empty(len(value),dtype=float)
        ranks[np.argsort(-value,kind="stable")] = np.arange(1,len(value)+1)
        return k/(k+ranks)
    return {"thermal":transform(e.thermal),
            **{name:transform(e.x[:,:len(beta)]@np.asarray(beta)) for name,beta in models.items()}}


def score(e,cues,rank=None,mix=0.,band=None,strength=0.,gated=True):
    if not 0<=mix<=1 or not 0<=strength<=1:
        raise ValueError("Invalid gain")
    values = e.native
    if mix:
        values = values+mix*(cues[rank]-values)
    if strength:
        values = values+strength*e.delta[band]*(e.gate if gated else 1.)
    return values


def select(e,b,values):
    active = shortlist.top(e.ids,values,b.k,b.domain)
    plane = np.full(b.domain.shape,-np.inf)
    plane.flat[e.ids] = values
    return active,plane,len(e.ids)


def diagnostic_scores(e,cues,spec,phase,original_gain):
    head = "weak"
    scores = {"native":e.native}
    for band in LEVELS:
        scores["bg_"+band] = score(e,cues,band=band,strength=STRENGTH)
        scores["rank_"+band] = score(e,cues,head,MIX,band,STRENGTH)
    for rank in RANKS:
        scores["rank_"+rank] = score(e,cues,rank,MIX)
    scores["task_ungated"] = score(e,cues,head,MIX,"task",STRENGTH,False)
    scores["old_c13"] = score(e,cues,band="frozen",strength=original_gain,gated=False)
    pick = spec[phase]["selected"]
    for name,band in (("selected","task"),("selected_cubic","cubic"),("selected_frozen","frozen"),
                      ("selected_ranking",None)):
        scores[name] = score(e,cues,pick["rank"],pick["mix"],band,pick["strength"] if band else 0.)
    return scores
