"""Reference-free thermal-context corrections on the FY-4B grid, without fitting orbit associations."""

import numpy as np

from module1.rule import parent_to_child
from . import guided_background, weak_target


FIRST = ("adaptive","direction","history","pulse")
SECOND = ("optical","split","weather","guided","physics")
SCALES = (2,4,7)
AXES = ((1,0),(0,1),(1,1),(1,-1))


def shift(x,dy,dx):
    """Shift without wrapping opposite sides of the image into the local sample."""
    h,w = x.shape
    out = np.full_like(x,np.nan)
    out[max(0,-dy):h-max(0,dy),max(0,-dx):w-max(0,dx)] = (
        x[max(0,dy):h-max(0,-dy),max(0,dx):w-max(0,-dx)])
    return out


def directional(color,valid):
    """A bright line can have high contrast across it but low contrast along it."""
    x = np.where(valid,color,np.nan).astype(float)
    signal = np.zeros_like(x)
    count = np.zeros_like(x)
    for radius in SCALES:
        for y,z in AXES:
            u,v = radius*y,radius*z
            plus,minus = shift(x,u,v),shift(x,-u,-v)
            good = valid & np.isfinite(plus) & np.isfinite(minus)
            diff = x-np.maximum(plus,minus)
            signal += np.where(good,np.arcsinh(diff/2.),0.)
            count += good
    # No valid opposing pair means no directional increment.
    return signal/np.maximum(count,4.)


def persistent(temp,valid,temporal):
    """Bound recent and recurrent warm evidence and ignore missing lags."""
    raw,seen = np.split(temporal,2)
    if not np.isin(seen,[0,1]).all() or not np.isfinite(raw[seen==1]).all():
        raise ValueError("Invalid lag observations")
    history = np.where(seen>0,raw*8,0.)
    w = seen*np.array([1.,.70,.49,.343])[:,None,None]
    n = w.sum(0)
    mean = (history*w).sum(0)/np.maximum(n,.343)
    mad = (np.abs(history-mean)*w).sum(0)/np.maximum(n,.343)
    local,number = weak_target.annulus(temp,valid)
    current = np.where(valid & (number>=7.99),temp-local,0.)
    growth = np.maximum(current-mean-mad,0.)
    recurrent = np.maximum(np.minimum(current,mean),0.)
    confidence = np.minimum(n/1.7,1.)
    return confidence*(np.arcsinh(recurrent/(2+mad))+.35*np.arcsinh(growth/3.))


def matched_background(temp,t13,valid,optical):
    """Matched neighbors provide a local C07 minus C13 estimate without using the central 3x3."""
    color = np.where(valid,temp-t13,0.).astype(float)
    local,n = weak_target.annulus(color,valid)
    fallback = np.where(n>=7.99,local,color)
    predictors = [np.where(valid,t13/4.,np.nan)]
    if optical is not None:
        if optical.shape!=(4,*valid.shape):
            raise ValueError("Misaligned optical context")
        for field,scale in zip(optical,(.055,.075,.015,.055),strict=True):
            predictors.append(np.where(valid,field/scale,np.nan))
    # Fit a local constant with bounded influence; missing optical pairs receive less weight.
    numerator,denom = np.zeros_like(local),np.zeros_like(local)
    for r in SCALES:
        for y,z in AXES:
            for sign in (-1,1):
                u,v = sign*r*y,sign*r*z
                penalty = np.zeros_like(local)
                for p in predictors:
                    diff = p-shift(p,u,v)
                    penalty += np.where(np.isfinite(diff),np.minimum(diff**2,16.),1.)
                nearby = shift(np.where(valid,color,np.nan),u,v)
                w = np.where(np.isfinite(nearby),np.exp(-.5*penalty),0.)
                numerator += w*np.clip(np.nan_to_num(nearby)-fallback,-3.,3.)
                denom += w
    return fallback+numerator/np.maximum(denom,4.)


def excess(temp,bg,valid):
    return np.where(valid,np.arcsinh(weak_target.equivalent(temp,bg)/40.),0.)


def thermal(temp,t13,valid):
    color = np.where(valid,temp-t13,0.)
    mu,n = weak_target.annulus(color,valid)
    return excess(temp,t13+np.where(n>=7.99,mu,color),valid)


def spectral(temp,t13,valid,edge,phase,context):
    """The 4 km signal can corroborate a peak but cannot independently choose its child."""
    optical = context["optical"] if phase=="day" else None
    mean = matched_background(temp,t13,valid,optical)
    q = excess(temp,t13+mean,valid)
    t08 = parent_to_child(context["t08"])
    split = parent_to_child(context["t13"]-context["t14"])
    local,n = weak_target.annulus(split,valid & np.isfinite(split))
    anomaly = np.where((n>=8)&np.isfinite(split),np.abs(split-local),0.)
    drift = parent_to_child(context["drift"])
    change = np.where(np.isfinite(drift),np.abs(drift),0.)
    weather = np.minimum(anomaly+change,4.)*(.25+.75*edge)
    mir = parent_to_child(context["t08"]-context["t13"])
    baseline,count = weak_target.annulus(mir,valid & np.isfinite(mir))
    parent_excess = np.where((count>=8)&np.isfinite(mir)&np.isfinite(t08),
                             np.arcsinh((mir-baseline)/3.),0.)
    return q,.35*parent_excess,-.30*weather


def fields(temp,band,a,phase,guide,context=None):
    """No masks or data derived from FHS or orbit catalogs are read here."""
    v,h,e = (a[k] for k in ("eligible","temporal","edge"))
    parent = parent_to_child(band.temperature)
    if (temp.shape!=v.shape or parent.shape!=temp.shape or not np.isfinite(temp[v]).all()
            or not np.isfinite(parent[v]).all() or phase not in ("day","night")):
        raise ValueError("Missing or misaligned observations")
    q = thermal(temp,parent,v)
    d = directional(temp-parent,v)
    t = persistent(temp,v,h)
    scores = dict(direction=q+.6*d,history=q+.6*t,pulse=q+.6*d+.6*t)
    if context is not None:
        t13 = context["t13"]
        good = np.isfinite(t13)
        if not np.array_equal(t13[good],band.temperature[good]):
            raise ValueError("Context from a different C13 input")
        planes = guided_background.reconstruct(band,h,guide)
        for source in ("cubic","guided"):
            bg = np.where(np.isfinite(planes[source]),planes[source],parent)
            opt,support,penalty = spectral(temp,bg,v,e,phase,context)
            spatial = opt+.6*d+.6*t
            if source=="cubic":
                scores.update(optical=spatial,split=spatial+support,weather=spatial+support+penalty,
                              physics=spatial+support+penalty)
            else:
                scores["guided"] = spatial+support+penalty
    if not all(np.isfinite(x[v]).all() for x in scores.values()):
        raise ValueError("Nonfinite contrast")
    return scores


class Ranker:
    def __init__(self,root):
        self.guide,self.models = weak_target.load(root,"heat",deployment=True)

    def rank(self,b,temp,band,a,phase,context=None):
        names = FIRST+(SECOND if context is not None else ())
        if b.k==0:
            return {name:np.empty(0) for name in names}
        # The frozen head once learned associations; no new supervision is introduced here.
        heads = {key:self.models[phase][key] for key in ("mix","previous")}
        raw = weak_target.evidence(dict(a,temperature=temp),band,self.guide,heads,b.ids)
        learned = weak_target.ranks(raw["mix_parent"],b.k)
        gain = .35 if phase=="day" else .65
        prior = (1.-gain)*b.base+gain*learned
        corrections = fields(temp,band,a,phase,self.guide,context)
        current = weak_target.ranks(temp.flat[b.ids],b.k)
        anchor = prior.copy()
        if phase=="night" and b.k>4:
            anchor[:] = -np.inf
            anchor[b.pool] = .65*b.base[b.pool]+.35*weak_target.ranks(raw["previous_guided"][b.pool],b.k)
        results = {"adaptive":anchor}
        for name in names[1:]:
            ranks = weak_target.ranks(corrections[name].flat[b.ids],b.k)
            if name=="physics":
                results[name] = ranks
            elif phase=="night":
                results[name] = .70*prior+.15*ranks+.15*current
            else:
                results[name] = .80*prior+.20*ranks
        return results
