"""Switchable thermal evidence for the frozen six-source native shortlist."""

from dataclasses import dataclass
import numpy as np

from module1 import fire_ranking, shortlist
from module1.rule import parent_to_child


SR = "edsr-s17"
PRIMARY = ("native","bicubic","sr","bicubic_open","sr_open","bicubic_time","sr_time")
# Only variants ending in "_open" may admit cells outside the six native top-8K lists.
CROSS = {
    "res_bc":("bicubic",None), "res_sr":(SR,None),
    "bg_bc":(None,"bicubic"), "bg_sr":(None,SR),
    "bicubic":("bicubic","bicubic"), "sr":(SR,SR),
    "res_sr_bg_bc":(SR,"bicubic"), "res_bc_bg_sr":("bicubic",SR),
}
GAINS = (.04, .12, .24, .36)
ARMS = ("native", "heat_native", "heat_bicubic", "heat_"+SR, *CROSS,
        "bicubic_time","sr_time","bicubic_open","sr_open")


def contrasts(temp, support):
    """Local contrast with the same leave-one-out windows used by the native ranker."""
    _, near, middle, _ = fire_ranking.contrasts(temp, support)
    return .5*(near+middle)


def evidence(temperature, parent13, eligible, temporal, planes):
    """Read no ranks, labels, product locations, quotas or geography here."""
    t13 = parent_to_child(parent13)
    if (temporal.shape != (8, *eligible.shape) or not np.isin(temporal[4:], (0,1)).all()
            or any(p.shape != eligible.shape for p in (temperature,t13,*planes.values()))
            or not np.all(np.isfinite(temperature[eligible]) & np.isfinite(t13[eligible]))):
        raise ValueError("Invalid halo or registered observations")
    # Apply identical spatial fallback to the primary SR / interpolation pair at each wavelength.
    support = {b:eligible & np.isfinite(planes[b+"_bicubic"]) & np.isfinite(planes[b+"_"+SR])
               for b in ("07","13")}
    residual, background = {}, {}
    signal = {"heat_native":contrasts(temperature, eligible)}
    for key,plane in planes.items():
        channel, method = key.split("_",1)
        ok = support[channel] & np.isfinite(plane)
        if channel == "07":
            signal["heat_"+method] = contrasts(np.where(ok,plane,temperature),eligible)
            # Missing centers receive exactly zero change. Missing neighbors are excluded.
            residual[method] = np.tanh(contrasts(temperature-plane,ok)/3.)
        elif channel == "13":
            # BTD(new) - BTD(parent) = T13(parent) - T13(new).
            background[method] = np.tanh(contrasts(t13-plane,ok)/1.5)
    for name,(r,b) in CROSS.items():
        signal[name] = (residual[r] if r else 0.) + (background[b] if b else 0.)
    # Positive, strictly earlier C07 anomalies may strengthen an existing correction.
    # Missing lags (including complete cold start) contribute nothing.
    past,seen = np.split(temporal,2)
    if not np.isfinite(past[seen>0]).all():
        raise ValueError("Invalid observed lag")
    weight = np.array([1.,.65,.4,.25])[:,None,None]*seen
    persistence = np.sum(weight*np.clip(np.where(seen>0,past,0.)*2,0,1),axis=0)/2.3
    for name in ("sr","bicubic"):
        signal[name+"_time"] = signal[name]*(1+.5*persistence)
    for method in residual.keys()-{SR,"bicubic"}:
        signal["seed_"+method] = residual[method]+background[SR]
    return signal, support


@dataclass(frozen=True)
class Budget:
    ids: np.ndarray
    base: np.ndarray
    pool: np.ndarray
    domain: np.ndarray
    k: int


def budget(maps, domain, k):
    """Preserve full-domain ranks for cells newly proposed in the expansion experiment."""
    if type(k) is not int or not 0 <= k <= domain.sum():
        raise ValueError("Impossible core budget")
    ids,ranks = shortlist.propose(maps, domain, int(domain.sum()) if k else 0)
    base = np.mean(k/(ranks+k),axis=1) if k else np.empty(0)
    return Budget(ids,base,(ranks <= 8*k).any(axis=1),domain,k)


def score(b, signal, name, gain):
    """Return the actual admitted list, not merely an unrestricted post-hoc score map."""
    if not np.isfinite(gain) or gain < 0:
        raise ValueError("Invalid rank gain")
    pool = b.pool
    if name == "native":
        values = b.base
    elif name.startswith("heat_"):
        # Direct replacement in a matched, thermal-only localization diagnostic.
        values = signal[name].flat[b.ids]
    else:
        field = signal[name.removesuffix("_open")].flat[b.ids]
        values = b.base + gain*field
        if name.endswith("_open"):
            pool = pool.copy()
            extra = np.argsort(-field,kind="stable")[:8*b.k]
            pool[extra[field[extra]>0]] = True
    return b.ids[pool],values[pool]


def selection(b, signal, name, gain):
    ids, values = score(b,signal,name,gain)
    active = shortlist.top(ids,values,b.k,b.domain)
    plane = np.full(b.domain.shape,-np.inf)
    plane.flat[ids] = values
    return active,plane,len(ids)
