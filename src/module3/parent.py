"""Second, exploratory pass: move native alerts only among siblings on the same 4 km grid."""

import numpy as np

from module1 import shortlist
from . import fusion


ARMS = ("parent_bicubic","parent_sr","parent_bg_bc","parent_bg_sr","parent_res_bc","parent_res_sr")


def select(b, signal, name, gain):
    """Keep each occupied parent's original alert count, including multiplicity."""
    if name not in ARMS or any(n%2 for n in b.domain.shape):
        raise ValueError("Expected a registered within-parent arm and aligned domain")
    ids, values = fusion.score(b,signal,name.removeprefix("parent_"),gain)
    _, native = fusion.score(b,signal,"native",gain)
    base = shortlist.top(ids,native,b.k,b.domain)
    width = b.domain.shape[1]
    def parent(cells):
        return (cells//width//2)*(width//2) + (cells%width//2)
    targets = np.bincount(parent(np.flatnonzero(base)),minlength=b.domain.size//4)
    order = np.argsort(-values,kind="stable")
    group = parent(ids[order])
    ordered = np.argsort(group,kind="stable")
    counts = np.bincount(group,minlength=len(targets))
    offsets = np.cumsum(counts)-counts
    take = np.arange(len(ids))-offsets[group[ordered]] < targets[group[ordered]]
    chosen = ids[order[ordered[take]]]
    if not np.array_equal(np.bincount(parent(chosen),minlength=len(targets)),targets):
        raise ValueError("Parent quota changed")
    flag = np.zeros_like(b.domain)
    flag.flat[chosen] = True
    plane = np.full(b.domain.shape,-np.inf)
    plane.flat[ids] = values
    return flag,plane,len(ids)
