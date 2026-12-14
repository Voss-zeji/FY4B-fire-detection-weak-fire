"""Freeze the common gain on April/July development windows, before March scoring."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from module1 import consensus
from module1.native_validation import save
from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import fusion, inputs, position, reconstruction, replay


def path(root):
    return root.parent/"module3/lock.json"


def sources():
    return {p.name:sha256(p) for p in (Path(__file__),Path(fusion.__file__),Path(reconstruction.__file__),
                                      Path(inputs.__file__),Path(replay.__file__),Path(position.__file__))}


def signals(a,planes):
    return fusion.evidence(a["temperature"],a["c13_temperature"],a["eligible"],a["temporal"],planes)


def proposal(a,domain,k):
    return fusion.budget({key:a[key] for key in consensus.SOURCES},domain,k)


def freeze(root,refs):
    out = path(root)
    if out.exists():
        raise FileExistsError(out)
    data = out.parent/"data"
    season = read(data/"temperatures/season.json")
    counts = defaultdict(lambda:defaultdict(lambda:defaultdict(Counter)))
    windows = []
    for c,a,planes in replay.cases(root,refs,"season"):
        if c["stage"] != "development":
            continue
        if c["scan_utc"][:10] not in ("2024-04-30","2024-07-09"):
            raise ValueError("Unexpected development date")
        k = int(a["released"].sum())
        b = proposal(a,a["native"],k)
        fields, _ = signals(a,planes)
        windows.append(dict(name=c["name"],utc=c["scan_utc"],k=k))
        for gain in fusion.GAINS:
            for arm in (*fusion.ARMS,"seed_hat-s17"):
                chosen = fusion.selection(b,fields,arm,gain)[0]
                hits = chosen & a["positive"]
                counts[c["phase"]][str(gain)][arm].update(
                    alerts=k, exact=int(hits.sum()), weak=int((hits & a["weak"]).sum()),
                    background=int((chosen & a["background"]).sum()))
    if len(windows)!=16:
        raise ValueError("Incomplete development cohort")
    gain = {}
    for phase in ("day","night"):
        def objective(g):
            # Same gain for SR and interpolation, including the one-factor controls.
            rows = counts[phase][str(g)]
            t = rows["bicubic"] + rows["sr"]
            return (t["exact"] + (t["weak"] if phase=="night" else 0), -t["background"], -g)
        gain[phase] = max(fusion.GAINS,key=objective)
        print(phase,gain[phase],flush=True)
        for g in fusion.GAINS:
            print(g,{k:v for k,v in counts[phase][str(g)].items() if k in fusion.PRIMARY},flush=True)
    save(out,dict(version=1, native_sha256=sha256(root/"native/shortlist_lock.json"),
                  native_record=sha256(root/"native/shortlist.json"), sources=sources(),
                  models=season["bindings"]["models"], positions=sha256(data/"positions.json"),
                  season=sha256(data/"temperatures/season.json"), windows=windows, gain=gain, development=counts,
                  methods=fusion.ARMS, primary="sr", comparator="bicubic",
                  criterion="Maximize pooled SR and bicubic exact hits (+ weak at night), then fewer background "
                            "alerts and lower gain. Development only, native K. No new model fitting.",
                  design="Fixed six-list union. Residual C07 and background C13 each off/bicubic/EDSR. "
                         "Heat-only localization, history modulation and positive-evidence top-8K expansion "
                         "reported separately. All observations retrospective. No selection on March."))


def checked(root):
    lock = read(path(root))
    if (lock["sources"] != sources() or lock["native_sha256"] != sha256(root/"native/shortlist_lock.json")
            or lock["methods"] != list(fusion.ARMS) or set(lock["gain"]) != {"day","night"}
            or not all(g in fusion.GAINS for g in lock["gain"].values())):
        raise ValueError("Changed ranking, reconstruction, or protocol")
    return lock


def verify_models(models, lock):
    for key, row in models.items():
        # Device may change for deployment. Check parameters, normalization and implementation.
        frozen = lock["models"][key]
        if any(row.get(k) != v for k,v in frozen.items() if k not in ("device","torch")):
            raise ValueError(f"Different frozen model or implementation for {key}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root","refs"):
        cli.add_argument("--"+name,type=Path,required=True)
    args = cli.parse_args()
    freeze(args.root,args.refs)
