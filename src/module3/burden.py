"""Exploratory matched-calibration background cap at the unchanged native workload."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from module1.native_validation import save
from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import fusion, protocol, replay


PAIRS = {"joint":("bicubic","sr"), "C07":("res_bc","res_sr"), "C13":("bg_bc","bg_sr")}
FRACTIONS = (0., .125, .25, .5, .75, 1.)


def joint_limit(results,left,right):
    cap = results["native"]["background_alerts"]
    return max(x for x in FRACTIONS if all(results[name][str(x)]["background_alerts"] <= cap
                                         for name in (left,right)))


def evaluate(a,fields,gain,options,totals):
    k = int(a["released"].sum())
    b = protocol.proposal(a,a["native"],k)
    def count(name,alpha):
        flags = fusion.selection(b,fields,name,alpha)[0]
        hits = flags & a["positive"]
        return dict(alerts=k, background=int((a["background"] & a["native"]).sum()),
                    background_alerts=int((flags & a["background"]).sum()),
                    exact=int(hits.sum()),weak_exact=int((hits & a["weak"]).sum()))
    totals.setdefault("native",Counter()).update(count("native",0))
    for group,pair in PAIRS.items():
        for arm in pair:
            for factor in options[group]:
                totals.setdefault(arm,{}).setdefault(str(factor),Counter()).update(count(arm,gain*factor))


def run(root,refs,test):
    folder = protocol.path(root).parent
    lock = protocol.checked(root)
    calibration = folder/"background_lock.json"
    inputs = dict(lock=sha256(protocol.path(root)),source=sha256(Path(__file__)),
                  season=sha256(replay.folder(root)/"season.json"))
    if inputs["season"]!=lock["season"]:
        raise ValueError("Calibration inputs changed")
    cohort = "march" if test else "season"
    if test:
        limits = read(calibration)
        if limits["inputs"]!=inputs:
            raise ValueError("Changed calibration recipe")
    cases = []
    totals = defaultdict(dict)
    for c,a,planes in replay.cases(root,refs,cohort):
        phase = c["phase"]
        if not test and c["stage"]!="calibration":
            continue
        if not test and c["scan_utc"][:10] not in ("2024-04-29","2024-07-08"):
            raise ValueError("Not on registered calibration dates")
        options = {key:(limits["fractions"][phase][key],) if test else FRACTIONS for key in PAIRS}
        fields,_ = protocol.signals(a,planes)
        evaluate(a,fields,lock["gain"][phase],options,totals[c["key"] if test else phase])
        cases.append(c["name"])
    if test:
        if len(cases)!=312:
            raise ValueError("Incomplete paired evaluation")
        save(folder/"background.json",dict(calibration=sha256(calibration),panels=totals,
             march=sha256(replay.folder(root)/"march.json"),independent=False))
    else:
        if len(cases)!=16:
            raise ValueError("Incomplete original calibration set")
        fractions = {phase:{name:joint_limit(values,*pair) for name,pair in PAIRS.items()}
                     for phase,values in totals.items()}
        save(calibration,dict(inputs=inputs,windows=cases,counts=totals,fractions=fractions,
            scope="Exploratory. Largest common fraction at which both SR and bicubic stay at or below "
                  "the native background count on calibration dates. Zero means no change."))
        print(fractions)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("root","refs"):
        cli.add_argument("--"+name,type=Path,required=True)
    cli.add_argument("--replay",action="store_true")
    args = cli.parse_args()
    run(args.root,args.refs,args.replay)
