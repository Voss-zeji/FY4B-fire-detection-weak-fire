"""Stage 3 training-only allowlist and cache. python -m module3.subpixel_data"""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch

from module1 import observations as obs
from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import (bg_predictor as ssl, budget_train, expand_data as data, fhs_context, fire_f1,
               isolated_fire, multiday as md, phase_selection, subpixel_model as model,
               subpixel_review as review, subpixel_ssl as hole)

DATES = dict(fit=md.FIT, early=review.EARLY, calibration={"2024-04-29","2024-07-08","2026-03-19"},
             development={"2024-04-30","2024-07-09","2026-03-14","2026-03-15"})
COUNTS = dict(fit=48, early=14, calibration=20, development=21)
CACHE = hole.STORE/"cache"
ROOT = review.ROOT
PROTOCOL = ssl.OUT/"stage3_protocol.json"


def guard(role, stamp):
    if role not in DATES or stamp[:10] not in DATES[role]:
        raise ValueError(f"Forbidden Stage 3 input {role} {stamp}")
    md.check_time(datetime.fromisoformat(stamp), role=="fit")


def roster(role):
    if role not in DATES:
        raise ValueError("Forbidden role")
    if sha256(data.EXTRA) != ssl.protocol()["inputs"]["protocol.json"]:
        raise ValueError("Changed registration")
    protocol = read(data.EXTRA)
    names = protocol["panels"][role]["windows"]
    rows = {r["name"]:r for r in ssl.index(data.CACHE) if r["role"] == role}
    if len(names) != COUNTS[role] or set(names) != set(rows):
        raise ValueError("Changed registered cohort")
    for name in names:
        guard(role, rows[name]["scan_utc"])
    return [rows[n] for n in names], protocol["extra"]


def archive(role):
    if role not in DATES:
        raise ValueError("Forbidden role")
    path = data.DEST/"archive.json"
    if sha256(path) != ssl.protocol()["indexes"][path.name]:
        raise ValueError("Archive registration changed")
    def utc(key):
        return datetime.strptime(key, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
    allowed = {s.replace("-","") for s in md.FIT | DATES[role]}
    return {utc(k):(obs.Scan(utc(k), utc(r["end"]), "1050", Path(r["FDI_2000M"]), Path(r["FDI_4000M"])),
                    Path(r["CLM"])) for k,r in read(path)["utc"].items() if k[:8] in allowed and len(r)==4}


def sidecar(r, c):
    role = r["role"]
    guard(role, r["scan_utc"])
    path = data.DEST/data.CACHE/(r["name"]+".npz")
    receipt = path.with_suffix(".json")
    if sha256(receipt)!=r["receipt_sha256"] or sha256(path)!=r["sha256"]:
        raise ValueError("Changed prior days")
    meta = read(receipt)
    if meta["case"] != dict(role=role, **{k:c[k] for k in ("name","window","scan_utc","phase","core") if k in c}):
        raise ValueError("Mismatched window")
    for key in meta["days"]:
        age = datetime.fromisoformat(c["scan_utc"])-datetime.fromisoformat(key)
        # Prior-only FY context can precede the first labelled day of the season.
        if (not timedelta(hours=18)<=age<=timedelta(days=10) or key[:7] not in ("2024-04","2024-07","2026-03")
                or key[:10] >= "2026-03-22"):
            raise ValueError(f"Invalid prior {key}")
        if role=="fit":
            guard(role, key)
    with np.load(path, allow_pickle=False) as a:
        return dict(a)


def registered(role):
    rows, extra = roster(role)
    tiles = list(budget_train.seasonal(ROOT, role))
    for r in rows:
        name = r["name"]
        if name not in extra:
            continue
        path = ROOT.parent/"module3/data/point_inputs"/(name+".npz")
        if extra[name]["role"]!=role or sha256(path)!=extra[name]["cache"]:
            raise ValueError("Changed point cache")
        c = read(path.with_suffix(".json"))["case"]
        if any(c[k]!=r[k] for k in ("name","scan_utc","phase")):
            raise ValueError("Wrong native case")
        with np.load(path,allow_pickle=False) as file:
            a = dict(file)
        pos = a["native"] & a["positive"]
        y = data.encode_y(a["native"], a["background"] & a["native"], np.where(pos,a["frp"],0.))
        if not np.array_equal(pos, y>0):
            raise ValueError("Missing power")
        tiles.append(((c,a,None),y))
    cases = [row[0] for row,y in tiles]
    if [r["name"] for r in rows] != [c["name"] for c in cases]:
        raise ValueError("Different panel order")
    iso = isolated_fire.isolated(cases,[y for row,y in tiles])
    scenes = archive(role)
    previous = None
    for r, ((c, a, ctx), y), isolated in zip(rows,tiles,iso,strict=True):
        guard(role,c["scan_utc"])
        t = datetime.fromisoformat(c["scan_utc"])
        if previous != t:
            cache, previous = md.raw_cache(), t
        prior = sidecar(r,c)
        fields = review.observation(c,scenes,cache,training=role=="fit")
        fields.update(prior)
        valid = a["native"]
        if not np.array_equal(fields["c07"][valid],a["temperature"][valid]) or ((y!=-2)&~valid).any():
            raise ValueError(f"Co-registration error {c['name']}")
        if ctx is None and role!="fit":
            ctx = fhs_context.thermal(scenes[t][0],obs.Window(**c["window"]),(8,13,14),cache)[0]
            ctx["optical"] = np.where(fields["optical_valid"], fields["optical"], np.nan)
        yield c,fields,valid,y,isolated,(c,a,ctx)


def expanded():
    rows = ssl.index(data.FIT)
    if len(rows)!=552 or {r["scan_utc"][:10] for r in rows} != md.FIT:
        raise ValueError("Unexpected expansion")
    for r in rows:
        guard(r["role"], r["scan_utc"])
        path = ssl.source(r,data.FIT)
        c = read(path.with_suffix(".json"))["case"]
        with np.load(path,allow_pickle=False) as file:
            a = dict(file)
        yield c,a,a["native"],a["y"],a["isolated"],None


def build(role, models, parent):
    from itertools import chain
    streams = [registered(role)]
    if role=="fit":
        streams.append(expanded())
    names, meta, cases = None, [], []
    with (CACHE/(role+".bin")).open("wb") as out:
        for i,(c,a,v,y,iso,row) in enumerate(chain(*streams)):
            keys,x = model.features(a, models)
            if names is not None and names!=keys:
                raise ValueError("Feature order changed")
            names = keys
            x[v].tofile(out)
            info = dict(y=y[v], iso=iso[v], day=np.full(v.sum(), c["phase"]=="day"),
                        window=np.full(v.sum(),i,"i2"))
            if role!="fit":
                info["margin"] = parent.score([row])[0][v]-parent.cutoffs[c["phase"]]
                if role=="early":
                    z = fire_f1.features([row], parent.guide)[0].numpy()
                    info.update(old_z13=z[13][v], old_z15=z[15][v], old_count=z[25:29].sum(0)[v])
            meta.append(info)
            cases.append({k:c[k] for k in ("name","scan_utc","phase","window")})
            if i<4 or i%20==0:
                print(role, i+1, c["name"], len(names), flush=True)
    m = review.concatenate(meta)
    if len(cases)!=COUNTS[role]+552*(role=="fit") or len({c["name"] for c in cases})!=len(cases):
        raise ValueError("Duplicate or missing window")
    n = len(m["y"])
    raw = CACHE/(role+".bin")
    if raw.stat().st_size != 4*n*len(names):
        raise ValueError("Unexpected feature length")
    # Keep the row-major float32 bank directly memory-mappable, without a second on-disk copy.
    np.savez(CACHE/(role+".npz"), **m)
    info = dict(role=role, names=list(names), cases=cases, shape=[n,len(names)], sha256=sha256(raw),
                labels=sha256(CACHE/(role+".npz")), fire=int((m["y"]>0).sum()), iso=int(m["iso"].sum()),
                faint=int((m["y"]==1).sum()), known=int((m["y"]>=0).sum()), source=sha256(Path(__file__)),
                hole3=sha256(hole.WEIGHTS), hole1=sha256(ssl.WEIGHTS), manifest=ssl.MANIFEST, residual=parent.lock)
    data.save_json(CACHE/(role+".json"), info)
    print(role, n, info["fire"], info["iso"], flush=True)


def load(role, verify=True):
    if role not in COUNTS:
        raise ValueError("Forbidden role")
    info = read(CACHE/(role+".json"))
    raw, labels = CACHE/(role+".bin"), CACHE/(role+".npz")
    if (info["role"]!=role or info["manifest"]!=ssl.MANIFEST or info["hole3"]!=sha256(hole.WEIGHTS)
            or info["hole1"]!=sha256(ssl.WEIGHTS) or (verify and sha256(raw)!=info["sha256"])
            or sha256(labels)!=info["labels"]):
        raise ValueError("Changed bank")
    x = np.memmap(raw, dtype="f4", mode="r", shape=tuple(info["shape"]))
    with np.load(labels,allow_pickle=False) as m:
        return info,x,dict(m)


def early_report():
    info, x, m = load("early")
    y, iso = m["y"], m["iso"]
    columns = info["names"]
    signals = {k:x[:,columns.index(k)] for k in ("h3_full_z_fire","h3_off_z_fire","h1_full_z_fire",
               "h1_off_z_fire","z_md","h3_off_z_r","contrast_off_mu","contrast_off_z")}
    signals.update(old_z13=m["old_z13"], old_z15=m["old_z15"])
    results = []
    for phase,use in (("pooled",y>=0),("day",m["day"]),("night",~m["day"])):
        groups = dict(all=y>0, faint=y==1, isolated=iso, iso_short_lt2=iso & (m["old_count"]<2),
                      iso_raw_lt2=iso & (x[:,columns.index("lag_count")]<2))
        for group,mask in groups.items():
            pos, neg = mask & use, (y==0) & use
            for name,s in signals.items():
                results.append(dict(phase=phase,group=group,signal=name,n_pos=int(pos.sum()),n_bg=int(neg.sum()),
                                    **review.ranking(s[pos],s[neg])))
    review.write_csv("hole3_early.csv",results)


def run():
    ssl.runtime()
    torch.cuda.set_per_process_memory_fraction(.48)
    CACHE.mkdir(exist_ok=True)
    models = model.backgrounds("cuda")
    parent = phase_selection.Detector(ROOT)
    for role in ("early","calibration","development","fit"):
        if not (CACHE/(role+".json")).exists():
            build(role, models, parent)
        if role=="early" and not (ssl.OUT/"hole3_early.csv").exists():
            early_report()
        torch.cuda.empty_cache()


if __name__=="__main__":
    run()
