"""Frozen, geographically buffered roles for FY-only learning and pooled orbital evaluation."""
from collections import Counter
from pathlib import Path
import json

import numpy as np
import torch

from module1.observations import FULL_SIZE, block_mean
from module1.rule import parent_to_child
from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import (fhs_context, guided_background as guide, inputs, perturbation_history as history,
               perturbation_model as simulation, thermal_injection as thermal)


def output(root):
    return root.parent/"module3/coverage"


def storage(root):
    return root.parent/"module3/data/coverage"


def write(path,data):
    with path.open("x",encoding="utf8",newline="\n") as f:
        json.dump(data,f,allow_nan=False,ensure_ascii=False,indent=2)
        f.write("\n")


def intersects(c,q):
    a,b = c["window"],q["window"]
    return all(a[k]<b[k]+b[size]+16 and b[k]<a[k]+a[size]+16
               for k,size in (("row","height"),("col","width")))


def split(root,refs):
    base = root.parent/"module3/data"
    sources = (base/"cores/season.json",base/"cores/march.json",base/"strata.json",
               base/"weak_labels.json",Path(__file__),Path(history.__file__),Path(fhs_context.__file__),
               Path(simulation.__file__),Path(thermal.__file__),Path(guide.__file__))
    a,b = map(read,sources[:2])
    if a["inputs"]!=inputs.bindings(root,refs) or a["inputs"]!=b["inputs"]:
        raise ValueError("Registration changed")
    east = [c for c in b["cases"] if c["region"]=="se_asia" and c["window"]["row"]>=1904
            and c["window"]["col"]>=2672]
    inventory,roles = [],Counter()
    for c in a["cases"]+b["cases"]:
        if c["stage"]=="retrospective":
            role = "spatial" if c in east else "march_other"
        elif any(intersects(c,q) for q in east):
            role = "excluded"
        elif c["stage"]=="train":
            role = "early" if c["scan_utc"][:10] in ("2024-04-28","2024-07-07") else "fit"
        else:
            role = c["stage"]
        roles[role] += 1
        file = base/"cores"/(c["name"]+".npz")
        if sha256(file)!=c["sha256"]:
            raise ValueError("Mismatched core")
        record = dict(case=c,role=role,context=sha256(fhs_context.cache_path(root,c)))
        if role in ("fit","early"):
            record["history"] = sha256(history.cache_path(root,c))
        inventory.append(record)
    if (len({z["case"]["name"] for z in inventory})!=392 or roles["fit"]+roles["early"]!=35
            or roles["calibration"]!=13 or roles["development"]!=13 or roles["spatial"]!=71):
        raise ValueError(f"Different spatial split {roles}")
    days = {tag:{z["case"]["scan_utc"][:10] for z in inventory if z["role"]==tag}
            for tag in ("fit","early","calibration","development","spatial")}
    if sum(map(len,days.values()))!=len(set.union(*days.values())):
        raise ValueError("Date leakage")
    return dict(inputs={p.name:sha256(p) for p in sources},counts=dict(roles),windows=inventory,
                independent=False,scope="2024 public research windows. March is sealed for this campaign only. "
                "Spatial subset excludes training, early-stop, calibration and selection halos plus a 16-cell gap.")


def freeze(root,refs):
    for folder in (output(root),storage(root)):
        folder.mkdir(exist_ok=True)
    file = output(root)/"split.json"
    manifest = split(root,refs)
    if not file.exists():
        write(file,manifest)
    if manifest!=read(file):
        raise ValueError("Split differs")
    print(manifest["counts"])


def items(root,roles):
    plan = read(output(root)/"split.json")
    base = root.parent/"module3/data"
    labels = {}
    for z in plan["windows"]:
        role,c = z["role"],z["case"]
        if role not in roles:
            continue
        if role=="excluded":
            raise ValueError("No excluded inputs")
        path = base/"cores"/(c["name"]+".npz")
        if sha256(path)!=c["sha256"] or sha256(fhs_context.cache_path(root,c))!=z["context"]:
            raise ValueError(c["name"])
        ctx = fhs_context.load(root,c)
        supervised = role in ("fit","early")
        with np.load(path,allow_pickle=False) as arr:
            allowed = set(thermal.OBSERVED)|{"native"}
            if not supervised:
                allowed.update(("common","positive","weak","background","modis","fhs","lat","lon"))
            a = {k:arr[k] for k in arr.files if k in allowed or k.startswith("c13_")}
        if supervised:
            if sha256(history.cache_path(root,c))!=z["history"]:
                raise ValueError("Different lag record")
        else:
            name = "strata.json" if role in ("spatial","march_other") else "weak_labels.json"
            if name not in labels:
                if sha256(base/name)!=plan["inputs"][name]:
                    raise ValueError("Changed VIIRS source")
                labels[name] = read(base/name)["panels"]
            scans = labels[name][c["key"]][c["scan_utc"]]
            y,x = np.nonzero(a["native"]&a["positive"])
            cells = (y+c["window"]["row"])*FULL_SIZE+x+c["window"]["col"]
            frp = np.full(a["native"].shape,np.nan)
            frp[y,x] = [scans[str(i)]["frp_mw"] for i in cells]
            if not np.array_equal((frp[y,x]>0)&(frp[y,x]<10),a["weak"][y,x]):
                raise ValueError("Invalid power classes")
            a["frp"] = frp
        yield c,a,ctx


def refit_background(rows):
    """Only fit-group FY radiances enter the synthetic 8 to 4 km regression."""
    designs,targets = [],[]
    for c,a,_ in rows:
        raw = guide.measured(inputs.restore(a,"c13_"))
        coarse = block_mean(raw)
        features = guide.features(coarse,a["temporal"],degradation=2)
        sl = guide.core_slice(c,2)
        mask = features[0][sl]
        designs.append([x[sl][mask] for x in features[1:]])
        targets.append((raw-parent_to_child(coarse))[sl][mask])
    u,v = [np.concatenate(x).astype("f8") for x in zip(*designs,strict=True)]
    y = np.concatenate(targets).astype("f8")
    spatial = guide.ridge(u,y)
    return dict(spatial=spatial,guided=guide.ridge(v,y-u@spatial))


def patches(root,rows,spec,device):
    samples,locs,names = [],[],[]
    for c,a,ctx in rows:
        temp = thermal.observed(a,ctx,c["phase"])
        ctx_hist = history.load(root,c)
        seen = temp[16:20].bool().numpy()
        if not np.array_equal(seen,np.isfinite(ctx_hist["past"])):
            raise ValueError("Lag drift")
        v = a["eligible"]
        areas = ctx_hist["area"]
        y,x = np.nonzero(a["native"]&np.isfinite(areas)&(areas>0))
        if not len(y):
            continue
        if min(y.min(),x.min(),v.shape[0]-1-y.max(),v.shape[1]-1-x.max())<16:
            raise ValueError("Insufficient thermal halo")
        bg = simulation.backgrounds(a,inputs.restore(a,"c13_"),spec)
        aux = np.stack([*np.where(seen,ctx_hist["past"],290.),np.where(np.isfinite(areas),areas,4e6),
                        *(np.where(v,bg[k],290.) for k in ("cubic","guided"))]).astype("f4")
        locs.append(np.column_stack((np.full(len(x),len(samples)),y,x)))
        samples.append(torch.cat([temp,torch.from_numpy(aux)]))
        names.append(c["name"])
    bank = torch.stack(samples).to(device)
    if not torch.isfinite(bank).all():
        raise ValueError("Missing features")
    return bank,torch.tensor(np.concatenate(locs),device=device),names
