"""Cache calibrated C13 outputs on registered cores and check 8→4 km transfer separately."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from module1.native_validation import save
from module1.observations import block_mean
from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import inputs, replay, task_sr


def directory(root):
    return root.parent/"module3/data/c13"


def bindings(root,cohort):
    folder = root.parent/"module3"
    fit = read(folder/"c13_fit.json")
    if fit["source"]!=sha256(Path(task_sr.__file__)) or fit["native"]!=sha256(folder/"lock.json"):
        raise ValueError("Different upstream lock or C13 network")
    return dict(source=sha256(Path(__file__)),model=sha256(folder/"c13_fit.json"),
                inputs=sha256(replay.folder(root)/(cohort+".json")))


@torch.inference_mode()
def synthetic(net,deltas,band):
    truth = band.radiance
    coarse = block_mean(truth)
    mask = np.isfinite(coarse).repeat(2,0).repeat(2,1)
    mask[:8] = mask[-8:] = False
    mask[:,:8] = mask[:,-8:] = False
    encoded = net.full(torch.as_tensor(coarse,device=net.device))
    cubic,ok = net.controls.bicubic_x2(coarse,np.isfinite(coarse))
    mask &= ok
    result = Counter(count=int(mask.sum()))
    for method,update in {"frozen":None,**deltas,"cubic":None}.items():
        value = torch.as_tensor(cubic) if method=="cubic" else net.radiance(encoded,update).cpu()
        projected = task_sr.project(value,torch.from_numpy(coarse)).numpy()
        for tag,plane in ((method,value.numpy()),("conserved_"+method,projected)):
            diff = plane[mask].astype(float)-truth[mask]
            if not np.isfinite(diff).all():
                raise ValueError("Missing synthetic reconstruction")
            result[tag] = float(diff@diff)
    return result


def build(root,refs,source,followup,device,cohort):
    dest = directory(root)
    dest.mkdir(exist_ok=True)
    if cohort=="march" and not (dest.parent.parent/"ranking_lock.json").is_file():
        raise ValueError("Lock the candidate ranking study before March replay")
    net,deltas = task_sr.load(root,source,followup,device)
    manifest = bindings(root,cohort)
    entries = {}
    qa = defaultdict(Counter)
    worst = defaultdict(float)
    for c,a,planes in replay.cases(root,refs,cohort):
        group = c["stage"]+"_"+c["phase"] if cohort=="season" else c["key"]
        band = inputs.restore(a,"c13_")
        temp,errs = net.predict(band,deltas)
        for key,value in errs.items():
            if value is not None:
                worst[key] = max(worst[key],value)
        for name,prior in (("cubic","13_bicubic"),("frozen","13_edsr-s17")):
            if not np.array_equal(temp[name],planes[prior],equal_nan=True):
                raise ValueError(f"Frozen C13 temperature changed: {c['name']} {name}")
        qa[group].update(synthetic(net,deltas,band))
        mask = a["native"]
        keep = mask & np.logical_and.reduce([np.isfinite(v) for v in temp.values()])
        qa[group].update(eligible=int(mask.sum()),valid=int(keep.sum()))
        for tag in ("radiometric","task"):
            qa[group][tag+"_absolute_K"] += float(np.abs(temp[tag][keep]-temp["projected_frozen"][keep]).sum())
        path = dest/(c["name"]+".npz")
        if path.exists():
            with np.load(path,allow_pickle=False) as original:
                if not all(np.array_equal(original[k],v,equal_nan=True) for k,v in temp.items()):
                    raise ValueError(f"Different restoration in {path.name}")
        else:
            with path.open("xb") as stream:
                np.savez_compressed(stream,**temp)
        entries[c["name"]] = sha256(path)
        if len(entries)%40==0:
            print(cohort,len(entries),flush=True)
    for stats in qa.values():
        for field in list(stats):
            if field in ("eligible","valid","count"):
                continue
            if field.endswith("_absolute_K"):
                stats[field] /= stats["valid"]
            else:
                stats[field] = (stats[field]/stats["count"])**.5
    record = dict(bindings=manifest,files=entries,synthetic_rmse=qa,max_parent_error=worst)
    index = dest/(cohort+".json")
    if index.exists():
        if read(index)!=record:
            raise ValueError("Different archived C13 temperatures")
    else:
        save(index,record)
    print("max parent error",dict(worst),flush=True)


def cases(root,refs,cohort):
    dest = directory(root)
    index = read(dest/(cohort+".json"))
    if index["bindings"]!=bindings(root,cohort):
        raise ValueError("C13 input drift")
    for c,a,planes in replay.cases(root,refs,cohort):
        path = dest/(c["name"]+".npz")
        if sha256(path)!=index["files"][c["name"]]:
            raise ValueError("C13 temperatures changed")
        with np.load(path,allow_pickle=False) as data:
            yield c,a,planes,dict(data)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ("root","refs","source","followup"):
        cli.add_argument("--"+key,type=Path,required=True)
    cli.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    cli.add_argument("--cohort",choices=("season","march"),required=True)
    args=cli.parse_args()
    torch.set_num_threads(1)
    if args.device=="cuda":
        torch.cuda.set_per_process_memory_fraction(.24)
    build(**vars(args))
