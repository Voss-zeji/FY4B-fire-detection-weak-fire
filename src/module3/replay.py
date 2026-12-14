"""Materialize label-free, co-registered module 3 temperatures once per registered core."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import torch

from module1.native_validation import save
from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import inputs, reconstruction


METHODS = ("edsr-s17", "edsr-s29", "edsr-s41", "plksr-s17")


def folder(root):
    return root.parent/"module3/data/temperatures"


def build(args):
    torch.set_num_threads(1)
    if args.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(.24)
    out = folder(args.root)
    out.mkdir(parents=True, exist_ok=True)
    predict, models = reconstruction.load(args.source, args.followup, args.device, METHODS)
    if args.cohort == "season":
        hat, info = reconstruction.load(args.source, args.followup, args.device, ("hat-s17",))
        models.update(info)
    meta = dict(models=models, engine=sha256(Path(reconstruction.__file__)), replay=sha256(Path(__file__)),
                inputs=sha256(out.parent/"cores"/(args.cohort+".json")))
    # JSON roundtrip normalizes immutable tuples in architecture metadata.
    meta = json.loads(json.dumps(meta, allow_nan=False))
    start = monotonic()
    items = {}
    for c,a in inputs.roster(args.root,args.refs,args.cohort):
        name = c["name"]
        path = out/(name+".npz")
        receipt = path.with_suffix(".json")
        if receipt.exists():
            if read(receipt) != dict(bindings=meta, core=c["sha256"], data=sha256(path)):
                raise ValueError("Change to a frozen reconstruction or input")
        else:
            bands = inputs.restore(a,"c07_"), inputs.restore(a,"c13_")
            planes = predict(*bands)
            if args.cohort == "season" and c["stage"] == "development":
                planes["07_hat-s17"] = hat(*bands)["07_hat-s17"]
            if any(p.shape != a["eligible"].shape or p.dtype != np.float32 for p in planes.values()):
                raise ValueError("Incorrect reconstruction dtype or grid")
            with TemporaryDirectory(dir=out) as tmp:
                target = Path(tmp)/path.name
                np.savez_compressed(target, **planes)
                target.rename(path)
            save(receipt,dict(bindings=meta, core=c["sha256"], data=sha256(path)))
        items[name] = read(receipt)["data"]
        if len(items)%20==0:
            print(args.cohort, len(items), name, round(monotonic()-start,1), "s", flush=True)
    index = out/(args.cohort+".json")
    result = dict(bindings=meta, cases=items)
    if not index.exists():
        save(index,result)
    if read(index) != result:
        raise ValueError("Different reconstruction inventory")
    print(index.name,len(items),sha256(index),flush=True)


def cases(root, refs, cohort):
    out = folder(root)
    manifest = read(out/(cohort+".json"))
    binding = manifest["bindings"]
    if (binding["engine"] != sha256(Path(reconstruction.__file__)) or binding["replay"] != sha256(Path(__file__))
            or binding["inputs"] != sha256(out.parent/"cores"/(cohort+".json"))):
        raise ValueError("Changed reconstruction code or data")
    for c, a in inputs.roster(root,refs,cohort):
        path = out/(c["name"]+".npz")
        if manifest["cases"][c["name"]] != sha256(path):
            raise ValueError("Invalid reconstruction cache")
        with np.load(path,allow_pickle=False) as planes:
            yield c, a, dict(planes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root","refs","source","followup"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--cohort",choices=("season","march"),required=True)
    build(parser.parse_args())
