"""Train matched 2 km detection heads and verify the detection-only gradient into C13 EDSR."""

import argparse
import copy
import hashlib
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from module1.native_validation import save
from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import inputs, joint, protocol, task_sr, task_study


def folder(root):
    return root.parent/"module3/data/joint"


def identity(root):
    out = root.parent/"module3"
    task_study.checked(root)
    return {p.name:sha256(p) for p in (Path(__file__),Path(joint.__file__),out/"lock.json",
                                       out/"ranking_lock.json",out/"data/cores/season.json")}


def backbone(root,source,followup,device):
    net = task_sr.Emitter(source,followup,protocol.checked(root),device).model
    net.precision = "fp32"
    return net


def prepare(a,phase,device):
    return joint.observed(a["temperature"],inputs.restore(a,"c13_"),a["eligible"],
                          a["temporal"],a["edge"],phase,device)


def training(root,refs,device):
    split = task_study.checked(root)["dates"]
    examples,roster = [],[]
    for c,a in inputs.roster(root,refs,"season"):
        if split[c["scan_utc"][:10]] != c["stage"]:
            raise ValueError("Changed training role")
        if c["stage"]!="train":
            continue
        x = prepare(a,c["phase"],device)
        b = protocol.proposal(a,a["native"],int(a["released"].sum()))
        item = joint.supervised(x,b,a)
        examples.append(item)
        roster.append(dict(name=c["name"],utc=c["scan_utc"],k=b.k,
                           **{key:int(item[key].sum()) for key in ("pool","truth","bg","weak")}))
    if len(roster)!=48 or len({r["utc"][:10] for r in roster})!=6:
        raise ValueError("Expected the registered train-only cores")
    return examples,roster


def digest(net):
    h = hashlib.sha256()
    for value in net.state_dict().values():
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def fit(base,examples,method,device):
    torch.manual_seed(joint.SEED)
    head = joint.Detector().to(device)
    start_hash = digest(head)
    learn = method in joint.LEARNED
    net = copy.deepcopy(base).requires_grad_(learn)
    params = [dict(params=head.parameters(),lr=.002)]
    if learn:
        params.append(dict(params=net.parameters(),lr=8e-6))
    opt = torch.optim.AdamW(params,weight_decay=.001)
    rng = np.random.default_rng(joint.SEED)
    log,check = [],{}
    for epoch in range(joint.EPOCHS):
        epoch_loss = []
        for batch_ids in rng.permutation(len(examples)).reshape(-1,4):
            batch = joint.stack([examples[i] for i in batch_ids])
            opt.zero_grad(set_to_none=True)
            bt,_ = joint.background(method,net,batch)
            if method=="detached":
                bt = bt.detach()
            delta = head(batch,bt)
            task,cls,loc = joint.objective(delta,batch,method)
            if not check and int(batch["truth"].sum()) and int(batch["bg"].sum()):
                result = {}
                if learn:
                    layers = [net.backbone.head.weight,net.backbone.body[0].body[0].weight,net.backbone.tail[-1].weight]
                    grad = torch.autograd.grad(cls,layers,allow_unused=True,retain_graph=True)
                    for name,g in zip(("input","block1","output"),grad,strict=True):
                        result[name] = float(g.norm()) if g is not None else 0.
                check = dict(batch=batch_ids.tolist(),classification_gradients=result,
                             head=float(torch.autograd.grad(cls,head.logit[-1].weight,retain_graph=True)[0].norm()))
                if learn and any((v>0)!=(method!="detached") for v in result.values()):
                    raise ValueError("Classification gradient did not follow its registered path")
            if learn and method!="no_aux":
                aux,_ = joint.auxiliary(net,batch)
                loss = task+.08*aux
            else:
                loss = task
            loss.backward()
            # Separate clipping keeps a detached reconstruction update independent of detector gradients.
            torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
            if learn:
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            epoch_loss.append(torch.stack((loss.detach(),cls.detach(),loc.detach())))
        log.append(torch.stack(epoch_loss).mean(0).cpu().tolist())
    with torch.no_grad():
        change = torch.stack([(x-y).square().sum() for x,y in zip(net.parameters(),base.parameters(),strict=True)]).sum().sqrt()
    if not check or (float(change)>0)!=learn or digest(head)==start_hash:
        raise ValueError("Missing training or parameter evidence")
    payload = dict(head=head.cpu().state_dict())
    if learn:
        payload["sr"] = net.cpu().state_dict()
    return payload,dict(init_head=start_hash,trained_head=digest(head),step_count=joint.EPOCHS*12,
                        sr_l2_change=float(change),gradient_probe=check,loss_total_classifier_location=log)


def train(root,refs,source,followup,device):
    dest = folder(root)
    dest.mkdir(exist_ok=True)
    bindings = identity(root)
    net = backbone(root,source,followup,device)
    examples,roster = training(root,refs,device)
    records = {}
    for method in joint.ARMS:
        weights = dest/(method+".pt")
        receipt = weights.with_suffix(".json")
        if receipt.exists():
            old = read(receipt)
            if old["bindings"]!=bindings or old["weights"]!=sha256(weights) or old["arm"]!=method:
                raise ValueError("Different previous joint fit")
        else:
            t0 = monotonic()
            payload,record = fit(net,examples,method,device)
            temp = dest/(method+".partial")
            with temp.open("xb") as stream:
                torch.save(payload,stream)
            temp.rename(weights)
            save(receipt,dict(arm=method,bindings=bindings,weights=sha256(weights),**record))
            print(method,round(monotonic()-t0,1),"sec",record["gradient_probe"],
                  "loss",np.round(record["loss_total_classifier_location"][-1],4),flush=True)
        records[method] = read(receipt)
    if len({r["init_head"] for r in records.values()})!=1:
        raise ValueError("Unmatched detector initialization")
    out = dest.parent.parent/"joint_fit.json"
    result = dict(bindings=bindings,arms=records,train=roster,seed=joint.SEED,epochs=joint.EPOCHS,
                  device=device,torch=str(torch.__version__),precision="float32",backbone=digest(net),
                  parameters=sum(x.numel() for x in net.parameters()),
                  peak_memory_mib=round(torch.cuda.max_memory_allocated()/2**20,1) if device=="cuda" else None)
    if not out.exists():
        save(out,result)
    elif read(out)["arms"]!=records:
        raise ValueError("Different archive of joint arms")


def configure(device):
    torch.set_num_threads(1)
    if device=="cuda":
        torch.cuda.set_per_process_memory_fraction(.27)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root","refs","source","followup"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    args=parser.parse_args()
    configure(args.device)
    train(**vars(args))
