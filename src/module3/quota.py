"""An explicit smooth top-K detection objective. No product positions or fire labels at inference."""

import argparse
import copy
import json
from pathlib import Path
from collections import defaultdict
from tempfile import TemporaryDirectory

import numpy as np
import torch

from module1.native_validation import save
from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import evaluation, inputs, joint, joint_train, joint_study, protocol, task_study


METHODS = ("parent","cubic","frozen","detached","joint")
TAU = .22


def relaxed(logits,k,tau=TAU):
    """Logistic inclusion at a moving threshold. Differentiate the sum(p)=K constraint."""
    if not 0<=k<=logits.numel() or tau<=0:
        raise ValueError("Invalid smooth quota")
    if k in (0,logits.numel()):
        return 0.*logits+float(k>0)
    with torch.no_grad():
        low,high = logits.min()-20*tau,logits.max()+20*tau
        for _ in range(30):
            mid = (low+high)/2
            above = torch.sigmoid((logits-mid)/tau).sum()>k
            low,high = torch.where(above,mid,low),torch.where(above,high,mid)
        price = (low+high)/2
        p = torch.sigmoid((logits-price)/tau)
        w = p*(1-p)
        w = w/w.sum().clamp_min(1e-12)
    # d price / d logit_i = p_i(1-p_i) / sum_j p_j(1-p_j)
    threshold = price+torch.sum(w*(logits-logits.detach()))
    return torch.sigmoid((logits-threshold)/tau)


def loss(offset,batch,quotas):
    values = batch["skip"]+offset
    costs = []
    for i,k in enumerate(quotas):
        if k==0:
            continue
        pool = batch["pool"][i]
        p = relaxed(values[i][pool],k)
        # The phase indicator outside the valid footprint is zero. Read it on the candidates.
        weak = batch["weak"][i][pool].float()*batch["static"][i,0:1][pool]
        benefit = batch["truth"][i][pool].float()+weak-.5*batch["bg"][i][pool].float()
        costs.append(-(p*benefit).sum()/k)
    return torch.stack(costs).mean() if costs else offset.sum()*0.


def train_arm(base,examples,rows,method,device):
    torch.manual_seed(joint.SEED)
    head = joint.Detector().to(device)
    start = joint_train.digest(head)
    update = method in ("detached","joint")
    net = copy.deepcopy(base).requires_grad_(update)
    params = [dict(params=head.parameters(),lr=.002)]
    if update:
        params.append(dict(params=net.parameters(),lr=8e-6))
    opt = torch.optim.AdamW(params,weight_decay=.001)
    rng = np.random.default_rng(joint.SEED)
    history,probe = [],None
    for _ in range(joint.EPOCHS):
        epoch = []
        for ids in rng.permutation(len(examples)).reshape(-1,4):
            batch = joint.stack([examples[i] for i in ids])
            quotas = [rows[i]["k"] for i in ids]
            opt.zero_grad(set_to_none=True)
            bt,_ = joint.background(method,net,batch)
            out = head(batch,bt.detach() if method=="detached" else bt)
            point,_,_ = joint.objective(out,batch,"no_location")
            quota = loss(out,batch,quotas)
            if update and probe is None and sum(quotas)>0:
                g = torch.autograd.grad(quota,net.backbone.head.weight,allow_unused=True,retain_graph=True)[0]
                probe = float(g.norm()) if g is not None else 0.
                if (probe>0)!=(method=="joint"):
                    raise ValueError("Top-K gradient did not follow the declared path")
            total = point+2*quota
            if update:
                total = total+.08*joint.auxiliary(net,batch)[0]
            total.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
            if update:
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            epoch.append(torch.stack((point.detach(),quota.detach())))
        history.append(torch.stack(epoch).mean(0).cpu().tolist())
    state = {"head":head.cpu().state_dict()}
    if update:
        state["sr"] = net.cpu().state_dict()
    return state,dict(start=start,trained=joint_train.digest(head),quota_input_grad=probe,curves=history)


def folder(root):
    return joint_train.folder(root)/"quota"


def lock_file(root):
    return root.parent/"module3/quota_lock.json"


def locked(root):
    joint_study.checked(root)
    record = read(lock_file(root))
    if record["source"]!=sha256(Path(__file__)) or record["base"]!=sha256(joint_study.path(root)):
        raise ValueError("Changed quota experiment")
    return record


def train(root,refs,source,followup,device):
    joint_study.checked(root)
    dest = folder(root)
    dest.mkdir(exist_ok=True)
    fit = joint_study.check_fit(root)
    base = joint_train.backbone(root,source,followup,device)
    examples,rows = joint_train.training(root,refs,device)
    if rows!=fit["train"] or joint_train.digest(base)!=fit["backbone"]:
        raise ValueError("Different starting conditions")
    for method in METHODS:
        path = dest/(method+".pt")
        receipt = path.with_suffix(".json")
        if receipt.exists():
            if read(receipt)["source"]!=sha256(Path(__file__)) or read(receipt)["weights"]!=sha256(path):
                raise ValueError("Changed top-K weights")
            continue
        state,record = train_arm(base,examples,rows,method,device)
        if record["start"]!=fit["arms"][method]["init_head"]:
            raise ValueError("Initial detector changed")
        with TemporaryDirectory(dir=dest) as tmp:
            weight = Path(tmp)/path.name
            torch.save(state,weight)
            weight.rename(path)
        save(receipt,dict(**record,source=sha256(Path(__file__)),weights=sha256(path)))
        print(method,record["quota_input_grad"],record["curves"][-1],flush=True)


class Models(joint_study.Models):
    def __init__(self,root,source,followup,device,methods=METHODS,*,calibrating=False):
        self.head,self.sr,self.device = {},{},device
        fit = joint_study.check_fit(root)
        self.metadata = {}
        for name in methods:
            if name=="native":
                continue
            path = folder(root)/(name+".pt")
            record = read(path.with_suffix(".json"))
            if (record["source"]!=sha256(Path(__file__)) or record["weights"]!=sha256(path)
                    or not calibrating and locked(root)["arms"][name]!=record):
                raise ValueError("Unverified quota model")
            payload = torch.load(path,map_location="cpu",weights_only=True)
            head = joint.Detector()
            head.load_state_dict(payload["head"],strict=True)
            if joint_train.digest(head)!=record["trained"]:
                raise ValueError("Detector mismatch")
            net = None
            if name not in ("parent","cubic"):
                net = joint_train.backbone(root,source,followup,device)
                if joint_train.digest(net)!=fit["backbone"]:
                    raise ValueError("Changed C13 backbone")
                if "sr" in payload:
                    net.load_state_dict(payload["sr"],strict=True)
            self.head[name],self.sr[name] = head.to(device).eval(),net
            self.metadata[name] = record


def run(root,refs,source,followup,device,cohort):
    freeze = cohort is None
    if freeze:
        train(root,refs,source,followup,device)
    else:
        spec = locked(root)
    models = Models(root,source,followup,device,calibrating=freeze)
    data = root.parent/"module3/data"
    schedule = joint_study.checked(root)
    pos = data/("positions.json" if cohort=="march" else "seasonal_positions.json")
    if sha256(pos)!=(protocol.checked(root)["positions"] if cohort=="march" else schedule["positions"]):
        raise ValueError("Changed reference data")
    points = read(pos)["panels"]
    groups = defaultdict(lambda:defaultdict(list))
    windows,quality = [],defaultdict(list)
    out = lock_file(root) if freeze else data/f"quota_{cohort}.json"
    if out.exists():
        raise FileExistsError(out)
    for c,a in inputs.roster(root,refs,cohort or "season"):
        phase = c["phase"]
        if freeze and c["stage"]=="train":
            continue
        fields,qa = models.forward(joint_train.prepare(a,phase,device),not freeze)
        if freeze:
            options = {("native" if n=="native" else f"{n}_{g}"):(n,g) for n,g in joint_study.CHOICES}
            windows.append(c["name"])
        else:
            quality[c["key"]].append(qa)
            options = {k:(k,1.) for k in ("native",*fields)}
            options["selected"] = spec["phases"][phase]["selected"]
        for budget in (("released",) if freeze else ("released","fhs")):
            domain = a["native" if budget=="released" else "common"]
            b = protocol.proposal(a,domain,int(a[budget].sum()))
            scores = joint_study.routes(fields,b,options)
            row = evaluation.score_core(c,a,None,joint_study.history_support(a),budget,None,ranked=scores)
            key = (phase,c["stage"]) if freeze else (c["key"],budget)
            groups[key][c["scan_utc"]].append(row)
    if freeze:
        if windows!=schedule["windows"]:
            raise ValueError("Different model selection windows")
        phases = {}
        for phase in ("night","day"):
            tables = [joint_study.assess(task_study.align(groups[phase,role],points.get("season_"+phase,{})),phase)
                      for role in ("calibration","development")]
            phases[phase] = joint_study.choose(phase,*tables,options)
            print(phase,phases[phase]["selected"],flush=True)
        save(out,dict(base=sha256(joint_study.path(root)),source=sha256(Path(__file__)),arms=models.metadata,
                      phases=phases,scope="Exploratory only. Matched training, loss = no_location + 2*quota."))
    else:
        panels = {}
        prior = read(root/"native/shortlist.json")["panels"]
        for (key,budget),batch in groups.items():
            scans = task_study.align(batch,points.get(key,{}))
            if budget in prior[key]:
                evaluation.check_control(scans,prior[key][budget],budget)
            panels.setdefault(key,{})[budget] = scans
        with TemporaryDirectory(dir=data) as tmp:
            staged = Path(tmp)/out.name
            staged.write_text(json.dumps(dict(lock=sha256(lock_file(root)),panels=panels,quality=quality,
                                               independent=False),allow_nan=False,separators=(",",":")),encoding="utf8")
            staged.rename(out)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ("root","refs","source","followup"):
        cli.add_argument("--"+key,type=Path,required=True)
    cli.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    cli.add_argument("--cohort",choices=("season","march"))
    args=cli.parse_args()
    joint_train.configure(args.device)
    run(**vars(args))
