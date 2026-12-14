"""Separate the effect of centering the detector from exposing EDSR's 2 km hidden features."""

import argparse
from collections import defaultdict
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from module1.native_validation import save
from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import evaluation, inputs, joint, joint_study, joint_train, protocol, task_study


ARMS = ("parent","cubic","frozen","detached","joint","only_center","only_feature")
TRAIN_NET = ("joint","detached","only_center","only_feature")


class Detector(joint.Detector):
    def __init__(self):
        super().__init__()
        self.detail = nn.Sequential(nn.Conv2d(64,8,1),nn.SiLU(),nn.Conv2d(8,1,3,padding=1))

    def forward(self,batch,temperature,hidden,center=True):
        valid = batch["valid"]
        def adjust(module,args,output):
            if hidden is not None:
                high = hidden-F.avg_pool2d(hidden,5,1,2,count_include_pad=False)
                output = output+.5*self.detail(F.group_norm(high,8)*valid)
            if center:
                mean = (output*valid).sum((2,3),keepdim=True)/valid.sum((2,3),keepdim=True).clamp_min(1)
                output = output-mean
            return output
        # Change only the input to the existing bounded score, keeping the native skip and mask.
        hook = self.logit.register_forward_hook(adjust)
        try:
            return super().forward(batch,temperature)
        finally:
            hook.remove()


def features(batch,method,net):
    if net is None:
        return joint.background(method,None,batch)[0],None
    buffer = []
    hook = net.backbone.tail[-1].register_forward_pre_hook(lambda module,args:buffer.append(args[0]))
    try:
        temp,_ = joint.background(method,net,batch)
    finally:
        hook.remove()
    hidden, = buffer
    if method=="detached":
        return temp.detach(),hidden.detach()
    return temp,None if method=="only_center" else hidden


def train(base,examples,method,device):
    torch.manual_seed(joint.SEED)
    head = Detector().to(device)
    start = joint_train.digest(head)
    update = method in TRAIN_NET
    net = None if method in ("parent","cubic") else copy.deepcopy(base).requires_grad_(update)
    params = [dict(params=head.parameters(),lr=.002)]
    if update:
        params.append(dict(params=net.parameters(),lr=8e-6))
    opt = torch.optim.AdamW(params,weight_decay=.001)
    rng = np.random.default_rng(joint.SEED)
    log,grad = [],None
    for _ in range(joint.EPOCHS):
        losses = []
        for ids in rng.permutation(len(examples)).reshape(-1,4):
            batch = joint.stack([examples[i] for i in ids])
            opt.zero_grad(set_to_none=True)
            bt,h = features(batch,method,net)
            out = head(batch,bt,h,method!="only_feature")
            loss,classification,_ = joint.objective(out,batch,"joint")
            if update:
                if grad is None:
                    g = torch.autograd.grad(classification,net.backbone.head.weight,retain_graph=True,allow_unused=True)[0]
                    grad = 0. if g is None else float(g.norm())
                    if (grad>0)!=(method!="detached"):
                        raise ValueError("Unexpected detection gradient")
                loss = loss+.08*joint.auxiliary(net,batch)[0]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
            if update:
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach())
        log.append(float(torch.stack(losses).mean()))
    state = dict(head=head.cpu().state_dict())
    if update:
        state["sr"] = net.cpu().state_dict()
    return state,dict(initial=start,final=joint_train.digest(head),classification_input_gradient=grad,loss=log)


def directory(root):
    return joint_train.folder(root)/"features"


def lock_file(root):
    return root.parent/"module3/feature_lock.json"


def locked(root):
    joint_study.checked(root)
    record = read(lock_file(root))
    if record["source"]!=sha256(Path(__file__)) or record["base"]!=sha256(joint_study.path(root)):
        raise ValueError("Changed feature protocol")
    return record


def fit(root,refs,source,followup,device):
    joint_study.checked(root)
    folder = directory(root)
    folder.mkdir(exist_ok=True)
    base = joint_train.backbone(root,source,followup,device)
    examples,train_rows = joint_train.training(root,refs,device)
    primary = joint_study.check_fit(root)
    if train_rows!=primary["train"] or joint_train.digest(base)!=primary["backbone"]:
        raise ValueError("Starting conditions changed")
    for name in ARMS:
        file = folder/(name+".pt")
        meta = file.with_suffix(".json")
        if meta.exists():
            if read(meta)["source"]!=sha256(Path(__file__)) or read(meta)["weights"]!=sha256(file):
                raise ValueError("Changed feature checkpoint")
            continue
        state,record = train(base,examples,name,device)
        with TemporaryDirectory(dir=folder) as tmp:
            tmp_file = Path(tmp)/file.name
            torch.save(state,tmp_file)
            tmp_file.rename(file)
        save(meta,dict(**record,source=sha256(Path(__file__)),weights=sha256(file)))
        print(name,record["classification_input_gradient"],record["loss"][-1],flush=True)


class Models:
    def __init__(self,root,source,followup,device,methods=ARMS,*,calibrating=False):
        self.head,self.sr,self.meta = {},{},{}
        self.device = device
        fit = joint_study.check_fit(root)
        for method in methods:
            if method=="native":
                continue
            file = directory(root)/(method+".pt")
            spec = read(file.with_suffix(".json"))
            if (spec["weights"]!=sha256(file) or spec["source"]!=sha256(Path(__file__))
                    or not calibrating and spec!=locked(root)["arms"][method]):
                raise ValueError("Unverified feature checkpoint")
            state = torch.load(file,map_location="cpu",weights_only=True)
            model = Detector()
            model.load_state_dict(state["head"],strict=True)
            if joint_train.digest(model)!=spec["final"]:
                raise ValueError("Changed head")
            net = None
            if method not in ("parent","cubic"):
                net = joint_train.backbone(root,source,followup,device)
                if joint_train.digest(net)!=fit["backbone"]:
                    raise ValueError("Changed EDSR initialization")
                if method in TRAIN_NET:
                    net.load_state_dict(state["sr"],strict=True)
            self.sr[method],self.head[method],self.meta[method] = net,model.to(device).eval(),spec
        if len({r["initial"] for r in self.meta.values()})>1:
            raise ValueError("Unequal detector initialization")

    @torch.inference_mode()
    def forward(self,x,diagnose=False):
        batch = joint.stack([x])
        outputs,stored,qa = {},{},{}
        for name,model in self.head.items():
            net = self.sr[name]
            temp,h = features(batch,name,net)
            outputs[name] = model(batch,temp,h,name!="only_feature")[0,0].cpu().numpy()
            if diagnose:
                stored[name] = temp,h
                if net is not None:
                    ok = F.avg_pool2d(batch["ok"].float(),2)==1
                    qa[name] = float(joint.auxiliary(net,batch)[1]) if ok[:,:,4:-4,4:-4].any() else None
        if diagnose:
            head = self.head["joint"]
            bt,h = stored["joint"]
            bt0,h0 = stored["frozen"]
            for name,u,v in (("fix_frozen",bt0,h0),("fix_radiance",bt0,h),("fix_latent",bt,h0),
                             ("fix_off",bt,None)):
                outputs[name] = head(batch,u,v)[0,0].cpu().numpy()
        return outputs,qa


def run(root,refs,source,followup,device,cohort):
    freeze = cohort is None
    base = joint_study.checked(root)
    if freeze:
        fit(root,refs,source,followup,device)
    else:
        spec = locked(root)
    models = Models(root,source,followup,device,calibrating=freeze)
    data = root.parent/"module3/data"
    dest = lock_file(root) if freeze else data/("features_"+cohort+".json")
    if dest.exists():
        raise FileExistsError(dest)
    pos = data/("positions.json" if cohort=="march" else "seasonal_positions.json")
    if sha256(pos)!=(protocol.checked(root)["positions"] if cohort=="march" else base["positions"]):
        raise ValueError("Different reference")
    positions = read(pos)["panels"]
    groups = defaultdict(lambda:defaultdict(list))
    windows,quality = [],defaultdict(list)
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
        if windows!=base["windows"]:
            raise ValueError("Unmatched development windows")
        phases = {}
        for phase in ("night","day"):
            t = [joint_study.assess(task_study.align(groups[phase,stage],positions.get("season_"+phase,{})),phase)
                 for stage in ("calibration","development")]
            phases[phase] = joint_study.choose(phase,*t,options)
            print(phase,phases[phase]["selected"],flush=True)
        save(dest,dict(base=sha256(joint_study.path(root)),source=sha256(Path(__file__)),arms=models.meta,
                       phases=phases,scope="Exploratory. Centered score and learned pre-output C13 pathway."))
    else:
        panels = {}
        prior = read(root/"native/shortlist.json")["panels"]
        for (key,budget),rows in groups.items():
            scans = task_study.align(rows,positions.get(key,{}))
            if budget in prior[key]:
                evaluation.check_control(scans,prior[key][budget],budget)
            panels.setdefault(key,{})[budget] = scans
        with TemporaryDirectory(dir=data) as tmp:
            src = Path(tmp)/dest.name
            src.write_text(json.dumps(dict(independent=False,lock=sha256(dest.parent.parent/"feature_lock.json"),
                                           panels=panels,quality=quality),allow_nan=False,separators=(",",":")),encoding="utf8")
            src.rename(dest)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ("root","refs","source","followup"):
        cli.add_argument("--"+key,type=Path,required=True)
    cli.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    cli.add_argument("--cohort",choices=("season","march"))
    args = cli.parse_args()
    joint_train.configure(args.device)
    run(**vars(args))
