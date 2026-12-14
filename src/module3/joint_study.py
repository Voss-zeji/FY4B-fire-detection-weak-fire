"""Lock a detection-first choice on seasonal windows and replay the registered March cores."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from module1.native_validation import save
from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import evaluation, inputs, joint, joint_train, protocol, task_study


SWAPS = ("parent","cubic","frozen","detached")
CHOICES = (("native",0.),)+tuple((name,g) for g in joint.MIX[1:] for name in ("parent","frozen","joint"))


def path(root):
    return root.parent/"module3/joint_lock.json"


def check_fit(root):
    fit = read(path(root).parent/"joint_fit.json")
    if fit["bindings"]!=joint_train.identity(root) or set(fit["arms"])!=set(joint.ARMS):
        raise ValueError("Different joint training code, cohort or checkpoints")
    return fit


def checked(root):
    spec = read(path(root))
    if (spec["source"]!=sha256(Path(__file__)) or spec["fit"]!=sha256(path(root).parent/"joint_fit.json")
            or spec["base"]!=sha256(root/"native/shortlist_lock.json")):
        raise ValueError("Different selection logic, checkpoint list or native vote")
    return spec


class Models:
    """Separate model weights but identical architecture and calibration in all comparisons."""
    def __init__(self,root,source,followup,device,methods=joint.ARMS):
        self.device = device
        self.head,self.sr = {},{}
        fit = check_fit(root)
        for name in dict.fromkeys(methods):
            if name=="native":
                continue
            file = joint_train.folder(root)/(name+".pt")
            meta = fit["arms"][name]
            if sha256(file)!=meta["weights"]:
                raise ValueError(f"Changed weights for {name}")
            state = torch.load(file,map_location="cpu",weights_only=True)
            model = joint.Detector()
            model.load_state_dict(state["head"],strict=True)
            if joint_train.digest(model)!=meta["trained_head"]:
                raise ValueError("Different detector identity")
            self.head[name] = model.to(device).eval()
            net = None
            if name not in ("parent","cubic"):
                net = joint_train.backbone(root,source,followup,device)
                if joint_train.digest(net)!=fit["backbone"]:
                    raise ValueError("Inconsistent C13 source")
                if name in joint.LEARNED:
                    net.load_state_dict(state["sr"],strict=True)
                net.eval()
            self.sr[name] = net

    @torch.inference_mode()
    def forward(self,x,diagnose=False):
        batch = joint.stack([x])
        fields,temps,qa = {},{},{}
        for method,head in self.head.items():
            net = self.sr[method]
            temp,rad = joint.background(method,net,batch)
            fields[method] = head(batch,temp)[0,0].cpu().numpy()
            if diagnose:
                temps[method] = temp
                if rad is not None:
                    err = torch.nn.functional.avg_pool2d(rad,2)-batch["raw"]
                    if not torch.isfinite(temp[batch["valid"]]).all() or err.abs().max()>4e-6:
                        raise ValueError("Invalid calibrated field or parent inconsistency")
                    qa[method+"_parent"] = float(err.abs().max())
                if net is not None:
                    # Match the supervised 8→4 km footprint, including the eight-cell crop.
                    support = torch.nn.functional.avg_pool2d(batch["ok"].float(),2)==1
                    if not support[:,:,4:-4,4:-4].any():
                        qa[method+"_synthetic_rmse"] = None
                    else:
                        qa[method+"_synthetic_rmse"] = float(joint.auxiliary(net,batch)[1])
        if diagnose:
            for name in SWAPS:
                fields["fix_"+name] = self.head["joint"](batch,temps[name])[0,0].cpu().numpy()
            delta = (temps["joint"]-temps["frozen"])[batch["valid"]].abs()
            qa["bt_cells"] = delta.numel()
            qa["bt_abs_sum"] = float(delta.double().sum())
        return fields,qa

    def weak_probe(self,c,a):
        # Probe just the weak-positive term, with no auxiliary, location or negative gradient.
        if c["stage"]!="train" or c["phase"]!="night":
            raise ValueError("Probe training nights only")
        x = joint_train.prepare(a,"night",self.device)
        b = protocol.proposal(a,a["native"],int(a["released"].sum()))
        batch = joint.stack([joint.supervised(x,b,a)])
        mask = batch["weak"]
        if not mask.any():
            return None
        probe = {"core":c["name"],"n":int(mask.sum())}
        for method in ("joint","detached"):
            net = self.sr[method].requires_grad_(True)
            temp,_ = joint.background(method,net,batch)
            if method=="detached":
                temp = temp.detach()
            logits = batch["skip"]+self.head[method](batch,temp)
            loss = torch.nn.functional.softplus(-logits[mask]).mean()
            grad = torch.autograd.grad(loss,[net.backbone.head.weight,net.backbone.tail[-1].weight],allow_unused=True)
            probe[method] = [0. if v is None else float(v.norm()) for v in grad]
            net.requires_grad_(False)
        if not all(v>0 and np.isfinite(v) for v in probe["joint"]) or any(probe["detached"]):
            raise ValueError("Weak-fire classification path inconsistent")
        return probe


def routes(fields,b,options):
    return {label:(b.base[b.pool] if name=="native" else joint.ranked(b,fields[name],gain))
            for label,(name,gain) in options.items()}


def history_support(a):
    return {"07":a["eligible"],"13":a["eligible"]}


def assess(scans,phase):
    result = {}
    for arm in next(iter(scans.values()))["methods"]:
        sums = Counter()
        shifts = []
        for row in scans.values():
            rec = row["methods"][arm]
            sums.update(rec["counts"])
            if phase=="day":
                anchor = row["methods"]["native"]["km"]
                shifts.extend(rec["km"][v]-anchor[v] for v in sorted(rec["km"].keys() & anchor.keys()))
        result[arm] = {k:sums[k] for k in ("alerts","exact","weak_exact","one_cell","background_alerts")}
        if phase=="day":
            result[arm].update(paired=len(shifts),mean_delta_km=float(np.mean(shifts)) if shifts else None)
    return result


def choose(phase,cal,dev,options):
    """A new default needs reproducible gains, not just one additional hit on one date."""
    def eligible(table,key):
        trial,base = table[key],table["native"]
        return (trial["background_alerts"]<=base["background_alerts"] and trial["exact"]>=base["exact"]
                and trial["one_cell"]>=base["one_cell"] and
                (trial["weak_exact"]>=base["weak_exact"] if phase=="night" else
                 trial["mean_delta_km"] is not None and trial["mean_delta_km"]<=0))
    admitted = [key for key in options if key=="native" or (eligible(cal,key) and eligible(dev,key))]
    def score(key):
        a,b = cal[key],dev[key]
        primary = "weak_exact" if phase=="night" else "exact"
        return (a[primary]+b[primary], a["exact"]+b["exact"], a["one_cell"]+b["one_cell"],
                -a["background_alerts"]-b["background_alerts"])
    best = max(admitted,key=score)
    return dict(selected=options[best],admitted=admitted,calibration=cal,development=dev)


def freeze(root,refs,models):
    out = path(root)
    if out.exists():
        raise FileExistsError(out)
    data = out.parent/"data"
    coords = data/"seasonal_positions.json"
    if sha256(coords)!=read(out.parent/"c13_fit.json")["positions"]:
        raise ValueError("Changed seasonal positions")
    points = read(coords)["panels"]["season_day"]
    options = {("native" if name=="native" else f"{name}_{gain}"): (name,gain) for name,gain in CHOICES}
    groups = defaultdict(lambda:defaultdict(list))
    probe = None
    windows = []
    for c,a in inputs.roster(root,refs,"season"):
        if c["stage"]=="train":
            if probe is None and c["phase"]=="night":
                probe = models.weak_probe(c,a)
            continue
        phase = c["phase"]
        phase_key = (phase,c["stage"])
        fields,_ = models.forward(joint_train.prepare(a,phase,models.device))
        b = protocol.proposal(a,a["native"],int(a["released"].sum()))
        row = evaluation.score_core(c,a,None,history_support(a),"released",None,ranked=routes(fields,b,options))
        groups[phase_key][c["scan_utc"]].append(row)
        windows.append(c["name"])
    if len(windows)!=32 or probe is None:
        raise ValueError("Incomplete tuning or missing weak positives")
    phases = {}
    for phase in ("night","day"):
        tables = [assess(task_study.align(groups[phase,role],points if phase=="day" else {}),phase)
                  for role in ("calibration","development")]
        phases[phase] = choose(phase,*tables,options)
        print(phase,phases[phase]["selected"],phases[phase]["admitted"],flush=True)
    print("weak_probe",probe,flush=True)
    save(out,dict(fit=sha256(out.parent/"joint_fit.json"),source=sha256(Path(__file__)),
             base=sha256(root/"native/shortlist_lock.json"),phases=phases,windows=windows,
             weak_probe=probe,positions=sha256(coords),primary="joint",strength=1.,
             scope="Fixed detector arms at full strength. Secondary conservative selection at native quotas. "
                   "No March scores used to select weights or strength."))


def evaluate(root,refs,models,cohort):
    lock = checked(root)
    out = path(root).parent
    data = out/"data"
    dest = data/("joint_"+cohort+".json")
    if dest.exists():
        raise FileExistsError(dest)
    pos = data/("positions.json" if cohort=="march" else "seasonal_positions.json")
    if sha256(pos)!=(protocol.checked(root)["positions"] if cohort=="march" else lock["positions"]):
        raise ValueError("Different position reference")
    positions = read(pos)["panels"]
    previous = read(root/"native/shortlist.json")["panels"]
    groups = defaultdict(lambda:defaultdict(list))
    quality = defaultdict(list)
    offsets = joint_train.folder(root)/cohort
    offsets.mkdir(exist_ok=True)
    cache = {}
    for i,(c,a) in enumerate(inputs.roster(root,refs,cohort),1):
        phase,key = c["phase"],c["key"]
        fields,qa = models.forward(joint_train.prepare(a,phase,models.device),True)
        quality[key].append(qa)
        f = offsets/(c["name"]+".npz")
        if f.is_file():
            with np.load(f,allow_pickle=False) as saved:
                if not all(np.array_equal(saved[k],v) for k,v in fields.items()):
                    raise ValueError("Different treatment scores")
        else:
            with f.open("xb") as stream:
                np.savez_compressed(stream,**fields)
        cache[c["name"]] = sha256(f)
        options = {name:(name,1.) for name in ("native",*fields)}
        options.update(selected=lock["phases"][phase]["selected"],quarter=("joint",.25),half=("joint",.5))
        for workload,domain in (("released","native"),("fhs","common")):
            b = protocol.proposal(a,a[domain],int(a[workload].sum()))
            row = evaluation.score_core(c,a,None,history_support(a),workload,None,ranked=routes(fields,b,options))
            groups[key,workload][c["scan_utc"]].append(row)
        if i%40==0:
            print(cohort,i,flush=True)
    panels = {}
    for (key,mode),rows in groups.items():
        scans = task_study.align(rows,positions.get(key,{}))
        if mode in previous[key]:
            evaluation.check_control(scans,previous[key][mode],mode)
        panels.setdefault(key,{})[mode] = scans
    payload = dict(lock=sha256(path(root)),independent=False,quality=quality,panels=panels,cache=cache)
    with TemporaryDirectory(dir=data) as scratch:
        staged = Path(scratch)/dest.name
        with staged.open("x",encoding="utf8") as stream:
            json.dump(payload,stream,separators=(",",":"),allow_nan=False)
        staged.rename(dest)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ("root","refs","source","followup"):
        cli.add_argument("--"+key,type=Path,required=True)
    cli.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    cli.add_argument("--evaluate",choices=("season","march"))
    args=cli.parse_args()
    joint_train.configure(args.device)
    models = Models(args.root,args.source,args.followup,args.device)
    if args.evaluate:
        evaluate(args.root,args.refs,models,args.evaluate)
    else:
        freeze(args.root,args.refs,models)
