"""Stage 5C physical features, residual cubes and frozen inference. No L1 reader."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256 as digest
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
import torch
from torch import nn

from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import (lit_baselines as lit, multiframe_data as mf, subpixel_data as bank,
               subpixel_eval as ev, subpixel_model as sp, peak_boost)

STORE = mf.STORE/"train"
LOCK = mf.OUT/"selection_lock.json"
BENCH = mf.OUT/"lit_dev_benchmark.json"
ROLES = dict(fit=600,early=14,calibration=20,development=21)
CUBE = ("h3_zr","h3_dt","h3_zfire","valid","c07_minus_c13")
CAUSAL, CONFIRM, DEEP = "multiframe_causal","multiframe_confirm","SubpixelMSSTF"


def order_hash(names):
    return digest(json.dumps(list(names),separators=(",",":")).encode()).hexdigest()


def panel(role):
    if role not in ROLES:
        raise ValueError("Only Stage 5C training and development panels are permitted")
    ev.verify(bank.CACHE/(role+".json"),read(bank.PROTOCOL)["cache"][role])
    info = read(bank.CACHE/(role+".json"))
    if len(info["cases"])!=ROLES[role] or len(info["names"])!=149:
        raise ValueError("Unexpected panel geometry")
    for c in info["cases"]:
        bank.guard(role,c["scan_utc"])
    return bank.load(role)


def registration():
    ev.verify(BENCH,"eba51cab0531da112b0124044df84e75fdc7cb12564ea54fab39949525429008")
    bench = read(BENCH)
    ev.verify(mf.MANIFEST,bench["manifest"])
    ev.verify(mf.data.SPLIT,bench["split_sha256"])
    ev.verify(Path(lit.__file__),bench["source"])
    for file, h in bench["weights"].items():
        ev.verify(mf.STORE/"lit_models"/file,h)
    manifest = read(mf.MANIFEST)
    ev.verify(Path(mf.__file__),manifest["source"])
    ev.verify(ev.hole.WEIGHTS,manifest["hole3"])
    if manifest["manifest"]!=bank.ssl.MANIFEST:
        raise ValueError("Stage 1 mismatch")
    return manifest["entries"],bench["training"]["rules"]


def sequence(c, entries):
    path = mf.SEQ/(c["name"]+".npz")
    ev.verify(path,entries[c["name"]]["sha256"])
    with np.load(path,allow_pickle=False) as f:
        return dict(f)


def extra_features(seq, sza, phase, rules, include_next=False):
    """Return native rows only. All contextual moments are computed before ownership masking."""
    mask = seq["native"]
    signals = mf.multiframe_features(seq,include_next)
    out = {k:v[mask] for k,v in signals.items() if not k.startswith("mf_next_")}
    t,b = (seq[k][3:5].astype("f4") for k in ("c07","c13"))
    valid = seq["valid"][3:5] & seq["frame_ok"][3:5,None,None]
    evidence,v,(t,b,_,a,c,z,zd) = lit.thermal(t,b,valid)
    params = rules[phase]
    texture = lit.local(t[1:],v[1:],3,False)[1][0]-lit.local(b[1:],v[1:],3,False)[1][0]
    raw = np.stack((a[1][mask],c[1][mask],texture[mask]),1)
    lo,hi = (np.asarray(params[k],"f4") for k in ("lower","upper"))
    prob = ((raw-lo)/(hi-lo)).clip(0,1)
    out.update(fta_heat=prob[:,0],fta_color=prob[:,1],fta_texture=prob[:,2],
               fta_product=prob.prod(1),fta_sd_diff=raw[:,2])
    e = evidence[1][mask]
    e[:,0] = np.where(out["mf_has_m1"]>0,out["mf_diurnal_d07_1"]-2.5,0.)
    p = expit(e)
    out.update({f"dcaf_p{i+1}":p[:,i] for i in range(4)})
    out["dcaf_soft"] = p @ np.asarray(lit.PAPER,"f4")
    coef = np.asarray(params["asfwda"],"f4")
    cos = np.cos(np.deg2rad(sza))
    out["asf_heat"] = z[1][mask]-coef[4]*cos
    out["asf_color"] = zd[1][mask]-coef[5]*cos
    if include_next:
        out.update({k:x[mask] for k,x in signals.items() if k.startswith("mf_next_")})
    values = np.stack(list(out.values()),1).astype("f4")
    if not np.isfinite(values).all() or values.shape[1] != 53+5*include_next:
        raise ValueError("Invalid fusion bank")
    return list(out),values


def prepare(role):
    info,x,m = panel(role)
    entries,rules = registration()
    STORE.mkdir(exist_ok=True)
    path = STORE/(role+".npy")
    header = path.with_suffix(".json")
    if header.exists():
        return load_extra(role)
    bounds = np.searchsorted(m["window"],np.arange(len(info["cases"])+1))
    def extract(i):
        c = info["cases"][i]
        seq = sequence(c,entries)
        v = seq["native"]
        part = x[bounds[i]:bounds[i+1]]
        np.testing.assert_array_equal(seq["c07"][4][v],part[:,info["names"].index("t07")])
        return extra_features(seq,part[:,info["names"].index("sza")],c["phase"],rules,True)
    with ThreadPoolExecutor(3) as threads:
        for i,(keys,values) in enumerate(threads.map(extract,range(len(info["cases"])))):
            if not i:
                names = keys
                arr = np.lib.format.open_memmap(path,"w+",dtype="f4",shape=(len(x),len(keys)))
            if keys!=names:
                raise ValueError("Feature order changed")
            arr[bounds[i]:bounds[i+1]] = values
            if i%100==0:
                print(role,i,len(x),flush=True)
    arr.flush()
    mf.data.save_json(header,dict(role=role,names=names,sha256=sha256(path),bench=sha256(BENCH),
                                 source_bank=info["sha256"],feature_hash=order_hash(info["names"]+names)))
    return names,arr


def load_extra(role):
    if role not in ROLES:
        raise ValueError(role)
    path = STORE/(role+".npy")
    meta = read(path.with_suffix(".json"))
    info = read(bank.CACHE/(role+".json"))
    if (meta["role"]!=role or meta["bench"]!=sha256(BENCH) or meta["source_bank"]!=info["sha256"]
            or meta["feature_hash"]!=order_hash(info["names"]+meta["names"])):
        raise ValueError("Stale feature cache")
    ev.verify(path,meta["sha256"])
    return meta["names"],np.load(path,mmap_mode="r")



def cube(seq):
    v = seq["valid"][:5] & seq["frame_ok"][:5,None,None]
    z,dt,zf,t,b = (seq[k][:5].astype("f4") for k in ("h3_zr","h3_dt","h3_zfire","c07","c13"))
    channels = np.stack((np.arcsinh(z),np.arcsinh(dt),np.arcsinh(zf),v,(t-b)/5),1)
    return np.where(v[:,None],channels.clip(-8,8),0.).astype("f4")


class SubpixelMSSTF(lit.Temporal):
    """Five residual channels, two spatial scales and a phase-conditioned three-head readout."""
    def __init__(self):
        super().__init__(True)
        for block in (self.local,self.wide):
            block.embed = nn.Conv2d(5,16,1,bias=False)
        self.phase = nn.Embedding(2,16)
        self.head = nn.Sequential(nn.LayerNorm(48),nn.Linear(48,3))

    def forward(self,x,day):
        n,steps,channels,h,w = x.shape
        if (steps,channels)!=(5,5):
            raise ValueError("Expected five causal frames")
        seq = x.reshape(n*5,5,h,w)
        missing = (x[:,:,3]==0).permute(0,2,3,1).reshape(-1,5)
        missing[:,-1] = False
        offset = self.phase(day.long()).repeat_interleave(h*w,0)[:,None]
        def tokens(block,a,k):
            z = block(a).reshape(n,k,16,h,w).permute(0,3,4,1,2).reshape(-1,k,16)
            return self.entry(z)+offset+self.position[:,:k]
        z = tokens(self.local,seq,5)
        long = self.long(z,src_key_padding_mask=missing)[:,-1]
        local = z[:,-3:]-self.position[:,-3:]+self.position[:,:3]
        wide = tokens(self.wide,x[:,-3:].reshape(-1,5,h,w),3)
        short = self.short(torch.cat((local,wide)),src_key_padding_mask=missing[:,-3:].repeat(2,1))
        return self.head(torch.cat((long,*short[:,-1].chunk(2)),1)).reshape(n,h,w,3)


@torch.inference_mode()
def deep_logits(net, seq, phase):
    device = next(net.parameters()).device
    a = torch.from_numpy(cube(seq)).to(device)
    day = torch.tensor([phase=="day"],device=device)
    h,w = a.shape[-2:]
    result = np.empty((h,w,3),"f4")
    for i in range(0,h,64):
        for j in range(0,w,64):
            r,c = max(i-8,0),max(j-8,0)
            z = net(a[None,:,:,r:i+72,c:j+72],day)[0]
            result[i:i+64,j:j+64] = z[i-r:i-r+64,j-c:j-c+64].cpu().numpy()
    return result[seq["native"]]


def read_model(record,device="cpu"):
    path = STORE/record["file"]
    ev.verify(path,record["sha256"])
    cfg = record["config"]
    if path.suffix==".ubj":
        return peak_boost.load(path)
    if cfg["kind"]=="msstf":
        model = SubpixelMSSTF()
    else:
        model = sp.FireHeads(cfg["width"],len(record["cols"]),cfg["gated"],cfg["blocks"],cfg["dropout"])
    model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    return model.to(device).eval()



def combine(scores, policy, poor, next_ok=None):
    """One phase. Missing confirmation retains exactly the frozen real-time margin."""
    def blend(terms):
        result = np.zeros(len(poor),"f8")
        for term in terms:
            raw = (scores[term["name"]]*np.asarray(term["heads"])).sum(1)
            result += term["weight"]*(raw-term["center"])/term["scale"]
        return result
    result = np.where(poor,blend(policy["poor"]),blend(policy["rich"]))-policy["cutoff"]
    if "confirmation" in policy:
        if next_ok is None:
            raise ValueError("Confirmation requires explicit next-frame support")
        term = policy["confirmation"]
        result = np.where(next_ok,(1-term["weight"])*result+blend([term]),result)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite fusion")
    return result



def verify_lock(path=LOCK, expected_sha256=None):
    if expected_sha256:
        ev.verify(path,expected_sha256)
    lock = read(path)
    if (lock["final_sealed"] is not True or lock["roster"]!=ROLES
            or lock["latency_min"]!={CAUSAL:0,CONFIRM:15,DEEP:0}
            or set(lock["selected"])!={CAUSAL,CONFIRM,DEEP}):
        raise ValueError("Invalid Stage 5C protocol")
    for group in ("sources","inputs","tables","weights"):
        for filename,h in lock[group].items():
            ev.verify(Path(filename),h)
    if not {str(Path(__file__)),str(Path(__file__).with_name("multiframe_train.py"))} <= lock["sources"].keys():
        raise ValueError("Incomplete source lock")
    names = lock["names"]
    if (len(names)!=207 or order_hash(names)!=lock["feature_hash"]
            or order_hash(names[:202])!=lock["causal_feature_hash"]
            or any(k.startswith("mf_next_") for k in names[:202])
            or not all(k.startswith("mf_next_") for k in names[202:])):
        raise ValueError("Wrong feature order")
    if set(lock["records"])!={DEEP,*(f"r{i:02d}" for i in range(1,18))}:
        raise ValueError("Missing training records")
    for rec in lock["records"].values():
        if lock["weights"].get(str(STORE/rec["file"]))!=rec["sha256"]:
            raise ValueError("Unbound weights")
    bench = read(BENCH)
    if lock["literature"]["thresholds"]!=bench["thresholds"] or lock["literature"]["training"]!=bench["training"]:
        raise ValueError("Different literature calibration")
    for file,h in bench["weights"].items():
        if lock["weights"].get(str(mf.STORE/"lit_models"/file))!=h:
            raise ValueError("Missing literature weights")
    if lock["selected"]!=read(STORE/"provisional.json"):
        raise ValueError("Different frozen policies")
    for mode,pair in lock["selected"].items():
        for phase in ev.PHASES:
            policy = pair[phase]["policy"]
            if ("confirmation" in policy)!=(mode==CONFIRM):
                raise ValueError("Wrong latency")
            for t in policy["poor"]+policy["rich"]:
                if any(i>=202 for i in lock["records"].get(t["name"],{}).get("cols",[])):
                    raise ValueError("Future feature in causal branch")
    return lock


class Detector:
    """Return native-row margins, issued at >=0. Supply Stage 3 rows and residual margin."""
    def __init__(self,device="cpu",expected_sha256=None):
        self.lock = verify_lock(expected_sha256=expected_sha256)
        self.device = device
        self.models = {}
        self.base = sp.Detector(ev.ROOT,"cpu")
        if self.base.spec["names"]!=self.lock["names"][:149]:
            raise ValueError("Stage 3 column mismatch")

    def score(self,seq,phase,x,margin,mode=CAUSAL):
        policy = self.lock["selected"][mode][phase]["policy"]
        delayed = mode==CONFIRM
        if x.shape!=(int(seq["native"].sum()),149) or margin.shape!=(len(x),):
            raise ValueError("Expected aligned native rows")
        if not len(x):
            return np.empty(0)
        names = self.lock["names"]
        keys,extra = extra_features(seq,x[:,names.index("sza")],phase,
                                    self.lock["literature"]["training"]["rules"],delayed)
        if names[149:149+len(keys)]!=keys:
            raise ValueError("Wrong fusion columns")
        terms = policy["poor"]+policy["rich"]
        if delayed:
            terms.append(policy["confirmation"])
        scores = {}
        for name in {t["name"] for t in terms}:
            if name=="subpixel":
                scores[name] = self.base.score_matrix(phase,x,margin)[:,None]
                continue
            rec = self.lock["records"][name]
            if name not in self.models:
                self.models[name] = read_model(rec,self.device)
            net = self.models[name]
            scores[name] = (deep_logits(net,seq,phase) if name==DEEP else
                            sp.predict(net,rec,np.column_stack((x,extra))))
        return combine(scores,policy,extra[:,keys.index("mf_prev_cnt")]<2,
                       extra[:,keys.index("mf_next_valid")]>0 if delayed else None)

