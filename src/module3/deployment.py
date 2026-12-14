"""Reference-free task ranking and optional position estimates on fixed native cells."""

from pathlib import Path

import numpy as np
import torch

from module1.rule import parent_to_child
from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import competition, fusion, protocol, subpixel, task_rank, task_sr, task_study


class DenseDetector:
    """Issue full-grid alerts using the locked per-phase model and operating point."""

    def __init__(self,root,mode,threshold=False):
        from . import dense

        if mode not in (*dense.MODES,"selected") or (mode=="selected" and threshold):
            raise ValueError("Incompatible full-grid mode and operating point")
        self.mode,self.threshold = mode,threshold
        self.policy,self.models,self.scales = dense.load(root)
        self.lock = sha256(dense.path(root))

    def select(self,raw,a,maps,domain,k,phase,stats):
        from . import dense

        policy = self.policy["phases"][phase]
        method = policy["selected"] if self.mode=="selected" else self.mode
        stats.update(dense_lock=self.lock,active_branch=method)
        budget = fusion.budget(maps,domain,k)
        native,plane,stats["pool"] = fusion.selection(budget,{},"native",0.)
        if method=="native":
            return native,plane,native
        if not k and not self.threshold:
            return native,plane,native
        calibration = policy["calibration"]
        scores = dense.compute(raw.c07.temperature,raw.c13.temperature,a["eligible"],a["edge"],a["temporal"],
                               maps,self.models[phase],self.scales[phase]["scale"])
        plane = dense.fuse(scores,calibration["normal"])[method]
        if self.threshold:
            stats["cutoff"] = calibration["cutoff"][method]
            active = domain & (plane>stats["cutoff"])
        else:
            active = dense.take(plane,domain,k)
        return active,plane,native


class WeakDetector:
    """Apply a frozen FRP experiment to observations, without catalogs or FRP labels."""
    location = None

    def __init__(self,root,mode):
        from . import weak_fire as weak, weak_guard, weak_strength, weak_study

        spec = weak_study.checked(root)
        self.base = protocol.checked(root)
        self.mode = "weak_"+mode
        self.lock = sha256(weak_study.path(root))
        self.guard = mode in weak_guard.ARMS or mode=="night_persist"
        boosted = mode=="night_boost" or mode in {"boost_"+b for b in weak_guard.BANDS}
        if boosted:
            weak_strength.checked(root)
            self.lock = sha256(weak_strength.path(root))
        elif self.guard:
            weak_guard.checked(root)
            self.lock = sha256(weak_guard.path(root))
        elif mode!="selected" and (mode not in weak_study.ARMS or mode.endswith(("_task","_frozen"))):
            raise ValueError("Unknown standalone weak-fire mode")
        self.routes = {p:(s["chosen"] if mode=="selected" else (mode,weak.GAIN))
                       for p,s in spec["phases"].items()}
        if boosted:
            self.routes = {p:("boost_guided" if mode=="night_boost" else mode,weak_strength.GAIN)
                           for p in self.routes}
            if mode=="night_boost":
                self.routes["day"] = ("native",0.)
        if mode=="night_persist":
            self.routes = {"day":("native",0.),"night":("persist_guided",weak.GAIN)}
        self.guide,self.models = weak.load(root,deployment=True)

    def select(self,raw,a,maps,domain,k,phase,win,stats):
        from . import weak_fire as weak, weak_guard

        method,gain = self.routes[phase]
        b = fusion.budget(maps,domain,k)
        stats.update(weak_lock=self.lock,active_branch=method,score_gain=gain,
                     c13_reconstructed=bool(k and gain and not method.endswith("_parent")))
        if not k or not gain:
            active,plane,stats["pool"] = fusion.selection(b,{},"native",0.)
        else:
            ids = b.ids[b.pool]
            design,width = weak.design(raw.c07.temperature,a["eligible"],a["edge"],a["temporal"],
                                       raw.c13,self.guide,ids)
            scores = weak.estimates(design,width,self.models[phase])
            if self.guard:
                rule,band = method.split("_")
                left,right = (weak.mix(b,scores[name+"_"+band],gain) for name in ("binary","priority"))
                active = weak_guard.exchange(b,left,right,a["temporal"],rule)
                # A constrained exchange is not a global score threshold.
                stats.update(pool=len(ids),score_kind="mean of two rank scores before constrained exchange")
                plane = np.full(domain.shape,-np.inf)
                plane.flat[ids] = (left+right)/2
            else:
                head = method.replace("boost_","priority_")
                active,plane,stats["pool"] = weak.select(b,scores[head],gain)
        return active,plane,{}


class JointDetector:
    """Reference-free use of a fixed arm or its pre-registered per-phase fallback."""
    location = None

    def __init__(self,root,mode,source,followup,device):
        from . import feature_path, joint, joint_study, joint_train, quota

        self.mode = mode
        self.base = protocol.checked(root)
        joint_train.configure(device)
        if mode.startswith("quota_"):
            engine,branch,names = quota,mode.removeprefix("quota_"),quota.METHODS
        elif mode.startswith("features_"):
            engine,branch,names = feature_path,mode.removeprefix("features_"),feature_path.ARMS
        else:
            engine,branch,names = joint_study,mode,joint.ARMS
        if branch not in (*names,"selected"):
            raise ValueError("Unknown joint detector branch")
        spec = engine.checked(root) if engine is joint_study else engine.locked(root)
        file = engine.path(root) if engine is joint_study else engine.lock_file(root)
        self.lock = sha256(file)
        self.routes = {phase:(policy["selected"] if branch=="selected" else (branch,1.))
                       for phase,policy in spec["phases"].items()}
        self.loaded = {}
        self.factory = engine.Models
        self.args = (root,source,followup,device)

    def select(self,raw,a,maps,domain,k,phase,win,stats):
        from . import joint

        method,gain = self.routes[phase]
        b = fusion.budget(maps,domain,k)
        stats.update(joint_lock=self.lock,active_branch=method,score_gain=gain,
                     c13_reconstructed=method not in ("native","parent"))
        offset = None
        if gain:
            if method not in self.loaded:
                if method not in ("parent","cubic") and not all(self.args[1:3]):
                    raise ValueError("Joint EDSR inference requires --sr-source and --sr-followup")
                self.loaded[method] = self.factory(*self.args,methods=(method,))
            x = joint.observed(raw.c07.temperature,raw.c13,a["eligible"],a["temporal"],a["edge"],
                               phase,self.args[-1])
            fields,_ = self.loaded[method].forward(x)
            offset = fields[method]
        active,plane,stats["pool"] = joint.select(b,offset,gain)
        return active,plane,{}


class TaskDetector:
    def __init__(self,root,mode,location,source,followup,device):
        self.base = protocol.checked(root)
        self.ranking = task_study.checked(root)
        self.second = competition.check(root)
        self.mode,self.location = mode,location
        self.paths = (root,source,followup,device)
        self.net = None
        self.digests = dict(ranking=sha256(task_study.path(root)),competition=sha256(competition.file(root)))
        if location:
            path = root.parent/"module3/subpixel_lock.json"
            policy = read(path)
            if (mode!="native" or policy["sources"]["subpixel.py"]!=sha256(Path(subpixel.__file__))
                    or location not in policy["weights"]):
                raise ValueError("Unregistered location rule")
            self.digests["location"] = sha256(path)
            self.weights = policy["weights"][location]

    def use_c13(self,phase):
        if self.location and phase=="day" and self.location not in ("parent","c07"):
            return True
        if self.mode in ("native","rank_weak","rank_thermal","rank_snapshot","rank_uniform","mono",
                         "mono_no_space","mono_no_history","mono_uniform","mono_spatial","mono_agreement",
                         "safe_ranking","selected_ranking"):
            return False
        if self.mode.startswith("selected"):
            return self.ranking["phases"][phase]["selected"]["strength"]>0
        if self.mode.startswith("safe"):
            return self.second["phases"][phase]["selected"]["use_c13"]
        return True

    def select(self,raw,a,maps,domain,k,phase,win,stats):
        enabled = self.use_c13(phase)
        if enabled:
            if self.net is None:
                root,source,followup,device = self.paths
                if not source or not followup:
                    raise ValueError("Set --sr-source and --sr-followup to load the C13 backbone")
                if device=="cuda":
                    torch.cuda.set_per_process_memory_fraction(.24)
                self.net,self.deltas = task_sr.load(root,source,followup,device)
            temps,check = self.net.predict(raw.c13,self.deltas)
            stats["parent_error"] = check
        else:
            temps = dict.fromkeys(task_rank.LEVELS,parent_to_child(raw.c13.temperature))
        b = fusion.budget(maps,domain,k)
        e = task_rank.observe(b,maps,raw.c07.temperature,raw.c13.temperature,
                              a["eligible"],a["temporal"],a["edge"],temps)
        if self.mode.startswith(("mono","safe","light_")):
            spec = self.second["phases"][phase]
            cues = competition.variants(b,e,competition.cues(b,e,a["eligible"]),spec["models"])
            variants = competition.experiments(e,cues,spec["selected"])
        else:
            spec = self.ranking["phases"]
            cues = task_rank.rank_cues(e,k,spec[phase]["models"])
            variants = task_rank.diagnostic_scores(e,cues,spec,phase,self.base["gain"][phase])
        if self.mode not in variants:
            raise ValueError(f"Unknown task mode {self.mode}")
        active,plane,stats["pool"] = task_rank.select(e,b,variants[self.mode])
        stats.update(task_locks=self.digests,c13_reconstructed=enabled,location=self.location)
        estimates = {}
        if self.location and phase=="day" and k:
            y,x = np.nonzero(active)
            # Same missing-neighbor support as in the fixed-pair evaluation.
            if self.location=="c07":
                band = None
            elif self.location=="parent":
                band = raw.c13.temperature
            else:
                shared = np.logical_and.reduce([np.isfinite(temps[key]) for key in subpixel.SOURCES.values()
                                                 if key!="parent"])
                band = np.where(shared,temps[subpixel.SOURCES[self.location]],np.nan)
            dyx = subpixel.offsets(raw.c07.temperature,band,y,x,self.weights)
            rr,cc = y+win.row,x+win.col
            lat,lon = subpixel.coordinates(rr,cc,dyx,native=(a["lat"][active],a["lon"][active]))
            if not np.all(np.isfinite([lat,lon])):
                raise ValueError("Invalid geodetic estimate")
            estimates = {(r,c):tuple(map(float,(la,lo,dy,dx))) for r,c,la,lo,(dy,dx) in
                         zip(rr,cc,lat,lon,dyx,strict=True)}
        return active,plane,estimates
