"""Stage 3 model contract and Stage 4 seal and receipt checks."""

from copy import deepcopy
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from module2.ranking_replay import read
from module3 import (bg_predictor as ssl, subpixel_data as bank, subpixel_inversion as phys,
                     subpixel_model as model, subpixel_ssl as hole, subpixel_train as train)


def synthetic():
    shape = (24,24)
    rng = np.random.default_rng(1729)
    a = dict(eligible=np.ones(shape,bool),edge=np.zeros(shape,bool),sza=np.full(shape,54.),
             vza=np.full(shape,37.),area=np.full(shape,4.2e6),temporal=np.zeros((8,*shape),"f4"))
    for band,temp in (("c07",294),("c08",293),("c13",290),("c14",289)):
        size = shape if band=="c07" else (12,12)
        a[band] = rng.normal(temp,.5,size).astype("f4")
        a[band+"_valid"],a[band+"_rail"] = np.ones(size,bool),np.zeros(size,bool)
    for k,t in (("lag_c07",293),("lag_c13",290),("optical",.2)):
        a[k] = np.full((4,*shape),t,"f4")
    a["lag_valid"] = a["optical_valid"] = np.ones((4,*shape),bool)
    a.update(bank.md.summarize([np.stack([a["c07"],a["lag_c13"][0]])],shape))
    return a


@torch.inference_mode()
def test_exact_hole3_both_modes_all_offsets():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(31)
        net = hole.BlindSpotHole3().eval()
    x = phys.tile(synthetic())
    def outputs(tile):
        f = hole.encode(tile)
        return torch.stack([y[12,12] for m in (False,True) for y in ssl.predict(net,f,noshort=m)])
    for sza in (54.,126.):
        x["sza"].fill_(sza)
        before = outputs(x)
        for i in (-1,0,1):
            for j in (-1,0,1):
                t = x["c07"].clone()
                t[12+i,12+j] += 5
                assert (outputs(dict(x,c07=t))-before).abs().max().item()==0.


def test_history_ablation_and_hybrid_fallback():
    a = synthetic()
    models = ssl.BlindSpot().eval(), hole.BlindSpotHole3().eval(), .0022
    names, x = model.features(a,models)
    a["lag_valid"] = np.zeros_like(a["lag_valid"])
    _, off = model.features(a,models)
    rows = x.reshape(-1,len(names))
    model.mask_history(rows,names,np.ones(len(rows),bool))
    np.testing.assert_array_equal(off,x)
    p = dict(prior=.8,parent_scale=1.,members=[dict(file="h",heads=[1.],center=0.,scale=1.,weight=1.,gate="")])
    score = model.combine({"h":np.ones((len(rows),1))},p,rows,names,np.full(len(rows),-1000.))
    assert np.all(score==1.)


@pytest.mark.parametrize("role",["march_other","spatial","native2026","FINAL","excluded"])
def test_reject_before_open(monkeypatch, role):
    def forbidden(*args,**kwargs):
        pytest.fail("Opened a file before validating the role")
    with monkeypatch.context() as m:
        m.setattr(Path,"open",forbidden)
        m.setattr(bank,"read",forbidden)
        m.setattr(np,"load",forbidden)
        for f in (bank.roster,bank.archive,bank.load,lambda r:next(bank.registered(r))):
            with pytest.raises(ValueError, match="Forbidden"):
                f(role)
        for allowed in bank.DATES:
            for date in ["2024-03-20",*(f"2026-03-{i}" for i in range(22,32))]:
                with pytest.raises(ValueError,match="Forbidden"):
                    bank.guard(allowed,date+"T00:00:00+00:00")


def test_exact_gate_and_volume(monkeypatch):
    # One extra true positive with identical total alerts, all references faint.
    def rows(n):
        return {p:dict(eligible=300,alerts=100,native_alerts=100,bg=100-n,unknown=0,
                       all_ref=100,weak_ref=100,faint_ref=100,iso_ref=100,
                       all_tp=n,weak_tp=n,faint_tp=n,iso_tp=n) for p in train.PHASES}
    monkeypatch.setattr(train,"DEV",{p:(300,100,100,100,100) for p in train.PHASES})
    a,b = rows(30),rows(30)
    b["day"] = rows(31)["day"]
    result = train.gate(a,b,a,a)
    assert result["passed"] and Fraction(result["delta"])==Fraction("0.005")
    assert not train.gate(a,a,a,a)["passed"]
    for p in train.PHASES:
        for k,limit in zip(("alerts","native_alerts"),train.LIMIT[p]):
            bad = deepcopy(b)
            bad[p][k] = limit+1
            assert p+"_dev_volume" in train.gate(a,bad,a,a)["reason"]
            cal = deepcopy(a)
            cal[p][k] = 106
            assert p+"_cal_volume" in train.gate(a,b,cal,a)["reason"]
    b["night"]["iso_tp"] -= 1
    assert "night_iso_tp" in train.gate(a,b,a,a)["reason"]
    b["night"]["eligible"] -= 1
    with pytest.raises(ValueError,match="denominators"):
        train.gate(a,b,a,a)


def test_sample_all_windows_and_no_unknowns():
    x = np.arange(15,dtype="f4").reshape(5,3)
    fit = SimpleNamespace(role="fit",names=["a","b","c"],y=np.array([1,-1,0,0,0]),iso=np.zeros(5,bool),
                          window=np.array([0,0,1,2,2]),balance=np.ones(3),x=x)
    cfg = dict(kind="tree",view="all",drop=0.,background=0.)
    _,y,_,windows,_,_ = train.inputs(fit,cfg,"shared",32,None)
    assert list(windows)==[0,1,2] and list(y)==[1,0,0]


@pytest.mark.parametrize("n,hits,rate",[(9595,6,6/9595),(500,0,4/500),(500,60,.05),
                                        (50000,1,.0001),(499,1,None)])
def test_regime_calibration_uses_native_residual_rate(n,hits,rate):
    # Fail either lag criterion to exercise both branches of the actual inference gate.
    x = np.full((n+10000,2),2.)
    x[:n:2,0] = 1
    x[1:n:2,1] = 0
    raw = np.arange(len(x),dtype=float)
    margin = np.full(len(x),-1.)
    margin[:hits] = margin[n:n+135] = 0.
    cal = SimpleNamespace(role="calibration",native={"night":np.ones(len(x),bool)},
                          baseline={"night":{"native_alerts":hits+135}},margin=margin,
                          names=["lag_count","lag_fy_count"],x=x,scores={"m":raw[:,None]})
    members = [("m",[1.],1.,g) for g in ("poor","rich")]
    rule = train.policy(cal,"night",members,0.,.2)
    poor,rich = rule["members"]
    if rate is None:
        lower,center = np.quantile(raw,[.90,1-(hits+135)/len(x)])
    else:
        lower,center = np.quantile(raw[:n],[.95,1-rate])
    assert poor["center"]==center and poor["scale"]==max(center-lower,1e-5)
    lower,center = np.quantile(raw[n:],[.90,1-135/10000])
    assert rich["center"]==center and rich["scale"]==center-lower
    combined = model.combine(cal.scores,rule,x,cal.names)
    np.testing.assert_allclose(combined[:n],(raw[:n]-poor["center"])/poor["scale"]+.2)
    np.testing.assert_allclose(combined[n:],(raw[n:]-center)/(center-lower))


def test_development_rejected_before_fitting_or_ranking():
    dev = SimpleNamespace(role="development")
    early,cal = SimpleNamespace(role="early"),SimpleNamespace(role="calibration")
    # Role-only objects make any access to scores, labels or features fail the test.
    for fn,args in (
        (train.inputs,(dev,{},"shared",0,None)), (train.hard_background,(dev,{},{},{})),
        (train.monitor,(dev,"shared",None)), (train.poor_metrics,(dev,"night",None)),
        (train.policy,(dev,"night",[],0.)), (train.cutoffs,(dev,"night",None)),
        (train.rank_member,({},"night",[],dev,cal)), (train.rank_member,({},"night",[],early,dev)),
        (train.trial,({"fit":None,"early":early,"calibration":cal,"development":dev},{},46,{},{})),
    ):
        with pytest.raises(ValueError):
            fn(*args)
    dedicated = dict(file="night.pt",phase="night",config=dict(kind="net",view="off"))
    assert train.rank_member(dedicated,"night",[],early,cal) is None


def test_stage3c_passing_policies_prefer_calibration(monkeypatch):
    def row(n):
        return dict(eligible=300,alerts=100,native_alerts=100,bg=100-n,unknown=0,
                    all_ref=100,weak_ref=100,faint_ref=100,iso_ref=100,
                    all_tp=n,weak_tp=n,faint_tp=n,iso_tp=n)
    monkeypatch.setattr(train,"DEV",{p:(300,100,100,100,100) for p in train.PHASES})
    current = {p:dict(round=0,cal=row(30),dev=row(30)) for p in train.PHASES}
    a = dict(round=46,cal=row(31),dev=row(40))
    b = dict(round=46,cal=row(32),dev=row(31))
    pair,decision = train.choose(current,dict(day=[a,b],night=[]),train.metrics(current,"cal"))
    assert decision["passed"] and pair["day"] is b
    assert Fraction(decision["delta"])==Fraction("0.005")


def test_stage3c_schedule_and_shared_mining(monkeypatch):
    with pytest.raises(ValueError,match="replay-only"):
        train.proposal(45)
    configs = {i:train.proposal(i) for i in range(46,80)}
    assert [i for i,c in configs.items() if c["kind"]=="ensemble"]==list(range(46,80,4))
    nets = [c for i,c in configs.items() if i<=63 and c["kind"]=="net"]
    assert {c["view"] for c in nets}=={"compact","relative","new","off"}
    assert all(c["phase"]=="shared" and c["gated"] and c["blocks"]==3 for c in nets)
    fit = SimpleNamespace(role="fit",y=np.array([0,0,1,-1,0,0,-2]),hard={},
                          x=np.arange(7)[:,None],native={"day":np.arange(7)<4,"night":np.arange(7)>=4})
    pools = {p:{p:dict(file=p,joint=.2,heads=[1.])} for p in train.PHASES}
    records = {p:dict(file=p) for p in train.PHASES}
    monkeypatch.setattr(model,"read_head",lambda r,device:1 if r["file"]=="day" else -1)
    monkeypatch.setattr(model,"predict",lambda head,r,x:head*x)
    hard = train.hard_background(fit,records,configs[47],pools)
    assert np.flatnonzero(hard).tolist()==[1,4]
    pools["night"]["day"] = dict(file="day",joint=.3,heads=[1.])
    hard = train.hard_background(fit,records,configs[51],pools)
    assert np.flatnonzero(hard).tolist()==[1,5]


def test_frozen_detector_early_repeatability():
    if not (ssl.OUT/"selection.json").is_file():
        pytest.skip("No Stage 3 freeze")
    detector = model.Detector(bank.ROOT)
    info,x,m = bank.load("early")
    assert info["names"]==detector.spec["names"]
    for p in train.PHASES:
        use = np.flatnonzero(m["day"]==(p=="day"))[:1024]
        args = p,x[use],m["margin"][use]
        score = detector.score_matrix(*args)
        assert np.isfinite(score).all()
        np.testing.assert_array_equal(score,detector.score_matrix(*args))
    protocol = read(bank.PROTOCOL)
    assert protocol["cache"]["early"]==bank.sha256(bank.CACHE/"early.json")


def test_stage4_final_rejected_before_io(monkeypatch):
    from module3 import subpixel_eval as evaluation

    def forbidden(*args, **kwargs):
        pytest.fail("File access before the FINAL guard")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", forbidden)
        patch.setattr(np, "load", forbidden)
        patch.setattr(evaluation, "read", forbidden)
        patch.setattr(evaluation, "sha256", forbidden)
        for day in range(26, 32):
            case = dict(scan_utc=f"2026-03-{day}T00:00:00Z")
            with pytest.raises(ValueError, match="Sealed FINAL"):
                evaluation.sidecar(case, case, {})
        assert evaluation.guard("2026-03-25T23:59:59Z").day == 25


def test_stage4_evaluation_integrity():
    from module3 import subpixel_eval as evaluation

    log = read(ssl.OUT/"evaluation.json")
    assert log == evaluation.receipt()
    assert log["selection"] == bank.sha256(ssl.OUT/"selection.json") == evaluation.SELECTION
    assert log["phases"] == {"day":"R21", "night":"residual"}
    assert set(log["diagnostic_companion"]) == set(evaluation.OPTIONS)
    assert not log["independent"] and not log["final_opened"]
    assert log["windows"] == dict(dev=21, march=312, march_other=241, spatial=71, native2026=18)
    assert log["registered_cache"] == 433 and log["channels"] == 149
    for name in ("march", "holdout"):
        meta = read(evaluation.STORE/(name+".json"))
        assert meta["archive"] == log["archives"][name+".npz"]
        assert meta["lock"] == log["archives"]["lock.json"]
        assert all(evaluation.guard(c["scan_utc"]) for c in meta["cases"])

