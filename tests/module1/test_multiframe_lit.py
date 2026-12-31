"""Synthetic Stage 5 checks. No archive or labelled windows needed."""
from datetime import timedelta

import numpy as np
import pytest
from scipy.special import expit
import torch

from module3 import multiframe_data as mf, lit_baselines as lit


def sequence():
    rng = np.random.default_rng(43)
    a = {k:rng.normal(size=(6,17,19)).astype("f4") for k in mf.FIELDS}
    a["c07"] += 295
    a["c13"] += 290
    a["valid"] = rng.random(a["c07"].shape) > .1
    a["frame_ok"] = np.ones(6,bool)
    return a


def test_final_and_fit_guard():
    last = mf.ev.guard("2026-03-25T23:45:00+00:00")
    final = last+timedelta(minutes=15)
    c = dict(role="native2026",scan_utc=last.isoformat())
    assert list(mf.slots(c,{last,final})) == [(4,last)]
    for d in range(6):
        with pytest.raises(ValueError):
            list(mf.slots(dict(c,scan_utc=(final+timedelta(days=d)).isoformat()),{}))
    fit = mf.ev.guard("2026-03-13T23:45:00+00:00")
    c.update(role="fit",scan_utc=fit.isoformat())
    assert list(mf.slots(c,{fit,fit+timedelta(minutes=15)})) == [(4,fit)]
    with pytest.raises(ValueError):
        list(mf.slots(dict(c,scan_utc=last.isoformat()),{last}))


def test_causal_and_delayed():
    a = sequence()
    def causal():
        return mf.multiframe_features(a), lit.features(
            a["c07"][:5], a["c13"][:5], a["valid"][:5],np.zeros((len(lit.FIELDS),17,19),"f4"))
    original, x = causal()
    for key, value in mf.multiframe_features({k:v[:5] for k,v in a.items()}).items():
        np.testing.assert_array_equal(value,original[key])
    delayed = mf.multiframe_features(a,True)
    for k in mf.FIELDS:
        a[k][5] = 500
    a["valid"][5] = True
    after, y = causal()
    assert len(original)==41 and len(delayed)==46
    for k in original:
        assert np.isfinite(original[k]).all()
        np.testing.assert_array_equal(original[k],after[k])
        np.testing.assert_array_equal(original[k],delayed[k])
    assert not np.array_equal(delayed["mf_next_zr"],mf.multiframe_features(a,True)["mf_next_zr"])
    for left,right in zip(x,y):
        np.testing.assert_array_equal(left,right)
    torch.set_num_threads(1)
    for net in (lit.Guard(),lit.Temporal(False),lit.Temporal(True)):
        logits,reg = net(torch.from_numpy(x[0][None]))
        (lit.focal(logits,torch.zeros_like(logits),.99)+.0001*reg).backward()
        assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
        net.eval()
        z = lit.predict(net,x[0],"cpu")
        assert np.isfinite(z).all()
        np.testing.assert_array_equal(z,lit.predict(net,y[0],"cpu"))


def test_stack_mask_and_cube():
    a = sequence()
    a["valid"][:] = True
    a["h3_zr"][:] = 2
    a["frame_ok"][1] = False
    a["h3_zr"][1] = 1000
    f = mf.multiframe_features(a)
    assert f["mf_zr_stack5"][8,8] == pytest.approx(4.)
    assert f["mf_zr_exp3"][8,8] == pytest.approx(2*(1+.75+.75**2)/(1+.75**2+.75**4)**.5)
    assert f["mf_cube_cnt15"][8,8] == 26
    a["h3_zr"][4,8,8] = 7
    f = mf.multiframe_features(a)
    assert f["mf_cube_max_other"][8,8] == f["mf_zr_second_max"][8,8] == 2
    assert f["mf_zr_slope"][8,8] == pytest.approx(np.polyfit([-4,-2,-1,0],[2,2,2,7],1)[0])
    a["valid"][:] = False
    assert all(np.all(x==0) for x in mf.multiframe_features(a,True).values())


def test_dcaf_equations_and_veto():
    a = sequence()
    t,b = a["c07"],a["c13"]
    v = np.ones_like(t,bool)
    ev, _, _ = lit.thermal(t,b,v)
    for i in (3,4,5):
        ring = np.ones((15,15),bool)
        ring[7,7] = False
        bg = t[i,1:16,2:17][ring].astype(float)
        color = (t-b)[i,1:16,2:17][ring].astype(float)
        delta = t[i,8,9]-bg.mean()
        exact = [t[i,8,9]-t[i-1,8,9]-2.5,delta/bg.std()-3,
                 t[i,8,9]-b[i,8,9]-color.mean()-1.5*color.std(),delta-2*bg.std()]
        np.testing.assert_allclose(ev[i,8,9],exact,atol=2e-5)
    q = expit(ev[3:,7:10,8:11])@lit.PAPER
    center = q[1,1,1]
    q[1,1,1] = 0
    assert lit.dcaf(ev[3:],v[3:])[8,9] == pytest.approx(min(center,q.max()),abs=1e-6)
    v[3] = False
    assert lit.thermal(t,b,v)[0][4,8,9,0] == 0
    alone = np.full((3,7,7,4),-20., "f4")
    ok = np.ones(alone.shape[:-1],bool)
    for i in (1,2):
        alone.fill(-20.)
        alone[i,3,3] = 20
        assert lit.dcaf(alone,ok,center=i)[3,3] < .5
        alone[i-1,2,2] = 20
        assert lit.dcaf(alone,ok,center=i)[3,3] > .5


def test_rules_future_isolation():
    t = sequence()["c07"]
    b = t.copy()
    v = np.ones_like(t,bool)
    t[4:,7,7] += 15
    fields = np.zeros((len(lit.FIELDS),17,19),"f4")
    _,asf,fta,ev,valid = lit.features(t[:5],b[:5],v[:5],fields)
    y = np.zeros_like(t[0])
    y[7,7] = 1
    par = lit.fit_rules([np.concatenate((y[...,None],ev[-1],asf,fta),-1).reshape(-1,13)])
    def scores():
        sym = lit.thermal(t[2:],b[2:],v[2:])[:2]
        return lit.rules(asf,fta,ev,valid,sym,par)
    before = scores()
    t[5] = 0
    after = scores()
    assert before["dcaf_paper"][7,7] > after["dcaf_paper"][7,7]
    for key in ("dcaf_cal_causal","mtg_fta","asfwda"):
        np.testing.assert_array_equal(before[key],after[key])



def test_stage5c_lock():
    from module3 import multiframe_model as mm
    lock = mm.verify_lock(expected_sha256="e5a830046ebb8f7e36bbb8ab999c18e287c210bf036cb9932aa2800d1e2b7eed")
    assert len(lock["records"])==18 and lock["rounds"]==32
    assert len(lock["literature"]["doi"])==6
    for role in ("march_other","spatial","native2026"):
        with pytest.raises(ValueError):
            mm.panel(role)


def test_stage5c_causal_and_missing_history():
    from module3 import multiframe_model as mm
    net = mm.Detector("cpu")
    torch.set_num_threads(1)
    a = sequence()
    a["native"] = a["valid"][4].copy()
    n = int(a["native"].sum())
    x = np.zeros((n,149),"f4")
    margin = np.linspace(-2,2,n)
    for phase in ("day","night"):
        original = net.score(a,phase,x,margin)
        changed = {k:v.copy() for k,v in a.items()}
        for key in mf.FIELDS:
            changed[key][5] = -900
        changed["valid"][5] ^= True
        changed["frame_ok"][5] = False
        np.testing.assert_array_equal(original,net.score(changed,phase,x,margin))
        np.testing.assert_array_equal(original,net.score(changed,phase,x,margin,mm.CONFIRM))
        changed["valid"][:4] = False
        changed["frame_ok"][:4] = False
        fallback = net.score(changed,phase,x,margin)
        assert np.isfinite(fallback).all()
        for key in mf.FIELDS:
            changed[key][:4] = 999
        np.testing.assert_array_equal(fallback,net.score(changed,phase,x,margin))


def stage5d_tables():
    import csv
    from module3 import multiframe_eval as me
    names = ("comparison","intervals","spatial_439","multisensor_audit","modis_terra_night")
    return {name:list(csv.DictReader((me.OUT/f"stage5d_{name}.csv").open(encoding="utf8"))) for name in names}


def test_stage5d_preregistration_and_cache_locks():
    from collections import Counter
    from module3 import multiframe_eval as me
    reg = me.verify_preregistration()
    assert me.mf.sha256(me.REG)=="1b3ae00938d826dba89f97556c53d15e33b81c7c22f1ac9da37863ea7c8b569a"
    assert len(reg["cases"])==54
    counts = Counter((c["role"],c["phase"],c["scan_utc"][:10]) for c in reg["cases"])
    for day in range(26,32):
        date = f"2026-03-{day:02d}"
        assert counts["final_blind","night",date]==4
        assert counts["final_blind","day",date]==3
        assert counts["final_night_modis_terra","night",date]==2
    for i,case in enumerate(reg["cases"]):
        assert all(me.disjoint(case,[other]) for other in reg["cases"][i+1:])
    for group,expected in (("final_blind",42),("final_night_modis_terra",12)):
        path = me.STORE/(group+".npz")
        meta = me.read(path.with_suffix(".json"))
        assert len(meta["cases"])==expected and meta["selection"]==me.LOCK
        assert meta["prereg"]==me.mf.sha256(me.REG)
        me.ev.verify(path,meta["archive"])


def test_stage5d_layers_spatial439_and_final_tables():
    tables = stage5d_tables()
    comparison = tables["comparison"]
    assert comparison and all(tables.values())
    for name,rows in tables.items():
        for row in rows:
            for value in row.values():
                if value:
                    try:
                        assert np.isfinite(float(value))
                    except ValueError:
                        pass
    strict = {(r["dataset"],r["model"],r["scheme"],r["phase"]):r for r in comparison
              if r["layer"]=="viirs_strict"}
    for row in comparison:
        if row["layer"]!="multisensor_sync":
            continue
        old = strict[row["dataset"],row["model"],row["scheme"],row["phase"]]
        assert int(row["all_ref"])>=int(old["all_ref"])
        assert int(row["all_tp"])>=int(old["all_tp"])
        assert int(row["added_ref"])==int(row["all_ref"])-int(old["all_ref"])
    spatial = tables["spatial_439"]
    assert len(spatial)==42
    assert {(r["dataset"],r["phase"],r["layer"],r["iso_ref"]) for r in spatial}=={
        ("spatial2024","night","viirs_strict","439")}
    final = [r for r in comparison if r["dataset"]=="final_blind"]
    assert len(final)==14*3*2*4
    assert {r["layer"] for r in final}=={"viirs_strict","multisensor_sync"}
    assert {r["scheme"] for r in final}=={"fixed","global","per_window"}
    terra = tables["modis_terra_night"]
    assert len(terra)==14*3*4
    assert {(r["dataset"],r["phase"]) for r in terra}=={("final_night_modis_terra","night")}
    for model in {r["model"] for r in terra}:
        for scheme in ("fixed","global","per_window"):
            rows = [r for r in terra if r["model"]==model and r["scheme"]==scheme]
            assert len(rows)==4
            for radius in ("0","1"):
                low = next(r for r in rows if r["layer"]=="terra80" and r["radius"]==radius)
                high = next(r for r in rows if r["layer"]=="terra30" and r["radius"]==radius)
                assert int(low["ref"])<=int(high["ref"])


def test_stage5d_bootstrap_intervals():
    rows = stage5d_tables()["intervals"]
    required = {"residual","subpixel","diag_r24","diag_r46_regime","msstf","mtg_fta","dcaf_paper",
                "leap","asfwda","guard_net"}
    assert required<={r["baseline"] for r in rows}
    for row in rows:
        assert int(row["dates"])>0 and int(row["valid"])>=0
        if int(row["valid"]):
            low,high = float(row["low"]),float(row["high"])
            assert np.isfinite([low,high,float(row["delta"])]).all() and low<=high
    final = [r for r in rows if r["dataset"]=="final_blind" and r["phase"]=="night"
             and r["layer"]=="multisensor_sync" and r["metric"]=="all_f1"]
    assert len(final)==3*len(required) and all(int(r["dates"])==6 for r in final)


def test_stage5d_evaluation_lock_png_and_no_drive_csv():
    from module3 import multiframe_eval as me
    from PIL import Image
    locked = me.read(me.OUT/"evaluation_lock.json")
    assert locked["selection"]==me.LOCK and locked["preregistration"]==me.mf.sha256(me.REG)
    assert locked["bootstrap"]["draws"]==10000 and len(locked["drive_files"])==39
    assert len({r["id"] for r in locked["drive_files"]})==39
    for name,digest in locked["outputs"].items():
        me.ev.verify(me.OUT/name,digest)
    for record in locked["drive_files"]:
        assert not (me.data.DOWNLOADS/record["filename"]).exists()
    for name in ("fig0_algorithm_and_stepwise_visual.png","fig1_lit_and_multiframe_benchmark.png",
                 "fig2_final_night_blind_test.png","fig3_multisensor_unknown_audit.png"):
        path = me.OUT/name
        assert 0<path.stat().st_size<1_000_000
        with Image.open(path) as image:
            assert image.width>3000 and image.height>2000
            assert image.info["dpi"]==pytest.approx((600,600),abs=.02)

