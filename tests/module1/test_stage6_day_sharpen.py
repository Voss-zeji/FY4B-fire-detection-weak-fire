"""Regression checks for the frozen Stage 6A policy and Stage 6B artifacts."""

from collections import defaultdict
import csv
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from module3 import stage6_eval as evaluation, stage6_features as features
from module3 import stage6_figures as figures


def csv_rows(name):
    with (features.OUT/name).open(encoding="utf8",newline="") as file:
        return list(csv.DictReader(file))


def test_realtime_features_ignore_the_reserved_future_slot():
    shape = 12,12
    native = np.ones(shape,bool)
    spatial = np.arange(np.prod(shape),dtype="f4").reshape(shape)
    heat = 294+spatial[None]*.03+np.arange(6,dtype="f4")[:,None,None]*.1
    seq = dict(c07=heat.copy(),c13=heat-3,h3_zr=np.sin(heat),h3_dt=heat-293,
               h3_zfire=np.cos(heat),valid=np.ones((6,*shape),bool),frame_ok=np.ones(6,bool),
               native=native)
    names = ["sza","vza","edge","t07","rail",*(f"opt{i}" for i in range(4)),
             *(f"opt_diff{i}" for i in range(4))]
    base = np.tile(np.arange(len(names),dtype="f4"),(native.sum(),1))
    base[:,names.index("sza")] = 42
    base[:,names.index("t07")] = heat[4][native]
    base[:,names.index("rail")] = 0
    a,x,cube = features.extract(evaluation.five_slots(seq),base,names,"day")
    for k in evaluation.s5.mf.FIELDS:
        seq[k][5] = np.nan
    seq["valid"][5] = False
    seq["frame_ok"][5] = False
    b,y,replay = features.extract(evaluation.five_slots(seq),base,names,"day")
    assert a==b and cube.shape[0]==5
    np.testing.assert_array_equal(x,y)
    np.testing.assert_array_equal(cube,replay)
    with pytest.raises(ValueError,match="t-60"):
        features.extract(seq,base,names,"day")


def test_frozen_policy_and_evaluation_hashes():
    assert features.sha256(features.LOCK)==evaluation.SELECTION_SHA
    artifact = evaluation.verify_eval()
    assert artifact["training_ever_used_final"] is False
    assert artifact["stage5d_final_previously_unsealed"] is True
    assert set(artifact["benchmarks"])==set(evaluation.SETS)
    assert artifact["state"]=="complete" and artifact["blocked"]=={}
    assert all(r["stage6"] is True for r in artifact["benchmarks"].values())
    assert artifact["history_matrices"]=={"march":312,"holdout":18}
    assert artifact["op_f1"]==evaluation.OP_F1
    for path in (evaluation.EVALUATION,*map(Path,artifact["outputs"])):
        assert path.stat().st_size<900_000


def test_constant_feature_ranking():
    groups = defaultdict(list)
    for r in csv_rows("stage6_signal_audit.csv"):
        groups[r["split"],r["phase"],r["group"]].append(r)
    constant = 0
    for rows in groups.values():
        started = False
        for row in rows:
            if row["constant"]=="True":
                started = True
                constant += 1
                assert all(np.isnan(float(row[k])) for k in ("pr_auc","roc_auc","ap"))
            else:
                assert not started
                assert all(0<=float(row[k])<=1 for k in ("pr_auc","roc_auc","ap"))
    assert constant>0


def test_strict_and_one_cell_metrics_and_spatial_reference():
    rows = csv_rows("stage6b_comparison.csv")
    assert {r["dataset"] for r in rows}==set(evaluation.SETS)
    assert {r["scheme"] for r in rows}==set(evaluation.SCHEMES)
    assert {r["layer"] for r in rows}=={name for name,_ in evaluation.LAYERS}
    assert any(r["model"]==evaluation.TARGET for r in rows)
    identity = ("dataset","scheme","layer","model")
    by_phase = {tuple(r[k] for k in (*identity,"phase")):r for r in rows}
    for r in rows:
        assert int(r["all_tp"])+int(r["bg"])+int(r["unknown"])==int(r["alerts"])
        assert int(r["iso_tp"])<=int(r["iso_1cell"])<=int(r["iso_ref"])
        assert int(r["cell_all_tp"])>=int(r["cell_ge3_tp"])>=int(r["cell_ge10_tp"])
        assert int(r["cell_matched_precision"]!="")<=int(r["cell_precision"]!="")
        if r["cell_matched_precision"]:
            assert float(r["cell_matched_precision"])<=float(r["cell_precision"])
        for key in ("joint","all_f1","all_precision","all_recall","faint_f1",
                    "cell_all_f1","cell_ge3_f1","cell_ge10_f1"):
            if r[key]:
                assert 0<=float(r[key])<=1
        for group in ("ge3","ge10"):
            key = f"op_{group}_f1"
            if r["phase"]=="macro":
                d,n = (by_phase[(*[r[k] for k in identity],phase)][key] for phase in ("day","night"))
                expected = (float(d)+float(n))/2 if d and n else None
            else:
                p,q = r["cell_precision"],r[f"cell_{group}_recall"]
                if p and q:
                    p,q = float(p),float(q)
                    expected = 2*p*q/(p+q) if p+q else 0.
                else:
                    expected = None
            if expected is None:
                assert r[key]==""
            else:
                assert float(r[key])==pytest.approx(expected,rel=0,abs=1e-12)
    spatial = csv_rows("stage6b_spatial_439.csv")
    assert {int(r["iso_ref"]) for r in spatial}=={439}
    lock = features.read(evaluation.EVALUATION)
    assert (any(r["model"]==evaluation.TARGET for r in spatial)
            ==lock["benchmarks"]["spatial2024"]["stage6"])
    ci = csv_rows("stage6b_intervals.csv")
    assert all(0<int(r["n"])<=10000 and float(r["lo"])<=float(r["hi"]) for r in ci)
    assert (features.OUT/"stage6b_intervals.csv").stat().st_size<900_000


def test_multisensor_and_terra_audits():
    groups = defaultdict(list)
    for r in csv_rows("stage6b_multisensor_audit.csv"):
        groups[tuple(r[k] for k in ("dataset","scheme","model","phase","stratum"))].append(r)
    for rows in groups.values():
        assert [(int(r["radius"]),int(r["seconds"])) for r in rows]==list(evaluation.LOOKBACK)
        hits = [int(r["confirmed"]) for r in rows]
        assert hits==sorted(hits)
        assert hits[-1]<=int(rows[-1]["total"])
        for r in rows:
            for key in ("confirmation_rate","audited_precision_1h","proxy_f1_1h"):
                if r[key]:
                    assert 0<=float(r[key])<=1
    terra = {(r["model"],r["scheme"],r["layer"],r["radius"]):r
             for r in csv_rows("stage6b_modis_terra_night.csv")}
    for (model,scheme,layer,radius),r in terra.items():
        if radius=="1":
            strict = terra[model,scheme,layer,"0"]
            assert r["ref"]==strict["ref"] and r["alerts"]==strict["alerts"]
            assert int(r["tp"])>=int(strict["tp"])
        if layer=="terra80":
            assert int(r["ref"])<=int(terra[model,scheme,"terra30",radius]["ref"])
        for key in ("f1","precision","recall"):
            if r[key]:
                assert 0<=float(r[key])<=1


def test_showcase_and_no_supplemental_csv_residue():
    rec = features.read(evaluation.EVALUATION)
    assert evaluation.no_extra_csv()==rec["extra_csv_names_checked"]>0
    sample = rec["showcase"]
    path = evaluation.STORE/"showcase_day_crop.npz"
    evaluation.verify(path,sample["sha256"])
    with np.load(path,allow_pickle=False) as data:
        assert data["c07"].shape==data["h3_zr"].shape==data["sun_d07"].shape==(5,64,64)
        assert data["p_fire"].shape==data["p_center"].shape==(3,64,64)
        np.testing.assert_array_equal(data["offset_min"],features.SLOTS)
        for key,counts in sample["counts"].items():
            y,active = data["y"],data[key+"_mask"]
            assert counts=={"tp":int(((y>0)&active).sum()),"unknown":int(((y==-1)&active).sum()),
                            "bg":int(((y==0)&active).sum())}


def test_stage6_publication_pngs():
    for name, height in zip(figures.PNG_NAMES, (4370, 5811), strict=True):
        path = figures.FOLDER/name
        assert path.is_file() and path.stat().st_size<1_000_000
        with Image.open(path) as im:
            assert im.format=="PNG" and im.size==(4322,height)
            assert im.info["dpi"]==pytest.approx((600,600),rel=0,abs=.02)
            assert im.convert("RGB").getpixel((0,0))==(255,255,255)
