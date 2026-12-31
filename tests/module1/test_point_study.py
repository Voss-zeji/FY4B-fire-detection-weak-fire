import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from module1.consensus import SOURCES
from module1.observations import FULL_SIZE
from module3 import point_study, target_metrics


ROOT = Path("results/module1")
STAMP = "2024-03-19T00:00:00+00:00"


def test_invalid_radiometry_is_not_a_convolution_input():
    import torch
    from module1.observations import Band
    from module3 import point_detector as point

    valid = np.ones((24,24),bool)
    valid[:4,:4] = False
    t = np.full(valid.shape,293.,"f4")
    coarse = np.full((12,12),284.,"f4")
    band = Band(coarse,np.full_like(coarse,8.),np.zeros_like(coarse,bool),np.arange(500)+204.,.1,0.)
    def sample():
        return point.fields(t,band,valid,np.zeros((8,*t.shape),"f4"),~valid,"night","cpu")
    control = sample()
    t[~valid] = np.nan
    actual = sample()
    for k in actual:
        torch.testing.assert_close(actual[k],control[k])
    t[6,6] = np.nan
    with pytest.raises(ValueError):
        sample()


def test_point_projection_conserves_and_bounds_each_parent():
    import torch
    from module3 import point_detector as point, task_sr
    parent = torch.tensor([[[[0.,.1,8.],[6.,7.,9.]]]])
    detail = torch.sin(torch.arange(24.).view(1,1,4,6)).requires_grad_()
    fine = point.conserve(detail,parent)
    torch.testing.assert_close(fine[0,0],task_sr.project(detail[0,0],parent[0,0]))
    torch.testing.assert_close(torch.nn.functional.avg_pool2d(fine,2),parent)
    assert (fine>=0).all() and torch.max(abs(fine-point.up(parent)))<.32001
    fine.square().sum().backward()
    assert detail.grad.isfinite().all() and detail.grad.abs().max()>0


def mask(*cells):
    return np.isin(np.arange(6)[None, :], cells)


def test_day_confirmation_requires_a_second_vote_and_keeps_jointly_supported_cells():
    from module3.point_product import confirm
    old = mask(0,1,2)
    trial = mask(3,4,5)
    legacy = mask(1,2,4)
    point = mask(1,2,5)
    score = np.array([[1.,2.,3.,6.,5.,4.]])
    result = confirm(old,trial,legacy,point,score)
    np.testing.assert_array_equal(result,mask(1,2,4))
    np.testing.assert_array_equal(old,mask(0,1,2))
    with pytest.raises(ValueError):
        confirm(old,trial,mask(1),point,score)


def test_adjacent_exchange_does_not_borrow_distant_or_duplicate_slots():
    from module3.point_policy import bounded_swap
    native = mask(1,5)
    candidates = mask(0,2)
    score = np.array([[.8,.2,.9,.3,.1,.4]])
    np.testing.assert_array_equal(bounded_swap(native,candidates,score),mask(2,5))
    with pytest.raises(ValueError):
        bounded_swap(native,mask(1),score)


def test_routing_depends_only_on_phase_and_current_quota():
    from module3.point_policy import branch
    assert branch("protected","day",3,4)=="native"
    assert branch("protected","night",4,4)=="full65"
    assert branch("protected","night",5,4)=="legacy"
    assert branch("bounded","day",8,4)=="near35"
    assert branch("phase","night",18,4)=="full65"
    assert branch("sparse","night",8,4)=="previous"


def test_image_branch_stops_detection_gradients_but_joint_passes_them():
    import torch
    from module3.point_detector import PointNet

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(41)
        raw = torch.rand(1,1,10,10)+8.
        grid = torch.zeros(1,1,20,20)
        x = dict(raw=raw,ok=torch.ones_like(raw,dtype=torch.bool),static=torch.randn(1,19,20,20),
                 valid=torch.ones_like(grid,dtype=torch.bool),heat=grid+295.,parent=grid+287.,
                 scale=torch.tensor([.1]),offset=torch.tensor([0.]),lut=(torch.arange(256.)+202.).unsqueeze(0),
                 excess=torch.randn(1,5,20,20))
        model = PointNet()
        v = model.sr.net[-1].weight
        assert torch.autograd.grad(model(x,"image").sum(),v,allow_unused=True)[0] is None
        g = torch.autograd.grad(model(x,"joint").sum(),v)[0]
        assert torch.isfinite(g).all() and g.abs().max()>0


def core(stage="retrospective", geographic=False):
    c = dict(region="se_asia", stage=stage, window=dict(row=100, col=100))
    a = dict(native=mask(0, 1, 2, 3, 4, 5), common=mask(1, 2, 3, 4, 5),
             positive=mask(0, 1, 4), edge=mask(1), background=mask(2, 3, 5),
             frp=np.array([[10., 2.5, 0., 0., 4., 0.]]), released=mask(5), fhs=mask(4))
    a.update({source: np.arange(6, 0, -1)[None, :] for source in SOURCES})
    if geographic:
        a.update(lat=np.full((1, 6), 25.), lon=105.+.02*np.arange(6)[None, :])
    return c, a


def cell(column):
    return 100 * FULL_SIZE + 100 + column


def test_per_core_quota_domain_and_native_positions():
    c, a = core()
    flags = dict(native=mask(1), fhs=mask(4), selected=mask(2))
    row = point_study.score_batch(c, a, "fhs", flags)
    assert row["truth"]["weak"] == [cell(1), cell(4)]
    assert row["coord"] == {}
    assert row["methods"]["selected"]["counts"]["background_alerts"] == 1
    for key, changed, message in (
        ("selected", mask(0), "Invalid support"),
        ("selected", mask(2, 3), "unequal per-core K"),
        ("native", mask(2), "Changed six-source native"),
        ("fhs", mask(3), "changed budget positions"),
    ):
        with pytest.raises(ValueError, match=message):
            point_study.score_batch(c, a, "fhs", dict(flags, **{key: changed}))
    weak = mask(4)
    with pytest.raises(ValueError, match="Inconsistent weak-fire masks"):
        point_study.score_batch(c, dict(a, weak=weak), "fhs", flags={"native": mask(1), "fhs": mask(4)})
    a["released"] = mask()
    row = point_study.score_batch(c, a, "released", {"native": mask(), "released": mask()})
    assert row["methods"]["native"]["counts"]["weak_zero_budget"] == 2


def test_historical_alignment_and_daytime_weak_paired_distance():
    c, a = core(geographic=True)
    a["released"] = mask(4, 5)
    flags = dict(native=mask(0, 1), released=mask(4, 5), selected=mask(1, 4))
    new = point_study.score_batch(c, a, "released", flags)
    labels = {str(cell(col)): dict(frp_mw=a["frp"][0, col], cloud_edge=col == 1) for col in (0, 1, 4)}
    positions = {str(cell(col)): [25., 105.+.02*col, True, False] for col in (0, 1, 4)}
    locked = target_metrics.scan([new], labels, positions)
    del locked["methods"]["selected"]
    panel = "S-NPP_day"
    old = json.loads(json.dumps({panel: {"released": {STAMP: locked}}}))
    labels = {panel: {STAMP: labels}}
    positions = {"panels": {panel: {STAMP: positions}}}
    groups = {(panel, "released"): {STAMP: [new]}}
    with (patch.object(point_study.target_cloud, "load", return_value=old),
          patch.object(point_study.weak_guard, "original", return_value=(None, labels)),
          patch.object(point_study, "read", return_value=positions)):
        panels = point_study.align(ROOT, "march", groups)
        scan = panels[panel]["released"][STAMP]
        assert scan["methods"]["previous"]["alarms"] == scan["methods"]["native"]["alarms"]
        assert scan["methods"]["selected"]["counts"]["faint_exact"] == 1
        assert scan["methods"]["selected"]["counts"]["low_exact"] == 1
        stats = point_study.tables(panels)
        effect = next(r for r in stats["effects"] if (r["arm"], r["control"]) == ("selected", "previous"))
        assert (effect["weak_exact_delta"], effect["weak_gained"], effect["weak_lost"]) == (1, 1, 0)
        location = next(r for r in stats["locations"] if r["arm"] == "selected" and r["subset"] == "all")
        assert location["matched"] == 1
        assert location["delta_km"] == pytest.approx(0.)
        old[panel]["released"][STAMP]["methods"]["native"]["alarms"].reverse()
        with pytest.raises(ValueError, match="Changed registered native control"):
            point_study.align(ROOT, "march", groups)


def test_transfer_and_cross_year_aggregate_keep_separate_scans_on_same_date():
    rows = {}
    for stage, budget, date in (
        ("retrospective", "released", STAMP),
        ("development", "released", "2024-04-30T00:00:00Z"),
        ("holdout", "released", "2026-03-19T00:00:00Z"),
        ("regional_primary", "released", "2026-03-19T00:00:00Z"),
        ("regional_calibration", "released", "2026-03-20T00:00:00Z"),
    ):
        c, a = core(stage)
        flags = dict(native=mask(0), released=mask(5), selected=mask(1))
        key = f"year{date[:4]}_{stage}_night"
        rows[key, budget] = {date: [point_study.score_batch(c, a, budget, flags)]}
    panels = point_study.align(ROOT, "transfer", rows)
    tables = point_study.tables(panels)
    counts = {(r["panel"], r["arm"]): r for r in tables["counts"]}
    assert counts["year2026_holdout_night", "selected"]["weak_near"] == 1
    assert counts["year2026_regional_calibration_night", "selected"]["weak_exact"] == 1
    assert counts["year2024_development_night", "selected"]["weak_exact"] == 1
    transfer = counts["transfer_night", "selected"]
    assert (transfer["alerts"], transfer["days"], transfer["scans"]) == (2, 1, 2)
    assert "modis_reference" not in transfer
    assert "modis_exact" not in transfer
    cross_year = counts["cross_year_night", "selected"]
    assert (cross_year["alerts"], cross_year["weak_exact"], cross_year["days"], cross_year["scans"]) == (3, 3, 2, 3)
    assert "faint_exact" not in cross_year
    daily = [r for r in tables["daily"] if r["panel"] == "cross_year_night" and r["arm"] == "selected"]
    assert [(r["date"], r["alerts"]) for r in daily] == [("2024-03-19", 1), ("2026-03-19", 2)]
    assert tables["locations"] == []
