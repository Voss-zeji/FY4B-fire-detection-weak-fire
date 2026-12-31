import json

import numpy as np
import pytest

from module3 import fhs_counts as counts


def test_shift_no_wrap_and_missing_lag_neutral():
    from module3 import fhs_ranking as rank

    field = np.arange(25*25, dtype="f4").reshape(25,25)
    shifted = rank.shift(field,2,-3)
    np.testing.assert_array_equal(shifted[:-2,3:],field[2:,:-3])
    assert np.isnan(shifted[-2:]).all() and np.isnan(shifted[:,:3]).all()
    history = np.zeros((8,25,25))
    history[:4] = np.nan
    valid = np.ones_like(field,dtype=bool)
    assert not rank.persistent(field,valid,history).any()
    history[5,1,1] = 1
    with pytest.raises(ValueError):
        rank.persistent(field,valid,history)


def test_contrast_ignores_bad_neighbors_and_has_no_center_leak():
    from module3 import fhs_ranking as rank

    valid = np.ones((25,25),bool)
    valid[:3] = False
    field = np.where(valid,295.,np.nan)
    t13 = np.full_like(field,288.)
    calm = rank.matched_background(field,t13,valid,None)
    field[12,12] = 315.
    hot = rank.matched_background(field,t13,valid,None)
    assert hot[12,12]==pytest.approx(calm[12,12])
    assert np.isfinite(hot[valid]).all()
    assert rank.directional(field-t13,valid)[12,12]>0.
    np.testing.assert_array_equal(rank.directional(field,np.zeros_like(valid)),np.zeros_like(field))


def test_intervention_uses_only_observations_and_preserves_missing_history():
    import torch
    from module3 import thermal_injection as sim

    size = (24,24)
    coarse = (12,12)
    eligible = np.ones(size,bool)
    eligible[1,1] = False
    current = np.where(eligible,290.,np.nan)
    a = dict(temperature=current,c13_temperature=np.full(coarse,287.),eligible=eligible,
             edge=~eligible,temporal=np.zeros((8,*size)))
    ctx = dict(t08=np.full(coarse,291.),t14=np.full(coarse,282.),optical=np.full((4,*size),np.nan))
    x = sim.observed(a,ctx,"night")[None]
    y = sim.inject(x,torch.tensor([[12,12]]),torch.Generator().manual_seed(19))
    assert torch.isfinite(y).all()
    assert y[0,0,12,12] > x[0,0,12,12]
    assert torch.all(y[:,:4]>=x[:,:4])
    torch.testing.assert_close(x[:,4:],y[:,4:])
    torch.testing.assert_close(x[:,:,1,1],y[:,:,1,1])
    a.update(positive=eligible,weak=eligible,background=eligible,fhs=eligible)
    torch.testing.assert_close(sim.observed(a,ctx,"night")[None],x)


def test_ideal_nights_cannot_both_pass_four_panel_two_sided_holm():
    rows = [dict(p=counts._permutation([1]*n)[1]) for n in (10,10,6,6)]
    counts._holm(rows,"p")
    assert [r["p_holm"] for r in rows] == [0.0078125,0.0078125,0.0625,0.0625]


def test_integrated_psf_and_recomputed_temporal_contrast():
    import torch
    from module3 import perturbation_model as sim

    pos = torch.tensor([[10.25,12.4],[10.25,12.4]])
    widths = torch.tensor([[.43,.91],[.91,.43]])
    psf = sim.footprint((24,24),pos,widths)
    torch.testing.assert_close(psf.sum((2,3)),torch.ones(2,1))
    assert (psf>=0).all()
    assert not torch.allclose(psf[0],psf[1])
    seen = torch.ones((2,4,24,24),dtype=torch.bool)
    seen[1] = False
    past = torch.full(seen.shape,290.)
    # Uniform heating must disappear under the annular median, and missing lags stay zero.
    broad = torch.full_like(past,1.5)
    delta = sim.lag_change(past,broad,seen,pos.long())
    assert delta[0,:,10,12].abs().max()==0 and delta[1].abs().max()==0
    broad[0,:,10,12] += .8
    delta = sim.lag_change(past,broad,seen,pos.long())
    torch.testing.assert_close(delta[0,:,10,12],torch.full((4,),.8))


def test_larger_pixel_has_weaker_response_at_matched_power():
    import torch
    from module3 import perturbation_model as sim

    data = torch.zeros((1,27,24,24))
    data[:,:4] = 290.
    data[:,4] = 1.
    data[:,20:24] = 290.
    data[:,25:27] = 290.
    def change(area):
        data[:,24] = area
        x,y = sim.simulate(data,torch.tensor([[12,12]]),torch.Generator().manual_seed(10),nuisance=False)
        assert torch.isfinite(y).all()
        torch.testing.assert_close(x[:,12:20],y[:,12:20])
        return (y-x)[0,0,12,12].item()
    assert change(4e6)>change(12e6)>0


def test_neighbor_evidence_excludes_own_cell_and_movement_across_boundary():
    from module3 import perturbation_study as study, fusion
    domain = np.ones((7,7),bool)
    b = fusion.Budget(np.arange(49),np.zeros(49),domain.ravel(),domain,4)
    scores = np.zeros(49)
    scores[0] = 1.
    evidence = study.support(b,scores)
    assert evidence[0]==0 and evidence[1]>0 and evidence[-1]==0


def test_simulation_does_not_add_energy_at_unobserved_lags():
    import torch
    from module3 import perturbation_model as sim

    data = torch.zeros((2,27,24,24))
    data[:,:4] = 291.
    data[:,4] = 1.
    data[:,12:16] = .5
    data[:,16:18] = 1.
    data[:,20:24] = 291.
    data[:,24] = 5.e6
    data[:,25:27] = 291.
    x,y = sim.simulate(data,torch.tensor([[8,8],[16,16]]),torch.Generator().manual_seed(19),nuisance=True)
    torch.testing.assert_close(x[:,14:16],y[:,14:16])
    assert torch.isfinite(y).all()
    assert not torch.equal(x[:,0],y[:,0])


def test_signed_objectives_and_holm_across_opposite_phase_directions():
    from module3 import perturbation_study as trial
    daily = []
    for key in counts.MARCH_PANELS:
        for arm in trial.MODES:
            for day in range(10):
                night = key.endswith("night")
                daily.append(dict(panel=key,arm=arm,background_alerts_delta=-1,
                                  background_alerts_fhs=1,weak_gain_ceiling=int(day<6),
                                  weak_exact_delta=int(day<6) if night else 0))
    rows = trial.objectives({"daily":daily})
    for row in rows:
        if row["panel"].endswith("_night"):
            assert row["advantage"]==6 and row["p_two_sided_holm"]==.0625
            assert not row["meets_goal"]
        else:
            assert row["advantage"]==10 and row["meets_goal"]
    for t in daily:
        if t["panel"].endswith("_day"):
            t["weak_exact_delta"] = -1
    assert not any(s["meets_goal"] for s in trial.objectives({"daily":daily}))


def test_missing_history_uses_immediate_route_and_preserves_rank_inputs():
    from module3.perturbation_route import night
    prior = np.array([.1,.5])
    now = np.array([.5,.1])
    s = night(now,prior,now,prior,np.array([0.,1.]))
    np.testing.assert_allclose(s["route"],[.4,.4])
    np.testing.assert_array_equal(prior,[.1,.5])


def test_reflection_check_clips_the_optical_perturbation_and_preserves_history():
    import torch
    from module3 import perturbation_monitor as monitor

    valid = np.ones((24,24),bool)
    optical = np.full((4,24,24),.1)
    optical[:,10,10] = .3
    optical[:,2,2] = np.nan
    amount = monitor.shade({"eligible":valid},{"optical":optical})
    assert np.isfinite(amount).all() and amount[10,10]==5. and amount[2,2]==0.
    x = torch.full((1,20,24,24),.1)
    x[:,:4] = 300.
    x[:,4] = 1.
    changed = monitor.counterfactual(x,amount)
    assert changed[0,0,10,10]==295. and changed[0,2,10,10]==298.75
    torch.testing.assert_close(changed[:,12:],x[:,12:])
    torch.testing.assert_close(changed[:,1],x[:,1])
    assert x[0,0,10,10]==300.


def sample(*, panel="S-NPP_day", date="2024-03-19", stage="retrospective", name="core", col=0,
           common=(1, 1, 1, 1, 0), viirs=(1, 1, 1, 0, 0), modis=(0, 1, 0, 0, 0),
           background=(0, 0, 0, 1, 0), fhs=(1, 0, 1, 1, 0), candidate=(1, 1, 0, 1, 0)):
    c = dict(key=panel, scan_utc=date + "T04:30:00+00:00", stage=stage, name=name, window=dict(row=0, col=col))
    a = {k: np.array([v], dtype=bool) for k, v in
         dict(common=common, positive=viirs, modis=modis, background=background, fhs=fhs).items()}
    return c, a, {"candidate": np.array([candidate], dtype=bool)}


def label(frp, *, common=True, edge=False):
    return dict(frp_mw=frp, common=common, cloud_edge=edge)


def test_pair_counts_use_actual_frp_common_domain_and_fhs_slots():
    labels = {"0": label(2.99), "1": label(3., edge=True), "2": label(10.), "4": label(1., common=False)}
    record = counts.scan([counts.core(*sample())], labels)
    assert json.loads(json.dumps(record)) == record
    assert record["support"]["weak_reference"] == 2
    assert all(record["support"][field] == 1 for field in counts.CEILINGS)
    arm = record["methods"]["candidate"]
    assert tuple(arm["weak_exact_" + key] for key in ("method", "fhs", "shared", "method_only", "fhs_only", "delta")) == (
        2, 1, 1, 1, 0, 1
    )
    assert arm["faint_exact_delta"] == arm["viirs_exact_delta"] == arm["background_alerts_delta"] == 0
    assert arm["low_exact_delta"] == arm["weak_edge_exact_delta"] == arm["modis_exact_delta"] == 1
    assert arm["alerts_method"] == arm["alerts_fhs"] == 3
    with pytest.raises(ValueError, match="changed the common domain or FHS budget"):
        counts.core(*sample(candidate=(1, 1, 0, 0, 1)))
    with pytest.raises(ValueError, match="changed the common domain or FHS budget"):
        counts.core(*sample(candidate=(1, 1, 0, 0, 0)))
    with pytest.raises(ValueError, match="FRP labels"):
        counts.scan([counts.core(*sample())], {"0": labels["0"]})


def test_near_matching_crosses_core_boundary_without_reusing_an_alert():
    left = counts.core(*sample(name="left", common=(0, 0, 1, 1, 0), viirs=(0, 0, 0, 0, 0),
                               modis=(0, 0, 0, 0, 0), fhs=(0, 0, 1, 0, 0), candidate=(0, 0, 0, 1, 0)))
    case, arrays, flags = sample(name="right", col=4, common=(1, 0, 0, 0, 0), viirs=(1, 0, 0, 0, 0),
                                  modis=(1, 0, 0, 0, 0), background=(0, 0, 0, 0, 0), fhs=(0, 0, 0, 0, 0),
                                  candidate=(0, 0, 0, 0, 0))
    arrays = {key: np.repeat(mask, 2, axis=0) for key, mask in arrays.items()}
    right = counts.core(case, arrays, {key: np.repeat(mask, 2, axis=0) for key, mask in flags.items()})
    record = counts.scan([left, right], {"4": label(1.), str(counts.FULL_SIZE + 4): label(1.)})
    arm = record["methods"]["candidate"]
    assert arm["weak_exact_delta"] == 0
    assert arm["weak_near_method"] == 1
    assert arm["weak_near_fhs"] == 0
    assert record["support"]["modis_reference"] == 2
    assert arm["modis_exact_delta"] is None


def test_utc_day_aggregation_holm_and_season_roles():
    # Two scans on the same UTC date must change labels together under the null.
    panels = {}
    labels = {"0": label(1.), "1": label(5.), "2": label(15.)}
    for panel in counts.MARCH_PANELS:
        scans = {}
        for day in range(19, 25):
            c, a, flags = sample(panel=panel, date=f"2024-03-{day}")
            record = counts.scan([counts.core(c, a, flags)], labels)
            scans[record["scan_utc"]] = record
            if day == 19:
                c = dict(c, scan_utc=c["scan_utc"].replace("04:30", "04:45"))
                extra = counts.scan([counts.core(c, a, flags)], labels)
                scans[extra["scan_utc"]] = extra
        panels[panel] = scans
    panels["season_day"] = {}
    for date, stage in (("2024-04-29", "calibration"), ("2024-04-30", "development")):
        record = counts.scan([counts.core(*sample(panel="season_day", date=date, stage=stage))], labels)
        panels["season_day"][record["scan_utc"]] = record
    tables = counts.tables(panels)
    effect = next(row for row in tables["effects"] if row["panel"] == "S-NPP_day")
    assert effect["weak_exact_delta"] == 7
    assert effect["p_one_sided"] == 1 / 64
    assert effect["p_two_sided"] == 2 / 64
    assert effect["p_two_sided_holm"] == 8 / 64
    assert effect["weak_positive_holm_0_05"] is False
    assert (effect["weak_exact_leave_min"], effect["weak_exact_leave_max"]) == (5, 6)
    assert any(row["excluded_date"] == "2024-03-19" and row["weak_exact_delta"] == 5
               for row in tables["leave_one_out"] if row["panel"] == "S-NPP_day")
    season = [r for r in tables["effects"] if r["panel"] == "season_day"]
    assert [r["stage"] for r in season] == ["calibration", "development"]
    assert all(r["p_two_sided"] is None for r in season)
    assert counts._permutation([1, -1, 0]) == (0.75, 1.0)
