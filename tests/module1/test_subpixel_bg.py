"""Blind-spot, radiometry and raw-inference checks for Stage 2."""

from datetime import datetime
import json

import numpy as np
import pytest
import torch

from module1.observations import Window
from module1.temporal_inference import multiday_background
from module2.ranking_replay import read
from module3 import bg_predictor as ssl, multiday as md, subpixel_inversion as phys, subpixel_review as review


@pytest.fixture(scope="module")
def model():
    # The structural blind spot must hold even for arbitrary weights.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(ssl.SEED)
        return ssl.BlindSpot().eval().requires_grad_(False)


@pytest.fixture
def raw():
    shape = (24, 24)
    rng = np.random.default_rng(42)
    a = dict(eligible=np.ones(shape, bool), edge=np.zeros(shape, bool), area=np.full(shape, 4e6, "f4"),
             sza=np.full(shape, 45., "f4"), vza=np.full(shape, 30., "f4"))
    for band, temp in (("c07", 293), ("c08", 292), ("c13", 290), ("c14", 289)):
        dims = shape if band == "c07" else (12, 12)
        a[band] = rng.normal(temp, .4, dims).astype("f4")
        a[band+"_valid"] = np.ones(dims, bool)
        a[band+"_rail"] = np.zeros(dims, bool)
    for key, value in (("lag_c07", 292.), ("lag_c13", 289.), ("optical", .15)):
        a[key] = np.full((4, *shape), value, "f4")
    a["lag_valid"] = np.ones((4, *shape), bool)
    a["optical_valid"] = np.ones((4, *shape), bool)
    a.update(md.summarize([np.stack((x, y)) for x, y in zip(a["lag_c07"], a["lag_c13"])], shape))
    return a


@pytest.mark.parametrize("sza", [45., 120.])
@pytest.mark.parametrize("noshort", [False, True], ids=["full", "noshort"])
def test_center_is_exactly_blind(raw, model, sza, noshort):
    raw["sza"].fill(sza)
    before = ssl.predict(model, ssl.encode(phys.tile(raw)), noshort=noshort)
    raw["c07"][12, 12] += 5.
    after = ssl.predict(model, ssl.encode(phys.tile(raw)), noshort=noshort)
    for original, heated in zip(before, after, strict=True):
        assert abs((heated - original)[12, 12].item()) == 0.0
    assert before[0][12, 13] != after[0][12, 13]


@pytest.mark.parametrize("wave", [phys.C07, phys.C13, phys.C14])
def test_planck_round_trip(wave):
    temps = np.linspace(180., 1300., 1121)
    for t in (temps, torch.from_numpy(temps)):
        assert abs(phys.temperature(phys.planck(t, wave), wave) - t).max() < 1e-4


def test_nedt_decreases_with_temperature():
    noise = phys.nedt(np.arange(200., 401.))
    assert (noise > 0).all() and (np.diff(noise) < 0).all()
    assert phys.nedt(315.) == pytest.approx(.7)


def test_positive_heating_monotonicity():
    observed = torch.tensor([289., 290., 290.1, 290.5, 291., 295., 305.])
    result = phys.invert(observed, torch.full_like(observed, 290.), .5, 4e6)
    for key in ("delta_t", "delta_r", "z_fire", "z_r", "p600", "p800", "frp_proxy_mw"):
        assert result[key][1] == 0
        assert (result[key][1:].diff() > 0).all(), key
    for key in ("p600", "p800", "frp_proxy_mw"):
        assert result[key][0] == 0
    assert (result["p600"][2:] > result["p800"][2:]).all()


@pytest.mark.parametrize("support", ["clear", "edge", "empty"])
def test_missing_history_and_sparse_fallback(raw, model, support):
    raw["lag_valid"].fill(False)
    raw["md_count"].fill(0)
    if support != "clear":
        raw["edge"][12, 12] = True
        raw["eligible"][9:16, 9:16] = False
        raw["eligible"][10, 12] = True
        if support == "empty":
            raw["eligible"].fill(False)
        raw["eligible"][12, 12] = True
    maps = phys.features(raw, model, phys.SPEC_NOISE)
    assert all(torch.isfinite(v).all() for group in maps.values() for v in group.values())
    ctx = maps["context"]
    assert ctx["md_missing"].all() and not ctx["z_md"].any()
    assert torch.equal(ctx["bg"], ctx["spatial"])
    assert torch.equal(ctx["sigma_bg"], ctx["sigma_spatial"])
    if support != "clear":
        assert ctx["n5"][12, 12] < 8
    if support == "empty":
        assert ctx["n21"][12, 12] == 0
        assert ctx["bg"][12, 12] == raw["c13"][6, 6]
    for key in ("bg", "sigma_bg"):
        assert torch.equal(maps["full"][key], maps["noshort"][key])
    assert (maps["full"]["sigma_bg"] > 0).all()


def test_c08_changes_signal_only(raw, model):
    before = phys.features(raw, model, phys.SPEC_NOISE)
    raw["c08"][6, 6] += 10.
    after = phys.features(raw, model, phys.SPEC_NOISE)
    assert before["signal"]["c08_excess"][12, 12] != after["signal"]["c08_excess"][12, 12]
    for mode in ("analytical", "full", "noshort"):
        for key in ("bg", "sigma_bg"):
            assert torch.equal(before[mode][key], after[mode][key])


@pytest.mark.skipif(not ssl.WEIGHTS.is_file(), reason="Requires local Stage 2 weights and AGRI archive")
@torch.inference_mode()
def test_expansion_npz_matches_independent_raw_tile():
    row = next(r for r in ssl.split()["ssl_val"] if r["phase"] == "day" and r["md1"] and r["edge"])
    path = ssl.source(row)
    receipt = read(path.with_suffix(".json"))
    case = receipt["case"]
    scenes = review.scenes()
    scan = scenes[datetime.fromisoformat(case["scan_utc"])][0]
    raw = review.raw_fields(case, scenes, md.raw_cache())
    history, sources = multiday_background(scan, Window(**case["window"]), scenes)
    assert sources == receipt["days"]
    raw.update(history)
    model, noise = ssl.load()
    with np.load(path, allow_pickle=False) as archive:
        for key, value in raw.items():
            np.testing.assert_array_equal(value, archive[key], err_msg=key)
        expected = phys.features(archive, model, noise)
    actual = phys.features(raw, model, noise)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_early_label_reader_rejects_other_dates(tmp_path):
    stamps = {f"{day}T{hour}:00:00+00:00" for day in review.EARLY for hour in ("06", "18")}
    other = "2024-04-29T06:00:00+00:00"
    expected = {s: {"123": {"frp_mw": 2.5}} for s in stamps}
    path = tmp_path / "labels.json"
    path.write_text(json.dumps({"panels": {"example": {other: {}, **expected}}}, indent=2), encoding="utf8")
    assert review.early_labels(path, stamps) == expected
    with pytest.raises(ValueError, match="early scans"):
        review.early_labels(path, {other, *sorted(stamps)[1:]})


def test_tied_background_ranks_and_trapezoidal_pr():
    scores = review.ranking(np.array([3., 2.]), np.array([2., 1.]))
    assert scores == pytest.approx(dict(auc=.875, mean_bg_percentile=87.5, pr_auc=11/12, ap=5/6))
