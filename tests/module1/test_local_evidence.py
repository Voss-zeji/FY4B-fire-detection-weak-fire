import json
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from module1 import adjacent_support, daylight, daylight_calibration, night_calibration, night_consensus
from module1.observations import Window
from module1.operating_audit import (check_native_core, dense_cutoff, equal_binary_hits, low_background_profile, paired_dates,
                                     release_night_rows)
from module1.probable_clear import probable_domain
from module1.viirs_clear_support import sha256
from module2 import daylight_channels
from module1.local_evidence import HALO, METHODS, combined, fit, scores
from module1.thermal_context import FEATURES


def scene(n=72):
    fine = np.zeros((13, n, n), dtype="f4")
    fine[11] = 1
    coarse = np.zeros((6, n // 2, n // 2), dtype="f4")
    coarse[1] = 10 / 12
    coarse[3:5] = 1
    return dict(fine=fine, coarse=coarse, temporal=np.zeros((8, n, n), dtype="f4"),
                eligible=np.ones((n, n), dtype=bool), edge=np.zeros((n, n), dtype=bool),
                spatial=np.zeros((n, n), dtype="f4"))


def test_anchor_tier_preserves_order_and_strict_cutoffs():
    fields = {"absolute": np.array([.25, .5, -np.inf, -np.inf, -np.inf, -np.inf]),
              "rank": np.array([.4, .3, .9, .91, .85, -np.inf]),
              "wide": np.array([0, 0, 1., 0, 2., -np.inf])}
    spec = dict(anchor="absolute", weak="rank", threshold=.9, wide_threshold=1.)
    values = combined(fields, spec)
    np.testing.assert_array_equal(values > 0, [1, 1, 0, 1, 1, 0])
    assert values[1] > values[0] > values[3]
    assert np.isneginf(values[-1])


def test_absolute_candidates_are_not_limited_by_the_rank_budget():
    a = scene()
    a["hot"] = np.zeros_like(a["spatial"])
    a["fine"][0, 22:42, 22:42] = 3
    a["coarse"][1, 11:21, 11:21] = 17 / 12
    a["eligible"][25, 25] = False
    a["fine"][11, 25, 25] = 0
    from module1.local_evidence import FEATURES as local_features

    model = dict(phase="day", weights=dict.fromkeys(local_features, 0.), bias=0.,
                 context=dict(weights=dict.fromkeys(FEATURES, 0.), bias=0.),
                 rescue=dict(anchor="cluster", weak="rank", threshold=.9999, wide_threshold=None))
    first = scores(a, "day", model)["protected"]
    b = dict(a, background=a["eligible"], positive=~a["eligible"])
    np.testing.assert_array_equal(first, scores(b, "day", model)["protected"])
    assert np.sum(first[22:42, 22:42] > 0) == 399
    assert np.isneginf(first[25, 25])


def crop(a, start, stop):
    return {k: v[..., start//2:stop//2, start//2:stop//2] if k == "coarse"
            else v[..., start:stop, start:stop] for k, v in a.items()}


def test_same_center_in_another_crop_and_label_free_application():
    a = scene()
    a["fine"][0, 36, 36] = .25
    a["fine"][4, 36, 36] = 1
    a["fine"][0, :20] = 2.5  # Strong out-of-crop signal must leave the center unchanged.
    a["eligible"][0:8] = False
    a["positive"] = np.zeros_like(a["eligible"])
    a["positive"][36, 36] = True
    a["background"] = a["eligible"] & ~a["positive"]
    trained = json.loads(json.dumps(fit([a], "day"), allow_nan=False))
    full = scores(a, "day", trained)
    # The target has exactly 16 rows and columns of context above and to its left.
    start, stop = 36 - HALO, 36 + HALO + 2
    b = crop(a, start, stop)
    b["positive"] = ~b["positive"]
    b["background"] = b["positive"]
    other = scores(b, "day", trained)
    assert tuple(full) == METHODS
    for name in METHODS:
        assert full[name][36, 36] == other[name][HALO, HALO]
        assert np.isneginf(full[name][4, 36])
    assert full["local_learned"][36, 36] > full["local_cloud"][36, 36]


def test_weak_fire_and_growth_in_a_saturated_local_background():
    a = scene()
    i = (36, 36)
    a["fine"][0, *i] = .125  # 2.5 K weak but paired anomaly.
    base = scores(a, "night")
    assert base["local_contrast"][i] > base["local_contrast"][34, 30]
    a["fine"][0, 28:45, 28:45] = .7  # Plateau at 309 K. The median is equally hot.
    before = scores(a, "night")
    assert before["local_dense"][i] == before["local_pulse"][i]
    a["fine"][4, 28:45, 28:45] = 1.5
    after = scores(a, "night")
    assert after["local_dense"][i] > after["local_pulse"][i]


def test_missing_background_and_time_preserve_absolute_and_allow_conservative_recovery():
    a = scene()
    i = (36, 36)
    a["coarse"][4] = 0
    a["spatial"][:] = -np.inf
    a["edge"][i] = True
    a["fine"][0, *i] = .7
    a["temporal"][:4] = 12  # Encoded history values are ignored without validity flags.
    a["coarse"][1, 18, 18] = 16 / 12
    cloudy = scores(a, "night")
    assert cloudy["local_cloud"][i] > cloudy["local_dense"][i]
    assert cloudy["local_cloud"][i] == cloudy["local_learned"][i]
    smaller = scores(crop(a, 36 - HALO, 36 + HALO + 2), "night")
    assert cloudy["local_cloud"][i] == smaller["local_cloud"][HALO, HALO]
    a["fine"][11, *i] = 0
    assert all(np.isneginf(v[i]) for v in scores(a, "night").values())
    a["fine"][11, *i] = 1
    a["fine"][0, *i] = 1.7
    # Clear absolute fire, even with no spatial controls or time samples.
    a["fine"][11] = 0
    a["fine"][11, *i] = 1
    assert all(v[i] > 0 for v in scores(a, "night").values())


def test_night_detector_ignores_labels_and_unobserved_history():
    a = scene()
    a["peak"] = np.zeros_like(a["spatial"])
    a["fine"][0, 36, 36] = .9
    a["eligible"][36, 37] = False
    pick = dict(name="thermal", cutoff=4.)
    score, active = night_consensus.detect(a, pick, {})
    assert active[36, 36] and not active[36, 37]
    a.update(positive=active, weak=active, catalog=active, background=~active, owned=~active)
    a["temporal"][:4] = np.nan
    a["fine"][3] = 12.
    other, flags = night_consensus.detect(a, pick, {})
    np.testing.assert_array_equal(other, score)
    np.testing.assert_array_equal(flags, active)
    a["fine"][11, 36, 36] = 0
    with pytest.raises(ValueError, match="clear parent"):
        night_consensus.detect(a, pick, {})


def test_night_alerts_reject_nonfinite_values_and_excluded_pixels():
    score = np.array([[1., np.nan, -np.inf, np.inf, 2., 2.]])
    eligible = np.array([[True, True, True, True, True, False]])
    np.testing.assert_array_equal(night_consensus.alerts(score, 1., eligible), [[0, 0, 0, 0, 1, 0]])
    with pytest.raises(ValueError):
        night_consensus.alerts(score, np.nan, eligible)


def test_night_calibration_excludes_unseen_dates_and_overbudget_methods():
    for first in ("2024-04-26", "2024-07-05"):
        assert night_calibration.seasonal_stage(first + "T18:00:00+00:00") == "train"
    assert night_calibration.seasonal_stage("2024-07-08T18:00:00+00:00") == "calibration"
    assert night_calibration.seasonal_stage("2024-07-09T18:00:00+00:00") == "development"
    with pytest.raises(ValueError):
        night_calibration.seasonal_stage("2024-08-09T18:00:00+00:00")
    row = dict(name="thermal", cutoff=1, cap=2, calibration_alerts=2, background_alerts=1,
               reference=10, background=1000, exact=3, one_cell=4, weak_exact=2, edge_exact=1)
    for month in ("2024-04", "2024-07", "2026-03"):
        row[month + "_alarms"] = 1
        row[month + "_background"] = 1000
    invalid = [dict(row, exact=9, **change) for change in
               (dict(name="baseline"), dict(background_alerts=2), dict(calibration_alerts=3),
                {"2024-07_alarms": 2}, {"2024-04_background": 0})]
    assert night_calibration.choose([*invalid, row]) == row
    with pytest.raises(ValueError):
        night_calibration.choose(invalid)


def test_novel_night_domain_includes_neighbors_beyond_tile_boundary():
    win = dict(row=128, col=256, height=16, width=16)
    cells = [127 * 5496 + 255, 135 * 5496 + 263]
    colocated = night_calibration.novel_mask(win, cells, 0)
    separated = night_calibration.novel_mask(win, cells, 1)
    assert colocated.sum() == 255 and colocated[0, 0] and not colocated[7, 7]
    assert separated.sum() == 246 and not separated[0, 0] and not separated[6:9, 6:9].any()
    assert night_calibration.novel_mask(win, [], 1).all()


def sunlit():
    a = scene()
    a["fine"][8] = .8
    a["hot"] = np.zeros_like(a["spatial"])
    optical = np.full((4, *a["eligible"].shape), .12, dtype="f4")
    return a, optical


def test_daylight_reflection_control_uses_the_ring_not_the_target_or_labels():
    a, optical = sunlit()
    yy, xx = np.indices(a["eligible"].shape)
    optical[3] = .08 + .02 * (xx % 8)
    a["fine"][0] = (optical[3] - .08) * 3
    inner = (36, 36)
    x, use = daylight.reflection_control(a, optical)
    assert use[inner] and abs(x[36, 36, -1]) < .5
    a["fine"][0, *inner] += .4
    x, _ = daylight.reflection_control(a, optical)
    assert x[36, 36, -1] > 4
    small = crop(a, 20, 54)
    field, _ = daylight.reflection_control(small, optical[:, 20:54, 20:54])
    np.testing.assert_allclose(field[16, 16], x[inner], atol=1e-5)
    observed = daylight.features(a, optical)["x"]
    a.update(positive=(yy > 12), background=(xx > 20), catalog=(xx > 25), weak=(yy > 8), owned=(yy < 50))
    np.testing.assert_array_equal(observed, daylight.features(a, optical)["x"])


def test_daylight_optical_fallback_and_ineligible_cells():
    a, optical = sunlit()
    a["eligible"][33, 34] = False
    a["fine"][0, 33, 33] = 3
    a["coarse"][1, 16, 16] = 2
    optical[2, 33, 33] = np.nan
    fields = daylight.features(a, optical)
    models = {name: dict(boosted=SimpleNamespace(decision_function=lambda x, v=v: np.full(len(x), v)))
              for name, v in (("thermal", 1.), ("optical", -2.))}
    scores = daylight.score_maps(fields, a["eligible"], models)
    assert scores["optical_boosted"][33, 33] > 4 and not fields["optical"][33, 33]
    assert scores["optical_boosted"][36, 36] < 0 < scores["thermal_boosted"][36, 36]
    assert np.isneginf(scores["optical_boosted"][33, 34])
    fields = daylight.features(a, np.full_like(optical, np.nan))
    scores = daylight.score_maps(fields, a["eligible"], models)
    assert not fields["optical"].any()
    for suffix in ("rule", "boosted", "boosted_heat"):
        np.testing.assert_array_equal(scores["optical_" + suffix], scores["thermal_" + suffix])
    a["fine"][8, 33, 33] = -.1
    with pytest.raises(ValueError, match="Nighttime"):
        daylight.features(a, optical)


def test_optional_reflectance_band_and_invalid_clock(tmp_path):
    path = tmp_path / "sample.hdf"
    with h5py.File(path, "w") as f:
        clock = np.full((16, 2), 20240508030000000, dtype="i8")
        clock[5] = 0
        f["NOMObs/NOMObsTime"] = clock
        for name in ("Data Quality", "QA_Pixel_Flag", "QA_Scan_Flag"):
            f.attrs[name] = 0
        for name in ("CalQualityFlag", "NavQualityFlag", "L1QualityFlag"):
            f["QA/" + name] = np.zeros(7, dtype="u1")
        f["QA/CalQualityFlag"][2] = 1
        f["Calibration/CALIBRATION_COEF(SCALE+OFFSET)"] = np.tile([.2, 0.], (7, 1))
        for k, wave in zip(daylight_channels.CHANNELS[:3], daylight_channels.WAVELENGTHS[:3], strict=True):
            raw = np.ones((16, 16), dtype="u2")
            raw[0, :2] = 65535, 2
            dn = f.create_dataset(f"Data/NOMChannel{k:02d}", data=raw)
            dn.attrs["FillValue"] = 65535
            dn.attrs["valid_range"] = np.array([0, 2])
            lut = f.create_dataset(f"Calibration/CALChannel{k:02d}", data=np.array([0., .2, .4]))
            lut.attrs["center_wavelength"] = np.bytes_(f"{wave}um")
            lut.attrs["valid_range"] = np.array([0., 1.5])
    result = daylight_channels.reflectance(SimpleNamespace(fine=path), Window(0, 0, 16, 16))
    assert np.isnan(result[3]).all() and np.isnan(result[:, 5]).all()
    assert np.isnan(result[1]).all() and np.isnan(result[:, 0, :2]).all()
    np.testing.assert_allclose(result[[0, 2], 0, 2:], .2)


def test_daylight_selection_needs_background_and_weak_fire_support():
    row = dict(name="control", exact=10, one_cell=12, weak_exact=3, edge_exact=4, background_alerts=1, ppm=700)
    for month in daylight_calibration.MONTHS:
        row.update({month + "_cap": 2, month + "_cal": 2, month + "_background": 1000, month + "_alarms": 1})
    choices = [dict(row, name="baseline", ppm=None), dict(row, name="loses_weak", exact=25, weak_exact=2),
               dict(row, name="monthly_excess", exact=25, weak_exact=6, **{"2024-07_alarms": 2}),
               dict(row, name="balanced", exact=11), dict(row, name="loses_near", exact=14, one_cell=11)]
    assert daylight_calibration.choose(choices)["name"] == "balanced"


def test_probable_clear_requires_valid_quality_and_reproduces_strict_domain():
    valid = np.array([[True, True, True, True, False, True, True]])
    cloudy = np.array([[True, True, False, False, False, False, False]])
    clear = np.array([[False, False, False, True, False, False, False]])
    panel = np.ones_like(valid)
    panel[0, -1] = False
    signal = np.ones_like(valid)
    signal[0, -2] = False
    a = dict(valid=valid, cloudy=cloudy, clear=clear, eligible=clear, panel=panel)
    np.testing.assert_array_equal(probable_domain(a, signal), [[0, 0, 1, 0, 0, 0, 0]])
    with pytest.raises(ValueError, match="strict clear"):
        probable_domain(dict(a, eligible=panel), signal)


def test_reject_off_by_one_thermal_alignment_in_daylight_cache(tmp_path):
    stamp = "2024-07-09T04:30:00+00:00"
    window = dict(row=16, col=16, height=16, width=16)
    key = daylight_channels.cache_key(stamp, window)
    file = tmp_path / (key + ".npz")
    np.savez_compressed(file, reflectance=np.ones((4, 16, 16)))
    plane = np.arange(256, dtype="f4").reshape(16, 16)
    entry = dict(scan_utc=stamp, fine="scan", window=window, sha256=sha256(file),
                 c07_sha256=daylight_channels.fingerprint(plane))
    index = dict(scans={stamp: {"name": "scan"}}, windows={key: entry})
    case = dict(scan_utc=stamp, window=window)
    daylight_channels.load(tmp_path, index, case, thermal_plane=plane)
    with pytest.raises(ValueError, match="C07 differs"):
        daylight_channels.load(tmp_path, index, case, thermal_plane=np.roll(plane, 1, axis=1))


def test_daylight_relative_score_retains_dense_heat_without_an_optical_quota():
    a, optical = sunlit()
    fields = daylight.features(a, optical)
    fields["protected"] = np.full_like(a["hot"], -np.inf)
    fields["protected"][20:45, 20:45] = 2.5
    a["eligible"][21, 21] = False
    model = SimpleNamespace(decision_function=lambda x: np.zeros(len(x)))
    scores = daylight.score_maps(fields, a["eligible"], {"thermal": dict(boosted=model)})
    for method in ("thermal_rank", "thermal_combined"):
        assert (scores[method] > 2).sum() == 624
        assert np.isneginf(scores[method][21, 21])


def test_secondary_corroboration_requires_observed_center_and_local_seed():
    a, o = (np.zeros((9, 9)) for _ in range(2))
    o[3, 3] = 1.
    a[1, 5] = .5
    a[4, 6] = .7
    a[2, 3] = np.inf
    o[4, 7] = np.nan
    first = adjacent_support.combined(a, o, 1, 0.)
    second = adjacent_support.combined(a, o, 2, 0.)
    assert np.sum(first > .25) == 1 and first[3, 3] == 1.
    assert np.sum(second > .25) == 2 and second[1, 5] == .5
    assert second[4, 6] == 0. and second[2, 3] <= 0.
    with pytest.raises(ValueError):
        adjacent_support.combined(a, o[:, :4], 1, 0.)


def test_dense_budget_reserves_the_quiet_windows_and_respects_strict_ties():
    quiet = np.zeros(1000)
    quiet[0] = .5
    hot = np.zeros(1000)
    hot[:3] = (1., .7, .7)
    windows = [dict(agreement=0, background=np.ones(1000, bool), scan_utc="2024-07-09",
                    scores=dict(optical=quiet)),
               dict(agreement=8, background=np.ones(1000, bool), scan_utc="2024-07-09",
                    scores=dict(combined=hot))]
    cutoff = dense_cutoff(windows, 5, ["2024-07"])
    assert cutoff == .7 and (quiet > 0).sum() + (hot > cutoff).sum() == 2
    quiet[:3] = 1.
    with pytest.raises(ValueError, match="exhaust"):
        dense_cutoff(windows, 5, ["2024-07"])


def test_low_background_inference_only_reuses_frozen_cutoffs(tmp_path):
    weights = tmp_path / "data/night.joblib"
    weights.parent.mkdir()
    weights.write_bytes(b"test model checksum only")
    thresholds = tmp_path / "development.csv"
    thresholds.write_text("name,ppm,cutoff\nheat,700,1.5\nheat,300,2.5\n")
    lock = dict(weights_sha256=sha256(weights), trials_sha256=sha256(thresholds), sources={}, features=[],
                detector="", land="", environment={}, selected=dict(name="heat", cutoff=1.5, ppm=700))
    (tmp_path / "detector_lock.json").write_text(json.dumps(lock))
    table = tmp_path / "sensitivity.csv"
    table.write_text("sensor,calibration_ppm,cutoff\nS-NPP,300,2.5\nNOAA-20,300,2.5\n")
    low = low_background_profile(tmp_path, table)
    assert low["selected"]["cutoff"] == 2.5 and low["parent"] is None and not low["independent"]
    table.write_text("sensor,calibration_ppm,cutoff\nS-NPP,300,2.5\nNOAA-20,300,2.0\n")
    with pytest.raises(ValueError, match="sensitivity"):
        low_background_profile(tmp_path, table)


def test_release_refuses_changed_night_threshold_or_duplicate_summary(tmp_path):
    source = tmp_path / "detector_lock.json"
    source.write_text("{}")
    table = tmp_path / "transfer_thresholds.csv"
    header = "sensor,group,calibration_ppm,cutoff\n"
    row = "NOAA-20,all,300,3.1\n"
    policy = dict(primary_profile_sha256=sha256(source), selected=dict(ppm=300, cutoff=3.1))
    def bind():
        (tmp_path / "low_background.json").write_text(json.dumps(dict(policy, sensitivity_sha256=sha256(table))))
    table.write_text(header + row)
    bind()
    assert ("NOAA-20", "all") in release_night_rows(tmp_path)[0]
    table.write_text(header + row + row)
    with pytest.raises(ValueError, match="changed"):
        release_night_rows(tmp_path)
    bind()
    with pytest.raises(ValueError, match="Ambiguous"):
        release_night_rows(tmp_path)
    table.write_text(header + row.replace("3.1", "3.2"))
    bind()
    with pytest.raises(ValueError, match="operating point"):
        release_night_rows(tmp_path)


def test_release_validates_scan_and_cell_counts_against_registration():
    target = dict(scan_utc="2024-03-20T05:30:00+00:00", region="north")
    meta = dict(target, status="scored", stage="retrospective")
    methods = {key: dict(reference=1, alerts=1, exact=1) for key in ("optical", "baseline")}
    value = dict(positives=[15], methods=methods, alarms=dict(optical=[15], baseline=[15]))
    saved = dict(plan="digest", case=dict(target, status="scored", native=value))
    check_native_core(saved, meta, target, "digest")
    with pytest.raises(ValueError, match="Changed"):
        check_native_core(saved, meta, dict(target, region="se_asia"), "digest")
    value["alarms"]["baseline"] = [15, 15]
    with pytest.raises(ValueError, match="Repeated"):
        check_native_core(saved, meta, target, "digest")


def test_paired_date_sensitivity_does_not_imply_refitting_or_count_blank_support():
    assert paired_dates({})["status"] == "no_reference"
    assert paired_dates({"a": [5, 2, 1, 4, 2]})["status"] == "single_date"
    result = paired_dates({"a": [10, 3, 2, 5, 4], "b": [10, 1, 0, 3, 2]})
    assert result["leave_out"]["a"]["relative_gain"] is None
    assert result["leave_out"]["b"]["relative_gain"] == .5
    np.testing.assert_allclose(result["exact_difference_pp_95"], [10, 10])
    np.testing.assert_allclose(result["one_cell_difference_pp_95"], [10, 10])


def test_equal_binary_hits_matches_exhaustive_subsets():
    from itertools import combinations
    active, reference = {1, 3, 7, 10}, {1, 7, 15}
    for k in range(len(active)+1):
        oracle = np.mean([len(set(v) & reference) for v in combinations(active, k)])
        assert equal_binary_hits(active, reference, k) == oracle
    assert equal_binary_hits(set(), reference, 0) == 0
    with pytest.raises(ValueError):
        equal_binary_hits(active, reference, 5)
