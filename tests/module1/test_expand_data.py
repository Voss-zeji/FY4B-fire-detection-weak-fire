"""Stage 1 uses the real locked geometry but no evaluation labels or external observations."""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pytest

from module1 import temporal_inference
from module1.observations import Window
from module3 import expand_data as build, multiday as md


UTC = timezone.utc
T = datetime(2026, 3, 21, 7, tzinfo=UTC)


def test_registration_and_date_firewall():
    rows = build.registered()
    assert len(rows) == 433
    assert sum(q["role"] == "spatial" for q in rows) == 71
    assert sum(q["role"] == "native2026" for q in rows) == 18
    forbidden = {q["scan_utc"][:10] for q in rows if q["role"] != "fit"}
    assert not forbidden.intersection(md.FIT)
    expected = {"2024-04-26", "2024-04-27", "2024-07-05", "2024-07-06"}
    expected.update(f"2026-03-{d:02d}" for d in (*range(1, 14), 16, 17, 18, 20, 21))
    assert md.FIT == expected
    for day in forbidden | {f"2024-03-{d:02d}" for d in range(1, 32)}:
        t = datetime.fromisoformat(day).replace(tzinfo=UTC)
        with pytest.raises(ValueError):
            md.prior_days(t, {}, True)
        assert not build.permitted(build.make_case(t, 128, 128, "night", "ssl"), rows)
    for d in range(26, 32):
        with pytest.raises(ValueError):
            md.prior_days(T.replace(day=d), {}, False)


@pytest.mark.parametrize("role", ["fit", "ssl"])
def test_full_halo_and_buffer_for_all_roles(role):
    rows = build.registered()
    for q in rows:
        if q["role"] == "fit":
            continue
        win = q["window"]
        for gap in (0, 14, 16):
            c = build.make_case(T, win["row"] + 16, win["col"] + win["width"] + gap + 16, "day", role)
            assert build.permitted(c, [q]) == (gap >= 16)
        assert not build.permitted(dict(c, window=win), rows)


def test_causality_nearest_day_and_lag_firewall(monkeypatch):
    t = T.replace(hour=0, minute=15, day=20)
    before = t - timedelta(days=2)
    stamps = [t, t+timedelta(minutes=15), t-timedelta(minutes=15), t-timedelta(days=1),
              before-timedelta(minutes=15), before+timedelta(minutes=15), before+timedelta(hours=1),
              t-timedelta(days=10, minutes=15)]
    scenes = {s: (SimpleNamespace(start=s, subpoint="1050"), None) for s in stamps}
    assert md.prior_days(t, scenes, True) == [before - timedelta(minutes=15)]
    assert md.prior_days(t, scenes, False) == [t - timedelta(days=1), before - timedelta(minutes=15)]
    assert build.lag_times(t, scenes) == [t - timedelta(minutes=15)]
    seen = []
    def read(scene, win, cache, target):
        assert scene[0].start < target == t
        seen.append(scene[0].start)
        return np.full((2, 16, 16), 289, "f4")
    monkeypatch.setattr(md, "prior_tile", read)
    arrays, receipt = temporal_inference.multiday_background(scenes[t][0], Window(0, 0, 16, 16), scenes)
    assert seen == [before - timedelta(minutes=15)]
    assert list(receipt) == [seen[0].isoformat()]
    assert (arrays["md_count"] == 1).all()
    with pytest.raises(ValueError, match="key mismatch"):
        temporal_inference.multiday_background(scenes[t][0], Window(0, 0, 16, 16), {seen[0]: scenes[t]})


def test_zero_history_and_robust_statistics():
    scan = SimpleNamespace(start=T, subpoint="1050")
    out, sources = temporal_inference.multiday_background(scan, Window(0, 0, 16, 16), {})
    assert not sources and not any(a.any() for a in out.values())
    samples = []
    for temp in [290, 292, 317]:
        tile = np.full((2, 16, 16), 280, "f4")
        tile[0] = temp
        tile[:, 2, 3] = np.nan
        samples.append(tile)
    result = md.summarize(samples, (16, 16))
    assert result["md_count"][0, 0] == 3 and result["md_count"][2, 3] == 0
    np.testing.assert_allclose(result["md_median"][:, 0, 0], [292, 280, 12])
    np.testing.assert_allclose(result["md_robust_std"][:, 0, 0], [2*1.4826, 0, 2*1.4826])
    assert all(np.isfinite(v).all() for v in result.values())


def sample():
    c = build.make_case(T, 128, 128, "day", "fit")
    shape = 160, 160
    a = md.summarize([], shape)
    for k in ("eligible", "native", "edge", "background"):
        a[k] = np.zeros(shape, bool)
    for k in ("sza", "vza", "area", "frp"):
        a[k] = np.zeros(shape, "f4")
    a["area"][:] = 4e6
    for ch in ("c07", "c08", "c13", "c14"):
        dims = shape if ch == "c07" else (80, 80)
        a[ch] = np.full(dims, 292, "f4")
        a[ch+"_radiance"] = np.ones(dims, "f4")
        a[ch+"_valid"] = np.ones(dims, bool)
        a[ch+"_rail"] = np.zeros(dims, bool)
    for k in ("optical", "lag_c07", "lag_c13", "lag_valid", "optical_valid", "temporal"):
        a[k] = np.zeros((8 if k == "temporal" else 4, *shape), bool if k.endswith("valid") else "f4")
    a["eligible"][64, 40:45] = True
    a["native"][64, 40:45] = True
    a["background"][64, 41] = True
    a["frp"][64, 42:45] = [2.99, 3., 10.]
    y = build.encode_y(a["native"], a["background"], a["frp"])
    a.update(y=y, positive=y > 0, weak=(y == 1) | (y == 2), isolated=np.zeros(shape, bool))
    return c, a


def test_shapes_finite_labels_and_boundaries():
    c, a = sample()
    np.testing.assert_array_equal(a["y"][64, 39:45], [-2, -1, 0, 1, 2, 3])
    build.validate(c, a, 0)
    for key, replacement in (("c13", a["c07"]), ("vza", a["vza"].astype("f8")),
                             ("positive", ~a["positive"]), ("frp", a["frp"]*10),
                             ("sza", a["sza"] + np.nan), ("background", a["native"]),
                             ("native", ~a["native"]), ("weak", a["positive"])):
        with pytest.raises(ValueError):
            build.validate(c, {**a, key: replacement}, 0)


def test_source_readiness_and_future_rejected_before_io(monkeypatch):
    w = Window(0, 0, 16, 16)
    def fake_pair(scene, win, cache):
        def band(n, t):
            return SimpleNamespace(temperature=np.full((n, n), t, "f4"), rail=np.zeros((n, n), bool))
        rows = np.full((16, 2), T.timestamp() - 3600)
        cloud = np.zeros((8, 8), bool)
        cloud[0, 0] = True
        return band(16, 295), band(8, 288), rows, T.timestamp()-1800, cloud, scene[1]
    monkeypatch.setattr(md, "pair", fake_pair)
    prior = SimpleNamespace(start=T-timedelta(days=1), nominal_end=T-timedelta(hours=23))
    values = md.prior_tile((prior, T.timestamp()-1), w, None, T)
    assert np.isnan(values[:, :2, :2]).all() and np.isfinite(values[:, 2:, 2:]).all()
    assert np.isnan(md.prior_tile((prior, T.timestamp()), w, None, T)).all()
    monkeypatch.setattr(md, "pair", lambda *_: pytest.fail("opened a future product"))
    with pytest.raises(ValueError):
        md.prior_tile((SimpleNamespace(start=T, nominal_end=T), None), w, None, T)


def test_mixed_npz_round_trip_and_digest_guard(tmp_path, monkeypatch):
    monkeypatch.setattr(build, "DEST", tmp_path)
    c, arrays = sample()
    build.publish(build.FIT, c, arrays, {}, lags=[])
    build.publish(build.FIT, c, arrays, {}, lags=[])
    assert build.existing(build.FIT, c)
    file = tmp_path / build.FIT / (c["name"] + ".npz")
    with np.load(file, allow_pickle=False) as source:
        for key in arrays:
            np.testing.assert_array_equal(source[key], arrays[key])
    with file.open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="Stale"):
        build.existing(build.FIT, c)


def test_short_lags_never_cross_into_forbidden_calendar():
    t = T.replace(day=20, hour=0, minute=0)
    past = {t-timedelta(minutes=k): None for k in (15, 30, 45, 60)}
    assert build.lag_times(t, past) == []
    with pytest.raises(ValueError):
        build.lag_times(T.replace(day=22), past)
