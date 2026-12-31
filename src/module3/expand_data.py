"""Build the Stage 1 AGRI expansion. Run python -m module3.expand_data [--part ...]."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from functools import cache
from io import BytesIO
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

import h5py
import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation
from scipy.spatial import cKDTree

from module1 import observations as obs, reference, rule
from module1.inland import inland_mask_from_land_zip
from module1.negative_support import weather_fire_exclusion
from module1.supervised import encode_temporal_residuals
from module1.viirs_clear_support import sha256
from module2.daylight_channels import cache_key, reflectance
from module2.ranking_replay import read
from module2.seasonal_benchmark import catalog_mask, COUNTRY_CODES
from . import coverage_data, isolated_fire, multiday as md
from .perturbation_history import pixel_area


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
COVERAGE = RESULTS / "module3/coverage"
SPLIT = COVERAGE / "split.json"
EXTRA = COVERAGE / "isolated/protocol.json"
HOLDOUT = RESULTS / "module3/data/coverage/isolated/holdout.json"
DOWNLOADS = Path.home() / "Downloads"
LAND = DOWNLOADS / "ne_10m_land.zip"
COUNTRIES = DOWNLOADS / "ne_10m_admin_0_countries.zip"
DEST = md.DEST
FIT, SSL, CACHE = "fit_windows", "ssl_background", "multiday_cache"
CORE = np.s_[16:144, 16:144]
LAGS = rule.TEMPORAL_RESIDUAL_LAGS


def save_json(path, obj):
    if path.exists():
        if read(path) != obj:
            raise ValueError(f"Different existing receipt: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        out = Path(tmp) / path.name
        coverage_data.write(out, obj)
        out.rename(path)


def registered():
    """Read geometry/role metadata only. Do not invoke the full point_inputs roster."""
    rows = []
    def add(c, role):
        md.check_time(datetime.fromisoformat(c["scan_utc"]), role == "fit")
        rows.append(dict(role=role, **{k: c[k] for k in ("name", "phase", "scan_utc", "window", "core") if k in c}))

    for row in read(SPLIT)["windows"]:
        if row["role"] != "excluded":
            add(row["case"], row["role"])
    for name, entry in read(EXTRA)["extra"].items():
        if name[:10] >= "2026-03-26":
            raise ValueError("Unexpected extra registration")
        c = read(RESULTS / "module3/data/point_inputs" / (name + ".json"))["case"]
        if c["name"] != name or cache_key(c["scan_utc"], c["window"]) != name:
            raise ValueError("Changed point geometry")
        add(c, entry["role"])
    for c in read(HOLDOUT)["cases"]:
        if c["stage"] != "holdout" or not "2026-03-22" <= c["scan_utc"][:10] <= "2026-03-25":
            raise ValueError("Changed native holdout")
        add(c, "native2026")
    counts = Counter(c["role"] for c in rows)
    if counts != dict(fit=48, early=14, calibration=20, development=21, spatial=71,
                      march_other=241, native2026=18) or len({c["name"] for c in rows}) != len(rows):
        raise ValueError(f"Changed registered roster: {counts}")
    return rows


def training_npz(path, arrays):
    # Avoid inflating the dense inputs on every minibatch. Standard np.load reads both member types.
    direct = {"area", "sza", "vza", "c07", "c07_radiance", "md_mean", "md_median", "md_robust_std"}
    with ZipFile(path, "x") as archive:
        for key, value in arrays.items():
            buf = BytesIO()
            np.save(buf, value, allow_pickle=False)
            method = ZIP_STORED if key in direct else ZIP_DEFLATED
            archive.writestr(ZipInfo(key + ".npy"), buf.getvalue(), compress_type=method, compresslevel=1)


def publish(folder, case, arrays, sources, **meta):
    path = DEST / folder / (case["name"] + ".npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        new = Path(tmp) / path.name
        if folder in (FIT, SSL):
            training_npz(new, arrays)
        else:
            np.savez_compressed(new, **arrays)
        digest = sha256(new)
        if path.exists():
            if sha256(path) != digest:
                raise ValueError(f"Conflicting existing tile: {path}")
        else:
            new.rename(path)
        save_json(path.with_suffix(".json"), dict(case=case, sha256=digest, bytes=path.stat().st_size,
                  days=sources, algorithm=sha256(Path(md.__file__)), **meta))


def existing(folder, c):
    path = DEST / folder / (c["name"] + ".npz")
    if not path.with_suffix(".json").exists():
        return False
    rec = read(path.with_suffix(".json"))
    if rec["case"] != c or rec["sha256"] != sha256(path) or rec["algorithm"] != sha256(Path(md.__file__)):
        raise ValueError(f"Stale tile: {path}")
    return True


def sidecars(cases, scenes):
    for month in ("2024-03", "2024-04", "2024-07", "2026-03"):
        pending = {c["name"]: c for c in cases if c["scan_utc"].startswith(month) and not existing(CACHE, c)}
        if not pending:
            continue
        print("registered", month, len(pending), flush=True)
        for name, arrays, sources in md.backgrounds(pending.values(), scenes):
            publish(CACHE, pending[name], arrays, sources)
        print("completed", month, flush=True)


def inventory(scenes, report):
    summary = {}
    for m in md.MONTHS:
        group = {s: v for s, v in report.items() if s.startswith(m)}
        paired = [t for t in scenes if t.strftime("%Y%m") == m]
        summary[m] = dict(Counter(k for v in group.values() for k in v if k != "end"),
                          paired=len(paired), fit=sum(t.date().isoformat() in md.FIT for t in paired),
                          daily=dict(Counter(t.date().isoformat() for t in paired)))
    save_json(DEST / "archive.json", dict(summary=summary, utc=report))
    return summary


def catalog():
    """Only allowlisted dates enter the in-memory tables, even for all-type exclusion."""
    reg = read(RESULTS / "module2/splits.json")
    paths = [Path(p) for p in reg["viirs_sha256"]] + [Path(reg["modis"]["path"])]
    paths += [DOWNLOADS / f"{s}_2024_{c}.csv" for s in ("viirs-snpp", "viirs-jpss1", "modis")
              for c in COUNTRY_CODES]
    tables, summary = [], {}
    allowed = {d.encode() for d in md.FIT}
    for path in paths:
        def selected(stream):
            rows = BytesIO()
            header = stream.readline()
            date_col = header.strip().split(b",").index(b"acq_date")
            rows.write(header)
            for line in stream:
                if line.split(b",", date_col+1)[date_col] in allowed:
                    rows.write(line)
            rows.seek(0)
            return pd.read_csv(rows, usecols="latitude longitude acq_date acq_time satellite confidence frp daynight type".split(),
                               dtype=dict(confidence=str, acq_time=str))
        if path.suffix == ".zip":
            with ZipFile(path) as z, z.open(z.namelist()[0]) as stream:
                frame = selected(stream)
        else:
            with path.open("rb") as stream:
                frame = selected(stream)
        is_viirs = path.name.startswith(("viirs-", "fire_archive_"))
        qa = frame.confidence.str.strip().str.lower()
        good = qa.isin(["n", "h", "nominal", "high"]) | (pd.to_numeric(qa, errors="coerce") >= 30)
        frame["primary"] = is_viirs & good & (frame.type == 0)
        rows, cols = reference.project_grid(frame.longitude.to_numpy(), frame.latitude.to_numpy(), "1050")
        inside = (rows >= -.5) & (rows < obs.FULL_SIZE - .5) & (cols >= -.5) & (cols < obs.FULL_SIZE - .5)
        d = frame.loc[inside].copy()
        d["r"], d["c"] = (rows[inside] + .5).astype(int), (cols[inside] + .5).astype(int)
        dates = pd.to_datetime(d.acq_date + d.acq_time.str.zfill(4), format="%Y-%m-%d%H%M", utc=True)
        d["utc"] = (dates - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds() + 30
        tables.append(d)
        summary[path.name] = dict(path=str(path), sha256=sha256(path), daily=frame.acq_date.value_counts().sort_index().to_dict(),
                                  disk=len(d), nominal_high_vegetation=int(d.primary.sum()))
    save_json(DEST / "catalog.json", summary)
    return pd.concat(tables, ignore_index=True).sort_values("utc", kind="stable")


def permitted(c, cases):
    return (c["scan_utc"][:10] in md.FIT and
            not any(coverage_data.intersects(c, q) for q in cases
                    if q["role"] != "fit" or q["scan_utc"] == c["scan_utc"]))


def make_case(t, row, col, phase, role):
    win = obs.Window(int(row) - 16, int(col) - 16, 160, 160)
    return dict(role=role, scan_utc=t.isoformat(), window=asdict(win), phase=phase,
                core=asdict(obs.Window(int(row), int(col), 128, 128)), name=cache_key(t.isoformat(), asdict(win)))


@cache
def geography():
    # One rasterization in memory rather than re-reading Natural Earth for every crop.
    scan = SimpleNamespace(subpoint="1050")
    _, coords = obs.nav_tile(md.ARCHIVE, scan, obs.Window(0, 0, obs.FULL_SIZE, obs.FULL_SIZE), 1)
    return coords, inland_mask_from_land_zip(LAND, coords, margin_cells=2)


def find_candidates(points, scenes, cases):
    """Rank ordered scan/cores with an approximate clock. Supervision uses exact clocks below."""
    p = points[points.primary & (points.frp > 0)].copy()
    p["row"], p["col"] = p.r // 128 * 128, p.c // 128 * 128
    p = p[p.row.between(128, 5248) & p.col.between(128, 5248)].copy()
    p["slot"] = ((p.utc - 675 * p.r / obs.FULL_SIZE + 450) // 900).astype("int64") * 900
    p["faint"], p["weak"] = p.frp < 3, p.frp < 10
    cells = p.groupby(["slot", "daynight", "row", "col", "r", "c"], sort=False)[["faint","weak"]].max()
    groups = cells.groupby(level=[0, 1, 2, 3]).agg({"faint":"sum", "weak":"sum"})
    groups["total"] = cells.groupby(level=[0, 1, 2, 3]).size()
    pool = defaultdict(list)
    for (s, flag, row, col), faint, weak, total in groups.itertuples():
        t = datetime.fromtimestamp(s, timezone.utc)
        # Keep the entire matching interval inside the same UTC catalog date.
        if t not in scenes or total < 2 or t.strftime("%H%M") in ("0000", "2345"):
            continue
        phase = "day" if flag == "D" else "night"
        case = make_case(t, row, col, phase, "fit")
        if not permitted(case, cases):
            continue
        score = (faint + .22 * weak + .06 * total) ** .65
        pool[t.date().isoformat(), phase].append((score, case))
    return pool


def ssl_origins(points, cases, day):
    """Exclude every catalog report on the UTC date across the complete halo + 16 cells."""
    tree = cKDTree(points[["r","c"]].to_numpy())
    coords, land = geography()
    options = []
    for r in range(128, 5249, 64):
        for c in range(128, 5249, 64):
            if (land[r:r+128, c:c+128].mean() < .85 or
                    tree.query_ball_point((r+63.5, c+63.5), 95.5, p=np.inf, return_length=True)):
                continue
            if permitted(make_case(day, r, c, "day", "ssl"), cases):
                options.append((r, c))
    return options


def plan(points, scenes, cases):
    """Freeze deterministic candidate order before extracting any thermal radiances."""
    path = DEST / "plan.json"
    if path.exists():
        return read(path)
    coords, land = geography()
    pool = find_candidates(points, scenes, cases)
    results, reuse = [], Counter()
    full = obs.Window(0, 0, obs.FULL_SIZE, obs.FULL_SIZE)
    for date in sorted(md.FIT):
        day = datetime.fromisoformat(date).replace(tzinfo=timezone.utc)
        global_catalog = date.startswith("2026")
        origins = ssl_origins(points.loc[points.acq_date == date], cases, day) if global_catalog else []
        for phase in ("day", "night"):
            by_time = defaultdict(list)
            for score, c in pool[date, phase]:
                by_time[datetime.fromisoformat(c["scan_utc"])].append((score, c))
            def rank(t):
                return sum(sorted((v for v, _ in by_time[t]), reverse=True)[:6])
            chosen, controls = [], []
            for t in sorted(by_time, key=rank, reverse=True)[:4]:
                scan, mask = scenes[t]
                md.check_time(t, True)
                cloud = obs.read_clm(mask, scan, full, offline=True)[0]
                for score, c in by_time[t]:
                    win = obs.Window(**c["core"])
                    fraction = land[win.slices()].mean() * (1 - cloud[win.slices(2)].mean())
                    if fraction >= .055:
                        chosen.append((score * fraction ** .35, c))
                if not origins or not 1 <= t.hour <= 22:
                    continue
                centers = np.array([(r+64, c+64) for r, c in origins])
                xy = coords[centers[:, 0], centers[:, 1]][:, None, :]
                sza, vza, glint = obs.nominal_geometry(xy, scan, t.timestamp() + centers[:, 0] * 675/obs.FULL_SIZE)
                for i, (r, col) in enumerate(origins):
                    if (sza[i, 0] < 90) != (phase == "day") or vza[i, 0] >= 76 or glint[i, 0] < 22:
                        continue
                    clear = 1 - cloud[r//2:r//2+64, col//2:col//2+64].mean()
                    if clear >= .72:
                        controls.append((float(clear), make_case(t, r, col, phase, "ssl")))
            fit = sorted(chosen, key=lambda z: -z[0])[:14 if global_catalog else 6]
            results.extend(c for _, c in fit)
            slots = {c["scan_utc"] for _, c in fit}
            targets = []
            def priority(item):
                clear, c = item
                q = c["core"]
                return (c["scan_utc"] not in slots, reuse[q["row"], q["col"]],
                        abs(clear - .9), c["name"])
            for _, c in sorted(controls, key=priority):
                if (not permitted(c, cases) or any(
                        (c["scan_utc"] == q["scan_utc"] and coverage_data.intersects(c, q))
                        or c["core"] == q["core"] for q in targets)
                        or any(c["scan_utc"] == q["scan_utc"] and coverage_data.intersects(c, q) for _, q in fit)):
                    continue
                targets.append(c)
                reuse[c["core"]["row"], c["core"]["col"]] += 1
                if len(targets) == 17:
                    break
            results.extend(targets)
            print(date, phase, "candidates", len(fit), len(targets), flush=True)
    if len({c["name"] for c in results}) != len(results):
        raise ValueError("Duplicate training geometry")
    save_json(path, results)
    return results


def training_history(selected, scenes, cases):
    """Resumable intermediate receipts, consumed when the assembled NPZ is published."""
    for c in selected:
        if c["role"] not in ("fit", "ssl") or not permitted(c, cases):
            raise ValueError(f"Training overlap {c}")
    by_name = {c["name"]: c for c in selected}
    pending = [c for c in selected if not (DEST / "pending" / (c["name"] + ".skip.json")).exists()
               and not existing(FIT if c["role"] == "fit" else SSL, c)
               and not existing("pending", c)]
    for name, arrays, sources in md.backgrounds(pending, scenes):
        publish("pending", by_name[name], arrays, sources)


def lag_times(t, scenes):
    md.check_time(t, True)
    return [s for minutes in LAGS if (s := t - timedelta(minutes=minutes)) in scenes
            and s.date().isoformat() in md.FIT]


def lag_audit(cases, scenes):
    """Geometry/QC only. No VIIRS, FRP, target or prediction arrays are opened."""
    stages = ("archive", "row_or_fill", "other_thermal", "creation", "cloud_or_dqf", "remaining")
    totals, details = Counter(), []
    groups = defaultdict(list)
    for c in cases:
        if c["role"] == "spatial" and c["phase"] == "night":
            groups[datetime.fromisoformat(c["scan_utc"])].append(c)
    for t, group in sorted(groups.items()):
        scan, mask = scenes[t]
        now = {}
        for c in group:
            w = obs.Window(**c["window"])
            with np.load(RESULTS / "module3/data/cores" / (c["name"] + ".npz"), allow_pickle=False) as a:
                support, seen = a["common"], a["temporal"][4:].astype(bool)
            with np.load(DEST / CACHE / (c["name"] + ".npz"), allow_pickle=False) as a:
                days = a["md_count"]
            if not support.any():
                continue
            with h5py.File(scan.fine) as fine, h5py.File(scan.coarse) as coarse:
                start = obs.decode_line_times(fine["NOMObs/NOMObsTime"][w.slices()[0]])[:, 0]
                ready = max(obs.file_ready_at(fine), obs.file_ready_at(coarse))
            ready = float(np.fmax(ready, obs.read_clm(mask, scan, w, offline=True)[1]))
            now[w] = support, seen, days, start, ready, np.zeros((len(stages), *support.shape), "u1")
        slots = []
        for j, minutes in enumerate(LAGS):
            stamp = t - timedelta(minutes=minutes)
            record = Counter()
            if stamp in scenes:
                raw = md.raw_cache()
                prior = scenes[stamp]
                with h5py.File(prior[0].fine) as source:
                    record["sun_avoidance_flag"] = int(obs.scalar(source.attrs.get("Sun Avoidance Flag", -1)))
                for w, (support, seen, _, start, ready, counts) in now.items():
                    b7, b13, rows, l1, cloud, clm = md.pair(prior, w, raw)
                    aligned = (rows[:, 1] < start)[:, None]
                    with h5py.File(prior[0].fine) as f, h5py.File(prior[0].coarse) as g:
                        dn7 = raw.read(f["Data/NOMChannel07"], w.slices())
                        dn13 = rule.parent_to_child(raw.read(g["Data/NOMChannel13"], w.slices(2)))
                    nonfill = aligned & (dn7 < 65534) & (dn13 < 65534)
                    record.update(c07_fill_65534=int((support & (dn7 == 65534)).sum()),
                                  c07_fill_65535=int((support & (dn7 == 65535)).sum()),
                                  c13_fill=int((support & (dn13 >= 65534)).sum()),
                                  invalid_line=int((support & ~aligned).sum()))
                    good4 = np.isfinite(obs.lookup_temperature(obs.block_mean(b7.radiance), b7)) & np.isfinite(b13.temperature)
                    good = aligned & rule.parent_to_child(good4)
                    clock = good & np.isfinite(clm) & (max(l1, clm) <= ready)
                    clear = clock & rule.parent_to_child(~cloud)
                    if (support & seen[j] & ~clear).any():
                        raise ValueError(f"Historical support disagrees with raw source {stamp}")
                    for k, x in enumerate((True, nonfill, good, clock, clear, seen[j])):
                        counts[k] += x
                    record.update(geometry=int((support & good).sum()), clock=int((support & clock).sum()),
                                  clear=int((support & clear).sum()), valid=int((support & seen[j]).sum()),
                                  time_rejected=int(not np.isfinite(clm) or max(l1, clm) > ready))
            slots.append(dict(minutes=minutes, present=stamp in scenes, **record))
        stats = Counter(windows=len(group), supported_windows=len(now))
        for support, seen, days, _, _, counts in now.values():
            poor = support & (seen.sum(0) < 2)
            stats.update(cells=int(support.sum()), missing=int(poor.sum()),
                         md1=int((poor & (days >= 1)).sum()), md3=int((poor & (days >= 3)).sum()))
            remaining = poor.copy()
            for stage, count in zip(stages, counts, strict=True):
                stats[stage] += int((remaining & (count < 2)).sum())
                remaining &= count >= 2
            if remaining.any():
                raise ValueError("Unclassified lag loss")
        totals.update(stats)
        details.append(dict(scan_utc=t.isoformat(), **stats, slots=slots))
    save_json(DEST / "lag_audit.json", dict(totals=totals, scans=details))
    print(totals, flush=True)


def features(scene, win, raw, *, current):
    """Same validity and ring support as module1.rule.replay, without its archive-wide search."""
    scan, _ = scene
    md.check_time(scan.start, True)
    b7, b13, rows, ready, cloud, created = md.pair(scene, win, raw)
    tile = obs.Tile(scan, rows[:, 0], rows[:, 1], float(np.fmax(ready, created)), b7, b13, None)
    coords, land = geography()
    xy, land = coords[win.slices()], land[win.slices()]
    sza, vza, glint = obs.geometry(xy, tile)
    limits = rule.Thresholds()
    bt4 = obs.lookup_temperature(obs.block_mean(b7.radiance), b7)
    good = np.isfinite(bt4) & np.isfinite(b13.temperature)
    clear = good & ~cloud
    eligible = (land & rule.parent_to_child(clear) & (vza < limits.vza_limit)
                & rule.glint_allowed(sza, glint, limits.glint_limit))
    bg = eligible & ~b7.rail & ~rule.parent_to_child(binary_dilation(~clear, np.ones((3, 3))))
    f = rule.Features(tile, sza, vza, glint, eligible, bg, bt4 - b13.temperature, bool(np.isfinite(created)))
    if not current:
        return f
    edge = rule.parent_to_child(binary_dilation(cloud, np.ones((3, 3))))
    return f, edge, xy


def short_history(now, prior):
    def contrast(s):
        f = prior[s]
        bt = f.data.c07.temperature
        center = rule.space_background(bt, f.background, f.eligible & rule.interior(bt.shape))[0]
        return bt - center

    residual = rule._temporal_residuals(now, prior, prior.__getitem__, contrast)
    # Keep clear past temperatures even where an 11x11/15x15 ring was too sparse.
    values = np.zeros_like(residual)
    longwave = np.zeros_like(residual)
    valid = np.zeros_like(residual, bool)
    for i, minutes in enumerate(LAGS):
        stamp = now.data.scan.start - timedelta(minutes=minutes)
        if stamp in prior:
            f = prior[stamp]
            ok = f.eligible & rule.observed_in_past(f, now) & ((f.sza < 90) == (now.sza < 90))
            valid[i] = ok
            values[i, ok] = f.data.c07.temperature[ok]
            longwave[i, ok] = rule.parent_to_child(f.data.c13.temperature)[ok]
    return dict(temporal=encode_temporal_residuals(residual), lag_c07=values, lag_c13=longwave, lag_valid=valid)


def encode_y(native, background, frp):
    y = np.where(background, 0, -1).astype("i1")
    positive = frp > 0
    if np.any(positive & (background | ~native)) or np.any(background & ~native):
        raise ValueError("Overlapping or unowned labels")
    y[positive] = 1 + np.searchsorted([3., 10.], frp[positive], side="right")
    y[~native] = -2
    return y


def labels(win, now, native, points, adjacent):
    # Only this label association sees neighboring row clocks. No additional spectral input.
    w = win
    p = points[points.r.between(w.row, w.row+w.height-1) & points.c.between(w.col, w.col+w.width-1)]
    all_points, primary = [], []
    for row in p.itertuples():
        pt = reference.ReferencePoint(row.latitude, row.longitude, row.utc, row.r-w.row, row.c-w.col,
                                      row.satellite, row.frp)
        all_points.append(pt)
        if row.primary:
            primary.append(pt)
    decision = SimpleNamespace(features=now, alarms={"rule": np.zeros_like(native)})
    matches = rule.reference_matches(primary, [decision], native, win, adjacent)
    frp = np.zeros(native.shape, "f4")
    for hit in matches:
        power = hit["same_platform_minute_frp_mw"]
        if power:
            frp[hit["row_2km"]-w.row, hit["col_2km"]-w.col] = round(power, 6)
    clock = obs.line_midpoints(now.data.row_start, now.data.row_end)
    background = native & ~weather_fire_exclusion(all_points, clock, native.shape)
    y = encode_y(native, background, frp)
    return dict(y=y, positive=y > 0, weak=(y > 0) & (y <= 2), background=background, frp=frp)


@cache
def area(win):
    xy = geography()[0][win.slices()]
    return np.nan_to_num(pixel_area(xy[..., 0], xy[..., 1]))


def current_fields(c, scene, raw):
    win = obs.Window(**c["window"])
    scan = scene[0]
    now, edge, xy = features(scene, win, raw, current=True)
    day = c["phase"] == "day"
    eligible = now.eligible & rule.interior(edge.shape) & ((now.sza < 90) == day)
    native = eligible & rule.interior(edge.shape, halo=16)
    if scan.start.year == 2024:
        native &= catalog_mask(dict(lat=xy[..., 0], lon=xy[..., 1]), COUNTRIES)
    if not native.any() or (c["role"] == "ssl" and native[CORE].mean() < .55):
        return None
    a = dict(eligible=eligible, native=native, edge=edge, area=area(win),
             sza=np.nan_to_num(now.sza), vza=np.nan_to_num(now.vza))
    bands = {"c07": now.data.c07, "c13": now.data.c13}
    with h5py.File(scan.coarse) as h:
        clock, _ = md.clocks(h, scan, win, 2, (8, 14))
        for ch in (8, 14):
            band = obs.read_band(h, ch, win.slices(2), raw_cache=raw)
            bad = ~np.isfinite(clock[:, 0])
            band.temperature[bad] = band.radiance[bad] = np.nan
            bands[f"c{ch:02d}"] = band
    for k, b in bands.items():
        a[k] = np.nan_to_num(b.temperature)
        a[k+"_radiance"] = np.nan_to_num(b.radiance)
        a[k+"_valid"] = np.isfinite(b.temperature) & np.isfinite(b.radiance)
        a[k+"_rail"] = b.rail & a[k+"_valid"]
    optical = reflectance(scan, win, raw) if day else np.full((4, *native.shape), np.nan, "f4")
    a.update(optical=np.nan_to_num(optical), optical_valid=np.isfinite(optical))
    if c["role"] == "ssl":
        limit = rule.Thresholds().day_abs if day else rule.Thresholds().night_abs
        hot = (a["c07"] >= limit) | a["c07_rail"]
        a["ssl_target"] = native & ~binary_dilation(hot, np.ones((5, 5)))
        if a["ssl_target"][CORE].mean() < .55:
            return None
    return now, a


def extract(selected, scenes, points, cases):
    """Process adjacent targets in scan order, sharing decoded full-disk DNs."""
    from concurrent.futures import ThreadPoolExecutor
    groups = defaultdict(list)
    for c in selected:
        if not permitted(c, cases) or c["role"] not in ("fit", "ssl"):
            raise ValueError("Unregistered training support")
        groups[datetime.fromisoformat(c["scan_utc"])].append(c)
    # fit and SSL use only the approved dates, including for neighboring reference clocks
    allowed = {t: scene for t, scene in scenes.items() if t.date().isoformat() in md.FIT}
    full = obs.Window(0, 0, obs.FULL_SIZE, obs.FULL_SIZE)
    raw = obs.RegionalDNCache(full, 1024**3)

    @cache
    def clock(stamp):
        return obs.read_line_midpoints(allowed[stamp][0], full)

    def process(c, t, current, prior, nearby, stamps):
        now, arrays = current
        win = obs.Window(**c["window"])
        arrays.update(short_history(now, prior))
        if c["role"] == "fit":
            adjacent = {s: clock(s)[win.slices()[0]] for s in stamps}
            arrays.update(labels(win, now, arrays["native"], nearby, adjacent))
        return arrays

    with ThreadPoolExecutor(max_workers=3) as pool:
        for i, (t, jobs) in enumerate(sorted(groups.items()), 1):
            if all(existing(FIT if c["role"] == "fit" else SSL, c) or
                   (DEST / "pending" / (c["name"] + ".skip.json")).exists() or
                   existing("pending/raw", c) for c in jobs):
                continue
            md.check_time(t, True)
            old = lag_times(t, allowed)
            active = {}
            for c in jobs:
                if existing(FIT if c["role"] == "fit" else SSL, c) or existing("pending/raw", c):
                    continue
                current = current_fields(c, allowed[t], raw)
                if current is None:
                    save_json(DEST / "pending" / (c["name"] + ".skip.json"), c)
                    continue
                active[c["name"]] = (c, current, {})
            for s in old:
                for c, _, prior in active.values():
                    prior[s] = features(allowed[s], obs.Window(**c["window"]), raw, current=False)
            adjacent = [s for s in (t - timedelta(minutes=15), t + timedelta(minutes=15)) if s in allowed]
            lo, hi = points.utc.searchsorted([t.timestamp()-450, t.timestamp()+1350], side="left")
            nearby = points.iloc[lo:hi]
            if any(c["role"] == "fit" for c, _, _ in active.values()):
                for stamp in adjacent:
                    clock(stamp)
            tasks = [(c, pool.submit(process, c, t, current, prior, nearby, adjacent)) for c, current, prior in active.values()]
            for c, task in tasks:
                publish("pending/raw", c, task.result(), {}, lags=[s.isoformat() for s in old])
            print("raw", i, "/", len(groups), t.isoformat(), len(active), flush=True)


def check_plan(selected, cases, points):
    if len({c["name"] for c in selected}) != len(selected):
        raise ValueError("Duplicate tile")
    for c in selected:
        t = datetime.fromisoformat(c["scan_utc"])
        md.check_time(t, True)
        if (c["role"] not in ("fit", "ssl") or c["phase"] not in ("day", "night")
                or t.strftime("%H%M") in ("0000", "2345")
                or c != make_case(t, c["core"]["row"], c["core"]["col"], c["phase"], c["role"])
                or not permitted(c, cases)):
            raise ValueError(f"Invalid plan: {c}")
    for date, rows in points.groupby("acq_date"):
        if date not in md.FIT:
            raise ValueError("Forbidden reference date")
        ssl = [c for c in selected if c["role"] == "ssl" and c["scan_utc"][:10] == date]
        if not ssl:
            continue
        centers = [(c["core"]["row"] + 63.5, c["core"]["col"] + 63.5) for c in ssl]
        if cKDTree(rows[["r", "c"]]).query_ball_point(centers, 95.5, p=np.inf, return_length=True).any():
            raise ValueError(f"SSL fire buffer overlap {date}")
    if {c["scan_utc"][:10] for c in selected} - set(points.acq_date):
        raise ValueError("Missing fire catalog")


def validate(c, a, day_count):
    w = obs.Window(**c["window"])
    shape = w.height, w.width
    expected = {"md_count": ("u1", shape)}
    for k in ("md_mean", "md_median", "md_robust_std"):
        expected[k] = "f4", (3, *shape)
    training = "native" in a
    if training:
        if c["role"] not in ("fit", "ssl") or shape != (160, 160):
            raise ValueError("Expected 128 x 128 plus halo")
        for k in ("eligible", "native", "edge"):
            expected[k] = "?", shape
        for k in ("sza", "vza", "area"):
            expected[k] = "f4", shape
        for k in ("c07", "c08", "c13", "c14"):
            dims = shape if k == "c07" else (80, 80)
            expected[k] = expected[k+"_radiance"] = "f4", dims
            expected[k+"_valid"] = expected[k+"_rail"] = "?", dims
        for k in ("optical", "lag_c07", "lag_c13", "lag_valid", "optical_valid"):
            expected[k] = ("?" if k.endswith("valid") else "f4"), (4, *shape)
        expected["temporal"] = "f4", (8, *shape)
        if c["role"] == "fit":
            expected["frp"], expected["y"] = ("f4", shape), ("i1", shape)
            for k in ("positive", "weak", "background", "isolated"):
                expected[k] = "?", shape
        else:
            expected["ssl_target"] = "?", shape
    if set(a) != set(expected):
        raise ValueError(f"Array key mismatch: {set(a) ^ set(expected)}")
    for key, (kind, dims) in expected.items():
        if a[key].shape != dims or a[key].dtype != np.dtype(kind) or not np.isfinite(a[key]).all():
            raise ValueError(f"Invalid {key} in {c['name']}")
    n = a["md_count"]
    if (n.max() > min(10, day_count) or (a["md_robust_std"] < 0).any()
            or any(a[k][:, n == 0].any() for k in ("md_mean", "md_median", "md_robust_std"))
            or not np.allclose(a["md_mean"][0] - a["md_mean"][1], a["md_mean"][2], atol=7e-5)):
        raise ValueError("Inconsistent multiday support")
    if not training:
        return
    native = a["native"]
    seen = a["temporal"][4:]
    if (not native.any() or (native & ~(a["eligible"] & rule.interior(shape, halo=16))).any()
            or (native & (~a["c07_valid"] | ~rule.parent_to_child(a["c13_valid"]) | (a["area"] <= 0))).any()
            or np.any((a["sza"][native] < 90) != (c["phase"] == "day"))
            or (c["phase"] == "night" and a["optical_valid"].any())
            or not np.isin(seen, (0, 1)).all() or (seen.astype(bool) & ~a["lag_valid"]).any()
            or a["temporal"][:4][seen == 0].any() or a["optical"][~a["optical_valid"]].any()
            or any(a[k][~a["lag_valid"]].any() for k in ("lag_c07", "lag_c13"))):
        raise ValueError(f"Inconsistent input masks: {c['name']}")
    if c["role"] == "fit":
        y = encode_y(native, a["background"], a["frp"])
        if (not np.array_equal(a["y"], y) or not np.array_equal(a["positive"], y > 0)
                or not np.array_equal(a["weak"], (y == 1) | (y == 2)) or (a["frp"] < 0).any()
                or (a["isolated"] & (y != 1)).any()):
            raise ValueError("Invalid supervised labels")
    elif (a["ssl_target"] & ~native).any() or a["ssl_target"][CORE].mean() < .55:
        raise ValueError("Insufficient clean support")


def assemble(selected):
    """Isolated centers are computed across all owned cores in each scan, including tile seams."""
    groups = defaultdict(list)
    skipped = []
    for c in selected:
        skip = DEST / "pending" / (c["name"] + ".skip.json")
        if skip.exists():
            if read(skip) != c:
                raise ValueError("Changed rejected case")
            skipped.append(c["name"])
        else:
            groups[c["scan_utc"]].append(c)
    for stamp, group in sorted(groups.items()):
        fit = [c for c in group if c["role"] == "fit"]
        targets = []
        for c in fit:
            p = FIT if existing(FIT, c) else "pending/raw"
            with np.load(DEST / p / (c["name"] + ".npz"), allow_pickle=False) as a:
                targets.append(a["y"])
        isolated = {c["name"]: mask for c, mask in zip(fit, isolated_fire.isolated(fit, targets), strict=True)}
        for c in group:
            name = c["name"]
            folder = FIT if c["role"] == "fit" else SSL
            if existing(folder, c):
                continue
            fields = {}
            for kind in ("pending", "pending/raw"):
                if not existing(kind, c):
                    raise ValueError(f"Missing {kind} data for {name}")
                path = DEST / kind / (name + ".npz")
                with np.load(path, allow_pickle=False) as a:
                    fields.update(dict(a))
            days = read(DEST / "pending" / (name + ".json"))["days"]
            lags = read(path.with_suffix(".json"))["lags"]
            if name in isolated:
                fields["isolated"] = isolated[name]
            validate(c, fields, len(days))
            publish(folder, c, fields, days, lags=lags)
    save_json(DEST / "rejected.json", dict(reason="No owned support or <55% usable SSL core", names=skipped))
    return skipped


def check_times(c, meta, scenes, training):
    t = datetime.fromisoformat(c["scan_utc"])
    md.check_time(t, training)
    if t not in scenes:
        raise ValueError("Missing paired target")
    expected = md.prior_days(t, scenes, training)
    if list(meta["days"]) != [s.isoformat() for s in expected]:
        raise ValueError("Prior-day receipt mismatch")
    for key, digest in meta["days"].items():
        s = datetime.fromisoformat(key)
        if s >= t or len(bytes.fromhex(digest)) != 32:
            raise ValueError("Invalid history receipt")
    if "lags" in meta and meta["lags"] != [s.isoformat() for s in lag_times(t, scenes)]:
        raise ValueError("Lag receipt mismatch")


def audit_folder(folder, cases, scenes):
    """Reopen every published array, verify its source calendar and count only owned cells."""
    path = DEST / folder
    keys = {c["name"] for c in cases}
    if any({p.stem for p in path.glob("*."+ext)} != keys for ext in ("npz", "json")):
        raise ValueError(f"Unexpected roster in {folder}")
    totals, groups, receipts = Counter(), defaultdict(Counter), []
    coords = set()
    for c in sorted(cases, key=lambda c: c["name"]):
        name = c["name"]
        data = path / (name+".npz")
        receipt = data.with_suffix(".json")
        meta = read(receipt)
        if (not existing(folder, c) or data.stat().st_size != meta["bytes"]
                or (folder != CACHE) != ("lags" in meta)):
            raise ValueError(f"Invalid receipt: {name}")
        check_times(c, meta, scenes, c["role"] in ("fit", "ssl"))
        with np.load(data, allow_pickle=False) as source:
            a = dict(source)
        if (folder == CACHE) != ("native" not in a):
            raise ValueError("Unexpected sidecar schema")
        validate(c, a, len(meta["days"]))
        n = a["md_count"]
        stats = Counter(windows=1, bytes=meta["bytes"], slots=len(meta["days"]))
        coords.add((c["window"]["row"], c["window"]["col"]))
        if folder == CACHE:
            support = n[CORE] if "core" in c else n
            group = c["role"] + "_" + c["scan_utc"][:4]
        else:
            group = c["phase"]
            native = a["native"]
            support = n[native]
            poor = (a["temporal"][4:].sum(0) < 2) & native
            stats.update(edge=int(a["edge"][native].sum()), short_lt2=int(poor.sum()),
                         short_lt2_md1=int((poor & (n > 0)).sum()), high_vza=int((a["vza"][native] >= 45).sum()))
            if folder == FIT:
                y = a["y"]
                bg = a["background"]
                stats.update(positive=int((y > 0).sum()), faint=int((y == 1).sum()), weak=int(a["weak"].sum()),
                             strong=int((y == 3).sum()), isolated=int(a["isolated"].sum()), background=int(bg.sum()),
                             unknown=int((y == -1).sum()), backgrounds_only=int(not (y > 0).any()),
                             bg_edge=int((bg & a["edge"]).sum()), bg_short_lt2=int((bg & poor).sum()))
            else:
                stats.update(ssl_target=int(a["ssl_target"].sum()))
        stats.update(cells=int(support.size), clear_days=int(support.sum()), md1=int((support >= 1).sum()),
                     md3=int((support >= 3).sum()), windows_md1=int(support.any()))
        groups[group].update(stats)
        totals.update(stats)
        receipts.append(dict(name=name, role=c["role"], phase=c["phase"], scan_utc=c["scan_utc"],
                             sha256=meta["sha256"], receipt_sha256=sha256(receipt), **stats))
    save_json(DEST / (folder + ".json"), receipts)
    return dict(total=totals, groups=dict(groups), locations=len(coords),
                phases=dict(Counter(c["phase"] for c in cases)),
                dates=dict(Counter(c["scan_utc"][:10] for c in cases)))


def raw_check(cases, scenes):
    from module1.temporal_inference import multiday_background
    results = []
    for role in ("fit", "spatial", "native2026"):
        c = next(c for c in cases if c["role"] == role and
                 (role != "fit" or c["scan_utc"][:10] == "2024-04-26"))
        scene = scenes[datetime.fromisoformat(c["scan_utc"])][0]
        a, days = multiday_background(scene, obs.Window(**c["window"]), scenes)
        file = DEST / CACHE / (c["name"] + ".npz")
        with np.load(file, allow_pickle=False) as z:
            for k, arr in a.items():
                np.testing.assert_array_equal(arr, z[k])
        if days != read(file.with_suffix(".json"))["days"]:
            raise ValueError("Inference and cached sources disagree")
        results.append(dict(name=c["name"], prior_days=len(days), cells=int((a["md_count"] > 0).sum())))
    return results


def verify(cases, selected, scenes):
    skipped = set(read(DEST / "rejected.json")["names"])
    if not skipped.issubset({c["name"] for c in selected}):
        raise ValueError("Unexpected rejection")
    folders = {CACHE: cases, FIT: [], SSL: []}
    for c in selected:
        if c["name"] not in skipped:
            folders[FIT if c["role"] == "fit" else SSL].append(c)
    summary = {}
    for folder, rows in folders.items():
        summary[folder] = audit_folder(folder, rows, scenes)
        print(folder, summary[folder]["total"], flush=True)
    # Recompute ownership across tile boundaries after all files have been reopened.
    answers = []
    for c in folders[FIT]:
        with np.load(DEST / FIT / (c["name"] + ".npz"), allow_pickle=False) as a:
            answers.append((a["y"], a["isolated"]))
    recomputed = isolated_fire.isolated(folders[FIT], [y for y, _ in answers])
    for result, (_, truth) in zip(recomputed, answers, strict=True):
        np.testing.assert_array_equal(result, truth)
    if (summary[FIT]["total"]["windows"] < 200 or summary[SSL]["total"]["windows"] < 300
            or summary[FIT]["total"]["isolated"] < 1000):
        raise ValueError("Insufficient Stage 1 coverage")
    raw = raw_check(cases, scenes)
    manifests = ["archive", "catalog", "lag_audit", "plan", "rejected", CACHE, FIT, SSL]
    code = [Path(__file__), Path(md.__file__), Path(coverage_data.__file__), Path(isolated_fire.__file__),
            Path(obs.__file__), Path(rule.__file__), Path(reference.__file__)]
    code.extend(ROOT / "src" / f for f in (
        "module1/temporal_inference.py", "module1/inland.py", "module1/supervised.py",
        "module1/negative_support.py", "module2/daylight_channels.py", "module2/seasonal_benchmark.py",
        "module3/fhs_context.py", "module3/perturbation_history.py"))
    catalog_counts = {}
    for name, record in read(DEST / "catalog.json").items():
        sensor = name.split("_2024_")[0] if "_2024_" in name else name
        catalog_counts.setdefault(sensor, Counter()).update(rows=sum(record["daily"].values()),
            on_disk=record["disk"], primary=record["nominal_high_vegetation"])
    report = dict(stage=1, root=str(DEST), git=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                  text=True).strip(), sources={p.name: sha256(p) for p in code},
                  inputs={p.name: sha256(p) for p in (SPLIT, EXTRA, HOLDOUT, LAND, COUNTRIES)},
                  indexes={f+".json": sha256(DEST / (f+".json")) for f in manifests},
                  fit_dates=sorted(md.FIT), rejected=len(skipped), corpora=summary, catalog=catalog_counts,
                  archive=read(DEST/"archive.json")["summary"], spatial_night=read(DEST/"lag_audit.json")["totals"],
                  inference_replay=raw, verification="All NPZ hashes, masks, shapes, dtypes, dates, spatial buffers, "
                  "known-fire exclusion, isolated labels and history receipts checked",
                  schema=dict(storage="NPZ, direct dense temperature/geometry/multiday members, other arrays DEFLATE",
                              thermal="C07 160x160, C08/C13/C14 80x80, K and L1 calibrated radiance, valid/rail masks",
                              optical="C02/C03/C04/C06 reflectance, night masked", area="m2", vza_sza="degrees",
                              temporal="15/30/45/60 min prior local contrast /8 clipped +/-12 then 4 validity planes",
                              lag="lag_c07/lag_c13 K on 2km grid with lag_valid, independent of ring support",
                              multiday=md.POLICY, order=md.BANDS, statistics="mean/median/1.4826 MAD (K), "
                              "shared valid day count, masked zeros, C07 <=340K, no labels",
                              days_sha256="ordered FY-only masked C07 and expanded C13 float32 K planes per source",
                              isolated="Faint center alone among <10 MW owned references within Chebyshev 2, same scan/phase",
                              labels="MW per native cell, same platform-minute, nominal/high type 0. "
                              "-2 outside, -1 unresolved, 0 catalog background, 1 (0,3), 2 [3,10), 3 >=10",
                              spatial="Full halo + 16 cells against all non-fit registered roles",
                              ssl="No VIIRS/MODIS reports in halo + 16 cells on target UTC date. Train only on "
                              "ssl_target. Catalog absence does not prove absence of fire.",
                              support="Registered 2024 core or full 2026 rectangle, new corpora native cells"))
    file = DEST / "manifest.json"
    save_json(file, report)
    save_json(COVERAGE / "subpixel_bg/stage1_summary.json", dict(stage=1, manifest=str(file), sha256=sha256(file),
              totals={k: v["total"] for k, v in summary.items()}, spatial_night=report["spatial_night"]))
    return report


def discard_checkpoints(selected):
    """Remove only this build's intermediate files after final verification."""
    pending = DEST / "pending"
    if not pending.exists():
        return
    for c in selected:
        name = c["name"]
        for folder in (pending, pending / "raw"):
            if not folder.resolve().is_relative_to(DEST.resolve()):
                raise ValueError("Unexpected checkpoint directory")
            receipt = folder / (name+".json")
            if receipt.exists():
                if read(receipt)["case"] != c:
                    raise ValueError(f"Unrecognized checkpoint: {name}")
                receipt.with_suffix(".npz").unlink(missing_ok=True)
                receipt.unlink()
        skip = pending / (name+".skip.json")
        if skip.exists() and read(skip) == c:
            skip.unlink()
    for folder in (pending / "raw", pending):
        if folder.exists() and not any(folder.iterdir()):
            folder.rmdir()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--part", choices=("all", "sidecars", "history", "extract", "assemble", "verify"), default="all")
    part = cli.parse_args().part
    scenes, files = md.index()
    cases = registered()
    inventory(scenes, files)
    if part in ("sidecars", "all"):
        sidecars(cases, scenes)
        lag_audit(cases, scenes)
        if part == "sidecars":
            return
    points = catalog()
    selected = plan(points, scenes, cases)
    check_plan(selected, cases, points)
    complete = (DEST / "rejected.json").exists()
    if part != "verify" and not complete:
        if part in ("history", "all"):
            training_history(selected, scenes, cases)
        if part in ("extract", "all"):
            extract(selected, scenes, points, cases)
        if part in ("history", "extract"):
            return
        assemble(selected)
    verify(cases, selected, scenes)
    if part != "verify":
        discard_checkpoints(selected)
    print("Verified", DEST / "manifest.json", flush=True)


if __name__ == "__main__":
    main()
