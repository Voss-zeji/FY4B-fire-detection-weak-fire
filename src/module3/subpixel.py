"""Test daytime subpixel positioning with every native alert and matching pair fixed."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path

import numpy as np
from pyproj import Geod, Transformer
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching

from module1.compare import one_cell_hits
from module1.daylight_calibration import codes
from module1.native_validation import save
from module1.observations import FULL_SIZE
from module1.reference import GEOS_HEIGHT, NOMINAL_GRID_STEP_RAD, nominal_geos_crs, project_grid
from module1.rule import parent_to_child
from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import position, report, task_replay


LIMIT = .35
RIDGE = 1.
SOURCES = {"parent": "parent", "cubic": "projected_cubic", "frozen": "projected_frozen",
           "radiometric": "radiometric", "task": "task"}
ARMS = ("center", "c07", *SOURCES, "task_weights_frozen")
BASELINES = ("center", "c07", "cubic", "frozen", "task_weights_frozen")
GEOD = Geod(ellps="WGS84")


def _gradient(temperature, rows, cols, scale):
    valid = (rows > 0) & (rows < temperature.shape[0]-1) & (cols > 0) & (cols < temperature.shape[1]-1)
    rr, cc = rows[valid], cols[valid]
    pairs = np.column_stack((temperature[rr+1, cc], temperature[rr-1, cc],
                             temperature[rr, cc+1], temperature[rr, cc-1]))
    good = np.isfinite(pairs).all(1)
    valid[valid] = good
    out = np.full((len(rows), 2), np.nan)
    out[valid] = np.tanh((pairs[good, ::2] - pairs[good, 1::2]) / scale)
    return out


def _predict(x, weights):
    valid = np.isfinite(x).all((1, 2))
    result = np.zeros(x.shape[:2])
    result[valid] = np.clip(x[valid] @ weights, -LIMIT, LIMIT)
    return result


def offsets(temperature, c13, rows, cols, weights):
    """Return (row, col) offsets for local 2 km positions. Use None for C07-only."""
    rows, cols = np.asarray(rows, dtype=int), np.asarray(cols, dtype=int)
    x = [_gradient(temperature, rows, cols, 3.)]
    if c13 is not None:
        if c13.shape != temperature.shape:
            c13 = parent_to_child(c13)
        x.append(_gradient(c13, rows, cols, 1.5))
    return _predict(np.stack(x, axis=-1), weights)


@cache
def _inverse():
    return Transformer.from_crs(nominal_geos_crs("1050"), 4326, always_xy=True)


def coordinates(rows, cols, displacement, native=None):
    """Return latitude and longitude arrays. Pass native (lat, lon) to retain its exact grid centers."""
    off = np.asarray(displacement)
    if native is not None:
        lat0, lon0 = map(np.asarray, native)
        rows, cols = project_grid(lon0, lat0, "1050")
    center = (FULL_SIZE-1)/2
    step = GEOS_HEIGHT * NOMINAL_GRID_STEP_RAD
    lon, lat = _inverse().transform((np.asarray(cols)+off[..., 1]-center)*step,
                                    (center-np.asarray(rows)-off[..., 0])*step)
    if native is not None:
        keep = (off == 0).all(axis=-1)
        lat, lon = np.where(keep, lat0, lat), np.where(keep, lon0, lon)
    return lat, lon


def _features(a, temps, r, c):
    g07 = _gradient(a["temperature"], r, c, 3.)
    planes = dict(temps, parent=parent_to_child(a["c13_temperature"]))
    g13 = {method: _gradient(planes[source], r, c, 1.5) for method, source in SOURCES.items()}
    shared = np.logical_and.reduce([np.isfinite(v).all(1) for v in g13.values()])
    return dict(c07=g07[..., None], **{
        method: np.stack((g07, np.where(shared[:, None], values, np.nan)), axis=-1)
        for method, values in g13.items()})


def _fit(x, y):
    # Share coefficients across axes and forbid the intercept, preserving reflections and rotations.
    keep = np.isfinite(x).all((1, 2))
    matrix = x[keep].reshape(-1, x.shape[-1])
    return np.linalg.solve(matrix.T @ matrix + RIDGE*np.eye(x.shape[-1]), matrix.T @ y[keep].ravel()).tolist()


def _distance(ref, found):
    return np.asarray(GEOD.inv(ref[:, 1], ref[:, 0], found[:, 1], found[:, 0])[2])/1000


def _pairs(truth, alerts):
    edges = []
    for alarm in sorted(alerts):
        r, c = divmod(alarm, FULL_SIZE)
        for y in range(max(0, r-1), min(FULL_SIZE, r+2)):
            for x in range(max(0, c-1), min(FULL_SIZE, c+2)):
                cell = y*FULL_SIZE+x
                if cell in truth:
                    edges.append((cell, alarm))
    if not edges:
        return {}
    rr, aa = (sorted(set(x)) for x in zip(*edges, strict=True))
    ri, ai = ({cell:i for i,cell in enumerate(seq)} for seq in (rr, aa))
    costs = 1 + _distance(np.array([truth[r][:2] for r, _ in edges]), np.array([alerts[a] for _, a in edges]))
    n, m = len(rr), len(aa)
    graph = coo_matrix((np.r_[costs, np.full(n, (min(n, m)+1)*costs.max())],
        ([ri[r] for r, _ in edges]+list(range(n)), [ai[a] for _, a in edges]+list(range(m, m+n)))),
        shape=(n, m+n)).tocsr()
    rows, cols = min_weight_full_bipartite_matching(graph)
    return {rr[r]: aa[c] for r,c in zip(rows, cols, strict=True) if c < m}


def _pieces(c, a, keys):
    rr, cc = divmod(np.asarray(keys, dtype=np.int64), FULL_SIZE)
    r, col = rr-c["window"]["row"], cc-c["window"]["col"]
    return rr, cc, r, col, (a["lat"][r, col], a["lon"][r, col])


def _locations(x, weights, rr, cc, native):
    points = {"center":np.column_stack(native)}
    for method, features in x.items():
        points[method] = np.column_stack(coordinates(rr, cc, _predict(features, weights[method]), native))
    points["task_weights_frozen"] = np.column_stack(coordinates(
        rr, cc, _predict(x["frozen"], weights["task"]), native))
    return points


def _quantile(x):
    return np.quantile(x, [.025, .975]).tolist()


def _summaries(blocks):
    rows = []
    for subset, col in (("all", None), ("single_300s", 0), ("boundary", 1)):
        selected = [(day, flags, values) for day, flags, values in blocks if col is None or flags[col]]
        if not selected:
            continue
        days, _, distances = zip(*selected, strict=True)
        dates, index = np.unique(days, return_inverse=True)
        values = np.asarray(distances)
        boot = report.weights(len(dates))
        counts = boot[:, index]
        for i, method in enumerate(ARMS):
            for baseline in (base for base in BASELINES if ARMS.index(base) < i or
                             (method == "task" and base == "task_weights_frozen")):
                j = ARMS.index(baseline)
                diff = values[:, i]-values[:, j]
                # Sub-micrometre numerical ties have no practical spatial effect.
                closer, farther = int((diff < -1e-9).sum()), int((diff > 1e-9).sum())
                rows.append(dict(subset=subset, method=method, baseline=baseline, n=len(diff), dates=len(dates),
                    median_km=float(np.median(values[:, i])), p90_km=float(np.quantile(values[:, i], .90)),
                    baseline_median_km=float(np.median(values[:, j])),
                    baseline_p90_km=float(np.quantile(values[:, j], .90)),
                    paired_mean_km=float(diff.mean()), paired_median_km=float(np.median(diff)),
                    paired_mean_ci95_km=_quantile((counts @ diff) / counts.sum(axis=1)),
                    paired_median_ci95_km=_quantile(report.median_draws(diff, index, boot)),
                    closer=closer, farther=farther, tied=len(diff)-closer-farther))
        rows.append(dict(subset=subset, method="center", n=len(values), dates=len(dates),
                         median_km=float(np.median(values[:, 0])), p90_km=float(np.quantile(values[:, 0], .90))))
    return rows


def _paths(root):
    return root.parent/"module3", root.parent/"module3/data"


def _sources(root):
    _, data = _paths(root)
    return {p.name:sha256(p) for p in (Path(__file__), data/"seasonal_positions.json", data/"c13/season.json")}


def freeze(root, refs):
    dest, data = _paths(root)
    path = dest/"subpixel_lock.json"
    if path.exists():
        raise FileExistsError(path)
    truth = read(data/"seasonal_positions.json")["panels"]["season_day"]
    sets = defaultdict(list)
    cores = Counter()
    for c, a, _, temps in task_replay.cases(root, refs, "season"):
        if c["key"] != "season_day":
            continue
        stage, stamp = c["stage"], c["scan_utc"]
        cores[stage] += 1
        cells = codes(a["native"] & a["positive"], c["window"])
        if not cells:
            continue
        points = np.array([truth[stamp][str(cell)] for cell in cells])
        rr, cc, r, col, native = _pieces(c, a, cells)
        y = np.column_stack(project_grid(points[:, 1], points[:, 0], "1050"))
        origin = np.column_stack(project_grid(native[1], native[0], "1050"))
        sets[stage].append((stamp, points, rr, cc, native, _features(a, temps, r, col), y-origin))
    if cores != dict(train=24, calibration=8, development=8) or {
            k:sum(len(p[1]) for p in v) for k,v in sets.items()} != dict(train=410, calibration=228, development=128):
        raise ValueError("Changed seasonal split")
    train = sets["train"]
    target = np.concatenate([p[-1] for p in train])
    matrices = {k:np.concatenate([p[-2][k] for p in train]) for k in train[0][-2]}
    weights = {k:_fit(x, target) for k, x in matrices.items()}
    checks = {}
    for stage in ("calibration", "development"):
        records = []
        for stamp, points, rr, cc, native, x, _ in sets[stage]:
            found = _locations(x, weights, rr, cc, native)
            values = np.column_stack([_distance(points[:, :2], found[k]) for k in ARMS])
            records.extend(zip([stamp[:10]]*len(points), points[:, 2:].astype(bool), values, strict=True))
        checks[stage] = _summaries(records)
    lock = dict(sources=_sources(root), weights=weights, training_cores=24, training_cells=410,
                training_usable={k:int(np.isfinite(x).all((1,2)).sum()) for k,x in matrices.items()},
                C13_sources=SOURCES, max_abs_offset=LIMIT, ridge=RIDGE, seasonal_checks=checks,
                design="Fixed same-cell seasonal targets and no-intercept shared-axis ridge. Judge March only after locking. "
                       "All C13 comparisons use common bilateral finite support. Task weights swap to projected frozen C13.")
    save(path, lock)
    print("Locked", path, sha256(path), flush=True)


def evaluate(root, refs):
    dest, data = _paths(root)
    path = dest/"subpixel_lock.json"
    out = dest/"subpixel.json"
    if out.exists():
        raise FileExistsError(out)
    lock = read(path)
    if lock["sources"] != _sources(root) or lock["C13_sources"] != SOURCES:
        raise ValueError("Changed subpixel model or seasonal inputs")
    weights = lock["weights"]
    scan_file, ref_file = data/"scans.json", data/"positions.json"
    scans = read(scan_file)["panels"]
    refs_by_panel = read(ref_file)["panels"]
    records = defaultdict(list)
    counts, verified = Counter(), Counter()
    alerts = defaultdict(dict)
    for panel in position.PANELS:
        for budget in ("released", "fhs"):
            for stamp, row in scans[panel][budget].items():
                alarms = row["methods"]["native"]["alarms"]
                if len(set(alarms)) != len(alarms) or len(alarms) != row["methods"][budget]["counts"]["alerts"]:
                    raise ValueError("Published native alert budgets changed")
                alerts[panel, stamp][budget] = set(alarms)
    located = defaultdict(dict)
    for c, a, _, temps in task_replay.cases(root, refs, "march"):
        panel, stamp = c["key"], c["scan_utc"]
        if panel not in position.PANELS:
            continue
        counts[panel] += 1
        key = panel, stamp
        ids = sorted(set.union(*alerts[key].values()) & set(codes(a["native"], c["window"])))
        if not ids:
            continue
        rr, cc, r, col, native = _pieces(c, a, ids)
        points = _locations(_features(a, temps, r, col), weights, rr, cc, native)
        if located[key].keys() & set(ids):
            raise ValueError("Duplicate native alert")
        located[key].update(zip(ids, np.stack([points[m] for m in ARMS], axis=1), strict=True))
    if counts != dict.fromkeys(position.PANELS, 80):
        raise ValueError("Expected 160 registered March day cores")
    for (panel, stamp), workloads in sorted(alerts.items()):
        for budget, ids in workloads.items():
            entry = scans[panel][budget][stamp]
            native = entry["methods"]["native"]
            truth = {code:refs_by_panel[panel][stamp][str(code)] for code in entry["positive"]}
            centers = {code:tuple(located[panel, stamp][code][0]) for code in ids}
            old = {int(k):v for k,v in native["km"].items()}
            computed = position.match(truth, centers)
            pairs = _pairs(truth, centers)
            hits = one_cell_hits(np.column_stack(divmod(np.array(list(truth),dtype=int), FULL_SIZE)),
                                 np.column_stack(divmod(np.array(sorted(ids),dtype=int), FULL_SIZE)))
            if (len(pairs) != hits or len(pairs) != native["counts"]["one_cell"]
                    or computed.keys() != pairs.keys() or old.keys() != computed.keys()
                    or any(not np.isclose(v, old[k], atol=1e-9, rtol=0) for k,v in computed.items())):
                raise ValueError(f"Published native matching changed at {panel} {budget} {stamp}")
            verified[panel,budget] += len(pairs)
            if not pairs:
                continue
            refs_matched = np.array([truth[ref] for ref in pairs])
            pos = np.stack([located[panel, stamp][alarm] for alarm in pairs.values()])
            values = np.column_stack([_distance(refs_matched[:, :2], pos[:, i, :]) for i in range(len(ARMS))])
            if not np.allclose(values[:, 0], [old[k] for k in pairs], rtol=0, atol=1e-9):
                raise ValueError("Fixed pairs fail to reproduce the frozen WGS84 distances")
            records[panel,budget].extend(zip([stamp[:10]]*len(pairs),
                refs_matched[:, 2:].astype(bool), values, strict=True))
    result = dict(independent=False, lock_sha256=sha256(path), cores=dict(counts),
                  upstream={p.name:sha256(p) for p in (scan_file, ref_file, data/"c13/march.json")},
                  matched_pairs=dict((f"{p}/{b}", n) for (p,b),n in verified.items()),
                  bootstrap=dict(unit="UTC date", draws=report.BOOTSTRAP_DRAWS, seed=0),
                  arms=ARMS, rows=[dict(panel=p, workload=b, **row)
                                 for (p,b), values in records.items() for row in _summaries(values)])
    save(out, result)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "evaluate"))
    for k in ("root", "refs"):
        parser.add_argument("--"+k, type=Path, required=True)
    args = parser.parse_args()
    (freeze if args.stage == "freeze" else evaluate)(args.root, args.refs)
