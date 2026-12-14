"""Post-calibration sensitivity analyses for the native daylight and night operating points."""

import csv
import json
from pathlib import Path

import numpy as np

from .viirs_clear_support import sha256


def release_night_rows(root):
    policy = json.loads((root / "low_background.json").read_bytes())
    file = root / "transfer_thresholds.csv"
    if (sha256(file) != policy["sensitivity_sha256"]
            or sha256(root / "detector_lock.json") != policy["primary_profile_sha256"]):
        raise ValueError("Night sensitivity table or parent profile changed")
    rows = {}
    with file.open(encoding="utf8") as stream:
        for r in csv.DictReader(stream):
            if int(r["calibration_ppm"]) != policy["selected"]["ppm"]:
                continue
            key = r["sensor"], r["group"]
            if key in rows or float(r["cutoff"]) != policy["selected"]["cutoff"]:
                raise ValueError("Ambiguous or changed operating point")
            rows[key] = r
    return rows, policy["primary_profile_sha256"]


def check_native_core(record, meta, target, digest):
    """Reconcile the registered identity, published metadata and actual cell lists."""
    c = record["case"]
    if (record["plan"] != digest or meta.get("stage") != "retrospective"
            or any(c[k] != v for k, v in target.items())
            or any(c[k] != v for k, v in meta.items() if k != "stage")):
        raise ValueError("Changed operating-panel core")
    if c["status"] == "joint_zero" and c["quality"]["zero_dn_window"]:
        return
    if c["status"] != "scored":
        raise ValueError("Unaccounted operating-panel status")
    domain = c["native"]
    positive = set(domain["positives"])
    for name in ("optical", "baseline"):
        hits = set(domain["alarms"][name])
        m = domain["methods"][name]
        if (len(positive) != len(domain["positives"]) or len(positive) != m["reference"]
                or len(hits) != len(domain["alarms"][name]) or len(hits) != m["alerts"]
                or len(positive & hits) != m["exact"]):
            raise ValueError("Repeated cells or inconsistent operating-panel counts")


def paired_dates(records):
    """Rows contain reference, release/physical exact and release/physical one-cell counts by UTC date."""
    days = sorted(records)
    values = np.asarray([records[d] for d in days], dtype=np.int64)
    total = values.sum(0)
    if not days or not total[0]:
        return dict(dates=days, status="no_reference")
    result = dict(dates=days, reference=int(total[0]), exact=int(total[1]), physical_exact=int(total[2]),
                  one_cell=int(total[3]), physical_one_cell=int(total[4]))
    if len(days) < 2:
        return dict(result, status="single_date")
    weights = np.random.default_rng(0).multinomial(len(days), np.full(len(days), 1/len(days)), size=2000)
    draws = weights @ values
    draws = draws[draws[:, 0] > 0]
    result["supported_draws"] = len(draws)
    for key, i in (("exact", 1), ("one_cell", 3)):
        delta = 100 * (draws[:, i] - draws[:, i+1]) / draws[:, 0]
        result[key + "_difference_pp_95"] = np.quantile(delta, [.025, .975]).tolist()
    leave = {}
    for date, counts in zip(days, total-values, strict=True):
        n, a, b, near, prior = map(int, counts)
        leave[date] = dict(reference=n, exact=a, physical_exact=b, one_cell=near, physical_one_cell=prior,
                           relative_gain=(a-b)/b if b else None)
    return dict(result, leave_out=leave)


def thermal_bins(contrast, reference, threshold):
    """Neighbor support is a signal diagnostic, not a one-to-one hit."""
    from scipy.ndimage import maximum_filter, minimum_filter

    strong = np.isfinite(contrast) & (contrast >= threshold)
    near = maximum_filter(strong, size=3, mode="constant")
    full = minimum_filter(np.isfinite(contrast), size=3, mode="constant")
    known = np.isfinite(contrast) & reference
    return dict(same=int((reference & strong).sum()), neighbor_only=int((known & ~strong & near).sum()),
                below_complete=int((known & ~near & full).sum()), below_partial=int((known & ~near & ~full).sum()),
                missing_center_with_peak=int((reference & ~known & near).sum()),
                missing_center_no_peak=int((reference & ~known & ~near).sum()))


def thermal_support(args):
    """One-band evidence at every eligible reference, including all zero-budget windows."""
    from collections import Counter, defaultdict
    import h5py
    from scipy.ndimage import binary_dilation
    from .__main__ import combine
    from .observations import FULL_SIZE, Window, clm_scan_key, read_band, read_line_midpoints
    from .rule import space_background
    from module2 import ranking_replay as replay, regional_samples, seasonal_benchmark as season

    dest = args.root / "native"
    args.inventory = args.refs / "march_transfer_inventory.json"
    if sha256(args.inventory) != replay.read(args.refs / "march_transfer_windows.json")["sources"]["day"]["inventory"]:
        raise ValueError("Unrelated archive")
    _, _, scans, masks, _ = season.frozen_archive(args)
    by_stamp = {s.start.isoformat(): s for s in scans}
    paired = replay.read(dest / "paired.json")
    cutoff = replay.read(args.root / "night_consensus/low_background.json")["selected"]["cutoff"]
    if sha256(args.root / "night_consensus/low_background.json") != paired["release"]["night"]:
        raise ValueError("Changed night threshold")
    with (dest / "review.csv").open(encoding="utf8") as stream:
        published = {r["sensor"]+"_"+r["phase"]: r for r in csv.DictReader(stream) if r["group"] == "all"}
    results = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))
    for key, c, _, _ in replay.checkpoints(args.root):
        ref = set(c["native"]["positives"])
        if not ref:
            continue
        scan, win = by_stamp[c["scan_utc"]], Window(**c["window"])
        clm = masks[clm_scan_key(scan)]
        if scan.fine.name != c["fine"] or sha256(clm) != c["clm_sha256"]:
            raise ValueError("Unpaired scan")
        with h5py.File(scan.fine) as source:
            band = read_band(source, 7, win.slices())
        clear = regional_samples.clouds(clm, win)[2]
        usable = clear & np.isfinite(band.temperature) & np.isfinite(read_line_midpoints(scan, win)[:, None])
        def grid(indices):
            rows, cols = divmod(np.array(list(indices), dtype=np.int64), FULL_SIZE)
            y, x = rows-win.row, cols-win.col
            if np.any((y < 1) | (x < 1) | (y >= win.height-1) | (x >= win.width-1)):
                raise ValueError("Reference outside native core")
            mask = np.zeros_like(usable)
            mask[y, x] = True
            return mask
        truth = grid(ref)
        if (truth & ~usable).any():
            raise ValueError("Previously eligible center lacks a valid C07 measurement")
        targets = binary_dilation(truth, structure=np.ones((3, 3), bool)) & usable
        base = space_background(band.temperature, usable & ~band.rail, targets)[0]
        contrast = band.temperature - base
        alarms = c["native"]["alarms"]
        if c["phase"] == "day":
            current = combine(set(alarms["baseline"]), set(alarms["optical"]))
        else:
            current = {v["row_2km"]*FULL_SIZE+v["col_2km"] for v in c["candidates"] if v["score"] > cutoff}
        fhs = set(c["common"]["alarms"]["fhs"])
        for group, cells in (("all", ref), ("hit", ref & current), ("miss", ref-current),
                             ("miss_" + c["region"], ref-current), ("miss_hit_by_fhs", (ref-current) & fhs)):
            mask = grid(cells)
            for t in (1, 2, 4, 6):
                results[key][group][str(t)].update(thermal_bins(contrast, mask, t))
    for key, row in published.items():
        for group, field in (("all", "reference"), ("hit", "exact")):
            if sum(results[key][group]["2"].values()) != int(row[field]):
                raise ValueError("Native detection or reference counts differ")
    return dict(panels=results, independent=False, source=sha256(Path(__file__)),
                pairs=sha256(dest / "paired.json"), review=sha256(dest / "review.csv"),
                definition="C07 K above median clear valid neighbor, 11x11 then 15x15 excluding central 3x3. "
                "At least 16 non-rail samples. Diagnostic ring uses CLM and C07 only. Thresholds in kelvins. "
                "Below means no observed excess at center or adjacent cells. Partial means <9 valid contrasts. "
                "Missing center background kept apart with and without an observed neighboring peak. "
                "These are not verified physical absence, sensitivity or localization errors.")


def recall_limits(case):
    """Partition reference attrition and perfect-ranking limits at a per-core budget."""
    observed = case["counts"]
    common = case["common"]["methods"]["fhs"]
    p, k = common["reference"], common["alerts"]
    if not (0 <= p <= observed["positive"] <= observed["catalog"] - case["catalog_cloud"] and
            0 <= common["exact"] <= min(k, p) <= common["eligible"] and k <= common["eligible"]):
        raise ValueError("Inconsistent native and official reference support")
    return dict(catalog=observed["catalog"], native=observed["positive"], common=p,
                cloud=case["catalog_cloud"], other_screening=observed["catalog"] - observed["positive"]
                - case["catalog_cloud"], outside_fhs=observed["positive"]-p, zero_budget=p if not k else 0,
                unused_on_empty=k if not p else 0, ceiling=min(p, k), lost_to_budget=max(0, p-k))


def ranking_case(c, a, maps, names):
    """Zero-budget cores contribute all denominators and no candidate decisions."""
    from .daylight_calibration import codes
    from module2 import paired_metrics

    old = c["common"]
    methods = {"fhs": old["methods"]["fhs"]}
    alarms = {"fhs": old["alarms"]["fhs"]}
    k = len(alarms["fhs"])
    if k != methods["fhs"]["alerts"] or len(old["positives"]) != methods["fhs"]["reference"]:
        raise ValueError("Incorrect official count")
    if k:
        if set(names) != set(maps):
            raise ValueError("Missing or extra score map")
        flags = {}
        for key, score in maps.items():
            flag = paired_metrics.equal_alerts(score, a["fhs"], a["common"])
            if flag is None or int(flag.sum()) != k:
                raise ValueError("Insufficient ranking support")
            flags[key] = flag
            alarms[key] = codes(flag, c["window"])
        methods.update(paired_metrics.measure(flags, a, a["common"]))
    else:
        methods.update({name: dict(methods["fhs"]) for name in names})
        alarms.update({name: [] for name in names})
    return dict(scan_utc=c["scan_utc"], phase=c["phase"], region=c["region"], control=c["control"],
                common=dict(methods=methods, alarms=alarms, positives=old["positives"]))


def rank_comparison(cases, selected):
    from module2 import night_benchmark, paired_metrics

    records = night_benchmark.combine(cases, "common")
    report = paired_metrics.summarize(records, candidate=selected, baseline="fhs")
    report.pop("promotion")
    methods = report["methods"]
    if len({row["alerts"] for row in methods.values()}) != 1:
        raise ValueError("Unequal pooled budget")
    report["paired_differences"] = {"fhs": report["paired_differences"]["fhs"]}
    report["selected"] = selected
    report["dates"] = {}
    for scan in records:
        date = scan["scan_utc"][:10]
        counts = report["dates"].setdefault(date, {})
        for name, row in scan["methods"].items():
            subtotal = counts.setdefault(name, [0, 0, 0, 0])
            for i, metric in enumerate(("alerts", "exact", "one_cell", "background_alerts")):
                subtotal[i] += row[metric]
    return report


def night_allocation(cases):
    """Sensitivity only. Keep the alarm total fixed and change where the budget can be spent."""
    from collections import Counter, defaultdict
    from .observations import FULL_SIZE

    report = {}
    for policy in ("scan", "date", "period"):
        budgets, candidates = Counter(), defaultdict(list)
        for c in cases:
            stamp = c["scan_utc"]
            group = {"scan": stamp, "date": stamp[:10], "period": "pooled"}[policy]
            common = c["common"]
            budgets[group] += len(common["alarms"]["fhs"])
            recorded = set(common["alarms"]["candidate"])
            points = set(common["positives"])
            found = set()
            for alarm in c["candidates"]:
                cell = alarm["row_2km"]*FULL_SIZE + alarm["col_2km"]
                if cell in recorded:
                    found.add(cell)
                    candidates[group].append((-float(alarm["score"]), stamp, cell, cell in points))
            if found != recorded:
                raise ValueError("Missing earlier night predictions")
        selected = []
        for key, budget in budgets.items():
            options = sorted(candidates[key], key=lambda v: v[:3])
            if len(options) < budget or len({v[1:3] for v in options}) != len(options):
                raise ValueError("Insufficient or duplicate ranked night predictions")
            selected.extend(options[:budget])
        report[policy] = dict(alerts=len(selected), exact=sum(v[3] for v in selected))
    return report


def direct_thermal(a, old):
    """Exploratory contrasts in K, without learned scene or date identifiers."""
    from .rule import parent_to_child

    fine = a["fine"]
    t, b, h, rise = fine[0]*20+295, fine[1]*8, fine[3]*8, fine[4]*6
    c = t - parent_to_child(a["coarse"][0]*20+285)
    color, hot = np.clip(c, 0, 16), np.clip(b, 0, 14)
    seen = a["temporal"][4] > 0
    lag = np.where(seen, a["temporal"][0]*8, b)
    prev = np.where(seen, np.clip(lag, -2, 10), 0.)
    return dict(bt=t, btd=c, space=b, color_abs=t+c, btd_heat=color+hot, time=b+np.clip(h, -3, 6),
                lag=c+prev, old_btd=old+color, old_lag=old+prev, recent=np.minimum(b, lag),
                max_heat=np.maximum(hot, color), accum=t+.5*c+.5*lag, fused=.5*old+color+.5*np.clip(rise, -3, 5),
                heat_capped=np.minimum(c, b+2)+.5*h)


def ranking_results(root, archive, phase=None):
    """Report all methods, keeping selection fixed to the development choice."""
    from collections import Counter, defaultdict
    import joblib
    from . import fire_ranking as rank, heat_localization as local
    from module2 import night_benchmark, ranking_replay as replay

    native = root / "native"
    lock_path = native / "ranking_lock.json"
    lock = replay.read(lock_path)
    paired = replay.read(native / "paired.json")
    extension = native / "localization_lock.json"
    policy = replay.read(extension)
    navigation = replay.read(root.parent / "module2/march_transfer_windows.json")["sources"]["day"]["navigation"]
    if len(navigation) != 2 or any(sha256(archive / path) != v["sha256"] for path, v in navigation.items()):
        raise ValueError("Wrong navigation lookup tables")
    model = native / "data/ranking.joblib"
    if (lock["weights"] != sha256(model) or lock["source"] != sha256(Path(rank.__file__))
            or lock["release"] != paired["release"] or policy["release"] != lock["release"]
            or policy["parent"] != sha256(lock_path) or policy["source"] != sha256(Path(local.__file__))):
        raise ValueError("Different fitted ranker")
    models = joblib.load(model)
    groups, limits, inputs = defaultdict(list), defaultdict(Counter), {}
    night_cases = defaultdict(list)
    controls = ()
    for key, c, path, digest in replay.checkpoints(root):
        mode = c["phase"]
        if phase and phase != mode:
            continue
        limits[key].update(recall_limits(c))
        if mode == "night":
            night_cases[key].append(c)
        a, maps = None, None
        if c["common"]["alarms"]["fhs"]:
            a = replay.verified(path, digest)
            inputs[path.name] = sha256(path)
            features = {k: a[k] for k in ("fine", "coarse", "temporal", "edge", "eligible", "spatial", "hot", "peak")}
            if mode == "day":
                features["reflectance"] = a["reflectance"]
            maps = rank.scores(features, mode, a["frozen_score"], models[mode])
            maps.update(local.scores(features, mode, a["frozen_score"], policy["phases"][mode]["coefficients"]))
            simple = direct_thermal(features, a["frozen_score"])
            controls = tuple(simple)
            maps.update(simple)
        groups[key].append((c, ranking_case(c, a, maps, rank.METHODS + local.METHODS + controls) if maps else None))
    panels = {}
    for key, group in groups.items():
        cases = [row or ranking_case(c, None, None, rank.METHODS + local.METHODS + controls) for c, row in group]
        mode = cases[0]["phase"]
        selected = lock["phases"][mode]["selected"]
        panel = rank_comparison(cases, selected)
        old = paired["panels"][key]
        sensor = key.split("_")[0]
        folder = root / ("daylight" if mode == "day" else "night_consensus")
        audit = replay.read(folder / ("march" if sensor == "S-NPP" else "noaa20") / "audit.json")
        support = [dict(c, status="scored", selected=dict(methods={"candidate": c["common"]["methods"][selected]}))
                   for c in cases]
        support.extend(c for c in audit["cores"] if c["status"] == "joint_zero")
        if len(support) != len(old["checkpoints"]):
            raise ValueError("Registered and excluded core counts changed")
        panel["support"] = night_benchmark.support_by_area(support, "selected")
        if mode == "night":
            panel["allocation_sensitivity"] = night_allocation(night_cases[key])
        second = policy["phases"][mode]["selected"]
        panel["localization"] = dict(selected=second, paired_differences=rank_comparison(cases, second)["paired_differences"])
        for name, control in (("original", "optical" if mode == "day" else "candidate"), ("fhs", "fhs")):
            if panel["methods"][name] != old["methods"][control]:
                raise ValueError("Published control results were not reproduced")
        panel["losses"] = dict(limits[key], ranking=limits[key]["ceiling"] - panel["methods"][selected]["exact"])
        for name, label in ((selected, panel), (second, panel["localization"])):
            comparison = dict(methods={"candidate": panel["methods"][name], "fhs": panel["methods"]["fhs"]},
                              unmatched_cores=0, paired_differences=label["paired_differences"])
            label["fhs_status"] = night_benchmark.fhs_status(comparison, panel["support"])
        panel["regions"] = {}
        for region in ("north", "se_asia"):
            subset = [c for c in cases if c["region"] == region]
            panel["regions"][region] = rank_comparison(subset, selected)["methods"]
        panels[key] = panel
        print(key, selected, {k: (m["exact"], m["one_cell"], m["background_alerts"])
                              for k, m in panel["methods"].items()}, flush=True)
    return dict(independent=False, lock=sha256(lock_path), localization_lock=sha256(extension),
                exploratory_controls=controls,
                navigation=navigation, paired=sha256(native / "paired.json"),
                evaluation=sha256(Path(__file__)), cache=inputs, panels=panels,
                date_fields=["alerts", "exact", "one_cell", "background_alerts"],
                interpretation="Development selection frozen before retrospective replay. K=0 cores included. "
                "Intervals are paired by UTC date. No superiority claim or independent promotion.")


def equal_binary_hits(alerts, reference, budget):
    """Expected exact matches after uniform sampling without replacement, no assumed score order."""
    if not 0 <= budget <= len(alerts):
        raise ValueError("Cannot thin to a larger alert count")
    return budget * len(alerts & reference) / len(alerts) if budget else 0.


def decision_counts(root):
    """Pair the deployed binary outputs on the FHS domain when previous logits are unavailable."""
    from collections import defaultdict, Counter
    from .__main__ import dense_scene
    from .observations import FULL_SIZE

    _, original_digest = release_night_rows(root / "night_consensus")
    policy = json.loads((root / "night_consensus/low_background.json").read_bytes())
    pair = json.loads((root / "native/paired.json").read_bytes())
    if pair["independent"] or pair["release"]["entry"] != sha256(Path(__file__).with_name("__main__.py")):
        raise ValueError("Changed release or non-retrospective comparison")
    rows = []
    for tag, sensor in (("march", "S-NPP"), ("noaa20", "NOAA-20")):
        for phase, family in (("day", "daylight"), ("night", "night_consensus")):
            directory = root / family / tag
            binding = pair["panels"][sensor + "_" + phase]
            report = directory / "audit.json"
            audit = json.loads(report.read_bytes())
            if sha256(report) != binding["receipt"]:
                raise ValueError("Changed comparator panel")
            if phase == "night":
                if (original_digest != audit["detector_sha256"] or
                        sha256(directory / "candidates.csv") != audit["tables_sha256"]["candidates.csv"]):
                    raise ValueError("Changed night predictions")
                with (directory / "candidates.csv").open(encoding="utf8") as stream:
                    selected = {(r["scan_utc"], int(r["row_2km"])*FULL_SIZE + int(r["col_2km"]))
                                for r in csv.DictReader(stream) if float(r["score"]) > policy["selected"]["cutoff"]}
            totals = defaultdict(Counter)
            for filename, digest in binding["checkpoints"].items():
                path = directory / "data" / filename
                if sha256(path) != digest:
                    raise ValueError("Checkpoint differs from the paired audit")
                c = json.loads(path.read_bytes())["case"]
                if c["status"] != "scored" or not c["common"]["methods"]["fhs"]["eligible"]:
                    continue
                flags = c["common"]["alarms"]
                if phase == "day":
                    full = c["native"]["alarms"]
                    current = set(flags["optical"])
                    if dense_scene(set(full["baseline"]), set(full["optical"])):
                        current.update(flags["baseline"])
                else:
                    current = {v for v in flags["candidate"] if (c["scan_utc"], v) in selected}
                pos = set(c["common"]["positives"])
                for key, codes in flags.items():
                    if key == "fhs":
                        continue  # FHS has its own continuous-ranking comparison.
                    other = set(codes)
                    n = min(len(current), len(other))
                    totals[key].update(usable_cores=1, paired_active_cores=int(n > 0),
                        release_only_cores=int(bool(current) and not other),
                        other_only_cores=int(bool(other) and not current), matched_alerts=n,
                        release_alerts=len(current), other_alerts=len(other),
                        release_hits=len(current & pos), other_hits=len(other & pos),
                        expected_release=equal_binary_hits(current, pos, n),
                        expected_other=equal_binary_hits(other, pos, n))
            for key, values in totals.items():
                if values["usable_cores"] != binding["usable_cores"]:
                    raise ValueError("Comparison coverage changed")
                rows.append(dict(sensor=sensor, phase=phase, comparator="prior_candidate" if key == "candidate" else key,
                                 **values))
    return rows


def native_stability(root, refs):
    from collections import defaultdict
    from .__main__ import combine
    from .compare import one_cell_hits
    from .observations import FULL_SIZE
    from module2.month_transfer import persistence

    def xy(cells):
        return np.column_stack(divmod(np.array(list(cells), dtype=np.int64), FULL_SIZE))

    review = root / "native/review.csv"
    with review.open(encoding="utf8") as stream:
        totals = {(r["sensor"], r["phase"]): r for r in csv.DictReader(stream) if r["group"] == "all"}
    summary = dict(independent=False, review=sha256(review),
                   method="Paired UTC-date bootstrap (2000 draws, seed 0), date removal and 30-hour one-cell clusters. "
                          "Fixed predictions, no refitting. Conditional on previously inspected dates.", panels={})
    low = json.loads((root / "night_consensus/low_background.json").read_bytes())
    for folder, sensor, plan in (("march", "S-NPP", "march_transfer_windows.json"),
                                 ("noaa20", "NOAA-20", "noaa20_march_windows.json")):
        for phase, sub in (("day", "daylight"), ("night", "night_consensus")):
            base = root / sub / folder
            audit = json.loads((base / "audit.json").read_bytes())
            if (audit["independent"] or audit["plan_sha256"] != sha256(refs / plan)
                    or audit["tables_sha256"]["candidates.csv"] != sha256(base / "candidates.csv")):
                raise ValueError("Changed release evidence")
            if phase == "night":
                with (base / "candidates.csv").open(encoding="utf8") as stream:
                    accepted = {(r["scan_utc"], int(r["row_2km"])*FULL_SIZE+int(r["col_2km"]))
                                for r in csv.DictReader(stream) if float(r["score"]) > low["selected"]["cutoff"]}
            scans, cases = defaultdict(lambda: (set(), set(), set())), []
            for i, meta in enumerate(audit["cores"]):
                if meta["status"] != "scored":
                    continue
                block = json.loads((base / "data" / f"{i:03d}.json").read_bytes())
                row = block["case"]
                if block["plan"] != audit["plan_sha256"] or any(row[k] != v for k,v in meta.items() if k != "stage"):
                    raise ValueError("Mismatched sensitivity input")
                stamp, data = row["scan_utc"], row["native"]
                physics = set(data["alarms"]["baseline"])
                model = (combine(physics, set(data["alarms"]["optical"])) if phase == "day" else
                         {p for p in data["alarms"]["candidate"] if (stamp, p) in accepted})
                cases.append(dict(scan_utc=stamp, native=dict(positives=data["positives"],
                                  alarms=dict(release=sorted(model), physical=sorted(physics)))))
                for target, group in zip(scans[stamp], (data["positives"], model, physics), strict=True):
                    if target.intersection(group):
                        raise ValueError("Overlapping core evidence")
                    target.update(group)
            dates = defaultdict(lambda: np.zeros(5, dtype=np.int64))
            for stamp, (y, a, b) in scans.items():
                dates[stamp[:10]] += (len(y), len(y & a), len(y & b),
                                      one_cell_hits(xy(y), xy(a)), one_cell_hits(xy(y), xy(b)))
            item = paired_dates(dates)
            for k in ("reference", "exact", "physical_exact", "one_cell", "physical_one_cell"):
                if item[k] != int(totals[sensor, phase][k]):
                    raise ValueError("Sensitivity data disagree with deployment review")
            summary["panels"][sensor + "_" + phase] = dict(item, persistence=persistence(cases))
    return summary


def native_review(args):
    """Reconcile the final operating choices on public-domain masks, without refitting."""
    from collections import defaultdict
    from functools import lru_cache
    from .__main__ import combine, dense_scene
    from .compare import one_cell_hits
    from .observations import FULL_SIZE, Window, read_line_midpoints
    from .reference import best_match, load_points
    from .rule import parse_utc
    from module2.fhs_replay import verified_catalog
    from module2.polar_transfer import verified_files
    from module2.seasonal_benchmark import frozen_archive

    refs = args.refs
    args.inventory = refs / "march_transfer_inventory.json"
    scans = frozen_archive(args)[2]
    paths = verified_catalog(json.loads((refs / "firms_202403_targets.json").read_bytes())["tables"], args.catalog_root)
    extra = verified_files(refs / "firms_noaa20_2024.json", args.catalog_root)
    window = Window(0, 0, FULL_SIZE, FULL_SIZE)
    times = parse_utc("2024-03-19T00:00:00Z"), parse_utc("2024-03-29T00:00:00Z")
    rows = []
    night, night_digest = release_night_rows(args.root / "night_consensus")

    @lru_cache(maxsize=24)
    def clock(scan):
        return read_line_midpoints(scan, window)

    def coordinates(cells):
        return np.column_stack(divmod(np.asarray(list(cells), dtype=np.int64), FULL_SIZE))

    for folder, sensor, target in (("march", "S-NPP", "march_transfer_windows.json"),
                                   ("noaa20", "NOAA-20", "noaa20_march_windows.json")):
        directory = args.root / "daylight" / folder
        audit = json.loads((directory / "audit.json").read_bytes())
        plan = json.loads((refs / target).read_bytes())
        targets = [c for c in plan["cases"] if c["phase"] == "day"]
        controls = {}
        for phase, sub in (("day", "daylight"), ("night", "night_consensus")):
            base = args.root / sub / folder
            receipt = json.loads((base / "audit.json").read_bytes())
            if (receipt["independent"] or receipt["phase"] != phase or receipt["plan_sha256"] != sha256(refs / target)
                    or (phase == "night" and receipt["detector_sha256"] != night_digest)
                    or sha256(base / "pooled.csv") != receipt["tables_sha256"]["pooled.csv"]):
                raise ValueError("Changed control results")
            with (base / "pooled.csv").open(encoding="utf8") as f:
                controls[phase] = {r["group"]: r for r in csv.DictReader(f)
                                   if r["method"] == "baseline" and r["domain"] == "native"}
        if (audit["independent"] or audit["plan_sha256"] != sha256(refs / target)
                or audit["detector_sha256"] != sha256(args.root / "daylight/model/detector_lock.json")):
            raise ValueError("Wrong retrospective panel")
        panel = []
        background_points, references = defaultdict(list), defaultdict(list)
        broad = paths if folder == "march" else paths + extra
        viirs = [p for p in paths if p.name.startswith("viirs-snpp_")] if folder == "march" else extra
        for p in load_points(broad, window, "1050", *times, "all", None):
            background_points[p.row, p.col].append(p.utc)
        for p in load_points(viirs, window, "1050", *times, "nominal-high", 0):
            references[p.row * FULL_SIZE + p.col].append(p)
        keys = set()
        for i, (meta, registered) in enumerate(zip(audit["cores"], targets, strict=True)):
            record = json.loads((directory / "data" / f"{i:03d}.json").read_bytes())
            check_native_core(record, meta, registered, audit["plan_sha256"])
            case = record["case"]
            key = case["scan_utc"], case["core"]["row"], case["core"]["col"]
            if key in keys:
                raise ValueError("Duplicate core in the same scan")
            keys.add(key)
            if case["status"] != "scored":
                continue
            native = case["native"]
            pos = set(native["positives"])
            physical, optical = (set(native["alarms"][k]) for k in ("baseline", "optical"))
            alerts = combine(physical, optical)
            old = native["methods"]["optical"]
            weak, false = old["weak_exact"], old["background_alerts"]
            if dense_scene(physical, optical):
                stamp = parse_utc(case["scan_utc"])
                nearby = [s for s in scans if abs((s.start-stamp).total_seconds()) <= 1800]
                current, = [s for s in nearby if s.start == stamp]
                row_clock = clock(current)
                matrix = np.stack([clock(s) for s in nearby])
                index = nearby.index(current)

                def is_background(code):
                    y, x = divmod(code, FULL_SIZE)
                    return not any(abs(row_clock[r]-utc) <= 450 for r in range(y-1, y+2)
                                   for c in range(x-1, x+2) for utc in background_points.get((r, c), ()))

                def is_weak(code):
                    matches = []
                    for p in references[code]:
                        hit = best_match(matrix[:, p.row], p.utc)
                        if hit and hit[0] == index:
                            matches.append((p, abs(hit[1])))
                    if not matches:
                        raise ValueError("Lost a registered positive")
                    first = min(matches, key=lambda r: r[1])[0]
                    power = {}
                    for p, _ in matches:
                        if (p.satellite, p.utc) == (first.satellite, first.utc) and np.isfinite(p.frp) and p.frp > 0:
                            location = p.latitude, p.longitude
                            power[location] = max(power.get(location, 0.), p.frp)
                    return 0 < sum(power.values()) < 10

                for key, mask in (("baseline", physical), ("optical", optical)):
                    stats = native["methods"][key]
                    if (sum(map(is_background, mask)) != stats["background_alerts"] or
                            sum(map(is_weak, mask & pos)) != stats["weak_exact"]):
                        raise ValueError("Reference support or background buffer changed")
                weak = sum(map(is_weak, alerts & pos))
                false = sum(map(is_background, alerts))
            panel.append((case, pos, alerts, weak, false, dense_scene(physical, optical)))
        for area in ("all", "north", "se_asia", "dense", "cloudy_se_asia", "control"):
            subset = [(c, p, a, w, b, t) for c, p, a, w, b, t in panel if area in ("all", c["region"])
                      or (area == "dense" and c["catalog_cells_pre_screen"] >= 100)
                      or (area == "control" and c["control"])
                      or (area == "cloudy_se_asia" and c["region"] == "se_asia" and (c["cloud_fraction"] or 0) >= .4)]
            by_time = defaultdict(lambda: (set(), set()))
            for c, p, a, *_ in subset:
                y, x = by_time[c["scan_utc"]]
                if y.intersection(p) or x.intersection(a):
                    raise ValueError("Repeated reference or alert across cores")
                y.update(p)
                x.update(a)
            measures = [r[0]["native"]["methods"]["baseline"] for r in subset]
            rows.append(dict(sensor=sensor, phase="day", group=area, cores=len(subset),
                triggered=sum(r[5] for r in subset), reference=sum(k["reference"] for k in measures),
                alerts=sum(len(r[2]) for r in subset), exact=sum(len(r[1] & r[2]) for r in subset),
                one_cell=sum(one_cell_hits(coordinates(p), coordinates(a)) for p, a in by_time.values()),
                weak_reference=sum(k["weak_reference"] for k in measures), weak_exact=sum(r[3] for r in subset),
                background=sum(k["background"] for k in measures), background_alerts=sum(r[4] for r in subset),
                physical_exact=int(controls["day"][area]["exact"]),
                physical_one_cell=int(controls["day"][area]["one_cell"])))
            n = night[sensor, area]
            for name in ("reference", "weak_reference", "background"):
                if (int(n[name]) != int(controls["night"][area][name])
                        or rows[-1][name] != int(controls["day"][area][name])):
                    raise ValueError("Control and release denominators differ")
            rows.append(dict(sensor=sensor, phase="night", group=area, cores=int(controls["night"][area]["cores"]),
                triggered=0, reference=int(n["reference"]), alerts=int(n["alerts"]), exact=int(n["exact"]),
                one_cell=int(n["one_cell"]), weak_reference=int(n["weak_reference"]), weak_exact=int(n["weak"]),
                background=int(n["background"]), background_alerts=int(n["background_alerts"]),
                physical_exact=int(controls["night"][area]["exact"]),
                physical_one_cell=int(controls["night"][area]["one_cell"])))
    return rows


def night_budgets(args):
    """Evaluate only stricter, already calibrated thresholds; never reconstruct scores below the lock."""
    from collections import defaultdict
    from .compare import one_cell_hits
    from .observations import FULL_SIZE, Window, read_line_midpoints
    from .reference import load_points
    from .rule import parse_utc
    from module2.fhs_replay import verified_catalog
    from module2.polar_transfer import verified_files
    from module2.seasonal_benchmark import frozen_archive

    root, refs = args.root, args.refs
    profile = root / "detector_lock.json"
    lock = json.loads(profile.read_bytes())
    deployed = lock["selected"]
    if lock["trials_sha256"] != sha256(root / "development.csv"):
        raise ValueError("Night calibration table changed")
    with (root / "development.csv").open(encoding="utf8") as stream:
        cutoffs = {int(r["ppm"]): float(r["cutoff"]) for r in csv.DictReader(stream)
                   if r["name"] == deployed["name"] and float(r["cutoff"]) >= deployed["cutoff"]}
    if cutoffs.get(deployed["ppm"]) != deployed["cutoff"]:
        raise ValueError("Missing deployed night threshold")
    args.inventory = refs / "march_transfer_inventory.json"
    primary, second = refs / "march_transfer_windows.json", refs / "noaa20_march_windows.json"
    registered = json.loads(primary.read_bytes())["sources"]["night"]
    n20 = json.loads(second.read_bytes())["sources"]
    firms, other = refs / "firms_202403_targets.json", refs / "firms_noaa20_2024.json"
    if (registered["inventory"] != sha256(args.inventory) or n20["parent"] != sha256(primary)
            or registered["firms"] != sha256(firms) or n20["registry"] != sha256(other)):
        raise ValueError("Different March reference sources")
    scans = {s.start.isoformat(): s for s in frozen_archive(args)[2]}
    previous = verified_catalog(json.loads(firms.read_bytes())["tables"], args.catalog_root)
    n20_files = verified_files(other, args.catalog_root)
    window = Window(0, 0, FULL_SIZE, FULL_SIZE)
    times = parse_utc("2024-03-19T00:00:00Z"), parse_utc("2024-03-29T00:00:00Z")

    def lookup(files, broad):
        cells = defaultdict(list)
        for p in load_points(files, window, "1050", *times,
                             "all" if broad else "nominal-high", None if broad else 0):
            cells[p.row, p.col].append(p.utc)
        return cells

    def nearby(cells, y, x, clock, tolerance):
        return any(abs(clock[r] - t) <= tolerance for r in range(y-1, y+2) for c in range(x-1, x+2)
                   for t in cells.get((r, c), ()))

    broad = lookup(previous, True), lookup(n20_files, True)
    nominal = lookup([p for p in previous if p.name.startswith("viirs-snpp_")], False), lookup(n20_files, False)
    output = []
    for is_n20, folder, plan, sensor in ((False, "march", primary, "S-NPP"), (True, "noaa20", second, "NOAA-20")):
        directory = root / folder
        audit = json.loads((directory / "audit.json").read_bytes())
        if (audit["plan_sha256"] != sha256(plan) or audit["detector_sha256"] != sha256(profile)
                or audit["tables_sha256"]["candidates.csv"] != sha256(directory / "candidates.csv")):
            raise ValueError("Mismatched night replay")
        with (directory / "candidates.csv").open(encoding="utf8") as stream:
            records = list(csv.DictReader(stream))
        candidates = {(r["scan_utc"], int(r["row_2km"])*FULL_SIZE+int(r["col_2km"])): r for r in records}
        if len(candidates) != len(records):
            raise ValueError("Duplicate candidate")
        cases, clocks = [], {}
        for i, meta in enumerate(audit["cores"]):
            source = json.loads((directory / "data" / f"{i:03d}.json").read_bytes())
            case = source["case"]
            if source["plan"] != audit["plan_sha256"] or case["core"] != meta["core"]:
                raise ValueError("Unrelated night checkpoint")
            if case["status"] != "scored":
                continue
            stamp, native = case["scan_utc"], case["native"]
            if stamp not in clocks:
                clocks[stamp] = read_line_midpoints(scans[stamp], window)
            clock, alarms = clocks[stamp], []
            for code in native["alarms"]["candidate"]:
                r = candidates.pop((stamp, code))
                y, x = divmod(code, FULL_SIZE)
                background = not any(nearby(data, y, x, clock, 450) for data in broad[:1+int(is_n20)])
                collateral = background and nearby(nominal[0 if is_n20 else 1], y, x, clock, 3600)
                if (float(r["score"]) <= deployed["cutoff"] or int(r["viirs"]) != (code in native["positives"])):
                    raise ValueError("Changed night score or reference label")
                alarms.append(dict(code=code, score=float(r["score"]), exact=int(r["viirs"]), weak=int(r["weak"]),
                                   background_alerts=int(background), nearby_other_satellite=int(collateral)))
            if sum(r["background_alerts"] for r in alarms) != native["methods"]["candidate"]["background_alerts"]:
                raise ValueError("Did not reproduce original background exclusion")
            cases.append((case, alarms))
        if candidates:
            raise ValueError("Unaccounted candidates")

        def xy(codes):
            return np.column_stack(divmod(np.asarray(codes, dtype=np.int64), FULL_SIZE))

        for ppm, cutoff in cutoffs.items():
            for group in ("all", "north", "se_asia", "cloudy_se_asia", "dense", "control"):
                subset = [(b, a) for b, a in cases if group in ("all", b["region"])
                          or (group == "cloudy_se_asia" and b["region"] == "se_asia" and (b["cloud_fraction"] or 0) >= .4)
                          or (group == "dense" and b["catalog_cells_pre_screen"] >= 100)
                          or (group == "control" and b["control"])]
                if not subset:
                    continue
                keep = [r for _, alarms in subset for r in alarms if r["score"] > cutoff]
                totals = {k: sum(b["native"]["methods"]["candidate"][k] for b, _ in subset)
                          for k in ("reference", "weak_reference", "background")}
                for name in ("exact", "weak", "background_alerts", "nearby_other_satellite"):
                    totals[name] = sum(r[name] for r in keep)
                by_scan = defaultdict(lambda: ([], []))
                for b, alarms in subset:
                    refs_at_time, selected = by_scan[b["scan_utc"]]
                    refs_at_time.extend(b["native"]["positives"])
                    selected.extend(r["code"] for r in alarms if r["score"] > cutoff)
                near = sum(one_cell_hits(xy(pos), xy(alert)) for pos, alert in by_scan.values())
                output.append(dict(sensor=sensor, group=group, calibration_ppm=ppm, cutoff=cutoff,
                                   alerts=len(keep), one_cell=near, **totals))
    return output


def low_background_profile(root, table):
    """Expose a pre-existing stricter score threshold without making it a benchmark primary."""
    base = root / "detector_lock.json"
    lock = json.loads(base.read_bytes())
    if (sha256(root / "development.csv") != lock["trials_sha256"]
            or sha256(root / "data/night.joblib") != lock["weights_sha256"]):
        raise ValueError("Night calibration or weights changed")
    with (root / "development.csv").open(encoding="utf8") as stream:
        row, = [r for r in csv.DictReader(stream) if r["name"] == lock["selected"]["name"] and int(r["ppm"]) == 300]
    cutoff = float(row["cutoff"])
    if not np.isfinite(cutoff) or cutoff <= lock["selected"]["cutoff"]:
        raise ValueError("Expected a stricter pre-calibrated threshold")
    with table.open(encoding="utf8") as stream:
        observed = [r for r in csv.DictReader(stream) if int(r["calibration_ppm"]) == 300]
    if ({r["sensor"] for r in observed} != {"S-NPP", "NOAA-20"}
            or any(float(r["cutoff"]) != cutoff for r in observed)):
        raise ValueError("Threshold sensitivity table does not match the frozen calibration")
    required = ("sources", "features", "detector", "land", "weights_sha256", "environment")
    return dict({k: lock[k] for k in required}, selected=dict(name=row["name"], ppm=300, cutoff=cutoff),
                parent=None, primary_profile_sha256=sha256(base), trials_sha256=lock["trials_sha256"],
                sensitivity_sha256=sha256(table), independent=False,
                purpose="Optional low-alert inference after retrospective March diagnostics. "
                        "No approval or replacement of the registered nighttime primary.")


def daylight_cohorts(args):
    from types import SimpleNamespace
    from . import daylight, daylight_calibration as cal, local_calibration

    detector = daylight.load_detector(args.root / "model/detector_lock.json")
    config = SimpleNamespace(refs=args.refs, cloud_dir=args.cloud_dir,
                             season=args.root.parent / "local_evidence", cache=args.root / "data")
    prior = local_calibration.checked_profile(config.season / "detector_lock.json", args.land_zip)
    batches, meta = cal.prepare(config, prior)
    if meta["inputs"] != detector[0]["inputs"]:
        raise ValueError("Changed daylight calibration windows")
    return detector, [b for b in batches if b["stage"] != "train"]


def dense_cutoff(calibration, minimum, months):
    """Reserve all untriggered optical alarms before adding physics in active scenes."""
    cuts = [0.]
    for month in months:
        group = [b for b in calibration if b["scan_utc"].startswith(month)]
        capacity = sum(int(b["background"].sum()) for b in group) // 1000
        triggered = []
        for b in group:
            scores = b["scores"]
            if b["agreement"] < minimum:
                capacity -= int((scores["optical"][b["background"]] > 0).sum())
            else:
                triggered.append(scores["combined"][b["background"]])
        if capacity < 0:
            raise ValueError("Unchanged scenes exhaust the monthly budget")
        if triggered:
            ordered = np.sort(np.concatenate(triggered))[::-1]
            if capacity < len(ordered):
                cuts.append(float(ordered[capacity]))
    return max(cuts)


def dense_screen(args):
    """Exploratory dense-scene rescue; never change the locked models."""
    from . import daylight, daylight_calibration as cal
    from module2.independent_windows import HALO

    detector, batches = daylight_cohorts(args)
    lock, models = detector
    optical = lock["optical_comparator"]
    groups = {k: [b for b in batches if b["stage"] == k] for k in ("calibration", "development")}
    for b in batches:
        domain = b["observable"].copy()
        scores = daylight.score_maps(b, domain, models)
        o = scores[optical["name"]] - optical["cutoff"]
        p = np.arctan((b["baseline"] - lock["baseline"]["cutoff"]) / 3)
        if b["scan_utc"].startswith("2024"):
            domain[:HALO] = domain[-HALO:] = False
            domain[:, :HALO] = domain[:, -HALO:] = False
        b["agreement"] = int((domain & (p > 0.) & (o > 0.)).sum())
        b["scores"] = dict(optical=o, combined=np.maximum(o, p))
    rows = []
    for minimum in (3, 5, 7, 10):
        calibrated = dense_cutoff(groups["calibration"], minimum, cal.MONTHS)
        for mode, cutoff in (("unadjusted", 0.), ("adjusted", calibrated)):
            for stage, batch in groups.items():
                for b in batch:
                    s = b["scores"]
                    s["test"] = s["combined"] - cutoff if b["agreement"] >= minimum else s["optical"]
                alerts = {m: sum(int((b["scores"]["test"][b["background"]] > 0).sum())
                                 for b in batch if b["scan_utc"].startswith(m)) for m in cal.MONTHS}
                counts = cal.evaluate(batch, "test", 0.)
                rows.append(dict(stage=stage, minimum_agreement=minimum, mode=mode, cutoff=cutoff,
                                 triggered=sum(b["agreement"] >= minimum for b in batch), **alerts, **counts))
    return rows


def adjacent_evidence(args):
    """Resolve added/lost detections and real reflective versus fallback support."""
    from collections import Counter
    from scipy.ndimage import maximum_filter
    from . import adjacent_support, daylight, daylight_calibration as cal, local_evidence
    from .observations import Window, clm_scan_key
    from module2 import daylight_channels, seasonal_benchmark as season
    from module2.regional_samples import clouds, fields_for_prediction, replay_window

    model = args.root / "model"
    detector, batches = daylight_cohorts(args)
    policy = model / "adjacent_support.json"
    lock = json.loads(policy.read_bytes())
    if (lock["parent"] != sha256(model / "detector_lock.json")
            or lock["source"] != sha256(Path(adjacent_support.__file__))):
        raise ValueError("Different corroboration policy")
    spec = lock["selected"]

    def decisions(fields, domain):
        a, o = adjacent_support.margins(fields, domain, detector)
        score = adjacent_support.combined(a, o, spec["radius"], spec["offset"])
        real = (o > spec["cutoff"]) & fields["optical"]
        support = maximum_filter(real, 2*spec["radius"]+1, mode="constant")
        return score > spec["cutoff"], o > 0, support

    def count(result, final, old, positive, supported):
        gained, lost = final - old, old - final
        result.update(added=len(gained), added_hits=len(gained & positive),
                      removed=len(lost), removed_hits=len(lost & positive),
                      retained=len(final & old), retained_hits=len(final & old & positive),
                      new_with_reflective_seed=len(gained & supported),
                      new_hits_with_reflective_seed=len(gained & supported & positive))

    rows = []
    for stage in ("calibration", "development"):
        totals = Counter()
        for b in batches:
            if b["stage"] == stage:
                final, old, supported = decisions(b, b["observable"])
                count(totals, *(set(np.flatnonzero(x & b["eligible"])) for x in
                                (final, old, b["positive"], supported)))
        rows.append(dict(stage=stage, **totals))
    del batches
    folder = args.root / "noaa20"
    receipt = json.loads((folder / "adjacent_support.json").read_bytes())
    plan = args.refs / "noaa20_march_windows.json"
    if (receipt["sources"]["policy_sha256"] != sha256(policy) or lock["transfer_plan"] != sha256(plan)
            or receipt["sources"]["comparator_report"] != sha256(folder / "audit.json")):
        raise ValueError("Changed sensor cross-check")
    targets = [r for r in json.loads(plan.read_bytes())["cases"] if r["phase"] == "day"]
    args.inventory = args.refs / "march_transfer_inventory.json"
    view, cloud, scans, masks, _ = season.frozen_archive(args)
    by_time = {s.start.isoformat(): s for s in scans}
    totals = Counter()
    for i, row in enumerate(targets):
        if i in receipt["skipped_joint_zero"]:
            continue
        path = folder / "data/adjacent" / f"{i:03d}.json"
        data = json.loads(path.read_bytes())
        if (data["source"]["policy_sha256"] != sha256(policy)
                or data["source"]["input_sha256"] != sha256(folder / "data" / path.name)):
            raise ValueError("Changed core for attribution")
        native = data["case"]["native"]
        final, old = (set(native["alarms"][k]) for k in ("candidate", "optical"))
        supported = set()
        if final - old:
            scan = by_time[row["scan_utc"]]
            win = Window(**row["window"])
            _, _, clear, edge = clouds(masks[clm_scan_key(scan)], win)
            light = daylight_channels.reflectance(scan, win)

            def capture(decision, _refs, coords, land):
                a = fields_for_prediction(decision, coords, land, clear, edge, "day", row["region"])
                fields = daylight.features(a, light)
                fields["protected"] = local_evidence.scores(a, "day", detector[0]["prior_model"])["protected"]
                new, original, real = decisions(fields, a["eligible"])
                core = season.core_domain(new.shape, win, Window(**row["core"]))
                owned = core & a["eligible"] & season.catalog_mask(a, args.countries)
                if (set(cal.codes(owned & new, row["window"])) != final or
                        set(cal.codes(owned & original, row["window"])) != old):
                    raise ValueError("Unlabelled replay differs from the recorded alert locations")
                supported.update(cal.codes(owned & real & new, row["window"]))

            replay_window(view, cloud, args.land_zip, scan, win, callback=capture)
            print(i, "confirmed by observation-only replay", flush=True)
        count(totals, final, old, set(native["positives"]), supported)
    for name, key in (("candidate", "added"), ("optical", "removed")):
        metrics = receipt["native"]["methods"][name]
        if (totals[key] + totals["retained"] != metrics["alerts"] or
                totals[key + "_hits"] + totals["retained_hits"] != metrics["exact"]):
            raise ValueError("New and retained positions do not reconcile")
    rows.append(dict(stage="NOAA-20 retrospective", **totals))
    return rows
