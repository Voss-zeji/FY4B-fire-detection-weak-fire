"""Audit same-cell detections by reference FRP, time offset and clear-sky cloud edge."""

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
from types import SimpleNamespace


ARMS = ("native", "parent", "cubic", "frozen", "detached", "joint")
FIELDS = ("panel", "budget", "method", "stratum", "bin", "region", "reference", "exact", "exact_recall")
POWER_BINS = {"under3": "(0,3)", "3to10": "[3,10)", "10to30": "[10,30)", "30plus": ">=30", "unknown": "missing"}
REGIONS = ("north", "se_asia")


def _groups(cells):
    groups = {("all", "all", "all"): cells.keys()}
    groups.update({("frp_mw", label, "all"): set() for label in POWER_BINS.values()})
    groups.update({("abs_offset_s", label, "all"): set() for label in ("<=300", ">300")})
    groups.update({("clear_sky", label, region): set() for label in ("edge", "interior")
                   for region in ("all", *REGIONS)})
    for code, record in cells.items():
        groups["frp_mw", record["frp_bin"], "all"].add(code)
        groups["abs_offset_s", "<=300" if abs(record["offset_s"]) <= 300 else ">300", "all"].add(code)
        edge = "edge" if record["cloud_edge"] else "interior"
        groups["clear_sky", edge, "all"].add(code)
        groups["clear_sky", edge, record["region"]].add(code)
    return groups


def summarize(panels, labels, methods=None):
    """Pool scan-cell counts on scored support, without crossing different strata.

    panels[panel][budget][stamp] contains positive, weak and methods[name].alarms.
    labels is strata.json's panels field, indexed by panel, stamp and cell code.
    With methods=None use every reported method. Otherwise select the named methods
    in each budget, with either actual comparator selected only in its own budget.
    """
    methods = tuple(methods) if methods is not None else None
    rows = []
    for panel, budgets in panels.items():
        for budget, scans in budgets.items():
            if budget not in ("released", "fhs") or scans.keys() != labels[panel].keys():
                raise ValueError(f"Different scored scan support for {panel}/{budget}")
            default = next(iter(scans.values()))["methods"]
            arms = tuple(default if methods is None else (
                method for method in methods if method not in ("released", "fhs") or method == budget))
            references, hits = Counter(), {name: Counter() for name in arms}
            for stamp, scan in scans.items():
                cells = {int(code): r for code, r in labels[panel][stamp].items() if budget == "released" or r["common"]}
                groups = _groups(cells)
                near = groups["abs_offset_s", "<=300", "all"]
                edge = groups["clear_sky", "edge", "all"]
                weak = groups["frp_mw", "(0,3)", "all"] | groups["frp_mw", "[3,10)", "all"]
                location = f"{panel}/{budget}/{stamp}"
                if (sorted(cells) != sorted(scan["positive"]) or sorted(weak) != sorted(scan["weak"])
                        or (methods is None and scan["methods"].keys() != default.keys())):
                    raise ValueError(f"Changed references or methods at {location}")
                references.update({key: len(group) for key, group in groups.items()})
                for name in arms:
                    method = scan["methods"][name]
                    alarms = set(method["alarms"])
                    if len(alarms) != len(method["alarms"]):
                        raise ValueError(f"Duplicate alarms for {name} at {location}")
                    expected = dict(alerts=len(alarms), reference=len(cells), exact=len(cells.keys() & alarms),
                                    weak_reference=len(weak), weak_exact=len(weak & alarms),
                                    near_time_reference=len(near), near_time_exact=len(near & alarms),
                                    edge_reference=len(edge), edge_exact=len(edge & alarms))
                    counts = method.get("counts", {})
                    if any(counts[k] != v for k, v in expected.items() if k in counts):
                        raise ValueError(f"Changed reported counts for {name} at {location}")
                    hits[name].update({key: len(group & alarms) for key, group in groups.items()})
            for name in arms:
                for (stratum, label, region), n in references.items():
                    exact = hits[name][stratum, label, region]
                    rows.append(dict(panel=panel, budget=budget, method=name, stratum=stratum, bin=label,
                                     region=region, reference=n, exact=exact, exact_recall=exact / n if n else None))
    return rows


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def recover(root, refs, archive, drop):
    """Recover the paired March reference cells from the registered local inputs."""
    import numpy as np

    from module1.daylight_calibration import codes
    from module1.event_geometry_audit import power_bin
    from module1.observations import FULL_SIZE, Window, read_line_midpoints
    from module1.reference import load_points
    from module1.rule import parse_utc
    from module1.viirs_clear_support import sha256
    from module2 import polar_transfer, ranking_replay, seasonal_benchmark
    from module2.fhs_replay import verified_catalog
    from .inputs import bindings
    from .position import NEAR_SECONDS
    from .seasonal_positions import _checked_groups

    read = ranking_replay.read
    m3 = root.parent / "module3"
    cores = m3 / "data/cores"
    index = read(cores / "march.json")
    inventory = refs / "march_transfer_inventory.json"
    plan, other = (refs / name for name in ("march_transfer_windows.json", "noaa20_march_windows.json"))
    snpp, n20 = (refs / name for name in ("firms_202403_targets.json", "firms_noaa20_2024.json"))
    registration = root / "native/registration.json"
    prior = read(registration)
    sources = {p.name: sha256(p) for p in (cores / "march.json", inventory, plan, other, snpp, n20, registration,
                                          root / "native/paired.json", root / "native/spatiotemporal_fixed.json")}
    registered = dict(inventory=sources[inventory.name], primary=sources[plan.name], alternate=sources[other.name],
                      firms=[sources[snpp.name], sources[n20.name]], paired=sources["paired.json"],
                      fixed=sources["spatiotemporal_fixed.json"])
    day_sources, alt_sources = read(plan)["sources"]["day"], read(other)["sources"]
    if (prior["independent"] or any(prior[k] != v for k, v in registered.items())
            or day_sources["inventory"] != registered["inventory"] or day_sources["firms"] != registered["firms"][0]
            or alt_sources["parent"] != registered["primary"] or alt_sources["registry"] != registered["firms"][1]
            or index["inputs"] != bindings(root, refs)):
        raise ValueError("Changed March registration or frozen input bindings")

    def identity(key, case):
        return key, case["scan_utc"], Window(**case["window"])

    old = {identity(key, c): c for key, c, _, _ in ranking_replay.checkpoints(root)}
    plans = {"S-NPP": registered["primary"], "NOAA-20": registered["alternate"]}
    expected = {f"{sensor}_{phase}": 80 if phase == "day" else 76
                for sensor in plans for phase in ("day", "night")}
    if Counter(case["key"] for case in index["cases"]) != expected or len(old) != 312:
        raise ValueError("Expected the 312 scored March cores")
    for sensor, digest in plans.items():
        for phase in ("daylight", "night_consensus"):
            folder = "march" if sensor == "S-NPP" else "noaa20"
            if read(root / phase / folder / "audit.json")["plan_sha256"] != digest:
                raise ValueError(f"Different scored plan for {sensor}/{phase}")

    catalog = verified_catalog(read(snpp)["tables"])
    files = {"S-NPP": [p for p in catalog if p.name.startswith("viirs-snpp_")],
             "NOAA-20": polar_transfer.verified_files(n20, None)}
    scans = sorted(seasonal_benchmark.frozen_archive(SimpleNamespace(
        inventory=inventory, archive=archive, drop=drop, verify_bytes=False))[2], key=lambda scan: scan.start)
    scan_index = {s.start.isoformat(): i for i, s in enumerate(scans)}
    disk = Window(0, 0, FULL_SIZE, FULL_SIZE)
    times = np.stack([read_line_midpoints(s, disk) for s in scans])
    start, end = map(parse_utc, ("2024-03-19T00:00:00Z", "2024-03-29T00:00:00Z"))
    panels = {}
    for sensor, paths in files.items():
        by_cell = defaultdict(list)
        for point in load_points(paths, disk, "1050", start, end, "nominal-high", 0):
            by_cell[point.row * FULL_SIZE + point.col].append(point)
        for c in index["cases"]:
            panel, stamp = c["key"], c["scan_utc"]
            if panel.split("_")[0] != sensor:
                continue
            target = scan_index[stamp]
            scan, name, window = scans[target], c["name"], c["window"]
            checkpoint = old.pop(identity(panel, c))
            if (not start <= scan.start < end or scan.subpoint != "1050"
                    or (c["fine"], c["coarse"]) != (scan.fine.name, scan.coarse.name)
                    or any(c[k] != checkpoint[k] for k in ("fine", "coarse", "core", "region", "phase"))):
                raise ValueError(f"Different registered target {name}")
            path = cores / (name + ".npz")
            if sha256(path) != c["sha256"]:
                raise ValueError(f"Changed native array {name}")
            with np.load(path, allow_pickle=False) as data:
                native, common, positive = (data[k] for k in ("native", "common", "positive"))
                close, weak, edge = (data[k] for k in ("close_time", "weak", "edge"))
            for domain, section in ((native, "native"), (common, "common")):
                if codes(domain & positive, window) != checkpoint[section]["positives"]:
                    raise ValueError(f"Different scored {section} positive cells at {name}")
            native_positive = native & positive
            masks = (native, native_positive, native_positive & close, native_positive & weak)
            groups = _checked_groups(name, by_cell, times, target, *(set(codes(mask, window)) for mask in masks))
            official, cloud_edge = (set(codes(native_positive & mask, window)) for mask in (common, edge))
            labels = panels.setdefault(panel, {}).setdefault(stamp, {})
            if labels.keys() & groups.keys():
                raise ValueError(f"Duplicate scored reference cells at {name}")
            for code, (offset, members) in sorted(groups.items()):
                frp = sum(members.values())
                labels[code] = dict(frp_mw=frp if frp > 0 else None, frp_bin=POWER_BINS[power_bin(frp)],
                                    offset_s=offset, cloud_edge=code in cloud_edge, region=c["region"],
                                    common=code in official)
        for panel, stamps in panels.items():
            if panel.split("_")[0] != sensor:
                continue
            matched = Counter()
            for values in stamps.values():
                for value in values.values():
                    near = abs(value["offset_s"]) <= NEAR_SECONDS
                    frp = value["frp_mw"] or 0
                    for key in ("all", value["region"], power_bin(frp), "near_time" if near else "far_time",
                                "cloud_edge" if value["cloud_edge"] else "not_edge"):
                        matched[key, "reference"] += 1
                        matched[key, "common"] += value["common"]
            groups = ("all", *REGIONS, *POWER_BINS, "near_time", "far_time", "cloud_edge", "not_edge")
            if any(matched[k, d] != prior["panels"][panel].get(k, {}).get(d, 0)
                   for k in groups for d in ("reference", "common")):
                raise ValueError(f"Changed aggregate registration for {panel}")
            print(panel, len(stamps), "scans", matched["all", "reference"], "native VIIRS cells",
                  matched["all", "common"], "common VIIRS cells", flush=True)
    if old:
        raise ValueError("Scored checkpoints missing from March core index")
    return dict(independent=False, cores=312, inputs=sources, panels=panels)


def main():
    from module1.native_validation import save
    from module1.viirs_clear_support import sha256
    from module2.ranking_replay import read

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "refs", "archive", "drop"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    m3 = args.root.parent / "module3"
    derived, table = m3 / "data/strata.json", m3 / "strata.csv"
    if derived.exists() or table.exists():
        raise FileExistsError(f"Strata output already exists at {m3}")
    source = m3 / "data/features_march.json"
    published = read(source)
    if published["independent"] or published["lock"] != sha256(m3 / "feature_lock.json"):
        raise ValueError("Expected the locked retrospective March feature comparison")
    labels = recover(**vars(args))
    labels["inputs"].update(features_march=sha256(source), strata_code=sha256(Path(__file__)))
    rows = summarize(published["panels"], labels["panels"], (*ARMS, "released", "fhs"))
    save(derived, labels)
    write_csv(table, rows)
    print(f"Wrote {len(rows)} strata rows to {table}", flush=True)


if __name__ == "__main__":
    main()
