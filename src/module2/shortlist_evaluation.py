"""Compare the locked top-8K selector and FHS separately against VIIRS and MODIS."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from module1 import consensus, daylight, local_calibration, night_consensus, shortlist
from module1 import temporal_detection, temporal_inference
from module1.compare import one_cell_hits
from module1.daylight_calibration import codes
from module1.native_validation import save
from module1.observations import FULL_SIZE, Window, clm_scan_key
from module1.viirs_clear_support import sha256
from . import diagnostic_samples, paired_metrics, ranking_replay as replay, seasonal_benchmark as season


def reviewed_seasons(args, day, night):
    """Same published April/July rectangles, including dates used for model development."""
    args.season, args.cache = args.root/"local_evidence", args.root/"daylight/data"
    args.inventory = args.season/"inventory.json"
    args.verify_bytes = False
    plan, folder = args.season/"windows.json", args.season/"seasonal"
    if replay.read(plan)["sources"]["inventory"] != sha256(args.inventory):
        raise ValueError("Seasonal input inventory changed")
    _, _, scans, _, products = season.frozen_archive(args)
    by_time = {s.start.isoformat(): s for s in scans}
    prior = local_calibration.checked_profile(args.season/"detector_lock.json", args.land_zip)
    dark = replay.read(args.root/"night_consensus/detector_lock.json")
    catalog = replay.read(args.inventory)["files"]
    for phase, parent in (("night", dark), ("day", day[0])):
        def key(case):
            return case["scan_utc"], Window(**case["window"])
        remaining = {key(c):i for i,c,_ in diagnostic_samples.reviewed_cases(folder, plan, phase)}
        for c, a, stage in temporal_detection.samples(args, prior, phase, parent):
            if c["scan_utc"].startswith("2026"):
                continue
            idx = remaining.pop(key(c))
            old = replay.read(folder/"data"/f"{idx:03d}.json")["case"]
            scan = by_time[c["scan_utc"]]
            path = products[clm_scan_key(scan)]
            if path.name != c["fhs"] or sha256(path) != catalog[path.relative_to(args.drop).as_posix()]["sha256"]:
                raise ValueError("Changed seasonal product")
            fhs, good = season.read_fhs(path, scan, Window(**c["window"]))
            common = a["eligible"] & a["owned"] & good
            original = (daylight.detect(a, a["reflectance"], day)[0] if phase == "day"
                        else night_consensus.detect(a, night[0]["selected"], night[1])[0])
            yield "season_"+phase, dict(old, stage=stage), dict(
                a, common=common, fhs=common & fhs, frozen_score=original)
        if remaining:
            raise ValueError("Incomplete seasonal replay")


def march(root):
    fixed = replay.read(root/"native/spatiotemporal_fixed.json")
    if fixed["prior"] != sha256(root/"native/paired.json"):
        raise ValueError("Different paired evaluation")
    for key, case, path, checksum in replay.checkpoints(root):
        if fixed["cache"][path.name] != sha256(path):
            raise ValueError("Changed March array")
        yield key, case, replay.verified(path, checksum)


def compare_core(c, a, maps, domain, reference, comparator, policy):
    k = int(reference.sum())
    phase, window = c["phase"], c["window"]
    spec = policy["shortlist"][phase]
    ids, ranks, x = shortlist.features(a, phase, maps, policy["phases"][phase]["scale"], domain, k)
    values = shortlist.scores(ranks, x, k, spec["models"])
    flags = {name:shortlist.top(ids, v, k, domain) for name,v in values.items()}
    chosen = flags[spec["selected"]]
    flags[comparator] = reference
    methods = paired_metrics.measure(flags, a, domain)
    positions = {name:codes(mask, window) for name,mask in flags.items()}
    labels = codes(domain & a["positive"], window)
    old = c["common" if comparator == "fhs" else "native"]
    if (old["positives"] != labels or np.any(reference & ~domain) or
            any(v["alerts"] != k for v in methods.values()) or
            (comparator == "fhs" and (old["alarms"]["fhs"] != positions["fhs"] or
                                      old["methods"]["fhs"] != methods["fhs"]))):
        raise ValueError("Changed reference, official points or budget")
    # Attribution follows the decisions. Positions and catalog labels never enter the selector.
    pool = np.zeros_like(domain)
    pool.flat[ids] = True
    deep = np.zeros_like(domain)
    deep.flat[ids[(ranks > k).all(axis=1)]] = True
    modis = domain & a["modis"]
    weak = domain & a["positive"] & a["weak"]
    audit = Counter(cores=1, pool=len(ids), alerts=k, shared=int((chosen & reference).sum()),
                    selected_deep=int((chosen & deep).sum()), exact_deep=int((chosen & deep & a["positive"]).sum()))
    for name, truth in (("viirs", domain & a["positive"]), ("weak", weak), ("modis", modis)):
        audit.update({name+"_shared":int((chosen & reference & truth).sum()),
                      name+"_new":int((chosen & ~reference & truth).sum()),
                      name+"_lost":int((~chosen & reference & truth).sum()),
                      name+"_pool":int((truth & pool).sum()),
                      name+"_ceiling":min(k, int((truth & pool).sum())),
                      name+"_zero_budget":0 if k else int(truth.sum())})
    return dict(scan_utc=c["scan_utc"], phase=phase, region=c["region"], audit=audit,
                stage=c.get("stage","retrospective"), modis=codes(modis, window),
                part=dict(methods=methods, positives=labels, alarms=positions))


def scan_counts(items):
    record = season.merge_scan(items, "part")
    def xy(cells):
        return np.column_stack(divmod(np.asarray(cells, dtype=np.int64), FULL_SIZE))
    refs = [v for item in items for v in item["modis"]]
    for name, row in record["methods"].items():
        alerts = [v for item in items for v in item["part"]["alarms"][name]]
        if len(set(refs)) != row["modis_reference"]:
            raise ValueError("Duplicate MODIS cell in the same scan")
        row["modis_one_cell"] = one_cell_hits(xy(refs), xy(alerts))
    return record


def report(cases, selected, comparator, control=None):
    groups = defaultdict(list)
    audit = Counter()
    for c in cases:
        groups[c["scan_utc"]].append(c)
        audit.update(c["audit"])
    records = [scan_counts(v) for v in groups.values()]
    summary = paired_metrics.summarize(records, candidate=selected, baseline=comparator)
    methods = summary["methods"]
    if control:
        if (any(methods[comparator][k] != v for k,v in control["methods"][comparator].items())
                or audit["pool"] != control["capacity"]["totals"]["k8_size"]
                or audit["viirs_ceiling"] != control["capacity"]["totals"]["k8_exact"]
                or audit["weak_ceiling"] != control["capacity"]["totals"]["k8_weak"]):
            raise ValueError("Did not reproduce published comparator or candidate capacity")
    details = {}
    for tag in ("date", "region", "stage"):
        rows = defaultdict(lambda:defaultdict(Counter))
        for stamp, items in groups.items():
            names = {i[tag] if tag != "date" else stamp[:10] for i in items}
            for group in names:
                subset = [i for i in items if tag == "date" or i[tag] == group]
                rec = scan_counts(subset)
                for method in (selected, comparator):
                    value = rec["methods"][method]
                    rows[group][method].update({k:value[k] for k in (
                        "alerts","reference","exact","one_cell","background_alerts","weak_reference",
                        "weak_exact","modis_reference","modis_exact","modis_one_cell")})
        details[tag] = rows
    print(comparator, selected, {name:(v["alerts"],v["exact"],v["weak_exact"],v["one_cell"],
          v["background_alerts"],v["modis_exact"]) for name,v in methods.items()}, flush=True)
    return dict(selected=selected, comparator=comparator, audit=audit, methods=methods, groups=details,
                dates=summary["n_dates"], scans=len(records), bootstrap=summary["bootstrap"],
                paired=summary["paired_differences"][comparator]["rates"])


def run(args):
    torch.set_num_threads(1)
    out = args.root/"native/shortlist.json"
    if out.exists():
        raise FileExistsError(out)
    _, policy, models, day, night, digest = shortlist.load(args.root)
    old = args.root/"native/alert_capacity.json"
    controls = replay.read(old)["panels"]
    tables = {}
    for source in (reviewed_seasons(args, day, night), march(args.root)):
        panels = defaultdict(list)
        for key, c, a in source:
            phase = c["phase"]
            raw = a["frozen_score"]
            maps = consensus.components(a, phase, raw, models)
            panels[key, "fhs"].append(compare_core(c, a, maps, a["common"], a["fhs"], "fhs", policy))
            if key in controls:
                domain = a["eligible"] & a["owned"]
                mask = temporal_inference.released_mask(a, domain, raw, phase, (day if phase=="day" else night)[0])
                panels[key, "released"].append(compare_core(c, a, maps, domain, mask, "released", policy))
            if len(panels[key, "fhs"]) % 20 == 0:
                print(key, len(panels[key, "fhs"]), flush=True)
        for (key, comp), cases in panels.items():
            print(key, flush=True)
            selected = policy["shortlist"][cases[0]["phase"]]["selected"]
            control = controls.get(key, {}).get("fhs" if comp=="fhs" else "native")
            tables.setdefault(key, {})[comp] = report(cases, selected, comp, control)
    save(out, dict(lock=digest, source=sha256(Path(__file__)), capacity=sha256(old),
        seasonal=sha256(args.season/"windows.json"), panels=tables, independent=False,
        scope="Published March 2024 VIIRS panels and known April/July 2024 S-NPP windows. "
              "Separate MODIS high-confidence support, never pooled across panels. "
              "Released quotas use native support. Official counts apply only to same-domain retrospective scoring."))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "refs", "archive", "drop", "cloud-dir", "land-zip"):
        cli.add_argument("--"+key, required=True, type=Path)
    run(cli.parse_args())
