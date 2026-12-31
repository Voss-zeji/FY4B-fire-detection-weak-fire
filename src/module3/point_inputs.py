"""Cache native 2 km features on the already scored March 2026 rectangles."""

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from module1 import consensus, daylight, night_consensus, shortlist, temporal_inference
from module1.native_validation import save
from module1.observations import FULL_SIZE, Window, clm_scan_key, index_clm, index_scans, read_tile
from module1.rule import parse_utc
from module1.viirs_clear_support import sha256
from module2 import daylight_channels, paired_metrics, published_windows
from module2.ranking_replay import read
from module2.regional_samples import clouds


def folder(root):
    return root.parent / "module3/data/point_inputs"


def registered(root, refs):
    splits = read(refs / "splits.json")["windows"]
    rows = [(r, Path(r["sample"]), r["sample_sha256"], r["cohort"], {}) for r in splits]
    for r in read(refs / "regional_windows.json")["windows"]:
        if r["cohort"] not in ("calibration", "development"):
            continue
        path = refs / "data/regions" / parse_utc(r["scan_utc"]).strftime("%Y%m%d_%H%M.npz")
        receipt = read(path.with_suffix(".json"))
        published_windows.require_same(r, receipt)
        rows.append((r, path, receipt["sha256"], "regional_" + r["cohort"], dict(case=r, clm=receipt["clm_sha256"])))
    audit = read(root / "native/transfer_202603.json")
    for r in audit["records"]:
        path = root / "native/data/registered_windows" / parse_utc(r["scan_utc"]).strftime("%Y%m%d_%H%M.npz")
        entry = audit["files"][path.name]
        receipt_path = path.with_suffix(".json")
        if sha256(receipt_path) != entry["receipt"]:
            raise ValueError(f"Changed published window receipt: {path.name}")
        receipt = read(receipt_path)
        key = {k: r[k] for k in ("scan_utc", "phase", "window", "region")}
        published_windows.require_same(key, receipt["entry"]["case"])
        if receipt["entry"]["group"] != r["group"] or receipt["sha256"] != entry["arrays"]:
            raise ValueError(f"Changed published window registration: {path.name}")
        check = dict(receipt["entry"], released=r["methods"]["equal"]["released"])
        rows.append((r, path, entry["arrays"], r["group"], check))
    expected = dict(train=36, calibration=12, holdout=18, regional_calibration=4,
                    regional_development=4, **published_windows.GROUPS)
    if Counter(group for _, _, _, group, _ in rows) != expected:
        raise ValueError("Incomplete published March 2026 roster")
    result = []
    for r, path, digest, group, check in rows:
        stamp = r["scan_utc"]
        if not stamp.startswith("2026-03-") or (stamp[8:10] >= "26") != ("released" in check):
            raise ValueError(f"Unexpected window date: {stamp}")
        name = daylight_channels.cache_key(stamp, r["window"])
        c = dict(name=name, scan_utc=stamp, window=r["window"], stage=group, phase=r["phase"],
                 region=r.get("region"), key="year2026_" + r["phase"])
        result.append((c, path, digest, check))
    if len({c["name"] for c, *_ in result}) != len(result):
        raise ValueError("Duplicate registered rectangle")
    return sorted(result, key=lambda row: (row[0]["stage"] != "train", row[0]["name"]))


def binding(root, refs):
    paths = (Path(__file__), refs / "splits.json", refs / "regional_windows.json",
             root / "native/transfer_202603.json", root / "native/shortlist_lock.json",
             root / "202603_native/input_inventory.csv")
    return {p.name: sha256(p) for p in paths}


def checked(path, case, source, inputs):
    receipt = read(path.with_suffix(".json"))
    if receipt != dict(case=case, source=source, inputs=inputs, sha256=sha256(path)):
        raise ValueError(f"Changed March 2026 point cache: {path.name}")
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def roster(root, refs, *, train_only=False):
    inputs = binding(root, refs)
    for c, _, digest, _ in registered(root, refs):
        if not train_only or c["stage"] == "train":
            path = folder(root) / (c["name"] + ".npz")
            yield c, checked(path, c, digest, inputs)


def observations(c, a, scan, mask, deployment):
    window = Window(**c["window"])
    tile = read_tile(scan, window)
    valid = a["eligible"]
    parent = valid.reshape(window.height // 2, 2, window.width // 2, 2).any((1, 3))
    for observed, cached, support, offset in ((tile.c07.temperature, a["fine"][0], valid, 295),
                                               (tile.c13.temperature, a["coarse"][0], parent, 285)):
        normalized = np.clip((observed[support] - offset) / 20, -12, 12)
        if not np.allclose(normalized, cached[support], atol=1e-5):
            raise ValueError(f"Misregistered thermal fields: {c['name']}")
    if "edge" not in a:
        a["edge"] = clouds(mask, window)[-1]
    _, _, models, day, night, _ = deployment
    if c["phase"] == "day":
        if "physical" in a:
            a["hot"] = a["physical"]
        a["reflectance"] = daylight_channels.reflectance(scan, window)
        original = daylight.detect(a, a["reflectance"], day)[0]
        profile = day[0]
    else:
        original = night_consensus.detect(a, night[0]["selected"], night[1])[0]
        profile = night[0]
    if "weak" not in a:
        a["weak"] = (a["frp"] > 0) & (a["frp"] < 10)
    arrays = {k: a[k] for k in ("eligible", "temporal", "edge", "weak", "positive", "background")}
    if "frp" in a:
        arrays["frp"] = a["frp"]
    arrays.update(consensus.components(a, c["phase"], original, models), native=valid,
                  released=temporal_inference.released_mask(a, valid, original, c["phase"], profile),
                  temperature=tile.c07.temperature)
    arrays.update({"c13_" + k: v for k, v in vars(tile.c13).items()})
    return arrays


def prepare(root, refs, archive, cloud_dir, *, train_only=False):
    torch.set_num_threads(1)
    inputs = binding(root, refs)
    deployment = shortlist.load(root)
    scans = {s.start.isoformat(): s for s in index_scans(archive) if s.subpoint == "1050"}
    masks = index_clm(cloud_dir)
    with (root / "202603_native/input_inventory.csv").open(encoding="utf-8-sig", newline="") as stream:
        inventory = {(r["subpoint"], r["scan_start"], r["scan_end"]): r for r in csv.DictReader(stream)}
    dest = folder(root)
    dest.mkdir(parents=True, exist_ok=True)
    for c, source, digest, prior in registered(root, refs):
        if train_only and c["stage"] != "train":
            continue
        path = dest / (c["name"] + ".npz")
        if path.with_suffix(".json").is_file():
            checked(path, c, digest, inputs)
            continue
        if sha256(source) != digest:
            raise ValueError(f"Changed registered arrays: {source.name}")
        scan = scans[c["scan_utc"]]
        key = clm_scan_key(scan)
        mask = masks[key]
        receipt = inventory[key]
        assets = ((scan.fine, archive, "l1_2km"), (scan.coarse, archive, "l1_4km"), (mask, cloud_dir, "clm"))
        if receipt["pair_status"] != "paired" or any(
                asset.stat().st_size != int(receipt[tag + "_bytes"])
                or asset.parent.relative_to(base).as_posix() != receipt[tag + "_parent"]
                for asset, base, tag in assets):
            raise ValueError(f"Changed registered source identity: {c['scan_utc']}")
        if prior and (sha256(mask) != prior["clm"] or any(
                prior["case"][k] != p.name for k, p in zip(("fine", "coarse", "clm"), (scan.fine, scan.coarse, mask)))):
            raise ValueError(f"Changed published L1/CLM identities: {c['name']}")
        with np.load(source, allow_pickle=False) as data:
            original = dict(data)
        arrays = observations(c, original, scan, mask, deployment)
        if "released" in prior:
            replay = paired_metrics.measure({"released": arrays["released"]}, original, arrays["native"])["released"]
            if any(replay[k] != prior["released"][k] for k in replay):
                raise ValueError(f"Changed released detection counts: {c['name']}")
        with TemporaryDirectory(dir=dest) as tmp:
            part = Path(tmp) / path.name
            np.savez_compressed(part, **arrays)
            save(part.with_suffix(".json"), dict(case=c, source=digest, inputs=inputs, sha256=sha256(part)))
            part.replace(path)
            part.with_suffix(".json").replace(path.with_suffix(".json"))
        print(c["stage"], c["name"], int(arrays["released"].sum()), flush=True)


def compare(root, refs, control_path):
    from module1.compare import one_cell_hits

    counts = defaultdict(lambda: defaultdict(set))
    for c, a in roster(root, refs):
        win = Window(**c["window"])
        group = counts[c["scan_utc"], c["phase"], c["stage"]]
        for name, flag in (("detections", a["released"]), ("weak", a["weak"] & a["positive"]),
                           ("background", a["background"]), ("edge", a["edge"]), ("positive", a["positive"])):
            y, x = np.where(flag & a["native"])
            group[name].update(((y + win.row) * FULL_SIZE + x + win.col).tolist())
    with control_path.open(encoding="utf8") as stream:
        for r in csv.DictReader(stream):
            if r["method"] != "initial" or not r["scan_utc"].startswith("2026-03-"):
                continue
            key = r["scan_utc"], r["phase"], r["group"]
            group = counts.pop(key)
            selected, weak, background = (group[k] for k in ("detections", "weak", "background"))
            xy = [np.column_stack(divmod(np.array(sorted(cells), dtype=int), FULL_SIZE)) for cells in (weak, selected)]
            expected = dict(detections=len(selected), weak=len(weak), background=len(background),
                            exact=len(selected & weak), near=one_cell_hits(*xy),
                            background_hits=len(selected & background), edge_weak=len(weak & group["edge"]),
                            edge_exact=len(weak & selected & group["edge"]),
                            unresolved=len(selected - background - group["positive"]))
            if any(r[k] != str(n) for k, n in expected.items()):
                raise ValueError(f"Changed historical replay: {key}")
    if counts:
        raise ValueError("Published replay missing March 2026 windows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "refs", "archive", "cloud-dir"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--compare", type=Path, help="Optional published period_replay.csv control")
    args = parser.parse_args()
    if args.train_only and args.compare:
        parser.error("Comparison requires the complete roster")
    prepare(args.root, args.refs, args.archive, args.cloud_dir, train_only=args.train_only)
    if args.compare:
        compare(args.root, args.refs, args.compare)
        print("March 2026 historical initial control matched", flush=True)


if __name__ == "__main__":
    main()
