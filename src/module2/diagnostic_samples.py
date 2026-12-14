"""Rebuild pixel-level diagnostics only for previously scored native cores."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from module1.local_calibration import checked_profile
from module1.observations import FULL_SIZE, Window, clm_scan_key
from module1.viirs_clear_support import sha256
from .fhs_replay import input_parser, subset_catalog, verified_catalog
from .paired_metrics import measure
from .regional_samples import sample
from .seasonal_benchmark import catalog_mask, core_domain, digests, frozen_archive


def reviewed_cases(folder, plan, phase):
    """Require a completed evaluation. Do not expose unseen or skipped test inputs."""
    receipt = json.loads((folder / "audit.json").read_bytes())
    digest = sha256(plan)
    if receipt["plan_sha256"] != digest or not receipt["tables_sha256"]:
        raise ValueError("Mismatched evaluation receipt")
    for name, expected in receipt["tables_sha256"].items():
        if sha256(folder / name) != expected:
            raise ValueError(f"Published counts changed: {name}")
    cases = json.loads(plan.read_bytes())["cases"]
    for i, (case, meta) in enumerate(zip(cases, receipt["cores"], strict=True)):
        if not all(meta[k] == v for k, v in case.items()):
            raise ValueError("Scored core identity changed")
        if case["phase"] == phase and meta["status"] == "scored":
            yield i, case, meta


def cached_arrays(folder, i, digest):
    path = folder / "data" / f"{i:03d}.npz"
    receipt = json.loads(path.with_suffix(".sha256").read_bytes())
    if receipt != dict(plan=digest, cache=sha256(path), extractor=sha256(Path(__file__))):
        raise ValueError(f"Invalid diagnostic sample {path}")
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def check_counts(folder, i, digest, case, arrays):
    """Check all earlier native decisions against the reconstructed reference support."""
    previous = json.loads((folder / "data" / f"{i:03d}.json").read_bytes())
    record = previous["case"]
    if previous["plan"] != digest or not all(record[k] == v for k, v in case.items()):
        raise ValueError("Unrelated core checkpoint")
    native = record["native"]
    win = Window(**case["window"])
    flags = {}
    for name, codes in native["alarms"].items():
        y, x = divmod(np.asarray(codes, dtype=np.int64), FULL_SIZE)
        mask = np.zeros_like(arrays["eligible"])
        mask[y - win.row, x - win.col] = True
        flags[name] = mask
    if measure(flags, arrays, arrays["owned"]) != native["methods"]:
        raise ValueError(f"Reference or background disagreement in core {i}")


def extract(args):
    folder = args.output
    checked_profile(args.profile, args.land_zip)
    archive = frozen_archive(args)
    view, cloud, scans, masks, _ = archive
    if json.loads(args.plan.read_bytes())["sources"] != digests(args, scans[0]):
        raise ValueError("Changed diagnostic dependencies")
    tables = verified_catalog(json.loads(args.targets.read_bytes())["tables"], args.catalog_root)
    digest = sha256(args.plan)
    by_time = {s.start.isoformat(): s for s in scans}
    cases = list(reviewed_cases(folder, args.plan, args.phase))
    if not cases:
        raise ValueError("No previously scored cores for this phase")
    with TemporaryDirectory(prefix="fy4-diagnose-") as tmp:
        subsets = {}
        for i, case, meta in cases:
            path = folder / "data" / f"{i:03d}.npz"
            receipt = path.with_suffix(".sha256")
            if receipt.exists():
                check_counts(folder, i, digest, case, cached_arrays(folder, i, digest))
                continue
            scan = by_time[case["scan_utc"]]
            date = scan.start.date()
            if date not in subsets:
                dest = Path(tmp) / date.isoformat()
                dest.mkdir()
                subsets[date] = subset_catalog(tables, dest, date)
            config = SimpleNamespace(archive=view, cloud_dir=cloud, land_zip=args.land_zip,
                                     modis_zip=subsets[date]["modis"])
            _, a = sample(case, config, [subsets[date]["viirs-snpp"]], scans, masks)
            if sha256(masks[clm_scan_key(scan)]) != meta["clm_sha256"]:
                raise ValueError("Changed cloud mask")
            a["owned"] = core_domain(a["eligible"].shape, Window(**case["window"]),
                                     Window(**case["core"])) & catalog_mask(a, args.countries)
            check_counts(folder, i, digest, case, a)
            with TemporaryDirectory(dir=path.parent) as pending:
                scratch = Path(pending) / path.name
                np.savez_compressed(scratch, **a)
                cache = sha256(scratch)
                if path.exists():
                    if sha256(path) != cache:
                        raise FileExistsError(f"Unrelated diagnostic arrays: {path}")
                else:
                    scratch.rename(path)
                info = Path(pending) / receipt.name
                info.write_text(json.dumps(dict(plan=digest, cache=cache, extractor=sha256(Path(__file__)))))
                info.rename(receipt)
            print(i, case["scan_utc"], "verified", flush=True)


if __name__ == "__main__":
    cli = input_parser(__doc__)
    for key in ("countries", "profile", "thermal-profile", "inventory", "plan"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--phase", choices=("day", "night"), required=True)
    cli.add_argument("--verify-bytes", action="store_true")
    extract(cli.parse_args())
