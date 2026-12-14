"""Read-only checks of scored raw L1/CLM/FHS bytes, model date roles and projection controls."""

import argparse
from collections import Counter
from pathlib import Path

from module1 import consensus, observations, rule, temporal_inference
from module1.native_validation import save
from module1.viirs_clear_support import sha256
from module2 import ranking_replay, regional_samples


def dates(source,followup):
    folder = source/"data/experiments/ch07_r1/_inputs/research-r1-v3"
    split = ranking_replay.read(folder/"split.json")
    manifest = source/"results/sr/stage3-confirmation-20261009-v1/STAGE3_FINAL_SELECTION.json"
    frozen = ranking_replay.read(manifest)["normalization_and_role_bindings"]["contract"]
    aux = followup/"results/multiband/training/C13/edsr-B0-C-s17/RUN_IDENTITY.json"
    binding = ranking_replay.read(aux)["data_binding"]
    if split["split_sha256"] != frozen["split_sha256"]:
        raise ValueError("C07 split changed")
    info = {}
    for role in ("train","calibration"):
        path = folder/(role+"-patches.json")
        patches = ranking_replay.read(path)
        pairs = {r["pair_id"] for r in split["roles"][role]}
        dates = sorted({r["date"] for r in split["roles"][role]})
        if (patches["split_sha256"]!=split["split_sha256"] or binding[role+"_plan_sha256"]!=sha256(path)
                or pairs!={r["pair_id"] for r in patches["patches"]}
                or not all(d.startswith("2026-03") for d in dates)):
            raise ValueError("Unverified training or calibration split")
        info[role] = dict(dates=dates,pairs=len(pairs),patches=len(patches["patches"]),sha256=sha256(path))
    return dict(roles=info,split=split["split_sha256"],guard_minutes=split["guard_minutes"],
                manifest=sha256(manifest),c13=sha256(aux))


def run(root,refs,source,followup,drop):
    out = root.parent/"module3"
    archive = {}
    model = dates(source,followup)
    for cohort,inventory in (("march",refs/"march_transfer_inventory.json"),
                             ("season",root/"local_evidence/inventory.json")):
        index = ranking_replay.read(out/"data/cores"/(cohort+".json"))
        files = ranking_replay.read(inventory)["files"]
        pairs = {row[k] for row in index["cases"] for k in ("fine","coarse")}
        stamps = {p.split("_")[-4] for p in pairs}
        dates_used = sorted({c["scan_utc"][:10] for c in index["cases"]})
        if not all(d[:4]=="2024" for d in dates_used) or len(pairs)!=2*len(stamps):
            raise ValueError("Unregistered cohort or mismatched pairs")
        counts = Counter()
        total = 0
        for relative,desc in sorted(files.items()):
            p = (drop/relative).resolve()
            if p.name.split("_")[-4] not in stamps:
                continue
            if (not p.is_relative_to(drop.resolve()) or sha256(p)!=desc["sha256"]
                    or (desc["kind"].startswith("FDI_") and p.name not in pairs)):
                raise ValueError(f"Different input: {p.name}")
            counts.update([desc["kind"]])
            total += desc["size"]
            if counts.total()%40 == 0:
                print(cohort,counts.total(),round(total/1e9,2),flush=True)
        if counts != Counter({k:len(stamps) for k in ("FDI_2000M","FDI_4000M","CLM","FHS")}):
            raise ValueError("Incomplete scene")
        archive[cohort] = dict(scans=len(stamps), dates=dates_used, count=counts, bytes=total, inventory=sha256(inventory))
    code = {m.__name__:sha256(Path(m.__file__)) for m in (
        consensus,observations,rule,temporal_inference,ranking_replay,regional_samples)}
    save(out/"audit.json",dict(source=sha256(Path(__file__)),targets=archive,super_resolution=model,
                              code=code,scope="Target acquisitions only. Archived histories reused from the native "
                              "frozen arrays with four observed-lag flags. No sealed fire labels."))
    print(archive,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("root","refs","source","followup","drop"):
        cli.add_argument("--"+name,type=Path,required=True)
    run(**vars(cli.parse_args()))
