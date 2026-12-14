"""Calibrate local corroboration of weak daylight fire scores from two frozen detectors."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter

from . import daylight, daylight_calibration as calibration, local_calibration, local_evidence
from .control_calibration import fit_threshold
from .native_validation import save
from .viirs_clear_support import sha256


def margins(fields, observable, detector):
    profile, models = detector
    a, b = profile["selected"], profile["optical_comparator"]
    scores = daylight.score_maps(fields, observable, models)
    return scores[a["name"]] - a["cutoff"], scores[b["name"]] - b["cutoff"]


def combined(thermal, optical, radius, offset):
    """Require an optical seed in the neighborhood for any supplementary thermal center."""
    if radius not in (1, 2) or thermal.ndim != 2 or optical.shape != thermal.shape:
        raise ValueError("Expected aligned daylight margins and a one- or two-cell radius")
    seed = np.where(np.isfinite(optical), optical, -np.inf)
    nearby = maximum_filter(seed, size=2*radius+1, mode="constant", cval=-np.inf)
    thermal = np.where(np.isfinite(thermal), thermal, -np.inf)
    return np.maximum(seed, np.minimum(thermal + offset, nearby))


def predict(a, light, detector, policy):
    """Predict from an expanded window. No fire catalog, FHS or study-area mask is required."""
    fields = daylight.features(a, light)
    fields["protected"] = local_evidence.scores(a, "day", detector[0]["prior_model"])["protected"]
    first, second = margins(fields, a["eligible"], detector)
    score = combined(first, second, policy["radius"], policy["offset"])
    return score, daylight.thermal.alerts(score, policy["cutoff"], a["eligible"]), first, second


def run(args):
    if args.output.exists():
        raise FileExistsError("Do not replace a locked corroboration policy")
    detector = daylight.load_detector(args.day_profile)
    parent = detector[0]
    prior_path = args.season / "detector_lock.json"
    if (parent["parent"] != sha256(prior_path) or parent["calibration"] != sha256(Path(calibration.__file__))
            or parent["cache"] != sha256(args.cache / "index.json")):
        raise ValueError("Daylight fitting sources changed")
    batches, metadata = calibration.prepare(args, local_calibration.checked_profile(prior_path, args.land_zip))
    if metadata["inputs"] != parent["inputs"] or metadata["dates"] != parent["dates"]:
        raise ValueError("Use only the original daylight fitting cohorts")
    cal = [b for b in batches if b["stage"] == "calibration"]
    dev = [b for b in batches if b["stage"] == "development"]
    for b in cal + dev:
        a, o = margins(b, b["observable"], detector)
        b["scores"] = dict(thermal=a, optical=o, union=np.maximum(a, o))
    for name, policy in (("thermal", parent["selected"]), ("optical", parent["optical_comparator"])):
        if any(policy[k] != v for k, v in calibration.evaluate(dev, name, 0.).items()):
            raise ValueError(f"Frozen {name} operating point failed reproduction")
    trials = []

    def measure(name, radius, offset, calibrate):
        controls = {month: np.concatenate([b["scores"][name][b["background"]]
                    for b in cal if b["scan_utc"].startswith(month)]) for month in calibration.MONTHS}
        cutoff = max(0., *(fit_threshold(x, 1000)[0] for x in controls.values())) if calibrate else 0.
        if not np.isfinite(cutoff):
            return
        months = {}
        for month, values in controls.items():
            subset = [b for b in dev if b["scan_utc"].startswith(month)]
            months[month] = dict(calibration=len(values), calibration_alerts=int((values > cutoff).sum()),
                development=sum(int(b["background"].sum()) for b in subset),
                development_alerts=sum(int((b["scores"][name][b["background"]] > cutoff).sum()) for b in subset))
        within = all(x[stage] and x[stage + "_alerts"] * 1000 <= x[stage] for x in months.values()
                     for stage in ("calibration", "development"))
        result = calibration.evaluate(dev, name, cutoff)
        trials.append(dict(name=name, radius=radius, offset=offset, cutoff=cutoff, months=months,
                           within_budget=within, development=result))

    for name in ("thermal", "optical", "union"):
        measure(name, None, None, False)
    measure("union", None, None, True)
    for radius in (1, 2):
        for offset in (-.12, -.06, 0., .06, .12):
            name = f"adjacent_{radius}_{offset:+.2f}"
            for b in cal + dev:
                fields = b["scores"]
                fields[name] = combined(fields["thermal"], fields["optical"], radius, offset)
            measure(name, radius, offset, True)
    baseline = parent["selected"]
    choices = [r for r in trials if r["radius"] and r["within_budget"]
               and all(r["development"][k] >= baseline[k] for k in ("exact", "weak_exact", "one_cell", "edge_exact"))]
    if not choices:
        raise ValueError("No neighboring-support trial preserved the frozen primary development counts")

    def priority(row):
        m = row["development"]
        return m["weak_exact"], m["exact"], m["one_cell"], -m["background_alerts"], -row["radius"]

    selected = max(choices, key=priority)
    exclude = calibration.shared.reference_cells(b for b in batches if b["stage"] != "development")
    sensitivity = calibration.evaluate(dev, selected["name"], selected["cutoff"], exclude=exclude, radius=1)
    save(args.output, dict(parent=sha256(args.day_profile), source=sha256(Path(__file__)),
        selected=selected, development_without_neighboring_training_cells=sensitivity, trials=trials,
        scope="Supplementary hypothesis after inspecting S-NPP transfer results. No replacement of the frozen "
              "daylight candidates. Assess only on the separately registered NOAA-20 March panel. "
              "The underlying scores can predate this policy; it is not an independent promotion test.",
        transfer_plan=sha256(args.transfer_plan)))
    print(selected, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("season", "refs", "cloud-dir", "land-zip", "cache", "day-profile", "transfer-plan", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    run(cli.parse_args())
