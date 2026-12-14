"""Experimental fallback for a clear center without a valid 15-by-15 thermal background."""

import numpy as np

from .context_detector import aggregate, counts
from .control_calibration import fit_threshold
from .rule import median, parent_to_child


def recovery_scores(a):
    """Try distant clean controls and temperature-matched clear controls without opening cloudy centers."""
    fine, coarse = a["fine"], a["coarse"]
    bt = fine[0] * 20 + 295
    longwave = parent_to_child(coarse[0] * 20 + 285)
    clear = (fine[11] > 0) & (bt < 400) & (longwave < 339)
    target = a["eligible"] & ~np.isfinite(a["spatial"])
    ring = np.ones((27, 27), dtype=bool)
    ring[12:15, 12:15] = False
    y, x = np.nonzero(target)
    fields = {name: np.full(bt.shape, -np.inf, dtype="f4") for name in ("wide", "matched")}

    def patches(values):
        padded = np.pad(values, 13, constant_values=np.nan)
        return np.lib.stride_tricks.sliding_window_view(padded, ring.shape)

    temperature = patches(np.where(clear, bt, np.nan))
    terrain = patches(longwave)
    clean = patches(parent_to_child(coarse[4]))
    for i in range(0, len(y), 512):
        pos = y[i:i+512], x[i:i+512]
        mid = temperature[pos][:, ring]
        far = terrain[pos][:, ring]
        # Each comparison uses only observed neighbors. No temperature is inferred through cloud.
        for name, include in (("wide", clean[pos][:, ring] == 1),
                              ("matched", np.abs(far - longwave[pos][:, None]) <= 3)):
            use = include & np.isfinite(mid)
            enough = use.sum(axis=1) >= 16
            if not enough.any():
                continue
            loc = pos[0][enough], pos[1][enough]
            neighbors = np.where(use[enough], mid[enough], np.nan)
            contrast = neighbors - far[enough]
            center = median(neighbors, 1)
            spectral = median(contrast, 1)
            heat = bt[loc] - center
            excess = bt[loc] - longwave[loc] - spectral
            z = heat / np.maximum(1.5, 1.4826 * median(np.abs(neighbors - center[:, None]), 1))
            diff = excess / np.maximum(1.25, 1.4826 * median(np.abs(contrast - spectral[:, None]), 1))
            fields[name][loc] = np.where((heat > 0) & (excess > 0), .5*z + .5*diff, -np.inf)
    return fields


def compare(samples, spec):
    """Reserve calibration budget for recovery. Report every trial including the unchanged detector."""
    pick = spec["selected"]
    cal, dev = samples["calibration"], samples["development"]
    controls = np.concatenate([v["main"][a["background"]] for a, v in cal])
    if len(controls) != pick["calibration_cells"] or int((controls > pick["cutoff"]).sum()) != pick["calibration_alerts"]:
        raise ValueError("Calibration support differs from the frozen detector")
    for reserve in (0, 5, 10, 25, 50, 75, 100, 150, 250, 400, 500, 750):
        rate = min(pick["ppm"], 1000 - reserve)
        main_cutoff, _ = fit_threshold(controls, rate)
        if not reserve and main_cutoff != pick["cutoff"]:
            raise ValueError("Failed to reproduce original cutoff")
        for route in (("off",) if not reserve else ("wide", "matched")):
            if reserve:
                scores = np.concatenate([v[route][a["background"]] for a, v in cal])
                threshold, _ = fit_threshold(scores, reserve)
                extra = int((scores > threshold).sum())
            else:
                threshold, extra = np.inf, 0
            cal_alerts = int((controls > main_cutoff).sum()) + extra
            if cal_alerts * 1000 > len(controls):
                raise ValueError("Joint calibration budget exceeded")
            metrics = []
            for a, fields in dev:
                active = fields["main"] > main_cutoff
                if reserve:
                    active |= fields[route] > threshold
                row = counts(active, a)
                row.update(weak_exact=int((active & a["weak"]).sum()),
                           edge_exact=int((active & a["positive"] & a["edge"]).sum()),
                           missing_background_exact=int((active & a["positive"] & ~np.isfinite(a["spatial"])).sum()))
                metrics.append(row)
            totals = aggregate(metrics)
            yield dict(route=route, main_ppm=rate, reserve_ppm=reserve, main_cutoff=main_cutoff,
                       recovery_cutoff=float(threshold) if np.isfinite(threshold) else None,
                       calibration_alerts=cal_alerts, calibration_background=len(controls), **totals,
                       within_budget=totals["background_alerts"] * 1000 <= totals["background"])
