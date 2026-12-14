"""Post-hoc signal checks and equal-count FHS comparisons. Never used for training or selection."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image
import torch

from module1 import shortlist
from module1.observations import FULL_SIZE
from module1.rule import parent_to_child
from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import guided_background, inputs, report, target_cloud, target_metrics, weak_target


PLATFORMS = ("S-NPP", "NOAA-20")
WIDTH_MM = 183
NAMES = ("C07", "C07 anomaly", "local spectral residual", "q")
EXAMPLES = {"S-NPP_day_053": (468, 2861), "NOAA-20_day_210": (1778, 2375)}


def percentile(values, foreground, background):
    """Percent of same-tile catalogue backgrounds ranked below each reference, half credit for ties."""
    controls = np.sort(values[background])
    targets = values[foreground]
    if not len(controls) or not np.isfinite(controls).all() or not np.isfinite(targets).all():
        raise ValueError("A foreground or same-tile reference distribution is missing")
    left = np.searchsorted(controls, targets, side="left")
    right = np.searchsorted(controls, targets, side="right")
    return 50. * (left + right) / len(controls)


def thermal_ranks(a, guide, foreground):
    valid = a["eligible"]
    bg = a["native"] & a["background"]
    if np.any(bg & foreground) or np.any((bg | foreground) & ~valid):
        raise ValueError("Non-exclusive labels or invalid observations")
    band = inputs.restore(a, "c13_")
    cubic = guided_background.reconstruct(band, a["temporal"], guide)["cubic"]
    t13 = np.where(np.isfinite(cubic), cubic, parent_to_child(band.temperature))
    t07 = a["temperature"]
    # Compare two simpler anomalies against the very same ordinary heat feature, not the cloud head.
    local, support = weak_target.annulus(t07, valid)
    anomaly = np.where(support >= 7.99, t07-local, 0.)
    delta = np.where(valid, t07-t13, 0.).astype(float)
    average, _ = weak_target.annulus(delta, valid)
    baseline = t13 + np.where(support >= 7.99, average, delta)
    residual = t07-baseline
    q = weak_target.equivalent(t07, baseline)
    reference = weak_target.residuals(t07, t13, valid, a["edge"], False)[..., 0]
    if not np.allclose(np.arcsinh(q[valid]/40.), reference[valid], rtol=1e-6, atol=1e-7):
        raise ValueError("Thermal proxy differs from the frozen implementation")
    # Test the high-score tail separately at the original operating point. Shared row-major ties.
    planes = (t07, anomaly, residual, q)
    ids, k = np.flatnonzero(a["native"]), int(a["released"].sum())
    ranks = [percentile(v, foreground, bg) for v in planes]
    selected = [shortlist.top(ids, v.flat[ids], k, a["native"])[foreground] for v in planes]
    return np.column_stack(ranks + selected)


def summarize_ranks(samples, dates, panel):
    draws = report.weights(len(dates))
    for group in ("all", "interior", "edge", "under3", "3to10"):
        n = np.array([sum(len(row) for row in samples[group, day]) for day in dates])
        if np.count_nonzero(n)<2:
            raise ValueError("At least two dates with references are needed for the leave-one-date-out check")
        sums = np.array([np.vstack(samples[group, day]).sum(axis=0) if count else np.zeros(2*len(NAMES))
                         for day, count in zip(dates, n, strict=True)])
        scores = sums.sum(axis=0) / n.sum()
        den = draws @ n
        keep = den > 0
        for test, control in ((1,0), (2,0), (3,0), (3,1), (3,2)):
            for metric, offset, scale in (("background_percentile", 0, 1), ("single_score_hits", len(NAMES), 100)):
                a, b = test+offset, control+offset
                diff = scale*(sums[:,a]-sums[:,b])
                lo, hi = np.quantile((draws[keep] @ diff)/den[keep], [.025,.975])
                values = sums.sum(axis=0).astype(int) if offset else scores
                leave = (diff.sum()-diff) / (n.sum()-n)
                yield dict(panel=panel, subset=group, reference=int(n.sum()), metric=metric,
                           test=NAMES[test], control=NAMES[control], test_value=values[a], control_value=values[b],
                           delta_pp=scale*(scores[a]-scores[b]), lo_pp=lo, hi_pp=hi, days=len(dates), draws=int(keep.sum()),
                           leave_min_pp=leave.min(), leave_max_pp=leave.max(),
                           days_up=int((diff>0).sum()), days_down=int((diff<0).sum()))


def signal_check(root, panels):
    guide = guided_background.load(root)
    samples = {s+"_night": defaultdict(list) for s in PLATFORMS}
    seen = defaultdict(set)
    examples = {}
    for case, a in inputs.roster(root, root.parent/"module2", "march"):
        panel, stamp = case["key"], case["scan_utc"]
        if case["name"] in EXAMPLES:
            examples[panel] = case, a
        if panel not in samples:
            continue
        fg = a["native"] & a["weak"]
        if not fg.any():
            continue
        scan = panels[panel]["released"][stamp]
        y, x = np.where(fg)
        codes = (case["window"]["row"]+y)*FULL_SIZE + x+case["window"]["col"]
        covered = seen[panel,stamp]
        if covered.intersection(codes) or not set(codes).issubset(scan["weak"]):
            raise ValueError("Misregistered weak-fire support")
        covered.update(codes)
        faint = np.isin(codes, scan["faint"])
        edge = a["edge"][fg]
        if not np.array_equal(edge, np.isin(codes, scan["edge_weak"])):
            raise ValueError("Changed cloud mask")
        scores = thermal_ranks(a, guide, fg)
        for group, use in (("all", slice(None)), ("interior", ~edge), ("edge", edge),
                           ("under3", faint), ("3to10", ~faint)):
            samples[panel][group, stamp[:10]].append(scores[use])
    output = []
    for panel, rows in samples.items():
        scans = panels[panel]["released"]
        for stamp, scan in scans.items():
            if seen[panel,stamp] != set(scan["weak"]):
                raise ValueError("Incomplete reference coverage")
        dates = sorted({stamp[:10] for stamp in scans})
        output.extend(summarize_ranks(rows, dates, panel))
    return output, examples


def fhs_check(folder, panels):
    """Verify each matched-support effect against the original scan replay and saved table."""
    with (folder/"target_effects.csv").open(encoding="utf-8") as stream:
        saved = {(r["panel"], r["arm"]):r for r in csv.DictReader(stream)
                 if r["stage"]=="retrospective" and r["budget"]=="fhs" and r["control"]=="fhs"}
    for phase in ("day", "night"):
        arm = "native" if phase=="day" else "edge_cubic"
        for platform in PLATFORMS:
            panel = platform+"_"+phase
            scans = panels[panel]["fhs"]
            if any(len(r["methods"][arm]["alarms"]) != len(r["methods"]["fhs"]["alarms"]) for r in scans.values()):
                raise ValueError("Unequal per-scan FHS and algorithm counts")
            result = target_metrics.summarize(scans, arm, "fhs")
            if result["alerts"] != result["control_alerts"] or result["days"] != 10:
                raise ValueError("Unequal alarm budgets or date support")
            for metric, subset in (("weak_exact","weak"), ("weak_near","weak"), ("exact","all_FRP")):
                for suffix in ("_delta","_pp","_lo","_hi"):
                    k = metric+suffix
                    if abs(result[k]-float(saved[panel,arm][k])) > 1e-7:
                        raise ValueError(f"Unmatched table entry for {panel} {k}")
                yield dict(panel=panel, subset=subset,
                           reference=result["reference" if metric=="exact" else "weak_reference"],
                           metric=metric, test=arm, control="fhs", alerts=result["alerts"],
                           test_value=result[metric], control_value=result["control_"+metric],
                           delta_pp=result[metric+"_pp"], lo_pp=result[metric+"_lo"], hi_pp=result[metric+"_hi"],
                           days=result["days"], draws=result[metric+"_draws"],
                           days_up=result[metric+"_up"], days_down=result[metric+"_down"],
                           leave_min_count=result[metric+"_leave_min"], leave_max_count=result[metric+"_leave_max"],
                           gained=result["weak_gained"] if metric=="weak_exact" else "",
                           lost=result["weak_lost"] if metric=="weak_exact" else "")


def between_overpasses(folder):
    """Same cells with VIIRS support at both anchor scans in the displayed 48 x 48 crop."""
    meta = read(folder/"target_sequence.json")
    scans = meta["frames"]
    anchors = [{(p["row"],p["col"]) for p in f["references"]} for f in scans if f["sensor"]]
    if len(scans)!=5 or len(anchors)!=2:
        raise ValueError("Expected two reference overpasses in five scans")
    y, x = np.array(sorted(set.intersection(*anchors))).T
    y -= meta["inference_window"]["row"]
    x -= meta["inference_window"]["col"]
    for frame in scans:
        path = folder/frame["cache"]["file"]
        if sha256(path)!=frame["cache"]["sha256"]:
            raise ValueError("Sequence cache changed")
        with np.load(path) as grid:
            native, proposed = (grid[key][y,x] for key in ("native","fire"))
            if not np.array_equal(native!=255, proposed!=255):
                raise ValueError("Inconsistent field of view")
            yield dict(panel=frame["scan_utc"], subset="two_anchor_cells", reference=len(y),
                       metric="alerted_cells", test="edge_cubic", control="native",
                       test_value=int((proposed==1).sum()), control_value=int((native==1).sum()),
                       eligible=int((native!=255).sum()))


def evaluate(folder):
    root = folder.parent/"module1"
    summary = read(folder/"target_summary.json")
    if summary["independent"] or sha256(folder/"target_effects.csv") != summary["tables"]["effects"]:
        raise ValueError("Different retrospective table")
    if sha256(folder/"data/target_cloud_march.json") != summary["inputs"]["target_cloud_march.json"]:
        raise ValueError("Changed target replay")
    panels = target_cloud.load(root,"march")
    rows, examples = signal_check(root, panels)
    rows.extend(fhs_check(folder, panels))
    rows.extend(between_overpasses(folder))
    return rows, examples, panels


def comparison(rows, examples, panels):
    """Same-cell VIIRS matches at the FHS workload. The two crops illustrate wins and losses."""
    import matplotlib.patheffects as pe
    from matplotlib.lines import Line2D

    selected = [r for r in rows if r["metric"] == "weak_exact"]
    labels = [r["panel"].replace("_", "  ") for r in selected]
    if len(selected) != 4 or any(r["reference"] <= 0 for r in selected):
        raise ValueError("Incomplete common-domain comparison")
    fig = Figure(figsize=(WIDTH_MM / 25.4, 151 / 25.4), dpi=600)
    ink, green, grey = "#202C35", "#526824", "#6F8194"
    def axis(x, y, w, h):
        return fig.add_axes([x/183, 1-(y+h)/151, w/183, h/151])

    def title(x, y, key, text):
        fig.text(x/183, 1-y/151, key, fontsize=9, fontweight="bold", va="center")
        fig.text((x+5)/183, 1-y/151, text, fontsize=8, fontweight="bold", va="center", color=ink)

    title(1, 3.5, "a", "Same-cell weak-fire matches")
    title(103, 3.5, "b", "Proposed minus FHS")
    count = axis(30, 12, 62, 42)
    effect = axis(104, 12, 74, 42)
    yy = np.arange(4)
    for ax in (count, effect):
        ax.set_ylim(3.55, -.55)
        ax.axhspan(-.55, .5, color="#F1F5ED", zorder=-2)
        ax.set_yticks(yy)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", linewidth=.4, color="#DDE4E8")
    count.set_yticklabels(labels)
    effect.set_yticklabels([])
    for i, (name, key, color) in enumerate((("Proposed", "test_value", green), ("FHS", "control_value", grey))):
        bars = count.barh(yy+(i-.5)*.34, [r[key] for r in selected], height=.29, color=color, label=name)
        count.bar_label(bars, padding=2.5, fontsize=7, color=ink)
    count.set(xlim=(0,39), xticks=[0,10,20,30], xlabel="Matched cells")
    count.legend(loc="lower center", bbox_to_anchor=(.49,1.), ncol=2, borderaxespad=.05, handlelength=1.25)
    effect.axvline(0, color="#46535B", lw=.75, ls="--")
    for y, r in zip(yy, selected, strict=True):
        lo, mid, hi = r["lo_pp"], r["delta_pp"], r["hi_pp"]
        if not -.36 < lo <= mid <= hi < .61:
            raise ValueError("Clipped or invalid recall interval")
        effect.hlines(y,lo,hi, lw=1.1, color=ink)
        effect.vlines([lo,hi],y-.08,y+.08, lw=.8,color=ink)
        effect.plot(mid,y,"o",ms=4.6,color=green if lo>0 else ink)
    effect.set(xlim=(-.36,.61), xticks=[-.3,0,.3,.6], xlabel="Difference in recall (percentage points)")
    effect.text(.99,1.07,"Paired 95% interval", transform=effect.transAxes, ha="right", fontsize=7)
    symbols = [("s", "#39D5FF", "FHS only"), ("^", "#C5F564", "Proposed only"),
               ("P", "white", "Both"), ("o", "none", "VIIRS weak fire")]
    halo = [pe.withStroke(linewidth=1.8, foreground="#19202A")]
    for j, platform in enumerate(PLATFORMS):
        panel = platform+"_day"
        case, a = examples[panel]
        row,col = EXAMPLES[case["name"]]
        scan = panels[panel]["fhs"][case["scan_utc"]]
        alert, fhs = (set(scan["methods"][k]["alarms"]) for k in ("native", "fhs"))
        refs = set(scan["weak"])
        center = row*FULL_SIZE+col
        if center not in refs or (center in alert,center in fhs) != (j==0,j==1):
            raise ValueError("Changed focal cell")
        core = case["core"]
        def inside(code):
            rr,cc = divmod(code,FULL_SIZE)
            return core["row"] <= rr < core["row"]+128 and core["col"] <= cc < core["col"]+128
        k = sum(map(inside,alert))
        if not inside(center) or sum(map(inside,fhs)) != k:
            raise ValueError("Changed example quota")
        y,x = row-case["window"]["row"], col-case["window"]["col"]
        crop = a["temperature"][y-6:y+7,x-6:x+7]
        if crop.shape != (13,13) or not np.isfinite(crop).all() or crop.min()<274 or crop.max()>325:
            raise ValueError("Invalid daytime C07 image")
        left = 14+86*j
        title(left-9, 70, "cd"[j], f"{platform}    {case['scan_utc'][11:16]} UTC    K = {k}")
        ax = axis(left, 74, 58, 58)
        plane = ax.imshow(crop, cmap="inferno", interpolation="nearest", vmin=274, vmax=325,
                          extent=(col-6.5,col+6.5,row+6.5,row-6.5))
        ax.set_autoscale_on(False)
        ax.set(xticks=[col-5,col,col+5], yticks=[row-5,row,row+5])
        ax.tick_params(length=2, pad=2, labelsize=6.7)
        ax.add_patch(Rectangle((col-.5,row-.5),1,1,ec="white",fill=False,linewidth=.65,path_effects=halo))
        for i, codes in enumerate((fhs-alert,alert-fhs,fhs & alert,refs)):
            marker, color, _ = symbols[i]
            locs = [(cc,rr) for rr,cc in (divmod(code,FULL_SIZE) for code in sorted(codes))
                    if abs(rr-row)<=6 and abs(cc-col)<=6]
            if locs:
                ax.plot(*zip(*locs), ls="none", marker=marker, markersize=10 if i==3 else 6.8,
                        markerfacecolor=color, markeredgecolor="white" if i==3 else "#112334",
                        markeredgewidth=.8, path_effects=halo if i==3 else None)
    bar = fig.colorbar(plane,cax=axis(164,74,3,58), ticks=[275,285,295,305,315,325])
    bar.ax.set_ylabel("C07 brightness temperature (K)", fontsize=7)
    bar.ax.tick_params(labelsize=6.7, length=2)
    handles = [Line2D([],[],ls="none",marker=mark,ms=7,mfc=fc,mec="white" if i==3 else ink,
                      markeredgewidth=.8, label=name,path_effects=halo if i==3 else None)
               for i,(mark,fc,name) in enumerate(symbols)]
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.50,.006),ncol=4,handletextpad=.45)
    return fig


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, default=Path("results/module3"))
    cli.add_argument("--output", type=Path, help="Existing directory for the CSV and PNG")
    args = cli.parse_args()
    output = args.output or args.folder
    torch.set_num_threads(1)
    rows, examples, panels = evaluate(args.folder)
    with TemporaryDirectory(dir=output) as work:
        tmp = Path(work)
        report.write(tmp, "target_diagnostics", rows)
        with mpl.rc_context({"font.family": "sans-serif", "font.sans-serif": ["Arial","DejaVu Sans"],
                             "svg.fonttype":"none", "pdf.fonttype":42,
                             "font.size":7, "axes.linewidth":.6, "axes.spines.right":False,
                             "axes.spines.top":False, "legend.frameon":False}):
            fig = comparison(rows, examples, panels)
            canvas = FigureCanvasAgg(fig)
            canvas.draw()
            image = Image.frombuffer("RGBA",canvas.get_width_height(),canvas.buffer_rgba())
            image.convert("RGB").save(tmp/"target_comparison.png", dpi=(600,600), optimize=True)
        for src in tmp.iterdir():
            dest = output/src.name
            if dest.exists() and sha256(dest)!=sha256(src):
                raise ValueError(f"Existing output differs: {dest.name}")
        for src in tmp.iterdir():
            dest = output/src.name
            if not dest.exists():
                src.rename(dest)
            print(dest.name,sha256(dest))


if __name__ == "__main__":
    main()
