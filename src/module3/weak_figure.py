# Academic Figure Skill Asset Confirmation (verified against assets/figures/)
# (a) Annotated comparison matrix → cross-type inherit (joint_figure.py) → param inherit
# (b) Paired intervals → cross-type inherit (limits_figure.py) → param inherit
# (--tradeoffs) Annotated daily and cumulative effects → cross-type inherit (joint_figure.py) → param inherit
# (--target) Observed FRP bins and recall, paired effects → cross-type inherit
"""Plot the weak-fire ablation or daily exchange trade-offs on the observed March scans."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from io import BytesIO
import json
from math import ceil
from pathlib import Path

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

GROUPS = ("S-NPP_night", "NOAA-20_night")
PRIMARY = "priority_guided"
CONTROLS = ("native", "priority_parent", "priority_cubic", "priority_spatial")
SEEDS = (17, 29, 41)
METRICS = ("faint_exact", "low_exact", "weak_exact", "one_cell", "background_alerts")
SUPPORT = ("alerts", "eligible", "faint_reference", "low_reference", "weak_reference", "reference")
COMPARISONS = (("native", "原生投票"), ("priority_parent", "父格复制"),
               ("priority_cubic", "双三次"), ("priority_spatial", "空间重建"))
BOOTSTRAP_DRAWS = 2000
TRADEOFF_ARMS = ("priority_guided", "persist_guided", "persist_cubic", "retain_guided")
STRENGTH_ARMS = ("boost_parent", "boost_guided", "boost_cubic", "full_guided")
TRADEOFF_FIELDS = (*METRICS[:3], "exact", *METRICS[3:])
TARGET_ARMS = ("native", "boost", "mix_guided", "mix_cubic", "edge_guided", "edge_cubic")
# Each contrast uses the same reference cells and alert budget within each scan.
CONTRASTS = (
    ("edge_cubic", "native", "Proposed − Native"),
    ("context_parent", "instant_parent", "Add short-term history"),
    ("mix_guided", "context_guided", "Add equivalent hot component"),
    ("mix_guided", "restricted", "Expand candidate pool"),
    ("edge_cubic", "mix_cubic", "Adjust cloud-edge background"),
    ("mix_guided", "mix_cubic", "Guided SR vs bicubic (round 1)"),
    ("edge_guided", "edge_cubic", "Guided SR vs bicubic (round 2)"),
)
NATIVE, PROPOSED = "#164A60", "#586525"
INK, MUTED, GRID = "#242C2F", "#525D62", "#E0E5E7"
SAME_CELL, WITHIN_CELL = "#37484E", "#6F5382"
WIDTH_MM = 183
TARGET_STYLE = {
    "svg.fonttype": "none", "pdf.fonttype": 42,
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 7,
    "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": .55,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.width": .55,
    "ytick.major.width": .55, "xtick.direction": "out", "ytick.direction": "out",
    "legend.frameon": False,
}


def target_tables(data, lock, pairing):
    """Check the paired night scans and calculate the effect of each registered contrast."""
    from .target_metrics import summarize as paired

    if (data["independent"] is not False or (lock["stage"], lock["primary"]) != ("cloud", "edge_guided")
            or pairing["policy"]["night"] != "edge_cubic"):
        raise ValueError("Expected the selected cloud-round retrospective replay")
    required = set(TARGET_ARMS) | {key for row in CONTRASTS for key in row[:2]}
    if not required <= set(lock["methods"]):
        raise ValueError("Incomplete cloud-round methods")
    totals, effects = {}, {}
    dates = {f"2024-03-{day:02}" for day in range(19, 29)}
    for panel in GROUPS:
        scans = data["panels"][panel]["released"]
        if {stamp[:10] for stamp in scans} != dates or any(row["stage"] != "retrospective" for row in scans.values()):
            raise ValueError(f"Incomplete March retrospective dates: {panel}")
        sums = {arm: Counter() for arm in sorted(required)}
        for row in scans.values():
            native = row["methods"]["native"]["counts"]
            for arm in sums:
                method = row["methods"][arm]
                counts, alarms = method["counts"], set(method["alarms"])
                if (any(counts[k] != native[k] for k in (*SUPPORT, "edge_weak_reference", "background"))
                        or len(alarms) != counts["alerts"]
                        or not counts["weak_exact"] <= counts["weak_near"] <= min(counts["alerts"], counts["weak_reference"])
                        or not counts["weak_exact"] <= counts["candidate_weak"] <= counts["weak_reference"]
                        or counts["faint_exact"] + counts["low_exact"] != counts["weak_exact"]
                        or any(counts[f"{key}_exact"] != len(alarms.intersection(row[key]))
                               for key in ("weak", "faint", "low", "edge_weak"))):
                    raise ValueError(f"Unmatched quota or weak-fire counts: {panel}")
                sums[arm].update(counts)
            if (native["candidate_weak"] != native["pool_weak"]
                    or len({row["methods"][arm]["counts"]["candidate_weak"]
                            for arm in TARGET_ARMS[2:]}) != 1):
                raise ValueError(f"Unexpected candidate support: {panel}")
        totals[panel] = sums
        effects[panel] = {}
        for arm, control, _ in CONTRASTS:
            summary = paired(scans, arm, control)
            for metric in ("weak_exact", "weak_near"):
                if (summary[f"{metric}_delta"] != sums[arm][metric] - sums[control][metric]
                        or summary[f"{metric}_draws"] != BOOTSTRAP_DRAWS):
                    raise ValueError(f"Inconsistent weak-fire contrast: {panel}, {arm}, {control}")
            effects[panel][arm, control] = summary
    return totals, effects


def power_bins(data, strata, totals):
    """One MW descriptive bins. Check both original strata before plotting."""
    if strata["independent"] is not False:
        raise ValueError("Unrecognized reference panel")
    result = {}
    for panel in GROUPS:
        bins = np.zeros((3, 10), dtype=int)
        for stamp, scan in data["panels"][panel]["released"].items():
            labels = strata["panels"][panel][stamp]
            methods = [set(scan["methods"][arm]["alarms"]) for arm in ("native", "edge_cubic")]
            for cell in scan["weak"]:
                frp = labels[str(cell)]["frp_mw"]
                if not 0 < frp < 10:
                    raise ValueError("The weak-fire reference is outside the target power range")
                bins[:, int(frp)] += [1, cell in methods[0], cell in methods[1]]
        for row, arm, suffix in zip(bins, ("native", "native", "edge_cubic"), ("reference", "exact", "exact")):
            ref = totals[panel][arm]
            if (row[:3].sum(), row[3:].sum()) != (ref["faint_"+suffix], ref["low_"+suffix]):
                raise ValueError(f"FRP counts do not reproduce both registered strata in {panel}")
        result[panel] = bins
    return result


def panel_title(ax, letter, text):
    ax.text(0, 1.033, letter, transform=ax.transAxes, fontsize=8, fontweight="bold",
            ha="left", va="bottom")
    ax.text(.058, 1.033, text, transform=ax.transAxes, fontsize=7.5,
            ha="left", va="bottom")
    ax.tick_params(length=2.7, pad=2.6)
    ax.set_axisbelow(True)
    ax.grid(axis="y", linewidth=.42, color=GRID)


def render_target(binned):
    """Reference counts, exact-cell recall and paired hit differences by FRP bin."""
    fig = Figure(figsize=(WIDTH_MM / 25.4, 116 / 25.4), dpi=600, facecolor="white")
    axes = fig.subplots(3, 2, sharex=True, sharey="row",
                        gridspec_kw={"height_ratios": [1, 1.25, .73]})
    fig.subplots_adjust(left=.091, right=.984, bottom=.125, top=.876, wspace=.13, hspace=.36)
    x = np.arange(10) + .5
    max_references = max(binned[panel][0].max() for panel in GROUPS)
    deltas = [binned[panel][2] - binned[panel][1] for panel in GROUPS]
    delta_limit = max(1, *(np.abs(delta).max() for delta in deltas))
    for j, panel in enumerate(GROUPS):
        n, base, study = binned[panel]
        top, recall, difference = axes[:, j]
        panel_title(top, "ab"[j], f"{panel.split('_')[0]}  (n = {n.sum():,})")
        panel_title(recall, "cd"[j], "Same-cell recall")
        panel_title(difference, "ef"[j], "Proposed − Native")
        bars = top.bar(x, n, width=.80, color="#899CA2", zorder=2)
        top.bar_label(bars, padding=1.8, fontsize=6.3, color=INK)
        top.set(ylim=(0, 1.17 * max_references), yticks=np.arange(0, 801, 200))
        for ax in (top, recall, difference):
            ax.set(xlim=(0, 10), xticks=x, xticklabels=[f"{i}–{i + 1}" for i in range(10)])
            ax.axvspan(0, 3, color="#F2F5ED", zorder=0)
            ax.axvline(3, color="#727B70", linestyle=(0, (3, 2)), lw=.65, zorder=1)
        top.tick_params(axis="x", length=0)
        recall.tick_params(axis="x", length=0)
        for count, color, marker, size in ((base, NATIVE, "s", 5.1),
                                           (study, PROPOSED, "^", 3.6)):
            rate = np.divide(100. * count, n, out=np.full(10, np.nan), where=n > 0)
            recall.plot(x, rate, color=color, lw=.9, ls="-" if marker == "s" else "--",
                        zorder=2)
            recall.plot(x, rate, color=color, marker=marker, ms=size, mew=.8, ls="none",
                        mfc="white" if marker == "s" else color, zorder=3 if marker == "s" else 4)
        recall.set(ylim=(-3, 53), yticks=np.arange(0, 51, 10))
        delta = deltas[j]
        difference.axhline(0, color="#788277", lw=.65, zorder=1)
        difference.vlines(x, 0, delta, color=PROPOSED, lw=.9, zorder=2)
        difference.plot(x, delta, "o", color=PROPOSED, ms=2.85, zorder=3)
        difference.set(ylim=(-delta_limit - .6, delta_limit + .6),
                       yticks=[-delta_limit, 0, delta_limit])
    axes[0, 0].set_ylabel("VIIRS reference cells")
    axes[1, 0].set_ylabel("Recall (%)")
    axes[2, 0].set_ylabel("Change in hits (cells)")
    fig.supxlabel("VIIRS fire radiative power per cell (MW)", y=.032, fontsize=7)
    handles = [
        mpl.lines.Line2D([], [], color=NATIVE, marker="s", mfc="white", ms=5.1, mew=.8, lw=.9,
                         label="Native"),
        mpl.lines.Line2D([], [], color=PROPOSED, marker="^", ms=3.6, mew=.8, lw=.9, ls="--",
                         label="Proposed"),
    ]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.984, .966),
               ncols=2, borderaxespad=0, columnspacing=1.8)
    fig.text(.091, .944, "Nighttime weak fires", fontsize=8, fontweight="bold", va="center")
    return fig


def render_target_ablation(effects, data):
    """The same contrasts at two spatial tolerances and all ten daily net changes."""
    fig = Figure(figsize=(WIDTH_MM / 25.4, 130 / 25.4), dpi=600, facecolor="white")
    paired = fig.add_gridspec(1, 2, left=.263, right=.98, bottom=.463, top=.855, wspace=.15).subplots()
    daily = fig.add_gridspec(1, 2, left=.085, right=.98, bottom=.112, top=.352, wspace=.14).subplots(sharey=True)
    y = np.arange(len(CONTRASTS), dtype=float)
    y[1:] += .31
    colors = (SAME_CELL, WITHIN_CELL)
    for j, panel in enumerate(GROUPS):
        top, bottom = paired[j], daily[j]
        satellite = panel.split("_")[0]
        panel_title(top, "ab"[j], satellite)
        panel_title(bottom, "cd"[j], f"{satellite}  |  Daily hit changes")
        top.grid(False)
        top.axhspan(-.52, .53, color="#F0F3E9", zorder=0)
        top.axvline(0, lw=.7, color="#707E7C", ls=(0, (3, 2)), zorder=1)
        top.set(ylim=(y[-1] + .53, -.52), yticks=y, xticks=np.arange(-1, 1.1, .5),
                xlim=(-1.08, 1.08))
        top.set_yticklabels([label for _, _, label in CONTRASTS] if j == 0 else [])
        if j == 0:
            top.get_yticklabels()[0].set_fontweight("bold")
        top.tick_params(axis="y", length=0, labelsize=6.8, pad=5)
        top.spines["left"].set_visible(False)
        bottom.axhline(0, color="#697671", lw=.7)
        bottom.set(xlim=(18.45, 28.55), xticks=range(19, 29), ylim=(-2.55, 4.55),
                   yticks=[-2, 0, 2, 4])
        totals = []
        for k, (metric, name, color, marker) in enumerate(zip(
                ("weak_exact", "weak_near"), ("Same cell", "Within one cell"),
                colors, ("o", "D"), strict=True)):
            intervals = np.array([[effects[panel][arm, control][metric + suffix]
                                   for suffix in ("_pp", "_lo", "_hi")] for arm, control, _ in CONTRASTS])
            center, lo, hi = intervals.T
            if not np.isfinite(intervals).all() or intervals.min() < -1.08 or intervals.max() > 1.08:
                raise ValueError("Missing or clipped paired interval")
            yp = y + (k - .5) * .37
            nonzero = lo != hi
            top.hlines(yp[nonzero], lo[nonzero], hi[nonzero], color=color, lw=1)
            for endpoint in (lo, hi):
                top.vlines(endpoint[nonzero], yp[nonzero] - .067, yp[nonzero] + .067,
                           color=color, lw=.7)
            top.plot(center, yp, ls="none", marker=marker, color=color, ms=3.7,
                     mfc="white" if k else color, mew=.85, label=name)
            change = Counter()
            for stamp, scan in data["panels"][panel]["released"].items():
                methods = scan["methods"]
                change[int(stamp[8:10])] += methods["edge_cubic"]["counts"][metric] - methods["native"]["counts"][metric]
            net = sum(change.values())
            if net != effects[panel]["edge_cubic", "native"][metric + "_delta"]:
                raise ValueError("Daily net changes disagree with total")
            totals.append(f"{net:+d}".replace("-", "−") if net else "0")
            bottom.bar(np.arange(19, 29) + (k - .5) * .38, [change[d] for d in range(19, 29)],
                       width=.34, color="#E6DFEA" if k else color, linewidth=.6,
                       hatch="////" if k else "", edgecolor=color)
        bottom.text(1, 1.033, f"10-day net  {' / '.join(totals)}", transform=bottom.transAxes,
                    ha="right", va="bottom", fontsize=6.5, color=MUTED)
    daily[0].set_ylabel("Change in hits (cells)")
    fig.text(.6215, .407, "Change in recall (percentage points)", ha="center", fontsize=7)
    fig.supxlabel("March 2024 (UTC day)", y=.037, fontsize=7)
    fig.text(.263, .94, "Paired method contrasts", fontsize=8, fontweight="bold", va="center")
    fig.legend(*paired[0].get_legend_handles_labels(), ncols=2, loc="upper right",
               bbox_to_anchor=(.98, .959), columnspacing=1.6, handletextpad=.3,
               handlelength=1, borderaxespad=0)
    return fig


def summarize(data, lock):
    arms = (*CONTROLS, PRIMARY, *(f"s{seed}_{band}" for seed in SEEDS for band in ("guided", "cubic")))
    if data["independent"] is not False or lock["primary"] != PRIMARY or not set(arms[1:]) <= set(lock["fixed"]):
        raise ValueError("Expected locked March weak-fire replay")
    totals, intervals = {}, {}
    for panel in GROUPS:
        scans = data["panels"][panel]["released"]
        dates = defaultdict(lambda: {arm: Counter() for arm in arms})
        for stamp, record in sorted(scans.items()):
            if record["stage"] != "retrospective" or not "2024-03-19" <= stamp[:10] <= "2024-03-28":
                raise ValueError(f"Unexpected March scan: {panel}, {stamp}")
            positive, weak = set(record["positive"]), set(record["weak"])
            native = record["methods"]["native"]["counts"]
            if not weak <= positive or (len(weak), len(positive)) != (native["weak_reference"], native["reference"]):
                raise ValueError(f"Changed reference support: {panel}, {stamp}")
            for arm in arms:
                method = record["methods"][arm]
                count, flags = method["counts"], set(method["alarms"])
                if (any(native[key] != count[key] for key in SUPPORT)
                        or len(flags) != count["alerts"]
                        or len(flags & weak) != count["weak_exact"]
                        or len(flags & positive) != count["exact"]
                        or count["faint_reference"] + count["low_reference"] != count["weak_reference"]
                        or count["faint_exact"] + count["low_exact"] != count["weak_exact"]
                        or count["background_alerts"] + count["exact"] + count["uncertain"] != count["alerts"]
                        or not count["exact"] <= count["one_cell"] <= min(count["alerts"], count["reference"])):
                    raise ValueError(f"Unmatched quota or counts: {panel}, {stamp}, {arm}")
                dates[stamp[:10]][arm].update(count)
        if len(dates) != 10:
            raise ValueError(f"Expected ten March dates: {panel}")
        totals[panel] = {arm: sum((day[arm] for day in dates.values()), Counter()) for arm in arms}
        intervals[panel] = paired_intervals(dates)
    return totals, intervals


def paired_intervals(dates):
    """Resample paired UTC dates and recompute pooled recall per draw."""
    draws = np.random.default_rng(0).multinomial(len(dates), [1 / len(dates)] * len(dates), BOOTSTRAP_DRAWS)
    day_counts = [dates[day] for day in sorted(dates)]
    reference = np.array([day["native"]["weak_reference"] for day in day_counts])
    denominators = draws @ reference
    if (denominators <= 0).any():
        raise ValueError("Empty bootstrap reference stratum")
    result = {}
    for base in ("native", "priority_cubic"):
        net = np.array([day[PRIMARY]["weak_exact"] - day[base]["weak_exact"] for day in day_counts])
        lo, hi = np.quantile(100 * (draws @ net) / denominators, (0.025, 0.975))
        result[base] = 100 * net.sum() / reference.sum(), lo, hi
    return result


def load_tradeoffs(summary_path, variants=TRADEOFF_ARMS):
    """Bind the plotted rows to their registered tables and reconcile counts and effects."""
    summary = json.loads(summary_path.read_bytes())
    if summary["independent"] is not False or summary["draws"] != BOOTSTRAP_DRAWS:
        raise ValueError("Expected the registered retrospective bootstrap")

    def rows(table, keys, expected):
        raw = (summary_path.parent / f"weak_{table}.csv").read_bytes()
        if sha256(raw).hexdigest() != summary["tables"][table]:
            raise ValueError(f"SHA-256 mismatch in registered {table} table")
        found = {}
        for row in csv.DictReader(raw.decode("utf-8-sig").splitlines()):
            key = tuple(row[field] for field in keys)
            if (row["budget"], row["stage"]) != ("released", "retrospective") or key not in expected:
                continue
            if key in found:
                raise ValueError(f"Duplicate {table} entry: {key}")
            found[key] = row
        if found.keys() != expected:
            raise ValueError(f"Incomplete March {table} table")
        return found

    arms = ("native", *variants)
    dates = tuple(f"2024-03-{day:02}" for day in range(19, 29))
    day_rows = rows("daily", ("panel", "arm", "date"), {(p, a, d) for p in GROUPS for a in arms for d in dates})
    counts = rows("counts", ("panel", "arm"), {(p, a) for p in GROUPS for a in arms})
    effects = rows("effects", ("panel", "arm", "control"),
                   {(p, a, "native") for p in GROUPS for a in variants}
                   | {(p, variants[1], variants[2]) for p in GROUPS})
    support = (*SUPPORT, "cores", "background")
    checked = (*support, *TRADEOFF_FIELDS)
    by_date = {}
    for panel in GROUPS:
        for arm in arms:
            table = [day_rows[panel, arm, d] for d in dates]
            if (int(counts[panel, arm]["days"]) != len(dates)
                    or counts[panel, arm]["scans"] != counts[panel, "native"]["scans"]
                    or any(sum(int(day[k]) for day in table) != int(counts[panel, arm][k]) for k in checked)):
                raise ValueError(f"Daily totals do not match registered counts: {panel}, {arm}")
            for date, row in zip(dates, table, strict=True):
                if (any(row[k] != day_rows[panel, "native", date][k] for k in support)
                        or int(row["faint_exact"]) + int(row["low_exact"]) != int(row["weak_exact"])):
                    raise ValueError(f"Unmatched daily support or FRP bins: {panel}, {arm}, {date}")
            by_date[panel, arm] = {k: tuple(int(row[k]) for row in table) for k in TRADEOFF_FIELDS}

    daily = {}
    for (panel, arm, control), effect in effects.items():
        daily[panel, arm, control] = {}
        for metric in TRADEOFF_FIELDS:
            values = tuple(a - b for a, b in zip(by_date[panel, arm][metric], by_date[panel, control][metric], strict=True))
            net = sum(values)
            if (net != int(effect[metric + "_delta"])
                    or sum(v > 0 for v in values) != int(effect[metric + "_up"])
                    or sum(v < 0 for v in values) != int(effect[metric + "_down"])
                    or net - max(values) != int(effect[metric + "_leave_min"])
                    or net - min(values) != int(effect[metric + "_leave_max"])):
                raise ValueError(f"Effect does not reconcile with daily changes: {panel}, {arm}, {control}, {metric}")
            daily[panel, arm, control][metric] = values
        reference = int(counts[panel, control]["weak_reference"])
        point, lo, hi = (float(effect[f"weak_exact_{suffix}"]) for suffix in ("pp", "lo", "hi"))
        if (reference <= 0 or int(effect["weak_exact_draws"]) != BOOTSTRAP_DRAWS or not -100 <= lo <= hi <= 100
                or abs(point - 100 * sum(daily[panel, arm, control]["weak_exact"]) / reference) > 5.1e-9):
            raise ValueError(f"Invalid registered interval: {panel}, {arm}, {control}")
    return dates, counts, daily, effects


def render(totals, intervals, lock):
    ink, muted, rule = "#182E40", "#445D6D", "#C3D1DA"
    blue, copper, teal = "#165D96", "#A44D2A", "#24756B"
    width, height = 183, 147
    fig = Figure(figsize=(width / 25.4, height / 25.4), dpi=600, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
    ax.set_axis_off()

    def label(x, y, value, size=7.0, color=ink, *, bold=False, align="left"):
        ax.text(x, y, value, size=size, color=color, ha=align, va="center",
                fontweight="bold" if bold else "normal")

    def line(x, y, xx, yy, color=rule, lw=0.55):
        ax.plot((x, xx), (y, yy), color=color, lw=lw, solid_capstyle="butt", zorder=0)

    def heading(y, letter, title, note):
        label(6, y, letter, 9, blue, bold=True)
        label(12, y, title, 8.5, bold=True)
        label(177, y, note, 6.7, muted, align="right")

    def signed(value, decimals=0):
        return f"{value:+.{decimals}f}".replace("-", "−") if value else f"{value:.{decimals}f}"

    label(6, 7.5, "夜间弱火同格较原生各增 1 格次，与同头双三次相比方向不一", 10.5, bold=True)
    label(6, 13, "FY-4B 原生 2 km  /  2024 年 3 月 19–28 日已见窗口回顾  /  逐核心沿用原生告警名额 K",
          7.1, muted)
    line(6, 17.4, 177, 17.4, ink, 0.75)
    heading(22.5, "a", "分火强的同格命中与代价", "以格次计")
    label(6, 42.2, "比较", 7.0, bold=True)
    ax.add_patch(Rectangle((6, 51), 171, 5.8, color="#EDF4F9", linewidth=0, zorder=-1))
    label(6, 48, "原生六路投票（实际）", 7.0, bold=True)
    for i, (_, title) in enumerate(COMPARISONS):
        label(6, 54 + 6.0 * i, f"引导重建 − {title}", 7.0, blue if i == 0 else ink, bold=i == 0)
    for panel, start in zip(GROUPS, (44, 111), strict=True):
        rows = totals[panel]
        base, guided = rows["native"], rows[PRIMARY]
        center = start + 32.5
        label(center, 30.5, panel.rsplit("_", 1)[0], 8.3, blue, bold=True, align="center")
        label(center, 35.4, f"两档参考 {base['faint_reference']:,} / {base['low_reference']:,}  ·  告警 {base['alerts']:,}",
              6.7, muted, align="center")
        for i, (metric, title) in enumerate(zip(METRICS, ("(0, 3)", "[3, 10)", "弱火合计", "一格内", "目录背景"), strict=True)):
            x = start + 6.5 + 13 * i
            label(x, 42.2, title, 6.6, ink, bold=metric == "weak_exact", align="center")
            label(x, 48, str(base[metric]), 7.2, align="center")
            for j, (control, _) in enumerate(COMPARISONS):
                delta = guided[metric] - rows[control][metric]
                improvement = -delta if metric == "background_alerts" else delta
                color = blue if improvement > 0 else copper if improvement < 0 else muted
                label(x, 54 + 6.0 * j, signed(delta), 7.2, color,
                      bold=metric == "weak_exact" or j == 0, align="center")
    line(6, 44.8, 177, 44.8)
    line(109.9, 27, 109.9, 75)
    gain = lock["fixed_gain"]
    label(6, 79, f"两档按 VIIRS 火辐射功率（MW）划分。四种 C13 背景共享三种子集成弱火优先头，混合权重 {gain:.2f}。",
          6.7, muted)
    label(6, 83, "一格内为全部火点的一对一匹配。目录背景列为该类格的告警数。蓝色为多命中或少背景告警，棕色则相反。",
          6.7, muted)
    line(6, 88.2, 177, 88.2, ink, 0.75)

    heading(93.5, "b", "弱火合计的配对区间与种子敏感性", "召回差（百分点）")
    label(6, 108.5, "引导重建 − 原生投票", color=blue, bold=True)
    label(6, 114.8, "引导重建 − 同头双三次", color=teal, bold=True)
    label(6, 125.8, "单种子对照", 7.0, bold=True)
    label(6, 129.5, "引导减同种子双三次（格次）", 6.35, muted)
    widest = max(abs(v) for pairs in intervals.values() for result in pairs.values() for v in result)
    limit = (ceil(5 * widest) or 1) / 5
    for panel, center in zip(GROUPS, (76.5, 143.5), strict=True):
        def xpos(value):
            return center + 28 * value / limit

        label(center, 97.8, panel.rsplit("_", 1)[0], 7.1, blue, bold=True, align="center")
        for tick in (-limit, -limit/2, 0, limit/2, limit):
            x = xpos(tick)
            line(x, 103.8, x, 118.3, muted if tick == 0 else "#E2E9EE", 0.75 if tick == 0 else 0.45)
            label(x, 101.2, signed(tick, 1 if tick else 0), 6.3, muted, align="center")
        for y, control, color, marker in ((108.5, "native", blue, "o"), (114.8, "priority_cubic", teal, "D")):
            point, lo, hi = intervals[panel][control]
            ax.hlines(y, xpos(lo), xpos(hi), color=color, linewidth=1)
            ax.vlines((xpos(lo), xpos(hi)), y - 0.8, y + 0.8, color=color, linewidth=0.8)
            ax.plot(xpos(point), y, marker=marker, markersize=3.5, color=color)
        for i, seed in enumerate(SEEDS):
            x = center + 19 * (i - 1)
            count = totals[panel][f"s{seed}_guided"]["weak_exact"] - totals[panel][f"s{seed}_cubic"]["weak_exact"]
            label(x - 3.3, 127.5, f"{seed}", 6.5, muted, align="right")
            label(x + 3.3, 127.5, signed(count), 7.4, blue if count > 0 else copper if count < 0 else muted,
                  bold=True, align="left")
    line(6, 120.8, 177, 120.8)
    line(6, 133.2, 177, 133.2)
    shown = [result for pair in intervals.values() for result in pair.values()]
    includes_zero = sum(lo <= 0 <= hi for _, lo, hi in shown)
    label(6, 137, f"横线为按 UTC 日期配对重采样 {BOOTSTRAP_DRAWS:,} 次得到的 95% 百分位区间。"
          f"{len(shown)} 条中有 {includes_zero} 条区间含 0。", 6.7, muted)
    selected, selected_gain = lock["phases"]["night"]["chosen"]
    choice = dict(COMPARISONS + ((PRIMARY, "引导重建"),))[selected]
    label(6, 141.2, f"校准与开发共同筛选的夜间方案为{choice}（混合权重 {selected_gain:.2f}）。", 6.7, muted)
    return fig


def render_tradeoffs(dates, counts, daily, effects, variants=TRADEOFF_ARMS):
    focus_arm, cubic = variants[1:3]
    boosted = variants == STRENGTH_ARMS
    ink, muted, rule = "#182E40", "#445D6D", "#C3D1DA"
    blue, copper = "#165D96", "#A44D2A"
    pale_blue, pale_copper = "#E7F1F8", "#F6E8E0"
    width, height = 183, 174
    fig = Figure(figsize=(width / 25.4, height / 25.4), dpi=600, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
    ax.set_axis_off()

    def label(x, y, value, size=7, color=ink, *, bold=False, align="left"):
        ax.text(x, y, value, size=size, color=color, ha=align, va="center",
                fontweight="bold" if bold else "normal")

    def line(x, y, xx, yy, color=rule, lw=0.55):
        ax.plot((x, xx), (y, yy), color=color, lw=lw, solid_capstyle="butt", zorder=0)

    def fill(x, y, w, h, color):
        ax.add_patch(Rectangle((x, y), w, h, color=color, linewidth=0, zorder=-1))

    def signed(value, digits=0):
        return f"{value:+.{digits}f}".replace("-", "−") if value else f"{value:.{digits}f}"

    def delta(x, y, value, metric, *, emphasize=False, tile=False):
        direction = -value if metric == "background_alerts" else value
        color = blue if direction > 0 else copper if direction < 0 else muted
        if tile and direction:
            fill(x - 4.45, y - 2.04, 8.9, 4.08, pale_blue if direction > 0 else pale_copper)
        label(x, y, "·" if tile and value == 0 else signed(value), 7.05, color,
              bold=emphasize, align="center")

    def heading(y, letter, title, note):
        label(6, y, letter, 9, blue, bold=True)
        label(12, y, title, 8.5, bold=True)
        label(177, y, note, 6.7, muted, align="right")

    gains = [int(effects[p, focus_arm, "native"]["weak_exact_delta"]) for p in GROUPS]
    if boosted:
        title = f"夜间弱火同格净增 {gains[0]} 和 {gains[1]} 格次，超分相对双三次收益有限"
    else:
        title = "两组夜间弱火同格各净增 2 格次，均仅 2 天改善"
    label(6, 7.5, title, 10.5, bold=True)
    label(6, 13, "FY-4B 原生 2 km  /  2024 年 3 月 19–28 日已见窗口回顾  /  逐核心沿用原生告警名额 K",
          7.1, muted)
    line(6, 17.4, 177, 17.4, ink, 0.75)
    branch = "35% 弱火排序（引导）" if boosted else "历史约束换位（引导）"
    heading(22.5, "a", branch+"相对原生投票的每日净变化", "单位为格次，· 表示当日持平")
    labels = ("FRP (0, 3) MW 同格", "FRP [3, 10) MW 同格", "弱火同格合计", "全部火点同格", "全部火点一格内", "目录背景告警")
    for panel, y in zip(GROUPS, (29.4, 72.9), strict=True):
        sensor = panel.rsplit("_", 1)[0]
        changes = daily[panel, focus_arm, "native"]
        weak = changes["weak_exact"]
        up, down, same = (sum(value > 0 for value in weak), sum(value < 0 for value in weak), weak.count(0))
        label(6, y, sensor, 8.0, blue, bold=True)
        label(177, y, f"弱火同格  ·  {up} 日增加  /  {down} 日减少  /  {same} 日持平", 7.0, muted, align="right")
        label(6, y + 5.4, "日期（UTC）", 6.75, muted)
        label(168.5, y + 5.4, "期间净变化", 6.75, muted, align="center")
        for i, stamp in enumerate(dates):
            label(43 + 12 * i, y + 5.4, f"3/{stamp[-2:]}", 6.6, muted, align="center")
        line(6, y + 7.6, 177, y + 7.6)
        line(159, y + 8.2, 159, y + 36.5)
        for j, (metric, caption) in enumerate(zip(TRADEOFF_FIELDS, labels, strict=True)):
            yy = y + 10.4 + j * 5.0
            focus = metric == "weak_exact"
            label(6, yy, caption, 7.0, bold=focus)
            values = changes[metric]
            for i, value in enumerate(values):
                delta(43 + 12 * i, yy, value, metric, emphasize=focus, tile=True)
            delta(168.5, yy, sum(values), metric, emphasize=True)
    line(6, 113, 177, 113, ink, 0.75)

    if boosted:
        subtitle = "固定检测头和 35% 排序权重，更换背景或候选范围"
        names = ("原候选池 · 父格", "原候选池 · 时间引导", "原候选池 · 双三次", "全有效格 · 时间引导")
    else:
        subtitle = "三轮引导方案及同规则双三次的累计变化"
        names = ("直接弱火优先 · 引导", "历史约束换位 · 引导", "同规则 · 双三次", "保护历史热点 · 引导")
    heading(118, "b", subtitle, "各行均相对原生投票")
    for i, (arm, name) in enumerate(zip(variants, names, strict=True)):
        y = 133.4 + 4.95 * i
        if arm == focus_arm:
            fill(6, y - 2.2, 171, 4.4, "#EDF4F9")
        label(6, y, name, 7.0, blue if arm == focus_arm else ink, bold=arm == focus_arm)
    for panel, start in zip(GROUPS, (44, 111), strict=True):
        sensor = panel.rsplit("_", 1)[0]
        base = counts[panel, "native"]
        label(start + 32, 123.3,
              f"{sensor}  ·  弱火参考 {int(base['weak_reference']):,} / 告警 {int(base['alerts']):,}",
              7.0, blue, bold=True, align="center")
        metrics = ("weak_exact", "one_cell", "background_alerts", "replaced")
        for j, (metric, title) in enumerate(zip(metrics, ("弱火同格", "一格内", "目录背景", "换入数"), strict=True)):
            x = start + 8 + 16 * j
            label(x, 128.5, title, 6.65, muted, align="center")
            for i, arm in enumerate(variants):
                y = 133.4 + 4.95 * i
                row = effects[panel, arm, "native"]
                if metric == "replaced":
                    label(x, y, row[metric], 7.05, ink, bold=arm == focus_arm, align="center")
                else:
                    delta(x, y, int(row[metric + "_delta"]), metric, emphasize=arm == focus_arm)
    line(6, 130.7, 177, 130.7)
    line(109.8, 120.7, 109.8, 151.8)
    line(6, 152.9, 177, 152.9)

    def interval(panel, control):
        row = effects[panel, focus_arm, control]
        point, lo, hi = (signed(float(row[f"weak_exact_{suffix}"]), 3) for suffix in ("pp", "lo", "hi"))
        return f"{point} [{lo}, {hi}]"

    snpp, noaa = (interval(p, "native") for p in GROUPS)
    cubic_deltas = "、".join(signed(int(effects[p, focus_arm, cubic]["weak_exact_delta"])) for p in GROUPS)
    label(6, 157.4, f"相对原生的弱火召回差和 95% 区间（百分点）  S-NPP {snpp}，NOAA-20 {noaa}。", 6.65, muted)
    label(6, 161.4, f"同规则引导减双三次的弱火同格净差为 {cubic_deltas} 格次，两组区间均含 0。按 UTC 日期配对重采样 2,000 次。",
          6.65, muted)
    note = ("35% 为已登记的灵敏度分支。季节开发日弱火少 1 格次。背景与候选范围对照为追加探索。"
            if boosted else "二分类头与弱火优先头均同意才换位。换入格此前须有至少一次有效 C07 热异常 >1 K。")
    label(6, 165.4, note, 6.65, muted)
    label(6, 169.4, "一格内按全部参考火点一对一匹配。换入数为相对原生新增的告警格次。蓝色为多命中或少背景告警。",
          6.65, muted)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path,
                        help="MARCH LOCK OUTPUT, SUMMARY OUTPUT with --tradeoffs or --strength, "
                             "or MARCH LOCK PAIRING OUTPUT with --target")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--tradeoffs", action="store_true", help="Use the three registered CSVs beside SUMMARY")
    mode.add_argument("--strength", action="store_true", help="Plot the 35%% sensitivity experiment from SUMMARY")
    mode.add_argument("--target", action="store_true", help="Plot the paired weak-fire target experiments")
    parser.add_argument("--ablation", action="store_true", help="With --target, plot paired contrasts and daily changes")
    parser.add_argument("--replace", action="store_true", help="Replace the current PNG")
    args = parser.parse_args()
    if args.ablation and not args.target:
        parser.error("--ablation requires --target")
    if args.target and len(args.paths) != 4:
        parser.error("Expected MARCH LOCK PAIRING OUTPUT with --target")
    if not args.target and len(args.paths) != (2 if args.tradeoffs or args.strength else 3):
        parser.error("Expected MARCH LOCK OUTPUT, or SUMMARY OUTPUT with --tradeoffs or --strength")
    *sources, output = args.paths
    if output.suffix.lower() != ".png" or (output.exists() and not args.replace):
        parser.error("Use a new PNG output path or explicitly pass --replace")
    with mpl.rc_context({"font.family": "sans-serif", "font.sans-serif": ["Microsoft YaHei", "Arial"]}):
        if args.target:
            march, lock_path, pairing_path = sources
            data = json.loads(march.read_bytes())
            lock_bytes, pairing_bytes = lock_path.read_bytes(), pairing_path.read_bytes()
            pairing = json.loads(pairing_bytes)
            if (data["lock"] != sha256(pairing_bytes).hexdigest()
                    or pairing["parent"] != sha256(lock_bytes).hexdigest()):
                raise ValueError("March target results do not refer to the provided pairing and lock")
            totals, effects = target_tables(data, json.loads(lock_bytes), pairing)
            with mpl.rc_context(TARGET_STYLE):
                if args.ablation:
                    fig = render_target_ablation(effects, data)
                else:
                    strata = json.loads(march.with_name("strata.json").read_bytes())
                    fig = render_target(power_bins(data, strata, totals))
        elif args.tradeoffs or args.strength:
            variants = STRENGTH_ARMS if args.strength else TRADEOFF_ARMS
            fig = render_tradeoffs(*load_tradeoffs(*sources, variants=variants), variants=variants)
        else:
            march, lock_path = sources
            data = json.loads(march.read_bytes())
            lock_bytes = lock_path.read_bytes()
            if data["lock"] != sha256(lock_bytes).hexdigest():
                raise ValueError("March results do not refer to the provided lock")
            lock = json.loads(lock_bytes)
            fig = render(*summarize(data, lock), lock)
        canvas = FigureCanvasAgg(fig)
        canvas.draw()
    raster = Image.frombuffer("RGBA", canvas.get_width_height(), canvas.buffer_rgba())
    indexed = raster.convert("RGB").quantize(colors=256, dither=Image.Dither.NONE)
    png = BytesIO()
    indexed.save(png, format="png", dpi=(600, 600), optimize=True)
    if png.tell() >= 1_000_000:
        raise ValueError("Figure must be smaller than 1 MB")
    with output.open("wb" if args.replace else "xb") as stream:
        stream.write(png.getbuffer())


if __name__ == "__main__":
    main()
