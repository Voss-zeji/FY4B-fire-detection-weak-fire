# Academic Figure Skill Asset Confirmation (verified against assets/figures/)
# (a) Paired horizontal bars → target_diagnostics.comparison → param inherit
# (b) Paired percentile intervals → target_diagnostics.comparison → param inherit
# (c-d) Tabulated counts → cross-type inherit → param inherit
# (--counts a-d) Mirrored count bars and day tallies → BarComparison/plot_comparison_Trajectory → param inherit
# (--perturbation) Signed count bars and tabulated counts → reuse the --counts visual system
# RULE: "native run" = load pre-rendered PNG via Image.open().ax.imshow().
#       "param inherit" = drawing function below that copies Class A/B/C values.
#       If a panel says "native run" and you write a drawing function, you broke the contract.

"""Reproduce the 600 dpi, two-column policy comparison from the locked tables."""

import argparse
import csv
from hashlib import sha256
from io import BytesIO, StringIO
import json
from math import isclose, isfinite
from pathlib import Path

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image, PngImagePlugin


# Academic Figure Skill Typography Baseline
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans"],
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 8,
    "figure.titlesize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "legend.frameon": False,
})

WIDTH, HEIGHT, DPI = 183, 143, 600
INK, GREEN, GREY = "#202C35", "#526824", "#6F8194"
PALE, RULE = "#F0F4EC", "#DDE4E8"
MARCH = ("S-NPP_day", "NOAA-20_day", "S-NPP_night", "NOAA-20_night")
TRANSFER = ("S-NPP_night", "NOAA-20_night", "transfer_night")
BASE_FIELDS = ("alerts", "days", "eligible", "weak_reference", "weak_exact", "weak_near", "background_alerts", "exact")


def read_table(folder, documents, prefix, table):
    name = f"{prefix}_{table}.csv"
    data = (folder / name).read_bytes()
    digest = sha256(data).hexdigest()
    if digest != documents[prefix]["tables"][table]:
        raise ValueError(f"Checksum mismatch for {name}")
    return list(csv.DictReader(StringIO(data.decode("utf-8-sig")))), (name, digest)


def assemble(folder):
    documents = {
        prefix: json.loads((folder / f"{prefix}_summary.json").read_bytes()) for prefix in ("point", "policy")
    }
    if documents["policy"]["independent"] is not False:
        raise ValueError("This figure describes the retrospective policy comparison")
    counts, a = read_table(folder, documents, "policy", "counts")
    effects, b = read_table(folder, documents, "policy", "effects")
    anchors, c = read_table(folder, documents, "point", "counts")

    def values(rows, panel, budget, stage, arm, control=None):
        row, = (r for r in rows if (r["panel"], r["budget"], r["stage"], r["arm"], r.get("control")) ==
                (panel, budget, stage, arm, control))
        return row

    def match(panel, budget, stage, arm, control):
        trial = values(counts, panel, budget, stage, arm)
        prior = values(counts, panel, budget, stage, control)
        same = values(anchors, panel, budget, stage, control)
        if any(trial[k] != prior[k] for k in ("alerts", "eligible", "weak_reference")):
            raise ValueError(f"Unmatched quota or scoring support in {panel}")
        if any(int(prior[k]) != int(same[k]) for k in BASE_FIELDS):
            raise ValueError(f"Point-study baseline has changed in {panel}")
        effect = values(effects, panel, budget, stage, arm, control)
        for key in ("weak_exact", "exact", "background_alerts"):
            if int(trial[key]) - int(prior[key]) != int(effect[f"{key}_delta"]):
                raise ValueError(f"Inconsistent {key} effect in {panel}")
        for kind, metric in (("weak", "weak_exact"), ("positive", "exact")):
            if int(effect[f"{kind}_gained"]) - int(effect[f"{kind}_lost"]) != int(effect[f"{metric}_delta"]):
                raise ValueError(f"Inconsistent gained/lost cells in {panel}")
        center, lo, hi = (float(effect[f"weak_exact_{k}"]) for k in ("pp", "lo", "hi"))
        expected = 100 * int(effect["weak_exact_delta"]) / int(prior["weak_reference"])
        if not (isfinite(lo) and isfinite(hi) and lo <= center <= hi
                and isclose(center, expected, rel_tol=0, abs_tol=5.1e-9)
                and int(effect["weak_exact_draws"]) == 2000):
            raise ValueError(f"Invalid paired interval in {panel}")
        return trial, prior, effect

    march = [match(panel, "fhs", "retrospective", "adaptive", "fhs") for panel in MARCH]
    native = [
        match(panel, "released", "combined" if panel == "transfer_night" else "retrospective", "protected", "native")
        for panel in TRANSFER
    ]
    return march, native, dict((a, b, c))


def signed(value):
    n = int(value)
    return f"{n:+d}".replace("-", "−") if n else "0"


def assemble_counts(folder):
    prefixes = ("fhs_pulse", "fhs_weather", "fhs_injection")
    methods = (("adaptive", "Adaptive", prefixes[0]), ("pulse", "Pulse", prefixes[0]),
               ("weather", "Weather", prefixes[1]), ("injection", "Injection 融合", prefixes[2]),
               ("unmixed", "Unmixed 单头", prefixes[2]))
    documents, sources, tables = {}, {}, {}
    for prefix in prefixes:
        summary = f"{prefix}_summary.json"
        payload = (folder / summary).read_bytes()
        documents[prefix] = json.loads(payload)
        if documents[prefix]["independent"] is not False:
            raise ValueError(f"Expected a retrospective study in {summary}")
        sources[summary] = sha256(payload).hexdigest()
        for table in ("counts", "daily", "effects"):
            tables[prefix, table], receipt = read_table(folder, documents, prefix, table)
            sources.update([receipt])

    days = {f"2024-03-{day:02d}" for day in range(19, 29)}
    fields = ("weak_exact_method_only", "weak_exact_fhs_only", "weak_exact_delta")
    common = ("cores", "scans", "common_cells", "alerts", "weak_reference", "weak_exact_fhs", "weak_gain_ceiling")
    panels = {}
    for panel in MARCH:
        rows = []
        for arm, title, prefix in methods:
            key = (panel, "retrospective", arm, "fhs")
            count, daily, effects = (
                [r for r in tables[prefix, table] if (r["panel"], r["stage"], r["arm"], r["control"]) == key]
                for table in ("counts", "daily", "effects")
            )
            count, = count
            effect, = effects
            daily = sorted(daily, key=lambda row: row["date"])
            if len(daily) != len(days) or {r["date"] for r in daily} != days:
                raise ValueError(f"Incomplete UTC dates for {panel} {arm}")
            daily_net = [int(r["weak_exact_delta"]) for r in daily]
            method_only, fhs_only, net = (int(count[field]) for field in fields)
            pair = (int(count["weak_exact_method"]), int(count["weak_exact_fhs"]))
            day_tally = (sum(n > 0 for n in daily_net), daily_net.count(0), sum(n < 0 for n in daily_net))
            ceiling = (int(effect["weak_gain_ceiling"]), int(effect["weak_gain_ceiling_days"]),
                       float(effect["weak_gain_ceiling_p_min_two_sided"]))
            support = tuple(int(count[field]) for field in common)
            if (any(int(count[field]) != sum(int(r[field]) for r in daily) for field in (*fields, *common))
                    or any(int(r["alerts_method"]) != int(r["alerts_fhs"]) or int(r["alerts_fhs"]) != int(r["alerts"])
                           or int(r[fields[0]]) - int(r[fields[1]]) != int(r[fields[2]]) for r in [count, *daily])
                    or pair != (int(count["weak_exact_shared"]) + method_only, int(count["weak_exact_shared"]) + fhs_only)
                    or net != int(effect["weak_exact_delta"])
                    or not (int(count["dates"]) == int(effect["dates"]) == len(days))
                    or day_tally != tuple(int(effect[f"weak_exact_{kind}_days"]) for kind in ("positive", "tied", "negative"))
                    or ceiling[0] != int(count["weak_gain_ceiling"])
                    or ceiling[1] != sum(int(r["weak_gain_ceiling"]) > 0 for r in daily)
                    or not isclose(ceiling[2], min(1., 2.**(1 - ceiling[1])), rel_tol=0, abs_tol=5.1e-9)):
                raise ValueError(f"Inconsistent counts, dates or bounds for {panel} {arm}")
            paired_support = (support, [tuple(int(r[field]) for field in common) for r in daily], ceiling)
            if rows and paired_support != rows[0]["support"]:
                raise ValueError(f"Different reference support or FHS baseline among arms in {panel}")
            rows.append(dict(arm=arm, title=title, method_only=method_only, fhs_only=fhs_only, pair=pair,
                             net=net, days=day_tally, support=paired_support))
        panels[panel] = rows
    return panels, sources


def make_count_figure(panels):
    height = 122
    official, candidate = "#8899AC", "#1C746F"
    fig = Figure(figsize=(WIDTH / 25.4, height / 25.4), dpi=DPI, facecolor="white")

    def label(x, y, text, *, size=7, bold=False, align="left", color=INK):
        fig.text(x / WIDTH, 1 - y / height, text, fontsize=size, fontweight="bold" if bold else "normal",
                 color=color, ha=align, va="center")

    def rule(y):
        fig.add_artist(Line2D([5 / WIDTH, 178 / WIDTH], [1 - y / height] * 2, transform=fig.transFigure,
                              color=RULE, linewidth=.55))

    label(5, 6, "同域同额下的弱火参考关联", size=10, bold=True)
    label(5, 12, "2024 年 3 月 19–28 日（UTC） · 历史回顾 · 共同有效域内逐核心固定 FHS 告警数", size=7.4)
    for x, color, name in ((5, official, "FHS 独有关联"), (36, candidate, "方案独有关联")):
        fig.add_artist(Rectangle((x / WIDTH, 1 - 19 / height), 4 / WIDTH, 2 / height,
                                 transform=fig.transFigure, color=color, lw=0))
        label(x + 6, 18, name)
    label(68, 18, "VIIRS 弱火参考   0 < FRP < 10 MW", size=7)
    rule(22)

    largest = max(max(r["fhs_only"], r["method_only"]) for rows in panels.values() for r in rows)
    limit = max(10, 10 * ((largest + 11) // 10))
    ticks = [-limit, -limit // 2, 0, limit // 2, limit]
    for index, panel in enumerate(MARCH):
        sensor, phase = panel.split("_")
        x, y = 5 + 91 * (index % 2), 26 + 40 * (index // 2)
        label(x, y, "abcd"[index], size=8, bold=True)
        label(x + 5, y, f"{sensor} {'白天' if phase == 'day' else '夜间'}", size=8, bold=True)
        label(x + 68, y + 4.1, "净差", size=6.4, bold=True, align="center")
        label(x + 78, y + 4.1, "胜/平/负", size=6.4, bold=True, align="center")
        ax = fig.add_axes([(x + 20) / WIDTH, 1 - (y + 31) / height, 42 / WIDTH, 25 / height])
        ax.set(xlim=(-limit * 1.1, limit * 1.1), ylim=(4.5, -.5), yticks=[], xticks=ticks)
        ax.set_xticklabels([abs(tick) for tick in ticks], fontsize=6.3)
        ax.tick_params(axis="x", direction="out", length=2.3, colors=INK, pad=1.7)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color(GREY)
        ax.axvline(0, color=GREY, lw=.55, zorder=1)
        for position, arm in enumerate(panels[panel]):
            row_y = y + 8.5 + 5 * position
            label(x, row_y, arm["title"], size=7.0)
            label(x + 68, row_y, signed(arm["net"]), align="center", bold=True,
                  color=candidate if arm["net"] > 0 else INK)
            label(x + 78, row_y, "/".join(map(str, arm["days"])), align="center")
            for side, field, color in ((-1, "fhs_only", official), (1, "method_only", candidate)):
                count = arm[field]
                ax.barh(position, side * count, height=.48, color=color, zorder=2)
                ax.annotate(str(count), (side * count, position), xytext=(2.2 * side, 0),
                            textcoords="offset points", color=INK, fontsize=6.6,
                            ha="left" if side > 0 else "right", va="center")

    rule(102)
    snpp, noaa = (panels[key][0]["support"][2] for key in ("S-NPP_night", "NOAA-20_night"))
    bounds = (f"S-NPP +{snpp[0]}、NOAA-20 +{noaa[0]} 格次。"
              f"两组各 {snpp[1]} 天有上升空间，整日换标最小双侧 p = {snpp[2]:g}。"
              if snpp[1:] == noaa[1:] else
              f"S-NPP +{snpp[0]} 格次（{snpp[1]} 天，p ≥ {snpp[2]:g}），"
              f"NOAA-20 +{noaa[0]} 格次（{noaa[1]} 天，p ≥ {noaa[2]:g}）。")
    pairs = ["/".join(map(str, next(r["pair"] for r in panels[key] if r["arm"] == "unmixed"))) for key in MARCH]
    label(5, 106, "单位为同格关联格次。净差为方案独有减 FHS 独有，胜/平/负按 UTC 日净差计数。", size=6.7)
    label(5, 111, "夜间理论上限   " + bounds, size=6.7)
    label(5, 116, f"单用热注入时序头（方案/FHS，按 S-NPP、NOAA-20 排列）白天 {pairs[0]}、{pairs[1]}，"
                  f"夜间 {pairs[2]}、{pairs[3]}。", size=6.7)
    return fig


def assemble_perturbation(folder):
    rounds = (("perturbation", "integrated"), ("perturbation_fusion", "fusion"), ("perturbation_route", "route"))
    documents, sources, rows, baseline = {}, {}, {}, {}
    previous_lock = None
    for prefix, primary in rounds:
        summary_name, lock_name = f"{prefix}_summary.json", f"{prefix}_lock.json"
        summary_data, lock_data = ((folder / name).read_bytes() for name in (summary_name, lock_name))
        summary, lock = json.loads(summary_data), json.loads(lock_data)
        digest = sha256(lock_data).hexdigest()
        if (summary["independent"] is not False or summary["lock"] != digest or lock["primary"] != primary
                or (previous_lock is not None and lock["parent"] != previous_lock)):
            raise ValueError(f"Unmatched retrospective study or lock for {prefix}")
        previous_lock = digest
        sources.update({summary_name: sha256(summary_data).hexdigest(), lock_name: digest})
        documents[prefix] = summary
        counts, receipt = read_table(folder, documents, prefix, "counts")
        objectives, test_receipt = read_table(folder, documents, prefix, "objectives")
        sources.update((receipt, test_receipt))
        arms = (primary, "nearest", "bicubic") if primary == "route" else (primary,)
        for panel in MARCH:
            day = panel.endswith("_day")
            metric = "background_alerts" if day else "weak_exact"
            for arm in arms:
                count, = (r for r in counts if (r["panel"], r["stage"], r["arm"], r["control"]) ==
                          (panel, "retrospective", arm, "fhs"))
                test, = (r for r in objectives if (r["panel"], r["arm"], r["control"]) == (panel, arm, "fhs"))
                fields = (metric, "weak_exact", "faint_exact", "low_exact")
                pairs = {key: tuple(int(count[f"{key}_{side}"]) for side in ("fhs", "method")) for key in fields}
                net = {key: method - fhs for key, (fhs, method) in pairs.items()}
                advantage = -net[metric] if day else net[metric]
                common = tuple(int(count[key]) for key in ("dates", "scans", "cores", "common_cells", "alerts",
                                                          "weak_reference", "weak_exact_fhs", "background_alerts_fhs",
                                                          "faint_exact_fhs", "low_exact_fhs"))
                if (baseline.setdefault(panel, common) != common or common[0] != 10
                        or int(count["alerts_method"]) != int(count["alerts_fhs"]) or common[4] != int(count["alerts_fhs"])
                        or any(delta != int(count[f"{key}_delta"]) for key, delta in net.items())
                        or any(pairs["weak_exact"][i] != pairs["faint_exact"][i] + pairs["low_exact"][i] for i in (0, 1))
                        or test["objective"] != ("background_reduction" if day else "weak_gain")
                        or (int(test["advantage"]), int(test["weak_delta"])) != (advantage, net["weak_exact"])):
                    raise ValueError(f"Inconsistent paired counts for {prefix}, {panel}, {arm}")
                rows[arm, panel] = dict(quota=common[4], pair=pairs[metric], advantage=advantage, net=net,
                                        meets_goal=test["meets_goal"] == "True")
        if summary["all_scenes"] != all(rows[primary, panel]["meets_goal"] for panel in MARCH):
            raise ValueError(f"Inconsistent scene assessment for {prefix}")
    return rows, sources


def make_perturbation_figure(rows):
    height = 144
    positive, negative = "#1C746F", "#A25435"
    fig = Figure(figsize=(WIDTH / 25.4, height / 25.4), dpi=DPI, facecolor="white")

    def label(x, y, value, *, size=7, bold=False, align="left", color=INK):
        fig.text(x / WIDTH, 1 - y / height, value, fontsize=size, fontweight="bold" if bold else "normal",
                 color=color, ha=align, va="center")

    def rule(y):
        fig.add_artist(Line2D([5 / WIDTH, 178 / WIDTH], [1 - y / height] * 2, transform=fig.transFigure,
                              color=RULE, linewidth=.55))

    def color(value):
        return positive if value > 0 else negative if value < 0 else GREY

    methods = (("integrated", "第 1 轮  Integrated"), ("fusion", "第 2 轮  Fusion"), ("route", "第 3 轮  Route"))
    centers = (49, 86, 123, 160)
    label(5, 7, "热扰动模拟的三轮 FHS 配对计数", size=10, bold=True)
    label(5, 13, "2024 年 3 月 19–28 日（UTC）回顾 · 逐核心同一有效域、同一 FHS 告警名额 K · 三轮主分支均采用学习型 C13 超分", size=7.1)
    rule(18)
    label(5, 23.5, "a   白天目录背景告警减少（FHS − 方案）", size=8, bold=True)
    label(105, 23.5, "b   夜间弱火同格净增（方案 − FHS）", size=8, bold=True)
    bound = max(abs(rows[arm, panel]["advantage"]) for arm, _ in methods for panel in MARCH)
    tick = max(2, 2 * ((bound + 1) // 2))
    for i, (arm, name) in enumerate(methods):
        label(5, 37.6 + 7.2 * i, name, size=7)
    for x, panel in zip(centers, MARCH, strict=True):
        sensor = panel.split("_")[0]
        label(x, 30.6, f"{sensor}   K 合计 {rows['route', panel]['quota']}", size=6.7, align="center", bold=True)
        ax = fig.add_axes([(x - 15.8) / WIDTH, 1 - 55.6 / height, 31.6 / WIDTH, 21.6 / height])
        ax.set(xlim=(-tick * 1.33, tick * 1.33), ylim=(2.5, -.5), yticks=[], xticks=(-tick, 0, tick))
        ax.tick_params(axis="x", length=2.3, pad=1.6, colors=GREY, labelsize=6.3)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color(RULE)
        ax.axvline(0, color=GREY, linewidth=.58)
        for i, (arm, _) in enumerate(methods):
            value = rows[arm, panel]["advantage"]
            if value:
                ax.barh(i, value, height=.44, color=color(value))
            else:
                ax.plot(0, i, "o", ms=2.6, color=GREY)
            side = 1 if value >= 0 else -1
            ax.annotate(signed(value), (value, i), xytext=(2.4 * side if value else 3.6, 0), textcoords="offset points",
                        ha="left" if side > 0 else "right", va="center", color=color(value), fontsize=7)

    rule(62)
    label(5, 67.1, "c   VIIRS 弱火同格净差，按 FRP（MW）分档", size=8, bold=True)
    label(178, 67.1, "格次（方案 − FHS）", size=6.7, align="right", color=GREY)
    for x, panel in zip(centers, MARCH, strict=True):
        sensor, phase = panel.split("_")
        label(x, 73.5, f"{sensor} {'白天' if phase == 'day' else '夜间'}", align="center", bold=True)
        for offset, name in zip((-10, 0, 10), ("合计", "<3", "3–10"), strict=True):
            label(x + offset, 78.1, name, size=6.4, align="center", color=GREY)
        for i, (arm, _) in enumerate(methods):
            diffs = rows[arm, panel]["net"]
            for offset, metric in zip((-10, 0, 10), ("weak_exact", "faint_exact", "low_exact"), strict=True):
                value = diffs[metric]
                label(x + offset, 83.5 + 5 * i, signed(value), align="center", bold=offset == -10,
                      color=color(value) if offset == -10 else INK)
    for i, (_, name) in enumerate(methods):
        label(5, 83.5 + 5 * i, name)

    rule(98)
    label(5, 103, "d   第 3 轮 C13 输入分支各自与 FHS 配对", size=8, bold=True)
    label(178, 103, "格次（FHS → 方案）", size=6.7, align="right", color=GREY)
    for x, panel in zip(centers, MARCH, strict=True):
        sensor, phase = panel.split("_")
        label(x, 109.3, f"{sensor} {'昼间背景' if phase == 'day' else '夜间弱火'}", size=6.7,
              align="center", bold=True)
    for i, (arm, name) in enumerate((("nearest", "原生 4 km 父格"), ("bicubic", "守恒双三次"),
                                     ("route", "学习型 C13 超分"))):
        y = 114.8 + 5 * i
        label(5, y, name, bold=arm == "route")
        for x, panel in zip(centers, MARCH, strict=True):
            official, method = rows[arm, panel]["pair"]
            label(x, y, f"{official} → {method}", align="center", bold=arm == "route")

    rule(129)
    label(5, 133.6, "弱火为 0 < FRP < 10 MW，3 MW 计入第二档。背景为目录筛选格，VIIRS 与 MODIS 仅作关联参考。", size=6.5)
    tallies = "、".join(str(sum(rows[arm, panel]["meets_goal"] for panel in MARCH)) for arm, _ in methods)
    label(5, 138.1, f"按 UTC 日换标、四场景 Holm 校正，三轮达到各自目标的场景数依次为 {tallies}（每轮共 4 组）。", size=6.5)
    return fig


def make_figure(march, native):
    fig = Figure(figsize=(WIDTH / 25.4, HEIGHT / 25.4), dpi=DPI, facecolor="white")

    def label(x, y, text, *, size=7, bold=False, align="left", color=INK):
        fig.text(x / WIDTH, 1 - y / HEIGHT, text, fontsize=size, fontweight="bold" if bold else "normal",
                 color=color, ha=align, va="center")

    def title(x, y, letter, text):
        label(x, y, letter, size=9, bold=True)
        label(x + 6, y, text, size=8, bold=True)

    def axis(x, y, w, h):
        return fig.add_axes([x / WIDTH, 1 - (y + h) / HEIGHT, w / WIDTH, h / HEIGHT])

    def table(top, cols, heads, entries):
        backdrop = axis(5, top - 2.3, 173, 4.6)
        backdrop.set_facecolor(PALE)
        backdrop.set(xticks=[], yticks=[])
        backdrop.spines[:].set_visible(False)
        for i, (x, text) in enumerate(zip(cols, heads, strict=True)):
            label(x, top, text, size=6.6, bold=True, align="left" if not i else "center")
        for row, items in enumerate(entries, 1):
            for i, (x, text) in enumerate(zip(cols, items, strict=True)):
                label(x, top + 4.6 * row, text, size=7, align="left" if not i else "center")

    label(5, 5.5, "FY-4B weak-fire ranking at matched alert counts", size=10, bold=True)
    label(5, 11, "March 2024  |  Common FY-4B and FHS support with the FHS quota held fixed in each core", size=7.5)
    title(5, 19, "a", "Same-cell weak-fire matches")
    title(97, 19, "b", "Weak-fire recall difference")

    count, contrast = axis(28, 29, 55, 32), axis(97, 29, 80, 32)
    rows = list(range(len(march)))
    labels = [panel.replace("_", "  ") for panel in MARCH]
    for ax in (count, contrast):
        ax.set_ylim(3.5, -.5)
        ax.set_yticks(rows)
        ax.tick_params(axis="y", length=0, pad=3, labelsize=7)
        ax.tick_params(axis="x", length=2.7, labelsize=6.5)
        ax.spines["left"].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", linewidth=.4, color=RULE)
    count.set_yticklabels(labels, color=INK)
    contrast.tick_params(axis="y", labelleft=False)
    for i, (legend, color) in enumerate((("Adaptive", GREEN), ("FHS", GREY))):
        bars = count.barh([y + (i - .5) * .36 for y in rows], [int(r[i]["weak_exact"]) for r in march],
                          height=.30, color=color, label=legend)
        count.bar_label(bars, padding=2, fontsize=7, color=INK)
    count.set(xlim=(0, 42), xticks=[0, 10, 20, 30, 40])
    count.set_xlabel("Matched cells", fontsize=7)
    count.legend(loc="lower center", bbox_to_anchor=(.52, 1.03), ncol=2,
                 fontsize=7, borderaxespad=.15, handlelength=1.2, columnspacing=1.8)
    contrast.axvline(0, color=GREY, lw=.70, ls="--")
    for y, (_, _, r) in enumerate(march):
        lo, mid, hi = (float(r[f"weak_exact_{key}"]) for key in ("lo", "pp", "hi"))
        contrast.hlines(y, lo, hi, lw=1.05, color=INK)
        contrast.vlines([lo, hi], y - .09, y + .09, lw=.8, color=INK)
        contrast.plot(mid, y, "o", ms=4.4, color=GREEN, zorder=3)
    contrast.set(xlim=(-.24, .87), xticks=[-.2, 0, .2, .4, .6, .8])
    contrast.set_xlabel("Adaptive minus FHS (percentage points)", fontsize=7)
    label(177, 25.2, "95% paired interval by UTC date", size=7, align="right")

    title(5, 74, "c", "Alert burden and all-fire turnover at FHS quotas")
    table(79.2, (8, 52, 83, 117, 157),
          ("VIIRS group", "Alerts per arm", "Weak-fire refs.", "Background Δ", "All fires gained / lost (net)"),
          [(group, t["alerts"], f"{int(t['weak_reference']):,}", signed(e["background_alerts_delta"]),
            f"{signed(e['positive_gained'])} / {signed(-int(e['positive_lost']))}  ({signed(e['exact_delta'])})")
           for group, (t, _, e) in zip(labels, march, strict=True)])

    title(5, 105, "d", "Protected versus native at native quotas, night")
    table(110.2, (8, 52, 83, 117, 157),
          ("Reference group", "Alerts per arm", "Weak exact", "Weak within one cell", "Background alerts"),
          [(name, t["alerts"], *(f"{f[k]} → {t[k]}" for k in ("weak_exact", "weak_near", "background_alerts")))
           for name, (t, f, _) in zip(("S-NPP 2024", "NOAA-20 2024", "2026 transfer"), native, strict=True)])

    label(5, 130.5, "Weak fire is 0 < VIIRS FRP < 10 MW. Intervals use 2,000 paired bootstrap resamples of the 10 UTC dates.", size=6.6)
    label(5, 134.7, "Adaptive uses 35% full-domain reranking by day. Protected retains native daytime ranks. Both switch by per-core K at night.", size=6.6)
    label(5, 138.9, "Arrows read native → Protected. Background refers to the catalog. Policy results are retrospective and exploratory.", size=6.6)
    return fig


def png_bytes(fig, sources):
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    image = Image.frombuffer("RGBA", canvas.get_width_height(), canvas.buffer_rgba(), "raw", "RGBA", 0, 1).convert("RGB")
    metadata = PngImagePlugin.PngInfo()
    for file, digest in sources.items():
        metadata.add_text(f"SHA-256 {file}", digest)
    out = BytesIO()
    image.save(out, format="PNG", dpi=(DPI, DPI), optimize=True, pnginfo=metadata)
    data = out.getvalue()
    if len(data) >= 1_000_000:
        raise ValueError("Figure exceeds 1 MB")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("results/module3"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--counts", action="store_true", help="Draw the retrospective FHS association counts")
    mode.add_argument("--perturbation", action="store_true", help="Draw the three thermal-perturbation rounds")
    parser.add_argument("--replace", action="store_true", help="Replace a previously generated point comparison")
    args = parser.parse_args()
    if args.counts or args.perturbation:
        if args.perturbation:
            assemble_counts_for_plot, figure = assemble_perturbation, make_perturbation_figure
            dest = args.folder / "perturbation_associations.png"
        else:
            assemble_counts_for_plot, figure = assemble_counts, make_count_figure
            dest = args.folder / "fhs_associations.png"
        panels, sources = assemble_counts_for_plot(args.folder)
        with mpl.rc_context({"font.sans-serif": ["Microsoft YaHei", "Noto Sans SC", "Noto Sans CJK SC", "Arial"]}):
            data = png_bytes(figure(panels), sources)
    else:
        march, native, sources = assemble(args.folder)
        data = png_bytes(make_figure(march, native), sources)
        dest = args.folder / "point_comparison.png"
    if args.replace or not dest.exists():
        with dest.open("wb" if args.replace else "xb") as stream:
            stream.write(data)
    elif dest.read_bytes() != data:
        raise ValueError(f"Different PNG already exists at {dest}")
    print(f"{dest}  {len(data):,} bytes  SHA-256 {sha256(data).hexdigest()}")


if __name__ == "__main__":
    main()
