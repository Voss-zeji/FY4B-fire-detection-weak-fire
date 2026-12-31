# Academic Figure Skill Asset Confirmation (verified against assets/figures/)
# (a) Annotated comparison matrix → cross-type inherit (joint_figure.py) → param inherit
# (b) Paired intervals → cross-type inherit (limits_figure.py) → param inherit
# (--tradeoffs) Annotated daily and cumulative effects → cross-type inherit (joint_figure.py) → param inherit
# (--target) Coverage bars, count comparison and paired intervals → cross-type inherit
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
TARGET_FIELDS = ("faint_exact", "low_exact", "weak_exact", "weak_near", "edge_weak_exact", "background_alerts")
TARGET_NAMES = dict(zip(TARGET_ARMS, ("原生投票", "35% 弱火排序", "首轮 · 引导", "首轮 · 双三次",
                                     "云边轮 · 引导", "云边轮 · 双三次"), strict=True),
                    edge_parent="云边轮 · 父格", edge_blend="云边轮 · 混合排序",
                    edge_sensitive="云边轮 · 高权重", robust_guided="全域稳健头 · 引导")


def target_tables(data, lock, pairing):
    """Bind the plotted March night counts to common support and paired-day summaries."""
    from .target_metrics import summarize as summarize_target

    if data["independent"] is not False or (lock["stage"], lock["primary"]) != ("cloud", "edge_guided"):
        raise ValueError("Expected the cloud-round retrospective replay")
    chosen = pairing["policy"]["night"]
    arms = tuple(dict.fromkeys((*TARGET_ARMS, chosen)))
    pairs = [("mix_guided", control) for control in ("native", "boost", "mix_cubic", "context_guided", "restricted")]
    pairs += [("edge_guided", "native"), ("edge_guided", "edge_cubic")]
    if chosen != "native" and (chosen, "native") not in pairs:
        pairs.append((chosen, "native"))
    pairs.append(("edge_guided", "mix_guided"))
    required = set(arms) | {control for _, control in pairs}
    if chosen not in TARGET_NAMES or not required <= set(lock["methods"]):
        raise ValueError("Incomplete cloud-round methods")
    totals, effects = {}, {}
    dates = {f"2024-03-{day:02}" for day in range(19, 29)}
    for panel in GROUPS:
        scans = data["panels"][panel]["released"]
        if {stamp[:10] for stamp in scans} != dates or any(row["stage"] != "retrospective" for row in scans.values()):
            raise ValueError(f"Incomplete March retrospective dates: {panel}")
        sums = {arm: Counter() for arm in sorted(required)}
        for stamp, row in scans.items():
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
                    raise ValueError(f"Unmatched quota or weak-fire counts: {panel}, {stamp}, {arm}")
                sums[arm].update(counts)
            if (native["candidate_weak"] != native["pool_weak"]
                    or len({row["methods"][arm]["counts"]["candidate_weak"]
                            for arm in TARGET_ARMS[2:]}) != 1):
                raise ValueError(f"Unexpected candidate support: {panel}, {stamp}")
        totals[panel] = sums
        effects[panel] = {pair: summarize_target(scans, *pair) for pair in pairs}
        for (arm, control), summary in effects[panel].items():
            if (summary["weak_exact_delta"] != sums[arm]["weak_exact"] - sums[control]["weak_exact"]
                    or summary["weak_exact_draws"] != BOOTSTRAP_DRAWS):
                raise ValueError(f"Inconsistent weak-fire contrast: {panel}, {arm}, {control}")
    return totals, effects, arms, pairs, chosen


def render_target(totals, effects, arms, pairs, chosen):
    ink, muted, rule = "#1D2933", "#53616B", "#CAD4DA"
    native, boost, mix, edge = "#627078", "#A66026", "#28669D", "#176A60"
    blue, copper, pale_blue, pale_copper = "#215F90", "#994B20", "#E9F2F8", "#FAEDE3"
    colors = {"native": native, "boost": boost, "mix_guided": mix, "mix_cubic": mix}
    colors.update({key: edge for key in TARGET_NAMES if key not in colors})
    y_c = 118 + 4.6 * (len(arms) - len(TARGET_ARMS))
    height = y_c + 31 + 5.1 * len(pairs)
    fig = Figure(figsize=(183 / 25.4, height / 25.4), dpi=600, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 183), ylim=(height, 0))
    ax.set_axis_off()

    def label(x, y, value, size=7, color=ink, *, bold=False, align="left"):
        ax.text(x, y, value, size=size, color=color, ha=align, va="center",
                fontweight="bold" if bold else "normal", linespacing=1.02)

    def line(x, y, xx, yy, color=rule, lw=0.55):
        ax.plot((x, xx), (y, yy), color=color, lw=lw, solid_capstyle="butt", zorder=0)

    def box(x, y, w, h, color):
        ax.add_patch(Rectangle((x, y), w, h, color=color, linewidth=0, zorder=-1))

    def heading(y, letter, title, note):
        line(6, y - 4.8, 177, y - 4.8, ink, 0.72)
        label(6, y, letter, 9, mix, bold=True)
        label(12, y, title, 8.5, bold=True)
        label(177, y, note, 6.55, muted, align="right")

    def signed(value, digits=0):
        return f"{value:+.{digits}f}".replace("-", "−") if round(value, digits) else f"{0:.{digits}f}"

    edge_pair = ("edge_guided", "mix_guided")
    intervals = {}
    for panel in GROUPS:
        for pair in pairs:
            metric = "edge_weak_exact" if pair == edge_pair else "weak_exact"
            intervals[panel, pair] = tuple(effects[panel][pair][f"{metric}_{suffix}"] for suffix in ("pp", "lo", "hi"))
    expands = all(totals[p]["mix_guided"]["candidate_weak"] > totals[p]["native"]["candidate_weak"] for p in GROUPS)
    contains_zero = all(lo <= 0 <= hi for _, lo, hi in intervals.values())
    title = ("候选覆盖扩大，弱火同格召回差的 95% 区间均含 0" if expands and contains_zero
             else "夜间弱火专项试验的候选覆盖与配对命中")

    starts = (41, 111)
    label(6, 7.2, title, 10.5, bold=True)
    label(6, 13, "FY-4B 原生 2 km  /  2024 年 3 月 19–28 日已见窗口回顾  /  逐核心固定原生告警名额 K", 7, muted)
    heading(22.5, "a", "候选范围覆盖的弱火参考", "进入候选范围的弱火格次 / 全部弱火参考格次")
    label(6, 35, "原生候选范围", 7, native, bold=True)
    label(6, 41, "两轮共同扩展范围", 7, mix, bold=True)
    for panel, start in zip(GROUPS, starts, strict=True):
        label(start + 29, 28.5, panel.rsplit("_", 1)[0], 7.25, bold=True, align="center")
        for fraction in (0, .25, .5, .75, 1):
            x = start + 40 * fraction
            line(x, 32, x, 45, rule, .4)
            label(x, 48.1, f"{fraction:.0%}", 6.3, muted, align="center")
        for arm, y, color in (("native", 35, native), ("mix_guided", 41, mix)):
            row = totals[panel][arm]
            n, ref = row["candidate_weak"], row["weak_reference"]
            box(start, y - 1.25, 40 * n / ref, 2.5, color)
            label(start + 58, y, f"{n:,} / {ref:,}", 7, color, bold=True, align="right")
    label(6, 53.1, "两轮共用扩展候选范围。弱火指 VIIRS 火辐射功率大于 0 且小于 10 MW 的参考格次。", 6.75, muted)

    heading(61.4, "b", "固定名额下的命中与目录背景告警", "原生为计数，其余为相对原生的净变化（格次）")
    columns = ("(0, 3)\nMW 同格", "[3, 10)\nMW 同格", "弱火\n同格", "弱火\n一格内", "云边弱火\n同格", "目录背景\n告警")
    row_y = {arm: 81.5 + 4.6 * i for i, arm in enumerate(arms)}
    for arm, y in row_y.items():
        label(6, y, TARGET_NAMES[arm], 7, colors[arm], bold=arm in ("native", "mix_guided", "edge_guided", chosen))
    for panel, start in zip(GROUPS, starts, strict=True):
        base = totals[panel]["native"]
        label(start + 29, 67.9, f"{panel.rsplit('_', 1)[0]} · 告警 {base['alerts']:,}", 7.2, bold=True, align="center")
        line(start - 3.3, 77.9, start + 63.5, 77.9)
        line(start - 3.3, 84, start + 63.5, 84)
        for j, (metric, title) in enumerate(zip(TARGET_FIELDS, columns, strict=True)):
            x = start + 10.95 * j
            label(x, 73.6, title, 6.35, muted, bold=metric == "weak_exact", align="center")
            for arm, y in row_y.items():
                count = totals[panel][arm][metric]
                change = count - base[metric]
                favorable = change < 0 if metric == "background_alerts" else change > 0
                color = native if arm == "native" else (blue if favorable else copper if change else muted)
                if arm != "native" and change:
                    box(x - 4.3, y - 1.8, 8.6, 3.6, pale_blue if favorable else pale_copper)
                label(x, y, f"{count:,}" if arm == "native" else signed(change), 7, color,
                      bold=metric == "weak_exact", align="center")
    label(6, y_c - 8.5, "一格内为仅以弱火作参考的一对一匹配。蓝色表示命中增多或目录背景告警减少。", 6.75, muted)

    heading(y_c, "c", "弱火同格召回差的日期配对区间", "点为合并召回差，横线为 95% 区间（百分点）")
    furthest = max(abs(value) for interval in intervals.values() for value in interval)
    limit = max(.2, ceil(5 * furthest) / 5)
    first_y = y_c + 15.5
    last_y = first_y + 5.1 * (len(pairs) - 1)
    control_names = {"native": "原生", "boost": "35% 排序", "mix_cubic": "同头双三次", "edge_cubic": "同头双三次",
                     "context_guided": "时序上下文头", "restricted": "限原候选范围", "mix_guided": "首轮引导"}
    for i, (arm, control) in enumerate(pairs):
        caption = {"mix_guided": "首轮引导", "edge_guided": "云边引导", "edge_cubic": "云边双三次"}.get(arm, TARGET_NAMES[arm])
        label(6, first_y + 5.1 * i, f"{caption} − {control_names[control]}", 6.8, colors[arm],
              bold=(arm, control) in (("mix_guided", "native"), edge_pair))
        if (arm, control) in (("edge_guided", "native"), edge_pair):
            y = first_y + 5.1 * i - 2.6
            line(6, y, 177, y)
    for panel, start in zip(GROUPS, starts, strict=True):
        def xpos(value):
            return start + 18 * (1 + value / limit)

        label(start + 29, y_c + 5.3, panel.rsplit("_", 1)[0], 7.15, bold=True, align="center")
        for tick in (-limit, -limit / 2, 0, limit / 2, limit):
            x = xpos(tick)
            line(x, y_c + 12.2, x, last_y + 2.2, native if tick == 0 else rule, .8 if tick == 0 else .45)
            label(x, y_c + 9.7, signed(tick, 1) if tick else "0", 6.35, muted, align="center")
        for i, (arm, control) in enumerate(pairs):
            y = first_y + 5.1 * i
            point, lo, hi = intervals[panel, (arm, control)]
            color = colors[arm]
            ax.hlines(y, xpos(lo), xpos(hi), color=color, linewidth=.95)
            ax.vlines((xpos(lo), xpos(hi)), y - .65, y + .65, color=color, linewidth=.8)
            ax.plot(xpos(point), y, marker="o" if control == "native" else "D", markersize=3.4,
                    color=color, markerfacecolor=color if control == "native" else "white")
            label(start + 65, y, f"{signed(point, 2)} [{signed(lo, 2)}, {signed(hi, 2)}]", 6.3, color, align="right")
    cloud_support = "、".join(f"{totals[panel]['native']['edge_weak_reference']:,}" for panel in GROUPS)
    label(6, last_y + 5.7, f"末行仅统计云边弱火（两组参考分别为 {cloud_support} 格次）。"
          f"各组按 10 个 UTC 日期配对重采样 {BOOTSTRAP_DRAWS:,} 次。", 6.7, muted)
    label(6, last_y + 9.8, f"按季节期同格命中与一格内匹配选用{TARGET_NAMES[chosen]}（夜间）和原生（白天）。", 6.7, muted)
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
    parser.add_argument("--replace", action="store_true", help="Replace the current PNG")
    args = parser.parse_args()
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
            fig = render_target(*target_tables(data, json.loads(lock_bytes), pairing))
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
