# Academic Figure Skill Asset Confirmation (verified against assets/figures/)
# (a) Grouped horizontal bars → cross-type inherit (BarComparison and joint_figure.py) → param inherit
# (b) Annotated recall matrix → cross-type inherit (joint_figure.py) → param inherit
# (--effects) Forest plot → cross-type inherit (task_figure.py) → param inherit
"""Plot March FY-4B native-grid limits, FRP recall, or paired effects."""

import argparse
import csv
from io import BytesIO
from math import ceil, isfinite
from pathlib import Path

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from PIL import Image

GROUPS = ("S-NPP_day", "NOAA-20_day", "S-NPP_night", "NOAA-20_night")
FRP_BINS = ("(0,3)", "[3,10)", "[10,30)", ">=30")
METRICS = ("reference", "exact", "weak_reference", "weak_exact", "alerts",
           "full_weak_upper", "pool_weak_upper", "pool_weak", "outside_weak")
EFFECT_ARMS = ("features", "guard_quota", "both")
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "Arial", "Helvetica", "Liberation Sans"],
    "font.size": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "legend.frameon": False,
}


def load(counts_path, strata_path):
    counts, strata = {}, {}
    with counts_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if (row["budget"], row["arm"]) != ("released", "native"):
                continue
            panel = row["panel"]
            if panel in counts:
                raise ValueError(f"Duplicate native counts: {panel}")
            counts[panel] = {key: int(row[key]) for key in METRICS}
    with strata_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if (row["budget"], row["method"], row["stratum"], row["region"]) != (
                "released", "native", "frp_mw", "all"
            ):
                continue
            key = row["panel"], row["bin"]
            hits, reference = int(row["exact"]), int(row["reference"])
            if key in strata or not 0 <= hits <= reference:
                raise ValueError(f"Invalid native FRP counts: {key}")
            if reference and abs(hits / reference - float(row["exact_recall"])) > 5.1e-9:
                raise ValueError(f"Inconsistent native FRP recall: {key}")
            strata[key] = hits, reference

    if set(counts) != set(GROUPS) or set(strata) != {
        (panel, frp) for panel in GROUPS for frp in (*FRP_BINS, "missing")
    }:
        raise ValueError("Expected four native March groups with each FRP bin")
    for panel, row in counts.items():
        hits, truth = zip(*(strata[panel, b] for b in FRP_BINS), strict=True)
        if (strata[panel, "missing"] != (0, 0) or min(truth) == 0
                or (sum(hits), sum(truth)) != (row["exact"], row["reference"])
                or (sum(hits[:2]), sum(truth[:2])) != (row["weak_exact"], row["weak_reference"])):
            raise ValueError(f"FRP bins do not reconcile with native counts: {panel}")
        if (row["outside_weak"] != 0
                or not 0 <= row["weak_exact"] <= row["pool_weak_upper"] <= row["full_weak_upper"]
                <= min(row["alerts"], row["weak_reference"])
                or not row["pool_weak_upper"] <= row["pool_weak"] <= row["weak_reference"]):
            raise ValueError(f"Inconsistent weak-fire counts or per-core bounds: {panel}")
    return counts, strata


def load_effects(counts_path, effects_path):
    """Reconcile the published intervals with the paired March cell counts."""
    fixed = ("alerts", "eligible", "reference", "weak_reference", "background", "reference_days")
    metrics = ("exact", "weak_exact", "background_alerts")
    counts, effects = {}, {}
    with counts_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["panel"], row["arm"]
            if row["budget"] != "released" or key[0] not in GROUPS or key[1] not in ("native", *EFFECT_ARMS):
                continue
            if key in counts:
                raise ValueError(f"Duplicate crossed count: {key}")
            counts[key] = {field: int(row[field]) for field in (*fixed, *metrics)}
    with effects_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["panel"], row["arm"]
            if ((row["budget"], row["control"]) != ("released", "native")
                    or key[0] not in GROUPS or key[1] not in EFFECT_ARMS):
                continue
            if key in effects:
                raise ValueError(f"Duplicate paired effect: {key}")
            effects[key] = row
    if set(counts) != {(p, arm) for p in GROUPS for arm in ("native", *EFFECT_ARMS)} or set(effects) != {
        (p, arm) for p in GROUPS for arm in EFFECT_ARMS
    }:
        raise ValueError("Expected four March groups and three comparisons per group")

    baseline, series = {}, {}
    for panel in GROUPS:
        night = panel.endswith("_night")
        reference, metric = ("weak_reference", "weak_exact") if night else ("reference", "exact")
        control = counts[panel, "native"]
        baseline[panel] = control[reference], control["alerts"]
        for arm in EFFECT_ARMS:
            key = panel, arm
            trial, effect = counts[key], effects[key]
            if control[reference] <= 0 or any(trial[f] != control[f] for f in fixed):
                raise ValueError(f"Changed evaluation support or aggregate alert quota: {key}")
            delta = {m: trial[m] - control[m] for m in metrics}
            if any(delta[m] != int(effect[m + "_delta"]) or delta[m] != int(effect[m + "_net"])
                   for m in metrics) or int(effect["alerts_net"]) != 0:
                raise ValueError(f"Paired count mismatch: {key}")
            point, lo, hi = (float(effect[f"{metric}_{suffix}"]) for suffix in ("pp", "lo", "hi"))
            if (not all(isfinite(v) for v in (point, lo, hi)) or not -100 <= lo <= hi <= 100
                    or abs(point - 100 * delta[metric] / control[reference]) > 5.1e-9
                    or int(effect[f"{metric}_draws"]) != 2000):
                raise ValueError(f"Invalid paired recall or percentile interval: {key}")
            series[key] = point, lo, hi, delta[metric], delta["background_alerts"]
    return baseline, series


def render(counts, strata):
    ink, muted, rule = "#182E40", "#445D6D", "#C3D1DA"
    blue, copper = "#165D96", "#A44D2A"
    width, height = 183, 144
    fig = Figure(figsize=(width / 25.4, height / 25.4), dpi=600, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
    ax.set_axis_off()

    def label(x, y, value, size=7, color=ink, *, bold=False, align="left", bbox=None):
        ax.text(x, y, value, size=size, color=color, ha=align, va="center",
                fontweight="bold" if bold else "normal", bbox=bbox)

    def line(x, y, x2, y2, color=rule, lw=0.55):
        ax.plot((x, x2), (y, y2), color=color, lw=lw, solid_capstyle="butt", zorder=0)

    def bar(x, y, length, thickness, fill, edge="none"):
        ax.add_patch(Rectangle((x, y - thickness / 2), length, thickness,
                               facecolor=fill, edgecolor=edge, linewidth=0.55))

    def heading(y, letter, title, note):
        label(6, y, letter, 9, blue, bold=True)
        label(12, y, title, 8.5, bold=True)
        label(177, y, note, 6.7, muted, align="right")

    label(6, 7.5, "FY-4B 低火强下的同格召回与夜间弱火配额上限", 10.5, bold=True)
    label(6, 13, "原生 2 km 六路投票  /  2024 年 3 月 19–28 日 VIIRS 过境回顾  /  K 沿用各核心原发布告警数",
          7.1, muted)
    line(6, 17.4, 177, 17.4, ink, 0.75)
    heading(22.5, "a", "夜间弱火的实际同格命中与逐核心配额上限", "弱火 0 < FRP < 10 MW")

    comparisons = (
        ("weak_exact", "实际同格命中", blue, "none"),
        ("pool_weak_upper", "限于候选池的上限", "#9BC2DC", "none"),
        ("full_weak_upper", "全域候选上限", "white", muted),
    )
    for x, (_, caption, fill, edge) in zip((38, 72, 112), comparisons, strict=True):
        bar(x, 29.4, 4.4, 2.6, fill, edge)
        label(x + 6, 29.4, caption, 6.7)

    start, end = 38, 104
    group_centers = (45.5, 62.5)
    side_columns = (("weak_reference", "弱火参考数", 124), ("alerts", "总配额 ΣK", 145),
                    ("pool_weak", "池内弱火覆盖", 166))
    for _, title, x in side_columns:
        label(x, 35.1, title, 6.6, muted, align="center")
    line(112, 37.5, 112, 68.5)
    line(155.5, 37.5, 155.5, 68.5)
    line(115.5, 54, 176.8, 54)
    night = GROUPS[2:]
    max_bound = max(counts[panel]["full_weak_upper"] for panel in night)
    count_top = max(500, 100 * ((max_bound + 99) // 100))
    for tick in range(0, count_top + 1, count_top // 5):
        xx = start + (end - start) * tick / count_top
        line(xx, 37.2, xx, 69.5, "#E2E9EE" if tick else rule)
        label(xx, 72.2, str(tick), 6.2, muted, align="center")
    for panel, y in zip(night, group_centers, strict=True):
        row = counts[panel]
        label(6, y, panel.split("_")[0], 7.8, bold=True)
        for dy, (metric, _, fill, edge) in zip((-4.6, 0, 4.6), comparisons, strict=True):
            count = row[metric]
            extent = (end - start) * count / count_top
            bar(start, y + dy, extent, 3.1, fill, edge)
            label(start + extent + 1.4, y + dy, str(count), 6.9,
                  blue if metric == "weak_exact" else ink, bold=metric == "weak_exact",
                  bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6})
        for metric, _, x in side_columns:
            label(x, y, f"{row[metric]:,}", 7.8, bold=True, align="center")
    label(6, 72.2, "同格命中（格次）", 6.5, muted)
    label(6, 78, "上限利用已知参考位置，对每个核心取 K 与可选弱火参考数的较小值，再求和。", 6.7, muted)
    label(6, 82, "全域指原生有效格。候选池为六路各取前 8K 格的并集，覆盖为进入池的弱火参考格次。", 6.7, muted)
    line(6, 87, 177, 87, ink, 0.75)

    heading(92, "b", "按 VIIRS 火辐射功率（FRP，MW）分层的同格召回",
            "命中 / 参考格次，条长统一标度")
    peak = max(hits / truth for (panel, frp), (hits, truth) in strata.items() if frp != "missing")
    recall_top = 0.5 if peak <= 0.5 else 1.0
    for i, (frp, title) in enumerate(zip(FRP_BINS, ("(0, 3)", "[3, 10)", "[10, 30)", "≥30"), strict=True)):
        x = 38 + 35 * i
        label(x + 15.5, 99, title, 7.0, blue if i == 0 else ink, bold=True, align="center")
        for j, panel in enumerate(GROUPS):
            y = 106 + 8.2 * j
            hits, reference = strata[panel, frp]
            recall = hits / reference
            low_n = reference < 10
            color = copper if low_n else (blue if i == 0 else ink)
            label(x, y - 1.2, f"{hits:,}/{reference:,}", 6.8, color, bold=i == 0 or low_n)
            label(x + 31, y - 1.2, f"{recall:.2%}{'†' if low_n else ''}", 7.0,
                  color, bold=i == 0 or low_n, align="right")
            bar(x, y + 1.8, 31, 1.0, "#E9F0F5")
            bar(x, y + 1.8, 31 * recall / recall_top, 1.0, copper if low_n else blue)
    for j, panel in enumerate(GROUPS):
        sensor, phase = panel.rsplit("_", 1)
        label(6, 106 + 8.2 * j, f"{sensor}  {'白天' if phase == 'day' else '夜间'}", 7.0, bold=True)
    line(6, 101.6, 177, 101.6)
    line(6, 117.7, 177, 117.7, "#D9E3EA")
    night_npp, night_noaa = (strata[panel, ">=30"][1] for panel in night)
    label(6, 138, f"逐格次汇总。† 分母少于 10。≥30 MW 夜间仅有 {night_npp}（S-NPP）和 {night_noaa}（NOAA-20）格次。",
          6.7, muted)
    label(177, 138, f"条长满幅 = {recall_top:.0%}", 6.7, muted, align="right")
    return fig


def render_effects(baseline, series):
    ink, muted, rule = "#182E40", "#445D6D", "#C3D1DA"
    blue, teal = "#165D96", "#24756B"
    width, height = 183, 145
    fig = Figure(figsize=(width / 25.4, height / 25.4), dpi=600, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
    ax.set_axis_off()

    def label(x, y, value, size=7.0, color=ink, *, bold=False, align="left"):
        ax.text(x, y, value, size=size, color=color, ha=align, va="center",
                fontweight="bold" if bold else "normal")

    def line(x, y, xx, yy, color=rule, lw=0.55):
        ax.plot((x, xx), (y, yy), color=color, lw=lw, solid_capstyle="butt", zorder=0)

    def signed(value, decimals=0):
        return f"{value:+.{decimals}f}".replace("-", "−") if value else f"{value:.{decimals}f}"

    label(6, 7.5, "固定扫描告警总量下的 FY-4B 同格召回差", 10.5, bold=True)
    label(6, 13, "2024 年 3 月 19–28 日探索性回顾  /  VIIRS 过境参考  /  差值均相对原生六路投票", 7.1, muted)
    line(6, 17.4, 177, 17.4, ink, 0.75)
    line(6, 72.4, 177, 72.4, ink, 0.75)

    names = ("第三轮联合头", "仅重分配", "重分配 + 联合头")
    styles = (("#476E8B", "o"), (teal, "s"), (blue, "D"))
    widest = max(abs(v) for point, lo, hi, _, _ in series.values() for v in (point, lo, hi))
    limit = ceil(4 * widest) / 4 or 0.25

    def xpos(value):
        return 98 + 30 * value / limit

    for part, (offset, title) in enumerate(((0, "白天 · 全部火点同格"), (55, "夜间 · 弱火同格"))):
        label(6, 22.7 + offset, "ab"[part], 9, blue, bold=True)
        label(12, 22.7 + offset, title, 8.5, bold=True)
        label(98, 22.7 + offset, "召回差（百分点）", 7.0, bold=True, align="center")
        for x, text in ((139, "点估计"), (154, "Δ命中"), (169.5, "Δ目录背景告警")):
            label(x, 29.5 + offset, text, 6.6, muted, align="center")
        label(6, 29.5 + offset, "过境参考组", 6.6, muted)
        label(39, 29.5 + offset, "方法", 6.6, muted)
        for tick in (-limit, -limit * 2/3, -limit/3, 0, limit/3, limit * 2/3, limit):
            x = xpos(tick)
            decimals = 2 if tick else 0
            label(x, 29.5 + offset, signed(tick, decimals), 6.15, muted, align="center")
            line(x, 32.3 + offset, x, 69.5 + offset, muted if tick == 0 else "#E6EDF1", 0.75 if tick == 0 else 0.48)
        line(6, 32.3 + offset, 177, 32.3 + offset)
        line(6, 51 + offset, 177, 51 + offset, "#D9E3EA")
        for i, panel in enumerate(GROUPS[2 * part:2 * part + 2]):
            center = 41.5 + offset + 18.7 * i
            reference, alerts = baseline[panel]
            label(6, center - 3.8, panel.rsplit("_", 1)[0], 7.8, bold=True)
            label(6, center, f"参考 {reference:,}", 6.6, muted)
            label(6, center + 3.8, f"累计告警 {alerts:,}", 6.6, muted)
            for j, (arm, name, (color, marker)) in enumerate(zip(EFFECT_ARMS, names, styles, strict=True)):
                y = center + 5.25 * (j - 1)
                point, lo, hi, hits, background = series[panel, arm]
                label(39, y, name, 6.7, color, bold=arm == "both")
                ax.hlines(y, xpos(lo), xpos(hi), color=color, linewidth=0.9)
                ax.vlines((xpos(lo), xpos(hi)), y - 0.7, y + 0.7, color=color, linewidth=0.8)
                ax.plot(xpos(point), y, marker=marker, markersize=3.3, color=color)
                for x, value in ((139, signed(point, 2)), (154, signed(hits)), (169.5, signed(background))):
                    label(x, y, value, 7.0, color, bold=arm == "both", align="center")
    line(6, 127.6, 177, 127.6, ink, 0.75)
    contains_zero = sum(lo <= 0 <= hi for _, lo, hi, _, _ in series.values())
    label(6, 132.3, f"横线为 95% 配对百分位区间，按 UTC 日期重采样 2,000 次。{len(series)} 项中 {contains_zero} 项区间包含 0。",
          6.7, muted)
    label(6, 136.1, "重分配限于同一扫描同组已登记核心间，扫描总告警数沿用原发布。仅重分配组在新名额下用原生投票。",
          6.7, muted)
    label(6, 139.9, "夜间弱火为 0 < FRP < 10 MW。参考、累计告警和右两列变化均以格次计。", 6.7, muted)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("counts", type=Path, help="dense_counts.csv or crossed_counts.csv")
    parser.add_argument("strata", type=Path, help="dense_strata.csv or crossed_effects.csv")
    parser.add_argument("output", type=Path)
    parser.add_argument("--effects", action="store_true", help="Render paired crossed effects from the crossed CSVs")
    parser.add_argument("--replace", action="store_true", help="Replace the current PNG")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".png" or (args.output.exists() and not args.replace):
        parser.error("Use a new PNG output path or explicitly pass --replace")
    with mpl.rc_context(STYLE):
        if args.effects:
            fig = render_effects(*load_effects(args.counts, args.strata))
        else:
            fig = render(*load(args.counts, args.strata))
        canvas = FigureCanvasAgg(fig)
        canvas.draw()
    raster = Image.frombuffer("RGBA", canvas.get_width_height(), canvas.buffer_rgba())
    indexed = raster.convert("RGB").quantize(colors=256, dither=Image.Dither.NONE)
    png = BytesIO()
    indexed.save(png, format="png", dpi=(600, 600), optimize=True)
    if png.tell() > 1_000_000:
        raise ValueError("Figure exceeds 1 MB")
    with args.output.open("wb" if args.replace else "xb") as stream:
        stream.write(png.getbuffer())


if __name__ == "__main__":
    main()
