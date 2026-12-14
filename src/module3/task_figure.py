"""Plot the March task-ranking and fixed-match subpixel experiments."""

import argparse
from collections import Counter
from io import BytesIO
import json
from math import isfinite
from pathlib import Path

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from PIL import Image

# Inherit the project ablation figure's typography, count annotations and palette.
SENSORS = ("S-NPP", "NOAA-20")
METHODS = {
    "native": "原生",
    "bg_task": "仅任务微调 C13",
    "rank_weak": "仅弱火排序",
    "rank_projected_frozen": "排序 + 守恒冻结 C13",
    "rank_radiometric": "排序 + 纯重建微调 C13",
    "rank_task": "排序 + 任务微调 C13",
    "selected": "开发选定方案",
}
COMPARISONS = {
    ("c07", "center"): "C07 位移 − 格中心",
    ("task", "center"): "任务微调 − 格中心",
    ("task", "frozen"): "任务微调 − 守恒冻结",
    ("task", "task_weights_frozen"): "任务微调 − 守恒冻结（同权重）",
}
SUBSETS = ("all", "single_300s")


def summarize(replay, subpixel):
    """Pool night counts, and select the recorded daytime paired intervals."""
    if any(p["independent"] is not False for p in (replay, subpixel)):
        raise ValueError("Expected retrospective March evidence")
    boot = subpixel["bootstrap"]
    if boot["unit"] != "UTC date" or boot["draws"] < 1:
        raise ValueError("Expected date-block confidence intervals")
    night, day = {}, {}
    count_keys = ("weak_exact", "background_alerts")
    support_keys = ("alerts", "reference", "weak_reference", "eligible", "background", "pool")
    for sensor in SENSORS:
        scans = replay["panels"][f"{sensor}_night"]["released"]
        if not scans:
            raise ValueError(f"No March night scans for {sensor}")
        totals = {arm: Counter() for arm in METHODS}
        for stamp, scan in scans.items():
            if not ("2024-03-19" <= stamp[:10] <= "2024-03-28" and scan["stage"] == "retrospective"):
                raise ValueError(f"Unexpected March scan: {stamp}")
            native = scan["methods"]["native"]["counts"]
            for arm, total in totals.items():
                counts = scan["methods"][arm]["counts"]
                if any(counts[k] != native[k] for k in support_keys):
                    raise ValueError(f"Changed native candidates, quota or exposure: {sensor}, {stamp}, {arm}")
                total.update({k: counts[k] for k in (*count_keys, *support_keys)})
        night[sensor] = totals

        panel = f"{sensor}_day"
        scans = replay["panels"][panel]["released"]
        matched = subpixel["matched_pairs"][f"{panel}/released"]
        if matched != sum(s["methods"]["native"]["counts"]["one_cell"] for s in scans.values()):
            raise ValueError(f"Changed native match total for {sensor}")
        for subset in SUBSETS:
            rows = {}
            for row in subpixel["rows"]:
                if (row["panel"], row["workload"], row["subset"]) != (panel, "released", subset):
                    continue
                key = row["method"], row.get("baseline")
                if key in COMPARISONS:
                    if key in rows:
                        raise ValueError(f"Duplicate subpixel comparison: {sensor}, {subset}, {key}")
                    lo, hi = row["paired_mean_ci95_km"]
                    mid = row["paired_mean_km"]
                    if not (all(isfinite(v) for v in (lo, hi, mid)) and lo <= mid <= hi):
                        raise ValueError(f"Invalid paired interval: {sensor}, {subset}, {key}")
                    rows[key] = (row["n"], row["dates"], 1000 * mid, 1000 * lo, 1000 * hi)
            if rows.keys() != COMPARISONS.keys() or len({value[:2] for value in rows.values()}) != 1:
                raise ValueError(f"Missing or inconsistent subpixel comparisons: {sensor}, {subset}")
            n, dates, *_ = next(iter(rows.values()))
            if not (0 < dates <= n <= matched) or (subset == "all" and n != matched):
                raise ValueError(f"Wrong fixed-pair sample size: {sensor}, {subset}")
            day[sensor, subset] = rows
    return night, day, boot["draws"]


def render(night, day, draws):
    ink, muted, rule = "#182E40", "#445D6D", "#C3D1DA"
    blue, teal, fill = "#165D96", "#24756B", "#EDF4F9"
    width, height = 183, 182
    fig = Figure(figsize=(width / 25.4, height / 25.4), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
    ax.set_axis_off()

    def txt(x, y, label, size=7.2, color=ink, *, bold=False, align="left"):
        ax.text(x, y, label, size=size, color=color, ha=align, va="center",
                fontweight="bold" if bold else "normal")

    def line(x, y, x2, y2, color=rule, lw=.6):
        ax.plot((x, x2), (y, y2), color=color, lw=lw, solid_capstyle="round")

    def heading(y, letter, title, note):
        txt(6, y, letter, 10, blue, bold=True)
        txt(12, y, title, 8.6, bold=True)
        txt(177, y, note, 6.9, muted, align="right")

    def position(x, span, ticks, value):
        lo, hi = ticks[0], ticks[-1]
        if not lo <= value <= hi:
            raise ValueError(f"Plot value {value} exceeds scale [{lo}, {hi}]")
        return x + span * (value - lo) / (hi - lo)

    def axis(x, y, span, ticks, *, decimals=0):
        line(x, y, x + span, y)
        for v in ticks:
            where = position(x, span, ticks, v)
            line(where, y, where, y + .9)
            label = signed(v, decimals) if v else "0"
            txt(where, y + 2.4, label, 6.0, muted, align="center")

    def signed(value, decimals):
        return f"{value:+.{decimals}f}".replace("-", "−")

    txt(6, 7.4, "首轮夜间重排弱火命中下降，白天 C13 微调的平均误差变化不足 1 m", 11.25, bold=True)
    txt(6, 13.4, "FY-4B   /   2024 年 3 月 19–28 日回顾窗口   /   每个核心沿用原生告警名额", 7.15, muted)
    line(6, 17.7, 177, 17.7, ink, .85)

    heading(23, "a", "夜间弱火同格命中与目录背景告警", "横线为相对原生的变化，右侧为实际格次")
    emphasis = {"native": ink, "rank_task": blue, "selected": teal}
    for i, (method, label) in enumerate(METHODS.items()):
        y = 44 + 4.15 * i
        if method == "rank_task":
            ax.add_patch(Rectangle((5, y - 2), 173, 4, color=fill, linewidth=0, zorder=0))
        txt(6, y, label, color=emphasis.get(method, ink), bold=method in emphasis)
    metrics = (("weak_exact", "弱火同格", (-15, -10, -5, 0, 5)),
               ("background_alerts", "目录背景告警", (-10, 0, 20, 40)))
    for j, sensor in enumerate(SENSORS):
        group = 48 + 65 * j
        values = night[sensor]
        native = values["native"]
        txt(group, 29.4, sensor, 8.3, bold=True)
        txt(group, 34.0, f"弱火参考 {native['weak_reference']:,}   /   各方法告警 {native['alerts']:,}", 6.75, muted)
        line(group, 37, group + 63, 37)
        for k, (metric, label, ticks) in enumerate(metrics):
            x, span = group + 33 * k, 21
            txt(x, 40, label, 7.0, bold=True)
            zero = position(x, span, ticks, 0)
            line(zero, 42.0, zero, 72, rule, .7)
            for i, method in enumerate(METHODS):
                y = 44 + 4.15 * i
                val = values[method][metric]
                end = position(x, span, ticks, val - native[metric])
                color = emphasis.get(method, "#617C90")
                if end == zero:
                    ax.plot(zero, y, "o", ms=2.5, color=color)
                else:
                    line(zero, y, end, y, color, 1.4)
                txt(x + 30, y, str(val), color=color, bold=method in emphasis, align="right")
            axis(x, 72, span, ticks)
    txt(6, 79.5, "候选池保持固定。开发选定方案混合原生和热时序排序，关闭 C13 修正。", 6.75, muted)
    line(6, 83.5, 177, 83.5, ink, .85)

    heading(89, "b", "白天固定匹配后的格内坐标校正", "配对平均误差差值与 95% 区间（m），负值表示误差更小")
    pairs = tuple(COMPARISONS)
    sections = ((pairs[:2], (-180, -90, 0, 90), 0, 108, "格中心对照"),
                (pairs[2:], (-.9, -.6, -.3, 0, .3, .6), 3, 141, "冻结 C13 对照（放大横轴）"))
    for section, (comparisons, ticks, decimals, y0, title) in enumerate(sections):
        txt(6, y0 - 5.4, title, 6.9, blue, bold=True)
        for i, pair in enumerate(comparisons):
            color = blue if pair == ("task", "center") else ink
            txt(6, y0 + 2.2 + 9.3 * i, COMPARISONS[pair], 6.85, color, bold=color == blue)
        for j, sensor in enumerate(SENSORS):
            x, span = 48 + 65 * j, 32
            if section == 0:
                summaries = [next(iter(day[sensor, subset].values()))[:2] for subset in SUBSETS]
                (n, dates), (small_n, small_dates) = summaries
                txt(x, 95, sensor, 8.3, bold=True)
                txt(x, 100, f"● 全部 {n} 对 / {dates} 天    ○ 单点近时 {small_n} 对 / {small_dates} 天", 6.25, muted)
            if section == 1:
                line(x, y0 - 4.5, x + 63, y0 - 4.5)
            zero = position(x, span, ticks, 0)
            line(zero, y0 - 3, zero, y0 + 17.5, rule, .7)
            for i, pair in enumerate(comparisons):
                primary = pair == ("task", "center")
                color = blue if primary else muted
                for s, subset in enumerate(SUBSETS):
                    _, _, mid, lo, hi = day[sensor, subset][pair]
                    y = y0 + 9.3 * i + 4.15 * s
                    xx, xlo, xhi = (position(x, span, ticks, v) for v in (mid, lo, hi))
                    line(xlo, y, xhi, y, color, .85)
                    for end in (xlo, xhi):
                        line(end, y - .7, end, y + .7, color, .65)
                    ax.plot(xx, y, "o", ms=3.25, mec=color, mfc="white" if s else color, mew=.75)
                    m, lower, upper = (signed(v, decimals) for v in (mid, lo, hi))
                    txt(x + 34, y, f"{m} [{lower}, {upper}]", 6.0, color, bold=primary)
            axis(x, y0 + 17.5, span, ticks, decimals=1 if section else 0)

    line(6, 164, 177, 164)
    txt(6, 168, "弱火为 0 < VIIRS 火辐射功率 < 10 MW。目录背景排除同时段目录火点及其一格邻域。", 6.6, muted)
    txt(6, 172.2, "白天固定原生一格内一对一匹配，仅移动估计坐标。单点近时仅含单个 VIIRS 探测且与 AGRI 行时差 ≤300 s。", 6.6, muted)
    txt(6, 176.4, f"误差为至 VIIRS 参考质心的 WGS84 距离。区间按 UTC 日期配对自举 {draws:,} 次。同权重对照只替换 C13。", 6.6, muted)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("subpixel", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".png" or args.output.exists():
        parser.error("Use a new PNG output path")
    data = summarize(json.loads(args.replay.read_bytes()), json.loads(args.subpixel.read_bytes()))
    with mpl.rc_context({"font.family": "sans-serif", "font.sans-serif": ["Microsoft YaHei", "Arial"]}):
        fig = render(*data)
        fig.set_dpi(600)
        canvas = FigureCanvasAgg(fig)
        canvas.draw()
    # Identical RGB pixels from an opaque canvas, without a fourth channel in the PNG.
    raster = Image.frombuffer("RGBA", canvas.get_width_height(), canvas.buffer_rgba())
    png = BytesIO()
    raster.convert("RGB").save(png, format="png", dpi=(600, 600), optimize=True)
    if png.tell() > 1_000_000:
        raise ValueError("Figure exceeds the 1 MB deliverable limit")
    with args.output.open("xb") as stream:
        stream.write(png.getbuffer())


if __name__ == "__main__":
    main()
