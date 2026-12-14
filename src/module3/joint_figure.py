"""Plot the March joint-training ablations at the original per-core alert quota."""

import argparse
from collections import Counter
from io import BytesIO
import json
from pathlib import Path

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from PIL import Image

# Match the Module 3 ablation typography and mm-based canvas.
PANELS = ("S-NPP_day", "NOAA-20_day", "S-NPP_night", "NOAA-20_night")
METHODS = {
    "native": "原生",
    "parent": "同构检测头 + 父格 C13",
    "cubic": "双三次 C13",
    "frozen": "冻结 EDSR",
    "detached": "断开检测梯度，保留重建",
    "joint": "完整联合",
    "fix_frozen": "固定联合头，换冻结 EDSR",
    "no_aux": "去重建损失",
    "no_location": "去定位损失",
    "no_weak": "去弱火加权",
}
FEATURE_METHODS = {
    "parent": "父格 C13（无超分）",
    "only_center": "仅去共同偏移",
    "only_feature": "仅中间特征，保留偏移",
    "detached": "去偏移 + 中间特征，断开检测梯度",
    "joint": "去偏移 + 中间特征联合",
}
SUPPORT = ("alerts", "reference", "weak_reference", "eligible", "background", "pool")


def summarize(joint, quota, features):
    """Verify released support and count replacements and net hits within each scan."""
    rounds = (joint, quota, features)
    arms_by_round = (METHODS, ("joint", "fix_frozen"), (*FEATURE_METHODS, "fix_frozen"))
    if any(data["independent"] is not False for data in rounds):
        raise ValueError("Expected retrospective March replays")
    counts, swaps = {}, {}
    for panel in PANELS:
        metric = "exact" if panel.endswith("_day") else "weak_exact"
        ref = "positive" if metric == "exact" else "weak"
        scans = [data["panels"][panel]["released"] for data in rounds]
        if not scans[0] or any(s.keys() != scans[0].keys() for s in scans[1:]):
            raise ValueError(f"Different March scans for {panel}")
        counts[panel], swaps[panel] = [], []
        for arms, batch in zip(arms_by_round, scans, strict=True):
            totals = {method: Counter() for method in arms}
            swap = Counter()
            for stamp, record in batch.items():
                if not ("2024-03-19" <= stamp[:10] <= "2024-03-28" and record["stage"] == "retrospective"):
                    raise ValueError(f"Unexpected March scan: {stamp}")
                methods = record["methods"]
                baseline = methods["native"]
                if baseline != scans[0][stamp]["methods"]["native"] or record[ref] != scans[0][stamp][ref]:
                    raise ValueError(f"Different native alerts or references: {panel}, {stamp}")
                truth = set(record[ref])
                for method, total in totals.items():
                    row = methods[method]
                    values = row["counts"]
                    if any(values[k] != baseline["counts"][k] for k in SUPPORT):
                        raise ValueError(f"Different quota or support: {panel}, {stamp}, {method}")
                    alarms = set(row["alarms"])
                    if len(alarms) != values["alerts"] or len(alarms & truth) != values[metric]:
                        raise ValueError(f"Inconsistent stored count: {panel}, {stamp}, {method}")
                    total.update({k: values[k] for k in (*SUPPORT, metric, "background_alerts")})
                before, after = (set(methods[m]["alarms"]) for m in ("joint", "fix_frozen"))
                new, lost = after - before, before - after
                if len(new) != len(lost):
                    raise ValueError(f"Unauditable equal-quota swap: {panel}, {stamp}")
                swap.update(replaced=len(new), gained=len(new & truth), lost=len(lost & truth))
            if totals["fix_frozen"][metric] - totals["joint"][metric] != swap["gained"] - swap["lost"]:
                raise ValueError(f"Incorrect net hits for {panel}")
            counts[panel].append(totals)
            swaps[panel].append(swap)
    return counts, swaps


def render(counts, swaps):
    ink, muted, rule = "#182E40", "#445D6D", "#C3D1DA"
    blue, copper, teal = "#165D96", "#A44D2A", "#24756B"
    favor, adverse = "#DCECF6", "#F6E7DE"
    width, height = 183, 198
    fig = Figure(figsize=(width / 25.4, height / 25.4), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
    ax.set_axis_off()

    def txt(x, y, label, size=7.1, color=ink, *, bold=False, align="left"):
        ax.text(x, y, label, size=size, color=color, ha=align, va="center",
                fontweight="bold" if bold else "normal")

    def line(x, y, x2, y2, color=rule, lw=.6):
        ax.plot((x, x2), (y, y2), color=color, lw=lw, solid_capstyle="round")

    def box(x, y, w, h, color):
        ax.add_patch(Rectangle((x, y), w, h, color=color, linewidth=0, zorder=0))

    def heading(y, letter, title, note):
        txt(6, y, letter, 10, blue, bold=True)
        txt(12, y, title, 8.5, bold=True)
        txt(177, y, note, 6.8, muted, align="right")

    def signed(value):
        return f"{value:+d}".replace("-", "−") if value else "0"

    txt(6, 7.5, "第三轮联合夜间弱火同格各增 2 格次，白天 S-NPP 多 3 格次、NOAA-20 持平", 10.7, bold=True)
    txt(6, 13.5, "FY-4B 原生 2 km 候选网格   /   2024 年 3 月 19–28 日回顾窗口   /   每核心沿用原生告警名额 K", 7.0, muted)
    line(6, 17.7, 177, 17.7, ink, .85)
    heading(23, "a", "三轮联合训练与 C13 输入消融", "实际格次与相对原生的变化")

    start, center, end = 49, 113, 177
    for x0, x1, text in ((start, center, "白天"), (center, end, "夜间")):
        box(x0 + .9, 28.3, x1 - x0 - 1.8, 6.2, "#EDF4F9")
        txt((x0 + x1) / 2, 31.4, text, 8.1, blue, bold=True, align="center")
    methods = ([(0, method, label) for method, label in METHODS.items()]
               + [(1, "joint", "第二轮 · 名额目标联合")]
               + [(2, method, label) for method, label in FEATURE_METHODS.items()])
    rows = [(54.5 + 4.45 * i + (5.2 if round_id == 2 else 0), round_id, method, label)
            for i, (round_id, method, label) in enumerate(methods)]
    txt(6, 48.7, "首轮 · C13 亮温联合", 6.9, muted, bold=True)
    section_y = rows[len(METHODS) + 1][0] - 4.8
    txt(6, section_y, "第三轮 · 去偏移与 EDSR 中间特征", 7.1, blue, bold=True)
    line(start, section_y, end, section_y)
    for y, round_id, method, label in rows:
        color = (teal if round_id == 1 else blue) if method == "joint" else ink
        if method == "joint":
            box(5, y - 2.0, 173, 4.0, "#EBF4F1" if round_id == 1 else "#EDF4F9")
        style = 6.75 if round_id == 2 else 7.1
        txt(6, y, label, style, color, bold=method in ("native", "joint", "fix_frozen"))
    for i, panel in enumerate(PANELS):
        x, totals = start + 32 * i, counts[panel]
        sensor, phase = panel.rsplit("_", 1)
        primary = "exact" if phase == "day" else "weak_exact"
        reference = "reference" if phase == "day" else "weak_reference"
        base = totals[0]["native"]
        txt(x + 16, 38.1, sensor, 7.8, bold=True, align="center")
        ref_label = "参考" if phase == "day" else "弱火参考"
        txt(x + 16, 42.5, f"{ref_label} {base[reference]:,} · 告警 {base['alerts']:,}", 6.1, muted, align="center")
        for k, (metric, label) in enumerate(((primary, "同格" if phase == "day" else "弱火同格"),
                                             ("background_alerts", "背景告警"))):
            xx = x + 16 * k
            txt(xx + 8, 48.7, label, 6.75, bold=True, align="center")
            for y, round_id, method, _ in rows:
                actual = totals[round_id][method][metric]
                change = actual - base[metric]
                strong = method in ("native", "joint")
                txt(xx + 7.0, y, str(actual), 6.9, ink, bold=strong, align="right")
                if method == "native":
                    continue
                improved = change > 0 if k == 0 else change < 0
                if change:
                    box(xx + 8.3, y - 1.65, 6.5, 3.3, favor if improved else adverse)
                color = (blue if improved else copper) if change else muted
                txt(xx + 11.55, y, signed(change), 6.3, color, bold=strong, align="center")
    for x in (start, start + 32, center, center + 32):
        line(x, 36, x, 128.6)
    line(6, 51.2, 177, 51.2)
    txt(6, 133.2, "蓝色为多命中或少背景告警，棕色为少命中或多背景告警。第二轮引入平滑名额损失并移除定位损失。", 6.55, muted)
    txt(6, 137.5, "去共同偏移指在输入块的有效格上减去检测头输出均值。所有比较均在原生网格的固定候选池内排序。", 6.55, muted)
    line(6, 142, 177, 142, ink, .85)

    heading(147.5, "b", "固定联合检测头，换入冻结 EDSR 的输出", "换位及命中变化均为格次")
    for i, panel in enumerate(PANELS):
        x = start + 32 * i
        sensor, phase = panel.rsplit("_", 1)
        txt(x + 16, 152.5, f"{sensor} · {'白天' if phase == 'day' else '夜间'}", 6.8, blue, bold=True, align="center")
        txt(x + 8, 156.5, "换位", 6.55, bold=True, align="center")
        txt(x + 24, 156.5, "净命中差", 6.55, bold=True, align="center")
        line(x, 159, x + 31.2, 159)
        for j, row in enumerate(swaps[panel]):
            y = 163 + 5.0 * j
            net = row["gained"] - row["lost"]
            txt(x + 8, y, str(row["replaced"]), 7.6, ink, bold=True, align="center")
            txt(x + 24, y, signed(net), 7.6, copper if net < 0 else (blue if net > 0 else muted),
                bold=bool(net), align="center")
    txt(6, 163, "首轮 · 换冻结亮温", bold=True)
    txt(6, 168, "第二轮 · 换冻结亮温", color=teal, bold=True)
    txt(6, 173, "第三轮 · 换冻结亮温和中间特征", 7.0, blue, bold=True)
    line(6, 177, 177, 177)
    txt(6, 181, "一次换位计为替换后新增的一个告警格。净命中差为新增减失去，白天计全部同格，夜间计弱火同格。", 6.65, muted)
    txt(6, 185.3, "弱火的 VIIRS 火辐射功率大于 0 且小于 10 MW。目录背景排除同时段目录火点及其一格邻域。", 6.65, muted)
    txt(6, 189.6, "中间特征来自 EDSR 最后一层卷积之前。切断检测梯度时仍保留重建训练。", 6.65, muted)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("joint", "quota", "features", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--replace", action="store_true", help="Replace an existing output PNG")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".png" or (args.output.exists() and not args.replace):
        parser.error("Use a new PNG output path or explicitly pass --replace")
    data = summarize(*(json.loads(p.read_bytes()) for p in (args.joint, args.quota, args.features)))
    with mpl.rc_context({"font.family": "sans-serif", "font.sans-serif": ["Microsoft YaHei", "Arial"]}):
        fig = render(*data)
        fig.set_dpi(600)
        canvas = FigureCanvasAgg(fig)
        canvas.draw()
    # An indexed palette preserves the full 600 dpi canvas within 1 MB.
    raster = Image.frombuffer("RGBA", canvas.get_width_height(), canvas.buffer_rgba())
    image = raster.convert("RGB").quantize(colors=256, dither=Image.Dither.NONE)
    png = BytesIO()
    image.save(png, format="png", dpi=(600, 600), optimize=True)
    if png.tell() > 1_000_000:
        raise ValueError("Figure exceeds the 1 MB deliverable limit")
    with args.output.open("wb" if args.replace else "xb") as stream:
        stream.write(png.getbuffer())


if __name__ == "__main__":
    main()
