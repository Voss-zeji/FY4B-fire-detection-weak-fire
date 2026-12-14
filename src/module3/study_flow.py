# Academic Figure Skill Asset Confirmation (verified against assets/figures/)
# (a–c) Research-design schematic → cross-type inherit (joint_figure.py) → param inherit
"""Draw the FY-4B study-design schematic from the registered method definitions."""

import argparse
from io import BytesIO
from pathlib import Path

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, Rectangle
from PIL import Image


def render():
    ink, muted, rule = "#182E40", "#445D6D", "#C3D1DA"
    blue, light, copper = "#165D96", "#EDF4F9", "#A44D2A"
    width, height = 183, 219
    fig = Figure(figsize=(width / 25.4, height / 25.4), dpi=600, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
    ax.set_axis_off()

    def label(x, y, value, size=7.0, color=ink, *, bold=False, align="left"):
        ax.text(x, y, value, size=size, color=color, ha=align, va="center",
                fontweight="bold" if bold else "normal")

    def line(x, y, xx, yy, *, color=rule, lw=0.6, dashed=False):
        ax.plot((x, xx), (y, yy), color=color, lw=lw,
                linestyle="--" if dashed else "-", solid_capstyle="butt")

    def arrow(x, y, xx, yy, *, color=blue, dashed=False):
        ax.add_patch(FancyArrowPatch((x, y), (xx, yy), arrowstyle="-|>", mutation_scale=7,
                                     shrinkA=0, shrinkB=0, linewidth=0.75, color=color,
                                     linestyle="--" if dashed else "-"))

    def box(x, y, w, h, *, fill="white", edge=rule):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=fill, edgecolor=edge, linewidth=0.6))

    def card(x, y, w, h, title, body, *, fill="white", edge=rule, body_size=6.7):
        box(x, y, w, h, fill=fill, edge=edge)
        start = y + (h - 3.65 * len(body)) / 2
        label(x + 2.5, start - 0.25, title, 7.5, blue, bold=True)
        for i, row in enumerate(body, 1):
            label(x + 2.5, start + 3.65 * i, row, body_size)

    def heading(y, letter, title):
        label(6, y, letter, 9, blue, bold=True)
        label(12, y, title, 8.5, bold=True)

    def lane(y, h, title, subtitle, steps, *, highlight=False):
        label(6, y + h / 2 - 2, title, 7.5, blue, bold=True)
        label(6, y + h / 2 + 2, subtitle, 6.65, muted)
        for x, w, (name, body) in zip((33, 78, 126), (39, 42, 51), steps, strict=True):
            card(x, y, w, h, name, body, fill=light if highlight else "white")
        for x, xx in ((72.5, 77.2), (120.5, 125.2)):
            arrow(x, y + h / 2, xx, y + h / 2)

    label(6, 7.5, "FY-4B 原生 2 km 火点检测与对照试验设计", 10.5, bold=True)
    label(6, 13, "AGRI 当前与历史观测  /  同一 2 km 网格输出  /  2024 年登记窗口", 7.1, muted)
    line(6, 17.4, 177, 17.4, color=ink, lw=0.75)

    heading(22.5, "a", "共享观测与有效域")
    inputs = (
        (6, "AGRI 当前扫描", ("2 km C07，白天加光学反射率", "4 km C13 与 CLM 云掩膜")),
        (64, "当前之前的 C07", ("前 15、30、45、60 分钟", "局地热异常及各时次缺测掩膜")),
        (122, "原生 2 km 窗口", ("128 × 128 核心，四周外扩 16 格", "扩边为上下文，告警归属核心")),
    )
    for x, title, body in inputs:
        card(x, 28, 55, 17, title, body)
        arrow(x + 27.5, 45.5, x + 27.5, 50.2)
    box(6, 51, 171, 9.5, fill=light)
    label(91.5, 55.75, "按太阳天顶角分白天与夜间  ·  在观测有效的原生 2 km 晴空陆地格上计分",
          7.25, blue, bold=True, align="center")
    line(6, 64.5, 177, 64.5, color=ink, lw=0.75)

    heading(69.5, "b", "三条实测方法路径")
    arrow(117, 69.5, 123, 69.5)
    label(125, 69.5, "前向计算", 6.6, muted)
    arrow(147, 69.5, 153, 69.5, color=copper, dashed=True)
    label(155, 69.5, "仅训练回传", 6.6, copper)

    lane(75, 16, "原生六路投票", "默认方法", (
        ("原生六路打分", ("物理、定位及时序等",)),
        ("生成候选池", ("每路前 8K 格的去重并集",)),
        ("按六路名次投票", ("六路取 K / (名次 + K) 的均值", "池内按投票分取前 K 格")),
    ), highlight=True)
    lane(96, 20, "C13 超分", "检测联合训练", (
        ("C13 EDSR 4→2 km", ("2×2 父格辐射守恒", "生成 2 km C13 背景")),
        ("2 km 卷积检测头", ("C07、C13 背景及历史、云边", "部分变体接入 EDSR 中间特征")),
        ("原生候选池内重排", ("投票先验的对数几率 + 检测修正", "同一候选池、同一 K")),
    ))
    label(125, 120.7, "最终分类损失（按选点前的分数）", 7.0, copper, bold=True)
    label(125, 124.6, "VIIRS 正例与目录背景监督", 6.7, copper)
    line(109, 121.7, 121.5, 121.7, color=copper, lw=0.75, dashed=True)
    arrow(109, 121.7, 109, 116.7, color=copper, dashed=True)
    line(88, 116.7, 88, 123.2, color=copper, lw=0.75, dashed=True)
    line(53, 123.2, 88, 123.2, color=copper, lw=0.75, dashed=True)
    arrow(53, 123.2, 53, 116.7, color=copper, dashed=True)
    label(53, 126.8, "联合组才将分类损失经检测头回传至 EDSR", 6.55, copper)
    label(33, 132, "消融包括父格复制（无超分）、双三次、冻结 EDSR、断检测梯度（保留重建）、联合、中间特征与去偏移。",
          6.7, muted)

    lane(138, 19, "全域排序", "扩到原生有效格", (
        ("热红外与背景特征", ("C07 局地对比、C13 父格", "加入历史异常及缺测标记")),
        ("空间、时序及位置竞争树", ("时序树在空间特征上加历史", "位置树训练时加邻格竞争")),
        ("全有效格打分", ("各树独立排序，或将位置树与", "六路截尾共识分数混合")),
    ))
    line(6, 161.5, 177, 161.5, color=ink, lw=0.75)

    heading(166.7, "c", "告警输出与公平对照")
    label(177, 166.7, "各项比较使用相同有效域和参考集合", 6.7, muted, align="right")
    card(6, 172.5, 70, 23.5, "告警选择", (
        "等额试验逐核心取 K，K 取原发布告警数",
        "全域另测锁定阈值及扫描级共享总配额 ΣK",
        "总配额只在同一扫描同组已登记核心间重分配",
    ), fill=light)
    card(83, 172.5, 32, 23.5, "FY-4B 火点格", (
        "原生 2 km 行列号与格心",
        "扫描时间与扫描行时",
    ), fill=light)
    card(122, 172.5, 55, 23.5, "目录核查与 FHS 对照", (
        "VIIRS 为主参考，高置信 MODIS 单列",
        "FHS 在共同有效域内比较",
        "同额回顾可借用 FHS 逐核心告警数",
    ), fill=light)
    for x, xx in ((76.5, 82.2), (115.5, 121.2)):
        arrow(x, 184.25, xx, 184.25)
    label(6, 200.7, "超分提供估计的 C13 背景及特征。实际推理仅接收 FY-4B 观测、地理与有效域掩膜及锁定规则。",
          6.7, muted)
    line(6, 205.5, 177, 205.5)
    label(6, 212, "2024 年 4、7 月", 7.0, blue, bold=True)
    label(33, 212, "48 核心训练  ·  16 校准  ·  16 开发", 6.8)
    label(109, 212, "2024 年 3 月 19–28 日", 7.0, blue, bold=True)
    label(147, 212, "312 个已见核心回顾", 6.8)
    return fig


def render_target():
    """Draw the observed inputs, scoring routes and shared 2 km output."""
    ink, muted, rule = "#242C2F", "#525D62", "#879598"
    native, native_fill = "#164A60", "#EDF3F5"
    proposed, proposed_fill = "#586525", "#F0F3E9"
    width_mm = 183
    height_mm = 160
    fig = Figure(figsize=(width_mm / 25.4, height_mm / 25.4), dpi=600, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width_mm), ylim=(height_mm, 0))
    ax.set_axis_off()

    def label(x, y, value, *, size=7, color=ink, bold=False, align="left"):
        ax.text(x, y, value, fontsize=size, color=color, ha=align, va="center",
                fontfamily="Arial",
                fontweight="bold" if bold else "normal")

    def box(x, y, w, h, *, fill="white", edge=rule):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=fill, edgecolor=edge, linewidth=.63))

    def line(*points, color=rule, dashed=False):
        xs, ys = zip(*points, strict=True)
        ax.plot(xs, ys, color=color, lw=.74, solid_capstyle="butt",
                linestyle=(0, (3, 2)) if dashed else "-")

    def arrow(*points, color=rule, dashed=False):
        if len(points) > 2:
            line(*points[:-1], color=color, dashed=dashed)
        ax.add_patch(FancyArrowPatch(*points[-2:], arrowstyle="-|>", mutation_scale=7,
                                     shrinkA=0, shrinkB=0, linewidth=.74, color=color,
                                     linestyle=(0, (3, 2)) if dashed else "-"))

    def heading(y, letter, title):
        label(5, y, letter, size=8.25, bold=True)
        label(11, y, title, size=8, bold=True)

    def card(x, y, w, h, title, rows, *, accent=ink, fill="white"):
        box(x, y, w, h, fill=fill, edge=rule if accent == ink else accent)
        top = y + (h - 3.7 * len(rows)) / 2
        label(x + 2.6, top, title, size=7.65, color=accent, bold=True)
        for i, row in enumerate(rows, 1):
            label(x + 2.6, top + 3.7 * i, row, size=6.65)

    heading(6, "a", "FY-4B AGRI observations")
    box(5, 11.5, 110, 18.5, fill=native_fill, edge=native)
    label(7.6, 16.9, "Observed C07 at 2 km", size=7.65, color=native, bold=True)
    label(7.6, 21.5, "Mid-infrared + daytime reflectance", size=6.65)
    label(7.6, 25.8, "Nominal 15 min between scans", size=6.65, color=muted)
    for i, time in enumerate(("t−60", "t−45", "t−30", "t−15", "t")):
        x = 59 + 11 * i
        ax.plot(x, 18.3, marker="s", ms=6, color=native, mew=.7,
                mfc=native if i == 4 else "white", zorder=4)
        label(x, 24.7, time, size=6.7, color=native, bold=i == 4, align="center")
        if i < 4:
            arrow((x + 1.6, 18.3), (x + 9.4, 18.3), color=native)
    label(112.5, 24.7, "min", size=6.4, color=muted, align="right")
    card(122, 11.5, 56, 18.5, "Observed C13 at 4 km",
         ("Long-wave infrared radiance",), accent=native, fill=native_fill)
    arrow((47, 30), (47, 35), color=native)
    card(5, 35, 110, 15, "Screen the native grid",
         ("Keep valid clear-sky land, flag cloud edges and split day/night by solar zenith angle",
          "Retain the availability mask for each historical scan"))

    heading(58, "b", "Scoring inputs")
    arrow((47, 50), (47, 65), color=native)
    card(5, 65, 49, 20, "Native six-stream vote", (
        "K alerts set by the native detector",
        "Union of the top 8K cells per stream",
        "Mean normalized rank V",
    ), accent=native, fill=native_fill)

    arrow((150, 30), (150, 65), color=muted)
    box(122, 65, 56, 23, fill="white")
    label(124.6, 68.7, "C13 background at 2 km", size=7.65, bold=True)
    label(124.6, 72.6, "Mean of 2 × 2 subcells = parent radiance", size=6.65)
    label(124.6, 76.5, "Conservative bicubic  (Proposed)", size=6.8, color=proposed, bold=True)
    label(124.6, 80.3, "Spatial / history-guided SR  (controls)", size=6.65, color=muted)
    label(124.6, 84.4, "Parent-cell replication", size=6.65, color=muted)

    # Equal footprints show the parent-to-subcell mapping without depicting measured detail.
    box(68, 65, 10, 10, fill=native_fill, edge=native)
    for (x, y), fill in zip(((96, 65), (101, 65), (96, 70), (101, 70)),
                           ("#DBE2CC", "#F2F5EB", "#F2F5EB", "#DBE2CC"), strict=True):
        box(x, y, 5, 5, fill=fill, edge=proposed)
    arrow((81, 70), (93, 70), color=proposed)
    label(73, 79.1, "4 km parent", size=6.5, color=native, align="center")
    label(101, 79.1, "2 km subcells", size=6.5, color=proposed, align="center")

    arrow((122, 84.4), (88.5, 84.4), (88.5, 94), color=muted, dashed=True)
    arrow((54, 77), (58.5, 77), (58.5, 101), (63, 101), color=native)
    card(63, 94, 51, 15.5, "Expanded candidate pool", (
        "Native pool + top 4K weak-fire ranks",
        "+ top 2K heat anomalies (both parent-based)",
    ))
    arrow((150, 88), (150, 94), color=proposed)
    card(122, 94, 56, 15.5, "Weak-fire evidence", (
        "C07–C13 contrast in an 11 × 11 ring",
        "650 K hot component and C07 history",
        "Robust background at cloud edges",
    ), accent=proposed)

    heading(117, "c", "Alert selection")
    arrow((42, 85), (42, 123), color=native)
    arrow((88.5, 109.5), (88.5, 123), color=proposed)
    arrow((150, 109.5), (150, 123), color=proposed)
    card(5, 123, 49, 17, "Native daytime ranking", (
        "Keep the top K cells by V",
        "within the native candidate pool",
    ), accent=native, fill=native_fill)
    card(63, 123, 115, 17, "Proposed night ranking", (
        "Choose the ordinary or cloud-edge weak-fire rank for each candidate",
        "Keep the top K cells by a blend of 65% native vote and 35% weak-fire rank",
    ), accent=proposed, fill=proposed_fill)
    arrow((29.5, 140), (29.5, 151.5), (48, 151.5), color=native)
    arrow((120.5, 140), (120.5, 146), color=proposed)
    box(48, 146, 87, 11, fill=native_fill, edge=native)
    label(91.5, 149.4, "Fire alerts on the native 2 km grid", size=7.65, color=native,
          bold=True, align="center")
    label(91.5, 153.7, "Grid location and actual scan-line time", size=6.65, align="center")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--replace", action="store_true", help="Replace the current PNG")
    parser.add_argument("--target", action="store_true", help="Draw the sub-10 MW study design")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".png" or (args.output.exists() and not args.replace):
        parser.error("Use a new PNG output path or explicitly pass --replace")
    with mpl.rc_context({"font.family": "sans-serif", "font.sans-serif": ["Microsoft YaHei", "Arial"],
                         "svg.fonttype": "none", "pdf.fonttype": 42}):
        canvas = FigureCanvasAgg(render_target() if args.target else render())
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
