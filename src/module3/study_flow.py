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
    """Show the registered sub-10 MW study without implying an evaluated gain."""
    ink, muted, rule = "#182E40", "#445D6D", "#C3D1DA"
    blue, copper = "#165D96", "#A44D2A"
    width, height = 183, 151
    fig = Figure(figsize=(width / 25.4, height / 25.4), dpi=600, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
    ax.set_axis_off()

    def text(x, y, value, size=7, color=ink, *, bold=False, align="left"):
        ax.text(x, y, value, size=size, color=color, ha=align, va="center",
                fontweight="bold" if bold else "normal")

    def heading(x, y, letter, title):
        text(x, y, letter, 9.2, blue, bold=True)
        text(x + 5.8, y, title, 8.6, bold=True)

    def lines(x, y, rows, *, size=6.8, color=ink):
        for i, row in enumerate(rows):
            text(x, y + 4.1 * i, row, size, color)

    def rule_at(x, y, xx, yy, *, color=rule, lw=0.6):
        ax.plot((x, xx), (y, yy), color=color, lw=lw, solid_capstyle="butt")

    def arrow(x, y, xx, yy, *, color=blue):
        ax.add_patch(FancyArrowPatch((x, y), (xx, yy), arrowstyle="-|>", mutation_scale=7,
                                     shrinkA=0, shrinkB=0, linewidth=0.75, color=color))

    def cells(x, y, colors, *, size):
        for row, values in enumerate(colors):
            for col, color in enumerate(values):
                ax.add_patch(Rectangle((x + size * col, y + size * row), size, size,
                                       facecolor=color, edgecolor="white", linewidth=0.32))

    text(6, 6.5, "FY-4B 原生 2 km 弱火识别", 10.6, bold=True)
    text(177, 6.5, "历史观测、辐射约束与等额评价", 7.1, muted, align="right")
    rule_at(6, 11.6, 177, 11.6, color=ink, lw=0.75)

    heading(6, 17.3, "a", "AGRI 短时序观测")
    text(87, 17.3, "全圆盘标称 15 min", 6.75, muted, align="right")
    gray = ("#F3F5F5", "#E3E8EA", "#CDD6D9")
    warm = ("#F4DEC9", "#DDA67F", "#B66842")
    tiles = (gray[0], gray[1], *warm)
    for i, (lag, peak) in enumerate(zip(("t − 60", "t − 45", "t − 30", "t − 15", "t"),
                                        tiles, strict=True)):
        x = 7 + 16.2 * i
        cells(x, 23.8, ((gray[0], gray[1], gray[0]),
                        (gray[1], peak, gray[1]),
                        (gray[0], gray[1], gray[2])), size=3.55)
        if i < 4:
            arrow(x + 11.8, 29.1, x + 15.1, 29.1, color=muted)
        text(x + 5.3, 37.8, lag, 6.7, bold=i == 4, align="center")
    lines(7, 43.0, ("C07 原生 2 km  ·  亮温（K）及缺测掩膜",
                    "仅用当前与过去 60 min  ·  观测示意"), size=6.6, color=muted)

    rule_at(92.2, 16.0, 92.2, 48.5)
    heading(98, 17.3, "b", "C13 辐亮度守恒重建")
    coarse = (("#B8D3E8", "#8FB6D7"), ("#9EBDD5", "#6C9CC4"))
    detail = (("#C7DBEB", "#BAD3E6", "#A9C5DE", "#8FB7D4"),
              ("#B7CFE4", "#A6C9E2", "#8FB0CB", "#7EA8CB"),
              ("#B0CBE0", "#9FBFD6", "#80ABCB", "#739FC1"),
              ("#9BBBD5", "#93B2CC", "#6696BB", "#6089B0"))
    cells(101, 23.8, coarse, size=5.33)
    arrow(113.6, 29.1, 123.3, 29.1)
    cells(126, 23.8, detail, size=2.665)
    rule_at(126, 29.13, 136.66, 29.13, color=blue, lw=0.55)
    rule_at(131.33, 23.8, 131.33, 34.46, color=blue, lw=0.55)
    text(106.33, 37.8, "4 km 观测", 6.7, align="center")
    text(131.33, 37.8, "2 km 背景", 6.7, align="center")
    lines(142, 24.6, ("2×2 子格平均辐亮度", "等于对应父格辐亮度",
                      r"W m$^{-2}$ sr$^{-1}$ µm$^{-1}$"), size=6.55)
    lines(99, 43.0, ("对照父格复制、守恒双三次、纯空间重建",
                     "历史引导仅用先前有效的 C07"), size=6.6, color=muted)

    rule_at(6, 51.8, 177, 51.8, color=ink, lw=0.75)
    heading(6, 57.8, "c", "两轮弱火排序与原生网格输出")
    text(177, 57.8, "筛查后的晴空陆地核心", 6.75, muted, align="right")
    rule_at(62.3, 66.5, 62.3, 106.8)
    rule_at(122, 66.5, 122, 106.8)
    arrow(59.5, 70.4, 65.2, 70.4)
    arrow(119.2, 70.4, 125.0, 70.4)

    text(7, 66.5, "热异常与局地背景", 8.05, blue, bold=True)
    text(7, 73.1, "第 1 轮 · 等效亚像元热异常", 7.1, copper, bold=True)
    lines(7, 77.8, ("C07 与局地背景的辐亮度差",
                    "3.75 µm、650 K 端元  ·  ppm 代理量",
                    "并用短时历史热异常"))
    text(7, 92.2, "第 2 轮 · 云边稳健背景", 7.1, copper, bold=True)
    lines(7, 96.7, ("11×11 环窗排除中心 3×3",
                    "降低云边权重，抑制热离群点",
                    "比较仅云边启用与全域启用"))

    text(68, 66.5, "候选并集", 8.05, blue, bold=True)
    text(68, 74.2, "同一网格位置去重", 6.8)
    x0, y0, cell = 68, 81, 3.2
    for i in range(6):
        offset = i * cell
        rule_at(x0, y0 + offset, x0 + 5 * cell, y0 + offset, lw=0.4)
        rule_at(x0 + offset, y0, x0 + offset, y0 + 5 * cell, lw=0.4)
    markers = ((82.8, "s", muted, "六路各前 8K", ((0, 0), (2, 1), (3, 4), (4, 2))),
               (89.1, "o", blue, "父格弱火前 4K", ((2, 2), (1, 3), (4, 0))),
               (95.4, "^", copper, "等效异常前 2K", ((1, 0), (0, 4), (3, 2))))
    for y, marker, color, meaning, points in markers:
        xs = [x0 + (col + 0.5) * cell for col, _ in points]
        ys = [y0 + (row + 0.5) * cell for _, row in points]
        ax.plot([*xs, 88.5], [*ys, y], linestyle="none", marker=marker, markersize=3.6,
                markerfacecolor="none", markeredgecolor=color, markeredgewidth=0.85)
        text(92, y, meaning, 6.55, color)
    text(68, 104.4, "同一候选池比较 C13 背景", 6.6, muted)

    text(128, 66.5, "同一核心取前 K 格", 8.05, blue, bold=True)
    lines(128, 74.2, ("K 由原生检测器产生",
                      "主试验融合 65% 原生排序",
                      "和 35% 弱火专用排序"))
    rule_at(128, 88.7, 177, 88.7)
    text(128, 94.2, "夜间", 7.1, bold=True)
    text(139, 94.2, "季节窗口选型，可回退原生", 6.7)
    text(128, 102.3, "白天", 7.1, bold=True)
    text(139, 102.3, "保留原生输出", 6.7)

    rule_at(6, 111.7, 177, 111.7, color=ink, lw=0.75)
    heading(6, 118, "d", "训练、锁定与回放")
    text(7, 125.5, "2024 年 4、7 月", 7.2, blue, bold=True)
    text(7, 130, "六日拟合弱火与目录背景  ·  校准与开发选型", 6.65)
    arrow(67, 126, 81.4, 126)
    text(86, 126, "锁定", 7.2, blue, bold=True)
    arrow(99, 126, 113.4, 126)
    text(119, 125.5, "2024 年 3 月 19–28 日", 7.2, blue, bold=True)
    text(119, 130, "已见窗口回放", 6.65)
    rule_at(6, 134.5, 177, 134.5)
    text(7, 140.3, "VIIRS 参考", 6.9, bold=True)
    text(30, 140.3, "0 < FRP < 10 MW  ·  (0, 3) 与 [3, 10) MW  ·  同格与一格内", 6.75)
    text(7, 145.2, "FHS 对照", 6.9, bold=True)
    text(30, 145.2, "仅在共同有效域，按官方逐核心告警名额等额比较", 6.75)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--replace", action="store_true", help="Replace the current PNG")
    parser.add_argument("--target", action="store_true", help="Draw the sub-10 MW study design")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".png" or (args.output.exists() and not args.replace):
        parser.error("Use a new PNG output path or explicitly pass --replace")
    with mpl.rc_context({"font.family": "sans-serif", "font.sans-serif": ["Microsoft YaHei", "Arial"]}):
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
