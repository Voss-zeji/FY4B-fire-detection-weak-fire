"""Plot the March released-budget ablation from the saved scan-level replay."""

import argparse
from collections import Counter
from io import BytesIO
import json
from math import isfinite
from pathlib import Path
from statistics import median

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from PIL import Image

# Academic Figure Skill BarAblation parameter inheritance: direct values, baseline
# and component emphasis. As in module1.report_native, the canvas uses mm coordinates.
METHODS = {
    "native": "原生",
    "bicubic": "双三次组合",
    "res_sr": "仅 C07 残差",
    "bg_sr": "仅 C13 背景",
    "sr": "EDSR 组合",
    "sr_time": "组合 + 历史调制",
    "sr_open": "组合 + 开放候选",
}
POSITION_METHODS = ("native", "bicubic", "sr")
SENSORS = ("S-NPP", "NOAA-20")


def summarize(payload):
    """Keep scan identity when intersecting the references for the distance panel."""
    if payload["independent"] is not False:
        raise ValueError("Expected the retrospective March replay")
    counts, paired = {}, {}
    shared = ("alerts", "eligible", "background", "reference", "weak_reference")
    for sensor in SENSORS:
        for phase in ("night", "day"):
            scans = payload["panels"][f"{sensor}_{phase}"]["released"]
            totals = {name: Counter() for name in METHODS}
            distances = {name: [] for name in POSITION_METHODS}
            if not scans:
                raise ValueError(f"No scans for {sensor} {phase}")
            for stamp, record in scans.items():
                if not "2024-03-19" <= stamp[:10] <= "2024-03-28" or record["stage"] != "retrospective":
                    raise ValueError(f"Unexpected March replay scan: {stamp}")
                arms = record["methods"]
                baseline = arms["native"]["counts"]
                for name, total in totals.items():
                    row = arms[name]["counts"]
                    # Match counts are pooled across scans. The exposure and quota are shared.
                    if any(row[k] != baseline[k] for k in shared):
                        raise ValueError(f"Inconsistent released support: {sensor} {stamp} {name}")
                    total.update(row)
                if phase == "day":
                    km = {name: arms[name]["km"] for name in POSITION_METHODS}
                    if any(len(km[name]) != arms[name]["counts"]["one_cell"] for name in km):
                        raise ValueError(f"Incomplete geodetic matches: {sensor} {stamp}")
                    intersection = set.intersection(*(set(values) for values in km.values()))
                    for name, values in distances.items():
                        values.extend(km[name][ref] for ref in intersection)
            counts[sensor, phase] = totals
            if phase == "day":
                if any(not values or any(not isfinite(v) or v < 0 for v in values) for values in distances.values()):
                    raise ValueError(f"Missing or invalid common-match distances: {sensor}")
                paired[sensor] = len(distances["native"]), {name: median(vals) for name, vals in distances.items()}
    return counts, paired


def render(counts, paired):
    ink, muted, rule = "#182E40", "#445D6D", "#C3D1DA"
    blue, fill = "#165D96", "#EDF4F9"
    method_colors = {"native": ink, "bicubic": muted, "sr": blue}
    height, width = 188, 183
    fig = Figure(figsize=(width / 25.4, height / 25.4), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
    ax.set_axis_off()

    def txt(x, y, label, size=7.3, color=ink, *, bold=False, align="left"):
        ax.text(x, y, label, size=size, color=color, ha=align, va="center",
                fontweight="bold" if bold else "normal")

    def line(x1, y1, x2, y2, color=rule, lw=.6):
        ax.plot([x1, x2], [y1, y2], color=color, lw=lw, solid_capstyle="round")

    def heading(y, letter, title):
        txt(6, y, letter, 10, blue, bold=True)
        txt(12, y, title, 8.7, bold=True)

    def axis(y, x, span, ticks, labels):
        line(x, y, x + span, y)
        for mark, label in zip(ticks, labels, strict=True):
            where = x + (mark - ticks[0]) / (ticks[-1] - ticks[0]) * span
            line(where, y, where, y + 1)
            txt(where, y + 2.6, label, 6.2, muted, align="center")

    txt(6, 7.5, "EDSR 组合增加白天一格内命中，定位距离中位数高于原生", 12, bold=True)
    txt(6, 13.5, "2024 年 3 月 19–28 日回顾窗口   /   每个核心沿用旧版告警数 K   /   两个 VIIRS 参考组分别计分", 7.3, muted)
    line(6, 17.5, 177, 17.5, ink, .85)

    sections = (
        ("night", "a", "夜间弱火命中与目录背景告警", "weak_reference", "弱火参考", (
            ("weak_exact", "弱火同格", (-12, -6, 0, 6)),
            ("background_alerts", "目录背景告警", (-10, 0, 15, 35)),
        )),
        ("day", "b", "白天同格及一格内命中", "reference", "参考", (
            ("exact", "同格", (-8, -4, 0, 4)),
            ("one_cell", "一格内", (-10, 0, 10, 25)),
        )),
    )
    for index, (phase, letter, title, denominator, ref_label, metrics) in enumerate(sections):
        y = 23 + 57 * index
        heading(y, letter, title)
        note = ("横线为相对原生的变化，右侧数字为实际格次" if phase == "night"
                else "一格内命中按扫描一对一匹配")
        txt(177, y, note, 6.9, muted, align="right")
        for row_index, (name, label) in enumerate(METHODS.items()):
            row_y = y + 22 + row_index * 4.15
            if name == "sr":
                ax.add_patch(Rectangle((5, row_y - 2), 173, 4, color=fill, linewidth=0, zorder=0))
            txt(6, row_y, label, color=method_colors.get(name, ink), bold=name in ("native", "sr"))
        for group_index, sensor in enumerate(SENSORS):
            g = 42 + 70 * group_index
            total = counts[sensor, phase]
            baseline = total["native"]
            txt(g, y + 6.4, sensor, 8.3, bold=True)
            txt(g, y + 11.0, f"{ref_label} {baseline[denominator]:,}   /   每法告警 {baseline['alerts']:,}", 6.8, muted)
            line(g, y + 14, g + 64, y + 14)
            for column, (metric, label, ticks) in enumerate(metrics):
                x = g + 35 * column
                span = 22
                txt(x, y + 17.8, label, 7.1, bold=True)
                lo, hi = ticks[0], ticks[-1]
                zero = x - lo / (hi - lo) * span
                line(zero, y + 20, zero, y + 49, rule, .7)
                for row_index, name in enumerate(METHODS):
                    row_y = y + 22 + row_index * 4.15
                    value = total[name][metric]
                    change = value - baseline[metric]
                    if not lo <= change <= hi:
                        raise ValueError(f"Delta exceeds the {metric} axis: {change}")
                    marker = zero + change / (hi - lo) * span
                    color = method_colors.get(name, "#617C90")
                    if change:
                        line(zero, row_y, marker, row_y, color, 1.35)
                    else:
                        ax.plot(marker, row_y, "o", ms=2.3, color=color)
                    txt(x + 29, row_y, str(value), 7.2, color, bold=name in ("native", "sr"), align="right")
                axis(y + 49, x, span, ticks, [f"{v:+d}".replace("-", "−") if v else "0" for v in ticks])

    line(6, 135, 177, 135, ink, .75)
    heading(140, "c", "白天共同命中参考的定位距离")
    txt(177, 140, "WGS84 中位数（km）", 7.0, muted, align="right")
    for j, sensor in enumerate(SENSORS):
        g = 42 + 70 * j
        n, centers = paired[sensor]
        txt(g, 146, f"{sensor}   /   n = {n}", 8.1, bold=True)
        axis(166, g, 53, (1.2, 1.4, 1.6, 1.8), ("1.2", "1.4", "1.6", "1.8"))
        for i, (name, value) in enumerate(centers.items()):
            row_y = 151.5 + 5 * i
            color = method_colors[name]
            if j == 0:
                txt(6, row_y, METHODS[name], color=color, bold=True)
            if not 1.2 <= value <= 1.8:
                raise ValueError(f"Distance exceeds the axis: {value}")
            x = g + (value - 1.2) / .6 * 53
            ax.plot(x, row_y, marker=("o", "s", "D")[i], color=color, ms=4.4)
            txt(x + 2.6, row_y, f"{value:.3f}", 7.2, color, bold=name == "sr")

    line(6, 172, 177, 172)
    txt(6, 176, "弱火的 VIIRS 火辐射功率大于 0 且小于 10 MW。目录背景排除同时段目录火点及其一格邻域。", 6.75, muted)
    txt(6, 180, "双三次与 EDSR 组合均使用 C07 残差与 C13 背景。两项扩展分别在 EDSR 组合上加历史调制或开放候选。", 6.75, muted)
    txt(6, 184, "距离仅使用三种方法均匹配的参考格次。定位距离为 AGRI 告警格中心至 VIIRS 参考质心的距离。", 6.75, muted)
    return fig


def product_map(path):
    """Two registered native tiles. No upsampling or relocation of categorical decisions."""
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap
    from module1.viirs_clear_support import sha256

    record = json.loads(path.read_bytes())
    folder = path.parent/"data"
    raster = folder/"fire_2km.npz"
    if record["files"][raster.name]!=sha256(raster) or record["method"]!="bg_task":
        raise ValueError("Expected the registered task C13 raster")
    cases = json.loads((folder/"cores/march.json").read_bytes())["cases"]
    tiles = (("a","白天","2024-03-27T05:45:00+00:00",1536,2304),
             ("b","夜间","2024-03-25T19:00:00+00:00",1664,2432))
    fig = Figure(figsize=(183/25.4,136/25.4),facecolor="white")
    ink,gray = "#172F40","#455F70"
    def label(x,y,value,size=7.4,color=ink,bold=False,ha="left"):
        fig.text(x/183,1-y/136,value,va="center",ha=ha,fontsize=size,color=color,
                 fontweight="bold" if bold else "normal")
    label(5,7,"FY-4B 原生 2 km 火点产品",12.8,bold=True)
    label(178,7,"AGRI   /   2024 年 3 月   /   东南亚",8,gray,ha="right")
    label(5,14,"共用原生告警名额，比较 C13 任务微调背景修正与原生六路投票。两幅图取自不同的已登记观测窗。",7.45,gray)
    cmap = LinearSegmentedColormap.from_list("thermal",["#EFF6F7","#C5DFE5","#7EA5BB","#395B75","#182F43"],64)
    cmap = cmap.with_extremes(bad="#DAD9D5")
    symbols = (("o","#FAF6E6","#142F41",13,"共同选中"),("^","#E34C25","#712303",27,"仅 C13 修正"),
               ("s","#20CAA8","#00433A",21,"仅原生"))
    with np.load(raster,allow_pickle=False) as grid:
        for index,(panel,phase,stamp,row,col) in enumerate(tiles):
            where = (grid["scan_utc"]==stamp)&(grid["origin"]==[row,col]).all(axis=1)
            k, = np.flatnonzero(where)
            case, = [c for c in cases if c["scan_utc"]==stamp and (c["core"]["row"],c["core"]["col"])==(row,col)]
            core = folder/"cores"/(case["name"]+".npz")
            if sha256(core)!=case["sha256"]:
                raise ValueError("Different native temperature grid")
            y,x = row-case["window"]["row"],col-case["window"]["col"]
            with np.load(core,allow_pickle=False) as original:
                t = original["temperature"][y:y+128,x:x+128]
            f,n = grid["fire"][k],grid["native_fire"][k]
            if not np.array_equal(f==255,n==255) or (f==1).sum()!=(n==1).sum():
                raise ValueError("Mismatched support or workload")
            left = 13+89*index
            ax = fig.add_axes([left/183,37/136,75/183,75/136])
            label(left,21,f"{panel}   {phase}    {stamp[5:10]}   {stamp[11:16]} UTC",8.4,bold=True)
            im = ax.imshow(np.ma.masked_where(f==255,t),cmap=cmap,interpolation="nearest",origin="upper",
                           extent=(col-.5,col+127.5,row+127.5,row-.5),vmin=270,vmax=330)
            for mask,(marker,fill,border,size,_) in zip(((f==1)&(n==1),(f==1)&(n!=1),(f!=1)&(n==1)),symbols):
                iy,ix = np.nonzero(mask)
                ax.scatter(ix+col,iy+row,marker=marker,s=size,facecolors=fill,edgecolors=border,
                           linewidths=.65,clip_on=False)
            ax.set_xticks(col+np.arange(0,128,32))
            ax.set_yticks(row+np.arange(0,128,32))
            ax.tick_params(length=2,width=.5,labelsize=6.55,pad=1.5,colors=gray)
            for spine in ax.spines.values():
                spine.set_linewidth(.45)
                spine.set_edgecolor(gray)
            label(left,108,f"各 {(f==1).sum()} 个告警    共同 {((f==1)&(n==1)).sum()}    各自独有 {((f==1)&(n!=1)).sum()}",7.5,ink,True)
            if not index:
                handles = fig.add_axes([.025,.095,.62,.082],xlim=(0,113),ylim=(0,1))
                handles.set_axis_off()
                for j,(marker,fill,border,size,desc) in enumerate(symbols):
                    handles.scatter(3+27*j,.5,marker=marker,s=size,facecolors=fill,edgecolors=border,linewidths=.65)
                    handles.text(6+27*j,.5,desc,color=ink,fontsize=7,va="center")
                handles.scatter(84,.5,marker="s",s=22,c="#DAD9D5")
                handles.text(87,.5,"无有效观测",color=ink,fontsize=7,va="center")
                bar = fig.colorbar(im,cax=fig.add_axes([120/183,18/136,56/183,2.4/136]),
                                   orientation="horizontal",ticks=[270,290,310,330])
                bar.outline.set_visible(False)
                bar.ax.tick_params(labelsize=6.5,length=1.5,width=.45,pad=1)
                label(148,112,"原生 C07 亮温（K）",6.9,gray,ha="center")
    label(5,130,"横轴为原生列号，纵轴为原生行号。符号标在候选格心，大小仅为辨识需要。换位不代表新增真实火点。",7.1,gray)
    return fig


def target_cases(path):
    """Read fixed case-study cells from the locked, released-budget replay."""
    import numpy as np
    from module1.observations import FULL_SIZE
    from module1.viirs_clear_support import sha256

    folder = path.parent
    lock_path = folder.parent / "target_heat_lock.json"
    lock = json.loads(lock_path.read_bytes())
    replay = json.loads(path.read_bytes())
    strata = json.loads((folder / "strata.json").read_bytes())
    roster = json.loads((folder / "cores/march.json").read_bytes())["cases"]
    arm = lock["policy"]["night"]
    if (lock["stage"] != "heat" or arm != "mix_guided" or arm not in lock["methods"]
            or replay["lock"] != sha256(lock_path) or replay["independent"] is not False
            or strata["independent"] is not False or strata["cores"] != len(roster)):
        raise ValueError("Expected the locked first-round March retrospective")

    anchors = (
        ("极弱火新增同格", "faint", "S-NPP", "2024-03-25T18:15:00+00:00", 1818, 2406),
        ("弱火新增同格", "low", "S-NPP", "2024-03-19T18:30:00+00:00", 1575, 2318),
        ("云边丢失同格", "edge_weak", "NOAA-20", "2024-03-25T19:00:00+00:00", 1863, 2422),
    )
    radius = 6

    def inside(origin, rr, cc, pad=0):
        r, c = origin["row"], origin["col"]
        return (r + pad <= rr < r + origin["height"] - pad
                and c + pad <= cc < c + origin["width"] - pad)

    def cells(codes, window):
        return [(r, c) for r, c in (divmod(i, FULL_SIZE) for i in codes)
                if inside(window, r, c)]

    scenes = []
    for title, kind, sensor, stamp, row, col in anchors:
        panel = f"{sensor}_night"
        anchor = row * FULL_SIZE + col
        scan = replay["panels"][panel]["released"][stamp]
        labels = strata["panels"][panel][stamp]
        reference = labels[str(anchor)]
        frp = reference["frp_mw"]
        old, new = (scan["methods"][key] for key in ("native", arm))
        loss = kind == "edge_weak"
        if (scan["stage"] != "retrospective" or anchor not in scan[kind]
                or frp is None or not 0 < frp < 10 or loss != reference["cloud_edge"]
                or (kind == "faint" and frp >= 3) or (kind == "low" and frp < 3)
                or (anchor in old["alarms"], anchor in new["alarms"]) != (loss, not loss)
                or len(old["alarms"]) != len(new["alarms"])):
            raise ValueError(f"The registered case has changed: {panel} {anchor}")
        case, = [item for item in roster if item["key"] == panel and item["scan_utc"] == stamp
                 and inside(item["core"], row, col, radius)]
        core, window = case["core"], case["window"]
        raster = folder / "cores" / (case["name"] + ".npz")
        if sha256(raster) != case["sha256"]:
            raise ValueError(f"Changed observation {case['name']}")
        crop = dict(row=row-radius, col=col-radius, height=2*radius+1, width=2*radius+1)
        center = row - window["row"], col - window["col"]
        ix = np.s_[center[0]-radius:center[0]+radius+1, center[1]-radius:center[1]+radius+1]
        y, x = core["row"] - window["row"], core["col"] - window["col"]
        whole = np.s_[y:y+core["height"], x:x+core["width"]]
        expected = set(cells(scan["weak"], crop))
        if any(not 0 < labels[str(r*FULL_SIZE+c)]["frp_mw"] < 10 for r, c in expected):
            raise ValueError("Different weak-reference classification")
        plotted = [cells(method["alarms"], crop) for method in (old, new)]
        with np.load(raster, allow_pickle=False) as raw:
            c07, edge, native = (raw[key][ix] for key in ("temperature", "edge", "native"))
            lat, lon = (float(raw[key][center]) for key in ("lat", "lon"))
            rr, cc = np.nonzero(raw["weak"][ix] & native)
            observed_refs = set(zip(rr + crop["row"], cc + crop["col"], strict=True))
            quota = int(raw["released"][whole].sum())
            if (c07.shape != (crop["height"], crop["width"]) or not np.all(np.isfinite(c07) & (c07 > 0))
                    or not np.isfinite([lat, lon]).all() or observed_refs != expected
                    or bool(edge[radius, radius]) != loss
                    or any(len(cells(method["alarms"], core)) != quota for method in (old, new))
                    or any(not native[r-crop["row"], c-crop["col"]] for row_pts in plotted for r, c in row_pts)):
                raise ValueError(f"Different C07 support, labels or native quota at {case['name']}")
        scenes.append(dict(title=title, sensor=sensor, stamp=stamp, row=row, col=col, radius=radius,
                           frp=frp, lat=lat, lon=lon, quota=quota, c07=c07, edge=edge,
                           reference=sorted(expected), alerts=plotted))
    return scenes


def render_target_cases(scenes):
    """Compare locked decisions over identical native C07 tiles."""
    from matplotlib.colors import Normalize
    from matplotlib.lines import Line2D
    from matplotlib.patheffects import withStroke

    width, height = 183, 208
    fig = Figure(figsize=(width / 25.4, height / 25.4), facecolor="white")
    ink, muted = "#182E40", "#445D6D"
    purple, blue, orange, cloud = "#9C267C", "#1764A0", "#C45C0D", "#D7EBEC"
    thermal = Normalize(283, 297)

    def label(x, y, value, size=7.3, color=ink, *, bold=False, align="left"):
        fig.text(x/width, 1-y/height, value, size=size, color=color, ha=align, va="center",
                 fontweight="bold" if bold else "normal")

    def axes(left, top, w, h):
        return fig.add_axes((left/width, 1-(top+h)/height, w/width, h/height))

    def symbols(ax, points, marker, size, color, *, open_marker=False):
        if points:
            y, x = zip(*points)
            group = ax.scatter(x, y, marker=marker, s=size, edgecolors=color if open_marker else "white",
                               facecolors="none" if open_marker else color, linewidths=.55, zorder=4)
            if open_marker:
                group.set_path_effects([withStroke(linewidth=1.5, foreground="white")])

    label(6, 6.0, "夜间弱火识别换位实景", 10.4, bold=True)
    label(177, 6.0, "2024 年 3 月回放  /  逐核心同原生名额", 6.9, muted, align="right")
    label(6, 12.3, "每行三图共用未插值的 AGRI C07 亮温。中心白框标出该行考察的参考格。", 6.9, muted)
    for left, head in zip((18, 71, 124), ("C07 与 VIIRS 参考", "原生六路", "第一轮历史引导"),
                          strict=True):
        label(left+21, 18.4, head, 7.9, bold=True, align="center")

    for idx, scene in enumerate(scenes):
        row, col, radius = (scene[key] for key in ("row", "col", "radius"))
        y0, y1, x0, x1 = row-radius, row+radius, col-radius, col+radius
        stamp = scene["stamp"]
        top = 29+52.0*idx
        label(6, top-4.5, "abc"[idx], 8.6, blue, bold=True)
        label(12, top-4.5, scene["title"], 7.5, bold=True)
        label(42, top-4.5, f"{scene['sensor']}  {stamp[5:10]} {stamp[11:16]} UTC", 7.0)
        label(128, top-4.5, f"{scene['lat']:.3f}°N  {scene['lon']:.3f}°E", 6.65, muted)
        label(177, top-4.5, f"{scene['frp']:.2f} MW  ·  K={scene['quota']}", 7.1, bold=True, align="right")
        for j, left in enumerate((18, 71, 124)):
            ax = axes(left, top, 42, 42)
            background = ax.imshow(scene["c07"], cmap="gray", norm=thermal, interpolation="nearest",
                                   origin="upper", extent=(x0-.5, x1+.5, y1+.5, y0-.5))
            if scene["edge"].any() and not scene["edge"].all():
                ax.contour(range(x0, x1+1), range(y0, y1+1), scene["edge"], levels=[.5],
                           colors=[cloud], linestyles="--", linewidths=.7)
            focus = Rectangle((col-.47, row-.47), .94, .94, fill=False, edgecolor="white",
                              linewidth=.6, zorder=5)
            focus.set_path_effects([withStroke(linewidth=1.25, foreground="#172F40")])
            ax.add_patch(focus)
            symbols(ax, scene["reference"], "D", 31, purple, open_marker=True)
            if j:
                symbols(ax, scene["alerts"][j-1], "s" if j == 1 else "^", 13,
                        blue if j == 1 else orange)
            ax.set_xticks((x0, col, x1))
            ax.set_yticks((y0, row, y1))
            ax.tick_params(labelleft=j == 0, left=j == 0, length=1.7, width=.45,
                           labelsize=6.05, pad=1.0, colors=muted)
            for spine in ax.spines.values():
                spine.set_linewidth(.42)
                spine.set_edgecolor(muted)

    symbols_for_legend = (
        Line2D([], [], linestyle="none", marker="D", markersize=4, markeredgecolor=purple,
               markerfacecolor="none", label="VIIRS 弱火参考格"),
        Line2D([], [], linestyle="none", marker="s", markersize=3.8, color=blue, label="原生告警"),
        Line2D([], [], linestyle="none", marker="^", markersize=4, color=orange, label="第一轮告警"),
        Line2D([], [], linestyle="--", linewidth=1.1, color="#729499", label="云边带边界"),
    )
    fig.legend(handles=symbols_for_legend, loc="center left", bbox_to_anchor=(6/width, 1-183.5/height),
               fontsize=6.65, frameon=False, ncols=4, handletextpad=.25, columnspacing=.75)
    bar = fig.colorbar(background, cax=axes(131, 181.3, 46, 1.7), orientation="horizontal",
                       ticks=(283, 290, 297))
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=6.1, length=1.4, width=.42, pad=1)
    label(154, 189.4, "C07 亮温（K）", 6.55, muted, align="center")
    label(6, 194.8, "横轴为 AGRI 原生列号，纵轴为行号。经纬度为中心格格心，FRP 为配准至该格的 VIIRS 火辐射功率。", 6.75, muted)
    label(6, 200.0, "图示参考仅含 0 < FRP < 10 MW。按换位现象挑选个例；目录未匹配告警状态未定。", 6.75, muted)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scans", type=Path)
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--product",action="store_true",help="Use product_2km.json and its native thermal tiles")
    mode.add_argument("--target-cases",action="store_true",help="Use data/target_heat_march.json and its registered cores")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".png" or args.output.exists():
        parser.error("Use a new PNG output path")
    output = BytesIO()
    with mpl.rc_context({"font.family": "sans-serif", "font.sans-serif": ["Microsoft YaHei", "Arial"],
                         "axes.unicode_minus": False}):
        if args.target_cases:
            fig = render_target_cases(target_cases(args.scans))
        else:
            fig = product_map(args.scans) if args.product else render(*summarize(json.loads(args.scans.read_bytes())))
        fig.set_dpi(600)
        canvas = FigureCanvasAgg(fig)
        canvas.draw()
    # The white canvas is opaque. Dropping its alpha channel saves space without changing RGB pixels.
    raster = Image.frombuffer("RGBA", canvas.get_width_height(), canvas.buffer_rgba())
    raster.convert("RGB").save(output, format="png", optimize=True, dpi=(600, 600))
    if output.tell() > 1_000_000:
        raise ValueError("Figure exceeds the 1 MB deliverable limit")
    with args.output.open("xb") as stream:
        stream.write(output.getbuffer())


if __name__ == "__main__":
    main()
