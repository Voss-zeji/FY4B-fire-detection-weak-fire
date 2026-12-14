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
FIG_WIDTH_MM = 183
PNG_DPI = 600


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
    replay = json.loads(path.read_bytes())
    heat = folder.parent / "target_heat_lock.json"
    paired = "heat" in replay
    lock_path = folder.parent / "target_cloud_pairing.json" if paired else heat
    lock = json.loads(lock_path.read_bytes())
    if paired and (lock["parent"] != sha256(folder.parent / "target_cloud_lock.json")
                   or lock["heat"] != sha256(heat)
                   or lock["source"] != sha256(Path(__file__).with_name("target_cloud.py"))
                   or replay["heat"] != sha256(folder / "target_heat_march.json")):
        raise ValueError("Different paired March retrospective")
    strata = json.loads((folder / "strata.json").read_bytes())
    roster_path = folder / "cores/march.json"
    roster = json.loads(roster_path.read_bytes())["cases"]
    arm = lock["policy"]["night"]
    if ((lock["stage"], arm) != (("cloud", "edge_cubic") if paired else ("heat", "mix_guided"))
            or arm not in lock["methods"]
            or replay["lock"] != sha256(lock_path) or replay["independent"] is not False
            or strata["independent"] is not False or strata["cores"] != len(roster)
            or strata["inputs"]["march.json"] != sha256(roster_path)):
        raise ValueError("Expected a locked March retrospective and its registered cores")

    anchors = (
        ("Same-cell gain", "faint", "S-NPP", "2024-03-25T18:15:00+00:00", 1818, 2406),
        ("Same-cell gain", "low", "S-NPP", "2024-03-19T18:30:00+00:00", 1575, 2318),
        ("Cloud-edge loss", "edge_weak", "NOAA-20", "2024-03-25T19:00:00+00:00", 1863, 2422),
    )
    radius = 4
    context_y, context_x = 13, 23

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
        if (sha256(raster) != case["sha256"]
                or not inside(window, row-context_y, col-context_x)
                or not inside(window, row+context_y, col+context_x)):
            raise ValueError(f"Changed observation {case['name']}")
        crop = dict(row=row-radius, col=col-radius, height=2*radius+1, width=2*radius+1)
        center = row - window["row"], col - window["col"]
        ix = np.s_[center[0]-radius:center[0]+radius+1, center[1]-radius:center[1]+radius+1]
        y, x = core["row"] - window["row"], core["col"] - window["col"]
        whole = np.s_[y:y+core["height"], x:x+core["width"]]
        scene_slice = np.s_[center[0]-context_y:center[0]+context_y+1,
                            center[1]-context_x:center[1]+context_x+1]
        expected = set(cells(scan["weak"], crop))
        if any(not 0 < labels[str(r*FULL_SIZE+c)]["frp_mw"] < 10 for r, c in expected):
            raise ValueError("Different weak-reference classification")
        plotted = [cells(method["alarms"], crop) for method in (old, new)]
        with np.load(raster, allow_pickle=False) as raw:
            c07, edge, native = (raw[key][ix] for key in ("temperature", "edge", "native"))
            overview, overview_edge = (raw[key][scene_slice] for key in ("temperature", "edge"))
            lat, lon = (float(raw[key][center]) for key in ("lat", "lon"))
            rr, cc = np.nonzero(raw["weak"][ix] & native)
            observed_refs = set(zip(rr + crop["row"], cc + crop["col"], strict=True))
            quota = int(raw["released"][whole].sum())
            if (overview.shape != (2*context_y+1, 2*context_x+1)
                    or not np.all(np.isfinite(overview) & (overview > 0))
                    or c07.shape != (crop["height"], crop["width"])
                    or not np.isfinite([lat, lon]).all() or observed_refs != expected
                    or bool(edge[radius, radius]) != loss
                    or any(len(cells(method["alarms"], core)) != quota for method in (old, new))
                    or any(not native[r-crop["row"], c-crop["col"]] for row_pts in plotted for r, c in row_pts)):
                raise ValueError(f"Different C07 support, labels or native quota at {case['name']}")
        scenes.append(dict(title=title, sensor=sensor, stamp=stamp, row=row, col=col, radius=radius,
                           frp=frp, lat=lat, lon=lon, quota=quota, c07=c07, edge=edge, arm=arm,
                           overview=overview, overview_edge=overview_edge, case=case,
                           reference=sorted(expected), alerts=plotted))
    return scenes


def render_target_cases(scenes):
    """Show native scene context and compare the two registered alarm masks."""
    from datetime import datetime

    import numpy as np
    from matplotlib.collections import LineCollection
    from matplotlib.colors import Normalize
    from matplotlib.patheffects import withStroke

    width, height = FIG_WIDTH_MM, 168
    fig = Figure(figsize=(width / 25.4, height / 25.4), facecolor="white")
    ink, border = "#161D27", "#58606A"
    native, proposed, both, reference = (
        ("s", 6.9, "#39D5FF"),
        ("^", 7.8, "#C5F564"),
        ("P", 7.8, "white"),
        ("o", 9.1, "#F8F8F8"),
    )
    cloud, cloud_dashes = "#E4E4E4", (0, (2.3, 1.65))
    thermal = Normalize(281, 300)

    def label(x, y, value, size=7, *, bold=False, align="left"):
        fig.text(x/width, 1-y/height, value, size=size, color=ink, ha=align, va="center",
                 fontweight="bold" if bold else "normal")

    def axes(left, top, w, h):
        return fig.add_axes((left/width, 1-(top+h)/height, w/width, h/height))

    def symbols(ax, points, style, *, comparison=False):
        if points:
            marker, size, color = style
            y, x = zip(*points)
            outlined = marker == "o"
            if comparison and not outlined:
                size *= .78
            group = ax.scatter(x, y, marker=marker, s=size**2, edgecolors=color if outlined else ink,
                               facecolors="none" if outlined else color, linewidths=.72,
                               zorder=5 if outlined else 6)
            if outlined:
                group.set_path_effects([withStroke(linewidth=1.65, foreground=ink)])

    def tile(ax, temperature, edge, row, col, letter, *, label_grid=True):
        dy, dx = (count // 2 for count in temperature.shape)
        x0, x1, y0, y1 = col-dx, col+dx, row-dy, row+dy
        image = ax.imshow(temperature, cmap="inferno", norm=thermal, interpolation="nearest",
                          origin="upper", extent=(x0-.5, x1+.5, y1+.5, y0-.5))
        rr, cc = np.nonzero(edge[:-1, :] != edge[1:, :])
        segments = [[(x0+c-.5, y0+r+.5), (x0+c+.5, y0+r+.5)] for r, c in zip(rr, cc)]
        rr, cc = np.nonzero(edge[:, :-1] != edge[:, 1:])
        segments.extend([[(x0+c+.5, y0+r-.5), (x0+c+.5, y0+r+.5)] for r, c in zip(rr, cc)])
        if segments:
            rim = LineCollection(segments, colors=cloud, linewidths=.66, linestyles=cloud_dashes,
                                 path_effects=[withStroke(linewidth=1.2, foreground=ink)],
                                 zorder=2)
            ax.add_collection(rim)
        ax.set_xticks((x0, col, x1) if label_grid else (col,))
        ax.set_yticks((y0, row, y1) if label_grid else ())
        ax.tick_params(direction="out", length=1.7, width=.45,
                       labelsize=6.5, pad=1.35, colors=border)
        for spine in ax.spines.values():
            spine.set_linewidth(.45)
            spine.set_edgecolor(border)
        ax.annotate(letter, (0, 1), xycoords="axes fraction", xytext=(3.5, -3.3),
                    textcoords="offset points", ha="left", va="top", fontsize=8, fontweight="bold",
                    color="white", path_effects=[withStroke(linewidth=1.65, foreground=ink)], zorder=7)
        return image

    def frame(ax, row, col, span):
        box = Rectangle((col-span/2, row-span/2), span, span, fill=False, edgecolor="white",
                        linewidth=.6, path_effects=[withStroke(linewidth=1.25, foreground=ink)], zorder=4)
        ax.add_patch(box)

    context_width, zoom_width = 46, 37.6
    context_height = context_width*27/47
    columns = (10.2, 66.0, 105.2, 144.4)
    method = "Proposed" if scenes[0]["arm"] == "edge_cubic" else "Stage 1 guided"
    for left, span, title in zip(columns, (context_width, zoom_width, zoom_width, zoom_width),
                                 ("C07 context", "Native", method, "Alarm comparison"), strict=True):
        label(left+span/2, 4.55, title, 8, bold=True, align="center")

    for idx, scene in enumerate(scenes):
        row, col, radius = (scene[key] for key in ("row", "col", "radius"))
        survey = datetime.fromisoformat(scene["stamp"]).strftime("%d %b %Y  %H:%M")
        top = 15+47.1*idx
        letters = "abcdefghijkl"[4*idx:4*idx+4]
        label(columns[0], top-3, scene["title"], 8, bold=True)
        label(40.0, top-3, f"{scene['sensor']}  ·  {survey} UTC")
        label(181.7, top-3, f"{scene['lat']:.3f}°N, {scene['lon']:.3f}°E   ·   "
                             f"FRP {scene['frp']:.2f} MW   ·   K = {scene['quota']}", align="right")
        context = axes(columns[0], top+(zoom_width-context_height)/2, context_width, context_height)
        background = tile(context, scene["overview"], scene["overview_edge"], row, col, letters[0])
        frame(context, row, col, 2*radius+1)
        for j, (x, style) in enumerate(zip(columns[1:3], (native, proposed), strict=True)):
            ax = axes(x, top, zoom_width, zoom_width)
            tile(ax, scene["c07"], scene["edge"], row, col, letters[j+1], label_grid=j == 0)
            frame(ax, row, col, 1)
            symbols(ax, scene["alerts"][j], style)
        comparison = axes(columns[3], top, zoom_width, zoom_width)
        tile(comparison, scene["c07"], scene["edge"], row, col, letters[3], label_grid=False)
        frame(comparison, row, col, 1)
        symbols(comparison, scene["reference"], reference)
        old, new = map(set, scene["alerts"])
        for cells, style in ((old-new, native), (new-old, proposed), (old & new, both)):
            symbols(comparison, sorted(cells), style, comparison=True)

    key = axes(9, 152.5, 120, 10)
    key.set(xlim=(0, 120), ylim=(0, 10))
    key.set_axis_off()
    for x, style, title in ((2, native, "Native only"), (24, proposed, f"{method} only"),
                            (52, both, "Both"), (67, reference, "VIIRS weak fire")):
        symbols(key, [(5, x)], style)
        key.text(x+2.7, 5, title, color=ink, fontsize=6.5, va="center")
    key.plot([93, 97.5], [5, 5], color=cloud, lw=.66, ls=cloud_dashes,
             path_effects=[withStroke(linewidth=1.2, foreground=ink)])
    key.text(99, 5, "Cloud-edge band", color=ink, fontsize=6.5, va="center")
    bar = fig.colorbar(background, cax=axes(135.2, 154, 45.5, 1.8), orientation="horizontal",
                       ticks=(281, 286, 291, 296, 300))
    bar.outline.set_linewidth(.35)
    bar.ax.tick_params(labelsize=6.5, direction="out", length=1.55, width=.45, pad=1.1)
    label(158, 164.1, "C07 brightness temperature (K)", 6.8, align="center")
    return fig


def target_signal(path):
    """Explain the first confirmed gain with the same observed pixels and fitted C13 models."""
    import numpy as np
    from matplotlib.patheffects import withStroke
    from module1.rule import parent_to_child
    from . import guided_background, inputs, weak_target

    scene = target_cases(path)[0]
    case = scene["case"]
    if scene["arm"] != "edge_cubic" or scene["frp"] != .75:
        raise ValueError("Expected the selected 0.75 MW example")
    row, col = scene["row"], scene["col"]
    y, x = row-case["window"]["row"], col-case["window"]["col"]
    if x % 2 or y % 2:
        raise ValueError("Crop boundaries must follow measured 4 km parents")
    crop = np.s_[y-10:y+10, x-10:x+10]
    guide = guided_background.load(path.parents[2] / "module1")
    with np.load(path.parent / "cores" / (case["name"] + ".npz"), allow_pickle=False) as raw:
        band = inputs.restore(raw, "c13_")
        observed = raw["temperature"]
        planes = guided_background.reconstruct(band, raw["temporal"], guide)
        valid, edge = raw["eligible"], raw["edge"]
        if not valid[crop].all() or edge[y,x] or not raw["weak"][y,x]:
            raise ValueError("Invalid support for the clear-interior case")
    # Retain the full 160 x 160 context until after the detector's annulus calculation.
    background = np.where(np.isfinite(planes["cubic"]), planes["cubic"], parent_to_child(band.temperature))
    contrast = weak_target.residuals(observed, background, valid, edge, False)
    q = 40 * np.sinh(contrast[crop][..., 0])
    t07 = observed[crop]
    parent = band.temperature[y//2-5:y//2+5, x//2-5:x//2+5]
    cubic, guided = planes["cubic"][crop], planes["guided"][crop]
    higher_c07, higher_q = t07 > t07[10,10], q > q[10,10]
    print("C07, C13 bicubic, C13 guided, q at the reference:", *(float(a[10,10]) for a in (t07,cubic,guided,q)))
    print("Cells strictly higher than the reference (C07, q):", higher_c07.sum(), higher_q.sum())
    width, height, span = FIG_WIDTH_MM, 160, 50.8
    fig = Figure(figsize=(width/25.4, height/25.4), facecolor="white")
    ink, accent = "#161D27", "#0D6472"
    halo = [withStroke(linewidth=1.65, foreground=ink)]
    fig.text(11/width, 1-5/height, f"VIIRS reference · {scene['frp']:.2f} MW",
             color=ink, fontsize=8, weight="bold", va="center")
    fig.text(179.5/width, 1-5/height,
             f"{scene['sensor']} · {scene['stamp'][:10]}  {scene['stamp'][11:16]} UTC   ·   "
             f"{scene['lat']:.3f}°N, {scene['lon']:.3f}°E",
             color=ink, fontsize=7, va="center", ha="right")
    thermal = ("inferno", 289.5, 295.5, [290,291,292,293,294,295])
    styles = [
        ("Observed C13 (4 km)", parent, thermal, None),
        ("Conservative bicubic C13", cubic, thermal, None),
        ("Time-guided C13 super-resolution", guided, thermal, None),
        ("Observed C07 (2 km, K)", t07, ("inferno",291,298,[291,293,295,297,298]), higher_c07),
        ("Guided minus bicubic C13 (K)", guided-cubic, ("RdBu_r",-.35,.35,[-.3,-.15,0,.15,.3]), None),
        ("Equivalent hot fraction q (ppm)", q, ("RdBu_r",-90,90,[-90,-45,0,45,90]), higher_q),
    ]

    def scale(plane, limits, ticks):
        bar = fig.colorbar(plane, cax=fig.add_axes(limits), orientation="horizontal", ticks=ticks)
        bar.ax.tick_params(labelsize=6.5, length=1.6, width=.45, pad=1.15)
        bar.outline.set_linewidth(.35)

    for i, (name, values, (cmap, low, high, ticks), higher) in enumerate(styles):
        if not np.isfinite(values).all() or values.min()<low or values.max()>high:
            raise ValueError(f"Invalid or clipped field: {name}")
        left, top = 11+58.8*(i%3), (16.2 if i < 3 else 94.5)
        bottom = height-top-span
        ax = fig.add_axes([left/width, bottom/height, span/width, span/height])
        plane = ax.imshow(values, extent=(col-10.5,col+9.5,row+9.5,row-10.5), interpolation="nearest",
                          origin="upper", cmap=cmap, vmin=low, vmax=high)
        title_top = 12.5 if i < 3 else 85.6
        fig.text(left/width, 1-title_top/height, chr(97+i), va="center", fontsize=8, weight="bold", color=ink)
        fig.text((left+4.3)/width, 1-title_top/height, name, va="center", fontsize=7.7, weight="bold", color=ink)
        ax.set(xticks=[col-9, col, col+8], yticks=[row-9,row,row+8] if i%3==0 else [])
        ax.tick_params(length=2, width=.5, pad=1.5, labelsize=6.7, colors="#49535F")
        for spine in ax.spines.values():
            spine.set_linewidth(.4)
        if higher is not None:
            count = int(higher.sum())
            count_label = "cell" if count == 1 else "cells"
            fig.text((left+4.3)/width, 1-90.7/height, f"{count} {count_label} above the reference",
                     va="center", fontsize=7.4, color=accent, weight="bold")
            rr, cc = np.nonzero(higher)
            ax.scatter(col+cc-10, row+rr-10, s=5, c="white", edgecolors=ink, linewidths=.38)
        size = 2 if i==0 else 1
        ax.add_patch(Rectangle((col-.5,row-.5), size, size, ec="white", lw=.86, fill=False, path_effects=halo))
        if i == 0:
            scale(plane, [56/width, 1-75.5/height, 88/width, 1.9/height], ticks)
            fig.text(53/width, 1-74.55/height, "C13 brightness temperature (K)",
                     ha="right", va="center", fontsize=6.8, color=ink)
        if i >= 3:
            scale(plane, [left/width, (bottom-8.0)/height, span/width, 1.9/height], ticks)
    fig.text(95.2/width, 1-90.7/height, "Dots in d and f mark higher cells", ha="center", va="center",
             fontsize=6.7, color="#49535F")
    return fig


def target_domain(folder, drop, land_zip):
    """Show the registered cores in AGRI projection over a single observed full disk."""
    import h5py
    import numpy as np
    import shapefile
    from zipfile import ZipFile
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patheffects import withStroke
    from module1.observations import FULL_SIZE, read_band
    from module1.reference import project_grid
    from module1.viirs_clear_support import sha256

    inventory = folder.parent / "module2/march_transfer_inventory.json"
    inputs = json.loads((folder / "data/strata.json").read_bytes())["inputs"]
    training = json.loads((folder / "target_heat_fit.json").read_bytes())["sources"]
    if sha256(inventory) != inputs["march_transfer_inventory.json"]:
        raise ValueError("Unexpected FY-4B archive manifest")
    stamp = "20240325181500"
    (name, entry), = [(k, v) for k, v in json.loads(inventory.read_bytes())["files"].items()
                      if v["kind"] == "FDI_4000M" and Path(k).name.split("_")[-4] == stamp]
    path = drop / name
    if sha256(path) != entry["sha256"]:
        raise ValueError("Full-disk observation differs from inventory")
    with h5py.File(path) as hdf:
        temp = read_band(hdf, 13, np.s_[:, :]).temperature
    if temp.shape != (FULL_SIZE//2,)*2 or not np.isfinite(temp).any():
        raise ValueError("No valid full-disk C13 image")

    # Keep the coastline in the same scan projection, without political boundaries.
    sequence = json.loads((folder / "target_sequence.json").read_bytes())
    if sha256(land_zip) != sequence["inputs"]["land_sha256"]:
        raise ValueError("Unexpected Natural Earth land layer")
    with ZipFile(land_zip) as source, shapefile.Reader(shp=BytesIO(source.read("ne_10m_land.shp"))) as land:
        lines = []
        for shape in land.iterShapes():
            if shape.bbox[2] < 68 or shape.bbox[0] > 179 or shape.bbox[3] < -10:
                continue
            xy = np.array(shape.points)
            for ring in np.split(xy, shape.parts[1:]):
                if np.ptp(ring[:,0]) > .18 or np.ptp(ring[:,1]) > .18:
                    lines.extend((ring, [[np.nan, np.nan]]))
    lon, lat = np.vstack(lines).T
    coast_y, coast_x = project_grid(lon, lat, "1050")

    footprints = {}
    for cohort, expected, manifest in (("march", 312, inputs), ("season", 80, training)):
        index = folder / "data/cores" / (cohort + ".json")
        if sha256(index) != manifest[index.name]:
            raise ValueError(f"Changed sampling manifest: {cohort}")
        cases = json.loads(index.read_bytes())["cases"]
        if len(cases) != expected:
            raise ValueError("Unexpected number of analysis cores")
        for case in cases:
            core = case["core"]
            if core["height"] != 128 or core["width"] != 128:
                raise ValueError("Inconsistent sampling footprint")
            key = (case["region"], core["col"], core["row"])
            footprints.setdefault(key, set()).add(cohort)

    width, height = FIG_WIDTH_MM, 124
    fig = Figure(figsize=(width/25.4, height/25.4), facecolor="white")
    thermal = LinearSegmentedColormap.from_list("C13", ["#FFFFFF", "#C3D4DD", "#6D8C9E",
                                                         "#334F66", "#102234"]).with_extremes(bad="#06121C")
    ink = "#142A3B"
    halo = [withStroke(linewidth=1.45, foreground="#0B1722")]

    def panel(x, y, w, bounds, tag, title):
        left, right, top, bottom = bounds
        h = w*(bottom-top)/(right-left)
        ax = fig.add_axes([x/width, 1-(y+h)/height, w/width, h/height])
        crop = temp[top//2:bottom//2, left//2:right//2]
        im = ax.imshow(crop, extent=(left, right, bottom, top), cmap=thermal, vmin=210, vmax=310,
                       interpolation="none", origin="upper")
        ax.text(0, 1+3.7/h, tag, transform=ax.transAxes, va="center", fontsize=8.4, weight="bold", color=ink)
        ax.text(4.3/w, 1+3.7/h, title, transform=ax.transAxes, va="center",
                fontsize=8.0, weight="bold", color=ink)
        ax.set_axis_off()
        return ax, im

    disk, image = panel(1.5, 7.5, 104, (0, FULL_SIZE, 0, FULL_SIZE),
                        "a", "FY-4B / AGRI full disk")
    disk.text(1, 1+3.7/104, "25 Mar 2024  ·  18:15 UTC", transform=disk.transAxes, ha="right", va="center",
              fontsize=7.2, color=ink)
    colors = {"march": "#FFBC47", "season": "#53E1FF"}
    for region, tag, title, y, bounds in (
        ("north", "b", "Northern high latitudes", 7.5, (2176, 3968, 32, 608)),
        ("se_asia", "c", "Southeast Asia", 39, (1920, 3584, 1344, 3008)),
    ):
        left, right, top, bottom = bounds
        disk.add_patch(Rectangle((left, top), right-left, bottom-top, fill=False,
                                 linewidth=.85, edgecolor="white", path_effects=halo))
        disk.text(right+75, (top+bottom)/2, tag, ha="left", va="center", color="white",
                  fontsize=8, weight="bold", path_effects=halo)
        ax, _ = panel(109.5, y, 72.5, bounds, tag, title)
        ax.set_autoscale_on(False)
        ax.plot(coast_x+.5, coast_y+.5, lw=.35, color="#F0F5F7", alpha=.8)
        for (area, col, row), cohorts in footprints.items():
            if area != region:
                continue
            if not (left <= col <= right-128 and top <= row <= bottom-128):
                raise ValueError("Registered core outside the inset")
            for period, color in colors.items():
                if period in cohorts:
                    pad = 17 if period == "season" and len(cohorts) == 2 else 0
                    ax.add_patch(Rectangle((col+pad, row+pad), 128-2*pad, 128-2*pad,
                                           edgecolor=color, fill=False, linewidth=.95, path_effects=halo))
    # Color key and native-grid box size apply to both insets.
    bar = fig.colorbar(image, cax=fig.add_axes([32/width, 6.9/height, 69.5/width, 2.05/height]), orientation="horizontal",
                       ticks=range(210,311,20))
    bar.ax.tick_params(labelsize=6.8, length=1.7, width=.48, pad=1.4)
    bar.outline.set_linewidth(.35)
    fig.text(1.5/width, 7.6/height, "C13 brightness\ntemperature (K)", va="center", fontsize=7, color=ink,
             linespacing=1.08)
    labels = [Rectangle((0,0),1,1, fc="none", ec=c, lw=1.2, path_effects=halo) for c in colors.values()]
    fig.legend(labels, ["March retrospective", "April / July modelling"], ncols=2, loc="center", frameon=False,
               bbox_to_anchor=(146/width, 6.5/height), fontsize=7, handlelength=1.15, handletextpad=.55, columnspacing=1.1)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scans", type=Path)
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--product",action="store_true",help="Use product_2km.json and its native thermal tiles")
    mode.add_argument("--target-domain", metavar="DROP", type=Path,
                      help="Plot the registered full disk and sampling footprints (scans = module3 directory)")
    parser.add_argument("--land-zip", type=Path, help="Registered Natural Earth land file for the insets")
    mode.add_argument("--target-cases",action="store_true",
                      help="Use data/target_cloud_march.json (or target_heat_march.json) and its registered cores")
    mode.add_argument("--target-signal", action="store_true", help="Diagnose the first selected case from target_cloud_march.json")
    args = parser.parse_args()
    if bool(args.target_domain) != bool(args.land_zip):
        parser.error("Use --target-domain with --land-zip")
    if args.output.suffix.lower() != ".png" or args.output.exists():
        parser.error("Use a new PNG output path")
    output = BytesIO()
    manuscript = bool(args.target_domain or args.target_signal or args.target_cases)
    fonts = ["Arial", "Helvetica", "DejaVu Sans"] if manuscript else ["Microsoft YaHei", "Arial"]
    with mpl.rc_context({"font.family": "sans-serif", "font.sans-serif": fonts, "font.size": 7,
                         "svg.fonttype": "none", "pdf.fonttype": 42, "axes.unicode_minus": manuscript}):
        if args.target_domain:
            fig = target_domain(args.scans, args.target_domain, args.land_zip)
        elif args.target_signal:
            fig = target_signal(args.scans)
        elif args.target_cases:
            fig = render_target_cases(target_cases(args.scans))
        else:
            fig = product_map(args.scans) if args.product else render(*summarize(json.loads(args.scans.read_bytes())))
        fig.set_dpi(PNG_DPI)
        canvas = FigureCanvasAgg(fig)
        canvas.draw()
    # The white canvas is opaque. Dropping its alpha channel saves space without changing RGB pixels.
    raster = Image.frombuffer("RGBA", canvas.get_width_height(), canvas.buffer_rgba())
    rgb = raster.convert("RGB")
    if args.target_domain:
        rgb = rgb.quantize(colors=256, dither=Image.Dither.NONE)
    rgb.save(output, format="png", optimize=True, dpi=(PNG_DPI, PNG_DPI))
    if not args.target_domain and output.tell() > 1_000_000:
        raise ValueError("Figure exceeds the 1 MB deliverable limit")
    with args.output.open("xb") as stream:
        stream.write(output.getbuffer())


if __name__ == "__main__":
    main()
