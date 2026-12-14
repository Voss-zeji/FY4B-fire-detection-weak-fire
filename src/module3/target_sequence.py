"""Render the registered 25 March FY-4B sequence on its original 2 km grid."""

import argparse
import hashlib
import inspect
import json
from dataclasses import asdict, dataclass
from datetime import timedelta
from io import BytesIO
from pathlib import Path

import matplotlib as mpl
import matplotlib.patheffects as pe
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image

from module1 import temporal_inference
from module1.observations import (
    FULL_SIZE, Window, clm_scan_key, index_clm, index_scans, line_midpoints, nav_tile, read_clm, read_tile,
)
from module1.rule import parse_utc, timestamp_text
from module1.viirs_clear_support import sha256
from module2.fhs_replay import ArchiveView

from .product import FireGrid


@dataclass(frozen=True)
class PlotWindow:
    row: int
    col: int
    height: int
    width: int


STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": .6,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "axes.unicode_minus": False,
}
START = parse_utc("2024-03-25T18:00:00Z")
TIMES = tuple(START + timedelta(minutes=15 * index) for index in range(5))
ANCHORS = {TIMES[1]: "S-NPP", TIMES[4]: "NOAA-20"}
WINDOW = Window(1664, 2304, 128, 256)
CROP = PlotWindow(1744, 2352, 48, 48)
POINTS = {"A": (1777, 2375), "B": (1764, 2381)}
B_ZOOM = PlotWindow(POINTS["B"][0] - 4, POINTS["B"][1] - 4, 9, 9)
KINDS = ("FDI_2000M", "FDI_4000M", "CLM")
INK, MUTED, RULE, OUTLINE = "#19222B", "#515D67", "#D6DBDF", "#1C172A"
SYMBOLS = {
    "native": ("s", "#39D5FF", "Native only"),
    "proposed": ("^", "#C5F564", "Proposed only"),
    "both": ("+", "#FFFFFF", "Both"),
    "viirs": ("o", "#F6F6F6", "VIIRS weak-fire reference"),
}
TMIN, TMAX = 286, 300
THERMAL = mpl.colormaps["inferno"].with_extremes(bad="#777777")
FIG_WIDTH_MM = 183
GIF_DPI = 300
GIF_DWELL_MS = (1500, 2300, 1500, 1500, 3000)


def subset(window):
    row, col = window.row - WINDOW.row, window.col - WINDOW.col
    return np.s_[row:row+window.height, col:col+window.width]


def registered_inputs(inventory, drop):
    records = json.loads(inventory.read_bytes())["files"]
    by_time = {}
    first = (START - timedelta(days=10, hours=3, minutes=15)).strftime("%Y%m%d%H%M%S")
    last = TIMES[-1].strftime("%Y%m%d%H%M%S")
    for name, record in records.items():
        kind = record["kind"]
        if kind not in KINDS:
            continue
        stamp = Path(name).name.split("_")[-4]
        if not first <= stamp <= last:
            continue
        by_kind = by_time.setdefault(stamp, {})
        path = drop / name
        if kind in by_kind or path.stat().st_size != record["size"]:
            raise ValueError(f"Duplicate or changed registered input {name}")
        by_kind[kind] = (path, record["sha256"])
    return by_time


def frame_inputs(archive, registry, when):
    first = (when - timedelta(days=10, hours=3, minutes=15)).strftime("%Y%m%d%H%M%S")
    last = when.strftime("%Y%m%d%H%M%S")
    selected = {stamp: group for stamp, group in sorted(registry.items()) if first <= stamp <= last}
    if not all(set(selected.get((when - timedelta(minutes=lag)).strftime("%Y%m%d%H%M%S"), {})) == set(KINDS)
               for lag in (0, 15, 30, 45, 60)):
        raise ValueError(f"Incomplete 15-minute registration for {when}")
    paths = {kind: [group[kind][0] for group in selected.values() if kind in group] for kind in KINDS}
    view, cloud = ArchiveView(archive, paths), ArchiveView(archive, paths, "CLM")
    scans = {scan.start: scan for scan in index_scans(view) if scan.subpoint == "1050"}
    scan = scans[when]
    mask = index_clm(cloud)[clm_scan_key(scan)]
    sources = {kind: {"file": path.name, "sha256": digest} for kind, (path, digest) in selected[last].items()}
    return view, cloud, scan, mask, sources, len(scans) - 1


def thermal_observation(scan, mask):
    tile = read_tile(scan, WINDOW)
    excluded, _ = read_clm(mask, scan, WINDOW)
    return (tile.c07.temperature, ~excluded.repeat(2, axis=0).repeat(2, axis=1),
            line_midpoints(tile.row_start, tile.row_end))


def check_frame(frame):
    temperature, clear, native, fire = (frame[k] for k in ("temperature", "clear", "native", "fire"))
    shape = (WINDOW.height, WINDOW.width)
    if any(field.shape != shape for field in (temperature, clear, native, fire)):
        raise ValueError("Changed native sequence window")
    if (not np.isin(native, (0, 1, 255)).all() or not np.isin(fire, (0, 1, 255)).all()
            or not np.array_equal(fire != 255, native != 255)
            or np.any((fire != 255) & ~(clear & np.isfinite(temperature)))
            or frame["clock"].shape != (WINDOW.height,) or not np.isfinite(frame["clock"]).all()):
        raise ValueError("Invalid support, code or observation time in the native sequence")
    for columns in (slice(0, 128), slice(128, 256)):
        if (native[:, columns] == 1).sum() != (fire[:, columns] == 1).sum():
            raise ValueError("The sequence arms differ in per-core alert budget")


def load_cache(path):
    with np.load(path, allow_pickle=False) as data:
        frame = {key: data[key] for key in data.files if key != "receipt"}
        receipt = json.loads(data["receipt"].item())
    return frame, receipt


def read_frame(archive, registry, land, countries, engine, task, when, cache=None):
    view, cloud, scan, mask, sources, n_history = frame_inputs(archive, registry, when)
    if cache is not None and cache.exists():
        frame, receipt = load_cache(cache)
    else:
        temperature, clear, clock = thermal_observation(scan, mask)
        grid = FireGrid(WINDOW)
        receipt = temporal_inference.infer(view, cloud, scan, WINDOW, engine, land, "se_asia", countries,
                                           workload="released", task=task, grid=grid)
        detections = receipt.pop("detections")
        if {(r["row_2km"], r["col_2km"]) for r in detections} != {
                (WINDOW.row + row, WINDOW.col + col) for row, col in zip(*np.where(grid.data["fire"] == 1))}:
            raise ValueError("The sequence table and raster differ")
        frame = dict(temperature=temperature, clear=clear, clock=clock,
                     native=grid.data["native_fire"], fire=grid.data["fire"])
        receipt.update(input_files=sources, available_registered_history_scans=n_history)
    check_frame(frame)
    if (receipt["scan_utc"] != when.isoformat() or receipt["input_files"] != sources
            or receipt["lock"] != engine[-1] or len(receipt["tiles"]) != 2
            or any(t["status"] != "ok" or t["support"]["night"]["name"] != "module3_" + task.mode
                   for t in receipt["tiles"])):
        raise ValueError(f"Unexpected scan receipt for {when}")
    if any(t["support"]["night"].get("target_lock") != task.lock for t in receipt["tiles"]
           if t["support"]["night"]["eligible"]):
        raise ValueError(f"Unregistered detector at {when}")
    if cache is not None and not cache.exists():
        payload = BytesIO()
        np.savez_compressed(payload, **frame, receipt=json.dumps(receipt, ensure_ascii=False))
        with cache.open("xb") as stream:
            stream.write(payload.getbuffer())
    return dict(frame, when=when, receipt=receipt, cache=cache)


def point_trace(frame, navigation=None):
    trace = {}
    for name, (row, col) in POINTS.items():
        y, x = row - WINDOW.row, col - WINDOW.col
        plane = frame["temperature"]
        value = float(plane[y, x])
        delta = value - float(np.nanmedian(plane[y-2:y+3, x-2:x+3]))
        if not np.isfinite((value, delta)).all():
            raise ValueError(f"Missing C07 observation at point {name}")
        coords = {}
        if navigation is not None:
            coords = dict(zip(("latitude", "longitude"), map(float, navigation[y, x]), strict=True))
        trace[name] = dict(row=row, col=col, **coords, c07_kelvin=value,
                           local_contrast_kelvin=delta, clear=bool(frame["clear"][y, x]),
                           native_alert=int(frame["native"][y, x]), study_alert=int(frame["fire"][y, x]),
                           line_utc=timestamp_text(float(frame["clock"][y])))
    return trace


def read_references(path, frames):
    # Keep orbit-derived labels entirely out of the prediction path.
    panels = json.loads(path.read_bytes())["panels"]
    for frame in frames:
        when = frame["when"]
        sensor = ANCHORS.get(when)
        frame["references"] = [] if sensor else None
        if sensor is None:
            continue
        for code, record in panels[f"{sensor}_night"][when.isoformat()].items():
            row, col = divmod(int(code), FULL_SIZE)
            frp = record["frp_mw"]
            if (frp is not None and 0 < frp < 10 and CROP.row <= row < CROP.row + CROP.height
                    and CROP.col <= col < CROP.col + CROP.width):
                y, x = row - WINDOW.row, col - WINDOW.col
                line = float(frame["clock"][y])
                frame["references"].append(dict(row=row, col=col, frp_mw=frp, offset_s=record["offset_s"],
                                                line_utc=timestamp_text(line),
                                                reference_minute_mid_utc=timestamp_text(round(line-record["offset_s"])),
                                                native_alert=int(frame["native"][y, x]),
                                                study_alert=int(frame["fire"][y, x])))


def check_replay_anchors(frames, replay, arm):
    matches = {}
    for frame in frames:
        when = frame["when"]
        if when not in ANCHORS:
            continue
        methods = replay[f"{ANCHORS[when]}_night"]["released"][when.isoformat()]["methods"]
        matches[when.isoformat()] = {}
        for key, method in (("native", "native"), ("fire", arm)):
            cells = (divmod(int(cell), FULL_SIZE) for cell in methods[method]["alarms"])
            expected = {(row, col) for row, col in cells
                        if WINDOW.row <= row < WINDOW.row + WINDOW.height
                        and WINDOW.col <= col < WINDOW.col + WINDOW.width}
            y, x = np.where(frame[key] == 1)
            actual = set(zip(y + WINDOW.row, x + WINDOW.col, strict=True))
            if actual != expected:
                raise ValueError(f"Prediction differs from March replay at {when} for {method}: "
                                 f"{len(actual-expected)} excess, {len(expected-actual)} missing cells")
            matches[when.isoformat()][key] = dict(arm=method, matched_alert_cells=len(actual))
    if len(matches) != len(ANCHORS):
        raise ValueError("Missing polar replay anchor")
    return matches


def span(window):
    return (window.col-.5, window.col+window.width-.5, window.row+window.height-.5, window.row-.5)


def axes_mm(fig, left, top, width, height):
    w, h = (val * 25.4 for val in fig.get_size_inches())
    return fig.add_axes([left/w, 1-(top+height)/h, width/w, height/h])


def label(fig, x, y, value, size=7.4, color=INK, *, bold=False, align="left"):
    w, h = (val * 25.4 for val in fig.get_size_inches())
    fig.text(x/w, 1-y/h, value, ha=align, va="center", fontsize=size, color=color,
             weight="bold" if bold else "normal")


def image(ax, data, window):
    plane = ax.imshow(data[subset(window)], cmap=THERMAL, norm=mpl.colors.Normalize(TMIN, TMAX, clip=True),
                      interpolation="nearest", extent=span(window), origin="upper")
    ax.set_axis_off()
    return plane


def marks(kind, size, **kwargs):
    marker, color, _ = SYMBOLS[kind]
    filled = kind in ("native", "proposed")
    return dict(marker=marker, markersize=size, ls="none",
                markerfacecolor=color if filled else "none",
                markeredgecolor=OUTLINE if filled else color,
                markeredgewidth=.55 if filled or kind == "viirs" else .83,
                path_effects=[] if filled else [pe.withStroke(linewidth=1.4, foreground=OUTLINE)],
                **kwargs)


def alert_masks(frame, window):
    native, proposed = (frame[key][subset(window)] == 1 for key in ("native", "fire"))
    return dict(native=native & ~proposed, proposed=proposed & ~native, both=native & proposed)


def alert_totals(frame):
    return {kind: int(mask.sum()) for kind, mask in alert_masks(frame, CROP).items()}


def tile_plot(ax, frame, window, alerts=(), *, size=4.3, references=False):
    plane = image(ax, frame["temperature"], window)
    if references:
        refs = [(r["col"], r["row"]) for r in frame["references"]
                if window.row <= r["row"] < window.row + window.height
                and window.col <= r["col"] < window.col + window.width]
        if refs:
            x, y = zip(*refs)
            ax.plot(x, y, **marks("viirs", size, clip_on=False, zorder=3))
    masks = alert_masks(frame, window)
    for kind in alerts:
        y, x = np.where(masks[kind])
        ax.plot(x + window.col, y + window.row,
                **marks(kind, size * (.63 if kind == "both" else 1), clip_on=False,
                        zorder=4.1 if kind == "both" else 4))
    return plane


def window_box(ax, window, *, linestyle="--", lw=.62):
    ax.add_patch(Rectangle((window.col-.5, window.row-.5), window.width, window.height,
                           ec="white", lw=lw, ls=linestyle, fill=False, zorder=5,
                           path_effects=[pe.withStroke(linewidth=1.2, foreground=OUTLINE)]))


def point_cells(ax, names, *, zoom_box=False):
    if zoom_box:
        window_box(ax, B_ZOOM)
    for name in names:
        row, col = POINTS[name]
        offset = (-12, -8) if name == "A" else (13, 9)
        ax.annotate(name, (col, row), xytext=offset, textcoords="offset points",
                    color="white", ha="center", va="center", size=7.4, weight="bold",
                    bbox=dict(boxstyle="square,pad=.13", fc=OUTLINE, ec="none", alpha=.91),
                    arrowprops=dict(arrowstyle="-", color="white", linewidth=.62,
                                    shrinkA=.6, shrinkB=2.4), zorder=6)


def zoom_tile(ax, frame, alerts=(), *, size=7.1):
    tile_plot(ax, frame, B_ZOOM, alerts, size=size)
    window_box(ax, PlotWindow(*POINTS["B"], 1, 1), linestyle="-", lw=.85)


def panel_heading(fig, x, y, letter, title, *, size=7.6):
    label(fig, x, y, letter, 8.6, bold=True)
    label(fig, x + 4.8, y, title, size, bold=True)


def alert_counts(fig, frame, left, top, width, kinds=("native", "proposed", "both")):
    counts = alert_totals(frame)
    ax = axes_mm(fig, left, top-1.6, width, 3.2)
    ax.set_axis_off()
    for index, kind in enumerate(kinds):
        x = (index + .12) / len(kinds)
        ax.plot(x, .5, transform=ax.transAxes, **marks(kind, 5.7, clip_on=False))
        ax.text(x + .079, .5, str(counts[kind]), transform=ax.transAxes, va="center", size=7.4, color=INK)


def footer(fig, plane, y, *, bar_left=148, legend_size=7.5):
    w, h = (v * 25.4 for v in fig.get_size_inches())
    handles = [Line2D([], [], label=SYMBOLS[kind][2], **marks(kind, 6)) for kind in SYMBOLS]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(11/w, 1-(y+1.0)/h), ncols=4,
               frameon=False, fontsize=legend_size, labelcolor=INK, borderaxespad=0, handlelength=.85,
               handletextpad=.42, columnspacing=1.1)
    cax = axes_mm(fig, bar_left, y, w-bar_left-3.8, 2.15)
    bar = fig.colorbar(plane, cax=cax, orientation="horizontal", ticks=[286, 293, 300])
    bar.outline.set_linewidth(.45)
    cax.tick_params(length=1.8, width=.45, pad=1.4, labelsize=6.8, colors=INK)
    label(fig, bar_left-2.3, y+1.0, "C07 brightness\ntemperature (K)", 6.7, align="right")


def trace_plot(fig, frames):
    ax = axes_mm(fig, 108.8, 104, 70.4, 34)
    for index, frame in enumerate(frames):
        if sensor := ANCHORS.get(frame["when"]):
            ax.axvline(index, color="#777B82", lw=.62, ls="--", zorder=1)
            ax.text(index, .99, sensor, transform=ax.get_xaxis_transform(), ha="center", va="top",
                    size=6.7, color=INK, bbox=dict(fc="white", ec="none", pad=1.1), zorder=4)
    for name, color, marker in (("A", "#006D85", "o"), ("B", "#873C78", "s")):
        values = [frame["trace"][name]["local_contrast_kelvin"] for frame in frames]
        ax.plot(range(len(frames)), values, color=color, marker=marker, lw=1.08, ms=3.8, zorder=3)
        ax.text(4.16, values[-1], name, color=color, size=8, weight="bold", va="center")
    ax.set(xlim=(-.27, 4.65), ylim=(0, 6.1), xticks=range(len(frames)),
           xticklabels=[f"{frame['when']:%H:%M}" for frame in frames], yticks=range(6),
           xlabel="Nominal scan time (UTC)")
    ax.set_ylabel("Local C07 contrast (K)", color=INK, labelpad=2)
    ax.tick_params(labelsize=7, length=2, width=.5, pad=1.5, colors=INK)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=RULE, lw=.48)


def static_figure(frames):
    fig = Figure(figsize=(FIG_WIDTH_MM/25.4, 157/25.4), facecolor="white")
    lefts = [11 + 34.35 * index for index in range(len(frames))]
    width = 30.8
    for index, (left, frame) in enumerate(zip(lefts, frames, strict=True)):
        panel_heading(fig, left, 5, chr(97+index), f"{frame['when']:%H:%M} UTC")
        ax = axes_mm(fig, left, 8.3, width, width)
        plane = tile_plot(ax, frame, CROP, ("both", "native", "proposed"))
        point_cells(ax, ("A", "B"), zoom_box=True)
        if index == 0:
            ax.set_axis_on()
            ax.set(xticks=[2360, 2375, 2390], yticks=[1750, 1765, 1780])
            ax.tick_params(labelsize=6.2, length=1.6, width=.45, pad=1.0, colors=INK)
            ax.set_xlabel("Native column", fontsize=6.2, labelpad=1.5, color=INK)
            ax.set_ylabel("Native row", fontsize=6.2, labelpad=1.1, color=INK)
            for spine in ax.spines.values():
                spine.set_visible(False)
        alert_counts(fig, frame, left+1.4, 50, width)
    label(fig, lefts[1], 44.7, "Alert cells in each 48 × 48 view", 6.8, MUTED)
    panel_heading(fig, 11, 57.3, "f", "Point B at native-cell scale")
    for left, frame in zip(lefts, frames, strict=True):
        zoom_tile(axes_mm(fig, left, 60.9, width, width), frame, ("both", "native", "proposed"))

    for letter, frame, left in zip("gh", (f for f in frames if f["when"] in ANCHORS), (11, 54.3), strict=True):
        sensor = ANCHORS[frame["when"]]
        panel_heading(fig, left, 97.4, letter, f"{frame['when']:%H:%M}  {sensor}", size=7.4)
        ax = axes_mm(fig, left, 100.5, 38.5, 38.5)
        tile_plot(ax, frame, CROP, size=2.75, references=True)
        point_cells(ax, ("A", "B"))
    panel_heading(fig, 101.8, 97.4, "i", "Local C07 contrast at A and B")
    trace_plot(fig, frames)
    footer(fig, plane, 149.8)
    return fig


def animated_figure(frame, index):
    fig = Figure(figsize=(FIG_WIDTH_MM/25.4, 110/25.4), facecolor="white")
    label(fig, 8.1, 6.7, f"{frame['when']:%H:%M} UTC", 12.8, bold=True)
    for i, when in enumerate(TIMES):
        label(fig, 60 + 13.8*i, 6.7, f"{when:%H:%M}", 7.4, INK if i == index else MUTED,
              bold=i == index, align="center")
    label(fig, 177.6, 6.7, "FY-4B  /  25 March 2024", 8.1, MUTED, align="right")

    plates = (("Native", ("both", "native")), ("Proposed", ("both", "proposed")),
              ("Method differences", ("native", "proposed")), ("VIIRS reference", ()))
    sensor = ANCHORS.get(frame["when"])
    for i, (title, kinds) in enumerate(plates):
        left = 8.1 + i*43
        if i == 3 and sensor:
            title = f"VIIRS ({sensor})"
        label(fig, left, 14.2, title, 8.9, bold=True)
        ax = axes_mm(fig, left, 17.7, 40.5, 40.5)
        if i == 3 and sensor is None:
            ax.set_facecolor("#F3F4F5")
            ax.set(xticks=[], yticks=[])
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.text(.5, .5, "No matched\nVIIRS overpass", transform=ax.transAxes,
                    ha="center", va="center", fontsize=8, color=MUTED, linespacing=1.55)
        else:
            plane = tile_plot(ax, frame, CROP, kinds, size=3.3 if i == 3 else 4.9, references=i == 3)
            point_cells(ax, ("A", "B"), zoom_box=i != 3)
        if i != 3:
            alert_counts(fig, frame, left+2.3, 62.2, 37.7, kinds)
        elif sensor:
            label(fig, left, 62.2, f'{len(frame["references"])} cells  ·  0 < FRP < 10 MW', 7.1, MUTED)

    label(fig, 8.1, 69.1, "Point B at native-cell scale", 8.2, bold=True)
    for i, (_, kinds) in enumerate(plates[:3]):
        zoom_tile(axes_mm(fig, 14.4+i*43, 72.4, 27.9, 27.9), frame, kinds, size=6.6)
    label(fig, 137.1, 69.1, "48 × 48 view in inference window", 8.0, bold=True)
    locator = axes_mm(fig, 137.1, 72.4, 40.5, 20.25)
    image(locator, frame["temperature"], WINDOW)
    window_box(locator, CROP, linestyle="-")
    if sensor:
        powers = {(r["row"], r["col"]): r["frp_mw"] for r in frame["references"]}
        detail = "   ".join(f"{name}  {powers[cell]:.2f} MW" for name, cell in POINTS.items() if cell in powers)
        label(fig, 137.1, 97, detail, 8, MUTED)
    footer(fig, plane, 104.1, bar_left=148, legend_size=8)
    return fig


def raster(fig, dpi):
    fig.set_dpi(dpi)
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    return Image.frombuffer("RGBA", canvas.get_width_height(), canvas.buffer_rgba()).convert("RGB")


def png_output(frames):
    png = BytesIO()
    with mpl.rc_context(STYLE):
        still = raster(static_figure(frames), dpi=600)
        still.save(png, format="PNG", optimize=True, dpi=(600, 600))
    payload = png.getvalue()
    return payload, dict(png_pixels=still.size, png_dpi=600, png_bytes=len(payload),
                         png_sha256=hashlib.sha256(payload).hexdigest(),
                         png_colormap=THERMAL.name, png_source_sha256=sha256(Path(__file__)))


def gif_palette():
    # Use the same palette in every frame so C07 and the markers retain their colours.
    thermal = [mpl.colors.to_hex(THERMAL(i)) for i in np.linspace(0, 1, 160)]
    grays = [f"#{v:02x}{v:02x}{v:02x}" for v in range(0, 244, 3)]
    colors = [INK, MUTED, RULE, OUTLINE, "#F3F4F5", "#777777", *(s[1] for s in SYMBOLS.values())]
    palette = Image.new("P", (1, 1))
    palette.putpalette([int(color[i:i+2], 16) for color in (*colors, *thermal, *grays) for i in (1, 3, 5)])
    return palette


def figure_outputs(frames):
    png, stats = png_output(frames)
    gif = BytesIO()
    palette = gif_palette()
    with mpl.rc_context(STYLE):
        movement = [raster(animated_figure(frame, i), GIF_DPI).quantize(palette=palette, dither=Image.Dither.NONE)
                    for i, frame in enumerate(frames)]
    movement[0].save(gif, format="GIF", save_all=True, append_images=movement[1:], duration=GIF_DWELL_MS,
                     disposal=2, optimize=False, loop=0)
    with Image.open(gif) as animation:
        if animation.n_frames != len(TIMES):
            raise ValueError("Expected five separate original-scan animation frames")
        for index, duration in enumerate(GIF_DWELL_MS):
            animation.seek(index)
            if animation.info["duration"] != duration:
                raise ValueError("Animation dwell time differs from the registered figure")
        stats.update(gif_pixels=animation.size, gif_bytes=gif.getbuffer().nbytes,
                     gif_frames=animation.n_frames, gif_duration_ms=GIF_DWELL_MS)
    payload = gif.getvalue()
    stats.update(gif_sha256=hashlib.sha256(payload).hexdigest(), gif_colormap=THERMAL.name,
                 gif_source_sha256=stats["png_source_sha256"], point_b_zoom=asdict(B_ZOOM),
                 alert_counts_window=asdict(CROP),
                 alert_counts_by_scan={frame["when"].isoformat(): alert_totals(frame) for frame in frames})
    return png, payload, stats


def cached_frames(root, folder, summary):
    """Recover the recorded observation rasters and verify the plotted values."""
    from . import target_study

    strata = folder / "data/strata.json"
    replay = target_study.cache(root, "cloud", "march")
    if (summary["inference_window"] != asdict(WINDOW) or summary["plot_window"] != asdict(CROP)
            or summary["kelvin_display"] != [TMIN, TMAX] or sha256(strata) != summary["strata_sha256"]
            or sha256(replay) != summary["march_replay_sha256"]):
        raise ValueError("Changed sequence windows, display scale, or reference inputs")
    frames = []
    for when, record in zip(TIMES, summary["frames"], strict=True):
        cache = folder / record["cache"]["file"]
        if sha256(cache) != record["cache"]["sha256"]:
            raise ValueError(f"Changed sequence cache: {cache}")
        frame, receipt = load_cache(cache)
        check_frame(frame)
        if (record["scan_utc"] != when.isoformat() or receipt["scan_utc"] != record["scan_utc"]
                or receipt != record["inference"] or record["sensor"] != ANCHORS.get(when)):
            raise ValueError(f"Changed sequence receipt at {when}")
        trace = point_trace(frame)
        if any(any(record["points"][name][key] != value for key, value in sample.items())
               for name, sample in trace.items()):
            raise ValueError(f"Changed sequence point observations at {when}")
        frames.append(dict(frame, when=when, trace=trace))
    read_references(strata, frames)
    if any(frame["references"] != record["references"]
           for frame, record in zip(frames, summary["frames"], strict=True)):
        raise ValueError("Changed VIIRS reference observations")
    matches = check_replay_anchors(frames, json.loads(replay.read_bytes())["panels"], summary["night_arm"])
    if matches != summary["anchor_replay_matches"]:
        raise ValueError("Changed alert matches at the two VIIRS anchors")
    return frames


def prepare(args):
    from torch import set_num_threads

    from .target_cloud import Detector

    set_num_threads(1)
    folder = args.root.parent / "module3"
    inventory = args.root.parent / "module2/march_transfer_inventory.json"
    engine = temporal_inference.load(args.root, "shortlist")
    task = Detector(args.root, args.mode)
    if task.stage != "cloud":
        raise ValueError("The continuous presentation requires a registered round-two mode")
    inputs = dict(inventory_sha256=sha256(inventory), land_sha256=sha256(args.land_zip),
                  countries_sha256=sha256(args.countries), native_lock_sha256=engine[-1],
                  strategy_lock_sha256=task.lock, strategy_source_sha256=sha256(Path(inspect.getfile(type(task)))),
                  inference_sha256=sha256(Path(temporal_inference.__file__)),
                  archive=str(args.archive.resolve()), drop=str(args.drop.resolve()), mode=args.mode)
    key = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()[:16]
    registry = registered_inputs(inventory, args.drop)
    frames = []
    for when in TIMES:
        cache = folder / f"data/target_time_{when:%Y%m%dT%H%M}_{key}.npz"
        frame = read_frame(args.archive, registry, args.land_zip, args.countries, engine, task, when, cache)
        frames.append(frame)
        print(f"{when:%Y-%m-%d %H:%M} UTC   {frame['receipt']['alerts']} alerts", flush=True)
    return frames, registry, task, inputs


def assemble(args):
    from . import target_cloud, target_study

    folder = args.root.parent / "module3"
    strata = folder / "data/strata.json"
    frames, registry, task, inputs = prepare(args)
    _, _, scan, _, _, _ = frame_inputs(args.archive, registry, TIMES[0])
    nav_path, navigation = nav_tile(args.archive, scan, WINDOW, 1)
    replay = target_cloud.load(args.root, "march")
    replay_matches = check_replay_anchors(frames, replay, task.routes["night"])
    read_references(strata, frames)
    for frame in frames:
        frame["trace"] = point_trace(frame, navigation)
    png, gif, artifacts = figure_outputs(frames)
    summary = dict(mode=args.mode, night_arm=task.routes["night"], inputs=inputs, strata_sha256=sha256(strata),
                   navigation=nav_path.name, input_sha256_origin="registered inventory",
                   source_sha256=sha256(Path(__file__)), retrospective=True,
                   march_replay_sha256=sha256(target_study.cache(args.root, "cloud", "march")),
                   anchor_replay_matches=replay_matches,
                   inference_window=asdict(WINDOW), plot_window=asdict(CROP), kelvin_display=[TMIN, TMAX],
                   local_contrast="C07 minus median in its native 5 × 5 neighbourhood",
                   reference_scope="FRP strictly between 0 and 10 MW matched by platform, acquisition minute and AGRI cell. "
                                   "Null means no matching polar reference for the display frame.",
                   artifacts=artifacts, frames=[])
    for frame in frames:
        temperature = frame["temperature"]
        cache = frame["cache"]
        summary["frames"].append(dict(
            scan_utc=frame["when"].isoformat(), sensor=ANCHORS.get(frame["when"]),
            cache=dict(file=cache.relative_to(folder).as_posix(), sha256=sha256(cache)),
            valid_c07=int(np.isfinite(temperature).sum()), strict_clear=int(frame["clear"].sum()),
            c07_range_kelvin=[float(np.nanmin(temperature)), float(np.nanmax(temperature))],
            references=frame["references"], points=frame["trace"], inference=frame["receipt"]))
    return png, gif, summary


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("results/module1"))
    for key in ("archive", "drop", "land-zip", "countries"):
        cli.add_argument("--"+key, type=Path)
    redraw = cli.add_mutually_exclusive_group()
    redraw.add_argument("--redraw-png", type=Path, metavar="OUTPUT",
                        help="draw only a new PNG from verified observation caches")
    redraw.add_argument("--redraw-sequence", type=Path, metavar="OUTPUT_STEM",
                        help="draw new PNG and GIF files with a refreshed JSON receipt from verified caches")
    cli.add_argument("--mode", default="selected")
    args = cli.parse_args()
    folder = args.root.parent / "module3"
    if args.redraw_png is not None:
        if args.redraw_png.suffix.lower() != ".png" or args.redraw_png.exists():
            cli.error("--redraw-png requires a new .png file")
        summary = json.loads((folder / "target_sequence.json").read_bytes())
        png, stats = png_output(cached_frames(args.root, folder, summary))
        with args.redraw_png.open("xb") as stream:
            stream.write(png)
        print(json.dumps(stats))
        return

    stem = args.redraw_sequence or folder / "target_sequence"
    figures = [stem.parent / f"{stem.name}.{ext}" for ext in ("png", "gif", "json")]
    if any(path.exists() for path in figures):
        cli.error("The sequence deliverables already exist")
    newline = "\n"
    if args.redraw_sequence is not None:
        receipt = (folder / "target_sequence.json").read_bytes()
        if b"\r\n" in receipt:
            newline = "\r\n"
        summary = json.loads(receipt)
        png, gif, summary["artifacts"] = figure_outputs(cached_frames(args.root, folder, summary))
    else:
        for key in ("archive", "drop", "land_zip", "countries"):
            if getattr(args, key) is None:
                cli.error(f"missing --{key.replace('_', '-')} (required when rebuilding from the archive)")
        png, gif, summary = assemble(args)
    receipt = (json.dumps(summary, ensure_ascii=False, indent=2) + "\n").replace("\n", newline).encode()
    for path, payload in zip(figures, (png, gif, receipt), strict=True):
        with path.open("xb") as stream:
            stream.write(payload)
    print(json.dumps(summary["artifacts"]))


if __name__ == "__main__":
    main()
