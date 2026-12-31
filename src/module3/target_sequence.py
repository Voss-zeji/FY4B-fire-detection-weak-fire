"""Render the registered 25 March FY-4B sequence on its original 2 km grid."""

import argparse
import hashlib
import inspect
import json
from dataclasses import asdict
from datetime import timedelta
from io import BytesIO
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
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


STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "Arial", "Helvetica", "Liberation Sans"],
    "font.size": 8,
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
CROP = Window(1744, 2352, 48, 48)
POINTS = {"A": (1777, 2375), "B": (1764, 2381)}
KINDS = ("FDI_2000M", "FDI_4000M", "CLM")
INK, MUTED, RULE = "#162B39", "#4D6169", "#C8D2D7"
COMMON, NATIVE, STUDY, REFERENCE = "#F5F5F0", "#56CAE9", "#EC89C3", "#FFC261"
THERMAL = mpl.colormaps["gray"].resampled(64).with_extremes(bad="#3F4B53")
TMIN, TMAX = 286, 300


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


def read_frame(archive, registry, land, countries, engine, task, when, cache=None):
    view, cloud, scan, mask, sources, n_history = frame_inputs(archive, registry, when)
    if cache is not None and cache.exists():
        with np.load(cache, allow_pickle=False) as data:
            frame = {key: data[key] for key in data.files if key != "receipt"}
            receipt = json.loads(data["receipt"].item())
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


def point_trace(frame, navigation):
    trace = {}
    for name, (row, col) in POINTS.items():
        y, x = row - WINDOW.row, col - WINDOW.col
        plane = frame["temperature"]
        value = float(plane[y, x])
        delta = value - float(np.nanmedian(plane[y-2:y+3, x-2:x+3]))
        if not np.isfinite((value, delta)).all():
            raise ValueError(f"Missing C07 observation at point {name}")
        lat, lon = map(float, navigation[y, x])
        trace[name] = dict(row=row, col=col, latitude=lat, longitude=lon, c07_kelvin=value,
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


def tile_plot(ax, frame, symbol_scale=1):
    plane = image(ax, frame["temperature"], CROP)
    native, study = (frame[key][subset(CROP)] == 1 for key in ("native", "fire"))
    for mask, marker, color in ((native & study, "+", COMMON), (native & ~study, "D", NATIVE),
                                (study & ~native, "^", STUDY)):
        y, x = np.where(mask)
        kwargs = {"color": color} if marker == "+" else {"edgecolor": color, "facecolor": "none"}
        ax.scatter(x+CROP.col, y+CROP.row, marker=marker, s=3.5*symbol_scale**2, lw=.56*symbol_scale,
                   zorder=3, **kwargs)
    if frame["references"]:
        ax.scatter([r["col"] for r in frame["references"]], [r["row"] for r in frame["references"]],
                   marker="o", s=3.8*symbol_scale**2, lw=.38*symbol_scale, facecolor="none",
                   edgecolor=REFERENCE, alpha=.9, zorder=2)
    for name, (r, c) in POINTS.items():
        direction = -1 if name == "A" else 1
        ax.annotate(name, (c, r), xytext=(8*direction*symbol_scale, -6*symbol_scale),
                    textcoords="offset points", color="white", ha="center", va="center",
                    size=4.9*symbol_scale, weight="bold",
                    bbox=dict(boxstyle="round,pad=.13", fc=INK, ec="none", alpha=.9),
                    arrowprops=dict(arrowstyle="-", color="white", linewidth=.38,
                                    shrinkA=.5, shrinkB=1.7), zorder=4)
    return plane


def locator(ax, frame):
    image(ax, frame["temperature"], WINDOW)
    ax.add_patch(Rectangle((CROP.col-.5, CROP.row-.5), CROP.width, CROP.height,
                           ec=REFERENCE, lw=.9, fill=False))
    ax.annotate("N", xy=(WINDOW.col+241, WINDOW.row+11), xytext=(WINDOW.col+241, WINDOW.row+33),
                color="white", size=6.1, weight="bold", ha="center", va="top",
                arrowprops=dict(arrowstyle="-|>", color="white", lw=.6, shrinkA=0, shrinkB=2))


def legend(fig, left, top, width):
    items = (("+", COMMON, "共同告警"), ("D", NATIVE, "仅原生"), ("^", STUDY, "仅研究方法"),
             ("o", REFERENCE, "VIIRS 弱火参考"))
    ax = axes_mm(fig, left, top, width, 6.4)
    ax.set_facecolor(INK)
    ax.set(xticks=[], yticks=[], xlim=(0, 1), ylim=(0, 1))
    for spine in ax.spines.values():
        spine.set_visible(False)
    for index, (marker, color, text) in enumerate(items):
        x = .038 + index*.235
        ax.plot(x, .5, marker=marker, markersize=4.1, color=color, mfc="none", mew=.8)
        ax.text(x + .04, .5, text, color="white", size=6.65, va="center")


def thermal_bar(fig, plane, left, top, width):
    cax = axes_mm(fig, left, top, width, 1.9)
    bar = fig.colorbar(plane, cax=cax, orientation="horizontal", ticks=[286, 293, 300])
    bar.outline.set_visible(False)
    cax.tick_params(length=1.8, width=.45, pad=1, labelsize=5.7, colors=MUTED)
    label(fig, left+width/2, top+7.2, "C07 亮温（K）", 6.0, MUTED, align="center")


def anchor_text(frame):
    sensor = ANCHORS.get(frame["when"])
    if sensor is None:
        return "无配对极轨参考", ""
    powers = {(ref["row"], ref["col"]): ref["frp_mw"] for ref in frame["references"]}
    detail = " · ".join(f"{name} {powers[cell]:.2f} MW" for name, cell in POINTS.items() if cell in powers)
    return sensor, detail


def static_figure(frames):
    fig = Figure(figsize=(183/25.4, 96/25.4), facecolor="white")
    label(fig, 6, 6.5, "同一观测窗内的夜间弱火", 11, bold=True)
    label(fig, 177, 6.5, "2024-03-25    东南亚", 7.6, MUTED, align="right")
    label(fig, 6, 12.8, "FY-4B AGRI 原生 2 km     每 15 分钟一景     两种方法每个核心告警数相同", 7.15, MUTED)
    for index, frame in enumerate(frames):
        left = 6 + 34.8*index
        label(fig, left, 20.6, f"{frame['when']:%H:%M} UTC", 8, bold=True)
        plane = tile_plot(axes_mm(fig, left, 24.2, 31.8, 31.8), frame)
        sensor, details = anchor_text(frame)
        label(fig, left, 58.4, sensor, 5.95, MUTED)
        label(fig, left, 61.0, details, 5.95, MUTED)
    legend(fig, 6, 63.7, 115)
    thermal_bar(fig, plane, 140, 64.5, 37)
    loc = axes_mm(fig, 6, 75, 32, 16)
    locator(loc, frames[-1])
    label(fig, 41, 78.4, "两核心推理范围", 6.6, bold=True)
    sample = frames[-1]["trace"]["A"]
    label(fig, 41, 84.2, f"A   {sample['latitude']:.2f}°N   {sample['longitude']:.2f}°E", 6.4, MUTED)
    label(fig, 41, 90, "功率仅标注有配对 VIIRS 的时次。", 6.4, MUTED)
    ax = axes_mm(fig, 104, 76.4, 68, 14.7)
    for name, color, marker in (("A", "#146E89", "o"), ("B", "#9F4688", "s")):
        values = [frame["trace"][name]["local_contrast_kelvin"] for frame in frames]
        ax.plot(range(len(TIMES)), values, color=color, marker=marker, lw=.85, ms=2.7)
        ax.text(4.10, values[-1], name, color=color, size=6.15, weight="bold", va="center")
    ax.set(xlim=(-.18, 4.30), xticks=range(len(TIMES)), xticklabels=[f"{t:%H:%M}" for t in TIMES], yticks=[0, 2, 4])
    ax.tick_params(labelsize=5.4, length=1.65, width=.45, pad=1.3, colors=MUTED)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=RULE, lw=.4)
    label(fig, 104, 73.4, "C07 亮温相对 5×5 邻域中位数（K）", 6.5, bold=True)
    return fig


def animated_figure(frame, index):
    fig = Figure(figsize=(118/25.4, 83/25.4), facecolor="white")
    label(fig, 5, 5.5, "夜间弱火连续观测", 10, bold=True)
    label(fig, 113, 5.5, "FY-4B  ·  2024-03-25", 7.6, MUTED, align="right")
    label(fig, 5, 11.6, f"{frame['when']:%H:%M} UTC", 9.5, bold=True)
    plane = tile_plot(axes_mm(fig, 5, 16, 53, 53), frame, symbol_scale=1.25)
    label(fig, 63, 18, "两核心推理范围", 8, bold=True)
    locator(axes_mm(fig, 63, 22, 46, 23), frame)
    thermal_bar(fig, plane, 66, 48.6, 40)
    sensor, details = anchor_text(frame)
    label(fig, 63, 58.8, sensor, 7.25, bold=True)
    label(fig, 63, 62.8, details, 7.0)
    label(fig, 63, 67.0, "弱火参考范围  0 < FRP < 10 MW", 6.4, MUTED)
    for i, when in enumerate(TIMES):
        label(fig, 15 + 21.7*i, 72.5, f"{when:%H:%M}", 7.0, INK if i == index else MUTED,
              bold=i == index, align="center")
    legend(fig, 5, 75.7, 108)
    return fig


def raster(fig, dpi):
    fig.set_dpi(dpi)
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    return Image.frombuffer("RGBA", canvas.get_width_height(), canvas.buffer_rgba()).convert("RGB")


def figure_outputs(frames):
    png, gif = BytesIO(), BytesIO()
    with mpl.rc_context(STYLE):
        still = raster(static_figure(frames), 600)
        still.save(png, format="PNG", optimize=True, dpi=(600, 600))
        movement = [raster(animated_figure(frame, i), 150).quantize(colors=128, dither=Image.Dither.NONE)
                    for i, frame in enumerate(frames)]
    times_ms = [850, 1200, 850, 850, 1400]
    movement[0].save(gif, format="GIF", save_all=True, append_images=movement[1:], duration=times_ms,
                     disposal=2, optimize=True, loop=0)
    with Image.open(gif) as animation:
        if animation.n_frames != len(TIMES):
            raise ValueError("Expected five separate original-scan animation frames")
        for index, duration in enumerate(times_ms):
            animation.seek(index)
            if animation.info["duration"] != duration:
                raise ValueError("Animation dwell time differs from the registered figure")
        stats = dict(png_pixels=still.size, png_dpi=600, png_bytes=png.getbuffer().nbytes,
                     gif_pixels=animation.size, gif_bytes=gif.getbuffer().nbytes,
                     gif_frames=animation.n_frames, gif_duration_ms=times_ms)
    return png.getvalue(), gif.getvalue(), stats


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
    artifacts.update(png_sha256=hashlib.sha256(png).hexdigest(), gif_sha256=hashlib.sha256(gif).hexdigest())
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
        cli.add_argument("--"+key, type=Path, required=True)
    cli.add_argument("--mode", default="selected")
    args = cli.parse_args()
    folder = args.root.parent / "module3"
    figures = [folder / f"target_sequence.{ext}" for ext in ("png", "gif", "json")]
    if any(path.exists() for path in figures):
        cli.error("The sequence deliverables already exist")
    png, gif, summary = assemble(args)
    for path, payload in zip(figures, (png, gif, (json.dumps(summary, ensure_ascii=False, indent=2)+"\n").encode()),
                             strict=True):
        with path.open("xb") as stream:
            stream.write(payload)
    print(json.dumps(summary["artifacts"]))


if __name__ == "__main__":
    main()
