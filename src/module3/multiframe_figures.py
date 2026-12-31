"""Render the Stage 5d publication figures (600 DPI Helvetica PNG, < 1 MB each)."""

import csv
from io import BytesIO
from math import isfinite
from pathlib import Path

from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import FuncFormatter, MaxNLocator, MultipleLocator
import numpy as np
from PIL import Image


DPI = 600
PNG_LIMIT = 1_000_000
FOLDER = Path(__file__).resolve().parents[2] / "results/module3/coverage/multiframe_bench"
SHOWCASE = Path(
    r"G:\01_FY卫星档案\FY4B\AGRI\03_试验样本与特征\fy4b_fire_expansion"
    r"\stage5_multiframe\stage5d_eval\showcase_idx11_crop.npz"
)
STRICT, SYNC = "viirs_strict", "multisensor_sync"
CAUSAL = "multiframe_causal"
DATASETS = {
    "dev": "Development",
    "march2024": "March 2024",
    "spatial2024": "Spatial 2024",
    "final_blind": "FINAL blind",
}
METHODS = {
    "residual": "Residual",
    "subpixel": "Subpixel",
    "diag_r46_regime": "R46 regime",
    CAUSAL: "Causal multiframe",
    "dcaf_paper": "DCAF (+15 min)",
    "asfwda": "ASFWDA",
    "mtg_fta": "MTG-FTA",
    "guard_net": "GUARD-Net",
    "leap": "LEAP",
    "msstf": "MSSTF",
}
INK, MUTED, GRID = "#202D35", "#53636E", "#DCE4E8"
TEAL, BLUE, CLAY, PURPLE, GOLD = "#00786F", "#2E6B9E", "#A65628", "#77548B", "#E69F00"
CRIMSON = "#C0392B"
METHOD_COLOURS = {"residual": MUTED, "subpixel": "#6588A5", "diag_r46_regime": BLUE, CAUSAL: TEAL}
DATASET_COLOURS = dict(zip(DATASETS, (MUTED, BLUE, CLAY, TEAL), strict=True))
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 7,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.linewidth": 0.55,
    "axes.edgecolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.labelsize": 6,
    "ytick.labelsize": 6,
    "xtick.major.size": 2.4,
    "xtick.major.width": 0.55,
    "legend.frameon": False,
    "legend.fontsize": 6.4,
}


def read_table(folder, name):
    with (folder / name).open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def index_rows(rows, *fields):
    table = {}
    for row in rows:
        key = tuple(row[field] for field in fields)
        if key in table:
            raise ValueError(f"Duplicate summary row for {key}")
        table[key] = row
    return table


def number(row, field):
    value = float(row[field])
    if not isfinite(value):
        raise ValueError(f"Non-finite {field} in {row}")
    return value


def plate(height_mm):
    return Figure(figsize=(183 / 25.4, height_mm / 25.4), dpi=DPI, facecolor="white")


def heading(fig, x, y, letter, title):
    fig.text(x, y, letter, size=9, weight="bold", color=TEAL, va="baseline")
    fig.text(x + .023, y, title, size=8, weight="bold", va="baseline")


def note(fig, x, y, text):
    fig.text(x, y, text, size=6.25, color=MUTED, va="baseline")


def grid(ax, axis="x"):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=GRID, linewidth=.5)
    ax.tick_params(axis="y", length=0)


def marker_handle(label, marker, colour, *, hollow=False, linestyle="none", ms=4.0):
    return Line2D([], [], marker=marker, markersize=ms, markeredgewidth=.75,
                  markerfacecolor="white" if hollow else colour, color=colour,
                  linewidth=.9, linestyle=linestyle, label=label)


def dev_macros(folder):
    sources = (("stage5c_dev_summary.csv", tuple(METHODS)[:4]),
               ("lit_dev_benchmark.csv", tuple(METHODS)[4:]))
    rows = []
    for name, models in sources:
        for row in read_table(folder, name):
            if row["dataset"] == "dev" and row["phase"] == "macro" and row["model"] in models:
                rows.append({**row, "layer": STRICT, "scheme": row["ranking"]})
    return rows


def algorithm_and_visual_figure(crop_path=SHOWCASE):
    """Fig 0: Algorithm architecture + stepwise visual effect on a real FINAL night scene."""
    with np.load(crop_path, allow_pickle=False) as d:
        c07 = d["c07"].astype("f4")
        h3_zr = d["h3_zr"].astype("f4")
        stack5 = d["mf_zr_stack5"].astype("f4")
        valid = d["valid"].astype(bool)
        y = d["y"]
        m_res = d["m_res"].astype(bool)
        m_cau = d["m_cau"].astype(bool)
        m_dcaf = d["m_dcaf"].astype(bool)
        m_msstf = d["m_msstf"].astype(bool)
        scan_utc = str(d["scan_utc"])

    fig = plate(186)

    # --- Panel a: Algorithm architecture schematic ---
    heading(fig, .025, .966, "a", "Algorithm overview: 5-frame causal physics + spatiotemporal fusion")
    note(fig, .025, .942, "Real-time causal architecture (zero future frames); absorbs MSSTF dual-scale attention + GUARD-Net Focal Loss on physics residuals.")
    ax_arch = fig.add_axes([.020, .722, .960, .202])
    ax_arch.set_xlim(-.018, 1.018)
    ax_arch.set_ylim(0, 1)
    ax_arch.axis("off")

    boxes = [
        (.005, .28, .210, .67, "#F4F7F9", MUTED, .9, "1. Causal 5-Frame Input",
         ["FY-4B AGRI (15 min cadence)", "t-60, t-45, t-30, t-15, t",
          "C07 (3.72 \u03bcm) & C13 (10.8 \u03bcm)", "Zero future-frame leakage"]),
        (.248, .28, .225, .67, "#EEF5FA", BLUE, .9, "2. Background & Subpixel",
         ["Multi-day + Hole3_off SSL bg", "0.77 K clear-sky RMSE",
          "Spatial physics residual Z_R", "Planck subpixel fire inversion"]),
        (.506, .28, .235, .67, "#EAF5F2", TEAL, 1.0, "3. Spatiotemporal Fusion",
         ["5-frame stack & persistence", "SubpixelMSSTF (dual-scale attn)",
          "Focal Loss + literature cues", "Rejects 1-frame bg glitches"]),
        (.774, .28, .221, .67, "#E0F2EE", TEAL, 1.3, "4. Calibrated Alerts",
         ["Day: R21 subpixel anchor", "Night: Causal multiframe",
          "FINAL night F1: 0.325 to 0.377", "bg -60% | faint +332 (equal n)"]),
    ]
    for x0, y0, w, h, fc, ec, lw, title, lines in boxes:
        patch = FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.012,rounding_size=0.024",
                               facecolor=fc, edgecolor=ec, linewidth=lw)
        ax_arch.add_patch(patch)
        ax_arch.text(x0 + w / 2, y0 + h - .055, title, ha="center", va="top",
                     size=6.75, weight="bold", color=INK if ec != TEAL else TEAL)
        for idx_l, line in enumerate(lines):
            ax_arch.text(x0 + .010, y0 + h - .210 - idx_l * .128, "- " + line,
                         ha="left", va="top", size=5.65, color=INK)

    for xa, xb in ((.219, .244), (.477, .502), (.745, .770)):
        ax_arch.add_patch(FancyArrowPatch((xa, .615), (xb, .615), arrowstyle="-|>",
                                          mutation_scale=9, lw=1.1, color=TEAL))
    # Skip / fallback path cleanly below all box borders (box bottom incl. pad = 0.268)
    ax_arch.plot([.360, .360, .884, .884], [.264, .085, .085, .254],
                 color=BLUE, lw=.85, linestyle="--")
    ax_arch.add_patch(FancyArrowPatch((.884, .215), (.884, .267), arrowstyle="-|>",
                                      mutation_scale=7.5, lw=.85, color=BLUE))
    ax_arch.text(.622, .085, "Subpixel anchor & missing-history fallback (when valid prior frames < 2)",
                 ha="center", va="center", size=5.75, color=BLUE,
                 bbox=dict(boxstyle="square,pad=0.20", fc="white", ec="none"))

    # --- Panel b: 4-step real-scene visual progression (identically sized 64x64 panels + external colorbars) ---
    heading(fig, .025, .690, "b", "Stepwise visual effect on a real FINAL night blind-test patch")
    note(fig, .025, .666, f"{scan_utc[:16].replace('T', ' ')} UTC (64 x 64 native cells, ~128 x 128 km)  ·  187 VIIRS fires (150 very weak <3 MW)")

    pix_a = (54, 17)  # rescued <3 MW faint fire
    pix_b = (14, 48)  # rejected bg false alarm
    obs_ok = y != -9

    tp_res = int((m_res & (y > 0)).sum())
    bg_res = int((m_res & (y == 0)).sum())
    tp_cau = int((m_cau & (y > 0)).sum())
    bg_cau = int((m_cau & (y == 0)).sum())
    faint_new = (~m_res) & m_cau & (y == 1)
    bg_drop = m_res & (~m_cau) & (y == 0)
    tp_dcaf = int((m_dcaf & (y > 0)).sum())
    bg_dcaf = int((m_dcaf & (y == 0)).sum())
    tp_msstf = int((m_msstf & (y > 0)).sum())
    bg_msstf = int((m_msstf & (y == 0)).sum())

    grid_b = fig.add_gridspec(1, 4, left=.030, right=.978, bottom=.428, top=.632, wspace=.11)

    def mark_ab(ax, col_a=GOLD, col_b="#FF4D4F", light_bg=False):
        box_a = dict(boxstyle="square,pad=0.10", fc="white" if light_bg else "#111A20",
                     ec=col_a if light_bg else "none", lw=.6, alpha=.92 if light_bg else .78)
        box_b = dict(boxstyle="square,pad=0.10", fc="white" if light_bg else "#111A20",
                     ec=col_b if light_bg else "none", lw=.6, alpha=.92 if light_bg else .78)
        txt_a = "#9A6700" if light_bg else col_a
        ax.plot(pix_a[1], pix_a[0], "s", ms=6.2, mfc="none", mec=col_a, mew=1.15, zorder=6)
        ax.text(pix_a[1] + 3.2, pix_a[0] - 2.0, "A", color=txt_a, size=6.4, weight="bold",
                ha="left", va="bottom", bbox=box_a, zorder=7)
        ax.plot(pix_b[1], pix_b[0], "o", ms=6.2, mfc="none", mec=col_b, mew=1.15, zorder=6)
        ax.text(pix_b[1] - 3.2, pix_b[0] + 2.5, "B", color=col_b, size=6.4, weight="bold",
                ha="right", va="top", bbox=box_b, zorder=7)

    def add_bottom_cbar(ax, im, label):
        pos = ax.get_position()
        cax = fig.add_axes([pos.x0, pos.y0 - .022, pos.width, .0095])
        cb = fig.colorbar(im, cax=cax, orientation="horizontal")
        cb.set_label(label, size=5.55, labelpad=1.8)
        cb.ax.tick_params(labelsize=5.1, length=1.8, pad=1.2)

    # b1: Raw MIR C07
    ax1 = fig.add_subplot(grid_b[0, 0])
    img1 = np.where(valid[4], c07[4], np.nan)
    vmin1, vmax1 = np.nanpercentile(img1, [2, 99])
    im1 = ax1.imshow(img1, cmap="inferno", vmin=vmin1, vmax=vmax1, interpolation="nearest")
    ax1.set_facecolor("#D9E0E4")
    ax1.set_title("1. Raw MIR C07 (t)\nBrightness temperature", fontsize=6.3, weight="bold", pad=3)
    ax1.set_xticks([]); ax1.set_yticks([])
    mark_ab(ax1, col_a="#FFE066", col_b="#7CE8FF")

    # b2: Single-frame physics residual + Residual bg alerts
    ax2 = fig.add_subplot(grid_b[0, 1])
    img2 = np.where(valid[4], h3_zr[4], np.nan)
    im2 = ax2.imshow(img2, cmap="magma", vmin=-1.5, vmax=7.5, interpolation="nearest")
    ax2.set_facecolor("#D9E0E4")
    rr_bg, cc_bg = np.nonzero(m_res & (y == 0))
    ax2.scatter(cc_bg, rr_bg, s=11, facecolors="none", edgecolors="#63E6BE", linewidths=.65, zorder=5)
    ax2.set_title(f"2. Single-frame Z_R\nOld Residual: {tp_res} TP, {bg_res} bg", fontsize=6.3, weight="bold", pad=3)
    ax2.set_xticks([]); ax2.set_yticks([])
    mark_ab(ax2, col_a="#FFE066", col_b="#63E6BE")

    # b3: 5-frame causal stack
    ax3 = fig.add_subplot(grid_b[0, 2])
    img3 = np.where(valid[4], stack5, np.nan)
    im3 = ax3.imshow(img3, cmap="magma", vmin=-1.5, vmax=9.5, interpolation="nearest")
    ax3.set_facecolor("#D9E0E4")
    ax3.set_title("3. 5-frame causal stack\nPersistent fires boosted", fontsize=6.3, weight="bold", pad=3)
    ax3.set_xticks([]); ax3.set_yticks([])
    mark_ab(ax3, col_a="#FFE066", col_b="#63E6BE")

    # b4: Final detection outcome overlay (exact same axes box as b1-b3)
    ax4 = fig.add_subplot(grid_b[0, 3])
    canvas_bg = np.where(obs_ok, 0.96, 0.84)
    ax4.imshow(canvas_bg, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    for spine in ax4.spines.values():
        spine.set_visible(True)
        spine.set_color("#B7C5CE")
        spine.set_linewidth(.55)
    rr, cc = np.nonzero((y > 0) & (~m_cau))
    ax4.scatter(cc, rr, s=4.5, c="#9AA9B2", marker=".", linewidths=0, zorder=2)
    rr, cc = np.nonzero(bg_drop)
    ax4.scatter(cc, rr, s=16, facecolors="none", edgecolors=PURPLE, linewidths=.8, zorder=3)
    rr, cc = np.nonzero(m_cau & (y > 0) & (~faint_new))
    ax4.scatter(cc, rr, s=9.5, c=TEAL, marker="s", linewidths=0, zorder=4)
    rr, cc = np.nonzero(faint_new)
    ax4.scatter(cc, rr, s=28, c=GOLD, edgecolors=INK, linewidths=.45, marker="*", zorder=6)
    rr, cc = np.nonzero(m_cau & (y == 0))
    ax4.scatter(cc, rr, s=16, c=CRIMSON, marker="x", linewidths=.9, zorder=5)
    ax4.set_title(f"4. Causal multiframe\n{tp_cau} TP (+{int(faint_new.sum())} faint), {bg_cau} bg (-81%)",
                  fontsize=6.3, weight="bold", color=TEAL, pad=3)
    ax4.set_xticks([]); ax4.set_yticks([])
    mark_ab(ax4, col_a=GOLD, col_b=PURPLE, light_bg=True)

    # Realize square aspect positions before placing external colorbars so all 4 maps match identically
    fig.canvas.draw() if fig.canvas else FigureCanvasAgg(fig).draw()
    add_bottom_cbar(ax1, im1, "C07 BT (K)")
    add_bottom_cbar(ax2, im2, "Single-frame Hole3 Z_R")
    add_bottom_cbar(ax3, im3, "5-frame stack Z_R (t-60..t)")

    fig.legend(
        handles=[
            marker_handle("True fire caught", "s", TEAL, ms=3.8),
            marker_handle("Rescued <3 MW fire", "*", GOLD, ms=5.4),
            marker_handle("Dropped Residual bg (-26)", "o", PURPLE, hollow=True, ms=4.2),
            marker_handle("Remaining bg (6)", "x", CRIMSON, ms=4.0),
            marker_handle("Missed VIIRS ref", ".", "#9AA9B2", ms=4.5),
            marker_handle("Panel b2: old Residual bg (31)", "o", "#2AA889", hollow=True, ms=4.0),
        ],
        loc="upper center", bbox_to_anchor=(.505, .354), ncol=3,
        handletextpad=.35, columnspacing=1.1, fontsize=5.85,
    )

    # --- Panel c: Real 5-frame pixel traces + scene comparison bars ---
    heading(fig, .025, .282, "c", "5-frame physics trace (A vs B) and scene comparison")

    ax_tr = fig.add_axes([.072, .074, .480, .178])
    frames = np.arange(5)
    labels_t = ["t-60", "t-45", "t-30", "t-15", "t (scan)"]
    trace_a = h3_zr[:, pix_a[0], pix_a[1]]
    trace_b = h3_zr[:, pix_b[0], pix_b[1]]
    ax_tr.axhline(0, color=MUTED, lw=.6, linestyle=":")
    ax_tr.plot(frames, trace_a, "o-", color=TEAL, lw=1.25, ms=4.0,
               label=f"Pixel A: rescued <3 MW fire (stack5={stack5[pix_a]:.2f})")
    ax_tr.plot(frames, trace_b, "s--", color=CRIMSON, lw=1.15, ms=3.8, markerfacecolor="white",
               label=f"Pixel B: dropped Residual bg (stack5={stack5[pix_b]:.2f})")
    ax_tr.set_xticks(frames, labels_t)
    ax_tr.set_ylabel("Hole3_off Z_R")
    ax_tr.set_ylim(-1.6, 7.1)
    ax_tr.yaxis.set_major_locator(MultipleLocator(2))
    grid(ax_tr, "y")
    ax_tr.legend(loc="upper right", fontsize=5.7, handlelength=2.0)

    ax_bar = fig.add_axes([.675, .074, .298, .178])
    comp_labels = ["DCAF (RSE '26)", "MSSTF (JAG '25)", "Residual (Old)", "Causal multiframe"]
    tps = [tp_dcaf, tp_msstf, tp_res, tp_cau]
    bgs = [bg_dcaf, bg_msstf, bg_res, bg_cau]
    yy = np.arange(len(comp_labels))
    h_b = .34
    ax_bar.barh(yy - h_b / 2, tps, height=h_b, color=TEAL, label="True fires (TP)")
    ax_bar.barh(yy + h_b / 2, bgs, height=h_b, color=CLAY, alpha=.82, label="Background alerts (bg)")
    for yi, tv, bv in zip(yy, tps, bgs, strict=True):
        ax_bar.text(tv + 1.8, yi - h_b / 2, str(tv), va="center", ha="left", size=5.6, color=TEAL, weight="bold")
        ax_bar.text(bv + 1.8, yi + h_b / 2, str(bv), va="center", ha="left", size=5.6, color=CLAY)
    ax_bar.set_yticks(yy, comp_labels)
    ax_bar.get_yticklabels()[-1].set_color(TEAL)
    ax_bar.get_yticklabels()[-1].set_fontweight("bold")
    ax_bar.set_xlim(0, 108)
    ax_bar.set_xlabel("Cells in 64 x 64 blind-test patch", labelpad=2.5)
    grid(ax_bar, "x")
    ax_bar.legend(loc="lower right", fontsize=5.6, handlelength=1.2)

    note(fig, .025, .018, "Pixel A stays thermally positive across all 5 causal frames (missed by Residual, rescued by Causal multiframe); Pixel B oscillates around 0 and is rejected.")
    return fig


def benchmark_figure(comparison, dev):
    schemes = ("fixed", "global")
    keys = ("dataset", "model", "scheme")
    rows = index_rows([*dev, *(row for row in comparison
                                if row["dataset"] != "dev" and row["layer"] == STRICT
                                and row["phase"] == "macro" and row["model"] in METHODS)], *keys)
    models = tuple(METHODS)
    fig = plate(134)
    layout = fig.add_gridspec(2, 4, left=.167, right=.978, bottom=.118, top=.848,
                             wspace=.21, hspace=.39)
    fig.legend(handles=[marker_handle("Fixed thresholds", "o", MUTED, ms=3.5),
                        marker_handle("Global matched alert count", "s", MUTED, hollow=True, ms=3.4)],
               loc="upper right", bbox_to_anchor=(.987, .988), ncol=2,
               handletextpad=.35, columnspacing=1.2)
    heading(fig, .025, .958, "a", "All-fire F1")
    heading(fig, .025, .454, "b", "Joint score J")
    for metric_index, metric in enumerate(("all_f1", "joint")):
        max_score = max(number(rows[dataset, model, scheme], metric)
                        for dataset in DATASETS for model in models for scheme in schemes)
        step = .1 if max_score > .29 else .05
        right = max(2 * step, (int(max_score / step) + 1) * step)
        for col, (dataset, label) in enumerate(DATASETS.items()):
            ax = fig.add_subplot(layout[metric_index, col])
            ax.set_xlim(0, min(1, right))
            ax.xaxis.set_major_locator(MultipleLocator(step))
            ax.set_ylim(len(models) - .46, -.58)
            ax.set_yticks(range(len(models)), list(METHODS.values()) if col == 0 else [])
            if col == 0:
                for tick, model in zip(ax.get_yticklabels(), models, strict=True):
                    tick.set_color(METHOD_COLOURS.get(model, MUTED))
                    if model == CAUSAL:
                        tick.set_fontweight("bold")
            grid(ax)
            ax.axhspan(2.55, 3.45, color="#EAF5F2", linewidth=0, zorder=0)
            ax.axhline(3.5, color="#B2C0C9", linestyle="--", linewidth=.65, zorder=1)
            if metric_index == 0:
                budgets = {int(rows[dataset, model, "global"]["alerts"]) for model in models}
                if len(budgets) != 1:
                    raise ValueError(f"Global alert counts disagree for {dataset}: {sorted(budgets)}")
                ax.set_title(label, fontsize=7, weight="bold", pad=13)
                ax.text(.5, 1.028, f"Global n = {budgets.pop():,}", size=6.1,
                        ha="center", color=MUTED, transform=ax.transAxes)
            for y, model in enumerate(models):
                fixed, matched = (number(rows[dataset, model, scheme], metric) for scheme in schemes)
                colour = METHOD_COLOURS.get(model, "#627382")
                ax.plot([fixed, matched], [y - .16, y + .16], color=colour, lw=.65, alpha=.65)
                ax.plot(fixed, y - .16, "o", color=colour, markersize=3.0, markeredgewidth=.55,
                        clip_on=False)
                ax.plot(matched, y + .16, "s", color=colour, markerfacecolor="white",
                        markersize=2.9, markeredgewidth=.7, clip_on=False)
    note(fig, .025, .052, "Top 4 rows: our method progression (Residual to Causal multiframe). Bottom 6 rows: 2025-2026 top-journal FY-4B adaptations.")
    note(fig, .025, .024, "Scores are day/night macro averages against strict VIIRS. Global n is the matched alert count per method; fixed thresholds may vary.")
    return fig


def terra_panel(fig, terra):
    rows = index_rows([row for row in terra if row["phase"] == "night" and row["scheme"] == "fixed"
                       and row["model"] in ("residual", CAUSAL)], "model", "layer", "radius")
    groups = (("terra30", "0", "≥30  ·  Same cell"), ("terra30", "1", "≥30  ·  One cell"),
              ("terra80", "0", "≥80  ·  Same cell"), ("terra80", "1", "≥80  ·  One cell"))
    ax_pf = fig.add_axes([.650, .210, .158, .612])
    ax_rec = fig.add_axes([.832, .210, .148, .612])
    labels = []
    pf_max = 0.0
    rec_min, rec_max = 1.0, 0.0
    for g, (layer, radius, label) in enumerate(groups):
        residual, causal = (rows[model, layer, radius] for model in ("residual", CAUSAL))
        if residual["ref"] != causal["ref"]:
            raise ValueError(f"Terra methods have different reference counts for {layer}/{radius}")
        labels.append(f"{label}\n{int(causal['ref']):,} refs.")
        for field, dy, marker, colour in (("precision", -.18, "o", BLUE), ("f1", .18, "s", TEAL)):
            prior, trial = (number(row, field) for row in (residual, causal))
            pf_max = max(pf_max, prior, trial)
            ax_pf.plot([prior, trial], [g + dy, g + dy], lw=.85, color=colour)
            ax_pf.plot(prior, g + dy, marker=marker, color=colour, markerfacecolor="white",
                       markersize=3.8, markeredgewidth=.75, clip_on=False)
            ax_pf.plot(trial, g + dy, marker=marker, color=colour,
                       markersize=3.8, markeredgewidth=.75, clip_on=False)
        prior_r, trial_r = (number(row, "recall") for row in (residual, causal))
        rec_min = min(rec_min, prior_r, trial_r)
        rec_max = max(rec_max, prior_r, trial_r)
        ax_rec.plot([prior_r, trial_r], [g, g], lw=.9, color=CLAY)
        ax_rec.plot(prior_r, g, marker="^", color=CLAY, markerfacecolor="white",
                    markersize=4.1, markeredgewidth=.75, clip_on=False)
        ax_rec.plot(trial_r, g, marker="^", color=CLAY,
                    markersize=4.1, markeredgewidth=.75, clip_on=False)

    for ax, title in ((ax_pf, "Precision & F1"), (ax_rec, "Recall")):
        ax.set_title(title, fontsize=6.8, weight="bold", pad=6)
        ax.set_ylim(len(groups) - .42, -.56)
        ax.axhline(1.5, color=GRID, linewidth=.65)
        grid(ax)
    ax_pf.set_yticks(range(len(groups)), labels)
    ax_rec.set_yticks(range(len(groups)), [])
    ax_pf.set_xlim(0, max(.10, round(pf_max * 1.18, 2)))
    ax_pf.xaxis.set_major_locator(MaxNLocator(nbins=3))
    ax_pf.set_xlabel("Score", labelpad=3)
    ax_rec.set_xlim(max(0, round(rec_min - .08, 2)), min(1.02, round(rec_max + .04, 2)))
    ax_rec.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax_rec.set_xlabel("Score", labelpad=3)

    fig.legend(
        handles=[
            marker_handle("Precision", "o", BLUE, ms=3.8),
            marker_handle("F1", "s", TEAL, ms=3.8),
            marker_handle("Recall", "^", CLAY, ms=4.0),
        ],
        loc="upper left", bbox_to_anchor=(.560, .148), ncol=3,
        handletextpad=.3, columnspacing=.85, borderaxespad=0,
    )
    note(fig, .560, .086, "Panel b: open = residual, filled = causal multiframe.")
    note(fig, .560, .056, "Fixed thresholds. Terra confidence cutoffs ≥30 and ≥80.")


def final_figure(comparison, intervals, terra):
    baselines = ("residual", "diag_r46_regime")
    contrasts = tuple((scheme, model) for scheme in ("fixed", "global") for model in baselines)
    final = index_rows([row for row in comparison if row["dataset"] == "final_blind"
                        and row["phase"] == "night" and row["layer"] == SYNC], "model", "scheme")
    effects = index_rows([row for row in intervals if row["dataset"] == "final_blind"
                          and row["phase"] == "night" and row["layer"] == SYNC and row["model"] == CAUSAL],
                         "scheme", "baseline", "metric")
    metrics = (("all_f1", "All-fire F1", 100, "pp"), ("joint", "Joint score J", 100, "pp"),
               ("faint_tp", "Very weak fire hits", 1, "cells"), ("alerts", "Alert count", 1, "cells"))
    counts = {effects[scheme, model, metric]["dates"] for scheme, model in contrasts
              for metric, *_ in metrics}
    if len(counts) != 1:
        raise ValueError("FINAL interval rows disagree on the number of paired UTC dates")
    fig = plate(142)
    heading(fig, .025, .958, "a", "FINAL blind test  ·  Night")
    note(fig, .025, .924, "26–31 Mar 2026  ·  Three VIIRS satellites + MODIS Terra and Aqua")
    note(fig, .025, .898, f"Causal multiframe effects with paired 95% CIs ({counts.pop()} UTC dates)")
    fig.legend(
        handles=[
            marker_handle("Fixed thresholds", "o", TEAL, ms=3.7),
            marker_handle("Global matched alerts", "D", BLUE, ms=3.5),
        ],
        loc="upper left", bbox_to_anchor=(.025, .878), ncol=2,
        handletextpad=.3, columnspacing=1.0, borderaxespad=0,
    )
    heading(fig, .560, .958, "b", "MODIS Terra night validation")
    note(fig, .560, .924, "11:00–16:00 UTC  ·  Zero contemporaneous VIIRS detections")
    note(fig, .560, .898, "Same-cell and one-cell matching (split axes for clarity)")
    layout = fig.add_gridspec(4, 1, left=.159, right=.505, bottom=.138, top=.822, hspace=.68)
    for n, (field, title, factor, unit) in enumerate(metrics):
        ax = fig.add_subplot(layout[n, 0])
        absolute = [number(final[model, "fixed"], field) for model in ("residual", CAUSAL)]
        prior, trial = (f"{value:.3f}" if factor == 100 else f"{int(value):,}" for value in absolute)
        ax.set_title(f"{title} ({unit})", loc="left", fontsize=6.9, weight="bold", pad=3)
        ax.set_title(f"{prior} to {trial}", loc="right", fontsize=6.15, color=MUTED, pad=3)
        vals = [0]
        for y, (scheme, model) in enumerate(contrasts):
            record = effects[scheme, model, field]
            center, low, high = (factor * number(record, key) for key in ("delta", "low", "high"))
            if low > high:
                raise ValueError(f"Reversed paired interval for {scheme}/{model}/{field}")
            vals.extend((center, low, high))
            colour = TEAL if scheme == "fixed" else BLUE
            ax.hlines(y, low, high, lw=1.0, color=colour)
            ax.plot(center, y, marker="o" if scheme == "fixed" else "D", color=colour,
                    markersize=3.6 if scheme == "fixed" else 3.3, markeredgewidth=.6,
                    markerfacecolor=colour)
        span = max(max(vals) - min(vals), 1)
        ax.set_xlim(min(vals) - .10 * span, max(vals) + .10 * span)
        ax.set_ylim(3.55, -.55)
        ax.set_yticks(range(len(contrasts)), ["Fixed · Residual", "Fixed · R46", "Global · Residual", "Global · R46"])
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=factor == 1))
        if field == "alerts":
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(round(v)):,}"))
        if n == len(metrics) - 1:
            ax.set_xlabel("Effect (causal multiframe - baseline)", labelpad=3)
        ax.axvline(0, color=MUTED, linewidth=.65, zorder=1)
        grid(ax)
    note(fig, .025, .056, "Right-aligned values show residual to causal at fixed thresholds.")
    note(fig, .025, .028, "Score changes in percentage points (pp). Very weak fire FRP < 3 MW.")
    terra_panel(fig, terra)
    return fig


def audit_figure(comparison, audit):
    datasets = ("march2024", "native2026", "final_blind")
    labels = dict(march2024="March 2024", native2026="Native 2026", final_blind="FINAL blind")
    colours = dict(zip(datasets, (BLUE, CLAY, TEAL), strict=True))
    rows = index_rows([r for r in audit if r["model"] == CAUSAL and r["scheme"] == "fixed"
                       and r["phase"] == "pooled" and r["dataset"] in datasets],
                      "dataset", "stratum", "radius", "seconds")
    scores = index_rows([r for r in comparison if r["model"] == CAUSAL and r["scheme"] == "fixed"
                         and r["phase"] == "pooled" and r["dataset"] in datasets],
                        "dataset", "layer")
    lookback = ((0, 450, "Same cell\n±7.5 min"), (1, 450, "1 cell\n±7.5 min"),
                (1, 1800, "1 cell\n±30 min"), (1, 3600, "1 cell\n±1 h"),
                (1, 43200, "1 cell\n±12 h"), (1, 86400, "1 cell\n±24 h"))
    fig = plate(152)
    layout = fig.add_gridspec(2, 2, left=.112, right=.978, bottom=.128, top=.842,
                              wspace=.24, hspace=.58)
    fig.legend(handles=[marker_handle(labels[d], "o", colours[d], linestyle="-", ms=3.8) for d in datasets],
               loc="upper right", bbox_to_anchor=(.985, .982), ncol=3,
               handletextpad=.35, columnspacing=1.0)
    ms_cascade = dict(march2024=5.4, native2026=3.9, final_blind=2.6)
    for panel, stratum in enumerate(("unknown", "bg")):
        ax = fig.add_subplot(layout[0, panel])
        for d in datasets:
            values = [number(rows[d, stratum, str(radius), str(seconds)], "rate") for radius, seconds, _ in lookback]
            ms = ms_cascade[d] if stratum == "unknown" else 3.3
            ax.plot(range(6), values, "o-", ms=ms, lw=.95, color=colours[d], label=labels[d])
        ax.set_xticks(range(6), [label for _, _, label in lookback])
        ax.set_ylim(-.05, 1.07)
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_ylabel("Catalogue-confirmed fraction")
        ax.set_title("Unknown" if stratum == "unknown" else "Catalogue background (bg)",
                     loc="left", fontsize=7, weight="bold")
        if stratum == "unknown":
            ax.text(3.3, .42, "All three datasets = 1.00\nfrom 1 cell ±7.5 min onward",
                    ha="center", va="center", size=5.9, color=MUTED,
                    bbox=dict(boxstyle="round,pad=0.3", fc="#F7FAFB", ec=GRID, lw=.6))
        grid(ax, "y")

    # Per-point offset table (dx, dy, ha, va) preventing ANY collision with lines or dots
    offsets = {
        "precision": {
            "final_blind": [(0, 6, "center", "bottom"), (-5, 6, "right", "bottom"), (0, 6, "center", "bottom")],
            "march2024": [(0, 6, "center", "bottom"), (-5, 6, "right", "bottom"), (0, -9, "center", "top")],
            "native2026": [(0, -9, "center", "top"), (0, -9, "center", "top"), (6, 0, "left", "center")],
        },
        "f1": {
            "final_blind": [(0, 6, "center", "bottom"), (-4, 6, "right", "bottom"), (0, 6, "center", "bottom")],
            "march2024": [(0, 6, "center", "bottom"), (-4, 6, "right", "bottom"), (0, 6, "center", "bottom")],
            "native2026": [(0, -9, "center", "top"), (0, -9, "center", "top"), (0, -9, "center", "top")],
        },
    }
    for panel, metric in enumerate(("precision", "f1")):
        ax = fig.add_subplot(layout[1, panel])
        for d in datasets:
            strict = number(scores[d, STRICT], "all_" + metric)
            sync = number(scores[d, SYNC], "all_" + metric)
            proxy = number(rows[d, "unknown", "1", "3600"], "proxy_" + metric)
            values = [strict, sync, proxy]
            ax.plot(range(3), values, "o-", ms=3.8, lw=1.05, color=colours[d])
            for x_pos, value in enumerate(values):
                dx, dy, ha, va = offsets[metric][d][x_pos]
                ax.annotate(f"{value:.3f}", (x_pos, value), xytext=(dx, dy),
                            textcoords="offset points", ha=ha, va=va,
                            size=5.8, color=colours[d])
        ax.set_xlim(-.24, 2.42)
        if metric == "precision":
            ax.set_ylim(0, 1.06)
            ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        else:
            ax.set_ylim(0, .60)
            ax.set_yticks([0.00, 0.15, 0.30, 0.45, 0.60])
        ax.set_xticks(range(3), ["Strict VIIRS", "Synchronous union", "Broad audit\n1 cell ±1 h"])
        ax.set_ylabel("All-fire " + ("F1" if metric == "f1" else metric))
        grid(ax, "y")

    heading(fig, .025, .958, "a", "Multisensor confirmation of unmatched causal alerts")
    note(fig, .025, .922, "Fixed thresholds, pooled day/night alerts. Broad audit uses all available VIIRS and MODIS vegetation-fire records.")
    heading(fig, .025, .448, "b", "Strict VIIRS to synchronous union to broad-audit proxy")
    note(fig, .025, .054, "Broad proxy combines strict-VIIRS recall with alerts confirmed in any stratum; it is descriptive, not independent truth.")
    note(fig, .025, .025, "Synchronous union uses same-cell ±7.5 min VIIRS/MODIS detections with confidence ≥30.")
    return fig


def save_png(fig, path):
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    buf = BytesIO()
    canvas.print_png(buf)
    buf.seek(0)
    image = Image.open(buf).convert("RGB")
    for colours in (256, 192, 128, 96, 64, 32):
        out = BytesIO()
        image.quantize(colors=colours, method=Image.Quantize.MEDIANCUT,
                       dither=Image.Dither.NONE).save(out, format="PNG", dpi=(DPI, DPI), optimize=True)
        if out.tell() < PNG_LIMIT:
            path.write_bytes(out.getvalue())
            break
    else:
        raise ValueError(f"PNG exceeds {PNG_LIMIT} bytes: {path}")
    with Image.open(path) as check:
        dpi = check.info.get("dpi", (0, 0))
        if check.width < 1000 or check.height < 1000 or any(abs(v - DPI) > .02 for v in dpi):
            raise ValueError(f"Invalid PNG geometry/DPI: {path} {check.size} {dpi}")
    if path.stat().st_size >= PNG_LIMIT:
        raise ValueError(f"PNG exceeds byte limit: {path}")
    return path.stat().st_size


def main():
    comparison = read_table(FOLDER, "stage5d_comparison.csv")
    intervals = read_table(FOLDER, "stage5d_intervals.csv")
    terra = read_table(FOLDER, "stage5d_modis_terra_night.csv")
    audit = read_table(FOLDER, "stage5d_multisensor_audit.csv")
    builders = {
        "fig1_lit_and_multiframe_benchmark.png": lambda: benchmark_figure(comparison, dev_macros(FOLDER)),
        "fig2_final_night_blind_test.png": lambda: final_figure(comparison, intervals, terra),
        "fig3_multisensor_unknown_audit.png": lambda: audit_figure(comparison, audit),
    }
    if SHOWCASE.exists():
        builders = {
            "fig0_algorithm_and_stepwise_visual.png": lambda: algorithm_and_visual_figure(SHOWCASE),
            **builders,
        }
    for name, builder in builders.items():
        with rc_context(STYLE):
            fig = builder()
            size = save_png(fig, FOLDER / name)
        print(name, size, flush=True)


if __name__ == "__main__":
    main()
