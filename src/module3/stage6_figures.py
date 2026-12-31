"""Publication plates from the frozen Stage 6B comparison and the FINAL day crop."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

from matplotlib import colormaps, rc_context
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
from matplotlib.text import Text
from matplotlib.ticker import MultipleLocator
import numpy as np
from PIL import Image

from . import multiframe_figures as pub


FOLDER = pub.FOLDER.with_name("stage6_day_sharpen")
SHOWCASE = pub.SHOWCASE.parents[2] / "stage6_day_sharpen/stage6b_eval/showcase_day_crop.npz"
PNG_NAMES = (
    "stage6_fig1_algorithm_and_day_visual.png",
    "stage6_fig2_five_gen_and_lit_benchmark.png",
)
METHOD = "stage6_causal"
MODELS = {**pub.METHODS, METHOD: "Stage 6 Day+Sharpen", pub.CAUSAL: "Stage 5 Causal Multiframe",
          "diag_r46_regime": "R46 Regime", "dcaf_paper": "DCAF (+15 min)"}
GENERATIONS = ("residual", "subpixel", "diag_r46_regime", pub.CAUSAL, METHOD)
PAPERS = tuple(k for k in MODELS if k not in GENERATIONS)
ALERT_LABELS = ("Exact VIIRS hits", "Unknown alerts", "Background alerts")
ALERT_COLOURS = (pub.TEAL, "#C87D00", pub.CRIMSON)
MISSED_COLOUR = "#2A343B"
MASK_COLOUR = "#E6EBEE"


def verified(path, digest):
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Stage 6B input differs from its evaluation lock: {path}")


def workflow(fig):
    pub.heading(fig, .025, .963, "a", "Stage 6 algorithm")
    ax = fig.add_axes([.025, .776, .950, .155])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    boxes = (
        ("5-frame causal input\n(t-60..t, 0 min lag)",
         "FY-4B C07, C13 and BTD\nPrior-day background\nSZA and sunglint geometry"),
        ("Daytime detrending\nand 3×3 sharpening",
         "Remove regional solar warming\n3×3 / 5×5 Laplacian\nCloud-edge jitter"),
        ("3-family 2D+T\ndeep ensemble",
         "CausalUNet2DT\nSubpixelMSSTFv2\nCausalConvNeXt2DT (day)\n1-cell halo hard negatives"),
        ("3×3 peak cues and\nanchored fusion",
         "Halo-aware reranking\nUTC-date LOOCV calibration\nFrozen Stage 5 causal anchor"),
    )
    fills = ("#F4F7F9", "#EEF5FA", "#EAF5F2", "#E0F2EE")
    left = (.006, .262, .518, .774)
    width = .219
    for x, (title, body), fill, edge in zip(left, boxes, fills, (pub.MUTED, pub.BLUE, pub.TEAL, pub.TEAL), strict=True):
        ax.add_patch(FancyBboxPatch((x, .04), width, .91, boxstyle="round,pad=.004,rounding_size=.020",
                                    facecolor=fill, edgecolor=edge, linewidth=.90))
        ax.text(x+.015, .851, title, va="top", fontsize=7.4, weight="bold", linespacing=1.15)
        ax.text(x+.015, .514, body, va="top", fontsize=5.9, linespacing=1.29)
    for x, following in zip(left[:-1], left[1:], strict=True):
        ax.add_patch(FancyArrowPatch((x+width+.004, .50), (following-.003, .50),
                                     arrowstyle="-|>", mutation_scale=8, lw=1.0, color=pub.TEAL,
                                     shrinkA=0, shrinkB=0))


def alert_counts(data, model):
    issued, truth = data[f"{model}_mask"], data["y"]
    return tuple(int((issued & region).sum()) for region in (truth > 0, truth == -1, truth == 0))


def crop_panels(fig, data, sample):
    stamp = sample["scan_utc"][:16].replace("T", " ")
    width, height = sample["dimensions"]
    pub.heading(fig, .025, .741, "b", "Daytime fire scene from the locked FINAL replay")
    pub.note(fig, .025, .715, f"{stamp} UTC | {width}×{height} native cells | Same grid in all four panels")
    pub.note(fig, .025, .696, "b2 shows the spatial Laplacian. Solar detrending enters the temporal branch.")

    raw = np.where(data["valid"][4], data["c07"][4], np.nan)
    lap = data["p07_3_lap"]
    prob = data["p_center"].mean(0)
    cold, hot = np.nanpercentile(raw, [2, 99])
    bound = max(float(np.nanpercentile(np.abs(lap), 98)), 1.)
    peak_map = LinearSegmentedColormap.from_list("signed_peak", (pub.BLUE, "#FAFAFA", pub.CLAY))
    center_map = LinearSegmentedColormap.from_list("center_p", ("#F5F9F8", "#6FB7AD", "#064039"))
    axes = []
    box_w = .216
    box_h = box_w * fig.get_figwidth()/fig.get_figheight()
    axes_y = .448
    for idx, title in enumerate((
        "b1  Raw C07 (3.7 μm)", "b2  C07 3×3 Laplacian",
        "b3  3-family center probability", "b4  Final alerts and VIIRS",
    )):
        ax = fig.add_axes([.029 + .243*idx, axes_y, box_w, box_h])
        ax.set(xticks=[], yticks=[], xlim=(-.5, width-.5), ylim=(height-.5, -.5))
        ax.set_title(title, loc="left", pad=4, fontsize=7.15, weight="bold")
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color(pub.GRID)
            spine.set_linewidth(.55)
        axes.append(ax)

    images = (
        axes[0].imshow(raw, cmap=colormaps["inferno"].with_extremes(bad=MASK_COLOUR),
                       vmin=cold, vmax=hot, interpolation="nearest"),
        axes[1].imshow(lap, cmap=peak_map.with_extremes(bad=MASK_COLOUR),
                       norm=TwoSlopeNorm(vcenter=0, vmin=-bound, vmax=bound), interpolation="nearest"),
        axes[2].imshow(prob, cmap=center_map.with_extremes(bad=MASK_COLOUR),
                       vmin=0, vmax=1, interpolation="nearest"),
    )
    for ax, image, title, ticks, extend in zip(
        axes[:3], images, ("Brightness temperature (K)", "Spatial contrast (K)", "Probability"),
        (np.linspace(np.ceil(cold), np.floor(hot), 3), [-bound, 0, bound], [0, .5, 1]),
        ("both", "both", "neither"), strict=True,
    ):
        x = ax.get_position().x0
        cax = fig.add_axes([x+.008, axes_y-.020, box_w-.016, .008])
        bar = fig.colorbar(image, cax=cax, orientation="horizontal", ticks=ticks, extend=extend, format="%.3g")
        bar.ax.tick_params(labelsize=5.6, length=1.8, pad=1)
        bar.set_label(title, size=6.15, labelpad=1.8)
        bar.outline.set_linewidth(.4)

    ax = axes[-1]
    ax.imshow(np.where(data["native"], raw, np.nan),
              cmap=colormaps["gray_r"].with_extremes(bad=MASK_COLOUR),
              vmin=cold, vmax=cold+(hot-cold)*6, interpolation="nearest")
    y, hit = data["y"], data[f"{METHOD}_mask"]
    for mask, glyph, size, face, edge, lw in (
        ((y > 0) & ~hit, ".", 5, MISSED_COLOUR, "none", 0.),
        (hit & (y == -1), "o", 4.5, "none", ALERT_COLOURS[1], .65),
        (hit & (y > 0), "o", 3.5, ALERT_COLOURS[0], "none", 0.),
        (hit & (y == 0), "x", 5.2**2, ALERT_COLOURS[2], None, 1.35),
    ):
        r, c = np.nonzero(mask)
        ax.scatter(c, r, marker=glyph, s=size, facecolors=face, edgecolors=edge, linewidths=lw)
    # Use a clear lower-right patch. The line spans ten native 2-km cells.
    x, y_bar = width-13.5, height-3.5
    ax.add_patch(FancyBboxPatch((x-1.2, y_bar-5.1), 12.4, 6.4,
                                boxstyle="round,pad=.15,rounding_size=.55",
                                facecolor="white", edgecolor=pub.GRID, linewidth=.45, zorder=3))
    ax.plot((x, x+10), (y_bar, y_bar), color=pub.INK, linewidth=1.15, solid_capstyle="butt", zorder=4)
    ax.text(x+5, y_bar-1.4, "20 km", ha="center", va="bottom", fontsize=5.8, color=pub.INK, zorder=4)
    bg_handle = pub.marker_handle(ALERT_LABELS[2], "x", ALERT_COLOURS[2], ms=5.2)
    bg_handle.set_markeredgewidth(1.35)
    fig.legend(handles=[
        pub.marker_handle(ALERT_LABELS[0], "o", ALERT_COLOURS[0]),
        pub.marker_handle(ALERT_LABELS[1], "o", ALERT_COLOURS[1], hollow=True),
        bg_handle,
        pub.marker_handle("Missed VIIRS fires", ".", MISSED_COLOUR),
    ], loc="upper center", bbox_to_anchor=(.5, .377), ncol=4, columnspacing=1.65, handletextpad=.35)


def crop_bars(fig, data):
    pub.heading(fig, .025, .322, "c", "Exact hits and unmatched alerts in the same crop")
    models = (METHOD, pub.CAUSAL, "msstf", "guard_net", "dcaf_paper")
    labels = ("Stage 6 (ours)", "Stage 5 / R21", "MSSTF (2025)", "GUARD-Net (2026)", "DCAF (+15 min, 2026)")
    counts = np.array([alert_counts(data, model) for model in models])
    ax = fig.add_axes([.226, .072, .737, .196])
    for j, (color, values) in enumerate(zip(ALERT_COLOURS, counts.T, strict=True)):
        bars = ax.barh(np.arange(len(models))+(j-1)*.26, values, height=.216, color=color)
        ax.bar_label(bars, labels=list(map(str, values)), padding=2.6, fontsize=5.65, color=pub.INK)
    ax.set(yticks=np.arange(len(labels)), yticklabels=labels, ylim=(len(labels)-.5, -.5),
           xlim=(0, counts.max()*1.15), xlabel="Number of native cells")
    ax.get_yticklabels()[0].set_color(pub.TEAL)
    ax.xaxis.set_major_locator(MultipleLocator(10))
    pub.grid(ax)
    fig.legend(handles=[Patch(facecolor=c, label=s) for c, s in zip(ALERT_COLOURS, ALERT_LABELS, strict=True)],
               loc="upper right", bbox_to_anchor=(.971, .300), ncol=3, handlelength=1., columnspacing=1.15)
    ours, baseline = counts[:2]
    change = (baseline[1]-ours[1])/baseline[1]
    pub.note(fig, .025, .019, f"Stage 6 vs R21: {ours[0]-baseline[0]:+d} exact hits, "
                             f"{change:.0%} fewer unknown alerts, {ours[2]} vs {baseline[2]} background alerts.")


def algorithm_figure(data, sample):
    fig = pub.plate(185)
    workflow(fig)
    crop_panels(fig, data, sample)
    crop_bars(fig, data)
    return fig


def final_ranking(fig, scores, intervals, lock):
    def value(k, phase):
        return pub.number(scores["final_blind", k, phase], "all_f1")

    models = sorted(MODELS, key=lambda k: value(k, "macro"), reverse=True)
    windows = lock["benchmarks"]["final_blind"]["windows"]
    pub.heading(fig, .025, .973, "a", "Strict F1 on the locked FINAL benchmark")
    pub.note(fig, .025, .951, f"{windows} registered windows | Same-cell VIIRS | Fixed operating points | Ranked by macro F1")
    ax = fig.add_axes([.222, .646, .506, .251])
    y = np.arange(len(models))
    day, night, macro = (np.array([value(k, p) for k in models]) for p in ("day", "night", "macro"))
    row = models.index(METHOD)
    ax.axhspan(row-.48, row+.48, lw=0, color="#EAF5F2", zorder=-1)
    for yi in y:
        ax.axhline(yi, color="#EAEFF2", lw=.55, zorder=0)
    offset = .225
    ax.plot(np.stack((day, night)), np.stack((y-offset, y+offset)), color="#A7B5BD", lw=.65)
    marks = (
        ("Day", day, y-offset, "o", pub.CLAY, True, 3.0),
        ("Night", night, y+offset, "s", pub.BLUE, True, 3.0),
        ("Macro", macro, y, "D", pub.TEAL, False, 3.0/np.sqrt(2)),
    )
    for _, x, yy, mark, color, hollow, size in marks:
        ax.plot(x, yy, linestyle="none", marker=mark, ms=size, mew=.60,
                mfc="white" if hollow else color, mec=color, zorder=4)
    ax.set(yticks=y, yticklabels=[MODELS[k] for k in models], ylim=(len(y)-.5, -.5),
           xlim=(0, max(.40, float(max(day.max(), night.max())+.027))), xlabel="Strict F1")
    ax.get_yticklabels()[row].set_color(pub.TEAL)
    ax.xaxis.set_major_locator(MultipleLocator(.1))
    pub.grid(ax)
    fig.legend(handles=[pub.marker_handle(label, mark, color, hollow=hollow, ms=size)
                        for label, _, _, mark, color, hollow, size in marks],
               loc="upper left", bbox_to_anchor=(.218, .929), ncol=3, handletextpad=.3, columnspacing=1.4)

    rail = fig.add_axes([.758, .653, .216, .232])
    rail.set_axis_off()
    rail.text(.04, .972, "Stage 6 vs Stage 5", fontsize=7.1, weight="bold", va="top")
    for label, p, y_text in (("Day", "day", .76), ("Macro", "macro", .39)):
        r = intervals["final_blind", p]
        delta, lo, hi = (100*pub.number(r, k) for k in ("delta", "lo", "hi"))
        rail.text(.04, y_text, label, fontsize=6.4, va="top", color=pub.MUTED)
        rail.text(.04, y_text-.099, f"{delta:+.2f} pp", fontsize=11, va="top", color=pub.TEAL, weight="bold")
        rail.text(.04, y_text-.215, f"95% CI  {lo:+.2f} to {hi:+.2f} pp", fontsize=5.6, va="top")
    draws = lock["bootstrap"]["draws"]
    rail.text(.04, .075, f"{draws:,} paired UTC-day draws", fontsize=5.6, color=pub.MUTED, va="top")


def generations(fig, scores, lock):
    datasets = ("final_blind", "march2024", "native2026", "spatial2024")
    labels = ("FINAL blind", "March 2024", "Native 2026", "Spatial 2024")
    series = dict(zip(datasets, zip((pub.TEAL, pub.BLUE, pub.PURPLE, pub.CLAY), ("o", "s", "^", "D")), strict=True))
    pub.heading(fig, .025, .602, "b", "Five generations across four cohorts")
    pub.note(fig, .025, .579, "Open diamonds show the highest paper score for each cohort and metric.")
    fig.legend(handles=[
        pub.marker_handle(f"{label} ({lock['benchmarks'][d]['windows']}w)", series[d][1], series[d][0], linestyle="-")
        for d, label in zip(datasets, labels, strict=True)
    ], loc="upper center", bbox_to_anchor=(.515, .565), ncol=4, handletextpad=.4, columnspacing=1.45)
    for left, metric, title in (
        (.090, "all_f1", "Strict macro F1"), (.568, "cell_all_f1", "1-cell all-fire macro F1"),
    ):
        ax = fig.add_axes([left, .357, .393, .164])
        refs = []
        ceiling = 0.
        for d in datasets:
            col, marker = series[d]
            values = [pub.number(scores[d, k, "macro"], metric) for k in GENERATIONS]
            ax.plot(range(len(values)), values, marker=marker, ms=3.9, lw=1.08, color=col, zorder=3)
            best = max(PAPERS, key=lambda k: pub.number(scores[d, k, "macro"], metric))
            point = pub.number(scores[d, best, "macro"], metric)
            refs.append((point, MODELS[best].split(" (")[0], col, d))
            ceiling = max(ceiling, *values, point)
        ceiling = np.ceil((ceiling+.018)*10)/10
        text_y = -1.
        for y, label, col, cohort in sorted(refs):
            ax.plot(5.26, y, "D", color=col, mfc="white", ms=3.25, mew=.75, zorder=4)
            offset = ({"native2026": .010, "spatial2024": -.010}.get(cohort, 0.)
                      if metric=="cell_all_f1" and label=="LEAP" else 0.)
            text_y = max(y+offset, text_y+ceiling*.055)
            ax.annotate(label, (5.26, y), (5.48, text_y), va="center", fontsize=5.65, color=col,
                        arrowprops=dict(arrowstyle="-", color=col, lw=.45, shrinkA=2, shrinkB=3)
                        if text_y!=y else None)
        ax.set(ylim=(0, ceiling), xlim=(-.23, 6.83),
               xticks=[0, 1, 2, 3, 4, 5.26], xticklabels=[
                   "Residual", "Subpixel", "R46\nregime", "Stage 5\ncausal", "Stage 6\nsharpen", "Best\npaper",
               ])
        ax.set_title(title, fontsize=7.25, loc="left", pad=3.8, weight="bold")
        ax.yaxis.set_major_locator(MultipleLocator(.1))
        pub.grid(ax, "y")
    s, b = [scores["native2026", k, "macro"] for k in (METHOD, pub.CAUSAL)]
    delta = [f"{100*(pub.number(s, k)-pub.number(b, k)):+.2f}".replace("-", "−")
             for k in ("all_f1", "cell_all_f1")]
    pub.note(fig, .025, .305, f"Native 2026 vs Stage 5: strict F1 {delta[0]} pp, 1-cell F1 {delta[1]} pp.")


def operational(fig, scores, audit, terra):
    pub.heading(fig, .025, .284, "c", "FINAL operational F1 by fire radiative power (FRP)")
    pub.note(fig, .025, .265, "Threshold-specific operational F1 combines 1-cell precision with FRP-specific recall.")
    best = max(PAPERS, key=lambda k: pub.number(scores["final_blind", k, "macro"], "all_f1"))
    models = ("residual", pub.CAUSAL, METHOD, best)
    palette = (pub.MUTED, pub.BLUE, pub.TEAL, pub.PURPLE)
    labels = ("Residual", "Stage 5", "Stage 6", f"{MODELS[best]} (best paper macro F1)")
    fig.legend(handles=[Patch(facecolor=c, label=l) for c, l in zip(palette, labels, strict=True)],
               loc="upper center", bbox_to_anchor=(.54, .249), ncol=4, columnspacing=1.2, handlelength=1.15)
    metrics = ("all_f1", "cell_all_f1", "op_ge3_f1", "op_ge10_f1")
    target = .80
    for left, phase in ((.090, "day"), (.568, "night")):
        ax = fig.add_axes([left, .093, .393, .113])
        for j, (key, color) in enumerate(zip(models, palette, strict=True)):
            values = [pub.number(scores["final_blind", key, phase], m) for m in metrics]
            bars = ax.bar(np.arange(4)+(j-1.5)*.188, values, width=.164, color=color, zorder=3)
            if key==METHOD:
                annotations = [f"{y:.3f}" if i>=2 and y>=target else "" for i, y in enumerate(values)]
                ax.bar_label(bars, labels=annotations, padding=2.1, fontsize=5.7, color=pub.TEAL, zorder=5)
        ax.axhline(target, color=pub.MUTED, linestyle="--", lw=.7, zorder=1)
        if phase=="day":
            ax.text(.015, target+.023, f"F1 = {target:.2f}", transform=ax.get_yaxis_transform(),
                    fontsize=5.8, color=pub.MUTED, va="bottom")
        ax.set(ylim=(0, 1.06), xlim=(-.50, 3.50), yticks=[0, .2, .4, .6, .8, 1.],
               xticks=range(4), xticklabels=["Strict\nall fire", "1-cell\nall fire",
                                            "Operational\n≥3 MW", "Operational\n≥10 MW"])
        ax.set_title(phase.capitalize(), fontsize=7.35, loc="left", pad=3.5, weight="bold")
        pub.grid(ax, "y")
    total, day, night = [pub.number(audit[p], "audited_precision_1h") for p in ("pooled", "day", "night")]
    r30, r80 = [pub.number(terra[(k, METHOD)], "recall") for k in ("terra30", "terra80")]
    pub.note(fig, .025, .038, f"Stage 6 ±1 h multisensor audit precision: {total:.1%} (day {day:.1%}, night {night:.1%}).")
    pub.note(fig, .025, .018, f"MODIS-Terra night, 1-cell recall: {r30:.1%} (Terra30) and {r80:.1%} (Terra80).")


def benchmark_figure(tables, lock):
    scores = pub.index_rows((r for r in tables["comparison"] if r["layer"]==pub.STRICT
                             and r["scheme"]=="fixed" and r["model"] in MODELS), "dataset", "model", "phase")
    intervals = pub.index_rows((r for r in tables["intervals"] if r["layer"]==pub.STRICT
                                and r["scheme"]=="fixed" and r["baseline"]==pub.CAUSAL
                                and r["metric"]=="all_f1"), "dataset", "phase")
    audit = {r["phase"]:r for r in tables["multisensor_audit"] if r["dataset"]=="final_blind"
             and r["scheme"]=="fixed" and r["model"]==METHOD and r["stratum"]=="unknown"
             and r["radius"]=="1" and r["seconds"]=="3600"}
    terra = pub.index_rows((r for r in tables["modis_terra_night"] if r["scheme"]=="fixed"
                            and r["dataset"]=="final_night_modis_terra" and r["radius"]=="1"), "layer", "model")
    fig = pub.plate(246)
    final_ranking(fig, scores, intervals, lock)
    generations(fig, scores, lock)
    operational(fig, scores, audit, terra)
    return fig


def save_plate(fig, path):
    size = pub.save_png(fig, path)
    with Image.open(path) as image:
        # Palette compression can merge the white canvas with very light antialiasing.
        palette = image.getpalette()
        background = 3*image.getpixel((0, 0))
        if palette[background:background+3]==[255, 255, 255]:
            return size
        palette[background:background+3] = [255, 255, 255]
        image.putpalette(palette)
        out = BytesIO()
        image.save(out, format="PNG", dpi=(pub.DPI, pub.DPI), optimize=True)
    if out.tell()>=pub.PNG_LIMIT:
        raise ValueError(f"PNG exceeds byte limit after restoring the white canvas: {path}")
    return path.write_bytes(out.getvalue())


def main():
    lock = json.loads((FOLDER/"stage6b_evaluation_lock.json").read_text(encoding="utf8"))
    if lock["state"]!="complete" or not all(r["stage6"] for r in lock["benchmarks"].values()):
        raise ValueError("Render using the complete Stage 6B evaluation.")
    hashes = {Path(k).name:v for k,v in lock["outputs"].items()}
    tables = {}
    for key in ("comparison", "intervals", "multisensor_audit", "modis_terra_night"):
        name = f"stage6b_{key}.csv"
        verified(FOLDER/name, hashes[name])
        tables[key] = pub.read_table(FOLDER, name)
    verified(SHOWCASE, lock["showcase"]["sha256"])
    helvetica = findfont(FontProperties(family=["Helvetica"]), fallback_to_default=False)
    with np.load(SHOWCASE, allow_pickle=False) as crop, rc_context(
        {**pub.STYLE, "font.family":"Helvetica", "axes.unicode_minus":True}
    ):
        figures = (algorithm_figure(crop, lock["showcase"]), benchmark_figure(tables, lock))
        for name, fig in zip(PNG_NAMES, figures, strict=True):
            for text in fig.findobj(Text):
                text.get_fontproperties().set_file(helvetica)
            size = save_plate(fig, FOLDER/name)
            print(f"{name} {size} bytes", flush=True)
            fig.clear()


if __name__ == "__main__":
    main()
