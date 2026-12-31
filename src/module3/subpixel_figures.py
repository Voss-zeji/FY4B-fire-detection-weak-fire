"""Render the three subpixel figures from the frozen summary tables only."""

import json
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter


ROOT = Path(__file__).resolve().parents[2] / "results/module3/coverage/subpixel_bg"
DPI = 600
INK, BLUE, TEAL, ORANGE, PURPLE, GREY = (
    "#243643", "#006DA6", "#007A61", "#B64C0D", "#79518B", "#677683")
MODELS = {
    "residual": "Residual", "budget": "Budget", "subpixel": "Subpixel (locked)",
    "diag_r24": "R24", "diag_r46_regime": "R46 regime", "diag_r46_poor_iso": "R46 poor iso",
}
COLORS = [INK, GREY, BLUE, ORANGE, PURPLE, TEAL]
PHASES = ["day", "night"]


def save(fig, name):
    fig.savefig(ROOT / f"subpixel_{name}.png", dpi=DPI, pil_kwargs={"optimize": True})
    plt.close(fig)


def title(ax, label):
    ax.set_title(label, loc="left", pad=7)


def progression(comparison):
    rounds = pd.read_csv(ROOT / "stage3_rounds.csv", index_col="round")
    protocol = json.loads((ROOT / "stage3_protocol.json").read_text(encoding="utf-8"))
    scores = pd.read_csv(ROOT / "stage3_scores.csv").pivot(
        index="round", columns=["split", "phase"], values="joint")
    if rounds.index.tolist() != list(range(1, 64)) or rounds.index[rounds.passed].tolist() != [1, 2, 21]:
        raise ValueError("Unexpected search or promotion history")
    for split, col in (("dev", "macro_J"), ("cal", "cal_J")):
        np.testing.assert_allclose(scores[split][PHASES].mean(axis=1), rounds[col])
    dev = comparison[comparison.dataset == "dev"].set_index(["model", "phase"])
    fig, axes = plt.subplots(4, 1, sharex=True, figsize=(183/25.4, 145/25.4))
    fig.subplots_adjust(left=.09, right=.975, bottom=.10, top=.87, hspace=.48)
    first = protocol["continuation"]["start"]
    second = protocol["continuation_3c"]["start"]
    series = [rounds.macro_J, rounds.cal_J, scores.dev.day, scores.dev.night]
    for i, (ax, values, heading) in enumerate(zip(axes, series, [
            "a   Development macro J", "b   Calibration macro J",
            "c   Development day J", "d   Development night J"])):
        title(ax, heading)
        ax.axvspan(first-.5, second-.5, color="#EEF3F6", lw=0)
        for boundary in (first, second):
            ax.axvline(boundary-.5, color="#A8B6C0", lw=.65)
        for key, color, style in (("baseline", INK, "--"), ("budget", TEAL, ":")):
            split = "cal" if i == 1 else "dev"
            ref = [protocol[key][phase][split]["joint"] for phase in PHASES]
            ax.axhline(np.mean(ref) if i < 2 else ref[i-2], color=color, ls=style,
                       lw=1, label="Residual" if key == "baseline" else "Budget")
        ax.plot(values, color=BLUE, marker="o", ms=2.2, lw=.8, label="Candidate")
        keep = values[rounds.passed]
        ax.scatter(keep.index, keep, c=ORANGE, s=19, zorder=4, label="Promoted (01, 02, 21)")
        for r, model, marker in [(24, "diag_r24", "s"), (46, "diag_r46_regime", "D")]:
            if i == 1:
                continue
            point = dev.loc[model, ("macro", "macro", "day", "night")[i]].joint
            ax.scatter(r, point, facecolors="white", edgecolors=PURPLE, marker=marker,
                       zorder=5, s=23, label=MODELS[model])
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.set(xlim=(0,64), xticks=[1, 5, *range(10, 61, 5), 63])
        ax.margins(y=.12)
        ax.grid(axis="y")
    for x, label in [(21, "Stage 3"), (36.5, "Stage 3B"), (54.5, "Stage 3C")]:
        axes[0].text(x, 1.12, label, transform=axes[0].get_xaxis_transform(), ha="center")
    axes[-1].set_xlabel("Search round")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=6,
               bbox_to_anchor=(.5, .99))
    save(fig, "progression")


def holdout(comparison):
    intervals = pd.read_csv(ROOT / "intervals.csv")
    paired = intervals[(intervals.baseline == "residual") & (intervals.phase == "macro")
                       & (intervals.metric == "joint")].set_index(["dataset", "model"])
    scores = comparison.set_index(["dataset", "model", "phase"])
    datasets = [("dev", "Development", 21), ("march", "March 2024", 312),
                ("spatial", "Spatial holdout", 71), ("native2026", "March 2026", 18)]
    columns = [("macro", "joint", "Macro J"), ("day", "joint", "Day J"),
               ("night", "joint", "Night J"), ("pooled", "all_f1", "All F1"),
               ("pooled", "faint_recall", "Faint recall"), ("pooled", "alerts", "Alerts")]
    fig, axes = plt.subplots(4, 7, figsize=(183/25.4, 152/25.4),
                             gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.2, 1.1, 2.5]})
    fig.subplots_adjust(left=.15, right=.975, bottom=.07, top=.91, wspace=.12, hspace=.47)
    y = np.arange(len(MODELS))
    for i, (dataset, name, count) in enumerate(datasets):
        row = axes[i]
        row[0].text(-1.24, 1.08, f"{'abcd'[i]}   {name}  ·  {count} windows",
                    transform=row[0].transAxes, fontsize=8)
        for ax in row:
            ax.set_ylim(len(y)-.5, -.5)
            ax.axhspan(1.5, 2.5, color="#E3F1FA", lw=0)
            ax.set_yticks([])
            ax.spines["left"].set_visible(False)
        row[0].set_yticks(y, MODELS.values())
        row[0].tick_params(axis="y", length=0)
        for ax, (phase, metric, label) in zip(row, columns):
            values = scores.loc[dataset].xs(phase, level="phase").loc[list(MODELS), metric]
            ax.spines["bottom"].set_visible(False)
            ax.set_xticks([])
            if i == 0:
                ax.set_title(label, fontsize=7, pad=16)
            for j, value in enumerate(values):
                color = BLUE if j == 2 else INK
                if pd.isna(value):
                    display = "NA"
                elif metric == "alerts":
                    display = f"{value:,.0f}"
                elif metric == "faint_recall":
                    display = f"{value:.1%}"
                else:
                    display = f"{value:.4f}"
                ax.text(.5, j, display, ha="center", va="center", color=color, fontsize=6.5)
        ax = row[-1]
        if i == 0:
            ax.set_title("Δ macro J vs residual\nPaired 95% CI", fontsize=7, pad=12)
        ax.axvline(0, color=GREY, lw=.7, ls="--")
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.tick_params(axis="x",labelsize=5.5)
        ax.grid(axis="x")
        for j, model in enumerate(MODELS):
            if j == 0:
                ax.scatter(0, j, color=INK, s=10)
                continue
            ci = paired.loc[dataset, model]
            diff = scores.loc[dataset, model, "macro"].joint - scores.loc[dataset, "residual", "macro"].joint
            np.testing.assert_allclose(diff, ci.delta, atol=1e-9)
            if ci.valid > 0:
                ax.hlines(j, ci.low, ci.high, color=COLORS[j], lw=1.15)
            ax.scatter(diff, j, color=COLORS[j], s=15, zorder=3)
        ax.margins(x=.1)
    save(fig, "holdout_comparison")


def audit():
    valid = pd.read_csv(ROOT / "validation.csv")
    total = valid[(valid[["phase", "short_lags", "md_count", "cloud"]] == "all").all(axis=1)].set_index("method")
    hole = json.loads((ROOT / "hole3_validation.json").read_text(encoding="utf-8"))["overall"]["full"]
    if not (total.n == hole["n"]).all():
        raise ValueError("Background validation counts differ")
    early = pd.read_csv(ROOT / "hole3_early.csv")
    early = early[(early.phase == "pooled") & (early.group == "faint")].set_index("signal")
    signals = pd.read_csv(ROOT / "spatial_439_signals.csv").set_index(["signal", "group"])
    audit_rows = pd.read_csv(ROOT / "spatial_439_audit.csv")
    fractions = audit_rows[(audit_rows.kind == "stratum") &
                           (audit_rows.model == "residual")].set_index("group")
    curves = audit_rows[(audit_rows.kind == "curve") & (audit_rows.group == "all")]
    fig = plt.figure(figsize=(183/25.4, 151/25.4))
    grid = fig.add_gridspec(2, 2, left=.106, right=.975, top=.935, bottom=.15,
                            wspace=.45, hspace=.45, height_ratios=[.93, 1.1])
    left, right = grid[0, 0].subgridspec(1, 2, wspace=.54).subplots()
    title(left, "a   Clear background")
    title(right, "Early fires <3 MW")
    for ax, values, names, xlabel, fmt in [
            (left, [total.loc["ring11","rmse"], total.loc["full","rmse"], hole["rmse"]],
             ["Ring11", "Hole1", "Hole3"], "RMSE (K)", ".3f"),
            (right, 100*early.loc[["old_z13", "h3_off_z_r", "h3_off_z_fire"], "pr_auc"],
             ["Old z13", "Z$_R$", "Z$_{fire}$"], "PR-AUC (%)", ".2f")]:
        bars = ax.bar(range(3), values, color=[GREY, BLUE, TEAL], width=.64)
        ax.bar_label(bars, fmt=f"%{fmt}", padding=2, fontsize=6)
        ax.set(xticks=range(3), xticklabels=names, ylabel=xlabel, ylim=(0, max(values)*1.22))
        ax.tick_params(axis="x",labelsize=5.7)
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.grid(axis="y")

    left.set_xlabel("Full history")
    right.set_xlabel("Hole3 without short lags")
    ax = fig.add_subplot(grid[0, 1])
    title(ax, "b   Isolated faint fires  ·  439 cells")
    groups = {"lag_lt2": "Lag < 2", "md_ge1": "MD ≥ 1", "md_ge3": "MD ≥ 3",
              "contrast_gt1": "Contrast > 1 K", "zr_gt2": "Z$_R$ > 2", "zr_gt3": "Z$_R$ > 3"}
    counts = fractions.loc[list(groups), "n"].astype(int)
    bars = ax.barh(range(len(counts)), counts / 439, color=[GREY]*4 + [BLUE]*2, height=.57)
    ax.set_yticks(range(len(groups)), groups.values())
    ax.bar_label(bars, labels=[f"{k}  ({k/439:.1%})" for k in counts], padding=3, fontsize=6.25)
    ax.set(xlim=(0, 1.28), xticks=np.arange(0, 1.01, .25))
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="x")
    ax.tick_params(axis="y", length=0)

    dist = grid[1, 0].subgridspec(2, 1, hspace=.78).subplots()
    for ax, signal, name in zip(dist, ["h3_off_z_r", "z_md"], ["c   Hole3 no short Z$_R$", "Multiday Z"]):
        title(ax, name)
        for j, group in enumerate(["iso", "bg"]):
            rec = signals.loc[signal, group]
            color = BLUE if j == 0 else GREY
            ax.hlines(j, rec.q05, rec.q95, color=color, lw=.9)
            ax.hlines(j, rec.q25, rec.q75, color=color, lw=4)
            ax.scatter(rec.q50, j, c="white", edgecolors=color, s=12, zorder=3)
        ax.set_yticks([0, 1], ["Isolated", "Background"])
        ax.set_ylim(1.55, -.55)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x")
    dist[0].text(1, 1.15, "5–95%   /   IQR   /   median", ha="right",
                 transform=dist[0].transAxes, fontsize=6)

    models = {**MODELS, "r041_night": "R41 night", "h3_off_z_r": "Hole3 Z$_R$"}
    del models["subpixel"]
    panels = grid[1, 1].subgridspec(2, 1, hspace=.52).subplots()
    for i, (ax, col, label) in enumerate(zip(panels, ["iso_tp", "iso_1cell"],
                                            ["d   Exact cell", "Within one cell"])):
        title(ax, label)
        for j, (model, color, marker) in enumerate(zip(models, [INK, GREY, ORANGE, PURPLE, TEAL, BLUE, "#9A6544"],
                                                       "osD^vPX")):
            part = curves[curves.model == model].sort_values("multiple")
            np.testing.assert_allclose(part.multiple, [.5, 1, 1.5, 2, 3, 5])
            if not (part.n == 439).all():
                raise ValueError("Unexpected spatial denominator")
            ax.plot(part.multiple, part[col]/part.n, color=color, marker=marker, ms=3,
                    lw=.9, ls="-" if j < 4 else "--", label=models[model])
        ax.set_xticks([.5, 1, 1.5, 2, 3, 5], ["0.5", "1", "1.5", "2", "3", "5"])
        if not i:
            ax.tick_params(axis="x", labelbottom=False)
        ax.set_ylim(bottom=-.08*ax.get_ylim()[1])
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1 if i==0 else 0))
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.grid(axis="y")
        ax.set_ylabel("Recall")
    panels[-1].set_xlabel("Alert budget (× 494)")
    fig.legend(*panels[0].get_legend_handles_labels(), loc="lower center", ncol=7,
               bbox_to_anchor=(.5, .015), columnspacing=1.2)
    save(fig, "spatial_439_audit")


def main():
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "axes.unicode_minus": False, "font.size": 7, "axes.titlesize": 8,
        "xtick.labelsize": 6, "ytick.labelsize": 6.5, "axes.spines.top": False,
        "axes.spines.right": False, "axes.linewidth": .55, "legend.frameon": False,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": GREY,
        "xtick.color": INK, "ytick.color": INK, "grid.color": "#E0E6E9",
        "grid.linewidth": .45, "axes.axisbelow": True, "figure.facecolor": "white",
    })
    comparison = pd.read_csv(ROOT / "comparison.csv")
    progression(comparison)
    holdout(comparison)
    audit()


if __name__ == "__main__":
    main()
