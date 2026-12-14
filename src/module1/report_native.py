"""Plot development trade-offs and tabulate the fixed detector on the registered windows."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure

from .viirs_clear_support import sha256


LABELS = {
    "physical": "原昼夜基线", "clm_edge_1": "云边外扩 1 格", "clm_edge_2": "云边外扩 2 格",
    "spatial": "C07 空间异常", "cross": "昼夜规则互换", "context": "时序对比",
    "logistic": "逻辑回归", "forest": "随机森林", "unet": "U-Net",
    "temporal_unet": "时序 U-Net", "swin_unet": "Swin 混合 U-Net", "fusion": "模型融合",
    "relative_peak": "相对热峰", "relative_consensus": "场景融合", "nearby_consensus": "邻域融合",
    "center_rank": "中心排序", "local_rank": "局部排序",
}
GROUPS = (("day", "main", "白天主窗"), ("night", "main", "夜间主窗"),
          ("night", "night_supplement", "夜间补窗"))


def collect(root):
    lock = root / "native_lock.json"
    profile = json.loads(lock.read_bytes())
    choices = {phase: {} for phase in ("day", "night")}
    for filename, digest in (("expanded_comparison", "comparison"), ("scene_calibration", "context"),
                             ("rank_calibration", "rank"), ("conservative_calibration", "conservative")):
        path = root / (filename + ".json")
        if sha256(path) != profile[digest + "_sha256"]:
            raise ValueError(f"Changed calibration source: {path}")
        for phase, methods in json.loads(path.read_bytes())["results"].items():
            for method, budgets in methods.items():
                choices[phase].setdefault(method, {}).update(budgets)
    development = {}
    for phase, scores in choices.items():
        best = profile[phase]
        rows = [scores[name]["1000"]["holdout"] for name in LABELS]
        rows.append(scores[best["method"]][str(best["calibration_ppm"])]["holdout"])
        if len({(r["positive"], r["background"]) for r in rows}) != 1:
            raise ValueError("Development denominators differ")
        development[phase] = rows

    records = [json.loads(p.read_bytes()) for p in sorted((root / "independent").glob("202603*.json"))]
    if len(records) != 6 or any(r["lock_sha256"] != sha256(lock) for r in records):
        raise ValueError("Expected six identically locked evaluation results")
    pooled = []
    for phase, group, name in GROUPS:
        pair = [r for r in records if (r["phase"], r["group"]) == (phase, group)]
        if len(pair) != 2 or {s["scan_utc"][:10] for s in pair} != {"2026-03-28", "2026-03-30"}:
            raise ValueError(f"Missing independent date for {name}")
        for method in pair[0]["methods"]:
            scores = [r["methods"][method] for r in pair]
            item = {"phase": phase, "group": group, "method": method}
            for key in ("alerts", "background_alerts", "background"):
                item[key] = sum(s[key] for s in scores)
            item["background_rate"] = item["background_alerts"] / item["background"] if item["background"] else None
            for ref in scores[0]["reference"]:
                for key in ("positive", "exact", "one_cell"):
                    item[ref + "_" + key] = sum(s["reference"][ref][key] for s in scores)
            pooled.append(item)
    return development, pooled


def render(development, pooled):
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Microsoft YaHei", "Arial"],
                         "axes.unicode_minus": False, "axes.linewidth": .55})
    fig = Figure(figsize=(7.2, 8.10), facecolor="white")
    ink, muted, teal, orange = "#19313D", "#465F6A", "#006E71", "#B14118"
    fig.text(.02, .958, "FY-4B 原生 2 km 火点识别", fontsize=13, weight="bold", color=ink)
    fig.text(.02, .926, "开发期复核   /   同格检出越多越好，背景告警越少越好。虚线为每千个背景格次 1 次告警。", fontsize=8, color=muted)
    y = np.arange(len(LABELS) + 1)
    for phase, left, title in (("day", .204, "白天"), ("night", .600, "夜间")):
        rows = development[phase]
        hits = np.array([r["exact"] for r in rows])
        rates = np.array([1000 * r["false_alerts"] / r["background"] for r in rows])
        fig.text(left, .878, f'{title}    {rows[0]["positive"]:,} 个参考格次', fontsize=9.5, weight="bold", color=ink)
        counts = fig.add_axes([left, .337, .151, .496])
        burden = fig.add_axes([left+.190, .337, .137, .496])
        for ax, label in ((counts, "同格命中数"), (burden, "背景告警（‰）")):
            ax.set_title(label, fontsize=8, color=muted, loc="left", pad=6)
            ax.set_ylim(len(y)-.5, -.5)
            ax.set_yticks([])
            ax.spines[["left", "top", "right"]].set_visible(False)
            ax.spines["bottom"].set_color("#97A7AD")
            ax.tick_params(axis="x", labelsize=7, length=2, colors=muted, pad=3)
            ax.axhspan(y[-1]-.48, y[-1]+.48, color="#E0F2F0", zorder=0)
            for i in (5.5, 11.5, 16.5):
                ax.axhline(i, lw=.35, color="#C6D1D4", zorder=0)
        if phase == "day":
            for j, label in enumerate([*LABELS.values(), "锁定方案"]):
                counts.text(-.075, j, label, transform=counts.get_yaxis_transform(), ha="right", va="center",
                            fontsize=7.6, color=teal if j == y[-1] else ink, weight="bold" if j == y[-1] else "normal")
        counts.set_xlim(0, max(hits)*1.26)
        counts.barh(y, hits, height=.44, color=["#63889D"] * (len(y)-1) + [teal])
        for j, value in enumerate(hits):
            counts.text(value + max(hits)*.03, j, str(value), color=ink, va="center", fontsize=7)
        burden.set_xscale("log")
        burden.set_xlim(.03, 25)
        burden.set_xticks([.1, 1, 10], ["0.1", "1", "10"])
        burden.minorticks_off()
        burden.axvline(1, color=muted, lw=.65, ls=(0, (3, 2)))
        for j, rate in enumerate(rates):
            color = orange if rate > 1 else teal
            burden.plot(rate, j, marker="x" if rate > 1 else "o", ms=4, color=color, mew=.9)
            burden.text(1.30, j, f"{rate:.2f}", transform=burden.get_yaxis_transform(),
                        color=color, fontsize=6.8, ha="right", va="center")
    fig.text(.02, .289, "各方法按校准日 0.1% 预算展示。锁定行采用开发期选定的白天 0.05%、夜间 0.1% 校准预算。", fontsize=7.3, color=muted)
    fig.text(.02, .248, "独立验证   /   3 月 28 日及 30 日，旧阈值与锁定方案对照", fontsize=9.5, weight="bold", color=ink)
    columns = (.325, .492, .655, .84, .971)
    for x, heading in zip(columns, ("告警数", "同格命中", "一格内命中", "背景告警", "背景告警率")):
        fig.text(x, .214, heading, fontsize=7.5, ha="right", color=muted)
    for j, (phase, group, name) in enumerate(GROUPS):
        loc = .186 - j*.055
        fig.text(.02, loc-.012, name, fontsize=8, color=ink, weight="bold")
        for method, caption, offset, color in (("original", "旧阈值", 0, muted), ("selected", "锁定方案", .023, teal)):
            row, = [r for r in pooled if (r["phase"], r["group"], r["method"]) == (phase, group, method)]
            n = row["viirs_nominal_high_positive"]
            vals = (str(row["alerts"]), f'{row["viirs_nominal_high_exact"]:,} / {n:,}' if n else "—",
                    f'{row["viirs_nominal_high_one_cell"]:,} / {n:,}' if n else "—",
                    f'{row["background_alerts"]:,} / {row["background"]:,}',
                    f'{1000*row["background_rate"]:.2f}‰' if row["background"] else "—")
            fig.text(.147, loc-offset, caption, fontsize=7.6, color=color)
            for x, value in zip(columns, vals):
                fig.text(x, loc-offset, value, fontsize=7.8, ha="right", color=color)
    fig.text(.02, .015, "参考为 VIIRS 标称或高置信度植被火格次。背景为无同期目录火点的晴空陆地，背景告警率不能代替真实误报率。", fontsize=7.2, color=muted)
    return fig


def region_results(root):
    """Pool counts, never percentages. Keep geographic support separate from cloud-edge support."""
    lock = root / "detector_lock.json"
    policy = json.loads(lock.read_bytes())
    records = [json.loads(p.read_bytes()) for p in sorted((root / "regional_evaluation").glob("20*.json"))]
    if sorted(r["scan_utc"] for r in records) != sorted(policy["scans"]):
        raise ValueError("Missing, duplicated or unexpected regional scan")
    for r in records:
        if r["lock_sha256"] != sha256(lock) or set(r["methods"]) != set(policy["phase"][r["phase"]]):
            raise ValueError("Regional results do not match the registered comparison")
        for values in r["methods"].values():
            if any(values[k] != r["counts"][d] for k, d in
                   (("eligible", "eligible"), ("background", "background"), ("reference", "positive"))):
                raise ValueError("Regional support differs between arms")
            for k in ("reference", "background", "alerts", "eligible", "exact", "background_alerts"):
                if values[k] != values["edge"][k] + values["interior"][k]:
                    raise ValueError("Cloud-edge and interior counts are inconsistent")
            if not values["exact"] <= values["one_cell"] <= min(values["alerts"], values["reference"]):
                raise ValueError("Invalid one-to-one count")
    rows = []
    for phase in ("day", "night"):
        phase_rows = [r for r in records if r["phase"] == phase]
        areas = {"all": phase_rows}
        for region in ("north", "se_asia"):
            areas[region] = [r for r in phase_rows if r["region"] == region]
        areas["se_asia_cloudy"] = [r for r in areas["se_asia"]
                                   if r["cloud_fraction"] is not None and r["cloud_fraction"] >= .4]
        for group in ("primary", "supplement"):
            areas[group] = [r for r in phase_rows if r["panel_set"] == group]
        for area, samples in areas.items():
            if not samples:
                continue
            for family, plan in policy["phase"][phase].items():
                values = [r["methods"][family] for r in samples]
                totals = {k: sum(x[k] for x in values) for k in values[0] if isinstance(values[0][k], int)}
                row = dict(phase=phase, area=area, family=family, method=plan["name"], windows=len(samples),
                           windows_with_reference=sum(x["reference"] > 0 for x in values),
                           catalog=sum(r["counts"]["catalog"] for r in samples),
                           cloudy_catalog=sum(r["catalog_cloud"] for r in samples), **totals)
                row["background_rate"] = totals["background_alerts"]/totals["background"] if totals["background"] else None
                row["exact_rate"] = totals["exact"]/totals["reference"] if totals["reference"] else None
                for group in ("edge", "interior", "high", "weak", "close_time", "modis"):
                    for key in values[0][group]:
                        row[f"{group}_{key}"] = sum(x[group][key] for x in values)
                rows.append(row)
    return rows


def regional_plot(rows):
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Microsoft YaHei", "Arial"],
                         "axes.unicode_minus": False, "axes.linewidth": .55})
    fig = Figure(figsize=(7.2, 5.3), facecolor="white")
    ink, muted, accent, warn = "#19313D", "#435E69", "#006E71", "#B14118"
    fig.text(.025, .934, "FY-4B   /   原生火点识别的区域外检验", fontsize=13, weight="bold", color=ink)
    fig.text(.025, .89, "2026 年 3 月 29 日与 31 日   ·   参考为 VIIRS 标称或高置信度植被火格次", fontsize=8, color=muted)
    families = [("baseline", "物理基线"), ("image", "直接图像学习"), ("thermal", "遥感模块"),
                ("engineered", "物理特征学习"), ("previous", "上轮锁定"),
                ("candidate", "本轮混合方案")]
    y = np.arange(len(families))
    maximum = max((100*r["one_cell"]/r["reference"] for r in rows if r["area"] == "all"
                   and r["reference"] and r["family"] in dict(families)), default=0.)
    xlim = max(30, int(np.ceil(maximum/10))*10)
    for phase, left, title in (("day", .195, "白天"), ("night", .610, "夜间")):
        group = {r["family"]: r for r in rows if r["phase"] == phase and r["area"] == "all"}
        base = group["baseline"]
        fig.text(left, .817, f'{title}    {base["reference"]} 个参考格次', color=ink, fontsize=9.5, weight="bold")
        ax = fig.add_axes([left, .408, .212, .342])
        ax.set_title("同格与一格内命中率", loc="left", color=muted, fontsize=8, pad=6)
        ax.set_xlim(0, xlim)
        ax.set_ylim(len(y)-.5, -.5)
        ax.spines[["left", "top", "right"]].set_visible(False)
        ax.spines["bottom"].set_color("#9EAEB7")
        ax.set_yticks([])
        ticks = np.linspace(0, xlim, 4)
        ax.set_xticks(ticks, [f"{t:.0f}%" for t in ticks])
        ax.tick_params(axis="x", labelsize=7, length=2, colors=muted)
        ax.axhspan(y[-1]-.46, y[-1]+.46, color="#E1F1ED")
        fig.text(left+.25, .763, "同格 / 邻格", fontsize=7.1, ha="center", color=muted)
        fig.text(left+.337, .763, "告警‰", fontsize=7.4, ha="center", color=muted)
        for i, (family, caption) in enumerate(families):
            row = group[family]
            color = accent if family == "candidate" else ink
            ref = row["reference"]
            if phase == "day":
                ax.text(-.07, i, caption, transform=ax.get_yaxis_transform(), va="center", ha="right",
                        color=color, fontsize=8, weight="bold" if family == "candidate" else "normal")
            if ref:
                scores = np.array([row["exact"], row["one_cell"]])*100/ref
                ax.hlines(i, *scores, color="#7192A1", lw=1.5)
                ax.plot(scores[1], i, "o", mfc="white", mec="#537A91", ms=4.5, clip_on=False)
                ax.plot(scores[0], i, "o", color=color, ms=3.3, clip_on=False)
            ax.text(.25/.212, i, f'{row["exact"]} / {row["one_cell"]}' if ref else "—",
                    va="center", ha="center", transform=ax.get_yaxis_transform(), fontsize=7.2, color=color)
            rate = row["background_rate"]
            ax.text(.337/.212, i, f"{rate*1000:.2f}" if rate is not None else "—", va="center", ha="center",
                    transform=ax.get_yaxis_transform(), fontsize=7.3, color=warn if rate and rate > .001 else color)
    fig.text(.025, .330, "实心点为同格，空心点为一格内一对一命中。告警列为每千个晴空背景格次的告警数，橙色表示超过 1‰。", fontsize=7.2, color=muted)
    fig.text(.025, .264, "本轮锁定方案的观测覆盖", color=ink, fontsize=9, weight="bold")
    columns = (.385, .546, .683, .829, .962)
    for x, label in zip(columns, ("目录火格", "云中火格", "可评价", "同格命中", "背景告警")):
        fig.text(x, .214, label, color=muted, fontsize=7.5, ha="right")
    for j, (phase, area, label) in enumerate((("day", "north", "北纬 50° 以上 · 白天"),
                                             ("night", "north", "北纬 50° 以上 · 夜间"),
                                             ("day", "se_asia", "东南亚 · 白天"), ("night", "se_asia", "东南亚 · 夜间"))):
        row, = [r for r in rows if (r["family"], r["phase"], r["area"]) == ("candidate", phase, area)]
        loc = .173 - j * .037
        fig.text(.025, loc, label, fontsize=7.8, color=ink)
        for x, k in zip(columns, ("catalog", "cloudy_catalog", "reference", "exact", "background_alerts")):
            fig.text(x, loc, str(row[k]), fontsize=8, ha="right", color=ink)
    fig.text(.025, .013, "目录格次还可能因质量码、耀斑等条件被排除。无同期目录火点的晴空背景不等同于已核实无火。", fontsize=7, color=muted)
    return fig


def development_screening(root, refs, cloud_dir):
    """Attribute misses on the 22 development windows, keeping test images out of diagnostics."""
    from scipy.ndimage import maximum_filter

    from . import cloud_recovery, thermal_context
    from .local_calibration import development_arrays

    profile = json.loads((root / "detector_lock.json").read_bytes())
    if profile["source_sha256"] != sha256(Path(thermal_context.__file__)):
        raise ValueError("Context detector changed")
    rows, rescue = [], []
    samples = {phase: {"calibration": [], "development": []} for phase in profile["phase"]}
    for r, digest, a in development_arrays(refs, cloud_dir, include_train=False):
        phase = r["phase"]
        spec = profile["phase"][phase]
        pick = spec["selected"]
        pos = a["positive"]
        values = thermal_context.scores(a, spec["model"])[pick["name"]]
        stage = "calibration" if r["cohort"] == "calibration" else "development"
        recovery = cloud_recovery.recovery_scores(a)
        keep = {k: a[k] for k in ("background", "eligible", "positive", "weak", "edge", "spatial")}
        samples[phase][stage].append((keep, dict(main=values, **recovery)))
        if stage != "development":
            continue
        above = values > pick["cutoff"]
        warm = a["fine"][1] > 0
        finite = np.isfinite(values)
        background_ok = np.isfinite(a["spatial"])
        if np.any(above & ~finite) or np.any(finite & ~warm) or np.any(pos & warm & ~background_ok):
            raise ValueError("Unexpected scoring gate")
        nearby = maximum_filter(a["eligible"] & background_ok & (a["fine"][1] * 8 >= 1.5),
                                size=3, mode="constant", cval=0)
        for group, mask in (("all", pos), ("weak", pos & a["weak"]), ("edge", pos & a["edge"])):
            rows.append(dict(phase=phase, scan_utc=r["scan_utc"], sample_sha256=digest, group=group,
                             reference=int(mask.sum()), no_background=int((mask & ~background_ok).sum()),
                             nonpositive=int((mask & background_ok & ~warm).sum()),
                             other_gate=int((mask & warm & ~finite).sum()),
                             below_threshold=int((mask & finite & ~above).sum()), exact=int((mask & above).sum()),
                             missed_contrast_with_warm_neighbor=int((mask & ~warm & nearby).sum()),
                             no_background_edge=int((mask & ~background_ok & a["edge"]).sum())))
    for phase, spec in profile["phase"].items():
        totals = [r for r in rows if r["group"] == "all" and r["phase"] == phase]
        if (len(totals) != spec["development_scans"] or
                any(sum(r[k] for r in totals) != spec["selected"]["development"][k] for k in ("reference", "exact"))):
            raise ValueError(f"Failed to reproduce locked development counts: {phase}")
        rescue.extend(dict(phase=phase, **r) for r in cloud_recovery.compare(samples[phase], spec))
    return rows, rescue


def transfer_plot(root):
    """Show hit counts and alert burden on the native domain, keeping both panels separate."""
    path = root / "transfer"
    audit = json.loads((path / "audit.json").read_bytes())
    if audit["plan_sha256"] != sha256(root / "windows.json"):
        raise ValueError("Transfer window registration changed")
    methods = {"baseline": "物理基线", "candidate": "上轮混合", "thermal_context": "本轮识别"}
    groups = {}
    with (path / "pooled.csv").open(encoding="utf8", newline="") as stream:
        for r in csv.DictReader(stream):
            if r["domain"] == "native" and r["group"] == "all" and r["method"] in methods:
                key = r["panel"], r["year"], r["phase"]
                groups.setdefault(key, {})[r["method"]] = r
    for group in groups.values():
        denominators = {(r["reference"], r["weak_n"], r["background"], r["windows"]) for r in group.values()}
        if set(group) != methods.keys() or len(denominators) != 1:
            raise ValueError("Transfer comparisons require identical denominators")
    if not groups:
        raise ValueError("No transfer results")

    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Microsoft YaHei", "Arial"],
                         "axes.unicode_minus": False})
    fig = Figure(figsize=(7.2, 2 + len(groups) * .77), facecolor="white")
    ink, muted, accent, warning = "#183542", "#476275", "#00746E", "#B24519"
    fig.text(.022, .948, "FY-4B 原生 2 km 火点识别    /    新窗口检验", fontsize=13, weight="bold", color=ink)
    fig.text(.023, .91, "2024 年 3 月 20–24 日与 2026 年 3 月 26–27 日    ·    各行均使用同场可见的晴空内陆像元",
             fontsize=8, color=muted)
    fig.text(.023, .855, "检验组", fontsize=8, color=muted)
    fig.text(.204, .855, "算法", fontsize=8, color=muted)
    groups = sorted(groups.items())
    height = .718 / len(groups)
    for i, ((panel, year, phase), group) in enumerate(groups):
        y = .833 - height * (i + .5)
        title = "跨日期" if year == "2024" else "跨区域"
        if panel != "primary":
            title = "日期补充"
        fig.text(.023, y + .009, year + "  " + ("白天" if phase == "day" else "夜间"),
                 color=ink, fontsize=8.2, weight="bold", va="center")
        fig.text(.023, y - .012, f'{title} · {group["baseline"]["windows"]} 窗', color=muted, fontsize=7, va="center")
        for j, (k, label) in enumerate(methods.items()):
            fig.text(.204, y + (1-j)*height*.25, label, va="center", fontsize=7.3,
                     color=accent if j == 2 else ink, weight="bold" if j == 2 else "normal")
    for x, label, num, den in ((.316, "同格命中 / 参考格次", "exact", "reference"),
                                (.553, "弱火命中 / 弱火格次", "weak_exact", "weak_n"),
                                (.79, "每千个背景格次告警数", "background_alerts", "background")):
        bg = den == "background"
        scale = 1000 if bg else 100
        peak = max((scale * int(r[num]) / int(r[den]) for _, g in groups for r in g.values() if int(r[den])),
                   default=0.)
        limit = max(2., np.ceil(peak)) if bg else max(5., 5 * np.ceil(peak / 5))
        fig.text(x, .855, label, color=muted, fontsize=7.8)
        ax = fig.add_axes([x, .115, .108 if not bg else .113, .718])
        ax.set(xlim=(0, limit), ylim=(len(groups)*4, 0), yticks=[])
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="x", length=0, labelsize=6.5, colors=muted)
        ax.set_xticks([0, limit], ["0", f"{limit:g}" + ("" if bg else "%")])
        if bg:
            ax.axvline(1, color=warning, lw=.75, ls="--", zorder=1)
        for i, (_, group) in enumerate(groups):
            ax.axhline(i*4, color="#DBE5E7", lw=.6)
            for j, name in enumerate(methods):
                row, y = group[name], i*4 + j + 1
                n, d = int(row[num]), int(row[den])
                color = accent if j == 2 else ("#8CA4B1" if j == 0 else "#58788C")
                text = "无可评样本"
                if d:
                    value = scale * n / d
                    ax.barh(y, value, height=.46, color=color, zorder=2)
                    if not n:
                        ax.plot(0, y, "o", ms=2.5, color=color, clip_on=False)
                    text = f"{value:.2f}" if bg else f"{n}/{d}"
                text_color = warning if bg and d and n*1000 > d else accent if j == 2 else ink
                ax.text(1.09, y, text, transform=ax.get_yaxis_transform(), va="center",
                        fontsize=7.1, color=text_color if d else muted)
    fig.text(.023, .051, "弱火按 VIIRS 同平台同分钟聚合 FRP < 10 MW 划分。橙色虚线为背景告警率 0.1% 目标。", fontsize=7.2, color=muted)
    fig.text(.023, .021, "日期补充允许复用已见地点。无可评样本时不计命中率。背景告警未逐一核实，不能直接视作误报。", fontsize=7.2, color=muted)
    return fig


def seasonal_plot(root):
    """Read the sealed tables only. Separate native and official comparison denominators."""
    directory = root / "seasonal"
    audit = json.loads((directory / "audit.json").read_bytes())
    if audit["plan_sha256"] != sha256(root / "windows.json"):
        raise ValueError("Unexpected seasonal registration")
    if any(sha256(directory / k) != h for k, h in audit["tables_sha256"].items()):
        raise ValueError("Seasonal output changed")
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Microsoft YaHei", "Arial"],
                         "axes.unicode_minus": False})
    fig = Figure(figsize=(7.2, 5.55), facecolor="white")
    ink, gray, teal, rust = "#183542", "#536D7A", "#006A68", "#A53918"
    fig.text(.025, .938, "FY-4B 原生火点识别   /   跨季节检验", fontsize=13, weight="bold", color=ink)
    fig.text(.025, .891, "东南亚 2024 年 4 月 26–30 日    ·    北纬 50° 以上 7 月 5–9 日    ·    原生 2 km 网格",
             fontsize=8.3, color=gray)
    methods = [("baseline", "物理基线"), ("adaptive", "自适应热异常"), ("image_unet", "图像 U-Net"),
               ("earlier", "早期锁定方案"), ("mixed", "混合方案"),
               ("thermal_context", "上轮热异常"), ("candidate", "本轮候选")]
    for phase, label, left in (("day", "白天", .025), ("night", "夜间", .518)):
        native = audit["primary"][phase + "_native"]
        common = audit["primary"][phase + "_common"]
        source, shared = native["methods"], common["methods"]
        if not source or not shared:
            raise ValueError("Both comparison domains require a recorded sample")
        a, b = source["candidate"], shared["candidate"]
        fig.text(left, .818, label + "    原生可评域", color=ink, fontsize=9.5, weight="bold")
        fig.text(left, .778, f'{a["reference"]:,} 个参考格次，其中弱火 {a["weak_reference"]:,} 个',
                 color=gray, fontsize=7.5)
        ax = fig.add_axes([left, .382, .46, .318])
        ax.set_xlim(0, 1)
        ax.set_ylim(len(methods)-.5, -.5)
        ax.set_axis_off()
        for x, header in ((0., "检测方法"), (.49, "同格"), (.655, "一格内"), (.805, "弱火"), (.995, "告警‰")):
            ax.text(x, -.95, header, ha="right" if x else "left", color=gray, fontsize=7.2, va="center")
        peak = max(1, max(source[k]["exact"] for k, _ in methods))
        for i, (k, caption) in enumerate(methods):
            r = source[k]
            highlight = k == "candidate"
            color = teal if highlight else ink
            if highlight:
                ax.axhspan(i-.47, i+.47, color="#E1F1ED")
            ax.barh(i, .18*r["exact"]/peak, height=.4, left=.31,
                    color="#A2D8CE" if highlight else "#DCE7EE")
            style = dict(va="center", fontsize=7.4, weight="bold" if highlight else "normal")
            ax.text(0., i, caption, color=color, **style)
            for x, key in ((.49, "exact"), (.655, "one_cell"), (.805, "weak_exact")):
                ax.text(x, i, f"{r[key]:,}", color=color, ha="right", **style)
            rate = r["background_rate"]
            ax.text(.995, i, "—" if rate is None else f"{1000 * rate:.2f}",
                    color=rust if rate is not None and rate > .001 else color, ha="right", **style)
        fig.text(left, .328, label + "    FHS 共同可评域", color=ink, fontsize=9, weight="bold")
        fig.text(left, .284, f'同格命中，分母 {b["reference"]:,}    ·    背景告警，分母 {b["background"]:,}',
                 color=gray, fontsize=7.3)
        for y, method, caption, color in ((.234, "fhs", "官方 FHS", ink), (.19, "candidate", "本轮候选", teal)):
            r = shared[method]
            fig.text(left, y, caption, color=color, fontsize=8)
            fig.text(left + .22, y, f'{r["exact"]:,} 个命中', color=color, fontsize=8, ha="right")
            fig.text(left + .458, y, f'{r["background_alerts"]:,} 次背景告警', color=color, fontsize=8, ha="right")
    fig.text(.025, .116, "同格、邻格和弱火列为命中数。浅色条在各自昼夜组内比较同格数。橙色标注超过每千背景格次 1 次的告警率。",
             color=gray, fontsize=7.1)
    fig.text(.025, .073, "弱火为 VIIRS 同平台同分钟聚合 FRP < 10 MW。背景来自极轨目录排除，未核实为无火。", color=gray, fontsize=7.1)
    fig.text(.025, .03, "窗口按参考点预选并加入邻近对照。下方共同域增加 FHS 质量筛选，实际告警量可能不同。", color=gray, fontsize=7.1)
    return fig


def month_data(root):
    """Read the two completed March receipts and reconcile their denominators before plotting."""
    plan = root.parent / "module2/march_transfer_windows.json"
    digest = sha256(plan)
    regions, comparisons = [], []
    controls = (("baseline", "物理基线"), ("protected", "前轮局地模型"), ("earlier", "早期锁定模型"),
                ("adaptive", "自适应热异常"), ("image_unet", "图像 U-Net"), ("fhs", "官方 FHS"))
    for phase, subdir, label in (("day", "daylight", "白天"), ("night", "night_consensus", "夜间")):
        folder = root / subdir / "march"
        receipt = json.loads((folder / "audit.json").read_bytes())
        if (receipt["phase"] != phase or receipt["independent"] is not False
                or receipt["plan_sha256"] != digest or not receipt["tables_sha256"]
                or any(sha256(folder / name) != h for name, h in receipt["tables_sha256"].items())):
            raise ValueError("Changed or incomplete retrospective report")
        with (folder / "pooled.csv").open(encoding="utf8", newline="") as stream:
            rows = {(r["group"], r["method"]): r for r in csv.DictReader(stream) if r["domain"] == "native"}
        for group, area in (("north", "高纬"), ("se_asia", "东南亚")):
            counts = receipt["coverage"][group]
            c, p = rows.get((group, "candidate")), rows.get((group, "baseline"))
            if c is None or p is None:
                if counts["status"].get("scored"):
                    raise ValueError("Missing scored region")
                values = None
            else:
                if any(c[k] != p[k] for k in ("eligible", "reference", "background", "weak_reference")):
                    raise ValueError("Unequal regional support")
                values = {k: int(c[k]) for k in ("reference", "exact", "weak_exact", "weak_reference",
                                                  "background", "background_alerts")}
                values["physical"] = int(p["exact"])
            regions.append((label, area, counts["cores"], counts["nonempty_common_cores"], values))
        comparisons_for_phase = [(method, name, receipt["matched"].get(method, {})) for method, name in controls]
        if phase == "day" and "optical_at_fhs" in receipt:
            comparisons_for_phase.append(("fhs", "光学对 FHS", receipt["optical_at_fhs"]))
        for method, name, paired in comparisons_for_phase:
            metrics = paired.get("methods")
            if not metrics:
                comparisons.append((label, name, None, None, None, None, None))
                continue
            a, b = metrics["candidate"], metrics[method]
            if a["alerts"] != b["alerts"] or a["reference"] != b["reference"]:
                raise ValueError("Mismatched workload or reference")
            diff = paired["paired_differences"][method]["rates"]["exact_recall"]
            ci = diff["ci95"]
            comparisons.append((label, name, a["alerts"], a["exact"], b["exact"],
                                None if diff["estimate"] is None else 100 * diff["estimate"],
                                None if ci is None else [100*x for x in ci]))
    return regions, comparisons


def month_plot(root):
    from matplotlib.ticker import MaxNLocator

    regions, pairs = month_data(root)
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Microsoft YaHei", "Arial"],
                         "axes.unicode_minus": False})
    ink, muted, teal, rust = "#183542", "#536D7A", "#006A68", "#A53918"
    fig = Figure(figsize=(7.2, 6.35), facecolor="white")

    def text(x, y, s, size=7.6, color=ink, bold=False, align="left"):
        fig.text(x, y, s, fontsize=size, color=color, va="center", ha=align, weight="bold" if bold else "normal")

    text(.028, .953, "FY-4B  原生火点识别   /   2024 年 3 月回顾检验", 13, ink, True)
    text(.028, .907, "3 月 19–28 日    ·    S-NPP VIIRS 参考    ·    此前已检查过的月份，不用于独立验收", 8.2, muted)
    text(.028, .847, "A   固定阈值下的观测覆盖与同格命中", 9.3, ink, True)
    columns = (.028, .224, .367, .488, .646, .815, .968)
    for i, name in enumerate(("时段与区域", "登记核心", "FHS 可比核心", "参考格次", "本轮 / 物理", "弱火命中 / 总数", "背景告警率")):
        text(columns[i], .802, name, 7.3, muted, align="right" if i else "left")
    for i, (label, area, n, comparable, r) in enumerate(regions):
        y = .762 - .037*i
        text(columns[0], y, f"{label}   {area}")
        text(columns[1], y, str(n), align="right")
        text(columns[2], y, str(comparable), color=rust if not comparable else ink, align="right")
        text(columns[3], y, f"{r['reference']:,}" if r else "0", align="right")
        text(columns[4], y, f"{r['exact']} / {r['physical']}" if r and r["reference"] else "—",
             color=teal, bold=True, align="right")
        text(columns[5], y, f"{r['weak_exact']} / {r['weak_reference']:,}" if r and r["weak_reference"] else "—",
             align="right")
        rate = r["background_alerts"] / r["background"] if r and r["background"] else None
        text(columns[6], y, f"{rate:.3%}" if rate is not None else "—",
             color=rust if rate is not None and rate > .001 else ink, align="right")
    text(.028, .592, "B   同一核心内匹配告警数后的同格召回差", 9.3, ink, True)
    for x, title, align in ((.028, "时段", "left"), (.112, "对照方法", "left"), (.337, "告警数", "right"),
                            (.473, "本轮 / 对照", "right"), (.605, "差值", "right"), (.804, "差值与 95% 区间（百分点）", "center")):
        text(x, .55, title, 7.2, muted, align=align)
    ax = fig.add_axes([.636, .166, .33, .36])
    first_night = next(i for i, r in enumerate(pairs) if r[0] == "夜间")
    offsets = [i + (.6 if i >= first_night else 0.) for i in range(len(pairs))]
    ax.set_ylim(offsets[-1]+.5, -.5)
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    ax.axvline(0, color="#93A7AF", lw=.7, zorder=0)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.tick_params(axis="x", length=2, pad=2, labelsize=6.6, colors=muted)
    for offset, (label, name, alarms, hits, reference_hits, diff, ci) in zip(offsets, pairs, strict=True):
        y = .526 - .36*(offset+.5)/(offsets[-1]+1)
        color = teal if label == "白天" else ink
        if offset in (0, offsets[first_night]):
            text(.028, y, label, 7.3, color, True)
        text(.112, y, name, 7.1, color, "FHS" in name)
        text(.337, y, f"{alarms:,}" if alarms is not None else "—", 7.3, color, align="right")
        text(.473, y, f"{hits} / {reference_hits}" if diff is not None else "—", 7.3, color, align="right")
        text(.605, y, f"{diff:+.2f}" if diff is not None else "—", 7.3, color, True, "right")
        if diff is not None:
            if ci is not None:
                ax.plot(ci, [offset]*2, color=color, lw=1.2, solid_capstyle="round")
            ax.plot(diff, offset, "o", color=color, markersize=4.5, mec="white", mew=.45)
    ax.margins(x=.08)
    text(.028, .093, "横线为按 UTC 日期配对重采样的区间。光学行单列次要模型，其余行使用主候选。夜间 FHS 仅东南亚可比。", 7.1, muted)
    text(.028, .055, "弱火为 FRP 低于 10 MW 的参考格次。橙色表示没有共同域或背景告警率超过 0.1%。背景告警未经地面核实。", 7.1, muted)
    return fig


def spectral_scores(fields, phase, frozen):
    """Post-diagnostic sensitivity only. Return scores before the common-domain and K masks."""
    from scipy.ndimage import maximum_filter
    from . import fire_ranking, heat_localization
    from .rule import parent_to_child, space_background

    valid = fields["eligible"]
    t = fields["fine"][0]*20 + 295
    btd = t - parent_to_child(fields["coarse"][0]*20 + 285)
    _, pulse, sustained, peak = heat_localization.footprint(fields, phase)
    background = space_background(t, valid, valid)[0]
    heat = np.where(valid & np.isfinite(background), t-background, 0.)

    def rank(x):
        return fire_ranking.relative(x, valid)

    def suppress(x, weight):
        neighbor = maximum_filter(np.where(valid, x, -np.inf), 3, mode="constant", cval=-np.inf)
        return x - weight*np.where(valid, neighbor-x, 0.)

    primary, p, color, time = map(rank, (frozen, peak, btd, sustained))
    base = primary + p
    gate = 32.*(heat >= 4)
    clipped = .5*np.clip(btd, 0, 16)
    offsets = dict(color=color, contrast=rank(heat + .5*btd), amplitude=clipped)
    maps = dict(color_peak=base, gate=primary+gate, peak_gate=base+gate,
                smooth=base+np.clip((heat-4)/2, -2, 2), boost=primary+clipped+.5*p,
                half=primary+.5*(p+color), direct=base+clipped, aware=primary+rank(np.minimum(heat, 10)+btd),
                shape=suppress(base, .5), excess=base+rank(heat), saturated=base+np.clip(btd-5, -2, 3),
                center_pulse=primary+.5*(p+rank(pulse)), center_time=primary+.5*(p+time),
                soft=primary+rank(peak+btd))
    for label, added in offsets.items():
        for lag in (0., .25, .5):
            score = primary + (1-lag)*p + lag*time + .5*added
            for weight in (0., .25, .5, 1.):
                maps[f"{label}_t{lag:g}_s{weight:g}"] = suppress(score, weight)
    return {name: np.where(valid, score, -np.inf) for name, score in maps.items()}


def spectral_sensitivity(root):
    """Expose the whole search, including the effect of leaving out each UTC date."""
    from collections import Counter, defaultdict
    from . import operating_audit as audit
    from module2 import ranking_replay as replay

    previous = root / "native/ranking.json"
    earlier = replay.read(previous)
    if (earlier["independent"] or earlier["paired"] != sha256(root / "native/paired.json")
            or earlier["evaluation"] != sha256(Path(audit.__file__))):
        raise ValueError("Need the original retrospective ranking evidence")
    groups, used = defaultdict(list), set()
    response = defaultdict(lambda: defaultdict(Counter))
    focus = "color_t0_s0"
    for key, case, path, digest in replay.checkpoints(root):
        if not case["common"]["alarms"]["fhs"]:
            groups[key].append((case, None))
            continue
        a = replay.verified(path, digest)
        if sha256(path) != earlier["cache"][path.name]:
            raise ValueError("Ranking cache changed")
        used.add(path.name)
        domain = a["common"]
        positive, background = domain & a["positive"], domain & a["background"]
        for threshold in (1, 2, 4, 6):
            active = domain & np.isfinite(a["spatial"]) & (a["fine"][1]*8 >= threshold)
            response[key][str(threshold)].update(
                reference=int(positive.sum()), background=int(background.sum()), alarms=int(active.sum()),
                exact=int((active & positive).sum()), background_alerts=int((active & background).sum()))
        fields = {k: a[k] for k in ("eligible", "fine", "coarse", "edge", "spatial", "temporal")}
        if case["phase"] == "day":
            fields["reflectance"] = a["reflectance"]
        maps = spectral_scores(fields, case["phase"], a["frozen_score"])
        groups[key].append((case, audit.ranking_case(case, a, maps, tuple(maps))))
    if used != set(earlier["cache"]) or not used:
        raise ValueError("Incomplete matched sample")
    panels = {}
    for key, rows in groups.items():
        cases = [row or audit.ranking_case(c, None, None, tuple(maps)) for c, row in rows]
        result = audit.rank_comparison(cases, focus)
        methods = result["methods"]
        for name in ("fhs", "color_peak"):
            if methods[name] != earlier["panels"][key]["methods"][name]:
                raise ValueError("Different prior spectral control")
        fhs = methods["fhs"]
        summary = {}
        for name, m in methods.items():
            margin = m["exact"] - fhs["exact"]
            leave = [margin - day[name][1] + day["fhs"][1] for day in result["dates"].values()]
            summary[name] = dict(exact=m["exact"], one_cell=m["one_cell"], background_alerts=m["background_alerts"],
                                 weak_exact=m["weak_exact"], edge_exact=m["edge_exact"],
                                 leave_date_out_range=[min(leave), max(leave)])
        regions = {}
        for region in ("north", "se_asia"):
            sub = audit.rank_comparison([c for c in cases if c["region"] == region], focus)
            regions[region] = {k: sub["methods"][k] for k in (focus, "fhs")}
        if any(t["reference"] != fhs["reference"] - earlier["panels"][key]["losses"]["zero_budget"]
               for t in response[key].values()):
            raise ValueError("Inconsistent positive-budget reference counts")
        panels[key] = dict(comparison=summary, regions=regions, thermal_thresholds=response[key],
            methods={k: methods[k] for k in (focus, "fhs")}, paired=result["paired_differences"]["fhs"],
            daily={date: {k: day[k] for k in (focus, "fhs")} for date, day in result["dates"].items()})
        print(key, focus, summary[focus], "FHS", summary["fhs"], flush=True)
    return dict(independent=False, exploratory=True, focus=focus, parent=sha256(previous),
                source=sha256(Path(__file__)), panels=panels, date_fields=earlier["date_fields"],
                thermal_threshold_scope="K positive cores only, common domain. Thresholds (kelvins) on the "
                "detector's C07 spatial anomaly alone. No quota, no decisions on missing background. "
                "These data differ from the clear-sky single-band diagnostic on all native references.",
                interpretation="Focus chosen after seeing March outcomes. Exact leave-out differences are "
                "candidate minus FHS. No blind inference or multiplicity adjustment. No change to defaults.")


def capacity_data(root):
    """Bind the figure to the two frozen calibrations and recheck all ten UTC dates."""
    folder = root / "native"
    report = json.loads((folder/"alert_capacity.json").read_bytes())
    for name, filename in (("lock","consensus_lock"), ("calibration","reliability_lock"),
                           ("prior","response"), ("reference","paired")):
        if report[name] != sha256(folder/(filename+".json")):
            raise ValueError("Alert comparison inputs changed")
    if report["independent"]:
        raise ValueError("Expected retrospective panels")
    rows = []
    for sensor in ("S-NPP", "NOAA-20"):
        panel = report["panels"][sensor+"_night"]
        previous = panel["native"]["methods"]
        old, new = previous["released"], previous["prefer_weak"]
        days = panel["native"]["weak"]["daily"]
        if sorted(days) != [f"2024-03-{i:02d}" for i in range(19,29)]:
            raise ValueError("Incomplete daily sequence")
        diff = [days[k]["prefer_weak"]-days[k]["released"] for k in sorted(days)]
        if (old["alerts"] != new["alerts"] or sum(diff) != new["weak_exact"]-old["weak_exact"]
                or old["weak_reference"] != new["weak_reference"]):
            raise ValueError("Inconsistent weak-fire comparison")
        measured = panel["fhs"]["methods"]
        fhs, candidate = measured["fhs"], measured["prefer_weak"]
        cap = panel["fhs"]["capacity"]["totals"]
        upper = [cap[f"k{i}_exact"] for i in (1,2,4,8)] + [cap["all_cells"]]
        if (not fhs["alerts"] == candidate["alerts"] == cap["alerts"]
                or upper != sorted(upper) or not upper[-1] <= cap["alerts"]
                or cap["control"] != fhs["exact"] or fhs["reference"] != candidate["reference"]):
            raise ValueError("Inconsistent official budget or capacity")
        rows.append((sensor, old, new, diff, fhs, candidate, upper))
    return rows


def capacity_plot(root):
    from matplotlib.lines import Line2D

    rows = capacity_data(root)
    mpl.rcParams.update({"font.family":"sans-serif", "font.sans-serif":["Microsoft YaHei","Arial"],
                         "axes.unicode_minus":False})
    ink, muted, teal, orange, rule = "#152F3C", "#466370", "#006F68", "#AD4627", "#C4D4D8"
    fig = Figure(figsize=(7.2, 6.1), facecolor="white")

    def text(x,y,value,size=8.,color=ink,weight="normal",ha="left"):
        fig.text(x, y, value, fontsize=size, color=color, weight=weight, ha=ha, va="center")

    text(.035,.95,"夜间弱火检出增加，但在 FHS 名额下仍有差距",13.,ink,"bold")
    text(.035,.902,"FY-4B AGRI  ·  原生 2 km  ·  2024 年 3 月 19–28 日回顾  ·  两组 VIIRS 过境分别评价",8.2,muted)
    text(.035,.839,"A    保持旧版每窗告警数时，每天多命中多少个弱火格次？",9.6,ink,"bold")
    text(.035,.792,"弱火偏好方案减去旧版，FRP < 10 MW。每个数字对应一个 UTC 日期。",7.7,muted)
    for i,(sensor,old,new,diff,_,_,_) in enumerate(rows):
        y = .69 - i*.114
        text(.04,y+.016,sensor,9.,ink,"bold")
        text(.04,y-.022,f'每方 {old["alerts"]} 次告警',7.1,muted)
        for j,value in enumerate(diff):
            x = .275 + j*.054
            if not i:
                text(x,.756,str(19+j),7.1,muted,ha="center")
            color = teal if value>0 else orange if value<0 else muted
            text(x,y, f"{value:+d}" if value else "0",8.5,color,"bold" if value else "normal","center")
            fig.add_artist(Line2D([x-.017,x+.017], [y-.034]*2,
                           transform=fig.transFigure, lw=1+abs(value)*.65, color=color if value else rule))
        text(.963,y+.012,f'{old["weak_exact"]} → {new["weak_exact"]}',10.,teal,"bold","right")
        text(.963,y-.028,f'弱火参考 {old["weak_reference"]:,}',7.1,muted,ha="right")
    text(.035,.465,"B    换成 FHS 每窗名额后，全部火点的实测命中与理想上限",9.6,ink,"bold")
    for i,(sensor,_,_,_,fhs,candidate,upper) in enumerate(rows):
        x = .077 + i*.49
        text(x,.41,f'{sensor}    每方 {fhs["alerts"]} 次告警',8.6,ink,"bold")
        ax = fig.add_axes([x,.181,.388,.198])
        ax.set_xlim(-.55,6.55)
        ax.set_ylim(0,33)
        ax.set_yticks([0,10,20,30])
        ax.tick_params(length=0,pad=4,labelsize=7.3,colors=muted)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.spines["bottom"].set_color(rule)
        ax.bar([0,1], [candidate["exact"],fhs["exact"]], width=.58,color=[teal,orange],zorder=2)
        ax.axvline(1.5,color=rule,lw=.8)
        ax.plot(range(2,7),upper,marker="o",ms=4.,mfc="white",lw=1.,color=muted,ls="--")
        ax.set_xticks(range(7),["本轮","FHS","K","2K","4K","8K","全域"])
        for j,hits in enumerate([candidate["exact"],fhs["exact"],*upper]):
            ax.text(j,hits+1.3,str(hits),color=[teal,orange][j] if j<2 else ink,
                    ha="center", va="bottom", fontsize=7.6, weight="bold" if j<2 else "normal")
    text(.035,.098,"实柱为同格命中。虚线为已知参考答案时的上限。K 是每窗 FHS 告警数，扩展候选池时最终仍只报 K 个。",7.2,muted)
    text(.035,.054,"候选池取六路各自前 K 到 8K 名的并集。全域允许从共同有效格中任选。夜间 FHS 对照仅覆盖东南亚。",7.2,muted)
    return fig


# Academic Figure Skill: native-grid schematic and paired recall intervals use cross-type styling.
def shortlist_figure(root, flow):
    """Two 183 mm, single-purpose figures from the locked selection and paired comparison."""
    from matplotlib.patches import Rectangle, FancyArrowPatch

    data = root/"native"
    lock = data/"shortlist_lock.json"
    record = json.loads((data/"shortlist.json").read_bytes())
    if (record["lock"] != sha256(lock) or record["independent"] or
            any(p["selected"] != "vote" for p in json.loads(lock.read_bytes())["phases"].values())):
        raise ValueError("These figures describe only the locked retrospective vote")
    mpl.rcParams.update({"font.family":"sans-serif", "font.sans-serif":["Microsoft YaHei", "Arial"],
                         "axes.unicode_minus":False, "font.size":8})
    ink, gray, line = "#182E40", "#445D6D", "#C3D1DA"
    blue, copper, paper = "#165D96", "#AB4725", "#EDF4F9"
    height = 177 if flow else 155
    fig = Figure(figsize=(183/25.4, height/25.4), facecolor="white")
    ax = fig.add_axes([0,0,1,1], xlim=(0,183), ylim=(height,0))
    ax.set_axis_off()

    def txt(x, y, s, size=7.4, color=ink, bold=False, align="left"):
        ax.text(x, y, s, size=size, color=color, ha=align, va="center",
                fontweight="bold" if bold else "normal", linespacing=1.42)

    def rule(x, y, x2, y2, color=line, width=.65):
        ax.plot([x,x2], [y,y2], color=color, lw=width, solid_capstyle="round")

    def arrow(x, y, x2, y2):
        ax.add_patch(FancyArrowPatch((x,y), (x2,y2), arrowstyle="-|>", mutation_scale=8,
                                     shrinkA=0, shrinkB=0, color=gray, linewidth=.8))

    def heading(y, letter, caption):
        txt(6,y,letter,10,blue,True)
        txt(13,y,caption,9.2,ink,True)

    def band(x, y, w, h):
        ax.add_patch(Rectangle((x,y),w,h,facecolor=paper,edgecolor="none",zorder=-1))

    if flow:
        txt(6,7,"FY-4B 原生火点识别与同额评价",13,ink,True)
        txt(177,7,"AGRI   /   2 km   /   15 min",8,blue,True,"right")
        rule(6,13,177,13,ink,.9)
        heading(20,"a","从同一扫描和历史观测提取热异常")
        columns = (6,66,126)
        for x, title, detail in zip(columns, ("卫星观测","质量筛选与分块","同位置时间序列"),
                ("2 km   C07 与白天反射率\n4 km   C07、C13 与云掩膜",
                 "晴空内陆、有效辐射与几何\n128 × 128 格核心，外扩 16 格",
                 "历史缺测单独标记")):
            txt(x,28,title,8.3,blue,True)
            txt(x,37 if x<126 else 42,detail,7.15)
        arrow(54,35,62,35)
        arrow(114,35,122,35)
        rule(128,33,174,33,blue)
        for j, label in enumerate(("−60","−45","−30","−15","0 min")):
            x = 128+11.45*j
            ax.plot(x,33,"o",ms=4,mec=blue,mfc=blue if j==4 else "white",mew=.85)
            txt(x,37,label,6.65,gray,align="center")
        rule(6,47,86,47)
        rule(97,47,177,47)
        arrow(91.5,44,91.5,50)
        heading(54,"b","在完整观测窗内并行计算六路分数")
        branches = (("01   昼夜基础评分","白天校正反射，夜间增强热峰"),
                    ("02   热点位置评分","梯度提升树比较中心与邻域"),
                    ("03   时序卷积","融合五个时次与空间纹理"),
                    ("04   时空组合","白天联合排序，夜间修正增量"),
                    ("05   当前匹配滤波","3 × 3 热异常与局地温差"),
                    ("06   时空匹配滤波","加入历史残差，缺测回退"))
        for j,(title,description) in enumerate(branches):
            x, y = columns[j%3], 61+(j//3)*15
            rule(x,y,x+51,y,blue,1.)
            txt(x,y+4,title,7.8,ink,True)
            txt(x,y+9,description,7.05,gray)
        for x in (31.5,91.5,151.5):
            rule(x,89,x,92,gray)
        rule(31.5,92,151.5,92,gray)
        arrow(91.5,92,91.5,96)
        heading(99,"c","每个核心从候选并集中选出 K 个位置")
        band(6,105,171,20)
        for x,title,detail in zip((10,69,130),("各路取前 8K 名","合并同格候选","按得分取前 K 名"),
                ("按有效格数截断","六路 K / (K + 名次) 取均值","并列按行列顺序选取")):
            txt(x,111,title,8.2,blue,True)
            txt(x,118,detail,7.05,ink)
        arrow(54,115,63,115)
        arrow(116,115,125,115)
        txt(6,131,"原生预测",7.5,blue,True)
        txt(26,131,"K 来自原检测器。先在固定核心选点，再裁剪请求范围。")
        txt(6,137,"同额回放",7.5,copper,True)
        txt(26,137,"K 为共同域内的 FHS 告警数。只传数量，官方告警位置不参与排序。")
        rule(6,143,86,143)
        rule(97,143,177,143)
        arrow(91.5,140,91.5,146)
        heading(150,"d","两套告警分别匹配两类极轨参考")
        txt(6,158,"本算法   /   官方 FHS",8,ink,True)
        arrow(46,158,57,158)
        txt(61,158,"逐行配时，容差 ±450 秒",7.5)
        arrow(105,158,115,158)
        txt(119,158,"VIIRS 与 MODIS 分开计分",7.6,blue,True)
        txt(6,168,"同格计数检验落点。一格内采用同一扫描跨核心一对一匹配。零名额核心保留参考分母。",7.35,gray)
        return fig

    txt(6,7,"同等告警数量下的火点命中",13,ink,True)
    txt(177,7,"2024 年  /  已使用窗口回顾",8,gray,True,"right")
    txt(6,15,"计数均为格次。蓝色为本算法，棕色为 FHS。弱火按 VIIRS 火辐射功率低于 10 MW 划分。",7.6,gray)
    rule(6,20,177,20,ink,.9)
    heading(27,"a","VIIRS 同格召回率差及配对区间")
    txt(177,27,"本算法减去 FHS，单位为百分点",7.2,gray,False,"right")
    keys = ("S-NPP_day","NOAA-20_day","S-NPP_night","NOAA-20_night","season_day","season_night")
    labels = ("S-NPP    白天","NOAA-20    白天","S-NPP    夜间","NOAA-20    夜间","S-NPP    白天","S-NPP    夜间")
    def pair(x,y,a,b):
        txt(x-1.5,y,str(a),7.65,blue,True,"right")
        txt(x,y,"/",6.6,gray,align="center")
        txt(x+1.5,y,str(b),7.65,copper,True)
    def scale(v):
        return 145 + 23*v
    for x,s in ((6,"VIIRS 过境组"),(39,"参考格次"),(54,"告警数"),(70,"同格"),(88,"弱火同格"),(106,"一格内"),(147,"召回率差与 95% 区间")):
        txt(x,35,s,7.15,gray,True,"left" if x==6 else "center")
    band(5,39,173,6.8)
    band(5,82,173,6.8)
    txt(7,42.4,"3 月 19–28 日     回顾窗口，未用于本轮拟合",7.1,ink,True)
    txt(7,85.4,"4 月 26–30 日与 7 月 5–9 日     含训练、校准和开发日期",7.1,ink,True)
    for y0,y1 in ((46,81),(89,106)):
        rule(scale(0),y0,scale(0),y1,gray,.6)
    for j,(key,y) in enumerate(zip(keys,(50,59,68,77,93,102))):
        p = record["panels"][key]["fhs"]
        a,b = (p["methods"][k] for k in ("vote","fhs"))
        if (p["selected"] != "vote" or a["alerts"] != b["alerts"] or a["reference"] != b["reference"]
                or a["modis_reference"] != b["modis_reference"] or p["audit"]["alerts"] != a["alerts"]):
            raise ValueError("Inconsistent paired totals")
        txt(6,y,labels[j],7.25)
        txt(39,y,f'{a["reference"]:,}',7.6,align="center")
        txt(54,y,str(a["alerts"]),7.6,align="center")
        for x,key2 in ((70,"exact"),(88,"weak_exact"),(106,"one_cell")):
            pair(x,y,a[key2],b[key2])
        delta = p["paired"]["exact_recall"]
        lo,mid,hi = (100*t for t in (delta["ci95"][0],delta["estimate"],delta["ci95"][1]))
        if not -1 <= lo <= mid <= hi <= 1.4 or not np.isclose(mid,100*(a["exact"]-b["exact"])/a["reference"]):
            raise ValueError("Invalid paired interval")
        rule(scale(lo),y,scale(hi),y,gray,1.05)
        ax.plot(scale(mid),y,"o",ms=4.8,mec="white",mew=.55,mfc=blue if mid>=0 else copper)
    rule(scale(-1),107,177,107)
    for value in (-1,-.5,0,.5,1):
        rule(scale(value),107,scale(value),108.2,gray)
        txt(scale(value),111,f"{value:g}",6.85,gray,align="center")
    rule(6,116,177,116,ink)
    heading(122,"b","高置信 MODIS 同格命中")
    for j,(key,label) in enumerate((("S-NPP_day","3 月白天"),("season_day","7 月 6 日白天"),("season_night","7 月 8 日夜间"))):
        methods = record["panels"][key]["fhs"]["methods"]
        a,b = methods["vote"],methods["fhs"]
        x = 6 + j*58
        txt(x,130,label,7.35,ink,True)
        txt(x,136,f'参考 {a["modis_reference"]} 格次',7.15,gray)
        pair(x+39,133,a["modis_exact"],b["modis_exact"])
    txt(6,144,"三月的 7 个 MODIS 参考均在零名额核心。其余三月分组没有共同域内的 MODIS 参考。",7.05,gray)
    txt(6,150,"按 UTC 日期配对重采样 2,000 次，各组区间均包含零。不同过境组可能覆盖相同火场，不能相加。",7.05,gray)
    return fig


def main():
    from .operating_audit import adjacent_evidence, dense_screen, low_background_profile, native_review, night_budgets

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--regional", action="store_true")
    mode.add_argument("--thermal", action="store_true")
    mode.add_argument("--seasonal", action="store_true")
    mode.add_argument("--march", action="store_true")
    mode.add_argument("--night-budgets", action="store_true")
    mode.add_argument("--low-background-profile", type=Path, metavar="CSV",
                      help="Use a verified threshold table to export the 300 ppm night-only inference profile")
    mode.add_argument("--adjacent-evidence", action="store_true")
    mode.add_argument("--dense-screen", action="store_true")
    mode.add_argument("--native-review", action="store_true")
    mode.add_argument("--native-stability", action="store_true")
    mode.add_argument("--ranking", action="store_true", help="Reproduce frozen native equal-budget rankings")
    mode.add_argument("--thermal-support", action="store_true", help="Measure C07 signal at native references")
    mode.add_argument("--spectral", action="store_true", help="Retrospective spectral sensitivity analysis")
    mode.add_argument("--capacity", action="store_true", help="Plot overnight detection and candidate limits")
    mode.add_argument("--shortlist-flow", action="store_true")
    mode.add_argument("--shortlist-comparison", action="store_true")
    mode.add_argument("--decision-counts", action="store_true")
    mode.add_argument("--screening", action="store_true")
    cli.add_argument("--refs", type=Path)
    cli.add_argument("--cloud-dir", type=Path)
    cli.add_argument("--archive", type=Path)
    cli.add_argument("--drop", type=Path)
    cli.add_argument("--land-zip", type=Path)
    cli.add_argument("--countries", type=Path)
    cli.add_argument("--catalog-root", type=Path)
    cli.add_argument("--verify-bytes", action="store_true")
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    if args.capacity or args.shortlist_flow or args.shortlist_comparison:
        name = "alert_capacity" if args.capacity else ("shortlist_flow" if args.shortlist_flow else "shortlist_comparison")
        path = args.output or args.root/"native"/(name+".png")
        if path.suffix.lower() != ".png" or path.exists():
            cli.error("Use a new PNG path")
        fig = capacity_plot(args.root) if args.capacity else shortlist_figure(args.root, args.shortlist_flow)
        fig.savefig(path, dpi=600, pil_kwargs={"compress_level":9})
        return
    if args.spectral:
        if not args.output or args.output.exists():
            cli.error("Need an unused spectral JSON")
        from .native_validation import save
        save(args.output, spectral_sensitivity(args.root))
        return
    if args.thermal_support:
        if not all((args.refs, args.archive, args.drop, args.output)) or args.output.exists():
            cli.error("Need --refs, --archive, --drop and an unused output JSON")
        from .native_validation import save
        from .operating_audit import thermal_support
        save(args.output, thermal_support(args))
        return
    if args.ranking:
        if not args.archive or not args.output or args.output.exists():
            cli.error("Need --archive and an unused ranking JSON")
        from .native_validation import save
        from .operating_audit import ranking_results
        save(args.output, ranking_results(args.root, args.archive))
        return
    if args.decision_counts:
        if not args.output or args.output.exists():
            cli.error("Need an unused output CSV")
        from .rule import write_records
        from .operating_audit import decision_counts
        write_records(args.output, decision_counts(args.root))
        return
    if args.native_stability:
        if not args.refs or not args.output or args.output.exists():
            cli.error("Need --refs and an unused output JSON")
        from .native_validation import save
        from .operating_audit import native_stability
        save(args.output, native_stability(args.root, args.refs))
        return
    if args.native_review:
        if not all((args.refs, args.archive, args.drop, args.output)) or args.output.exists():
            cli.error("Need --refs, --archive, --drop and an unused output CSV")
        from .rule import write_records
        write_records(args.output, native_review(args))
        return
    if args.dense_screen:
        if not all((args.refs, args.cloud_dir, args.land_zip, args.output)) or args.output.exists():
            cli.error("Need --refs, --cloud-dir, --land-zip and an unused --output CSV")
        from .rule import write_records
        write_records(args.output, dense_screen(args))
        return
    if args.adjacent_evidence:
        if not all((args.refs, args.archive, args.drop, args.cloud_dir, args.land_zip, args.countries,
                    args.output)) or args.output.exists():
            cli.error("Need the registered inputs and a new evidence CSV path")
        from .rule import write_records
        write_records(args.output, adjacent_evidence(args))
        return
    if args.low_background_profile:
        from .native_validation import save
        save(args.root / "low_background.json", low_background_profile(args.root, args.low_background_profile))
        return
    if args.night_budgets:
        if not all((args.refs, args.archive, args.drop, args.output)) or args.output.exists():
            cli.error("Need --refs, --archive, --drop and an unused --output CSV")
        from .rule import write_records
        write_records(args.output, night_budgets(args))
        return
    if args.screening:
        if not args.refs or not args.cloud_dir:
            cli.error("--screening requires --refs and --cloud-dir")
        screening, recovery = development_screening(args.root, args.refs, args.cloud_dir)
        for name, rows in (("development_screening", screening), ("cloud_recovery", recovery)):
            with (args.root / (name + ".csv")).open("x", newline="", encoding="utf8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        return
    if args.thermal or args.seasonal or args.march:
        filename, plot = (("march_transfer.png", month_plot) if args.march else
                          ("seasonal_comparison.png", seasonal_plot) if args.seasonal else
                          ("thermal_transfer.png", transfer_plot))
        path = args.root / filename
        if path.exists():
            cli.error("Transfer plot already exists")
        plot(args.root).savefig(path, dpi=600, pil_kwargs={"compress_level": 9})
        return
    if args.regional:
        pooled = region_results(args.root)
        figure, table = args.root / "regional_comparison.png", args.root / "regional_evaluation" / "pooled.csv"
    else:
        development, pooled = collect(args.root)
        figure, table = args.root / "native_comparison.png", args.root / "independent" / "pooled.csv"
    if figure.exists() or table.exists():
        cli.error("Use a destination without an existing comparison plot or pooled table")
    fig = regional_plot(pooled) if args.regional else render(development, pooled)
    fig.savefig(figure, dpi=600, pil_kwargs={"compress_level": 9})
    with table.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(pooled[0]))
        writer.writeheader()
        writer.writerows(pooled)


if __name__ == "__main__":
    main()
