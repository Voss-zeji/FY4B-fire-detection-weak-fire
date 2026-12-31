"""Historical same-cell scores for two independently thresholded models."""

import argparse
from collections import Counter, defaultdict
import csv
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

from module1.observations import FULL_SIZE
from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from . import coverage_data as data, fire_f1, report
from .coverage_figure import AUTO, GRID, INK, MUTED, _Page, _px


class ScorePage(_Page):
    def __init__(self, title="FY-4B fire detection at 2 km", height=119,
                 subtitle="19–28 March 2024   /   Historical VIIRS same-cell associations   /   Both models calibrated to the same F1 objective"):
        self.image = Image.new("RGB", (_px(183), _px(height)), "white")
        self.draw = ImageDraw.Draw(self.image)
        self.text(5, 6, title, 10, bold=True)
        self.text(5, 12, subtitle, 7, MUTED)
        self.line(5, 16, 178, 16)


def render(folder: Path) -> bytes:
    """Compare models calibrated to the same weighted F1 objective."""
    methods = ("recalibrated", "f1")
    scores = {}
    for filename in ("comparison.csv", "summary.csv"):
        with (folder / filename).open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["method"] in methods and row.get("phase", "pooled") == "pooled":
                    scores.setdefault((row["scope"], row["method"]), {}).update(row)

    page = ScorePage()
    old = "#526C92"
    page.dot(106, 6, old, 1.1)
    page.text(109, 6, "Recalibrated baseline", 7, old, bold=True)
    def diamond(x, y):
        page.draw.polygon([(_px(x + dx), _px(y + dy)) for dx, dy in
                           ((0, -1.35), (1.35, 0), (0, 1.35), (-1.35, 0))], fill=AUTO)

    diamond(150, 6)
    page.text(153, 6, "F1 model", 7, AUTO, bold=True)

    labels = ("Day", "Night", "Equal day/night", "All fires", "Weak fires",
              "Very weak fires", "Precision", "Recall")
    keys = ("day", "night", "macro", "all_f1", "weak_f1", "faint_f1",
            "faint_precision", "faint_recall")
    for index, (scope, title) in enumerate((("march", "All 312 windows"), ("spatial", "71 held-out windows"))):
        x = 44 + 70 * index
        page.text(x, 22, chr(97 + index) + "   " + title, 8, bold=True)
        page.text(x + 64, 22, "Δ (pp)", 6.5, MUTED, "rm")
        for tick in range(0, 16, 5):
            pos = x + tick * 3
            page.line(pos, 28, pos, 100, GRID)
            page.text(pos, 26, f"{tick}%", 6, MUTED, "mm")
        for i, key in enumerate(keys):
            y = 35 + 7 * i + 7 * (i // 3)
            if index == 0 and i in (0, 3, 6):
                heading = {0: "Weighted F1", 3: "Pooled F1", 6: "Very weak fires · pooled"}[i]
                page.text(5, y - 6, heading, 7, bold=True)
            if index == 0:
                page.text(5, y, labels[i], 7, INK, bold=i == 2)
            values = [float(scores.get((scope, m), {}).get(key) or "nan") for m in methods]
            left, right = (x + 300 * v for v in values)
            if all(map(isfinite, values)):
                delta = (values[1] - values[0]) * 100
                page.line(left, y, right, y, "#9AAAB3", .55)
                page.text(x + 64, y, f"{delta:+.2f}".replace("-", "−"), 7,
                          INK if delta >= 0 else "#A44C20", "rm", bold=i == 2)
            if isfinite(left):
                page.dot(left, y, old, 1.05)
            if isfinite(right):
                diamond(right, y)
    page.line(5, 103, 178, 103)
    page.text(5, 108, "Weighted F1 combines all fires (40%), weak fires (30%, FRP < 10 MW) and very weak fires (30%, FRP < 3 MW).", 7, MUTED)
    page.text(5, 114, "Day and night each contribute 50% to the equal-weight score. Δ gives the F1 model change in percentage points.", 7, MUTED)
    return page.png()


def paired_hits(root):
    """Link weak VIIRS cells by scan and native grid. Reference density is diagnostic only."""
    folder, store = fire_f1.folders(root)
    info = read(folder / "evaluation.json")
    prior = data.storage(root) / "march_scores.npz"
    lbl = data.storage(root).parent / "strata.json"
    split = data.output(root) / "split.json"
    plan = read(split)
    if (sha256(prior) != read(data.output(root) / "confirmation.json")["archive"]
            or sha256(store / "march.npz") != info["archive"]
            or sha256(split) != read(folder / "protocol.json")["split"]
            or sha256(lbl) != plan["inputs"][lbl.name]):
        raise ValueError("Different score archive or reference inventory")
    labels = read(lbl)["panels"]
    with np.load(prior, allow_pickle=False) as old, np.load(store / "march.npz", allow_pickle=False) as new:
        score, active = old["score"], new["issued"]
        valid = new["common"]
        for key in ("stamp", "phase", "row", "col", "common"):
            np.testing.assert_array_equal(old[key], new[key])
    samples = defaultdict(dict)
    windows = [z for z in plan["windows"] if z["role"] in ("spatial","march_other")]
    for i, z in enumerate(windows):
        c = z["case"]
        t, phase = c["scan_utc"], c["phase"]
        for cell, item in labels[c["key"]][t].items():
            if not item["common"] or not 0 < item["frp_mw"] < 10:
                continue
            row, col = divmod(int(cell), FULL_SIZE)
            y, x = row - c["core"]["row"], col - c["core"]["col"]
            if not (0 <= y < 128 and 0 <= x < 128 and valid[i,y,x]):
                continue
            scan = samples[phase,t]
            if (row,col) in scan:
                raise ValueError("Repeated native reference")
            old_hit = int(score[i,y,x] >= info["recalibrated"][phase])
            scan[row,col] = (z["role"], item["frp_mw"], old_hit, int(active[i,y,x]))
    groups = defaultdict(Counter)
    for (phase,_), scan in samples.items():
        points = list(scan)
        support = cKDTree(points).query_ball_point(points, 2, p=np.inf, return_length=True)
        for (role, mw, before, after), n in zip(scan.values(), support, strict=True):
            density = "isolated" if n == 1 else ("2-4" if n < 5 else "5+")
            for scope in ("march",role):
                for level in ("all", density):
                    group = groups[scope, phase, "<3" if mw < 3 else "3-10", level]
                    group.update(reference=1, old=before, new=after, both=before*after,
                                 added=max(0,after-before), lost=max(0,before-after), net=after-before)
    with (folder / "summary.csv").open(encoding="utf8") as stream:
        for r in csv.DictReader(stream):
            if r["phase"] == "pooled" or r["method"] not in ("f1", "recalibrated"):
                continue
            field = "new" if r["method"] == "f1" else "old"
            faint, low = (groups[r["scope"], r["phase"], g, "all"] for g in ("<3","3-10"))
            for k,v in (("ref","reference"),("tp",field)):
                if (faint[v] != int(r["faint_"+k]) or faint[v]+low[v] != int(r["weak_"+k])):
                    raise ValueError("Weak-reference totals disagree")
    return [dict(scope=s, phase=p, power=g, density=d, **v)
            for (s,p,g,d),v in sorted(groups.items()) if v]


def render_isolated(folder):
    """Show the matched-date evidence and the poorly transferring isolated subgroup."""
    def table(name):
        with (folder/(name+".csv")).open(encoding="utf8") as stream:
            return list(csv.DictReader(stream))
    rows = {(r["scope"],r["phase"],r["method"]):r for r in table("summary")}
    intervals = {(r["phase"],r["metric"]):r for r in table("intervals")}
    macro = {r["method"]:float(r["macro"]) for r in table("comparison") if r["scope"]=="march"}
    page = ScorePage("FY-4B detection of isolated low-power fires", 133,
                     "Historical VIIRS reference cells   /   2 km native grid   /   Same scan and cell   /   FRP below 3 MW for the very weak group")
    old, loss = "#526C92", "#A24424"
    page.text(5,22,"a   Changes in detection performance",8,bold=True)
    page.text(178,22,"19–28 March 2024   ·   312 windows",7,MUTED,"rm")
    for x,name in ((63,"Previous"),(83,"Updated"),(178,"Δ (pp)")):
        page.text(x,29,name,6.5,MUTED,"rm")
    for tick in range(5):
        x = 94 + 15*tick
        page.text(x,29,str(tick),6.5,MUTED,"mm")
        page.line(x,32,x,62)
    items = (("All-fire F1","all_f1"),("Very weak recall","faint_recall"),
             ("Isolated very weak recall","iso_recall"),("Day/night mean score","joint"))
    for j,(name,metric) in enumerate(items):
        y = 36 + 7.5*j
        total = metric=="joint"
        bounds = intervals["macro" if total else "pooled",metric]
        left,right = (macro[k] if total else float(rows["march","pooled",k][metric])
                      for k in ("f1","isolated"))
        delta = 100*(right-left)
        page.text(5,y,name,7,bold=metric=="iso_recall")
        page.text(63,y,f"{left:.2%}",7,old,"rm")
        page.text(83,y,f"{right:.2%}",7,AUTO,"rm",True)
        lo,hi = (94 + 1500*float(bounds[k]) for k in ("low","high"))
        page.line(lo,y,hi,y,AUTO,.4)
        for x in (lo,hi):
            page.line(x,y-.8,x,y+.8,AUTO,.3)
        page.dot(94+15*delta,y,AUTO,1.05)
        page.text(178,y,f"{delta:+.2f}",7,INK,"rm")
    page.line(5,65,178,65)
    page.text(5,70,"b   Isolated very weak reference cells detected",8,bold=True)
    for x,name in ((78,"References"),(103,"Previous"),(132,"Equal volume"),(159,"Updated"),(178,"Net")):
        page.text(x,77,name,6.5,MUTED,"rm")
    groups = (("2024   Day","march","day"),("2024   Night","march","night"),
              ("2024   Combined","march","pooled"),("2024   Held-out night subset","spatial","night"),
              ("2026   Native windows","native2026","pooled"))
    for j,(label,s,p) in enumerate(groups):
        y,bold = 83 + j*7, j==2
        prior,equal,current = (rows[s,p,m] for m in ("f1","same_count","isolated"))
        delta = int(current["iso_tp"])-int(prior["iso_tp"])
        if j==2:
            page.draw.rectangle((_px(4),_px(y-3),_px(179),_px(y+3)),fill="#E9F4F1")
        page.text(5,y,label,7,bold=bold)
        for x,v,color in ((78,prior["iso_ref"],INK),(103,prior["iso_tp"],old),
                          (132,equal["iso_tp"],MUTED),(159,current["iso_tp"],AUTO)):
            page.text(x,y,f"{int(v):,}",7,color,"rm",bold)
        page.text(178,y,format(delta,"+d").replace("-","−") if delta else "0",7,
                  loss if delta<0 else INK,"rm",bold)
    page.line(5,116,178,116)
    for i,line in enumerate((
        "Points show changes in percentage points (pp). Lines show descriptive 95% intervals from paired UTC-day resampling.",
        "Equal volume retains the previous alert count per window. The updated model uses frozen day and night thresholds.",
        "The 2024 subset is included in the total. The 18 native windows from 22–25 March 2026 use a separate evaluation domain.")):
        page.text(5,120+i*4.5,line,6.4,MUTED)
    return page.png()


def render_progress(folder):
    """Compare each proposed pair with the head combination still in force."""
    def table(name):
        with (folder / (name + ".csv")).open(encoding="utf8") as stream:
            return list(csv.DictReader(stream))
    for manifest in ("selection", "phases"):
        for name, digest in read(folder / (manifest + ".json"))["tables"].items():
            if sha256(folder / (name + ".csv")) != digest:
                raise ValueError("Training history changed")
    trials, pairs = table("rounds"), table("pairs")
    target = read(folder / "protocol.json")["gain"]
    entries = trials + pairs
    page = ScorePage("FY-4B thermal residuals and the F1 improvement target", 138,
                     "Same-cell VIIRS associations   /   Joint score = 40% all fires + 30% below 10 MW + 30% below 3 MW   /   Equal day and night weights")
    page.text(5,22,"a   Development gain over the last accepted model",8,bold=True)
    page.text(178,22,"Absolute F1 change",7,MUTED,"rm")
    trial_color, line_color = "#7692AA", "#A54D20"
    def ycoord(gain):
        return 49 - 2200*gain
    for mark in (-.005,0.,target):
        y = ycoord(mark)
        color = line_color if mark==target else MUTED
        page.text(16,y,f"{mark:+.3f}".replace("-","−") if mark else "0",6.3,color,"rm")
        page.line(18,y,178,y,color if mark==target else GRID,.26)
    pitch = 160 / len(entries)
    for i,entry in enumerate(entries):
        x = 18+(i+.5)*pitch
        ok = entry["passed"]=="True"
        color = AUTO if ok else trial_color
        if entry["delta"]:
            y = ycoord(float(entry["delta"]))
            page.line(x,49,x,y,color,3.2)
            if ok:
                page.text(x,y-2.5,f"+{float(entry['delta']):.4f}",6.2,AUTO,"mm",True)
        label = entry.get("round") or ("P" if entry["stage"]=="pair" else entry["attempt"])
        page.text(x,67,label,6.1,INK if not ok else AUTO,"mm",ok)
    for start, end, label in ((0,len(trials),"Shared models"),
                              (len(trials),len(trials)+1,"Pair"),
                              (len(trials)+1,len(entries),"Phase-specific fits")):
        page.line(18+start*pitch+.7,70,18+end*pitch-.7,70,GRID,.3)
        page.text(18+(start+end)*pitch/2,73,label,6.2,MUTED,"mm")
    page.text(5,80,"b   Frozen model comparisons",8,bold=True)
    for x,label in ((77,"Previous"),(98,"Updated"),(178,"Gain")):
        page.text(x,86,label,6.7,MUTED,"rm")
    rows = {(r["scope"],r["method"]):float(r["macro"]) for r in table("comparison")}
    items = [("Development",float(entries[0]["start"]),float(entries[-1]["retained"]))]
    for title,scope,method in (("March 2024","march","residual"),
            ("March 2024, equal volume","march","same_count"),("Spatial subset","spatial","residual"),
            ("March 2026","native2026","residual")):
        items.append((title,rows[scope,"isolated"],rows[scope,method]))
    for value in (0.,target,.01,.015):
        x = 107+value*3200
        page.text(x,86,f"{value:.3f}",6.1,line_color if value==target else MUTED,"mm")
        page.line(x,89,x,120,line_color if value==target else GRID,.24)
    for i,(label,before,after) in enumerate(items):
        dy = 92 + i*6.4
        delta = after-before
        page.text(5,dy,label,7,bold=i==0)
        page.text(77,dy,f"{before:.5f}",7,MUTED,"rm")
        page.text(98,dy,f"{after:.5f}",7,INK,"rm")
        page.line(107,dy,107+delta*3200,dy,trial_color,.6)
        page.dot(107+delta*3200,dy,AUTO if delta>=target else trial_color,1.05)
        page.text(178,dy,f"{delta:+.5f}",7,INK,"rm",bold=i==0)
    page.line(5,123,178,123)
    page.text(5,127,"The orange line marks +0.005. P pairs the day and night models selected on development data. Green bars indicate accepted updates.",6.5,MUTED)
    page.text(5,131.5,"Equal volume fixes each window's alert count. The spatial subset is included in March 2024. March 2026 uses a separate native domain.",6.5,MUTED)
    return page.png()


def night_offsets(root, folder, store, evidence):
    """Frozen positions only. A nearby association is never substituted for a same-cell hit."""
    from module1.compare import one_cell_hits
    from . import isolated_fire, thermal_residual
    path = store/"march.npz"
    metadata = thermal_residual.folders(root)[1]/"march.npz"
    if (sha256(path)!=evidence["archives"][path.name]
            or sha256(metadata)!=read(thermal_residual.folders(root)[0]/"evaluation.json")["archives"]["march.npz"]):
        raise ValueError("Different registration or scoring archive")
    split = read(data.output(root)/"split.json")
    panels = data.storage(root).parent/"strata.json"
    if sha256(panels)!=split["inputs"][panels.name]:
        raise ValueError("Changed reference power")
    label = read(panels)["panels"]
    cases,targets,roles = [],[],[]
    predictions = defaultdict(list)
    with np.load(metadata,allow_pickle=False) as meta, np.load(path,allow_pickle=False) as saved:
        common = meta["common"]
        windows = [r for r in split["windows"] if r["role"] in ("spatial","march_other")]
        for i,r in enumerate(windows):
            c = r["case"]
            if c["phase"]!="night":
                continue
            stamp,w = c["scan_utc"],c["core"]
            y = np.zeros_like(common[i],dtype=np.int8)
            for key,t in label[c["key"]][stamp].items():
                row,col = divmod(int(key),FULL_SIZE)
                a,b = row-w["row"],col-w["col"]
                if 0<=a<128 and 0<=b<128 and common[i,a,b]:
                    y[a,b] = 1+np.searchsorted([3.,10.],t["frp_mw"],side="right")
            cases.append(dict(c,window=w))
            targets.append(y)
            roles.append(r["role"])
            for k in ("p","b","q"):
                flag = common[i] & saved[f"{k}{i}"][16:144,16:144]
                predictions[stamp,k].extend((np.argwhere(flag)+[w["row"],w["col"]]).tolist())
    samples = defaultdict(list)
    for c,role,iso in zip(cases,roles,isolated_fire.isolated(cases,targets),strict=True):
        w = c["window"]
        samples[role,c["scan_utc"]].extend((np.argwhere(iso)+[w["row"],w["col"]]).tolist())
    with (folder/"burden.csv").open(encoding="utf8") as stream:
        burden = list(csv.DictReader(stream))
    result = []
    for (role,stamp),xy in sorted(samples.items()):
        group = [v for v in burden if v["scope"]==role and v["phase"]=="night" and v["scan_utc"]==stamp]
        totals = {k:sum(int(v[k]) for v in group) for k in group[0] if k.startswith("iso_")}
        if totals["iso_ref"]!=len(xy):
            raise ValueError("Different isolated reference support")
        for name,key in (("old","p"),("new","b"),("probe","q")):
            flags = predictions[stamp,key]
            exact = len(set(map(tuple,xy)) & set(map(tuple,flags)))
            if exact!=totals["iso_"+name]:
                raise ValueError("Changed exact association")
            totals["near_"+name] = one_cell_hits(np.asarray(xy),np.asarray(flags))
        result.append(dict(scope=role,scan=stamp,**totals))
    return result


def render_budget(folder, rows):
    """Disclose the selection gain and night transfer limits in one figure."""
    with (folder/"comparison.csv").open(encoding="utf8") as stream:
        macro = {(r["scope"],r["method"]):float(r["macro"]) for r in csv.DictReader(stream)}
    previous = read(folder/"protocol.json")["controls"]
    selected = read(folder/"selection.json")["selected"]
    def average(heads):
        return sum(h["dev"]["joint"] for h in heads.values())/2
    page = ScorePage("FY-4B fire detection under fixed alert budgets",129,
                     "Historical VIIRS associations   /   Same-scan 2 km cells   /   Each window retains the previous number of native alerts")
    color,loss = "#426D96","#A74E24"
    page.text(5,22,"a   Day/night mean of the weighted F1 score",8,bold=True)
    for x,label in ((71,"Previous"),(93,"Updated"),(178,"Change")):
        page.text(x,28,label,6.5,MUTED,"rm")
    for t in (-.005,0,.005):
        x=124+3800*t
        page.text(x,28,f"{t:+.3f}" if t else "0",6.5,MUTED,"mm")
        page.line(x,31,x,57,GRID if t!=.005 else AUTO,.2)
    stats = [("Development",average(previous),average(selected))]
    for label,k in (("March 2024","march"),("2024 spatial subset","spatial"),("March 2026","native2026")):
        stats.append((label,macro[k,"residual"],macro[k,"budget"]))
    for i,(label,old,new) in enumerate(stats):
        y=34+7*i
        delta = new-old
        style = loss if delta<0 else AUTO if delta>=.005 else color
        page.text(5,y,label,7,bold=i==0)
        page.text(71,y,f"{old:.5f}",7,INK,"rm")
        page.text(93,y,f"{new:.5f}",7,INK,"rm")
        page.line(124,y,124+3800*delta,y,style,.7)
        page.dot(124+3800*delta,y,style,1.1)
        page.text(178,y,f"{delta:+.5f}".replace("-","−"),7,style,"rm",True)
    page.line(5,61,178,61)
    page.text(5,67,"b   Isolated night references below 3 MW, March 2024",8,bold=True)
    labels = (("Same cell","iso_new"),("Within one cell","near_new"),("No alert slots","iso_no_quota"),
              ("Fewer than two valid lags","iso_lags_lt2"),("Local thermal excess > 1 K","iso_excess_gt1K"))
    for j,(title,scope) in enumerate((("Spatial subset","spatial"),("Other windows","march_other"))):
        records = [r for r in rows if r["scope"]==scope]
        total = sum(r["iso_ref"] for r in records)
        x = 50+66*j
        page.text(x,74,f"{title}   (n = {total})",7,INK,bold=True)
        for i,(label,k) in enumerate(labels):
            count = sum(r[k] for r in records)
            y=81+7*i
            if j==0:
                page.text(5,y,label,7)
            page.line(x,y,x+33,y,GRID,.5)
            if count:
                page.line(x,y,x+33*count/total,y,color if j else AUTO,1.3)
            page.text(x+61,y,f"{count}   ({count/total:.1%})",7,INK,"rm",i==0)
    page.line(5,115,178,115)
    page.text(5,120,"The +0.005 gate applies to development. Historical comparisons use the 2024 common domain and the 2026 native domain separately.",6.4,MUTED)
    page.text(5,125,"One-cell matches are a diagnostic only. Thermal excess measures the local C07 minus C13 temperature contrast above its background.",6.4,MUTED)
    return page.png()


def main(root, isolated=False, residual=False, budget=False):
    source = fire_f1
    if budget:
        from . import budget_fire as source
    elif residual:
        from . import thermal_residual as source
    elif isolated:
        from . import isolated_fire as source
    folder, store = source.folders(root)
    evidence = read(folder / "evaluation.json")
    for name in evidence["tables"]:
        if sha256(folder / (name+".csv")) != evidence["tables"][name]:
            raise ValueError("Changed comparison or summary")
    with TemporaryDirectory(dir=store) as work:
        tmp = Path(work)
        if budget:
            rows = night_offsets(root,folder,store,evidence)
            report.write(tmp, "night_offsets",rows)
            (tmp / "comparison.png").write_bytes(render_budget(folder,rows))
        elif not isolated and not residual:
            report.write(tmp, "paired_hits", paired_hits(root))
        if not budget:
            plot = render_progress if residual else render_isolated if isolated else render
            (tmp / "comparison.png").write_bytes(plot(folder))
        for file in tmp.iterdir():
            dest = folder / file.name
            if not dest.exists():
                file.rename(dest)
            elif sha256(file) != sha256(dest):
                raise FileExistsError(dest)
            print(dest.name, sha256(dest))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--isolated", action="store_true")
    mode.add_argument("--residual", action="store_true")
    mode.add_argument("--budget", action="store_true")
    main(**vars(cli.parse_args()))
