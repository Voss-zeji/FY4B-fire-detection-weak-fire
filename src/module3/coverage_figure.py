"""Validation and post-lock figures for matched and autonomous weak-fire screening."""

from functools import lru_cache
from io import BytesIO
from math import isfinite

from PIL import Image, ImageDraw, ImageFont


INK, MUTED, GRID = "#1F303C", "#516473", "#DDE5E8"
FHS, MATCH, AUTO, GOAL = "#60717C", "#276298", "#007B69", "#AD5521"
DPI = 600


def _px(mm):
    return round(mm * DPI / 25.4)


@lru_cache(maxsize=32)
def _font(size, bold):
    return ImageFont.truetype("arialbd.ttf" if bold else "arial.ttf", round(size * DPI / 72))


class _Page:
    def __init__(self, height, title, stage="Validation"):
        self.image = Image.new("RGB", (_px(183), _px(height)), "white")
        self.draw = ImageDraw.Draw(self.image)
        self.text(5, 6, title, 10, bold=True, width=172)
        self.text(5, 12, stage + "   /   Same-cell association with pooled VIIRS observations (0 < FRP < 10 MW)",
                  7, MUTED)
        self.line(5, 16, 178, 16)

    def text(self, x, y, label, size=7, color=INK, anchor="lm", bold=False, width=None):
        font = _font(size, bold)
        if width and font.getlength(label) > _px(width):
            while label and font.getlength(label + "…") > _px(width):
                label = label[:-1]
            label += "…"
        self.draw.text((_px(x), _px(y)), label, color, font=font, anchor=anchor)

    def line(self, x, y, u, v, color=GRID, weight=.15):
        self.draw.line((_px(x), _px(y), _px(u), _px(v)), color, _px(weight))

    def dot(self, x, y, color, radius=.95):
        self.draw.circle((_px(x), _px(y)), _px(radius), fill=color)

    def png(self):
        output = BytesIO()
        self.image.quantize(colors=256, dither=Image.Dither.NONE).save(
            output, format="PNG", dpi=(DPI, DPI), optimize=True)
        if output.tell() >= 1_000_000:
            raise ValueError("Coverage figure exceeds the PNG size limit")
        return output.getvalue()


def _recall(value):
    return "—" if value is None else f"{value:.2%}"


def render(result: dict) -> bytes:
    """Draw one round using its validation counts and recorded optimization steps."""
    page = _Page(120, f"Round {result['round']:02d}    {result['name']}")
    main = result["validation"]["main"]
    day, night = main["day"], main["night"]
    page.text(5, 22, "a   Night   /   Weak-fire recall", 8, bold=True)
    page.text(98, 22, "b   Day   /   Background alerts", 8, bold=True)
    page.text(5, 28, f"{night['weak']:,} reference cells   ·   {night['zero_k_weak']:,} in zero-quota cores", 6.5, MUTED)
    page.text(98, 28, f"{day['background']:,} catalogue background cells", 6.5, MUTED)
    arms = [("FHS", "fhs", FHS), ("Matched", "matched", MATCH), ("Autonomous", "auto", AUTO)]
    largest = max(1, *(day[key+"_bg"] for _, key, _ in arms))
    for x in (5, 98):
        page.line(x, 45, x+80, 45)
    for y, (name, key, color) in zip((34, 41, 50), arms):
        for x, value, label in (
                (5, night[key+"_recall"], _recall(night[key+"_recall"])),
                (98, day[key+"_bg"]/largest, f"{day[key+'_bg']:,}")):
            page.text(x, y, name, 7, color)
            page.line(x+17, y, x+64, y)
            if value is not None:
                page.line(x+17, y, x+17+47*value, y, color, .65)
                page.dot(x+17+47*value, y, color)
            page.text(x+80, y, label, 7, color, "rm", True)
    page.text(5, 57, f"Per-core FHS quota: {night['fhs_alerts']:,} night alerts   ·   "
              f"Recall ceiling: {_recall(night['cap']/night['weak'] if night['weak'] else None)}", 6.5, MUTED)
    page.text(98, 57, f"Autonomous screening: {night['auto_alerts']:,} night alerts", 6.5, AUTO)
    page.line(5, 62, 178, 62)
    page.text(5, 68, "c   Autonomous night screening", 8, bold=True)
    page.text(98, 68, "d   Simulation loss", 8, bold=True)
    points = [(r["alerts"], r["recall"]) for r in result["sweep"] if r["recall"] is not None]
    max_alerts = max(1, night["auto_alerts"], *(a for a, _ in points))
    for tick in (0, .25, .5, .75, 1):
        y = 105 - 30*tick
        page.line(15, y, 84, y, GOAL if tick == .5 else GRID)
        page.text(13, y, f"{tick:.0%}", 6.5, GOAL if tick == .5 else MUTED, "rm")
    for t in (0, .5, 1):
        page.text(15+69*t, 109, f"{max_alerts*t:,.0f}", 6.5, MUTED, "mm")
    page.text(49.5, 115, "Night alerts (cells)", 7, INK, "mm")
    for alerts, recall in points:
        page.dot(15+69*alerts/max_alerts, 105-30*recall, FHS, .78)
    if night["auto_recall"] is not None:
        page.dot(15+69*night["auto_alerts"]/max_alerts, 105-30*night["auto_recall"], AUTO, 1.2)
    page.dot(63, 68, AUTO, .8)
    page.text(84, 68, "Operating point", 6.5, AUTO, "rm")
    curves = [s["curve"] for s in result["seeds"] if s["curve"]]
    if not curves:
        page.text(139, 90, "No training curve", 7, MUTED, "mm")
    else:
        steps = [r["step"] for curve in curves for r in curve]
        last = max(1, max(steps))
        losses = [r[key] for curve in curves for r in curve for key in ("loss", "val_loss")]
        if not all(map(isfinite, losses)):
            raise ValueError("Non-finite simulation loss")
        lo, hi = min(losses), max(losses)
        for t in (0, .5, 1):
            page.line(112, 105-30*t, 176, 105-30*t)
            page.text(110, 105-30*t, f"{lo+(hi-lo)*t:.3g}", 6.5, MUTED, "rm")
            page.text(112+64*t, 109, f"{last*t:,.0f}", 6.5, MUTED, "mm")
        for key, color in (("loss", MATCH), ("val_loss", GOAL)):
            for curve in curves:
                xy = [(_px(112+64*r["step"]/last),
                       _px(105-30*(r[key]-lo)/(hi-lo or 1))) for r in curve]
                page.draw.line(xy, fill=color, width=_px(.28))
                page.draw.circle(xy[-1], _px(.55), fill=color)
        page.text(144, 115, "Optimization step", 7, INK, "mm")
        page.text(157, 68, "Training", 6.5, MATCH, "rm")
        page.text(177, 68, "Held out", 6.5, GOAL, "rm")
    return page.png()



def scenes(root,details,transfer,threshold):
    """Draw actual native cells. Examples nearest each group's overall night coverage, with at least 30 references."""
    import numpy as np
    from module1.viirs_clear_support import sha256
    from module2.ranking_replay import read
    from . import coverage_data as data

    dest = data.output(root)
    scores = data.storage(root)/"march_scores.npz"
    if sha256(scores)!=details["archive"]:
        raise ValueError("Different scores")
    with np.load(scores) as z:
        cube = {k:z[k] for k in ("score","common","issued","phase")}
    target = {v["scope"]:float(v["recall"]) for v in transfer if v["factor"]=="all"}
    cases = {}
    windows = read(dest/"split.json")["windows"]
    for i,item in enumerate(u for u in windows if u["role"] in target):
        if cube["phase"][i]!="night":
            continue
        group,c = item["role"],item["case"]
        file = dest.parent/"data/cores"/(c["name"]+".npz")
        if sha256(file)!=c["sha256"]:
            raise ValueError("Invalid panel")
        with np.load(file) as a:
            sl = np.s_[16:144,16:144]
            common = cube["common"][i]
            ref = a["weak"][sl]&a["positive"][sl]&common
            if ref.sum()<30:
                continue
            screen = cube["issued"][i]&common
            hits = int((ref&screen).sum())
            error = abs(hits/ref.sum()-target[group])
            if group in cases and cases[group][0]<=error:
                continue
            cases[group] = (error,c["scan_utc"],a["temperature"][sl],cube["score"][i],common,ref,screen,
                            float(a["lat"][80,80]),float(a["lon"][80,80]),a["fhs"][sl])
    page = _Page(171,"FY-4B   |   Night screening on the native 2 km grid","March 2024   /   Two illustrative windows")
    for x,label in ((5,"a    C07 brightness temperature"),(65,"b    Thermal score"),(125,"c    Screen and references")):
        page.text(x,22,label,7.4,bold=True)
    bg,base,alert = (236,239,241),(249,248,243),(62,150,144)
    palettes = [[(33,48,82),(77,118,157),(215,205,162),(233,144,64),(139,43,25)],
                [(25,44,75),(45,100,137),(36,148,144),(142,203,135),(255,227,112)]]

    def color(t,palette):
        u = np.linspace(0,1,len(palette))
        return np.stack([np.interp(t,u,v) for v in zip(*palette)],axis=-1).astype("u1")

    def place(x,y,rgb,w,h):
        size = (_px(w),_px(h))
        page.image.paste(Image.fromarray(rgb).resize(size,Image.Resampling.NEAREST),(_px(x),_px(y)))

    for number,(group,caption) in enumerate((("march_other","Other windows"),("spatial","Spatial holdout"))):
        _,stamp,bt,score,domain,weak,issued,lat,lon,official = cases[group]
        y = 32+63*number
        page.text(5,y-5,f"{caption}     {stamp[:10]}   {stamp[11:16]} UTC     {lat:.2f}°N  {lon:.2f}°E",6.8,MUTED)
        page.text(178,y-5,f"{issued.sum():,} selected     {(issued&weak).sum()} / {weak.sum()} same cell     {official.sum()} FHS",6.8,INK,"rm",True)
        for x,field,palette in ((5,(bt-285)/15,palettes[0]),(65,(score+.25)/2.25,palettes[1])):
            rgb = color(field,palette)
            rgb[~domain] = bg
            place(x,y,rgb,53,53)
        rgb = np.full((128,128,3),bg,"u1")
        rgb[domain] = base
        rgb[issued] = alert
        place(125,y,rgb,53,53)
        for mask,tint in ((weak&~issued,"#AA391D"),(weak&issued,"#162945")):
            for j,k in np.argwhere(mask):
                page.draw.circle((_px(125+(k+.5)*53/128),_px(y+(j+.5)*53/128)),_px(.42),fill=tint)
    for x,palette,lo,hi in ((5,palettes[0],"≤285 K","≥300 K"),(65,palettes[1],"≤−0.25","≥2.00")):
        place(x,152,color(np.linspace(0,1,128)[None],palette),53,2)
        page.text(x,157,lo,6.5,MUTED)
        page.text(x+53,157,hi,6.5,MUTED,"rm")
    mark = 65+53*(threshold+.25)/2.25
    page.line(mark,151.3,mark,154.7,INK,.32)
    page.text(mark,157,f"Cut {threshold:.3f}",6.2,INK,"mm")
    for x,y,label,tint in ((126,153,"Selected",alert),(150,153,"Outside domain",bg),
                          (126,158,"Covered","#162945"),(150,158,"Missed","#AA391D")):
        page.dot(x,y,tint)
        page.text(x+2,y,label,6.5)
    page.line(5,162,178,162)
    page.text(5,166,"Each 128 × 128 window is closest to its group’s coverage among those with ≥30 weak references. Dots are enlarged.",6.6,MUTED)
    return page.png()


def draw_results(root):
    import csv
    from module1.viirs_clear_support import sha256
    from module2.ranking_replay import read
    from . import coverage_data as data

    folder = data.output(root)
    audit = read(folder/"diagnostics.json")
    record = folder/"confirmation.json"
    if sha256(record)!=audit["confirmation"]:
        raise ValueError("Unverified evaluation")
    details = read(record)
    def table(name):
        file = folder/(name+".csv")
        if sha256(file)!=(audit["tables"]|details["tables"])[name]:
            raise ValueError(name)
        with file.open(encoding="utf8") as f:
            return list(csv.DictReader(f))
    transfer = table("transfer")
    return {"confirmation":confirmation(details,table("methods"),table("thresholds"),transfer),
            "scenes":scenes(root,details,transfer,details["cutoffs"]["night"])}


def confirmation(result,methods,sweep,transfer):
    stage = "19–28 March 2024    /    Retrospective assessment"
    page = _Page(140,"FY-4B   |   Weak-fire screening across 312 windows",stage)
    page.text(5,22,"a    Equal alerts in each window",8,bold=True)
    page.text(99,22,"b    Night screening at fixed thresholds",8,bold=True)
    page.text(5,28,"Same-cell counts",7,MUTED)
    for x,phase in ((57,"night"),(83,"day")):
        n = result["march"]["main"][phase]["fhs_alerts"]
        page.text(x,28,f"{phase.title()}  ·  {n:,}",7,MUTED,"rm")
    for i,(name,arm,color) in enumerate([("FHS","fhs",FHS),("Existing Monitor","monitor",MATCH),
                                         ("New ranking","matched",AUTO)]):
        y = 36+9*i
        page.text(5,y,name,7,color,bold=True)
        for x,phase,denom in ((57,"night",20),(83,"day",70)):
            hits = int(next(q["exact"] for q in methods if q["phase"]==phase and q["method"]==arm and q["scope"]=="march"))
            page.line(x-21,y,x-7,y)
            page.line(x-21,y,x-21+14*hits/denom,y,color,.9)
            page.text(x,y,str(hits),8,color,"rm",True)
    page.line(5,60,84,60)
    page.text(5,65,"45 night alerts for 3,967 reference cells",7,bold=True)
    page.text(5,70,"Maximum possible same-cell coverage  1.13%",7,MUTED)
    for pct in (0,25,50,75):
        y = 61-.36*pct
        page.line(108,y,175,y,GOAL if pct==50 else GRID)
        page.text(106,y,f"{pct}%",6.5,GOAL if pct==50 else MUTED,"rm")
    for pct in (0,10,20,30,40):
        page.text(108+67*pct/40,65,str(pct),6.5,MUTED,"mm")
    page.text(142,70,"Selected cells (% of eligible night cells)",6.7,INK,"mm")
    for x,label,group,color in [(100,"Full area","march",AUTO),(132,"Spatial subset","spatial",MATCH)]:
        page.dot(x+1,28,color)
        page.text(x+4,28,label,7,color)
        domain = result[group]["main"]["night"]["eligible"]
        points = []
        for s in sweep:
            if s["scope"]==group and s["calibration"]=="sensitivity":
                pos = (108+67*int(s["alerts"])/domain/.4,61-36*float(s["recall"]))
                if points:
                    page.line(*points[-1],*pos,color,.36)
                points.append(pos)
                page.dot(*pos,color,1.32 if float(s["target"])==.6 else .65)
        x,y = points[4]
        if group=="march":
            page.text(x-1.7,y-3.1,f"{result[group]['main']['night']['auto_recall']:.1%}",6.7,color,"rm",True)
        else:
            page.text(x+1.7,y+2.5,f"{result[group]['main']['night']['auto_recall']:.1%}",6.7,color,bold=True)
    page.line(5,75,178,75)
    page.text(5,81,"c    Night coverage by neighbourhood",8,bold=True)
    page.text(99,81,"d    Night coverage by date",8,bold=True)
    for x,label,color in [(6,"Remaining windows",AUTO),(48,"Spatial subset",MATCH)]:
        page.dot(x+1,87,color)
        page.text(x+4,87,label,6.8,color)
    for i,(level,label) in enumerate((("isolated","1"),("2-4","2–4"),(">=5","5 or more"))):
        y = 95+9*i
        page.text(5,y,label,7)
        page.line(25,y,82,y)
        for scope,color,anchor in (("march_other",AUTO,"lm"),("spatial",MATCH,"rm")):
            row = next(q for q in transfer if q["scope"]==scope and q["factor"]=="density" and q["level"]==level)
            rate = float(row["recall"])
            x = 25+57*rate
            page.dot(x,y,color)
            page.text(x+(1.7 if anchor=="lm" else -1.7),y,f"{rate:.1%}",6.7,color,anchor,True)
    page.text(5,125,"Weak references in a 5 × 5 neighbourhood",7,MUTED)
    page.text(99,87,"Full area   ·   point size scales with reference count",6.7,MUTED)
    for pct in (0,25,50,75):
        y = 118-.36*pct
        page.line(108,y,175,y,GOAL if pct==50 else GRID)
        page.text(106,y,f"{pct}%",6.5,GOAL if pct==50 else MUTED,"rm")
    dates = [d for d in result["march"]["daily"] if d["phase"]=="night"]
    largest = max(d["weak"] for d in dates)
    for i,day in enumerate(dates):
        x = 110+i*7
        page.text(x,122,day["date"][-2:],6.5,MUTED,"mm")
        page.dot(x,118-36*day["auto_recall"],AUTO,1.7*(day["weak"]/largest)**.5)
    page.text(141,127,"March 2024 (UTC)",6.7,INK,"mm")
    page.line(5,130,178,130)
    page.text(5,135,"Large dots in b mark the primary threshold. The 71 spatially held-out windows are included in the full area.",6.9,MUTED)
    return page.png()


def overview(results: list[dict], selected: int) -> bytes:
    """Compare each validation operating point. Selection uses the round number."""
    ordered = sorted(results, key=lambda r: r["round"])
    ids = [r["round"] for r in ordered]
    if len(set(ids)) != len(ids) or selected not in ids:
        raise ValueError("Expected unique rounds and a recorded selection")
    end = 37 + 8 * len(ordered)
    page = _Page(end + 11, "Weak-fire screening across rounds")
    page.text(5, 22, "Round and method", 8, bold=True)
    page.text(49, 22, "Matched night recall", 7, MATCH, bold=True)
    page.text(87, 22, "Autonomous night recall", 7, AUTO, bold=True)
    page.text(177, 22, "Autonomous alerts", 7, bold=True, anchor="rm")
    for x, label in [(63, "FHS"), (81, "Matched"), (157, "Night"), (177, "Day bg.")]:
        page.text(x, 29, label, 6.5, MUTED, "rm")
    for x, label in [(87, "0"), (106, "50%"), (125, "100%")]:
        page.text(x, 29, label, 6.5, GOAL if x == 106 else MUTED, "mm")
    page.line(5, 33, 178, 33)
    for i, result in enumerate(ordered):
        y = 37 + i*8
        chosen = result["round"] == selected
        main = result["validation"]["main"]
        night = main["night"]
        if chosen:
            page.draw.rectangle((_px(4), _px(y-3.8), _px(179), _px(y+3.8)), fill="#E5F3EF")
            page.line(4, y-3.8, 4, y+3.8, AUTO, .7)
        page.text(6, y, f"{result['round']:02d}", 7, AUTO if chosen else MUTED, bold=chosen)
        page.text(12, y, result["name"], 7, bold=chosen, width=36)
        page.text(63, y, _recall(night["fhs_recall"]), 7, FHS, "rm")
        page.text(81, y, _recall(night["matched_recall"]), 7, MATCH, "rm")
        recall = night["auto_recall"]
        page.line(87, y, 125, y)
        page.line(106, y-4, 106, y+4, GOAL, .22)
        if recall is not None:
            page.line(87, y, 87+38*recall, y, AUTO, .55)
            page.dot(87+38*recall, y, AUTO)
        page.text(141, y, _recall(recall), 7, AUTO, "rm", chosen)
        page.text(157, y, f"{night['auto_alerts']:,}", 7, anchor="rm", bold=chosen)
        page.text(177, y, f"{main['day']['auto_bg']:,}", 7, anchor="rm", bold=chosen)
    page.line(5, end-4, 178, end-4)
    page.text(5, end+2, f"Selected round {selected:02d}", 7, AUTO, bold=True)
    page.text(40, end+2, "Matched uses the FHS quota in each core. Day bg. counts alerts in catalogue background cells.",
              6.5, MUTED)
    return page.png()


if __name__=="__main__":
    import argparse
    from pathlib import Path
    from . import coverage_data as data
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,required=True)
    args = cli.parse_args()
    for name,content in draw_results(args.root).items():
        path = data.output(args.root)/(name+".png")
        if path.exists() and path.read_bytes()==content:
            continue
        with path.open("xb") as f:
            f.write(content)
