"""Render the English manuscript plates from locked campaign data."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime
from functools import lru_cache
from pathlib import Path
import re

from matplotlib import colormaps, ft2font, rc_context
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle
from matplotlib.text import Text
from matplotlib.ticker import FuncFormatter, MaxNLocator, MultipleLocator
import numpy as np
from PIL import Image
from pyproj import Transformer
from scipy.ndimage import maximum_filter

from module1.inland import inland_mask_from_land_zip
from module1.reference import FULL_SIZE, GEOS_HEIGHT, NOMINAL_GRID_STEP_RAD, nominal_geos_crs
from . import figures as geographic, multiframe_figures as pub
from . import manuscript_data as md, stage6_eval as ev, stage6_figures as s6


OUT = md.OUT.with_name("figures")
FILES = (
    "fig01_framework_overview.png",
    "fig02_study_area_and_coverage.png",
    "fig03_regional_detection_visual.png",
    "fig04_module_ablation_and_mechanisms.png",
    "fig05_accuracy_benchmark_sota_fhs.png",
    "fig06_spatial_accuracy_distribution.png",
    "fig07_frp_tiers_and_multisensor_validation.png",
)
LIMIT = 950_000
S6, S5 = md.CPST, md.CTA
INK, MUTED, GRID = pub.INK, pub.MUTED, "#EAEFF2"
TEAL, BLUE, CLAY, PLUM, AMBER, OLIVE = pub.TEAL, pub.BLUE, pub.CLAY, pub.PURPLE, "#C87D00", "#5B7A3F"
RED, DARK = pub.CRIMSON, "#2A343B"
METHODS, PAPERS, GEN = md.LABELS,md.PAPERS,md.MODULES
COLOURS = dict(zip(GEN, (MUTED, "#6588A5", BLUE, TEAL), strict=True))
COLOURS[md.FHS] = "#B85A3A"
COLOURS.update(dict(zip(("guard_net", "leap", "msstf", "mtg_fta", "asfwda", "dcaf_paper"),
                        (CLAY, PLUM, AMBER, OLIVE, PLUM, CLAY), strict=True)))
COHORTS = {
    "final_blind": ("Independent test (2026)", TEAL, "o", "-"),
    "march2024": ("March 2024", BLUE, "s", "--"),
    "native2026": ("Regional holdout (2026)", PLUM, "^", "-."),
    "spatial2024": ("Spatial holdout (2024)", CLAY, "D", ":"),
}
SEMANTIC = (("Exact VIIRS hits", TEAL), ("Unknown alerts", AMBER), ("Background alerts", RED))
FONT = ("Helvetica",)
MASK = "#D8DEE1"
FLOW = "#4A5D68"
PROHIBITED = re.compile(
    r"\b(?:FINAL|Native 2026|early|cal|dev|\d+w|SubpixelMSSTFv2|CausalUNet2DT|"
    r"CausalConvNeXt2DT|Ring11|C07|crop)\b|[|→]|\d\s*x\s*\d",re.IGNORECASE)


def signed(x, digits=2):
    return f"{x:+.{digits}f}".replace("-", "−")


def info(fig, x, y, text, size=6.15):
    fig.text(x, y, text, size=size, color=MUTED)


def legend(fig, handles, y, *, x=.5, ncol=None, size=6.2):
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(x, y), ncol=ncol or len(handles),
               fontsize=size, columnspacing=1.15, handletextpad=.32, borderaxespad=0.)


def patches(labels, colours):
    return [Patch(facecolor=c, label=l) for l, c in zip(labels, colours, strict=True)]


def banner(fig, y, letter, title, detail=None):
    pub.heading(fig, .027, y, letter, title)
    if detail is not None:
        info(fig, .050, y-.022, detail)


def section(fig,x,y,letter,title):
    pub.heading(fig,x,y,letter,title)


def clean(ax, axis="x"):
    pub.grid(ax, axis)
    for spine in ax.spines.values():
        spine.set_linewidth(.55)


def row_guides(ax, y):
    for yi in y:
        ax.axhline(yi, lw=.5, color=GRID, zorder=0)
    ax.tick_params(axis="y", length=0, pad=3)


def method_bands(ax, y, boundary):
    for yi in y[1::2]:
        ax.axhspan(yi-.5,yi+.5,color="#F6F8F9",lw=0,zorder=-2)
    ax.axhline(boundary-.5,color="#B3BEC4",lw=.56,ls="--",zorder=1)


@lru_cache
def inputs():
    lock = ev.f.read(ev.EVALUATION)
    if lock["state"]!="complete" or not all(v["stage6"] for v in lock["benchmarks"].values()):
        raise ValueError("A complete Stage 6B evaluation is required.")
    sources = {Path(p).name:h for p,h in lock["outputs"].items()}
    tables = {}
    for key in ev.REPORTS:
        name = f"stage6b_{key}.csv"
        s6.verified(s6.FOLDER/name, sources[name])
        tables[key] = pub.read_table(s6.FOLDER, name)
    scores = pub.index_rows(tables["comparison"], "dataset","layer","scheme","model","phase")
    return lock, tables, scores


def score(dataset, model, phase="macro", scheme="fixed", layer=pub.STRICT):
    return inputs()[2][dataset,layer,scheme,model,phase]


def metric(dataset, model, key, phase="macro", scheme="fixed", layer=pub.STRICT):
    return pub.number(score(dataset,model,phase,scheme,layer),key)


def campaign():
    counts, cases = {}, {}
    bank = ev.s5.ev.bank.CACHE
    protocol = ev.f.read(ev.s5.ev.bank.PROTOCOL)["cache"]
    for split in ("fit", "early", "calibration", "development"):
        path = bank/f"{split}.json"
        ev.verify(path,protocol[split])
        meta = ev.f.read(path)
        cases[split] = meta["cases"]
        labels = path.with_suffix(".npz")
        ev.verify(labels,meta["labels"])
        with np.load(labels, allow_pickle=False) as data:
            day, pos = data["day"], data["y"]>0
            counts[split] = (len(cases[split]), int((day&pos).sum()), int((~day&pos).sum()))
    lock = inputs()[0]
    for name, archive in ev.SETS.items():
        receipt = ev.s5.STORE/(archive+".json")
        ev.verify(receipt,lock["inputs"][str(receipt)])
        items = ev.f.read(receipt)["cases"]
        cases[name] = [r for r in items if r["role"]=="spatial"] if name=="spatial2024" else items
        strict = [int(score(name,S6,p)["all_ref"]) if (name,p) not in
                  {("final_night_modis_terra","day")} else 0 for p in ("day","night")]
        counts[name] = (len(cases[name]), *strict)
    cases["calibrated"] = cases["fit"]+cases["early"]+cases["calibration"]
    counts["calibrated"] = tuple(map(sum,zip(*(counts[k] for k in ("fit","early","calibration")),strict=True)))
    cases["final"] = cases["final_blind"]+cases["final_night_modis_terra"]
    counts["final"] = tuple(map(sum,zip(counts["final_blind"],counts["final_night_modis_terra"],strict=True)))
    return cases, counts


def locations(cases):
    return np.unique(md.centers(cases),axis=0)


@lru_cache
def land_geometry(bounds):
    west,south,east,north = bounds
    x = np.linspace(west,east,721)
    y = np.linspace(south,north,611)
    lon,lat = np.meshgrid(x,y)
    terra = inland_mask_from_land_zip(ev.s5.data.LAND,np.stack((lat,lon),axis=-1),margin_cells=0)
    return x,y,terra


def map_base(ax,bounds,land="#F2F2F0"):
    west,south,east,north = bounds
    x,y,terra = land_geometry(bounds)
    ax.contourf(x,y,terra,levels=[.5,1.5],colors=[land],zorder=0)
    ax.contour(x,y,terra,levels=[.5],colors=["#97A3A3"],linewidths=.49,zorder=2)
    latitude = np.deg2rad(25.)
    ax.set(xlim=(west,east),ylim=(south,north),aspect=1/np.cos(latitude),
           xticks=np.arange(np.ceil(west/10)*10,east+.1,10),
           yticks=np.arange(np.ceil(south/10)*10,north+.1,10))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_: f"{abs(x):.0f}°{'E' if x>=0 else 'W'}"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y,_: "0°" if y==0 else f"{abs(y):.0f}°{'N' if y>0 else 'S'}"))
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#BAC6C8")
    ax.set_axisbelow(True)
    ax.grid(color=GRID,lw=.47)
    # WGS84 parallel radius = N(25°) cos(25°). The bar is drawn in a quiet margin.
    flattening = 1/298.257223563
    prime_vertical = 6_378_137/np.sqrt(1-flattening*(2-flattening)*np.sin(latitude)**2)
    span = np.rad2deg(1_000_000/(prime_vertical*np.cos(latitude)))
    start,y_bar = west+2.8,south+2.6
    ax.plot([start,start+span],[y_bar]*2,c=INK,lw=1.1,solid_capstyle="butt",zorder=6)
    ax.text(start+span/2,y_bar+1.15,"1,000 km (at 25°N)",ha="center",fontsize=5.55,zorder=6,
            bbox=dict(facecolor="white",edgecolor="none",pad=.65))
    ax.add_patch(FancyArrowPatch((.948,.826),(.948,.930),transform=ax.transAxes,
                                arrowstyle="-|>", mutation_scale=9, lw=.9,color=INK,zorder=7))
    ax.text(.948,.947,"N",transform=ax.transAxes,ha="center",fontsize=6.8)


def density_points():
    inverse = Transformer.from_crs(nominal_geos_crs("1050"),4326,always_xy=True)
    center, step = (FULL_SIZE-1)/2,GEOS_HEIGHT*NOMINAL_GRID_STEP_RAD
    groups = []
    for label,source in (("march2024","march"),("native2026","holdout"),("final_blind","final_blind"),
                         ("final_night_modis_terra","final_night_modis_terra")):
        cases,a = md.corpus(source)
        p = ev.STORE/f"catalogue_alignment_{label}.npz"
        ev.verify(p,inputs()[0]["caches"][str(p)])
        with np.load(p,allow_pickle=False) as d:
            take = d["sync_y"]>0
        stamps = np.unique([c["scan_utc"] for c in cases],return_inverse=True)[1]
        _,row,col = np.unique(np.column_stack((stamps[a["window"][take]],a["row"][take],a["col"][take])),axis=0).T
        lon,lat = inverse.transform((col-center)*step,(center-row)*step)
        groups.append(np.column_stack((lon,lat)))
    return np.concatenate(groups)


def study_domain():
    cases,n = campaign()
    fig = pub.plate(216)
    banner(fig,.968,"a","Core study area and FY-4B/AGRI window coverage",
           "Geolocated from the nominal 105°E grid. Repeated window centers are drawn once.")
    colors = (TEAL, PLUM, BLUE, AMBER, CLAY, OLIVE)
    keys = ("calibrated","development","march2024","spatial2024","native2026","final")
    labels = ("Training & calibration","Development","March 2024",COHORTS["spatial2024"][0],
              COHORTS["native2026"][0],COHORTS["final_blind"][0])
    markers = ("o","^","s","s","D","P")
    ax = fig.add_axes([.070,.453,.603,.455])
    bounds = (80.,-4.,142.,58.)
    map_base(ax,bounds)
    points = density_points()
    w,s,e,north = bounds
    density,xe,ye = np.histogram2d(*points.T,bins=(np.arange(w,e+2,2),np.arange(s,north+2,2)))
    shade = ax.pcolormesh(xe,ye,np.ma.masked_less_equal(density.T,0),cmap="YlOrRd",
                         norm=LogNorm(vmin=1,vmax=density.max()),alpha=.74,zorder=1.1)
    cb = fig.colorbar(shade,cax=fig.add_axes([.178,.414,.361,.011]),orientation="horizontal",
                     ticks=[x for x in (1,10,100,1000,5000) if x<=density.max()],
                     format=FuncFormatter(lambda x,_:f"{x:,.0f}"))
    cb.set_label("Synchronous VIIRS / MODIS reference cells per 2°×2° bin",size=5.75,labelpad=2)
    cb.ax.tick_params(labelsize=5.4,length=2)
    for key,c,m in zip(keys,colors,markers,strict=True):
        xy = locations(cases[key])
        ax.scatter(*xy.T,s=25 if key in ("spatial2024","final") else 10,marker=m,edgecolors=c if key=="spatial2024" else "white",
                   facecolors="none" if key=="spatial2024" else c,
                   linewidths=.64 if key=="spatial2024" else .25,zorder=5 if key=="spatial2024" else 4)
    summary = fig.add_axes([.713,.432,.260,.472])
    summary.set(xlim=(0,1),ylim=(0,1))
    summary.set_axis_off()
    summary.text(0,.974,"Windows and VIIRS references",fontsize=7.5,weight="bold",va="top")
    for i,(key,name,c,m) in enumerate(zip(keys,labels,colors,markers,strict=True)):
        yy = .86-i*.135
        summary.plot(.025,yy,marker=m,color=c,ms=4.4,mfc="white" if i==3 else c,ls="none")
        summary.text(.075,yy,name,size=6.9,va="center",color=INK)
        w,d,ni = n[key]
        summary.text(.075,yy-.051,f"{w} windows · Day {d:,} · Night {ni:,}",size=5.65,va="center",color=MUTED)
    summary.text(0,.025,"Independent test includes MODIS-only windows.",fontsize=5.65,color=MUTED)
    banner(fig,.345,"b","Time- and space-separated evaluation protocol")
    months = sorted({r["scan_utc"][:7] for pool in cases.values() for r in pool})
    timeline = fig.add_axes([.028,.200,.947,.113])
    timeline.set(xlim=(0,1),ylim=(0,1))
    timeline.set_axis_off()
    x = (.104,.337,.582,.857)
    gap = (x[-1]+x[-2])/2
    timeline.plot([x[0],gap-.023],[.56,.56],lw=1.,c="#BAC6C8")
    timeline.plot([gap+.023,x[-1]],[.56,.56],lw=1.,c="#BAC6C8")
    for g in (gap-.009,gap+.009):
        timeline.plot([g-.006,g+.006],[.50,.62],lw=.9,c=FLOW)
    for i,(t,xx) in enumerate(zip(months,x,strict=True)):
        eligible = [s for s in ("calibrated","development") if any(r["scan_utc"].startswith(t) for r in cases[s])]
        label = ("Training & calibration\nDevelopment" if eligible else "March 2024\nSpatial holdout (2024)")
        if t==months[-1]:
            label = "Training & calibration · Development\nRegional holdout (2026)\nIndependent test (2026)"
            for size,col in zip((12,9,6,3),(OLIVE,CLAY,PLUM,TEAL),strict=True):
                timeline.plot(xx,.56,"o",mec=col,mfc="white" if size>3 else col,mew=.88,ms=size,zorder=4)
        else:
            timeline.plot(xx,.56,"o",c=TEAL if eligible else BLUE,ms=4.3)
        timeline.text(xx,.79,t,ha="center",fontsize=7.3,weight="bold")
        timeline.text(xx,.31,label,ha="center",fontsize=5.85,va="top")
        if i and i<len(months)-1:
            timeline.axvline((xx+x[i-1])/2,.20,.91,ls=":",color="#B8C4C9",lw=.65)
    cutoff = fig.add_axes([.043,.124,.912,.057])
    cutoff.set_axis_off()
    cutoff.text(.01,.55,"Training, calibration and development",fontsize=6.55,va="center")
    cutoff.text(.42,.55,"Freeze CPST-Fire policy",fontsize=6.8,va="center",color=TEAL)
    cutoff.text(.77,.55,"Evaluate registered holdouts",fontsize=6.8,va="center")
    for lo,hi in ((.295,.405),(.628,.749)):
        cutoff.add_patch(FancyArrowPatch((lo,.54),(hi,.54),arrowstyle="-|>",mutation_scale=7.5,color=TEAL,lw=.8))
    meta = ev.f.read(ev.s5.catalog.EXTRA.with_suffix(".json"))
    countries = len({row["country"] for row in meta["files"]})
    inventory = sum(row["rows"] for row in meta["files"])
    outside = 0
    for key in (k for k in keys if k!="spatial2024"):
        lon,lat = md.centers(cases[key]).T
        outside += int(((lon<bounds[0])|(lon>bounds[2])|(lat<bounds[1])|(lat>bounds[3])).sum())
    info(fig,.028,.071,f"Cohort totals include {outside} window centers outside the mapped domain. Official FY-4B FHS serves the March comparison.")
    info(fig,.028,.046,f"VIIRS and MODIS catalogue archive: {inventory:,} records across {countries} countries. "
         "The independent test had been accessed for precursor evaluation.")
    print("Fig. 2 · window centers outside map:",outside,"all-domain reference cells:",len(points),flush=True)
    return fig


def framework():
    fig = pub.plate(117)
    fig.text(.027,.945,"CPST-Fire: Causal Physics-guided Spatio-Temporal Fire detection",
             fontsize=10,weight="bold",color=INK)
    ax = fig.add_axes([.026,.103,.948,.773],xlim=(0,1),ylim=(0,1))
    ax.set_axis_off()
    blocks = (
        (.005,.333,.210,.350,"Five causal frames",
         "FY-4B/AGRI · 15 min cadence\nWindow: t − 60 to t min\n\n3.75 μm · nominal 2 km\n10.8 μm · nominal 4 km\nCloud mask and multi-day prior\nSolar and viewing geometry",MUTED,"#F4F7F8"),
        (.277,.776,.354,.187,"Self-supervised background\nand subpixel residual (SSB)",
         "Reconstruct fire-free thermal background",BLUE,"#EBF3F9"),
        (.277,.536,.354,.170,"Daytime solar detrending and\n3×3 / 5×5 peak sharpening (SD-SPS)",
         "Remove regionally coherent solar warming",BLUE,"#EBF3F9"),
        (.277,.302,.354,.174,"Five-frame causal temporal\naggregation (CTA)",
         "Combine current and earlier evidence",TEAL,"#EBF5F2"),
        (.277,.039,.354,.216,"Three 2D+T backbones · five folds",
         "Causal U-Net (2D+T)\nSubpixel MSSTF\nCausal ConvNeXt (2D+T)",TEAL,"#EBF5F2"),
        (.693,.333,.298,.350,"Calibrated diurnal fusion",
         "Day · solar-aware rank fusion\nNight · causal anchored fusion\n\n3×3 peak-contrast ranking\nCalibration by UTC date\n\nReal-time active fire map\n0 min added latency",TEAL,"#E2F1ED"),
    )
    for x,y,w,h,heading,body,c,fill in blocks:
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.005,rounding_size=.024",
                                    edgecolor=c,facecolor=fill,lw=1.))
        ax.text(x+.012,y+h-.027,heading,va="top",fontsize=7.55,weight="bold",color=INK,linespacing=1.12)
        body_top = y+h-(.112 if "\n" in heading else .087)
        ax.text(x+.012,body_top,body,va="top",fontsize=6.15,linespacing=1.25)
    for trunk_x,west,low,high,yy in ((.244,.220,.389,.870,.495),(.661,.636,.147,.621,.495)):
        ax.plot([trunk_x]*2,[low,high],c=FLOW,lw=.95)
        if trunk_x<.5:
            ax.plot([west,trunk_x],[yy,yy],c=FLOW,lw=.95)
        else:
            for level in (low,high):
                ax.plot([west,trunk_x],[level,level],c=FLOW,lw=.95)
    for start,end in (((.244,.870),(.272,.870)),((.244,.389),(.272,.389)),((.661,.495),(.688,.495)),
                      ((.454,.771),(.454,.710)),((.454,.297),(.454,.259))):
        ax.add_patch(FancyArrowPatch(start,end,arrowstyle="-|>",mutation_scale=7.4,color=FLOW,lw=.95,
                                    shrinkA=0,shrinkB=0))
    info(fig,.029,.045,"The wide-kernel ConvNeXt model is used for daytime fusion and is trained with exact 1-cell halo hard negatives.")
    info(fig,.029,.023,"Both diurnal routes use only current and earlier observations.")
    return fig


@lru_cache
def scenes():
    verified = inputs()[0]["showcase"]
    ev.verify(s6.SHOWCASE,verified["sha256"])
    with np.load(s6.SHOWCASE,allow_pickle=False) as a:
        day = dict(a)
    with np.load(pub.SHOWCASE,allow_pickle=False) as a:
        night = dict(a)
    night["offset_min"] = day["offset_min"]
    # The night crop predates CPST-Fire. Cross-check the saved masks against the
    # frozen same-cell archive, including the footprint and reference grid.
    cases,z = md.corpus("final_blind")
    case = next(i for i,c in enumerate(cases) if c["name"]==str(night["name"]))
    r = z["row"]-int(night["row_abs"])
    col = z["col"]-int(night["col_abs"])
    h,w = night["y"].shape
    keep = (z["window"]==case)&(r>=0)&(r<h)&(col>=0)&(col<w)
    lookup = {md.BASE:"m_res",md.CTA:"m_cau","msstf":"m_msstf","dcaf_paper":"m_dcaf"}
    for key,stored in lookup.items():
        np.testing.assert_array_equal(night[stored][r[keep],col[keep]],z[key+"_mask"][keep])
        night[key+"_mask"] = night[stored]
    np.testing.assert_array_equal(night["y"][r[keep],col[keep]],z["y"][keep])
    return day,night


def alert_counts(scene,model):
    y = scene["y"]
    active = scene[model+"_mask"]
    return (int((active&(y>0)).sum()),int((active&(y==-1)).sum()),int((active&(y==0)).sum()))


def scene_fields(scene,daytime):
    raw = np.where(scene["valid"][4],scene["c07"][4],np.nan)
    lo,hi = np.nanpercentile(raw,[2,99])
    peak = LinearSegmentedColormap.from_list("bt_peak",(BLUE,"#FAFAFA",CLAY))
    probability = LinearSegmentedColormap.from_list("p_center",("#F3F8F7","#69B2A7","#063E36"))
    if daytime:
        a,b = scene["p07_3_lap"],scene["p_center"].mean(0)
        limit = max(1.,float(np.nanpercentile(np.abs(a),98)))
        parts = (("3×3 spatial sharpening",a,peak,(-limit,limit),"Spatial contrast (K)"),
                 ("Halo-aware probability",b,probability,(0,1),"Center probability"))
    else:
        a = np.where(scene["valid"][4],scene["h3_zr"][4],np.nan)
        b = np.where(scene["y"]!=-9,scene["mf_zr_stack5"],np.nan)
        scale = max(float(np.nanpercentile(np.abs(np.stack((a,b))),98)),1.)
        parts = (("Subpixel residual",a,peak,(-scale,scale),"Residual score"),
                 ("Five-frame response",b,peak,(-scale,scale),"Causal score"))
    return (("Raw 3.75 μm BT",raw,colormaps["inferno"],(lo,hi),"Brightness temperature (K)"),*parts)


def scale_bar(ax,occupied,outside=False):
    height,width = occupied.shape
    corners = ((width-15,height-9),(3,height-9),(width-17,3),(3,3))
    below = (width-17,height+2.6)
    xx,yy = below if outside else next(
        ((x,y) for x,y in corners if not occupied[y-1:y+9,x-1:x+16].any()),below)
    ax.add_patch(FancyBboxPatch((xx,yy),14,7,boxstyle="round,pad=.12,rounding_size=.5",
                 facecolor="white",edgecolor=GRID,linewidth=.42,clip_on=False,zorder=7))
    ax.plot([xx+2,xx+12],[yy+5.1]*2,color=INK,lw=1.,solid_capstyle="butt",clip_on=False,zorder=8)
    ax.text(xx+7,yy+3.9,"20 km",ha="center",va="bottom",fontsize=5.4,color=INK,zorder=8)


def overlay(ax,scene,model,thermal,limits,show_removed=False):
    y,active = scene["y"],scene[model+"_mask"]
    low,high = limits
    ax.imshow(thermal,cmap=colormaps["gray_r"].with_extremes(bad=MASK),
              vmin=low,vmax=low+6*(high-low),interpolation="nearest")
    omitted = np.zeros_like(active)
    if show_removed:
        omitted = scene[md.BASE+"_mask"] & ~active & (y==0)
        yy,xx = np.nonzero(omitted)
        ax.scatter(xx,yy,marker="s",s=6.0,facecolors="none",edgecolors=RED,linewidths=.52)
    for selected,mark,size,colour,hollow,lw in (
        ((y>0)&~active,".",3.2,DARK,False,0), (active&(y==-1),"o",3.4,AMBER,True,.62),
        (active&(y>0),"o",2.9,TEAL,False,0), (active&(y==0),"x",18,RED,False,1.10),
    ):
        yy,xx = np.nonzero(selected)
        if hollow:
            ax.scatter(xx,yy,marker=mark,s=size,facecolors="none",edgecolors=colour,linewidths=lw)
        else:
            ax.scatter(xx,yy,marker=mark,s=size,color=colour,linewidths=lw)
    scale_bar(ax,active|(y>0)|omitted,outside=show_removed)


def image_strip(fig,scene,bottom,letter,daytime,models):
    w = .158
    height = w*fig.get_figwidth()/fig.get_figheight()
    fields = scene_fields(scene,daytime)
    letters = [chr(ord(letter)+j) for j in range(4)]
    names = [f[0] for f in fields]+["CPST-Fire and VIIRS" if daytime else "CTA and VIIRS"]
    for j,(tag,title) in enumerate(zip(letters,names,strict=True)):
        x = .028+j*.195
        section(fig,x,bottom+height+.017,tag,title)
        ax = fig.add_axes([x,bottom,w,height])
        ax.set(xticks=[],yticks=[],xlim=(-.5,63.5),ylim=(63.5,-.5))
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("#D7E1E5")
            spine.set_linewidth(.48)
        if j==3:
            overlay(ax,scene,md.CPST if daytime else md.CTA,fields[0][1],fields[0][3],not daytime)
            continue
        _,array,cmap,(lo,hi),label = fields[j]
        im = ax.imshow(array,cmap=cmap.with_extremes(bad=MASK),vmin=lo,vmax=hi,interpolation="nearest")
        cb = fig.colorbar(im, cax=fig.add_axes([x+.09*w,bottom-.015,.82*w,.007]),
                          orientation="horizontal",ticks=np.linspace(lo,hi,3),
                          format=FuncFormatter(lambda x,_:"0" if x==0 else f"{x:.1f}".replace("-","−")))
        cb.ax.tick_params(labelsize=5.2,length=1.4,pad=1)
        cb.set_label(label,size=5.5,labelpad=1.5)
    pos = .852
    section(fig,.805,bottom+height+.017,chr(ord(letter)+4),"Alert composition")
    ax = fig.add_axes([pos,bottom,.122,height])
    counts = np.array([alert_counts(scene,m) for m in models])
    y = np.arange(len(models))
    for j,(_,col) in enumerate(SEMANTIC):
        ax.barh(y+(j-1)*.22,counts[:,j],height=.19,color=col)
    names = [METHODS[m] for m in models]
    ax.set(yticks=y,yticklabels=names,ylim=(len(y)-.55,-.55),xlim=(0,1.08*counts.max()))
    ax.xaxis.set_major_locator(MaxNLocator(3,integer=True))
    ax.tick_params(labelsize=5.1)
    ax.set_xlabel("Alert count",fontsize=5.65,labelpad=2)
    clean(ax)
    return counts


def scene_summary(fig,scene,models,x,title):
    ax = fig.add_axes([x,.066,.452,.182],xlim=(0,1),ylim=(0,1))
    ax.set_axis_off()
    ax.text(0,.99,title,fontsize=7,weight="bold",va="top")
    pos = (.57,.75,.92)
    for xx,name in zip(pos,("Precision","Recall","F1"),strict=True):
        ax.text(xx,.77,name,ha="center",fontsize=6,color=MUTED)
    n = int((scene["y"]>0).sum())
    for i,m in enumerate(models):
        y = .61-i*.105
        h,u,b = alert_counts(scene,m)
        a = h+u+b
        ax.text(0,y,METHODS[m],fontsize=6.25,va="center",color=TEAL if m==md.CPST else INK)
        for xx,val in zip(pos,(h/a,h/n,2*h/(a+n)),strict=True):
            ax.text(xx,y,f"{val:.1%}",ha="center",va="center",fontsize=6.2)
        ax.axhline(y-.054,lw=.45,color=GRID)


def visual():
    day,night = scenes()
    stamp = inputs()[0]["showcase"]["scan_utc"][:16].replace("T"," ")
    night_stamp = str(night["scan_utc"])[:16].replace("T"," ")
    fig = pub.plate(207)
    day_models = (md.CPST,md.CTA,md.BASE,"guard_net","msstf","dcaf_paper")
    night_models = (md.CTA,md.BASE,"msstf","dcaf_paper")
    fig.text(.028,.972,"Daytime fire scene",color=INK,fontsize=9,weight="bold")
    info(fig,.028,.947,f"{stamp} UTC · 64×64 native cells · 128×128 km nominal")
    morning = image_strip(fig,day,.730,"a",True,day_models)
    fig.text(.028,.629,"Nighttime fire scene",color=INK,fontsize=9,weight="bold")
    info(fig,.028,.604,f"{night_stamp} UTC · 64×64 native cells · 128×128 km nominal")
    evening = image_strip(fig,night,.387,"f",False,night_models)
    legend(fig,[
        pub.marker_handle("Exact VIIRS hit","o",TEAL,ms=3.3),
        pub.marker_handle("Unknown alert","o",AMBER,hollow=True,ms=3.3),
        pub.marker_handle("Background alert","x",RED,ms=4.1),
        pub.marker_handle("Missed VIIRS fire",".",DARK),
        pub.marker_handle("Removed background (night)","s",RED,hollow=True,ms=3.5),
        Patch(facecolor=MASK,edgecolor="#BBC4C8",linewidth=.45,label="Cloud / masked"),
    ],.337,size=5.55)
    legend(fig,patches(("Exact hits (bars e, j)","Unknown alerts","Background alerts"),tuple(c for _,c in SEMANTIC)),
           .303,size=5.55)
    scene_summary(fig,day,day_models,.041,"Daytime scene · synchronous VIIRS")
    scene_summary(fig,night,night_models,.526,"Nighttime scene · synchronous VIIRS")
    info(fig,.028,.041,"The nighttime map shows five-frame causal detection. DCAF (+15 min) has a 15 min confirmation delay.")
    info(fig,.028,.020,"Removed background alerts in panel i are relative to the Baseline. Brightness uses within-scene percentiles.")
    print("Fig. 3 · scene exact/unknown/background:", dict(zip(map(METHODS.get,day_models),morning.tolist())),
          dict(zip(map(METHODS.get,night_models),evening.tolist())),flush=True)
    return fig


@lru_cache
def derived(name):
    return pub.read_table(md.OUT,name)


def progression(fig,rows):
    data = pub.index_rows((r for r in rows if r["type"]=="progression" and r["dataset"]=="final_blind"),
                          "phase","model")
    keys = ("all_f1","cell_all_f1","background_reduction")
    titles = ("Strict F1","1-cell all-fire F1","Background reduction (%)")
    positions = (.068,.390,.710)
    dates = md.PROGRESSION
    for x,k,title in zip(positions,keys,titles,strict=True):
        ax = fig.add_axes([x,.620,.251,.229])
        view = {}
        for phase,label,c,marker in (("day","Day",CLAY,"o"),("night","Night",BLUE,"s")):
            a = np.array([pub.number(data[phase,t],k) for t in dates])
            view[phase] = a
            ax.plot(range(4),a*100 if k=="background_reduction" else a,c=c,ms=3.6,marker=marker,lw=1.08)
        if k!="background_reduction":
            ax.set(ylim=(.18 if k=="all_f1" else .31,.43 if k=="all_f1" else .62))
            for phase,c,y_annot in (("day",CLAY,-.178),("night",BLUE,-.267)):
                transform = ax.get_xaxis_transform()
                ax.text(0,y_annot,f"{phase.title()} Δ",transform=transform,ha="center",
                        va="center",fontsize=5.3,color=c)
                for j,d in enumerate(np.diff(view[phase]),1):
                    ax.text(j,y_annot,signed(100*d),transform=transform,ha="center",
                            va="center",fontsize=5.5,color=c)
        else:
            ax.axhline(0,lw=.55,c=MUTED)
            ax.set_ylim(-55,79)
            for phase,c,dy in (("day",CLAY,-11),("night",BLUE,5)):
                for j,v in enumerate(view[phase][1:]*100,1):
                    ax.annotate(f"{v:.1f}%".replace("-","−"),(j,v),xytext=(0,dy),
                                textcoords="offset points",ha="center",fontsize=5.5,color=c,
                                bbox=dict(facecolor="white",edgecolor="none",pad=.35))
        ax.set(xticks=np.arange(4),xticklabels=["Baseline","+ SSB","+ CTA","CPST-Fire"],xlim=(-.29,3.28))
        ax.tick_params(labelsize=5.6)
        ax.set_title(title,loc="left",fontsize=7.1,weight="bold",pad=4)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        clean(ax,"y")
    print("Fig. 4 · independent test day/night F1 and background by configuration",
          {p:[(r["all_f1"],r["cell_all_f1"],r["bg"]) for t in dates for r in [data[p,t]]]
           for p in ("day","night")},flush=True)


def trends(ax):
    day,_ = scenes()
    y = day["y"]
    old,live = day[md.CTA+"_mask"],day[md.CPST+"_mask"]
    domains = ((live&(y>0),TEAL,"Matched center"),
               ((y==-1)&old&~live&maximum_filter(y>0,size=3),AMBER,"Suppressed halo"),
               (y==0,RED,"Catalogue background"))
    frames = day["offset_min"]
    handles,counts = [],[]
    for ids,c,name in domains:
        q = np.nanpercentile(day["sun_d07"][:,ids],[25,50,75],axis=1)
        ax.fill_between(frames,q[0],q[2],color=c,alpha=.13,linewidth=0)
        ax.plot(frames,q[1],"o-",ms=2.7,color=c,lw=1.)
        handles.append(pub.marker_handle(f"{name} ({int(ids.sum()):,})","o",c,linestyle="-",ms=2.9))
        counts.append((name,int(ids.sum()),np.round(q[1],3).tolist()))
    ax.set(xlabel="Minutes from target",ylabel="3.75 μm residual (K)",xticks=frames)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f"{x:.0f}".replace("-","−")))
    ax.axhline(0,ls=":",lw=.6,c=MUTED)
    clean(ax,"y")
    ax.legend(handles=handles,fontsize=5.,loc="upper right",bbox_to_anchor=(.997,.985),
              handletextpad=.28,handlelength=1.15,frameon=True,facecolor="white",
              edgecolor="none",framealpha=1,borderaxespad=.35)
    print("Fig. 4 · detrended scene groups:",counts,flush=True)


def mechanisms():
    rows = derived(md.FILES[2])
    fig = pub.plate(198)
    banner(fig,.968,"a","Progressive configurations on the independent evaluation")
    legend(fig,[pub.marker_handle("Day","o",CLAY,linestyle="-"),pub.marker_handle("Night","s",BLUE,linestyle="-")],
           .907)
    progression(fig,rows)
    info(fig,.029,.522,"Δ denotes successive F1 changes in percentage points. Background reduction uses the Baseline.")
    d0,d1 = [metric("final_blind",m,"bg","day") for m in (md.CTA,md.CPST)]
    n0,n1,n2 = [metric("final_blind",m,"bg","night") for m in (md.BASE,md.CTA,md.CPST)]
    info(fig,.029,.498,f"Night background alerts fall {1-n1/n0:.1%} with CTA. Relative to CTA, CPST-Fire changes alerts by "
         f"{signed(100*(d1/d0-1),1)}% by day and {signed(100*(n2/n1-1),1)}% by night.")
    section(fig,.028,.454,"b","Self-supervised background")
    section(fig,.375,.454,"c","Daytime solar detrending")
    section(fig,.711,.454,"d","Center vs 1-cell halo")
    rmse = pub.index_rows((r for r in rows if r["type"]=="rmse"),"model","mode")
    formats = ("Ring11","SSB narrow blind spot","SSB wide blind spot")
    ax = fig.add_axes([.077,.144,.260,.245])
    for j,(k,c) in enumerate(zip(("lags_enabled","lags_disabled"),(TEAL,"#6588A5"),strict=True)):
        x = [pub.number(rmse[m,k],"value") for m in formats]
        bars = ax.bar(np.arange(3)+(j-.5)*.30,x,width=.265,color=c)
        ax.bar_label(bars,fmt="%.2f",fontsize=5.25,padding=2)
    ax.set(ylabel="3.75 μm RMSE (K)",ylim=(0,1.65),xticks=range(3),
           xticklabels=["11×11 ring","SSB\nnarrow","SSB\nwide"])
    clean(ax,"y")
    legend(fig,patches(("Lags enabled","Lags disabled"),(TEAL,"#6588A5")),.413,x=.185,size=5.6)
    ax = fig.add_axes([.391,.144,.246,.245])
    trends(ax)
    ax.set_title("Daytime scene median and IQR",fontsize=6.6,loc="left")
    ax = fig.add_axes([.773,.144,.201,.245])
    signals = sorted((r for r in rows if r["type"]=="pr_auc" and r["mode"]=="center_vs_exact_1cell_halo"),
                     key=lambda r:float(r["value"]),reverse=True)
    source = [r for r in signals if r["model"] in ("C07 spatial Laplacian","Detrended BTD slope","Detrended C07 change")]
    titles = {"C07 spatial Laplacian":"3.75 μm Laplacian","Detrended BTD slope":"3.75−10.8 μm\nBTD slope",
              "Detrended C07 change":"3.75 μm change"}
    bars = ax.barh(range(len(source)),[float(r["value"]) for r in source],height=.59,
                   color=("#455563","#657581","#829098"))
    ax.bar_label(bars,fmt="%.3f",padding=2,fontsize=5.1)
    ax.set(yticks=range(len(source)),yticklabels=[titles[r["model"]] for r in source],
           ylim=(len(source)-.5,-.5),xlim=(0,.49),xlabel="PR-AUC")
    ax.tick_params(axis="y",labelsize=5.35)
    clean(ax)
    n = int(rmse["Ring11","lags_enabled"]["n"])
    info(fig,.029,.052,f"Background validation: {n:,} clear-sky targets. Detrended time series are referenced to the target frame.")
    info(fig,.029,.030,"The progression compares frozen configurations. Correlated features and the scene do not isolate a causal module effect.")
    return fig


PHASE_MARKS = (("day","Day","o",CLAY,.217),("night","Night","s",BLUE,-.217),
               ("macro","Macro","D",TEAL,0.))


def phase_plot(ax,values,order,show=True,xmax=None,grouped=False):
    y = np.arange(len(order))
    z = {p:np.array([values(m,p) for m in order]) for p, *_ in PHASE_MARKS}
    j = order.index(md.CPST)
    if grouped:
        method_bands(ax,y,len(GEN))
    ax.axhspan(j-.465,j+.465,color="#E7F3EF",lw=0,zorder=-1)
    row_guides(ax,y)
    separation = 1.24 if grouped else 1.
    offset = PHASE_MARKS[0][-1]*separation
    ax.plot(np.stack((z["day"],z["night"])),np.stack((y+offset,y-offset)),color="#A5B3BC",lw=.56,zorder=2)
    for p,_,marker,c,offset in PHASE_MARKS:
        ax.plot(z[p],y+offset*separation,marker=marker,ls="none",c=c,mec=c,mew=.48 if grouped else .55,
                mfc=c if p=="macro" else "white",
                ms=(1.95 if p=="macro" else 2.8)*(.85 if grouped else 1.),zorder=4)
    ax.set(yticks=y,yticklabels=[METHODS[m] for m in order] if show else [],
           xlim=(0,xmax or max(v.max() for v in z.values())*1.09),ylim=(len(y)-.5,-.5))
    ax.xaxis.set_major_locator(MaxNLocator(5))
    if show:
        ax.get_yticklabels()[j].set_color(TEAL)
    ax.tick_params(labelsize=5.65)
    clean(ax)


def benchmark():
    fig = pub.plate(218)
    banner(fig,.972,"a","Independent test (2026): same-cell F1")
    legend(fig,[pub.marker_handle(l,mark,c,hollow=(p!="macro"),ms=3.0)
                for p,l,mark,c,_ in PHASE_MARKS],.944)
    for x,scheme,title in ((.179,"fixed","Fixed operating point"),(.668,"global","Equal alert budget")):
        ax = fig.add_axes([x,.650,.302,.245])
        order = sorted(md.MODELS,key=lambda m: metric("final_blind",m,"all_f1",scheme=scheme),reverse=True)
        phase_plot(ax,lambda m,p: metric("final_blind",m,"all_f1",p,scheme),order,xmax=.412)
        ax.set_title(title,fontsize=7.15,weight="bold",loc="left",pad=3.2)
        ax.set_xlabel("Same-cell F1",fontsize=6.1,labelpad=2)
    banner(fig,.605,"b","March 2024: official product and research methods on shared valid support")
    fhs = pub.index_rows((r for r in derived(md.FILES[0])
            if r["dataset"]=="march2024" and r["domain"]=="common_fhs"),"model","phase")
    ranking = lambda m:pub.number(fhs[METHODS[m],"macro"],"all_f1")
    order = sorted(GEN,key=ranking,reverse=True)+sorted((*PAPERS,md.FHS),key=ranking,reverse=True)
    for i,(x,key,title,xmax,step) in enumerate((
        (.176,"all_f1","Strict F1",.25,.05),
        (.448,"cell_all_f1","1-cell all-fire F1",.40,.10),
        (.721,"op_ge10_f1","Operational F1, ≥10 MW",.80,.20),
    )):
        ax = fig.add_axes([x,.333,.249,.222])
        phase_plot(ax,lambda m,p: pub.number(fhs[METHODS[m],p],key),order,i==0,xmax=xmax,grouped=True)
        ax.set_xticks(np.arange(round(xmax/step)+1)*step)
        ax.set_title(title,fontsize=7.0,weight="bold",loc="left",pad=2.8)
    banner(fig,.283,"c","Paired score differences, with 95% confidence intervals",
           f"CPST-Fire minus each comparator. {inputs()[0]['bootstrap']['draws']:,} UTC-date draws. FHS uses March 2024.")
    legend(fig,[pub.marker_handle("Ablation stages","o",BLUE,linestyle="-",ms=3.),
                pub.marker_handle("External methods and FY-4B FHS","o",TEAL,linestyle="-",ms=3.)],.236,size=5.65)
    ci = pub.index_rows((r for r in derived(md.FILES[2]) if r["type"]=="paired_ci"),"model","mode")
    other = (md.CTA,md.SSB,md.BASE,"guard_net","leap","msstf","mtg_fta","asfwda","dcaf_paper",md.FHS)
    for i,(x,key,title) in enumerate(((.176,"all_f1","Δ strict F1 (pp)"),(.592,"cell_all_f1","Δ 1-cell F1 (pp)"))):
        ax = fig.add_axes([x,.065,.378,.139])
        yy = np.arange(len(other))
        row_guides(ax,yy)
        method_bands(ax,yy,3)
        y0,y1 = [],[]
        for k,m in enumerate(other):
            if m==md.FHS:
                r = fhs[METHODS[md.CPST],"macro"]
                estimate,lo,hi = [100*pub.number(r,field) for field in (f"delta_{key}",f"{key}_lo",f"{key}_hi")]
            else:
                r = ci[METHODS[m],key]
                estimate,lo,hi = [100*pub.number(r,field) for field in ("value","lo","hi")]
            y0.append(lo)
            y1.append(hi)
            colour = BLUE if m in GEN else TEAL
            ax.hlines(k,lo,hi,colors=colour,lw=.95,zorder=3)
            ax.plot(estimate,k,"o",c=colour,ms=2.9,zorder=4)
        ax.axvline(0,ls="--",lw=.73,c=MUTED,zorder=1)
        ax.set(yticks=yy,yticklabels=[METHODS[m] for m in other] if i==0 else [],
               xlim=(min(0,*y0)-1.0,50 if i else max(*y1,0)+1.3),ylim=(len(yy)-.48,-.52))
        ax.set_title(title,loc="left",fontsize=7.0,weight="bold",pad=3)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        if i:
            ax.set_xticks(range(0,51,10))
        ax.tick_params(labelsize=5.2)
        clean(ax)
    print("Fig. 5 | official shared-support March macro strict F1 and cell F1:",
          {METHODS[m]:[fhs[METHODS[m],"macro"][k] for k in ("all_f1","cell_all_f1","op_ge10_f1")]
           for m in (md.CPST,md.FHS,md.BASE)},flush=True)
    return fig


def grid_plot(ax,rows,bounds,delta=False):
    map_base(ax,bounds,land="#F0F0EC")
    bins = defaultdict(list)
    outlines = defaultdict(set)
    west,south,east,north = bounds
    for r in rows:
        if r["domain"]!="locked":
            continue
        x,y = float(r["grid_west"]),float(r["grid_south"])
        if x+2<=west or x>=east or y+2<=south or y>=north:
            continue
        if r["dataset"]=="spatial2024":
            outlines[x,y].add("spatial2024")
            continue
        if r["dataset"]=="final_blind":
            outlines[x,y].add("final_blind")
        bins[x,y].append(r)
    field = "delta_f1_best_paper" if delta else "cpst_cell_all_f1"
    values = {}
    for cell,items in bins.items():
        support = sum(int(r["references"]) for r in items)
        windows = sum(int(r["windows"]) for r in items)
        pairs = [(float(r[field]),int(r["references"])) for r in items if r.get(field) and int(r["references"])]
        if support>=10 and windows>=2 and pairs:
            rates,weights = zip(*pairs,strict=True)
            values[cell] = np.average(rates,weights=weights)
    seq = LinearSegmentedColormap.from_list("cell_f1",("#ECF4F2","#5AAD9E",TEAL))
    div = LinearSegmentedColormap.from_list("gain",(RED,"#F0F1F1",TEAL))
    limit = max(.05,max(map(abs,values.values()),default=0.)) if delta else 1.
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    s = ScalarMappable(norm=Normalize(-limit,limit) if delta else Normalize(0,limit),cmap=div if delta else seq)
    for x,y in sorted(bins.keys()|outlines.keys()):
        if (x,y) in values:
            ax.add_patch(Rectangle((x,y),2,2,facecolor=s.to_rgba(values[x,y]),
                                   edgecolor="#4E5C61",linewidth=.43,zorder=3))
        if "spatial2024" in outlines[x,y]:
            ax.add_patch(Rectangle((x,y),2,2,fill=False,edgecolor=AMBER,lw=.69,zorder=4))
        if "final_blind" in outlines[x,y]:
            ax.add_patch(Rectangle((x+.13,y+.13),1.74,1.74,fill=False,edgecolor=PLUM,lw=.72,zorder=5))
    return s


def spatial():
    fig = pub.plate(215)
    rows = derived(md.FILES[1])
    grid = [r for r in rows if r["unit"]=="grid"]
    bounds = (82.,6.,138.,58.)
    section(fig,.029,.971,"a","1-cell detection accuracy")
    section(fig,.522,.971,"b","Strict F1 gain over the best paper")
    for j,x in enumerate((.071,.563)):
        ax = fig.add_axes([x,.559,.394,.364])
        sm = grid_plot(ax,grid,bounds,j==1)
        cax = fig.add_axes([x+.021,.522,.351,.011])
        cb = fig.colorbar(sm,cax=cax,orientation="horizontal",
                          format=FuncFormatter(lambda x,_:f"{x:.2g}".replace("-","−")))
        cb.ax.tick_params(labelsize=5.5,length=1.7,pad=1)
        cb.set_label("1-cell F1" if j==0 else "Δ strict F1",size=6.,labelpad=2)
    info(fig,.029,.474,"Each 2°×2° bin combines March 2024 and both 2026 cohorts by reference-count weighting.")
    info(fig,.029,.455,"Fill requires ≥2 windows and ≥10 fires. Amber: spatial holdout. Plum: independent test coverage.")
    info(fig,.029,.435,"Regional FY-4B FHS comparisons use common valid support and are shown in panel c.")
    banner(fig,.393,"c","Regional accuracy breakdown")
    choices = []
    region_names = ("Northern mid-latitude (2024)","Mainland Southeast Asia (2024)",
                    COHORTS["spatial2024"][0],COHORTS["final_blind"][0])
    for i,k in enumerate(md.REGIONS):
        dataset = ("march2024","march2024","spatial2024","final_blind")[i]
        domain = "common_fhs" if i<3 else "locked"
        choices.append(next(r for r in rows if r["unit"]=="region" and r["dataset"]==dataset
                            and r["domain"]==domain and r["group"]==k))
    region_names = [f"{name}\n(n = {int(r['references']):,})" for name,r in zip(region_names,choices,strict=True)]
    legend(fig,patches(("CPST-Fire","Best paper by 1-cell F1","FY-4B FHS","Baseline (2026)"),
                        (TEAL,PLUM,COLOURS[md.FHS],MUTED)),.350,size=6)
    for j,(x,k,l) in enumerate(((.235,"all_precision","Strict precision"),(.494,"all_recall","Strict recall"),
                               (.753,"cell_all_f1","1-cell F1"))):
        ax = fig.add_axes([x,.095,.212,.214])
        yy = np.arange(len(choices))
        for u,(r,y) in enumerate(zip(choices,yy,strict=True)):
            third = "fhs" if u<3 else "baseline"
            for sub,prefix,c in ((-.23,"cpst",TEAL),(0,"best_paper",PLUM),(.23,third,COLOURS[md.FHS] if u<3 else MUTED)):
                entry = r.get(f"{prefix}_{k}")
                if entry:
                    ax.barh(y+sub,float(entry),height=.185,color=c)
        ax.axhline(2.5,color="#AAB7BF",ls="--",lw=.56,zorder=0)
        ax.set(yticks=yy,yticklabels=region_names if j==0 else [],ylim=(len(yy)-.5,-.5),
               xlim=(0,.60),xticks=(0,.2,.4,.6))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value,_:f"{value:.1f}"))
        ax.tick_params(axis="y",labelsize=5.55)
        ax.set_title(l,loc="left",fontsize=7.0,weight="bold")
        clean(ax)
    info(fig,.029,.041,"Regional rates pool counts by scan. Northern and mainland regions exclude the spatial holdout. All 2024 bars share FHS support.")
    print("Fig. 6 | bins with sufficient support",sum(int(r["references"])>=10 and int(r["windows"])>=2
         for r in grid if r["domain"]=="locked" and r["dataset"]!="spatial2024"),
         "regional samples",[(r["group"],r["windows"],r["references"]) for r in choices],flush=True)
    return fig


def confirmation_six_hours(dataset):
    """Reapply the archive's one-cell rule at the missing six-hour time cut."""
    source = ev.SETS[dataset]
    cases,a = md.corpus(source)
    points = ev.local_points(2024 if source=="march" else 2026)
    times = points["utc"]
    if np.any(np.diff(times)<0):
        raise ValueError("Expected time-ordered catalogues")
    bound = np.searchsorted(a["window"],np.arange(len(cases)+1))
    counts = Counter()
    for i,c in enumerate(cases):
        w = c["window"]
        row = np.arange(bound[i],bound[i+1])
        row = row[a[md.CPST+"_mask"][row]&(a["y"][row]<=0)]
        if not len(row):
            continue
        stamp = datetime.fromisoformat(c["scan_utc"]).timestamp()
        radius = 6*3600
        start,stop = np.searchsorted(times,(stamp-radius-900,stamp+radius+900))
        p = ev.s5.catalog.nearby({k:v[start:stop] for k,v in points.items()},c)
        utc = np.full((w["height"],w["width"]),np.inf)
        y,x = a["row"][row]-w["row"],a["col"][row]-w["col"]
        utc[y,x] = a["utc"][row]
        confirmed = np.zeros(utc.shape,bool)
        for rr,cc,t in zip(p["row"]-w["row"],p["col"]-w["col"],p["utc"],strict=True):
            rr0,rr1 = max(0,int(rr)-1),min(len(utc),int(rr)+2)
            cc0,cc1 = max(0,int(cc)-1),min(utc.shape[1],int(cc)+2)
            if rr1>rr0 and cc1>cc0:
                confirmed[rr0:rr1,cc0:cc1] |= np.abs(utc[rr0:rr1,cc0:cc1]-t)<=radius
        z = a["y"][row]
        counts["unknown"] += int((confirmed[y,x]&(z<0)).sum())
        counts["bg"] += int((confirmed[y,x]&(z==0)).sum())
    return counts


def audit_curves(fig):
    table = pub.index_rows((r for r in inputs()[1]["multisensor_audit"]
        if r["scheme"]=="fixed" and r["model"]==md.CPST and r["radius"]=="1"),
        "dataset","phase","stratum","seconds")
    cohorts = ("final_blind","march2024")
    six = {d:confirmation_six_hours(d) for d in cohorts}
    matched = [table[d,"pooled","unknown","450"] for d in cohorts]
    fraction = sum(int(r["confirmed"]) for r in matched)/sum(int(r["total"]) for r in matched)
    info(fig,.050,.555,f"{fraction:.0%} of unmatched 1-cell alerts match a satellite fire within ±7.5 min.")
    legend(fig,[pub.marker_handle(COHORTS[d][0],COHORTS[d][2],COHORTS[d][1],ms=3.4)
                for d in cohorts]+[
                pub.marker_handle("Precision / confirmation","",INK,linestyle="-"),
                pub.marker_handle("F1 / audit proxy","",INK,linestyle="--"),
    ],.533,size=5.55)
    left = fig.add_axes([.088,.358,.373,.130])
    right = fig.add_axes([.574,.358,.373,.130])
    for d in cohorts:
        _,colour,marker,_ = COHORTS[d]
        row = table[d,"pooled","unknown","3600"]
        pooled = [score(d,md.CPST,"pooled",layer=layer) for layer in (pub.STRICT,ev.LAYERS[1][0])]
        precision = [float(r["all_precision"]) for r in pooled]+[float(row["audited_precision_1h"])]
        f1 = [float(r["all_f1"]) for r in pooled]+[float(row["proxy_f1_1h"])]
        left.plot(range(3),precision,c=colour,ls="-",marker=marker,ms=3.4,lw=1.1)
        left.plot(range(3),f1,c=colour,ls="--",marker=marker,ms=3.4,mfc="white",lw=.95)
        results = [table[d,"pooled","bg",str(t)] for t in (450,1800,3600,86400)]
        values = [int(r["confirmed"]) for r in results]
        values.insert(3,six[d]["bg"])
        if any(b<a for a,b in zip(values[:-1],values[1:],strict=True)):
            raise ValueError("Nonmonotone catalogue matching after the six-hour audit")
        right.plot(range(5),np.asarray(values)/int(results[0]["total"]),c=colour,marker=marker,ms=3.4,lw=1.1)
    left.set(ylim=(-.04,1.06),yticks=(0,.25,.50,.75,1),xlim=(-.20,2.20),xticks=range(3),
             xticklabels=("Strict VIIRS","Synchronous union","±1 h multisensor audit"),ylabel="Precision & proxy F1")
    right.set(ylim=(-.04,1.06),yticks=(0,.25,.50,.75,1),xlim=(-.19,4.18),xticks=range(5),
              xticklabels=("±7.5 min","±30 min","±1 h","±6 h","±24 h"),ylabel="Confirmation fraction")
    for ax,title in ((left,"Precision and F1 by reference definition"),(right,"Catalogue background alerts")):
        ax.set_title(title,loc="left",fontsize=6.9,weight="bold")
        ax.tick_params(labelsize=5.5)
        clean(ax,"y")
    audits = [float(table["final_blind",p,"unknown","3600"]["audited_precision_1h"]) for p in ("pooled","day","night")]
    proxy = float(table["final_blind","pooled","unknown","3600"]["proxy_f1_1h"])
    info(fig,.028,.307,f"Independent test (2026), ±1 h: precision {audits[0]:.1%} "
         f"(day {audits[1]:.1%}, night {audits[2]:.1%}) · proxy F1 {proxy:.3f}.")
    print("Fig. 7 | catalogue support at ±1 h:",audits,"six-hour confirmed counts:",six,flush=True)


def multisensor():
    fig = pub.plate(217)
    banner(fig,.973,"a","Detection by fire radiative power · Independent test (2026)",
           "Operational F1 combines 1-cell precision with recall above the indicated FRP cut.")
    labels = ("Baseline","CPST-Fire","Best paper in each tier")
    colors = (MUTED,TEAL,PLUM)
    legend(fig,patches(labels,colors),.922,size=6.)
    tiers = ("all_f1","cell_all_f1","op_ge3_f1","op_ge10_f1")
    for x,phase in ((.078,"day"),(.564,"night")):
        ax = fig.add_axes([x,.648,.393,.209])
        results = [[metric("final_blind",m,k,phase) for k in tiers] for m in (md.BASE,md.CPST)]
        paper = [max(metric("final_blind",m,k,phase) for m in PAPERS) for k in tiers]
        results.append(paper)
        for j,(a,c) in enumerate(zip(results,colors,strict=True)):
            bars = ax.bar(np.arange(4)+(j-1)*.235,a,width=.208,color=c,zorder=3)
            if j==1:
                if phase=="day":
                    ax.bar_label(bars,labels=[f"{v:.3f}" if i>=2 and v>=.8 else "" for i,v in enumerate(a)],
                                 padding=2,fontsize=5.6,color=TEAL)
                else:
                    ax.annotate(f"{a[2]:.3f}",(2,a[2]),xytext=(0,3),textcoords="offset points",
                                ha="center",fontsize=5.6,color=TEAL)
                    ax.annotate(f"{a[3]:.3f}",(3,a[3]),xytext=(-2,3),textcoords="offset points",
                                ha="right",fontsize=5.6,color=TEAL)
            if j==2 and phase=="night":
                ax.annotate(f"{a[3]:.3f}",(3+.235,a[3]),xytext=(1,3),textcoords="offset points",
                            ha="left",fontsize=5.6,color=c)
        ax.axhline(.80,c=MUTED,ls="--",lw=.75,zorder=1)
        if phase=="day":
            ax.text(-.42,.82,"F1 = 0.80",fontsize=5.8,color=MUTED)
        ax.set(ylim=(0,1.06),xlim=(-.49,3.49),xticks=range(4),ylabel="F1 score",
               xticklabels=("All fires\nstrict","All fires\n1-cell","FRP ≥3 MW\noperational","FRP ≥10 MW\noperational"))
        ax.tick_params(labelsize=5.65)
        ax.set_title(phase.capitalize(),loc="left",fontsize=7.3,weight="bold")
        clean(ax,"y")
    banner(fig,.578,"b","Multisensor catalogue confirmation within one cell")
    audit_curves(fig)
    banner(fig,.263,"c","Nocturnal MODIS validation: recall versus alert burden")
    rows = pub.index_rows((r for r in inputs()[1]["modis_terra_night"] if r["scheme"]=="fixed"),"layer","model","radius")
    models = (md.CPST,md.BASE,*PAPERS)
    style = {
        md.CPST:(TEAL,"o"),md.BASE:(MUTED,"h"),"guard_net":(RED,"^"),"dcaf_paper":(BLUE,"v"),
        "asfwda":("#496731","*"),"leap":("#684183","D"),"msstf":("#8D573A","s"),"mtg_fta":(AMBER,">"),
    }
    for x,layer,title in ((.078,"terra30","MODIS confidence ≥30"),(.564,"terra80","MODIS confidence ≥80")):
        ax = fig.add_axes([x,.098,.393,.109])
        cloud = []
        for m in models:
            a,b = (rows[layer,m,k] for k in ("0","1"))
            n = int(b["alerts"])
            r0,r1 = (pub.number(v,"recall") for v in (a,b))
            c,glyph = style[m]
            cloud.append((n,r1,m))
            ax.plot([n,n],[r0,r1],lw=.56,c=c,alpha=.66,zorder=2)
            ax.plot(n,r0,marker=glyph,ms=3.05,ls="none",mfc="white",mec=c,mew=.63,zorder=3)
            proposed = m==md.CPST
            ax.plot(n,r1,marker=glyph,ms=5.35 if proposed else 3.25,ls="none",mfc=c,
                    mec="white" if proposed else c,mew=.80 if proposed else .52,zorder=5 if proposed else 4)
            if proposed:
                ax.annotate("CPST-Fire",(n,r1),xytext=(8,-9),textcoords="offset points",
                            ha="left",va="top",fontsize=5.1,color=TEAL,
                            arrowprops=dict(arrowstyle="-",lw=.48,color=TEAL,shrinkA=1,shrinkB=2.8),
                            bbox=dict(facecolor="white",edgecolor="none",pad=.15))
        front = []
        best = -1.
        for point in sorted(cloud,key=lambda z:(z[0],-z[1])):
            if point[1]>best:
                best = point[1]
                front.append(point)
        ax.step([r[0] for r in front],[r[1] for r in front],where="post",c="#9BABB2",lw=.60,ls=":",zorder=1)
        ax.set(xlim=(0,1.085*max(t[0] for t in cloud)),ylim=(0,1.05),yticks=(0,.2,.4,.6,.8,1.),
               xlabel="Alerts",ylabel="MODIS recall")
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f"{x/1000:g}k" if x else "0"))
        ax.set_title(title,fontsize=6.75,weight="bold",loc="left")
        clean(ax,"y")
        print("Fig. 7 | MODIS front",layer,[(METHODS[m],n,round(r,4)) for n,r,m in front],
              "CPST-Fire",next((n,r) for n,r,m in cloud if m==md.CPST),flush=True)
    legend(fig,[pub.marker_handle(METHODS[m],style[m][1],style[m][0],ms=3.3)
                for m in models],.054,ncol=8,size=5.15)
    info(fig,.029,.020,"No synchronous VIIRS fire matches. Open symbols: exact cell; filled: within 1 cell. Dotted line: observed 1-cell frontier.")
    return fig


def save(fig,path):
    size = s6.save_plate(fig,path)
    with Image.open(path) as im:
        corners = ((0,0),(im.width-1,0),(0,im.height-1),(im.width-1,im.height-1))
        rgb = im.convert("RGB")
        if not all(rgb.getpixel(p)==(255,255,255) for p in corners):
            raise ValueError(f"Canvas corner is not white: {path.name}")
        if im.width!=int(geographic.FIG_WIDTH_MM*pub.DPI/25.4):
            raise ValueError(f"Unexpected double-column width: {path.name}")
    if size>=LIMIT:
        raise ValueError(f"PNG exceeds {LIMIT} bytes: {path.name}")
    return size


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("numbers",type=int,nargs="*",help="Figure numbers 1–7; default: all")
    args = cli.parse_args()
    builders = (framework,study_domain,visual,mechanisms,benchmark,spatial,multisensor)
    which = args.numbers or range(1,len(FILES)+1)
    if any(n<1 or n>len(FILES) for n in which):
        cli.error("Use figure numbers 1–7.")
    font = findfont(FontProperties(family=list(FONT)),fallback_to_default=False)
    face = ft2font.FT2Font(font)
    OUT.mkdir(parents=True,exist_ok=True)
    with rc_context({**pub.STYLE,"font.family":"Helvetica","axes.unicode_minus":True}):
        for n in which:
            fig = builders[n-1]()
            for text in fig.findobj(Text):
                if PROHIBITED.search(text.get_text()):
                    raise ValueError(f"Unapproved figure terminology in figure {n}: {text.get_text()!r}")
                for glyph in text.get_text():
                    if glyph=="→" or (ord(glyph)>127 and not face.get_char_index(ord(glyph))):
                        raise ValueError(f"Unsupported Helvetica glyph {glyph!r} in figure {n}")
                text.get_fontproperties().set_file(font)
            name = FILES[n-1]
            print(name,save(fig,OUT/name),"bytes",flush=True)
            fig.clear()


if __name__=="__main__":
    main()
