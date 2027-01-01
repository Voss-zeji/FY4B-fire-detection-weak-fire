"""Render the English manuscript plates from locked campaign data."""

import argparse
from functools import lru_cache
from pathlib import Path
import re

from matplotlib import colormaps, ft2font, rc_context
from matplotlib.colors import LogNorm
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.patches import ConnectionPatch, FancyArrowPatch, Patch, Rectangle
from matplotlib.text import Text
from matplotlib.transforms import ScaledTranslation
from matplotlib.ticker import FuncFormatter, MaxNLocator, MultipleLocator
import numpy as np
from PIL import Image
from pyproj import Transformer

from module1.inland import inland_mask_from_land_zip
from module1.reference import FULL_SIZE, GEOS_HEIGHT, NOMINAL_GRID_STEP_RAD, nominal_geos_crs
from . import figures as geographic, multiframe_figures as pub
from . import manuscript_data as md, stage6_eval as ev, stage6_figures as s6


OUT = md.OUT.with_name("figures")
FILES = (
    "fig01_framework_overview.png",
    "fig02_study_area_and_coverage.png",
    "fig_thermal_profiles.png",
    "fig05_accuracy_benchmark_sota_fhs.png",
    "fig04_module_ablation_and_mechanisms.png",
    "fig03_regional_detection_visual.png",
    "fig07_frp_tiers_and_multisensor_validation.png",
    "fig06_spatial_accuracy_distribution.png",
    "fig_reference_agreement.png",
)
LIMIT = 950_000
INK, MUTED, GRID = pub.INK, pub.MUTED, "#EAEFF2"
TEAL, BLUE, CLAY, PLUM, AMBER, OLIVE = pub.TEAL, pub.BLUE, pub.CLAY, pub.PURPLE, "#C87D00", "#5B7A3F"
RED, DARK = pub.CRIMSON, "#2A343B"
METHODS, PAPERS = md.LABELS,md.PAPERS
COHORTS = {
    "final_blind": ("VIIRS retest (2026)", TEAL, "o", "-"),
    "march2024": ("March 2024", BLUE, "s", "--"),
    "native2026": ("Regional sample (2026)", CLAY, "^", "-."),
    "spatial2024": ("Spatial subset", AMBER, "D", ":"),
}
FONT = ("Helvetica",)
MASK = "#D8DEE1"
FLOW = "#4A5D68"
PROHIBITED = re.compile(
    r"\b(?:FINAL|Native 2026|early|cal|dev|\d+w|SubpixelMSSTFv2|CausalUNet2DT|"
    r"CausalConvNeXt2DT|Ring11|C07|crop|Stage\s*[56][A-Z]?|R21|R46|Hole3_off|sun_d07)\b|[|→]|\d\s*x\s*\d",re.IGNORECASE)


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
        strict = [int(score(name,md.CPST,p)["all_ref"]) if (name,p) not in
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
    ax.text(start,y_bar+1.15,"1,000 km (at 25°N)",ha="left",fontsize=5.55,zorder=6,
            bbox=dict(facecolor="white",edgecolor="none",pad=.65))
    ax.add_patch(FancyArrowPatch((.948,.860),(.948,.930),transform=ax.transAxes,
                                arrowstyle="-|>", mutation_scale=6, lw=.9,color=INK,zorder=7))
    ax.text(.948,.947,"N",transform=ax.transAxes,ha="center",fontsize=5.9)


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
    keys = ("calibrated","development","march2024","spatial2024","native2026","final_blind")
    labels = ("Training & calibration","Development","March 2024",COHORTS["spatial2024"][0],
              COHORTS["native2026"][0],COHORTS["final_blind"][0])
    markers = ("o","^","s","s","D","P")
    ax = fig.add_axes([.065,.448,.603,.465])
    bounds = (35.,-38.,155.,68.)
    map_base(ax,bounds)
    ax.xaxis.set_major_locator(MultipleLocator(20))
    ax.yaxis.set_major_locator(MultipleLocator(20))
    points = density_points()
    w,s,e,north = bounds
    density,xe,ye = np.histogram2d(*points.T,bins=(np.arange(w,e+2,2),np.arange(s,north+2,2)))
    shade = ax.pcolormesh(xe,ye,np.ma.masked_less_equal(density.T,0),cmap="YlGnBu",
                         norm=LogNorm(vmin=1,vmax=density.max()),alpha=.55,zorder=1.1)
    cb = fig.colorbar(shade,cax=fig.add_axes([.178,.414,.361,.011]),orientation="horizontal",
                     ticks=[x for x in (1,10,100,1000,5000) if x<=density.max()],
                     format=FuncFormatter(lambda x,_:f"{x:,.0f}"))
    cb.set_label("Synchronous VIIRS / MODIS reference cells per 2°×2° bin",size=5.75,labelpad=2)
    cb.ax.tick_params(labelsize=5.4,length=2)
    for key,c,m in zip((*keys,"final_night_modis_terra"),(*colors,DARK),(*markers,"x"),strict=True):
        xy = locations(cases[key])
        ax.scatter(*xy.T,s=25 if key in ("spatial2024","final_blind") else 10,marker=m,edgecolors=c if key=="spatial2024" else None if m=="x" else "white",
                   facecolors="none" if key=="spatial2024" else c,
                   linewidths=.68 if key=="spatial2024" or m=="x" else .25,zorder=5 if key=="spatial2024" else 4)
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
    summary.plot(.025,.055,"x",color=DARK,ms=4)
    summary.text(.075,.055,f"{n['final_night_modis_terra'][0]} MODIS-only night windows",fontsize=6.5,va="center")
    ax.text(81,65.8,"Northern mid-high lat.",color=FLOW,size=5.7,zorder=7)
    ax.text(72,12,"Mainland SE Asia",color=FLOW,size=5.7,zorder=7)
    # Place the enlargement over the western Indian Ocean.
    inset = ax.inset_axes([.005,.20,.25,.27])
    west,south,east,north = (94.,9.,109.,26.)
    terra_x,terra_y,terra = land_geometry((west,south,east,north))
    inset.contourf(terra_x,terra_y,terra,levels=[.5,1.5],colors=["#E9F0F0"])
    inset.contour(terra_x,terra_y,terra,levels=[.5],colors=[MUTED],linewidths=.36)
    for key,c,m in zip(keys,colors,markers,strict=True):
        xy = locations(cases[key])
        inset.scatter(*xy.T,s=10,marker=m,facecolors="none" if key=="spatial2024" else c,
                      edgecolors=c if key=="spatial2024" else "white",lw=.4)
    inset.set(xlim=(west,east),ylim=(south,north),xticks=[],yticks=[])
    for spine in inset.spines.values():
        spine.set_visible(True)
        spine.set_color(MUTED)
        spine.set_linewidth(.5)
    ax.add_patch(Rectangle((west,south),east-west,north-south,fill=False,ls="--",lw=.65,ec=FLOW,zorder=6))
    inset.text(.53,.075,"SE Asia",transform=inset.transAxes,ha="center",size=5.25,
               bbox=dict(fc="white",ec="none",pad=.45))
    fig.add_artist(ConnectionPatch((1,.67),(west,south),coordsA=inset.transAxes,coordsB=ax.transData,
                                   color="#AEBFC2",ls="--",lw=.55,alpha=.65,zorder=4))
    banner(fig,.345,"b","Registered windows and same-cell reference support")
    cohorts = (("march2024","2024 March",BLUE),("spatial2024","    Spatial subset",AMBER),
               ("native2026","2026 Regional",CLAY),("final_blind","2026 VIIRS retest",TEAL),
               ("final_night_modis_terra","    MODIS night*",DARK))
    for j,(title,x,width) in enumerate((("Windows",.203,.209),("Day ref.",.463,.209),("Night ref.",.724,.236))):
        bx = fig.add_axes([x,.104,width,.176])
        values = [n[key][j] for key,_,_ in cohorts]
        if j==2:
            terra = next(r for r in inputs()[1]["modis_terra_night"]
                         if r["scheme"]=="fixed" and r["model"]==md.CPST and r["layer"]=="terra30")
            values[-1] = int(terra["ref"])
        colours = [c for _,_,c in cohorts]
        bars = bx.barh(range(len(values)),values,color=colours,height=.60)
        bx.bar_label(bars,labels=[f"{v:,}" if v else "—" for v in values],padding=2,fontsize=5.8)
        bx.set(xlim=(0,1.32*max(values)),ylim=(4.5,-.5),xticks=[],yticks=range(len(values)),
               yticklabels=[name for _,name,_ in cohorts] if j==0 else [])
        bx.tick_params(axis="y",length=0)
        bx.set_title(title,loc="left",size=7,weight="bold")
        bx.spines["bottom"].set_visible(False)
    info(fig,.032,.044,"Spatial subset is within March. *Separate MODIS night cohort (confidence ≥30); other rows use VIIRS.")
    outside = sum(int(((xy[:,0]<bounds[0])|(xy[:,0]>bounds[2])|(xy[:,1]<bounds[1])|(xy[:,1]>bounds[3])).sum())
                  for xy in (md.centers(cases[k]) for k in (*keys,"final_night_modis_terra") if k!="spatial2024"))
    if outside:
        raise ValueError(f"{outside} window centers outside the study map")
    return fig


def framework():
    fig = pub.plate(155)
    ax = fig.add_axes([0,0,1,1],xlim=(0,1),ylim=(0,1))
    ax.set_axis_off()
    scene = scenes()[0]
    lock = inputs()[0]
    s6.verified(ev.f.LOCK,lock["stage6_selection_sha256"])
    selection = ev.f.read(ev.f.LOCK)
    variants = selection["selected"][md.CPST]["phases"]
    day,night = (variants[p]["recipe"] for p in ("day","night"))
    if (day["scope"],night["scope"],night["budget"])!=("window","scan",1.0):
        raise ValueError("Unexpected aggregation scope or nighttime retention budget")
    raw = np.where(scene["valid"],scene["c07"],np.nan)
    lo,hi = np.nanpercentile(raw,[2,99])
    thermal = colormaps["inferno"].with_extremes(bad=MASK)

    def text(x,y,label,colour=INK,size=6.5,bold=False):
        ax.text(x,y,label,color=colour,fontsize=size,weight="bold" if bold else "normal",
                va="center",ha="center",linespacing=1.43)

    def arrow(x,y,u,v,c=FLOW):
        ax.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle="-|>",mutation_scale=8,color=c,lw=.85))

    def tile(x,y,w,colour,label=None):
        ax.add_patch(Rectangle((x,y),w,.059,facecolor=colour+"17",edgecolor=colour,lw=.6))
        if label:
            text(x+w/2,y+.029,label,colour,6.15,True)

    section(fig,.026,.947,"a","Causal AGRI input")
    text(.136,.886,"3.75 μm brightness temperature",BLUE,6.3,True)
    for i,(offset,frame) in enumerate(zip(scene["offset_min"],raw,strict=True)):
        x,y = .038+.019*i,.726-.066*i
        thumb = fig.add_axes([x,y,.091,.091*183/155])
        thumb.imshow(frame,cmap=thermal,vmin=lo,vmax=hi,interpolation="nearest")
        thumb.set_axis_off()
        label = f"t − {abs(int(offset))} min" if offset else "t min"
        text(x+.130,y+.086,label,BLUE,5.8)
    text(.126,.408,f"{selection['future_slots']} future frames",BLUE,6.4,True)
    for j,label in enumerate(("CLM · cloud mask","Solar / view geometry","Multiday background")):
        tile(.035,.321-.079*j,.180,BLUE,label)

    section(fig,.276,.947,"b","Physics-guided branch")
    ax.plot([.264,.966],[.909,.909],lw=.65,c=GRID)
    for r in range(5):
        for c in range(5):
            inside = 0<r<4 and 0<c<4
            fill = CLAY if (r,c)==(2,2) else MASK if inside else TEAL
            ax.add_patch(Rectangle((.304+.021*c,.701+.024*r),.021,.024,
                                   facecolor=fill,edgecolor="white",lw=.65))
    text(.354,.853,"Wide blind spot",TEAL,6.6,True)
    text(.354,.664,"3×3 masked · outer ring",MUTED,5.95)
    text(.354,.618,"Planck residual  Z$_R$  (Eq. 1)",INK,6.4)
    arrow(.433,.758,.500,.758)
    xs = np.linspace(.526,.658,5)
    ys = [.739,.753,.743,.788,.800]
    ax.plot(xs,ys,"o-",color=TEAL,ms=3,lw=1.05)
    ax.plot([.512,.672],[.716,.716],color=GRID,lw=.8)
    text(.592,.853,"Five-frame aggregation",TEAL,6.6,True)
    text(.592,.664,"History through t",MUTED,5.95)
    text(.592,.618,"Causal score  Z$_5$  (Eq. 2)",INK,6.4)
    arrow(.684,.758,.738,.758)
    xs = np.linspace(.769,.923,5)
    ax.plot(xs,[.737,.744,.773,.790,.812],ls="--",color=MUTED,lw=.9)
    ax.plot(xs,[.727,.735,.780,.755,.768],"o-",color=CLAY,ms=3,lw=1.05)
    text(.846,.853,"Daytime detrending",CLAY,6.6,True)
    text(.846,.664,"Local spatial sharpening",MUTED,5.95)
    text(.846,.618,"Detrending and L$_4$  (Eqs. 3–4)",INK,6.4)
    arrow(.221,.745,.285,.745)

    section(fig,.276,.552,"c","Learning and anchor")
    ax.plot([.264,.966],[.516,.516],lw=.65,c=GRID)
    text(.360,.459,"Diurnal anchor (+ CTA)",PLUM,6.5,True)
    text(.360,.399,"Anchor rank and budget $K$",PLUM,6.05)
    for j,label in enumerate(("U-Net 2D+T","MSSTF","ConvNeXt")):
        x = .481+.091*j
        tile(x,.407,.085,TEAL)
        xx = np.array([x+.029,x+.0425,x+.056])
        yy = ([.450,.459,.450] if j==0 else [.450,.450,.459] if j==1 else [.459,.450,.450])
        ax.plot(xx,yy,"o-",ms=2,lw=.55,c=TEAL)
        text(x+.0425,.424,label,TEAL,5.75,True)
    arrow(.749,.439,.783,.439)
    text(.864,.458,"Detection head",TEAL,6.3,True)
    text(.864,.403,"Center head",TEAL,6.3,True)
    text(.864,.366,"1-cell halo negative penalty",MUTED,5.75)
    arrow(.221,.451,.266,.451)
    arrow(.360,.371,.360,.316,PLUM)
    for x in (.5235,.6145,.7055):
        ax.plot([x,x],[.407,.380],color=TEAL,lw=.75)
    ax.plot([.5235,.7055],[.380,.380],color=TEAL,lw=.75)
    arrow(.6145,.380,.6145,.316,TEAL)
    for y in (.458,.403):
        arrow(.934,y,.951,y,TEAL)
    ax.plot([.951,.951,.690],[.458,.344,.344],color=TEAL,lw=.75)
    arrow(.690,.344,.690,.316,TEAL)
    ax.plot([.938,.979,.979,.765],[.768,.768,.323,.323],color=CLAY,lw=.75)
    arrow(.765,.323,.765,.274,CLAY)

    section(fig,.276,.305,"d","Day / night alert selection")
    for x,y,k,label,c in (
        (.271,.181,.504,"Day · per window",CLAY),
        (.271,.063,.504,"Night · per scan",BLUE)):
        ax.add_patch(Rectangle((x,y),k,.090,facecolor=c+"14",edgecolor="none"))
        text(x+.092,y+.061,label,c,6.3,True)
        if c==CLAY:
            text(x+.342,y+.061,"76% three backbones + 24% physics",c,6)
            text(x+.252,y+.023,f"{1-day['weight']:.0%} anchor + {day['weight']:.0%} hybrid rank  ·  round({day['budget']:g} $K$)",INK,6.15)
        else:
            text(x+.342,y+.061,"U-Net + MSSTF scores feed boosted tree",c,6)
            text(x+.252,y+.023,f"{1-night['weight']:.0%} anchor + {night['weight']:.0%} tree score  ·  budget $K$",INK,6.15)
        arrow(.777,y+.045,.820,.173,c)
    out = fig.add_axes([.835,.096,.124,.124*183/155])
    out.imshow(raw[-1],cmap=thermal,vmin=lo,vmax=hi,interpolation="nearest")
    r,c = np.nonzero(scene[md.CPST+"_mask"])
    out.scatter(c,r,s=3,facecolors="none",edgecolors="#75E0CF",linewidths=.4)
    out.set_axis_off()
    text(.898,.072,"CPST-Fire alerts",TEAL,6.45,True)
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
    expected = np.argwhere(night["y"]!=-9)
    observed = np.unique(np.column_stack((r[keep],col[keep])),axis=0)
    if len(observed)!=keep.sum() or not np.array_equal(observed,expected):
        raise ValueError("Incomplete support for the nighttime scene")
    night[md.CPST+"_mask"] = np.zeros_like(night["y"],dtype=bool)
    night[md.CPST+"_mask"][r[keep],col[keep]] = z[md.CPST+"_mask"][keep]
    return day,night


def example_pair(scene):
    previous,current = (scene[m+"_mask"] for m in (md.CTA,md.CPST))
    hits = np.argwhere(current&~previous&(scene["y"]>0))
    removed = np.argwhere(previous&~current&np.isin(scene["y"],[-1,0]))
    # Row-major ordering breaks tied Chebyshev distances without using the thermal signal.
    distances = np.max(np.abs(hits[:,None,:]-removed),axis=2)
    a,b = np.unravel_index(np.argmin(distances),distances.shape)
    return hits[a],removed[b]


def pair_origin(scene,pair):
    first,second = pair
    return np.clip((first+second)//2-8,0,np.array(scene["y"].shape)-17)


def thermal_profiles():
    fig = pub.plate(152)
    symbols = (("New same-cell hit","s",TEAL),("Removed unresolved alert","^",PLUM))
    legend(fig,[pub.marker_handle(title,marker,c,ms=4.2) for title,marker,c in symbols],.988)
    for i,scene in enumerate(scenes()):
        top = .914-.429*i
        pair = example_pair(scene)
        offsets = scene["offset_min"]
        raw = np.where(scene["valid"],scene["c07"],np.nan)
        zr = np.where(scene["valid"],scene["h3_zr"],np.nan)
        first,second = pair
        if scene["y"][tuple(second)]!=-1:
            raise ValueError("Unexpected reference class for removed alert")
        stamp = inputs()[0]["showcase"]["scan_utc"] if i==0 else str(scene["scan_utc"])
        separation = int(np.max(np.abs(first-second)))
        section(fig,.028,top,"ad"[i],("Day" if i==0 else "Night")+" · "+stamp[11:16]+" UTC")
        info(fig,.048,top-.028,f"Pair sep. = {separation} cell{'s' if separation!=1 else ''}",5.7)
        section(fig,.353,top,"be"[i],"3.75 μm brightness temperature")
        section(fig,.693,top,"cf"[i],"Standardized residual")
        ax = fig.add_axes([.048,top-.326,.237,.237*183/152])
        r0,c0 = pair_origin(scene,pair)
        local = raw[-1,r0:r0+17,c0:c0+17]
        im = ax.imshow(local,cmap=colormaps["inferno"].with_extremes(bad=MASK),interpolation="nearest",
                       extent=(c0-.5,c0+16.5,r0+16.5,r0-.5))
        for (r,c),(_,marker,color) in zip(pair,symbols,strict=True):
            ax.scatter(c,r,s=20,marker=marker,edgecolors="white",linewidths=.7,facecolors=color)
        ax.plot([c0+1,c0+6],[r0+14.6]*2,color="white",lw=1.3)
        ax.text(c0+3.5,r0+13.4,"10 km",ha="center",color="white",size=5.3,
                bbox=dict(fc=DARK,ec="none",pad=.5))
        ax.set(xticks=[c0,c0+8,c0+16],yticks=[r0,r0+8,r0+16])
        ax.tick_params(labelsize=5.8,length=2,pad=2)
        ax.set_xlabel("Column",labelpad=1,size=6.2)
        ax.set_ylabel("Row",labelpad=.4,size=6.2)
        cb = fig.colorbar(im,cax=fig.add_axes([.296,top-.305,.008,.252]),
                          ticks=np.linspace(*im.get_clim(),3),format=FuncFormatter(lambda x,_:f"{x:.0f}"))
        cb.ax.tick_params(labelsize=5.25,pad=1,length=1)
        cb.ax.set_title("K",fontsize=5.9)
        for j,(arr,ylab) in enumerate(((raw,"Brightness temperature (K)"),(zr,"Standardized residual"))):
            ax = fig.add_axes([.405+.309*j,top-.326,.239,.292])
            values = np.array([arr[:,r,c] for r,c in pair])
            spread = max(np.nanmax(values)-np.nanmin(values),.1)
            for v,(_,mark,col) in zip(values,symbols,strict=True):
                ax.plot(offsets,v,marker=mark,ms=4.3,color=col,lw=1.1)
                if np.isfinite(v[-1]):
                    shift = 0
                    if abs(values[0,-1]-values[1,-1]) < .1*spread:
                        shift = 4 if v[-1]==values[:,-1].max() else -4
                    ax.annotate(f"{v[-1]:.2f}",(0,v[-1]),xytext=(4,shift),textcoords="offset points",
                                color=col,fontsize=5.95,va="center")
            ax.set(xlim=(-64,16),xticks=offsets,ylim=(np.nanmin(values)-.12*spread,np.nanmax(values)+.12*spread),
                   xlabel="Minutes from target scan",ylabel=ylab)
            if i==0 and j==1:
                spike = np.flatnonzero(offsets==-30)[0]
                ax.annotate("−30 min",(-30,values[0,spike]),xytext=(8,-12),textcoords="offset points",
                            color=TEAL,fontsize=5.5,arrowprops=dict(arrowstyle="-",color=TEAL,lw=.5))
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{v:.0f}".replace("-","−")))
            clean(ax,"y")
        for k,((r,c),(_,marker,color)) in enumerate(zip(pair,symbols,strict=True)):
            fig.text(.364+.318*k,top-.398,("New hit" if k==0 else "Removed alert")+f" at ({r}, {c})",
                     size=6.45,ha="left",color=color,weight="bold")
    info(fig,.028,.014,"Coordinates are zero-based (row, column) within each 64 × 64 scene. Gray indicates masked cells. Pairs minimize Chebyshev distance.",6.35)
    return fig


def visual():
    fig = pub.plate(148)
    for i,scene in enumerate(scenes()):
        y = scene["y"]
        old,new = (scene[m+"_mask"] for m in (md.CTA,md.CPST))
        stamp = inputs()[0]["showcase"]["scan_utc"] if i==0 else str(scene["scan_utc"])
        top = .959-i*.443
        fig.text(.025,top,("Day" if i==0 else "Night")+"   "+stamp[:16].replace("T"," ")+" UTC",size=8.1,weight="bold")
        info(fig,.49,top,f"{int((y>0).sum())} VIIRS reference cells   ·   64 × 64 AGRI cells",6.75)
        raw = np.where(scene["valid"][4],scene["c07"][4],np.nan)
        valid = y>=-1
        r0,c0 = pair_origin(scene,example_pair(scene))
        lo,hi = np.nanpercentile(raw,[2,99])
        for j,title in enumerate(("3.75 μm BT","+ CTA","CPST-Fire","Alert changes")):
            x = .027+j*.244
            section(fig,x,top-.049,chr(97+4*i+j),title)
            ax = fig.add_axes([x,top-.348,.208,.208*183/148])
            ax.set(xticks=[],yticks=[],xlim=(-.5,63.5),ylim=(63.5,-.5))
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color("#CCD5D7")
                spine.set_linewidth(.45)
            if j==0:
                im = ax.imshow(raw,cmap=colormaps["inferno"].with_extremes(bad=MASK),interpolation="nearest",
                               vmin=lo,vmax=hi)
                cb = fig.colorbar(im,cax=fig.add_axes([x+.009,top-.364,.190,.010]),
                                  orientation="horizontal",ticks=np.linspace(*im.get_clim(),3),
                                  format=FuncFormatter(lambda v,_:f"{v:.1f} K"))
                cb.ax.tick_params(labelsize=5.45,length=1.35,pad=1.3)
                ax.plot([3,13],[59,59],lw=1.2,color="white")
                ax.text(8,56,"20 km",color="white",size=5.6,ha="center",bbox=dict(fc=DARK,ec="none",pad=.6))
                ax.add_patch(Rectangle((c0-.5,r0-.5),17,17,fill=False,ls="--",lw=.9,ec="white"))
                ax.text(c0+8,max(2,r0-2),"Fig. 3",ha="center",va="center",color="white",size=5.35,
                        bbox=dict(fc=DARK,ec="none",pad=.6))
                continue
            ax.imshow(valid,cmap=colormaps["Greys_r"],vmin=-4,vmax=1,interpolation="nearest")
            if j in (1,2):
                ax.imshow(raw,cmap="Greys_r",vmin=lo,vmax=hi,alpha=.16,interpolation="nearest")
            if j==3:
                marks = ((new&~old,BLUE,"^"),(old&~new,PLUM,"x"))
                label = f"{int((new&~old).sum())} added, {int((old&~new).sum())} removed"
            else:
                m = md.CTA if j==1 else md.CPST
                active = scene[m+"_mask"]
                marks = (((y>0)&~active,MUTED,"."),(active&(y==-1),AMBER,"o"),
                         (active&(y>0),TEAL,"s"),(active&(y==0),RED,"x"))
                hits = int((active&(y>0)).sum())
                alerts,refs = int(active.sum()),int((y>0).sum())
                label = f"P / R / F1: {hits/alerts:.2f} / {hits/refs:.2f} / {2*hits/(alerts+refs):.2f}"
            for select,color,marker in marks:
                yy,xx = np.nonzero(select)
                ax.scatter(xx,yy,marker=marker,s=(13 if marker=="x" else 9) if j==3 else 8 if marker=="x" else 4,
                           color=color,lw=.7 if marker=="x" else 0)
            if i==0 or j==3:
                ax.add_patch(Rectangle((c0-.5,r0-.5),17,17,fill=False,ls="--",lw=.60,ec=FLOW,alpha=.75))
            if j==3 and i==0:
                zoom = ax.inset_axes([.55,.55,.44,.44])
                zoom.imshow(raw,cmap="Greys_r",vmin=lo,vmax=hi,alpha=.20,interpolation="nearest")
                for selection,color,marker in marks:
                    yy,xx = np.nonzero(selection)
                    inside = (xx>=c0)&(xx<c0+17)&(yy>=r0)&(yy<r0+17)
                    zoom.scatter(xx[inside],yy[inside],marker=marker,s=15,linewidths=.8,color=color)
                zoom.set(xlim=(c0-1.45,c0+17.45),ylim=(r0+17.45,r0-1.45),xticks=[],yticks=[])
                for spine in zoom.spines.values():
                    spine.set_visible(True)
                    spine.set_color(MUTED)
                    spine.set_linewidth(.6)
                zoom.set_title("Fire-cluster detail",fontsize=5.3,pad=3.0)
                ax.add_artist(ConnectionPatch((c0+16.5,r0-.5),(0,0),coordsA=ax.transData,coordsB=zoom.transAxes,
                                              arrowstyle="<-",mutation_scale=5,color="#B9C7CB",lw=.48,zorder=2))
            fig.text(x+.104,top-.371,label,ha="center",fontsize=5.9)
    legend(fig,[pub.marker_handle(label,symbol,c,ms=3.8) for label,symbol,c in (
        ("Hit","s",TEAL),("Miss",".",MUTED),("Unresolved","o",AMBER),("Background","x",RED),
        ("Added","^",BLUE),("Removed","x",PLUM))],.083,x=.50,size=6.5)
    return fig


@lru_cache
def derived(name):
    return pub.read_table(md.OUT,name)


GROUP = "final_blind"
RADII = (("all_f1","Same-cell F1"),("cell_all_f1","One-cell F1"))
PHASES = (("day","Day",CLAY),("night","Night",BLUE),("macro","Macro",TEAL))


@lru_cache
def deltas():
    return pub.index_rows((r for r in inputs()[1]["intervals"] if r["baseline"]==md.CTA
                           and r["layer"]==pub.STRICT and r["scheme"]=="fixed"),"dataset","phase","metric")


def intervals(ax,groups,key,labels,limits):
    ax.axvline(0,color=MUTED,lw=.8,ls="--")
    for i,(dataset,phase,c) in enumerate(groups):
        row = deltas()[dataset,phase,key]
        lo,hi = [100*float(row[k]) for k in ("lo","hi")]
        delta = 100*(metric(dataset,md.CPST,key,phase)-metric(dataset,md.CTA,key,phase))
        if abs(delta-100*float(row["delta"]))>.0001:
            raise ValueError("Paired estimate differs from the frozen comparison")
        ax.hlines(i,lo,hi,lw=1.4,color=c)
        ax.plot(delta,i,"o",ms=4.6,mec="white",mew=.6,color=c)
        tx = max(.12,hi+.14) if -.8<hi<0 else hi+.14
        ax.text(tx,i,signed(delta,3),va="center",color=c,size=6.1)
    ax.set(yticks=range(len(groups)),yticklabels=labels,ylim=(len(groups)-.5,-.5),xlim=limits)
    clean(ax)


def benchmark():
    fig = pub.plate(217)
    section(fig,.028,.969,"a","2026 precision–recall")
    section(fig,.530,.969,"b","CPST-Fire − + CTA")
    section(fig,.028,.620,"c","March 2024 · common clear-sky support")
    section(fig,.530,.620,"d","2026 · adapted methods")
    section(fig,.028,.244,"e","2026 · alert composition")
    order = (md.CPST,md.CTA,md.SSB,md.BASE,*PAPERS)
    palette = {md.CPST:TEAL,md.CTA:PLUM,md.SSB:BLUE,md.BASE:MUTED,md.FHS:DARK}
    ax = fig.add_axes([.083,.691,.392,.237])
    recall = np.linspace(.024,.48,320)
    for f1 in (.1,.2,.3,.4):
        valid = recall>f1/2
        p = f1*recall[valid]/(2*recall[valid]-f1)
        ax.plot(recall[valid],p,ls="--",color="#C6CFD1",lw=.61,zorder=1)
        xx = (.060,.125,.211,.348)[round(10*f1)-1]
        pp = f1*xx/(2*xx-f1)
        if pp<.67:
            ax.text(xx,pp+.006,f"{f1:.1f}",color=MUTED,size=5.25,ha="center",
                    bbox=dict(fc="white",ec="none",pad=.45))
    shifts = ((7,6),(10,-4),(10,-7),(-5,-14),(-5,16),(8,0),(-8,-10),(-20,-9),(-8,7),(-10,-10))
    for m,(dx,dy) in zip(order,shifts,strict=True):
        x,y,n = [metric(GROUP,m,k) for k in ("all_recall","all_precision","alerts")]
        c = palette.get(m,MUTED)
        ax.scatter(x,y,s=.26*np.sqrt(n),color=c,edgecolors="white",linewidths=.55,zorder=3)
        ax.annotate(METHODS[m],(x,y),xytext=(dx,dy),textcoords="offset points",
                    ha="right" if dx<0 else "left",va="center",color=c,size=5.25,
                    arrowprops=dict(arrowstyle="-",lw=.43,color=c,shrinkA=1,shrinkB=3))
    ax.set(xlim=(0,.49),ylim=(.245,.65),xlabel="Macro recall",ylabel="Macro precision")
    clean(ax,"both")
    info(fig,.554,.932,"95% date-block intervals · macro and by phase",5.65)
    for j,(key,title) in enumerate(RADII):
        ax = fig.add_axes([.629,.816-.132*j,.336,.084])
        intervals(ax,[(GROUP,p,c) for p,_,c in PHASES],key,[n for _,n,_ in PHASES],(-1,8))
        ax.set_title(title,loc="left",size=6.0,pad=2)
        if j:
            ax.set_xlabel("F1 difference (percentage points)",size=5.9)
        else:
            ax.tick_params(labelbottom=False)

    march = {r["model"]:r for r in derived(md.FILES[0])
             if r["dataset"]=="march2024" and r["domain"]=="common_fhs" and r["phase"]=="macro"}
    support = march[METHODS[md.CPST]]
    info(fig,.052,.591,f"{int(support['windows']):,} windows · {int(support['eligible']):,} cells · macro F1",5.65)
    info(fig,.554,.591,"Macro F1 · diamonds show global equal-alert F1",5.65)
    for j in range(2):
        methods = (md.CPST,md.FHS,*PAPERS) if j==0 else (md.CPST,*PAPERS)
        ax = fig.add_axes([.153+.489*j,.348,.330,.218])
        for i,m in enumerate(methods):
            color = palette.get(m,MUTED)
            for k,(key,_) in enumerate(RADII):
                value = float(march[METHODS[m]][key]) if j==0 else metric(GROUP,m,key)
                y = i+(k-.5)*.32
                ax.barh(y,value,height=.28,color=color,alpha=1 if k==0 else .42)
                if j:
                    equal = metric(GROUP,m,key,scheme="global")
                    ax.plot(equal,y,"D",ms=2.8,mfc="white",mec=DARK,mew=.6)
        ax.set(yticks=range(len(methods)),yticklabels=[METHODS[m] for m in methods],
               ylim=(len(methods)-.51,-.52),xlim=(0,.60),xticks=(0,.15,.30,.45,.60))
        clean(ax)
    ratios = [float(support[key])/float(march[METHODS[md.FHS]][key]) for key,_ in RADII]
    pp = 100*(float(support["all_f1"])-float(march["FY-4B FHS"]["all_f1"]))
    fig.text(.153,.300,f"Same cell: {ratios[0]:.1f}× FHS ({signed(pp)} pp) · One cell: {ratios[1]:.1f}× FHS",
             color=TEAL,size=5.8,weight="bold")
    legend(fig,patches(("Same cell","Within one cell"),(MUTED,"#C8CED1"))+
           [pub.marker_handle("Global equal-alert F1","D",DARK,hollow=True,ms=3.2)],
           .311,x=.782,size=5.25)
    legend(fig,patches(("Same-cell hit","Unresolved","Background"),(TEAL,AMBER,PLUM)),.256,x=.755,size=5.7)
    ax = fig.add_axes([.179,.060,.785,.145])
    labels, totals = [], []
    for p,label,_ in PHASES[:2]:
        for m in (md.CTA,md.CPST):
            r = score(GROUP,m,p)
            start = 0
            for key,c in zip(("all_tp","unknown","bg"),(TEAL,AMBER,PLUM),strict=True):
                value = int(r[key])
                ax.barh(len(labels),value,left=start,height=.65,color=c)
                ax.text(start+value/2,len(labels),f"{value:,}",ha="center",va="center",size=5.5,color="white")
                start += value
            if start!=int(r["alerts"]):
                raise ValueError("Alert composition does not sum to issued alerts")
            totals.append(start)
            label_total = f"{start:,}"
            if m==md.CPST:
                label_total += f"  ({signed(start-totals[-2],0)} vs + CTA)"
            ax.text(start+145,len(labels),label_total,va="center",size=5.55,weight="bold")
            labels.append(label+"  "+METHODS[m])
    ax.set(yticks=range(4),yticklabels=labels,ylim=(3.55,-.55),xlim=(0,1.30*max(totals)),xticks=range(0,max(totals),2500),
           xlabel="Issued alerts")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{v:,.0f}"))
    clean(ax)
    return fig


def mechanisms():
    fig = pub.plate(185)
    rows = derived(md.FILES[2])
    banner(fig,.956,"a","Frozen configurations in the 42 retest windows")
    legend(fig,[pub.marker_handle(t,m,c,ms=4,linestyle="-") for t,m,c in (
        ("Same-cell F1","o",TEAL),("One-cell F1","s",BLUE))],.918)
    progression = pub.index_rows((r for r in rows if r["type"]=="progression" and r["dataset"]==GROUP),
                                 "phase","model")
    cpst_label = next(label for phase,label in progression if phase=="day" and "(CPST-Fire)" in label)
    for x,phase,mid in ((.096,"day",md.SSB),(.576,"night",md.CTA)):
        ax = fig.add_axes([x,.690,.367,.182])
        methods = (md.BASE,mid,md.CPST)
        for (key,_),marker,c in zip(RADII,("o","s"),(TEAL,BLUE),strict=True):
            values = [metric(GROUP,m,key,phase) for m in methods]
            ax.plot(range(3),values,color=c,marker=marker,lw=1.25,ms=4)
            for j,v in enumerate(values):
                ax.annotate(f"{v:.3f}",(j,v),xytext=(0,6),textcoords="offset points",ha="center",color=c,fontsize=6.2)
        ax.set(xticks=range(3),xticklabels=[METHODS[m] for m in methods],xlim=(-.27,2.27),ylim=(.28,.63),ylabel="F1")
        ax.set_title(phase.title(),loc="left",size=7.5,weight="bold",color=CLAY if phase=="day" else BLUE)
        clean(ax,"y")
        bg = fig.add_axes([x,.510,.367,.115])
        values = [-100*float(progression[phase,label]["background_reduction"])
                  for label in (METHODS[md.BASE],METHODS[mid],cpst_label)]
        c = CLAY if phase=="day" else BLUE
        bg.axhline(0,color=MUTED,lw=.55)
        bg.vlines(range(3),0,values,color=c,lw=2)
        bg.scatter(range(3),values,color=c,s=10,zorder=3)
        for j,v in enumerate(values):
            bg.annotate((signed(v,1) if v else "0")+"%",(j,v),xytext=(0,3) if v>=0 else (-6,0),
                        textcoords="offset points",ha="center" if v>=0 else "right",
                        va="baseline" if v>=0 else "center",size=5.8,color=c)
        bg.set(xlim=(-.27,2.27),xticks=[],ylim=((-82 if phase=="night" else -93),58),yticks=(-60,0,30),ylabel="Bg. alert Δ (%)")
        clean(bg,"y")
    section(fig,.028,.445,"b","Clear-sky background validation")
    section(fig,.499,.445,"c","Daytime calibration · center versus neighbors")
    rmse = pub.index_rows((r for r in rows if r["type"]=="rmse"),"model","mode")
    ax = fig.add_axes([.091,.117,.347,.238])
    for j,(mode,c) in enumerate((("lags_enabled",TEAL),("lags_disabled",BLUE))):
        vals = [float(rmse[m,mode]["value"]) for m in ("Ring11","SSB narrow blind spot","SSB wide blind spot")]
        bars = ax.bar(np.arange(3)+(j-.5)*.365,vals,width=.329,color=c)
        ax.bar_label(bars,fmt="%.3f",fontsize=5.7,padding=2)
        ax.annotate(signed(100*(vals[-1]/vals[0]-1),1)+"%",(2+(j-.5)*.365,vals[-1]),
                    xytext=(0,10),textcoords="offset points",ha="center",fontsize=5.25,color=c)
    ax.set(ylabel="3.75 μm RMSE (K)",ylim=(0,1.70),xticks=range(3),
           xticklabels=["11×11 ring","Narrow SSB","Wide SSB"])
    clean(ax,"y")
    legend(fig,patches(("Lags enabled","Lags disabled"),(TEAL,BLUE)),.415,x=.25)
    info(fig,.091,.063,"Wide SSB masks the 3×3 halo. Percentages relative to 11×11 ring.",5.75)
    signals = [r for r in rows if r["type"]=="pr_auc" and r["mode"]=="center_vs_exact_1cell_halo"]
    labels = {"C07 spatial Laplacian":"3.75 μm Laplacian","Residual local contrast":"Residual contrast",
              "C07 local contrast":"3.75 μm contrast","Detrended BTD slope":"Detrended BTD slope",
              "Detrended C07 change":"Detrended BT change"}
    ax = fig.add_axes([.676,.117,.280,.238])
    bars = ax.barh(range(5),[float(r["value"]) for r in signals],height=.53,color=[CLAY if r["model"].startswith("Detrended") else BLUE for r in signals])
    ax.bar_label(bars,fmt="%.3f",padding=2,fontsize=6.15)
    rate = int(signals[0]["n"])/(int(signals[0]["n"])+int(signals[0]["n_negative"]))
    ax.axvline(rate,c=MUTED,lw=.95,ls="--")
    ax.set(yticks=range(5),yticklabels=[labels[r["model"]] for r in signals],ylim=(4.5,-.5),xlim=(0,.47),xlabel="PR-AUC")
    clean(ax)
    info(fig,.512,.398,f"Dashed line: random baseline ({rate:.3f}).",5.75)
    legend(fig,patches(("Spatial","Temporal"),(BLUE,CLAY)),.416,x=.878,size=5.5)
    return fig


def fire_power():
    fig = pub.plate(193)
    cases,data = md.corpus("final_blind")
    phases = np.array([case["phase"] for case in cases])[data["window"]]
    labels = ("<3","3 to <10","≥10")
    method_colors = (MUTED,TEAL)
    methods = (md.CTA,md.CPST)
    legend(fig,[pub.marker_handle(METHODS[m],symbol,c,ms=4.4) for m,symbol,c in
                zip(methods,("o","s"),method_colors,strict=True)]+
           [pub.marker_handle("1-cell cum. ≥3 / ≥10 MW","D",INK,hollow=True,ms=3.8)],.906)
    missed = []
    for i,(p,title,_) in enumerate(PHASES[:2]):
        bands = (phases==p)&(data["y"]==np.arange(1,4)[:,None])
        n = bands.sum(axis=1)
        hits = [np.count_nonzero(bands & data[m+"_mask"],axis=1) for m in methods]
        for m,h in zip(methods,hits,strict=True):
            row = score(GROUP,m,p)
            if (int(n.sum()),int(h.sum()))!=(int(row["all_ref"]),int(row["all_tp"])):
                raise ValueError("Exclusive FRP counts disagree with locked same-cell totals")
        old,new = hits
        missed.append(n-new)
        x = .086+.481*i
        section(fig,x-.057,.953,"ab"[i],title+" · same-cell recall by FRP")
        ax = fig.add_axes([x,.575,.375,.267])
        ax.vlines(range(3),old/n,new/n,lw=1,color=MUTED,alpha=.65)
        for k,(m,h,marker,color) in enumerate(zip(methods,hits,("o","s"),method_colors,strict=True)):
            shift = -.05 if k==0 else .05
            ax.plot(np.arange(3)+shift,h/n,marker,ls="none",color=color,ms=4.2)
            for j,v in enumerate(h/n):
                offset = (-4,-10) if k==0 else (20,0) if (p,j)==("night",2) else (4,5)
                ax.annotate(f"{v:.1%}",(j+shift,v),xytext=offset,
                            textcoords="offset points",ha="center",va="center",size=5.95,color=color)
            cumulative = [metric(GROUP,m,key,p) for key in ("cell_ge3_recall","cell_ge10_recall")]
            ax.plot(np.arange(1,3)+2*shift,cumulative,"D",ls="none",ms=3.45,mfc="white",
                    mec=color,color=color,alpha=.9)
            if k:
                for j,v in enumerate(cumulative,1):
                    ax.annotate(f"{v:.1%}",(j+2*shift,v),xytext=(5,5),textcoords="offset points",
                                size=5.5,color=color)
        for j,v in enumerate(100*(new-old)/n):
            ax.text(j,-.076,signed(v,1)+" pp",ha="center",va="center",color=PLUM,size=5.55)
        ax.set(xticks=range(3),xticklabels=[f"{l} MW\n(n = {v:,})" for l,v in zip(labels,n,strict=True)],
               ylabel="Recall",xlim=(-.42,2.53),ylim=(-.145,1.035),yticks=np.arange(0,1.01,.2))
        clean(ax,"y")

    section(fig,.029,.453,"c","High-power 1-cell operating scores")
    section(fig,.537,.453,"d","Remaining same-cell misses")
    march = {r["model"]:r for r in derived(md.FILES[0])
             if r["dataset"]=="march2024" and r["domain"]=="common_fhs" and r["phase"]=="macro"}
    keys = ("op_ge3_f1","op_ge10_f1")
    comparisons = [[tuple(metric(GROUP,m,k,p) for m in methods) for k in keys]
                   for p in ("day","night")]
    comparisons.append([tuple(float(march[m][k]) for m in ("FY-4B FHS",METHODS[md.CPST])) for k in keys])
    ax = fig.add_axes([.113,.096,.390,.279])
    for i,(pairs,first_color) in enumerate(zip(comparisons,(MUTED,MUTED,DARK),strict=True)):
        for j,(old,new) in enumerate(pairs):
            y = 3*i+j
            ax.hlines(y,old,new,lw=.75,color=PLUM)
            ax.plot(old,y,"o",ms=3.8,mfc="white",mec=first_color,mew=.75)
            ax.plot(new,y,"s",ms=3.8,color=TEAL)
            ax.annotate(f"{old:.3f}",(old,y),xytext=(-4,0),textcoords="offset points",ha="right",
                        va="center",color=first_color,size=5.35)
            ax.annotate(f"{new:.3f}",(new,y),xytext=(4,0),textcoords="offset points",va="center",color=TEAL,size=5.55)
    ax.set(yticks=[0,1,3,4,6,7],yticklabels=("H$_3$","H$_{10}$")*3,
           ylim=(7.7,-.7),xlim=(0,1.08),xticks=(0,.25,.5,.75,1.),xlabel="Operating score")
    for y,label,c in ((.5,"Day\n2026",CLAY),(3.5,"Night\n2026",BLUE),(6.5,"Macro\n2024",BLUE)):
        ax.text(-.19,y,label,transform=ax.get_yaxis_transform(),ha="center",va="center",color=c,size=5.7)
    clean(ax)
    info(fig,.074,.398,"Open: + CTA (2026) / FY-4B FHS (2024)   ·   Filled: CPST-Fire",5.45)

    ax = fig.add_axes([.614,.096,.344,.279])
    legend(fig,patches(("Day","Night"),(CLAY,BLUE)),.420,x=.76,size=5.6)
    for j,(counts,c) in enumerate(zip(missed,(CLAY,BLUE),strict=True)):
        bars = ax.barh(np.arange(3)+(j-.5)*.35,counts,height=.29,color=c)
        ax.bar_label(bars,labels=[f"{v:,} ({v/counts.sum():.1%})" for v in counts],fontsize=5.75,padding=2)
    ax.set(yticks=range(3),yticklabels=[l+" MW" for l in labels],ylim=(2.51,-.51),
           xlim=(0,1.41*max(map(max,missed))),xlabel="Missed reference cells")
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{v:,.0f}"))
    clean(ax)
    return fig


def spatial():
    fig = pub.plate(203)
    rows = derived(md.FILES[1])
    bounds = (68.,-36.,154.,68.)
    groups = (("march2024","March 2024",BLUE),("native2026","Regional 2026",CLAY),(GROUP,"Retest 2026",TEAL))
    for i,(dataset,name,c) in enumerate(groups):
        group = [r for r in rows if r["unit"]=="grid" and r["domain"]=="locked" and r["dataset"]==dataset]
        windows = sum(int(r["windows"]) for r in group)
        refs = sum(int(r["references"]) for r in group)
        if refs!=int(score(dataset,md.CPST)["all_ref"]):
            raise ValueError("Map support differs from the frozen reference count")
        x = .048+i*.326
        section(fig,x-.022,.955,"abc"[i],f"{name} · {windows} windows")
        ax = fig.add_axes([x,.539,.272,.379])
        map_base(ax,bounds)
        ax.tick_params(labelsize=5.2,length=1.6,pad=1)
        ax.set_xticks((80,100,120,140))
        ax.yaxis.set_major_locator(MultipleLocator(30))
        for r in sorted(group,key=lambda r:int(r["references"]),reverse=True):
            n = int(r["references"])
            ax.scatter(int(r["grid_west"])+1,int(r["grid_south"])+1,s=6+7*np.log10(max(1,n)) if n else 4.1,
                       color=c if n else "none",edgecolors="white" if n else "#C3CED0",lw=.42,zorder=5)
        if dataset=="march2024":
            for west,south,width,height,caption,tx,ty in (
                (69,50,77,13.2,"Northern mid-high lat. · 50°N–63.2°N",72,65.4),
                (93,8,17,19,"Mainland SE Asia",72,31)):
                ax.add_patch(Rectangle((west,south),width,height,fill=False,ls="--",lw=.58,ec=FLOW,zorder=4))
                ax.text(tx,ty,caption,size=5.2,c=FLOW,zorder=6,va="center")
            subset = [r for r in rows if r["unit"]=="grid" and r["domain"]=="locked" and r["dataset"]=="spatial2024"]
            for r in subset:
                ax.add_patch(Rectangle((int(r["grid_west"]),int(r["grid_south"])),2,2,
                                       fill=False,ls="--",lw=.55,ec=AMBER,zorder=6))
            ax.text(72,-13,"Spatial holdout\n(dashed amber bins)",size=5.2,c=AMBER,zorder=6)
        fig.text(x+.136,.508,f"{refs:,} references · {sum(int(r['references'])>0 for r in group)}/{len(group)} nonzero bins",
                 ha="center",fontsize=5.75,color=c)
    legend(fig,[pub.marker_handle(f"{n:,}","o",INK if n else "#C3CED0",hollow=n==0,
                                  ms=np.sqrt(6+7*np.log10(max(1,n))) if n else 2)
                for n in (0,1,100,10000)],.485,size=5.65)
    section(fig,.027,.427,"d","Paired change vs + CTA")
    section(fig,.511,.427,"e","March 2024 · absolute regional F1")
    info(fig,.048,.399,"Day–night macro · 95% date-block intervals",5.7)
    info(fig,.534,.399,"Pooled · common FY-4B FHS support",5.7)
    cohorts = (groups[0],("spatial2024","Spatial subset",AMBER),*groups[1:])
    ax = fig.add_axes([.162,.106,.315,.245])
    ax.axvline(0,color=MUTED,lw=.65,ls="--")
    for i,(dataset,label,c) in enumerate(cohorts):
        for j,(key,_) in enumerate(RADII):
            row = deltas()[dataset,"macro",key]
            lo,delta,hi = [100*float(row[k]) for k in ("lo","delta","hi")]
            y = i+(j-.5)*.30
            ax.hlines(y,lo,hi,color=c,lw=1)
            ax.plot(delta,y,"o" if j==0 else "D",color=c,ms=3.6,mfc=c if j else "white",mew=.77)
            if dataset=="native2026":
                ax.annotate(signed(delta,2),(delta,y),xytext=(0,4),textcoords="offset points",ha="center",va="bottom",size=5.6,color=c,
                            bbox=dict(fc="white",ec="none",pad=.4))
    ax.set(xlim=(-2.6,5.15),yticks=range(4),yticklabels=[label for _,label,_ in cohorts],
           ylim=(3.57,-.55),xlabel="F1 difference (percentage points)")
    clean(ax)
    legend(fig,[pub.marker_handle(t,m,INK,hollow=j==0,ms=3.7)
                for j,((_,t),m) in enumerate(zip(RADII,("o","D"),strict=True))],.383,x=.29,size=5.55)

    ax = fig.add_axes([.683,.106,.277,.245])
    regional = pub.index_rows((r for r in rows if r["unit"]=="region" and r["domain"]=="common_fhs"),
                              "dataset","group")
    datasets = ("march2024","march2024","spatial2024")
    labels = ("Northern mid-high lat.","Mainland SE Asia","Spatial holdout subset")
    for i,(dataset,group) in enumerate(zip(datasets,md.REGIONS[:3],strict=True)):
        row = regional[dataset,group]
        if row["best_paper"]!=row["best_cell_paper"]:
            raise ValueError("Region has different same-cell and one-cell paper leaders")
        for j,(source,c) in enumerate((("cpst",TEAL),("best_paper",MUTED),("fhs",DARK))):
            for k,(key,_) in enumerate(RADII):
                value = float(row[f"{source}_{key}"])
                y = 3.6*i+j+(k-.5)*.34
                ax.barh(y,value,height=.30,color=c,alpha=1 if k==0 else .40)
                if j==1 and k==1:
                    ax.text(value+.012,y,row["best_paper"],color=MUTED,size=5.25,va="center")
    ax.set(xlim=(0,.52),yticks=np.arange(3)*3.6+1,yticklabels=labels,
           ylim=(9.65,-.64),xticks=(0,.1,.2,.3,.4,.5),xlabel="F1")
    clean(ax)
    legend(fig,patches(("CPST-Fire","Top adaptation","FY-4B FHS"),(TEAL,MUTED,DARK)),.383,x=.758,size=5.5)
    isolated = next(r for r in inputs()[1]["spatial_439"] if r["dataset"]=="spatial2024"
                    and r["phase"]=="night" and r["scheme"]=="fixed" and r["model"]==md.CPST and r["layer"]==pub.STRICT)
    info(fig,.534,.043,f"Dark bars: same cell · light: one cell. Isolated <3 MW night: {isolated['iso_tp']}/{isolated['iso_ref']}.",5.45)
    return fig


def reference_agreement():
    fig = pub.plate(207)
    tables = inputs()[1]
    audit = pub.index_rows((r for r in tables["multisensor_audit"] if r["scheme"]=="fixed" and r["model"]==md.CPST
                            and r["phase"]=="pooled" and r["radius"]=="1"),"dataset","stratum","seconds")
    near = audit[GROUP,"unknown","450"]
    hour = audit[GROUP,"bg","3600"]
    total = int(near["alerts"])
    counts = (int(near["strict_tp"]),int(near["confirmed"]),int(hour["confirmed"]),int(hour["total"])-int(hour["confirmed"]))
    if sum(counts)!=total or sum(counts[:3])!=int(hour["matched_1h"]):
        raise ValueError("Inconsistent catalogue support totals")
    banner(fig,.964,"a",f"Catalogue support for {total:,} CPST-Fire alerts · 42 retest windows")
    ax = fig.add_axes([.038,.851,.924,.068])
    ax.set(xlim=(0,total),ylim=(-.5,.5))
    ax.set_axis_off()
    start = 0
    colours = (TEAL,BLUE,PLUM,MUTED)
    for value,c in zip(counts,colours,strict=True):
        ax.barh(0,value,left=start,color=c,height=.77)
        ax.text(start+value/2,0,f"{value:,}",ha="center",va="center",size=6.7,color="white")
        start += value
    for j,(label,value,c) in enumerate(zip(("Same-cell VIIRS","Nearby ±7.5 min","Additional · ±1 h","Unsupported at ±1 h"),
                                           counts,colours,strict=True)):
        x = .040+.239*j
        fig.text(x,.818,label,size=6.8,color=c,weight="bold")
        fig.text(x,.785,f"{value/total:.2%} of alerts",size=6.25,color=INK)
        if j==1:
            fig.text(x,.760,"(1-cell exclusion)",size=5.6,color=MUTED)
    # The cumulative fractions are documented in the bilingual caption.
    banner(fig,.716,"b","Catalogue background alerts with a match within one cell")
    ax = fig.add_axes([.109,.472,.832,.192])
    for k,label,c,marker in (("march2024","March 2024",BLUE,"s"),(GROUP,"Retest 2026",TEAL,"o")):
        rows = [audit[k,"bg",t] for t in ("450","1800","3600","43200","86400")]
        totals = {int(r["total"]) for r in rows}
        if len(totals)!=1:
            raise ValueError("Background denominator changes across time windows")
        values = [100*float(r["confirmation_rate"]) for r in rows]
        ax.plot(range(5),values,marker=marker,ms=4.4,mec="white",mew=.5,color=c,lw=1.15,
                label=f"{label} (n = {totals.pop():,})")
        for i,v in enumerate(values):
            if i:
                ax.annotate(f"{v:.1f}%",(i,v),xytext=(0,6 if k==GROUP else -9),textcoords="offset points",
                            color=c,ha="center",fontsize=6.25)
    ax.set(xlim=(-.14,4.15),ylim=(-8,78),ylabel="Alerts with support (%)",xticks=range(5),
           xticklabels=("±7.5 min","±30 min","±1 h","±12 h","±24 h"),
           xlabel="Time window (nested, non-linear scale)")
    ax.legend(loc="upper left",fontsize=6.35)
    clean(ax,"y")
    banner(fig,.342,"c","Nighttime MODIS recall and alert burden · 12 windows")
    terra = pub.index_rows((r for r in tables["modis_terra_night"] if r["scheme"]=="fixed"),"layer","model","radius")
    legend(fig,[pub.marker_handle("Same cell","o",INK,hollow=True),pub.marker_handle("Within one cell","o",INK)],.322)
    methods = (("leap",PLUM,"D"),("guard_net",CLAY,"^"),(md.CTA,BLUE,"s"),(md.CPST,TEAL,"o"),(md.BASE,MUTED,"v"))
    for i,layer in enumerate(("terra30","terra80")):
        ax = fig.add_axes([.088+.481*i,.113,.389,.159])
        ref = int(terra[layer,md.CPST,"0"]["ref"])
        ax.set_title(f"Confidence ≥{layer[5:]} · {ref} references",size=7.1,loc="left")
        for m,c,marker in methods:
            r0,r1 = (terra[layer,m,d] for d in ("0","1"))
            x = int(r0["alerts"])
            y = [100*float(r["recall"]) for r in (r0,r1)]
            # Keep the shared alert count on the axis and separate coincident markers in print space.
            dx = {md.CTA:-2.8,md.CPST:2.8}.get(m,0)
            transform = ax.transData + ScaledTranslation(dx/72,0,fig.dpi_scale_trans)
            ax.vlines(x,*y,color=c,lw=1,transform=transform)
            for j,v in enumerate(y):
                ax.plot(x,v,marker,ms=3.8,mfc=c if j else "white",mec=c,mew=.85,transform=transform)
        shared = int(terra[layer,md.CPST,"0"]["alerts"])
        if shared!=int(terra[layer,md.CTA,"0"]["alerts"]):
            raise ValueError("Expected a shared MODIS alert count")
        ax.axvline(shared,color="#B9C6C9",lw=.52,ls=":",zorder=0)
        ax.text(shared,66.3,f"Shared {shared:,}",ha="center",fontsize=5.25,color=FLOW,
                bbox=dict(fc="white",ec="none",pad=.7))
        if i==0:
            ax.annotate("Higher recall, fewer alerts",xy=(.06,.93),xytext=(.36,.89),xycoords="axes fraction",
                        textcoords="axes fraction",ha="center",size=5.25,color="#72858A",
                        arrowprops=dict(arrowstyle="->",lw=.6,color="#A6B6B9"))
        ax.set(xlim=(4900,10400),ylim=(65,100),xticks=(5000,6000,7000,8000,9000,10000),
               xlabel="Issued alerts",ylabel="Recall (%)")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{v:,.0f}"))
        clean(ax,"y")
    legend(fig,[pub.marker_handle(METHODS[m],marker,c) for m,c,marker in methods],.061)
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
        if not int(115*pub.DPI/25.4)<=im.height<=int(218*pub.DPI/25.4):
            raise ValueError(f"Unexpected publication height: {path.name}")
    if size>=LIMIT:
        raise ValueError(f"PNG exceeds {LIMIT} bytes: {path.name}")
    return size


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("numbers",type=int,nargs="*",help="Figure numbers 1–9; default: all")
    args = cli.parse_args()
    builders = (framework,study_domain,thermal_profiles,benchmark,mechanisms,visual,fire_power,spatial,reference_agreement)
    which = args.numbers or range(1,len(FILES)+1)
    if any(n<1 or n>len(FILES) for n in which):
        cli.error("Use figure numbers 1–9.")
    font = findfont(FontProperties(family=list(FONT)),fallback_to_default=False)
    face = ft2font.FT2Font(font)
    OUT.mkdir(parents=True,exist_ok=True)
    with rc_context({**pub.STYLE,"font.family":"Helvetica","axes.unicode_minus":True,
                     "mathtext.fontset":"custom","mathtext.rm":"Helvetica","mathtext.it":"Helvetica:italic",
                     "mathtext.bf":"Helvetica"}):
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
