"""Monochromatic AGRI radiances (W m^-2 sr^-1 um^-1), temperatures (K), areas (m²)."""

import numpy as np
import torch
from torch.nn import functional as F


C07, C13, C14 = 3.75, 10.8, 12.
H, C, K = 6.62607015e-34, 299792458., 1.380649e-23
C1, C2 = 2 * H * C**2 * 1e24, H * C / K * 1e6


def planck(t, wave=C07):
    expm1 = torch.expm1 if torch.is_tensor(t) else np.expm1
    return (C1 / wave**5) / expm1((C2 / wave) / t)


def temperature(radiance, wave=C07):
    log1p = torch.log1p if torch.is_tensor(radiance) else np.log1p
    return (C2 / wave) / log1p((C1 / wave**5) / radiance)


def slope(t, wave=C07):
    """dB/dT, including the stimulated-emission term."""
    b = planck(t, wave)
    return b * (C2 / wave) / t**2 * (1 + b * wave**5 / C1)


# NSMC's C07 design limit is an upper bound, not an in-orbit measurement.
SPEC_NOISE = float(.7 * slope(315.))
# Fit B(3.75 um) ~ a T^4 through the origin. Unit transmission, no SRF correction.
_hot = np.arange(650., 1301.)
MIR = float(5.670374419e-8 * np.sum(_hot**8) / np.sum(planck(_hot) * _hot**4))


def nedt(t, noise=SPEC_NOISE):
    return noise / slope(t)


def invert(obs, bg, sigma_bg, area, noise=SPEC_NOISE):
    """One background hypothesis. 'area' is the projected WGS84 footprint, already VZA-dependent."""
    lib = torch if torch.is_tensor(obs) else np
    dt = obs - bg
    b = planck(bg)
    dr = planck(obs) - b
    heating = lib.clip(dr, 0., None)
    sd = lib.sqrt(sigma_bg**2 + nedt(bg, noise)**2)
    sr = lib.sqrt((slope(bg) * sigma_bg)**2 + noise**2)
    power = 1.e-6 * MIR * area * heating
    return dict(bg=bg, sigma_bg=sigma_bg, delta_t=dt, z_fire=dt/sd, delta_r=dr,
                z_r=dr/sr, p600=lib.clip(heating/(planck(600.)-b), 0., 1.),
                p800=lib.clip(heating/(planck(800.)-b), 0., 1.), frp_proxy_mw=power,
                asinh_frp=lib.asinh(power), asinh_dt=lib.asinh(dt))


def tile(a, device="cpu"):
    """Accept either an expansion NPZ or the same FY fields built directly from raw scans."""
    x = {}
    for k in ("c07", "c13", "c14", "eligible", "c07_valid", "c07_rail", "c13_valid", "c14_valid",
              "area", "sza", "vza", "edge", "lag_valid", "lag_c07", "lag_c13", "md_count",
              "md_median", "md_robust_std", "optical", "optical_valid"):
        value = torch.as_tensor(a[k], device=device)
        if k.startswith(("c13", "c14")):
            value = value.repeat_interleave(2, 0).repeat_interleave(2, 1)
        x[k] = value if value.dtype == torch.bool else value.float()
    x["valid"] = x["eligible"] & x["c07_valid"] & ~x["c07_rail"] & x["c13_valid"]
    x["c13"] = torch.where(x["c13_valid"], x["c13"], 285.)
    x["c14"] = torch.where(x["c14_valid"], x["c14"], x["c13"])
    return x


def neighbors(x, size, hole):
    """Gather annulus samples explicitly. Never subtract the center from a rounded sum."""
    r = size // 2
    grid = torch.arange(-r, r + 1, device=x.device).abs()
    keep = torch.maximum(grid[:, None], grid) > hole // 2
    padded = F.pad(x, (r, r, r, r))
    return padded.unfold(-2, size, 1).unfold(-2, size, 1)[..., keep]


def median(y, valid):
    """Masked midpoint median, including even samples. CUDA nanmedian indices are nondeterministic."""
    n = valid.sum(-1, keepdim=True)
    ordered = y.masked_fill(~valid, torch.inf).sort(-1).values
    pair = torch.cat(((n-1).clamp_min(0)//2, n//2), -1)
    return torch.where(n[..., 0] > 0, ordered.gather(-1, pair).mean(-1), 0.)



def _trim(values, valid):
    center = median(values, valid)
    distance = (values-center[..., None]).abs()
    limit = (3 * 1.4826 * median(distance, valid)).clamp_min(.5)
    return valid & (distance <= limit[..., None])


def _mean(values, mask):
    return (values * mask).sum(-1) / mask.sum(-1).clamp_min(1)


def _spatial(x, size):
    """Trim by MIR-minus-TIR. Regress in the full-rank basis (C13, C13-C14) with slope prior (1,0)."""
    b, split = x["c13"], x["c13"] - x["c14"]
    valid = neighbors(x["valid"], size, 3)
    t = neighbors(x["c07"], size, 3)
    u = neighbors(b, size, 3)
    v = neighbors(split, size, 3)
    y = t - u
    mask = _trim(y, valid)
    mt, mb, ms, my = (_mean(a, mask) for a in (t, u, v, y))
    u, v, y = u-mb[..., None], v-ms[..., None], y-my[..., None]
    uu = _mean(u*u, mask) + .25
    vv = _mean(v*v, mask) + .09
    uv, uy, vy = (_mean(a, mask) for a in (u*v, u*y, v*y))
    det = (uu*vv-uv.square()).clamp_min(.01)
    a = ((vv*uy-uv*vy)/det).clamp(-1, 1)
    d = ((uu*vy-uv*uy)/det).clamp(-2, 2)
    fitted = b + my + a*(b-mb) + d*(split-ms)
    residual = y - a[..., None]*u - d[..., None]*v
    var = _mean(residual.square(), mask) * (1 + 3/mask.sum(-1).clamp_min(1))
    n = mask.sum(-1)
    result = dict(count=n, mean=mt, b=mb, split=ms, bg=fitted, var=var)
    if size == 11:
        simple = _mean(t, valid)
        result.update(ring11=torch.where(valid.any(-1), simple, b),
                      ring_var=_mean((t-simple[..., None]).square(), valid))
    return result


def _weather(x, size, beta):
    m7, m13, mc = x["md_median"]
    b, t = x["c13"], x["c07"]
    d13 = b - m13
    valid = neighbors(x["valid"] & (x["md_count"] > 0), size, 3)
    # Remove the neighborhood shift only after accounting for the local C13 change.
    # This avoids subtracting the same synoptic warming twice.
    u = neighbors(t - m7 - beta*d13, size, 3)
    v = neighbors(t - b - mc, size, 3)
    mask = _trim(.5*(u+v), valid)
    offset, color = _mean(u, mask), _mean(v, mask)
    error = .5*(u+v-(offset+color)[..., None])
    return dict(count=mask.sum(-1), offset=offset, color=color, var=_mean(error.square(), mask))


def _blend(inner, outer, key):
    weight = (inner["count"]/8).clamp_max(1)
    return torch.lerp(outer[key], inner[key], weight)


def analytical(x, noise=SPEC_NOISE, beta=.75):
    """No short-history dependence. Return spatial fallback everywhere, plus gated multi-day evidence."""
    b, t = x["c13"], x["c07"]
    s5, s11, s21 = (_spatial(x, n) for n in (5, 11, 21))
    has_space = s21["count"] > 0

    def adaptive(key, fallback):
        wide = _blend(s11, s21, key)
        # Retain a wide context even with excellent near support.
        weight = .75 * (s5["count"]/8).clamp_max(1)
        return torch.where(has_space, torch.lerp(wide, s5[key], weight), fallback)

    spatial = adaptive("bg", b)
    var = adaptive("var", 9.)
    sensor = nedt(spatial, noise)
    sigma = (var-sensor.square()).clamp_min(.15**2).sqrt()
    w11, w21 = (_weather(x, n, beta) for n in (11, 21))
    offset, color, weather_var = (_blend(w11, w21, k) for k in ("offset", "color", "var"))
    m7, m13, mc = x["md_median"]
    days = x["md_count"]
    available = days > 0
    forecast = .5 * (m7 + beta*(b-m13) + offset + b + mc + color)
    bg = torch.where(available, forecast, spatial)
    # MAD of prior days, synoptic spread and uncertainty of the finite-day median.
    sd7, sd13, sdc = x["md_robust_std"]
    prior = .25 * (sd7.square() + beta**2*sd13.square() + sdc.square())
    extra = torch.where(w21["count"] > 0, weather_var, 4.)
    sensor2 = nedt(bg, noise).square()
    md_var = (extra-sensor2).clamp_min(.15**2) + (prior+sensor2+.25)/days.clamp_min(1)
    md_sd = torch.where(available, md_var.sqrt(), sigma)
    z = torch.where(available, (t-bg)/(md_sd.square()+sensor2).sqrt(), 0.)
    return dict(bg=bg, sigma_bg=md_sd, z_md=z, md_missing=~available, spatial=spatial,
                sigma_spatial=sigma, trimmed=adaptive("mean", b), ring11=s11["ring11"],
                sigma_ring=(s11["ring_var"]-nedt(s11["ring11"], noise).square()).clamp_min(.15**2).sqrt(),
                ring13=adaptive("b", b), ring_split=adaptive("split", b-x["c14"]),
                n5=s5["count"], n11=s11["count"], n21=s21["count"], md_n11=w11["count"],
                md_n21=w21["count"], md_offset=offset, md_color_offset=color)


def discrimination(x, a, context, dr):
    """Signal-only features. C08 never enters tile(), encode() or either background."""
    b, c = x["c13"], x["c14"]
    base = context["ring13"]
    d13 = planck(b, C13) - planck(base, C13)
    d14 = planck(c, C14) - planck(base-context["ring_split"], C14)
    good = x["valid"]
    def block(t):
        return F.avg_pool2d(t[None], 2, 2)[0].repeat_interleave(2, 0).repeat_interleave(2, 1)*4
    r = planck(x["c07"].clamp_min(150.))
    count = block(good.float())
    others = count-good.float()
    sibling = torch.where(others>0, r-(block(r*good)-r*good)/others.clamp_min(1), 0.)
    t8 = torch.as_tensor(a["c08"], device=b.device).float().repeat_interleave(2, 0).repeat_interleave(2, 1)
    ok8 = torch.as_tensor(a["c08_valid"], device=b.device) & ~torch.as_tensor(a["c08_rail"], device=b.device)
    ok8 = ok8.repeat_interleave(2, 0).repeat_interleave(2, 1)
    valid = neighbors(good & ok8, 11, 3)
    r8 = planck(t8.clamp_min(150.))
    excess = r8 - median(neighbors(r8, 11, 3), valid)
    ok8 = ok8 & valid.any(-1) & (count == 4)
    return dict(sibling_excess=sibling, sibling_count=others, split_anomaly=b-c-context["ring_split"],
                delta_r13=d13, delta_r14=d14, ratio13=dr/(d13.abs()+.2*slope(base, C13)),
                ratio14=dr/(d14.abs()+.2*slope(base-context["ring_split"], C14)),
                c08_valid=ok8, c08_excess=torch.where(ok8, excess, 0.),
                c08_mismatch=torch.where(ok8, excess-block(dr)/4, 0.))


def features(a, model, noise):
    """Stage 3 entry for a single raw/expanded tile, with no catalog fields or fitted normalizers."""
    from .bg_predictor import encode, predict

    x = tile(a, next(model.parameters()).device)
    f = encode(x)
    context = analytical(x, noise)
    result = {"context": context}
    for name in ("analytical", "full", "noshort"):
        if name == "analytical":
            mu, sd = context["bg"], context["sigma_bg"]
        else:
            mu, sd = predict(model, f, noshort=name == "noshort")
        result[name] = invert(x["c07"].clamp_min(150.), mu, sd, x["area"], noise)
    result["signal"] = discrimination(x, a, context, result["full"]["delta_r"])
    return result
