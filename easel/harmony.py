"""harmony: colour schemes and colour/composition checks from two sources (our own code, numbers only).

  - "Guide to Creating Color Schemes" (Ann Maulina, Art Rocket web article, `color-theory.pdf`): the measured value /
    saturation / hue ladders, the RYB wheel, the "voices in a room" panels.
  - Jeannie Lee, "My Manga World" (Walter Foster, `composition.pdf`): focal points, eye lines, value steps.

DATA lives in `_research/How-to-draw-books/DATA/{color_theory,composition}/` with provenance on every value.

`scheme` (op) builds full value ramps from one colour; `run` adds WARN-only checks to `check`. Everything here is
deterministic: no randomness and no global state. Nothing replaces pen.ramp, so existing documents replay unchanged."""
import colorsys, math
import numpy as np
from scipy import ndimage as ndi
from core import pen, BadOp
import render as R


def P(code, where, detail, fix, sev="WARN", **kw): return dict(code=code, where=where, detail=detail, fix=fix, severity=sev, **kw)


# =================================================================== measured constants (DATA/color_theory/*.json)
# The RYB wheel on the article's p21, sampled at mid-ring, red at the top, going clockwise: RGB hue of each 12 wedges.
RYB_HUES = [0, 334, 288, 270, 210, 177, 117, 77, 57, 43, 25, 19]
_HP = [0, 19, 25, 43, 57, 77, 117, 177, 210, 270, 288, 334, 360]          # hue -> wheel position (12 steps, 0 = red)
_PP = [12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0]

STOPS = (5, 20, 35, 50, 65, 80, 95)                                       # p14-16, handwritten V labels (HSV value, 0-100)
SAT_RATIO = {5: 0.28, 20: 0.31, 35: 0.68, 50: 1.0, 65: 0.75, 80: 0.65, 95: 0.28}   # measured S / halftone S on the p14-16 green ladder
HUE_STEP = 10.0                                                           # "H -10 / H +10" per step on p14-16; measured 8.6-13.8 deg
WARM_POLE, COOL_POLE = 50.0, 260.0                                        # the article's sun/moon arrows: toward yellow / toward blue-violet
TONES = ("deep3", "deep", "shadow", "base", "half_light", "light", "highlight")   # the article's 7 named steps, dark accent ... highlight

# "voices in a room" panels, p23: the crossed-out panel's colours have S 0.55-0.86, C* 35-83; both ticked panels have
# muted colours S <= 0.32, C* <= 28 (the one loud voice is S 0.79). Thresholds are the midpoints of that gap.
LOUD_S, LOUD_C = 0.44, 32.0
LOUD_V = 0.40                                                             # estimated: dark saturated navy (V 0.32) reads quiet on the panel
LOUD_MIN_SHARE = 0.03                                                     # estimated (smallest merged loud hue family on the panel is 6%)
PARTNER_SAT = 0.32                                                        # the muted panel's most saturated swatch


def hue_pos(h):
    """RGB hue (deg) -> position on the article's RYB wheel, 0..12 (red at 0, clockwise)"""
    return np.interp(np.mod(h, 360.0), _HP, _PP) % 12.0


def pos_hue(p):
    """wheel position -> RGB hue (deg)"""
    return float(np.interp(np.mod(p, 12.0), _PP[::-1], _HP[::-1])) % 360.0


def _hsv(hexc):
    h, s, v = colorsys.rgb_to_hsv(*pen._hex(hexc)); return h * 360.0, s, v


def _hex(h, s, v): return pen.to_hex(colorsys.hsv_to_rgb((h % 360.0) / 360.0, max(0.0, min(1.0, s)), max(0.0, min(1.0, v))))


def toward(h, pole, step):
    """rotate hue h toward pole by step degrees along the shortest arc, never past the pole"""
    d = (pole - h + 540.0) % 360.0 - 180.0
    return h + (min(step, abs(d)) * (1.0 if d >= 0 else -1.0))


# =================================================================== ramp and scheme builders
def ramp_stops(base, light="warm", stops=None, hue_step=None, sat_ratio=None):
    """base colour (the halftone) -> [(stop, hex)] for the 7 stops. Value changes shift the hue: light side toward one
    pole, dark side toward the other (p13: light and shadow hues go opposite ways); saturation is highest at
    the halftone and drops toward both ends (rule #2, p10; measured ratios)."""
    if light not in ("warm", "cool"): raise BadOp("scheme light must be warm or cool", "warm = warm lights / cool shadows")
    stops = list(stops or STOPS)
    if len(stops) != 7 or stops != sorted(stops): raise BadOp("scheme stops must be 7 increasing values (V 0-100)", "default 5,20,35,50,65,80,95")
    if stops[3] != 50: raise BadOp("scheme stops: the 4th stop is the halftone and must be 50", "gaps may vary either side of it")
    h, s, v = _hsv(base); step = HUE_STEP if hue_step is None else float(hue_step)
    table = dict(SAT_RATIO, **{int(k): float(x) for k, x in (sat_ratio or {}).items()})
    lit, dark = (WARM_POLE, COOL_POLE) if light == "warm" else (COOL_POLE, WARM_POLE)
    out = []
    keys = sorted(table)
    for i, sv in enumerate(stops):
        k = i - 3
        hh = toward(h, lit if k > 0 else dark, abs(k) * step) if k and s > 0.06 else h
        ratio = float(np.interp(sv, keys, [table[x] for x in keys]))
        vv = v * sv / 50.0 if sv <= 50 else v + (sv - 50.0) / 45.0 * (0.95 - v)
        out.append((sv, _hex(hh, s * ratio, max(0.0, min(1.0, vv)))))
    return out


def ramp_tones(base, light="warm", stops=None, hue_step=None, sat_ratio=None):
    """the palette entry: the 7 stops as tones (base, shadow, deep, deep2, deep3, half_light, light, highlight, rim)"""
    st = ramp_stops(base, light, stops, hue_step, sat_ratio)
    d = dict(zip(TONES, (x[1] for x in st)))
    d["deep2"] = d["deep3"]; d["rim"] = d["light"]            # shade levels 3-4 and rims keep working on a scheme colour
    return d


PARTNERS = {"monochromatic": (), "analogous": (-1, 1), "complementary": (6,), "split": (5, 7), "triadic": (4, 8), "tetradic": (3, 6, 9)}
ROLE = {"analogous": ("ana1", "ana2"), "complementary": ("comp",), "split": ("split1", "split2"), "triadic": ("tri1", "tri2"),
        "tetradic": ("tet1", "tet2", "tet3"), "monochromatic": ()}


def build_scheme(name, base, kind="analogous", light="warm", stops=None, hue_step=None, partner_sat=None, loud="main", value=None):
    """-> ({palette name: tones}, info). The main colour keeps its saturation; partners are muted to S 0.32 unless
    loud="all" (rule #3, p23). Partners are placed on the measured RYB wheel, as the article recommends (tip #1, p20)."""
    if kind not in PARTNERS: raise BadOp(f"unknown scheme type '{kind}'", f"types: {', '.join(PARTNERS)}")
    if loud not in ("main", "all", "none"): raise BadOp("scheme loud must be main, all or none")
    h, s, v = _hsv(base)
    if value is not None: v = max(0.05, min(1.0, float(value) / 100.0)); base = _hex(h, s, v)
    info = {"main": name, "base": base, "hsv": [round(h, 1), round(s * 100, 1), round(v * 100, 1)], "ryb_pos": round(float(hue_pos(h)), 2),
            "type": kind, "light": light}
    psat = PARTNER_SAT if partner_sat is None else float(partner_sat)
    if loud == "none":
        base = _hex(h, min(s, psat), v); info["base"] = base
    cols = {name: ramp_tones(base, light, stops, hue_step)}
    pos0 = float(hue_pos(h)); roles = {}
    for off, role in zip(PARTNERS[kind], ROLE[kind]):
        hp = pos_hue(pos0 + off)
        sp = s if loud == "all" else min(s, psat)
        nm = f"{name}_{role}"
        cols[nm] = ramp_tones(_hex(hp, sp, v), light, stops, hue_step)
        roles[nm] = {"hue": round(hp, 1), "s": round(sp * 100, 1), "ryb_offset": off}
    info["partners"] = roles
    if v > 0.75 or v < 0.25:
        info["note"] = f"base V {v * 100:.0f} is far from a halftone (the article builds from V 50); the ramp has little room on one side"
    return cols, info


# =================================================================== pixel statistics
def hsv_arr(rgb):
    """rgb 0..1 HxWx3 -> H (deg), S, V"""
    mx = rgb.max(-1); mn = rgb.min(-1); d = mx - mn
    s = np.where(mx > 1e-6, d / np.where(mx > 1e-6, mx, 1), 0.0)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]; h = np.zeros_like(mx); nz = d > 1e-6
    rc = np.where(nz, (mx - r) / np.where(nz, d, 1), 0); gc = np.where(nz, (mx - g) / np.where(nz, d, 1), 0); bc = np.where(nz, (mx - b) / np.where(nz, d, 1), 0)
    h = np.where(r == mx, bc - gc, np.where(g == mx, 2 + rc - bc, 4 + gc - rc)); h = (h / 6.0) % 1.0
    return h * 360.0, s, mx


def subsample(a, side=256):
    k = max(1, int(max(a.shape[:2]) / side))
    return a[::k, ::k] if k > 1 else a


def colour_stats(rgb, mask):
    """same metric for easel composites and for the books' illustrations. rgb: float 0..1, mask: subject pixels."""
    rgb = subsample(np.asarray(rgb, float)); mask = subsample(np.asarray(mask, bool))
    n = int(mask.sum())
    if n < 40: return None
    H, S, V = hsv_arr(rgb); lab = pen.lab(rgb); C = np.hypot(lab[..., 1], lab[..., 2])
    H, S, V, C = H[mask], S[mask], V[mask], C[mask]; L = lab[..., 0][mask]
    pos = np.round(hue_pos(H)).astype(int) % 12
    loud = (S >= LOUD_S) & (V >= LOUD_V) & (C >= LOUD_C)
    chromatic = (S >= 0.15) & (V >= 0.12)
    lshare = np.bincount(pos[loud], minlength=12) / n
    bins = [i for i in range(12) if lshare[i] >= LOUD_MIN_SHARE]
    fams = []
    # circular merge of adjacent loud bins: an orange next to a yellow-orange is one voice
    done = set()
    for b in bins:
        if b in done or ((b - 1) % 12 in bins and len(bins) < 12): continue
        arc = [b]; done.add(b); j = (b + 1) % 12
        while j in bins and j not in done: arc.append(j); done.add(j); j = (j + 1) % 12
        fams.append({"bins": arc, "share": round(float(sum(lshare[x] for x in arc)), 3), "hue": round(float(pos_hue(float(np.mean(arc)))), 0)})
    if len(done) < len(bins): fams.append({"bins": sorted(set(bins) - done), "share": round(float(sum(lshare[x] for x in bins if x not in done)), 3), "hue": None})
    fams.sort(key=lambda f: -f["share"])
    chist = np.bincount(pos[chromatic], minlength=12).astype(float); total = chist.sum()
    main, second = 0.0, 0.0; mainpos = None
    if total > 0:
        win = np.array([chist[(i - 1) % 12] + chist[i] + chist[(i + 1) % 12] for i in range(12)]) / total
        mainpos = int(np.argmax(win)); main = float(win[mainpos])
        rest = [win[i] for i in range(12) if min((i - mainpos) % 12, (mainpos - i) % 12) >= 3]
        second = float(max(rest)) if rest else 0.0
    d = V < 0.33; m = (V >= 0.33) & (V <= 0.75); l_ = V > 0.75
    sv = {k: (round(float(S[x].mean()), 3) if x.sum() > 20 else None) for k, x in (("dark", d), ("mid", m), ("light", l_))}
    return {"n": n, "loud_share": round(float(loud.mean()), 3), "loud_families": fams, "loud_count": len(fams),
            "main_hue_share": round(main, 3), "second_hue_share": round(second, 3), "main_pos": mainpos,
            "chromatic_share": round(float(chromatic.mean()), 3), "mean_s": round(float(S.mean()), 3),
            "sat_by_value": sv, "shares_dark_mid_light": [round(float(x.mean()), 3) for x in (d, m, l_)]}


def local_contrast(L, r):
    """std of L* in a box radius r (fast)"""
    k = 2 * r + 1
    m = ndi.uniform_filter(L, k); m2 = ndi.uniform_filter(L * L, k)
    return np.sqrt(np.maximum(0, m2 - m * m))


def focal_percentile(L, mask, fx, fy, frac=0.06):
    """rank of the local value contrast at the focal point among subject pixels (0..1). r = frac of the image diagonal."""
    H, W = L.shape; r = max(2, int(frac * math.hypot(H, W)))
    c = np.round(local_contrast(L, r), 1); fx, fy = int(np.clip(fx, 0, W - 1)), int(np.clip(fy, 0, H - 1))   # tenths of L*: float noise is not contrast
    yy, xx = np.ogrid[:H, :W]; d = (xx - fx) ** 2 + (yy - fy) ** 2 <= r * r
    at = float(c[d & mask].max()) if (d & mask).any() else 0.0
    return float((c[mask] < at).mean()), at, float(np.median(c[mask]))


def edge_alignment(L, mask, fx, fy):
    """how much the drawing's edges run along radials from (fx, fy): about 0.36 = random directions, 1 = every edge is
    radial. A research measure only: on Lee's plates marked focal points were NOT better than random points (DATA/composition),
    so it is reported as a stat and there is deliberately no EYE_PATH check."""
    gy, gx = np.gradient(ndi.gaussian_filter(L, 1.0)); w = np.hypot(gx, gy)
    H, W = L.shape; yy, xx = np.mgrid[:H, :W]; rx = xx - fx; ry = yy - fy; rr = np.hypot(rx, ry) + 1e-6
    # gradient is perpendicular to the edge, so |gradient . radial| small = edge runs along the radial
    tang = np.abs(gx * rx + gy * ry) / ((w + 1e-6) * rr)                  # |cos(gradient, radial)|
    edge = (w > np.percentile(w[mask], 75)) & mask & (rr > 0.05 * math.hypot(H, W))
    if edge.sum() < 30: return None
    return float(np.average(1 - tang[edge], weights=w[edge]))


# =================================================================== checks on documents
def tone_usage(st, pm):
    """share of the subject painted in each palette tone (dE <= 4 of that tone, nearest tone wins)"""
    rgb = R.flat_rgb(pm, np.asarray(pen._hex("#ffffff"))); m = pm[..., 3] > 0.5
    rgb = subsample(rgb); m = subsample(m)
    if m.sum() < 40: return {}, 0
    tones = [(n, t, hx) for n, ramp in st.pal.c.items() for t, hx in ramp.items()]
    if not tones: return {}, int(m.sum())
    uniq = sorted({t[2] for t in tones}); C = pen.lab(np.array([pen._hex(c) for c in uniq]))
    lab = pen.lab(rgb[m]); d = ((lab[:, None] - C[None]) ** 2).sum(-1); idx = d.argmin(1); ok = np.sqrt(d[np.arange(len(d)), idx]) <= 4.0
    counts = np.bincount(idx[ok], minlength=len(uniq)) / max(1, int(m.sum()))
    share = {u: float(c) for u, c in zip(uniq, counts)}
    out = {}
    for n, t, hx in tones:
        out.setdefault(n, {})[t] = share.get(hx, 0.0)
    return out, int(m.sum())


def temp(h):
    """-1 (cool, blue) .. 1 (warm, yellow): the article's wheel has the sun toward yellow and the moon toward blue"""
    return math.cos(math.radians(h - 55.0))


def ramp_report(st, pm, min_share=0.005):
    """per palette name: which tones are used and how their hue/saturation move with value"""
    use, n = tone_usage(st, pm)
    out = []
    for name, ramp in st.pal.c.items():
        if name == "ink" or name not in use: continue
        lst = [(t, use[name].get(t, 0.0)) for t in ramp if use[name].get(t, 0.0) >= min_share]
        if not lst or "base" not in ramp: continue
        hsvd = {t: _hsv(hx) for t, hx in ramp.items()}
        b = hsvd["base"]
        lit = next((t for t in ("light", "highlight", "half_light") if t in ramp and use[name].get(t, 0.0) >= min_share), None)
        dk = next((t for t in ("shadow", "deep") if t in ramp and use[name].get(t, 0.0) >= min_share), None)
        if b[1] < 0.25: continue                    # near-greys and pale colours have no hue identity to shift (lantern iron, S 0.19: read as false COLOR_TEMP_SAME)
        rep = {"name": name, "used": [t for t, _ in lst], "base": ramp["base"], "base_share": round(use[name].get("base", 0.0), 3), "base_hsv": [round(x, 3) for x in b]}
        def dt(a): return temp(hsvd[a][0]) - temp(b[0])
        def dh(a): return ((hsvd[a][0] - b[0] + 540) % 360) - 180
        rep["d_hue"] = {t: round(dh(t), 1) for t in ("shadow", "deep", "light", "highlight") if t in ramp}
        if lit: rep["light"] = lit; rep["dt_light"] = round(dt(lit), 3)
        if dk: rep["dark"] = dk; rep["dt_dark"] = round(dt(dk), 3)
        ss = {t: hsvd[t][1] for t in ("deep", "shadow", "base", "light", "highlight") if t in ramp and (t == "base" or use[name].get(t, 0.0) >= min_share)}
        rep["sat"] = {k: round(v, 3) for k, v in ss.items()}
        out.append(rep)
    return out


def direction(rep, eps=0.03):
    """warm_light | cool_light | no_shift | same_way | partial, for a ramp that uses a light AND a dark tone"""
    if "dt_light" not in rep or "dt_dark" not in rep: return "partial"
    a, b = rep["dt_light"], rep["dt_dark"]
    if abs(a) < eps and abs(b) < eps: return "no_shift"
    if a > eps and b < -eps: return "warm_light"
    if a < -eps and b > eps: return "cool_light"
    if abs(a) >= eps and abs(b) >= eps: return "same_way"
    return "partial"


# thresholds: see `cal` below and DATA/color_theory/calibration.json (n, source, percentile for each number)
cal = {"loud_count": 3, "loud_share": 0.55, "main_hue_min": 0.40, "sat_excess": 0.12, "hue_shift_min": 2.5, "focal_pct": 0.5}


BACKGROUND_LAYERS = ("bg", "background")


def is_background(L):
    n = L.name.lower()
    return bool(L.meta.get("background")) or n in BACKGROUND_LAYERS or n.startswith(("bg_", "background_"))


def subject_pm(st, pm, frame=None):
    """the composite without background layers (a character over a painted backdrop is judged as the character); a picture
    with no such layers is judged whole. Tag a layer {"background": true} to exclude it, or call it bg / background / bg_*."""
    import export as EX
    bg = [L for L in st.layers if is_background(L)]
    if not bg: return pm, False
    ex = EX.exported(st, frame); return R.composite(st, frame, include=lambda L: L in ex and L not in bg), True


def run(st, pm, focal=None, frame=None):
    """-> (problems, stats) WARN only. pm: premultiplied composite."""
    pm, sub = subject_pm(st, pm, frame)
    rgb = R.flat_rgb(pm, np.asarray(pen._hex("#ffffff"))); m = pm[..., 3] > 0.5
    probs, S = [], {}
    cs = colour_stats(rgb, m)
    if cs is None: return probs, S
    cs["scope"] = "subject (background layers excluded)" if sub else "whole composite"
    S["harmony"] = cs
    fams = cs["loud_families"]
    if cs["loud_count"] >= cal["loud_count"] and cs["loud_share"] >= cal["loud_share"]:
        names = ", ".join(f"{f['hue']:.0f}deg {f['share'] * 100:.0f}%" if f["hue"] is not None else "?" for f in fams[:5])
        probs.append(P("COLOR_LOUD", "subject", f"{cs['loud_count']} loud hue families cover {cs['loud_share'] * 100:.0f}% of the subject ({names}): "
                       "too many strong colours at once fight each other (article p23, the crossed-out panel)",
                       "keep one loud voice and mute the rest: lower S to 0.32 or below (`scheme {\"loud\": \"main\"}`), or set one colour as the main ambient"))
    if cs["chromatic_share"] > 0.15 and cs["main_hue_share"] < cal["main_hue_min"] and cs["second_hue_share"] > 0.2:
        probs.append(P("COLOR_EQUAL_HUES", "subject", f"no main hue: best 3-wedge arc holds {cs['main_hue_share'] * 100:.0f}% of the coloured area, the next arc "
                       f"{cs['second_hue_share'] * 100:.0f}%: the article wants one main ambient hue with the others as accents (p21)",
                       "choose one main ambient hue and let the others be accents"))
    ramps = ramp_report(st, pm); S["harmony_ramps"] = ramps
    shifts = []; flat = []
    for r in ramps:
        for t in ("shadow", "deep", "light", "highlight"):
            if t in r["used"] and abs(r["d_hue"].get(t, 99)) < cal["hue_shift_min"]: flat.append((r["name"], t, r["d_hue"][t]))
        if {"dt_light", "dt_dark"} <= set(r):
            d = direction(r); r["direction"] = d
            if d == "same_way":
                probs.append(P("COLOR_TEMP_SAME", r["name"], f"'{r['name']}' light and shadow move the same temperature direction (dT {r['dt_light']:+.2f} / {r['dt_dark']:+.2f}): "
                               "the article has lights and shadows move opposite ways (p13)",
                               "make lights warmer and shadows cooler (or the reverse): rebuild with `scheme {\"light\": \"warm\"|\"cool\"}`"))
            elif d in ("warm_light", "cool_light"): shifts.append((r["name"], d))
        s_ = r["sat"]
        if "base" in s_:
            over = [(t, s_[t]) for t in ("light", "highlight") if t in s_ and s_[t] > s_["base"] + cal["sat_excess"]]   # dark side not checked: see calibration
            if over and s_["base"] > 0.2:
                t, v = max(over, key=lambda q: q[1])
                probs.append(P("COLOR_SAT_RAMP", r["name"], f"'{r['name']}' is more saturated in '{t}' (S {v:.2f}) than in its halftone (S {s_['base']:.2f}): "
                               "lights are the less saturated end of the article's ramps (rule #2, p10)",
                               "lower the saturation of that tone (`scheme` does this: ratios 0.28 at the ends to 1 at the halftone)"))
    if flat:
        names = sorted({n for n, _, _ in flat})
        ex = "; ".join(f"{n}.{t} {d:+.1f}" for n, t, d in flat[:5])
        probs.append(P("COLOR_NO_HUE_SHIFT", ", ".join(names[:6]), f"{len(names)} colour(s) change value without moving hue ({ex} deg): "
                       "the article treats a hue shift with every value change as its one firm rule (p10; its steps are 9-14 deg)",
                       "shift each tone about 10 deg with `scheme`, or hand-pick the shadow a step cooler and the light a step warmer", parts=[{"name": n, "tone": t, "d_hue": d} for n, t, d in flat[:12]]))
    if len(shifts) >= 2:
        w = [n for n, d in shifts if d == "warm_light"]; c = [n for n, d in shifts if d == "cool_light"]
        S["harmony_light"] = {"warm_light": w, "cool_light": c}
        if w and c:
            mn, mj = (w, c) if len(w) < len(c) else (c, w)
            probs.append(P("COLOR_TEMP_MIXED", ", ".join(mn[:4]), f"{len(w)} ramp(s) use warm lights and {len(c)} cool lights ({', '.join(mn[:4])} differ): one light "
                           "should give one temperature direction across the picture",
                           f"rebuild {', '.join(mn[:3])} with the same `light` as {mj[0]}"))
    # ---- composition: focal contrast + edges leading to the focal point (only with --focal)
    if focal is not None:
        L = subsample(pen.lab(rgb)[..., 0]); ms = subsample(m); k = L.shape[1] / st.w
        fx, fy = focal[0] * k, focal[1] * k
        pct, at, med = focal_percentile(L, ms, fx, fy)
        al = edge_alignment(L, ms, fx, fy)
        S["composition2"] = {"focal_contrast_percentile": round(pct, 3), "focal_contrast": round(at, 1), "median_contrast": round(med, 1),
                             "edge_alignment_to_focal": round(al, 3) if al is not None else None}
        if pct < cal["focal_pct"]:
            probs.append(P("FOCAL_CONTRAST", f"({focal[0]:g}, {focal[1]:g})", f"the focal point's local value contrast ({at:.1f} L*) ranks at only {pct * 100:.0f}% of the subject: "
                           "a focal point is meant to be the area of interest (Lee p27)", "raise value contrast at the focal point or quiet its surroundings",
                           at=[round(focal[0], 1), round(focal[1], 1)]))
    return probs, S
