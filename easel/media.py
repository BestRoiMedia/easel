"""easel natural media: a raster paint engine with per-layer physical state. Reached through the existing `paint` op:
{"op": "paint", "layer": "L", "gesture": G, "color": "...", "brush": "m:oil" | "graphite" | {"medium": "gouache", ...overrides}}.

Media and variants (see MEDIA; "<medium>.<variant>" or {"medium": "<medium>.<variant>", ...}):
  pencil(.hb .4b)  graphite(.stick)  charcoal(.vine .compressed)  ink(.nib .brush .wash)  marker(.chisel .fine)
  pastel(.soft)  chalk(.white)  gouache(.flat .dry)  watercolour(.wash .detail .drybrush)  oil(.filbert .glaze)
Tools (same op, no colour needed): water  lift  smudge  blend  eraser  dry  ground
Names that collide with the legacy raster presets (round soft oil watercolor dry smudge eraser pencil chalk) need the
"m:" prefix as a bare string ("m:pencil"); the old presets are untouched (rbrush.paint routes only media specs here).

DEEPER CONTROLS (any key overrides the preset; all sizes are drawing units, never pixels):
  size opacity spacing(fraction of size) hardness size_effector flow_effector taper stabilize jitter   as rbrush
  tip "round|flat|filbert|chisel"  aspect(thin-axis ratio)  angle(deg, null=follow stroke)  follow(0..1)  angle_jitter
  bristles(0..1)  bristle_width(units)
  load(pigment on the brush, 1=full)  dilution(0..1 water)  reach(units until the brush runs out)
  pickup(0..1 carried from the wet layer)  deposition(0..1)  rewet(0..1 gouache/watercolour reactivation)
  surface "cartridge|cold_press|hot_press|rough|laid|canvas"  grain(0..1)  grain_scale  fill fill_pressure
  wet(water in the stroke)  open(ticks before drying; each stroke is one tick)  wait(ticks, drying before this stroke)
  dry_first(true = force the layer dry first)  diffuse(units, wet-in-wet spread)  pool  edge(units)  granulate
  flocculate  bloom  tilt [dx,dy](gravity pooling)  relief(impasto strength)  shift(gouache drying value shift)
  ghost(eraser residue)  strength(tools)

Physics, in order of what matters (all coefficients are estimated and tuned by eye against real-media behaviour):
  transparent media (watercolour, marker, ink wash) add absorbance, so glazes multiply and can never lighten;
  wet pigment stays mobile in L.media until it dries, so strokes interact across ops; opaque media (gouache, oil) hide
  what is under them and carry bristle colour by Kubelka-Munk mixing; dry media deposit on the peaks of a height field.

Resolution: every length is in units, paper is one band-limited spectrum resampled to the raster, dab counts do not
depend on ppu, diffusion is a Gaussian with sigma in units. Determinism: only seeded numpy/random; state is pickled with
the layer, so a snapshot resume equals a full replay.

Concept sources: Clip Studio MANUAL_SPEC secs. 3, 8 and 12 (tip/thickness/rotation, colour mixing amount/stretch,
texture density, emphasize and per-stamp), FINDINGS.md (effector model, water edge). The numbers are estimated.
"""
import math, random
import numpy as np
from scipy import ndimage as ndi
from core import pen, BadOp
import render as R

D = 2.0                 # paper lattice samples per drawing unit (band limit 1 cycle/unit): the sheet is the same at every ppu
DRY_EPS = 0.03          # wet below this has dried: estimated
_CACHE = {}

# ===================================================================== paper
# wavelengths in drawing units (estimated: a 400-unit study reads as an A5 sheet, so 1 unit is about 0.4 mm)
SURFACES = {"cartridge": ([(1.9, .7, .7), (3.2, .6, 1.0), (7.0, .6, .3)], .8), "cold_press": ([(2.0, .7, .55), (4.2, .6, 1.0), (11, .6, .6)], 1.0),
            "hot_press": ([(1.6, .7, .5), (2.8, .6, .4), (9, .6, .2)], .4), "rough": ([(2.4, .7, .5), (6.0, .6, 1.0), (18, .6, .9)], 1.25),
            "laid": ([(1.9, .7, .55), (3.4, .6, .8), (7.0, .4, .3)], .9), "canvas": ([(1.8, .7, .5), (7.0, .5, .3)], 1.0)}
LAID_PITCH = 2.2; CANVAS_PITCH = 3.4     # units, estimated from the look of a medium-tooth canvas at A5


def _lru(key, fn):
    if key in _CACHE: v = _CACHE.pop(key); _CACHE[key] = v; return v
    v = fn(); _CACHE[key] = v
    while len(_CACHE) > 24: _CACHE.pop(next(iter(_CACHE)))
    return v


def _band_noise(w, h, Hp, Wp, seed, bands):
    """one seeded spectrum on a fixed lattice in units, resampled to the raster: the same function at every ppu"""
    nx, ny = max(8, int(math.ceil(w * D))), max(8, int(math.ceil(h * D)))
    F = np.fft.rfft2(np.random.default_rng(seed).standard_normal((ny, nx)))
    fy = np.fft.fftfreq(ny, 1 / D)[:, None]; fx = np.fft.rfftfreq(nx, 1 / D)[None, :]
    rr = np.hypot(fx, fy)
    gain = np.zeros_like(rr)
    for wl, bw, wt in bands: gain = gain + wt * np.exp(-0.5 * ((rr - 1.0 / wl) / (bw / wl)) ** 2)
    S = F * gain
    Wr = Wp // 2 + 1; out = np.zeros((Hp, Wr), np.complex128)
    mx = min(S.shape[1], Wr); my = min(ny, Hp); hy = my // 2
    out[:hy, :mx] = S[:hy, :mx]
    if my - hy: out[-(my - hy):, :mx] = S[-(my - hy):, :mx]
    f = np.fft.irfft2(out * (Hp * Wp / float(ny * nx)), s=(Hp, Wp))
    return f / (f.std() + 1e-9)


def _uniform(f):
    """rank-flatten via a fixed subsample: 0..1, deterministic, and the same mapping at every resolution"""
    v = np.sort(f.ravel()[:: max(1, int(f.size / 65536))])
    return np.interp(f, v, np.linspace(0, 1, len(v))).astype(np.float32)


def _surface_raw(w, h, Hp, Wp, ppu, kind, seed, scale):
    bands, _ = SURFACES[kind]
    f = _band_noise(w, h, Hp, Wp, seed, [(wl * scale, bw, wt) for wl, bw, wt in bands])
    if kind in ("canvas", "laid"):
        y = (np.arange(Hp) + 0.5) / ppu; x = (np.arange(Wp) + 0.5) / ppu; X, Y = np.meshgrid(x, y)
        wob = _band_noise(w, h, Hp, Wp, seed + 5, [(26.0 * scale, .6, 1)])
        if kind == "canvas":
            pc = CANVAS_PITCH * scale; U, V = (X + wob * 0.7) / pc, (Y - wob * 0.7) / pc
            over = (np.floor(U) + np.floor(V)).astype(int) % 2 == 0
            thread = np.where(over, np.abs(np.sin(np.pi * U)) ** 0.7, np.abs(np.sin(np.pi * V)) ** 0.7)
            thread = thread * (0.82 + 0.18 * np.where(over, np.abs(np.sin(np.pi * V)), np.abs(np.sin(np.pi * U))))
            f = f * 0.55 + (thread - thread.mean()) / (thread.std() + 1e-9) * 1.35
        else:
            pc = LAID_PITCH * scale; rib = np.sin(2 * np.pi * (Y + wob * 0.4) / pc)
            f = f * 0.8 + (np.abs(rib) ** 2) * 1.2
    return _uniform(f)


def surface(st, kind="cartridge", seed=0, scale=1.0):
    """H x W tooth height 0..1 (1 = peak) defined in drawing units"""
    if kind not in SURFACES: raise BadOp(f"unknown surface '{kind}'", f"one of {', '.join(SURFACES)}")
    key = ("s", st.w, st.h, st.H, st.W, st.ppu, kind, seed + st.seed, round(scale, 3))
    return _lru(key, lambda: _surface_raw(st.w, st.h, st.H, st.W, st.ppu, kind, seed + st.seed, scale))


def _noise(st, wl, seed):
    """low-frequency unit-variance noise, wavelength in units, resolution independent (warps, mottling, blooms)"""
    seed = int(seed) % 13          # a few noise fields, reused: every stroke differs by position, and the FFT stays cached
    key = ("n", st.w, st.h, st.H, st.W, st.ppu, round(wl, 2), seed, st.seed)
    return _lru(key, lambda: _band_noise(st.w, st.h, st.H, st.W, seed + st.seed + 77, [(wl, .55, 1.0)]).astype(np.float32))


# ===================================================================== colour physics
def _hex(c): return np.asarray(pen._hex(c), np.float32)
def _lin(c): return np.power(np.clip(c, 0.0, 1.0), 2.2)
def _srgb(c): return np.power(np.clip(c, 0.0, 1.0), 1 / 2.2)


def _km_mix(a, b, t):
    """one-constant Kubelka-Munk mix of two colours in linear reflectance (blue + yellow goes green, unlike RGB); t = share of b"""
    ra, rb = np.clip(_lin(a), 0.004, 0.996), np.clip(_lin(b), 0.004, 0.996)
    ka, kb = (1 - ra) ** 2 / (2 * ra), (1 - rb) ** 2 / (2 * rb)
    kk = ka * (1 - t) + kb * t
    return _srgb(1 + kk - np.sqrt(kk * kk + 2 * kk))


def absorbance(rgb):
    """colour as seen at full strength over white -> absorbance per channel"""
    return -np.log(np.clip(_lin(np.asarray(rgb, np.float32)), 0.004, 1.0))


def _glaze(px, od):
    """multiply a stain into premultiplied px, keeping the result exact over white: alpha grows only as far as it must"""
    R0 = _lin(np.clip(px[..., :3] + (1 - px[..., 3:4]), 0, 1))
    Rg = _srgb(R0 * np.exp(-od))
    a0 = px[..., 3:4]
    a1 = np.maximum(a0, 1.0 - Rg.min(-1, keepdims=True))
    rgb = np.clip(Rg - (1 - a1), 0, a1)
    return np.concatenate([rgb, a1], -1).astype(np.float32)


def _over(px, rgb, a):
    a = a[..., None]
    return np.concatenate([rgb * a + px[..., :3] * (1 - a), a + px[..., 3:4] * (1 - a)], -1)


def _straight(px):
    return np.where(px[..., 3:4] > 1e-5, px[..., :3] / np.maximum(px[..., 3:4], 1e-5), 0.0)


# ===================================================================== presets (estimated, tuned on the studies)
_ROUND_DRY = {"tip": "round", "hardness": .55, "spacing": .08, "taper": {"in": 1.5, "out": 3}, "follow": 0, "fill": .34, "fill_pressure": .58,
              "grain": 1.0, "softness": .2, "tooth_sat": .55, "tooth_gain": .75, "loose": .3}
MEDIA = {
    "pencil": dict(_ROUND_DRY, kind="dry", size=2.2, surface="cartridge", hardness=.5, fill=.42, fill_pressure=.45, softness=.24, film=.1, opacity=.9, loose=.2, tooth_sat=.5, tilt_size=2.0,
                   size_effector={"min": .6, "pressure": .35}),
    "graphite": dict(_ROUND_DRY, kind="dry", size=5, surface="cartridge", hardness=.4, fill=.55, fill_pressure=.42, softness=.26, film=.22, opacity=.95, loose=.5, tooth_sat=.35, tilt_size=3.0,
                     size_effector={"min": .5, "pressure": .45}),
    "charcoal": dict(_ROUND_DRY, kind="dry", size=9, surface="laid", hardness=.3, fill=.5, fill_pressure=.45, opacity=1.0, grain=1.0, softness=.18, film=.28, loose=.9, tooth_sat=.5,
                     tooth_gain=.7, dust=.5, tilt_size=4.0, size_effector={"min": .6, "pressure": .4}),
    "pastel": dict(_ROUND_DRY, kind="dry", size=14, surface="cold_press", hardness=.35, fill=.72, fill_pressure=.3, opacity=1.0, softness=.22, film=.4, loose=.85, tooth_sat=.8, tooth_gain=.6,
                   dust=.35, tilt_size=3.0, size_effector={"min": .6, "pressure": .35}),
    "chalk": dict(_ROUND_DRY, kind="dry", size=9, surface="rough", hardness=.35, fill=.5, fill_pressure=.4, opacity=.92, softness=.15, film=.16, grain_scale=.75, loose=.8, tooth_sat=.7, dust=.55, tilt_size=3.0,
                  size_effector={"min": .6, "pressure": .35}),
    "ink": {"kind": "ink", "size": 3, "tip": "round", "hardness": .95, "spacing": .06, "opacity": 1.0, "taper": {"in": 2, "out": 5}, "surface": "cartridge", "grain": .25, "fill": .75,
            "fill_pressure": .7, "wick": .3, "size_effector": {"min": .25, "pressure": .75}, "loose": .03, "follow": 0},
    "marker": {"kind": "marker", "size": 14, "tip": "chisel", "aspect": .3, "angle": 35.0, "follow": 0, "hardness": .92, "spacing": .05, "opacity": 1.0, "load": .75, "surface": "hot_press",
               "grain": .12, "reach": 2400, "bleed": .3, "end_pool": .35, "loose": .02},
    "watercolour": {"kind": "water", "size": 22, "tip": "round", "hardness": .55, "spacing": .06, "opacity": 1.0, "load": .8, "dilution": .25, "reach": 900, "surface": "cold_press",
                    "grain": .5, "granulate": .2, "flocculate": .12, "wet": .85, "open": 12, "diffuse": 7.0, "relax": .65, "pool": 1.1, "edge": 1.6, "bloom": 0.0,
                    "size_effector": {"min": .55, "pressure": .55}, "follow": 0, "loose": .55},
    "gouache": {"kind": "body", "follow": 1.0, "size": 16, "tip": "filbert", "aspect": .32, "hardness": .85, "wobble": .05, "drift": .06, "color_jitter": .02, "spacing": .05, "opacity": 1.0, "load": 1.0, "dilution": 0.0, "reach": 700, "surface": "cold_press",
                "grain": .6, "pickup": .12, "rewet": .3, "deposition": .9, "bristles": .25, "bristle_width": 1.3, "wet": .2, "open": 3, "shift": .04, "relief": 0.0, "loose": .4},
    "oil": {"kind": "body", "follow": 1.0, "size": 20, "tip": "flat", "aspect": .3, "hardness": .8, "wobble": .08, "drift": .12, "color_jitter": .05, "spacing": .05, "opacity": 1.0, "load": 1.0, "dilution": 0.0, "reach": 900, "surface": "canvas",
            "grain": .75, "pickup": .3, "rewet": 0.0, "deposition": .85, "bristles": .75, "bristle_width": 1.1, "wet": .8, "open": 300, "shift": 0.0, "relief": 1.0, "loose": .05},
    # tools
    "water": {"kind": "water", "tool": True, "size": 20, "tip": "round", "hardness": .4, "spacing": .08, "load": 0.0, "dilution": 1.0, "reach": 900, "surface": "cold_press", "grain": 0, "granulate": .2,
              "flocculate": .12, "wet": 1.0, "open": 12, "diffuse": 7.0, "relax": .65, "pool": 1.1, "edge": 1.6, "bloom": .85, "follow": 0, "loose": .55, "opacity": 1.0},
    "lift": {"kind": "tool", "tool": "lift", "size": 12, "tip": "round", "hardness": .45, "spacing": .1, "strength": .8, "surface": "cold_press", "follow": 0},
    "smudge": {"kind": "tool", "tool": "smudge", "size": 11, "tip": "round", "hardness": .5, "spacing": .08, "strength": .9, "surface": "cartridge", "follow": 0},
    "blend": {"kind": "tool", "tool": "blend", "size": 14, "tip": "round", "hardness": .4, "spacing": .08, "strength": .85, "diffuse": 3.0, "surface": "cartridge", "follow": 0},
    "eraser": {"kind": "tool", "tool": "eraser", "size": 9, "tip": "round", "hardness": .85, "spacing": .08, "strength": 1.0, "ghost": .05, "surface": "cartridge", "follow": 0},
    "dry": {"kind": "tool", "tool": "dry"},
    "ground": {"kind": "tool", "tool": "ground", "surface": "cold_press", "tint": .018},
}
VARIANTS = {
    "pencil.hb": {"medium": "pencil", "size": 1.8, "fill": .26, "fill_pressure": .46}, "pencil.4b": {"medium": "pencil", "size": 3.2, "fill": .4, "fill_pressure": .55, "loose": .4},
    "graphite.stick": {"medium": "graphite", "size": 12, "hardness": .3, "aspect": .55, "tip": "filbert"},
    "charcoal.vine": {"medium": "charcoal", "size": 7, "fill": .32, "loose": .98}, "charcoal.compressed": {"medium": "charcoal", "size": 10, "fill": .58, "fill_pressure": .42, "loose": .75, "softness": .05},
    "ink.nib": {"medium": "ink", "size": 2.2}, "ink.brush": {"medium": "ink", "size": 8, "hardness": .85, "size_effector": {"min": .12, "pressure": .85}, "grain": .35, "fill": .62},
    "ink.wash": {"medium": "watercolour", "size": 26, "dilution": .6, "granulate": .08, "flocculate": .12, "pool": .55},
    "marker.chisel": {"medium": "marker"}, "marker.fine": {"medium": "marker", "size": 3.5, "tip": "round", "aspect": 1, "bleed": .2},
    "pastel.soft": {"medium": "pastel", "fill": .82, "fill_pressure": .25},
    "chalk.white": {"medium": "chalk", "opacity": .85}, "gouache.flat": {"medium": "gouache"}, "gouache.dry": {"medium": "gouache", "load": .3, "reach": 260, "bristles": .6},
    "watercolour.wash": {"medium": "watercolour", "size": 40, "dilution": .45, "hardness": .35}, "watercolour.detail": {"medium": "watercolour", "size": 6, "dilution": .12, "hardness": .75, "diffuse": 4.0, "granulate": .2},
    "watercolour.drybrush": {"medium": "watercolour", "size": 14, "load": .42, "dilution": .05, "wet": .2, "reach": 300, "bloom": 0.0},
    "oil.filbert": {"medium": "oil", "tip": "filbert", "aspect": .45}, "oil.glaze": {"medium": "oil", "dilution": .6, "relief": .25, "bristles": .3, "pickup": .2},
}
_ALIASES = {"watercolor": "watercolour", "colored_pencil": "pencil"}
_DEFAULTS = {"size": 6, "opacity": 1.0, "tip": "round", "aspect": 1.0, "angle": None, "follow": 0.0, "hardness": .8, "spacing": .1, "load": 1.0, "dilution": 0.0, "reach": None, "pickup": 0.0, "deposition": 1.0,
             "rewet": 0.0, "bristles": 0.0, "bristle_width": 1.2, "surface": "cartridge", "grain": 0.6, "grain_scale": 1.0, "wet": 0.0, "open": 12.0, "wait": 0.0, "loose": .3, "jitter": None, "wobble": 0.0, "drift": 0.0, "color_jitter": 0.0,
             "angle_jitter": 0.0, "tilt_size": 0.0, "flow": 1.0, "flow_effector": None, "size_effector": None, "taper": None, "stabilize": None, "fill": .5, "fill_pressure": .5, "softness": .08,
             "tooth_sat": .5, "tooth_gain": .7, "dust": 0.0, "film": 0.0, "diffuse": 7.0, "relax": .65, "pool": 1.1, "edge": 1.6, "granulate": .2, "flocculate": .12, "bloom": .7, "tilt": None, "relief": 0.0, "shift": 0.0,
             "wick": 0.0, "bleed": 0.0, "end_pool": 0.0, "strength": 1.0, "ghost": 0.05, "tint": .018, "dry_first": False}
NAMES = tuple(MEDIA) + tuple(VARIANTS) + tuple(_ALIASES)


def is_media(spec):
    """does this `paint` brush belong to the media engine? Legacy preset names and dicts without "medium" stay in rbrush."""
    import rbrush
    if isinstance(spec, dict): return "medium" in spec
    if not isinstance(spec, str): return False
    if spec.startswith("m:"): return True
    return spec in NAMES and spec not in rbrush.RASTER_PRESETS


def resolve(spec, size=None, opacity=None):
    """preset + overrides -> full parameter dict"""
    if isinstance(spec, str): name = spec[2:] if spec.startswith("m:") else spec; over = {}
    elif isinstance(spec, dict): name = spec.get("medium", "m"); over = {k: v for k, v in spec.items() if k != "medium"}
    else: raise BadOp(f"bad media brush {spec!r}", "a medium name or {\"medium\": name, ...overrides}")
    name = _ALIASES.get(name, name)
    if name in VARIANTS: v = dict(VARIANTS[name]); base_name = v.pop("medium"); v.update(over); over = v
    elif name in MEDIA: base_name = name
    else: raise BadOp(f"unknown medium '{name}'", f"one of {', '.join(sorted(list(MEDIA) + list(VARIANTS)))}")
    if name == "ink" and float(over.get("dilution", 0) or 0) > 0:     # an ink wash is a watercolour with almost no granulation
        v = dict(VARIANTS["ink.wash"]); v.pop("medium"); v.update(over); over = v; base_name = "watercolour"
    p = dict(_DEFAULTS); p.update(MEDIA[base_name]); p.update(over); p["name"] = base_name
    if size is not None: p["size"] = float(size)
    if opacity is not None: p["opacity"] = float(opacity)
    if p["surface"] not in SURFACES: raise BadOp(f"unknown surface '{p['surface']}'", f"one of {', '.join(SURFACES)}")
    if p["tip"] not in ("round", "flat", "filbert", "chisel"): raise BadOp(f"unknown tip '{p['tip']}'", "round flat filbert chisel")
    return p


# ===================================================================== per-layer state
def _state(st, L):
    S = getattr(L, "media", None)
    if S is None:
        S = {"wet": None, "mob": None, "fixed": None, "loose": None, "tooth": None, "ground": None, "thick": None, "clock": 0, "version": None, "gran": .3, "pool": .8, "edge": 2.4, "floc": .2, "tilt": None, "open": 12.0, "seed": 0}
        L.media = S
    if L.px is None: L.px = np.zeros((st.H, st.W, 4), np.float32)
    if S["version"] != L.version and S["version"] is not None:   # px changed outside the engine (legacy brush, transform, bucket): what is there is now dry
        S["fixed"] = None; S["mob"] = None
    return S


def _chan(S, st, name, c=None):
    if S[name] is None: S[name] = np.zeros((st.H, st.W) + ((c,) if c else ()), np.float32)
    return S[name]


# ===================================================================== stroke path and tip
def _path(st, stroke, p, rnd):
    import brushes
    S = float(p["size"]); pts = stroke["points"]
    P, t, inp = brushes.prepare(pts, stroke.get("pressure"), stroke.get("tilt"), max(0.25, S * p["spacing"]))
    if len(P) < 2: P = np.vstack([P, P]); t = np.array([0.0, 1.0]); inp = {kk: np.repeat(v[:1], 2) for kk, v in inp.items()}
    stb = p.get("stabilize") or {}
    P = brushes.stabilize(P, stb.get("amount", 0.0), stb.get("by_speed", 0.0), inp["velocity"])
    if len(P) < 2: P = np.vstack([P, P + 1e-3])
    cum = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))]); Ltot = float(cum[-1])
    w = S * brushes.effector(p.get("size_effector"), inp, rnd)
    flow = float(p.get("flow", 1.0)) * brushes.effector(p.get("flow_effector"), inp, rnd)
    if p.get("taper"): w = w * brushes.taper_mult(t, Ltot, p["taper"], float(np.mean(inp["velocity"])))
    if p.get("tilt_size"): w = w * (1.0 + float(p["tilt_size"]) * np.clip(inp.get("tilt", 0 * inp["pressure"]), 0, 1) ** 1.5)
    if p.get("wobble"):
        v = np.array([rnd.random() - .5 for _ in range(max(8, len(P) // 3))]); v = ndi.gaussian_filter1d(v, 2.5, mode="nearest")
        w = w * (1.0 + float(p["wobble"]) * 2.2 * np.interp(np.linspace(0, 1, len(P)), np.linspace(0, 1, len(v)), v))
    d = np.gradient(P, axis=0); ang = np.arctan2(d[:, 1], d[:, 0])
    return {"P": P, "w": w, "flow": flow * np.ones_like(w), "cum": cum, "len": Ltot, "ang": ang, "inp": inp, "t": t}


def _tip(dx, dy, r, theta, p, wi_px):
    c, sn = math.cos(theta), math.sin(theta)
    u = (dx * c + dy * sn) / r; v = (-dx * sn + dy * c) / r
    asp = max(1e-3, float(p.get("aspect", 1.0)))
    tip = p.get("tip", "round")
    if tip == "round" and asp >= .999: dd = np.hypot(u, v)
    else:
        n = {"round": 2.0, "filbert": 3.0, "flat": 6.0, "chisel": 12.0}[tip]
        dd = (np.abs(u / asp) ** n + np.abs(v) ** n) ** (1.0 / n)
    hard = float(p.get("hardness", .8))
    ew = max(1.0 - hard, 1.2 / max(wi_px / 2.0, 0.6))
    a = np.clip((1.0 - dd) / max(ew, 1e-3), 0.0, 1.0) if hard > .02 else np.clip(1.0 - dd * dd, 0, 1) ** 2
    return a, dd


def _dabs(st, p, path, rnd):
    """the stamp stream, in units, so the dab count is identical at every ppu"""
    k = st.ppu; H, W = st.H, st.W; P = path["P"]; w = path["w"]; cum = path["cum"]; ang = path["ang"]; inp = path["inp"]
    jit = p.get("jitter") or {}; s = 0.0; n = 0
    fixed_ang = None if p.get("angle") is None else math.radians(float(p["angle"]))
    follow = float(p.get("follow", 1.0)) if fixed_ang is None else 0.0
    while s <= cum[-1] + 1e-9:
        i = min(int(np.searchsorted(cum, s)), len(P) - 1)
        wi = max(0.05, float(w[i]) * (1 + jit.get("size", 0) * rnd.uniform(-1, 1)))
        r = max(wi * k / 2, 0.55); step = max(0.12, p["spacing"] * wi)
        cx, cy = P[i, 0] * k, P[i, 1] * k
        x0, x1 = max(0, int(cx - r - 2)), min(W, int(cx + r + 3)); y0, y1 = max(0, int(cy - r - 2)), min(H, int(cy + r + 3))
        if x1 > x0 and y1 > y0:
            yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32); dx, dy = xx + 0.5 - cx, yy + 0.5 - cy
            theta = (fixed_ang if fixed_ang is not None else follow * ang[i]) + float(p.get("angle_jitter", 0)) * rnd.uniform(-1, 1) * math.pi / 180
            a, dd = _tip(dx, dy, r, theta, p, wi * k)
            q = np.clip((-dx * math.sin(ang[i]) + dy * math.cos(ang[i])) / r, -1, 1)
            yield {"x0": x0, "x1": x1, "y0": y0, "y1": y1, "a": a * float(path["flow"][i]), "q": q, "dd": dd, "i": i, "s": s, "r": r, "press": float(inp["pressure"][min(i, len(inp["pressure"]) - 1)]),
                   "vel": float(inp["velocity"][min(i, len(inp["velocity"]) - 1)]), "n": n}
            n += 1
        s += step


class _Field:
    pass


def _accumulate(st, p, path, rnd, pad=0.0):
    """max-combine the stamps into stroke-level fields inside a padded bbox (no self-overlap darkening, as one wet stroke)"""
    k = st.ppu; S = float(p["size"]) * (1 + float(p.get("tilt_size", 0) or 0)); P = path["P"]
    m = (S * 0.6 + pad + 4) * k
    x0 = max(0, int(P[:, 0].min() * k - m)); x1 = min(st.W, int(P[:, 0].max() * k + m) + 1)
    y0 = max(0, int(P[:, 1].min() * k - m)); y1 = min(st.H, int(P[:, 1].max() * k + m) + 1)
    h, w = max(1, y1 - y0), max(1, x1 - x0); f = _Field(); f.x0, f.x1, f.y0, f.y1 = x0, x1, y0, y1
    f.cov = np.zeros((h, w), np.float32); f.press = f.cov.copy(); f.load = f.cov.copy(); f.streak = np.ones((h, w), np.float32)
    f.speed = f.cov.copy(); f.n = 0
    reach = float(p["reach"]) if p.get("reach") else None
    brs = None
    if p.get("bristles"):
        nb = max(4, int(round(float(p["size"]) / max(.3, p["bristle_width"]))))
        v = np.array([rnd.random() for _ in range(nb)]); v = ndi.gaussian_filter1d(v, .7)
        v = (v - v.min()) / (np.ptp(v) + 1e-6); brs = 1 - float(p["bristles"]) * .75 * (1 - v)
    for d in _dabs(st, p, path, rnd):
        ax, ay = d["x0"] - x0, d["y0"] - y0; xs = slice(max(0, ax), max(0, ax) + (d["x1"] - d["x0"])); ys = slice(max(0, ay), max(0, ay) + (d["y1"] - d["y0"]))
        patch = f.cov[ys, xs]
        if patch.shape != d["a"].shape: continue
        a = d["a"]; up = a > patch
        load = float(p["load"]) * (math.exp(-d["s"] / reach) if reach else 1.0)
        patch[up] = a[up]; f.press[ys, xs][up] = d["press"]; f.load[ys, xs][up] = load; f.speed[ys, xs][up] = d["vel"]
        if brs is not None:
            q_i = np.clip(((d["q"] + 1) / 2 * (len(brs) - 1)).astype(int), 0, len(brs) - 1)
            f.streak[ys, xs][up] = brs[q_i[up]]
        f.n += 1
    return f


# ===================================================================== dry media
def _render_dry(st, L, S, f, p, rgb, seed):
    tooth = surface(st, p["surface"], seed=int(p.get("paper_seed", 11)), scale=float(p["grain_scale"]))[f.y0:f.y1, f.x0:f.x1]
    relief = SURFACES[p["surface"]][1]
    fill = np.clip(float(p["fill"]) + float(p["fill_pressure"]) * f.press ** .8, 0, 1) * np.clip(f.load, 0, 1.4)
    fill = fill * (np.clip(f.cov, 0, 1) ** .5)      # low pressure at the soft edge of the tip crumbles into the grain
    theta = 1.0 - np.clip(fill, 0, 1)
    soft = float(p["softness"])
    grain = float(p["grain"]) * min(1.0, relief)
    d = pen.smoothstep(theta - soft, theta + soft, tooth)
    d = (1.0 - grain) * np.clip(f.cov * (fill + .2), 0, 1) + grain * d * (f.cov > 1e-3)
    if p.get("film"): d = np.maximum(d, float(p["film"]) * (.4 + .6 * np.clip(f.press, 0, 1)) * (f.cov > 1e-3))  # dust in the valleys: mid-tones read as tone, not speckle
    a = np.clip(d * f.cov ** .6, 0, 1) * float(p["opacity"]) * f.streak
    tt = _chan(S, st, "tooth")[f.y0:f.y1, f.x0:f.x1]
    a = a * (1.0 - float(p["tooth_sat"]) * tt)
    if p.get("dust"):
        u = surface(st, "cartridge", seed=97, scale=.9)[f.y0:f.y1, f.x0:f.x1]
        halo = ndi.gaussian_filter(f.cov, max(1.0, float(p["size"]) * st.ppu * .2)) - f.cov
        a = np.maximum(a, np.where((u > .985) & (halo > .06), float(p["dust"]) * .6 * np.clip(halo * 3, 0, 1), 0))
    y, x = slice(f.y0, f.y1), slice(f.x0, f.x1)
    L.px[y, x] = _over(L.px[y, x], rgb, a).astype(np.float32)
    S["tooth"][y, x] = tt + (1 - tt) * a * float(p["tooth_gain"])
    lo = _chan(S, st, "loose")[y, x]
    S["loose"][y, x] = lo + (float(p["loose"]) - lo) * a


# ===================================================================== ink and marker
def _render_ink(st, L, S, f, p, rgb, seed):
    tooth = surface(st, p["surface"], seed=11, scale=float(p["grain_scale"]))[f.y0:f.y1, f.x0:f.x1]
    k = st.ppu; y, x = slice(f.y0, f.y1), slice(f.x0, f.x1)
    cov = f.cov
    if p.get("wick"):       # the line edge follows the paper fibre, amplitude in units
        nx = _noise(st, 1.6, seed + 3)[y, x]; ny = _noise(st, 1.6, seed + 4)[y, x]
        gy, gx = np.mgrid[0:cov.shape[0], 0:cov.shape[1]].astype(np.float32)
        cov = ndi.map_coordinates(cov, [gy + ny * float(p["wick"]) * k, gx + nx * float(p["wick"]) * k], order=1, mode="nearest").astype(np.float32)
    theta = 1.0 - np.clip(float(p["fill"]) + float(p["fill_pressure"]) * f.press ** .7, 0, 1)
    a = pen.smoothstep(.4, .6, cov)
    grain = float(p["grain"]) * SURFACES[p["surface"]][1]
    if grain: a = a * (1.0 - grain + grain * pen.smoothstep(theta - .1, theta + .1, tooth + .25))
    a = np.clip(a * float(p["opacity"]), 0, 1)
    L.px[y, x] = _over(L.px[y, x], rgb, a).astype(np.float32)
    lo = _chan(S, st, "loose")[y, x]; S["loose"][y, x] = lo + (float(p["loose"]) - lo) * a


def _render_marker(st, L, S, f, p, rgb, seed):
    k = st.ppu; y, x = slice(f.y0, f.y1), slice(f.x0, f.x1)
    tooth = surface(st, p["surface"], seed=11, scale=float(p["grain_scale"]))[y, x]
    cov = f.cov
    if p.get("bleed"): cov = np.maximum(cov * .85, ndi.gaussian_filter(cov, float(p["bleed"]) * k)).astype(np.float32)
    dwell = np.clip(1.0 - f.speed / (np.percentile(f.speed[f.speed > 0], 80) + 1e-6), 0, 1) if (f.speed > 0).any() else 0
    od = absorbance(rgb) * (cov * np.clip(f.load, 0, 1.2) * (1 + float(p["end_pool"]) * dwell) * f.streak * float(p["opacity"]) * (1.0 - float(p["grain"]) * (1 - tooth)))[..., None]
    L.px[y, x] = _glaze(L.px[y, x], od)
    lo = _chan(S, st, "loose")[y, x]; S["loose"][y, x] = lo * (1 - cov) + float(p["loose"]) * cov


# ===================================================================== watercolour: mobile pigment on a wet sheet
def _set_dry(st, L, S, amount=1.0):
    if S["wet"] is None: return
    S["wet"] = S["wet"] * (1 - amount)
    _settle(st, L, S)


def _settle(st, L, S):
    """freeze anything that has dried: its pooled look is what was on screen"""
    if S["wet"] is None or S["mob"] is None or S["fixed"] is None: return
    gone = S["wet"] < DRY_EPS
    if gone.any():
        S["fixed"][gone] = L.px[gone]; S["mob"][gone] = 0
    if not (S["mob"] > 1e-6).any(): S["mob"] = None; S["fixed"] = None


def _render_water(st, L, S, f, p, rgb, seed):
    """add the stroke's water and pigment, move pigment in the wet area, then redraw the whole wet region"""
    k = st.ppu
    wet = _chan(S, st, "wet"); mob = _chan(S, st, "mob", 3)
    if S["fixed"] is None: S["fixed"] = L.px.copy()
    y, x = slice(f.y0, f.y1), slice(f.x0, f.x1)
    W0 = wet[y, x].copy(); tooth = surface(st, p["surface"], seed=11, scale=float(p["grain_scale"]))[y, x]
    load = np.clip(f.load, 0, 1.6); dil = float(p["dilution"])
    water = np.clip(f.cov * (float(p["wet"]) * (.4 + .6 * dil) + .35 * dil + .12 * (1 - load)), 0, 1)
    if p["name"] == "water": water = f.cov * float(p["wet"])
    dryness = np.clip(1.0 - float(p["wet"]) - (.5 * dil), 0, 1)
    theta = np.clip(.55 + .45 * (1 - load), 0, 1); drybreak = (1.0 - dryness) + dryness * pen.smoothstep(theta - .12, theta + .12, tooth)
    A = (f.cov * load * ((1.0 - dil) ** 1.2) * float(p["opacity"]) * (0 if p["name"] == "water" else 1) * drybreak * f.streak).astype(np.float32)
    damp = pen.smoothstep(.06, .3, W0)
    sig = float(p["diffuse"]) * k
    mob_prev = mob[y, x].copy()
    if sig > 0 and (damp > .01).any() and A.any():
        gy, gx = np.mgrid[0:A.shape[0], 0:A.shape[1]].astype(np.float32)
        nx, ny = _noise(st, float(p["size"]) * 1.1 + 6, seed + 5)[y, x], _noise(st, float(p["size"]) * 1.1 + 6, seed + 6)[y, x]
        amp = float(p["diffuse"]) * .7 * k
        warped = ndi.map_coordinates(A, [gy + ny * amp, gx + nx * amp], order=1, mode="nearest")
        Ab = ndi.gaussian_filter(warped, sig)
        bbox_mask = pen.smoothstep(.02, .15, np.maximum(W0, water))
        keep = .32 + .28 * load          # more loaded pigment holds a core; the rest bleeds out with a feathered front
        A = A * (1 - damp) + (A * keep + (1 - keep) * (Ab * bbox_mask).astype(np.float32)) * damp
    mob[y, x] = mob_prev + (A[..., None] * absorbance(rgb)).astype(np.float32)
    relax = float(p["relax"]); w_after = np.clip(W0 + water, 0, 1)
    if relax > 0:                   # still-wet pigment levels out inside the wet area (no stroke bands), never crossing dry paper
        wm = pen.smoothstep(.1, .4, w_after).astype(np.float32); sg = max(.8, 5.0 * k)
        mm = mob[y, x]; norm = ndi.gaussian_filter(wm, sg)
        blur = np.stack([ndi.gaussian_filter(mm[..., j] * wm, sg) for j in range(3)], -1) / (norm[..., None] + 1e-5)
        mob[y, x] = mm + (blur - mm) * (relax * wm)[..., None]
    bloom = float(p["bloom"])
    if bloom > 0 and (mob_prev > 1e-3).any():
        trigger = np.clip(water - W0 * 1.4, 0, 1) * pen.smoothstep(.04, .12, W0) * (1 - pen.smoothstep(.55, .8, W0))
        if (trigger > .05).any(): _backrun(st, S, f, p, trigger, bloom, seed)
    wnew = np.clip(W0 + water, 0, 1)
    if relax > 0:                   # the wet sheet evens out too: otherwise strokes dry in the pattern they were laid
        wm = (wnew > .1).astype(np.float32); sg = max(.8, 5.0 * k)
        wb = ndi.gaussian_filter(wnew * wm, sg) / (ndi.gaussian_filter(wm, sg) + 1e-5)
        wnew = wnew + (wb - wnew) * (relax * wm)
    wet[y, x] = np.clip(wnew, 0, 1)
    S["open"] = float(p["open"]); S["gran"] = float(p["granulate"]); S["pool"] = float(p["pool"]); S["edge"] = float(p["edge"])
    S["floc"] = float(p["flocculate"]); S["tilt"] = p.get("tilt"); S["seed"] = int(seed) & 0xFFFF
    S["surface"] = p["surface"]; S["grain_scale"] = float(p["grain_scale"])
    lo = _chan(S, st, "loose")[y, x]; S["loose"][y, x] = lo * (1 - f.cov) + float(p["loose"]) * f.cov
    _redraw(st, L, S)


def _backrun(st, S, f, p, trigger, strength, seed):
    """water into a damp wash: a fractal front pushes pigment out and banks it into a cauliflower rim (mass conserved)"""
    k = st.ppu; y, x = slice(f.y0, f.y1), slice(f.x0, f.x1); mob = S["mob"]
    t = ndi.gaussian_filter(np.maximum(trigger, 0), float(p["size"]) * k * .55)
    t = t / (t.max() + 1e-6)                     # a soft field whose level sets are the bloom front
    r = float(p["size"]) * .5 * k
    gy, gx = np.mgrid[0:t.shape[0], 0:t.shape[1]].astype(np.float32); offy = np.zeros_like(gy); offx = offy.copy()
    for o, (wl, amp, ch) in enumerate([(r / k * 1.6, .15, 7), (r / k * .55, .06, 8), (r / k * .2, .022, 9)]):   # three octaves: cauliflower, not a circle
        na, nb = _noise(st, max(1.4, wl), seed + ch)[y, x], _noise(st, max(1.4, wl), seed + ch + 3)[y, x]
        offy += na * amp * r; offx += nb * amp * r
    warped = ndi.map_coordinates(t, [gy + offy, gx + offx], order=1, mode="nearest")
    inside = pen.smoothstep(.16, .5, warped).astype(np.float32)
    front = pen.smoothstep(.16, .22, warped)
    band = np.clip(ndi.gaussian_filter(front, max(1.0, float(p["edge"]) * k * .9)) - front * .92, 0, 1)
    if band.sum() < 1e-3 or inside.sum() < 1e-3: return
    m0 = mob[y, x]; keep = 1.0 - strength * .68 * inside
    removed = m0 * (1 - keep[..., None]); m1 = m0 * keep[..., None]
    rim = band / band.sum()
    mob[y, x] = m1 + removed.sum((0, 1)) * rim[..., None]


def _redraw(st, L, S):
    """re-render the whole wet region from the mobile pigment: pooled edge, granulation, floculation, gravity"""
    wet, mob = S["wet"], S["mob"]
    if wet is None or mob is None or not (wet > 0).any(): return
    _settle(st, L, S)
    if S["mob"] is None: return
    mob = S["mob"]; k = st.ppu
    m = 2 + int(math.ceil(max(S["edge"], 4) * k))
    ys, xs = np.where(wet.any(1))[0], np.where(wet.any(0))[0]
    y0, y1 = max(0, ys[0] - m), min(st.H, ys[-1] + m + 1); x0, x1 = max(0, xs[0] - m), min(st.W, xs[-1] + m + 1)
    y, x = slice(y0, y1), slice(x0, x1)
    wmask = pen.smoothstep(.1, .16, wet[y, x])
    edge = S["edge"] * k
    ring = np.clip(wmask - ndi.gaussian_filter(wmask, edge), 0, 1) + .9 * np.clip(wmask - ndi.gaussian_filter(wmask, edge * .28), 0, 1)
    ring = ring / (ring.max() + 1e-6)
    n = _noise(st, 22.0, S["seed"] + 21)[y, x]
    n2 = _noise(st, 2.6, S["seed"] + 23)[y, x]
    mm = mob[y, x]
    if S.get("tilt"):
        tx, ty = S["tilt"]; shift = ndi.shift(wmask, (-ty * 3 * k, -tx * 3 * k), order=1)
        ring = np.clip(ring + np.clip(wmask - shift, 0, 1) * .8, 0, 1)
    tooth = surface(st, S.get("surface", "cold_press"), seed=11, scale=S.get("grain_scale", 1.0))[y, x]
    gran = 1.0 + S["gran"] * 1.1 * (0.5 - tooth)
    floc = 1.0 + S["floc"] * .75 * n
    render = (mm * (1 + S["pool"] * ring[..., None] * (1 + .25 * n2[..., None]))) * gran[..., None] * floc[..., None]
    sum0, sum1 = mm.sum((0, 1)), render.sum((0, 1))
    render = render * (sum0 / (sum1 + 1e-6))[None, None, :]
    L.px[y, x] = _glaze(S["fixed"][y, x], render)


# ===================================================================== opaque body paint (gouache, oil)
def _render_body(st, L, S, stroke, p, rgb, seed):
    rnd = random.Random(seed); path = _path(st, stroke, p, rnd); k = st.ppu; tooth = surface(st, p["surface"], seed=11, scale=float(p["grain_scale"]))
    relief = SURFACES[p["surface"]][1]
    S_size = float(p["size"]); nb = max(4, int(round(S_size / max(.3, float(p["bristle_width"])))))
    col = np.zeros((nb, 3), np.float32); load0 = float(p["load"]); jit = np.array([rnd.random() for _ in range(nb)], np.float32)
    jit = ndi.gaussian_filter1d(jit, .8); jit = (jit - jit.min()) / (np.ptp(jit) + 1e-6)
    col[:] = rgb
    if p.get("color_jitter"):       # bristles never carry one mixed colour
        jc = np.array([[rnd.random() - .5 for _ in range(3)] for _ in range(nb)], np.float32); jc = ndi.gaussian_filter1d(jc, 1.0, axis=0)
        col = np.clip(col + jc * float(p["color_jitter"]) * 2.0, 0, 1)
    drift = float(p.get("drift", 0)); drift_v = None
    if drift:
        n_est = int(max(64, (path["len"] / max(.12, float(p["spacing"]) * S_size)) * 1.2 + 32))
        drift_v = ndi.gaussian_filter1d(np.array([rnd.random() - .5 for _ in range(n_est)]), 22, mode="nearest"); drift_v = drift_v / (np.ptp(drift_v) + 1e-6)
    loads = np.full(nb, load0, np.float32) * (1 - float(p["bristles"]) * .5 * (1 - jit))
    mark = np.array([.65 + .35 * rnd.random() for _ in range(nb)], np.float32)
    grain = float(p["grain"]) * relief; dil = float(p["dilution"]); opac = float(p["opacity"]) * (1 - .82 * dil)
    pick = float(p["pickup"]); rew = float(p["rewet"]); dep = float(p["deposition"]); reach = float(p["reach"] or 800)
    wet_chan = _chan(S, st, "wet"); loose = _chan(S, st, "loose"); thick = _chan(S, st, "thick"); n = 0
    wet_val = float(p["wet"]); p_shift = float(p["shift"]); name = p["name"]
    shift_rgb = np.clip(col * (1 - p_shift) + (1 - col) * p_shift * .35, 0, 1) if name == "gouache" else col
    dt = np.clip(float(p["spacing"]) * S_size / reach, 1e-4, 1)   # fraction of the load spent per stamp along the reach
    dmask = np.zeros((st.H, st.W), np.float32)
    for d in _dabs(st, p, path, rnd):
        y, x = slice(d["y0"], d["y1"]), slice(d["x0"], d["x1"])
        qq = d["q"] if drift_v is None else d["q"] + float(drift_v[min(d["n"], len(drift_v) - 1)]) * drift * 2
        idx = np.clip(((qq + 1) / 2 * (nb - 1)).astype(int), 0, nb - 1)
        Lf = loads[idx]; a = d["a"]
        patch = L.px[y, x]
        # picked up colour per bristle (from wet paint only: oil is wet long, gouache a little)
        a_pix = a * (1 - np.exp(-Lf * 4))
        wet_here = np.maximum(wet_chan[y, x], rew * .9)
        grabs = (a > .05) & (patch[..., 3] > .02) & (wet_here > .08)
        if pick > 0 and grabs.any():
            stp = _straight(patch)
            sw = (a * wet_here)[grabs]
            cnt = np.bincount(idx[grabs], weights=sw, minlength=nb); sums = np.stack([np.bincount(idx[grabs], weights=sw * stp[..., j][grabs], minlength=nb) for j in range(3)], 1)
            ok = cnt > 1e-4
            mean = np.zeros((nb, 3)); mean[ok] = sums[ok] / cnt[ok, None]
            tk = pick * .08                     # drag length of a few brush-widths (estimated)
            col[ok] = _km_mix(col[ok], mean[ok], tk)
        streak = mark[idx] if p["bristles"] else 1.0
        tooth_p = tooth[y, x]
        theta = np.clip(1.0 - Lf * 2.4, 0, 1)    # as a bristle runs dry, it paints only the peaks of the tooth
        tb = pen.smoothstep(theta - .1, theta + .12, tooth_p)
        ga = 1 - grain * (1 - tb) * pen.smoothstep(.15, .5, 1 - Lf)
        alpha = np.clip(a_pix * ga * streak * opac, 0, 1)
        cc = col[idx] if name != "gouache" else shift_rgb[idx] * 0.5 + col[idx] * 0.5
        alpha = alpha * (1 - .22 * np.clip(wet_here * pick / .4, 0, 1))         # wet paint under the brush keeps showing through: colours truly mix
        L.px[y, x] = _over(patch, cc, alpha).astype(np.float32)
        wet_chan[y, x] = np.maximum(wet_chan[y, x], alpha * wet_val)
        lo = loose[y, x]; loose[y, x] = lo * (1 - alpha) + float(p["loose"]) * alpha
        dmask[y, x] = np.maximum(dmask[y, x], alpha)
        thick[y, x] = thick[y, x] * (1 - alpha * .5) + alpha * (.5 + .5 * Lf) * (.7 + .3 * streak if np.isscalar(streak) else (.7 + .3 * streak))
        cnt2 = np.bincount(idx.ravel(), weights=alpha.ravel(), minlength=nb)
        loads = np.clip(loads - dep * dt * cnt2 / (cnt2.max() + 1e-6), 0, 1.5)
        n += 1
    relief_amt = float(p["relief"])
    if relief_amt > 0 and n:
        ys, xs = np.where(dmask.any(1))[0], np.where(dmask.any(0))[0]
        if len(ys) and len(xs):
            y, x = slice(max(0, ys[0] - 2), min(st.H, ys[-1] + 3)), slice(max(0, xs[0] - 2), min(st.W, xs[-1] + 3))
            t = ndi.gaussian_filter(thick[y, x], max(.3, .4 * k))
            gy, gx = np.gradient(t); lx, ly = np.asarray(pen.unit(st.light))
            sh = np.clip((gx * lx + gy * ly) * k * 1.0 * relief_amt, -.3, .3)
            rgb_px = L.px[y, x][..., :3] * (1.0 + sh[..., None] * dmask[y, x][..., None])
            L.px[y, x][..., :3] = np.clip(rgb_px, 0, L.px[y, x][..., 3:4])
    S["open"] = float(p["open"])
    return n, path["len"]


# ===================================================================== tools
def _tool(st, L, S, stroke, p, rgb, seed):
    tool = p["tool"]; k = st.ppu
    if S["fixed"] is None and S["mob"] is not None: S["fixed"] = L.px.copy()
    rnd = random.Random(seed); path = _path(st, stroke, p, rnd)
    if tool == "blend": return _tool_blend(st, L, S, p, path, rnd)
    if tool in ("eraser", "lift"): return _tool_lift(st, L, S, p, path, rnd, tool)
    if tool == "smudge": return _tool_smudge(st, L, S, p, path, rnd)
    raise BadOp(f"unknown tool {tool}")


def _tool_lift(st, L, S, p, path, rnd, tool):
    f = _accumulate(st, p, path, rnd); y, x = slice(f.y0, f.y1), slice(f.x0, f.x1); strength = float(p["strength"])
    loose = _chan(S, st, "loose")[y, x]
    if tool == "lift":   # the amount that comes up depends how liftable the paint is (wet lifts more; staining ink barely)
        wet = S["wet"][y, x] if S["wet"] is not None else 0
        rem = f.cov * strength * np.clip(.18 + .82 * np.maximum(loose, np.clip(wet * 1.3, 0, 1)), 0, 1)
    else:
        rem = f.cov * strength * (1 - float(p["ghost"]) * (1 - loose))
    if tool == "lift": rem = rem * (.55 + .45 * surface(st, p["surface"], seed=11)[y, x])   # pigment stays in the paper valleys
    rem = np.clip(rem, 0, 1)[..., None]
    grd = S["ground"][y, x] if S["ground"] is not None else None
    def clear(buf):
        return (buf * (1 - rem) + grd * rem) if grd is not None else buf * (1 - rem)
    L.px[y, x] = clear(L.px[y, x]).astype(np.float32)
    if S["fixed"] is not None: S["fixed"][y, x] = clear(S["fixed"][y, x]).astype(np.float32)
    if S["mob"] is not None: S["mob"][y, x] = S["mob"][y, x] * (1 - rem)
    if S["wet"] is not None and tool == "lift": S["wet"][y, x] = S["wet"][y, x] * (1 - rem[..., 0] * .5)
    if S["tooth"] is not None: S["tooth"][y, x] = S["tooth"][y, x] * (1 - rem[..., 0] * .85)
    S["loose"][y, x] = loose * (1 - rem[..., 0] * .4)
    return f.n, path["len"]


def _tool_blend(st, L, S, p, path, rnd):
    f = _accumulate(st, p, path, rnd, pad=float(p["diffuse"]) * 2); y, x = slice(f.y0, f.y1), slice(f.x0, f.x1); sigma = float(p["diffuse"]) * st.ppu
    src = L.px[y, x]; b = np.stack([ndi.gaussian_filter(src[..., j], sigma) for j in range(4)], -1).astype(np.float32)
    loose = S["loose"][y, x] if S["loose"] is not None else 0.3
    wet = S["wet"][y, x] if S["wet"] is not None else 0
    t = (f.cov * float(p["strength"]) * np.clip(.25 + .75 * np.maximum(loose, np.clip(wet * 1.2, 0, 1)), 0, 1))[..., None]
    L.px[y, x] = (src * (1 - t) + b * t).astype(np.float32)
    if S["fixed"] is not None and S["mob"] is None: S["fixed"] = None
    return f.n, path["len"]


def _tool_smudge(st, L, S, p, path, rnd):
    carried = None; carried_a = 0.0; strength = float(p["strength"]); n = 0
    loose = _chan(S, st, "loose")
    for d in _dabs(st, p, path, rnd):
        y, x = slice(d["y0"], d["y1"]), slice(d["x0"], d["x1"]); patch = L.px[y, x]; a = d["a"] * (.2 + .8 * loose[y, x])
        s = a.sum()
        if s < 1e-4: n += 1; continue
        smp = (patch[..., :3] * a[..., None]).sum((0, 1)) / (patch[..., 3] * a).sum().clip(1e-5); sa = float((patch[..., 3] * a).sum() / (a.sum() + 1e-6))
        if carried is None: carried, carried_a = smp.copy(), sa; n += 1; continue
        src_a = (a * strength * carried_a)[..., None]
        L.px[y, x] = (np.concatenate([carried * src_a, src_a], -1) + patch * (1 - src_a)).astype(np.float32)
        carried = carried * .9 + smp * .1; carried_a = carried_a * .9 + sa * .1; n += 1
    if S["fixed"] is not None and S["mob"] is None: S["fixed"] = None
    return n, path["len"]


# ===================================================================== entry points
def ground(st, L, color_hex, kind="cold_press", tint=.05, grain_scale=1.0, seed=0):
    """lay a sheet into this layer: paint can lift back to it, and the tooth shows faintly in the paper colour"""
    H = surface(st, kind, seed=11, scale=grain_scale); rgb = _hex(color_hex)
    S = _state(st, L); tone = 1.0 + float(tint) * (H - .5) * 2
    L.px = np.concatenate([np.clip(rgb[None, None, :] * tone[..., None], 0, 1), np.ones_like(H)[..., None]], -1).astype(np.float32)
    S["ground"] = L.px.copy(); S["fixed"] = S["mob"] = S["wet"] = S["tooth"] = S["loose"] = S["thick"] = None
    L.palette_locked = False; L.touch(); S["version"] = L.version
    return {"dabs": 1, "length": 0.0, "medium": "ground"}


def dry(st, L, amount=1.0):
    """let the layer dry: mobile pigment freezes where it lies; amount<1 only partly"""
    S = _state(st, L); _set_dry(st, L, S, float(amount)); L.touch(); S["version"] = L.version
    return {"dabs": 0, "length": 0.0, "medium": "dry"}


def paint(st, L, stroke, spec, color_hex, seed=0, size=None, opacity=None):
    """one gesture stroke (units) onto raster layer L through the medium named by spec. Returns stats."""
    p = resolve(spec, size, opacity)
    if p.get("tool") == "ground": return ground(st, L, color_hex, p["surface"], p.get("tint", .05), float(p.get("grain_scale", 1.0)))
    if p.get("tool") == "dry": return dry(st, L, float(p.get("amount", 1.0)))
    S = _state(st, L); rnd = random.Random(seed)
    if p.get("dry_first"): _set_dry(st, L, S)
    ticks = 1.0 + float(p.get("wait", 0.0))
    if S["wet"] is not None:
        S["wet"] = S["wet"] * math.exp(-ticks / max(.01, float(S.get("open", p["open"]))))
        _settle(st, L, S)
    S["clock"] = S.get("clock", 0) + 1
    rgb = _hex(color_hex)
    k = p["kind"]
    old_alpha = L.px[..., 3].copy() if L.lock_alpha else None
    stats = {"medium": p["name"]}
    # anything but the wet engine paints straight on px: what it covers can no longer be redrawn from mobile pigment
    guard = L.px.copy() if (S["mob"] is not None and k != "water" and p.get("tool") not in ("lift", "eraser")) else None
    if k == "body":
        n, ln = _render_body(st, L, S, stroke, p, rgb, seed); stats.update(dabs=n, length=round(ln, 1))
    elif k == "tool":
        n, ln = _tool(st, L, S, stroke, p, rgb, seed); stats.update(dabs=n, length=round(ln, 1))
    else:
        path = _path(st, stroke, p, rnd)
        f = _accumulate(st, p, path, rnd, pad=float(p["diffuse"]) * 2.5 if k == "water" else 0.0)
        {"dry": _render_dry, "ink": _render_ink, "marker": _render_marker, "water": _render_water}[k](st, L, S, f, p, rgb, seed)
        stats.update(dabs=f.n, length=round(path["len"], 1))
    if guard is not None and S["mob"] is not None:
        ch = (L.px != guard).any(-1)
        if ch.any(): S["fixed"][ch] = L.px[ch]; S["mob"][ch] = 0
    if old_alpha is not None:
        s_ = R.to_straight(L.px); L.px = np.concatenate([s_[..., :3] * old_alpha[..., None], old_alpha[..., None]], -1)
    L.px = L.px.astype(np.float32); L.touch(); S["version"] = L.version
    return stats
