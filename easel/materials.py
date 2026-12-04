"""materials: appearance that explains the object (SPEC section 27).

A `material_pass` op reads the same surfaces and light guides as `light_pass` (light.collect, light.build_fields, light.rig_of) and adds ordinary vector items owned by each
surface, on top of its shading: specular highlight, sheen, reflection, texture, transmission, translucency. It never moves or recolours a surface's construction, so swapping a
material regenerates only the material marks and leaves construction and light items as they were. Every mark is polygons clipped to its owner.

Model, in the order the code runs:
  normals     the surface's light.build_fields normals. `form`: "bevel" replaces the pillow with flat plates and chamfer planes (metal plates); `folds` (fold lines as items or point
              lists) raise ridges on the height field so a fold edit moves the highlight (DATA/costumes/folds.json: the pull fold ends at the form's peak and is drawn thinner than the outline).
  highlight   Ward-style anisotropic lobe around the half vector for hair and satin (DATA/manga_big/hair.json: the highlight band follows the strands' swing; artdirection
              cloth_silk "long and narrow along the fold ridge"), Blinn lobe for the rest. roughness sets the exponent, spec the peak. Never a sticker: it is a function of the normal.
  environment reflection vector R looked up in a small studio environment: sky, dark horizon band, ground, key-side window. Metal's dark/light bands are its isocontours, so a
              cylinder gets streaks along its axis, a sphere bends the horizon and a plate gets one tone (DATA/weapons/weapon_parts.json material_rendering_rules: one unbroken streak
              along the axis, 15-25% of the part width, off-centre toward the light; NOTES_inking_effects_horror metal gets the hardest value jumps of any material).
  reflection  of neighbours: rays along R hit the caster's card, so a floor mirrors what stands on it below its contact line and nothing else, clipped by the receiver.
  transmission glass and water redraw what is behind them bent by the normal (DATA/master_color/rules.json perceptual_transparency: paint the overlap with a blend and it reads
              transparent); sheer cloth shows the body unbent; a thin part back-lit glows (master_color skin backlit note).
  texture     world-scale features looked up in uv coordinates, so spacing follows the object's real size, a curved surface compresses at its edge and a receding plane converges
              (DATA/layout/layout_rules.json BG_LOW_DETAIL; DATA/speed/rules.json SPD-R02 select, do not complete). Features smaller than 1.5 px are not drawn.
  simplify    0 full, 1 reduced, 2 graphic: how many of the above a style keeps (NOTES_inking_effects_horror per-material simplification; style idiom). Defaults by treatment.
Numbers without a citation are `estimated` artistic defaults. Hard values live in MATERIALS, not in the code."""
import re, zlib
import numpy as np
from scipy import ndimage as ndi
from shapely.geometry import LineString
from shapely.ops import transform as _gtransform, unary_union
from core import pen, BadOp, raw_items
import light as LT
import scene as SC

# roughness 0 mirror .. 1 chalk (Blinn exponent 2/r^2 - 2, estimated); spec = highlight peak opacity; env = strength of environment reflection (metals 1, dielectrics by fresnel, estimated)
# metal: highlight and reflection take the surface colour; aniso: (along, across) lobe widths; sheen: fuzz at grazing angles; transmit: share of what is behind seen through
# translucent: back-lit glow at thin parts; texture: (kind, world feature size in world units, strength); real: default real size in world units for scale; edge: fill, ink, line hints
_SPEED = "DATA/speed/rules.json SPD-R14"
MATERIALS = {
    "skin": {"class": "skin", "roughness": 0.46, "spec": 0.22, "sheen": 0.05, "translucent": 0.5, "edge": "soft", "src": "DATA/master_color/skin.json; artdirection: soft, small, forehead, nose and cheek only"},
    "hair": {"class": "hair", "roughness": 0.33, "spec": 0.75, "aniso": (0.07, 0.45), "shift": 0.22, "strands": 0.16, "edge": "firm", "src": "DATA/manga_big/hair.json; artdirection hair; NOTES_inking_effects_horror hair_dark"},
    "fabric": {"class": "fabric", "roughness": 0.85, "spec": 0.0, "sheen": 0.14, "texture": ("weave", 0.7, 0.10), "edge": "firm", "src": "artdirection cloth_matte; DATA/master_color/rules.json build_order_clothing"},
    "satin": {"class": "fabric", "roughness": 0.25, "spec": 0.85, "spec_k2": 0.42, "aniso": (0.6, 0.15), "sheen": 0.10, "edge": "soft", "src": "artdirection cloth_silk: long and narrow along the fold ridge; NOTES_costumes_weapons"},
    "velvet": {"class": "fabric", "roughness": 1.0, "spec": 0.0, "sheen": 0.34, "texture": ("weave", 0.5, 0.05), "edge": "soft", "src": "estimated"},
    "sheer": {"class": "fabric", "roughness": 0.7, "spec": 0.10, "sheen": 0.10, "transmit": 0.6, "translucent": 0.8, "edge": "soft", "src": "estimated; DATA/master_color/rules.json perceptual_transparency"},
    "leather": {"class": "leather", "roughness": 0.42, "spec": 0.42, "sheen": 0.06, "texture": ("pebble", 1.1, 0.13), "edge": "firm", "src": "artdirection leather: broad, soft, broken at creases (estimated)"},
    "metal": {"class": "metal", "roughness": 0.14, "spec": 1.0, "metal": True, "env": 1.0, "edge": "hard", "src": "DATA/weapons/weapon_parts.json material_rendering_rules"},
    "gold": {"class": "metal", "roughness": 0.18, "spec": 1.0, "metal": True, "env": 1.0, "edge": "hard", "src": "weapon_parts material_rendering_rules; DATA/master_color/rules.json light_shadow_hue"},
    "wood": {"class": "wood", "roughness": 0.62, "spec": 0.13, "texture": ("grain", 2.2, 0.20), "edge": "firm", "src": "weapon_parts: grain as long broken strokes along the axis, plus knots"},
    "stone": {"class": "stone", "roughness": 0.95, "spec": 0.0, "texture": ("speckle", 1.6, 0.20), "edge": "broken", "src": "artdirection stone (estimated)"},
    "glass": {"class": "glass", "roughness": 0.04, "spec": 1.0, "env": 0.75, "transmit": 0.88, "ior": 1.5, "fresnel": 0.9, "edge": "hard", "src": "artdirection glass: hard small window shape; DATA/master_color/rules.json perceptual_transparency"},
    "ceramic": {"class": "ceramic", "roughness": 0.16, "spec": 0.80, "env": 0.30, "fresnel": 0.5, "edge": "firm", "src": "estimated: glaze is a clear coat over a matte body"},
    "water": {"class": "water", "roughness": 0.08, "spec": 0.9, "env": 0.5, "transmit": 0.72, "ior": 1.33, "fresnel": 1.0, "texture": ("ripple", 3.0, 0.16), "edge": "soft", "src": "NOTES_inking_effects_horror wet (estimated)"},
}
_ALIAS = {"cloth_matte": "fabric", "cloth_silk": "satin", "silk": "satin", "metal_polished": "metal", "metal_gold": "gold", "brass": "gold", "steel": "metal", "iron": "metal", "cloth": "fabric", "chiffon": "sheer",
          "wrap_grip": "fabric", "wax": "ceramic"}
NONE = ("flame", "ectoplasm")                 # light sources and spirits are shaded by their recipes, not by a surface material
REAL_DEFAULT = 40.0                           # world units across an object when no `real_size` is given: picks a texture scale for the page. estimated
MIN_FEATURE_PX = 1.5                          # a feature smaller than this many raster px is not drawn. estimated
ENV_CONTRAST = {"cel": 1.0, "soft": 0.85, "painterly": 0.9}   # soft treatment keeps the env a little under the cel extremes. estimated
SPEC_MIN = 0.08                               # a lobe peak below this is not worth a mark. estimated


def resolve(name):
    """the material record for a name in MATERIALS, an artdirection name or a common word; -> (canonical, record) or (None, None) for no treatment"""
    if name is None: return None, None
    if name in NONE: return None, None
    n = _ALIAS.get(name, name)
    if n not in MATERIALS: raise BadOp(f"material_pass: unknown material '{name}'", f"one of {', '.join(sorted(MATERIALS))}")
    return n, dict(MATERIALS[n])


def _lmix(a, b, t):
    """two hex colours mixed in linear light: a highlight on a colour is light added, not paint averaged"""
    ca, cb = np.asarray(pen._hex(a)) ** 2.2, np.asarray(pen._hex(b)) ** 2.2
    return pen.to_hex(tuple(((1 - t) * ca + t * cb) ** (1 / 2.2)))


def _darker(c, f):
    """the same hue, less light (linear): a texture mark should not bring in the ramp's hue shift"""
    return pen.to_hex(tuple((np.asarray(pen._hex(c)) ** 2.2 * f) ** (1 / 2.2)))


def fast_iso(field, level, grid, simplify=0.15, min_area=0.15):
    """field above level as a union of the outer contours: for textures, holes do not matter and light.iso_geom's even-odd pairing is quadratic in the number of specks"""
    from shapely.geometry import Polygon
    from skimage.measure import find_contours
    f = np.pad(field.astype(np.float32), 1, constant_values=level - 1.0); out = []
    for c in find_contours(f, level):
        if len(c) < 4: continue
        p = Polygon(np.c_[grid.x0 + (c[:, 1] - 0.5) * grid.cell, grid.y0 + (c[:, 0] - 0.5) * grid.cell])
        if not p.is_valid: p = p.buffer(0)
        if p.area > min_area: out.append(p)
    if not out: return Polygon()
    from shapely import union_all
    return union_all(out).simplify(simplify, preserve_topology=True)


# ===================================================================== simplification
def treatment_of(cfg, s):
    t = LT.resolve_treatment(cfg, s)
    return t if t in ("cel", "soft", "painterly") else "soft"


def simp_of(cfg, s, treat):
    v = s.get("simplify", cfg["simplify"])
    if v is None: v = 1 if treat == "cel" else 0
    return int(np.clip(v, 0, 2))


# ===================================================================== normals: bevel plates, folds, tangent frames
def bevel(st, s):
    """flat plates with chamfer planes, for a metal part: a height field that is flat beyond the chamfer width, so each plane reflects one thing"""
    g, M = s["grid"], s["mask"]
    w = float(s.get("bevel") or 0.14 * np.sqrt(M.sum() * g.cell ** 2))
    d = ndi.distance_transform_edt(M) * g.cell
    H = ndi.gaussian_filter(np.minimum(d, w), 0.8)
    gy, gx = np.gradient(LT._extend(H, M), g.cell)
    n = np.stack([-gx, -gy, np.full_like(H, 1.25)], -1); n /= np.linalg.norm(n, axis=-1, keepdims=True)
    s.update(N=np.stack([LT._extend(n[..., i], M) for i in range(3)], -1), H=H)


def _fold_lines(st, s, cfg):
    out = []
    for f in s.get("folds") or ():
        if isinstance(f, str):
            _, it = st.find_item(f)
            for c in it.get("centre") or []:
                out.append(np.asarray(c, float))
        elif isinstance(f, dict): out.append(np.asarray(f["points"], float))
        else: out.append(np.asarray(f, float))
    return [c for c in out if len(c) >= 2]


def apply_folds(st, s, cfg):
    """ridges along the fold lines, tapered to their ends, and a tangent field along them: the satin highlight then runs down a ridge and breaks at its ends"""
    lines = _fold_lines(st, s, cfg)
    if not lines: return False
    g, M = s["grid"], s["mask"]; X, Y = s["X"], s["Y"]
    amp = float(s.get("fold_depth") or cfg["fold_depth"]); W = float(s.get("fold_width") or cfg["fold_width"] or max(4.0, 0.05 * np.sqrt(M.sum() * g.cell ** 2)))
    hf = np.zeros_like(X, np.float32); bT = np.zeros(X.shape + (2,), np.float32); wT = np.zeros_like(X, np.float32)
    sg = 0.6
    from scipy.spatial import cKDTree
    q = np.c_[X.ravel(), Y.ravel()]
    for c in lines:
        ls = LineString(c); n = max(2, int(ls.length / (0.3 * g.cell)) + 1)
        sm = np.array([ls.interpolate(i / (n - 1), normalized=True).coords[0] for i in range(n)])
        d, k = cKDTree(sm).query(q); d = d.reshape(X.shape); k = k.reshape(X.shape)
        fr = k / max(n - 1.0, 1.0)
        taper = np.sin(np.pi * np.clip(fr, 0, 1)) ** 0.8; w = W * (0.45 + 0.75 * taper)
        fh = amp * taper * np.exp(-(d / w) ** 2) * W * sg
        hf = np.maximum(hf, fh)
        tan = np.gradient(sm, axis=0); tan = tan / (np.hypot(*tan.T)[:, None] + 1e-9)
        wt = taper * np.exp(-(d / (W * 1.4)) ** 2)
        for i in (0, 1): bT[..., i] += tan[k, i] * wt
        wT += wt
    gy, gx = np.gradient(ndi.gaussian_filter(LT._extend(hf, M), 1.2), g.cell)
    s["N_prefold"] = s["N"]
    N = s["N"].copy(); N[..., 0] -= gx * 2.2; N[..., 1] -= gy * 2.2
    N /= np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-6)
    T = bT / np.maximum(wT[..., None], 1e-6)
    s.update(N=np.stack([LT._extend(N[..., i], M) for i in range(3)], -1), fold_T=np.where(wT[..., None] > 0.05, T, np.zeros_like(T)), fold_w=wT)
    return True


def tangent_frame(st, s, mat):
    """-> (T, B): T along the strand or thread, B across it, both tangent to the surface. From the folds (satin), the `flow` key (hair), else the mask's structure"""
    X, Y, N = s["X"], s["Y"], s["N"]; M = s["mask"]
    flow = s.get("flow")
    T2 = None
    if isinstance(flow, dict) and "from" in flow:
        o = np.asarray(flow["from"], float); T2 = np.stack([X - o[0], Y - o[1]], -1)
    elif isinstance(flow, dict) and "angle" in flow:
        a = np.deg2rad(float(flow["angle"])); T2 = np.stack([np.full_like(X, np.cos(a)), np.full_like(X, np.sin(a))], -1)
    if T2 is None and s.get("form") == "cylinder":
        pts = np.c_[X[M], Y[M]] - np.c_[X[M], Y[M]].mean(0); ax = np.linalg.svd(pts, full_matrices=False)[2][0]
        T2 = np.stack([np.full_like(X, ax[0]), np.full_like(X, ax[1])], -1)
    if T2 is None:
        pts = np.c_[X[M], Y[M]] - np.c_[X[M], Y[M]].mean(0); sv = np.linalg.svd(pts, compute_uv=False)
        if sv[0] / max(sv[1], 1e-6) < 1.6:      # a round mass has no long axis: cloth hangs and strands fall, so down is the tangent (estimated)
            T2 = np.stack([np.zeros_like(X), np.ones_like(X)], -1)
        else:
            H = ndi.gaussian_filter(s["H"].astype(np.float32), 1.2); gy, gx = np.gradient(H)
            Jxx = ndi.gaussian_filter(gx * gx, 8); Jxy = ndi.gaussian_filter(gx * gy, 8); Jyy = ndi.gaussian_filter(gy * gy, 8)
            th = 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy)     # the direction of most change; the strand runs across it
            T2 = np.stack([-np.sin(th), np.cos(th)], -1)
    if s.get("fold_T") is not None:
        w = np.clip(s["fold_w"], 0, 1)[..., None]; fT = s["fold_T"]
        sgn = np.sign(np.sum(fT * T2, -1, keepdims=True)); sgn[sgn == 0] = 1
        T2 = T2 * (1 - w) + fT * sgn * w
    n = np.maximum(np.linalg.norm(T2, axis=-1, keepdims=True), 1e-6); T2 = T2 / n
    T3 = np.dstack([T2[..., 0], T2[..., 1], np.zeros_like(X)])
    T3 = T3 - np.sum(T3 * N, -1, keepdims=True) * N; T3 /= np.maximum(np.linalg.norm(T3, axis=-1, keepdims=True), 1e-6)
    B3 = np.cross(N, T3)
    return T3, B3


def noise1d(st, s, across, period, seed):
    """a value per position across the strands (coordinate `across`, units): shared by every point of one strand, so it stretches along the flow"""
    n = int(max(32, (np.ptp(across) + 2) / max(period * 0.5, 0.2)))
    r = np.random.RandomState(zlib.crc32(str(seed).encode()) & 0x7fffffff); v = ndi.gaussian_filter1d(r.random_sample(n), 2.0, mode="wrap"); v = (v - v.mean()) / (v.std() or 1) * 0.5
    t = (across - across.min()) / (np.ptp(across) + 1e-6) * (n - 1)
    return np.interp(t, np.arange(n), v)


def across_coord(s, T, B):
    """the coordinate that labels a strand, in units (radial flow: its angle times the radius it spans; other flow: a line across it)"""
    X, Y = s["X"], s["Y"]; flow = s.get("flow")
    if isinstance(flow, dict) and "from" in flow:
        o = np.asarray(flow["from"], float); return np.unwrap(np.arctan2(Y - o[1], X - o[0])) * float(np.hypot(*np.ptp(np.c_[X[s["mask"]], Y[s["mask"]]], axis=0))) * 0.5
    b0 = np.asarray(s["N"][s["mask"]].mean(0)); b0 = np.array([-T[..., 1][s["mask"]].mean(), T[..., 0][s["mask"]].mean()]); b0 = b0 / (np.hypot(*b0) or 1)
    return X * b0[0] + Y * b0[1]


# ===================================================================== lobes and the environment
def half_vec(g, s):
    v, _ = LT.light_vector(g, s); v = np.broadcast_to(v, s["X"].shape + (3,)) if v.ndim == 1 or v.shape[:2] != s["X"].shape else v
    h = v + np.array([0.0, 0.0, 1.0]); return h / np.maximum(np.linalg.norm(h, axis=-1, keepdims=True), 1e-6), v


def lobe(s, mat, g, T, B, across_shift=None):
    """0..1: the specular lobe of one light"""
    H, Lv = half_vec(g, s)
    N = s["N"]; nh = np.clip(np.sum(N * H, -1), 1e-3, 1)
    if mat.get("aniso"):
        at, ab = mat["aniso"]; ath = np.sum(T * H, -1); bth = np.sum(B * H, -1)
        if across_shift is not None: ath = ath + across_shift
        w = np.exp(-((ath / at) ** 2 + (bth / ab) ** 2) / np.maximum(nh * nh, 1e-3))
    else:
        r = max(float(mat["roughness"]), 0.05); w = nh ** (2.0 / r ** 2 - 2.0)
    nl = np.sum(N * Lv, -1)
    return (w * pen.smoothstep(-0.05, 0.2, nl)).astype(np.float32)


def reflect(s, parallax=0.32):
    """reflection vector of the view (0,0,1), with a small parallax over the surface so a flat plate reflects a gradient, not a colour"""
    N = s["N"]; R = np.stack([2 * N[..., 2] * N[..., 0], 2 * N[..., 2] * N[..., 1], 2 * N[..., 2] ** 2 - 1], -1)
    M = s["mask"]; X, Y = s["X"], s["Y"]; cx, cy = X[M].mean(), Y[M].mean(); sz = max(float(np.ptp(X[M])), float(np.ptp(Y[M])), 1.0)
    R = R + parallax * np.stack([(X - cx) / sz, (Y - cy) / sz, np.zeros_like(X)], -1)
    return R / np.maximum(np.linalg.norm(R, axis=-1, keepdims=True), 1e-6)


def environment(s, R, keylv, win=0.3):
    """-> (dark, light) 0..1. Sky above, a dark horizon band, ground below, a window on the key side (estimated; DATA/weapons: metals read by dark-next-to-light bands)"""
    up = -R[..., 1]
    sky = pen.smoothstep(0.08, 0.65, up)
    ground = pen.smoothstep(-0.05, -0.75, up) * 0.45
    horizon = np.exp(-((up - 0.02) / 0.13) ** 2)
    keylv = np.asarray(keylv, float); keylv = keylv / (np.linalg.norm(keylv) or 1)
    rdl = np.sum(R * keylv, -1)
    window = pen.smoothstep(np.cos(win * 1.0), np.cos(win * 0.72), rdl)
    # a tall strip on the key side: an upright cylinder has no sky or ground term (its reflections stay in a horizontal circle), so its streak comes from azimuth alone (weapon_parts: one streak along the axis, off-centre toward the light)
    kxz = np.array([keylv[0], 0.0, max(keylv[2], 0.05)]); kxz = kxz / (np.linalg.norm(kxz) or 1)
    rxz = np.stack([R[..., 0], np.zeros_like(up), np.maximum(R[..., 2], 0.05)], -1); rxz = rxz / np.maximum(np.linalg.norm(rxz, axis=-1, keepdims=True), 1e-6)
    az = np.sum(rxz * kxz, -1); strip = pen.smoothstep(0.86, 0.97, az) * (1 - np.clip(np.abs(up) / 0.85, 0, 1) ** 2)
    far = pen.smoothstep(0.35, -0.2, az) * (1 - np.clip(np.abs(up) / 0.85, 0, 1) ** 2)     # the dark side of the room: metal is dark next to light
    light = np.clip(sky * 0.55 + window + 0.9 * strip, 0, 1)
    dark = np.clip((horizon + 0.55 * far) * (1 - 0.9 * np.maximum(window, strip)) + ground * (1 - window), 0, 1)
    return dark.astype(np.float32), light.astype(np.float32)


# ===================================================================== texture in world coordinates
def world_uv(st, s, axis=None):
    """(u, v, ppu scale) so a pattern sampled in uv has world spacing. Curved surfaces compress at the edge (u = X + r(asin n - n), exact on a sphere); a receding plane converges with depth."""
    M = s["mask"]; X, Y, N = s["X"], s["Y"], s["N"]; g = s["grid"]; cx, cy = X[M].mean(), Y[M].mean()
    sz = max(float(np.ptp(X[M])), float(np.ptp(Y[M])), 1.0)
    real = float(s.get("real_size") or REAL_DEFAULT * (sz / 200.0))   # default: 40 world units across a 200-unit object
    scale = sz / max(real, 1e-3)
    S = np.full_like(X, scale, np.float32)
    if s.get("plane") and s["plane"].get("type") == "floor" or (s.get("plane") and float(s["plane"].get("recede", 0)) > 0):
        cam = float(s["plane"].get("camera", 2.0 * max(st.w, st.h)))
        S = (S * cam / np.maximum(cam + (s["Z"].max() - s["Z"]), 1e-3)).astype(np.float32)
    r = float(s["hmax"] or 0.0)
    nx = np.clip(N[..., 0], -0.98, 0.98); ny = np.clip(N[..., 1], -0.98, 0.98)
    if s.get("plane"): U, V = X, Y
    else: U = X + r * (np.arcsin(nx) - nx); V = Y + r * (np.arcsin(ny) - ny)
    a = 0.0 if axis is None else float(axis)
    ca, sa = np.cos(a), np.sin(a)
    u = ((U - cx) * ca + (V - cy) * sa) / S; v = (-(U - cx) * sa + (V - cy) * ca) / S
    if s.get("plane") and s["plane"].get("type") == "floor": v = v * 2.0   # a floor is foreshortened: its pattern is denser upward. estimated
    return u, v, S


def _axis_of(s):
    """the long axis of a surface in radians (the grain direction)"""
    M = s["mask"]; X, Y = s["X"], s["Y"]; pts = np.c_[X[M], Y[M]] - np.c_[X[M], Y[M]].mean(0)
    v = np.linalg.svd(pts, full_matrices=False)[2][0]; return float(np.arctan2(v[1], v[0]))


def _tile(seed, size=256):
    r = np.random.RandomState(zlib.crc32(str(seed).encode()) & 0x7fffffff); n = ndi.gaussian_filter(r.random_sample((size, size)), 2.2, mode="wrap")
    return (n - n.mean()) / (n.std() or 1) * 0.5


def _sample(tile, u, v):
    n = tile.shape[0]; return ndi.map_coordinates(tile, [np.mod(v, n), np.mod(u, n)], order=1, mode="grid-wrap")


def texture_fields(st, s, mat, cfg, pid):
    """-> [(kind, field, level hint, opacity, dark?)]. The grain direction comes from the surface's axis or `grain_angle`. Everything here is in the world uv so scale follows the object"""
    tex = mat.get("texture")
    if not tex: return []
    kind, world, strength = tex
    px_per = st.ppu; seedk = f"{pid}{s['id']}"
    axis = s.get("grain_angle"); axis = np.deg2rad(float(axis)) if axis is not None else _axis_of(s)
    u, v, S = world_uv(st, s, axis)
    Smin = float(np.percentile(S[s["mask"]], 5)); fs = world * float(s.get("texture_scale") or 1.0)
    px = fs * Smin * px_per
    out = []
    c = 5.0 / fs        # one noise blob of the tile is about 5 tile cells across
    if kind == "weave":
        if px < MIN_FEATURE_PX: return []
        f = 0.5 + 0.5 * np.sin(2 * np.pi * u / fs) * np.sin(2 * np.pi * v / fs)
        out.append(("weave", f.astype(np.float32), 0.72, strength, True))
    elif kind == "grain":
        fine = _sample(_tile(seedk, 512), u * c / 14.0, v * c)
        wide = _sample(_tile(seedk + "b", 256), u * c / 34.0, v * c / 3.6)     # weapon_parts: long broken strokes along the axis; wood has broad figure under the fine grain
        if px >= MIN_FEATURE_PX: out.append(("grain", np.clip(0.5 + 1.15 * fine, 0, 1).astype(np.float32), 0.60, strength * 1.05, True))
        out.append(("grain_wide", np.clip(0.5 + 1.2 * wide, 0, 1).astype(np.float32), 0.60, strength * 0.65, True))
    elif kind == "speckle":
        n = _sample(_tile(seedk, 512), u * c, v * c); n2 = _sample(_tile(seedk + "c", 256), u * c / 4.0, v * c / 4.0)
        if px >= MIN_FEATURE_PX:
            out.append(("speckle_dark", (0.5 + 0.5 * np.clip(n * 1.6, -1, 1)).astype(np.float32), 0.72, strength, True))
            out.append(("speckle_light", (0.5 + 0.5 * np.clip(-n * 1.6, -1, 1)).astype(np.float32), 0.76, strength * 0.7, False))
        out.append(("blotch", np.clip(0.5 + 1.0 * n2, 0, 1).astype(np.float32), 0.70, strength * 0.4, True))
    elif kind == "pebble":
        if px < MIN_FEATURE_PX: return []
        out.append(("pebble", (0.5 + 0.5 * np.clip(_sample(_tile(seedk, 512), u * c, v * c) * 2, -1, 1)).astype(np.float32), 0.60, strength, True))
    elif kind == "ripple":
        out.append(("ripple", (0.5 + 0.5 * np.clip(_sample(_tile(seedk, 512), u * c / 6.0, v * c * 2.2) * 2.4, -1, 1)).astype(np.float32), 0.74, strength * 1.2, False))
    return out


# ===================================================================== transmission
def behind_pieces(st, s):
    """(polygon, colour, opacity, id) painted before this surface and overlapping it. Items owned by the surface are its own shading, not what is behind it"""
    order = s["order"]; L0 = s["L"]; clip = s["clip"]; out = []
    mine = {s["id"]} | {iid for iid, ls in st.links.items() for l in ls if l.get("owner") == s["id"]}
    li = st.index(L0.name)
    for li2, L in enumerate(st.layers):
        if not L.export or L.kind == "guide" or li2 > li: continue
        items = list(raw_items(L))
        if li2 == li and L.kind == "vector": items = items[:max(0, items.index(next((x for x in items if x["id"] == s["id"]), items[-1]) if items else 0))]
        for it in items:
            if it["id"] in mine or not it.get("pieces"): continue
            for g, c, o in it["pieces"]:
                if g.is_empty or o < 0.02 or not g.intersects(clip): continue
                out.append((g, c, o, it["id"]))
    if len(out) > 600: out = out[-600:]    # paint order: the last ones are what shows
    return out


def warp(geom, s, strength):
    """bends a polygon by the surface normal, the way a curved glass shifts what is behind it (estimated: offset = -n_xy * height * strength)"""
    g = s["grid"]; N = s["N"]; H = s["H"]
    def f(x, y, z=None):
        xs = np.atleast_1d(x); ys = np.atleast_1d(y)
        fx = (xs - g.x0) / g.cell - 0.5; fy = (ys - g.y0) / g.cell - 0.5
        nx = ndi.map_coordinates(N[..., 0], [fy, fx], order=1, mode="nearest"); ny = ndi.map_coordinates(N[..., 1], [fy, fx], order=1, mode="nearest"); h = ndi.map_coordinates(H, [fy, fx], order=1, mode="nearest")
        return xs - nx * h * strength, ys - ny * h * strength
    try:
        out = _gtransform(f, geom)
        return out.buffer(0) if not out.is_valid else out
    except Exception:
        return geom


# ===================================================================== reflection of neighbours (the receiving plane clips it)
def reflectors_for(st, s, surfaces, cfg):
    """what can appear in a receiver: the named casters, or (floors, water, metal, glass) every surface in front of it close enough to matter"""
    names = s.get("reflects")
    out = []
    for c in surfaces:
        if c["id"] == s["id"] or c.get("plane"): continue
        if names is not None and c["id"] not in names and c.get("eid") not in names: continue
        if names is None and not (s["mat"].get("env") or 0) >= 0.3: continue
        if s.get("plane") and c.get("stand_on") not in (s["id"], None) and c["z"] <= s["z"]: continue
        out.append(c)
    return out


def reflection_field(st, s, c, R, rough):
    """how much of caster c a receiver pixel sees along its reflection ray (a card at the caster's depth); blurred by roughness and distance, fading with distance from the contact"""
    X, Y, Z, M = s["X"], s["Y"], s["Z"], s["mask"]; lv, sg = LT.pyramid(c); grid = c["grid"]
    ok = M.copy(); out = np.zeros_like(X, np.float32)
    if s.get("plane"):
        rz = np.where(np.abs(R[..., 2]) < 1e-3, -1e-3, R[..., 2])
        t = (c["z"] - Z) / rz
        ok &= (t > 1e-3) & (R[..., 2] < 0)   # the mirror only sees what stands behind the ray's start, above its contact
    else:   # a curved mirror: rays leave the surface sideways and see their neighbours compressed
        dd = np.hypot(c["full"].centroid.x - X, c["full"].centroid.y - Y)
        t = (dd + c["hmax"]) * (1 + np.maximum(R[..., 2], -0.8) * 0.6)
        ok &= np.hypot(R[..., 0], R[..., 1]) > 0.25
    if not ok.any(): return out
    tt = t[ok]; qx = X[ok] + tt * R[..., 0][ok]; qy = Y[ok] + tt * R[..., 1][ok]
    fx = (qx - grid.x0) / grid.cell - 0.5; fy = (qy - grid.y0) / grid.cell - 0.5
    sc = (0.25 + float(rough) * 6.0) * tt / max(1.0, grid.cell * 60.0) * 8.0 / grid.cell * 0.2
    sc = np.clip(sc, 0, 17.9); arr = np.asarray(sg)
    vals = np.stack([ndi.map_coordinates(a, [fy, fx], order=1, mode="constant", cval=0.0) for a in lv], 0)
    idx = np.clip(np.searchsorted(arr, sc), 1, len(arr) - 1); w = np.clip((sc - arr[idx - 1]) / (arr[idx] - arr[idx - 1]), 0, 1); r = np.arange(len(sc))
    v = vals[idx - 1, r] * (1 - w) + vals[idx, r] * w
    dfade = np.exp(-(tt / (1.2 * max(c["hmax"], 1.0) * 2.2)) ** 2) if not s.get("plane") else np.exp(-(tt / (2.6 * max(c["hmax"], 1.0) * 10.0)) ** 2)
    out[ok] = (v * dfade).astype(np.float32)
    return out


# ===================================================================== the pass
def config(st, op):
    cfg = LT.config(st, op)
    cfg.update({"simplify": op.get("simplify"), "fold_depth": float(op.get("fold_depth", 0.9)), "fold_width": op.get("fold_width"), "reflect": op.get("reflect", True), "texture": op.get("texture", True),
                "highlight": op.get("specular", True), "env": op.get("env", True), "transmit": op.get("transmit", True)})
    return cfg


def _emit(s, role, suffix, pieces, extra, out):
    if pieces: out.append({"role": role, "suffix": suffix, "pieces": pieces, "meta": dict(extra or {})})


def _tones(st, s):
    tn = LT.tones(st, s); base = tn["base"]
    r = pen.ramp(base)
    for k in ("shadow", "deep", "light", "highlight", "rim"):
        if not tn.get(k): tn[k] = r[k]
    return tn


def _field_marks(field, s, treat, color, amax, cfg, seed, cel_level=0.5, soft_bands=None, simplify=0.12):
    """one scalar 0..1 field as pieces; the treatment decides the edge. cel = one hard contour (an empty contour does not fall back to a smear)"""
    if amax < 0.01 or field.max() < 0.04: return []
    if treat == "cel":
        return LT.hard_pieces(np.clip(ndi.gaussian_filter(field.astype(np.float32), 0.7) / max(cel_level, 1e-6) * 0.5, 0, 1), s["grid"], s["clip"], color, min(1.0, amax), simplify=simplify, min_share=0.002)
    f = ndi.gaussian_filter(field.astype(np.float32), 1.3)
    n = soft_bands or LT.n_bands(s["hex"] or "#808080", color, amax)
    if treat == "painterly":
        f = np.clip(f + LT.noise(f.shape, 1.8, seed) * 0.14 * (f > 0.02) * (f < 0.98), 0, 1); n = min(n, 5)
    return LT.field_pieces(f, s["grid"], s["clip"], color, amax, n, simplify=max(simplify, 0.08))


def material_surface(st, s, surfaces, rig, cfg, pid):
    """-> [item specs]: the marks of one surface's material"""
    name, mat = s["matname"], s["mat"]; treat = s["treat"]; simp = s["simp"]; out = []
    keys = [g for g in rig if g["role"] in LT.KEYLIKE and g["type"] != "environment"]; tn = _tones(st, s); base = tn["base"]; M = s["mask"]
    is_metal = mat.get("metal")
    T = B = None
    if mat.get("aniso") or s.get("flow") is not None: T, B = tangent_frame(st, s, mat)
    shift = None
    if mat.get("shift") and T is not None:
        a = across_coord(s, T, B); shift = noise1d(st, s, a, float(s.get("strand_width") or 3.0), f"{pid}{s['id']}shift") * mat["shift"]
    light_col = st.color(keys[0]["color"]) if keys and keys[0].get("color") else "#fffdf6"
    # ---- environment reflection (metal, glass, ceramic, water): planes and bands
    R = reflect(s)
    env_k = float(mat.get("env") or 0)
    thin_part = s["hmax"] * st.ppu < 5.0    # too thin to show a horizon: a chain link is a highlight on a colour (estimated)
    if cfg["env"] and env_k > 0 and keys and not (thin_part and is_metal):
        key = keys[0]; kl = key["dir"] if key["type"] == "directional" else (np.asarray(key["pos"]) - [s["X"][M].mean(), s["Y"][M].mean(), s["Z"][M].mean()]).tolist()
        dark, lightf = environment(s, R, kl)
        fres = 1.0
        if mat.get("fresnel"):     # dielectric: the reflection is weak facing you and strong at the edge
            fres = mat["fresnel"] * (0.04 + 0.96 * np.clip(1 - s["N"][..., 2], 0, 1) ** 2.6) + (1 - mat["fresnel"])
        if is_metal:
            con = ENV_CONTRAST.get(treat, 0.9)
            dk = tn["deep"]; lt = _lmix(tn["highlight"], light_col, 0.35)
            hrz = _field_marks(dark * fres, s, treat, dk, min(1.0, 0.95 * con), cfg, f"{pid}{s['id']}env_d", cel_level=0.42, simplify=0.1)
            _emit(s, "reflection", "env_dark", hrz, {"model": "environment", "kind": "dark"}, out)
            if simp < 2:
                # lit bands, unbroken along the form (weapon_parts: one streak, not many)
                _emit(s, "reflection", "env_light", _field_marks(lightf * fres, s, treat, lt, 0.92 * con, cfg, f"{pid}{s['id']}env_l", cel_level=0.72, simplify=0.1), {"model": "environment", "kind": "light"}, out)
        elif simp < 2 or mat["class"] in ("glass",):
            # a dielectric gets the environment as a thin bright reflection and the window
            fld = np.clip(lightf * (fres if np.ndim(fres) else fres) * (1.0 if mat["class"] != "ceramic" else 1.1), 0, 1)
            if fld.max() > 0.06:
                _emit(s, "reflection", "env_light", _field_marks(fld, s, treat, _lmix(tn["highlight"], light_col, 0.6), float(np.clip(env_k * 0.8, 0, 0.8)), cfg, f"{pid}{s['id']}env_l", cel_level=0.6, simplify=0.1), {"model": "environment", "kind": "fresnel"}, out)
    # ---- fold shading: a fold is a change of the normal, so it shades on the ridge's two sides (the difference of Lambert with and without folds); this is what makes cloth stop reading as a plate
    if s.get("fold_w") is not None and keys:
        g0 = keys[0]; v0, _ = LT.light_vector(g0, s); N0 = s.get("N_prefold"); d = np.sum(s["N"] * v0, -1) - np.sum(N0 * v0, -1)
        k = float(s.get("fold_contrast", 1.0))
        _emit(s, "fold", "fold_shade", _field_marks(np.clip(-d * 3.0, 0, 1).astype(np.float32) * M, s, treat, _darker(base, 0.72), float(np.clip(0.55 * k, 0, 0.8)), cfg, f"{pid}{s['id']}fs", cel_level=0.35, simplify=0.1), {"model": "folds"}, out)
        _emit(s, "fold", "fold_light", _field_marks(np.clip(d * 3.0, 0, 1).astype(np.float32) * M, s, treat, _lmix(base, tn["light"], 0.75), float(np.clip(0.4 * k, 0, 0.7)), cfg, f"{pid}{s['id']}fl", cel_level=0.4, simplify=0.1), {"model": "folds"}, out)
    # ---- specular highlights, one lobe per key
    if cfg["highlight"] and float(mat.get("spec") or 0) > 0 and keys:
        rough = float(s.get("roughness", mat["roughness"]))
        m2 = dict(mat, roughness=rough)
        hcol = (tn["highlight"] if is_metal else _lmix(tn.get("highlight") or "#ffffff", light_col, 0.55))
        spec = float(mat["spec"]) * (1 - 0.35 * rough)
        for i, g in enumerate(keys[:2 if simp == 0 else 1]):
            w = lobe(s, m2, g, T, B, shift) * M
            if float(w.max()) < SPEC_MIN: continue
            if rough < 0.4 or treat == "cel" or mat.get("aniso"): w = np.clip(w * 1.6, 0, 1).astype(np.float32)
            elif rough < 0.5: w = np.clip(w * 1.25, 0, 1).astype(np.float32)
            suffix = "specular" + ("" if i == 0 else f"_{g['id']}")
            cel_level = 0.5 if rough < 0.4 else 0.42
            k2 = float(mat.get("spec_k2", 1.0)) if st.engine_level >= 2 else 1.0     # level 2: see MATERIALS satin
            _emit(s, "specular", suffix, _field_marks(w, s, treat, hcol, min(1.0, spec) * k2 * g["intensity"], cfg, f"{pid}{s['id']}spec", cel_level=cel_level, simplify=0.08), {"guide": g["id"], "roughness": rough, "light": {g["id"]: g["sig"]}}, out)
    # ---- sheen: the fuzzy lit edge of cloth (velvet, matte weave); never on the shadow side
    if float(mat.get("sheen") or 0) > 0 and keys and (treat != "cel" or mat.get("sheen", 0) > 0.2):
        H, Lv = half_vec(keys[0], s)
        nv = np.clip(s["N"][..., 2], 0, 1); sh = (1 - nv) ** 2.2 * pen.smoothstep(-0.1, 0.3, np.sum(s["N"] * Lv, -1)) * M
        _emit(s, "sheen", "sheen", _field_marks(np.clip(sh * 1.4, 0, 1).astype(np.float32), s, treat, _lmix(tn["light"] or tn["highlight"], light_col, 0.4), float(mat["sheen"]), cfg, f"{pid}{s['id']}sheen", cel_level=0.5), {"model": "sheen"}, out)
    # ---- transmission and translucency
    if cfg["transmit"] and float(mat.get("transmit") or 0) > 0:
        t = float(s.get("transmit", mat["transmit"]))
        strength = float(mat.get("ior", 1.0) - 1.0) * 0.9   # estimated: offset grows with the height of the lens
        ps = []; beh = behind_pieces(st, s)
        for g, c, o, iid in beh:
            gc = LT.clip_to(g, s["clip"])
            if gc.is_empty: continue
            w = warp(gc, s, strength) if strength > 0 else gc
            w = LT.clip_to(w, s["clip"])
            if w.is_empty or w.area < 0.04: continue
            ps.append((w, c, min(1.0, o * t)))
        if ps: _emit(s, "transmission", "behind", ps, {"model": "refraction", "strength": strength, "behind": sorted({iid for *_, iid in beh})[:40]}, out)
        if mat["class"] in ("glass", "water"):
            rim = np.clip(1 - s["N"][..., 2], 0, 1) ** 1.8 * M        # the walls of a vessel: thicker glass near the edge reads darker (estimated)
            _emit(s, "transmission", "body_edge", _field_marks(np.clip(rim, 0, 1).astype(np.float32), s, treat, tn["deep"], 0.55 if mat["class"] == "glass" else 0.3, cfg, f"{pid}{s['id']}body", cel_level=0.4, simplify=0.12), {"model": "fresnel"}, out)
    if float(mat.get("translucent") or 0) > 0 and keys and not s.get("plane"):
        thin = max(1e-6, LT.THIN_FRACTION * max(st.w, st.h))
        back = sum(float(g["intensity"]) * np.clip(-(np.asarray(g["dir"]) if g["type"] == "directional" else np.array([0.0, 0.0, -1.0]))[2], 0, 1) for g in keys + [g for g in rig if g["role"] in ("rim", "fill")] if g["type"] != "environment")
        if back > 0.02 and s["hmax"] < thin * 2.5 * max(1.0, float(mat["translucent"]) * 1.6):
            tr = np.exp(-(s["H"] * 2) / thin) * np.clip(back, 0, 1) * M
            warm = LT.warm_of(st, s) if name == "skin" else tn.get("light") or base
            if tr.max() > 0.06: _emit(s, "translucency", "transmit", _field_marks(tr.astype(np.float32), s, treat, warm, 0.7 * float(mat["translucent"]), cfg, f"{pid}{s['id']}tr", cel_level=0.5), {"model": "translucency", "light": {g["id"]: g["sig"] for g in keys}}, out)
    # ---- reflections of neighbours, cut by the receiving geometry
    if cfg["reflect"] and (s.get("reflects") is not None or env_k >= 0.3):
        rough = float(s.get("roughness", mat["roughness"]))
        for c in reflectors_for(st, s, surfaces, cfg):
            build_extra(st, c, cfg)
            F = reflection_field(st, s, c, R, rough)
            if float(F.max()) < 0.06: continue
            if s.get("plane"):   # a floor or a pool: the sheen follows how polished it is (water and metal strongly; waxed wood a little)
                ampl = float(np.clip((env_k or 0.0) * (0.45 if mat.get("fresnel") else 0.8) + (1 - rough) * 0.42, 0, 0.8))
            else: ampl = float(np.clip(env_k * 0.3, 0, 0.4))
            if mat["class"] == "water" and treat != "cel":
                F = np.clip(F * (0.7 + 0.5 * LT.noise(F.shape, 1.6, f"{pid}{s['id']}{c['id']}")), 0, 1).astype(np.float32)   # ripples break it (NOTES_inking_effects_horror wet)
            col = c["hex"] or base
            if mat.get("fresnel") is None and s.get("mat") and is_metal: col = _lmix(c["hex"] or base, tn["base"], 0.35)
            _emit(s, "reflection", f"mirror_{c['id']}", _field_marks(F, s, treat, col, ampl, cfg, f"{pid}{s['id']}{c['id']}m", cel_level=0.45, soft_bands=8, simplify=0.15), {"model": "mirror", "caster": c["id"], "casters": [c["id"]], "receiver": s["id"]}, out)
    # ---- strands: hair is many thin locks, and their edges are drawn only where the eye is close (artdirection: by lock group, not by strand)
    if cfg["texture"] and mat.get("strands") and simp == 0 and T is not None:
        wstrand = float(s.get("strand_width") or 3.0)
        if wstrand * st.ppu >= 2.5:
            cf = np.clip(noise1d(st, s, across_coord(s, T, B), wstrand, f"{pid}{s['id']}strand") * 2 - 0.25, 0, 1).astype(np.float32) * M
            g_ = LT.clip_to(fast_iso(ndi.gaussian_filter(cf, 0.5), 0.4, s["grid"]), s["clip"])
            if not g_.is_empty: _emit(s, "texture", "strands", [(g_, _darker(base, 0.72), float(mat["strands"]))], {"model": "strand", "kind": "strand"}, out)
    # ---- texture
    if cfg["texture"] and mat.get("texture") and simp < 2:
        dark = _darker(base, 0.66); light = _lmix(base, tn["light"], 0.7)
        for k, f, lvl, op_, is_dark in texture_fields(st, s, mat, cfg, pid):
            amax = float(op_) * (0.7 if simp == 1 else 1.0) * float(s.get("texture_strength", 1.0))
            cf = np.clip((f - lvl) / max(1 - lvl, 1e-3), 0, 1).astype(np.float32) * M
            col = dark if is_dark else light; ps = []
            for lv, frac in ((0.5, 1.0),) if (treat == "cel" or simp >= 1) else ((0.34, 0.45), (0.62, 1.0)):
                g_ = fast_iso(cf if treat == "cel" else ndi.gaussian_filter(cf, 0.5), lv, s["grid"])
                g_ = LT.clip_to(g_, s["clip"])
                if not g_.is_empty and g_.area > 0.2: ps.append((g_, col, round(min(1.0, amax) * frac, 4)))
            if ps: _emit(s, "texture", f"tex_{k}", ps, {"model": "texture", "kind": k, "scale": float(np.median(world_uv(st, s, None)[2][M])), "world_feature": mat["texture"][1]}, out)
    return out


def build_extra(st, s, cfg):
    """the fields light.build_fields makes, plus the material's own: bevel planes and fold ridges (the caster may not have a material of its own)"""
    LT.build_fields(st, s, cfg)
    if s.get("form_done"): return
    s["form_done"] = True
    if s.get("form") == "bevel": bevel(st, s)
    if s.get("folds"): apply_folds(st, s, cfg)


def paint_order_z(st, surfaces, cfg):
    """light.collect gives surfaces named by `items` one z each, so two overlapping items look like the same depth. Paint order breaks the tie; a stated z or stand_on stays as it is"""
    pos = {it["id"]: (li, j) for li, L in enumerate(st.layers) for j, it in enumerate(raw_items(L))}
    free = sorted((s for s in surfaces if s["z_set"] is None and not s.get("stand_on")), key=lambda s: pos.get(s["id"], (0, 0)))
    for k, s in enumerate(free): s["z"] = s["z"] + k / max(len(free), 1) * cfg["depth_step"] * 0.6
    for s in surfaces: s["zmin"] = s["z"]


def run_pass(st, op):
    """-> [(surface, items)]. Sums only; the handler places items."""
    cfg = config(st, op)
    surfaces = LT.collect(st, op, cfg)
    if op.get("items"): paint_order_z(st, surfaces, cfg)
    if not surfaces: raise BadOp("material_pass found no surface", "check source/entity/items, or lower min_area")
    over = op.get("surfaces") or {}
    for s in surfaces:
        o = {**over.get(s.get("eid") or "", {}), **over.get(s["it"].get("name") or "", {}), **over.get(s["id"], {})}
        s.update({k: v for k, v in o.items() if k in ("folds", "flow", "reflects", "real_size", "grain_angle", "roughness", "transmit", "texture_scale", "texture_strength", "fold_depth", "fold_width", "bevel", "simplify", "strand_width")})
        if st.engine_level >= 2 and "folds" not in o:      # level 2: a garment's real fold lines shape its highlight without being named
            import garment as GMT
            fl = GMT.fold_items_for(st, s["it"])
            if fl: s["folds"] = fl
        name, m = resolve(o.get("material") or s.get("material") or None)
        s.update(matname=name, mat=m, treat=treatment_of(cfg, s)); s["simp"] = simp_of(cfg, s, s["treat"])
        if m is not None:
            s["material"] = name
    rig = LT.rig_of(st, op.get("lights"))
    pid = op["id"]; results = []
    for s in surfaces: build_extra(st, s, cfg)
    for s in surfaces:
        if s["mat"] is None: results.append((s, [])); continue
        lit = [g for g in rig if LT.affects(g, s)]
        results.append((s, material_surface(st, s, surfaces, lit, cfg, pid)))
    return cfg, rig, surfaces, results
