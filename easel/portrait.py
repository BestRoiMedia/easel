"""portrait: a reusable head-and-shoulders recipe built on a small model of NAMED FORMS.

The head is a lofted surface (authored cross-section profiles: front-view half width, profile depth, back of skull)
that rotates in 3D, so the jaw, hairline, eyelids and iris all come from one object at every head angle. Features are
curves authored in head coordinates and laid onto the surface. The body is a second loft (torso rings + arm tubes +
neck); the garment is DEFINED from it (a neckline curve on the torso surface plus an ease), so moving the neckline
moves the dress, the trim and the fabric shading together. Hair is a set of 3D locks (root on the scalp, centreline on
a drape shell around the skull, width across the flow), so parting and highlights follow the surfaces.

Output is plain easel `layer` / `palette` / `shape` / `stroke` items, one id per named part (`<name>_face`, `<name>_iris_l`,
`<name>_lock_fringe3`...), every one editable by `edit {target: id, set: ...}`. Shadows are intersected with their owner
({"type": "intersection", "of": [SHADE, {"type": "ref", "id": OWNER}]}), so they cannot escape it."""
import copy, math
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from shapely import affinity
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.ops import unary_union

OP_DOC = r"""
PORTRAIT (portrait.py: one op, a form-based head-and-shoulders recipe; the head, body, garment and hair are models, not stamps)
 portrait {"name": "vesna", "at": [cx, cy] (head centre), "h": HEAD_H (crown to chin, canvas units), "yaw": deg (+ turns the face to the viewer's right), "pitch": deg (+ nods down),
           "roll": deg (+ = clockwise), "body_yaw": deg (default 0.35*yaw), "shoulder_tilt": deg, "neck_len": 0.42, "neck_lean": [x, y] (heads),
           "palette": {names of portrait.PALETTE: skin, skin_shade, skin_deep, skin_line, blush, lip, lip_dark, lip_lit, white, white_shade, iris, iris_deep, iris_lit, iris_rim,
                       hair, hair_dk, hair_deep, hair_mid, hair_lit, brow, dress, dress_lit, dress_deep, dress_shine, gold, gold_lit, ink},
           "expression": {"smile": 0..1, "open": ~1, "gaze": [x, y] head-space, "brow": -1..1}, "look_at_viewer": 0.55, "eye_tilt": 6,
           "landmarks": {eye_y, eye_x, eye_a, brow_y, nose_y, mouth_y, mouth_w},
           "hair": {"part": lon deg, "tuck": "near"|"far"|"none", "tuck_side": -1|1 (fixes the swept side to the head), "volume": 1.0},
           "garment": {"neckline": y, "dip": y, "side": y, "ease": heads, "trim": true} (heads below the sternal notch, on the torso surface),
           "arm_out_near", "arm_out_far", "arm_bow", "layer_prefix"}
           Hair, skin and dress shading are read from the forms (N.L on the head/torso meshes, cel shadows of the arms and neck). Items are named {name}_{part} (face, iris_l,
           lock_fr_a, dress, dress_trim, arm_near...) and edit by id; shades clip to owners. Each item announces its entity ({name}.face, .hair.fringe, .arm_near, .dress) and role (base, shade, cast, highlight, line). check adds PORTRAIT_TORSO_EXPOSED, _NECKLINE_STERNUM, _SHADE_ESCAPE, _ARM_WIDTH,
           _BROW_HIDDEN, _IRIS_OUTSIDE, _STRAND_ACROSS, _NECK_WIDTH.
"""

# =========================================================================================== defaults
PALETTE = {
    "ink": "#2c1a2b", "skin": "#fbe2d0", "skin_lit": "#fff3e4", "skin_shade": "#eab7a6", "skin_deep": "#cf8f83", "skin_line": "#a05a58",
    "blush": "#ee8f8f", "lip": "#c9506b", "lip_dark": "#8e2f4a", "lip_lit": "#f5a9b4",
    "white": "#fdf9f4", "white_shade": "#dcdbe6", "iris": "#2c9a78", "iris_deep": "#0f4d40", "iris_lit": "#9befc6", "iris_rim": "#0a3f39",
    "hair": "#7e2552", "hair_dk": "#661d49", "hair_deep": "#4c153c", "hair_mid": "#a03a6e", "hair_lit": "#cd6b92", "hair_shine": "#f4b6c9", "brow": "#5c1f43",
    "dress": "#232042", "dress_lit": "#3f3a6b", "dress_deep": "#14112b", "dress_shine": "#8d86c0", "gold": "#d9a84a", "gold_lit": "#ffe6a3",
    "bg": "#d9d1cf",
}
EXPRESSION = {"smile": 0.45, "open": 1.0, "gaze": [0.0, 0.0], "brow": 0.0, "lid": 0.0}
GARMENT = {"neckline": 0.52, "dip": 0.66, "ease": 0.012, "side": 0.5, "trim": True}
HAIR = {"tuck": "near", "volume": 1.0, "length": 1.0, "part": -18.0}
LIGHT = np.array([-0.55, -0.62, 0.56])
LIGHT = LIGHT / np.linalg.norm(LIGHT)


def iso_region(field, S2, wrap=True, grow=0.6, sigma=1.6):
    """the screen polygon of {field > 0} on a mesh grid. field: rows = stacked rings, columns = around the ring (periodic)"""
    from skimage.measure import find_contours
    from scipy.ndimage import map_coordinates
    pad = 4
    if wrap:
        F = np.concatenate([field[:, -pad:], field, field[:, :pad]], axis=1); SX = np.concatenate([S2[:, -pad:, 0], S2[:, :, 0], S2[:, :pad, 0]], axis=1)
        SY = np.concatenate([S2[:, -pad:, 1], S2[:, :, 1], S2[:, :pad, 1]], axis=1)
    else: F, SX, SY = field, S2[..., 0], S2[..., 1]
    F = np.pad(F, 1, mode="constant", constant_values=-9.0); SX = np.pad(SX, 1, mode="edge"); SY = np.pad(SY, 1, mode="edge")
    out = []; holes = []
    for c in find_contours(F, 0.0):
        if len(c) < 8: continue
        xy = np.c_[map_coordinates(SX, c.T, order=1), map_coordinates(SY, c.T, order=1)]
        if not (np.abs(c[0] - c[-1]).max() < 1e-6): xy = np.vstack([xy, xy[0]])
        xy = smooth_ring(xy[:-1], sigma, max(16, int(LineString(xy).length / 1.0)))
        pg = Polygon(xy).buffer(0)
        if pg.is_empty or pg.area < 3: continue
        # hole or island? sample the field just inside
        ip = c[len(c) // 2]; cc = c.mean(0) + (ip - c.mean(0)) * .96; ri, ci = int(round(cc[0])), int(round(cc[1]))
        val = F[np.clip(ri, 0, F.shape[0] - 1), np.clip(ci, 0, F.shape[1] - 1)]
        (out if val > 0 else holes).append(pg)
    g = unary_union(out) if out else Polygon()
    return g.difference(unary_union(holes)).buffer(grow) if holes else g.buffer(grow)


def R3(yaw, pitch, roll):
    a, b, c = math.radians(yaw), math.radians(pitch), math.radians(roll)
    Ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(b), math.sin(b)], [0, -math.sin(b), math.cos(b)]])
    Rz = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    return Rz @ Rx @ Ry


# =========================================================================================== curves and polygons
def cr(P, n=24, closed=False):
    """centripetal-ish Catmull-Rom through the points: a curve an inker would draw through them"""
    P = np.asarray(P, float)
    if len(P) < 3: return P
    if closed: Q = np.vstack([P[-1], P, P[0], P[1]])
    else: Q = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    out = []
    for i in range(len(Q) - 3):
        p0, p1, p2, p3 = Q[i], Q[i + 1], Q[i + 2], Q[i + 3]
        for t in np.linspace(0, 1, n, endpoint=False):
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out = np.array(out)
    if not closed: out = np.vstack([out, P[-1]])
    return out


def resample(P, n):
    P = np.asarray(P, float); d = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    t = np.linspace(0, d[-1], n)
    return np.c_[np.interp(t, d, P[:, 0]), np.interp(t, d, P[:, 1])]


def smooth_ring(xy, sigma=2.0, n=None):
    xy = np.asarray(xy, float)
    if n: xy = resample(xy, n)
    return np.c_[gaussian_filter1d(xy[:, 0], sigma, mode="wrap"), gaussian_filter1d(xy[:, 1], sigma, mode="wrap")]


def polys(g):
    if g is None or g.is_empty: return []
    if g.geom_type == "Polygon": return [g]
    if hasattr(g, "geoms"): return [p for x in g.geoms for p in polys(x)]
    return []


def smooth_geom(g, sigma=1.5, step=1.2, min_area=2.0):
    out = []
    for p in polys(g):
        if p.area < min_area: continue
        ring = np.array(p.exterior.coords)[:-1]; n = max(16, int(p.exterior.length / step))
        q = Polygon(smooth_ring(ring, sigma, n)).buffer(0)
        holes = []
        for r in p.interiors:
            hp = Polygon(r)
            if hp.area > min_area * 3:
                holes.append(Polygon(smooth_ring(np.array(r.coords)[:-1], sigma, max(12, int(r.length / step)))).buffer(0))
        if holes: q = q.difference(unary_union(holes))
        out.append(q)
    return unary_union(out) if out else Polygon()


def geom_shape(g, r=2):
    """shapely geometry -> pen SHAPE spec (poly / union / difference)"""
    def ring(c): return [[round(float(x), r), round(float(y), r)] for x, y in list(c)[:-1]]
    def one(p):
        s = {"type": "poly", "points": ring(p.exterior.coords)}
        if len(p.interiors): s = {"type": "difference", "of": [s] + [{"type": "poly", "points": ring(i.coords)} for i in p.interiors]}
        return s
    ps = polys(g)
    if not ps: return None
    return one(ps[0]) if len(ps) == 1 else {"type": "union", "of": [one(p) for p in ps]}


def clip_shape(g, owner, r=2):
    return {"type": "intersection", "of": [geom_shape(g, r), {"type": "ref", "id": owner}]}


def shadow_of(owner, d, L=LIGHT):
    """the part of OWNER not covered by OWNER shifted toward the light (a cel shadow that follows the form)"""
    return owner.difference(affinity.translate(owner, L[0] * d * 1.5, L[1] * d * 1.5))


# =========================================================================================== head model
class Head:
    """lofted head: front half-width w(y), front depth f(y), back depth b(y); y runs crown (-0.5) -> chin (+0.5), head unit = crown-chin height"""
    Yk = [-.5, -.47, -.42, -.32, -.2, -.08, .03, .13, .21, .29, .36, .42, .47, .5]
    Wk = [0.0, .135, .232, .314, .345, .352, .345, .326, .3, .262, .212, .153, .084, .012]
    Fk = [0.0, .12, .205, .285, .318, .322, .3, .278, .262, .246, .226, .204, .165, .02]
    Bk = [0.0, .14, .262, .395, .44, .43, .37, .29, .205, .12, .055, .03, .018, .0]

    def __init__(s, spec):
        s.spec = spec; s.H = float(spec["h"]); s.at = np.array(spec["at"], float)
        s.yaw, s.pitch, s.roll = [float(spec.get(k, 0.0)) for k in ("yaw", "pitch", "roll")]
        s.R = R3(s.yaw, s.pitch, s.roll)
        s.w = PchipInterpolator(s.Yk, s.Wk); s.f = PchipInterpolator(s.Yk, s.Fk); s.b = PchipInterpolator(s.Yk, s.Bk)
        s._mesh = None; s._sil = None
        s.Ninf = None

    # ---- surface
    def nose(s, x, y):
        """nose ridge bump (head units): only the ridge, so the far profile reads and the near cheek stays clean"""
        y = np.asarray(y, float)
        rise = np.interp(y, [.0, .08, .205, .232, .248], [0, .005, .046, .05, 0])
        return rise * np.exp(-(np.asarray(x, float) / np.interp(y, [.0, .22], [.018, .034])) ** 2)

    def lips(s, x, y):
        return np.interp(y, [.27, .308, .335, .375], [0, .011, .009, 0]) * np.exp(-(np.asarray(x, float) / .075) ** 2)

    def fz(s, x, y):
        wv = np.maximum(s.w(y), 1e-3)
        return s.f(y) * np.sqrt(np.clip(1 - (x / wv) ** 2, 0, 1)) + s.nose(x, y) + s.lips(x, y)

    def sp(s, x, y, dz=0.0): return np.array([x, y, s.fz(x, y) + dz])

    def mesh(s, bumps=True):
        key = "_mesh" if bumps else "_mesh_nb"
        if getattr(s, key, None) is not None: return getattr(s, key)
        ys = np.r_[np.linspace(-.4995, -.40, 16)[:-1], np.linspace(-.40, .4995, 110)]
        th = np.linspace(-np.pi, np.pi, 180, endpoint=False)
        V = np.zeros((len(ys), len(th), 3))
        for j, y in enumerate(ys):
            w, f, b = float(s.w(y)), float(s.f(y)), float(s.b(y))
            sn, cs = np.sin(th), np.cos(th)
            x = w * sn; z = np.where(cs > 0, f * cs, b * cs)
            if bumps: z = z + (cs > 0) * (s.nose(x, np.full_like(x, y)) + s.lips(x, np.full_like(x, y)))
            V[j, :, 0] = x; V[j, :, 1] = y; V[j, :, 2] = z
        P = V @ s.R.T
        n = np.cross(np.roll(P, -1, axis=1) - P, np.vstack([np.diff(P, axis=0), (P[-1:] - P[-2:-1])]))
        n = n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9)
        setattr(s, key, (ys, th, V, P, n))
        return getattr(s, key)

    def scr(s, p):
        p = np.asarray(p, float); q = p @ s.R.T
        return s.at + s.H * q[..., :2] if p.ndim == 1 else s.at + s.H * q[..., :2]

    # ---- union of visible surface quads (a mask on the mesh) as a screen polygon
    def region(s, mask, grow=0.6):
        ys, th, V, P, n = s.mesh()
        S2 = s.at + s.H * P[..., :2]
        jn, kn = mask.shape; quads = []
        for j in range(jn - 1):
            for k in range(kn):
                k2 = (k + 1) % kn
                if mask[j, k] and mask[j + 1, k] and mask[j, k2] and mask[j + 1, k2]:
                    quads.append(Polygon([S2[j, k], S2[j, k2], S2[j + 1, k2], S2[j + 1, k]]).buffer(grow))
        return unary_union(quads) if quads else Polygon()

    def facing(s):
        ys, th, V, P, n = s.mesh()
        return n[..., 2] > -0.02

    def silhouette(s):
        if s._sil is not None: return s._sil
        ys, th, V, P, n = s.mesh()
        g = s.region(s.facing(), grow=0.9)
        s._sil = smooth_geom(g, 2.2)
        return s._sil

    def field_screen(s, bumps=False):
        ys, th, V, P, n = s.mesh(bumps)
        return s.at + s.H * P[..., :2], n, V

    def shade_region(s, thr, L=None, bumps=False):
        S2, n, V = s.field_screen(bumps); L = LIGHT if L is None else L
        d = n[..., 0] * L[0] + n[..., 1] * L[1] + n[..., 2] * L[2]
        return iso_region(np.minimum(thr - d, n[..., 2] + .02), S2)


# =========================================================================================== body model
class Body:
    """torso loft: half width, front and back depth by y (head units below the sternal notch); arms as tapered tubes"""
    Yk = [-.14, -.08, -.02, .05, .16, .32, .52, .78, 1.05, 1.32, 1.6]
    Wk = [.1, .18, .3, .445, .498, .44, .41, .385, .35, .325, .34]
    Fk = [.12, .15, .18, .23, .26, .3, .36, .4, .31, .27, .3]
    Bk = [.14, .17, .2, .24, .27, .28, .28, .25, .22, .21, .24]

    def __init__(s, spec, notch):
        s.spec = spec; s.H = float(spec["h"]); s.notch = np.array(notch, float)
        s.yaw = float(spec.get("body_yaw", 0.35 * float(spec.get("yaw", 0.0))))
        s.roll = float(spec.get("shoulder_tilt", -1.2))
        s.R = R3(s.yaw, 0, s.roll)
        s.w = PchipInterpolator(s.Yk, s.Wk); s.f = PchipInterpolator(s.Yk, s.Fk); s.b = PchipInterpolator(s.Yk, s.Bk)

    def bust(s, x, y):
        if getattr(s, "no_bust", False): return 0.0 * x
        return .055 * np.exp(-(((np.abs(x) - .2) / .17) ** 2) - ((y - .7) / .2) ** 2)

    def ring(s, th, y):
        w, f, b = float(s.w(y)), float(s.f(y)), float(s.b(y))
        cs = math.cos(th); x = w * math.sin(th); z = (f if cs > 0 else b) * cs
        if cs > 0: z += float(s.bust(x, y))
        return np.array([x, y, z])

    def front(s, x, y, dz=0.0):
        w, f = float(s.w(y)), float(s.f(y))
        return np.array([x, y, f * math.sqrt(max(0, 1 - (x / w) ** 2)) + float(s.bust(x, y)) + dz])

    def scr(s, p):
        p = np.asarray(p, float); q = (p - np.array([0, 0, -.24])) @ s.R.T + np.array([0, 0, -.24])
        return s.notch + s.H * q[..., :2]

    def mesh(s):
        if getattr(s, "_m", None) is not None: return s._m
        ys = np.linspace(s.Yk[0], s.Yk[-1], 90); th = np.linspace(-np.pi, np.pi, 110, endpoint=False)
        V = np.array([[s.ring(t, y) for t in th] for y in ys])
        P = (V - np.array([0, 0, -.24])) @ s.R.T + np.array([0, 0, -.24])
        n = np.cross(np.roll(P, -1, axis=1) - P, np.vstack([np.diff(P, axis=0), (P[-1:] - P[-2:-1])]))
        n = n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9)
        s._m = (ys, th, V, P, n)
        return s._m

    def region(s, mask, grow=0.8):
        ys, th, V, P, n = s.mesh()
        S2 = s.notch + s.H * P[..., :2]
        quads = []
        for j in range(len(ys) - 1):
            for k in range(len(th)):
                k2 = (k + 1) % len(th)
                if mask[j, k] and mask[j + 1, k] and mask[j, k2] and mask[j + 1, k2]:
                    quads.append(Polygon([S2[j, k], S2[j, k2], S2[j + 1, k2], S2[j + 1, k]]).buffer(grow))
        return unary_union(quads) if quads else Polygon()

    def silhouette(s):
        ys, th, V, P, n = s.mesh()
        g = s.region(n[..., 2] > -.02, grow=.9)
        return smooth_geom(g, 2.0)

    def iso(s, field):
        ys, th, V, P, n = s.mesh()
        return iso_region(field, s.notch + s.H * P[..., :2])


# =========================================================================================== paint
class Painter:
    def __init__(s, spec):
        s.spec = spec; s.name = spec["name"]; s.ops = []; s.meta = {"parts": {}}
        s.pal = dict(PALETTE, **spec.get("palette", {}))
        s.px = spec.get("layer_prefix", "")
        s.layer = None
        s.cmap = None     # head2 only: palette name -> this character's namespaced palette entry

    def id(s, part): return f"{s.name}_{part}"

    def op(s, t, **k): s.ops.append(dict(op=t, **k))

    def use(s, n):
        s.layer = s.px + n; s.op("layer", name=s.layer, kind="vector")

    def c(s, col): return s.cmap.get(col, col) if s.cmap else col

    def S(s, part, shape, color, line=None, w=1.0, o=1.0, clip=None, role=None):
        color, line = s.c(color), (s.c(line) if line else line)
        if shape is None or (not isinstance(shape, dict) and shape.is_empty): return None
        if not isinstance(shape, dict):
            if clip is not None: shape = clip_shape(shape, clip)
            else: shape = geom_shape(shape)
        if shape is None: return None
        iid = s.id(part)
        k = dict(layer=s.layer, id=iid, shape=shape, fill=color, line=w if line else None, line_color=line or "ink", opacity=o)
        if role: k["tag"] = role
        s.op("shape", **k)
        return iid

    def K(s, part, pts, color, w=1.0, taper=(.1, .18), o=1.0):
        color = s.c(color)
        P = np.asarray(pts, float)
        if len(P) < 2: return None
        iid = s.id(part)
        s.op("stroke", layer=s.layer, id=iid, gesture={"g": "points", "points": np.round(P, 2).tolist(), "smooth": False, "tremor": 0, "pressure": "even", "speed": "even"},
             color=color, weight=float(w), taper=list(taper), opacity=o)
        return iid

    def soft(s, part, g, color, owner, o=.55, rings=7, step=1.5):
        """a shadow with a softened edge: a core plus a few faint growing offsets; every piece clipped to the owner"""
        if g.is_empty: return
        for i in range(rings):
            s.S(f"{part}_soft{i}", g.buffer(step * (rings - i)), color, clip=owner, o=o / (rings + 1) * 1.4)
        s.S(part, g, color, clip=owner, o=o)


def eye_curves(a, open_):
    """authored almond in eye-local units (u: + toward the outer corner; v: down), multiples of a"""
    up = np.array([[-1.0, .3], [-.72, -.06], [-.32, -.42], [.14, -.56], [.58, -.46], [.92, -.14], [1.08, .12]])
    lo = np.array([[1.08, .12], [.74, .36], [.25, .5], [-.28, .52], [-.72, .44], [-1.0, .3]])
    up = up * [a, a * open_]; lo = lo * [a, a * .9]
    return cr(up, 14), cr(lo, 14)


class Shell(Head):
    """the hair surface: skull rings grown by a volume allowance (more at the crown than at the temples)"""
    def __init__(s, spec, vol=1.0):
        t = spec.get("hair_lift", {})
        s.Yk = list(Head.Yk); s.Yk[0] = -.5
        dw = [.0, .03, .036, .04, .036, .03, .027, .025, .024, .022, .02, .02, .02, .02]
        df = [.0, .03, .034, .036, .03, .022, .018, .016, .015, .015, .015, .015, .015, .015]
        db = [.0, .03, .04, .045, .045, .04, .035, .03, .03, .03, .03, .03, .03, .03]
        v = float(vol) * float(t.get("all", 1.0))
        s.Wk = [a + b * v for a, b in zip(Head.Wk, dw)]; s.Wk[0] = .0
        s.Fk = [a + b * v for a, b in zip(Head.Fk, df)]; s.Fk[0] = .0
        s.Bk = [a + b * v for a, b in zip(Head.Bk, db)]; s.Bk[0] = .0
        super().__init__(spec)

    def nose(s, x, y): return 0 * np.asarray(x, float)

    def lips(s, x, y): return 0 * np.asarray(x, float)

    def drape(s, lon, y, lift=0.0):
        """a point on the hair drape: the skull shell above the temple, a hanging cylinder below it"""
        yy = min(y, .04)
        w, f, b = float(s.w(yy)), float(s.f(yy)), float(s.b(yy))
        a = math.radians(lon); sn, cs = math.sin(a), math.cos(a)
        k = 1.0 if y <= .04 else 1.0 - 0.14 * min(1.0, (y - .04) / .6) * (cs < .1)
        return np.array([(w + lift) * sn * k, y, ((f if cs > 0 else b) + lift) * cs * k])


def ribbon(hs, ctrl, w0, tip=1.0, n=46, clamp=None, root=.3, wave=None):
    """a lock as a screen-space ribbon: the centreline comes from the drape (so it follows skull and hang), the width is on
    screen (a lock does not thin to nothing at the limb). ctrl = [(lon, y, lift)...]"""
    if clamp is not None:   # keep a front lock on the visible side of the head as it turns
        lo, hi = clamp[0] - hs.yaw, clamp[1] - hs.yaw
        ctrl = [(float(np.clip(c[0], lo, hi)), c[1], c[2]) for c in ctrl]
    C3 = cr(np.array([hs.drape(*c) for c in ctrl]), 18)
    cen = hs.scr(C3)
    if wave:   # gentle S along the hang, growing with distance from the head (head units); wave = (amp, wavelength, phase, curl)
        amp, lam, ph = wave[:3]; curl = wave[3] if len(wave) > 3 else 0.0
        yy = C3[:, 1]; g = np.clip((yy - .02) / .5, 0, 1)
        t_ = np.linspace(0, 1, len(cen))
        cen = cen + np.c_[hs.H * (amp * np.sin(2 * math.pi * yy / lam + ph) * g + curl * t_ ** 3), np.zeros(len(cen))]
    cen = resample(cen, n); t = np.linspace(0, 1, n)
    T = np.gradient(cen, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-9
    N2 = np.c_[-T[:, 1], T[:, 0]]
    prof = np.interp(t, [0, root * .4, root, .55, 1.0], [.04, .55, .96, 1.0, 0.0]) ** (1.0 / max(tip, .2))
    W = (w0 * hs.H * prof)[:, None] * .5
    return cen, cen + N2 * W, cen - N2 * W, C3


def ring_arc(g, ymin_line, min_pts=12):
    """the longest run of the polygon boundary below a y level (screen), ordered"""
    ps = polys(g)
    if not ps: return np.zeros((0, 2))
    c = np.array(max(ps, key=lambda p: p.area).exterior.coords)[:-1]
    keep = c[:, 1] > ymin_line
    if keep.all(): return c
    if not keep.any(): return np.zeros((0, 2))
    i0 = int(np.argmax(~keep)); c = np.roll(c, -i0, axis=0); keep = np.roll(keep, -i0)
    best = (0, 0); start = None
    for i, k in enumerate(np.r_[keep, False]):
        if k and start is None: start = i
        if not k and start is not None:
            if i - start > best[1] - best[0]: best = (start, i)
            start = None
    return c[best[0]:best[1]]


def build(spec):
    spec = copy.deepcopy(spec)
    P = Painter(spec); H = float(spec["h"]); name = spec["name"]
    hd = Head(spec); expr = dict(EXPRESSION, **spec.get("expression", {})); gar = dict(GARMENT, **spec.get("garment", {})); hspec = dict(HAIR, **spec.get("hair", {}))
    yaw = hd.yaw; near = -1 if yaw >= 0 else 1   # head x side that is toward the viewer
    far = -near
    LY = spec.get("landmarks", {})
    EYE_Y = LY.get("eye_y", .068); EX = LY.get("eye_x", .176); A = LY.get("eye_a", .086); BROW_Y = LY.get("brow_y", EYE_Y - .118); NOSE_Y = LY.get("nose_y", .228); MOUTH_Y = LY.get("mouth_y", .318)
    # ------------------------------------------------------------------ forms
    face_sil = hd.silhouette()
    atlas = hd.scr(np.array([0.0, .27, -.06]))
    notch = atlas + np.array([0.0, float(spec.get("neck_len", .42)) * H]) + np.array(spec.get("neck_lean", [0.0, 0.0])) * H
    bd = Body(spec, notch)
    forms = {"H": H, "at": spec["at"], "yaw": yaw, "pitch": hd.pitch, "roll": hd.roll, "body_yaw": bd.yaw, "notch": notch.tolist()}
    torso = bd.silhouette()
    def arm(side, swing=0.0, out=8.0):
        S = np.array([side * .448, .175, -.015]); a = math.radians(out)
        E = S + np.array([side * math.sin(a), math.cos(a), swing]) * 1.14
        Sc = bd.scr(S); Ec = bd.scr(E); d = Ec - Sc; ln = float(np.hypot(*d)); d = d / ln
        ts = [0, .05, .14, .3, .5, .72, .92, 1.0]
        outer = [.096, .104, .108, .098, .084, .074, .068, .066]
        inner = [.085, .086, .086, .084, .08, .076, .068, .064]
        tv = np.linspace(0, 1, 60); Co = np.interp(tv, ts, outer) * float(spec.get("arm_width", 1.0)); Ci = np.interp(tv, ts, inner) * float(spec.get("arm_width", 1.0))
        n = np.array([-d[1], d[0]]); sgn = 1 if n[0] * side > 0 else -1
        C = Sc + d[None] * tv[:, None] * ln + sgn * n[None] * (np.sin(np.pi * tv) * float(spec.get("arm_bow", .02)) * H)[:, None]
        o = C + sgn * n[None] * Co[:, None] * H; i = C - sgn * n[None] * Ci[:, None] * H
        g = Polygon(np.vstack([o, i[::-1]])).buffer(0).union(Point(*Sc).buffer(.084 * H * float(spec.get("arm_width", 1.0)), 32)).buffer(0)
        return smooth_geom(g, 2.5), C, o, i, Sc
    arm_near, ac_n, ao_n, ai_n, sc_n = arm(near, swing=.05, out=float(spec.get("arm_out_near", 5.5)))
    arm_far, ac_f, ao_f, ai_f, sc_f = arm(far, swing=-.05, out=float(spec.get("arm_out_far", 6.5)))
    ax = notch - atlas; axl = float(np.hypot(*ax)); ax = ax / axl; pr = np.array([-ax[1], ax[0]])
    def nside(sg):
        return cr(np.array([atlas + sg * pr * .138 * H, atlas + ax * axl * .55 + sg * pr * .13 * H, atlas + ax * axl * .86 + sg * pr * .15 * H, atlas + ax * axl * 1.06 + sg * pr * .24 * H]), 14)
    nl, nr = nside(-1), nside(1)
    neck_base = notch + np.array([0, .015 * H])
    neck = Polygon(np.vstack([nl, [(nl[-1] + neck_base) / 2 + ax * .012 * H, neck_base, (nr[-1] + neck_base) / 2 + ax * .012 * H], nr[::-1]])).buffer(0)
    body_all = unary_union([torso, arm_near, arm_far, neck])
    body_closed = body_all.buffer(.022 * H).buffer(-.022 * H)
    shoulder_fill = unary_union([g_.buffer(.7) for g_ in polys(body_closed.difference(body_all)) if g_.area > 3]).intersection(body_closed)
    forms["neck_w"] = float(2 * .13 * H); forms["shoulders"] = [sc_n.tolist(), sc_f.tolist()]
    # garment: a neckline curve on the torso surface; the dress is the torso (plus ease) below it
    sd = gar["side"]; top = gar["neckline"]; dip = gar["dip"]; ws = lambda y: float(bd.w(y))
    ks = [(-ws(sd) * .985, sd + .03), (-ws(sd) * .92, sd - .005), (-.30, top - .012), (-.2, top), (-.09, top + .35 * (dip - top)), (0.0, dip),
          (.09, top + .35 * (dip - top)), (.2, top), (.30, top - .012), (ws(sd) * .92, sd - .005), (ws(sd) * .985, sd + .03)]
    nl_body = cr(np.array(ks), 10)
    nl_scr = np.array([bd.scr(bd.front(float(x), float(y), dz=gar["ease"])) for x, y in nl_body])
    forms["neckline_scr"] = nl_scr.tolist(); forms["dip_scr"] = bd.scr(bd.front(0.0, dip, gar["ease"])).tolist(); forms["sternum_scr"] = bd.scr(bd.front(0.0, .5, gar["ease"])).tolist()
    forms["neckline_body"] = nl_body.tolist()
    lo = nl_scr[0] + np.array([-5 * H, 0]); ro = nl_scr[-1] + np.array([5 * H, 0]); yb = max(pt[1] for pt in polys(torso)[0].exterior.coords) + 400
    below = Polygon(np.vstack([nl_scr, [ro], [[ro[0], yb]], [[lo[0], yb]], [lo]])).buffer(0)
    dress = torso.buffer(gar["ease"] * H).intersection(below)
    # hair shell, cap, locks
    hs = Shell(spec, hspec["volume"])
    ys, th, Vh, Ph, Nh = hs.mesh(); lons = np.degrees(th)
    tucked = hspec["tuck"] != "none"
    near_h = int(hspec.get("tuck_side") or near) if hspec.get("tuck") != "far" else -near  # the head side whose hair is swept behind the ear
    ear_side = near_h
    def hline(lon):
        L_ = [-180, -135, -100, -86, -62, -36, -16, 0, 16, 36, 62, 86, 100, 135, 180]
        Y_ = [.34, .28, .1, .03, -.12, -.3, -.37, -.385, -.37, -.3, -.12, .03, .1, .28, .34]
        y = np.interp(lon, L_, Y_)
        if tucked:   # the tucked side lifts its hairline clear of the ear
            ytuck = np.interp(np.asarray(lon, float) * (near_h * -1), [-150, -120, -104, -90, -62, -30], [.3, .2, .03, -.09, -.17, -.26])
            y = np.where(np.asarray(lon, float) * near_h > 25, ytuck, y)
        return y
    capf = np.minimum(np.array([[float(hline(lons[k])) - ys[j] for k in range(len(lons))] for j in range(len(ys))]), Nh[..., 2] + .02)
    cap = smooth_geom(iso_region(capf, hs.at + hs.H * Ph[..., :2], sigma=1.2), 1.2)
    part = float(hspec["part"])
    # locks: (lon, y, lift) control points on the drape; width
    tuck_shift = 18 if tucked else 0
    FRINGE = [
        ("fr_a", [(part + 2, -.47, .0), (part + 22, -.4, .006), (part + 46, -.29, .006), (part + 62, -.14, .004), (part + 66, -.03, .003), (part + 68, .02, .004)], .12),
        ("fr_b", [(part, -.44, .004), (part + 24, -.36, .007), (part + 44, -.24, .006), (part + 56, -.13, .003), (part + 64, -.05, .002)], .1),
        ("fr_c", [(part - 1, -.4, .006), (part + 20, -.31, .007), (part + 38, -.2, .005), (part + 52, -.1, .002), (part + 60, -.02, .001)], .09),
        ("fr_d", [(part, -.37, .007), (part + 14, -.28, .006), (part + 28, -.19, .004), (part + 37, -.125, .002)], .075),
        ("fl_a", [(part - 2, -.46, .002), (part - 24, -.38, .006), (part - 44, -.25, .005), (part - 58, -.08, .003), (part - 62, .11, .002)], .115),
        ("fl_b", [(part - 1, -.41, .006), (part - 20, -.33, .006), (part - 36, -.21, .005), (part - 46, -.09, .002)], .08),
        ("fl_c", [(part - 3, -.38, .006), (part - 14, -.3, .006), (part - 26, -.2, .004), (part - 34, -.12, .002)], .07),
        ("fm_a", [(part + 2, -.35, .007), (part + 8, -.26, .006), (part + 10, -.18, .004), (part + 7, -.13, .002)], .042),
    ]
    far_lon = -near_h * 1.0
    SIDE = [
        ("side_f1", [(far_lon * 56, -.34, .015), (far_lon * 70, -.06, .02), (far_lon * 74, .2, .03), (far_lon * 66, .48, .05), (far_lon * 53, .74, .06)], .1),
        ("side_f2", [(far_lon * 64, -.28, .02), (far_lon * 80, .02, .03), (far_lon * 82, .3, .045), (far_lon * 72, .6, .07), (far_lon * 60, .88, .08)], .115),
        ("side_f3", [(far_lon * 72, -.22, .025), (far_lon * 88, .1, .035), (far_lon * 88, .42, .06), (far_lon * 78, .62, .08)], .1),
    ]
    TUCK = [
        ("tuck_a", [(near_h * 96, -.14, .004), (near_h * 112, -.06, .01), (near_h * 134, .14, .05), (near_h * 136, .52, .1), (near_h * 146, .86, .14), (near_h * 154, 1.05, .16)], .13),
        ("tuck_b", [(near_h * 108, -.12, .006), (near_h * 128, -.02, .018), (near_h * 146, .08, .05), (near_h * 150, .52, .11), (near_h * 156, .9, .15), (near_h * 162, 1.15, .17)], .15),
    ]
    BACK = [("b%d" % i, [(s_ * (lon_), .0, .03), (s_ * (lon_ + 10 + 4 * (i % 2)), .22, .09 + .01 * (i % 3)), (s_ * min(178, lon_ + 14 * (180 - lon_) / 88), .6, .13), (s_ * min(178, lon_ + 28 * (180 - lon_) / 88), 1.0, .16), (s_ * min(178, lon_ + 42 * (180 - lon_) / 88), yend, .16)], w_)
            for i, (s_, lon_, w_, yend) in enumerate([(1, 92, .13, .72), (-1, 92, .13, .74), (1, 112, .19, 1.1), (-1, 114, .2, 1.05), (1, 134, .22, 1.2), (-1, 134, .22, 1.22), (1, 158, .24, 1.3), (-1, 158, .24, 1.3), (1, 176, .24, 1.35)])]
    def mk(table, tip=1.3, clamp=None, wave=None):
        for idx, (nm, c, w) in enumerate(table):
            wv = None if wave is None else (wave[0], wave[1], wave[2] + idx * 1.7, wave[3] * (1 if c[-1][0] > 0 else -1))
            cen, a, b, C3 = ribbon(hs, c, w, tip=tip, clamp=clamp, wave=wv)
            locks[nm] = {"cen": cen, "a": a, "b": b, "c3": C3, "poly": smooth_geom(Polygon(np.vstack([a, b[::-1]])).buffer(0), .9)}
    locks = {}
    mk(FRINGE, clamp=(-86, 86)); mk(SIDE, clamp=(-93, 93), wave=(.028, .95, .4, .02)); mk(BACK, 1.2, wave=(.035, 1.05, 2.0, .02)); mk(TUCK, 1.2, wave=(.03, 1.0, 1.0, -.05))
    # ---- paint: palette and back hair
    P.op("palette", colors=P.pal)
    h2 = spec.get("head2")      # phase 13: the head, hair and neck come from the construction instead; absent means this legacy path, byte for byte
    backmass = unary_union([locks[n]["poly"] for n, _, _ in BACK + TUCK]).union(hs.silhouette()) if not h2 else None
    if not h2: P.use("hair_back")
    if not h2: backmass = backmass.buffer(.05 * H).buffer(-.05 * H)
    if not h2: P.S("back_mass", smooth_geom(backmass, 1.4), "hair_deep", line="hair_deep", w=1.0)
    for i, (nm, _, _) in enumerate(sorted(BACK + TUCK, key=lambda r: -abs(r[1][0][0])) if not h2 else []):
        q = locks[nm]["poly"]; a_, b_ = locks[nm]["a"], locks[nm]["b"]
        P.S(f"lock_{nm}", q, "hair" if i % 3 else "hair_dk")
        P.S(f"lock_{nm}_sh", q.difference(affinity.translate(q, LIGHT[0] * .045 * H, LIGHT[1] * .045 * H)), "hair_deep", clip=P.id(f"lock_{nm}"), o=.55)
        P.K(f"lock_{nm}_e", (b_ if i % 2 else a_)[6:], "hair_deep", .9, (.1, .05), .75)
    # ---- skin
    P.use("body")
    P.S("torso", torso, "skin")
    if not h2: P.S("neck", neck, "skin")
    ysb, thb, Vb, Pb, Nb = bd.mesh()
    dotb = Nb[..., 0] * LIGHT[0] + Nb[..., 1] * LIGHT[1] + Nb[..., 2] * LIGHT[2]
    Sb2 = bd.notch + bd.H * Pb[..., :2]
    torso_sh = iso_region(np.minimum(.14 - dotb, Nb[..., 2] + .02), Sb2)
    torso_box = Point(torso_sh.centroid.x, notch[1] + 1.05 * H).buffer(.72 * H, 48) if not torso_sh.is_empty else Polygon()   # the shadow fades out toward the shoulder, no hard top edge
    P.soft("torso_shade", torso_sh.intersection(torso_box), "skin_shade", P.id("torso"), o=.75, rings=5, step=2.5)
    head_cast = affinity.translate(face_sil, -LIGHT[0] * .15 * H, -LIGHT[1] * .155 * H).buffer(.03 * H)
    if not h2: P.soft("neck_cast", head_cast, "skin_shade", P.id("neck"), o=.92, rings=2, step=2.5)
    neck_side_box = Polygon([[notch[0] - 2 * H, notch[1] - .9 * H], [notch[0] + 2 * H, notch[1] - .9 * H], [notch[0] + 2 * H, notch[1] - .06 * H], [notch[0] - 2 * H, notch[1] - .06 * H]])
    if not h2: P.soft("neck_side", shadow_of(neck, .075 * H).intersection(neck_side_box), "skin_shade", P.id("neck"), o=.85, rings=4, step=1.5)
    neck_deep = affinity.translate(face_sil, -LIGHT[0] * .05 * H, -LIGHT[1] * .06 * H)
    if not h2: P.S("neck_cast_deep", neck_deep, "skin_deep", clip=P.id("neck"), o=.45)
    def clav(sx):
        return np.array([bd.scr(bd.front(float(sx * (.022 + .34 * t)), float(.018 + .022 * math.sin(t * 3.1) - .03 * t ** 2 - .02 * t), .001)) for t in np.linspace(0, 1, 24)])
    for sx_, lbl_ in ((-1, "l"), (1, "r")):
        c_ = clav(sx_); c2 = c_ + np.array([0, .028 * H]) * np.interp(np.linspace(0, 1, len(c_)), [0, .3, 1], [.4, 1, .1])[:, None]
        P.S(f"clav_shade_{lbl_}", Polygon(np.vstack([c_[3:-4], c2[3:-4][::-1]])).buffer(0), "skin_shade", clip=P.id("torso"), o=.28)
    P.K("clav_l", clav(-1), "skin_line", 1.15, (.03, .4), .85); P.K("clav_r", clav(1), "skin_line", 1.15, (.03, .4), .75)
    if not h2: P.K("neck_line_l", nl[1:-4], "skin_line", 1.25, (.02, .15)); P.K("neck_line_r", nr[1:-4], "skin_line", 1.25, (.02, .15))
    P.K("notch", [bd.scr(bd.front(float(x), float(y))) for x, y in ((-.016, .05), (0.0, .067), (.016, .05))], "skin_line", 1.0, (.2, .3), .85)
    P.K("sternum_hint", [bd.scr(bd.front(0.0, float(y))) for y in np.linspace(.12, .3, 8)], "skin_shade", 1.1, (.4, .5), .55)
    # ---- dress
    P.use("dress")
    P.S("dress", dress, "dress", line="ink", w=1.3)
    bd2 = Body(spec, notch); bd2.no_bust = True
    y2, t2, V2, P2, N2 = bd2.mesh(); dot2 = N2[..., 0] * LIGHT[0] + N2[..., 1] * LIGHT[1] + N2[..., 2] * LIGHT[2]
    P.soft("dress_shade", iso_region(np.minimum(.26 - dot2, N2[..., 2] + .02), bd2.notch + bd2.H * P2[..., :2]), "dress_deep", P.id("dress"), o=.75, rings=5, step=2.0)
    Hv = LIGHT + np.array([0, 0, 1.0]); Hv /= np.linalg.norm(Hv)
    dh = Nb[..., 0] * Hv[0] + Nb[..., 1] * Hv[1] + Nb[..., 2] * Hv[2]
    def streak(x0, x1, y0, y1, thick):
        xs = np.linspace(x0, x1, 20); dipf = lambda x: float(np.interp(abs(x), [0, .09, .2, .3, .5], [dip, top + .35 * (dip - top), top, top - .012, sd - .005]))
        tt = np.linspace(0, 1, 20)
        up = [(float(x), dipf(float(x)) + y0 + (y1 - y0) * float(t)) for x, t in zip(xs, tt)]
        wv = np.sin(tt * np.pi) * thick
        lo_ = [(float(x), dipf(float(x)) + y0 + (y1 - y0) * float(t) + float(w)) for x, t, w in zip(xs[::-1], tt[::-1], wv[::-1])]
        return np.array([bd.scr(bd.front(x, y, gar["ease"])) for x, y in up + lo_])
    sat_l = Polygon(streak(-.4, -.08, .045, .03, .12)).buffer(0); sat_r = Polygon(streak(.1, .39, .04, .05, .11)).buffer(0)
    lit_side = -1 if LIGHT[0] < 0 else 1  # the side of the bust nearer the light gets the stronger streak
    (s_near, s_far) = (sat_l, sat_r) if lit_side < 0 else (sat_r, sat_l)
    P.soft("dress_satin", s_near, "dress_lit", P.id("dress"), o=.9, rings=4, step=2.0)
    P.S("dress_satin_far", s_far, "dress_lit", clip=P.id("dress"), o=.35)
    sx0, sx1 = sorted([.31 * lit_side, .13 * lit_side]); P.S("dress_shine", Polygon(streak(sx0, sx1, .058, .053, .032)).buffer(0), "dress_shine", clip=P.id("dress"), o=.45)
    def fold(x0, y0, x1, y1, bend):
        C = cr([[x0, y0], [(x0 + x1) / 2 + bend, (y0 + y1) / 2], [x1, y1]], 12)
        return np.array([bd.scr(bd.front(float(x), float(y), gar["ease"])) for x, y in C])
    for i, (x0, y0, x1, y1, b, c_, w_) in enumerate([(-.4, .78, -.2, .86, .025, "dress_deep", 1.4), (-.38, .93, -.12, .97, .02, "dress_deep", 1.2), (.4, .82, .2, .9, -.02, "dress_deep", 1.3), (.36, 1.0, .12, 1.03, -.02, "dress_deep", 1.1),
                                                         (-.38, .82, -.22, .88, .02, "dress_lit", 1.0), (-.36, .98, -.16, 1.0, .02, "dress_lit", .9)]):
        P.K(f"dress_fold{i}", fold(x0, y0, x1, y1, b), c_, w_, (.1, .55), .8 if c_ == "dress_deep" else .55)
    if gar.get("trim", True):
        P.K("dress_trim", nl_scr, "gold", 2.2, (.0, .0)); P.K("dress_trim_lit", nl_scr[4:-4], "gold_lit", .8, (.15, .15), .8)
    # ---- arms (over the dress edge) and the body contour
    P.use("arms")
    P.S("arm_far", arm_far, "skin"); P.S("arm_near", arm_near, "skin")
    def arm_shade(lbl, C, o, i, frac=.36):
        n_ = len(C); rside = o if o[n_ // 2, 0] > i[n_ // 2, 0] else i
        wm = np.interp(np.linspace(0, 1, n_), [0, .2, .55, 1], [0, .1, frac, frac])[:, None]
        band = Polygon(np.vstack([rside[4:], (rside + (C - rside) * wm * 1.9)[4:][::-1]])).buffer(0)
        P.soft(f"arm_{lbl}_shade", band, "skin_shade", P.id(f"arm_{lbl}"), o=.75, rings=4, step=1.4)
    arm_shade("far", ac_f, ao_f, ai_f, .42); arm_shade("near", ac_n, ao_n, ai_n, .36)
    if not shoulder_fill.is_empty: P.S("shoulder_fill", shoulder_fill, "skin")
    outer = ring_arc(body_closed, notch[1] - .07 * H)
    if len(outer) > 8: P.K("body_line", outer, "skin_line", 1.5, (.01, .01))
    P.K("armpit_near", ai_n[10:34], "ink", .95, (.02, .25), .8); P.K("armpit_far", ai_f[10:34], "ink", .95, (.02, .25), .8)
    # ---- necklace
    P.use("jewel_body")
    def chain(sg): return np.array([bd.scr(bd.front(float(sg * (.14 * (1 - t) + .004 * t)), float(.0 + .185 * t * t + .004 * t), .012)) for t in np.linspace(0, 1, 24)])
    pcen = bd.scr(bd.front(0.0, .2, .018))
    P.K("necklace_l", chain(-1), "gold", 1.05, (.05, .02)); P.K("necklace_r", chain(1), "gold", 1.05, (.05, .02))
    def ell(part_, c, rx, ry, col, o=1.0): P.op("shape", layer=P.layer, id=P.id(part_), shape={"type": "ellipse", "c": [round(float(c[0]), 2), round(float(c[1]), 2)], "r": [round(rx, 2), round(ry, 2)]}, fill=col, line=None, opacity=o)
    ell("pendant_frame", pcen, .021 * H, .029 * H, "gold"); ell("pendant", pcen, .0125 * H, .018 * H, "iris"); ell("pendant_glint", pcen - np.array([.004, .005]) * H, .0042 * H, .0062 * H, "white")
    if h2:   # the head2 layers: its back hair goes under the body, the rest over it (a separate painter, so its layer names cannot collide)
        sub = dict(h2, name=name, at=spec["at"], h=H, yaw=yaw, pitch=hd.pitch, roll=hd.roll, layer_prefix=spec.get("layer_prefix", "") + "h2_", collar=False, _engine_level=spec.get("_engine_level", 1))
        ph2 = Painter(dict(sub, palette=dict(HEAD_PALETTE, **spec.get("palette", {})))); ops2, meta2 = build_head2(sub, notch=notch, painter=ph2)
        forms.update({k: meta2["forms"][k] for k in ("eyes", "gaze", "identity", "controls", "expression", "expr_resolved", "neck_base", "anchors") if k in meta2["forms"]})
        hb = []; rest = []; cur = None
        for o_ in ops2:
            if o_["op"] == "layer": cur = o_["name"]
            (hb if cur == ph2.px + "hair_back" or o_["op"] == "palette" else rest).append(o_)
        P.ops[1:1] = hb
        P.ops.extend(rest)
        forms["head2"] = True
        return P.ops, {"forms": forms, "items": [o.get("id") for o in P.ops if o.get("id")]}
    # ---- head
    P.use("head")
    ear_vis = abs(yaw) > 10 and ear_side == near
    if ear_vis:
        def e3(z, y): return np.array([ear_side * (float(hd.w(y)) + .004 + .55 * max(0.0, -z - .02)), y, z])
        ear_pts = cr(np.array([e3(-.022, .028), e3(-.078, .0), e3(-.115, .055), e3(-.1, .118), e3(-.06, .165), e3(-.034, .19), e3(-.018, .13)]), 8, closed=True)
        ear = Polygon(hd.scr(ear_pts)).buffer(0)
        P.S("ear", ear, "skin", line="skin_line", w=1.0)
        P.K("ear_inner", hd.scr(cr(np.array([e3(-.04, .05), e3(-.09, .04), e3(-.094, .1), e3(-.06, .145)]), 8)), "skin_shade", 1.4, (.1, .25))
        forms["ear"] = [float(x) for x in ear.centroid.coords[0]]
    P.S("face", face_sil, "skin")
    shade1 = hd.shade_region(float(spec.get("shade_thr", -.09)))
    P.soft("face_shade", shade1, "skin_shade", P.id("face"), o=.8)
    deep = hd.shade_region(float(spec.get("shade_deep", -.3)))
    P.soft("face_deep", deep, "skin_deep", P.id("face"), o=.42)
    fr_cast = unary_union([cap] + [locks[n]["poly"] for n, _, _ in FRINGE])
    cast = affinity.translate(fr_cast, -LIGHT[0] * .03 * H, -LIGHT[1] * .036 * H).difference(fr_cast)
    P.S("bang_cast", cast, "skin_shade", clip=P.id("face"), o=.95)
    for sg, lbl in ((-1, "l"), (1, "r")):
        if abs(yaw) > 48 and sg != near: continue
        for i in range(6):
            r = 1 - i * .14
            pts = np.array([hd.scr(hd.sp(float(sg * .2 + .072 * r * math.cos(a)), float(EYE_Y + .1 + .026 * r * math.sin(a)), .005)) for a in np.linspace(0, 2 * math.pi, 28)])
            P.S(f"blush_{lbl}{i}", Polygon(pts).buffer(0), "blush", o=.052, clip=P.id("face"))
    P.use("features")
    def fs(x, y, dz=.002): return hd.scr(hd.sp(float(x), float(y), dz))
    def darkside():
        vals = {sg: float((np.array([sg * .3, 0, .95]) @ hd.R.T) @ LIGHT) for sg in (-1, 1)}
        return -1 if vals[-1] < vals[1] else 1
    ds = darkside()
    ny = NOSE_Y
    nsh = Polygon(np.array([fs(*p) for p in cr(np.array([[ds * .006, ny - .13], [ds * .012, ny - .07], [ds * .028, ny - .02], [ds * .043, ny + .002], [ds * .016, ny + .008], [ds * .004, ny - .06]]), 7, closed=True)])).buffer(0)
    P.S("nose_shade", nsh, "skin_shade", clip=P.id("face"), o=.75)
    P.K("nose_tip", np.array([fs(*p) for p in cr(np.array([[-.023, ny + .005], [-.006, ny + .016], [.012, ny + .015], [.027, ny + .003]]), 8)]), "skin_line", 1.15, (.3, .35))
    P.K("nose_bridge_hint", np.array([fs(*p) for p in cr(np.array([[ds * .008, ny - .11], [ds * .012, ny - .06], [ds * .016, ny - .03]]), 8)]), "skin_shade", 1.0, (.4, .4), .7)
    ym = MOUTH_Y; mw = float(LY.get("mouth_w", .078)); rc = float(expr["smile"]) * .015
    def Cc(lst): return np.array([fs(x, y) for x, y in cr(np.array(lst), 8)])
    ML = [(-mw, ym - rc), (-.05, ym - .002), (-.015, ym + .005), (.015, ym + .005), (.05, ym - .002), (mw, ym - rc)]
    UL = [(-mw * .9, ym - rc - .001), (-.042, ym - .013), (-.013, ym - .019), (0, ym - .012), (.013, ym - .019), (.042, ym - .013), (mw * .9, ym - rc - .001)]
    LL = [(mw * .62, ym - rc * .5 + .004), (.028, ym + .023), (0, ym + .028), (-.028, ym + .023), (-mw * .62, ym - rc * .5 + .004)]
    uL = Polygon(np.vstack([Cc(ML), Cc(UL)[::-1]])).buffer(0); lL = Polygon(np.vstack([Cc(ML)[6:-6], Cc(LL)])).buffer(0)
    P.S("lip_upper", uL, "lip", o=.42); P.S("lip_lower", lL, "lip_lit", o=.7)
    P.S("lip_lower_shade", lL.intersection(affinity.translate(lL, 0, .016 * H)), "lip", o=.38)
    P.K("mouth_line", Cc(ML), "lip_dark", 1.45, (.04, .08)); P.K("lip_high", Cc([(-.014, ym + .016), (0, ym + .02), (.014, ym + .016)]), "white", 1.2, (.3, .3), .55)
    ey = EYE_Y; ex = EX; a = A; tilt = math.radians(float(spec.get("eye_tilt", 6.0))); open_ = float(expr["open"]) * 1.1
    forms["eyes"] = {}
    for side, lbl in ((-1, "l"), (1, "r")):
        if abs(yaw) > 48 and side != near: continue   # past this the far eye has left the face plane
        def EL(u, v, dz=.0):
            vt = v - u * math.tan(tilt); return fs(side * (ex + u), ey + vt, dz + .008)
        up, lo = eye_curves(a, open_)
        Su = np.array([EL(*q) for q in up]); Sl = np.array([EL(*q) for q in lo])
        E = Polygon(np.vstack([Su, Sl[1:-1]])).buffer(0)
        gx, gv = expr["gaze"]; gu = side * (gx - math.sin(math.radians(yaw)) * float(spec.get("look_at_viewer", .55))); eyeid = f"eye_{lbl}"
        P.S(eyeid, E, "white")
        P.S(f"eye_shadow_{lbl}", E.difference(affinity.translate(E, 0, .032 * H)), "white_shade", clip=P.id(eyeid), o=.85)
        rx, ry = .54 * a, .78 * a
        def Se(cx, cy, k=1.0, kx=None, ky=None):
            kx = k if kx is None else kx; ky = k if ky is None else ky
            return Polygon(np.array([EL(cx + rx * kx * math.cos(t), cy + ry * ky * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 40)])).buffer(0)
        icx, icy = .04 * a + gu * a, .07 * a + gv * a
        iris = Se(icx, icy)
        P.S(f"iris_{lbl}", iris, "iris", clip=P.id(eyeid))
        P.S(f"iris_top_{lbl}", Se(icx, icy - .34 * ry, kx=1.02, ky=.72).intersection(iris), "iris_deep", clip=P.id(eyeid))
        P.S(f"iris_ring_{lbl}", iris.difference(Se(icx, icy, k=.86)), "iris_rim", clip=P.id(eyeid), o=.9)
        P.S(f"iris_lit_{lbl}", Se(icx, icy + .34 * ry, kx=.66, ky=.4).intersection(iris), "iris_lit", clip=P.id(eyeid), o=.9)
        P.S(f"pupil_{lbl}", Se(icx, icy - .02 * ry, kx=.36, ky=.56), "ink", clip=P.id(eyeid))
        ic = np.array(iris.centroid.coords[0]); lx, ly = LIGHT[0], LIGHT[1]
        HI = lambda dx, dy, r1, r2: np.array([[ic[0] + dx * H + r1 * H * math.cos(t), ic[1] + dy * H + r2 * H * math.sin(t)] for t in np.linspace(0, 2 * math.pi, 28)])
        P.S(f"spark_{lbl}", Polygon(HI(lx * .03, ly * .05, .015, .021)).buffer(0), "white")
        P.S(f"spark2_{lbl}", Polygon(HI(-lx * .03, -ly * .03, .0065, .009)).buffer(0), "white", o=.9)
        t = np.linspace(0, 1, len(Su)); thick = (.003 + .018 * np.interp(t, [0, .35, .8, .97, 1], [0, .55, 1, .85, .35])) * H
        nrm = np.gradient(Su, axis=0); nrm = np.c_[nrm[:, 1], -nrm[:, 0]]; nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9
        if nrm[len(nrm) // 2, 1] > 0: nrm = -nrm
        lash = np.vstack([Su, (Su + nrm * thick[:, None])[::-1]])
        outdir = (Su[-1] - Su[-8]); outdir /= np.linalg.norm(outdir) + 1e-9
        tip = Su[-1] + outdir * .034 * H + np.array([0.0, -.018]) * H
        tip2 = Su[-1] + outdir * .016 * H + np.array([0.0, -.007]) * H
        P.S(f"lash_{lbl}", Polygon(lash).buffer(0).union(Polygon([Su[-1] + nrm[-1] * thick[-1], Su[-9] + nrm[-9] * thick[-9] * .9, tip2, Su[-1] + nrm[-1] * .002 * H]).buffer(0)), "ink")
        P.K(f"lid_crease_{lbl}", (Su[7:-9] + nrm[7:-9] * .027 * H), "skin_line", .95, (.25, .35), .8)
        P.K(f"lash_low_{lbl}", Sl[:int(len(Sl) * .55)], "skin_line", 1.0, (.05, .5))
        forms["eyes"][lbl] = {"iris_centre": ic.tolist(), "w": float(iris.bounds[2] - iris.bounds[0]), "side": side, "eye_area": float(E.area)}
        by = BROW_Y - float(expr["brow"]) * .016
        BP = [(.076, by + .022), (.13, by - .008), (.2, by - .014), (.265, by + .008), (.312, by + .036)]
        Cb = cr(np.array(BP), 8); Sb = np.array([hd.scr(hd.sp(float(side * x), float(y), .005)) for x, y in Cb])
        wb = (.0185 * np.interp(np.linspace(0, 1, len(Sb)), [0, .3, .7, 1], [.8, 1, .68, .0])) * H
        nb = np.gradient(Sb, axis=0); nb = np.c_[-nb[:, 1], nb[:, 0]]; nb /= np.linalg.norm(nb, axis=1, keepdims=True) + 1e-9
        P.S(f"brow_{lbl}", Polygon(np.vstack([Sb + nb * wb[:, None] * .5, (Sb - nb * wb[:, None] * .5)[::-1]])).buffer(0), "brow")
        forms["eyes"][lbl]["brow_y"] = float(Sb[:, 1].mean())
    arc = ring_arc(face_sil, hd.scr(np.array([0.0, .08, 0.0]))[1])
    if len(arc) > 8: P.K("jaw_line", arc, "skin_line", 1.7, (.03, .03))
    # ---- hair front
    P.use("hair_front")
    P.S("hair_cap", cap, "hair")
    capsh = hs.shade_region(.16)
    P.S("cap_shade", capsh, "hair_deep", clip=P.id("hair_cap"), o=.7)
    Hh = LIGHT + np.array([0, 0, 1.0]); Hh /= np.linalg.norm(Hh)
    dh2 = Nh[..., 0] * Hh[0] + Nh[..., 1] * Hh[1] + Nh[..., 2] * Hh[2]
    ringf = np.minimum.reduce([dh2 - .895, Nh[..., 2], Vh[..., 1] + .42, -.1 - Vh[..., 1]])
    P.S("cap_ring", iso_region(ringf, hs.at + hs.H * Ph[..., :2], sigma=1.0), "hair_mid", clip=P.id("hair_cap"), o=.75)
    def paint_lock(nm, fill, shadow_edge="b"):
        lk = locks[nm]; q = lk["poly"]
        P.S(f"lock_{nm}", q, fill)
        # a narrow shadow on the side away from the light, thin at the root, gone at the tip (no bevel band)
        a_, b_ = lk["a"], lk["b"]; n_ = len(a_)
        edge, other = (b_, a_) if LIGHT[0] * (b_[n_ // 2, 0] - a_[n_ // 2, 0]) + LIGHT[1] * (b_[n_ // 2, 1] - a_[n_ // 2, 1]) < 0 else (a_, b_)
        w_sh = np.interp(np.linspace(0, 1, n_), [0, .2, .7, 1], [0, .34, .42, .05])[:, None]
        inner = edge + (other - edge) * w_sh
        P.S(f"lock_{nm}_sh", Polygon(np.vstack([edge, inner[::-1]])).buffer(0), "hair_deep", clip=P.id(f"lock_{nm}"), o=.55)
        y3 = lk["c3"][:, 1]
        k0 = int(np.argmin(np.abs(y3 + float(spec.get("hair_ring_y", .24))))) if (y3.min() < -.24) else 0
        k0s = int(k0 * (n_ - 1) / max(1, len(lk["c3"]) - 1))
        if 4 < k0s < n_ - 8:
            n0, n1 = max(1, k0s - 4), min(n_ - 1, k0s + 6)
            na = n1 - n0; ww = np.sin(np.linspace(0, np.pi, na))[:, None] * .13 + .015
            mid = (a_[n0:n1] * .58 + b_[n0:n1] * .42)
            q1 = mid + (a_[n0:n1] - b_[n0:n1]) * ww; q2 = mid - (a_[n0:n1] - b_[n0:n1]) * ww
            P.S(f"lock_{nm}_hi", Polygon(np.vstack([q1, q2[::-1]])).buffer(0), "hair_lit", clip=P.id(f"lock_{nm}"), o=.8)
        P.K(f"lock_{nm}_e1", edge[3:], "hair_deep", .95, (.06, .04), .9)
        P.K(f"lock_{nm}_e2", other[10:], "hair_deep", .7, (.15, .04), .65)
    for nm, _, _ in SIDE: paint_lock(nm, "hair_mid" if nm.endswith("2") else "hair")
    for nm, _, _ in FRINGE: paint_lock(nm, "hair_mid" if nm[-1] in "bd" else "hair")
    front_all = unary_union([cap] + [locks[n]["poly"] for n, _, _ in FRINGE + SIDE])
    arc2 = ring_arc(front_all, spec["at"][1] - .62 * H)
    P.K("hair_outline", arc2, "ink", 1.25, (.01, .01))
    # ear jewelry
    if ear_vis:
        P.use("jewel_ear")
        lobe = hd.scr(np.array([near_h * (float(hd.w(.19)) + .006 + .55 * .03), .19, -.05]))
        P.K("earring_chain", [lobe, lobe + np.array([0, .048 * H])], "gold", 1.1, (0, 0))
        P.op("shape", layer=P.layer, id=P.id("earring"), shape={"type": "poly", "points": np.round([[lobe[0], lobe[1] + .048 * H], [lobe[0] + .024 * H, lobe[1] + .088 * H], [lobe[0], lobe[1] + .128 * H], [lobe[0] - .024 * H, lobe[1] + .088 * H]], 2).tolist()}, fill="iris", line=1.0, line_color="gold")
    return P.ops, {"forms": forms, "items": [o.get("id") for o in P.ops if o.get("id")]}


# =========================================================================================== semantic annotation
# what each named part depicts. Suffixes are relative to the portrait's name: "hair.fringe" is the entity vesna.hair.fringe.
ENTITY_TREE = [   # (suffix, kind, parent suffix or None for the character, material); parents come before their parts
    ("head", "body_part", "", "skin"), ("face", "body_part", "head", None), ("ear", "body_part", "head", None), ("nose", "feature", "face", None), ("mouth", "feature", "face", "lip"),
    ("eye_l", "feature", "face", "eye"), ("eye_r", "feature", "face", "eye"), ("iris_l", "feature", "eye_l", None), ("iris_r", "feature", "eye_r", None),
    ("brow_l", "feature", "face", "hair"), ("brow_r", "feature", "face", "hair"),
    ("neck", "body_part", "", "skin"), ("torso", "body_part", "", "skin"), ("arm_near", "body_part", "", "skin"), ("arm_far", "body_part", "", "skin"),
    ("hair", "hair_mass", "", "hair"), ("hair.back", "hair_mass", "hair", None), ("hair.side", "hair_mass", "hair", None), ("hair.tuck", "hair_mass", "hair", None),
    ("hair.fringe", "hair_mass", "hair", None), ("hair.cap", "hair_mass", "hair", None),
    ("dress", "garment", "", "satin"), ("dress.neckline", "garment_part", "dress", "gold"),
    ("jewelry", "group", "", "gold"), ("necklace", "prop", "jewelry", None), ("pendant", "prop", "jewelry", None), ("earring", "prop", "jewelry", None),
]
PART_RULES = [(__import__("re").compile(rx), ent, role, cast) for rx, ent, role, cast in [   # first match wins; {x} comes from the regex group
    (r"^back_mass$", "hair.back", "base", None), (r"^hair_cap$", "hair.cap", "base", None), (r"^cap_shade$", "hair.cap", "shade", None), (r"^cap_ring$", "hair.cap", "highlight", None), (r"^hair_outline$", "hair", "line", None),
    (r"^face$", "face", "base", None), (r"^face_(shade|deep)(_soft\d+)?$", "face", "shade", None), (r"^bang_cast$", "face", "cast", "hair.fringe"), (r"^blush_[lr]\d+$", "face", "detail", None), (r"^jaw_line$", "face", "line", None),
    (r"^nose_shade$", "nose", "shade", None), (r"^nose_(tip|bridge_hint)$", "nose", "line", None),
    (r"^lip_(upper|lower)$", "mouth", "base", None), (r"^lip_lower_shade$", "mouth", "shade", None), (r"^lip_high$", "mouth", "highlight", None), (r"^mouth_line$", "mouth", "line", None),
    (r"^ear$", "ear", "base", None), (r"^ear_inner$", "ear", "line", None),
    (r"^eye_([lr])$", "eye_{x}", "base", None), (r"^eye_shadow_([lr])$", "eye_{x}", "shade", None), (r"^(?:lash|lash_low|lid_crease)_([lr])$", "eye_{x}", "line", None),
    (r"^iris_([lr])$", "iris_{x}", "base", None), (r"^iris_top_([lr])$", "iris_{x}", "shade", None), (r"^iris_ring_([lr])$", "iris_{x}", "detail", None), (r"^pupil_([lr])$", "iris_{x}", "detail", None),
    (r"^iris_lit_([lr])$", "iris_{x}", "highlight", None), (r"^spark2?_([lr])$", "iris_{x}", "highlight", None), (r"^brow_([lr])$", "brow_{x}", "base", None),
    (r"^(?:eye_white_shade|lid_shadow|lid_line)_([lr])$", "eye_{x}", "shade", None), (r"^(?:lash_wing|lash_up|crease|lash_lo)_([lr])$", "eye_{x}", "line", None), (r"^cheek_crease_([lr])$", "face", "detail", None), (r"^(?:age_line|nasolabial|crow)\w*$", "face", "line", None), (r"^nose_(?:wedge|tick|nostril|side|wrinkle\w*)$", "nose", "line", None),
    (r"^mouth_(?:int|cavity)$", "mouth", "base", None), (r"^(?:teeth|tongue|tongue_line|lip_rim_up|lip_rim_lo|mouth_shade|chin_shade)$", "mouth", "detail", None), (r"^mouth_edge\w*$", "mouth", "line", None), (r"^(?:skin_lit|cheek_light|forehead_light|under_jaw|jaw_plane\w*|cheek_shade\w*)$", "face", "shade", None), (r"^(?:ear_lit)$", "ear", "detail", None), (r"^(?:hair_lit\w*|hair_sheen\w*|cap_light)$", "hair.cap", "highlight", None), (r"^hair_grey\w*$", "hair.cap", "detail", None),
    (r"^neck$", "neck", "base", None), (r"^neck_cast(_deep|_soft\d+)?$", "neck", "cast", "head"), (r"^neck_side(_soft\d+)?$", "neck", "shade", None), (r"^neck_line_[lr]$", "neck", "line", None),
    (r"^torso$", "torso", "base", None), (r"^shoulder_fill$", "torso", "base", None), (r"^torso_shade(_soft\d+)?$", "torso", "shade", None), (r"^clav_shade_[lr]$", "torso", "shade", None),
    (r"^(clav_[lr]|notch|sternum_hint|body_line)$", "torso", "line", None),
    (r"^arm_(near|far)$", "arm_{x}", "base", None), (r"^arm_(near|far)_shade(_soft\d+)?$", "arm_{x}", "shade", None), (r"^armpit_(near|far)$", "arm_{x}", "line", None),
    (r"^dress$", "dress", "base", None), (r"^dress_shade(_soft\d+)?$", "dress", "shade", None), (r"^dress_(satin(_soft\d+|_far)?|shine)$", "dress", "highlight", None), (r"^dress_fold\d+$", "dress", "detail", None),
    (r"^dress_trim(_lit)?$", "dress.neckline", "trim", None),
    (r"^necklace_[lr]$", "necklace", "detail", None), (r"^pendant(_frame)?$", "pendant", "base", None), (r"^pendant_glint$", "pendant", "highlight", None), (r"^earring(_chain)?$", "earring", "base", None),
]]
VOL_PART_RE = __import__("re").compile(r"^(hm|lk|hs|hsf|hd|ho|ht|hl|hf)_(.+)$")
VOL_ROLES = {"hm": "base", "lk": "base", "hs": "shade", "hsf": "shade", "hd": "line", "ho": "line", "ht": "line", "hl": "highlight", "hf": "detail"}


def _vol_entity(tail):
    """which hair entity a volume-hair item belongs to, from its mass or lock name"""
    if tail.startswith(("cap", "ring", "top")): return "hair.cap"
    if tail.startswith("fringe"): return "hair.fringe"
    if tail.startswith("side"): return "hair.side"
    if tail.startswith("fly"): return "hair"
    return "hair.back"


OWNER_BY_NAME = {"lip_lower_shade": "lip_lower"}   # a shade built from its owner's own geometry, so it has no clip ref to read
LOCK_RE = __import__("re").compile(r"^lock_(b\d+|b_bun|bb|tuck_[a-z]|side_f\d+|side_[lr][ab]|sw_\d+|f[rlm]_[a-z])(_e\d?|_sh|_hi)?$")
LOCK_ROLES = {None: "base", "_sh": "shade", "_hi": "highlight"}   # any _e* is a line


def classify_part(part):
    """part name -> (entity suffix, role, cast-by suffix), or None for a part this table does not know"""
    mv = VOL_PART_RE.match(part)        # phase 14 volume hair: hm_ mass base, lk_ lock, hs_/hsf_ shade, hd_ division line, ho_ outline, ht_ texture, hl_ highlight, hf_ flyaway
    if mv:
        return _vol_entity(mv.group(2)), VOL_ROLES[mv.group(1)], None
    m = LOCK_RE.match(part)
    if m:
        g = m.group(1); ent = "hair.back" if g[0] == "b" else "hair.tuck" if g.startswith("tuck") else "hair.side" if g.startswith(("side", "sw_")) else "hair.fringe"
        return ent, LOCK_ROLES.get(m.group(2), "line"), None
    for rx, ent, role, cast in PART_RULES:
        m = rx.match(part)
        if m: return (ent.replace("{x}", m.group(1)) if "{x}" in ent else ent), role, cast
    return None


def _clip_owner(shape):
    """the item a shadow is clipped to: {"type": "ref", "id": OWNER} inside an intersection (clip_shape)"""
    if isinstance(shape, dict):
        if shape.get("type") == "ref": return shape.get("id")
        for s_ in shape.get("of", []):
            r = _clip_owner(s_)
            if r: return r
    return None


def announce(spec, ops, forms):
    """(entity and relate sub-ops, the drawing ops annotated). The drawing ops only gain annotation keys, which never reach a
    handler or a seed, so a portrait's pixels are the same with or without this."""
    name = spec["name"]; eid = lambda suf: f"{name}.{suf}" if suf else name
    out = []; used = {""}; unknown = []
    for sub in ops:
        if sub["op"] not in ("shape", "stroke") or not sub.get("id"): out.append(sub); continue
        part = sub["id"][len(name) + 1:]; c = classify_part(part)
        if c is None:
            unknown.append(part); out.append(dict(sub, entity=name, role="detail")); continue
        ent, role, cast = c; used.add(ent); owner = _clip_owner(sub.get("shape")) or (f"{name}_{OWNER_BY_NAME[part]}" if part in OWNER_BY_NAME else None)
        deps = ([owner] if owner else []) + ([eid(cast)] if cast else [])
        a = dict(entity=eid(ent), role=role)
        if owner: a["owner"] = owner
        if deps: a["depends"] = deps
        out.append(dict(sub, **a))
    tree = {s_: (k, p, m) for s_, k, p, m in ENTITY_TREE}
    for ent in list(used):   # parents stay even when only a part of them is drawn (past 48 degrees the far eye is gone, the face is not)
        while ent:
            used.add(ent); ent = tree[ent][1]
    eyes = forms.get("eyes", {})
    marks = {"head": {f"eye_{k}": v["iris_centre"] for k, v in eyes.items()}, "torso": {"sternal_notch": forms["notch"], "sternum": forms["sternum_scr"], "neckline_dip": forms["dip_scr"], "shoulder_near": forms["shoulders"][0], "shoulder_far": forms["shoulders"][1]}}
    if forms.get("ear"): marks["ear"] = {"centre": forms["ear"]}
    decl = [dict(op="entity", id=name, kind="character", name=name, attrs={"recipe": "portrait"})]
    for s_, k, p, m in ENTITY_TREE:
        if s_ in used:
            d = dict(op="entity", id=eid(s_), kind=k, parent=eid(p), name=s_)
            if m: d["material"] = m
            if s_ in marks: d["landmarks"] = marks[s_]
            decl.append(d)
    for a, rel, b in (("neck", "attached_to", "torso"), ("head", "attached_to", "neck"), ("arm_near", "attached_to", "torso"), ("arm_far", "attached_to", "torso"), ("hair", "attached_to", "head"),
                      ("hair.fringe", "covers", "face"), ("hair.fringe", "casts_on", "face"), ("head", "casts_on", "neck"), ("dress", "covers", "torso"), ("dress", "worn_by", ""), ("dress.neckline", "follows", "torso"),
                      ("necklace", "supported_by", "neck"), ("pendant", "attached_to", "necklace"), ("earring", "attached_to", "ear")):
        if a in used and b in used: decl.append(dict(op="relate", a=eid(a), rel=rel, b=eid(b)))
    return decl, out, unknown


# =========================================================================================== easel op
def _begin_recompile(st, name):
    """level 2: compiling a portrait or head again clears what its last compile made, so switching head2 volume hair and the legacy head leaves no old layers behind (tool_findings 3).
    -> the (layer names, item ids) present before this compile, so _made_since can record exactly what it generates."""
    from core import raw_items
    if st.engine_level >= 2:
        old = (getattr(st, "portraits", {}).get(name) or {}).get("made")
        if old:
            gone_items, gone_layers = set(old["items"]), set(old["layers"]); dead = []
            for L in st.layers:
                now = list(raw_items(L)); keep = [it for it in now if it["id"] not in gone_items]
                if len(keep) != len(now): L.items = keep; L.touch()
                if L.name in gone_layers and not keep and (L.kind != "raster" or L.px is None): dead.append(L)
            for L in dead: st.layers.remove(L)
            for iid in gone_items: st.links.pop(iid, None)
    return ({L.name for L in st.layers}, {it["id"] for L in st.layers for it in raw_items(L)})


def _made_since(st, before):
    from core import raw_items
    layers0, items0 = before
    return {"layers": sorted(L.name for L in st.layers if L.name not in layers0), "items": sorted(it["id"] for L in st.layers for it in raw_items(L) if it["id"] not in items0)}


def h_portrait(st, op, oid):
    import ops as OPS
    from core import BadOp
    spec = {k: v for k, v in op.items() if k not in ("op", "label")}
    spec["_engine_level"] = st.engine_level
    for k in ("name", "at", "h"):
        if k not in spec: raise BadOp(f"portrait needs '{k}'", "see `easel.py ops` (PORTRAIT)")
    ops, meta = build(spec)
    decl = []
    before = _begin_recompile(st, spec["name"])
    if "entity" in OPS.HANDLERS:   # the scene plugin is optional: without it the portrait draws exactly as before, unannotated
        try:
            decl, ops, unknown = announce(spec, ops, meta["forms"])
            for part in unknown: st.problem("PORTRAIT_UNCLASSIFIED", f"{spec['name']}_{part}", "this part has no entry in portrait.PART_RULES, so it is attached to the character as a detail", "add a rule for it")
        except (KeyError, TypeError, ValueError, IndexError) as e:
            decl = []; st.problem("PORTRAIT_ANNOTATE_ERROR", spec["name"], f"{type(e).__name__}: {e}", "the portrait drew unannotated; fix portrait.announce")
    for sub in decl + ops:
        OPS.apply(st, sub, oid)
    if not hasattr(st, "portraits"): st.portraits = {}
    st.portraits[spec["name"]] = {"forms": meta["forms"], "items": meta["items"], "spec": spec, "entity": spec["name"], "made": _made_since(st, before)}
    _write_head_anchors(st, spec["name"], meta["forms"])
    st.op_info = {"portrait": spec["name"], "items": meta["items"], "n_items": len(meta["items"])}


# =========================================================================================== relationship checks
def _P(code, where, detail, fix, sev="WARN", **kw): return dict(code=code, where=where, detail=detail, fix=fix, severity=sev, **kw)


def _geom(st, iid):
    try: L, it = st.find_item(iid)
    except Exception: return None
    return it.get("geom")


def _hslice_width(g, y):
    """width of a shape along a horizontal line (the widest run)"""
    if g is None: return None
    minx, _, maxx, _ = g.bounds
    seg = LineString([(minx - 5, y), (maxx + 5, y)]).intersection(g)
    if seg.is_empty: return 0.0
    if seg.geom_type == "LineString": return float(seg.length)
    return float(max((p.length for p in seg.geoms), default=0.0))


def check(st):
    """relationship checks on every portrait in the document: reads the CURRENT item geometry, so an edit that breaks a relationship is caught"""
    probs = []; stats = {}
    for name, info in getattr(st, "portraits", {}).items():
        F = info["forms"]; H = float(F["H"]); pfx = name + "_"
        g = lambda part: _geom(st, pfx + part)
        # 1 torso exposed beyond the bodice: skin that should be under the dress and is not
        torso, dress = g("torso"), g("dress")
        if torso is not None and F.get("neckline_scr") and F.get("sternum_scr"):
            nl = F["neckline_scr"]; yb = torso.bounds[3] + 50
            below = Polygon(list(map(tuple, nl)) + [(nl[-1][0] + 3 * H, nl[-1][1]), (nl[-1][0] + 3 * H, yb), (nl[0][0] - 3 * H, yb), (nl[0][0] - 3 * H, nl[0][1])]).buffer(0)
            must = torso.intersection(below)
            if dress is None:
                probs.append(_P("PORTRAIT_TORSO_EXPOSED", f"{name}: dress item is gone", "the torso has no dress item below the neckline", "re-run portrait or restore the dress item", "FAIL"))
            elif must.area > 1:
                bare = must.difference(dress.buffer(.5)).area / must.area
                stats[f"{name}_torso_bare"] = round(bare, 3)
                if bare > .04:
                    probs.append(_P("PORTRAIT_TORSO_EXPOSED", name, f"{bare * 100:.0f}% of the torso below the neckline shows through the bodice", "move the dress edge or the neckline so the garment covers its body form", "FAIL" if bare > .4 else "WARN"))
        # 2 neckline dip aligned with the sternum
        L_it = None
        try: L_it = st.find_item(pfx + "dress_trim")[1]
        except Exception: pass
        if L_it is not None and L_it.get("centre") and F.get("sternum_scr"):
            pts = np.asarray(L_it["centre"][0]); dipx = float(pts[np.argmax(pts[:, 1]), 0]); sx = float(F["sternum_scr"][0])
            stats[f"{name}_dip_offset_h"] = round(abs(dipx - sx) / H, 3)
            if abs(dipx - sx) > .07 * H:
                probs.append(_P("PORTRAIT_NECKLINE_STERNUM", name, f"the neckline dip sits {abs(dipx - sx) / H:.2f} heads from the sternum axis", "centre the dip on the sternum (garment dip follows bd.front(0,...))", at=[round(dipx, 1), round(float(F['sternum_scr'][1]), 1)]))
        # 3 shading escaping its owning shape (unambiguous geometry)
        for L in st.layers:
            for it in L.items:
                if not it["id"].startswith(pfx) or it.get("geom") is None: continue
                sp = it.get("spec", {}).get("shape", {})
                if sp.get("type") == "intersection" and sp.get("of") and sp["of"][-1].get("type") == "ref":
                    owner = _geom(st, sp["of"][-1]["id"])
                    if owner is not None and it["geom"].area > 3:
                        out = it["geom"].difference(owner.buffer(1.0)).area / it["geom"].area
                        if out > .03:
                            probs.append(_P("PORTRAIT_SHADE_ESCAPE", it["id"], f"{out * 100:.0f}% of this shading sits outside its owner {sp['of'][-1]['id']}", "re-clip it to the owner (intersection with ref)", "FAIL", at=[round(c, 1) for c in it['geom'].centroid.coords[0]]))
                elif "_shade" in it["id"] or "_cast" in it["id"]:   # a shade item that lost its clip
                    owner_id = next((o for o in ("neck", "torso", "face", "dress") if o in it["id"].replace(pfx, "")), None)
                    owner = g(owner_id) if owner_id else None
                    if owner is not None and it["geom"].area > 3:
                        out = it["geom"].difference(owner.buffer(1.0)).area / it["geom"].area
                        if out > .03:
                            probs.append(_P("PORTRAIT_SHADE_ESCAPE", it["id"], f"{out * 100:.0f}% of this shading sits outside {pfx + owner_id}", "clip it to the form it shades", "FAIL", at=[round(c, 1) for c in it['geom'].centroid.coords[0]]))
        # 4 arm widths consistent (allowing mild foreshortening)
        arm_n, arm_f = g("arm_near"), g("arm_far")
        if arm_n is not None and arm_f is not None:
            ym = F["notch"][1] + .55 * H
            wn, wf = _hslice_width(arm_n, ym), _hslice_width(arm_f, ym)
            if wn and wf:
                r = max(wn, wf) / min(wn, wf); stats[f"{name}_arm_ratio"] = round(r, 2)
                if r > 1.35: probs.append(_P("PORTRAIT_ARM_WIDTH", name, f"upper arms differ by a factor {r:.2f} at the same height", "match the arms (foreshortening explains only a small difference)", "FAIL" if r > 2.0 else "WARN"))
        # 5 brow hidden by hair (the v1 flaw)
        hair_items = []
        for L in st.layers:
            if "hair_front" in L.name:
                for it in L.items:
                    if it.get("geom") is not None and it["id"].startswith(pfx): hair_items.append(it["geom"])
        hair_u = unary_union(hair_items) if hair_items else None
        for lbl in ("l", "r"):
            br = g(f"brow_{lbl}")
            if br is not None and hair_u is not None and br.area > 1:
                hid = br.intersection(hair_u).area / br.area
                stats[f"{name}_brow_{lbl}_hidden"] = round(hid, 2)
                if hid > .35: probs.append(_P("PORTRAIT_BROW_HIDDEN", f"brow_{lbl}", f"{hid * 100:.0f}% of the brow is covered by hair", "lift or shorten the fringe over this brow: brows carry the expression", at=[round(c, 1) for c in br.centroid.coords[0]]))
        # 6 irises stay inside their eye openings (geometry says so, but an edit could lose the clip)
        for lbl in ("l", "r"):
            ir, ey = g(f"iris_{lbl}"), g(f"eye_{lbl}")
            if ir is not None and ey is not None and ir.area > 1:
                out = ir.difference(ey.buffer(.4)).area / ir.area
                if out > .05: probs.append(_P("PORTRAIT_IRIS_OUTSIDE", f"iris_{lbl}", f"{out * 100:.0f}% of the iris lies outside the eye opening", "clip the iris to the eye shape (intersection with ref)", "FAIL", at=[round(c, 1) for c in ir.centroid.coords[0]]))
        # 7 thin hair strands crossing the face or bare skin (flyaways that read as scratches)
        for L in st.layers:
            if "hair_front" not in L.name: continue
            for it in L.items:
                if it.get("kind") != "shape" or not it["id"].startswith(pfx + "lock_") or it.get("geom") is None or it["id"].endswith(("_sh", "_hi")): continue
                gm = it["geom"]; ln = max(gm.bounds[2] - gm.bounds[0], gm.bounds[3] - gm.bounds[1])
                mean_w = gm.area / max(ln, 1)
                if mean_w < .018 * H:
                    for owner in ("face", "torso", "neck"):
                        og = g(owner)
                        if og is not None and gm.intersection(og).area > .2 * gm.area and ln > .3 * H:
                            probs.append(_P("PORTRAIT_STRAND_ACROSS", it["id"], f"a thin hair strand (mean width {mean_w:.1f}) runs across the {owner}", "thicken it into a lock, or remove it: stray strands read as scratches", at=[round(c, 1) for c in gm.centroid.coords[0]])); break
        # 8 neck/head and shoulder/head relationships
        neck = g("neck")
        if neck is not None:
            yn = F["notch"][1] - .17 * H
            nw = _hslice_width(neck, yn) / H
            stats[f"{name}_neck_w_h"] = round(nw, 3)
            if nw > 0 and not (.2 <= nw <= .42):
                probs.append(_P("PORTRAIT_NECK_WIDTH", name, f"neck width is {nw:.2f} heads at mid-neck (expected 0.2-0.42)", "the data says about 0.33 of the head height; adjust the neck"))
    check_head2(st, probs, stats)
    return probs, stats


def check_head2(st, probs, stats):
    """phase 13 checks on any head with a resolved expression: contradictions (EXPR_*; WARN, or INFO if declared), the far eye inside its contour (HEAD_FAR_EYE_OUTSIDE), identity across a sheet (HEAD_IDENTITY)"""
    import expression as EX
    sheets = {}
    for name, info in getattr(st, "portraits", {}).items():
        F = info["forms"]
        if "expr_resolved" in F:
            for p in EX.check_expression(F["expr_resolved"], name):
                probs.append(_P(p["code"], p["where"], p["detail"], p["fix"], p["severity"]))
        m = F.get("identity", {}).get("margin", {})
        far = m.get("eye_far")
        if far is not None and far < -.012:
            probs.append(_P("HEAD_FAR_EYE_OUTSIDE", name, f"the far eye's outer edge is {abs(far):.3f} heads outside the face contour", "use view_overrides far_eye_dx or reduce the turn"))
        if "identity" in F and "yaw" in F: sheets.setdefault((name.rsplit("_", 1)[0], round(F["yaw"]), round(F.get("pitch", 0))), []).append((name, F["identity"]["view"]))
    for key, rows in sheets.items():
        if len(rows) < 2: continue
        for metric in ("eye_w_over_ec", ):
            vals = [r[1][metric] for r in rows]
            spread = (max(vals) - min(vals)) / max(1e-6, np.mean(vals))
            stats[f"{key[0]}_identity_spread_{metric}"] = round(spread, 3)
            if spread > .12: probs.append(_P("HEAD_IDENTITY", key[0], f"{metric} varies by {spread * 100:.0f}% across the same character's heads at one view", "a character's proportions should not change with its expression or view"))
    return probs, stats


# =========================================================================================== head2: the authored head construction (phase 13)
HEAD_PALETTE = dict(PALETTE, **{"mouth_dark": "#5b1d33", "tongue": "#c55d6e", "teeth": "#fbf7f1", "teeth_shade": "#d8d2d8", "skin_lit": "#fff3e4"})
HAIR2 = {"style": "long_swept", "part": -20.0, "tuck": "none", "volume": 1.0}


def _bez_flatten(nodes, closed=True, n=14):
    """flatten [(p, in, out)] to a polyline"""
    pts = []; m = len(nodes); sg = m if closed else m - 1
    for i in range(sg):
        p0, _, o0 = nodes[i]; p1, i1, _ = nodes[(i + 1) % m]
        c0 = p0 + (o0 if o0 is not None else 0); c1 = p1 + (i1 if i1 is not None else 0)
        for t in np.linspace(0, 1, n, endpoint=False):
            pts.append((1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * c0 + 3 * (1 - t) * t ** 2 * c1 + t ** 3 * p1)
    if not closed: pts.append(nodes[-1][0])
    return np.array(pts)


def _cr_nodes(P, closed=True, corners=()):
    P = np.asarray(P, float); n = len(P); out = []
    for i in range(n):
        pv = P[(i - 1) % n] if closed or i > 0 else P[i]; nx = P[(i + 1) % n] if closed or i < n - 1 else P[i]; t = (nx - pv) / 6.0
        c = i in corners
        hin = None if c or (not closed and i == 0) else -t; hout = None if c or (not closed and i == n - 1) else t
        out.append((P[i], hin, hout))
    return out


def _path_op(nodes, closed=True, ids=None, corners=()):
    """nodes -> an easel PATH spec: every Catmull-Rom knot an editable, named node"""
    N = []
    for i, (p, hin, hout) in enumerate(nodes):
        N.append({"id": (ids[i] if ids else f"n{i}"), "p": [round(float(p[0]), 2), round(float(p[1]), 2)], "in": None if hin is None else [round(float(hin[0]), 2), round(float(hin[1]), 2)],
                  "out": None if hout is None else [round(float(hout[0]), 2), round(float(hout[1]), 2)], "join": "corner" if i in corners else "smooth"})
    return {"type": "path", "subpaths": [{"closed": bool(closed), "nodes": N}], "fill_rule": "nonzero"}


def _cr_poly(P, closed=True, corners=(), n=14):
    return _bez_flatten(_cr_nodes(P, closed, corners), closed, n)


def _poly_of(P, closed=True, corners=()):
    return Polygon(_cr_poly(P, closed, corners)).buffer(0)


def _ribbon_centre(P, wid):
    """a tapered polygon around a polyline. wid: half width at each resampled point (screen units)"""
    T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-9; N_ = np.c_[-T[:, 1], T[:, 0]]
    return np.vstack([P + N_ * wid[:, None], (P - N_ * wid[:, None])[::-1]])


class Shell2(Shell):
    """the hair shell over the new skull (phase 13): the original shell, widened to the construction's head width and given a rounder crown"""
    def __init__(s, spec, q, vol=1.0):
        super().__init__(spec, vol); k = float(q["hw"]) / .352
        s.Wk = [w * k * 1.0 for w in s.Wk]; s.Fk = [f * k * 1.02 for f in s.Fk]; s.Bk = [b * 1.03 for b in s.Bk]
        s.w = PchipInterpolator(s.Yk, s.Wk); s.f = PchipInterpolator(s.Yk, s.Fk); s.b = PchipInterpolator(s.Yk, s.Bk); s._mesh = None; s._mesh_nb = None


def _lock_poly(hs, ctrl, w0, belly=.32, tip=1.2, n=40):
    """a lock: centreline over the drape shell; a leaf-shaped width (widest at the belly, sharp tip): fat masses, not spaghetti (the v1 flaw)"""
    C3 = cr(np.array([hs.drape(*c) for c in ctrl]), 14); cen = resample(hs.scr(C3), n); t = np.linspace(0, 1, n)
    prof = np.interp(t, [0, belly * .5, belly, .62, 1.0], [.12, .72, 1.0, .9, 0.0]) ** (1.0 / tip)
    W_ = (w0 * hs.H * prof) * .5; T_ = np.gradient(cen, axis=0); T_ /= np.linalg.norm(T_, axis=1, keepdims=True) + 1e-9; N_ = np.c_[-T_[:, 1], T_[:, 0]]
    return Polygon(_ribbon_centre(cen, W_)).buffer(0), cen, cen + N_ * W_[:, None], cen - N_ * W_[:, None]


def _lock_edges(P, nm, d, H, lw, hi=None, start=.22):
    """a lock is outlined only below its root, so the roots melt into the cap instead of reading as stuck-on petals"""
    n_ = len(d["cen"]); i0 = int(n_ * start)
    P.K(f"lock_{nm}_e1", d["a"][i0:], "ink", lw(1.3), (.3, .04), .95); P.K(f"lock_{nm}_e2", d["b"][i0:], "ink", lw(1.1), (.3, .04), .95)


HAIR_STYLES = {}


def _hair_long_swept(hs, part, tuck_side):
    """long hair: a parted fringe of fat locks that frames the forehead and stays above the brows (authored Vesna/Mira: lots of forehead, a lock falling across one temple), long side locks hanging outside the cheeks, a mass down the back. The side lock nearest the viewer tucks back as the head turns, so it never crosses the cheek"""
    p = part; k = hs.yaw / max(abs(hs.yaw), 1e-6); tk = float(np.clip((abs(hs.yaw) - 28) / 34, 0, 1))
    fringe = [("fr_a", [(p + 4, -.46, .012), (p + 24, -.41, .012), (p + 46, -.31, .01), (p + 62, -.19, .006), (p + 66, -.13, .002)], .14),
              ("fr_b", [(p + 2, -.42, .012), (p + 18, -.36, .012), (p + 32, -.27, .008), (p + 40, -.18, .003), (p + 42, -.14, .001)], .115),
              ("fr_c", [(p + 1, -.38, .01), (p + 12, -.31, .01), (p + 20, -.23, .004), (p + 23, -.17, .001)], .09),
              ("fl_a", [(p - 3, -.45, .012), (p - 26, -.39, .012), (p - 50, -.27, .01), (p - 64, -.14, .004), (p - 67, -.06, .001)], .13),
              ("fl_b", [(p - 2, -.4, .012), (p - 16, -.33, .01), (p - 28, -.24, .005), (p - 33, -.17, .001)], .09)]
    side = []
    for sg, lbl in ((1, "r"), (-1, "l")):
        nr = (sg == tuck_side)
        def lon(v): return sg * (v + (34 * tk if nr else 0))
        side.append((f"side_{lbl}a", [(lon(60), -.42, -.02), (lon(84), -.2, .008), (lon(92), .02, .05), (lon(92), .26, .07), (lon(88), .56, .09), (lon(80), .84, .1)], .15))
        side.append((f"side_{lbl}b", [(lon(54), -.4, -.02), (lon(78), -.18, .006), (lon(86), .02, .03), (lon(88), .18, .05), (lon(86), .36, .06)], .1))
    back = [("b%d" % i, [(s_ * (lon_ - 14), -.42, -.02), (s_ * lon_, -.14, .04), (s_ * (lon_ + 8), .16, .08), (s_ * min(178, lon_ + 16), .58, .13), (s_ * min(178, lon_ + 28), 1.0, .16), (s_ * min(178, lon_ + 40), yend, .15)], w_)
            for i, (s_, lon_, w_, yend) in enumerate([(1, 104, .3, 1.15), (-1, 104, .3, 1.15), (1, 130, .32, 1.32), (-1, 130, .32, 1.34), (1, 156, .32, 1.42), (-1, 156, .32, 1.42), (1, 178, .34, 1.46)])]
    return dict(fringe=fringe, side=side, back=back, hl=lambda lon: np.interp(lon, [-180, -135, -100, -86, -62, -36, -16, 0, 16, 36, 62, 86, 100, 135, 180], [.3, .16, .06, .0, -.12, -.3, -.37, -.385, -.37, -.3, -.12, .0, .06, .16, .3]), ear_hidden=True)


def _hair_short(hs, part, tuck_side):
    """short masculine crop: an angular fringe of a few wide spikes, clipped sides above the ear, no back mass"""
    p = part
    fringe = [("fr_a", [(p + 2, -.48, .03), (p + 30, -.42, .036), (p + 54, -.34, .028), (p + 70, -.24, .01), (p + 76, -.2, .003)], .16),
              ("fr_b", [(p + 2, -.46, .03), (p + 20, -.38, .032), (p + 38, -.3, .024), (p + 48, -.22, .008), (p + 51, -.19, .002)], .13),
              ("fr_c", [(p, -.42, .028), (p + 10, -.34, .026), (p + 20, -.26, .012), (p + 23, -.2, .002)], .1),
              ("fl_a", [(p - 2, -.48, .03), (p - 22, -.42, .032), (p - 44, -.32, .02), (p - 58, -.23, .006), (p - 62, -.19, .002)], .14),
              ("fl_b", [(p - 2, -.44, .03), (p - 16, -.37, .03), (p - 28, -.26, .01), (p - 32, -.2, .002)], .1)]
    side = []
    for sg, lbl in ((1, "r"), (-1, "l")):
        side.append((f"side_{lbl}a", [(sg * 92, -.34, .02), (sg * 100, -.2, .025), (sg * 104, -.06, .02), (sg * 102, .02, .01)], .15))
    back = [("b%d" % i, [(s_ * lon_, -.32, .012), (s_ * (lon_ + 6), -.1, .02), (s_ * (lon_ + 8), .14, .018), (s_ * (lon_ + 9), .26, .006)], .22) for i, (s_, lon_) in enumerate([(1, 150), (-1, 150), (1, 175)])]
    return dict(fringe=fringe, side=side, back=back, hl=lambda lon: np.interp(lon, [-180, -130, -104, -92, -72, -44, -18, 0, 18, 44, 72, 92, 104, 130, 180], [.22, .1, -.08, -.14, -.24, -.33, -.39, -.4, -.39, -.33, -.24, -.14, -.08, .1, .22]), ear_hidden=False)


def _hair_bun(hs, part, tuck_side):
    """pulled back from a soft centre part into a low knot: an older woman's formal hair; the forehead and ears stay clear"""
    locks = [("sw_%d" % i, [(sg * 8, -.47, .018), (sg * (24 + i * 10), -.46 + .03 * i, .02), (sg * (56 + i * 14), -.42 + .05 * i, .024), (sg * (112 + i * 12), -.3 + .05 * i, .028)], .16) for i, sg in enumerate([1, 1, -1, -1, 1, -1])]
    back = [("b%d" % i, [(s_ * lon_, -.3, .05), (s_ * (lon_ + 8), -.05, .08), (s_ * (lon_ + 8), .12, .06)], .34) for i, (s_, lon_) in enumerate([(1, 140), (-1, 140), (1, 170)])]
    bun = True
    return dict(fringe=locks, side=[], back=back, hl=lambda lon: np.interp(lon, [-180, -130, -104, -90, -62, -36, -16, 0, 16, 36, 62, 90, 104, 130, 180], [.3, .16, .02, -.06, -.2, -.33, -.4, -.42, -.4, -.33, -.2, -.06, .02, .16, .3]), ear_hidden=False, bun=bun)


HAIR_STYLES.update(long_swept=_hair_long_swept, short=_hair_short, bun=_hair_bun)


def build_head2(spec, notch=None, painter=None, neck_only_to=None):
    """one head from the construction (phase 13): {name, at, h, yaw, pitch, roll, character, expression, gaze_at, palette, hair, guides, view_overrides, look_at_viewer, neck_lean, collar}. Returns (ops, meta)"""
    import construct as CN, expression as EX
    spec = copy.deepcopy(spec); name = spec["name"]; H = float(spec["h"]); yaw = float(spec.get("yaw", 0.0)); pitch = float(spec.get("pitch", 0.0)); roll = float(spec.get("roll", 0.0))
    P = painter or Painter(dict(spec, palette=dict(HEAD_PALETTE, **spec.get("palette", {})))); P.pal = dict(HEAD_PALETTE, **P.pal) if painter is None else P.pal
    q = CN.character_system(spec.get("character")); r = EX.resolve(spec.get("expression"))
    if q.get("palette"): P.pal.update(q["palette"])
    if spec.get("palette") and _is_volume_hair(_hair_of(spec)): P.pal.update(spec["palette"])     # with volume hair the op's own palette wins over the character's (phase 14: Kai's colours on a borrowed character)
    P.cmap = {k: f"{name}__{k}" for k in P.pal}
    ctl = r["controls"]; F = CN.HeadForm(q, spec["at"], H, yaw, pitch, roll, overrides=spec.get("view_overrides"), jaw_drop=ctl["jaw_drop"], cheek_lift=ctl["cheek"], soft_far=int(spec.get("_engine_level", 1)) >= 2)
    ay = F.ay; forms = {"H": H, "at": spec["at"], "yaw": yaw, "pitch": pitch, "roll": roll, "character": q.get("name"), "q": {k: q[k] for k in CN.FORM_FEATURES}}
    lw = lambda v: float(v) * H / 262.0
    P.op("palette", colors={P.cmap[k]: v for k, v in P.pal.items()})
    light = np.array(spec.get("light", [-.62, -.62]), float); light = light / (np.linalg.norm(light) + 1e-9)
    # ---- outline
    outl = np.array([F.out[n] for n in CN.OUT_ORDER]); corners = {CN.OUT_ORDER.index("chin")}
    prof_c = F.profile > .3
    if prof_c or F.t_nose > .4:
        for nm in ("nt_f", "lm_f", "chk_f", "nu_f"): corners.add(CN.OUT_ORDER.index(nm))
    nodes = _cr_nodes(outl, True, corners); face_path = _path_op(nodes, True, CN.OUT_ORDER, corners)
    face_poly = Polygon(_bez_flatten(nodes)).buffer(0); face_poly = max(polys(face_poly), key=lambda p_: p_.area) if polys(face_poly) else face_poly
    forms["face_poly_area"] = float(face_poly.area)
    # ---- neck: from behind the jaw, down to the notch, leaning where the shoulders are
    near_s = F.near; ax_neck = _head_to_neck(F, q, spec, notch)
    neck_poly, neck_front, neck_back, base_c = ax_neck
    forms["neck_base"] = list(map(float, base_c)); forms["notch"] = forms["neck_base"]
    # hair construction
    hspec = _hair_of(spec)
    vol = _is_volume_hair(hspec)     # phase 14: hair as constructed volume (hair.py); a hair spec with no engine key keeps the phase 13 path, byte for byte
    if vol:
        import hair as HR
        FR, model, style = _volume_model(spec, hspec, q, F, H, yaw, pitch, roll)
    if not vol:
        hs = Shell2({"at": spec["at"], "h": H, "yaw": yaw, "pitch": pitch, "roll": roll}, q, hspec.get("volume", 1.0))
        style = HAIR_STYLES[hspec.get("style", "long_swept")](hs, float(hspec.get("part", -20.0)), int(F.near))
        ys, th, Vh, Ph, Nh = hs.mesh(); lons = np.degrees(th); hl = style["hl"]
        capf = np.minimum(np.array([[float(hl(lons[k])) - ys[j] for k in range(len(lons))] for j in range(len(ys))]), Nh[..., 2] + .02)
        cap = smooth_geom(iso_region(capf, hs.at + hs.H * Ph[..., :2], sigma=1.2), 1.2)
        def mk(table, **kw):
            out = {}
            for nm, c, w in table:
                g, cen, a_, b_ = _lock_poly(hs, c, w * float(hspec.get("lock_w", 1.0)), **kw); out[nm] = dict(poly=smooth_geom(g, .9), cen=cen, a=a_, b=b_)
            return out
        frl, sdl, bkl = mk(style["fringe"]), mk(style["side"], belly=.42), mk(style["back"], belly=.5, tip=1.5)
        far_lbl = "r" if F.far > 0 else "l"
        far_side = {nm: d for nm, d in sdl.items() if ay > 16 and nm.startswith(f"side_{far_lbl}")}      # past a slight turn, the far side's hair passes behind the face
        sdl = {nm: d for nm, d in sdl.items() if nm not in far_side}
    # ---- back hair
    P.use("hair_back")
    if vol:
        HR.paint_back(P, FR, model, lw, light)
    backm = None if vol else unary_union([d["poly"] for d in bkl.values()] + [hs.silhouette()]).buffer(.05 * H).buffer(-.05 * H) if bkl else hs.silhouette()
    if not vol:
        P.S("back_mass", smooth_geom(backm, 1.4), "hair_deep", line="ink", w=lw(1.6))
        for i, (nm, d) in enumerate(sorted(bkl.items())):
            P.S(f"lock_{nm}", d["poly"], "hair_dk" if i % 2 else "hair", line="ink", w=lw(1.1)); P.K(f"lock_{nm}_e", d["cen"][4:-6], "hair_deep", lw(1.2), (.1, .1), .6)
        if style.get("bun"):
            c = hs.scr(np.array([0.0, -.02, -.46]) if ay < 150 else np.array([0.0, -.02, -.46])); bun = Point(*c).buffer(.17 * H)
            P.S("lock_b_bun", bun, "hair", line="ink", w=lw(1.4)); P.S("lock_b_bun_sh", bun.difference(affinity.translate(bun, light[0] * .08 * H, light[1] * .08 * H)), "hair_deep", clip=P.id("lock_b_bun"), o=.7)
            P.K("lock_bb_e", _circle_arc(c, .17 * H, 30, 220), "hair_lit", lw(1.2), (.2, .2), .7)
        for nm, d in far_side.items():
            P.S(f"lock_{nm}", d["poly"], "hair", line="ink", w=lw(1.1)); P.S(f"lock_{nm}_sh", shadow_of(d["poly"], .02 * H, light), "hair_deep", clip=P.id(f"lock_{nm}"), o=.55)
    # ---- neck
    P.use("body")
    P.S("neck", neck_poly, "skin")
    P.K("neck_line_f", neck_front, "ink", lw(1.3), (.03, .3)); P.K("neck_line_b", neck_back, "ink", lw(1.3), (.03, .3))
    head_cast = affinity.translate(face_poly, -light[0] * .08 * H, (-light[1] * .1 + .02) * H).buffer(.02 * H)
    P.S("neck_cast", head_cast, "skin_shade", clip=P.id("neck"), o=1.0)
    P.S("neck_side", shadow_of(neck_poly, .06 * H, np.array([light[0], .1, 0])), "skin_shade", clip=P.id("neck"), o=.7)
    if spec.get("collar", True) and notch is None:   # a simple bust so the head reads as a person (a boat-neck band), never bare shoulders on a neutral study
        _bust(P, F, q, spec, base_c, lw)
    # ---- ears (under the skull edge, over the back hair)
    P.use("head")
    def draw_ears():
        if style.get("ear_hidden") and (ay < 30 or vol): return
        for side, e in F.ears.items():
            ear = _ear_shape(F, e, q, side)
            if ear is None: continue
            suffix = "" if side == F.near else "_b"
            P.S("ear" + suffix, ear, "skin", line="ink", w=lw(1.2)); P.K("ear_inner" + suffix, _ear_inner(F, e, q, side), "skin_shade", lw(1.7), (.1, .25))
            forms.setdefault("ear_c", {})[str(side)] = [float(x) for x in ear.centroid.coords[0]]; forms["ear"] = [float(x) for x in ear.centroid.coords[0]]
    if ay < 12: draw_ears()      # front: the ears sit behind the skull edge
    # ---- the face
    iid = P.id("face")
    P.op("shape", layer=P.layer, id=iid, shape=face_path, fill=P.c("skin"), line=lw(1.7), line_color=P.c("ink"), opacity=1.0)
    _face_light_shadow(P, F, q, face_poly, light, ctl, H, lw)
    if ay >= 12: draw_ears()     # turned: the near ear is on the side plane, in front of the face shape; the hair cap still covers its top
    # ---- features
    P.use("features")
    _nose(P, F, q, ctl, light, H, lw); _mouth(P, F, q, r, light, H, lw)
    gaze_info = {}
    for side, e in sorted(F.eyes.items()):
        gaze_info[side] = _eye(P, F, q, r, e, spec, light, H, lw, forms)
    forms["gaze"] = {("l" if k < 0 else "r"): v for k, v in gaze_info.items()}
    _brows(P, F, q, r, H, lw, forms)
    if float(q.get("wrinkle", 0.0)) > .05: _age_lines(P, F, q, H, lw)
    # blush, cheek crease, the warmth of the cheek
    _blush_and_creases(P, F, q, ctl, r, H, lw)
    # ---- hair over the face
    P.use("hair_front")
    if vol:
        HR.paint_front(P, FR, model, lw, light, P.id("face")); forms["hair"] = HR.report(model, FR); _hair_meta.update(model=model, FR=FR)
    else:
        fringe_all = unary_union([cap] + [d["poly"] for d in frl.values()] + [d["poly"] for d in sdl.values()])
        cast = affinity.translate(fringe_all, -light[0] * .022 * H, -light[1] * .03 * H)
        P.S("bang_cast", cast.difference(fringe_all), "skin_shade", clip=P.id("face"), o=.92)
        # the side locks are behind the cap and the fringe
        for nm, d in sdl.items():
            P.S(f"lock_{nm}", d["poly"], "hair_mid" if nm.endswith("a") else "hair")
            P.S(f"lock_{nm}_sh", shadow_of(d["poly"], .02 * H, light), "hair_deep", clip=P.id(f"lock_{nm}"), o=.55)
            _lock_edges(P, nm, d, H, lw)
        P.S("hair_cap", cap, "hair", line="ink", w=lw(1.6))
        P.S("cap_shade", hs.shade_region(.2, L=np.array([light[0], light[1], .56]) / np.linalg.norm([light[0], light[1], .56])), "hair_deep", clip=P.id("hair_cap"), o=.6)
        if False:   # (the band left a hard rectangular fragment by the temple in 3/4; removed, the lock highlights carry the sheen)
            Hh = np.array([light[0], light[1], 1.56]); Hh /= np.linalg.norm(Hh); dh2 = Nh[..., 0] * Hh[0] + Nh[..., 1] * Hh[1] + Nh[..., 2] * Hh[2]
            ringf = np.minimum.reduce([dh2 - .9, Nh[..., 2], Vh[..., 1] + .42, -.14 - Vh[..., 1]])
            P.S("cap_ring", iso_region(ringf, hs.at + hs.H * Ph[..., :2], sigma=1.0), "hair_mid", clip=P.id("hair_cap"), o=.8)
        for nm, d in frl.items():
            P.S(f"lock_{nm}", d["poly"], "hair")
            P.S(f"lock_{nm}_sh", shadow_of(d["poly"], .018 * H, light), "hair_deep", clip=P.id(f"lock_{nm}"), o=.5)
            _lock_edges(P, nm, d, H, lw)
            c_ = d["cen"]; n_ = len(c_); P.S(f"lock_{nm}_hi", Polygon(_ribbon_centre(c_[int(n_ * .18):int(n_ * .5)], (.012 * H) * np.sin(np.linspace(0, np.pi, int(n_ * .5) - int(n_ * .18))) + .001)).buffer(0), "hair_lit", clip=P.id(f"lock_{nm}"), o=.75)
    forms["expression"] = r["intent"]; forms["controls"] = {k: round(v, 3) for k, v in ctl.items()}
    forms["identity"] = {"view": F.ratios(), "margin": F.contains_feature_margin()}
    forms["eyes"] = forms.get("eyes", {})
    forms["expr_resolved"] = r
    forms["gaze_at"] = spec.get("gaze_at")
    forms["anchors"] = _head_anchors(F)
    if spec.get("guides"): _guides(P, q, F, spec)
    out_meta = {"forms": forms, "items": [o.get("id") for o in P.ops if o.get("id")], "q": q, "F": F}
    if vol: out_meta["hair_model"] = _hair_meta.get("model"); out_meta["hair_frame"] = _hair_meta.get("FR")
    return P.ops, out_meta


_hair_meta = {}


def _head_anchors(F):
    """head.NAME.* for refs (the names refs.HEAD_ANCHORS reads; l/r = image left/right), on the screen from the construction"""
    out = {}
    def put(k, p): out[k] = [round(float(p[0]), 3), round(float(p[1]), 3)]
    for k, n in (("crown", "crown"), ("chin", "chin")):
        if n in F.out: put(k, F.out[n])
    lab = {-1: "l", 1: "r"}
    for side, e in F.eyes.items():
        lb = lab[side]; c = np.asarray(e["scr"], float); hw = float(e["a"]) * float(e["wk"]) * F.H; put(f"eye_{lb}", c)
        put(f"eye_{lb}.outer", c + [side * hw, 0.0]); put(f"eye_{lb}.inner", c - [side * hw, 0.0]); put(f"eye_{lb}.top", c - [0.0, hw * .55]); put(f"eye_{lb}.bottom", c + [0.0, hw * .55])
    put("nose_tip", F.scr(F.A["nose"])[0] if np.ndim(F.scr(F.A["nose"])) == 2 else F.scr(F.A["nose"]))
    mc = F.scr(F.A["mouth"]); mc = mc[0] if np.ndim(mc) == 2 else mc; put("mouth_c", mc); mw = float(F.q["mouth_w"]) * F.H
    put("mouth_l", np.asarray(mc) - [mw, 0.0]); put("mouth_r", np.asarray(mc) + [mw, 0.0])
    return out


def _write_head_anchors(st, name, forms):
    for k, v in (forms.get("anchors") or {}).items(): st.anchors[f"head.{name}.{k}"] = (float(v[0]), float(v[1]))


def _hair_of(spec):
    """the hair spec, with the level-2 default: a new document's head has volume hair unless it says "engine": "legacy". No level key (a direct build_head2 call) keeps the phase 13 path."""
    h = dict(HAIR2, **(spec.get("hair") or {}))
    if int(spec.get("_engine_level", 1)) >= 2 and "engine" not in h: h["engine"] = "volume"
    return h


def _is_volume_hair(hspec):
    """phase 14 hair: asked for with hair.engine == "volume", or by a style only that engine knows (curly, coily, locs, braids, bob, ponytail, pixie, curtain, spiky)"""
    import hair as HR
    return hspec.get("engine") == "volume" or hspec.get("style") in HR.VOLUME_ONLY


def _volume_model(spec, hspec, q, F, H, yaw, pitch, roll):
    import hair as HR
    st_name = HR.canon(hspec.get("style", "long_swept")); hs2 = dict(hspec, style=st_name, _level=int(spec.get("_engine_level", 1)))
    if "part" not in (spec.get("hair") or {}): hs2["part"] = HR.DEFAULT_PART.get(st_name, 0.0)
    for k, v in (spec.get("overrides") or {}).items():      # an `update` aimed at one lock item arrives here: its parameters go to the lock, everything derived from it rebuilds
        if isinstance(k, str) and k.startswith(spec["name"] + "_lk_"):
            hs2.setdefault("locks", {}); m = k[len(spec["name"]) + 4:]
            hs2["locks"][HR.lock_of_part(m)] = dict(hs2["locks"].get(HR.lock_of_part(m), {}), **v)
    FR = HR.Scalp(spec["at"], H, yaw, pitch, roll, q, HR.volume_of(st_name, hspec), hair=hs2)
    from shapely.geometry import Polygon as _Pg
    model = HR.build(FR, hs2, HR.STYLES[st_name], spec["name"], face=_Pg(F.poly()).buffer(0))
    return FR, model, {"ear_hidden": model["ear_hidden"]}


def _circle_arc(c, r, a0, a1):
    return np.array([[c[0] + r * math.cos(math.radians(a)), c[1] + r * math.sin(math.radians(a))] for a in np.linspace(a0, a1, 18)])


def _head_to_neck(F, q, spec, notch):
    """the neck: where it leaves the skull is tied to the view: under the jaw in front, under the occipital in back; it then meets the notch. Returns (polygon, front edge, back edge, base centre)"""
    H = F.H; w = float(q["neck_w"]); at = F.at; yaw = F.yaw; ay = F.ay; s_ = F.fsign
    if notch is None:
        base = at + np.array([0.0, (.5 + float(q["neck_len"])) * H]) + np.array(spec.get("neck_lean", [0.0, 0.0])) * H
    else: base = np.asarray(notch, float)
    # head-end of the neck (posed head units): the front edge comes out from under the jaw (toward the facing side), the back edge from the skull base behind the ear
    front_x = s_ * float(np.interp(ay, [0, 35, 62, 90], [w, w + .05, .17, .2]))
    back_x = -s_ * float(np.interp(ay, [0, 35, 62, 90], [w, w + .015, .24, .3]))
    if ay < 1e-6: front_x = -w; back_x = w; 
    y_top = float(np.interp(ay, [0, 35, 62, 90], [.31, .3, .25, .2])) + float(q["chin_y"]) - .5
    ftop = F.scr((front_x, y_top + .1 * math.sin(math.radians(F.pitch))))
    btop = F.scr((back_x, y_top - .06 + .1 * math.sin(math.radians(F.pitch))))
    fp = 1 if ftop[0] > btop[0] else -1
    b_w = w * 1.28 * H
    bl = base + np.array([fp * b_w, -.02 * H]); br = base - np.array([fp * b_w, .02 * H])
    def side_(top, bot):
        mid = (top + bot) / 2 + np.array([(bot[0] - top[0]) * .15, 0])
        return cr(np.array([top, (top * .6 + bot * .4) + np.array([-(top[0] - bot[0]) * .05, 0]), mid, bot]), 8)
    fe = side_(ftop, bl); be = side_(btop, br)
    ring = np.vstack([fe, base[None] + np.array([[0, .02 * H]]), be[::-1]])
    return Polygon(ring).buffer(0), fe, be, base


def _bust(P, F, q, spec, base_c, lw):
    """a plain bust so the head has something to sit on: shoulders tapered out of the neck, covered by a collar band (boat neck)"""
    H = F.H; b = np.asarray(base_c, float); sw = float(q.get("shoulder_w", .78 if q["sex"] == "f" else .96)); y_s = b[1] + .13 * H
    x_c = b[0] + float(np.interp(F.yaw, [-90, 0, 90], [.04, 0, -.04])) * H
    L_ = np.array([[x_c - sw * H, y_s + .34 * H], [x_c - sw * H, y_s + .18 * H], [x_c - sw * .78 * H, y_s + .04 * H], [x_c - .34 * H, y_s - .08 * H], [b[0] - float(q["neck_w"]) * 1.2 * H, b[1] - .02 * H]])
    Ri = np.array([[x_c + sw * H, y_s + .34 * H], [x_c + sw * H, y_s + .18 * H], [x_c + sw * .78 * H, y_s + .04 * H], [x_c + .34 * H, y_s - .08 * H], [b[0] + float(q["neck_w"]) * 1.2 * H, b[1] - .02 * H]])
    C_L = cr(L_, 8); C_R = cr(Ri, 8)
    shoulders = Polygon(np.vstack([C_L, C_R[::-1]])).buffer(0)
    colr = spec.get("collar_color", "dress")
    P.S("torso", shoulders, "skin", line="ink", w=lw(1.4)); P.S("torso_shade", shadow_of(shoulders, .05 * H), "skin_shade", clip=P.id("torso"), o=.6)
    nl = np.array([[x_c - sw * H - 2, y_s + .05 * H], [b[0] - .52 * H, b[1] + .08 * H], [b[0] - .26 * H, b[1] + .1 * H], [b[0], b[1] + .135 * H], [b[0] + .26 * H, b[1] + .1 * H], [b[0] + .52 * H, b[1] + .08 * H], [x_c + sw * H + 2, y_s + .05 * H]])
    nl_c = cr(nl, 8); P.S("dress", Polygon(np.vstack([nl_c, [[x_c + sw * H + 40, y_s + .8 * H], [x_c - sw * H - 40, y_s + .8 * H]]])).buffer(0), colr, line="ink", w=lw(1.5))


def _ear_shape(F, e, q, side):
    H = F.H; top = e["top"]; bot = e["bot"]; k = e["k"] * float(q["ear_size"]); out = side * 1.0
    if F.ay > 12 and side != F.near: return None
    cx = (top[0] + bot[0]) / 2; ht = float(bot[1] - top[1]); w_ = .082 * k
    ox = out   # the outer side of the ear points away from the face on the screen
    pts = np.array([[cx - ox * .006, top[1] + .02], [cx + ox * w_ * .55, top[1] - .012], [cx + ox * w_, top[1] + .04], [cx + ox * w_ * .9, top[1] + ht * .5], [cx + ox * w_ * .35, top[1] + ht * .84], [cx - ox * .012, top[1] + ht * .96], [cx - ox * .03, top[1] + ht * .6]])
    return Polygon(F.scr(_cr_poly(pts, True))).buffer(0)


def _ear_inner(F, e, q, side):
    top = e["top"]; bot = e["bot"]; k = e["k"] * float(q["ear_size"]); cx = (top[0] + bot[0]) / 2; ht = float(bot[1] - top[1]); w_ = .058 * k; ox = side
    pts = np.array([[cx + ox * w_ * .1, top[1] + .03], [cx + ox * w_ * .9, top[1] + .05], [cx + ox * w_ * .8, top[1] + ht * .5], [cx + ox * w_ * .15, top[1] + ht * .7]])
    return F.scr(_cr_poly(pts, False))


def _face_light_shadow(P, F, q, face_poly, light, ctl, H, lw):
    """the authored faces get their form from one clean plane of shadow down the turned-away side of the face, a lit cheek and very few other marks"""
    side_shadow = -np.sign(light[0]) or 1          # image side the shadow falls on
    facing_away = side_shadow * F.fsign            # +: the shadow falls on the far side (the side turned away); -: it falls on the near side plane
    base = .07 + (.04 if facing_away < 0 else 0) * min(1, F.ay / 35)
    if F.ay > 62: base = .1 + .03 * (facing_away < 0)
    d = (base + .02 * float(q.get("gonion", 0))) * H
    sh = face_poly.difference(affinity.translate(face_poly, light[0] * d * 1.05, light[1] * d * .32))
    # the shade should run down from the temple but stay off the forehead edge: cut it off above the brow line of the shadow side, near the hairline: a plane change, not a rim
    hi = F.scr((0, float(q["brow_y"]) - .08))[1] if abs(F.roll) < 1e-6 else F.at[1] - .34 * H
    P.S("face_shade", sh, "skin_shade", clip=P.id("face"), o=.95)
    if F.pitch < -6:   # the under-plane of the jaw shows when the head tips up
        jaw = F.out["cs_f"] * .5 + F.out["cs_n"] * .5
        P.S("under_jaw", face_poly.difference(affinity.translate(face_poly, 0, -.022 * H * (-F.pitch / 20))), "skin_deep", clip=P.id("face"), o=.5)
    if F.pitch > 6:   # looking down: the socket and bridge of the forehead catch less light, a soft top plane on the cheek
        pass
    # a lit plane on the light side of the face (cheekbone to temple): the soft shape the authored faces use
    side = int(-side_shadow)
    if F.ay < 70 or side == F.near:
        Yc = float(q["eye_y"]) + .12; Xc = side * (float(q["hw"]) * .58) if F.ay < 40 else F.near * .28
        c = F.point(Xc, Yc)
        pass     # (the lit cheek shape read as a sticker against the flat skin: removed; the shadow plane alone carries the form, as the authored faces do)


def _nose(P, F, q, ctl, light, H, lw):
    nz = float(q["nose_size"]); nl = float(q["nose_len"]); N = F.A["nose"]; ay = F.ay; sgn = F.fsign; drk = -1 if light[0] > 0 else 1
    tip = F.scr(N)
    if F.t_nose >= .7:     # the nose is the contour: only a nostril hint inside
        nos = F.scr(N + np.array([-sgn * .035 * nz, .032, 0])); P.K("nose_nostril", [nos + np.array([-sgn * .006, .0]) * H, nos, nos + np.array([sgn * .018, -.006]) * H], "skin_line", lw(1.1), (.2, .3), .8)
        return
    # nose bridge wedge: from the brow toward the tip on the far side of the axis, a thin triangle of shadow (Vesna's wedge) plus a tick under the tip
    d = F.fsign if ay > 4 else drk
    top = F.scr(F.A["nose_top"]); wedge_top = top + (tip - top) * np.array([.66, .66])
    w_ = .025 * nz * H
    pts = [wedge_top, wedge_top + (tip - wedge_top) * .5 + np.array([d * w_ * .55, 0]), tip + np.array([d * w_, .002 * H]), tip + np.array([d * w_ * .25, .018 * H]), tip + np.array([-d * .004 * H, .016 * H])]
    P.S("nose_shade", Polygon(_cr_poly(np.array(pts), True)).buffer(0), "skin_shade", clip=P.id("face"), o=.85)
    k = 1 - .35 * F.t_nose
    u = F.scr(N + np.array([-.02 * sgn, .017, 0]))
    P.K("nose_tip", [u + np.array([-sgn * .018 * k, -.002]) * H, u + np.array([0, .004]) * H, u + np.array([sgn * .015, -.006]) * H], "skin_line", lw(1.05), (.3, .3), .9)
    if ctl["nose_wrinkle"] > .15: P.K("nose_wrinkle1", [tip + np.array([-.03, -.05]) * H, tip + np.array([.0, -.065]) * H, tip + np.array([.03, -.05]) * H], "skin_line", lw(1.0), (.3, .3), .6 * ctl["nose_wrinkle"])
    if float(q.get("wrinkle", 0)) > .4:
        P.K("nose_side", [tip + np.array([d * .03 * H, -.012 * H]), tip + np.array([d * .04, -.005]) * H], "skin_line", lw(.9), (.3, .3), .5)


def _mouth(P, F, q, r, light, H, lw):
    """the mouth is drawn in head units around its anchor, compressing the far side; an open mouth has a dark cavity bounded by the lips with teeth along the top and a tongue on the floor"""
    import expression as EX, construct as CN
    near = CN._cheat("mouth_near", F.ay, F.ov); far = CN._cheat("mouth_far", F.ay, F.ov)
    if F.profile > .5: return _mouth_profile(P, F, q, r, light, H, lw)
    mc = EX.mouth_curves(r, q, near, far, near_side=F.near)
    M = F.A["mouth"]
    def L_(pts, closed=False, corners=()): return F.scr(np.array([[M[0] + x, M[1] + y] for x, y in pts]))
    lipc = "lip" if q.get("lip_color", 1) > .5 else "skin_deep"
    if not mc["open"]:
        li = L_(mc["line"]); up = L_(mc["upper"]); lo = L_(mc["lower"])
        Cl = _cr_poly(li, False, ()); Cu = _cr_poly(up, False); Clo = _cr_poly(lo, False)
        u_p = Polygon(np.vstack([Cl, Cu[::-1]])).buffer(0); l_p = Polygon(np.vstack([Cl, Clo[::-1]])).buffer(0)
        if q.get("lip_color", 1) > .5:
            P.S("lip_upper", u_p, "lip", o=.92); P.S("lip_lower", l_p, "lip_lit", o=.95)
            P.S("lip_lower_shade", l_p.difference(affinity.translate(l_p, 0, -.012 * H)), "lip", o=.55)
        else:
            P.S("lip_lower", l_p, "skin_shade", o=.55)
        col = "lip_dark" if q.get("lip_color", 1) > .5 else "skin_line"
        P.K("mouth_line", Cl, "ink" if q.get("lip_color", 1) > .5 else col, lw(1.15), (.04, .08))
        if abs(mc["smile"]) > .1:
            for lbl, (cx, cy) in zip("lr", mc["corners"]):
                pass
        if q.get("lip_color", 1) > .5:
            Cc = Clo[len(Clo) // 3: len(Clo) * 2 // 3]; c_ = Cc + np.array([[0, -.016 * H]]); P.K("lip_high", c_, "white", lw(1.3), (.3, .3), .55)
        # the little shadow under the lower lip gives the muzzle a form
        sb = Clo[len(Clo) // 4: len(Clo) * 3 // 4] + np.array([[0.0, .018 * H]]); P.K("mouth_shade", sb, "skin_shade", lw(1.6), (.4, .4), .7)
    else:
        top = _cr_poly(L_(mc["top"]), False); bot = _cr_poly(L_(mc["bottom"]), False)
        cav = Polygon(np.vstack([top, bot])).buffer(0)
        P.S("mouth_int", cav, "mouth_dark", line="ink", w=lw(1.0))
        cav_id = P.id("mouth_int")
        if mc["tongue"] is not None:
            tg = Polygon(_cr_poly(L_(mc["tongue"]), False)).buffer(0)
            P.S("tongue", tg, "tongue", clip=cav_id)
        if mc["teeth"] is not None:
            T_ = L_(mc["teeth"]); P.S("teeth", Polygon(T_).buffer(0).intersection(cav), "teeth")
        up_c = _cr_poly(L_(mc["up_lip"]), False); lo_c = _cr_poly(L_(mc["lo_lip"]), False)
        if q.get("lip_color", 1) > .5:
            P.S("lip_upper", Polygon(np.vstack([up_c, top[::-1]])).buffer(0), "lip", o=.95)
            P.S("lip_lower", Polygon(np.vstack([lo_c, bot[::-1]])).buffer(0), "lip_lit", o=.95)
        else:
            P.K("lip_rim_lo", lo_c[len(lo_c)//4:len(lo_c)*3//4], "skin_shade", lw(1.2), (.3, .3), .8)
        P.K("mouth_edge_t", top, "ink", lw(1.1), (.04, .06)); P.K("mouth_edge_b", bot, "ink", lw(1.1), (.04, .06))
        sb = lo_c[len(lo_c) // 4: len(lo_c) * 3 // 4] + np.array([[0.0, .012 * H]]); P.K("mouth_shade", sb, "skin_shade", lw(1.6), (.4, .4), .7)


def _mouth_profile(P, F, q, r, light, H, lw):
    """in profile the mouth is a wedge cut in from the facial line, not a compressed front mouth: separately authored"""
    ctl = r["controls"]; open_ = float(ctl["mouth_open"]); sm = float(r["side"]["l" if F.near < 0 else "r"]["smile"]); s_ = F.fsign
    lm = F.out3["lm_f"]; c0 = F.scr(lm)
    depth = (float(q["mouth_w"]) * 1.15 + .012 * max(sm, 0)) * s_
    corner = F.scr(lm + np.array([-depth, -.018 * sm, 0]))
    if open_ < .06:
        li = np.array([c0, (c0 + corner) / 2 + np.array([0, .004 * H]), corner])
        if q.get("lip_color", 1) > .5:
            lu = F.scr(F.out3["lu_f"] + np.array([-s_ * .012, .006, 0])); ll = F.scr(F.out3["ll_f"] + np.array([-s_ * .014, -.006, 0]))
            P.S("lip_upper", Polygon(_cr_poly(np.array([c0, corner, lu]), True)).buffer(0), "lip", clip=P.id("face"), o=.9)
            P.S("lip_lower", Polygon(_cr_poly(np.array([c0, ll, corner]), True)).buffer(0), "lip_lit", clip=P.id("face"), o=.95)
        P.K("mouth_line", _cr_poly(li, False), "ink", lw(1.15), (.05, .05))
    else:
        drop = .11 * open_ * H
        low = c0 + np.array([s_ * -.004 * H, drop]); corner2 = corner + np.array([0, drop * .35])
        cav = Polygon(_cr_poly(np.array([c0, corner, corner2, low]), True, {0, 3})).buffer(0)
        P.S("mouth_int", cav, "mouth_dark", clip=P.id("face"), line="ink", w=lw(.9))
        if ctl["teeth"] > .1:
            P.S("teeth", Polygon(np.array([c0, corner + np.array([0, drop * .05]), corner + (c0 - corner) * .25 + np.array([0, .02 * H]), c0 + np.array([-s_ * .004 * H, .016 * H])])).buffer(0).intersection(cav), "teeth")
        P.K("mouth_edge_t", [c0, (c0 + corner) / 2 + np.array([0, -.002 * H]), corner], "ink", lw(1.1), (.05, .05))
        P.K("mouth_edge_b", [corner2, (corner2 + low) / 2 + np.array([0, .003 * H]), low], "ink", lw(1.1), (.05, .05))


def _eye(P, F, q, r, e, spec, light, H, lw, forms):
    import expression as EX
    side = e["side"]; lbl = "l" if side < 0 else "r"; a = e["a"]; wk = e["wk"]
    prof = F.profile * (1 if not e["far"] else 0)
    # the eye's frame: u outward along the tilted eye axis, foreshortened, v down
    tilt = math.radians(float(q["eye_tilt"])); c_t, s_t = math.cos(tilt), math.sin(tilt); ax = F.far if e["far"] else F.near; ax = side
    C = e["anchor"]
    def EL(u, v):
        # u points to the outer corner of this eye: +side on the screen (X sign) for the near eye; the far eye outer corner is +far = side. Tilted up at the outer corner.
        xoff = u * a * wk; yoff = v * a
        return F.scr(np.array([C[0] + side * xoff * c_t + 0 * yoff, C[1] + yoff - xoff * s_t]))
    # gaze: from a world target or the expression's own, plus the 'look at the viewer' habit: a 3/4 head whose eyes follow the head reads as absent
    gaze_at = spec.get("gaze_at"); gdeg = None
    if gaze_at is not None:
        tg = gaze_at[:2]; depth = float(gaze_at[2]) if len(gaze_at) > 2 else 1.1
        gdeg = EX.gaze_angles(e["scr"], tg, H, F.yaw, F.pitch, F.roll, depth)
    if gdeg is None:
        gx, gy = r["gaze"]; lv = float(spec.get("look_at_viewer", .55))
        gdeg = (float(np.clip(gx * EX.GAZE_MAX[0] - math.degrees(math.asin(np.clip(math.sin(math.radians(F.yaw)) * lv, -1, 1))), -EX.GAZE_MAX[0], EX.GAZE_MAX[0])), float(np.clip(gy * EX.GAZE_MAX[1] - F.pitch * .3, -EX.GAZE_MAX[1], EX.GAZE_MAX[1])))
    gu = gdeg[0] * side      # gaze x in this eye's outward frame
    up, lo, closure = EX.eye_opening(r, side, prof, q, (gdeg[0], gdeg[1]))
    Up = _cr_poly(np.array([EL(u, v) for u, v in up]), False); Lo = _cr_poly(np.array([EL(u, v) for u, v in lo]), False)
    E_ = Polygon(np.vstack([Up, Lo[1:-1]])).buffer(0)
    if E_.is_empty or E_.area < 1: E_ = LineString(np.vstack([Up, Lo])).buffer(.5)
    E_ = max(polys(E_), key=lambda p_: p_.area)
    eyeid = f"eye_{lbl}"
    closed_all = closure > .78 or E_.area < .002 * H * H
    rx0, ry0 = float(q["iris"]) * a * wk, float(q["iris"]) * a * float(q.get("iris_tall", 1.42))
    ku, kv = 1.0 / wk, 1.0   # iris shift in the foreshortened frame
    cu, cv, rx, ry = EX.iris_in_socket(gu, gdeg[1], a, 1, float(q["iris"]) / 1.0, float(q["iris"]) * float(q.get("iris_tall", 1.42)), u0=.03 - .15 * prof, v0=.06)
    # iris in eye-local: shift scaled by the visible width
    def Se(cuu, cvv, kx=1.0, ky=1.0):
        return Polygon(np.array([EL(cuu + kx * rx * math.cos(t), cvv + ky * ry * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 44)])).buffer(0)
    iris = Se(cu, cv)
    if not closed_all:
        P.S(eyeid, E_, "white", clip=None)
        P.S(f"eye_shadow_{lbl}", E_.difference(affinity.translate(E_, 0, .024 * H)), "white_shade", clip=P.id(eyeid), o=.9)
        P.S(f"iris_{lbl}", iris, "iris", clip=P.id(eyeid))
        P.S(f"iris_top_{lbl}", Se(cu, cv - .4 * ry, kx=1.04, ky=.74).intersection(iris), "iris_deep", clip=P.id(eyeid))
        P.S(f"iris_ring_{lbl}", iris.difference(Se(cu, cv, kx=.88, ky=.9)), "iris_rim", clip=P.id(eyeid), o=.92)
        # the light crescent in the lower iris: the feature the authored eyes have and the portrait.py eyes lacked in presence
        P.S(f"iris_lit_{lbl}", Se(cu, cv + .4 * ry, kx=.62, ky=.34), "iris_lit", clip=P.id(f"iris_{lbl}"), o=.95)
        P.S(f"pupil_{lbl}", Se(cu, cv - .04 * ry, kx=.34, ky=.62), "ink", clip=P.id(eyeid))
        # sparkles stay on the light side of the eyeball whatever the gaze; the size follows the eye so the far eye's is smaller
        spark = EL(cu + light[0] * .22 * side, cv - .34 * ry)
        def blob(c_, r1, r2): return Polygon([[c_[0] + r1 * math.cos(t), c_[1] + r2 * math.sin(t)] for t in np.linspace(0, 2 * math.pi, 24)]).buffer(0)
        ks = max(wk, .62) * H
        P.S(f"spark_{lbl}", blob(spark, .0165 * ks, .022 * ks), "white"); P.S(f"spark2_{lbl}", blob(EL(cu - light[0] * .2 * side, cv + .36 * ry), .0065 * ks, .008 * ks), "white", o=.92)
        ic = np.array(iris.centroid.coords[0])
        forms.setdefault("eyes", {})[lbl] = {"iris_centre": ic.tolist(), "w": float(iris.bounds[2] - iris.bounds[0]), "side": side, "eye_area": float(E_.area), "scr": e["scr"].tolist()}
    # the upper lash line: thick and tapered, heavy at the outer two thirds, with a wing beyond the outer corner (the single biggest difference from the v1 eyes)
    nu = len(Up); nrm = np.gradient(Up, axis=0); nrm = np.c_[nrm[:, 1], -nrm[:, 0]]; nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9
    if nrm[nu // 2, 1] > 0: nrm = -nrm
    thick = EX.lash_profile(nu, q) * H * max(.7, wk)
    Ut = Up + nrm * thick[:, None]
    wg = float(q["wing"]) * (.6 + .4 * max(0, 1 - F.profile))
    outdir = Up[-1] - Up[-12]; outdir /= np.linalg.norm(outdir) + 1e-9
    wtip = Up[-1] + outdir * .034 * H * wg * wk + np.array([0.0, -.016]) * H * wg
    lash_poly = Polygon(np.vstack([Ut, wtip[None], Up[::-1]])).buffer(0)
    if not lash_poly.is_empty: P.S(f"lash_{lbl}", lash_poly.union(LineString(np.vstack([Up[-1], wtip])).buffer(.0028 * H)), "ink")
    # crease and lower lid: thin, warm lines that do not compete with the lash
    Ck = Up[int(nu * .18):int(nu * .84)] + nrm[int(nu * .18):int(nu * .84)] * (.04 * H * (1 - closure * .55))
    if float(q.get("crease", 1.0)) > 0 and closure < .75: P.K(f"crease_{lbl}", Ck, "skin_line", lw(1.0), (.25, .35), .8 + .15 * float(q.get("droop", 0)))
    nl = len(Lo); keep = int(nl * .55) if not closed_all else nl
    if not closed_all:
        P.K(f"lash_lo_{lbl}", Lo[:keep], "skin_line", lw(1.05), (.04, .5), float(q.get("lash_low", .55)) + .25)
    # droop: the heavy outer lid fold of an older eye
    if float(q.get("droop", 0)) > .3 and not closed_all:
        P.K(f"lid_shadow_{lbl}", Up[int(nu * .55):] + nrm[int(nu * .55):] * (.03 * H), "skin_line", lw(1.0), (.3, .3), .6)
    if closed_all and spec.get("show_lash_low", True):
        P.K(f"lash_lo_{lbl}", Lo[int(nl * .1):int(nl * .9)], "ink", lw(1.2), (.08, .1), .7)
    return gdeg


def _brows(P, F, q, r, H, lw, forms):
    import expression as EX
    for side, e in sorted(F.eyes.items()):
        lbl = "l" if side < 0 else "r"
        bin_ = EX.C_(r, "brow_in", side); bout = EX.C_(r, "brow_out", side); furrow = EX.C_(r, "brow_furrow", side); ctl_arch = float(q["brow_arch"])
        Yb = F.brow[side]["Y"]
        wk = e["wk"]; a = e["a"]; ww = float(q["brow_w"]) * a * 2.15
        # brow spans in eye-outward frame from inner -> outer (measured characters/eyes.json: inner end near u~-.14 of chord in front of the inner corner, peak ~.55, out ~1.3)
        lift = (-.034 * (bin_ + bout) / 2) - .016 * furrow
        inner_dy = -.048 * bin_ + .03 * furrow - float(q["brow_tilt"]) * .02; outer_dy = -.05 * bout
        gap = float(q.get("brow_gap", 1.0)) * (1 - .3 * furrow)
        xs = np.array([.15, .35, .62, .92, 1.15]) * ww; ys = np.array([0, -.012 * ctl_arch - .004, -.024 * ctl_arch - .008, -.012 * ctl_arch - .006, .014 + .012 * (1 - ctl_arch)])
        X0 = (e["X"] - side * a * .95 * gap)
        P3 = [_rot_brow(F, X0 + side * x, Yb + y + inner_dy * (1 - t) + outer_dy * t, 1.0) for t, x, y in zip(np.linspace(0, 1, len(xs)), xs, ys)]
        Sb = F.scr(_cr_poly(np.array([[p[0], p[1]] for p in P3]), False))
        n_ = len(Sb); thick = .017 * float(q["brow_thick"]) * max(.55, wk) * H * np.interp(np.linspace(0, 1, n_), [0, .14, .38, .72, 1], [.34, .92, 1.0, .62, .06])
        nb = np.gradient(Sb, axis=0); nb = np.c_[-nb[:, 1], nb[:, 0]]; nb /= np.linalg.norm(nb, axis=1, keepdims=True) + 1e-9
        P.S(f"brow_{lbl}", Polygon(np.vstack([Sb + nb * thick[:, None] * .5, (Sb - nb * thick[:, None] * .5)[::-1]])).buffer(0), "brow", line="brow_line" if False else None)
        forms.setdefault("eyes", {}).setdefault(lbl, {})["brow_y"] = float(Sb[:, 1].mean())
    return


def _rot_brow(F, X, Y, _):
    import construct as CN
    return CN._rot((X, Y, CN._zf(X, Y) + .012), F.yaw, F.pitch)


def _age_lines(P, F, q, H, lw):
    w_ = float(q["wrinkle"]); ctl_col = "skin_line"; ay = F.ay
    if ay < 66:
        # forehead creases (bow on the form); crow's feet; nasolabial folds; under-eye; mouth corners
        for i, y in enumerate((-.21, -.17, -.13)[:1 + int(w_ * 2.5)]):
            pts = [F.point(x, y) for x in np.linspace(-.17, .17, 8)]
            P.K(f"age_line_fh{i}", np.array(pts), ctl_col, lw(.9), (.4, .4), .45 + .3 * w_)
    for side, e in F.eyes.items():
        lbl = "l" if side < 0 else "r"; c = e["scr"]; a = e["a"] * e["wk"]; dirx = side * 1.0
        if w_ > .4:
            for i, dy in enumerate((-.012, .012, .03)):
                base = c + np.array([dirx * a * 1.08 * H, dy * H]); tip_ = base + np.array([dirx * .03 * H, (dy * .7) * H])
                if Polygon(F.poly()).buffer(0).contains(Point(*tip_)): P.K(f"crow_{lbl}{i}", [base, tip_], ctl_col, lw(.85), (.2, .5), .55)
        if w_ > .25 and not e["far"] or (w_ > .25 and ay < 25):
            yb = float(q["eye_y"]) + .085 + .02 * float(q.get("droop", 0)); xs = np.linspace(-.16, .16, 6); K_ = F.scr(np.array([[e["anchor"][0] + (float(x) * a / .1) * .5, e["anchor"][1] + yb - q["eye_y"] + .02 * (float(x) / .16) ** 2 * 3 - .02] for x in xs]))
            P.K(f"age_line_ey{lbl}", K_, ctl_col, lw(.85), (.35, .35), .5)
    if w_ > .2 and F.t_nose < .8:
        nose = F.scr(F.A["nose"]); M = F.A["mouth"]; mw = float(q["mouth_w"])
        for sg, lbl in ((-1, "l"), (1, "r")):
            if ay > 40 and sg == F.far: continue
            near_mouth = F.scr(M + np.array([sg * mw * 1.5, .02, 0])); start = nose + np.array([sg * .05 * H, .0]); Cm = cr(np.array([start, (start + near_mouth) / 2 + np.array([sg * .012 * H, .0]), near_mouth]), 8)
            P.K(f"nasolabial_{lbl}", Cm, ctl_col, lw(.95), (.2, .4), .4 + .3 * w_)


def _blush_and_creases(P, F, q, ctl, r, H, lw):
    import expression as EX
    bl = float(ctl["blush"])
    for side, e in sorted(F.eyes.items()):
        lbl = "l" if side < 0 else "r"
        if e["far"] and F.ay > 48: continue
        Y0 = float(q["eye_y"]) + .135 - .012 * EX.C_(r, "cheek", side); X0 = side * float(q["eye_cx"]) * 1.05
        c = F.point(X0, Y0); k = (.42 + .9 * bl) if float(q.get("wrinkle", 0)) < .6 else (.25 + .9 * bl)
        rx = .085 * H * max(.5, e["wk"]) * (1.15 if e["far"] else 1.0); ry = (.032 + .018 * bl) * H
        for i in range(9):
            f = 1 - i * .095; P.S(f"blush_{lbl}{i}", Polygon([[c[0] + rx * f * math.cos(t), c[1] + ry * f * math.sin(t)] for t in np.linspace(0, 2 * math.pi, 26)]).buffer(0), "blush", clip=P.id("face"), o=.07 * k)
        ck = EX.C_(r, "cheek", side)
        if ck > .42:
            cc = F.point(X0, Y0 - .012); wd = (.07 + .06 * ck) * H * e["wk"]
            arc = cr(np.array([cc + np.array([-wd, .018 * H]), cc + np.array([0, -.005 * H]) - np.array([0, (.006 * ck) * H]), cc + np.array([wd, .018 * H])]), 8)
            P.K(f"cheek_crease_{lbl}", arc, "skin_line", lw(.85), (.35, .35), .25 + .4 * ck)


def _guides(P, q, F, spec):
    import construct as CN
    g = CN.form_guides(q, spec["at"], spec["h"], F.yaw, F.pitch, F.roll)
    P.op("layer", name=P.px + "guides", kind="vector")
    for nm, pts in g.items():
        P.op("stroke", layer=P.px + "guides", id=P.id(f"guide_{nm}"), gesture={"g": "points", "points": np.round(pts, 2).tolist(), "smooth": False, "tremor": 0, "pressure": "even", "speed": "even"}, color="#2f7fd0", weight=.8, taper=[0, 0], opacity=.85, keep=True)


def h_head(st, op, oid):
    """op head: a standalone head (hair, neck, a plain bust) from a named or inline character system"""
    import ops as OPS
    from core import BadOp
    spec = {k: v for k, v in op.items() if k not in ("op", "label")}
    spec["_engine_level"] = st.engine_level
    ov_ = getattr(st, "_overrides", None)        # ops.apply strips "overrides" from the op and hands them to sub-ops; volume hair reads lock edits from them too
    if ov_: spec["overrides"] = ov_
    for k in ("name", "at", "h"):
        if k not in spec: raise BadOp(f"head needs '{k}'", "see `easel.py ops` (HEAD)")
    if isinstance(spec.get("gaze_at"), str):
        spec["gaze_at"] = list(st.anchors[spec["gaze_at"]])
    ops, meta = build_head2(spec)
    decl = []
    before = _begin_recompile(st, spec["name"])
    if "entity" in OPS.HANDLERS:
        try:
            decl, ops, unknown = announce(spec, ops, _announce_forms(meta["forms"], spec))
            for part in unknown: st.problem("PORTRAIT_UNCLASSIFIED", f"{spec['name']}_{part}", "this part has no entry in portrait.PART_RULES, so it is attached to the character as a detail", "add a rule for it")
        except (KeyError, TypeError, ValueError, IndexError) as e:
            decl = []; st.problem("PORTRAIT_ANNOTATE_ERROR", spec["name"], f"{type(e).__name__}: {e}", "the head drew unannotated; fix portrait.announce")
    for sub in decl + ops: OPS.apply(st, sub, oid)
    if not hasattr(st, "portraits"): st.portraits = {}
    st.portraits[spec["name"]] = {"forms": meta["forms"], "items": meta["items"], "spec": spec, "entity": spec["name"], "kind": "head2", "made": _made_since(st, before)}
    _write_head_anchors(st, spec["name"], meta["forms"])
    st.op_info = {"head": spec["name"], "items": meta["items"], "n_items": len(meta["items"]), "expression": meta["forms"]["expression"]}


def _announce_forms(forms, spec):
    f = dict(forms); f.setdefault("notch", forms.get("neck_base", [0, 0])); f.setdefault("sternum_scr", f["notch"]); f.setdefault("dip_scr", f["notch"]); f.setdefault("shoulders", [f["notch"], f["notch"]])
    return f
