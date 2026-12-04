"""pen: Claude draws real vector art with code (no image generation).

Everything is plain filled <path>s: no strokes, clip paths, masks, gradients, filters or text, so the SVG imports
cleanly into Illustrator (it looks like expanded art) and parses in `_tools/anim/onion.py` / `anim/vector.py`.
Clipping (hatching inside a shadow, wood grain inside a plank) is done in geometry with shapely, not with <clipPath>.

Python API (all coordinates in SVG units, y down; `light` points TOWARD the light, e.g. (-0.6, -0.8) = upper left):

    import pen
    d = pen.Drawing(256, 256, palette={"ink": "#1d1520", "brass": "#c8963c"}, light=(-0.6, -0.8), seed=3)
    body = pen.blob([(80, 60), (170, 70), (180, 190), (90, 200)], tension=0.5, wobble=1.5, seed=1)
    d.part("body", body, fill="brass", shade=dict(cel=0.28, deep=0.1, highlight="spec", rim=0.05),
           hatch=dict(where="shadow", angle=50, spacing=5), line="inner")
    d.stroke("whisker", [(100, 120), (60, 115), (40, 118)], weight="detail", brush="ink")
    svg_text = d.svg()                       # + d.problems (palette lock etc.)

The same drawing as data (JSON scene, see `pen.py schema` / SCENE_DOC below) goes through `scene_to_drawing()`.

Ideas generalised from Grimwood Manors/tools/draw_hero.py (bending tube limbs with rounded joints, elbow folds,
far-side darkening) and Go Commando/tools/lottie_kit.py (flat cel bands instead of gradients).
"""
import colorsys, json, math, random
import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import Point, Polygon, MultiPolygon, LineString, MultiLineString, GeometryCollection, box
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

DEFAULT_INK = "#1d1520"
LEGACY_BRUSHES = ("ink", "marker", "dry", "pencil")   # anything else = a preset from brushes.py
DEFAULT_WEIGHTS = {"outer": 5.0, "inner": 2.6, "detail": 1.4, "hair": 0.8}


# ===================================================================== small maths
def _v(p): return np.asarray(p, float)


def unit(v):
    v = _v(v); n = float(np.hypot(*v)) or 1.0
    return v / n


class Noise1:
    """smooth seeded 1-D value noise in [-1, 1]; periodic with period `n` (use n = cycles for closed loops)"""
    def __init__(self, seed, n=97):
        r = random.Random(seed); self.n = n; self.v = [r.uniform(-1, 1) for _ in range(n)]

    def __call__(self, x):
        i = math.floor(x); f = x - i; a = self.v[i % self.n]; b = self.v[(i + 1) % self.n]
        u = f * f * (3 - 2 * f); return a + (b - a) * u


def catmull_rom(pts, closed=False, samples=14, tension=0.5):
    """smooth curve THROUGH the control points (cardinal spline; tension 0 = loose, 1 = straight lines)"""
    P = [tuple(map(float, p)) for p in pts]; n = len(P)
    if n < 2: return P
    if n == 2 and not closed: return [P[0], P[1]]
    if closed: ext = [P[-1]] + P + [P[0], P[1]]; segs = n
    else:
        ext = [(2*P[0][0]-P[1][0], 2*P[0][1]-P[1][1])] + P + [(2*P[-1][0]-P[-2][0], 2*P[-1][1]-P[-2][1])]; segs = n - 1
    s = (1 - tension); out = []
    for i in range(segs):
        p0, p1, p2, p3 = (np.array(ext[i+k]) for k in range(4))
        m1 = s * (p2 - p0) / 2; m2 = s * (p3 - p1) / 2
        for j in range(samples):
            t = j / samples; t2, t3 = t*t, t*t*t
            q = (2*t3-3*t2+1)*p1 + (t3-2*t2+t)*m1 + (-2*t3+3*t2)*p2 + (t3-t2)*m2
            out.append((float(q[0]), float(q[1])))
    if not closed: out.append(P[-1])
    return out


def resample(pts, spacing, closed=False):
    """evenly spaced points along a polyline; returns (points Nx2, t in [0,1])"""
    P = _v(pts)
    if closed: P = np.vstack([P, P[:1]])
    seg = np.hypot(*np.diff(P, axis=0).T); L = float(seg.sum())
    if L < 1e-6: return P[:1].copy(), np.zeros(1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    n = max(2, int(math.ceil(L / spacing)) + 1)
    s = np.linspace(0, L, n, endpoint=not closed) if not closed else np.linspace(0, L, n, endpoint=False)
    x = np.interp(s, cum, P[:, 0]); y = np.interp(s, cum, P[:, 1])
    return np.stack([x, y], 1), s / L


def normals(P, closed=False):
    if closed: d = np.roll(P, -1, 0) - np.roll(P, 1, 0)
    else:
        d = np.gradient(P, axis=0) if len(P) > 1 else np.array([[1.0, 0.0]])
    n = np.hypot(d[:, 0], d[:, 1])[:, None]; n[n == 0] = 1
    d = d / n
    return np.stack([-d[:, 1], d[:, 0]], 1)


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


# ===================================================================== colour
def _hex(c):
    c = c.strip().lstrip("#")
    if len(c) == 3: c = "".join(ch * 2 for ch in c)
    return tuple(int(c[i:i+2], 16) / 255 for i in (0, 2, 4))


def to_hex(rgb): return "#%02x%02x%02x" % tuple(max(0, min(255, round(v * 255))) for v in rgb)


def _toward(h, target, amt):
    d = (target - h + 0.5) % 1.0 - 0.5
    return (h + max(-abs(amt), min(abs(amt), d))) % 1.0


def ramp(base):
    """cel ramp from one colour (HSV, so pale colours stay muted): shadows go darker, a little more saturated and
    cooler (toward blue-violet); lights go paler and warmer: the painterly rule"""
    h, s, v = colorsys.rgb_to_hsv(*_hex(base))
    def mk(hh, ss, vv): return to_hex(colorsys.hsv_to_rgb(hh % 1, max(0, min(1, ss)), max(0, min(1, vv))))
    grey = s < 0.06
    hs = (lambda tgt, a: h) if grey else (lambda tgt, a: _toward(h, tgt, a))
    return {"base": to_hex(_hex(base)),
            "shadow": mk(hs(0.70, 0.04), s + (1 - s) * 0.14 if not grey else s, v * 0.74),
            "deep": mk(hs(0.73, 0.075), s + (1 - s) * 0.22 if not grey else s, v * 0.52),
            "deep2": mk(hs(0.74, 0.09), s + (1 - s) * 0.26 if not grey else s, v * 0.39),   # 3rd/4th cel levels
            "deep3": mk(hs(0.75, 0.1), s + (1 - s) * 0.28 if not grey else s, v * 0.28),
            "light": mk(hs(0.12, 0.025), s * 0.82, v + (1 - v) * 0.45),
            "highlight": mk(hs(0.13, 0.04), s * 0.38, min(1, v + (1 - v) * 0.8 + 0.08)),
            "rim": mk(hs(0.55, 0.03), s * 0.55, v + (1 - v) * 0.6)}


def lab(rgb):
    """sRGB (0..1, ...,3) -> CIE Lab (numpy, broadcast)"""
    a = np.asarray(rgb, float)
    a = np.where(a > 0.04045, ((a + 0.055) / 1.055) ** 2.4, a / 12.92)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = a @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


class Palette:
    """locked palette: named colours, each expanded to a cel ramp (name.shadow, name.deep, name.light,
    name.highlight, name.rim). A colour may also be given as {"base": hex, "shadow": hex, ...} to hand-pick tones.
    Only these colours may appear in the drawing (palette lock)."""
    def __init__(self, spec, lock=True):
        self.lock = lock; self.c = {}; self.problems = []
        spec = dict(spec or {})
        spec.setdefault("ink", DEFAULT_INK)
        for name, v in spec.items():
            if isinstance(v, str):
                self.c[name] = ramp(v) if name != "ink" else {"base": to_hex(_hex(v))}
            else:
                r = ramp(v["base"]); r.update({k: to_hex(_hex(x)) for k, x in v.items()}); self.c[name] = r

    def get(self, ref, tone="base"):
        """ref = 'brass' | 'brass.shadow' | '#hex' (hex is only allowed when it is already in the palette)"""
        if ref is None: return None
        if ref.startswith("#"):
            h = to_hex(_hex(ref))
            if self.lock and h not in self.colors():
                self.problems.append({"code": "PALETTE_OFF", "where": ref, "detail": f"{h} is not in the locked palette",
                                      "fix": "add it to the scene palette as a named colour, or use a palette name"})
            return h
        name, _, t = ref.partition(".")
        if name not in self.c:
            self.problems.append({"code": "PALETTE_UNKNOWN", "where": ref, "detail": f"no palette colour '{name}'",
                                  "fix": f"define '{name}' in palette (known: {', '.join(self.c)})"})
            return "#ff00ff"
        r = self.c[name]; t = t or tone
        return r.get(t, r["base"])

    def snap(self, hexc):
        """jittered colours stay palette-locked: snap to the nearest locked colour"""
        if not self.lock or hexc in self.colors(): return hexc
        L = lab(np.array(_hex(hexc)))
        return min(self.colors(), key=lambda c: float(np.linalg.norm(lab(np.array(_hex(c))) - L)))

    def colors(self):
        return sorted({h for r in self.c.values() for h in r.values()})


# ===================================================================== geometry: shapes
def _poly(pts):
    p = Polygon(pts)
    if not p.is_valid: p = p.buffer(0)
    return p


def wobble_ring(pts, amp, seed, cycles=7, closed=True):
    """displace a ring along its normals with smooth noise (hand wobble)"""
    if amp <= 0: return [tuple(p) for p in pts]
    P, t = resample(pts, 1.5, closed=closed); N = normals(P, closed)
    nz = Noise1(seed, n=cycles); nz2 = Noise1(seed + 17, n=cycles * 3)
    d = np.array([nz(x * cycles) * 0.75 + nz2(x * cycles * 3) * 0.25 for x in t]) * amp
    return [tuple(q) for q in P + N * d[:, None]]


def blob(points, tension=0.45, wobble=0.0, seed=0, samples=16):
    """organic closed silhouette from a few control points (smooth curve through them, optional hand wobble)"""
    ring = catmull_rom(points, closed=True, samples=samples, tension=tension)
    if wobble: ring = wobble_ring(ring, wobble, seed)
    return _poly(ring)


def ellipse(cx, cy, rx, ry=None, rotate=0.0, wobble=0.0, seed=0):
    ry = rx if ry is None else ry
    n = max(24, int((rx + ry) * 0.9))
    pts = [(cx + rx * math.cos(2*math.pi*i/n), cy + ry * math.sin(2*math.pi*i/n)) for i in range(n)]
    if wobble: pts = wobble_ring(pts, wobble, seed, cycles=5)
    g = _poly(pts)
    return affinity.rotate(g, rotate, origin=(cx, cy)) if rotate else g


def rect(x, y, w, h, r=0.0, rotate=0.0, wobble=0.0, seed=0):
    g = box(x, y, x + w, y + h)
    if r > 0: g = g.buffer(-r, join_style="mitre").buffer(r, quad_segs=8)
    if wobble: g = _poly(wobble_ring(list(g.exterior.coords)[:-1], wobble, seed, cycles=6))
    return affinity.rotate(g, rotate, origin=(x + w/2, y + h/2)) if rotate else g


def poly(points, round=0.0, wobble=0.0, seed=0):
    g = _poly(points)
    if round > 0: g = g.buffer(-round, join_style="mitre").buffer(round, quad_segs=6)
    if wobble: g = _poly(wobble_ring(list(g.exterior.coords)[:-1], wobble, seed, cycles=max(4, len(points))))
    return g


def limb_centerline(points, round=0.42, samples=10):
    """centreline through joints: straight runs with a rounded joint at each bend (draw_hero.centerline,
    generalised to any number of joints). Returns (points, param) where param = fractional joint index."""
    P = [_v(p) for p in points]
    if len(P) == 2:
        out = [P[0] + (P[1]-P[0]) * (i/samples) for i in range(samples + 1)]
        return [tuple(p) for p in out], [i/samples for i in range(samples + 1)]
    out, par = [tuple(P[0])], [0.0]
    cur = P[0]
    for j in range(1, len(P) - 1):
        a0, j0, b0 = P[j-1], P[j], P[j+1]
        r = round * min(np.hypot(*(j0-a0)), np.hypot(*(b0-j0)))
        a = j0 - unit(j0 - a0) * r; b = j0 + unit(b0 - j0) * r
        for i in range(1, samples + 1):           # straight run cur -> a
            u = i / samples; q = cur + (a - cur) * u; out.append(tuple(q)); par.append(j - 1 + u * 0.8)
        for i in range(1, samples + 1):           # rounded joint a -> b (quadratic through the joint)
            u = i / samples; q = (1-u)**2 * a + 2*(1-u)*u * j0 + u*u * b; out.append(tuple(q)); par.append(j - 0.2 + 0.4*u)
        cur = b
    for i in range(1, samples + 1):
        u = i / samples; q = cur + (P[-1] - cur) * u; out.append(tuple(q)); par.append(len(P) - 2 + 0.2 + 0.8*u)
    return out, par


def variable_outline(pts, widths, caps=True):
    """THE core of pen: a variable-width stroke as one clean filled polygon = union of the hulls of consecutive
    discs along the centreline (no self-intersection artefacts at sharp turns, round tapered ends)."""
    P = _v(pts); W = np.maximum(np.asarray(widths, float), 0.02)
    if len(P) == 1: return Point(P[0]).buffer(W[0] / 2)
    keep = np.concatenate([[True], np.hypot(*np.diff(P, axis=0).T) > 1e-6])
    P, W = P[keep], W[keep]
    if len(P) == 1: return Point(P[0]).buffer(W[0] / 2)
    qs = 3 if W.max() < 4 else 6 if W.max() < 14 else 10
    discs = shapely.buffer(shapely.points(P), W / 2, quad_segs=qs)
    hulls = shapely.convex_hull(shapely.union(discs[:-1], discs[1:]))
    g = shapely.union_all(hulls)
    return g.buffer(0)


def tube(points, widths, round=0.42, wobble=0.0, seed=0):
    """bendable limb/tube through 2+ joints, width per joint (tapers between). Returns (polygon, info) where info
    has the centreline and per-joint bend angles (for folds)."""
    cl, par = limb_centerline(points, round=round)
    Wj = np.asarray(widths, float)
    if len(Wj) == 1: Wj = np.repeat(Wj, len(points))
    w = np.interp(par, np.arange(len(Wj)), Wj)
    if wobble:
        nz = Noise1(seed); w = w * (1 + wobble * 0.06 * np.array([nz(i * 0.15) for i in range(len(w))]))
    g = variable_outline(cl, w)
    bends = []
    for j in range(1, len(points) - 1):
        u = unit(_v(points[j-1]) - _v(points[j])); v = unit(_v(points[j+1]) - _v(points[j]))
        ang = math.degrees(math.acos(max(-1, min(1, float(u @ v)))))
        bends.append({"joint": j, "at": tuple(points[j]), "angle": ang, "inside": tuple(unit(u + v)) if ang < 179 else (0, 0),
                      "width": float(Wj[j])})
    return g, {"centerline": cl, "widths": w.tolist(), "bends": bends}


def transform_geom(g, spec):
    """shape-level transforms: translate [dx,dy], rotate deg (about origin or centroid), scale s|[sx,sy], mirror x"""
    if not spec: return g
    org = spec.get("origin"); org = tuple(org) if org else "centroid"
    if "scale" in spec:
        s = spec["scale"]; sx, sy = (s, s) if not isinstance(s, (list, tuple)) else s
        g = affinity.scale(g, sx, sy, origin=org)
    if "rotate" in spec: g = affinity.rotate(g, spec["rotate"], origin=org)
    if "translate" in spec: g = affinity.translate(g, *spec["translate"])
    if "mirror" in spec:   # union with its mirror image about the vertical line x = mirror
        g = unary_union([g, affinity.scale(g, -1, 1, origin=(spec["mirror"], 0))])
    return g


# ===================================================================== geometry: shading from the form
def _size(g): return math.sqrt(max(g.area, 1e-6))


def _clean(g, r=0.6):
    if g.is_empty: return g
    return g.buffer(-r).buffer(r * 1.05).intersection(g) if r > 0 else g


def cel_shadow(g, light, amount=0.28):
    """shadow side of the form: the part of the shape NOT covered by itself shifted toward the light (a crescent on
    round forms whose width is `amount` x form size), terminator softened by a slight scale-up of the lit copy"""
    L = unit(light); d = amount * _size(g)
    lit = affinity.translate(affinity.scale(g, 1.04, 1.04), L[0] * d, L[1] * d)
    return _clean(g.difference(lit), 0.5)


def highlight_spot(g, light, size=0.22, push=0.62):
    """specular spot toward the light, kept inside the form"""
    L = unit(light); sz = _size(g); c = g.centroid
    inner = g.buffer(-0.12 * sz)
    if inner.is_empty: inner = g.buffer(-0.05 * sz)
    if inner.is_empty: return inner
    # walk from the centroid toward the light until we leave the inner shape
    best = (c.x, c.y)
    for k in np.linspace(0, 1.2 * sz, 40):
        p = Point(c.x + L[0] * k, c.y + L[1] * k)
        if inner.contains(p): best = (p.x, p.y)
    cx = c.x + (best[0] - c.x) * push; cy = c.y + (best[1] - c.y) * push
    rx = size * sz * 0.62; ry = size * sz * 0.38
    ang = math.degrees(math.atan2(L[1], L[0])) + 90
    spot = affinity.rotate(ellipse(cx, cy, rx, ry), ang, origin=(cx, cy))
    return spot.intersection(inner)


def highlight_band(g, light, width=0.07):
    """thin lit band hugging the lit edge (for hard/metal forms)"""
    L = unit(light); d = width * _size(g); sz = _size(g)
    band = g.difference(affinity.translate(g, -L[0] * d, -L[1] * d))
    band = band.intersection(g.buffer(-0.035 * sz))
    return _clean(band, 0.3)


def rim_light(g, light, width=0.035):
    """reflected/rim light: thin bright sliver just inside the edge on the SHADOW side"""
    L = unit(light); d = width * _size(g)
    edge = g.difference(affinity.translate(g, L[0] * d, L[1] * d))
    inset = g.buffer(-d * 0.45)
    return _clean(edge.intersection(inset), 0.25)


def contact_occlusion(behind, front, radius):
    """ambient-occlusion bands on `behind` around where `front` overlaps/touches it: [(geom, opacity)] far->near"""
    out = []
    for k, op in ((1.0, 0.12), (0.62, 0.16), (0.32, 0.24)):
        band = front.buffer(radius * k).intersection(behind).difference(front)
        if not band.is_empty and band.area > 0.5: out.append((band, op))
    return out


# ===================================================================== strokes (brush engine)
def taper_profile(t, taper=(0.18, 0.28), pressure=None):
    t = np.asarray(t, float)
    a, b = taper
    w = np.ones_like(t)
    if a > 0: w *= np.sqrt(smoothstep(0, a, t)) * 0.92 + 0.08
    if b > 0: w *= np.sqrt(smoothstep(0, b, 1 - t)) * 0.92 + 0.08
    if pressure is not None and len(pressure):
        pr = np.interp(t, np.linspace(0, 1, len(pressure)), pressure); w *= pr
    return w


def brush_stroke(points, width, brush="ink", taper=(0.18, 0.28), pressure=None, seed=0, smooth=True, closed=False,
                 widths=None):
    """centreline -> list of (geometry, opacity) for one hand-inked stroke.
    brush: ink (pressure + taper + slight swell), marker (even, nearly flat ends), dry (split bristles, runs dry
    toward the end), pencil (thin jittered passes, grainy)."""
    pts = catmull_rom(points, closed=closed, samples=12, tension=0.35) if smooth and len(points) > 2 else list(points)
    spacing = max(0.6, min(1.6, width * 0.45))
    P, t = resample(pts, spacing, closed=closed)
    if len(P) < 2: return [(Point(P[0]).buffer(width / 2), 1.0)]
    rnd = random.Random(seed); nz = Noise1(seed)
    L = float(np.hypot(*np.diff(P, axis=0).T).sum()) + 1e-6
    if widths is not None:
        base = np.interp(t, np.linspace(0, 1, len(widths)), widths)
    else:
        base = width * (np.ones_like(t) if closed else taper_profile(t, taper, pressure))
        if not closed and pressure is not None and len(pressure) and brush != "marker":
            pass
    swell = 1 + 0.10 * np.array([nz(x * L / 22) for x in t])
    if brush == "ink":
        return [(variable_outline(P, base * swell), 1.0)]
    if brush == "marker":
        w = width * (np.ones_like(t) if closed else taper_profile(t, (0.04, 0.06), None)) * (1 + 0.03 * swell)
        return [(variable_outline(P, w), 0.92)]
    N = normals(P, closed)
    if brush == "dry":
        out = []; k = 5
        for s in range(k):
            off = (s / (k - 1) - 0.5) * 0.72
            nzs = Noise1(seed + 31 * s)
            gap = np.array([nzs(x * L / 9) for x in t]) + 0.9 * t ** 2.2 - (0.25 if s in (1, 3) else 0.0)
            on = gap < 0.42
            line = P + N * (base * off)[:, None] + N * (np.array([nzs(x * L / 5 + 9) for x in t]) * width * 0.05)[:, None]
            for a, b in _runs(on):
                if b - a >= 2: out.append((variable_outline(line[a:b], base[a:b] * 0.34 * (1 + 0.3 * rnd.random())), 0.95))
        return out
    if brush == "pencil":
        out = []
        for s in range(2):
            nzs = Noise1(seed + 13 * s)
            jit = np.array([nzs(x * L / 6) for x in t]) * width * 0.35
            line = P + N * jit[:, None]
            grain = np.array([Noise1(seed + 7 + s)(x * L / 2.2) for x in t]) > -0.55
            for a, b in _runs(grain):
                if b - a >= 2: out.append((variable_outline(line[a:b], base[a:b] * 0.55), 0.55 if s == 0 else 0.4))
        return out
    raise ValueError(f"unknown brush '{brush}' (ink, marker, dry, pencil)")


def _runs(mask):
    runs, a = [], None
    for i, m in enumerate(mask):
        if m and a is None: a = i
        if not m and a is not None: runs.append((a, i)); a = None
    if a is not None: runs.append((a, len(mask)))
    return runs


def outline_widths(ring, weight, light, lift=0.0, seed=0, swell=0.14):
    """per-point widths for an outline: heavier on the shadow side, lighter (optionally lifting off) on the lit side"""
    P = _v(ring)
    # signed area tells which side is outside
    x, y = P[:, 0], P[:, 1]; area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    N = normals(P, closed=True) * (1 if area < 0 else -1)   # outward in y-down screen coords
    L = unit(light); facing = N @ L                          # +1 lit, -1 shadow side
    w = weight * (1.0 - 0.32 * facing)
    if lift > 0: w *= 1 - lift * smoothstep(0.55, 0.95, facing)
    per = max(3, int(len(P) / 40))
    nz = Noise1(seed, n=per)
    w *= 1 + swell * np.array([nz(i / len(P) * per) for i in range(len(P))])
    return np.maximum(w, weight * 0.12)


def _rings(g):
    if g.is_empty: return []
    gs = list(g.geoms) if hasattr(g, "geoms") else [g]
    out = []
    for p in gs:
        if isinstance(p, Polygon):
            out.append(list(p.exterior.coords)[:-1]); out += [list(r.coords)[:-1] for r in p.interiors]
    return out


def ink_outline(g, weight, light, lift=0.0, seed=0, min_ring=6.0):
    """outline every ring of a shape as a closed variable-width ink line"""
    out = []
    for i, ring in enumerate(_rings(g)):
        if LineString(ring + ring[:1]).length < min_ring: continue
        P, _ = resample(ring, max(0.7, min(1.6, weight * 0.45)), closed=True)
        if len(P) < 4: continue
        w = outline_widths(P, weight, light, lift, seed + i)
        Pc = np.vstack([P, P[:1]]); wc = np.concatenate([w, w[:1]])
        out.append(variable_outline(Pc, wc))
    return unary_union(out) if out else GeometryCollection()


# ===================================================================== fills clipped to shapes
def hatch_lines(region, angle=45.0, spacing=5.0, seed=0, jitter=0.25, inset=0.2, bend=0.0, limit=None):
    """parallel hatch centrelines across `region`, clipped in geometry; returns list of point lists"""
    if region.is_empty: return []
    rnd = random.Random(seed)
    c = region.centroid; x0, y0, x1, y1 = region.bounds; R = math.hypot(x1 - x0, y1 - y0) / 2 + spacing
    a = math.radians(angle); d = (math.cos(a), math.sin(a)); n = (-d[1], d[0])
    lines = []
    k = -R
    while k <= R:
        off = k + rnd.uniform(-jitter, jitter) * spacing
        p0 = (c.x + n[0]*off - d[0]*R, c.y + n[1]*off - d[1]*R); p1 = (c.x + n[0]*off + d[0]*R, c.y + n[1]*off + d[1]*R)
        tilt = rnd.uniform(-1, 1) * jitter * 0.06
        p1 = (p1[0] + n[0] * tilt * R, p1[1] + n[1] * tilt * R)
        inter = LineString([p0, p1]).intersection(region)
        for seg in (inter.geoms if hasattr(inter, "geoms") else [inter]):
            if not isinstance(seg, LineString) or seg.length < spacing * 0.8: continue
            L = seg.length; s0 = rnd.uniform(0, inset) * L * 0.5; s1 = L - rnd.uniform(0, inset) * L
            if s1 - s0 < spacing * 0.6: continue
            pts = [seg.interpolate(s0 + (s1 - s0) * u) for u in np.linspace(0, 1, 5)]
            pts = [(p.x + n[0] * bend * math.sin(math.pi * u) * L * 0.08, p.y + n[1] * bend * math.sin(math.pi * u) * L * 0.08)
                   for p, u in zip(pts, np.linspace(0, 1, 5))]
            lines.append(pts)
        k += spacing
    if limit: lines = lines[:limit]
    return lines


def stipple_points(region, spacing=4.0, seed=0, density=1.0):
    """jittered-grid stipple dots inside region (density 0..1 thins them out)"""
    if region.is_empty: return []
    rnd = random.Random(seed); x0, y0, x1, y1 = region.bounds; pts = []
    prep = shapely.prepared.prep(region) if hasattr(shapely, "prepared") else None
    y = y0
    row = 0
    while y <= y1:
        x = x0 + (spacing / 2 if row % 2 else 0)
        while x <= x1:
            p = (x + rnd.uniform(-0.45, 0.45) * spacing, y + rnd.uniform(-0.45, 0.45) * spacing)
            if rnd.random() < density and (prep.contains(Point(p)) if prep else region.contains(Point(p))): pts.append(p)
            x += spacing
        y += spacing * 0.87; row += 1
    return pts


# ===================================================================== procedural textures (vector)
def wood_grain(region, angle=0.0, spacing=4.5, knots=2, seed=0, weight=0.9):
    """returns (grain centrelines, knot rings) clipped to region; grain lines wave and deflect around knots"""
    rnd = random.Random(seed)
    c = region.centroid; x0, y0, x1, y1 = region.bounds; R = math.hypot(x1-x0, y1-y0) / 2 + 4
    a = math.radians(angle); d = np.array([math.cos(a), math.sin(a)]); n = np.array([-d[1], d[0]])
    inner = region.buffer(-spacing * 0.9)
    K = []
    for _ in range(knots):
        for _try in range(30):
            p = (rnd.uniform(x0, x1), rnd.uniform(y0, y1))
            if not inner.is_empty and inner.contains(Point(p)):
                K.append((np.array(p), rnd.uniform(1.6, 3.0) * spacing * 0.5)); break
    nz = Noise1(seed + 5)
    lines = []; k = -R; li = 0
    while k <= R:
        pts = []
        for s in np.linspace(-R, R, 90):
            base = np.array([c.x, c.y]) + n * k + d * s
            off = 0.9 * nz(s / 40 + li * 0.37) * spacing * 0.5
            for kp, kr in K:
                v = base - kp; along = float(v @ d); across = float(v @ n)
                g = math.exp(-(along / (kr * 2.4)) ** 2) * math.exp(-(across / (kr * 2.8)) ** 2)
                off += math.copysign(1, across if across != 0 else 1) * g * kr * 1.15
            pts.append(tuple(base + n * off))
        inter = LineString(pts).intersection(region)
        for seg in (inter.geoms if hasattr(inter, "geoms") else [inter]):
            if isinstance(seg, LineString) and seg.length > 6:
                # break each grain line into a few long dashes (hand-drawn grain is never one unbroken line)
                L = seg.length; s = rnd.uniform(0, 0.15) * L
                while s < L:
                    e = min(L, s + rnd.uniform(0.35, 0.9) * L)
                    if e - s > 5:
                        lines.append([(q.x, q.y) for q in (seg.interpolate(u) for u in np.linspace(s, e, max(4, int((e - s) / 3))))])
                    s = e + rnd.uniform(0.04, 0.14) * L
        k += spacing * rnd.uniform(0.75, 1.25); li += 1
    rings = []
    for kp, kr in K:
        for f in (0.45, 0.9):
            e = ellipse(kp[0], kp[1], kr * f * 1.7, kr * f * 0.75, rotate=angle)
            rings.append(list(e.exterior.coords))
    return lines, rings


def stone_marks(region, seed=0, cracks=3, pits=7, size=1.0):
    """cracks (branching tapered polylines entering from the edge) + pits (small blobs) inside a stone region"""
    rnd = random.Random(seed); out_cracks, out_pits = [], []
    x0, y0, x1, y1 = region.bounds; sz = _size(region)
    ring = region.exterior if isinstance(region, Polygon) else max(region.geoms, key=lambda p: p.area).exterior
    for i in range(cracks):
        p = ring.interpolate(rnd.random(), normalized=True)
        c = region.centroid; ang = math.atan2(c.y - p.y, c.x - p.x) + rnd.uniform(-0.7, 0.7)
        # start just OUTSIDE the edge so the crack runs into the contour line (no near-miss gap)
        pts = [(p.x - math.cos(ang) * 0.8, p.y - math.sin(ang) * 0.8), (p.x, p.y)]
        L = sz * rnd.uniform(0.18, 0.4) * size; step = max(2.5, L / 7)
        for k in range(7):
            ang += rnd.uniform(-0.6, 0.6)
            q = (pts[-1][0] + math.cos(ang) * step, pts[-1][1] + math.sin(ang) * step)
            if not region.buffer(-1.0).contains(Point(q)): break
            pts.append(q)
            if k == 3 and rnd.random() < 0.6:   # branch
                b = [q]; ba = ang + rnd.choice([-1, 1]) * rnd.uniform(0.6, 1.1)
                for _ in range(3):
                    ba += rnd.uniform(-0.4, 0.4); q2 = (b[-1][0] + math.cos(ba) * step * 0.7, b[-1][1] + math.sin(ba) * step * 0.7)
                    if not region.buffer(-1.0).contains(Point(q2)): break
                    b.append(q2)
                while len(b) > 2 and region.boundary.distance(Point(b[-1])) < 3.5: b.pop()
                if len(b) > 2: out_cracks.append(b)
        bd = region.boundary          # the free end must stop well clear of the contour (no near-miss)
        while len(pts) > 3 and bd.distance(Point(pts[-1])) < 3.5: pts.pop()
        if len(pts) > 2 and bd.distance(Point(pts[-1])) >= 3.5: out_cracks.append(pts)
    inner = region.buffer(-sz * 0.06)
    for i in range(pits * 6):
        if len(out_pits) >= pits or inner.is_empty: break
        p = (rnd.uniform(x0, x1), rnd.uniform(y0, y1))
        if inner.contains(Point(p)):
            r = rnd.uniform(0.6, 1.6) * size * max(1.0, sz / 60)
            out_pits.append(ellipse(p[0], p[1], r * rnd.uniform(1.0, 1.8), r, rotate=rnd.uniform(0, 180), wobble=r * 0.25, seed=i))
    return out_cracks, out_pits


def cloth_folds(region, pins, seed=0, count=3, length=0.35):
    """fold lines radiating from tension points (pins) across cloth; returns list of centrelines"""
    rnd = random.Random(seed); sz = _size(region); out = []
    for pin in pins:
        px, py = pin[0], pin[1]; base_ang = pin[2] if len(pin) > 2 else None
        c = region.centroid
        a0 = math.radians(base_ang) if base_ang is not None else math.atan2(c.y - py, c.x - px)
        for k in range(count):
            a = a0 + (k - (count - 1) / 2) * rnd.uniform(0.28, 0.42)
            L = sz * length * rnd.uniform(0.7, 1.15)
            pts = []
            for u in np.linspace(0.08, 1, 6):
                aa = a + 0.25 * math.sin(u * 2.4 + k) * u
                pts.append((px + math.cos(aa) * L * u, py + math.sin(aa) * L * u))
            line = LineString(pts).intersection(region.buffer(-3.5))   # stop clear of the contour (no near-miss)
            for seg in (line.geoms if hasattr(line, "geoms") else [line]):
                if isinstance(seg, LineString) and seg.length > 6: out.append(list(seg.coords))
    return out


# ===================================================================== the drawing
class Drawing:
    """collects layers of filled geometry; `svg()` writes the finished, Illustrator/onion-friendly SVG.

    Paint order is call order (back to front). Each part is one <g id=...> with fill, texture, shade, hatch and
    its own outline; the per-group silhouette is inked last at the heaviest weight (line-weight hierarchy)."""
    def __init__(self, w, h, palette=None, light=(-0.6, -0.8), seed=0, weights=None, lock=True, ink="ink",
                 silhouette=True, outer_lift=0.0):
        self.w, self.h = w, h; self.pal = Palette(palette, lock); self.light = unit(light); self.seed = seed
        self.weights = dict(DEFAULT_WEIGHTS); self.weights.update(weights or {})
        self.ink = ink; self.layers = []; self.parts = {}; self.groups = {}; self.problems = self.pal.problems
        self.silhouette = silhouette; self.outer_lift = outer_lift; self.stats = {"ink_widths": {}}

    def wt(self, w):
        if w is None: return None
        if isinstance(w, (int, float)): return float(w)
        return self.weights[w] * 1.0

    def _rng(self, k): return self.seed * 1000 + (hash(k) % 997)

    def add(self, gid, items):
        self.layers.append((gid, items))

    def part(self, pid, geom, fill=None, shade=None, hatch=None, stipple=None, texture=None, line="inner",
             group="main", silhouette=True, opacity=1.0, light=None, lift=0.0, marks=None, ao=None, folds=None,
             line_color=None):
        if geom is None or geom.is_empty:
            self.problems.append({"code": "EMPTY_SHAPE", "where": pid, "detail": "shape is empty", "fix": "check the shape's points/ops"})
            return None
        L = unit(light) if light is not None else self.light; S = self._rng(pid)
        items = []
        fillc = self.pal.get(fill) if fill else None
        name = fill.split(".")[0] if fill and not fill.startswith("#") else None
        tone = lambda t: self.pal.get(f"{name}.{t}") if name else fillc
        if fillc: items.append((geom, fillc, opacity))
        # textures
        if texture:
            items += self._texture(geom, texture, tone, S)
        shade = dict(shade or {})
        sh_geom = GeometryCollection(); deep = GeometryCollection()
        if fillc and shade.get("cel", 0.0):
            sh_geom = cel_shadow(geom, L, shade["cel"]); items.append((sh_geom, tone("shadow"), opacity))
            if shade.get("deep", 0.0):
                deep = cel_shadow(geom, L, shade["deep"]).intersection(sh_geom); deep = _clean(deep, 0.4)
                items.append((deep, tone("deep"), opacity))
            if shade.get("rim", 0.0):
                items.append((rim_light(geom, L, shade["rim"]), tone("rim"), opacity * 0.95))
        hl = shade.get("highlight")
        if fillc and hl == "spec": items.append((highlight_spot(geom, L, shade.get("hl_size", 0.22)), tone("highlight"), opacity))
        elif fillc and hl == "band": items.append((highlight_band(geom, L, shade.get("hl_size", 0.07)), tone("light"), opacity))
        elif fillc and hl == "both":
            items.append((highlight_band(geom, L, 0.07), tone("light"), opacity))
            items.append((highlight_spot(geom, L, shade.get("hl_size", 0.18)), tone("highlight"), opacity))
        # hatching / stipple, clipped to the shadow tones
        regions = {"all": geom, "shadow": sh_geom if not sh_geom.is_empty else cel_shadow(geom, L, 0.3),
                   "deep": deep if not deep.is_empty else cel_shadow(geom, L, 0.14)}
        for hs in ([hatch] if isinstance(hatch, dict) else hatch or []):
            reg = regions[hs.get("where", "shadow")]
            reg = reg.buffer(0.8).intersection(geom.buffer(0.4))
            col = self.pal.get(hs.get("color", self.ink))
            wt = self.wt(hs.get("weight", "hair"))
            for ai, ang in enumerate([hs.get("angle", 45)] + ([hs.get("angle", 45) + hs.get("cross_angle", 75)] if hs.get("cross") else [])):
                rr = reg if ai == 0 or hs.get("where", "shadow") != "shadow" else regions["deep"].buffer(0.6).intersection(geom)
                for li, cl in enumerate(hatch_lines(rr, ang, hs.get("spacing", 5.0), S + 11 * ai, bend=hs.get("bend", 0.0),
                                                    inset=hs.get("inset", 0.25))):
                    for gg, op in brush_stroke(cl, wt, hs.get("brush", "ink"), taper=(0.3, 0.45), seed=S + li, smooth=False):
                        items.append((gg, col, op * hs.get("opacity", 0.9)))
            self._track("hatch", wt)
        for st in ([stipple] if isinstance(stipple, dict) else stipple or []):
            reg = regions[st.get("where", "shadow")]; col = self.pal.get(st.get("color", self.ink)); r = st.get("r", 0.7)
            dots = [ellipse(x, y, r * (0.7 + 0.6 * ((i * 7919) % 13) / 13)) for i, (x, y) in
                    enumerate(stipple_points(reg, st.get("spacing", 4.0), S + 3, st.get("density", 0.8)))]
            if dots: items.append((unary_union(dots), col, st.get("opacity", 0.85)))
        # joint folds (for tubes)
        for f in folds or []:
            items += self._fold(f, S)
        # free marks (detail strokes belonging to this part; clipped to it when clip=true)
        for mi, m in enumerate(marks or []):
            items += self._mark(m, S + 100 + mi, clip=geom if m.get("clip") else None)
        # the part's own outline
        if line is not None and self.wt(line):
            w = self.wt(line)
            items.append((ink_outline(geom, w, L, lift, S), self.pal.get(line_color or self.ink), 1.0)); self._track(str(line), w)
        self.add(pid, items)
        self.parts[pid] = geom
        if silhouette: self.groups.setdefault(group, []).append(pid)
        return geom

    def _track(self, k, w):
        self.stats["ink_widths"].setdefault(k, []).append(round(w, 2))

    def _fold(self, f, S):
        """two small crease strokes on the inside of a bent joint (draw_hero sleeve folds, generalised)"""
        if f["angle"] > 155 or f["inside"] == (0, 0): return []
        items = []; at = _v(f["at"]); ins = _v(f["inside"]); tang = np.array([-ins[1], ins[0]]); w = f["width"]
        n = 2 if f["angle"] > 95 else 3
        for i in range(n):
            off = (i - (n - 1) / 2) * w * 0.26
            # a crease starts IN the inner contour (joined, no near-miss) and fades toward the middle of the limb
            a = at + ins * w * 0.56 + tang * off; b = at + ins * w * (0.12 + 0.06 * i) + tang * off * 0.55
            mid = (a + b) / 2 + tang * w * 0.05
            for gg, op in brush_stroke([tuple(a), tuple(mid), tuple(b)], self.wt("detail"), "ink", (0.0, 0.7), seed=S + i):
                items.append((gg, self.pal.get(self.ink), op))
        return items

    def _mark(self, m, S, clip=None):
        col = self.pal.get(m.get("color", self.ink)); wt = self.wt(m.get("weight", "detail"))
        preset_size = m.get("weight", "detail") is None        # weight null = use the preset's own size
        if wt is None:
            import brushes
            wt = float(brushes.load(m.get("brush", "g_pen")).get("size", 4.0)) if m.get("brush", "ink") not in LEGACY_BRUSHES else self.wt("detail")
        items = []
        if m.get("outline"):   # wider stroke behind (outlined lettering, piped icing...)
            o = m["outline"]
            ob = m.get("brush", "ink") if m.get("brush", "ink") in LEGACY_BRUSHES else "ink"
            for gg, op in brush_stroke(m["points"], wt + 2 * o.get("width", 2.0), ob,
                                       tuple(m.get("taper", (0.1, 0.12))), m.get("pressure"), S, m.get("smooth", True)):
                items.append((gg if clip is None else gg.intersection(clip), self.pal.get(o.get("color", self.ink)), op))
        b = m.get("brush", "ink")
        if b in LEGACY_BRUSHES:
            for gg, op in brush_stroke(m["points"], wt, b, tuple(m.get("taper", (0.18, 0.28))),
                                       m.get("pressure"), S, m.get("smooth", True), m.get("closed", False)):
                items.append((gg if clip is None else gg.intersection(clip), col, op * m.get("opacity", 1.0)))
        else:   # parametric preset (pen/brushes/*.json, a path, or an inline dict): CSP-style effectors etc.
            import brushes
            for gg, c, op in brushes.paint(b, m["points"], m.get("pressure"), m.get("tilt"), S, col,
                                           None if preset_size else wt, m.get("closed", False)):
                items.append((gg if clip is None else gg.intersection(clip), self.pal.snap(c), op * m.get("opacity", 1.0)))
        self._track("mark:" + str(m.get("weight", "detail")), wt)
        return items

    def stroke(self, sid, points, weight="detail", brush="ink", color=None, taper=(0.18, 0.28), pressure=None,
               smooth=True, opacity=1.0, outline=None, closed=False):
        m = dict(points=points, weight=weight, brush=brush, color=color or self.ink, taper=taper, pressure=pressure,
                 smooth=smooth, opacity=opacity, outline=outline, closed=closed)
        self.add(sid, self._mark(m, self._rng(sid)))

    def flat(self, fid, geom, color, opacity=1.0):
        """plain fill, no outline, no silhouette (cast shadows, glows, backgrounds)"""
        self.add(fid, [(geom, self.pal.get(color), opacity)])

    def glow(self, gid, cx, cy, r, color, rings=5, opacity=0.5):
        items = []
        for i in range(rings):
            k = 1 - i / rings
            items.append((ellipse(cx, cy, r * k, r * k * 0.98, wobble=r * 0.012 * k, seed=i), self.pal.get(color), opacity / rings * 1.6))
        self.add(gid, items)

    def occlusion(self, behind_id, front_id, radius=6.0, color=None):
        """AO on part `behind` where part `front` overlaps/touches it (inserted just after `behind`'s layer)"""
        b, f = self.parts.get(behind_id), self.parts.get(front_id)
        if b is None or f is None:
            self.problems.append({"code": "AO_MISSING_PART", "where": f"{behind_id}<-{front_id}", "detail": "unknown part id",
                                  "fix": "declare both parts before the occlusion"}); return
        col = self.pal.get(color or self.ink)
        bands = contact_occlusion(b, f, radius)
        if not bands: return
        idx = next(i for i, (gid, _) in enumerate(self.layers) if gid == behind_id)
        gid, items = self.layers[idx]
        # insert before the part's outline (last item) so the line stays crisp on top
        self.layers[idx] = (gid, items[:-1] + [(g, col, op) for g, op in bands] + items[-1:])

    # ----------------------------------------------------------------- output
    def silhouettes(self):
        out = []
        for grp, ids in self.groups.items():
            g = unary_union([self.parts[i] for i in ids]).buffer(0.3).buffer(-0.3)
            out.append((grp, g))
        return out

    def svg(self, background=None):
        body = []
        if background: body.append(f'<rect width="{self.w}" height="{self.h}" fill="{self.pal.get(background)}"/>')
        for gid, items in self.layers:
            body.append(_group(gid, items))
        if self.silhouette:
            for grp, g in self.silhouettes():
                w = self.wt("outer")
                sil = ink_outline(Polygon(max(_polys(g), key=lambda p: p.area).exterior) if _polys(g) else g, w, self.light,
                                  self.outer_lift, self.seed + 7)
                body.append(_group(f"silhouette_{grp}", [(sil, self.pal.get(self.ink), 1.0)]))
                self._track("outer", w)
        return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" width="{self.w}" height="{self.h}">'
                + "".join(body) + "</svg>\n")


def _polys(g):
    if g.is_empty: return []
    if isinstance(g, Polygon): return [g]
    return [p for p in getattr(g, "geoms", []) if isinstance(p, Polygon)] + \
           [q for p in getattr(g, "geoms", []) if not isinstance(p, Polygon) for q in _polys(p)]


def path_d(g, simplify=0.06):
    parts = []
    for p in _polys(g):
        if p.area < 0.02: continue
        p = orient(p.simplify(simplify, preserve_topology=True) if simplify else p, -1.0)
        if p.is_empty: continue
        for ring in [p.exterior] + list(p.interiors):
            c = list(ring.coords)[:-1]
            if len(c) < 3: continue
            parts.append("M" + " L".join(f"{x:.2f} {y:.2f}" for x, y in c) + "Z")
    return " ".join(parts)


def _group(gid, items):
    out = []
    for g, col, op in items:
        if g is None or g.is_empty: continue
        d = path_d(g)
        if not d: continue
        o = f' fill-opacity="{op:.3f}"' if op < 0.999 else ""
        out.append(f'<path d="{d}" fill="{col}"{o}/>')
    return f'<g id="{gid}">' + "".join(out) + "</g>" if out else ""


def _texture_impl(self, geom, tx, tone, S):
    t = tx.get("type"); items = []; col = self.pal.get(tx["color"]) if tx.get("color") else tone("shadow")
    wt = self.wt(tx.get("weight", "hair"))
    if t == "wood":
        lines, rings = wood_grain(geom, tx.get("angle", 0.0), tx.get("spacing", 4.5), tx.get("knots", 2), S, wt)
        for i, cl in enumerate(lines):
            for gg, op in brush_stroke(cl, wt * (0.7 + 0.5 * ((i * 37) % 10) / 10), "ink", (0.3, 0.3), seed=S + i, smooth=False):
                items.append((gg.intersection(geom), col, op * tx.get("opacity", 0.85)))
        for i, r in enumerate(rings):
            for gg, op in brush_stroke(r, wt * 1.1, "ink", (0.0, 0.0), seed=S + 50 + i, smooth=False, closed=True):
                items.append((gg.intersection(geom), tone("deep"), op * 0.9))
    elif t == "stone":
        cracks, pits = stone_marks(geom, S, tx.get("cracks", 3), tx.get("pits", 7), tx.get("size", 1.0))
        for p in pits:
            items.append((p.intersection(geom), tone("deep"), 0.85))
            items.append((affinity.translate(p, -self.light[0] * 0.9, -self.light[1] * 0.9).difference(p).intersection(geom),
                          tone("light"), 0.9))
        ink = self.pal.get(tx.get("crack_color", self.ink))
        for i, cl in enumerate(cracks):
            for gg, op in brush_stroke(cl, self.wt(tx.get("crack_weight", "detail")) * 0.85, "ink", (0.0, 0.7), seed=S + i, smooth=False):
                items.append((gg.intersection(geom), ink, op))
    elif t == "cloth":
        lines = cloth_folds(geom, tx.get("pins", []), S, tx.get("count", 3), tx.get("length", 0.35))
        for i, cl in enumerate(lines):
            P = _v(cl); N = normals(P)
            shade_line = [tuple(p) for p in P + N * wt * 2.2]
            for gg, op in brush_stroke(shade_line, wt * 3.2, "ink", (0.2, 0.7), seed=S + i):
                items.append((gg.intersection(geom), tone("shadow"), 0.9))
            for gg, op in brush_stroke(cl, self.wt(tx.get("fold_weight", "detail")), "ink", (0.15, 0.75), seed=S + 40 + i):
                items.append((gg.intersection(geom), self.pal.get(self.ink), op))
    elif t == "speckle":
        pts = stipple_points(geom.buffer(-1), tx.get("spacing", 6.0), S, tx.get("density", 0.5))
        dots = [ellipse(x, y, tx.get("r", 0.8)) for x, y in pts]
        if dots: items.append((unary_union(dots), col, tx.get("opacity", 0.6)))
    else:
        self.problems.append({"code": "TEXTURE_UNKNOWN", "where": t, "detail": f"unknown texture '{t}'",
                              "fix": "use wood, stone, cloth or speckle"})
    return items


Drawing._texture = _texture_impl


# ===================================================================== JSON scene -> Drawing
SCENE_DOC = r"""
pen scene JSON (a drawing is data). Coordinates are SVG units, y down. Parts paint back->front in list order.
{
  "pen": 1, "w": 256, "h": 256, "seed": 3,
  "light": [-0.6, -0.8],                       # direction TOWARD the light (upper-left here)
  "palette": {"ink": "#1d1520", "brass": "#c8963c", "glass": {"base": "#ffd97a", "shadow": "#e8a23c"}},
  "palette_lock": true,                        # any colour outside palette (+ its ramps) -> PALETTE_OFF problem
  "weights": {"outer": 5, "inner": 2.6, "detail": 1.4, "hair": 0.8},   # line-weight hierarchy
  "silhouette": true, "outer_lift": 0.0,      # ink the union silhouette of each group at `outer` weight, last
  "lint_ignore": [],                           # e.g. ["NEAR_MISS"] for deliberately broken dry-brush/pencil lines
  "background": null,                          # palette ref -> full-canvas rect (otherwise transparent)
  "parts": [
    {"id": "glow", "glow": {"c": [128, 140], "r": 90, "color": "glass.highlight", "rings": 6, "opacity": 0.5}},
    {"id": "shadow", "flat": {"type": "ellipse", "c": [128, 300], "r": [70, 10]}, "color": "ink", "opacity": 0.25},
    {"id": "body", "shape": SHAPE, "fill": "brass", "line": "inner" | "outer" | "detail" | 2.0 | null,
     "lift": 0.0,                              # 0..1: lines lift off (thin out) on the lit side
     "line_color": "glass.deep",               # colour-held interior line instead of ink (inner forms, glows)
     "shade": {"cel": 0.28, "deep": 0.12, "rim": 0.04, "highlight": "spec"|"band"|"both"|null, "hl_size": 0.22},
     "hatch": {"where": "shadow"|"deep"|"all", "angle": 45, "spacing": 5, "cross": false, "weight": "hair", "bend": 0.0},
     "stipple": {"where": "shadow", "spacing": 4, "r": 0.7, "density": 0.8},
     "texture": {"type": "wood", "angle": 0, "spacing": 4.5, "knots": 2}
              | {"type": "stone", "cracks": 3, "pits": 7}
              | {"type": "cloth", "pins": [[x, y, angle_deg?], ...], "count": 3, "length": 0.35}
              | {"type": "speckle", "spacing": 6, "density": 0.5, "r": 0.8},
     "folds": true,                            # tube shapes: crease marks inside bent joints
     "marks": [STROKE, ...],                   # detail strokes owned by the part ("clip": true clips to it)
     "group": "main", "silhouette": true, "opacity": 1},
    {"id": "whisker", "stroke": STROKE},
    {"id": "ao1", "occlusion": {"behind": "body", "front": "arm", "radius": 6}}
  ]
}
SHAPE = {"type": "blob", "points": [[x,y],...], "tension": 0.45, "wobble": 1.2}
      | {"type": "ellipse", "c": [x,y], "r": [rx,ry] | r, "rotate": 0, "wobble": 0}
      | {"type": "rect", "xywh": [x,y,w,h], "r": 6, "rotate": 0, "wobble": 0}
      | {"type": "poly", "points": [...], "round": 0, "wobble": 0}
      | {"type": "tube", "points": [[hip],[knee],[ankle]], "widths": [30,24,18], "round": 0.42}   # bendable limb
      | {"type": "union"|"difference"|"intersection", "of": [SHAPE, SHAPE, ...]}  # difference = first minus rest
      | {"type": "offset", "of": SHAPE, "d": -3}
      | {"type": "ref", "id": "body"}                                       # reuse a declared part's shape
  any SHAPE may add: "translate": [dx,dy], "rotate": deg, "scale": s|[sx,sy], "origin": [x,y], "mirror": x
STROKE = {"points": [[x,y],...], "weight": "detail"|number, "brush": "ink"|"marker"|"dry"|"pencil",
          "color": "ink", "taper": [0.18, 0.28], "pressure": [0.6, 1, 0.8], "smooth": true, "closed": false,
          "opacity": 1, "outline": {"color": "ink", "width": 2}, "tilt": [0.5, ...]}
  "brush" may also be a PRESET: a built-in name (g_pen, pencil, dry_ink, flat_marker, watercolor, charcoal,
  jitter_dab), a path to a preset JSON, or an inline preset dict (schema: `cli.py brush-schema`, pen/README.md).
"""


def build_shape(s, parts, seed=0):
    t = s.get("type"); sd = s.get("seed", seed)
    if t == "blob": g = blob(s["points"], s.get("tension", 0.45), s.get("wobble", 0.0), sd)
    elif t == "ellipse":
        r = s["r"]; rx, ry = (r, r) if not isinstance(r, (list, tuple)) else r
        g = ellipse(s["c"][0], s["c"][1], rx, ry, s.get("rotate_e", 0.0), s.get("wobble", 0.0), sd)
    elif t == "rect": g = rect(*s["xywh"], r=s.get("r", 0.0), wobble=s.get("wobble", 0.0), seed=sd)
    elif t == "poly": g = poly(s["points"], s.get("round", 0.0), s.get("wobble", 0.0), sd)
    elif t == "tube":
        g, info = tube(s["points"], s["widths"], s.get("round", 0.42), s.get("wobble", 0.0), sd)
        s["_info"] = info
    elif t in ("union", "difference", "intersection"):
        gs = [build_shape(x, parts, sd + i) for i, x in enumerate(s["of"])]
        if t == "union": g = unary_union(gs)
        elif t == "difference": g = gs[0].difference(unary_union(gs[1:]))
        else:
            g = gs[0]
            for x in gs[1:]: g = g.intersection(x)
    elif t == "offset": g = build_shape(s["of"], parts, sd).buffer(s["d"], quad_segs=8)
    elif t == "ref":
        if s["id"] not in parts: raise ValueError(f"shape ref to unknown part '{s['id']}' (declare it earlier)")
        g = parts[s["id"]]
    else: raise ValueError(f"unknown shape type '{t}'")
    return transform_geom(g, s)


def scene_to_drawing(sc):
    d = Drawing(sc["w"], sc["h"], sc.get("palette"), sc.get("light", (-0.6, -0.8)), sc.get("seed", 0), sc.get("weights"),
                sc.get("palette_lock", True), silhouette=sc.get("silhouette", True), outer_lift=sc.get("outer_lift", 0.0))
    for i, p in enumerate(sc.get("parts", [])):
        pid = p.get("id", f"part{i}")
        try:
            if "glow" in p:
                gl = p["glow"]; d.glow(pid, gl["c"][0], gl["c"][1], gl["r"], gl["color"], gl.get("rings", 5), gl.get("opacity", 0.5))
            elif "flat" in p:
                d.flat(pid, build_shape(p["flat"], d.parts, d.seed + i), p.get("color", "ink"), p.get("opacity", 1.0))
            elif "stroke" in p:
                d.add(pid, d._mark(dict(p["stroke"]), d._rng(pid)))
            elif "occlusion" in p:
                o = p["occlusion"]; d.occlusion(o["behind"], o["front"], o.get("radius", 6.0), o.get("color"))
            elif "shape" in p:
                shp = p["shape"]; g = build_shape(shp, d.parts, d.seed + i)
                folds = shp.get("_info", {}).get("bends") if p.get("folds") else None
                d.part(pid, g, p.get("fill"), p.get("shade"), p.get("hatch"), p.get("stipple"), p.get("texture"),
                       p.get("line", "inner"), p.get("group", "main"), p.get("silhouette", True), p.get("opacity", 1.0),
                       p.get("light"), p.get("lift", 0.0), p.get("marks"), folds=folds, line_color=p.get("line_color"))
            else:
                d.problems.append({"code": "PART_KIND", "where": pid, "detail": "part has no shape/stroke/flat/glow/occlusion",
                                   "fix": "see `pen.py schema`"})
        except (KeyError, ValueError, TypeError) as e:
            d.problems.append({"code": "PART_ERROR", "where": pid, "detail": f"{type(e).__name__}: {e}", "fix": "see `pen.py schema`"})
    return d
