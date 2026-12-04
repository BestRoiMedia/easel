"""creature.py (Phase 31, spec section 21): animals and invented creatures built from species skeletons and masses, posed and drawn as explicit vector items.

Pipeline: a species table (joints in a standing template, trunk/neck/head cross-section stations, covering, markings, colours) -> solve() poses it (gait, spine, neck, head, expression, style) into 3D joints with two-bone IK and a ground plane
-> parts: lofted meshes and flat forms in model units (1 unit = point of shoulder to point of buttock = "BL") -> render(): view projection, form shadow from face normals, covering marks, markings, line work.
Model axes: +x the animal's forward, +y up, +z the animal's left. No image generation; every mark is a polygon derived from the solved form.

SOURCES. None of Mitch's books cover animal anatomy (spec_status risks). Every proportion, joint position, gait pose and expression mapping in this file is `estimated` from general comparative anatomy, the same for each species table unless a comment says otherwise:
digitigrade carnivore legs (wrist and heel carried off the ground, standing on the toes), unguligrade horse legs (standing on the tip of one digit, the "knee" of the foreleg is the carpus and the hock is the ankle), the bird wing as an arm with a reduced hand
(humerus, radius/ulna, carpometacarpus; primaries on the hand, secondaries on the ulna), the bird foot (three toes forward, hallux back), sprawling reptile limbs (femur/humerus held out sideways), the insect plan (three tagmata; six legs and wings from the thorax only).
Gait footfall orders (walk lateral sequence LH-LF-RH-RF, trot diagonal pairs, gallop suspension with the legs gathered under the body) are facts first shown photographically by Muybridge in the 1870s-80s; the numeric offsets here are estimated.
DATA/characters/poses.json (one gentle line of action), DATA/animation/cycles.json generic_walk (weight over the contact foot; body highest at passing) and DATA/speed/rules.json (planes of tone) guide gesture and shading in general terms; no number from them is reused as animal anatomy.
Measured values: none. Checks and tests are geometry and bookkeeping: they cannot say a drawing is good or that it reads as the species.
"""
import math, zlib
import numpy as np
import shapely
from shapely.geometry import LineString, MultiPoint, MultiPolygon, Point, Polygon
from shapely.ops import unary_union
import pen

TAU = math.tau
INK = "#231d1c"


def seed_of(*key): return zlib.crc32("|".join(str(k) for k in key).encode()) & 0xffffffff
def _rad(d): return math.radians(float(d))
def _v(*a): return np.array(a, float)
def _unit(v):
    v = np.asarray(v, float); n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v * 0
def _rgb(h): h = str(h).lstrip("#"); return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], float) / 255.0
def _hex(c): return "#" + "".join(f"{int(np.clip(round(float(v) * 255), 0, 255)):02x}" for v in c)
def mix(a, b, t): return _hex(_rgb(a) * (1 - t) + _rgb(b) * t)
def _shade(c, amt=.42): return mix(c, "#2b2645", amt)          # form shadow leans cool (estimated; DATA/master_color: shadow is not black)
def _lift(c, amt=.42): return mix(c, "#fff4dc", amt)           # lit plane leans warm (estimated)
def _ang2(v): return math.degrees(math.atan2(v[1], v[0]))


# ===================================================================== view
class View:
    """orthographic-or-lens projection of model units. yaw 0 = pure side view, the animal's forward = image right; yaw>0 turns the head end toward the viewer. pitch>0 = camera above."""
    def __init__(self, at, scale, yaw=0.0, pitch=0.0, facing=1, lens=None):
        y, p = _rad(yaw), _rad(pitch)
        Ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [math.sin(y), 0, -math.cos(y)]])     # model (x,y,z) -> view (right, up, toward viewer); model axes are left-handed, so this has det -1 on purpose
        Rp = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
        self.R = Rp @ Ry; self.at = (float(at[0]), float(at[1])); self.scale = float(scale); self.facing = 1 if int(facing) >= 0 else -1; self.lens = float(lens) if lens else None; self.yaw = float(yaw); self.pitch = float(pitch)

    def view(self, P): return np.einsum("ij,...j->...i", self.R, np.asarray(P, float))

    def project(self, P):
        Q = self.view(P); z = Q[..., 2]
        k = (self.lens / np.maximum(self.lens - z, .15)) if self.lens else 1.0
        xy = np.stack([self.at[0] + self.facing * Q[..., 0] * self.scale * k, self.at[1] - Q[..., 1] * self.scale * k], axis=-1)
        return xy, z

    def pt(self, P): return self.project(np.asarray(P, float)[None])[0][0]

    def near_lateral(self):
        """model z sign of the side facing the viewer"""
        return -1.0 if self.R[2, 2] < 0 else 1.0


# ===================================================================== lofts
def catmull(P, sub):
    P = np.asarray(P, float); n = len(P)
    if n < 3: return np.vstack([P[i] + (P[i + 1] - P[i]) * t for i in range(n - 1) for t in np.linspace(0, 1, sub, endpoint=False)] + [P[-1:]]) if n == 2 else P
    Q = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]]); out = []
    for i in range(1, n):
        p0, p1, p2, p3 = Q[i - 1], Q[i], Q[i + 1], Q[i + 2]
        for t in np.linspace(0, 1, sub, endpoint=False):
            out.append(.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(P[-1]); return np.asarray(out)


def rings(c, lat, up, rl, ru, rd, m=28):
    c, lat, up = np.asarray(c, float), np.asarray(lat, float), np.asarray(up, float); rl, ru, rd = np.asarray(rl, float), np.asarray(ru, float), np.asarray(rd, float)
    th = np.linspace(0, TAU, m, endpoint=False); co = np.cos(th)[None]; si = np.sin(th)[None]; rv = np.where(si >= 0, ru[:, None], rd[:, None])
    return c[:, None] + lat[:, None] * (co * rl[:, None])[..., None] + up[:, None] * (si * rv)[..., None]


def loft_stations(ST, m=28, sub=3):
    """ST: stations [(c(3), lat(3), up(3), rl, ru, rd)...] -> mesh"""
    c = np.array([s[0] for s in ST], float); lat = np.array([s[1] for s in ST], float); up = np.array([s[2] for s in ST], float); r = np.array([s[3:6] for s in ST], float)
    C = catmull(c, sub); Lat = catmull(lat, sub); Up = catmull(up, sub); R = np.maximum(catmull(r, sub), .0015)
    Lat = np.array([_unit(l) for l in Lat]); Up = np.array([_unit(u) for u in Up])
    return rings(C, Lat, Up, R[:, 0], R[:, 1], R[:, 2], m)


def chain_mesh(pts, rads, lat=(0, 0, 1), sub=4, m=22):
    """a limb or tail along a 3D polyline. rads: per point (rl, r_front, r_back). Rings are perpendicular to the local direction, front = cross(lat, t)."""
    pts = np.asarray(pts, float); n = len(pts); ST = []
    for i in range(n):
        t = pts[min(i + 1, n - 1)] - pts[max(i - 1, 0)]; t = _unit(t); l = _unit(np.asarray(lat, float) - t * float(np.dot(lat, t)))
        if np.linalg.norm(l) < 1e-6: l = _unit(np.cross(t, (1, 0, 0)))
        u = _unit(np.cross(l, t)); r = rads[i]
        ST.append((pts[i], l, u, r[0], r[1], r[2] if len(r) > 2 else r[1]))
    return loft_stations(ST, m, sub)


def surface(M, u, theta):
    """a point on a mesh: u 0..1 along the rings, theta deg around (0 = lateral +, 90 = up)"""
    n, m = M.shape[:2]; uu = np.clip(float(u), 0, 1) * (n - 1); i0 = int(min(n - 2, math.floor(uu))); fu = uu - i0
    t = (float(theta) % 360) / 360 * m; j0 = int(math.floor(t)) % m; ft = t - math.floor(t); j1 = (j0 + 1) % m
    return (M[i0, j0] * (1 - ft) + M[i0, j1] * ft) * (1 - fu) + (M[i0 + 1, j0] * (1 - ft) + M[i0 + 1, j1] * ft) * fu


def two_bone(a, target, l1, l2, hint):
    """joint b of the chain a-b-target; hint is the 3D direction the joint bends toward. Returns (b, target_reached): the target is pulled in when out of reach."""
    a, target, hint = np.asarray(a, float), np.asarray(target, float), np.asarray(hint, float)
    d = target - a; D = float(np.linalg.norm(d)); u = _unit(d); maxr = (l1 + l2) * .995; minr = abs(l1 - l2) * 1.02 + 1e-4
    if D > maxr: D = maxr; target = a + u * D
    if D < minr: D = minr; target = a + u * D
    h = _unit(hint - u * float(np.dot(hint, u)))
    if np.linalg.norm(h) < 1e-6: h = _unit(np.cross(u, (0, 0, 1)))
    f = (l1 * l1 - l2 * l2 + D * D) / (2 * D); g = math.sqrt(max(0.0, l1 * l1 - f * f))
    return a + u * f + h * g, target


# ===================================================================== geometry for drawing
def round_poly(g, r):
    if g is None or g.is_empty or r <= 0: return g
    o = g.buffer(r, 3).buffer(-2 * r, 3).buffer(r, 3)
    return o if not o.is_empty else g


def _polys(g):
    if g is None or g.is_empty: return []
    if g.geom_type == "Polygon": return [g]
    return [p for p in getattr(g, "geoms", []) if p.geom_type == "Polygon" and not p.is_empty]


def largest(g):
    ps = _polys(g)
    return max(ps, key=lambda p: p.area) if ps else None


def silhouette(xy):
    """(n,m,2) ring points -> union of hulls of consecutive rings"""
    pts = [np.vstack([xy[i], xy[i + 1]]) for i in range(len(xy) - 1)]
    hulls = [MultiPoint([tuple(q) for q in p]).convex_hull for p in pts]
    hulls = [h for h in hulls if h.geom_type == "Polygon" and h.area > 1e-4]
    return unary_union(hulls).buffer(0) if hulls else None


def quads_union(xy, mask):
    """the projected quads of a mesh where mask (n-1,m) holds, unioned"""
    n, m = xy.shape[:2]; ii, jj = np.nonzero(mask)
    if len(ii) == 0: return None
    j2 = (jj + 1) % m
    coords = np.stack([xy[ii, jj], xy[ii, j2], xy[ii + 1, j2], xy[ii + 1, jj], xy[ii, jj]], axis=1)
    polys = shapely.polygons(shapely.linearrings(coords)); polys = shapely.buffer(polys, 0)
    polys = polys[~shapely.is_empty(polys)]
    return shapely.union_all(polys) if len(polys) else None


def quad_field(M, V):
    """per-quad view-space normal (with the mirror applied) plus u, theta"""
    n, m = M.shape[:2]; Q = V.view(M); j2 = (np.arange(m) + 1) % m
    a, b, c, d = Q[:-1], Q[:-1][:, j2], Q[1:][:, j2], Q[1:]
    N = np.cross(c - a, d - b); N = N / np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-9)
    ctr = (a + b + c + d) / 4; ax = Q.mean(axis=1); ax = (ax[:-1] + ax[1:]) / 2
    sign = np.sign(np.einsum("...i,...i", N, ctr - ax[:, None])); sign[sign == 0] = 1
    N = N * sign[..., None]; N[..., 0] *= V.facing
    uu = (np.arange(n - 1) + .5) / (n - 1); th = (np.arange(m) + .5) / m * 360.0
    return {"N": N, "u": uu, "th": th, "U": np.repeat(uu[None], m, 0).T, "TH": np.repeat(th[None], n - 1, 0)}


def smooth_noise(n, rng, bands=5):
    """a smooth 1-periodic value 0..1 at n points; clumps fur and breaks up edges"""
    x = np.arange(n) / max(n, 1) * TAU; v = np.zeros(n); amp = 1.0
    for k in range(1, bands + 1):
        v += amp * np.sin(x * (2 ** k + 1) + rng.uniform(0, TAU)); amp *= .6
    v = (v - v.min()) / max(1e-6, v.max() - v.min()); return v


def tapered_stroke(P, w0, w1):
    """a polygon around a polyline tapering from half-width w0 to w1; never self-intersecting at these small sizes after buffer(0)"""
    P = np.asarray(P, float)
    if len(P) < 2: return None
    d = np.gradient(P, axis=0); d = d / np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-6)[:, None]; n = np.column_stack([-d[:, 1], d[:, 0]]); w = np.linspace(w0, w1, len(P))[:, None]
    ring = np.vstack([P + n * w, (P - n * w)[::-1]]); g = Polygon(ring)
    return g if g.is_valid else g.buffer(0)


def arm_shape(xy, w):
    """a tapered wing-arm silhouette: thin at both ends, thickest near the elbow"""
    P = np.asarray(xy, float); n = len(P); d = np.gradient(P, axis=0); d = d / np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-6)[:, None]; nr = np.column_stack([-d[:, 1], d[:, 0]]); t = np.linspace(0, 1, n); wv = w * (.25 + .75 * np.sin(np.pi * np.clip(t * 1.05, 0, 1)) ** .7)[:, None]
    ring = np.vstack([P + nr * wv, (P - nr * wv)[::-1]]); g = Polygon(ring); return g if g.is_valid else g.buffer(0)


def tangent_at(xy, i):
    return _unit(xy[min(i + 1, len(xy) - 1)] - xy[max(i - 1, 0)])


def edge_flow(poly, xy, flip=1.0):
    """boundary samples of poly with an outward normal and the flow direction from the nearest ring centre of the mesh projection"""
    ext = np.asarray(poly.exterior.coords)[:-1]
    c = xy.mean(axis=1); d = np.gradient(c, axis=0); d = d / np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-6)[:, None] * flip
    ring = LineString(np.vstack([ext, ext[:1]])); L = ring.length
    return ring, L, c, d


def _outward(ring, p, t):
    n = np.array([t[1], -t[0]]); q = Point(p + n * .6)
    return n if not Polygon(ring).contains(q) else -n


def fur_edge(poly, xy, length, spacing, rng, flip=1.0, zone=None):
    """a silhouette with clumped tufts: hair lies with the flow, so the outline breaks most where the flow leaves the form"""
    if poly is None or poly.is_empty or length <= .4: return poly
    poly = largest(poly) or poly
    ring, L, c, d = edge_flow(poly, xy, flip); n = int(L / max(spacing, 1.2))
    if n < 8: return poly
    clump = smooth_noise(n, rng); tufts = []
    for k in range(n):
        s = (k + rng.uniform(-.25, .25)) / n * L
        s = s % L
        p = np.array(ring.interpolate(s).coords[0]); q = np.array(ring.interpolate((s + .6) % L).coords[0]); t = _unit(q - p); nr = _outward(ring, p, t)
        i = int(np.argmin(np.hypot(*(c - p).T))); f = d[i]
        keep = float(nr @ f)
        if keep < -.55: continue                                   # hair flowing back into the form does not break the outline (estimated)
        amp = zone(i / max(1, len(c) - 1)) if zone else 1.0
        if clump[k] < .34 and rng.random() < .75: continue         # smooth runs between clumps: an even row of spikes reads as a saw, not fur (estimated)
        ln = length * amp * (.35 + 1.0 * clump[k] ** 1.3) * rng.uniform(.8, 1.15)
        if ln < max(2.4, length * .45): continue                  # a tuft under this is an ink bead, not a clump
        a = _unit(nr * .5 + f * (.95 - .3 * keep)); w = max(.7, ln * .5); sgn = 1 if rng.random() < .5 else -1
        tip = p + a * ln; mid = p + a * ln * .55 + t * sgn * ln * .10
        tufts.append(Polygon([p - t * w, mid - t * w * .35, tip, mid + t * w * .55, p + t * w, p - nr * w]).buffer(0))
    return unary_union([poly] + tufts).buffer(0)


# ===================================================================== species tables
# Quadruped template: joints and stations in BL units in the standing pose, y = height above the ground, x forward from the middle of the trunk.
# fore/hind: joints [(x, y[, z])...] root -> tip with per-joint radii (lateral, front, back). All `estimated` (see the file header).
def _T(*rows): return [tuple(float(v) for v in r) for r in rows]


SPECIES = {}
PLANS = ("quadruped", "bird", "serpent", "fish", "insect")
LEG_COUNT = {"quadruped": 4, "bird": 2, "serpent": 0, "fish": 0, "insect": 6}
WING_COUNT = {"bird": 2}


def _sp(name, **kw): SPECIES[name] = dict(kw, name=name); return SPECIES[name]


_sp("horse", plan="quadruped", foot="unguligrade", cover="hide", fur=0.0,
    # horse: withers height about one body length (a square horse); head about .4 of height; chest about half of height (standard conformation, estimated)
    trunk=_T((-.54, .80, .05, .05, .09), (-.47, .82, .11, .13, .16), (-.36, .81, .165, .17, .21), (-.22, .79, .17, .17, .23), (-.02, .76, .185, .19, .26), (.18, .79, .19, .20, .25), (.32, .80, .165, .22, .25), (.42, .75, .12, .20, .22), (.50, .71, .065, .12, .14)),
    fore=dict(pts=_T((.36, .66, .13), (.23, .53, .13), (.25, .28, .125), (.24, .105, .125), (.28, .0, .125)), r=_T((.11, .15, .14), (.07, .085, .09), (.040, .048, .046), (.034, .040, .044), (.052, .058, .05)), mid=_T((.08, .10, .10), (.05, .058, .060), (.024, .030, .030), (.032, .034, .034))),
    hind=dict(pts=_T((-.36, .75, .135), (-.22, .54, .15), (-.44, .34, .135), (-.40, .105, .13), (-.36, .0, .13)), r=_T((.15, .19, .16), (.105, .125, .12), (.042, .050, .058), (.036, .040, .044), (.052, .056, .05)), mid=_T((.13, .16, .14), (.06, .075, .085), (.026, .032, .034), (.032, .034, .034))),
    neck=_T((.36, .86, .09, .19, .17), (.47, 1.03, .072, .125, .135), (.56, 1.19, .056, .095, .10), (.62, 1.31, .048, .072, .078)), head=dict(len=.42, ang=-46, kind="equine",
        st=_T((0, .14, .16, .18, 0), (.10, .17, .22, .30, -.02), (.26, .19, .24, .34, -.05), (.42, .17, .22, .22, -.04), (.62, .12, .16, .14, -.04), (.82, .105, .13, .13, -.05), (.95, .105, .12, .13, -.06), (1.0, .07, .07, .08, -.06)),
        ear=dict(s=.04, lat=.11, up=.17, len=.24, w=.07, rot=8, inner=.6, shape="leaf"), eye=dict(s=.30, lat=.165, up=.08, r=.052, forward=20, kind="horse"), jaw=dict(s0=.62, s1=.97, drop=-.19, angle=18), muzzle="horse"),
    tail=dict(kind="hair", base=(-.53, .86), ang=-100, len=.72, r0=.035, spread=.11, locks=26), mane=dict(locks=34, len=.22), hooves=True,
    col=dict(base="#8a5a32", light="#c08e58", shadow="#50301c", belly="#6d4526", mark="#2e1f18", hoof="#2d2622", eye="#2a1810", nose="#3a2a24", mouth="#402a26", inner="#5e3d2c", hair="#231814"),
    marks=[dict(part="head", kind="blaze", col="#efe6d5", u=[.2, 1.0]), dict(part="leg_hr", kind="sock", col="#efe6d5", u=[.82, 1]), dict(part="leg_hl", kind="sock", col="#efe6d5", u=[.82, 1])])

_sp("wolf", plan="quadruped", foot="digitigrade", cover="fur", fur=.05,
    # dog-family plan: deep chest, narrow waist, straight back; legs carried on the toes (estimated)
    trunk=_T((-.53, .58, .05, .05, .07), (-.46, .60, .10, .11, .13), (-.36, .61, .125, .135, .165), (-.20, .61, .125, .14, .155), (0, .63, .14, .16, .20), (.18, .64, .16, .18, .25), (.32, .65, .155, .19, .26), (.42, .62, .115, .16, .21), (.50, .58, .06, .09, .13)),
    fore=dict(pts=_T((.35, .50, .105), (.23, .365, .105), (.26, .125, .10), (.30, .045, .10), (.36, 0, .10)), r=_T((.075, .115, .105), (.058, .075, .075), (.030, .040, .036), (.044, .045, .04), (.042, .022, .02)), mid=_T((.06, .08, .075), (.038, .05, .05), (.028, .034, .032), (.044, .034, .032))),
    hind=dict(pts=_T((-.36, .58, .11), (-.19, .405, .115), (-.43, .215, .11), (-.40, .055, .105), (-.33, 0, .105)), r=_T((.105, .15, .125), (.07, .09, .085), (.032, .036, .05), (.04, .04, .04), (.04, .022, .02)), mid=_T((.09, .125, .105), (.045, .058, .062), (.03, .03, .034), (.04, .032, .032))),
    neck=_T((.36, .66, .11, .15, .19), (.47, .79, .095, .135, .165), (.57, .90, .08, .105, .125), (.63, .97, .075, .095, .10)), head=dict(len=.38, ang=-12, kind="canine",
        st=_T((0, .15, .19, .17, .0), (.12, .23, .28, .24, .02), (.26, .27, .29, .28, .0), (.40, .22, .22, .23, -.04), (.50, .15, .15, .17, -.09), (.70, .125, .13, .155, -.11), (.88, .115, .12, .145, -.12), (1.0, .075, .075, .09, -.12)),
        ear=dict(s=.14, lat=.17, up=.26, len=.30, w=.13, rot=-8, inner=.55, shape="tri"), eye=dict(s=.44, lat=.155, up=.10, r=.072, forward=46, kind="round"), jaw=dict(s0=.46, s1=.92, drop=-.20, angle=22), muzzle="canine"),
    tail=dict(kind="brush", base=(-.51, .64), ang=-112, len=.50, r0=.04, r1=.07, r2=.016, curl=-16),
    col=dict(base="#8d857a", light="#cfc7b6", shadow="#4c4752", belly="#d9d2c0", mark="#3c3731", hoof="#26211f", eye="#c2912f", nose="#1d1a1a", mouth="#7a3a3a", inner="#3f3530", hair="#3c3731"),
    marks=[dict(part="trunk", kind="saddle", col="#3f3a37", u=[.05, .95], width=88, opacity=.42, wob=.7), dict(part="trunk", kind="belly", col="#d9d2c0", u=[.05, .95], width=48, opacity=.8, wob=.7), dict(part="head", kind="mask", col="#ddd6c6", u=[.45, 1.0], opacity=.85), dict(part="neck", kind="saddle", col="#3f3a37", u=[0, .9], width=78, opacity=.4, wob=.7), dict(part="neck", kind="belly", col="#d9d2c0", u=[.1, 1], width=56, opacity=.6, wob=.7)])

SPECIES["dog"] = dict(SPECIES["wolf"], name="dog", fur=.022,
    col=dict(SPECIES["wolf"]["col"], base="#b57a3e", light="#e0b477", shadow="#6b3e2a", belly="#efe0c2", mark="#3a2719", eye="#3b2412", nose="#1d1a1a"),
    marks=[dict(part="trunk", kind="belly", col="#efe0c2", u=[.0, 1]), dict(part="head", kind="mask", col="#efe0c2", u=[.55, 1.0]), dict(part="neck", kind="belly", col="#efe0c2", u=[0, 1]), dict(part="leg_fl", kind="sock", col="#efe0c2", u=[.55, 1]), dict(part="leg_fr", kind="sock", col="#efe0c2", u=[.55, 1])])
SPECIES["dog"]["head"] = dict(SPECIES["wolf"]["head"], ear=dict(s=.10, lat=.2, up=.22, len=.34, w=.17, rot=-30, inner=.6, shape="drop", drop=.95))

_sp("cat", plan="quadruped", foot="digitigrade", cover="fur", fur=.014,
    # cat: long supple back, hips higher than shoulders, short round face, tail about two-thirds of the body or more (estimated)
    trunk=_T((-.50, .48, .05, .05, .07), (-.42, .50, .10, .11, .13), (-.32, .50, .14, .14, .165), (-.14, .47, .135, .13, .165), (.05, .45, .125, .125, .16), (.20, .44, .125, .135, .17), (.33, .44, .12, .14, .165), (.43, .40, .08, .10, .13), (.48, .375, .04, .05, .08)),
    fore=dict(pts=_T((.33, .34, .082), (.24, .235, .082), (.26, .08, .08), (.285, .03, .08), (.33, 0, .08)), r=_T((.058, .085, .08), (.042, .058, .055), (.028, .032, .032), (.036, .034, .03), (.036, .02, .018)), mid=_T((.048, .06, .058), (.03, .038, .038), (.026, .03, .028), (.036, .028, .026))),
    hind=dict(pts=_T((-.37, .42, .09), (-.22, .285, .095), (-.43, .155, .09), (-.40, .04, .085), (-.345, 0, .085)), r=_T((.085, .135, .10), (.055, .075, .07), (.026, .03, .042), (.03, .03, .03), (.036, .02, .018)), mid=_T((.07, .10, .09), (.04, .05, .052), (.024, .026, .03), (.034, .026, .026))),
    neck=_T((.36, .50, .07, .11, .13), (.43, .58, .065, .095, .11), (.47, .635, .065, .09, .09)), head=dict(len=.30, ang=-8, kind="feline",
        st=_T((0, .22, .25, .22, 0), (.15, .36, .40, .36, .02), (.35, .42, .44, .40, 0), (.55, .38, .36, .34, -.05), (.72, .24, .22, .26, -.13), (.88, .18, .15, .19, -.18), (1.0, .10, .08, .11, -.19)),
        ear=dict(s=.20, lat=.30, up=.36, len=.40, w=.26, rot=14, inner=.6, shape="tri"), eye=dict(s=.60, lat=.21, up=.13, r=.082, forward=55, kind="slit"), jaw=dict(s0=.7, s1=.97, drop=-.26, angle=26), muzzle="feline"),
    tail=dict(kind="taper", base=(-.51, .50), ang=196, len=.74, r0=.036, r1=.03, r2=.018, curl=-95),
    col=dict(base="#a2968a", light="#ddd2c0", shadow="#54505e", belly="#ece4d4", mark="#3b3531", hoof="#d8c9b8", eye="#9db545", nose="#c97a7a", mouth="#7a3a3a", inner="#d8a8a0", hair="#3b3531"),
    marks=[dict(part="trunk", kind="stripes", col="#3b3531", u=[.05, .92], freq=11, width=.32, th=[20, 165], wob=.5), dict(part="trunk", kind="belly", col="#ece4d4", u=[.0, 1]), dict(part="tail", kind="bands", col="#3b3531", u=[.2, 1], freq=7, width=.42), dict(part="head", kind="brow", col="#3b3531", u=[.05, .55]), dict(part="leg_fl", kind="bands", col="#3b3531", u=[.25, .75], freq=4, width=.3), dict(part="leg_hl", kind="bands", col="#3b3531", u=[.15, .72], freq=4, width=.3), dict(part="leg_fr", kind="bands", col="#3b3531", u=[.25, .75], freq=4, width=.3), dict(part="leg_hr", kind="bands", col="#3b3531", u=[.15, .72], freq=4, width=.3)])

GAITS = {  # foot offsets (dx BL ahead of template, lift BL), per foot fl fr hl hr; body drop, trunk pitch deg, spine arch; flex rotates the distal leg (estimated poses; footfall facts per Muybridge)
    "stand":  dict(f=dict(fl=(.0, 0, 0), fr=(.09, 0, 0), hl=(.0, 0, 0), hr=(-.10, 0, 0))),
    "walk":   dict(f=dict(fl=(.15, 0, 0), fr=(-.16, .10, 34), hl=(-.20, 0, 0), hr=(.20, 0, 0)), drop=.0, arch=.0),                        # lateral sequence moment: one fore in swing, three on the ground
    "trot":   dict(f=dict(fl=(.16, 0, 0), fr=(-.20, .16, 50), hl=(-.22, .11, 52), hr=(.14, 0, 0)), drop=.02, pitch=1),                     # diagonal pair on the ground (fl+hr)
    "gallop": dict(f=dict(fl=(.20, .14, 42), fr=(.10, .20, 62), hl=(.16, .22, 55), hr=(.26, .16, 50)), rise=.10, arch=.05, pitch=-3, airborne=True),  # the gathered suspension Muybridge photographed
    "bound":  dict(f=dict(fl=(.34, .12, 8), fr=(.26, .16, 14), hl=(-.34, .10, 6), hr=(-.40, .06, 4)), rise=.12, arch=-.04, pitch=8, airborne=True),      # legs extended, in the air
    "stalk":  dict(f=dict(fl=(.16, 0, 0), fr=(-.10, .10, 40), hl=(-.12, 0, 0), hr=(.08, 0, 0)), drop=.13, pitch=-5, arch=.0),
    "crouch": dict(f=dict(fl=(.04, 0, 0), fr=(.04, 0, 0), hl=(.12, 0, 0), hr=(.12, 0, 0)), drop=.17, pitch=-7, arch=.03),
    "sit":    dict(f=dict(fl=(.02, 0, 0), fr=(.02, 0, 0), hl=(.28, 0, 0), hr=(.28, 0, 0)), drop=.0, pitch=38, sit=True),
    "rear":   dict(f=dict(fl=(.16, .42, 64), fr=(.05, .48, 76), hl=(.14, 0, 0), hr=(.06, 0, 0)), drop=.0, pitch=38, rearing=True, biped=True),
}
EXPRESSIONS = ("neutral", "alert", "calm", "happy", "fear", "aggression", "sleepy")
# species-aware expression: per family, ear swivel (deg back), tail lift (deg), lid 0..1 upper-lid closure, mouth 0..1, snarl, hackle, brow. estimated from common behaviour: a dog's bared teeth with ears forward is a threat, a cat flattens ears and arches, a horse pins ears back; a wagging dog's tail is high; a fish and an insect have no lids or lips.
EXPR = {
    "canine": dict(neutral=dict(), alert=dict(ear=-12, tail=14, lid=-.08, head=-6), calm=dict(ear=16, tail=-14, lid=.22), happy=dict(ear=16, tail=30, mouth=.45, tongue=1, lid=.12), fear=dict(ear=62, tail=-42, lid=-.05, head=10), aggression=dict(ear=-6, tail=12, snarl=1, mouth=.42, lid=.2, brow=1, hackle=1, head=8), sleepy=dict(ear=30, tail=-20, lid=.7)),
    "feline": dict(neutral=dict(), alert=dict(ear=-10, tail=10, lid=-.1), calm=dict(ear=10, lid=.45, tail=-6), happy=dict(ear=6, tail=26, lid=.32), fear=dict(ear=70, tail=-34, lid=-.1, arch=.06, hackle=1, mouth=.25), aggression=dict(ear=78, tail=-10, mouth=.5, snarl=1, lid=.15, brow=1, arch=.07, hackle=1), sleepy=dict(ear=18, lid=.82, tail=-8)),
    "equine": dict(neutral=dict(), alert=dict(ear=-14, tail=12, lid=-.08, head=-14), calm=dict(ear=24, tail=-5, lid=.26, head=14), happy=dict(ear=4, tail=6, lid=.1), fear=dict(ear=40, tail=20, lid=-.12, white=1, head=-10), aggression=dict(ear=88, tail=10, mouth=.25, snarl=1, lid=.14, head=12), sleepy=dict(ear=30, lid=.72, head=22, tail=-8)),
    "avian": dict(neutral=dict(), alert=dict(crest=1, lid=-.08), calm=dict(lid=.2), happy=dict(crest=.5), fear=dict(mouth=.3, lid=-.1), aggression=dict(mouth=.55, crest=1, lid=.1, brow=1), sleepy=dict(lid=.75)),
    "saurian": dict(neutral=dict(), alert=dict(lid=-.08, head=-8), calm=dict(lid=.3), happy=dict(lid=.2), fear=dict(mouth=.5, lid=-.1), aggression=dict(mouth=.75, lid=.08, brow=.6, head=-6), sleepy=dict(lid=.8)),
    "piscine": dict(neutral=dict(), alert=dict(fin=1), calm=dict(fin=-.5), happy=dict(mouth=.2), fear=dict(mouth=.5, fin=1), aggression=dict(mouth=.7, fin=1), sleepy=dict(fin=-.8)),
    "insect": dict(neutral=dict(), alert=dict(antenna=-14), calm=dict(antenna=12), happy=dict(antenna=-6), fear=dict(antenna=30), aggression=dict(antenna=-24, mouth=.5), sleepy=dict(antenna=26)),
}
FAMILY = {"equine": "equine", "canine": "canine", "feline": "feline", "avian": "avian", "saurian": "saurian", "piscine": "piscine", "insect": "insect"}


# ===================================================================== parts
def part(name, kind, mesh=None, cover=None, col="base", side=None, fur=0.0, parent=None, joint=None, blend=0.0, flip=1.0, shade=True, zone=None):
    return dict(name=name, kind=kind, mesh=mesh, cover=cover, col=col, side=side, fur=fur, parent=parent, joint=joint, blend=blend, flip=flip, shade=shade, zone=zone, extras=[], flats=[], ink=True, far=False)


def _sag(x, y, z=0.0): return np.array([x, y, z], float)


class Body:
    """the trunk's pose: maps standing-template points to posed model points. arch bows the spine (+ up), pitch tips the front up about the pivot."""
    def __init__(self, drop=0.0, rise=0.0, pitch=0.0, arch=0.0, pivot=(0.0, .55), xshift=0.0):
        self.drop, self.rise, self.pitch, self.arch, self.pivot, self.xshift = float(drop), float(rise), float(pitch), float(arch), (float(pivot[0]), float(pivot[1])), float(xshift)

    def __call__(self, p):
        x, y = float(p[0]), float(p[1]); z = float(p[2]) if len(p) > 2 else 0.0
        y += self.arch * math.sin(math.pi * np.clip((x + .55) / 1.1, 0, 1))
        c, s = math.cos(_rad(self.pitch)), math.sin(_rad(self.pitch)); dx, dy = x - self.pivot[0], y - self.pivot[1]
        return _sag(self.pivot[0] + dx * c - dy * s + self.xshift, self.pivot[1] + dx * s + dy * c - self.drop + self.rise, z)

    def rotate(self, v):
        c, s = math.cos(_rad(self.pitch)), math.sin(_rad(self.pitch)); return np.array([v[0] * c - v[1] * s, v[0] * s + v[1] * c, v[2] if len(v) > 2 else 0.0])


def _rot2(v, deg):
    c, s = math.cos(_rad(deg)), math.sin(_rad(deg)); return np.array([v[0] * c - v[1] * s, v[0] * s + v[1] * c])


def _bone_len(pts, i): return float(np.linalg.norm(np.asarray(pts[i + 1], float) - np.asarray(pts[i], float)))


def solve_leg(pts, root3, side, foot, kind, ground=0.0, hint_add=None):
    """pts: standing template (0 root, 1 mid, 2 carpus/hock, 3 fetlock/ball, 4 tip), each (x, y[, z]) with z the unsigned distance from the midline. foot = (dx, lift, flex). Returns (joints, info)."""
    P = [np.array([p[0], p[1], (p[2] if len(p) > 2 else 0.0) * side], float) for p in pts]; dx, lift, flex = foot
    sgn = -1.0 if kind == "fore" else 1.0                                       # fore: carpus flexes so the paw trails back (cw); hind: hock flexes so the toes come forward (ccw)
    rot = lambda v, deg: np.array([*_rot2(v[:2], deg), v[2]])
    v34 = rot(P[4] - P[3], sgn * flex * 1.5); v23 = rot(P[3] - P[2], sgn * flex); tip_t = np.array([P[4][0] + dx, ground + float(lift), P[4][2]])
    p3 = tip_t - v34; p2 = p3 - v23
    l1, l2 = float(np.linalg.norm(P[1] - P[0])), float(np.linalg.norm(P[2] - P[1])); a = np.asarray(root3, float)
    d0 = P[2] - P[0]; m = P[1] - P[0]; hint = m - d0 * float(np.dot(m, d0) / max(1e-9, np.dot(d0, d0)))
    if hint_add is not None: hint = _unit(hint) + np.asarray(hint_add, float)
    b, reached = two_bone(a, p2, l1, l2, hint)
    j3 = reached + v23; tip = j3 + v34
    return [a, b, reached, j3, tip], dict(planted=float(lift) <= 1e-6, lift=float(lift))


def _leg_rads(T, n):
    r = T["r"]; mid = T.get("mid"); out = []
    for i in range(n):
        out.append(r[i])
        if mid is not None and i < n - 1: out.append(mid[i])
    return out


def _leg_points(J, has_mid):
    out = []
    for i in range(len(J)):
        out.append(J[i])
        if has_mid and i < len(J) - 1: out.append((J[i] + J[i + 1]) * .5)
    return out


def tail_points(base, ang, length, curl=0.0, n=9, wave=0.0, z=0.0):
    pts = [np.array([base[0], base[1], z], float)]; a = float(ang); step = length / (n - 1)
    for i in range(1, n):
        t = i / (n - 1); a2 = a + curl * t * t + wave * math.sin(t * 5.0)
        pts.append(pts[-1] + step * np.array([math.cos(_rad(a2)), math.sin(_rad(a2)), 0.0]))
    return np.asarray(pts)


def quadruped(T, S, V, X):
    """T = species table (styled), S = op spec, V = view, X = expression values. Returns (parts, skeleton)."""
    gait_name = S.get("gait", "stand"); G = GAITS.get(gait_name)
    if G is None: raise ValueError(f"unknown gait '{gait_name}'; gaits: {', '.join(GAITS)}")
    fl = T["fore"]["pts"]; hl = T["hind"]["pts"]; pitch = float(G.get("pitch", 0)) + float(S.get("body_pitch", 0)); arch = float(G.get("arch", 0)) + float(X.get("arch", 0)) + float(S.get("arch", 0))
    pivot = (hl[0][0], hl[0][1]); drop = float(G.get("drop", 0)) + float(S.get("drop", 0)); rise = float(G.get("rise", 0)) + float(S.get("rise", 0))
    if G.get("sit"):                                              # hips near the ground; the trunk tips only as far as straight forelegs allow (estimated: a sitting dog or cat rests on hock and rump)
        hip_y = hl[0][1] * .30; drop += hl[0][1] - hip_y; Lf = sum(float(np.linalg.norm(np.asarray(fl[i + 1], float)[:2] - np.asarray(fl[i], float)[:2])) for i in range(4)) * .95; D = float(np.hypot(fl[0][0] - hl[0][0], fl[0][1] - hl[0][1])); pitch = float(S.get("body_pitch", math.degrees(math.asin(np.clip((Lf - hip_y) / D, -.2, .85)))))
    if G.get("rearing"): drop += -.04
    B = Body(drop, rise, pitch, arch, pivot if (G.get("sit") or G.get("rearing")) else (0.0, T["trunk"][4][1]))
    parts = []; J = {}; legs = {}
    # trunk
    centres = []
    for s in T["trunk"]: centres.append(B((s[0], s[1])))
    ST = []
    for i, s in enumerate(T["trunk"]):
        t = _unit(centres[min(i + 1, len(centres) - 1)] - centres[max(i - 1, 0)]); up = _unit(np.array([-t[1], t[0], 0.0]))
        ST.append((centres[i], np.array([0, 0, 1.0]), up, s[2], s[3], s[4]))
    trunk = part("trunk", "trunk", loft_stations(ST, 36, 9), T["cover"], fur=T["fur"])
    parts.append(trunk)
    J.update(pelvis=B((hl[0][0], hl[0][1] + .02)), thorax=B((fl[0][0] - .05, fl[0][1] + .1)), withers=B((T["fore"]["pts"][0][0] - .05, T["trunk"][6][1] + T["trunk"][6][3])))
    # legs
    planted = {}
    side_map = {"fl": ("fore", 1.0), "fr": ("fore", -1.0), "hl": ("hind", 1.0), "hr": ("hind", -1.0)}
    omit = _omit_set(S)
    near = V.near_lateral()
    for key, (kk, sd) in side_map.items():
        LT = T[kk]; foot = dict(G["f"][key]) if isinstance(G["f"][key], dict) else None
        foot = G["f"][key]; root = B((LT["pts"][0][0], LT["pts"][0][1], sd * abs(LT["pts"][0][2])))
        if G.get("sit") or G.get("rearing"):                       # feet stay under their own joint when the trunk tips (the template x would be behind the pivot)
            d_ = root[0] - LT["pts"][0][0]; foot = (foot[0] + d_ * (1.0 if kk == "fore" else .75), foot[1], foot[2])
        if rise: foot = (foot[0], foot[1] + rise * .65, foot[2])
        joints, info = solve_leg(LT["pts"], root, sd, foot, kk, hint_add=(0.0, 1.4, 0.0) if G.get("sit") and kk == "hind" else None)   # sitting: the stifle folds up beside the body, not down through the ground
        legs[key] = joints; planted[key] = info["planted"] and rise == 0
        if key in omit: continue
        rads = _leg_rads(LT, 5); mesh_j = list(joints)
        if T.get("foot") == "unguligrade" and T.get("foot_override", {}).get(kk) is None:      # the leg stops at the coronet; the hoof carries the rest of the digit
            mesh_j[4] = joints[3] + (joints[4] - joints[3]) * .55
        pts3 = _leg_points(mesh_j, LT.get("mid") is not None)
        cap = joints[0] + (joints[0] - joints[1]) * .32; pts3 = [cap] + pts3; rads = [(LT["r"][0][0] * .45, LT["r"][0][1] * .5, LT["r"][0][2] * .5)] + rads   # a round start inside the trunk, not a flat ring
        nm = f"leg_{key}"; mesh = chain_mesh(pts3, rads, (0, 0, 1), 3, 18)
        P = part(nm, "leg", mesh, T["cover"], side="near" if sd * near > 0 else "far", fur=T["fur"] * .32, parent="trunk", joint=joints[0], blend=max(LT["r"][0]) * 1.25)
        P["far"] = P["side"] == "far"; P["limb_key"] = key; P["joints"] = joints
        parts.append(P); _foot_part(parts, T, key, joints, P, kk)
    # neck
    neck_rot = -pitch * .75 + float(X.get("head", 0)) * -.0 + float(S.get("neck", 0)); nk = []
    base3 = B((T["neck"][0][0], T["neck"][0][1]))
    for s in T["neck"]:
        d = _rot2(np.array([s[0] - T["neck"][0][0], s[1] - T["neck"][0][1]]), pitch + neck_rot); nk.append(base3 + np.array([d[0], d[1], 0.0]))
    STn = [(nk[0] - _unit(nk[1] - nk[0]) * T["neck"][0][3] * .55, np.array([0, 0, 1.0]), _unit(np.array([-(nk[1] - nk[0])[1], (nk[1] - nk[0])[0], 0.0])), T["neck"][0][2] * .5, T["neck"][0][3] * .55, T["neck"][0][4] * .55)]
    for i, s in enumerate(T["neck"]):
        t = _unit(nk[min(i + 1, len(nk) - 1)] - nk[max(i - 1, 0)]); up = _unit(np.array([-t[1], t[0], 0.0])); STn.append((nk[i], np.array([0, 0, 1.0]), up, s[2], s[3], s[4]))
    neck = part("neck", "neck", loft_stations(STn, 28, 5), T["cover"], fur=T["fur"] * 1.35, parent="trunk", joint=nk[0], blend=max(T["neck"][0][3:5]) * 1.35, zone=(lambda u: 1.0 - .45 * u))
    neck["cuts"] = [(nk[-1], max(T["neck"][-1][3:5]) * 1.5)]; parts.append(neck); J["neck"] = nk[0]; J["occiput"] = nk[-1]
    # head
    Hd = T["head"]; turn = float(S.get("turn", 0)); roll = float(S.get("tilt", 0)); ang = float(Hd["ang"]) - float(X.get("head", 0)) + float(S.get("head_pitch", 0)) + (pitch * .25 if G.get("sit") or G.get("rearing") else 0.0)
    hP = _make_head(parts, T, Hd, nk[-1], ang, turn, roll, X, S, V)
    J.update(hP["joints"])
    # tail
    _tail(parts, T, B, X, S, J)
    if T.get("spines"): _spines(parts, T, trunk["mesh"], near)
    if T.get("mane"): _mane(parts, T, neck, nk, Hd, J, V, S, near)
    wings = T.get("wings")
    if wings: _graft_wings(parts, T, B, J, S, V, near)
    J.update(_named(legs)); _part_overrides(parts, T)
    skeleton = {"joints": J, "planted": planted, "legs": legs, "airborne": bool(G.get("airborne")) or not any(planted.values()), "biped": bool(G.get("biped")), "gait": gait_name, "pitch": pitch}
    return parts, skeleton


def _omit_set(S): return {str(o).replace("leg_", "") for o in (S.get("omit") or ())}


def _named(legs):
    out = {}
    names = ("root", "mid", "car", "fet", "tip")
    for k, jj in legs.items():
        for n, p in zip(names, jj): out[f"{k}.{n}"] = p
    return out


def _foot_part(parts, T, key, joints, P, kk):
    foot = T.get("foot", "digitigrade"); fj = T.get("foot_override", {}).get(kk, foot)
    a, b, c = joints[2], joints[3], joints[4]
    if fj == "unguligrade":          # one digit: pastern slopes to a hoof whose sole rests flat (estimated)
        top = b + (c - b) * .5; r0 = T[kk]["r"][3][1] * 1.0; r1 = T[kk]["r"][4][1] * 1.06; fx = _unit(np.array([1.0, 0, 0])); lat = np.array([0, 0, 1.0])
        planted_flat = abs(c[1]) < 1e-6
        if planted_flat:                                                       # horizontal rings: the sole rests flat, the wall slopes forward (estimated)
            cb = np.array([c[0] + r1 * .04, c[1], c[2]]); ch = np.array([(top[0] + c[0]) * .5 + r1 * .08, (top[1] + c[1]) * .5, c[2]])
            mesh = loft_stations([(top, lat, fx, r0 * .92, r0, r0), (ch, lat, fx, (r0 + r1) * .46, (r0 + r1) * .52, (r0 + r1) * .46), (cb, lat, fx, r1 * .95, r1 * 1.08, r1 * .86), (cb + np.array([0, .001, 0]), lat, fx, r1 * .94, r1 * 1.07, r1 * .85)], 18, 2)
        else:                                                                  # a lifted hoof keeps the pastern's direction
            mesh = chain_mesh([top, (top + c) * .5, c], [(r0 * .92, r0, r0), ((r0 + r1) * .46, (r0 + r1) * .5, (r0 + r1) * .46), (r1 * .95, r1 * 1.05, r1 * .88)], lat, 3, 18)
        parts.append(part(P["name"].replace("leg", "hoof"), "hoof", mesh, "horn", col="hoof", side=P["side"], parent=P["name"], joint=None))
        parts[-1]["far"] = P["far"]
    elif fj == "plantigrade": pass
    elif fj == "talon":
        _talon_foot(parts, T, P, joints)
    else:                            # digitigrade: the paw's toes; drawn as toe lobes and claw hooks at the tip (estimated)
        ball = b; tip = c; d = _unit(tip - ball); r = float(T[kk]["r"][3][0]); L_ = float(np.linalg.norm(tip - ball))
        Ptoes = []
        for k, off in enumerate((-.7, -.2, .3, .75)):
            z = off * r * .9; root = ball + d * L_ * .1 + np.array([0, 0, z]); t = tip + d * L_ * .12 + np.array([0, 0, z * 1.05])
            Ptoes.append((root, t, k))
        P["toes"] = Ptoes


def _talon_foot(parts, T, P, joints):
    # bird/griffin foot: three toes forward, the hallux back, each ending in a talon (estimated)
    b, c = joints[3], joints[4]; d = _unit(c - b); L_ = float(np.linalg.norm(c - b)); fwd = _unit(np.array([d[0], 0, d[2]]) if abs(d[0]) + abs(d[2]) > .05 else np.array([1, 0, 0.0])); lat = _unit(np.cross(fwd, (0, 1, 0)))
    r0 = float(T["talon_r"] if "talon_r" in T else .02)
    toes = []
    for k, (a_, l_) in enumerate(((-26, 1.0), (0, 1.15), (26, .95), (180, .72))):
        ca, sa = math.cos(_rad(a_)), math.sin(_rad(a_)); dirn = _unit(fwd * ca + lat * sa); tip = b + dirn * L_ * l_ * .9 + np.array([0, -(b[1] - c[1]) * .98, 0])
        mid = b * .45 + tip * .55 + np.array([0, (b[1] - c[1]) * .06, 0]); m = chain_mesh([b, mid, tip], [(r0, r0, r0), (r0 * .85, r0 * .85, r0 * .85), (r0 * .7, r0 * .7, r0 * .7)], (0, 0, 1), 3, 10)
        P_t = part(f"{P['name']}_toe{k}", "toe", m, "scale", col="foot", side=P["side"], parent=P["name"]); P_t["far"] = P["far"]; P_t["shade"] = True
        hook = tip + dirn * L_ * .24 + np.array([0, -L_ * .14, 0]); tal = chain_mesh([tip + np.array([0, r0 * .3, 0]), tip * .5 + hook * .5 + np.array([0, r0 * .35, 0]), hook], [(r0 * .7, r0 * .7, r0 * .7), (r0 * .46, r0 * .46, r0 * .46), (.0015, .0015, .0015)], (0, 0, 1), 3, 8)
        P_t["talon"] = tal; toes.append(P_t)
    parts.extend(toes); P["talon_foot"] = True


def _make_head(parts, T, Hd, base, ang, turn, roll, X, S, V):
    near = V.near_lateral(); hlen = float(Hd["len"]); a = _rad(ang)
    hF = np.array([math.cos(a), math.sin(a), 0.0]); hU = np.array([-math.sin(a), math.cos(a), 0.0]); hL = np.array([0, 0, 1.0])
    if turn:
        t = _rad(turn); c, s = math.cos(t), math.sin(t); R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]); hF, hU, hL = R @ hF, R @ hU, R @ hL
    if roll:
        t = _rad(roll); c, s = math.cos(t), math.sin(t); hU, hL = hU * c + hL * s, -hU * s + hL * c
    H = dict(base=base, hF=hF, hU=hU, hL=hL, len=hlen)
    st0 = [list(r) for r in Hd["st"]]; f_ = st0[0]; l_ = st0[-1]; st = [[f_[0] - .10, f_[1] * .4, f_[2] * .4, f_[3] * .4, f_[4]], [f_[0] - .05, f_[1] * .8, f_[2] * .8, f_[3] * .8, f_[4]]] + st0 + [[l_[0] + .03, l_[1] * .55, l_[2] * .55, l_[3] * .55, l_[4]]]     # rounded ends: a head is not a cut pipe
    mouth = float(X.get("mouth", 0.0)); jaw = Hd.get("jaw"); mopen = mouth > .05 and jaw is not None
    upper = []
    for s, w, u, d, l in st:
        d2 = d
        if mopen and s >= jaw["s0"]: d2 = d * .62                                  # the muzzle's lower half becomes the jaw when the mouth opens
        upper.append((base + hF * s * hlen + hU * l * hlen, hL, hU, w * hlen, u * hlen, d2 * hlen))
    mesh = loft_stations(upper, 34, 4)
    P = part("head", "head", mesh, T["cover"], fur=T["fur"] * .42, parent="neck", joint=base, blend=(max(Hd["st"][0][2:4]) * hlen) * 1.25, zone=(lambda u: 1 - .75 * u)); P["H"] = H; P["head_meta"] = Hd; P["head_st"] = st
    side_ = near
    eyep = Hd["eye"]; J = {"nose": base + hF * hlen * 1.02 + hU * Hd["st"][-1][4] * hlen, "head_c": base + hF * hlen * .35, "eye": base + hF * eyep["s"] * hlen + hU * eyep["up"] * hlen}
    if mopen:
        # lower jaw: a separate loft rotated about the hinge
        hinge = base + hF * jaw["s0"] * hlen + hU * (Hd["st"][2][4] - Hd["st"][2][3] * .65) * hlen
        a2 = a - _rad(mouth * float(jaw.get("angle", 24.0))); jF = np.array([math.cos(a2), math.sin(a2), 0.0]); jU = np.array([-math.sin(a2), math.cos(a2), 0.0])
        if turn:
            t = _rad(turn); c, s = math.cos(t), math.sin(t); R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]); jF, jU = R @ jF, R @ jU
        L_ = (jaw["s1"] - jaw["s0"]) * hlen; jws = []
        for t_, w, u, d in [(0, .15, .07, .16), (.35, .13, .07, .15), (.75, .1, .06, .12), (1.0, .06, .04, .06)]:
            jws.append((hinge + jF * t_ * L_, hL, jU, w * hlen, u * hlen, d * hlen))
        Pj = part("jaw", "jaw", loft_stations(jws, 20, 3), T["cover"], fur=T["fur"] * .3, parent="head", joint=hinge, blend=0, col="belly" if T["col"].get("belly") else "base"); Pj["far"] = False
        # interior
        P["mouth"] = dict(hinge=hinge, jF=jF, jU=jU, L=L_, open=mouth)
        parts.append(Pj)
    ear = Hd.get("ear")
    if ear:
        for sd in (near * -1, near):            # far ear first
            parts.append(_ear(T, H, ear, sd, X, near))
    parts.append(P)
    if Hd.get("muzzle") == "beak":
        B_ = Hd["beak"]; hk = float(B_.get("hook", .3)); a0 = base + hF * .78 * hlen + hU * float(B_.get("lift", .02)) * hlen; bl = float(B_["len"]) * hlen; d = float(B_.get("depth", .14)) * hlen; w_ = float(B_.get("w", .13)) * hlen
        tip = a0 + hF * bl - hU * hk * bl; mid = a0 + hF * bl * .55 + hU * .08 * bl; hook = tip - hU * hk * bl * .35 + hF * .02 * bl
        upper_mesh = chain_mesh([a0, mid, tip, hook] if hk > .05 else [a0, mid, tip], [(w_, d, d * .85), (w_ * .8, d * .75, d * .6), (w_ * .4, d * .32, d * .3)] + ([(.002, .002, .002)] if hk > .05 else []), hL, 3, 14)
        Pb = part("beak", "beak", upper_mesh, "horn", col="beak", parent="head", joint=a0); Pb["blend"] = 0
        o = float(X.get("mouth", 0)) * 30.0; lF = np.array(hF) * math.cos(_rad(o)) - np.array(hU) * math.sin(_rad(o)); lU = np.array(hU) * math.cos(_rad(o)) + np.array(hF) * math.sin(_rad(o)); gl = a0 - hU * d * .4
        low = chain_mesh([gl, gl + lF * bl * .55, gl + lF * bl * .92 - lU * bl * .05], [(w_ * .8, d * .32, d * .4), (w_ * .55, d * .22, d * .3), (w_ * .12, d * .06, d * .1)], hL, 3, 12)
        Pl = part("beak_lower", "beak", low, "horn", col="beak2" if T["col"].get("beak2") else "beak", parent="head", joint=gl); Pl["blend"] = 0; Pl["far"] = False
        parts.append(Pl); parts.append(Pb); J["beak_tip"] = tip; J["nose"] = tip
    return dict(joints=J, part=P)


def _ear(T, H, E, sd, X, near):
    base = H["base"] + H["hF"] * E["s"] * H["len"] + H["hU"] * E["up"] * H["len"] + H["hL"] * sd * E["lat"] * H["len"]
    swivel = float(X.get("ear", 0.0)); shape = E.get("shape", "tri"); L_ = E["len"] * H["len"]; w = E["w"] * H["len"]
    up = H["hU"] * math.cos(_rad(E.get("rot", 0))) + H["hL"] * sd * math.sin(_rad(E.get("rot", 0)))
    a = _rad(swivel); dirn = _unit(up * math.cos(a) - H["hF"] * math.sin(a))
    if shape == "drop":
        tip = base + H["hL"] * sd * w * .6 + dirn * L_ * .16 - H["hU"] * L_ * float(E.get("drop", .7)) + H["hF"] * L_ * .1
        ctrl = base + dirn * L_ * .22 + H["hL"] * sd * w * .9
        rib = catmull(np.array([base, ctrl, tip]), 6)
    else:
        rib = catmull(np.array([base, base + dirn * L_ * .5 + H["hF"] * L_ * .05, base + dirn * L_]), 6)
    side_ = _unit(H["hF"] * .75 + H["hL"] * sd * .3); pts_f = []; pts_b = []; n = len(rib); prof = {"tri": lambda t: (1 - t) ** .78, "leaf": lambda t: math.sin(math.pi * min(1, t * .92 + .05)) ** .7 * (1 - t * .25), "drop": lambda t: (1 - t) ** .5 * math.sin(min(1.0, t * 1.4 + .35) * 2.0)}
    pr = prof.get(shape, prof["tri"])
    for i, r in enumerate(rib):
        t = i / (n - 1); wd = w * pr(t); pts_f.append(r + side_ * wd); pts_b.append(r - side_ * wd * .9)
    outer = np.array(pts_f + pts_b[::-1]); center_in = base + (rib[-1] - base) * .08
    inner = np.array([center_in + (p - center_in) * float(E.get("inner", .6)) + H["hL"] * sd * .002 for p in outer])
    P = part(f"ear_{'l' if sd > 0 else 'r'}", "ear", None, None, side="near" if sd == near else "far", col="base"); P["far"] = sd != near
    P["flats"] = [dict(poly=outer, col="base", ink=True), dict(poly=inner, col="inner", ink=False)]
    P["ear_side"] = sd
    return P


def _tail(parts, T, B, X, S, J):
    tl = T.get("tail")
    if not tl: return
    base = B((tl["base"][0], tl["base"][1])); ang = float(tl["ang"]) + float(X.get("tail", 0)) + float(S.get("tail", 0))
    kind = tl.get("kind", "taper"); J["tail_base"] = base
    if kind == "hair":
        P = part("tail", "tail_hair", None, None, col="hair", parent="trunk", joint=base); P["hair"] = dict(base=base, ang=ang, len=tl["len"], r0=tl["r0"], spread=tl["spread"], locks=int(tl["locks"])); parts.append(P); J["tail_tip"] = base + np.array([math.cos(_rad(ang)), math.sin(_rad(ang)), 0]) * tl["len"]; return
    pts = tail_points(base, ang, tl["len"], float(tl.get("curl", 0)), n=9, z=0.0)
    r0, r1, r2 = tl["r0"], tl.get("r1", tl["r0"] * .8), tl.get("r2", .012)
    rads = [(r0 + (r1 - r0) * min(1, t * 2.2) + (r2 - r1) * max(0, t * 2.2 - 1) / 1.2,) * 3 for t in np.linspace(0, 1, 9)]
    P = part("tail", "tail", chain_mesh(pts, rads, (0, 0, 1), 3, 16), T["tail_cover"] if T.get("tail_cover") else T["cover"], fur=T["fur"] * (1.6 if kind == "brush" else 1.0), parent="trunk", joint=base, blend=r0 * 1.1); parts.append(P); J["tail_tip"] = pts[-1]
    if tl.get("tip_tuft"):
        tuft = part("tail_tuft", "hair", None, None, col="hair", parent="tail", joint=pts[-1]); d0 = _unit(pts[-1] - pts[-3]); rng = np.random.default_rng(seed_of(T["name"], "tuft")); locks = []
        for k in range(9):
            a = -.7 + 1.4 * k / 8 + rng.uniform(-.1, .1); d = _unit(np.array([d0[0] * math.cos(a) - d0[1] * math.sin(a), d0[0] * math.sin(a) + d0[1] * math.cos(a), 0.0])); ln = float(tl.get("tuft_len", .11)) * rng.uniform(.8, 1.2); pts_ = np.array([pts[-1] + d * ln * q + np.array([0, -.25 * q * q * ln, 0]) for q in np.linspace(0, 1, 7)]); locks.append(dict(pts=pts_, w=ln * .22, near=True))
        tuft["locks"] = locks; tuft["mass"] = True; parts.append(tuft); J["tail_tip"] = pts[-1] + d0 * float(tl.get("tuft_len", .11))


def _mane(parts, T, neck, nk, Hd, J, V, S, near):
    M = T["mane"]; mesh = neck["mesh"]; n = M["locks"]; L_ = float(M["len"]); rng = np.random.default_rng(seed_of(T["name"], "mane", S.get("seed", 1)))
    locks = []
    for i in range(n):
        u = (i + .5) / n; root = surface(mesh, .26 + u * .72, 96 + rng.uniform(-8, 8))
        d = _unit(np.array([-.45 - .1 * u, -1.0, near * .02])); ln = L_ * (.6 + .4 * math.sin(math.pi * u) ** .5 + rng.uniform(-.14, .14))
        wave = rng.uniform(-.5, .5)
        pts = [root + np.array([0, .012, 0]) + d * ln * q + np.array([-.04 * q * q * ln + wave * math.sin(q * 3.1) * .03 * ln, 0, near * (.02 + q * .02)]) for q in np.linspace(0, 1, 8)]
        locks.append(dict(pts=np.asarray(pts), w=L_ * (.06 + .05 * rng.random()), near=rng.random() < .8))
    P = part("mane", "hair", None, None, col="hair", parent="neck"); P["locks"] = locks; P["mass"] = True; parts.append(P)
    # forelock between the ears
    H = next(p for p in parts if p["name"] == "head")["H"]; root = H["base"] + H["hU"] * .21 * H["len"] + H["hF"] * .04 * H["len"]; fl = []
    for k in range(5):
        d = _unit(H["hF"] + H["hU"] * .1 + H["hL"] * (k / 4 - .5) * .35); ln = H["len"] * (.22 + .05 * (k % 2)); pts = [root + H["hL"] * (k / 4 - .5) * .06 * H["len"] + d * ln * q - H["hU"] * (.05 * H["len"] * q * q) for q in np.linspace(0, 1, 6)]
        fl.append(dict(pts=np.asarray(pts), w=H["len"] * .032, near=True))
    P2 = part("forelock", "hair", None, None, col="hair", parent="head"); P2["locks"] = fl; P2["after_head"] = True; parts.append(P2)


def P_legs_under(p): return p["kind"] == "leg" and p.get("under")


def order_parts(parts, V):
    """far side, then central forms by depth, then near limbs, then neck, head; wings by side"""
    def z(p):
        if p.get("mesh") is not None: return float(V.view(p["mesh"].reshape(-1, 3))[:, 2].mean())
        if p.get("flats"): return float(V.view(p["flats"][0]["poly"])[:, 2].mean())
        return 0.0
    rank = {"far": 0, None: 1, "near": 2}
    def key(p):
        k = p["kind"]; s = p.get("side")
        r = rank[s]
        if k == "tail" or k == "tail_hair": r = 1
        if k in ("neck", "jaw", "hair_front"): r = 3
        if k == "hair" and p["name"] == "mane": r = 3.1
        if k == "hoof": r = rank[s] + .05                     # the hoof sits over the end of its leg
        if P_legs_under(p): r = .5
        if k == "beak": r = 3.45
        if k == "ear" and s == "far": r = 3.2
        if k == "head": r = 3.4
        if k == "ear" and s == "near": r = 3.6
        if p["name"] == "forelock": r = 3.8
        return (r, z(p))
    return sorted(parts, key=key)


def mark_mask(mk, F, rng, M):
    """marking predicate on a mesh's u/theta grid: returns a boolean (n-1,m) mask"""
    U, TH = F["U"], F["TH"]; kind = mk["kind"]; ua, ub = mk.get("u", [0, 1]); s = (U >= ua) & (U <= ub); th = TH
    nz = rng.uniform(0, TAU, 6)
    wob = float(mk.get("wob", .25))
    noise = lambda: (np.sin(U * 17 + nz[0] + TH * .03) + .6 * np.sin(U * 41 + nz[1] + TH * .09) + .4 * np.sin(TH * .21 + nz[2])) / 2.0
    if kind == "belly":
        c = 270 + wob * 18 * noise(); hw = float(mk.get("width", 62)); return s & (np.abs(((th - c + 180) % 360) - 180) < hw)
    if kind == "saddle":
        c = 90 + wob * 16 * noise(); hw = float(mk.get("width", 62)); return s & (np.abs(((th - c + 180) % 360) - 180) < hw * (.8 + .3 * np.sin((U - ua) / max(1e-6, ub - ua) * math.pi)))
    if kind == "sock": return s & (U >= ua + wob * .02 * noise())
    if kind == "bands":
        f = float(mk.get("freq", 5)); w = float(mk.get("width", .4)); ph = ((U - ua) / max(1e-6, ub - ua) * f + .1 * noise()) % 1.0; return s & (ph < w)
    if kind == "stripes":          # vertical body bands, broken across the flank like a tabby or tiger coat (estimated)
        f = float(mk.get("freq", 9)); w = float(mk.get("width", .35)); tha, thb = mk.get("th", [15, 165]); phase = ((U - ua) / max(1e-6, ub - ua) * f + wob * .24 * noise() + .25 * (np.abs(((th - 90 + 180) % 360) - 180) / 90) ** 1.4) % 1.0
        return s & (th >= tha) & (th <= thb) & (phase < w) if tha < thb else s & (phase < w)
    if kind == "spots":
        f = float(mk.get("freq", 12)); w = float(mk.get("width", .55)); a = (U * f) + .5 * np.floor(TH / 360 * f) ; b = TH / 360 * f * 1.1; return s & ((np.sin(a * TAU) + np.sin(b * TAU) + .5 * noise()) > 2 * (1 - w))
    if kind == "mask":             # muzzle and cheek paler: the lower face in u range
        s = s & (U >= ua + .1 * noise())
        return s & (np.abs(((th - 270 + 180) % 360) - 180) < 112 + wob * 30 * noise())
    if kind == "blaze":            # white down the middle of the face
        return s & (np.abs(((th - 90 + 180) % 360) - 180) < 20 + wob * 8 * noise())
    if kind == "brow":
        return s & (np.abs(((th - 90 + 180) % 360) - 180) < 62) & (((U - ua) / max(1e-6, ub - ua) * 5 + .4 * noise()) % 1.0 < .42)
    if kind == "patch":
        c = float(mk.get("c", 90)); hw = float(mk.get("width", 40)); return s & (np.abs(((th - c + 180) % 360) - 180) < hw)
    raise ValueError(f"unknown marking kind '{kind}'")


# ===================================================================== rendering
def light3(light):
    if light is None: return _unit([-.55, .68, .48])
    if len(light) == 2: return _unit([float(light[0]), -float(light[1]), .55])        # canvas direction to the light, as figure.rig_shade reads it
    return _unit(light)


def _bilinear(xy, u, t):
    """fractional (u index along n, t index around m) on projected rings"""
    n, m = xy.shape[:2]; u = np.clip(u, 0, n - 1.0001); i0 = np.floor(u).astype(int); fu = u - i0; j0 = np.floor(t).astype(int) % m; ft = t - np.floor(t); j1 = (j0 + 1) % m
    return ((xy[i0, j0] * (1 - ft)[:, None] + xy[i0, j1] * ft[:, None]) * (1 - fu)[:, None] + (xy[i0 + 1, j0] * (1 - ft)[:, None] + xy[i0 + 1, j1] * ft[:, None]) * fu[:, None])


def _fur_ticks(P, xy, F, facing, dot, rng, flen, pal, weight, S):
    """short strokes following the coat, thickest near the terminator and on the shadow side; a fraction also lit on the light side"""
    n, m = xy.shape[:2]; area = float(np.sum(facing)) * max(1.0, (np.ptp(xy[..., 0]) * np.ptp(xy[..., 1])) / max(1, (n - 1) * m))
    N = int(np.clip(area / max(4.0, (flen * 1.4) ** 2), 20, 520))
    ii = rng.integers(0, n - 1, N); jj = rng.integers(0, m, N); keep = []
    dark = []; light = []
    for i, j in zip(ii, jj):
        if not facing[i, j]: continue
        if i < 1 or i > n - 3: continue
        d = dot[i, j]; band = math.exp(-((float(d) - .18) / .32) ** 2)
        if rng.random() > .25 + .75 * band: continue
        p = xy[i, j]; q = xy[min(i + 2, n - 1), (j + rng.integers(-1, 2)) % m]; f = _unit(q - p) * float(P["flip"])
        if not np.isfinite(f).all() or np.linalg.norm(f) < .1: continue
        ln = flen * rng.uniform(.55, 1.3); perp = np.array([-f[1], f[0]]); bow = rng.uniform(-.14, .14)
        s = np.array([p, p + f * ln * .5 + perp * ln * bow, p + f * ln])
        g = tapered_stroke(s, max(.22, weight * .26), .04)
        if g is None or g.is_empty: continue
        (light if d > .55 and rng.random() < .6 else dark).append(g)
    return (unary_union(dark) if dark else None), (unary_union(light) if light else None)


def _scale_pieces(P, xy, F, facing, dot, rng, pal, weight, S, density, scute=False):
    """staggered rows of overlapping scales laid on the mesh: each one a rounded lozenge with a darker trailing edge and a lit leading plane"""
    n, m = xy.shape[:2]; Q = np.asarray(xy, float)
    span_u = float(np.mean(np.hypot(*(Q[1:] - Q[:-1]).reshape(-1, 2).T))); span_t = float(np.mean(np.hypot(*(Q[:, 1:] - Q[:, :-1]).reshape(-1, 2).T)))
    size = max(density, 2.4)                                                           # px between scale rows
    du = max(.6, size / max(span_u, 1e-3)); dt = max(.5, size * 1.06 / max(span_t, 1e-3)); rows = int((n - 1) / du); cols = int(m / dt)
    dark, lite, fill = [], [], []
    for r in range(rows):
        for c in range(cols):
            uc = (r + .5) * du; tc = (c + .5 + (.5 if r % 2 else 0.0)) * dt
            i = int(min(n - 2, uc)); j = int(tc) % m
            if not facing[i, j]: continue
            u = np.array([uc + du * .62, uc, uc - du * .62, uc]); t = np.array([tc, tc + dt * .56, tc, tc - dt * .56])
            a, b, c2, d = _bilinear(Q, u, t); cc = (a + b + c2 + d) / 4; area = abs((c2 - a)[0] * (d - b)[1] - (c2 - a)[1] * (d - b)[0]) * .5
            if area < 1.0 or area > (size * 4) ** 2: continue
            pts = np.array([a, b, c2, d]); g = Polygon(cc + (pts - cc) * .9).buffer(0)
            if g.is_empty: continue
            lit = float(dot[i, j])
            trail = tapered_stroke(catmull(np.array([b, a + (cc - a) * .28, d]), 5), max(.22, min(.8, weight * .36)), max(.14, weight * .22))
            if trail is not None and not trail.is_empty: dark.append(trail)
            if lit > .58 and rng.random() < .7: lite.append(Polygon(cc + (np.array([(a + cc) * .5, (b + cc) * .5, (d + cc) * .5]) - cc)).buffer(0))
    return (unary_union(dark) if dark else None), (unary_union([q for q in lite if not q.is_empty]) if lite else None)


def _feather_marks(P, xy, F, facing, dot, rng, pal, weight, S, spacing):
    """overlapping contour feathers on the body: rows of U-shaped tips pointing tailward"""
    n, m = xy.shape[:2]; Q = np.asarray(xy, float); span_u = float(np.mean(np.hypot(*(Q[1:] - Q[:-1]).reshape(-1, 2).T))); span_t = float(np.mean(np.hypot(*(Q[:, 1:] - Q[:, :-1]).reshape(-1, 2).T)))
    du = max(.7, spacing / max(span_u, 1e-3)); dt = max(.7, spacing * 1.05 / max(span_t, 1e-3)); rows = int((n - 1) / du); cols = int(m / dt); dark = []; lite = []
    for r in range(rows):
        for c in range(cols):
            uc = (r + .5) * du; tc = (c + .5 + (.5 if r % 2 else 0)) * dt; i = int(min(n - 2, uc)); j = int(tc) % m
            if not facing[i, j] or rng.random() > .9: continue
            ang = np.linspace(-1, 1, 9); u = uc + du * .55 * (1 - ang ** 2) * float(P["flip"]); t = tc + ang * dt * .46
            pts = _bilinear(Q, u, t)
            g = tapered_stroke(pts, max(.2, weight * .3), max(.1, weight * .12))
            if g is None or g.is_empty: continue
            (lite if dot[i, j] > .7 and rng.random() < .4 else dark).append(g)
    return (unary_union(dark) if dark else None), (unary_union(lite) if lite else None)


def _ink(g, weight, light, seed, cut=None):
    if g is None or g.is_empty: return None
    o = pen.ink_outline(g, weight, light, seed=seed, min_ring=8.0)
    if cut is not None and not cut.is_empty: o = o.difference(cut)
    return o


def _sm(g, r): return round_poly(g.buffer(0), r) if g is not None and not g.is_empty else None


def upsample(M, fi, fj):
    """linear refinement of a loft mesh so shade and marking edges are finer than a quad; the shape is unchanged"""
    n, m = M.shape[:2]; ui = np.linspace(0, n - 1, (n - 1) * fi + 1); uj = np.arange(m * fj) / fj
    i0 = np.minimum(np.floor(ui).astype(int), n - 2); fu = (ui - i0)[:, None, None]; j0 = np.floor(uj).astype(int) % m; ft = (uj - np.floor(uj))[None, :, None]; j1 = (j0 + 1) % m
    return (M[i0][:, j0] * (1 - ft) + M[i0][:, j1] * ft) * (1 - fu) + (M[i0 + 1][:, j0] * (1 - ft) + M[i0 + 1][:, j1] * ft) * fu


def render_mesh(P, V, pal, light, L3, weight, rng, T, X, S, hackle):
    xy0, z = V.project(P["mesh"]); sc = V.scale; r_smooth = max(.8, sc * .0085)
    sil = silhouette(xy0)
    if sil is None or sil.is_empty: return [], None
    sil = largest(sil.buffer(r_smooth * 1.2).buffer(-r_smooth * 1.2)) or sil
    base_col = pal.get(P["col"], pal["base"]); pieces = []; cover = P.get("cover"); F = quad_field(P["mesh"], V); N = F["N"]; dot = N @ L3; facing = N[..., 2] > .0
    fl = float(P["fur"]) * sc
    if cover == "fur" and fl >= 1.0:
        hk = 1 + (hackle * .9 if P["kind"] in ("neck", "trunk") else 0)
        zone = P.get("zone")
        sil = fur_edge(sil, xy0, fl * hk, max(2.0, fl * .95), rng, float(P["flip"]), zone=zone)
    if P.get("toes"):                                                  # toe lobes break the paw's outline at the front, under the claws
        bumps = []
        for root, tip, k in P["toes"]:
            a, b = V.pt(root), V.pt(tip); ln = float(np.hypot(*(b - a))); bumps.append(Point(*(a + (b - a) * .72)).buffer(max(1.4, ln * .24)))
        sil = unary_union([sil] + bumps).buffer(0)
    pieces.append((sil, base_col, 1.0))
    fi = max(1, int(round(float(np.mean(np.hypot(*(xy0[1:] - xy0[:-1]).reshape(-1, 2).T))) / 5.0))); fj = max(1, int(round(float(np.mean(np.hypot(*(xy0[:, 1:] - xy0[:, :-1]).reshape(-1, 2).T))) / 5.0)))
    Mf = upsample(P["mesh"], min(fi, 5), min(fj, 4)); F = quad_field(Mf, V); N = F["N"]; dot = N @ L3; facing = N[..., 2] > .0; xy = V.project(Mf)[0]
    for mk in T.get("marks", ()):
        if mk.get("part") == P["name"]:
            mask = mark_mask(mk, F, rng, Mf)
            g = quads_union(xy, mask & facing)
            g = _sm(g, max(.6, r_smooth * float(mk.get("soft", {"spots": 1.4, "saddle": 1.1, "belly": 1.0, "mask": .9}.get(mk["kind"], .55)))))
            if g is not None: pieces.append((g.intersection(sil), pal.get(mk.get("col"), mk.get("col")), float(mk.get("opacity", 1.0))))
    shadow_col = pal.get("shadow"); far = P.get("far")
    if P["shade"]:
        for lim, op in ((.2, .5), (-.25, .6)):
            g = quads_union(xy, facing & (dot < lim)); g = _sm(g, r_smooth * 1.3)
            if g is not None: pieces.append((g.intersection(sil), shadow_col, op))
        g = quads_union(xy, facing & (dot > .86)); g = _sm(g, r_smooth * 1.4)
        if g is not None: pieces.append((g.intersection(sil), pal.get("light", _lift(base_col)), .45))
        # reflected light along the underside, inside the shadow family (SPD-R14 in general terms; opacity estimated)
        g = quads_union(xy, facing & (N[..., 1] < -.62) & (dot < .1)); g = _sm(g, r_smooth)
        if g is not None: pieces.append((g.intersection(sil), mix(shadow_col, base_col, .55), .38))
    if cover in ("chitin", "horn") and P["shade"]:                  # hard shell: a narrow bright band rather than a broad lit plane (estimated)
        g = quads_union(xy, facing & (dot > .93)); g = _sm(g, r_smooth * .7)
        if g is not None: pieces.append((g.intersection(sil), "#ffffff", .55 if cover == "chitin" else .35))
    if far: pieces.append((sil, shadow_col, .28))
    # covering
    if cover == "fur" and fl >= 1.0:
        dk, lt = _fur_ticks(P, xy, F, facing, dot, rng, max(fl * 1.1, 3.0), pal, weight, S)
        if dk is not None: pieces.append((dk.intersection(sil), pal.get("shadow"), .55))
        if lt is not None: pieces.append((lt.intersection(sil), pal.get("light"), .55))
    if cover == "scale" and not far:
        dens = float(T.get("scale_px") or sc * .018) * float(P.get("scale_mult") or 1.0)
        dk, lt = _scale_pieces(P, xy, F, facing, dot, rng, pal, weight, S, dens)
        if lt is not None: pieces.append((lt.intersection(sil), pal.get("light"), .6))
        if dk is not None: pieces.append((dk.intersection(sil), pal.get("shadow"), .62))
    if cover == "feather" and not far:
        sp = float(P.get("feather_px", sc * .036))
        dk, lt = _feather_marks(P, xy, F, facing, dot, rng, pal, weight, S, sp)
        if dk is not None: pieces.append((dk.intersection(sil), pal.get("shadow"), .55))
        if lt is not None: pieces.append((lt.intersection(sil), pal.get("light"), .5))
    return pieces, sil, xy, F, dot


def _almond(lid, kind):
    a = np.linspace(-math.pi, math.pi, 44); up = 1 - float(np.clip(lid, -.3, 1.0))
    x = np.cos(a); y = np.where(np.sin(a) >= 0, np.sin(a) * (.70 * up), np.sin(a) * .58)
    if kind in ("ring", "fish", "compound"): y = np.sin(a) * (.95 * up if np.sin(a[0]) >= 0 else .95); y = np.where(np.sin(a) >= 0, np.sin(a) * .98 * up, np.sin(a) * .98)
    return np.stack([x, y], axis=1)


def _disk3(p, e1, e2, r, coords):
    return np.array([p + e1 * (x * r) + e2 * (y * r) for x, y in coords])


def _eye_pieces(H, E, sd, V, pal, X, T, near, weight):
    p = H["base"] + H["hF"] * E["s"] * H["len"] + H["hU"] * E["up"] * H["len"] + H["hL"] * sd * E["lat"] * H["len"]
    fwd = _rad(E.get("forward", 30)); n = _unit(H["hL"] * sd * math.cos(fwd) + H["hF"] * math.sin(fwd)); Vv = V.view(n)
    if Vv[2] < .12: return []
    e1 = _unit(H["hF"] - n * float(np.dot(H["hF"], n))); e2 = _unit(H["hU"] - n * float(np.dot(H["hU"], n)) - e1 * float(np.dot(H["hU"], e1))); r = E["r"] * H["len"]
    kind = E.get("kind", "round"); lid = float(X.get("lid", 0.0))
    lid_shape = _almond(lid, kind); pcs = []; def2 = lambda co, rr=r: Polygon(V.project(_disk3(p, e1, e2, rr, co))[0]).buffer(0)
    iris_col = pal.get("eye"); dk = "#100d0d"; sclera = "#e8e2d6"
    ball = def2(lid_shape); socket = def2(lid_shape, r * 1.28)
    pcs.append((socket, pal.get("shadow"), .55))
    a = np.linspace(0, TAU, 28, endpoint=False)
    if kind == "horse":
        pcs.append((ball, "#1a1311", 1.0))
        if X.get("white"): pcs.append((def2(np.stack([.4 + np.cos(a) * .46, np.sin(a) * .42], 1)).intersection(ball), sclera, 1.0))
    elif kind == "slit" or kind == "gold":
        pcs.append((ball, iris_col, 1.0))
        slit_w = .13 if lid > .1 else .24
        s = def2(np.stack([.05 + np.cos(a) * slit_w, np.sin(a) * .92], 1)).intersection(ball); pcs.append((s, dk, 1.0))
    elif kind == "ring":
        pcs.append((ball, iris_col, 1.0)); pcs.append((def2(np.stack([np.cos(a) * .55, np.sin(a) * .55], 1)).intersection(ball), dk, 1.0))
    elif kind == "fish":
        pcs.append((ball, iris_col, 1.0)); pcs.append((def2(np.stack([np.cos(a) * .55, np.sin(a) * .55], 1)).intersection(ball), dk, 1.0)); pcs.append((def2(np.stack([np.cos(a) * 1.0, np.sin(a) * 1.0], 1)).exterior.buffer(max(.3, weight * .25)), pal.get("shadow"), .7))
    elif kind == "compound":
        pcs.append((ball, iris_col, 1.0))
    else:
        pcs.append((ball, iris_col, 1.0)); pcs.append((def2(np.stack([.05 + np.cos(a) * .58, np.sin(a) * .58], 1)).intersection(ball), dk, 1.0))
    if kind != "compound":
        hi = def2(np.stack([-.32 + np.cos(a) * .17, .3 + np.sin(a) * .17], 1))
        if not hi.intersection(ball).is_empty: pcs.append((hi.intersection(ball), "#fbf6ea", .95))
    else:
        for q in range(14):
            a0 = q / 14 * TAU * 1.6; pcs.append((def2(np.stack([.32 * math.cos(a0) * (q % 3 + 1) * .5 + np.cos(a) * .05, .32 * math.sin(a0) * (q % 3 + 1) * .5 + np.sin(a) * .05], 1)).intersection(ball), _shade(iris_col, .35), .75))
        hi2 = def2(np.stack([-.32 + np.cos(a) * .3, .3 + np.sin(a) * .22], 1)); pcs.append((hi2.intersection(ball), "#ffffff", .7))
    if kind not in ("fish", "compound"):
        co = lid_shape[(lid_shape[:, 1] >= -1e-6) & (np.arange(len(lid_shape)) > 0)]
        upper_xy = V.project(_disk3(p, e1, e2, r * 1.08, co))[0]
        lid_line = tapered_stroke(upper_xy, max(.5, weight * .55), max(.45, weight * .45))
        if lid_line is not None: pcs.append((lid_line, INK, 1.0))
    return pcs


def _head_detail(P, V, pal, X, T, near, weight, rng):
    H = P["H"]; Hd = P["head_meta"]; pieces = []
    for sd in (near, -near):
        pieces.extend(_eye_pieces(H, Hd["eye"], sd, V, pal, X, T, near, weight))
    M = P["mesh"]; st_s = [r[0] for r in P["head_st"]]; K = len(st_s); s2u = lambda s: float(np.interp(s, st_s, np.linspace(0, 1, K)))
    thn = lambda a: 180 + a if near < 0 else -a
    xy2 = lambda s, a: V.pt(surface(M, s2u(s), thn(a)))
    mz = Hd.get("muzzle", "canine"); mo = float(X.get("mouth", 0))
    line = lambda sa, w0, w1: tapered_stroke(np.array([xy2(s, a) for s, a in sa]), max(.34, weight * w0), max(.18, weight * w1))
    if mz in ("canine", "feline"):
        M_xy, _ = V.project(M); F = quad_field(M, V); uu = F["U"]; th = F["TH"]; facing = F["N"][..., 2] > 0
        nmask = facing & (uu > .92) & (np.abs(((th - 90 + 180) % 360) - 180) < 95)
        g = quads_union(M_xy, nmask)
        if g is not None:
            g = round_poly(g.buffer(0), .6); pieces.append((g, pal.get("nose"), 1.0))
            c = g.centroid; pieces.append((Point(c.x - .3 * weight, c.y - .8 * weight).buffer(max(.6, weight * .5)), "#efece4", .7))
        if mo <= .05:
            if mz == "canine": seq = [(1.0, 72), (.9, 70), (.7, 60), (.55, 42), (.46, 22)]
            else: seq = [(.995, 80), (.91, 62), (.8, 38), (.74, 22)]
            l = line(seq, .55, .22)
            if l is not None: pieces.append((l, INK, 1.0))
        if mz == "feline":          # whisker pads and whiskers (estimated: 4 per side)
            pad = surface(M, s2u(.86), thn(35))
            for k, (dy, ln_) in enumerate(((.45, .55), (.15, .62), (-.15, .6), (-.42, .5))):
                d = _unit(H["hF"] * .35 + H["hL"] * near * .85 + H["hU"] * dy); pts = np.array([V.pt(pad + d * q * H["len"] * ln_ + H["hU"] * (-.06 * H["len"]) * q * q) for q in np.linspace(.06, 1, 8)]); s = tapered_stroke(pts, max(.3, weight * .2), .05)
                if s is not None: pieces.append((s, "#f0ece0", .95))
    elif mz == "horse":
        M_xy, _ = V.project(M); F = quad_field(M, V); uu = F["U"]; facing = F["N"][..., 2] > 0
        g = quads_union(M_xy, facing & (uu > .84))
        if g is not None:
            pieces.append((_sm(g, 1.0), pal.get("nose"), .55))
        # nostril: a comma on the near side
        n0 = surface(M, s2u(.90), thn(14)); n1 = surface(M, s2u(.86), thn(2)); n2 = surface(M, s2u(.84), thn(-30)); c = np.array([V.pt(n0), V.pt(n1), V.pt(n2)]); c = catmull(c, 6)
        s = tapered_stroke(c, max(.7, weight * 1.1), max(.2, weight * .2))
        if s is not None: pieces.append((s, "#150f0d", 1.0))
        if mo <= .05:
            l = line([(1.0, 64), (.96, 63), (.86, 56), (.74, 40)], .55, .22)
            if l is not None: pieces.append((l, INK, 1.0))
    if mz == "mandible":             # two curved jaws working sideways (the insect's mouth, not a vertebrate's)
        for sd in (1, -1):
            r0 = H["base"] + H["hF"] * H["len"] * .92 + H["hL"] * sd * H["len"] * .2 - H["hU"] * H["len"] * .06; ctrl = r0 + H["hF"] * H["len"] * .34 + H["hL"] * sd * H["len"] * .14; tip = r0 + H["hF"] * H["len"] * .46 - H["hL"] * sd * H["len"] * .22; xyq = catmull(np.array([V.pt(r0), V.pt(ctrl), V.pt(tip)]), 6); g = tapered_stroke(xyq, max(1.0, H["len"] * V.scale * .05), .12)
            if g is not None: pieces.extend([(g, pal.get("leg", "#2b1d15"), 1.0), (_ink(g, max(.4, weight * .5), (-.6, -.8), sd % 9), INK, 1.0)])
    if mz == "beak":                  # gape line from the mouth corner to the bill
        l = line([(.74, 55), (.86, 62)], .5, .2)
        if l is not None: pieces.append((l, INK, .9))
    if mz == "saurian":
        seq = [(1.0, 70), (.82, 56), (.62, 44), (.44, 20)] if mo <= .05 else []
        if seq:
            l = line(seq, .6, .25)
            if l is not None: pieces.append((l, INK, 1.0))
        n0 = surface(M, s2u(.92), thn(20)); pieces.append((Point(*V.pt(n0)).buffer(max(.6, weight * .5)), "#150f0d", 1.0))
        if Hd.get("tongue"):        # forked tongue from the mouth, the species' signature
            a0 = surface(M, s2u(.97), thn(55)); d = _unit(H["hF"]); ln = H["len"] * .5; pts = [V.pt(a0 + d * ln * q + H["hU"] * (-.02 * H["len"] * math.sin(q * 3))) for q in np.linspace(0, 1, 8)]; g = tapered_stroke(np.array(pts), max(.6, weight * .6), max(.45, weight * .4))
            if g is not None:
                end = np.array(pts[-1]); dr = _unit(np.array(pts[-1]) - np.array(pts[-3])); pp = np.array([-dr[1], dr[0]])
                f1 = tapered_stroke(np.array([end, end + dr * ln * .18 * V.scale + pp * ln * .12 * V.scale]), max(.5, weight * .4), .15); f2 = tapered_stroke(np.array([end, end + dr * ln * .18 * V.scale - pp * ln * .12 * V.scale]), max(.5, weight * .4), .15); pieces.extend([(g, "#a22c3a", 1.0), (f1, "#a22c3a", 1.0), (f2, "#a22c3a", 1.0)])
    if mz == "fish":
        ctr = V.pt(surface(M, s2u(.97), thn(40))); e1 = surface(M, s2u(.97), thn(55)); e2 = surface(M, s2u(.84), thn(30)); l = line([(1.0, 55), (.9, 48), (.8, 28)], .7, .2)
        if l is not None: pieces.append((l, INK, 1.0))
        # gill cover: an arc on the head's near side
        gill = [V.pt(surface(M, s2u(.03 + .2 * (a / 58) ** 2), thn(a))) for a in np.linspace(-58, 60, 14)]; g = tapered_stroke(np.array(gill), max(.8, weight * .85), max(.3, weight * .3))
        if g is not None: pieces.append((g, INK, 1.0))
    m = P.get("mouth")
    if m:                             # mouth interior: teeth and tongue drawn on the head layer (canine/feline fangs)
        h, jF, jU, L_, o = m["hinge"], m["jF"], m["jU"], m["L"], m["open"]
        if mz in ("canine", "feline"):
            up_row = [(.98, 60), (.86, 58)] + ([] if not X.get("snarl") else [(.70, 54)])
            for s, a in up_row:
                tip = surface(M, s2u(s), thn(a)); bx = V.pt(tip); d = V.project(tip[None])[0][0]; dn = V.pt(tip - H["hU"] * H["len"] * .08)
                wtd = max(.8, np.hypot(*(dn - bx)) * .30); t_ = _unit(dn - bx); pp = np.array([-t_[1], t_[0]]); pieces.append((Polygon([bx + pp * wtd, dn, bx - pp * wtd]).buffer(0), "#f4efe2", 1.0))
    if float(X.get("brow", 0)) > 0 and mz in ("canine", "feline", "horse"):  # furrowed brow: an angled ridge line over the eye
        E = Hd["eye"]; b = H["base"] + H["hF"] * (E["s"] + .04) * H["len"] + H["hU"] * (E["up"] + E["r"] * 1.25) * H["len"] + H["hL"] * near * E["lat"] * H["len"]; b2 = b - H["hF"] * .10 * H["len"] + H["hU"] * .05 * H["len"]; g = tapered_stroke(np.array([V.pt(b), V.pt(b2)]), max(.5, weight * .7), max(.25, weight * .25))
        if g is not None: pieces.append((g, INK, .8))
    return pieces


def _flat_pieces(P, V, pal, light, weight, seed):
    out = []; L3 = None; last = None
    for f in P["flats"]:
        xy = V.project(np.asarray(f["poly"], float))[0]; g = Polygon(xy).buffer(0)
        if g.is_empty: continue
        col = pal.get(f["col"], f["col"]); out.append((g, col, float(f.get("op", 1.0))))
        if f.get("ink"):
            ink = _ink(g, weight * .8, light, seed)
            if ink is not None: out.append((ink, INK, 1.0))
    if P.get("far"):
        out = [(g, _shade(c, .28) if c != INK else c, o) for g, c, o in out]
    return out


def _lock_polys(locks, V, weight):
    out = []
    for lk in locks:
        xy = V.project(lk["pts"])[0]; w = lk["w"] * V.scale
        g = tapered_stroke(xy, w, .03 * w)
        if g is not None and not g.is_empty: out.append((g, lk))
    return out


def _render_hair(P, V, pal, light, weight, seed):
    col = pal.get(P["col"], pal["base"]); pieces = []; L_ = _lock_polys(P["locks"], V, weight)
    if P.get("mass") and L_:
        mass = largest(unary_union([g for g, lk in L_]).buffer(max(.6, weight * .5)).buffer(-max(.6, weight * .5))) or unary_union([g for g, lk in L_])
        pieces.append((mass, col, 1.0)); pieces.append((_ink(mass, weight * .85, light, seed), INK, 1.0))
        for g, lk in L_[::2]:
            pieces.append((_ink(g, max(.4, weight * .3), light, seed), _lift(col, .3), .7))
        return pieces
    for g, lk in L_:
        pieces.append((g, col if lk.get("near", True) else _shade(col, .25), 1.0)); pieces.append((_ink(g, max(.5, weight * .55), light, seed), INK, 1.0))
    return pieces


def _tail_hair(P, V, pal, light, weight, rng, near):
    h = P["hair"]; base = h["base"]; col = pal.get(P["col"], pal["base"]); locks = []
    for k in range(h["locks"]):
        u = k / (h["locks"] - 1); a = h["ang"] + rng.uniform(-9, 9) + (u - .5) * 12; ln = h["len"] * (.72 + .36 * rng.random()); pts = []
        for t in np.linspace(0, 1, 9):
            ang = a + 24 * t * t * (.5 - u) - 10 * t; pts.append(base + np.array([math.cos(_rad(ang)) * ln * t + math.sin(t * 4 + k) * h["r0"] * .5 * t, math.sin(_rad(ang)) * ln * t, (u - .5) * h["spread"] * 1.4 * t + near * .01]))
        locks.append(dict(pts=np.asarray(pts), w=h["r0"] * (.42 + .3 * rng.random()), near=rng.random() < .7))
    pieces = [(g, col if lk["near"] else _shade(col, .22), 1.0) for g, lk in _lock_polys(locks, V, weight)]
    pieces += [(_ink(g, max(.45, weight * .42), light, 1), INK, 1.0) for g, lk in _lock_polys(locks, V, weight)]
    return pieces


def _toe_marks(P, V, pal, weight):
    out = []
    for root, tip, k in P.get("toes", ()):
        a, b = V.pt(root), V.pt(tip); d = _unit(b - a); perp = np.array([-d[1], d[0]])
        ln = np.hypot(*(b - a)); wc = max(.7, ln * .16); hook = b + d * max(1.0, ln * .22) + np.array([0, wc * .55]); g = Polygon([b + perp * wc, hook, b - perp * wc]).buffer(0); out.append((g, pal.get("hoof", "#2d2622"), 1.0))
        if k < 3:
            line = tapered_stroke(np.array([a + d * ln * .4, b]), max(.25, weight * .28), max(.1, weight * .1))
            if line is not None: out.append((line, INK, .9))
    return out


def _mouth_bg(jaw, head, V, pal, X, T, weight):
    m = head.get("mouth")
    if not m: return []
    jxy = V.project(jaw["mesh"])[0]; hxy = V.project(head["mesh"])[0]; hinge = V.pt(m["hinge"]); tipup = hxy[-1].mean(axis=0); tipj = jxy[-1].mean(axis=0)
    g = MultiPoint([tuple(hinge), tuple(tipup), tuple(tipj)]).convex_hull.buffer(max(1.0, V.scale * .004)); out = [(g, pal.get("mouth"), 1.0)]
    if X.get("tongue"):
        t0 = V.pt(m["hinge"] + m["jF"] * m["L"] * .15 + m["jU"] * .03 * m["L"]); t2 = V.pt(m["hinge"] + m["jF"] * m["L"] * 1.1 + m["jU"] * (.05 - .2) * m["L"]); t1 = (t0 + t2) / 2 + np.array([0, -max(1.0, abs(t2[0] - t0[0]) * .08)])
        tongue = tapered_stroke(catmull(np.array([t0, t1, t2]), 6), max(1.4, weight * 2.4), max(.9, weight * 1.5)); out.append((tongue, "#d4737e", 1.0)); out.append((_ink(tongue, max(.5, weight * .5), (-.6, -.8), 1), INK, 1.0))
    return out


# ===================================================================== assemble
def _vol(M):
    c = M.mean(axis=1); r = np.linalg.norm(M - c[:, None], axis=-1).mean(axis=1); seg = np.linalg.norm(np.diff(c, axis=0), axis=1); r2 = ((r[:-1] + r[1:]) * .5) ** 2
    v = float(np.sum(math.pi * r2 * seg)); cc = (c[:-1] + c[1:]) * .5
    return v, (cc * (seg * r2)[:, None]).sum(axis=0) / max(1e-9, (seg * r2).sum())


def centre_of_mass(parts):
    vt = 0.0; s = np.zeros(3)
    for P in parts:
        M = P.get("mesh")
        if M is None or M.shape[0] < 3: continue
        v, c = _vol(M); vt += v; s += c * v
    return s / max(vt, 1e-9), vt


def support_margin(tips, com):
    """signed distance (BL) of the COM's ground projection inside the hull of the planted feet; < 0 = outside; None with fewer than 3 contacts"""
    pts = [(float(p[0]), float(p[2])) for p in tips]
    if len(pts) < 2: return None
    h = MultiPoint(pts).convex_hull; q = Point(float(com[0]), float(com[2]))
    if h.geom_type == "Polygon": return float(h.boundary.distance(q)) * (1 if h.contains(q) else -1)
    return -float(h.distance(q)) if h.distance(q) > .02 else .0


def resolve_colours(T, S, st_col=None):
    c = dict(T["col"]); c.update(S.get("colours") or {})
    out = {}
    for k, v in c.items():
        if st_col is not None and not str(v).startswith("#"): v = st_col(v)
        out[k] = v
    out.setdefault("shadow", _shade(out["base"])); out.setdefault("light", _lift(out["base"]))
    return out


def apply_style(T, style):
    """stylisation: rescale heads, legs and bulk within limits that keep the structure (joint order and count stay). Returns the applied values."""
    if not style: return {}
    head = float(np.clip(style.get("head", 1.0), .7, 1.7)); legs = float(np.clip(style.get("legs", 1.0), .65, 1.3)); bulk = float(np.clip(style.get("bulk", 1.0), .75, 1.4)); simplify = float(np.clip(style.get("simplify", 0.0), 0, 1))
    if "head" in T:
        T["head"] = dict(T["head"], len=T["head"]["len"] * head)
    for kk in ("fore", "hind"):
        if kk in T:
            P = [np.array(p, float) for p in T[kk]["pts"]]; root = P[0].copy()
            yg = 0.0
            sy = lambda p: (p[1] * legs) if True else p[1]
            T[kk] = dict(T[kk], pts=[tuple([p[0], float(sy(p))] + list(p[2:])) for p in P])
    if "trunk" in T and "fore" in T:
        dy = (legs - 1.0) * float(T["fore"]["pts"][0][1] / (legs if legs else 1))
        T["trunk"] = [(s[0], s[1] + dy, s[2] * bulk, s[3] * bulk, s[4] * bulk) for s in T["trunk"]]
        if "neck" in T: T["neck"] = [(s[0], s[1] + dy) + tuple(v * (bulk ** .5) for v in s[2:]) for s in T["neck"]]
        if T.get("tail") and "base" in T["tail"]:
            T["tail"] = dict(T["tail"], base=(T["tail"]["base"][0], T["tail"]["base"][1] + dy))
        if "wings" in T: T["wings"] = dict(T["wings"], root=(T["wings"]["root"][0], T["wings"]["root"][1] + dy, T["wings"]["root"][2]))
    if simplify:
        T["fur"] = T.get("fur", 0) * (1 - simplify * .7); T["marks"] = [m for m in T.get("marks", ()) if m["kind"] in ("belly", "saddle", "stripes", "blaze", "mask", "sock") or simplify < .5]
    return dict(head=head, legs=legs, bulk=bulk, simplify=simplify)


def expression(fam, name, S):
    table = EXPR.get(fam, {}); X = dict(table.get(name or "neutral", {})); X.update(S.get("expression_set") or {})
    return X


SKIP_KEYS = ("op", "id", "cause", "entity", "role", "depends", "label", "layer")


def build(S, light=None, st_col=None):
    """the whole creature. S = op spec (without op bookkeeping). Returns {items, record, anchors, shadow}."""
    name = S["species"] if isinstance(S.get("species"), str) else None
    if name not in SPECIES: raise ValueError(f"unknown species '{name}'; species: {', '.join(sorted(SPECIES))}")
    import copy as _c
    T = _c.deepcopy(SPECIES[name])
    style_used = apply_style(T, S.get("style"))
    graft_info = apply_graft(T, S.get("graft")) if S.get("graft") else None
    plan = T["plan"]; pal = resolve_colours(T, S, st_col); sc = float(S.get("scale", S.get("size", 300))); V = View(S.get("at", [0, 0]), sc, float(S.get("yaw", 0)), float(S.get("pitch", 0)), -1 if S.get("facing") == "left" else 1, S.get("lens"))
    fam = {"quadruped": T.get("head", {}).get("kind"), "bird": "avian", "serpent": "saurian", "fish": "piscine", "insect": "insect"}.get(plan); X = expression(fam, S.get("expression"), S)
    near = V.near_lateral(); parts, skel = BUILDERS[plan](T, S, V, X)
    ordered = order_parts(parts, V); L2 = tuple(light) if light is not None else (-.6, -.8); L3 = light3(light); weight = float(S.get("line", max(.8, sc * .0036))); rng = np.random.default_rng(seed_of(S.get("seed", 3), name, sc))
    hackle = float(X.get("hackle", 0)); items = []; sils = []; ink_bits = {}
    for P in ordered:
        nm = P["name"]; pieces = []; sil = None
        if P.get("mesh") is not None:
            r = render_mesh(P, V, pal, L2, L3, weight, rng, T, X, S, hackle)
            if not r[0]: continue
            pieces, sil, xy, F, dot = r
            if P["kind"] == "head": pieces.extend(_head_detail(P, V, pal, X, T, near, weight, rng))
            if P.get("seam") is not None:
                g = tapered_stroke(V.project(P["seam"])[0], max(.5, weight * .55), max(.3, weight * .3))
                if g is not None: pieces.append((g.intersection(sil), INK, .9))
            if P.get("talon") is not None:
                gt = silhouette(V.project(P["talon"])[0]); pieces.append((gt, pal.get("hoof", "#2d2622"), 1.0)); pieces.append((_ink(gt, weight * .6, L2, 1), INK, 1.0))
            if P.get("toes") is not None: pieces.extend(_toe_marks(P, V, pal, weight))
            cut = None
            if P.get("joint") is not None and P.get("blend"):
                jxy = V.pt(P["joint"]); cut = Point(*jxy).buffer(float(P["blend"]) * V.scale * 1.05)
            for j3, r_ in P.get("cuts", ()):
                c2 = Point(*V.pt(j3)).buffer(float(r_) * V.scale); cut = c2 if cut is None else cut.union(c2)
            if P.get("ink", True):
                ink = _ink(sil, weight, L2, seed_of(nm) % 9999, cut)
                if ink is not None: pieces.append((ink, INK, 1.0))
            if P["kind"] == "jaw":
                head = next(p for p in parts if p["name"] == "head"); pieces = _mouth_bg(P, head, V, pal, X, T, weight) + pieces
            sils.append(sil)
        elif P.get("flats"):
            pieces = _flat_pieces(P, V, pal, L2, weight, seed_of(nm) % 9999) + _flat_pieces_rays(P, V, pal, L2, weight); sils.extend([g for g, c, o in pieces if c != INK and P["kind"] != "ear"][:0]); poly = unary_union([g for g, c, o in pieces if c != INK]); sils.append(poly)
        elif P.get("locks"):
            pieces = _render_hair(P, V, pal, L2, weight, seed_of(nm) % 9999); sils.append(unary_union([g for g, c, o in pieces if c != INK]))
        elif P.get("hair"):
            pieces = _tail_hair(P, V, pal, L2, weight, rng, near); sils.append(unary_union([g for g, c, o in pieces if c != INK]))
        elif P.get("wing"):
            pieces = render_wing(P, V, pal, L2, L3, weight, rng); sils.append(unary_union([g for g, c, o in pieces if c != INK]))
        elif P.get("render"):
            pieces, g = P["render"](P, V, pal, L2, L3, weight, rng, T, X, S)
            if g is not None: sils.append(g)
        else: continue
        items.append(dict(part=nm, kind=P["kind"], parent=P.get("parent"), side=P.get("side"), pieces=[(g, c, o) for g, c, o in pieces if g is not None and not g.is_empty], sil=sil))
    Sil = unary_union([g.buffer(.2) for g in sils if g is not None and not g.is_empty]).buffer(-.2)
    # ---- record
    J3 = {k: (np.asarray(v, float) if not isinstance(v, dict) else v) for k, v in skel["joints"].items()}
    anchors = {k: [float(round(c, 2)) for c in V.pt(v)] for k, v in J3.items()}
    tips = [skel["legs"][k][4] for k, pl in skel["planted"].items() if pl and k not in _omit_set(S)]
    com, vol = centre_of_mass(parts); margin = support_margin(tips, com) if tips else None
    tip_y = {k: float(j[4][1]) for k, j in skel["legs"].items()}
    leg_seq = {k: [float(np.linalg.norm(j[i + 1] - j[i])) for i in range(len(j) - 1)] for k, j in skel["legs"].items()}
    ex = np.asarray(Sil.exterior.coords, float) if Sil.geom_type == "Polygon" else np.asarray(max(Sil.geoms, key=lambda p: p.area).exterior.coords, float)
    step = max(1, int(len(ex) / 500))
    head_part = next((P for P in parts if P["kind"] == "head"), None); H = head_part["H"] if head_part else None
    rec = dict(kind="creature", name=S["name"], species=name, plan=plan, spec={k: v for k, v in S.items()}, skeleton=dict(legs={k: [[round(float(c), 4) for c in p] for p in j] for k, j in skel["legs"].items()}, joints={k: [round(float(c), 4) for c in v] for k, v in J3.items()}, planted=skel["planted"], gait=skel.get("gait"), airborne=bool(skel.get("airborne")), biped=bool(skel.get("biped"))),
               parts=[it["part"] for it in items], view=dict(yaw=V.yaw, pitch=V.pitch, facing=V.facing, scale=V.scale), com=[round(float(c), 4) for c in com], support_margin=None if margin is None else round(margin, 4), tip_y=tip_y, leg_seq=leg_seq,
               silhouette=[[round(float(x), 1), round(float(y), 1)] for x, y in ex[::step]], sil_area=float(Sil.area), sil_share=float(largest(Sil).area / max(Sil.area, 1e-9)), head_len=float(H["len"]) if H else None, style=style_used, graft=graft_info, expression=S.get("expression"), expr_values=X, exceptions=list(S.get("exceptions") or []),
               near=near, fam=fam, cover=T.get("cover"), sprawl=bool(plan == "quadruped" and abs(T["fore"]["pts"][1][2] if len(T["fore"]["pts"][1]) > 2 else 0) - abs(T["fore"]["pts"][0][2] if len(T["fore"]["pts"][0]) > 2 else 0) > .05), seams=seams(T), legs_expected=int(LEG_COUNT.get(plan, 0)) + (0 if not T.get("legs_extra") else int(T["legs_extra"])), wings_expected=(2 if T.get("wings") else 0), wings=skel.get("wings"), ground_y=float(V.at[1]), mesh_summary={P["name"]: [round(float(q), 4) for q in P["mesh"].reshape(-1, 3).mean(axis=0)] for P in parts if P.get("mesh") is not None})
    shadow = None
    if S.get("shadow", True) and not skel.get("airborne"):
        shapes = []
        for k, pl in skel["planted"].items():
            if pl and k not in _omit_set(S):
                p = V.pt(skel["legs"][k][4]); shapes.append(_shadow_ellipse(p, sc * .03, sc * .009, V))
        minx, miny, maxx, maxy = Sil.bounds; body_c = V.pt(np.array([float(com[0]), 0.0, float(com[2])])); shapes.append(_shadow_ellipse(body_c, (maxx - minx) * .36, sc * (.022 + .13 * abs(math.sin(_rad(V.pitch)))), V))
        shadow = unary_union(shapes)
    elif S.get("shadow", True) and skel.get("airborne") and skel.get("gait") not in (None,):
        p = V.pt(np.array([float(com[0]), 0.0, float(com[2])])); shadow = _shadow_ellipse(p, sc * .4, sc * .03, V)
    return dict(items=items, record=rec, anchors=anchors, shadow=shadow, silhouette=Sil, V=V, palette=pal, X=X, skeleton=skel, parts=parts, T=T)


def _shadow_ellipse(c, rx, ry, V):
    a = np.linspace(0, TAU, 40); return Polygon(np.column_stack([c[0] + np.cos(a) * rx, c[1] + np.sin(a) * ry]))


BUILDERS = {"quadruped": quadruped}


# ===================================================================== wings
def _span_frame(root, side, dihedral, sweep):
    """span direction (root->tip), chord direction (toward the trailing edge) and wing-plane normal in model space"""
    d = _rad(dihedral); w = _rad(sweep); sp = np.array([-math.sin(w) * math.cos(d), math.sin(d), side * math.cos(w) * math.cos(d)]); ch0 = np.array([-1.0, 0, 0.0]); ch = _unit(ch0 - sp * float(np.dot(ch0, sp))); return _unit(sp), ch, _unit(np.cross(sp, ch))


def feather_poly(root, tip, width, nrm, curve=0.0, lean=.6, n=11, tip_round=.45):
    """a single flight feather in 3D: a rachis from root to tip, broad vane on the trailing side"""
    t = _unit(tip - root); L_ = float(np.linalg.norm(tip - root)); w = _unit(np.cross(nrm, t)); bow = w * curve * L_; prof = lambda u: math.sin(math.pi * min(1.0, u * 1.02)) ** .55
    side1, side2 = [], []
    for k in range(n):
        u = k / (n - 1); p = root + t * L_ * u + bow * (u * (1 - u)) * 3.0; wd = width * prof(u) * (1 - u ** 6 * (1 - tip_round))
        side1.append(p + w * wd * (1.0 + lean * .3)); side2.append(p - w * wd * (1.0 - lean))
    return np.array(side1 + side2[::-1]), np.array([root + t * L_ * u + bow * (u * (1 - u)) * 3.0 for u in np.linspace(0, 1, 7)])


def _wing_part(name, side_label, far, feathers, W, kind):
    P = part(name, "wing", None, None, side=side_label, col="wing"); P["far"] = far; P["wing"] = dict(feathers=feathers, kind=kind, W=W); return P


def feathered_wing(T, side, root, W, near, name):
    """the bird wing as modified arm: humerus, ulna/radius, hand; primaries on the hand, secondaries on the ulna, coverts overlapping their bases"""
    bones = W["bones"]; dih = float(W.get("dihedral", 25)); sw = float(W.get("sweep", 5)); elb = float(W.get("elbow", 26)); wrist = float(W.get("wrist", 30))
    if W.get("fold"):
        fl, W_, bj = _fold_feathers(T, side, root, W, near, W["body_dir"]); far = side != near
        return _wing_part(name, "far" if far else "near", far, fl, W_, "feather"), bj
    sp, ch, nrm = _span_frame(root, side, dih, sw)
    b1 = sp * math.cos(_rad(elb)) + ch * math.sin(_rad(elb)); b2 = sp * math.cos(_rad(wrist)) - ch * math.sin(_rad(wrist)); b3 = _unit(sp - ch * .05)
    S = root; E = S + _unit(b1) * bones[0]; Wr = E + _unit(b2) * bones[1]; Hd = Wr + b3 * bones[2]; fl = []
    nP = int(W.get("primaries", 10)); nS = int(W.get("secondaries", 12)); pl = float(W.get("primary", .62)); sl = float(W.get("secondary", .36)); pw = float(W.get("pw", .058)); sw_ = float(W.get("sw", .055))
    slot = float(W.get("slot", 1.0)); tips_a = float(W.get("fan", 72)); lean_i = float(W.get("curve", .25))
    for i in range(nP):                      # outer to inner (the outermost underlies)
        u = i / max(1, nP - 1); rootp = Hd + (Wr - Hd) * u * .96
        ang = tips_a * (1 - u) * .12 + 4 + (1 - u) * 6 + u * (tips_a * .55)
        d = _unit(b3 * math.cos(_rad(ang)) + ch * math.sin(_rad(ang)))
        ln = pl * (.88 + .15 * (1 - (2 * u - 1) ** 2) - u * .2) * (1.0 + (1 - u) * .05); tip = rootp + d * ln; poly, rach = feather_poly(rootp, tip, pw * (.8 + .2 * u), nrm, curve=lean_i * (1 - u) * .5, lean=.9)
        fl.append(dict(poly=poly, rachis=rach, col="wing", tone=(.0 + u * .08), order=i, group="pri"))
    for i in range(nS):
        u = i / max(1, nS - 1); rootp = Wr + (E - Wr) * (.04 + u * .96); ang = tips_a * .55 + 12 + u * 20; d = _unit(b3 * math.cos(_rad(ang)) + ch * math.sin(_rad(ang)))
        ln = sl * (.98 + .05 * (1 - u)); tip = rootp + d * ln; poly, rach = feather_poly(rootp, tip, sw_, nrm, curve=.08, lean=.75)
        fl.append(dict(poly=poly, rachis=rach, col="wing2", tone=.05, order=nP + i, group="sec"))
    # greater coverts over the bases of the flight feathers
    for row, (frac, count, lfrac, wf, grp) in enumerate([(.62, nS + nP // 2, .48, .9, "cov1"), (.86, nS + nP // 3, .28, .85, "cov2")]):
        for i in range(count):
            u = i / max(1, count - 1); base = Hd + (S - Hd) * (.05 + u * .92)
            ang = tips_a * .55 + (-14 + 26 * u); d = _unit(sp * math.cos(_rad(ang)) * -.08 + ch)
            ln = sl * lfrac * (1 - .1 * abs(2 * u - 1)); root2 = base + ch * sl * (.04 + (.62 - frac) * .5); tip = root2 + d * ln
            poly, rach = feather_poly(root2, tip, sw_ * wf, nrm, curve=.05, lean=.6)
            fl.append(dict(poly=poly, rachis=rach if row == 0 else None, col="covert", tone=-.05 - row * .05, order=nP + nS + row * 40 + i, group=grp))
    # leading edge: a soft mass over the arm bones (patagium + lesser coverts); alula as a small pointed tuft at the wrist
    arm = np.array([S, E, Wr, Hd]); fl.append(dict(arm=arm, rw=float(W.get("arm_r", .045)) * .55, order=9990, group="arm", col="covert"))
    for row, n_l in enumerate((22, 16)):                                                   # lesser coverts: small feathers along the leading edge hide the arm
        for i in range(n_l):
            u = i / max(1, n_l - 1); seg = u * 2.999; k = int(seg); rp = arm[k] + (arm[k + 1] - arm[k]) * (seg - k); d = _unit(ch + sp * .15 * (.5 - u)); ln = sl * (.18 + .06 * (1 - row)) * (1.0 - .35 * abs(2 * u - 1)); rp2 = rp + ch * row * sl * .07 + nrm * .003; poly, rach = feather_poly(rp2, rp2 + d * ln, sw_ * .55, nrm, curve=0, lean=.5)
            fl.append(dict(poly=poly, rachis=None, col="covert", tone=-.1 - row * .04, order=9991 + row * 30 + i, group="cov3"))
    alula_tip = Wr + _unit(sp * .9 + ch * .15) * bones[2] * .42; apoly, ar = feather_poly(Wr, alula_tip, sw_ * .55, nrm, curve=0, lean=.5)
    fl.append(dict(poly=apoly, rachis=ar, col="covert", tone=-.1, order=10000, group="alula"))
    bonesJ = dict(sh=S, el=E, wr=Wr, tip=Hd)
    far = side != near
    return _wing_part(name, "far" if far else "near", far, fl, dict(sh=S, el=E, wr=Wr, hand=Hd, nrm=nrm), "feather"), bonesJ


def membrane_wing(T, side, root, W, near, name):
    """the bat or dragon wing: arm bones then three to four long finger rays, a skin stretched between them to the body; an invented plan built from a real one"""
    bones = W["bones"]; sp, ch, nrm = _span_frame(root, side, float(W.get("dihedral", 32)), float(W.get("sweep", 5))); elb = float(W.get("elbow", 42)); wrist = float(W.get("wrist", 44))
    b1 = sp * math.cos(_rad(elb)) + ch * math.sin(_rad(elb)); b2 = sp * math.cos(_rad(wrist)) - ch * math.sin(_rad(wrist)); S = root; E = S + _unit(b1) * bones[0]; Wr = E + _unit(b2) * bones[1]
    fingers = W.get("fingers", ((10, 1.0), (32, .95), (58, .82), (88, .62))); tips = []; arm_len = bones[2]
    for a, l in fingers:
        d = _unit(sp * math.cos(_rad(a)) + ch * math.sin(_rad(a))); knee = Wr + d * arm_len * l * .55 + nrm * arm_len * .04; tip = Wr + d * arm_len * l + nrm * (-.02); tips.append((knee, tip))
    bodyp = np.asarray(W.get("body_trail"), float); edge = [Wr] + [t for k, t in tips]; panels = []
    prev = bodyp
    fl = []
    seq = list(reversed(tips)); last_t = bodyp
    panel_pts = [(bodyp, tips[-1][1])]
    for i in range(len(tips)):
        a_t = tips[i][1]; b_t = tips[i + 1][1] if i + 1 < len(tips) else bodyp; mid = Wr + (a_t + b_t) / 2 * 0 - Wr * 0
        scal = (a_t + b_t) * .5; inset = Wr + (scal - Wr) * .86
        poly = np.array([Wr, *catmull(np.array([a_t, inset, b_t]), 8)])
        fl.append(dict(poly=poly, col="wing", tone=.0 + i * .07, group="panel", order=i))
    finger_lines = [dict(line=np.array([Wr, knee, tip]), order=20 + i, group="ray") for i, (knee, tip) in enumerate(tips)]
    arm_line = dict(arm=np.array([S, E, Wr]), rw=float(W.get("arm_r", .05)), order=40, group="arm", col="wing2", thumb=Wr + _unit(sp + nrm * .2) * .05)
    fl.extend(finger_lines); fl.append(arm_line); far = side != near
    return _wing_part(name, "far" if far else "near", far, fl, dict(sh=S, el=E, wr=Wr, hand=tips[0][1], nrm=nrm), "membrane"), dict(sh=S, el=E, wr=Wr, tip=tips[0][1])


def _fold_feathers(T, side, root, W, near, body_dir):
    """a resting wing, seen as one teardrop on the flank: coverts over secondaries over primaries, all lying back along the body from the wrist, the long primaries crossing above the tail base"""
    nP = int(W.get("primaries", 8)); nS = int(W.get("secondaries", 9)); pl = float(W.get("primary", .62)); sl = float(W.get("secondary", .36)); pw = float(W.get("pw", .045)); sw_ = float(W.get("sw", .05))
    d = _unit(body_dir); out = np.array([0, 0, float(side)]); down = _unit(np.cross(d, out)); down = -down if down[1] > 0 else down; nrm = _unit(out + (-down) * .12); S = root + out * .015; wrist = S + d * sl * .28 + down * sl * .22; fl = []
    for i in range(nP):                        # innermost primaries are longest in the stack
        u = i / max(1, nP - 1); rp = wrist + d * u * pl * .12 + down * (.008 + u * .012); dirp = _unit(d + down * (-.02 + u * .07)); ln = pl * (.92 - u * .35); poly, rach = feather_poly(rp, rp + dirp * ln, pw * .62, nrm, curve=.05, lean=.6, tip_round=.45); fl.append(dict(poly=poly, rachis=rach, col="wing", tone=.03, order=i, group="pri"))
    for i in range(nS):
        u = i / max(1, nS - 1); rp = S + (wrist - S) * (.1 + u * .85) + d * .03; dirp = _unit(d + down * (.1 + .12 * (1 - u))); ln = sl * (.86 - .2 * u); poly, rach = feather_poly(rp, rp + dirp * ln, sw_ * .78, nrm, curve=.06, lean=.65); fl.append(dict(poly=poly, rachis=rach, col="wing2", tone=.03, order=nP + i, group="sec"))
    for row, frac in enumerate((.56, .36)):
        count = nS + 3 - row * 3
        for i in range(count):
            u = i / max(1, count - 1); rp = S + (wrist - S) * (u * .95) + down * (row * .02) + d * row * .03; dirp = _unit(d + down * (.28 + .08 * row)); poly, rach = feather_poly(rp, rp + dirp * sl * frac, sw_ * (.72 - .1 * row), nrm, curve=.05, lean=.55); fl.append(dict(poly=poly, rachis=None, col="covert", tone=-.04 - .05 * row, order=nP + nS + row * 40 + i, group="cov"))
    return fl, dict(sh=S, el=wrist, wr=wrist, hand=wrist + d * pl * .5, nrm=nrm), dict(sh=S, el=wrist, wr=wrist, tip=wrist + d * pl)


def render_wing(P, V, pal, light, L3, weight, rng):
    W = P["wing"]; items = sorted(W["feathers"], key=lambda f: f["order"]); nrm = W["W"]["nrm"]; pcs = []; far = P.get("far"); nv = V.view(nrm); shade = float(abs(nv @ L3))
    base = pal.get("wing", pal["base"]); w2 = pal.get("wing2", base); cov = pal.get("covert", base); tonecol = {"wing": base, "wing2": w2, "covert": cov}
    if W["kind"] == "membrane":
        for f in items:
            if f["group"] == "panel":
                xy = V.project(f["poly"])[0]; g = Polygon(xy).buffer(0); c = mix(tonecol["wing"], pal.get("shadow"), .18 + f["tone"]); pcs.append((g, _shade(c, .22) if far else c, 1.0)); pcs.append((_ink(g, max(.5, weight * .55), light, f["order"]), INK, .9))
                # skin creases radiating from the wrist
                c0 = xy[0]; rim = xy[1:]
                for q in np.linspace(.15, .85, 5):
                    e = rim[int(q * (len(rim) - 1))]; v = tapered_stroke(np.array([c0 + (e - c0) * .25, e - (e - c0) * .04]), max(.25, weight * .22), max(.1, weight * .08))
                    if v is not None: pcs.append((v.intersection(g), pal.get("shadow"), .6))
            elif f["group"] == "ray":
                xy = V.project(f["line"])[0]; g = tapered_stroke(catmull(xy, 6), max(.8, weight * 1.0), max(.3, weight * .3)); pcs.append((g, mix(base, INK, .35), 1.0))
            elif f["group"] == "arm":
                xy = catmull(V.project(f["arm"])[0], 8); g = arm_shape(xy, max(1.4, f["rw"] * V.scale)); c = tonecol[f["col"]]; pcs.append((g, _shade(c, .2) if far else c, 1.0)); pcs.append((_ink(g, weight * .75, light, 3), INK, 1.0))
                if "thumb" in f:
                    a = V.pt(f["arm"][-1]); b = V.pt(f["thumb"]); d = _unit(b - a); perp = np.array([-d[1], d[0]]); ln = np.hypot(*(b - a)); pcs.append((Polygon([a + perp * ln * .22, b, a - perp * ln * .22]).buffer(0), pal.get("hoof", INK), 1.0))
        return pcs
    for f in items:
        if f["group"] == "arm":
            xy = catmull(V.project(f["arm"])[0], 8); g = arm_shape(xy, max(1.2, f["rw"] * V.scale * 1.15)); c = cov; pcs.append((g, _shade(c, .2) if far else c, 1.0)); continue
        xy = V.project(f["poly"])[0]; g = Polygon(xy).buffer(0)
        if g.is_empty: continue
        c = tonecol[f["col"]]; c = mix(c, pal.get("shadow"), max(0, f["tone"])) if f["tone"] > 0 else mix(c, pal.get("light", _lift(c)), -f["tone"])
        if shade < .35: c = _shade(c, .22)
        pcs.append((g, _shade(c, .25) if far else c, 1.0))
        if f["group"] in ("pri", "sec"):                                   # shade toward the root, where the next feather overlaps it (estimated)
            n = len(xy); root_g = g.intersection(Polygon(np.vstack([xy[:n // 4], xy[-n // 4:]])).buffer(max(1.0, weight)))
            if not root_g.is_empty: pcs.append((root_g, pal.get("shadow"), .35))
        ink_op = 1.0
        pcs.append((_ink(g, max(.4, weight * (.42 if f["group"] not in ("pri",) else .55)), light, f["order"]), INK, ink_op))
        if f.get("rachis") is not None:
            r = tapered_stroke(V.project(f["rachis"])[0], max(.25, weight * .22), .08)
            if r is not None: pcs.append((r, mix(c, "#fff4dc", .55) if not far else c, .85))
    return pcs


def _graft_wings(parts, T, B, J, S, V, near):
    W = dict(T["wings"]); r = W["root"]
    if W.get("kind") == "membrane":
        W.setdefault("body_trail", B((r[0] - .55, r[1] - .12)) * 0 + np.array(B((r[0] - .55, r[1] - .12))))
    pose = W.get("pose") or {}; W.update(pose); W.update(S.get("wing") or {})
    bj = {}
    for side in (near * -1, near):
        rootp = B((r[0], r[1])) + np.array([0, 0, side * r[2]])
        if W.get("kind") == "membrane":
            W2 = dict(W); W2["body_trail"] = np.array(B((r[0] - .55, r[1] - .12))) + np.array([0, 0, side * r[2] * .9]); Pw, b = membrane_wing(T, side, rootp, W2, near, f"wing_{'l' if side > 0 else 'r'}")
        else: Pw, b = feathered_wing(T, side, rootp, W, near, f"wing_{'l' if side > 0 else 'r'}")
        Pw["parent"] = "trunk"; parts.append(Pw); bj[side] = b
        for k, v in b.items(): J[f"wing_{'l' if side > 0 else 'r'}.{k}"] = v
    return bj


def _part_overrides(parts, T):
    pc = T.get("part_cover") or {}
    for P in parts:
        o = pc.get(P["name"]) or pc.get(P["kind"])
        if o:
            P.update({k: v for k, v in o.items() if k in ("cover", "col", "fur", "feather_px", "scale_mult")})


def _spines(parts, T, trunk_mesh, near, name="spines"):
    sp = T.get("spines")
    if not sp: return
    n = int(sp["n"]); h = float(sp["h"]); flats = []; ua, ub = sp.get("u", (.15, .95))
    for k in range(n):
        u = ua + (ub - ua) * k / max(1, n - 1); w = (ub - ua) / max(1, n - 1) * .5
        a = surface(trunk_mesh, u - w, 90); b = surface(trunk_mesh, u + w, 90); c = surface(trunk_mesh, u, 90) + np.array([.0, h * (.55 + .45 * math.sin(k / n * math.pi * .9 + .3)), 0])
        flats.append(dict(poly=np.array([a, c, b]), col=sp.get("col", "mark"), ink=True))
    P = part(name, "dorsal", None, None, parent="trunk"); P["flats"] = flats; P["far"] = False; parts.append(P)


def _stations_part(st_list, B, name, kind, T, cover, m=30, sub=6, caps=False):
    C = [B((s[0], s[1])) for s in st_list]; ST = []
    for i, s in enumerate(st_list):
        t = _unit(C[min(i + 1, len(C) - 1)] - C[max(i - 1, 0)]); up = _unit(np.array([-t[1], t[0], 0.0])); ST.append((C[i], np.array([0, 0, 1.0]), up, s[2], s[3], s[4]))
    if caps:                 # tapered ends hide the cut of the loft inside the neighbouring form
        t0 = _unit(C[1] - C[0]); t1 = _unit(C[-1] - C[-2]); s0 = st_list[0]; s1 = st_list[-1]
        ST = [(C[0] - t0 * s0[3] * .55, ST[0][1], ST[0][2], s0[2] * .55, s0[3] * .55, s0[4] * .55)] + ST + [(C[-1] + t1 * s1[3] * .55, ST[-1][1], ST[-1][2], s1[2] * .6, s1[3] * .6, s1[4] * .6)]
    return part(name, kind, loft_stations(ST, m, sub), cover), C


def bird(T, S, V, X):
    pose = S.get("pose", "perch"); poses = T["poses"]
    if pose not in poses: raise ValueError(f"unknown pose '{pose}' for {T['name']}; poses: {', '.join(poses)}")
    Pz = poses[pose]; pitch = float(Pz.get("pitch", 0)) + float(S.get("body_pitch", 0)); flying = bool(Pz.get("flight")); hip = T["leg"]["pts"][0]
    body_y = T["body"][2][1]
    B = Body(0.0, -body_y + float(S.get("elev", 0)) if flying else 0.0, pitch, 0.0, (hip[0], hip[1]) if not flying else (0.0, body_y)); parts = []; J = {}
    near = V.near_lateral()
    trunk, cc = _stations_part(T["body"], B, "trunk", "trunk", T, "feather", 36, 8); trunk["feather_px"] = V.scale * float(T.get("feather_px", .038)); trunk["flip"] = -1.0; parts.append(trunk); J["pelvis"] = B((hip[0], hip[1])); J["thorax"] = cc[3]; J["withers"] = cc[-1]; J["tail_base"] = cc[0]
    nk, nkC = _stations_part(T["neck"], B, "neck", "neck", T, "feather", 24, 5, caps=True); nk["feather_px"] = V.scale * float(T.get("feather_px", .038)) * .8; nk["flip"] = -1.0; nk["parent"] = "trunk"; nk["joint"] = nkC[0]; nk["blend"] = max(T["neck"][0][3:5]) * 1.2; nk["cuts"] = [(nkC[-1], max(T["neck"][-1][3:5]) * 1.8)]; parts.append(nk); J["neck"] = nkC[0]; J["occiput"] = nkC[-1]
    Hd = T["head"]; ang = float(Hd["ang"]) + float(S.get("head_pitch", 0)) - float(X.get("head", 0)) + float(Pz.get("head", 0)); turn = float(S.get("turn", 0))
    hP = _make_head(parts, T, Hd, nkC[-1], ang, turn, float(S.get("tilt", 0)), X, S, V); J.update(hP["joints"])
    hp = next(p for p in parts if p["name"] == "head"); hp["cover"] = "feather"; hp["feather_px"] = V.scale * float(T.get("feather_px", .038)) * .6; hp["flip"] = -1.0
    # tail fan
    tl = T["tail_fan"]; root = cc[0]; dback = _unit(cc[0] - cc[2]); nrmt = _unit(np.cross(dback, np.array([0, 0, 1.0])) + np.array([0, 0, .001])); tw = _rad(float(Pz.get("tail_twist", 34))) * (-1 if near > 0 else 1); nrmt = _unit(nrmt * math.cos(tw) + np.array([0, 0, 1.0]) * math.sin(tw));  dback = _unit(dback + nrmt * float(Pz.get("tail", 0)) * .5); L_ = float(tl["len"]); fan = float(Pz.get("fan", tl.get("fan", 30))); fl = []; nF = int(tl.get("n", 10))
    for i in range(nF):
        u = i / max(1, nF - 1); a = (u - .5) * fan; lat_t = _unit(np.cross(nrmt, dback)); d = _unit(dback + lat_t * math.sin(_rad(a))); poly, rach = feather_poly(root + np.array([0, 0, (u - .5) * .04]) - dback * .05, root - dback * .05 + d * L_ * (.92 + .1 * (1 - abs(2 * u - 1))), float(tl.get("w", .05)), nrmt, curve=(u - .5) * .1, lean=.5)
        fl.append(dict(poly=poly, rachis=rach, col="wing", tone=.05 * (abs(.5 - u)), order=abs(i - nF // 2) * -1 + nF, group="pri"))
    Pt = _wing_part("tail_fan", None, False, fl, dict(sh=root, nrm=nrmt), "feather"); Pt["kind"] = "tail"; Pt["parent"] = "trunk"; parts.append(Pt); J["tail_tip"] = root + dback * L_
    # legs
    legs = {}; planted = {}
    omit = _omit_set(S)
    T_leg = T["leg"]
    for key, sd in (("l", 1.0), ("r", -1.0)):
        rt = B((hip[0], hip[1])) + np.array([0, 0, sd * abs(hip[2] if len(hip) > 2 else .05)])
        fp = Pz["feet"][key]; joints, info = solve_leg(T_leg["pts"], rt, sd, fp if not flying else (fp[0], fp[1], fp[2]), "hind", ground=(-body_y + float(S.get("elev", 0))) if flying else 0.0)
        legs[key] = joints; planted[key] = info["planted"] and not flying
        if key in omit: continue
        rads = _leg_rads(T_leg, 5); pts = _leg_points(joints, T_leg.get("mid") is not None); side_lbl = "near" if sd * near > 0 else "far"
        if not flying:   # feathered thigh down to the ankle, scaled tarsus below it (the "backward knee" of a bird is its ankle)
            cap_ = pts[3] + (pts[3] - pts[4]) * .2; Pth = part(f"thigh_{key}", "leg", chain_mesh([cap_, pts[3], pts[4]], [(rads[3][0] * .6, rads[3][1] * .6, rads[3][2] * .6), rads[3], rads[4]], (0, 0, 1), 3, 14), "feather", col="base", side=side_lbl, parent="trunk", joint=(pts[3] + pts[4]) * .5, blend=T_leg["r"][1][1] * .9); Pth["far"] = side_lbl == "far"; Pth["flip"] = -1.0; Pth["feather_px"] = V.scale * float(T.get("feather_px", .038)) * .75; parts.append(Pth)
        if flying: continue                   # tucked under the body feathers in flight; the skeleton keeps them
        mesh = chain_mesh(pts[4:], rads[4:], (0, 0, 1), 3, 14)
        P = part(f"leg_{key}", "leg", mesh, "scale", col="foot", side=side_lbl, parent="trunk"); P["far"] = side_lbl == "far"; P["scale_mult"] = .5; P["joints"] = joints; parts.append(P)
        _talon_foot(parts, T, P, joints)
    wings_rec = None
    if T.get("wings"):
        W = dict(T["wings"], **Pz.get("wing", {})); W.update(S.get("wing") or {}); bj = {}; W["body_dir"] = B.rotate(np.array([-1.0, -.32, 0.0]))
        for side in (near * -1, near):
            rp = B((T["wings"]["root"][0], T["wings"]["root"][1])) + np.array([0, 0, side * T["wings"]["root"][2]])
            Pw, b = feathered_wing(T, side, rp, W, near, f"wing_{'l' if side > 0 else 'r'}"); Pw["parent"] = "trunk"; parts.append(Pw); bj[side] = b
            for k, v in b.items(): J[f"wing_{'l' if side > 0 else 'r'}.{k}"] = v
        wings_rec = len(bj)
    return parts, dict(joints=J, legs=legs, planted=planted, airborne=flying, gait=pose, wings=wings_rec, biped=True)


def serpent(T, S, V, X):
    n = 72; L_ = float(T["length"]); A = float(S.get("wave", T.get("wave", .08))); fq = float(S.get("waves", T.get("waves", 1.6))); ph = float(S.get("phase", 0)); rise = float(S.get("rise", T.get("rise", 0)))
    rr = T["r"]; pts = []; Rd = []
    for i in range(n):
        t = i / (n - 1); x = (t - .5) * L_; z = A * math.sin(t * fq * TAU + ph) * (.45 + .8 * t * (1 - t) * 4) + S.get("coil", 0) * 0; raised = max(0.0, (t - .78) / .22); y0 = rr(t) + rise * raised ** 2 * (3 - 2 * raised); pts.append([x, y0, z]); Rd.append(rr(t))
    pts = np.asarray(pts); ST = []
    for i in range(n):
        t = _unit(pts[min(i + 1, n - 1)] - pts[max(i - 1, 0)]); lat = _unit(np.cross(t, np.array([0, 1.0, 0]))) * -1; up = _unit(np.cross(lat, t)); r = Rd[i]; ST.append((pts[i], lat, up if up[1] > 0 else -up, r * .96, r * 1.0, r * .9))
    M = loft_stations(ST, 22, 1); body = part("trunk", "trunk", M, "scale"); body["flip"] = -1.0; body["scale_mult"] = 1.0; parts = [body]; J = {"pelvis": pts[int(n * .35)], "thorax": pts[int(n * .7)], "tail_base": pts[0], "tail_tip": pts[0], "withers": pts[-3], "neck": pts[-2], "occiput": pts[-1]}
    Hd = T["head"]; end = pts[-1]; tan = _unit(pts[-1] - pts[-4]); ang = _ang2([tan[0], tan[1]]) + float(Hd.get("ang", 0)) + float(S.get("head_pitch", 0)) - float(X.get("head", 0)); t_lat = math.degrees(math.atan2(tan[2], tan[0]))
    hP = _make_head(parts, T, Hd, end, ang, t_lat + float(S.get("turn", 0)), float(S.get("tilt", 0)), X, S, V); J.update(hP["joints"]); hp = next(p for p in parts if p["name"] == "head"); hp["cover"] = "scale"; hp["scale_mult"] = .7; hp["blend"] = float(rr(.98)) * .9
    body["parent"] = None; body["cuts"] = [(pts[-1], float(rr(.98)) * 1.1)]
    return parts, dict(joints=J, legs={}, planted={}, airborne=False, gait="glide", biped=False)


def fish(T, S, V, X):
    wave = float(S.get("wave", T.get("wave", .10))); phase = float(S.get("phase", 0)); near = V.near_lateral(); ST = []; st = T["body"]; xs = [s[0] for s in st]; xmin = min(xs); xmax = max(xs)
    def lateral(x):
        t = (xmax - x) / (xmax - xmin); return wave * t * t * math.sin(t * 5.2 + phase)
    C = [np.array([s[0], s[1], lateral(s[0])]) for s in st]
    for i, s in enumerate(st):
        tg = _unit(C[min(i + 1, len(C) - 1)] - C[max(i - 1, 0)]); up = np.array([0, 1.0, 0]); lat = _unit(np.cross(tg, up)) * -1; ST.append((C[i], lat, up, s[2], s[3], s[4]))
    M = loft_stations(ST, 30, 7); body = part("trunk", "trunk", M, "scale"); body["flip"] = -1.0; parts = [body]; J = dict(pelvis=C[1], thorax=C[-2], tail_base=C[0], withers=C[-1], neck=C[-1], occiput=C[-1], tail_tip=C[0] + np.array([-.2, 0, 0]))
    H_ = T["head"]; hP = _make_head(parts, T, H_, C[-1] + np.array([-.02, H_["st"][0][4], 0]) * H_["len"], 0.0, 0.0, 0.0, X, S, V); J.update(hP["joints"]); hp = next(p for p in parts if p["name"] == "head"); hp["cover"] = None; hp["blend"] = 0
    body["cuts"] = [(C[-1], float(st[-1][3]) * 1.1)]
    # fins: flats with rays
    FN = T["fins"]; fin_extra = float(X.get("fin", 0))
    def fin(name, a, b, tips, ufront, uback, thfront, thback, side=None, tone="fin", far=False, rays=8):
        rootf = [surface(M, u, th) for u, th in zip(np.linspace(a[0], b[0], len(tips)), np.linspace(a[1], b[1], len(tips)))]; outer = []
        for rp, t in zip(rootf, tips): outer.append(rp + np.asarray(t, float))
        oc = catmull(np.array([rootf[0], *outer, rootf[-1]]), 5) if len(outer) > 2 else np.array(outer); poly = np.array(rootf + (outer[::-1] if len(outer) <= 2 else list(catmull(np.array(outer[::-1]), 5)))); P = part(name, "fin", None, None, col=tone, side=side); P["far"] = far
        P["flats"] = [dict(poly=poly, col=tone, ink=True)]
        rl = []
        for r_ in range(rays):
            q = r_ / (rays - 1); i0 = q * (len(rootf) - 1); i_ = int(min(len(rootf) - 2, i0)); f_ = i0 - i_; ra = rootf[i_] + (rootf[i_ + 1] - rootf[i_]) * f_; ob = outer[i_] + (outer[i_ + 1] - outer[i_]) * f_; rl.append(np.array([ra, ra + (ob - ra) * .5, ob]))
        P["rays"] = rl; P["kind"] = "fin"; parts.append(P); P["mesh"] = None; return P
    for fdef in FN:
        h = float(fdef["h"]) * (1 + .22 * fin_extra); tips = [np.array(fdef["tip"], float) * h * q for q in fdef.get("tp", (1.0,))] if False else None
        tips = [np.array(t, float) * h for t in fdef["tips"]]; side = fdef.get("side"); side_name = "near" if side and side == near else ("far" if side else None); fin(fdef["name"], (fdef["u"][0], fdef["th"][0]), (fdef["u"][1], fdef["th"][1]), tips, None, None, None, None, side=side_name, tone=fdef.get("col", "fin"), far=side_name == "far", rays=int(fdef.get("rays", 8)))
    # tail fin: two lobes from the caudal peduncle
    root = C[0] + np.array([-.015, 0, 0]); tl = T["caudal"]; h = tl["h"]; l_ = tl["len"]; P = part("tail_fin", "tail", None, None, col="fin", parent="trunk"); fork = tl.get("fork", .3); z_wig = lateral(xmin) * .6
    outline = catmull(np.array([root + np.array([0, h * .12, 0]), root + np.array([-l_ * .55, h * .55, z_wig * .4]), root + np.array([-l_, h, z_wig]), root + np.array([-l_ * fork, 0, z_wig * .4]), root + np.array([-l_, -h, z_wig]), root + np.array([-l_ * .55, -h * .55, z_wig * .4]), root + np.array([0, -h * .12, 0])]), 5)
    P["flats"] = [dict(poly=outline, col="fin", ink=True)]; rays = []
    for k in range(9):
        q = k / 8; a_ = root + np.array([0, (q - .5) * h * .22, 0]); ob = np.array([-l_ * (.5 + abs(q - .5) * 1.0), (q - .5) * h * 2.0 * .96, z_wig * .8]); rays.append(np.array([a_, a_ + (root + ob - a_) * .5, root + ob]))
    P["rays"] = rays; parts.append(P)
    return parts, dict(joints=J, legs={}, planted={}, airborne=True, gait="swim", biped=False)


def insect(T, S, V, X):
    near = V.near_lateral(); parts = []; J = {}; B = Body(float(S.get("drop", 0)), 0, float(S.get("body_pitch", 0)), 0, (0, T["body"]["thorax"][1]))
    def seg(name, data, cover="chitin"):
        x, y, rx, ry, rz = data; stations = []
        for t, f in ((-1.0, .1), (-.7, .75), (-.25, 1.0), (.25, 1.0), (.7, .75), (1.0, .1)):
            stations.append((B((x + t * rx, y)), np.array([0, 0, 1.0]), np.array([0, 1.0, 0]), rz * f, ry * f, ry * f))
        P = part(name, "segment", loft_stations(stations, 26, 4), cover, shade=True); P["ink"] = True; return P
    for nm, data in T["body"].items():
        P = seg(nm, data); parts.append(P); J[nm] = B(data[:2])
    H_ = T["head"]; hb = T["body"]["thorax"]; base = B((hb[0] + hb[2], hb[1])) + np.array([0, H_.get("base_up", 0.0), 0])
    hP = _make_head(parts, T, H_, base, float(H_.get("ang", 0)) + float(S.get("head_pitch", 0)), float(S.get("turn", 0)), 0.0, X, S, V); J.update(hP["joints"]); hp = next(p for p in parts if p["name"] == "head"); hp["cover"] = "chitin"; hp["blend"] = 0
    # six legs: coxa, femur, tibia, tarsus (estimated proportions)
    legs = {}; planted = {}; G = T["gaits"].get(S.get("gait", "stand"))
    if G is None: raise ValueError(f"unknown gait for {T['name']}; gaits: {', '.join(T['gaits'])}")
    omit = _omit_set(S)
    for idx, LG in enumerate(T["legs"]):
        for key, sd in ((f"l{idx + 1}", 1.0), (f"r{idx + 1}", -1.0)):
            root = B((LG["pts"][0][0], LG["pts"][0][1])) + np.array([0, 0, sd * abs(LG["pts"][0][2])]); ft = G.get(key, (0, 0, 0)); joints, info = solve_leg(LG["pts"], root, sd, ft, "hind")
            legs[key] = joints; planted[key] = info["planted"]
            if key in omit: continue
            P = part(f"leg_{key}", "leg", chain_mesh(joints, LG["r"], (0, 0, 1), 3, 12), "chitin", side="near" if sd * near > 0 else "far", col="leg", parent="thorax"); P["far"] = P["side"] == "far"; P["joints"] = joints; P["under"] = bool(T.get("legs_under")); parts.append(P)
    tn = float(H_.get("antenna", .22)); swing = float(X.get("antenna", 0))
    for sd in (1.0, -1.0):
        a = base + J["head_c"] * 0 + hp["H"]["hU"] * .1 * H_["len"] + hp["H"]["hF"] * .5 * H_["len"] + np.array([0, 0, sd * .25 * H_["len"]])
        a1 = _rad(float(H_.get("ant_up", 30)) + swing); dir1 = _unit(hp["H"]["hF"] * math.cos(a1) + hp["H"]["hU"] * math.sin(a1)); pts = [a, a + dir1 * tn * .42 + np.array([0, 0, sd * .03]), a + (dir1 + hp["H"]["hF"]) * tn * .55 + np.array([0, -.02, sd * .12]), a + (dir1 * .6 + hp["H"]["hF"]) * tn + np.array([0, -.06, sd * .16])]
        P = part(f"antenna_{'l' if sd > 0 else 'r'}", "antenna", chain_mesh(pts, [(.009, .009, .009), (.007, .007, .007), (.005, .005, .005), (.003, .003, .003)], (0, 0, 1), 4, 8), "chitin", col="leg", side="near" if sd * near > 0 else "far", parent="head"); P["far"] = P["side"] == "far"; parts.append(P)
    if T.get("wings"):
        WW = T["wings"]
        for sd in (near * -1, near):
            Pw = insect_wing(T, B, sd, near, WW)
            if Pw is not None: parts.append(Pw)
    if T.get("elytra"): _elytra(parts, T, B, near)
    return parts, dict(joints=J, legs=legs, planted=planted, airborne=False, gait=S.get("gait", "stand"), biped=False)


def _elytra(parts, T, B, near):
    E = T["elytra"]; x, y, rx, ry, rz = E
    stations = []
    for t, f in ((-1, .35), (-.75, .85), (-.3, 1.0), (.3, 1.0), (.75, .92), (1, .55)):
        stations.append((B((x + t * rx, y)), np.array([0, 0, 1.0]), np.array([0, 1.0, 0]), rz * f, ry * f, ry * .4))
    M = loft_stations(stations, 28, 4); P = part("elytra", "elytra", M, "chitin", col="elytra"); P["ink"] = True; P["extra_lines"] = "elytra_seam"; parts.append(P); P["seam"] = np.array([B((x + t * rx, y + ry * .97)) for t in np.linspace(-.95, .95, 8)])


def insect_wing(T, B, sd, near, W):
    r = W["root"]; rootp = B((r[0], r[1])) + np.array([0, 0, sd * r[2]]); L_ = W["len"]; span = _unit(np.array([W.get("back", -.25), W.get("up", .25), sd * W.get("out", .95)])); chord = _unit(np.array([-1.0, 0, 0.0])); pts = []
    prof = lambda u: (math.sin(math.pi * min(1, u * 1.05)) ** .55) * W.get("chord", .17)
    for u in np.linspace(0, 1, 18): pts.append(rootp + span * L_ * u + chord * prof(u) * .35)
    for u in np.linspace(1, 0, 18): pts.append(rootp + span * L_ * u - chord * prof(u) * .9)
    poly = np.array(pts); rays = []
    for q in np.linspace(.15, .9, 7):
        rays.append(np.array([rootp, rootp + span * L_ * .5 * q - chord * prof(.5) * (q - .35), rootp + span * L_ * q - chord * prof(q) * (1.1 * q - .1)]))
    P = part(f"wing_{'l' if sd > 0 else 'r'}", "fin", None, None, col="wing", side="near" if sd == near else "far"); P["far"] = sd != near; P["flats"] = [dict(poly=poly, col="wing", ink=True, op=.62)]; P["rays"] = rays
    return P
BUILDERS.update(bird=bird, serpent=serpent, fish=fish, insect=insect)


def _flat_pieces_rays(P, V, pal, light, weight):
    out = []
    col_dk = pal.get("shadow")
    for r in P.get("rays", ()):
        g = tapered_stroke(catmull(V.project(r)[0], 4), max(.35, weight * .4), max(.08, weight * .1))
        if g is not None: out.append((g, col_dk, .8))
    return out


# ===================================================================== more species (all proportions estimated; see the file header)
_EAGLE_WINGS = dict(root=(.20, .56, .11), bones=(.30, .40, .28), dihedral=26, sweep=6, elbow=30, wrist=30, primaries=10, secondaries=13, primary=.62, secondary=.36, pw=.06, sw=.06, slot=1.0, fan=70, curve=.3, arm_r=.042)

_sp("eagle", plan="bird", cover="feather", fur=0.0, feather_px=.032,
    # raptor: broad wings, about 2.3-2.8 x body length span; deep keel; hooked beak about half of head length (estimated)
    body=_T((-.40, .46, .04, .045, .055), (-.24, .46, .10, .10, .12), (-.06, .46, .145, .15, .18), (.12, .47, .155, .16, .19), (.26, .49, .12, .14, .15), (.34, .52, .075, .085, .09)),
    neck=_T((.30, .52, .08, .09, .09), (.38, .60, .058, .068, .068), (.44, .67, .046, .052, .052)),
    head=dict(len=.22, ang=-6, kind="avian", muzzle="beak", st=_T((0, .28, .30, .30, 0), (.2, .42, .46, .44, .02), (.45, .42, .40, .42, 0), (.7, .30, .26, .30, -.06), (.85, .2, .16, .20, -.08), (.95, .12, .10, .12, -.09), (1, .05, .05, .06, -.09)), eye=dict(s=.55, lat=.36, up=.14, r=.13, forward=30, kind="ring"), beak=dict(len=.5, depth=.19, w=.15, hook=.5, lift=-.03)),
    tail_fan=dict(len=.46, n=9, w=.055, fan=22), leg=dict(pts=_T((-.02, .42, .065), (.12, .30, .08), (-.07, .17, .075), (-.015, .04, .075), (.05, 0, .075)), r=_T((.05, .065, .055), (.05, .058, .05), (.022, .024, .024), (.018, .02, .02), (.016, .016, .016)), mid=_T((.052, .06, .054), (.042, .048, .044), (.019, .02, .02), (.017, .017, .017))), talon_r=.018, wings=_EAGLE_WINGS,
    poses=dict(perch=dict(pitch=46, head=-36, wing=dict(fold=True, primary=.60, secondary=.42, primaries=8, secondaries=9, pw=.075, sw=.075), feet=dict(l=(.07, 0, 0), r=(-.05, 0, 0)), tail=-.3, fan=16), flight=dict(flight=True, pitch=3, wing=dict(), head=-2, feet=dict(l=(-.28, .28, 0), r=(-.25, .30, 0)), tail=.05, fan=30), downstroke=dict(flight=True, pitch=6, wing=dict(dihedral=-24, wrist=12, elbow=14), head=-2, feet=dict(l=(-.28, .28, 0), r=(-.25, .30, 0)), fan=30), glide=dict(flight=True, pitch=2, wing=dict(dihedral=9, elbow=14, wrist=10), head=0, feet=dict(l=(-.28, .30, 0), r=(-.25, .32, 0)), fan=20)),
    col=dict(base="#5a4632", light="#9c8158", shadow="#2a2233", belly="#6b523a", mark="#2d2118", hoof="#201a18", eye="#d9a032", foot="#d8ab3a", beak="#37302c", beak2="#37302c", wing="#40322a", wing2="#54412f", covert="#6e563c", inner="#3b2f25"))

SPECIES["pigeon"] = _pg = dict(SPECIES["eagle"], name="pigeon", feather_px=.03, body=_T((-.40, .40, .035, .04, .05), (-.24, .40, .09, .09, .10), (-.06, .40, .135, .14, .17), (.10, .42, .15, .16, .19), (.22, .46, .12, .135, .15), (.30, .50, .07, .08, .08)), neck=_T((.26, .50, .075, .08, .085), (.33, .60, .052, .056, .06), (.38, .67, .04, .042, .042)), leg=dict(SPECIES["eagle"]["leg"], pts=_T((-.02, .36, .06), (.10, .26, .07), (-.06, .15, .065), (-.015, .035, .065), (.04, 0, .065))), talon_r=.014,
    head=dict(SPECIES["eagle"]["head"], len=.17, ang=-4, st=_T((0, .3, .32, .3, 0), (.25, .42, .44, .42, .02), (.55, .36, .34, .36, 0), (.8, .22, .2, .22, -.06), (1, .08, .08, .09, -.08)), eye=dict(s=.6, lat=.34, up=.14, r=.13, forward=28, kind="ring"), beak=dict(len=.36, depth=.09, w=.09, hook=.06, lift=-.03)),
    wings=dict(_EAGLE_WINGS, bones=(.24, .30, .22), primaries=10, secondaries=11, primary=.46, secondary=.26, pw=.05, sw=.05, fan=52, curve=.15, arm_r=.034), tail_fan=dict(len=.36, n=8, w=.045, fan=16),
    poses={k: v for k, v in SPECIES["eagle"]["poses"].items()}, col=dict(base="#8b93a2", light="#c6cdd8", shadow="#454a5e", belly="#9aa2b0", mark="#3b4150", hoof="#3a2d26", eye="#d9792a", foot="#c76a55", beak="#4a3f3a", beak2="#4a3f3a", wing="#6e7687", wing2="#858d9d", covert="#9ea5b3", inner="#6e7687"), marks=[dict(part="neck", kind="patch", col="#5b7a70", c=0, width=160, u=[.2, .95], opacity=.55), dict(part="neck", kind="patch", col="#7a6088", c=180, width=70, u=[.05, .9], opacity=.45)])
SPECIES["pigeon"]["poses"] = dict(SPECIES["eagle"]["poses"], perch=dict(SPECIES["eagle"]["poses"]["perch"], pitch=36, head=-28, wing=dict(fold=True, primary=.34, secondary=.24, primaries=8, secondaries=9, pw=.04)))

_sp("lizard", plan="quadruped", foot="digitigrade", cover="scale", fur=0.0, scale_px=None, tail_cover="scale",
    # lizard: long low trunk, legs sprawled out sideways (humerus and femur near horizontal), very long tapering tail, a few dorsal crests (estimated)
    trunk=_T((-.45, .13, .06, .05, .05), (-.35, .14, .10, .07, .07), (-.20, .15, .12, .08, .08), (0, .155, .13, .085, .085), (.20, .155, .125, .08, .08), (.33, .15, .10, .07, .07), (.42, .145, .07, .055, .055)),
    fore=dict(pts=_T((.30, .15, .08), (.30, .11, .24), (.38, .05, .28), (.43, .015, .31), (.50, 0, .35)), r=_T((.03, .035, .035), (.024, .028, .028), (.02, .022, .022), (.022, .018, .018), (.022, .009, .008))), hind=dict(pts=_T((-.32, .15, .09), (-.36, .12, .27), (-.24, .05, .32), (-.21, .015, .35), (-.13, 0, .39)), r=_T((.04, .05, .045), (.03, .034, .034), (.022, .024, .024), (.024, .02, .02), (.024, .009, .008))),
    neck=_T((.34, .155, .09, .07, .07), (.44, .17, .075, .06, .06), (.5, .18, .07, .055, .055)), head=dict(len=.25, ang=-8, kind="saurian", muzzle="saurian", st=_T((0, .24, .26, .22, 0), (.3, .34, .28, .3, .02), (.6, .24, .18, .22, -.02), (.85, .13, .10, .13, -.04), (1, .05, .05, .06, -.05)), eye=dict(s=.42, lat=.27, up=.11, r=.085, forward=16, kind="gold"), jaw=dict(s0=.42, s1=.96, drop=-.18)),
    tail=dict(kind="taper", base=(-.44, .13), ang=186, len=1.25, r0=.05, r1=.026, r2=.006), spines=dict(n=16, h=.035, u=(.18, .92), col="mark"), marks=[dict(part="trunk", kind="belly", col="#e3d6a0", width=62, u=[0, 1]), dict(part="trunk", kind="spots", col="#3f6b3a", freq=14, width=.45, u=[0, 1]), dict(part="tail", kind="bands", col="#3f6b3a", freq=9, width=.4, u=[.05, 1])],
    col=dict(base="#6f9a4c", light="#b4d18a", shadow="#2c4133", belly="#e3d6a0", mark="#3f6b3a", hoof="#2b2a22", eye="#d9b53a", nose="#2b2a22", mouth="#b85a5a", inner="#6f9a4c", hair="#3f6b3a"))

_rr = lambda t: .014 + .058 * (math.sin(math.pi * min(1, t * .98)) ** .55)                     # snake half-thickness along the body; the neck narrows before the head (estimated)
_sp("snake", plan="serpent", cover="scale", fur=0.0, length=2.0, r=_rr, wave=.22, waves=1.5, rise=.2,
    head=dict(len=.14, ang=0, kind="saurian", muzzle="saurian", tongue=True, st=_T((0, .22, .2, .18, 0), (.35, .36, .26, .22, .02), (.7, .28, .17, .16, -.02), (.92, .14, .09, .09, -.04), (1, .06, .05, .05, -.05)), eye=dict(s=.42, lat=.3, up=.14, r=.11, forward=22, kind="gold"), jaw=dict(s0=.42, s1=.96, drop=-.1)),
    marks=[dict(part="trunk", kind="belly", col="#ded0a0", width=66, u=[0, 1]), dict(part="trunk", kind="spots", col="#3c2c21", freq=16, width=.5, u=[0, 1])], col=dict(base="#a07d3c", light="#d6bb7a", shadow="#3a2c2c", belly="#ded0a0", mark="#3c2c21", hoof="#2b2a22", eye="#c9a83a", nose="#2b2a22", mouth="#b85a5a", inner="#a07d3c", hair="#3c2c21"))

_sp("trout", plan="fish", cover="scale", fur=0.0, wave=.08,
    # fusiform: deepest about a third back from the snout, laterally compressed, a narrow peduncle before a broad tail fin (estimated)
    body=_T((-.52, 0, .018, .04, .04), (-.42, 0, .04, .08, .085), (-.22, 0, .07, .15, .155), (0, .01, .088, .19, .195), (.18, .01, .095, .20, .20), (.33, .01, .09, .17, .18), (.40, 0, .08, .14, .15)),
    head=dict(len=.24, ang=0, kind="piscine", muzzle="fish", st=_T((0, .36, .6, .62, 0), (.3, .38, .58, .6, 0), (.62, .3, .42, .44, -.02), (.85, .2, .22, .26, -.05), (1, .1, .1, .13, -.06)), eye=dict(s=.42, lat=.32, up=.12, r=.13, forward=6, kind="fish"), jaw=dict(s0=.5, s1=.96, drop=-.15)),
    caudal=dict(h=.21, len=.25, fork=.2),
    fins=[dict(name="dorsal", u=(.48, .66), th=(90, 90), h=.17, tips=[(0, 1, 0), (-.12, .95, 0), (-.28, .55, 0)], rays=9), dict(name="adipose", u=(.30, .34), th=(90, 90), h=.07, tips=[(0, .9, 0), (-.25, .6, 0)], rays=3), dict(name="anal", u=(.22, .33), th=(270, 270), h=.12, tips=[(0, -1, 0), (-.25, -.7, 0)], rays=7),
          dict(name="pelvic_near", u=(.43, .49), th=(250, 250), h=.11, tips=[(-.08, -.9, -.3), (-.3, -.6, -.25)], side=-1, rays=6, col="fin"), dict(name="pectoral_near", u=(.88, .96), th=(230, 215), h=.14, tips=[(-.3, -.7, -.45), (-.15, -.5, -.3)], side=-1, rays=7, col="fin")],
    marks=[dict(part="trunk", kind="saddle", col="#4e5a3a", width=66, u=[.0, 1]), dict(part="trunk", kind="belly", col="#f0e9d2", width=70, u=[.0, 1]), dict(part="trunk", kind="spots", col="#2c2c26", freq=18, width=.42, u=[.05, 1]), dict(part="trunk", kind="patch", col="#d98a6a", c=180, width=14, u=[0, 1], opacity=.45), dict(part="head", kind="saddle", col="#4e5a3a", width=66, u=[0, 1]), dict(part="head", kind="belly", col="#f0e9d2", width=70, u=[0, 1])],
    col=dict(base="#9ba275", light="#dcdcb0", shadow="#3b4546", belly="#f0e9d2", mark="#2c2c26", hoof="#2b2a22", eye="#d4b95a", nose="#2b2a22", mouth="#7a3a3a", inner="#9ba275", fin="#b0ad80", hair="#2c2c26"))

_ANT_LEGS = [dict(pts=_T((.13, .17, .05), (.22, .29, .16), (.31, .13, .24), (.36, .03, .27), (.42, 0, .30)), r=_T((.022, .022, .022), (.016, .016, .016), (.012, .012, .012), (.008, .008, .008), (.005, .005, .005))), dict(pts=_T((.03, .17, .05), (.0, .30, .18), (-.05, .13, .28), (-.07, .03, .33), (-.10, 0, .37)), r=_T((.022, .022, .022), (.016, .016, .016), (.012, .012, .012), (.008, .008, .008), (.005, .005, .005))), dict(pts=_T((-.05, .16, .05), (-.16, .31, .18), (-.32, .13, .28), (-.41, .03, .34), (-.50, 0, .38)), r=_T((.022, .022, .022), (.016, .016, .016), (.012, .012, .012), (.008, .008, .008), (.005, .005, .005)))]
_sp("ant", plan="insect", cover="chitin", fur=0.0,
    # ant: three tagmata, an elbowed antenna, a narrow waist (petiole) before the round gaster; all six legs from the thorax (estimated)
    body=dict(gaster=_T((-.33, .19, .19, .125, .125))[0], petiole=_T((-.12, .20, .035, .05, .03))[0], thorax=_T((.06, .22, .17, .085, .075))[0]),
    head=dict(len=.2, ang=-2, kind="insect", muzzle="mandible", st=_T((0, .28, .32, .3, 0), (.35, .44, .42, .42, 0), (.75, .36, .3, .32, -.04), (1, .14, .1, .12, -.06)), eye=dict(s=.42, lat=.42, up=.12, r=.14, forward=12, kind="compound"), base_up=.01, antenna=.34, ant_up=48), legs=_ANT_LEGS,
    gaits=dict(stand={}, walk=dict(l1=(.06, 0, 0), r1=(-.06, .05, 0), l2=(-.06, .05, 0), r2=(.05, 0, 0), l3=(.05, 0, 0), r3=(-.06, .05, 0))),
    col=dict(base="#4a2a1f", light="#a06a4e", shadow="#1c1312", belly="#3f241b", mark="#1c1312", hoof="#1c1312", eye="#120e0e", nose="#1c1312", mouth="#1c1312", inner="#4a2a1f", leg="#3a2219", hair="#1c1312"))

SPECIES["beetle"] = dict(SPECIES["ant"], name="beetle", body=dict(thorax=_T((.14, .21, .13, .115, .17))[0], abdomen=_T((-.14, .17, .24, .10, .18))[0]), elytra=_T((-.13, .20, .31, .185, .22))[0],
    legs=[dict(pts=_T((.12, .09, .10), (.28, .15, .26), (.40, .06, .33), (.46, .02, .36), (.52, 0, .38)), r=_T((.03, .03, .03), (.024, .03, .026), (.014, .016, .016), (.01, .01, .01), (.006, .006, .006))), dict(pts=_T((.0, .09, .12), (-.04, .17, .33), (-.14, .06, .41), (-.18, .02, .45), (-.23, 0, .48)), r=_T((.03, .03, .03), (.024, .03, .026), (.014, .016, .016), (.01, .01, .01), (.006, .006, .006))), dict(pts=_T((-.12, .09, .11), (-.30, .17, .30), (-.46, .06, .39), (-.53, .02, .44), (-.62, 0, .47)), r=_T((.03, .03, .03), (.024, .03, .026), (.014, .016, .016), (.01, .01, .01), (.006, .006, .006)))], legs_under=True,
    head=dict(SPECIES["ant"]["head"], len=.14, antenna=.22, ant_up=30), col=dict(SPECIES["ant"]["col"], base="#2a5a4a", light="#7fc0a2", shadow="#0f2522", elytra="#2e6d52", leg="#1a2a24", belly="#123028", eye="#0c120f"))

# ---- combinations: a lion-bodied eagle (griffin) and a dragon built on the lizard's skeleton. The joints are real ones in new company.
_g = __import__("copy").deepcopy(SPECIES["cat"])
_g.update(name="griffin", fur=.018, marks=[dict(part="trunk", kind="belly", col="#ecdfb6", u=[0, 1], width=56, opacity=.75, wob=.8), dict(part="trunk", kind="patch", col="#e6d3a7", u=[.72, 1], c=270, width=74, wob=.9), dict(part="trunk", kind="sock", col="#ece0c0", u=[.86, 1], wob=1.2), dict(part="leg_fl", kind="sock", col="#d1a43a", u=[.3, 1], wob=2), dict(part="leg_fr", kind="sock", col="#d1a43a", u=[.3, 1], wob=2)], neck=_T((.34, .50, .085, .13, .15), (.45, .60, .075, .115, .12), (.54, .70, .07, .095, .095)),
    tail=dict(kind="taper", base=(-.51, .50), ang=212, len=.74, r0=.034, r1=.026, r2=.024, curl=-120, tip_tuft=True), col=dict(SPECIES["cat"]["col"], base="#b08a52", light="#e3c88f", shadow="#57412c", belly="#ecdfb6", mark="#6b4f30", eye="#c9892a", wing="#6a5238", wing2="#8a6c49", covert="#b49767", foot="#d1a43a", beak="#d9b24a", beak2="#caa23c", hoof="#2f2820", hair="#6b4f30", feather="#f1ead4"),
    head=dict(SPECIES["eagle"]["head"], len=.27, ang=-8, eye=dict(SPECIES["eagle"]["head"]["eye"], r=.14)), wings=dict(_EAGLE_WINGS, root=(.22, .61, .09), bones=(.30, .40, .28), primary=.56, secondary=.36, pose=dict(dihedral=38, sweep=22, elbow=34, wrist=26)), foot_override=dict(fore="talon"), talon_r=.02,
    part_cover=dict(head=dict(cover="feather", col="feather", feather_px=9.0), neck=dict(cover="feather", col="feather", feather_px=11.0), leg_fl=dict(cover="scale", col="feather", scale_mult=.55), leg_fr=dict(cover="scale", col="feather", scale_mult=.55)), mane=None, seams_declared=[("neck", "head"), ("trunk", "neck"), ("trunk", "wings"), ("fore", "talon")])
_g["fore"] = dict(_g["fore"], r=_T((.07, .1, .09), (.055, .07, .065), (.034, .038, .036), (.03, .03, .03), (.03, .015, .012)))
SPECIES["griffin"] = _g

_d = __import__("copy").deepcopy(SPECIES["lizard"])
_d.update(name="drake", tail=dict(kind="taper", base=(-.46, .34), ang=190, len=.95, r0=.06, r1=.028, r2=.006, curl=-14), spines=dict(n=20, h=.05, u=(.1, .96), col="mark"), head=dict(_d["head"], len=.30, ang=-10, ear=dict(s=.2, lat=.14, up=.17, len=.6, w=.06, rot=-14, inner=.0, shape="tri"), eye=dict(s=.45, lat=.25, up=.12, r=.075, forward=20, kind="gold")), marks=[dict(part="trunk", kind="belly", col="#d9b98a", u=[0, 1], width=60), dict(part="tail", kind="belly", col="#d9b98a", u=[0, 1], width=60), dict(part="neck", kind="belly", col="#d9b98a", u=[0, 1], width=60)],
    wings=dict(root=(.22, .47, .08), kind="membrane", bones=(.18, .24, .62), dihedral=36, sweep=8, elbow=44, wrist=46, arm_r=.024, fingers=((10, 1.0), (32, 1.0), (54, .92), (80, .7))), col=dict(_d["col"], base="#7b3a2c", light="#c97f58", shadow="#2c1a22", belly="#d9b98a", mark="#41201d", eye="#e8b23a", wing="#a65237", wing2="#8a4632", hoof="#231a18", hair="#41201d"))
_d["trunk"] = _T((-.46, .38, .06, .06, .07), (-.36, .40, .11, .11, .12), (-.2, .41, .13, .13, .15), (0, .42, .14, .14, .17), (.20, .43, .15, .15, .19), (.33, .43, .13, .14, .17), (.42, .42, .09, .10, .11))
_d["fore"] = dict(pts=_T((.32, .38, .10), (.22, .25, .17), (.33, .10, .19), (.37, .03, .20), (.44, 0, .22)), r=_T((.075, .09, .08), (.05, .06, .055), (.036, .04, .04), (.032, .03, .03), (.032, .014, .012)))
_d["hind"] = dict(pts=_T((-.34, .38, .12), (-.20, .25, .20), (-.40, .13, .19), (-.37, .03, .20), (-.28, 0, .22)), r=_T((.1, .13, .11), (.06, .08, .075), (.04, .045, .045), (.034, .03, .03), (.034, .015, .012)))
_d["neck"] = _T((.34, .46, .085, .13, .14), (.44, .57, .07, .10, .105), (.54, .68, .06, .08, .085), (.62, .75, .055, .07, .075))
SPECIES["drake"] = _d


def apply_graft(T, G):
    """replaces a head, tail, wings or foot of a species with another's, on the same skeleton, and returns the seam report the check reads"""
    import copy as _c
    info = {"grafts": dict(G)}
    if G.get("head"):
        src = SPECIES[G["head"]]; old_len = float(T["head"]["len"]); T["head"] = _c.deepcopy(src["head"]); T["head"]["len"] = old_len * float(G.get("head_scale", 1.0)); T.setdefault("col", {}).update({k: v for k, v in src["col"].items() if k in ("beak", "beak2", "eye") or k not in T["col"]})
    if G.get("tail"):
        src = SPECIES[G["tail"]]; t = _c.deepcopy(src["tail"]); t["base"] = T["tail"]["base"] if T.get("tail") else t["base"]; T["tail"] = t; T["tail_cover"] = src["cover"]
    if G.get("wings"):
        src = SPECIES[G["wings"]]; w = _c.deepcopy(src["wings"]); w["root"] = G.get("wing_root", (T["fore"]["pts"][0][0] - .1, T["trunk"][6][1] + T["trunk"][6][3] * .85, T["trunk"][6][2] * .5)); T["wings"] = w; T["col"].update({k: src["col"][k] for k in ("wing", "wing2", "covert") if k in src["col"]})
    if G.get("fore"): T.setdefault("foot_override", {})["fore"] = G["fore"]
    if G.get("cover"): T.setdefault("part_cover", {}).update(G["cover"])
    return info


def seams(T):
    """graft seam ratios (child radius / socket radius) at the joints a combination changes: too large a ratio means a part is stuck on rather than grown from its socket"""
    out = []
    if T.get("plan") != "quadruped": return out
    n_end = T["neck"][-1]; hb = T["head"]["st"][0]; hl = T["head"]["len"]; out.append(dict(joint="neck-head", parent=round(float(max(n_end[3], n_end[4])), 4), child=round(float(max(hb[2], hb[3]) * hl), 4)))
    n0 = T["neck"][0]; t_top = max(T["trunk"], key=lambda s: s[0] < .4 and s[3] + s[4]); out.append(dict(joint="trunk-neck", parent=round(float(T["trunk"][6][3]), 4), child=round(float(max(n0[3], n0[4])), 4)))
    if T.get("wings"): out.append(dict(joint="trunk-wing", parent=round(float(T["trunk"][6][2]), 4), child=round(float(T["wings"].get("arm_r", .04)) * 1.4, 4)))
    return out
