"""perspective: the shared spatial foundation (spec sections 22-23). Pure geometry, no document state.

World coordinates are metres: X right, Y up, Z away from the viewer, so a default camera sits at negative Z looking +Z.
Canvas coordinates are drawing units with y down, as everywhere else in easel. A Camera turns world points into canvas points;
solids are built once in the world, so a changed camera reprojects every mark without any manual work.

  Camera(spec, W, H)    eye/height, yaw, pitch, roll, fov, projection (rectilinear | curvilinear | fisheye | orthographic),
                        horizon_frac (0 top, 1 bottom), shift. vp(direction), vps_of(rotation), horizon_y(), ray_to_plane().
  Part, Face            a named solid: faces with outward normals, one or more convex hulls used for occlusion ordering.
  box, cylinder, lathe, prism, stairs, ramp, wall_with_openings, disc     primitives (all return Parts in local coordinates).
  render_part           visible faces -> [(geom, hex, opacity)] plus outline, with face patterns and wear in face coordinates.
  sort_parts            back-to-front order from separating planes (a topological sort, not a mean-depth guess).
  diagonal_divide       Fowler's repeated-diagonal construction in the picture plane (EQUAL_SPACING, DVP_GRID).

Sources: `_research/How-to-draw-books/DATA/layout/layout_rules.json` (Fowler; rule ids quoted where used) and
`TEMPLATES/costumes_props_effects_scenes.md` S1-S2. Numbers are cited at their point of use; anything without a book
source says `estimated`.
"""
import math, zlib
import numpy as np
from shapely.geometry import LineString, MultiPolygon, Polygon
from shapely.ops import unary_union

NEAR = 0.05          # estimated: metres; clip plane just in front of the lens
CURVE_SEGS = 14      # estimated: world subdivisions per edge in curved projections (reads as smooth at 1600 px)
TOLERANCE = 1e-9


def unit(v):
    v = np.asarray(v, float); n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def rot_y(deg):
    a = math.radians(deg); c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], float)


def rot_x(deg):
    a = math.radians(deg); c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], float)


def rot_z(deg):
    a = math.radians(deg); c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], float)


def rotation(yaw=0.0, pitch=0.0, roll=0.0):
    return rot_y(yaw) @ rot_x(pitch) @ rot_z(roll)


def rotate_about(pts, a, axis, deg):
    """rotate Nx3 pts about the world axis through a (Rodrigues); the door and lid hinge"""
    pts = np.asarray(pts, float); a = np.asarray(a, float); k = unit(axis); t = math.radians(deg)
    p = pts - a; c, s = math.cos(t), math.sin(t)
    return a + p * c + np.cross(k, p) * s + k * (p @ k)[:, None] * (1 - c) if p.ndim == 2 else None


# ===================================================================== camera
class Camera:
    def __init__(self, spec, W, H):
        s = dict(spec); self.spec = s; self.W, self.H = float(W), float(H)
        self.projection = s.get("projection", "rectilinear")
        if self.projection not in ("rectilinear", "curvilinear", "fisheye", "orthographic"):
            raise ValueError(f"unknown projection '{self.projection}'")
        h = float(s.get("height", 1.6))
        e = list(s.get("eye", [0.0, h, -6.0]))
        if "height" in s: e[1] = h
        self.eye = np.asarray(e, float); self.height = float(self.eye[1])
        self.yaw, self.pitch, self.roll = float(s.get("yaw", 0)), float(s.get("pitch", 0)), float(s.get("roll", 0))
        self.fov = float(s.get("fov", 50.0))
        if s.get("look_at") is not None:                                 # aim at a world point; the optical axis stays at the frame centre, so verticals converge if it tilts
            d = unit(np.asarray(s["look_at"], float) - self.eye)
            self.yaw = math.degrees(math.atan2(d[0], d[2])); self.pitch = math.degrees(math.asin(np.clip(d[1], -1, 1)))
            s.setdefault("horizon_frac", 0.5)
        r = rot_y(self.yaw) @ rot_x(-self.pitch) @ rot_z(self.roll)
        self.R = np.array([r[:, 0], r[:, 1], r[:, 2]], float)   # rows: right, up, forward (X right, Y up, Z away)
        half = math.radians(self.fov) / 2
        if self.projection == "rectilinear": self.f = (self.W / 2) / math.tan(half)
        elif self.projection == "curvilinear": self.f = (self.W / 2) / (2 * math.tan(half / 2))     # stereographic: r = 2f tan(theta/2)
        elif self.projection == "fisheye": self.f = (self.W / 2) / half                             # equidistant: r = f theta
        else: self.f = float(s.get("ortho_scale", self.W / 12.0))
        shift = s.get("shift", [0.0, 0.0])
        self.cx = self.W * (0.5 + float(shift[0]))
        hf = float(s.get("horizon_frac", 0.59)); self.horizon_frac0 = hf
        tilt = 0.0 if self.projection == "orthographic" else self.f * math.tan(math.radians(self.pitch))
        self.cy = hf * self.H - tilt if s.get("horizon_locked") else hf * self.H   # locked: tilting converges verticals but the horizon stays put
        self.cy += float(shift[1]) * self.H
        self.near = float(s.get("near", NEAR))

    # ----- forward
    def to_cam(self, P):
        P = np.atleast_2d(np.asarray(P, float))
        return (P - self.eye) @ self.R.T

    def image(self, C):
        """camera-space Nx3 (z > 0 unless orthographic or curved) -> Nx2 canvas"""
        C = np.atleast_2d(C); x, y, z = C[:, 0], C[:, 1], C[:, 2]
        if self.projection == "rectilinear":
            zz = np.maximum(z, 1e-9); return np.column_stack([self.cx + self.f * x / zz, self.cy - self.f * y / zz])
        if self.projection == "orthographic":
            return np.column_stack([self.cx + self.f * x, self.cy - self.f * y])
        rho = np.hypot(x, y); theta = np.arctan2(rho, z); phi = np.arctan2(y, x)
        r = 2 * self.f * np.tan(np.minimum(theta, 3.05) / 2) if self.projection == "curvilinear" else self.f * theta
        return np.column_stack([self.cx + r * np.cos(phi), self.cy - r * np.sin(phi)])

    def project(self, P):
        return self.image(self.to_cam(P))

    @property
    def straight(self): return self.projection in ("rectilinear", "orthographic")

    # ----- vanishing points and the horizon
    def vp(self, direction):
        """canvas point a world direction runs to, or None when it runs parallel to the image plane (at infinity)"""
        if self.projection == "orthographic": return None
        d = self.to_cam_dir(direction)[0]
        if self.straight and abs(d[2]) < 1e-4 * max(float(np.linalg.norm(d)), 1e-9): return None
        if d[2] < 0 and self.straight: d = -d
        if not self.straight and d[2] < 0: d = -d
        return tuple(float(v) for v in self.image(d[None])[0])

    def to_cam_dir(self, d):
        return np.atleast_2d(np.asarray(d, float)) @ self.R.T

    def axis_vps(self, R=None):
        """{'x': vp|None, 'y': ..., 'z': ...} of a (possibly rotated) object frame. Rotated objects have their own VPs on the same horizon (ROT local perspective)."""
        R = np.eye(3) if R is None else np.asarray(R, float)
        return {"xyz"[i]: self.vp(R[:, i]) for i in range(3)}

    def horizon_y(self):
        """y of the eye-level line for a level camera (HL_EYE_TIED: horizon and eye level are the same thing)"""
        if self.projection == "orthographic": return None
        return float(self.cy + self.f * math.tan(math.radians(self.pitch))) if self.projection == "rectilinear" else float(self.cy)

    def ray(self, sx, sy):
        """world (origin, direction) of a canvas point (rectilinear, curved and orthographic)"""
        dx, dy = (sx - self.cx) / self.f, -(sy - self.cy) / self.f
        if self.projection == "orthographic": return self.eye + self.R.T @ np.array([dx, dy, 0.0]), self.R[2].copy()
        if self.projection == "rectilinear": c = np.array([dx, dy, 1.0])
        else:
            r = math.hypot(dx, dy); phi = math.atan2(dy, dx)
            th = 2 * math.atan(r / 2) if self.projection == "curvilinear" else r
            c = np.array([math.sin(th) * math.cos(phi), math.sin(th) * math.sin(phi), math.cos(th)])
        return self.eye.copy(), unit(self.R.T @ c)

    def on_plane(self, sx, sy, y0=0.0):
        """the point on the plane Y = y0 under a canvas point, or None if the ray misses it (above the horizon)"""
        o, d = self.ray(sx, sy)
        if abs(d[1]) < 1e-9: return None
        t = (y0 - o[1]) / d[1]
        return o + d * t if t > 0 else None

    def scale_at(self, P):
        """canvas units per metre at world point P: height of a 1 m vertical stick there"""
        P = np.asarray(P, float); a = self.project(P)[0]; b = self.project(P + np.array([0, 1.0, 0]))[0]
        return float(np.hypot(*(b - a)))

    # ----- clipped projection
    def clip(self, verts):
        """Sutherland-Hodgman against the near plane in camera space"""
        C = self.to_cam(verts)
        if self.projection == "orthographic": return C
        z0 = self.near; out = []; n = len(C)
        for i in range(n):
            a, b = C[i], C[(i + 1) % n]
            ina, inb = a[2] >= z0, b[2] >= z0
            if ina: out.append(a)
            if ina != inb:
                t = (z0 - a[2]) / (b[2] - a[2]); out.append(a + (b - a) * t)
        return np.array(out, float) if len(out) >= 3 else None

    def _dense(self, C, closed=True, segs=None):
        if self.straight: return C
        segs = segs or CURVE_SEGS; pts = []
        n = len(C); m = n if closed else n - 1
        for i in range(m):
            a, b = C[i], C[(i + 1) % n]
            pts += [a + (b - a) * t for t in np.linspace(0, 1, segs, endpoint=False)]
        if not closed: pts.append(C[-1])
        return np.array(pts)

    def project_ring(self, verts):
        """world polygon -> canvas polygon (Nx2), clipped, curved edges subdivided; None when entirely behind the camera"""
        C = self.clip(verts)
        if C is None: return None
        return self.image(self._dense(C))

    def project_segment(self, a, b, segs=None):
        """world segment -> canvas polyline (Nx2), clipped; None when behind the camera"""
        C = self.to_cam(np.array([a, b], float))
        if self.projection != "orthographic":
            z0 = self.near; pa, pb = C
            if pa[2] < z0 and pb[2] < z0: return None
            if pa[2] < z0: pa = pa + (pb - pa) * (z0 - pa[2]) / (pb[2] - pa[2])
            if pb[2] < z0: pb = pb + (pa - pb) * (z0 - pb[2]) / (pa[2] - pb[2])
            C = np.array([pa, pb])
        return self.image(self._dense(C, closed=False, segs=segs))


# ===================================================================== solids
class Face:
    __slots__ = ("verts", "normal", "group", "material", "holes", "pattern", "name", "double", "O", "U", "V", "ue", "ve")

    def __init__(self, verts, normal, group=None, material=None, holes=(), pattern=None, name=None, double=False):
        self.verts = np.asarray(verts, float); self.normal = unit(normal); self.group = group; self.material = material
        self.holes = [np.asarray(h, float) for h in holes]; self.pattern = pattern; self.name = name; self.double = double
        self._frame()

    def _frame(self):
        """a face-local metre frame so patterns and wear live on the face, not on the screen"""
        v = self.verts; O = v[0]; U = None
        for i in range(1, len(v)):
            e = v[i] - O
            if np.linalg.norm(e) > 1e-6: U = unit(e); break
        U = U if U is not None else np.array([1.0, 0, 0])
        V = unit(np.cross(self.normal, U))
        up = np.array([0, 1.0, 0])
        if abs(V @ up) > 1e-3 and V @ up < 0: V = -V                  # V reads upward on vertical faces
        elif abs(V @ up) <= 1e-3 and abs(U @ up) > 1e-3: U, V = V, U if U @ up > 0 else -U
        P = v - O; u = P @ U; w = P @ V
        self.O, self.U, self.V, self.ue, self.ve = O, U, V, (float(u.min()), float(u.max())), (float(w.min()), float(w.max()))

    def at(self, u, v):
        return self.O + self.U * u + self.V * v

    def centroid(self):
        return self.verts.mean(axis=0)

    def transform(self, R, t):
        self.verts = self.verts @ R.T + t; self.normal = unit(R @ self.normal)
        self.holes = [h @ R.T + t for h in self.holes]; self._frame()


class Part:
    """one named, individually editable solid. hulls are convex boxes (centre, 3x3 columns, half extents) used for ordering."""
    def __init__(self, pid, faces, material="wood", hulls=None, detail=0, support=None, joins=None, group=None):
        self.id = pid; self.faces = faces; self.material = material; self.detail = detail; self.joins = joins or []
        self.support = support or {}                                         # name -> local polygon (Nx3) of a top surface
        self.group = group
        self.hulls = hulls if hulls is not None else [hull_of(faces)]

    def transform(self, R, t):
        R = np.asarray(R, float); t = np.asarray(t, float)
        for f in self.faces: f.transform(R, t)
        self.hulls = [(R @ c + t, R @ ax, h) for c, ax, h in self.hulls]
        self.support = {k: v @ R.T + t for k, v in self.support.items()}
        return self


def hull_of(faces):
    P = np.vstack([f.verts for f in faces]); lo, hi = P.min(0), P.max(0)
    return ((lo + hi) / 2, np.eye(3), np.maximum((hi - lo) / 2, 1e-3))


def hull_planes(h):
    c, ax, hx = h; out = []
    for i in range(3):
        for s in (1, -1):
            n = ax[:, i] * s; out.append((n, float(n @ (c + n * hx[i]))))
    return out


def hull_corners(h):
    c, ax, hx = h
    return np.array([c + ax[:, 0] * a * hx[0] + ax[:, 1] * b * hx[1] + ax[:, 2] * d * hx[2] for a in (-1, 1) for b in (-1, 1) for d in (-1, 1)])


def box(pid, w, h, d, material="wood", at=(0, 0, 0), detail=0, group=None, patterns=None, names=None):
    """centred on x and z, standing on y=at[1]. patterns: {face name: pattern} (front -z, back +z, left -x, right +x, top, bottom)"""
    x, y, z = at; hw, hd = w / 2, d / 2; p = patterns or {}
    V = np.array([[x - hw, y, z - hd], [x + hw, y, z - hd], [x + hw, y + h, z - hd], [x - hw, y + h, z - hd],
                  [x - hw, y, z + hd], [x + hw, y, z + hd], [x + hw, y + h, z + hd], [x - hw, y + h, z + hd]], float)
    fs = [("front", [0, 1, 2, 3], (0, 0, -1)), ("back", [5, 4, 7, 6], (0, 0, 1)), ("left", [4, 0, 3, 7], (-1, 0, 0)),
          ("right", [1, 5, 6, 2], (1, 0, 0)), ("top", [3, 2, 6, 7], (0, 1, 0)), ("bottom", [4, 5, 1, 0], (0, -1, 0))]
    faces = [Face(V[i], n, material=material, name=nm, pattern=p.get(nm), group=None) for nm, i, n in fs]
    hull = (np.array([x, y + h / 2, z], float), np.eye(3), np.maximum(np.array([hw, h / 2, hd], float), 1e-3))
    return Part(pid, faces, material, hulls=[hull], detail=detail, group=group,
                support={"top": V[[3, 2, 6, 7]].copy()})


def disc(pid, r, n=48, y=0.0, material="wood", normal=(0, 1, 0), detail=0):
    """a flat circle in world space; projects to a true perspective ellipse (the accuracy the ellipse checks measure against)"""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False); V = np.column_stack([np.cos(a) * r, np.full(n, y), np.sin(a) * r])
    return Part(pid, [Face(V, normal, material=material, name="disc", double=True)], material, detail=detail)


def ring_quad(r0, r1, y0, y1, a0, a1):
    c0, s0, c1, s1 = math.cos(a0), math.sin(a0), math.cos(a1), math.sin(a1)
    return np.array([[r0 * c0, y0, r0 * s0], [r0 * c1, y0, r0 * s1], [r1 * c1, y1, r1 * s1], [r1 * c0, y1, r1 * s0]], float)


def cylinder(pid, r, h, material="wood", n=32, r2=None, at=(0, 0, 0), caps=True, detail=0, group=None):
    """a solid (or tapered) cylinder, axis Y, standing on at[1]"""
    x, y, z = at; r2 = r if r2 is None else r2; faces = []
    for i in range(n):
        a0, a1 = 2 * math.pi * i / n, 2 * math.pi * (i + 1) / n; am = (a0 + a1) / 2
        q = ring_quad(r, r2, 0, h, a0, a1) + np.array([x, y, z])
        slope = (r - r2) / max(h, 1e-6)
        faces.append(Face(q, unit([math.cos(am), slope, math.sin(am)]), group="side", material=material, name="side"))
    if caps:
        A = np.linspace(0, 2 * math.pi, n, endpoint=False)
        top = np.column_stack([x + np.cos(A) * r2, np.full(n, y + h), z + np.sin(A) * r2]); bot = np.column_stack([x + np.cos(A) * r, np.full(n, y), z + np.sin(A) * r])
        faces += [Face(top, (0, 1, 0), material=material, name="top"), Face(bot, (0, -1, 0), material=material, name="bottom")]
    rr = max(r, r2)
    hull = (np.array([x, y + h / 2, z], float), np.eye(3), np.array([rr, h / 2, rr], float))
    return Part(pid, faces, material, hulls=[hull], detail=detail, group=group, support={"top": np.column_stack([x + np.cos(np.linspace(0, 6.283, 16)[:-1]) * r2, np.full(15, y + h), z + np.sin(np.linspace(0, 6.283, 16)[:-1]) * r2])})


def lathe(pid, profile, material="clay", n=40, hollow=None, at=(0, 0, 0), detail=0, through=False):
    """surface of revolution from a profile [(radius, y)...] listed bottom to top. hollow = wall thickness: adds the inner surface,
    the inner floor and a flat rim, so the far inside wall shows through the mouth (visible inside surfaces, material thickness)."""
    x, y, z = at; o = np.array([x, y, z]); pf = [tuple(map(float, p)) for p in profile]; faces = []
    for j in range(len(pf) - 1):
        (r0, y0), (r1, y1) = pf[j], pf[j + 1]
        sl = (r0 - r1) / max(abs(y1 - y0), 1e-6) if y1 != y0 else 0
        for i in range(n):
            a0, a1 = 2 * math.pi * i / n, 2 * math.pi * (i + 1) / n; am = (a0 + a1) / 2
            faces.append(Face(ring_quad(r0, r1, y0, y1, a0, a1) + o, unit([math.cos(am), sl, math.sin(am)]), group="outer", material=material, name="outer"))
    (rb, yb) = pf[0]; (rt, yt) = pf[-1]
    A = np.linspace(0, 2 * math.pi, n, endpoint=False); ca, sa = np.cos(A), np.sin(A)
    if rb > 1e-6 and not through: faces.append(Face(np.column_stack([ca * rb, np.full(n, yb), sa * rb]) + o, (0, -1, 0), material=material, name="bottom"))
    if hollow:
        t = float(hollow); ri = max(rt - t, rt * 0.2)
        yi = yb if through else yb + t; ys_ = [p[1] for p in pf]; rs_ = [p[0] for p in pf]
        inner = [(max(float(np.interp(yi, ys_, rs_)) - t, 0.01), yi)] + [(max(p[0] - t, 0.01), p[1]) for p in pf if p[1] > yi + 1e-6]
        for j in range(len(inner) - 1):
            (r0, y0), (r1, y1) = inner[j], inner[j + 1]
            for i in range(n):
                a0, a1 = 2 * math.pi * i / n, 2 * math.pi * (i + 1) / n; am = (a0 + a1) / 2
                faces.append(Face(ring_quad(r0, r1, y0, y1, a0, a1) + o, unit([-math.cos(am), 0.05, -math.sin(am)]), group="inner", material=material, name="inner"))
        rm = inner[0][0]
        if through:   # an open ring (a wheel rim): the far end is an annulus too and there is no floor
            faces.append(Face(np.column_stack([ca * rb, np.full(n, yb), sa * rb]) + o, (0, -1, 0), material=material, name="rim_b", holes=[np.column_stack([ca * rm, np.full(n, yb), sa * rm]) + o]))
        else: faces.append(Face(np.column_stack([ca * rm, np.full(n, inner[0][1]), sa * rm]) + o, (0, 1, 0), material=material, name="inner_floor"))
        faces.append(Face(np.column_stack([ca * rt, np.full(n, yt), sa * rt]) + o, (0, 1, 0), material=material, name="rim",
                          holes=[np.column_stack([ca * ri, np.full(n, yt), sa * ri]) + o]))
    elif rt > 1e-6:
        faces.append(Face(np.column_stack([ca * rt, np.full(n, yt), sa * rt]) + o, (0, 1, 0), material=material, name="top"))
    rr = max(p[0] for p in pf); ys = [p[1] for p in pf]; y0, y1 = min(ys), max(ys)
    hull = (np.array([x, y + (y0 + y1) / 2, z], float), np.eye(3), np.array([rr, max((y1 - y0) / 2, 1e-3), rr], float))
    sp = {"top": np.column_stack([ca[::3] * rt, np.full(len(ca[::3]), yt), sa[::3] * rt]) + o} if not hollow and rt > 1e-6 else {}
    return Part(pid, faces, material, hulls=[hull], detail=detail, support=sp)


def prism(pid, profile, depth, material="wood", at=(0, 0, 0), detail=0, group=None, end_pattern=None, side_patterns=None, name_sides=None):
    """extrude a 2D profile [(x, y)...] (any order) along Z by depth, centred on z; arches, gables and car bodies.
    The profile may be concave. Side patterns are given by edge index."""
    x0, y0, z0 = at; P = np.array(profile, float)
    area = float(np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])) / 2
    if area < 0: P = P[::-1]
    n = len(P); hd = depth / 2; faces = []
    front = np.column_stack([P[:, 0] + x0, P[:, 1] + y0, np.full(n, z0 - hd)]); back = np.column_stack([P[:, 0] + x0, P[:, 1] + y0, np.full(n, z0 + hd)])
    faces += [Face(front, (0, 0, -1), material=material, name="front", pattern=end_pattern), Face(back, (0, 0, 1), material=material, name="back", pattern=end_pattern)]
    for i in range(n):
        j = (i + 1) % n; e = P[j] - P[i]; nrm = unit([e[1], -e[0], 0])    # outward for a CCW profile in XY
        faces.append(Face(np.array([front[i], front[j], back[j], back[i]]), nrm, material=material,
                          name=(name_sides or {}).get(i, "side"), pattern=(side_patterns or {}).get(i)))
    lo, hi = P.min(0), P.max(0)
    hull = (np.array([x0 + (lo[0] + hi[0]) / 2, y0 + (lo[1] + hi[1]) / 2, z0], float), np.eye(3), np.array([(hi[0] - lo[0]) / 2, (hi[1] - lo[1]) / 2, hd], float))
    return Part(pid, faces, material, hulls=[hull], detail=detail, group=group)


def ramp(pid, w, d, h, material="stone", at=(0, 0, 0), detail=0, pattern=None):
    """a wedge rising toward +Z by h over depth d (an inclined plane): its slope direction has a VP directly above the Z VP (INCLINE_THIRD_VP)"""
    x, y, z = at; hw = w / 2; hd = d / 2
    V = np.array([[x - hw, y, z - hd], [x + hw, y, z - hd], [x + hw, y, z + hd], [x - hw, y, z + hd], [x + hw, y + h, z + hd], [x - hw, y + h, z + hd]], float)
    n = unit([0, d, -h])
    faces = [Face(V[[0, 1, 4, 5]], n, material=material, name="slope", pattern=pattern), Face(V[[1, 2, 4]], (1, 0, 0), material=material, name="right"),
             Face(V[[3, 0, 5]], (-1, 0, 0), material=material, name="left"), Face(V[[2, 3, 5, 4]], (0, 0, 1), material=material, name="back"),
             Face(V[[3, 2, 1, 0]], (0, -1, 0), material=material, name="bottom")]
    hull = (np.array([x, y + h / 2, z], float), np.eye(3), np.array([hw, h / 2, hd], float))
    return Part(pid, faces, material, hulls=[hull], detail=detail, support={"slope": V[[0, 1, 4, 5]].copy()})


def stairs(pid, w, rise, run, n, material="wood", at=(0, 0, 0), nosing=0.02, tread_t=None, detail=0, group=None):
    """a run of n steps climbing toward +Z, each a real box with a tread nosing; every top is a support plane"""
    x, y, z = at; parts = []
    t = tread_t or rise * 0.25
    for i in range(n):
        h = rise * (i + 1); d = run
        p = box(f"{pid}.step{i}", w, h, d, material, at=(x, y, z + (i + 0.5) * run), detail=detail, group=group)
        p.support = {"tread": p.support["top"]}; p.faces[4].name = "tread"; p.faces[0].name = "riser"
        parts.append(p)
        lip = box(f"{pid}.nose{i}", w + 0.01, t, nosing * 2, material, at=(x, y + h - t, z + i * run - nosing + 0.002), detail=max(detail, 1), group=group)
        parts.append(lip)
    return parts


def arch_profile(w, h, spring=None, segs=16, thickness=None):
    """outline of a round-headed opening (x centred, y from 0); with thickness, the ring around it (an arch band)"""
    r = w / 2; sp = h - r if spring is None else spring
    pts = [(-r, 0.0), (r, 0.0), (r, sp)] + [(r * math.cos(a), sp + r * math.sin(a)) for a in np.linspace(0, math.pi, segs + 1)[1:-1]] + [(-r, sp)]
    if thickness is None: return pts
    R = r + thickness
    outer = [(R, 0.0), (R, sp)] + [(R * math.cos(a), sp + R * math.sin(a)) for a in np.linspace(0, math.pi, segs + 1)[1:-1]] + [(-R, sp), (-R, 0.0)]
    inner = [(-r, 0.0), (-r, sp)] + [(r * math.cos(a), sp + r * math.sin(a)) for a in np.linspace(math.pi, 0, segs + 1)[1:-1]] + [(r, sp), (r, 0.0)]
    return outer + inner


def wall_with_openings(pid, length, h, thick, openings, material="plaster", at=(0, 0, 0), pattern=None, side="front"):
    """a wall along X centred on at, one face at z = at.z - thick/2 ('front'), openings cut through it as real holes.
    openings: [{"x": centre along the wall from its left end, "w", "h", "sill", "shape": "rect|arch", "id"}]. The inside surfaces of every opening
    are drawn as reveals (material thickness at the jamb), and the hulls are the wall pieces around the openings so a door in its opening sorts correctly."""
    x0, y0, z0 = at; hd = thick / 2; zf, zb = z0 - hd, z0 + hd; lx = x0 - length / 2; rx = x0 + length / 2
    F = np.array([[lx, y0, zf], [rx, y0, zf], [rx, y0 + h, zf], [lx, y0 + h, zf]]); B = F.copy(); B[:, 2] = zb
    holes_f, holes_b, faces, hulls = [], [], [], []
    ops_sorted = sorted(openings, key=lambda q: q["x"]); prev_x = lx
    for o in ops_sorted:
        cx = x0 - length / 2 + float(o["x"]); hw = float(o["w"]) / 2; sill = float(o.get("sill", 0.0)); ht = float(o["h"]); xl = cx - hw; xr = cx + hw
        if o.get("shape") == "arch":
            pts = [(cx + a, y0 + sill + b) for a, b in arch_profile(hw * 2, ht)]
        else:
            pts = [(xl, y0 + sill), (xr, y0 + sill), (xr, y0 + sill + ht), (xl, y0 + sill + ht)]
        rf = np.array([[px, py, zf] for px, py in pts], float); rb = np.array([[px, py, zb] for px, py in pts], float)
        holes_f.append(rf); holes_b.append(rb)
        for j in range(len(pts)):
            k = (j + 1) % len(pts)
            a, b = np.asarray(pts[j]), np.asarray(pts[k]); e = b - a
            n2 = unit([e[1], -e[0], 0])              # normal points INTO the hole, toward the viewer through it
            n2 = -n2 if n2 @ np.array([cx - (a[0] + b[0]) / 2, y0 + sill + ht * 0.55 - (a[1] + b[1]) / 2, 0]) < 0 else n2
            faces.append(Face(np.array([rf[j], rf[k], rb[k], rb[j]]), n2, material=material, name="reveal"))
        # the convex wall pieces around this opening (for ordering only)
        if xl > prev_x: hulls.append(((np.array([(prev_x + xl) / 2, y0 + h / 2, z0]), np.eye(3), np.array([(xl - prev_x) / 2, h / 2, hd]))))
        if sill > 0.01: hulls.append((np.array([cx, y0 + sill / 2, z0]), np.eye(3), np.array([hw, sill / 2, hd])))
        top = y0 + sill + ht;
        if top < y0 + h - 0.01: hulls.append((np.array([cx, (top + y0 + h) / 2, z0]), np.eye(3), np.array([hw, (y0 + h - top) / 2, hd])))
        prev_x = xr
    if prev_x < rx: hulls.append((np.array([(prev_x + rx) / 2, y0 + h / 2, z0]), np.eye(3), np.array([(rx - prev_x) / 2, h / 2, hd])))
    hat = pattern
    faces.insert(0, Face(F, (0, 0, -1), material=material, holes=holes_f, pattern=hat, name="front"))
    faces.insert(1, Face(B[[1, 0, 3, 2]], (0, 0, 1), material=material, holes=[r[::-1] for r in holes_b], pattern=hat, name="back"))
    faces.append(Face(np.array([F[1], B[1], B[2], F[2]]), (1, 0, 0), material=material, name="end_r")); faces.append(Face(np.array([B[0], F[0], F[3], B[3]]), (-1, 0, 0), material=material, name="end_l"))
    faces.append(Face(np.array([F[3], F[2], B[2], B[3]]), (0, 1, 0), material=material, name="top")); faces.append(Face(np.array([F[0], F[1], B[1], B[0]]), (0, -1, 0), material=material, name="bottom"))
    if not hulls: hulls.append((np.array([x0, y0 + h / 2, z0]), np.eye(3), np.array([length / 2, h / 2, hd])))
    return Part(pid, faces, material, hulls=hulls)


# ===================================================================== rendering a part
PALETTE_DEFAULT = {"wood": "#8a5a34", "plaster": "#c9b89a", "stone": "#8f8678", "clay": "#b0653f", "brass": "#c49a3c", "iron": "#3d3a3c", "glass": "#7fa5a5", "cloth": "#7a3a44",
                   "shingle": "#5a4a48", "brick": "#9a4f3c", "rust": "#7f4a2a", "paper": "#d9cfb6", "steel": "#9aa0a6", "ink": "#1d1520"}
SHADOW = np.array([0x2a, 0x20, 0x38], float); WARM = np.array([0xff, 0xf2, 0xd8], float)
TONES = {"light": (WARM, 0.18), "base": (None, 0.0), "shadow": (SHADOW, 0.34), "deep": (SHADOW, 0.56)}


def _hex(c):
    c = str(c).lstrip("#"); return np.array([int(c[i:i + 2], 16) for i in (0, 2, 4)], float)


def _unhex(a):
    return "#" + "".join(f"{int(np.clip(round(v), 0, 255)):02x}" for v in a)


def toned(hexcol, tone):
    t = TONES.get(tone, TONES["base"])
    return hexcol if t[0] is None else _unhex(_hex(hexcol) * (1 - t[1]) + t[0] * t[1])


def face_tone(n, light):
    d = float(np.dot(n, light))
    return "light" if d > 0.62 else "base" if d > 0.25 else "shadow" if d > -0.15 else "deep"


def seed_of(*key):
    return zlib.crc32("|".join(str(k) for k in key).encode()) & 0xffffffff


def _poly(ring, holes=()):
    if ring is None or len(ring) < 3: return None
    try: p = Polygon(ring)
    except Exception: return None
    p = p.buffer(0)
    for h in holes:
        if h is not None and len(h) >= 3:
            try: p = p.difference(Polygon(h).buffer(0))
            except Exception: pass
    return p if not p.is_empty else None


def _rings(g):
    if g is None or g.is_empty: return []
    if isinstance(g, Polygon): return [g.exterior] + list(g.interiors)
    if isinstance(g, MultiPolygon): return [r for p in g.geoms for r in _rings(p)]
    return [r for x in getattr(g, "geoms", []) for r in _rings(x)]


def line_shape(xy, w, hand=0.0, rng=None):
    """a stroked path as a polygon: even line weight with a small seeded hand wobble (architecture stays straight: `even` line family)"""
    xy = np.asarray(xy, float)
    if len(xy) < 2: return None
    if hand and rng is not None and float(np.hypot(*(xy[-1] - xy[0]))) > 6:
        n = max(3, int(np.hypot(*(xy[-1] - xy[0])) / 22)); t = np.linspace(0, 1, n)
        seg = np.interp(t, np.linspace(0, 1, len(xy)), xy[:, 0]), np.interp(t, np.linspace(0, 1, len(xy)), xy[:, 1])
        p = np.column_stack(seg)
        p[1:-1] += rng.normal(0, hand, (n - 2, 2))
        xy = p
    try: return LineString(xy).buffer(w / 2, cap_style=1, join_style=1)
    except Exception: return None


def pattern_lines(face, pat):
    """[(world a, world b, 'line')] and [(world polygon, 'fill')] of a pattern in the face's metre frame.
    planks | tiles | bricks | checker | shingles | courses. spacing in metres, so equal real spacing converges by itself."""
    kind = pat.get("kind", "planks"); s = float(pat.get("spacing", 0.2)); ue, ve = face.ue, face.ve
    if s <= 0: raise ValueError("pattern spacing must be positive")
    lines, fills = [], []; ax = (pat.get("axis", "u") == "u")
    if kind == "planks":
        vs = np.arange(ve[0] + s, ve[1], s) if ax else np.arange(ue[0] + s, ue[1], s)
        for v in vs: lines.append((face.at(ue[0], v), face.at(ue[1], v)) if ax else (face.at(v, ve[0]), face.at(v, ve[1])))
    elif kind in ("tiles", "checker"):
        us = np.arange(ue[0] + s, ue[1], s); vs = np.arange(ve[0] + s, ve[1], s)
        if kind == "tiles":
            for u in us: lines.append((face.at(u, ve[0]), face.at(u, ve[1])))
            for v in vs: lines.append((face.at(ue[0], v), face.at(ue[1], v)))
        else:
            for i, u in enumerate(np.arange(ue[0], ue[1], s)):
                for j, v in enumerate(np.arange(ve[0], ve[1], s)):
                    if (i + j) % 2 == 0:
                        u1, v1 = min(u + s, ue[1]), min(v + s, ve[1])
                        fills.append(np.array([face.at(u, v), face.at(u1, v), face.at(u1, v1), face.at(u, v1)]))
    elif kind in ("bricks", "shingles", "courses"):
        ch = float(pat.get("height", s * 0.45)); bw = float(pat.get("width", s))
        rng = np.random.default_rng(pat.get("seed", 7)); row = 0
        for v in np.arange(ve[0], ve[1], ch):
            lines.append((face.at(ue[0], v), face.at(ue[1], v)))
            off = (0.5 if row % 2 else 0.0) * bw
            if kind != "courses" and v + ch <= ve[1] + 1e-6:
                u = ue[0] + off
                while u < ue[1]:
                    if u > ue[0] + 1e-6: lines.append((face.at(u, v), face.at(u, min(v + ch, ve[1]))))
                    u += bw * (1.0 + float(rng.uniform(-0.1, 0.1)) if kind == "courses" else 1.0)
            row += 1
    else:
        raise ValueError(f"unknown pattern '{kind}'")
    return lines, fills


WEAR_RULES = {   # estimated (no measured wear statistics in any book): rule set for "wear where hands and weather reach"
    "wood": {"chips": 1.0, "scratches": 0.8, "stains": 0.3, "chip_tone": "light"},
    "plaster": {"chips": 0.4, "scratches": 0.2, "stains": 1.0, "chip_tone": "shadow"},
    "stone": {"chips": 1.0, "scratches": 0.3, "stains": 0.6, "chip_tone": "shadow"},
    "brick": {"chips": 0.7, "scratches": 0.1, "stains": 0.8, "chip_tone": "deep"},
    "iron": {"chips": 0.3, "scratches": 0.5, "stains": 1.0, "chip_tone": "light", "stain_col": "rust"},
    "steel": {"chips": 0.2, "scratches": 1.0, "stains": 0.2, "chip_tone": "light"},
    "brass": {"chips": 0.0, "scratches": 0.6, "stains": 0.4, "chip_tone": "light"},
}


def wear_marks(face, amount, key):
    """[(world polygon, tone)] on the face: edge chips sit on real face corners and along edges, scratches run with the long axis, stains
    start at the upper edge and run down (weathered surfaces). Everything is in face metres and seeded by the part id, so it holds still when the camera moves."""
    r = WEAR_RULES.get(face.material or "", WEAR_RULES["wood"]); rng = np.random.default_rng(seed_of(key, face.name, face.material))
    ue, ve = face.ue, face.ve; L = ue[1] - ue[0]; H = ve[1] - ve[0]; out = []
    if L < 0.02 or H < 0.02 or amount <= 0: return out
    area = L * H; k = amount * max(1.0, min(area * 4, 18.0))
    for _ in range(int(round(k * r["chips"] * 2.2))):                         # edge chips: on an edge, small triangles biting inward
        s = float(rng.uniform(0.012, 0.045)); e = rng.integers(4)
        if (L if e < 2 else H) <= 2 * s: continue
        t = float(rng.uniform(ue[0] + s, ue[1] - s)) if e < 2 else float(rng.uniform(ve[0] + s, ve[1] - s))
        d = s * float(rng.uniform(0.6, 1.2))
        tri = {0: ((t - s, ve[0]), (t + s, ve[0]), (t, ve[0] + d)), 1: ((t - s, ve[1]), (t + s, ve[1]), (t, ve[1] - d)),
               2: ((ue[0], t - s), (ue[0], t + s), (ue[0] + d, t)), 3: ((ue[1], t - s), (ue[1], t + s), (ue[1] - d, t))}[int(e)]
        out.append((np.array([face.at(*p) for p in tri]), r["chip_tone"]))
    for _ in range(int(round(k * r["scratches"] * 1.4))):                      # scratches: long, thin, with the face's long direction
        u = float(rng.uniform(ue[0], ue[1])); v = float(rng.uniform(ve[0], ve[1])); ln = float(rng.uniform(0.05, 0.22)) * max(L, H); w = float(rng.uniform(0.003, 0.008))
        a = float(rng.uniform(-0.25, 0.25)) + (0 if L > H else math.pi / 2); ux, vx = math.cos(a), math.sin(a)
        out.append((np.array([face.at(u, v), face.at(u + ux * ln, v + vx * ln), face.at(u + ux * ln + vx * w, v + vx * ln - ux * w), face.at(u + vx * w, v - ux * w)]), "deep"))
    if abs(face.V @ np.array([0, 1.0, 0])) < 0.5: return out                 # weather runs down vertical faces; floors and ceilings do not streak
    for _ in range(int(round(k * r["stains"]))):                               # stains: from the top edge downward, a soft wash that narrows
        u = float(rng.uniform(ue[0], ue[1])); w = float(rng.uniform(0.04, 0.14)); ln = float(rng.uniform(0.05, 0.2)) * H
        top = ve[1]; v = [(u - w, top), (u + w, top), (u + w * 0.7, top - ln * 0.55), (u + w * 0.15, top - ln), (u - w * 0.2, top - ln * 0.9), (u - w * 0.75, top - ln * 0.5)]
        out.append((np.array([face.at(*q) for q in v]), "stain"))
    return out


def render_part(part, cam, colour, light, weight=1.1, lod=0, hand=0.3, ink="#1d1520", wear=0.0, line_tone=None, tone_floor=None):
    """-> dict(pieces=[(geom, hex, opacity)], geom=visible union, silhouette). `colour(material) -> hex`; patterns and wear only at lod 0."""
    l = unit(light); vis = []
    eye = cam.eye
    for f in part.faces:
        if not f.double:
            c = f.centroid()
            view = (eye - c) if cam.projection != "orthographic" else -cam.R[2]
            if float(f.normal @ view) <= 0: continue
        ring = cam.project_ring(f.verts)
        if ring is None or len(ring) < 3: continue
        holes = [cam.project_ring(h) for h in f.holes]
        g = _poly(ring, holes)
        if g is None: continue
        zc = cam.to_cam(f.verts)[:, 2].mean()
        vis.append((f, g, float(zc)))
    if not vis: return None
    groups = {}
    for f, g, z in vis: groups.setdefault(f.group if f.group else f"__{id(f)}", []).append((f, g, z))
    prio = {"reveal": -1, "inner": 0, "inner_floor": 1, "rim": 2}      # a vessel's inside surfaces paint before its near outer wall
    order = sorted(groups.values(), key=lambda fs: (prio.get(fs[0][0].name, 3), -max(z for _, _, z in fs)))
    rng = np.random.default_rng(seed_of(part.id, cam.spec.get("name", "")))
    seq = []
    all_g = []
    for fs in order:
        gs = []; smooth = {}
        my = float(np.mean([f.normal[1] for f, _, _ in fs]))              # a smooth surface shades by direction around it, so the terminator runs clean along the form
        for f, g, z in fs:
            n_ = unit([f.normal[0], my, f.normal[2]]) if f.group else f.normal
            tone = face_tone(n_, l)
            if tone_floor == "shadow" and tone == "deep": tone = "shadow"
            col = toned(colour(f.material or part.material), tone); alpha = 0.42 if f.material == "glass" else 1.0
            gs.append(g)
            if f.group: smooth.setdefault((col, alpha), []).append(g)      # same-tone facets become one shape: no facet seams
            else: seq.append((g.buffer(0.15), col, alpha))
            if lod == 0 and f.pattern: _pattern(f, g, cam, seq, seq, f.pattern, colour, tone, rng)
            if lod == 0 and wear > 0:
                for w_, t_ in wear_marks(f, wear, part.id):
                    r_ = cam.project_ring(w_)
                    g2 = _poly(r_) if r_ is not None else None
                    if g2 is None: continue
                    g2 = g2.intersection(g)
                    if g2.is_empty: continue
                    stain = t_ == "stain"; c_ = colour(WEAR_RULES.get(f.material or "", {}).get("stain_col", f.material or part.material)) if stain else toned(colour(f.material or part.material), t_)
                    seq.append((g2, toned(c_, "shadow") if stain else c_, 0.22 if stain else 0.9))
        for (col, alpha), ps in smooth.items():
            seq.append((unary_union([q.buffer(0.15) for q in ps]), col, alpha))
        g_u = unary_union(gs) if len(gs) > 1 else gs[0]
        all_g.append(g_u)
        for r in _rings(g_u):
            s = line_shape(np.asarray(r.coords), weight * 0.55, hand * 0.6, rng)
            if s is not None and lod < 2: seq.append((s, ink, 1.0))
    sil = unary_union(all_g)
    outer = []
    for r in _rings(sil):
        s = line_shape(np.asarray(r.coords), weight, hand, rng)
        if s is not None: outer.append((s, ink, 1.0))
    return {"fills": seq, "lines": [], "outer": outer, "geom": sil}


def _pattern(f, g, cam, fills, lines, pat, colour, tone, rng):
    segs, polys = pattern_lines(f, pat)
    lc = pat.get("line"); w = float(pat.get("weight", 0.5)); op = float(pat.get("opacity", 0.85))
    col = toned(colour(lc) if lc else toned(colour(f.material), "shadow"), "base" if lc else "shadow")
    for poly in polys:
        r = cam.project_ring(poly); g2 = _poly(r) if r is not None else None
        if g2 is not None:
            g3 = g2.intersection(g)
            if not g3.is_empty: fills.append((g3, toned(colour(pat.get("alt", f.material)), tone if pat.get("alt") else "shadow"), 1.0))
    last = None
    for a, b in segs:
        p = cam.project_segment(a, b)
        if p is None or len(p) < 2: continue
        mid = p[len(p) // 2]
        if last is not None and float(np.hypot(*(mid - last))) < float(pat.get("min_gap", 2.2)): continue   # detail falls away toward the horizon instead of turning to mud
        s = line_shape(p, w, 0.15 if f.material in ("wood", "plaster", "stone") else 0.0, rng)
        if s is None: continue
        s = s.intersection(g)
        if not s.is_empty: lines.append((s, col, op))
        last = mid


# ===================================================================== ordering
def _in_front(A, B, eye):
    """+1 A is nearer, -1 B is nearer, 0 unknown: a hull plane of one with the other entirely on its outside separates them,
    and the eye's side of that plane says who is nearer."""
    Ca = [hull_corners(h) for h in A.hulls]; Cb = [hull_corners(h) for h in B.hulls]
    best = 0
    for ha, ca in zip(A.hulls, Ca):
        for hb, cb in zip(B.hulls, Cb):
            for n, d in hull_planes(ha):
                if np.all(cb @ n >= d - 1.5e-3):
                    out = float(eye @ n) >= d
                    r = -1 if out else 1
                    if r == -1: return -1
                    best = r
            for n, d in hull_planes(hb):
                if np.all(ca @ n >= d - 1.5e-3):
                    out = float(eye @ n) >= d
                    r = 1 if out else -1
                    if r == 1: return 1
                    best = r
    return best


def sort_parts(parts, cam, bboxes=None):
    """[Part or (key, Part)...] -> indices back to front. Kahn's topological sort over separating-plane order, ties broken far-first.
    A cycle is cut at the farthest remaining part: the drawing still finishes, and an interlocking arrangement is the honest limit of a painter's sort."""
    n = len(parts); eye = cam.eye
    depth = [max(float(np.linalg.norm(eye - h[0])) for h in p.hulls) for p in parts]
    before = {i: set() for i in range(n)}                                   # i -> those that must be painted before i
    for i in range(n):
        for j in range(i + 1, n):
            if bboxes and not _bb_overlap(bboxes[i], bboxes[j]): continue
            r = _in_front(parts[i], parts[j], eye)
            if r == 1: before[i].add(j)
            elif r == -1: before[j].add(i)
    out, placed = [], set()
    remain = sorted(range(n), key=lambda k: -depth[k])
    while remain:
        ready = next((k for k in remain if not (before[k] - placed)), remain[0])
        out.append(ready); placed.add(ready); remain.remove(ready)
    return out


def _bb_overlap(a, b):
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


# ===================================================================== measured construction in the picture plane
def diagonal_divide(near_a, near_b, far_b, vp, n):
    """Fowler's repeated-diagonal method (EQUAL_SPACING pdf 17-19, DVP_GRID pdf 59-62): given a first cell whose near edge is the vertical
    near_a-near_b and whose far edge passes through far_b (near_b -> far_b runs to vp), return the n cell-boundary x along the near_b -> vp line,
    each cell the same real length, using only picture-plane constructions."""
    a0, b0 = np.asarray(near_a, float), np.asarray(near_b, float); b1 = np.asarray(far_b, float); v = np.asarray(vp, float)
    def isect(p, d, q, e):
        M = np.array([d, -e]).T
        t = np.linalg.solve(M, q - p)
        return p + d * t[0]
    b = [b0, b1]; a = [a0, isect(a0, v - a0, b1, np.array([0.0, 1.0]))]
    for _ in range(n - 1):
        m = (a[-1] + b[-1]) / 2                                 # the midpoint of the current far vertical
        d = m - a[-2]; t = isect(b[-2], b[-1] - b[-2], a[-2], d)   # diagonal from the near top through the midpoint lands on the next foot
        foot = t; b.append(foot)
        a.append(isect(a[0], v - a[0], foot, np.array([0.0, 1.0])))
    return [tuple(float(c) for c in p) for p in b]


def _fit_convergence(segments):
    """least-squares common point of 2D segments: (point, rms px distance of each segment's line to it, each residual)"""
    A, b = [], []
    for s in segments:
        p = np.asarray(s[0], float); q = np.asarray(s[1], float); d = unit(q - p); n = np.array([-d[1], d[0]])
        A.append(n); b.append(n @ p)
    A = np.array(A); b = np.array(b)
    X = np.linalg.lstsq(A, b, rcond=None)[0]
    r = np.abs(A @ X - b)
    return X, float(np.sqrt(np.mean(r * r))), r.tolist()
