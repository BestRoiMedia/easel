"""garment: garments as structured objects defined from the body surface (Phase 8, SPEC sections 16 and 17).

The defect this module exists to remove: necklines, bodices and shadows drawn as independent polygons, so moving a dress edge moved nothing
else and bare torso appeared beyond the bodice. Here nothing is a free polygon. Every garment is a set of TUBES built from the rig's body lofts
(figure.rig_parts) plus ease, thickness, bridging and support; every panel, seam, dart, closure, hem, neckline, armhole, fold, pattern stitch and
shading region is a curve or region in a tube's (theta, u) surface coordinates. Pose changes and body changes reach all of them through the rig.

 surface coordinates  theta in degrees around the ring (+x = the character's left = 0, +z = front = 90, back centre at -90/270); u = 0..1 along the
                      tube. A torso tube's u runs crotch (0) to the base of the neck (1) on the rig's own 10 stations.
 body structure       Body: torso loft + rig masses as a polar radius field, chest masses moved by gravity, support and compression (chest_adjust).
 garment structure    Tube + region polygons: never shares geometry with the body items; the cloth radius is computed from the body radius only.
 fit                  fit presets give ease, axial slope (how fast cloth may return to the body) and cross-section bridging.

Sources (numbers cited at use): DATA/costumes garments.json, folds.json, turnarounds.json; TEMPLATES/costumes_props_effects_scenes.md (G1-G6, material table);
DATA/comics/anatomy.json and construction.json; DATA/manga_big/bodies.json; TEMPLATES/bodies.md. Values without a citation are marked estimated.
Adult rule: chest soft-tissue modelling, corsetry and open necklines apply to adult builds only; a child/chibi/mascot build has no chest form and is limited to crew coverage.
"""
import json, math, os, zlib
import numpy as np
import shapely
from shapely.geometry import LineString, MultiLineString, MultiPoint, Point, Polygon, box
from shapely.ops import linemerge, unary_union
import figure as FG
from core import BadOp

HERE = os.path.dirname(os.path.abspath(__file__))
EXT_RINGS = 5                  # extra rings above the neck base, .055 hu apart (about the height of the trapezius above the loft top, estimated)
N_TH = 72                      # 5 degree columns: fine enough that a neckline reads as a curve at 40 px/hu
TH0 = -90.0                    # back centre seam: the unrolled theta domain is [-90, 270]
FRONT = 90.0
NON_ADULT_BUILDS = {"child", "chibi", "mascot"}
ADULT_MIN_HEADS = 5.5          # estimated: DATA/manga_big bodies book_stated teen_adult is 6-7.5 heads; below 5.5 reads as child or chibi (older_child 5-6)


def _load():
    return json.load(open(os.path.join(HERE, "templates", "garments.json")))["data"]["construction"]


CONS = None
def cons():
    global CONS
    if CONS is None: CONS = _load()
    return CONS


def smooth01(t):
    t = np.clip(t, 0.0, 1.0); return t * t * (3 - 2 * t)


def is_adult(F):
    meta = F["meta"]; b = str(meta.get("build", ""))
    if b in NON_ADULT_BUILDS or "child" in b or "chibi" in b or "mascot" in b: return False
    if str(meta.get("style", "")) in ("child", "chibi", "mascot"): return False
    return float(meta.get("heads", 7.0)) >= ADULT_MIN_HEADS


# ===================================================================== spec resolution
def resolve_spec(op):
    """the op's keys merged over the type preset; everything numeric ends up in the spec, so the report shows what was used"""
    C = cons(); kind = op.get("type", "dress")
    if kind not in C["types"]: raise BadOp(f"unknown garment type '{kind}'", ", ".join(sorted(C["types"])))
    g = json.loads(json.dumps(C["types"][kind])); g["type"] = kind
    for k, v in op.items():
        if k in ("op", "figure", "layer", "id", "type", "fill", "shade", "line", "lining", "over"): continue
        if isinstance(v, dict) and isinstance(g.get(k), dict): g[k].update(v)
        else: g[k] = v
    mat = g.get("material", "cotton")
    if mat not in C["materials"]:                  # materials only the drapery cloth table knows (linen, stiff): same stiffness keys
        import drapery as DR
        extra = DR.extra_material(mat)
        if extra is None: raise BadOp(f"unknown material '{mat}'", ", ".join(sorted(C["materials"])))
        C["materials"][mat] = extra
    m = dict(C["materials"][mat]); fit = dict(C["fits"][g.get("fit", "fitted")])
    g["_mat"] = m; g["_fit"] = fit
    g["ease"] = float(g["ease"]) if g.get("ease") is not None else float(fit["ease"])
    g["thickness"] = float(g["thickness"]) if g.get("thickness") is not None else float(m["thick"]) * .05   # hu per thickness unit: thick 1.0 = one line weight per .1 (material table) = .05 hu at 40 px/hu (estimated)
    g["stiffness"] = float(g["stiffness"]) if g.get("stiffness") is not None else float(m["stiff"])
    g["stretch"] = float(g["stretch"]) if g.get("stretch") is not None else float(m.get("stretch", 0))
    return g


# ===================================================================== ring fields
def _ell_fit(M):
    """recover (centre, A 3x3 of axis columns) from an ellipsoid mesh made by figure._ellipsoid (rings pole to pole): A's columns are the rx, ry, rz axes in space"""
    M = np.asarray(M, float); n, m = M.shape[:2]
    la = np.linspace(-math.pi / 2, math.pi / 2, n); th = np.arange(m) / m * 2 * math.pi
    c = (M[0].mean(0) + M[-1].mean(0)) / 2
    B = []; Y = []
    for i in range(n):
        k = math.cos(la[i])
        for j in range(m):
            B.append((k * math.cos(th[j]), math.sin(la[i]), k * math.sin(th[j]))); Y.append(M[i, j] - c)
    A, *_ = np.linalg.lstsq(np.asarray(B), np.asarray(Y), rcond=None)
    return c, A.T          # columns = rx, ry, rz axes


def _ray_ell(o, d, c, A):
    """largest t>0 of o + t*d (d: (n,3) unit vectors) on the ellipsoid; 0 where the ray misses"""
    Ai = np.linalg.inv(A); p = Ai @ (np.asarray(o, float) - c); q = (Ai @ d.T).T
    a = (q * q).sum(1); b = 2 * (q @ p); cc = p @ p - 1
    disc = b * b - 4 * a * cc
    out = np.zeros(len(d)); ok = disc > 0
    out[ok] = (-b[ok] + np.sqrt(disc[ok])) / (2 * a[ok])
    out[out < 0] = 0
    return out


def _polar_ring(pts, c, xax, zax, ths):
    """radius at the angles `ths` of a closed ring of 3D points around c"""
    d = pts - c; x = d @ xax; z = d @ zax
    ph = np.degrees(np.arctan2(z, x)) % 360.0; rho = np.hypot(x, z)
    o = np.argsort(ph); ph = ph[o]; rho = rho[o]
    ph = np.r_[ph[-1] - 360, ph, ph[0] + 360]; rho = np.r_[rho[-1], rho, rho[0]]
    return np.interp(ths % 360.0, ph, rho)


def _polar_hull(R, ths):
    """radial profile of the convex hull of a ring (cloth spans the gaps between forms instead of following them in)"""
    out = R.copy(); rad = np.radians(ths)
    for i in range(R.shape[0]):
        x = R[i] * np.cos(rad); z = R[i] * np.sin(rad)
        h = MultiPoint(np.c_[x, z]).convex_hull
        if h.geom_type != "Polygon": continue
        v = np.asarray(h.exterior.coords[:-1])
        an = np.arctan2(v[:, 1], v[:, 0]); o = np.argsort(an); v = v[o]; an = an[o]
        d = np.c_[np.cos(rad), np.sin(rad)]
        q = np.mod(rad + math.pi, 2 * math.pi) - math.pi
        k = np.searchsorted(an, q) % len(v)
        a = v[(k - 1) % len(v)]; b = v[k]
        e = b - a; den = d[:, 0] * e[:, 1] - d[:, 1] * e[:, 0]
        t = np.where(np.abs(den) > 1e-9, (a[:, 0] * e[:, 1] - a[:, 1] * e[:, 0]) / np.where(np.abs(den) > 1e-9, den, 1.0), R[i])
        out[i] = np.maximum(R[i], t)
    return out


def _gauss1(a, sigma, axis, wrap=False):
    if sigma <= 0: return a
    r = int(max(1, round(3 * sigma))); w = np.exp(-.5 * (np.arange(-r, r + 1) / sigma) ** 2); w /= w.sum()
    def f(v):
        if wrap: return np.convolve(np.r_[v[-r:], v, v[:r]], w, mode="valid")
        return np.convolve(np.pad(v, r, mode="edge"), w, mode="valid")
    return np.apply_along_axis(f, axis, a)


# ===================================================================== the body
class Body:
    """The body surface one garment reads: the torso loft + masses as a polar radius field (n rings, N_TH columns), chest masses after gravity/support/compression,
    limb lofts for the sleeves and legs. Only the rig is read; no drawn item, so body structure stays separate from garment structure."""

    def __init__(self, F, over=None, chest=None):
        self.F = F; self.meta = F["meta"]; self.rig = self.meta["rig"]; self.hu = self.meta["hu"]; self.adult = is_adult(F)
        self.over = over or {}
        key = json.dumps(self.over, sort_keys=True); cache = F.setdefault("_rig_cache", {})
        if key not in cache: cache[key] = FG.rig_parts(F, self.over)
        self.R = cache[key]; self.parts = self.R["parts"]; self.order = self.R["order"]
        rig = self.rig; self.S = rig["surface"]; self.j3 = {k: np.asarray(v, float) for k, v in rig["joints3d"].items()}
        self.frames = {k: np.asarray(v, float) for k, v in rig["frames"].items()}; self.L = rig["lengths"]
        T = self.parts["torso"]
        self.M = np.asarray(T["meshes"][0]); self.n = self.M.shape[0]
        self.ths = np.arange(N_TH) * 360.0 / N_TH
        M = self.M; self.c = (M[:, 0] + M[:, 18]) / 2
        xax = M[:, 0] - M[:, 18]; self.xax = xax / np.linalg.norm(xax, axis=1, keepdims=True)
        zax = M[:, 9] - self.c; zax -= (zax * self.xax).sum(1, keepdims=True) * self.xax; self.zax = zax / np.linalg.norm(zax, axis=1, keepdims=True)
        nrm = np.cross(self.xax, self.zax); up = np.gradient(self.c, axis=0)
        self.nrm = nrm * np.sign((nrm * up).sum(1, keepdims=True))
        # rings continue above the base of the neck so cloth can cover the trapezius slope, which rises above the top loft ring (the rig's trap masses reach past it)
        self.n0 = self.n; ext = EXT_RINGS
        self.c = np.r_[self.c, [self.c[-1] + self.nrm[-1] * .055 * (k + 1) for k in range(ext)]]
        self.xax = np.r_[self.xax, np.repeat(self.xax[-1:], ext, axis=0)]; self.zax = np.r_[self.zax, np.repeat(self.zax[-1:], ext, axis=0)]; self.nrm = np.r_[self.nrm, np.repeat(self.nrm[-1:], ext, axis=0)]
        self.n = self.n0 + ext
        self.s_i = np.r_[0, np.cumsum(np.linalg.norm(np.diff(self.c, axis=0), axis=1))]
        self.i_notch = self.n0 - 1; self.s_n = float(self.s_i[self.i_notch]); self.u_notch = self.i_notch / (self.n - 1)
        # masses, in figure.rig_parts order: glutes (2), bust or pecs (2), belly (optional), trapezius (2)
        ex = [ _ell_fit(m) for m in T["meshes"][1:] ]
        self.glutes = ex[:2]; self.chest0 = ex[2:4]; self.belly = ex[4:-2]; self.traps = ex[-2:]
        self.has_bust = float(self.S.get("bust", 0)) > 0 and self.adult
        self.chest_spec = dict(cons()["chest_defaults"], **(chest or {}))
        self.chest = [self.chest_adjust(c, s) for c, s in zip(self.chest0, ("l", "r"))]
        self.Rb = self._field()

    # station index helpers: figure.rig_parts builds 10 named stations densified to 40 rings
    def u_station(self, k): return float(k) / 9.0 * (self.n0 - 1) / (self.n - 1)
    def i_station(self, k): return int(round(float(k) * (self.n0 - 1) / 9.0))

    def chest_adjust(self, e, side):
        """(c, A) of one chest mass after gravity, support and compression (SPEC 16). The mass stays rooted on the rib cage: the centre moves along the rib surface and in depth only by a fraction of its own radius.
        A flat chest (pecs, or no bust on this build) is left alone: muscle does not sag (comics fat_and_body_types: gravity pulls fat, muscle sets the outline)."""
        c, A = e
        if not self.has_bust: return (c.copy(), A.copy())
        S = self.S; fat = float(S.get("fat", 0)); b = float(S["bust"]); Rc = self.frames["chest"]
        up, lat, front = Rc[:, 1], Rc[:, 0], Rc[:, 2]; g = np.array([0.0, -1.0, 0.0])
        cs = self.chest_spec; support, comp = float(np.clip(cs["support"], 0, 1)), float(np.clip(cs["compress"], 0, 1))
        size = b / .12                                          # .12 = the heroine bust half-size in figure.BUILDS (book-derived); the displacement scales with it
        rad = float(np.linalg.norm(A[:, 1]))                    # the mass's vertical radius
        sag_amt = (.28 * size + .1 * fat) * rad * (1 - support)  # estimated: free tissue slides up to about a third of its own radius along gravity (comics p67: gravity pulls fat down even in motion; amount estimated)
        g_t = g - (g @ front) * front                           # gravity along the rib surface
        move = g_t * sag_amt
        gf = float(g @ front)                                   # -1 upright figure leaning back... +1 facing the floor
        depth_k = 1 + .22 * gf * (1 - support)                  # estimated: facing up flattens, facing down deepens
        elev = float(self.rig.get("girdle", {}).get(side, 0.0))
        move = move + up * (.07 * rad * elev + .3 * rad * support * .35)   # raised arm and a supporting garment lift the mass (estimated)
        move = move + up * comp * rad * .25                     # compression moves it up and in (corset, estimated)
        depth_k *= (1 - .34 * comp)                             # compression flattens depth, estimated from the corset band of [C] p121 squeeze bands (qualitative)
        wide_k = 1 + .12 * comp
        A2 = A.copy()
        A2[:, 2] = A[:, 2] * depth_k; A2[:, 0] = A[:, 0] * wide_k
        c2 = c + move
        lim = rad * .55
        off = c2 - c; ln = float(np.linalg.norm(off))
        if ln > lim: c2 = c + off * lim / ln            # stays attached: never displaced more than about half its radius
        return (c2, A2)

    def apex(self, side):
        """the chest apex (forward-most point of the mass, on its centre plane)"""
        c, A = self.chest[0 if side == "l" else 1]
        front = self.frames["chest"][:, 2]
        d = A[:, 2]; return c + d * np.sign(d @ front)

    def ring_dirs(self, i):
        rad = np.radians(self.ths)
        return self.xax[i][None] * np.cos(rad)[:, None] + self.zax[i][None] * np.sin(rad)[:, None]

    def _field(self):
        n = self.n; R = np.zeros((n, N_TH)); ells = self.glutes + self.belly + self.traps + self.chest
        for i in range(n):
            if i < self.n0: R[i] = _polar_ring(self.M[i], self.c[i], self.xax[i], self.zax[i], self.ths)
            else: R[i] = R[self.n0 - 1] * (1 - .05 * (i - self.n0 + 1))     # above the loft: the neck base narrows slightly; the trap masses below still push it out
            d = self.ring_dirs(i)
            for c, A in ells:
                if abs((c - self.c[i]) @ self.nrm[i]) < float(np.linalg.norm(A, axis=0).max()) * 1.2:
                    R[i] = np.maximum(R[i], _ray_ell(self.c[i], d, c, A))
        return R

    def ridge_shoulder(self, R):
        """widen the top rings out to the shoulder point (the rig's torso loft stops short of it: the deltoid carries the rest), so a strap or sleeve head has a real surface to sit on.
        Bridges from the armpit ring to the shoulder point and back up to the neck. Follows raised shoulders through j3['sh_X']."""
        R2 = R.copy()
        for s in ("l", "r"):
            sp = self.j3[f"sh_{s}"]
            planes = np.array([(sp - self.c[i]) @ self.nrm[i] for i in range(self.n)])
            i_sp = int(np.clip(np.argmin(np.abs(planes[self.i_station(6):])) + self.i_station(6), 0, self.n - 2))
            v = sp - self.c[i_sp]; v -= (v @ self.nrm[i_sp]) * self.nrm[i_sp]
            r_sp = float(np.linalg.norm(v)) + .04             # slightly past the joint centre: the acromion sits outside it (estimated)
            th_sp = float(np.degrees(np.arctan2(v @ self.zax[i_sp], v @ self.xax[i_sp])) % 360.0)
            i_ap = self.i_station(6.5)                         # below the armpit line the ribs carry the width
            j_s = int(round(th_sp / 5.0)) % N_TH
            r_top = float(R[-1, j_s]); r_ap = float(R[i_ap, j_s])
            for i in range(i_ap, self.n):
                if i <= i_sp:
                    t = (i - i_ap) / max(1, i_sp - i_ap); rt = r_ap + (r_sp - r_ap) * float(smooth01(t))
                else:
                    t = (i - i_sp) / max(1, self.n - 1 - i_sp); rt = r_sp + (r_top - r_sp) * t ** 1.15   # the trapezius slope
                dth = ((self.ths - th_sp + 180.0) % 360.0) - 180.0
                w = np.clip(1 - (dth / 62.0) ** 2, 0, 1) ** 1.2   # estimated: the shelf is about a 60 degree sector either side of the shoulder direction
                R2[i] = np.maximum(R2[i], R[i] + (rt - R[i]) * w)
        return _gauss1(R2, 1.0, 1, wrap=True)

    def sternum(self, nu=30, surface=None):
        """the torso centre line (notch to crotch) on the front of the torso surface: it twists and bends with the rig because the rings do. -> (nu, 3) from top to bottom"""
        R = self.Rb if surface is None else surface; us = np.linspace(self.u_notch, 0, nu)
        j = int(round(FRONT / 5.0)); pts = []
        for u in us:
            i = u * (self.n - 1); i0 = int(min(self.n - 2, math.floor(i))); f = i - i0
            c = self.c[i0] * (1 - f) + self.c[i0 + 1] * f; z = self.zax[i0] * (1 - f) + self.zax[i0 + 1] * f
            r = R[i0, j] * (1 - f) + R[i0 + 1, j] * f
            pts.append(c + z / np.linalg.norm(z) * r)
        return np.asarray(pts)

    def project(self, P):
        P = np.asarray(P, float)
        if P.ndim == 2: P = P[None]
        xy, z = FG._project_mesh(P, self.rig, self.hu)
        return xy, z

    def height(self):
        """crown to sole along the skeleton: stays constant in any pose (bones are rigid), so a hem fraction does not change with the pose"""
        j = self.j3; L = self.L
        chain = np.linalg.norm(j["crown"] - j["neck"]) + np.linalg.norm(j["neck"] - j["waist"]) + np.linalg.norm(j["waist"] - j["pelvis"])
        return chain + float(L["thigh"]) + float(L["shin"]) + float(L["sole"])


# ===================================================================== a tube and its surface regions
class Tube:
    def __init__(self, name, body, P, centres, B=None, part="torso", encloses=None, order=None):
        self.name = name; self.body = body; self.part = part; self.encloses = set(encloses or {part}); self.order = order
        self.P = np.asarray(P); self.n, self.m1 = self.P.shape[:2]; self.centres = np.asarray(centres)
        self.B = np.asarray(B) if B is not None else None
        self.ths = TH0 + np.arange(self.m1) * 360.0 / (self.m1 - 1); self.us = np.linspace(0, 1, self.n)
        self.xy, self.z = body.project(self.P)
        self.dth = 360.0 / (self.m1 - 1); self.du = 1.0 / (self.n - 1)
        ii, jj = np.meshgrid(np.arange(self.n - 1), np.arange(self.m1 - 1), indexing="ij")
        self.ii, self.jj = ii.ravel(), jj.ravel()
        self.boxes = shapely.box(self.ths[self.jj], self.us[self.ii], self.ths[self.jj + 1], self.us[self.ii + 1])
        self.tree = shapely.STRtree(self.boxes)
        self._facing()
        self._normals()

    def _facing(self):
        xy = self.xy; a, b, c, d = xy[:-1, :-1], xy[:-1, 1:], xy[1:, 1:], xy[1:, :-1]
        def area(q): return .5 * ((q[0][..., 0] * q[1][..., 1] - q[1][..., 0] * q[0][..., 1]) + (q[1][..., 0] * q[2][..., 1] - q[2][..., 0] * q[1][..., 1]) + (q[2][..., 0] * q[3][..., 1] - q[3][..., 0] * q[2][..., 1]) + (q[3][..., 0] * q[0][..., 1] - q[0][..., 0] * q[3][..., 1]))
        self.area = area((a, b, c, d))
        # orientation reference: the outward direction of the cell that points most toward the viewer (camera rotation included through self.z)
        ctr = (self.z[:-1, :-1] + self.z[1:, 1:]) / 2 - (self.body.project(self.centres[:, None, :])[1][:-1] + self.body.project(self.centres[:, None, :])[1][1:]) / 2
        i, j = np.unravel_index(np.argmax(ctr), ctr.shape)
        self.sign = float(np.sign(self.area[i, j])) or 1.0
        self.front = self.area * self.sign > 0

    def _normals(self):
        P = self.P; R = FG._Rx(self.body.rig["camera"]["pitch"]); Pc = np.einsum("ij,nmj->nmi", R, P)
        cen = np.einsum("ij,nj->ni", R, self.centres)
        e1 = Pc[:-1, 1:] - Pc[:-1, :-1]; e2 = Pc[1:, :-1] - Pc[:-1, :-1]
        nrm = np.cross(e1, e2); ln = np.linalg.norm(nrm, axis=2, keepdims=True); ln[ln < 1e-9] = 1.0; nrm = nrm / ln
        mid = (Pc[:-1, :-1] + Pc[1:, 1:]) / 2 - (cen[:-1, None] + cen[1:, None]) / 2
        s = np.sign((nrm * mid).sum(axis=2, keepdims=True)); s[s == 0] = 1.0
        self.nrm = nrm * s

    # mapping
    def point(self, tu, grid=None):
        P = self.P if grid is None else grid
        tu = np.asarray(tu, float).reshape(-1, 2)
        fj = (tu[:, 0] - self.ths[0]) / self.dth; fi = np.clip(tu[:, 1], 0, 1) * (self.n - 1)
        j = np.clip(np.floor(fj).astype(int), 0, self.m1 - 2); i = np.clip(np.floor(fi).astype(int), 0, self.n - 2)
        fj = np.clip(fj - j, 0, 1)[:, None]; fi = np.clip(fi - i, 0, 1)[:, None]
        return (P[i, j] * (1 - fj) + P[i, j + 1] * fj) * (1 - fi) + (P[i + 1, j] * (1 - fj) + P[i + 1, j + 1] * fj) * fi

    def map2(self, tu, grid=None):
        """surface coordinates -> (xy, depth, front-facing bool)"""
        tu = np.asarray(tu, float).reshape(-1, 2)
        xy, z = self.body.project(self.point(tu, grid))
        j = np.clip(np.floor((tu[:, 0] - self.ths[0]) / self.dth).astype(int), 0, self.m1 - 2); i = np.clip(np.floor(np.clip(tu[:, 1], 0, 1) * (self.n - 1)).astype(int), 0, self.n - 2)
        return xy[0], z[0], self.front[i, j]

    def _warp(self, polys, grid=None):
        if len(polys) == 0: return None
        coords = shapely.get_coordinates(polys)
        xy, _ = self.body.project(self.point(coords, grid))
        out = shapely.set_coordinates(polys, xy[0])
        out = shapely.make_valid(out)
        return out

    def poly(self, region, mask=None, grid=None, smooth=0.0):
        """the screen polygon of a surface region (a shapely polygon in (theta, u)) over the cells selected by mask (default: front-facing)"""
        if region is None or region.is_empty: return None
        if mask is None: mask = self.front
        hit = self.tree.query(region, predicate="intersects")
        hit = hit[mask[self.ii[hit], self.jj[hit]]]
        if len(hit) == 0: return None
        cl = shapely.intersection(self.boxes[hit], region)
        cl = cl[shapely.get_type_id(cl) != 7]    # drop empties
        cl = cl[~shapely.is_empty(cl)]
        cl = cl[shapely.area(cl) > 1e-6]
        if len(cl) == 0: return None
        out = self._warp(cl, grid)
        g = unary_union([o for o in out if o is not None and not o.is_empty and o.geom_type in ("Polygon", "MultiPolygon")])
        if g.is_empty: return None
        g = g.buffer(.08, 1).buffer(-.08, 1)   # close hairline cracks between neighbouring cells
        if smooth > 0: g = g.buffer(smooth, 2).buffer(-2 * smooth, 2).buffer(smooth, 2)
        return g if not g.is_empty else None

    def back(self): return ~self.front

    def shade_mask(self, light, term):
        lx, ly = light; L3 = FG._norm(np.array([lx, -ly, .55]))
        return (self.nrm @ L3) < term

    def line(self, tu):
        """a surface curve -> visible screen runs: only where the surface faces the viewer"""
        pts = np.asarray(tu, float); xy, z, f = self.map2(pts)
        runs = []; cur = []
        for p, ok in zip(xy, f):
            if ok: cur.append(tuple(p))
            else:
                if len(cur) >= 2: runs.append(cur)
                cur = []
        if len(cur) >= 2: runs.append(cur)
        return runs


def rect(t0, t1, u0, u1):
    return box(t0, u0, t1, u1)


def band_uv(t0, t1, ufn, w_top, w_bot=None, n=121):
    """a band of a given u-thickness following a curve u = ufn(theta): collars, waistbands and neckline edges as regions, not stamps"""
    w_bot = w_top if w_bot is None else w_bot
    ths = np.linspace(t0, t1, n); us = np.array([ufn(float(t)) for t in ths])
    top = np.c_[ths, us + w_top]; bot = np.c_[ths, us - w_bot][::-1]
    return Polygon(np.r_[top, bot]).buffer(0)


# ===================================================================== tubes built from the body
def _cloth_field(body, g, ease_at=None):
    """torso cloth radius: body + ease + thickness, bridged across gaps and down from the chest; ties (waistbands, sashes, seams) pull it back in"""
    Rb = body.ridge_shoulder(body.Rb)
    fit = g["_fit"]; ease = g["ease"]; thick = g["thickness"]; stretch = g["stretch"]
    # negative ease only for stretch fabric (the bodysuit rule: seams follow contours, squeeze bands [C] p121)
    e = ease + thick + (stretch * .02)
    R = Rb + e
    n = body.n; top = body.i_station(8.4)
    # at the neck the cloth lies close (no ease: the neck hole does not float), blending in below it
    k_top = smooth01((n - 1 - np.arange(n)) / max(1, n - 1 - top))[:, None]
    R = Rb + (e * k_top + .012 * (1 - k_top))
    bridge = float(fit["bridge"]); sb = float(g["stiffness"])
    if bridge > 0:
        Rh = _polar_hull(R, body.ths)
        amt = np.clip(bridge + .3 * sb, 0, 1)
        R = R + (Rh - R) * amt
    # gravity/axial bridging: the cloth leaves the fullest form and can only return toward the body at this slope (loose: hangs; fitted: follows)
    k = float(fit["slope"]) * (1 - .5 * sb) + .02
    ds = np.maximum(np.diff(body.s_i), 1e-4)
    ties = {}
    for t in g.get("_ties") or []:
        i = int(round(t["u"] * (n - 1))); ties[i] = t
    # downward pass (from the top toward the hips)
    for i in range(n - 2, -1, -1):
        if i in ties: continue
        R[i] = np.maximum(R[i], R[i + 1] - k * ds[i])
    # upward from the chest (cloth over the upper chest cannot dive into the sternum under the mass)
    i_apex = body.i_station(6.2)
    for i in range(i_apex, n - 1):
        R[i + 1] = np.maximum(R[i + 1], R[i] - (k + .25) * ds[i] - 1e-9) if (body.n - 1 - i) > 5 else R[i + 1]
    for i0, t in ties.items():    # a tie gathers cloth over a short span, not one ring (estimated: +-3 rings = about .25 hu), so the waist reads as a waist and not a notch
        for i in range(max(0, i0 - 3), min(n, i0 + 4)):
            w = 1 - abs(i - i0) / 4.0
            R[i] = R[i] * (1 - w) + (Rb[i] + float(t.get("ease", .012))) * w
    # rigid construction (corset boning, armour) carries a smooth, near-convex surface
    sr = float(fit.get("rigid", 0))
    if sr > 0: R = R + (_gauss1(_gauss1(R, 4.0 * sr, 1, wrap=True), 3.0 * sr, 0) - R) * sr
    return _gauss1(_gauss1(R, .9, 1, wrap=True), .7, 0)


def _roll(R):
    return np.roll(R, -int(round(TH0 / 5.0)), axis=-1)


def _grid_from_polar(body, R, c=None, xax=None, zax=None):
    c = body.c if c is None else c; xax = body.xax if xax is None else xax; zax = body.zax if zax is None else zax
    th = np.radians(np.arange(N_TH + 1) * 5.0 + TH0)
    co, si = np.cos(th), np.sin(th); RR = np.c_[_roll(R), _roll(R)[:, :1]]
    return c[:, None] + xax[:, None] * (co * RR)[..., None] + zax[:, None] * (si * RR)[..., None]


def apply_clouds(c, xax, zax, nrm, R, clouds, ths, step):
    """cloth rides over everything already worn: the ring must contain the earlier layers' surface points (layer order, costumes garments layering_order)"""
    if not clouds: return R
    R = R.copy(); pts = np.vstack(clouds)
    for i in range(R.shape[0]):
        band = np.abs((pts - c[i]) @ nrm[i]) < .12
        if band.sum() < 4: continue
        d = pts[band] - c[i]; x = d @ xax[i]; z = d @ zax[i]
        ph = np.degrees(np.arctan2(z, x)) % 360.0; rho = np.hypot(x, z)
        j = np.round(ph / 5.0).astype(int) % N_TH
        mx = np.zeros(N_TH); np.maximum.at(mx, j, rho)
        mx = _gauss1(mx[None], 1.0, 1, wrap=True)[0]
        R[i] = np.maximum(R[i], mx + step)
    return R


def limb_tube(body, g, side, kind, clouds, end_u=1.0):
    """a sleeve or trouser leg over the rig's limb loft: ring centres on the bones, ease from the spec. kind: sleeve | leg"""
    part = f"arm_{side}" if kind == "sleeve" else f"leg_{side}"; P = body.parts[part]; lo = P["lofts"]
    s = 1.0 if side == "l" else -1.0
    if kind == "sleeve":
        keys = [("upper", f"sh_{side}", f"el_{side}", f"upper_arm_{side}"), ("forearm", f"el_{side}", f"wr_{side}", f"forearm_{side}")]
        cap_key = f"sh_{side}"
    else:
        keys = [("thigh", f"hip_{side}", f"kn_{side}", f"thigh_{side}"), ("calf", f"kn_{side}", f"an_{side}", f"shin_{side}")]
        cap_key = None
    c_all, xa, za, Rr = [], [], [], []
    th_all = np.arange(N_TH) * 5.0
    for (lk, a, b, fr) in keys:
        M = np.asarray(lo[lk]); ja, jb, Rm = body.j3[a], body.j3[b], body.frames[fr]
        lat = Rm @ np.array([s, 0, 0.0]); ant = Rm @ np.array([0, 0, 1.0])
        ts = np.linspace(0, 1, M.shape[0])
        for i, t in enumerate(ts):
            ci = ja + (jb - ja) * t
            rr = _polar_ring(M[i], ci, lat, ant, th_all)
            c_all.append(ci); xa.append(lat); za.append(ant); Rr.append(rr)
    c_all = np.asarray(c_all); xa = np.asarray(xa); za = np.asarray(za); Rr = np.asarray(Rr)
    # deltoid/gluteal bulge under the cloth: include the masses as polar maxima
    extra = [_ell_fit(m) for m in P["meshes"][3:4]] if kind == "sleeve" else [body.glutes[0 if side == "l" else 1]]   # the deltoid over the sleeve head; the gluteal mass under the top of a trouser leg (figure.rig_parts builds the mass on the torso, but cloth has to go over it)
    if extra:
        for i in range(len(Rr)):
            nr = np.cross(xa[i], za[i]); nr /= np.linalg.norm(nr)
            for c, A in extra:
                if abs((c - c_all[i]) @ nr) < float(np.linalg.norm(A, axis=0).max()) * 1.2:
                    d = xa[i][None] * np.cos(np.radians(th_all))[:, None] + za[i][None] * np.sin(np.radians(th_all))[:, None]
                    Rr[i] = np.maximum(Rr[i], _ray_ell(c_all[i], d, c, A))
    if kind == "sleeve":   # the sleeve head: rings rising over the deltoid so the sleeve closes over the shoulder ball instead of ending in a flat disc (a real sleeve cap, curve of a dome)
        r0 = float(Rr[0].max()) * 1.05; cap_n = 6
        d = c_all[1] - c_all[0]; d = d / np.linalg.norm(d)
        cap_c, cap_r = [], []
        for t in np.linspace(1, 0, cap_n, endpoint=False):
            cap_c.append(c_all[0] - d * r0 * t); cap_r.append(Rr[0] * math.sqrt(max(.04, 1 - t ** 2)))
        c_all = np.r_[cap_c, c_all]; xa = np.r_[[xa[0]] * cap_n, xa]; za = np.r_[[za[0]] * cap_n, za]; Rr = np.r_[cap_r, Rr]
    fit = g["_fit"]
    limbkind = "sleeve" if kind == "sleeve" else "leg"
    ease = float(g.get(f"{limbkind}_ease", g["ease"])); thick = g["thickness"]
    # fitted sleeves still read off the arm; sleeve fullness grows toward the cuff by the fit's flare
    nr = len(Rr); pos = np.linspace(0, 1, nr)
    flare = float(g.get(f"{limbkind}_flare", fit.get("limb_flare", 0)))
    Rc = Rr + ease + thick + flare * pos[:, None]
    Rc = _gauss1(Rc, 1.0, 0)
    nrms = np.cross(xa, za); nrms = nrms / np.linalg.norm(nrms, axis=1, keepdims=True)
    # direction check: normals point along the tube
    along = np.gradient(c_all, axis=0); nrms = nrms * np.sign((nrms * along).sum(1, keepdims=True))
    Rc = apply_clouds(c_all, xa, za, nrms, Rc, clouds, th_all, float(g.get("step", cons()["layer_step"])))
    return (c_all, xa, za, Rc, Rr, part)


def skirt_tube(body, g, top_u, hem_len, clouds):
    """skirt/dress skirt: torso rings from the waist seam to the hip, then a hanging tube along the thighs and down with gravity (TEMPLATES G3 flare; legs and earlier layers always inside it)"""
    c = body.c; n = body.n; fit = g["_fit"]; sk = g.get("skirt") or {}
    i_top = int(round(top_u * (n - 1))); i_hip = max(1, body.i_station(1))
    R0 = _cloth_field(body, dict(g, _ties=g.get("_ties") or []))
    ring_c = [c[i] for i in range(i_top, i_hip - 1, -1)]; ring_x = [body.xax[i] for i in range(i_top, i_hip - 1, -1)]; ring_z = [body.zax[i] for i in range(i_top, i_hip - 1, -1)]; ring_R = [R0[i] for i in range(i_top, i_hip - 1, -1)]
    Rh = R0[i_hip]; p0 = c[i_hip]
    # the skirt axis: from the hip through the mean of the thighs, then hanging straight down from the mean knee (world down; a seated skirt lies along the thighs and hangs off the knees)
    j3 = body.j3; kn = (j3["kn_l"] + j3["kn_r"]) / 2; down = np.array([0.0, -1.0, 0.0])
    thigh_len = float(np.linalg.norm(kn - p0)); legdir = (kn - p0) / max(1e-6, thigh_len)
    t_total = float(hem_len) + .55 * max(0.0, 1.0 - abs(float(legdir @ down)))   # a skirt that runs along the thighs passes over the knee and drops in front of the shins (estimated .55 hu of hang past the knee); a standing skirt is unchanged
    # tangent bends from the thigh direction toward gravity past the knee (smooth bend over .3 hu, estimated)
    st_len = .12; ts = [0.0]; cs = [p0]; tang = legdir.copy()
    while ts[-1] < t_total:
        t = ts[-1] + st_len
        w_g = float(smooth01((t - thigh_len + .25) / .6)) if t_total > thigh_len else float(smooth01(t / max(.2, t_total) * .15))
        tang2 = FG._norm(legdir * (1 - w_g) + down * w_g + 1e-6 * down)
        cs.append(cs[-1] + tang2 * st_len); ts.append(t)
    cs = np.asarray(cs); ts = np.asarray(ts)
    tang = np.gradient(cs, axis=0); tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    Rp = body.frames["pelvis"]; lat0 = Rp[:, 0]; ant0 = Rp[:, 2]
    flare = float(sk.get("flare", fit.get("flare", 0)))
    th_all = np.arange(N_TH) * 5.0
    # thigh and calf vertices of both legs must stay inside
    leg_pts = [np.asarray(body.parts[f"leg_{s}"]["lofts"][k]).reshape(-1, 3) for s in ("l", "r") for k in ("thigh", "calf")] + list(clouds or [])
    pts = np.vstack(leg_pts)
    xa, za, Rs, nrs = [], [], [], []
    for i in range(1, len(cs)):
        tan = -tang[i]; x = lat0 - (lat0 @ tan) * tan; x /= np.linalg.norm(x); z = np.cross(tan, x)
        z = z if z @ ant0 >= 0 else -z
        d = pts - cs[i]; h = d @ tan
        # the cloth hangs: along a tilted axis (seated) nothing holds it out below the thighs, a little over them, the full flare only where the axis is vertical
        dirs = x[None] * np.cos(np.radians(th_all))[:, None] + z[None] * np.sin(np.radians(th_all))[:, None]; gdot = dirs @ down
        v = abs(float(tan @ down)); fall = v + (1 - v) * (1 - np.maximum(0.0, gdot)) * .5
        rr = Rh * (.4 + .6 * fall) + math.tan(math.radians(flare)) * ts[i] * fall
        band = np.abs(h) < .16
        if band.sum() > 4:
            dd = d[band]; x_, z_ = dd @ x, dd @ z; ph = (np.degrees(np.arctan2(z_, x_)) % 360.0); rho = np.hypot(x_, z_)
            j = np.round(ph / 5.0).astype(int) % N_TH; mx = np.zeros(N_TH); np.maximum.at(mx, j, rho)
            mx = _gauss1(mx[None], 1.5, 1, wrap=True)[0]
            rr = np.maximum(rr, mx + max(.03, g["ease"]) + g["thickness"])
        ring_c.append(cs[i]); ring_x.append(x); ring_z.append(z); ring_R.append(rr); nrs.append(tan)
    Rall = np.asarray(ring_R)
    g["_axis_v"] = float(np.mean([abs(t_ @ down) for t_ in tang]))
    Rall = _gauss1(Rall, 1.5, 0)
    Rh2 = _polar_hull(Rall, th_all)
    Rall = Rall + (Rh2 - Rall) * .9
    ripple = float(sk.get("ripple", 0))
    pos = np.linspace(0, 1, len(Rall))
    if ripple > 0:
        rng = np.random.RandomState(zlib.crc32(("ripple" + g.get("seed", "g")).encode()) & 0xffff)
        Rall = Rall + ripple * pos[:, None] ** 1.6 * (.6 * np.cos(np.radians(th_all * g.get("n_ripples", 7.0))) + .4 * np.cos(np.radians(th_all * 13.0) + rng.rand() * 6))
    Rall = _gauss1(Rall, 1.0, 1, wrap=True)
    n_top = max(1, i_top - i_hip + 1); Rtop = np.asarray([R0[i] for i in range(i_top, i_hip - 1, -1)])
    w = smooth01(np.arange(n_top) / max(1.0, n_top - 1))[:, None]
    Rall[:n_top] = Rtop * (1 - w) + Rall[:n_top] * w     # the seam ring is exactly the bodice cloth: a skirt never starts wider than the waist it hangs from
    return (np.asarray(ring_c), np.asarray(ring_x), np.asarray(ring_z), Rall, i_top - i_hip + 1, t_total)


def _ring_tube(body, name, chain, B_R, part, encloses):
    cc, xa, za, Rc = chain
    th = np.radians(np.arange(N_TH + 1) * 5.0 + TH0); co, si = np.cos(th), np.sin(th)
    def grid(R):
        RR = np.c_[_roll(R), _roll(R)[:, :1]]
        return cc[:, None] + xa[:, None] * (co * RR)[..., None] + za[:, None] * (si * RR)[..., None]
    return Tube(name, body, grid(Rc), cc, grid(B_R) if B_R is not None else None, part, encloses)


# ===================================================================== necklines and armholes: curves in surface coordinates
def _neck_f(a, shape):
    if shape == "high": return .35 * math.exp(-(float(a) / .2) ** 2)      # a high round neck: the cloth stays up on the shoulders; only a small dip at the centre, under a stand collar
    a = np.clip(abs(a), 0, 1)
    if shape == "v": return 1 - a ** 1.15
    if shape == "scoop": return (1 - a ** 2.4) ** .85
    if shape == "square": return 1 - a ** 7.0
    if shape == "boat": return (1 - a ** 2.0) ** .6
    if shape == "halter": return 1 - a ** 1.5
    if shape == "sweetheart": return (1 - a ** 2.2) ** .75 * (1 - .28 * math.exp(-(a / .14) ** 2))
    return (1 - a ** 2.0) ** .55            # crew/round


def du_from_depth(body, depth, R):
    """u distance down the centre front that corresponds to `depth` hu of cloth surface below the notch"""
    j = int(round(FRONT / 5.0)); c = body.c + body.zax * R[:, j][:, None]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    i_n = body.i_notch; s_top = s[i_n] - s[:i_n + 1]
    return float(body.u_notch - np.interp(depth, s_top[::-1], np.arange(i_n + 1)[::-1] / (body.n - 1)))


def neckline_fn(body, g, R):
    """top edge of the torso cloth: a curve u(theta). `depth` is measured in hu of surface below the sternal notch along the centre front, so it stays on the sternum in any pose; `width` opens the neck hole along the shoulder ridge."""
    nl = g.get("neckline") or {}; shape = nl.get("shape", "crew"); dep = float(nl.get("depth", .2)); back = float(nl.get("back", .08)); width = float(nl.get("width", .3))
    du_f = du_from_depth(body, dep, R); du_b = du_from_depth(body, back, R)
    du_w = width * (1 - body.u_station(7.2))        # the ridge drop: 0 = at the neck, 1 = down to the shoulder ring
    u_ns = 1.0 - du_w                                # the neck-side point: where the neckline crosses the shoulder ridge
    def u_top(th):
        th = ((th + 90) % 360) - 90
        if 0 <= th <= 180:
            a = (th - FRONT) / 90.0
            return u_ns + (body.u_notch - du_f - u_ns) * _neck_f(a, shape)
        a = ((th - 270.0) if th > 90 else (th + 90.0)) / 90.0
        return u_ns + (body.u_notch - du_b - u_ns) * _neck_f(a, "crew")
    return u_top, du_f


def armhole_uv(body, g, side, depth, width):
    """the armhole as a hole around the ridge: its lower edge at the underarm level, top at the shoulder. Used only by sleeveless garments, so a raised arm can never open a gap in a sleeved one."""
    t0 = 0.0 if side == "l" else 180.0
    u_top = body.u_station(8.2) ; u_bot = max(body.u_station(5.9), body.u_station(6.95) - depth / max(1.0, body.s_i[-1]) * 1.0)
    n = 24; up = np.linspace(0, 1, n)
    f = width * np.sin(up * math.pi) ** .55 + 4
    us = u_bot + (u_top - u_bot) * up
    return Polygon(np.r_[np.c_[t0 + f, us], np.c_[t0 - f[::-1] * .95, us[::-1]]]).buffer(0)


def u_of_landmark(body, g, name):
    """named torso levels on the rig's stations (figure.rig_parts station list)"""
    return {"crotch": 0.0, "high_hip": body.u_station(2.2), "hip": body.u_station(1.0), "waist": body.u_station(4.0), "underbust": body.u_station(5.4), "lower_ribs": body.u_station(5.0), "ribs": body.u_station(6.0), "armpit": body.u_station(7.0), "low_hip": body.u_station(.4)}[name]


def u_from_H(body, frac):
    """a hem measured as a fraction of total height below the crown (DATA/costumes) -> torso u. The ruler is the skeleton, so the hem position is the same fraction in any pose"""
    H = body.height(); chain = np.linalg.norm(body.j3["crown"] - body.j3["neck"])
    s = body.s_n - body.s_i[:body.i_notch + 1]
    return float(np.interp(frac * H - chain, s[::-1], np.arange(body.i_notch + 1)[::-1] / (body.n - 1)))


# ===================================================================== the garment
def build(F, op, over=None, clouds=None):
    """(F, op dict) -> Model: tubes with surface regions, curves and report; pure geometry, no drawing. `over` = the body op's part overrides; clouds: surface points of the garments worn under this one."""
    g = resolve_spec(op)
    if not is_adult(F):
        nl = g.get("neckline") or {}
        if g.get("construction") == "corset" or g["type"] == "corset": raise BadOp("corsetry is an adult garment", "use a dress or tunic on child builds")
        g["neckline"] = dict(nl, depth=min(float(nl.get("depth", .15)), .15), shape=nl.get("shape", "crew") if nl.get("shape", "crew") in ("crew", "boat") else "crew")
        g.pop("slit", None)
    chest = dict(g.get("chest") or {}); chest.setdefault("support", g["_fit"]["support"]); chest.setdefault("compress", g["_fit"]["compress"])
    if not is_adult(F): chest.update(support=1.0, compress=0.0)
    body = Body(F, over, chest)
    return Model(body, g, clouds or []).build()


class Model:
    def __init__(self, body, g, clouds):
        self.body = body; self.g = g; self.clouds = clouds; self.hu = body.hu
        self.tubes = []; self.panels = {}; self.seams = []; self.closures = []; self.ornaments = []; self.folds = []; self.edges = {}
        self.report = {"type": g["type"], "clamped": {}}; self.rng = np.random.RandomState(zlib.crc32(("garment" + str(g.get("id", g["type"]))).encode()) & 0xffffff)
        self.g.setdefault("seed", str(g.get("id", g["type"])))

    def cl(self, *names):
        """surface points of the earlier layers on the named tubes only: a torso ring must not swallow a hanging sleeve that happens to cross its plane"""
        out = [c[k] for c in (self.clouds or []) for k in names if k in c]
        return out

    def add_tube(self, t, panels):
        self.tubes.append(t); self.panels[t.name] = panels; return t

    def build(self):
        g = self.g; body = self.body; kind = g["type"]
        self.do_ties()
        if g.get("torso", True): self.make_torso(self.cl("torso", "skirt"))
        if g.get("waist") and g.get("skirt") or g.get("skirt") and not g.get("torso", True): self.make_skirt()
        if g.get("sleeves") and g["sleeves"] != "none":
            for s in ("l", "r"): self.make_sleeve(s)
        if g.get("trousers"): self.make_trousers()
        if g.get("collar") and g["collar"].get("kind") not in (None, "none", "lapel"): self.make_collar()
        self.closure_marks()
        self.ornament_marks()
        self.pattern_marks()
        self.make_folds()
        self.report.update(self.report_fields())
        return self

    # ------------------------------------------------- ties and levels
    def do_ties(self):
        g = self.g; body = self.body; ties = []
        w = g.get("waist") or {}
        self.u_waist = None
        seam = w.get("seam")
        if seam:
            self.u_waist = u_of_landmark(body, g, seam)
            if w.get("cinch", True): ties.append({"u": self.u_waist, "ease": float(w.get("ease", .012 + g["thickness"]))})
        if g["_fit"].get("corset"):
            ties.append({"u": u_of_landmark(body, g, "waist"), "ease": .005})
        g["_ties"] = ties

    def hem_u(self):
        """the torso hem level: from `hem` ({"to": landmark} or {"H": fraction below crown}), default the measured top-hem fraction 0.455 of height (DATA/costumes top hem, n=27)"""
        g = self.g; h = g.get("hem") or {}
        if self.u_waist is not None and g.get("skirt"): return self.u_waist
        if "to" in h: return u_of_landmark(self.body, g, h["to"])
        if "H" in h: return u_from_H(self.body, float(h["H"]))
        return u_from_H(self.body, .455)

    def coverage_limit(self, R):
        """the neckline may not pass the chest apex line, minus a margin; on a flat chest it may not pass the xiphoid. Coverage-aware: applied before anything is built, reported, and a hard stop: there is no key that opens it further."""
        body = self.body; cv = self.g.get("coverage") or {}; lim = cons()["coverage"]
        apex_u = None
        if body.has_bust:
            a = (body.apex("l") + body.apex("r")) / 2
            planes = np.array([(a - body.c[i]) @ body.nrm[i] for i in range(body.n)]); i_a = int(np.argmin(np.abs(planes)))
            apex_u = i_a / (body.n - 1)
            j = int(round(FRONT / 5.0)); c = body.c + body.zax * R[:, j][:, None]; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
            depth_at_apex = float(s[body.i_notch] - np.interp(apex_u, np.linspace(0, 1, body.n), s))
            return max(.1, depth_at_apex - float(lim["above_apex_hu"])), apex_u
        i_x = body.i_station(5.8); j = int(round(FRONT / 5.0)); c = body.c + body.zax * R[:, j][:, None]; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
        return float(s[body.i_notch] - s[i_x]), None

    def make_torso(self, clouds):
        g = self.g; body = self.body; R = _cloth_field(body, g)
        R = apply_clouds(body.c, body.xax, body.zax, body.nrm, R, clouds, body.ths, float(g.get("step", cons()["layer_step"])))
        R0_for_ties = R
        P = _grid_from_polar(body, R); B = _grid_from_polar(body, body.Rb)
        # legs only count as in front of the torso cloth once the thigh is really lifted across it (a seated lap): a standing hip is the root of the leg, not an occluder of a bodice hem
        lifted = [s for s in ("l", "r") if float((body.j3[f"kn_{s}"] - body.j3[f"hip_{s}"]) @ body.frames["pelvis"][:, 1]) > -.55 * float(np.linalg.norm(body.j3[f"kn_{s}"] - body.j3[f"hip_{s}"]))]
        encl = {"torso"} | ({"leg_l", "leg_r"} if g.get("skirt") else {f"leg_{s}" for s in ("l", "r") if s not in lifted})
        t = Tube("torso", body, P, body.c, B, "torso", encl)
        # neckline (coverage-aware: the depth is limited by the chest apex)
        nl = dict(g.get("neckline") or {}); dep = float(nl.get("depth", .2))
        limit, apex_u = self.coverage_limit(R); self.apex_u = apex_u; self.neck_limit = limit
        if dep > limit:
            self.report["clamped"]["neckline.depth"] = {"asked": round(dep, 3), "used": round(limit, 3), "why": "the neckline may not pass the chest apex line"}
            nl["depth"] = limit; g["neckline"] = nl
        self.u_top_fn, self.du_front = neckline_fn(body, g, R)
        if g.get("torso_only_below_waist"):
            u_w = self.u_waist if self.u_waist is not None else u_of_landmark(body, g, "waist")
            self.u_top_fn = lambda th: u_w
        u_hem0 = self.hem_u(); self.u_hem = u_hem0
        # raised arms ride the hem up on that side (book [C] p42-43: raised_arm_hem_rise_hu [0.15, 0.35])
        rise_l = self.hem_rise("l"); rise_r = self.hem_rise("r")
        def u_hem(th):
            w = math.cos(math.radians(th))           # + on the character's left
            return u_hem0 + (rise_l if w > 0 else rise_r) * abs(w) ** 1.5
        ths = np.linspace(TH0, TH0 + 360, 361)
        top = np.c_[ths, [self.u_top_fn(float(x)) for x in ths]]; bot = np.c_[ths[::-1], [u_hem(float(x)) for x in ths[::-1]]]
        reg = Polygon(np.r_[top, bot]).buffer(0)
        # sleeveless: armhole holes
        holes = []
        if not g.get("sleeves") or g["sleeves"] == "none":
            ah = g.get("armhole") or {}
            d = float(ah.get("depth", .2)); w = float(ah.get("width", 44))
            for s in ("l", "r"):
                h = armhole_uv(body, g, s, d, w); holes.append(h)
                reg = reg.difference(h)
        self.holes = holes
        # front opening / wrap: panels (closures later)
        panels = self.torso_panels(reg, t, R)
        self.add_tube(t, panels); self.t_torso = t; self.R_torso = R
        return R

    def hem_rise(self, side):
        elev = float(self.body.rig.get("girdle", {}).get(side, 0.0)); lim = self.g.get("hem_rise", cons()["raised_arm_hem_rise_hu"])
        lo, hi = lim if isinstance(lim, list) else (lim, lim)
        return float((lo + (hi - lo) * .5) * elev / max(1.0, self.body.s_i[-1]))

    def torso_panels(self, reg, t, R):
        """split the torso cloth into construction panels (TEMPLATES G1/G2/G5). Each panel knows its surface region; the seams between them are surface curves."""
        g = self.g; body = self.body; closure = g.get("closure") or {}; panels = []
        cons_ = g.get("construction", "fitted")
        cl_kind = closure.get("kind", "none"); overlap = float(closure.get("overlap", 0)) * 360.0 / (2 * math.pi)  # overlap as hu on the surface -> degrees at about 1 hu radius
        # back seam at the side panels; centre front / wrap handled here
        if cons_ == "wrap":
            # left over right (book: kimono left over right, costumes layering_order kimono p19-23): the top panel reaches the far side; a diagonal edge from the neck to the waist
            u_w = self.u_waist if self.u_waist is not None else self.u_hem
            u_n = self.u_top_fn(FRONT) ; t_side = FRONT + (overlap or 34.0)
            edge = np.c_[np.linspace(FRONT - 8, t_side, 16), np.linspace(u_n + .0, u_w, 16)]
            ths = np.linspace(TH0, TH0 + 360, 361)
            # over panel: everything except the far-side region in front of the edge
            under_tail = Polygon(np.r_[edge, [[t_side + .5, u_w], [t_side + .5, u_n], [FRONT - 8, u_n]]]).buffer(0)
            over_ = reg.difference(under_tail); under = reg
            panels.append({"name": "under", "region": under, "z": 0})
            panels.append({"name": "over", "region": over_, "z": 1, "edge": edge.tolist()})
            self.seams.append({"tube": "torso", "kind": "wrap_edge", "uv": edge.tolist(), "w": 1.0})
            self.closures.append({"kind": "wrap", "uv": [t_side - 2, u_w], "at": "wrap"})
            return panels
        panels.append({"name": "body", "region": reg, "z": 0})
        ths = np.linspace(TH0, TH0 + 360, 361)
        u_top = lambda th: self.u_top_fn(float(th))
        # side seams at the armhole direction (+-90 from centre front): follow the body's side from armhole to hem
        for s, th_s in (("l", 2.0), ("r", 178.0)):
            top = min(u_top(th_s), .985) if not self.holes else body.u_station(5.9) - .01
            us = np.linspace(self.u_hem + .002, top, 24)
            self.seams.append({"tube": "torso", "kind": "side_seam", "uv": np.c_[np.full_like(us, th_s), us].tolist(), "w": .7})
        # darts (TEMPLATES: fitted bodices shape through darts): bust dart from the side seam to the apex, waist dart below the apex. Only if the garment is fitted and there is a chest form or waist tie
        if cons_ in ("fitted", "corset", "princess") and self.body.has_bust and self.apex_u is not None and g.get("darts", True):
            for s, th_s in (("l", 1), ("r", -1)):
                t_apex = FRONT - th_s * 28.0
                dart_w = np.c_[np.linspace(t_apex - 2 * th_s, t_apex, 8), np.linspace(self.u_hem + .01, self.apex_u - .05, 8)]
                if self.u_hem < self.apex_u - .08:
                    self.seams.append({"tube": "torso", "kind": "dart", "uv": dart_w.tolist(), "w": .6})
                t_side = FRONT - th_s * 86.0
                sd = np.c_[np.linspace(t_side, t_apex - th_s * 6, 8), np.linspace(self.apex_u - .08, self.apex_u - .02, 8)]
                self.seams.append({"tube": "torso", "kind": "dart", "uv": sd.tolist(), "w": .55})
        if cons_ in ("corset",):   # boning channels run the length of the corset panels (book: corsetry not covered; construction estimated)
            for dth in (-58, -26, 26, 58):
                us = np.linspace(self.u_hem + .002, self.u_top_fn(FRONT + dth) - .002, 18)
                self.seams.append({"tube": "torso", "kind": "boning", "uv": np.c_[FRONT + dth + 2.0 * np.sin(np.linspace(0, math.pi, 18)), us].tolist(), "w": .6})
        if cons_ == "armor":   # breastplate and lames (TEMPLATES G6: 2-5 lames at joints, overlap .25; upper overlaps lower): the plates end at the waist, lames below it
            u_w = u_of_landmark(body, g, "waist"); N_l = int(g.get("lames", 3)); u_low = max(self.u_hem, body.u_station(2.4))
            us_l = np.linspace(u_w, u_low, N_l + 1)
            for k, (a, b) in enumerate(zip(us_l[:-1], us_l[1:])):
                up_u = np.linspace(TH0, TH0 + 360, 121); lame = np.c_[up_u, np.full_like(up_u, b)]
                self.seams.append({"tube": "torso", "kind": "lame", "uv": lame.tolist(), "w": .9})
            self.seams.append({"tube": "torso", "kind": "lame_top", "uv": np.c_[np.linspace(TH0, TH0 + 360, 121), np.full(121, u_w)].tolist(), "w": 1.0})
        # waist seam
        if self.u_waist is not None and g.get("skirt"):
            pass
        return panels

    def make_sleeve(self, side):
        g = self.g; body = self.body; S = g["sleeves"]; sl = S if isinstance(S, dict) else {"kind": S}
        cc, xa, za, Rc, Rr, part = limb_tube(body, g, side, "sleeve", self.cl(f"sleeve_{side}"))
        kind = sl.get("kind", "long")
        cap_n = 6; n1 = 26; nall = len(Rc)
        # sleeve length: figure out where on the upper-arm + forearm chain the cuff sits (TEMPLATES G1: cap=.25 upper arm, short=.5, elbow, three_q=.5 forearm, wrist)
        fracs = {"cap": .25, "short": .5, "elbow": 1.0, "three_q": 1.5, "wrist": 2.0, "long": 2.0}
        f = float(sl.get("frac", fracs.get(kind, 2.0)))
        u_end = (cap_n + (n1 - 1) * min(f, 1.0) + ((n1 - 1) * (f - 1) if f > 1 else 0)) / (nall - 1)
        if kind == "long" or f >= 2: u_end = (nall - 1 - 1) / (nall - 1)
        t = Tube(f"sleeve_{side}", body, _grid(cc, xa, za, Rc), cc, _grid(cc, xa, za, Rr), part, {part})
        reg = rect(TH0, TH0 + 360, 0.0, u_end)
        panels = [{"name": "sleeve", "region": reg, "z": 0}]
        self.add_tube(t, panels)
        self.seams.append({"tube": t.name, "kind": "armhole", "uv": np.c_[np.linspace(TH0, TH0 + 360, 73), np.full(73, cap_n / (nall - 1))].tolist(), "w": .85})
        self.edges[t.name + "_hem"] = {"tube": t.name, "uv": np.c_[np.linspace(TH0, TH0 + 360, 73), np.full(73, u_end)].tolist()}
        cu = sl.get("cuff", 0)
        if cu:
            uc = max(0.0, u_end - float(cu) / (float(np.linalg.norm(np.diff(cc, axis=0), axis=1).sum()) or 1))
            self.seams.append({"tube": t.name, "kind": "cuff", "uv": np.c_[np.linspace(TH0, TH0 + 360, 73), np.full(73, uc)].tolist(), "w": .8})
            t.cuff_u = uc

    def make_collar(self):
        g = self.g; body = self.body; c = g["collar"]; M = np.asarray(body.parts["neck"]["meshes"][0])
        h = float(c.get("height", .22))
        nr = M.shape[0]; centres = M.mean(axis=1)
        x0 = M[:, 0] - M[:, 18]; xa = x0 / np.linalg.norm(x0, axis=1, keepdims=True); z0 = M[:, 9] - M[:, 27]; z0 -= (z0 * xa).sum(1, keepdims=True) * xa; za = z0 / np.linalg.norm(z0, axis=1, keepdims=True)
        th = np.arange(N_TH) * 5.0; Rn = np.asarray([_polar_ring(M[i], centres[i], xa[i], za[i], th) for i in range(nr)])
        Rc = Rn + float(c.get("ease", .03)) + self.g["thickness"]
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(centres, axis=0), axis=1))]
        u_end = float(np.interp(h, s, np.linspace(0, 1, nr)))
        t = Tube("collar", body, _grid(centres, xa, za, Rc), centres, _grid(centres, xa, za, Rn), "neck", {"neck"})
        self.add_tube(t, [{"name": "collar", "region": rect(TH0, TH0 + 360, 0.0, u_end), "z": 2}])
        t.u_end = u_end

    def make_skirt(self):
        g = self.g; body = self.body; sk = g.get("skirt") or {}
        u_top = self.u_waist if self.u_waist is not None else body.u_station(4.0)
        # the length: the measured hem is 0.549 of height from the crown (DATA/costumes skirt_hem n=26); or by name
        H = body.height(); chain = float(np.linalg.norm(body.j3["crown"] - body.j3["neck"])) + float(body.s_i[-1])
        Lw = float(body.s_n - body.s_i[int(round(u_top * (body.n - 1)))])
        from_crown = chain - float(body.s_i[-1]) + Lw
        want = sk.get("to", "H")
        frac_map = cons()["skirt_lengths"]
        if want == "H": frac = float(sk.get("H", .549))
        else: frac = frac_map.get(want, .549)
        hem_len = max(.4, frac * H - from_crown)
        drape_seated = False
        if g.get("drape"):
            import drapery as DR
            drape_seated = DR.is_seated(body)
        if drape_seated:                     # the drape key: cloth resting on the thighs and falling off the knees instead of a ring tube along them
            P_g, cen, i_hip, tot = DR.seated_skirt(body, g, u_top, hem_len, self.cl("torso", "skirt", "leg_l", "leg_r"))
            g["_axis_v"] = 0.4
            t = Tube("skirt", body, P_g, cen, None, "torso", {"torso", "leg_l", "leg_r"})
        else:
            chain_ = skirt_tube(body, g, u_top, hem_len, self.cl("torso", "skirt", "leg_l", "leg_r"))
            cc, xa, za, Rc, i_hip, tot = chain_
            t = Tube("skirt", body, _grid(cc, xa, za, Rc), cc, None, "torso", {"torso", "leg_l", "leg_r"})
        t.u_hip = float(i_hip) / max(1, t.n - 1)
        ths = np.linspace(TH0, TH0 + 360, 361)
        reg = rect(TH0, TH0 + 360, 0.0, 1.0)
        # slit (adult builds only; capped above the knee so it stays a kick-pleat, not a hip slit: check garment.coverage)
        slit = sk.get("slit") or g.get("slit")
        if slit and is_adult(body.F):
            th_s = FRONT + (float(slit.get("at", -48))); w = float(slit.get("width", 6))
            h = min(float(slit.get("height", .22)), cons()["coverage"]["slit_max_u"])
            reg = reg.difference(Polygon([(th_s - w, 1.01), (th_s + w, 1.01), (th_s, 1.0 - h)]))
        panels = [{"name": "skirt", "region": reg, "z": 0}]
        self.add_tube(t, panels)
        if self.t_exists("torso"): self.seams.append({"tube": "torso", "kind": "waist_seam", "uv": np.c_[np.linspace(TH0, TH0 + 360, 181), np.full(181, self.u_hem)].tolist(), "w": .55})
        self.t_skirt = t; self.report["hem_frac_H"] = round((from_crown + tot) / H, 3)
        self.edges["hem"] = {"tube": "skirt", "uv": np.c_[np.linspace(TH0, TH0 + 360, 73), np.full(73, 1.0)].tolist()}
        if sk.get("pleats"):
            nP = int(sk["pleats"].get("n", 24)); u0 = float(sk["pleats"].get("from", .05))
            for k in range(nP):
                th = TH0 + 360.0 * (k + .5) / nP
                tw = float(body.rig.get("depth", 0) if False else 0)
                us = np.linspace(u0, 1.0, 14)
                self.seams.append({"tube": "skirt", "kind": "pleat", "uv": np.c_[np.full_like(us, th) + us * tw, us].tolist(), "w": .75})

    def make_trousers(self):
        g = self.g; body = self.body; tr = g.get("trousers") or {}
        for s in ("l", "r"):
            cc, xa, za, Rc, Rr, part = limb_tube(body, g, s, "leg", self.cl(f"leg_{s}", "skirt"))
            t = Tube(f"leg_{s}", body, _grid(cc, xa, za, Rc), cc, _grid(cc, xa, za, Rr), part, {part, "torso"})   # the seat of the trousers: cloth goes over the pelvis mass, so the torso skin never reads as in front of the leg tube
            n1 = 26; hem = tr.get("hem", "ankle")
            u_end = {"ankle": 1.0 - 1.5 / (len(cc) - 1), "cuff": 1.0 - 3 / (len(cc) - 1), "knee": 25.0 / (len(cc) - 1)}.get(hem, 1.0)
            reg = rect(TH0, TH0 + 360, 0.0, u_end)
            self.add_tube(t, [{"name": "leg", "region": reg, "z": 0}])
            self.edges[f"leg_{s}_hem"] = {"tube": t.name, "uv": np.c_[np.linspace(TH0, TH0 + 360, 73), np.full(73, u_end)].tolist()}
            # outseam + inseam
            for th, kd in ((0.0, "outseam"), (180.0, "inseam")):
                us = np.linspace(0.02, u_end, 30)
                self.seams.append({"tube": t.name, "kind": kd, "uv": np.c_[np.full_like(us, th), us].tolist(), "w": .55})

    def closure_marks(self):
        g = self.g; body = self.body; cl = g.get("closure") or {}; kind = cl.get("kind", "none")
        if kind == "none" or not self.t_exists("torso"): return
        side = cl.get("at", "cf")
        t = self.t_torso; th = {"cf": FRONT, "cb": TH0 + 360.0, "side": 2.0}.get(side, FRONT)
        u_t = self.u_top_fn(th) if side == "cf" else min(.97, self.u_top_fn(th))
        u_low = self.u_hem if self.u_hem > 0 else 0.0
        n_b = int(cl.get("n", 5)); span = max(.02, u_t - u_low)
        us = np.linspace(u_t - span * .1, u_low + span * .08, n_b)
        data = {"kind": kind, "side": side, "theta": th, "us": us.tolist()}
        if kind == "buttons":
            ov = float(cl.get("overlap", .05)) / max(.2, float(np.mean(self.R_torso[:, 18]) if False else .5))
            self.seams.append({"tube": "torso", "kind": "placket", "uv": np.c_[np.full(24, th - 3.2 * 1.0), np.linspace(u_t, u_low, 24)].tolist(), "w": .55})
            self.seams.append({"tube": "torso", "kind": "placket", "uv": np.c_[np.full(24, th + 3.2 * 1.0), np.linspace(u_t, u_low, 24)].tolist(), "w": .55})
            data["marks"] = [[float(th), float(u)] for u in us]
        elif kind == "zip":
            self.seams.append({"tube": "torso", "kind": "zip", "uv": np.c_[np.full(30, th), np.linspace(u_t, u_low, 30)].tolist(), "w": .9})
        elif kind == "laces":
            m = n_b + 3; us2 = np.linspace(u_t - .01, u_low + .012, m); d = float(cl.get("half_width", 5.0))
            zig = []
            for k, u in enumerate(us2): zig.append([th + (d if k % 2 else -d), float(u)])
            self.seams.append({"tube": "torso", "kind": "laces", "uv": zig, "w": .75})
            self.seams.append({"tube": "torso", "kind": "panel_edge", "uv": np.c_[np.full(20, th - d), np.linspace(u_t, u_low, 20)].tolist(), "w": .8})
            self.seams.append({"tube": "torso", "kind": "panel_edge", "uv": np.c_[np.full(20, th + d), np.linspace(u_t, u_low, 20)].tolist(), "w": .8})
        data["u_top"] = float(u_t); data["u_low"] = float(u_low)
        self.closures.append(data)

    def lapel_region(self, width_u):
        """a lapel/collar band folded back along the front neckline (TEMPLATES G2: 0.2-0.35 hu deep): a surface band, so it stays on the neckline in any pose"""
        ths = np.linspace(2, 178, 89); us = np.array([self.u_top_fn(float(x)) for x in ths])
        return Polygon(np.r_[np.c_[ths, us + .006], np.c_[ths[::-1], us[::-1] - width_u]]).buffer(0)

    def t_exists(self, name): return name in self.panels

    def ornament_marks(self):
        """ornaments (brooch, pendant) sit on the centre line, at the neckline dip unless told otherwise (SPEC 16: alignment)"""
        g = self.g
        if not self.t_exists("torso"): return
        for o in g.get("ornaments") or []:
            t = self.t_torso; u = self.u_top_fn(FRONT) - float(o.get("below", .012))
            self.ornaments.append({"kind": o.get("kind", "brooch"), "uv": [FRONT, float(u)], "r": float(o.get("r", .06))})

    def pattern_marks(self):
        """surface-following embroidery / patterns: motifs laid out in (theta, u), so a turned torso foreshortens them (SPEC 17)"""
        g = self.g; pat = g.get("pattern")
        if not pat: return
        out = []
        t_name = pat.get("tube", "torso")
        if not self.t_exists(t_name): return
        tube = [t for t in self.tubes if t.name == t_name][0]
        kind = pat.get("kind", "dots"); step_th = float(pat.get("step_theta", 18)); step_u = float(pat.get("step_u", .07))
        rg = pat.get("region", "panel")
        if rg == "neckline":
            # a band following the neckline
            ths = np.arange(FRONT - 86, FRONT + 87, step_th)
            for th in ths: out.append([float(th), float(self.u_top_fn(float(th)) - step_u * .8)])
        elif rg == "hem":
            ths = np.arange(TH0, TH0 + 360, step_th)
            for th in ths: out.append([float(th), float(.965 if t_name == "skirt" else self.u_hem + .04)])
        else:
            ths = np.arange(TH0, TH0 + 360, step_th); lo = float(pat.get("u0", .05)); hi = float(pat.get("u1", .95))
            k = 0
            for u in np.arange(lo, hi, step_u):
                for th in ths + (step_th / 2 if k % 2 else 0): out.append([float(th), float(u)])
                k += 1
        panel_reg = unary_union([p["region"] for p in self.panels[t_name]])
        out = [q for q in out if panel_reg.buffer(.0).contains(Point(q[0], q[1]))]
        self.pattern = {"tube": t_name, "kind": kind, "marks": out, "r": float(pat.get("r", .03))}

    # ------------------------------------------------- folds: gravity, tension, compression, tuck (the fold engine of phase 9 can replace these; they already sit on the surface)
    def make_folds(self):
        g = self.g; body = self.body; m = g["_mat"]; rng = self.rng; L = cons()["folds"]
        self.gathers = []
        if g.get("drape"):                   # Phase 9: folds planned from causes (drapery.py), the {tube, kind, uv} lines below stay the legacy path
            import drapery as DR
            DR.apply(self); return
        if self.t_exists("skirt") and not (g.get("skirt") or {}).get("pleats"):
            lo, hi = m.get("folds", [2, 4])
            n = int(rng.randint(int(lo), int(hi) + 1)) + 3
            for k in range(n):
                th = TH0 + rng.uniform(0, 360)
                us = np.linspace(rng.uniform(.18, .36), rng.uniform(.82, .98), 20)
                dt = rng.uniform(-3, 3)
                self.folds.append({"tube": "skirt", "kind": "hang", "uv": np.c_[th + dt * np.sin(us * 3) + us * rng.uniform(-3, 3), us].tolist()})
        if self.t_exists("torso") and g.get("tucked"):
            nG = int(cons()["tucked_gathers"][1] - 1); uu = self.u_hem
            for k in range(nG):
                th = FRONT + (k - (nG - 1) / 2) * 16.0
                us = np.linspace(uu + .03, uu + .11 + rng.uniform(-.01, .02), 8)
                self.folds.append({"tube": "torso", "kind": "tuck", "uv": np.c_[np.full_like(us, th) + (us - uu) * (k - (nG - 1) / 2) * 16.0, us].tolist()})
        # tension from the raised arms (pull pairs: book [C] table; 13 deg off the limb axis): underarm to chest
        if self.t_exists("torso"):
            for s, th in (("l", 12.0), ("r", 168.0)):
                e = float(body.rig.get("girdle", {}).get(s, 0.0))
                if e > .25:
                    us = np.linspace(body.u_station(6.8), body.u_station(5.2), 14)
                    self.folds.append({"tube": "torso", "kind": "tension", "uv": np.c_[th + (FRONT - th) * .5 * np.linspace(0, 1, 14), us].tolist()})
        # elbow creases on sleeves (DATA/costumes folds: 1 fold at 130-160 deg, 2 at 100-130, 2-3 below 100)
        for s in ("l", "r"):
            nm = f"sleeve_{s}"
            if not self.t_exists(nm): continue
            ang = self.elbow_angle(s); nF = 1 if ang > 130 else 2 if ang > 100 else 3
            if ang > 160: continue
            t = [q for q in self.tubes if q.name == nm][0]
            u_e = (6 + 25) / (t.n - 1)
            for k in range(nF):
                th = 180.0 + (k - (nF - 1) / 2) * 40.0
                arc = np.c_[np.linspace(th - 18, th + 18, 10), u_e + (k - (nF - 1) / 2) * .012 + .006 * np.sin(np.linspace(0, 3.1, 10))]
                self.folds.append({"tube": nm, "kind": "elbow", "uv": arc.tolist()})

    def elbow_angle(self, s):
        j = self.body.j3; a = j[f"sh_{s}"] - j[f"el_{s}"]; b = j[f"wr_{s}"] - j[f"el_{s}"]
        return float(np.degrees(np.arccos(np.clip((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1))))

    def report_fields(self):
        b = self.body; g = self.g
        return {"ease": round(g["ease"], 3), "thickness": round(g["thickness"], 3), "stiffness": g["stiffness"], "stretch": g["stretch"], "fit": g.get("fit"), "material": g.get("material"), "tubes": [t.name for t in self.tubes],
                "construction": g.get("construction", "fitted"), "chest_adult": b.adult, "chest_form": bool(b.has_bust), "chest_support": b.chest_spec["support"], "chest_compress": b.chest_spec["compress"]}


def silhouette(M):
    """union of every tube's visible surface: the garment's outer shape in screen space"""
    gs = []
    for t in M.tubes:
        reg = unary_union([p["region"] for p in M.panels[t.name]]); g = t.poly(reg, t.front)
        if g is not None: gs.append(g)
    return unary_union(gs).buffer(0) if gs else None


def _grid(cc, xa, za, R):
    th = np.radians(np.arange(N_TH + 1) * 5.0 + TH0); co, si = np.cos(th), np.sin(th)
    RR = np.c_[_roll(R), _roll(R)[:, :1]]
    return cc[:, None] + xa[:, None] * (co * RR)[..., None] + za[:, None] * (si * RR)[..., None]


# ===================================================================== torso construction report (SPEC 16): used by the guide op and the checks
def fold_items_for(st, it):
    """what a material_pass reads as this garment surface's folds: the drapery's ridge lines when the garment is draped, else its {id}_folds line item. -> item ids (possibly empty)"""
    g = it.get("garment") if isinstance(it.get("garment"), dict) else None
    gid = (g or {}).get("id") or (it.get("spec") or {}).get("garment") or (it.get("spec") or {}).get("owner")
    if not gid: return []
    known = {x["id"] for L in st.layers for x in L.items}
    for cand in (f"{gid}_drape_ridges", f"{gid}_folds"):
        if cand in known: return [cand]
    return []


def torso_construction(F, over=None, chest=None):
    """the sternum centre line, the rib cage rings and the chest forms in screen coordinates: a construction guide and the check's source of truth"""
    if not (F.get("meta", {}).get("rig")): raise BadOp("torso construction needs a rigged figure", 'draw it with {"op": "figure", "rig": {...}}')
    body = Body(F, over, chest)
    stern = body.sternum(); xy, z = body.project(stern)
    out = {"sternum": xy[0].tolist(), "sternum_depth": z[0].tolist(), "rings": {}, "chest": []}
    for k, st in (("rib", 6.0), ("armpit", 7.0), ("waist", 4.0), ("hip", 1.0)):
        i = body.i_station(st); ring = body.c[i][None] + body.ring_dirs(i) * body.Rb[i][:, None]; xy_r, z_r = body.project(ring)
        out["rings"][k] = xy_r[0].tolist()
    if body.has_bust:
        rib = body.Rb
        for s, ell in zip(("l", "r"), body.chest):
            c, A = ell
            ap = body.apex(s); ap_xy, _ = body.project(ap[None])
            c_xy, _ = body.project(c[None]); out["chest"].append({"side": s, "apex": ap_xy[0, 0].tolist(), "centre": c_xy[0, 0].tolist(), "attached": chest_attached(body, c, A)})
    out["adult"] = body.adult
    return out


def chest_attached(body, c, A):
    """a chest mass overlaps the rib-cage loft (its centre lies within 1.1 x radius of the loft surface in the ring plane at its height): a form that floats off the rib cage is a construction error"""
    i = int(np.argmin([abs((c - body.c[k]) @ body.nrm[k]) for k in range(body.n0)]))
    v = c - body.c[i]; v -= (v @ body.nrm[i]) * body.nrm[i]; ln = float(np.linalg.norm(v))
    d = v / ln if ln > 1e-6 else body.zax[i]
    th = math.degrees(math.atan2(d @ body.zax[i], d @ body.xax[i])) % 360.0
    M = body.M[i]; rib_r = float(_polar_ring(M, body.c[i], body.xax[i], body.zax[i], np.array([th]))[0])
    r = float(np.linalg.norm(A[:, 2]))
    return bool(ln < rib_r + r * 1.15)
