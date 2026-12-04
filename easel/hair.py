"""hair as constructed volume (Phase 14).

Hair is built on the head like a wig on a skull, in this order (the books' order, [A] p118 via NOTES_characters section 4 and T11):
  1 Scalp: the bald skull grown by a clearance (top/side/back), a hairline curve and a parting; the shell every surface point lies on
  2 Mass and silhouette: masses (cap, fringe halves, side curtains, back, tail, bun, ...) own their locks and are outlined as ONE contour;
    locks are cuts in a mass, not leaves stuck on it (the v1 fault: "the fringe is leafy and stiff")
  3 Tiers: primary masses, secondary clumps (divisions along the lock edges), selective accents (highlights, flyaways)
  4 Locks: a root on the scalp, a path over the shell, then free fall in WORLD space (gravity, wind, contact with skull and shoulders);
    thickness, cross-section, bend, curl, wave and taper are parameters. Every lock and mass outline is a real curves PATH
  5 Overlap: explicit z relations per lock and per mass, queried and edited (`hair_query`, hair.overlap)
Everything is a pure function of the head spec, so `update` on the head or on one lock rebuilds divisions, shades and highlights together.

Numbers. Volume per style: TEMPLATES/heads T11.1 (vol_top/side/back, read as estimates of H). Bang lock counts: DATA/costumes/hands_hair_accessories.json
lock_count_front_bangs 5.75 sd .96 (book). Ring highlight height: same file, ring_v_from_hair_top_over_top_to_chin .29 (book, n=3). Volume above the skull .083 (book, n=3).
Bang tip heights: T11.1 bang_tip_y. Ponytail tie heights and tail length: T11 (gather point y .30/.45/.62 of the skull). Drill-roll tiers 5.7 and tip ratio .475: costumes hair.drill_roll.
Everything else here (crescent bias, lock widths, thresholds) is `estimated` from reading the authored Vesna and Mira hair structure (examples/vesna/gen_authored.py) and tuned by eye.
"""
import math, zlib
import numpy as np
from shapely.geometry import LineString, MultiLineString, Point, Polygon
from shapely.ops import unary_union
from shapely import affinity
import curves as CV

DEG = math.pi / 180.0
SKULL_TOP, CY = -.5, -.1           # head units: crown of the bald skull; the equator of the cranium (HeadForm's cranium guide centre, construct.form_guides)
RING_V = .29                       # costumes hair.gloss_ring: the highlight band's height from the hair top, as a fraction of hair top to chin (book, n=3)

# vol_top, vol_side, vol_back in H (T11.1 estimates) by style
VOLUME = {"long_swept": (.085, .05, .06), "curtain": (.09, .05, .06), "bob": (.1, .08, .08), "short": (.07, .045, .05), "pixie": (.08, .05, .05), "spiky": (.1, .07, .08), "bun": (.05, .035, .045),
          "ponytail": (.075, .045, .05), "braids": (.06, .04, .05), "curly": (.18, .18, .18), "coily": (.3, .3, .28), "locs": (.08, .07, .08), "bald_fade": (.02, .015, .02)}
CANON_STYLE = {"long": "long_swept"}


def R3(yaw, pitch, roll):
    a, b, c = math.radians(yaw), math.radians(pitch), math.radians(roll)
    Ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(b), math.sin(b)], [0, -math.sin(b), math.cos(b)]])
    Rz = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    return Rz @ Rx @ Ry


def unit(v):
    v = np.asarray(v, float); n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v


def stable_hash(s): return zlib.crc32(str(s).encode())


# ============================================================================================== 1 the scalp
class Scalp:
    """the skull plus clearance, on which every root and surface path lies. lon: 0 forehead, +90 image right (head frame, before yaw); y: crown -.5, chin .5 (head frame)"""
    def __init__(s, at, H, yaw, pitch, roll, q, vol=(.08, .05, .06), hair=None):
        s.at, s.H, s.yaw, s.pitch, s.roll, s.q = np.asarray(at, float), float(H), float(yaw), float(pitch), float(roll), q; s.R = R3(s.yaw, s.pitch, s.roll); s.hair = hair or {}
        s.vt, s.vs, s.vb = [float(v) for v in vol]; s.ay = abs(s.yaw)
        s.hw = float(q["hw"]); s.rz_f = .36; s.rz_b = .455       # front and back depth of the cranium: HeadForm cranium guide rz .42, its back placed so a profile's back of head meets x -.475 (construct key outlines); estimated
        wind = s.hair.get("wind") or [0, 0]; s.wind = np.array([float(wind[0]), float(wind[1]) if len(wind) > 1 else 0.0, float(wind[2]) if len(wind) > 2 else 0.0])
        s.neck = float(q.get("neck_len", .364)); s.contact = s.hair.get("contact", True)
        s.shoulder_w = float(q.get("shoulder_w", .78 if q.get("sex") == "f" else .96))

    # ---- the surface
    def radii(s, cs):
        return s.hw + s.vs, (CY - SKULL_TOP) + s.vt, (s.rz_f + s.vs * .8) if cs > 0 else (s.rz_b + s.vb)

    def top_y(s): return SKULL_TOP - s.vt

    def surf(s, lon, y, lift=0.0):
        """the point at longitude lon and height y (head frame) lifted off the clearance shell"""
        a = lon * DEG; sn, cs = math.sin(a), math.cos(a); rx, ry, rz = s.radii(cs)
        yy = max(y, CY - ry + 1e-4)
        k = math.sqrt(max(0.0, 1 - ((yy - CY) / ry) ** 2)) if yy < CY else 1.0
        dn = max(0.0, yy - CY); kd = 1 - .12 * min(1.0, dn / .6)
        return np.array([(rx * k + lift) * kd * sn, yy, (rz * k + lift) * kd * cs])

    def normal(s, P):
        """outward normal at a point of the shell (head frame): an ellipsoid's above the equator, the cylinder's below"""
        P = np.asarray(P, float); cs = 1 if P[2] > 0 else -1; rx, ry, rz = s.radii(cs)
        ny = (P[1] - CY) / ry ** 2 if P[1] < CY else 0.0
        return unit([P[0] / rx ** 2, ny, P[2] / rz ** 2])

    def to_world(s, P3): return np.asarray(P3, float) @ s.R.T

    def to_head(s, W): return np.asarray(W, float) @ s.R

    def scr(s, W): return s.at + s.H * np.asarray(W)[..., :2]

    def view_lon(s): return -s.yaw        # the longitude facing the viewer

    def soft_clamp(s, lon, y=0.0):
        """a front lock is kept on the visible side of the head: the far part is squeezed toward the limb instead of folding behind it"""
        d = (lon + s.yaw + 180) % 360 - 180; lim = 84.0
        if abs(d) <= lim - 8: return lon
        sg = 1 if d > 0 else -1; over = abs(d) - (lim - 8)
        return lon - sg * (abs(d) - ((lim - 8) + 8 * (1 - math.exp(-over / 12))))

    def visible(s, lon, y, margin=.02):
        P = s.surf(lon, y); n = s.normal(P); return float((n @ s.R.T)[2]) > margin

    # ---- free fall in world space
    def inside(s, W):
        """how far a point is inside the hair shell (world). >0 inside, head units"""
        P = s.to_head(W); cs = 1 if P[2] > 0 else -1; rx, ry, rz = s.radii(cs)
        if P[1] > CY + .35: return -1.0
        r = math.sqrt((P[0] / rx) ** 2 + (P[2] / rz) ** 2 + (min(0.0, P[1] - CY) / ry) ** 2)
        return (1 - r) * rx

    def push_out(s, W):
        d = s.inside(W)
        if d <= 0: return W
        P = s.to_head(W); return (P + s.normal(P) * (d + .003)) @ s.R.T

    def shoulder_y(s, x):
        """the top of the shoulders in posed head units (from portrait._bust: notch .5+neck_len, trapezius to the deltoid; estimated for shapes the head op does not draw itself)"""
        notch = .5 + s.neck
        return float(np.interp(abs(x), [0, .24, .36, s.shoulder_w * .78, s.shoulder_w, 2.4], [notch + .08, notch - .03, notch - .06, notch + .13, notch + .3, notch + 3]))

    def fall(s, p0, d0, f):
        """continue a lock past the point where it leaves the scalp. f: len, stiff, grav, flow (head-frame preference vector), front (bool: lies over the body)"""
        L = float(f["len"]); ds = .022; p = np.array(p0, float); d = unit(d0); n = max(2, int(L / ds)); out = []; stiff = float(f.get("stiff", .32)); grav = float(f.get("grav", 1.0)); flow = np.asarray(f.get("flow", [0, 0, 0]), float)
        phase = float(f.get("phase", 0.0)); touched = None; front = bool(f.get("front"))
        for i in range(n):
            u = i / (n - 1); W_ = s.wind * (.3 + .9 * u) * (1 + .22 * math.sin(phase + u * 9.0))
            target = unit(np.array([0, grav, 0]) + flow * (1 - u) + W_)
            k = min(1.0, ds / max(stiff, .02)); d = unit(d + (target - d) * k); p = p + d * ds
            p = s.push_out(p)
            if s.contact and front:
                y_ = s.shoulder_y(p[0])
                if p[1] > y_:
                    if touched is None: touched = p.copy()
                    if p[1] - y_ < .18:     # the shoulder nudges the lock outward along its slope, then it falls over the chest
                        p[0] += (1 if p[0] > 0 else -1) * .004 * (1 - (p[1] - y_) / .18)
                        d = unit(d + np.array([(1 if p[0] > 0 else -1) * .05, -.02, .06]))
            out.append(p.copy())
        return np.array(out), touched


# ============================================================================================== small geometry
def catmull(P, n=14):
    P = np.asarray(P, float)
    if len(P) < 3: return P
    Q = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]]); out = []
    for i in range(len(Q) - 3):
        p0, p1, p2, p3 = Q[i], Q[i + 1], Q[i + 2], Q[i + 3]
        for t in np.linspace(0, 1, n, endpoint=False):
            out.append(.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(P[-1]); return np.array(out)


def resample(P, n):
    P = np.asarray(P, float); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    if d[-1] < 1e-9: return np.repeat(P[:1], n, axis=0)
    t = np.linspace(0, d[-1], n)
    return np.column_stack([np.interp(t, d, P[:, i]) for i in range(P.shape[1])])


def normals2(P):
    T = np.gradient(P, axis=0); T = T / (np.linalg.norm(T, axis=1, keepdims=True) + 1e-9)
    return T, np.c_[-T[:, 1], T[:, 0]]


def polys(g):
    if g is None or g.is_empty: return []
    if g.geom_type == "Polygon": return [g]
    return [p for p in getattr(g, "geoms", []) if p.geom_type == "Polygon"]


def lines(g):
    if g is None or g.is_empty: return []
    if g.geom_type == "LineString": return [g]
    return [p for p in getattr(g, "geoms", []) if p.geom_type == "LineString"]


def _node(i, p, hin, hout, join):
    v = lambda h: None if h is None else [round(float(h[0]), 3), round(float(h[1]), 3)]
    return {"id": i, "p": [round(float(p[0]), 3), round(float(p[1]), 3)], "in": v(hin), "out": v(hout), "join": join}


def smooth_nodes(P, ids, corners=(), closed=False):
    """PATH nodes through the points: a tangent from the neighbours, handles a third of the chord each side (uniform Catmull-Rom overshoots on uneven spacing, which a lock's tip spacing is); a corner keeps one-sided tangents"""
    P = np.asarray(P, float); n = len(P); out = []; seen = {}
    for i in range(n):
        ip, inx = (i - 1) % n if closed or i > 0 else i, (i + 1) % n if closed or i < n - 1 else i
        chain_in = P[i] - P[ip]; chain_out = P[inx] - P[i]; di, do = float(np.linalg.norm(chain_in)), float(np.linalg.norm(chain_out))
        if i in corners or (not closed and (i == 0 or i == n - 1)):
            hin = unit(-chain_in) * di / 3 if di > 1e-6 else None; hout = unit(chain_out) * do / 3 if do > 1e-6 else None
            if not closed and i == 0: hin = None
            if not closed and i == n - 1: hout = None
            join = "corner"
        else:
            t = unit(chain_out / max(do, 1e-6) + chain_in / max(di, 1e-6)); hin = -t * di / 3; hout = t * do / 3; join = "smooth"
        nid = ids[i]; seen[nid] = seen.get(nid, 0) + 1
        if seen[nid] > 1: nid = f"{nid}_{seen[nid]}"
        out.append(_node(nid, P[i], hin, hout, join))
    return out


def lock_path(a, b, ustations, name="n"):
    """the closed PATH of a ribbon: named nodes down edge a, the tip, back up edge b. a and b are dense arrays of the same length (root first)"""
    n = len(a) - 1; idx = sorted(set(int(round(u * n)) for u in ustations) | {0, n})
    A = a[idx]; B = b[idx[:-1]] if np.allclose(a[n], b[n], atol=.05) else b[idx]        # a blunt cut lock ends in two corners
    P = np.vstack([A, B[::-1]])
    tipped = len(B) == len(A) - 1
    ids = [f"a{i}" for i in range(len(A) - (1 if tipped else 0))] + (["tip"] if tipped else []) + [f"b{i}" for i in range(len(B) - 1, -1, -1)]
    corners = {0, len(A) - 1, len(P) - 1} | (set() if tipped else {len(A)})
    return {"type": "path", "fill_rule": "nonzero", "subpaths": [{"closed": True, "nodes": smooth_nodes(P, ids, corners, closed=True)}]}


def open_path(P, stations=None, ids=None):
    P = np.asarray(P, float); n = len(P) - 1
    idx = sorted(set(int(round(u * n)) for u in ((np.linspace(0, 1, 7) if stations is None else stations))) | {0, n}); Q = P[idx]
    return {"type": "path", "fill_rule": "nonzero", "subpaths": [{"closed": False, "nodes": smooth_nodes(Q, [f"n{i}" for i in range(len(Q))] if ids is None else ids)}]}


def path_poly(p, tol=.25):
    g = CV.to_shapely(CV.normalize(p), tol); return g if g is not None else Polygon()


def ring_path(g, corner_deg=38.0, tol=.32):
    """shapely -> a Bezier PATH fitted to its rings, sharp where the outline turns at a tip or a notch"""
    subs = []
    for p in polys(g):
        for ring in [p.exterior] + list(p.interiors):
            pts = np.array(ring.coords)
            if len(pts) < 6: continue
            fp = CV.fit_points(pts[:-1].tolist(), closed=True, tol=tol, corner_deg=corner_deg)
            subs += fp["subpaths"]
    for i, sp in enumerate(subs):
        sane_handles(sp)
        for j, n in enumerate(sp["nodes"]): n["id"] = f"s{i}_{j}"
    return {"type": "path", "fill_rule": "evenodd", "subpaths": subs}


def sane_handles(sp):
    """a fitted cubic can come back with a wild handle on a near-degenerate run; a handle is held to a sensible share of the chord beside it"""
    N = sp["nodes"]; n = len(N)
    for i, nd in enumerate(N):
        p = np.array(nd["p"]); nxt = np.array(N[(i + 1) % n]["p"]); prv = np.array(N[(i - 1) % n]["p"])
        for key, other in (("out", nxt), ("in", prv)):
            h = nd.get(key)
            if h is None: continue
            L_ = float(np.linalg.norm(other - p)); hv = np.array(h, float); hn = float(np.linalg.norm(hv))
            if hn > L_ * 1.1 and hn > 1e-6: nd[key] = (hv / hn * L_ * .34).round(3).tolist()


def tapered(P, half, st=None):
    """a closed ribbon path around a polyline with the half widths given at each point (tips join at the ends)"""
    P = np.asarray(P, float); T, N = normals2(P); half = np.asarray(half, float)
    a = P + N * half[:, None]; b = P - N * half[:, None]
    a[0] = b[0] = P[0]; a[-1] = b[-1] = P[-1]
    return lock_path(a, b, np.linspace(0, 1, 9) if st is None else st)


# ============================================================================================== 2 a lock: root, path, free fall, shape
DEFAULT_LOCK = {"w": .1, "thick": .3, "twist": 0.0, "bend": 0.0, "curl": 0.0, "curl_p": 3.0, "wave": 0.0, "wave_n": 0.0, "wave_ph": 0.0, "root": .62, "belly": .3, "tip": 1.15, "bias": .0, "lift_root": 0.0, "end": 1.0}


def profile(u, root, belly, tip, end_w=0.0):
    """the lock's width along its length (peak 1): full from the root, swelling to a belly, a long taper to a sharp tip; root is what gives a lock its fat, attached look"""
    u = np.asarray(u, float); belly = max(belly, .04)
    up = root + (1 - root) * np.sin(np.clip(u / belly, 0, 1) * math.pi * .5) ** 1.5
    down = np.clip((1 - u) / (1 - belly), 0, 1) ** max(tip, .1)
    return np.where(u < belly, up, end_w + (1 - end_w) * down)


def apply_shape(S2, L, lock):
    """bend, curl and wave act on the projected centreline: heading is integrated so the root stays where it is"""
    n = len(S2); u = np.linspace(0, 1, n); P = np.array(S2, float); bend, curl = float(lock["bend"]), float(lock["curl"])
    if abs(bend) > 1e-6 or abs(curl) > 1e-6:
        d = np.gradient(P, axis=0); h = np.unwrap(np.arctan2(d[:, 1], d[:, 0])); ds = np.hypot(d[:, 0], d[:, 1])
        h2 = h + bend * u * 1.2 + curl * u ** float(lock["curl_p"])
        step = np.c_[np.cos(h2) * ds, np.sin(h2) * ds]
        P = P[0] + np.vstack([[0, 0], np.cumsum((step[:-1] + step[1:]) * .5, axis=0)])
    if lock["wave"] and lock["wave_n"]:
        T, N = normals2(P); ramp = np.clip(u / .18, 0, 1)
        P = P + N * (float(lock["wave"]) * L * ramp * np.sin(2 * math.pi * float(lock["wave_n"]) * u + float(lock["wave_ph"])))[:, None]
    return P


def solve_lock(FR, lock, mass):
    """root + surface path + free fall -> world centreline (N,3), screen centreline (N,2), visible half-widths (N)"""
    H = FR.H; ctrl = [list(c) for c in lock.get("ctrl") or []]
    if mass.get("clamp"):
        ctrl = [[FR.soft_clamp(c[0], c[1]), c[1], c[2]] for c in ctrl]
    if mass.get("clamp") or mass.get("region") == "side":      # near the limb a curl or wave folds the lock over itself: keep them to the facing part of the head
        k_ = max(.15, 1 - max(0.0, FR.ay - 34) / 40.0)
        lock = dict(lock, curl=float(lock["curl"]) * k_, wave=float(lock["wave"]) * k_, bend=float(lock["bend"]) * k_)
    if lock.get("world") is not None:   # a lock authored in posed space (a tail after its tie, a bun's wrap): it does not lie on the shell
        surf_w = np.asarray(lock["world"], float); C = FR.to_head(surf_w)
    elif lock.get("head") is not None:
        C = np.asarray(lock["head"], float); surf_w = FR.to_world(C)
    else:
        C = np.array([FR.surf(*c) for c in ctrl]); surf_w = FR.to_world(C)
    W = catmull(surf_w, 12) if len(surf_w) > 2 else surf_w; root3 = C[0]
    touched = None; n_surf = len(W)
    if lock.get("free"):
        fp, touched = FR.fall(W[-1], W[-1] - W[-2], lock["free"])
        W = np.vstack([W, fp])
    if float(lock.get("end", 1.0)) < 1.0:
        W = W[:max(4, int(len(W) * float(lock["end"])))]
    n_samp = 90 if lock["wave"] or lock["curl"] else 64
    W = resample(W, n_samp); S = FR.scr(W); L = float(np.sum(np.hypot(*np.diff(S, axis=0).T))) / H
    S2 = apply_shape(S, L, lock) if (lock["bend"] or lock["curl"] or lock["wave"]) else S
    u = np.linspace(0, 1, n_samp)
    prof = profile(u, float(lock["root"]), float(lock["belly"]), float(lock["tip"]), float(lock.get("end_w", 0.0)))
    # visible width of a flattened cross-section: the band across the lock seen against the view; never below its thickness
    T3 = np.gradient(W, axis=0); T3 = T3 / (np.linalg.norm(T3, axis=1, keepdims=True) + 1e-9)
    hw = (W @ FR.R)                      # head-frame points, to read the shell normal under the lock
    nrm = np.array([FR.normal(p) for p in hw]) @ FR.R.T
    B = np.cross(nrm, T3); Bxy = np.clip(np.linalg.norm(B[:, :2], axis=1), 0, 1)
    tw = float(lock.get("twist", 0.0)) * u
    th = float(lock["thick"]); vis = np.sqrt((Bxy * np.cos(tw)) ** 2 + (th * (1 - Bxy ** 2 + np.abs(np.sin(tw)))) ** 2)
    vis = np.clip(vis, max(th, .28), 1.0)
    half = .5 * float(lock["w"]) * H * prof * vis
    return dict(world=W, cen=S2, half=half, u=u, root3=root3, root=S2[0], tip=S2[-1], touched=touched, nrm=nrm, L=L, length=L)


def lock_edges(sol, lock):
    S, half = sol["cen"], sol["half"]; T, N = normals2(S); bias = float(lock["bias"])
    a = S + N * (half * (1 + bias))[:, None]; b = S - N * (half * (1 - bias))[:, None]
    return a, b


# ============================================================================================== 3 masses and the model
def _lock(id, ctrl, **kw):
    d = dict(DEFAULT_LOCK, id=id, ctrl=ctrl); d.update(kw); return d


def _mass(id, region, locks=(), layer="front", tone="hair", tier="primary", **kw):
    return dict(id=id, region=region, locks=list(locks), layer=layer, tone=tone, tier=tier, **kw)


def seeded(key, seed=0):
    return np.random.RandomState(stable_hash(key) % (2 ** 31 - 1) ^ int(seed))


def ctx_of(FR, hair):
    return dict(part=float(hair.get("part", 0.0)), length=float(hair.get("length", 1.0)), seed=int(hair.get("seed", 0)), near=(-1 if FR.yaw >= 0 else 1), wind=FR.wind)


def apply_overrides(masses, hair):
    """per-lock and per-mass parameter edits: hair.locks = {lock_id: {...}}, hair.masses = {mass_id: {...}}"""
    L_ = hair.get("locks") or {}; M_ = hair.get("masses") or {}
    for m in masses:
        if m["id"] in M_:
            m.update({k: v for k, v in M_[m["id"]].items() if k not in ("locks",)})
        m["locks"] = [dict(k, **L_.get(k["id"], {})) for k in m.get("locks", [])]
        gw = float(hair.get("lock_w", 1.0))
        if gw != 1.0:
            for k in m["locks"]: k["w"] = float(k["w"]) * gw
    return masses


def build(FR, hair, style_fn, name="hair", face=None):
    """the whole model for one head in one view (a pure function of the spec)"""
    ctx = ctx_of(FR, hair); style = style_fn(FR, ctx)
    masses = apply_overrides(style["masses"], hair)
    # past the turn, the far half of a parted fringe has rounded the head: drawing it squeezed at the limb reads as a ragged edge
    if FR.ay > 54:
        far = 1 if FR.yaw >= 0 else -1; keep = []
        for m in masses:
            if m["region"] == "fringe" and m.get("clamp") and m["id"] in ("fringe_l", "fringe_r") and (m["id"] == "fringe_r") == (far > 0): continue
            if m["region"] == "fringe" and m.get("clamp"): m["locks"] = [k for k in m["locks"] if float(np.mean([c[0] for c in k["ctrl"]])) * far < 42.0 or k.get("tier") == "primary"]
            keep.append(m)
        masses = keep
    masses = [m for m in masses if m.get("locks") or m.get("kind") in ("cap", "puff", "shell")]
    apply_order(masses, hair.get("overlap"))
    model = dict(H=FR.H, face_poly=face, style=hair.get("style"), masses=[], hairline=style.get("hairline"), ear_hidden=style.get("ear_hidden", False), ring=style.get("ring", True), overlaps=[], tiers={"primary": 0, "secondary": 0, "accent": 0}, contacts=[], roots={}, vol=[FR.vt, FR.vs, FR.vb])
    for m in masses: build_mass(FR, m, model)
    apply_mass_order(model, hair.get("overlap"))
    relations(model)
    silhouette(model, FR)
    accents(FR, model, style, hair, ctx)
    for m in model["masses"]:
        for k in m["locks"]: model["tiers"][k.get("tier", "secondary")] += 1
        if m.get("kind") == "puff": model["tiers"]["secondary"] += max(1, len(m.get("lobe_list", [])) // 6)
        model["tiers"]["primary"] += 1
    return model


def apply_order(masses, overlap):
    """lock-level overlap edits inside one mass: [["fr_b", "over", "fr_a"], ...] reorders the z of the locks; mass-level ones are applied later"""
    if not overlap: return
    for rel in overlap:
        a, verb, b = rel[0], rel[1], rel[2]
        for m in masses:
            ids = [k["id"] for k in m.get("locks", [])]
            if a in ids and b in ids:
                up, dn = (a, b) if verb == "over" else (b, a)
                L = m["locks"]; i_up, i_dn = ids.index(up), ids.index(dn)
                if i_up < i_dn: L.insert(i_dn, L.pop(i_up))


def apply_mass_order(model, overlap):
    if not overlap: return
    ids = [m["id"] for m in model["masses"]]
    for rel in overlap:
        a, verb, b = rel[0], rel[1], rel[2]
        if a in ids and b in ids:
            up, dn = (a, b) if verb == "over" else (b, a)
            i_up, i_dn = ids.index(up), ids.index(dn)
            if i_up < i_dn:
                mm = model["masses"]; mm.insert(i_dn, mm.pop(i_up)); ids = [m["id"] for m in mm]


def build_mass(FR, m, model):
    H = FR.H
    if m.get("kind") == "cap":
        g = cap_region(FR, m)
        path = ring_path(g, corner_deg=46.0, tol=.26)
        out = dict(m, poly=g, path=path, locks=[]); model["masses"].append(out); return
    if m.get("kind") == "puff": return build_puff(FR, m, model)
    if m.get("kind") == "braid": return build_braid(FR, m, model)
    if m.get("kind") == "shell":
        g = shell_region(FR, m["y_max"])
        out = dict(m, poly=g, path=ring_path(g, corner_deg=52.0), locks=[]); model["masses"].append(out); return
    done = []
    for lk in m["locks"]:
        if m["region"] in ("side", "back") and not lk.get("keep_root") and lk["root"] > .22: lk = dict(lk, root=.2)     # a root under the cap must not stand wider than the cap's edge (the v1 'tab' fault)
        sol = solve_lock(FR, lk, m); a, b = lock_edges(sol, lk); nst = int(9 + 5 * float(lk.get("wave_n", 0)) + 3 * abs(float(lk.get("curl", 0))))
        n_ = min(nst, 26); P_ = lock_path(a, b, np.r_[0, np.linspace(.08, 1, n_ - 1) ** 1.05]); poly = path_poly(P_).buffer(0)
        if lk.get("kind") == "rope": poly = poly.buffer(0)
        if poly.is_empty: continue
        k2 = dict(lk, sol=sol, a=a, b=b, path=P_, poly=poly)
        model["roots"][lk["id"]] = dict(root=[float(x) for x in sol["root"]], root3=[float(x) for x in sol["root3"]], mass=m["id"])
        if sol["touched"] is not None: model["contacts"].append(dict(lock=lk["id"], at=(FR.at + FR.H * sol["touched"][:2]).tolist()))
        done.append(k2)
    if not done: return
    extra = []
    if m.get("merge_shell"): extra.append(shell_region(FR, m.get("merge_shell")))
    g = unary_union([k["poly"] for k in done] + extra).buffer(.6).buffer(-.6)
    if m.get("kind") != "rope":       # ropes stay separate forms; everything else is one mass
        if g.geom_type != "Polygon": g = max(polys(g), key=lambda p: p.area)
        g = Polygon(g.exterior) if not m.get("keep_holes") else g
    path = ring_path(g, corner_deg=m.get("corner_deg", 40.0)) if len(done) > 1 or extra else done[0]["path"]
    model["masses"].append(dict(m, poly=g, path=path, locks=done))


def build_braid(FR, m, model):
    """a braid: the lock's centreline solved like any other, then a chain of overlapping S lobes along it, alternating sides (sectioned guides first: manga_big plaits_buns p111)"""
    H = FR.H; lk = m["locks"][0]; sol = solve_lock(FR, lk, m); C = sol["cen"]; N_ = len(C); w = float(lk["w"]) * H * .5; pitch = float(lk.get("pitch", .085)) * H
    arc = np.r_[0, np.cumsum(np.hypot(*np.diff(C, axis=0).T))]; L_ = arc[-1]; n_seg = max(3, int(L_ / pitch)); T, N = normals2(C); lobes = []
    u_keys = np.linspace(0, 1, n_seg + 1)
    for i in range(n_seg):
        u0, u1 = u_keys[i], u_keys[i + 1]; mid = (u0 + u1) / 2; sg = 1 if i % 2 else -1
        ix = int(mid * (N_ - 1)); ta = T[ix]; na = N[ix]; k_w = float(profile(mid, .75, .15, .55)) * max(float(np.interp(mid, [0, 1], [1.0, .55])), .55); wv = w * k_w
        P_ = pitch * .55; c_ = C[ix]
        L_pts = [(-1.0, .04), (-.5, .95), (.3, 1.08), (1.0, .28), (.3, -.08), (-.55, -.16)]
        ring = catmull(np.array([c_ + ta * P_ * t_ * 1.6 + na * sg * wv * n_ for t_, n_ in L_pts + [L_pts[0]]]), 8); pg = Polygon(ring).buffer(0)
        if pg.is_empty: continue
        pg = max(polys(pg), key=lambda p: p.area); lobes.append(dict(poly=pg, sg=sg, c=c_, ta=ta, na=na, wv=wv, path=lock_path_from_ring(ring)))
    g = unary_union([l["poly"] for l in lobes]).buffer(.4).buffer(-.4); g = max(polys(g), key=lambda p: p.area); g = Polygon(g.exterior)
    tail_w = w * .9; end = C[-1]; tip = end + T[-1] * .2 * H
    tie = C[-1] - T[-1] * .03 * H
    model["roots"][lk["id"]] = dict(root=[float(x) for x in sol["root"]], root3=[float(x) for x in sol["root3"]], mass=m["id"])
    if sol["touched"] is not None: model["contacts"].append(dict(lock=lk["id"], at=(FR.at + FR.H * sol["touched"][:2]).tolist()))
    done = [dict(lk, sol=sol, a=C + N * sol["half"][:, None], b=C - N * sol["half"][:, None], path=ring_path(g), poly=g)]
    model["masses"].append(dict(m, poly=g, path=ring_path(g, corner_deg=46.0), locks=done, lobe_list=lobes))


def lock_path_from_ring(ring):
    ring = np.asarray(ring, float)
    if np.allclose(ring[0], ring[-1]): ring = ring[:-1]
    idx = np.arange(0, len(ring), max(1, len(ring) // 10)); P = ring[idx]
    return {"type": "path", "fill_rule": "nonzero", "subpaths": [{"closed": True, "nodes": smooth_nodes(P, [f"n{i}" for i in range(len(P))], (), closed=True)}]}


def build_puff(FR, m, model):
    """a scalloped mass: curl, coil and afro textures are built from lobes on a form, not from ribbons. lobes [(lon, y, lift, r)] on the shell, or absolute (x, y) in posed head units"""
    H = FR.H; lobes = []
    for i, lb in enumerate(m["lobes"]):
        lon, y, lift, r = lb[:4]
        c = FR.scr(FR.to_world(FR.surf(lon, y, lift))) if m.get("on_shell", True) else FR.at + H * np.array([lon, y])
        lobes.append(dict(c=c, r=r * H, id=f"{m['id']}{i}", z=float(FR.to_world(FR.surf(lon, y, lift))[2]) if m.get("on_shell", True) else 0.0))
    if not lobes: return
    g = unary_union([Point(*l["c"]).buffer(l["r"], 16) for l in lobes])       # separate clusters stay as separate pieces of the one mass
    g = unary_union([Polygon(p.exterior) for p in polys(g)])
    path = ring_path(g, corner_deg=34.0, tol=.28)
    model["masses"].append(dict(m, poly=g, path=path, locks=[], lobe_list=lobes))


def cap_region(FR, m):
    """the hair on the skull down to the hairline, as seen: outline of the shell above the hairline function hl(lon)"""
    hl = m["hairline"]; lons = np.arange(-180, 180, 3.0); vs = np.linspace(0, 1, 15); y0 = FR.top_y(); rows = []
    for v in vs:
        row = []
        for lon in lons:
            y = y0 + (float(hl(lon)) - y0) * v; P = FR.surf(lon, y); row.append(P)
        rows.append(row)
    P = np.array(rows); W = FR.to_world(P); N = np.array([[FR.normal(p) for p in r] for r in P]) @ FR.R.T; S = FR.scr(W); quads = []
    for j in range(len(vs) - 1):
        for k in range(len(lons)):
            k2 = (k + 1) % len(lons)
            if max(N[j, k, 2], N[j + 1, k, 2], N[j, k2, 2], N[j + 1, k2, 2]) > -.06:
                q = Polygon([S[j, k], S[j, k2], S[j + 1, k2], S[j + 1, k]])
                if q.area > .01: quads.append(q.buffer(.4))
    g = unary_union(quads).buffer(1.0).buffer(-1.0); g = max(polys(g), key=lambda p: p.area); g = Polygon(g.exterior)
    # smooth the staircase left by the limb and grid, keep the parting's sharp peak: the ring is resampled finely, then the fitter's corner rule keeps real corners
    return g.simplify(.15)


def shell_region(FR, y_max):
    """the hair shell seen from here, down to a head-frame height"""
    lons = np.arange(-180, 180, 6.0); vs = np.linspace(0, 1, 14); quads = []; T = FR.top_y()
    hem = lambda lon: T + (float(y_max) * (.42 + .58 * (1 - math.cos(lon * DEG)) * .5) - T)    # the hem is highest behind the face and lowest at the nape, so no flat edge shows beside the jaw
    for j in range(len(vs) - 1):
        for k, lon in enumerate(lons):
            ye = lambda l_, v_: T + (hem(l_) - T) * v_
            a, b, c, d = FR.surf(lon, ye(lon, vs[j])), FR.surf(lon + 6, ye(lon + 6, vs[j])), FR.surf(lon + 6, ye(lon + 6, vs[j + 1])), FR.surf(lon, ye(lon, vs[j + 1]))
            q = Polygon(FR.scr(FR.to_world(np.array([a, b, c, d]))))
            if q.area > .1: quads.append(q.buffer(.5))
    g = unary_union(quads)
    if not polys(g): return Polygon()
    g = max(polys(g), key=lambda p: p.area); r = .045 * FR.H
    return g.buffer(-r).buffer(r)            # the hem's corners rounded so no flat tab shows beside the jaw


def relations(model):
    """the explicit overlap graph: every pair of locks in a mass (later is over earlier) and every pair of masses that overlap on the canvas"""
    ov = []
    for m in model["masses"]:
        L = m["locks"]
        for i in range(len(L)):
            for j in range(i + 1, len(L)):
                if L[j]["poly"].intersects(L[i]["poly"]) and L[j]["poly"].intersection(L[i]["poly"]).area > 2: ov.append(dict(upper=L[j]["id"], lower=L[i]["id"], mass=m["id"], kind="lock"))
    mm = model["masses"]; order = {m["id"]: i for i, m in enumerate(mm)}
    for i in range(len(mm)):
        for j in range(i + 1, len(mm)):
            if layer_rank(mm[j]) == layer_rank(mm[i]) and mm[j]["poly"].intersects(mm[i]["poly"]) and mm[j]["poly"].intersection(mm[i]["poly"]).area > 4:
                ov.append(dict(upper=mm[j]["id"], lower=mm[i]["id"], kind="mass"))
    model["overlaps"] = ov; model["mass_order"] = order


def layer_rank(m): return {"back": 0, "far": 0, "front": 1}.get(m.get("layer", "front"), 1)


def silhouette(model, FR):
    g = unary_union([m["poly"] for m in model["masses"]])
    model["silhouette"] = g


def accents(FR, model, style, hair, ctx):
    model["flyaways"] = flyaways(FR, model, hair, ctx); model["accent_locks"] = len(model["flyaways"])


def flyaways(FR, model, hair, ctx):
    """controlled strays: a set count, rooted on the mass outline away from the face, each drifting off it. {"n": 3, "seed": 1, "zones": ["crown", "tips"]} or an int"""
    spec = hair.get("flyaways", style_flyaway_default(model))
    if isinstance(spec, (int, float)): spec = {"n": int(spec)}
    n = int((spec or {}).get("n", 0));
    if n <= 0: return []
    zones = spec.get("zones") or ["crown", "tips"]; rng = seeded(f"fly{hair.get('style')}", spec.get("seed", 0) + ctx["seed"]); H = FR.H; out = []
    cap = next((m for m in model["masses"] if m.get("kind") == "cap"), None); back = [m for m in model["masses"] if m["region"] in ("back", "tail", "side", "curl") and m["locks"]]
    tries = 0
    while len(out) < n and tries < 200:
        tries += 1
        zone = zones[int(rng.randint(len(zones)))]
        if zone == "crown" and cap is not None:
            ang = float(rng.uniform(-135, -45)); ring = cap["poly"].exterior
            c = np.array(cap["poly"].centroid.coords[0]); ray = LineString([c, c + 2.5 * H * np.array([math.cos(ang * DEG), math.sin(ang * DEG)])]); hit = ring.intersection(ray)
            if hit.is_empty: continue
            p = np.array(hit.coords[-1]) if hit.geom_type == "Point" else np.array(hit.geoms[-1].coords[0]); d = unit(p - c)
            t = np.array([d[1], -d[0]]) * (1 if rng.rand() < .5 else -1); root = p - d * .012 * H
            ctrl = [root, root + d * .05 * H + t * .05 * H, root + d * .07 * H + t * .13 * H + np.array([0, .02 * H])]
        elif zone == "tips" and back:
            m = back[int(rng.randint(len(back)))]; k = m["locks"][int(rng.randint(len(m["locks"])))]
            i = int(rng.uniform(.45, .85) * (len(k["sol"]["cen"]) - 1)); p = k["sol"]["cen"][i]; T = k["sol"]["cen"][i + 1] - k["sol"]["cen"][i - 1]; T = unit(T); N = np.array([-T[1], T[0]]) * (1 if rng.rand() < .5 else -1)
            root = p; ctrl = [root, root + T * .06 * H + N * .03 * H, root + T * .16 * H + N * .09 * H]
        else: continue
        C = catmull(np.array(ctrl), 12); C = resample(C, 24); half = .5 * .0075 * H * np.interp(np.linspace(0, 1, 24), [0, .12, .5, 1], [.3, 1, .8, 0]) + .05
        if model.get("face_guard") is not None and LineString(C).intersects(model["face_guard"]): continue
        out.append(dict(id=f"fly{len(out)}", cen=C, half=half, zone=zone, root=C[0].tolist()))
    return out


def style_flyaway_default(model): return {"n": 0}


# ============================================================================================== paint
def lit_side(light): return np.array([light[0], light[1], .56]) / (np.linalg.norm([light[0], light[1], .56]) + 1e-9)


def sheen_for(FR, k, light):
    """where a lock catches the light: the stretch of it whose surface faces the half vector; returns a short tapered centreline on its lit edge. Surface-following by construction: the normals come from the shell"""
    sol = k["sol"]; L3 = lit_side(light); Hh = unit(L3 + np.array([0, 0, 1])); d = sol["nrm"] @ Hh
    n = len(d); w = max(5, n // 5); kern = np.ones(w) / w; s_ = np.convolve(d, kern, "same"); s_[:int(n * .1)] = -9; s_[int(n * .9):] = -9
    s_[:int(n * .22)] = -9; s_[int(n * .62):] = -9       # a sheen stays on the body of the lock, away from where the root is hidden and the tip narrows
    c = int(np.argmax(s_)); l_ = max(4, int(n * float(k.get("sheen_len", .16)))); i0, i1 = max(0, c - l_), min(n - 1, c + l_)
    T, N = normals2(sol["cen"]); sg = 1.0 if (N[c] @ light[:2]) > 0 else -1.0
    return sol["cen"][i0:i1] + N[i0:i1] * (sol["half"][i0:i1] * .32 * sg)[:, None], sol["half"][i0:i1]


def paint_mass(P, FR, m, lw, light, model, tone=None):
    """fill, per-lock tones, overlap shade, form shade, highlights, division lines, then the single outline on top"""
    H = FR.H; mid = m["id"]; col = tone or m.get("tone", "hair"); g = m["poly"]; base_id = P.S(f"hm_{mid}", m["path"], col)
    if m.get("kind") in ("cap", "shell"):
        return base_id
    if m.get("kind") == "puff": paint_puff(P, FR, m, lw, light); return base_id
    if m.get("kind") == "braid": paint_braid(P, FR, m, lw, light); return base_id
    if m.get("kind") == "rope": paint_ropes(P, FR, m, lw, light); return base_id
    locks = m["locks"]; Ls = np.array(light)
    for i, k in enumerate(locks):
        t = k.get("tone")
        P.S(f"lk_{k['id']}", k["path"], t or col)
    if len(locks) > 1 and m.get("shade", True):
        # under-lock shade: each lock casts a thin shadow on those under it, away from the light (T11 step 9 'a shadow region under each overlapping lock')
        pieces = []
        for i, k in enumerate(locks):
            above = unary_union([q["poly"] for q in locks[i + 1:]]) if i + 1 < len(locks) else Polygon()
            if above.is_empty: continue
            d = float(m.get("shade_d", .02)) * H
            sh = affinity.translate(above, -Ls[0] * d * 1.4, -Ls[1] * d * 1.4 + .004 * H).difference(above).intersection(k["poly"])
            if not sh.is_empty: pieces.append(sh)
        if pieces:
            u = unary_union(pieces); u = u.intersection(g)
            if not u.is_empty and u.area > 2: P.S(f"hs_{mid}", P_clip(u, f"hm_{mid}", P), "hair_deep", o=float(m.get("shade_o", .72)))
    # the form shade: the side of the mass away from the light
    if m.get("form_shade", True):
        d_ = float(m.get("form_d", .05)) * H; sh = g.difference(affinity.translate(g, Ls[0] * d_ * 1.2, Ls[1] * d_ * 1.2))
        sh = _clean(sh, .012 * H)
        if not sh.is_empty and sh.area > 6: P.S(f"hsf_{mid}", P_clip(sh, f"hm_{mid}", P), "hair_deep", o=float(m.get("form_o", .55)))
    # selective highlights: only the locks the style marks, or the longest ones; following the surface
    hi = [k for k in locks if k.get("sheen", m.get("sheen", True))]
    for k in sorted(hi, key=lambda q: -float(np.max(q["sol"]["half"])))[:int(m.get("n_sheen", 2))]:
        C, hl = sheen_for(FR, k, Ls)
        if len(C) < 6: continue
        h2 = hl * float(k.get("sheen_w", .17)) * np.sin(np.linspace(0, math.pi, len(C))) ** 1.15 + .001
        pth = tapered(C, h2, np.linspace(0, 1, 7))
        P.S(f"hl_{k['id']}", _clipped_path(pth, f"hm_{mid}", P), m.get("sheen_tone", "hair_lit"), o=float(k.get("sheen_o", .9)))
    # secondary clumps: the division lines, the edges of locks where they lie over others
    divisions(P, FR, m, lw)
    return base_id


def _clean(g, r):
    if g.is_empty: return g
    return g.buffer(-r * .15).buffer(r * .15)


def P_clip(g, owner, P):
    """a shapely shade clipped to its owner: a path, or poly->intersection"""
    return {"type": "intersection", "of": [_shape(g), {"type": "ref", "id": P.id(owner)}]}


def _shape(g, r=2):
    def ring(c): return [[round(float(x), r), round(float(y), r)] for x, y in list(c)[:-1]]
    ps = polys(g)
    if not ps: return None
    def one(p):
        s = {"type": "poly", "points": ring(p.exterior.coords)}
        if len(p.interiors): s = {"type": "difference", "of": [s] + [{"type": "poly", "points": ring(i.coords)} for i in p.interiors]}
        return s
    return one(ps[0]) if len(ps) == 1 else {"type": "union", "of": [one(p) for p in ps]}


def _clipped_path(p, owner, P):
    return {"type": "intersection", "of": [p, {"type": "ref", "id": P.id(owner)}]}


def stroke_path(P, part, pth, color, width, o=1.0):
    """a stroke along a real PATH with a width profile [[u, w], ...]"""
    iid = P.id(part); P.op("stroke", layer=P.layer, id=iid, gesture={"g": "path", "path": pth, "width": width}, color=P.c(color), weight=1.0, taper=[0, 0], opacity=o)
    return iid


def divisions(P, FR, m, lw):
    """each lock's two edges are candidate lines; only the stretch of an edge inside the mass, not hidden by a lock above and below the fade point, is inked. Lines run from the notch (heavy) up toward the root (fading)"""
    locks = m["locks"]; g = m["poly"]; n = 0; pending = []
    if m.get("no_divisions"): return
    inner = g.buffer(-.012 * FR.H)
    for i, k in enumerate(locks):
        above = unary_union([q["poly"] for q in locks[i + 1:]]) if i + 1 < len(locks) else Polygon()
        for side, e in (("a", k["a"]), ("b", k["b"])):
            start = float(k.get("edge_from", .18)); i0 = int(len(e) * start)
            ee = e[i0:]
            if len(ee) < 8: continue
            ls = LineString(ee).intersection(inner)
            if not above.is_empty: ls = ls.difference(above.buffer(.15))
            segs = [s for s in lines(ls) if s.length > .06 * FR.H]
            for s in segs:
                c = np.array(s.coords)
                # root -> tip order along the lock: the heavy end sits at the tip side
                if c[0] @ normals2(ee)[0][0] > c[-1] @ normals2(ee)[0][0]: c = c[::-1]
                if len(c) < 3: c = resample(c, 3)
                c = resample(c, max(6, min(14, int(s.length / (.035 * FR.H)))))
                pending.append((float(s.length), c))
    pending.sort(key=lambda q: -q[0])
    for L_, c in pending[:int(m.get("max_div", 40))]:
        pth = open_path(c, np.linspace(0, 1, 6))
        w_ = lw(float(m.get("div_w", 1.12)))
        width = [[0, w_ * .24], [.3, w_ * .75], [1, w_]]
        stroke_path(P, f"hd_{m['id']}_{n}", pth, m.get("div_color", "ink"), width, float(m.get("div_o", 1.0))); n += 1


def FRH(model): return model.get("H", 260.0)


def outline(P, m, lw, model=None):
    if m.get("kind") in ("rope", "braid") and m.get("no_outline", True): return
    w_ = lw(float(m.get("line_w", 1.55)))
    if m.get("kind") == "cap" and model is not None and model.get("face_poly") is not None:     # the cap's edge over bare skin (the hairline itself) takes no ink: only the crown's silhouette is outlined; fringe locks set the top of the forehead
        ln = m["poly"].exterior.difference(model["face_poly"].buffer(1.5))
        for j, g in enumerate(lines(ln) if ln.geom_type != "LineString" else [ln]):
            c = np.array(g.coords)
            if g.length < 8 or len(c) < 2: continue
            stroke_path(P, f"ho_{m['id']}_{j}", open_path(resample(c, max(6, int(g.length / 8))), np.linspace(0, 1, 9)), m.get("line", "ink"), [[0, w_ * .5], [.05, w_], [.95, w_], [1, w_ * .5]])
        return
    if m.get("melt_root") and model is not None:      # a fan of locks has no top edge of its own: the roots melt into the cap, only the hem is outlined
        cap = next((q for q in model["masses"] if q.get("kind") == "cap"), None)
        if cap is not None:
            ln = m["poly"].exterior.difference(cap["poly"].buffer(.012 * FRH(model)))
            n = 0
            for g in lines(ln.simplify(.05)) if ln.geom_type != "LineString" else [ln]:
                c = np.array(g.coords)
                if g.length < 6 or len(c) < 2: continue
                stroke_path(P, f"ho_{m['id']}_{n}", open_path(resample(c, max(6, int(g.length / 6))), np.linspace(0, 1, 8)), m.get("line", "ink"), [[0, w_ * .35], [.1, w_], [.9, w_], [1, w_ * .35]]); n += 1
            return
    stroke_path(P, f"ho_{m['id']}", m["path"], m.get("line", "ink"), [[0, w_], [1, w_]])


def paint_puff(P, FR, m, lw, light):
    """texture inside a scalloped mass: a few darker gaps, arcs of curl along the top of the lobes, a soft light cluster on the lit side"""
    H = FR.H; lobes = m["lobe_list"]; g = m["poly"]; rng = seeded(m["id"]); Ls = np.array(light)
    sh = g.difference(affinity.translate(g, Ls[0] * .05 * H * m.get("form_k", 1.6), Ls[1] * .05 * H * m.get("form_k", 1.6)))
    if not sh.is_empty: P.S(f"hsf_{m['id']}", P_clip(sh, f"hm_{m['id']}", P), "hair_deep", o=.6)
    art = 0; n_arc = 0
    # texture marks stay on the form: arcs bunch toward the outer edge of each lobe and are sparser in the middle of the mass (selective, not an even field)
    for L in sorted(lobes, key=lambda q: -q["r"]):
        k_ = float(rng.uniform(.55, 1.0))
        if rng.rand() > m.get("mark_p", .72): continue
        ang = float(rng.uniform(190, 330)) + (Ls[0] * 25); span = float(rng.uniform(70, 140)); r_ = L["r"] * k_ * .78; c = L["c"]
        pts = np.array([[c[0] + r_ * math.cos(a * DEG), c[1] + r_ * math.sin(a * DEG)] for a in np.linspace(ang, ang + span, 7)])
        if not g.buffer(-.004 * H).contains(Point(*pts[3])): continue
        stroke_path(P, f"ht_{m['id']}_{n_arc}", open_path(pts, np.linspace(0, 1, 5)), "ink" if rng.rand() < .55 else "hair_deep", [[0, lw(.45)], [.5, lw(float(m.get("arc_w", 1.05)))], [1, lw(.4)]], .85); n_arc += 1
    # a cluster of light on the lit face of the mass: bits of lit arcs on lobes facing the light
    lit = sorted(lobes, key=lambda q: float(unit(q["c"] - np.array(g.centroid.coords[0])) @ Ls) * -1)[:max(3, len(lobes) // 3)]
    for i, L in enumerate(lit):
        ang = math.degrees(math.atan2(Ls[1], Ls[0])) + float(rng.uniform(-22, 22)); r_ = L["r"] * .62; c = L["c"]; sp = float(rng.uniform(46, 84))
        pts = np.array([[c[0] + r_ * math.cos((ang + a) * DEG), c[1] + r_ * math.sin((ang + a) * DEG)] for a in np.linspace(-sp / 2, sp / 2, 7)])
        if not g.buffer(-.002 * H).contains(Point(*pts[3])): continue
        h_ = (L["r"] * .13 + .001) * np.sin(np.linspace(0, math.pi, 7)) ** .7 + .01
        P.S(f"hl_{m['id']}_{i}", _clipped_path(tapered(pts, h_, np.linspace(0, 1, 7)), f"hm_{m['id']}", P), m.get("sheen_tone", "hair_mid"), o=.92)


def paint_braid(P, FR, m, lw, light):
    """lobes back to front: each has its own outline and a sliver of light along its upper edge; the far edge of each shaded"""
    H = FR.H; mid = m["id"]; Ls = np.array(light)
    for i, L in enumerate(m["lobe_list"]):
        col = m.get("tone", "hair") if i % 2 else "hair_mid"
        P.S(f"lk_{mid}_seg{i}", L["path"], col, line="ink", w=lw(1.0))
        sh = L["poly"].difference(affinity.translate(L["poly"], Ls[0] * .04 * H, Ls[1] * .04 * H))
        if not sh.is_empty: P.S(f"hs_{mid}_{i}", P_clip(sh, f"lk_{mid}_seg{i}", P), "hair_deep", o=.55)
        C = np.array([L["c"] - L["ta"] * L["wv"] * .7 + L["na"] * L["sg"] * L["wv"] * .08, L["c"] + L["ta"] * L["wv"] * .7 + L["na"] * L["sg"] * L["wv"] * .22])
        pts = catmull(np.array([C[0], (C[0] + C[1]) / 2 + L["na"] * L["sg"] * L["wv"] * .24, C[1]]), 7); h_ = np.sin(np.linspace(0, math.pi, len(pts))) ** .7 * L["wv"] * .13 + .01
        if i % 2 == 0: P.S(f"hl_{mid}_{i}", tapered(pts, h_, np.linspace(0, 1, 7)), m.get("sheen_tone", "hair_lit"), o=.88)


def paint_ropes(P, FR, m, lw, light):
    """locs: each rope keeps its own outline and shade; transverse ticks mark the matted texture along it, and they are not an even field: gaps run the ropes' length"""
    H = FR.H; mid = m["id"]; Ls = np.array(light); rng = seeded(mid)
    locks = m["locks"]
    for i, k in enumerate(locks):
        col = k.get("tone") or (m.get("tone", "hair") if i % 3 else "hair_mid")
        P.S(f"lk_{k['id']}", k["path"], col, line="ink", w=lw(1.2))
        g = k["poly"]; sh = g.difference(affinity.translate(g, Ls[0] * .03 * H, Ls[1] * .03 * H))
        if not sh.is_empty: P.S(f"hs_{mid}_{i}", P_clip(sh, f"lk_{k['id']}", P), "hair_deep", o=.6)
        C = k["sol"]["cen"]; hw = k["sol"]["half"]; T, N = normals2(C); n_ = len(C)
        arc = np.r_[0, np.cumsum(np.hypot(*np.diff(C, axis=0).T))]; pitch = float(k.get("tick", .05)) * H; s_ = float(rng.uniform(0, pitch)); t = 0
        while s_ < arc[-1]:
            ix = int(np.searchsorted(arc, s_)); ix = min(ix, n_ - 1)
            if hw[ix] > .012 * H and rng.rand() < .78:
                h = hw[ix]; c0 = C[ix] - N[ix] * h * .78; c1 = C[ix] + N[ix] * h * .78; m_ = C[ix] + T[ix] * h * .34 * (1 if rng.rand() < .5 else -1)
                pts = catmull(np.array([c0, m_, c1]), 5)
                stroke_path(P, f"ht_{mid}_{i}_{t}", open_path(pts, np.linspace(0, 1, 4)), "hair_deep", [[0, lw(.4)], [.5, lw(1.05)], [1, lw(.4)]], .85); t += 1
            s_ += pitch * float(rng.uniform(.7, 1.3))
        Cc, h2 = sheen_for(FR, k, Ls)
        if i % 2 == 0 and len(Cc) > 6:
            h3 = h2 * .18 * np.sin(np.linspace(0, math.pi, len(Cc))) ** .7 + .001
            P.S(f"hl_{k['id']}", tapered(Cc, h3, np.linspace(0, 1, 7)), m.get("sheen_tone", "hair_lit"), o=.8)


def angel_ring(P, FR, model, hl_y, lw, light):
    """the gloss ring: a band at one height on the shell (book .29 down from the hair top), on the light side, broken at every lock separation; thick at both ends and thin in the middle (costumes hair.gloss_ring), drawn on the cap and fringe"""
    Ls = np.array(light); hh = FR.H; lim = FR.yaw
    centre = -FR.yaw + (-1 if light[0] < 0 else 1) * 28.0
    lons = np.linspace(centre - 62, centre + 62, 56)
    cap = next((m for m in model["masses"] if m.get("kind") == "cap"), None)
    if cap is None: return
    hairu = unary_union([m["poly"] for m in model["masses"] if m["region"] in ("cap", "fringe", "top")])
    # the ring's boundary lines: lock edges of the fringe masses (the ring is broken at these)
    cuts = [LineString(k[s]) for m in model["masses"] if m["region"] == "fringe" for k in m["locks"] for s in ("a", "b")]
    keep = np.array([hl_y(l) < 1.0 for l in lons]); lons = lons[keep]
    if len(lons) < 8: return
    W = FR.to_world(np.array([FR.surf(l, hl_y(l), .008) for l in lons])); S = FR.scr(W)
    vis = np.array([FR.visible(l, hl_y(l), .1) for l in lons])
    if vis.sum() < 4: return
    ln = unary_union([LineString(S[np.where(vis)[0][k]:np.where(vis)[0][k] + 2]) for k in range(int(vis.sum()) - 1) if np.where(vis)[0][k] + 1 < len(S)]).intersection(hairu.buffer(-.018 * hh))
    pieces = []
    for s in lines(ln):
        for c in cuts:
            if s.is_empty: break
            hit = s.intersection(c)
        pieces.append(s)
    segs = []
    # break at cuts by buffering them away
    u_cut = unary_union([c.buffer(.006 * hh) for c in cuts]) if cuts else Polygon()
    for s in pieces:
        d = s.difference(u_cut); segs += [q for q in lines(d) if q.length > .04 * hh]
    for i, s in enumerate(sorted(segs, key=lambda q: -q.length)[:7]):
        C = resample(np.array(s.coords), 18); v = np.linspace(-1, 1, len(C))
        h_ = (.009 + .011 * v ** 2) * hh * np.sin(np.linspace(0, math.pi, len(C))) ** .75 + .0003 * hh
        pth = tapered(C, h_, np.linspace(0, 1, 8))
        P.S(f"hl_ring_{i}", {"type": "intersection", "of": [pth, {"type": "ref", "id": P.id("hm_cap")}]} if False else pth, "hair_lit", o=.92)
        C2 = C + np.array([[0.0, -.010 * hh]]); h2 = h_ * .42
        P.S(f"hl_ringc_{i}", tapered(C2, h2, np.linspace(0, 1, 7)), "hair_shine", o=.9)


def paint_flyaways(P, FR, model, lw):
    for f in model["flyaways"]:
        P.S(f"hf_{f['id']}", tapered(f["cen"], f["half"], np.linspace(0, 1, 7)), "hair_mid", o=.95)


def cast_on_face(P, FR, model, light, face_id, lw):
    fg = [m["poly"] for m in model["masses"] if m["layer"] == "front"]
    if not fg: return
    u = unary_union(fg); Ls = np.array(light); H = FR.H
    cast = affinity.translate(u, -Ls[0] * .024 * H, -Ls[1] * .034 * H).difference(u)
    if not cast.is_empty: P.S("bang_cast", {"type": "intersection", "of": [_shape(cast), {"type": "ref", "id": face_id}]}, "skin_shade", o=.92)


def report(model, FR):
    """what the head op and the checks read"""
    sil = model["silhouette"]; out = {"style": model["style"], "tiers": dict(model["tiers"]), "overlaps": model["overlaps"], "contacts": model["contacts"], "roots": model["roots"], "n_flyaways": len(model["flyaways"]), "vol": model["vol"], "masses": []}
    for m in model["masses"]:
        ks = []
        for k in m["locks"]:
            ks.append(dict(id=k["id"], root=[float(v) for v in k["sol"]["root"]], tip=[float(v) for v in k["sol"]["tip"]], length=round(float(k["sol"]["length"]), 3), w=float(k["w"]), tier=k.get("tier", "secondary"), poly_area=round(float(k["poly"].area), 1), blunt=bool(float(k.get("end_w", 0)) > .3)))
        out["masses"].append(dict(id=m["id"], region=m["region"], layer=m["layer"], tone=m.get("tone"), area=round(float(m["poly"].area), 1), n_locks=len(ks), locks=ks))
    out["silhouette_area"] = round(float(sil.area), 1) if sil is not None else 0.0
    def rings(g, tol=.8):
        return [[[round(float(x), 1), round(float(y), 1)] for x, y in p.exterior.simplify(tol).coords] for p in polys(g)]
    out["silhouette"] = rings(sil)
    vt, vs, vb = FR.vt, FR.vs, FR.vb
    FR.vt = FR.vs = FR.vb = 0.0                  # the bald skull's outline, for the clearance checks
    try: skull = shell_region(FR, CY + .2)
    finally: FR.vt, FR.vs, FR.vb = vt, vs, vb
    out["skull_outline"] = [[round(float(x), 1), round(float(y), 1)] for x, y in skull.exterior.simplify(1.0).coords]
    out["crown_scr"] = [round(float(v), 1) for v in FR.scr(FR.to_world(FR.surf(-FR.yaw, FR.top_y())))]
    out["hairline"] = [[round(float(l_), 1), round(float(model["hairline"](l_)) if model.get("hairline") else 0.0, 3)] for l_ in np.arange(-180, 181, 15.0)]
    out["head_h"] = FR.H; out["at"] = [float(v) for v in FR.at]; out["yaw"] = FR.yaw
    cap_ = next((m for m in model["masses"] if m.get("kind") == "cap"), None)
    out["ring_lat"] = None if not model.get("ring") else round(float(FR.top_y() + RING_V * (.5 - FR.top_y())), 3)
    out["flyaways"] = [dict(id=f["id"], zone=f["zone"], root=f["root"]) for f in model["flyaways"]]
    return out


# ============================================================================================== styles
# Every table below is a design: lon deg (head frame; +90 is image right before yaw), y head units, lift above the shell. estimated unless a comment cites a source; the structure follows the authored heads
# (one crown arc, two curtains of fringe from a part, side locks hung from the temple, a big back shape with few strong tips) and T11's counts (bang locks 3-7, primary masses 5-9).
def hairline_fn(centre=-.43, peak=None, temple=-.16, pre_ear=-.02, behind=.1, nape=.28, part=0.0):
    """hl(lon): the hairline height. T11 step 1: centre at hairline_y, temples at brow_y-.04, then down in front of the ear and behind it to the nape. `peak` lifts the centre at the parting: a part line, the point the two curtains spring from"""
    kx = [-180, -140, -112, -96, -66, -38, -14, 0, 14, 38, 66, 96, 112, 140, 180]
    ky = [nape, behind, pre_ear + .02, pre_ear, temple, -.33, centre - .01, centre, centre - .01, -.33, temple, pre_ear, pre_ear + .02, behind, nape]
    def hl(lon):
        l_ = (lon - part + 180) % 360 - 180
        y = float(np.interp(l_, kx, ky))
        if peak: y -= float(peak) * math.exp(-(l_ / 13.0) ** 2)
        return y
    return hl


def _tk(FR): return float(np.clip((FR.ay - 28) / 34.0, 0, 1))


def side_mass(FR, ctx, sg, lbl, locks, tone="hair_mid", front=True):
    """a face-framing curtain: on the far side past a small turn it passes behind the face and is kept on the visible half of the head; a near side lock tucks back with the turn so it never crosses the cheek"""
    near = (sg == ctx["near"])
    layer = "far" if (not near and FR.ay > 16) else "front"
    return _mass(f"side_{lbl}", "side", locks, layer=layer, tone=tone, sg=sg, shade_d=.018, clamp=(layer == "far"))


def s_long_swept(FR, ctx):
    """Vesna: a slight part, two big curtains that open a heart of forehead, long face-framing side locks over a broad straight fall"""
    p = ctx["part"]; lg = ctx["length"]; tk = _tk(FR); near = ctx["near"]; hl = hairline_fn(centre=-.44, peak=.02, part=p)
    cap = _mass("cap", "cap", kind="cap", hairline=hl, flow=cap_flow(p))
    # the curtains: fat roots at the part, sweeping out over the forehead (lots of lateral travel, little drop), tips hooking back toward the cheek
    root = (p, -.43)      # the part is a V: the curtains spring from below the crown and rise before they fall (authored: the heart-shaped parting)
    def curtain(sg, name, a, mid_y, tip_lon, tip_y, w_, bias_, tier):
        return _lock(name, [(p + sg * .5, root[1], .004), (p + sg * a * .3, -.495, .014), (p + sg * a * .72, mid_y, .018), (p + sg * tip_lon * .92, tip_y - .1, .012), (p + sg * tip_lon, tip_y, .002)], w=w_, root=.1, belly=.42, tip=1.0, bias=sg * bias_, bend=sg * .14, curl=sg * .32, tier=tier, edge_from=.34)
    R = [curtain(1, "fringe_r_a", 80, -.385, 88, -.04, .2, .36, "primary"), curtain(1, "fringe_r_b", 56, -.35, 62, -.13, .165, .3, "secondary")]
    L = [curtain(-1, "fringe_l_a", 82, -.385, 88, -.07, .21, .36, "primary"), curtain(-1, "fringe_l_b", 46, -.345, 52, -.17, .155, .28, "primary")]
    masses = []
    for sg, lbl in ((1, "r"), (-1, "l")):
        nr = sg == near; dl = 34 * tk * (1 if nr else 0)
        lon = lambda v: sg * (v + dl)
        wv = dict(wave=.018, wave_n=1.1, wave_ph=sg * 1.2)
        locks = [_lock(f"side_{lbl}_a", [(lon(66), -.26, .004), (lon(84), -.1, .02), (lon(96), .1, .05), (lon(94), .3, .06)], w=.22, root=.2, belly=.55, tip=.9, bias=-.2 * sg, free=dict(len=.5 * lg, stiff=.42, front=True, phase=sg, flow=[sg * .3, 0, 0]), bend=-.1 * sg, curl=-.34 * sg, tier="primary", tone="hair_mid", **wv),
                 _lock(f"side_{lbl}_b", [(lon(62), -.24, .004), (lon(80), -.08, .016), (lon(92), .08, .03), (lon(94), .24, .04)], w=.095, root=.5, belly=.4, tip=1.0, bias=-.12 * sg, free=dict(len=.14 * lg, stiff=.3, front=True, phase=sg * 2), bend=.06 * sg, curl=.25 * sg, tier="secondary", tone="hair", **wv)]
        masses.append(side_mass(FR, ctx, sg, lbl, locks, tone="hair_mid"))
    back = []
    # the fall: broad masses from behind the ears; outer ones flare, strong few tips
    for i, (sg, lon_, w_, ln, fl) in enumerate([(1, 106, .25, 1.0, .35), (-1, 106, .25, 1.04, .3), (1, 132, .33, 1.25, .18), (-1, 132, .33, 1.22, .22), (1, 158, .32, 1.3, .08), (-1, 158, .32, 1.33, .08), (1, 178, .34, 1.36, 0)]):
        back.append(_lock(f"back_{i}", [(sg * (lon_ - 12), -.12, -.02), (sg * lon_, .06, .04), (sg * (lon_ + 6), .18, .08)], w=w_, root=.3, belly=.5, tip=1.3, free=dict(len=ln * lg, stiff=.55, phase=i * 1.3, flow=[sg * fl, 0, 0]), wave=.016, wave_n=1.3, wave_ph=i * 2.0, bend=.08 * sg, thick=.5))
    masses.insert(0, _mass("back_m", "back", back, layer="back", tone="hair_dk", merge_shell=.14, shade_d=.03, n_sheen=1, line_w=1.7, corner_deg=44.0, sheen_tone="hair_mid", max_div=4))
    masses += [cap, _mass("fringe_l", "fringe", L, clamp=True, n_sheen=1), _mass("fringe_r", "fringe", R, clamp=True, n_sheen=1)]
    return dict(masses=masses, hairline=hl, ear_hidden=True, ring=True)


def back_fall(FR, table, lg, tone="hair_dk", **kw):
    """the long mass behind the shoulders from a table of (sign, lon, width, length, outward flare)"""
    L = []
    for i, (sg, lon_, w_, ln, fl) in enumerate(table):
        L.append(_lock(f"back_{i}", [(sg * (lon_ - 12), -.12, -.02), (sg * lon_, .06, .04), (sg * (lon_ + 6), .18, .08)], w=w_, root=.3, belly=.5, tip=1.25, free=dict(len=ln * lg, stiff=.55, phase=i * 1.3, flow=[sg * fl, 0, 0]), wave=kw.get("wave", .016), wave_n=kw.get("wave_n", 1.3), wave_ph=i * 2.0, bend=.08 * sg, thick=.5, curl=kw.get("curl", 0.0) * sg))
    return _mass("back_m", "back", L, layer="back", tone=tone, merge_shell=kw.get("shell", .14), shade_d=.03, n_sheen=1, line_w=1.7, corner_deg=44.0, sheen_tone="hair_mid", max_div=4)


def s_curtain(FR, ctx):
    """Mira: a centre part, curtains to the cheek, long waves that lift outward at their ends"""
    p = ctx["part"]; lg = ctx["length"]; tk = _tk(FR); near = ctx["near"]; hl = hairline_fn(centre=-.45, peak=.03, part=p)
    cap = _mass("cap", "cap", kind="cap", hairline=hl, flow=cap_flow(p))
    masses = [back_fall(FR, [(1, 108, .26, 1.1, .5), (-1, 108, .26, 1.12, .45), (1, 134, .3, 1.32, .3), (-1, 134, .3, 1.3, .3), (1, 158, .32, 1.4, .1), (-1, 158, .32, 1.42, .1)], lg, wave=.03, wave_n=1.8, curl=.5)]
    for sg, lbl in ((1, "r"), (-1, "l")):
        nr = sg == near; dl = 34 * tk * (1 if nr else 0); lon = lambda v: sg * (v + dl)
        locks = [_lock(f"side_{lbl}_a", [(lon(64), -.28, .004), (lon(84), -.1, .02), (lon(98), .12, .05), (lon(102), .34, .08)], w=.24, root=.2, belly=.5, tip=.85, bias=-.26 * sg, free=dict(len=.6 * lg, stiff=.38, front=True, phase=sg, flow=[sg * .5, 0, 0]), wave=.03, wave_n=1.6, wave_ph=sg, curl=-.5 * sg, tier="primary", tone="hair_mid"),
                 _lock(f"side_{lbl}_b", [(lon(60), -.26, .004), (lon(78), -.08, .018), (lon(92), .1, .03), (lon(95), .28, .04)], w=.12, root=.5, belly=.4, tip=1.0, bias=-.16 * sg, free=dict(len=.2 * lg, stiff=.3, front=True, phase=sg * 2), wave=.025, wave_n=1.3, curl=.6 * sg, tier="secondary", tone="hair")]
        masses.append(side_mass(FR, ctx, sg, lbl, locks, tone="hair_mid"))
    root_y = -.435
    def curt(sg, name, a, mid_y, tip_lon, tip_y, w_, bias_, tier):
        return _lock(name, [(p + sg * .5, root_y, .004), (p + sg * a * .3, -.5, .014), (p + sg * a * .72, mid_y, .018), (p + sg * tip_lon * .92, tip_y - .1, .012), (p + sg * tip_lon, tip_y, .002)], w=w_, root=.1, belly=.42, tip=1.0, bias=sg * bias_, bend=sg * .12, curl=sg * .28, tier=tier, edge_from=.34)
    R = [curt(1, "fringe_r_a", 76, -.39, 88, .02, .24, .38, "primary"), curt(1, "fringe_r_b", 44, -.35, 52, -.15, .15, .28, "secondary")]
    L = [curt(-1, "fringe_l_a", 76, -.39, 88, .02, .24, .38, "primary"), curt(-1, "fringe_l_b", 40, -.35, 46, -.15, .14, .28, "secondary")]
    masses += [cap, _mass("fringe_l", "fringe", L, clamp=True, n_sheen=1), _mass("fringe_r", "fringe", R, clamp=True, n_sheen=1)]
    return dict(masses=masses, hairline=hl, ear_hidden=True, ring=True)


def s_bob(FR, ctx):
    """a rounded chin-length bob: blunt layered fringe cut straight across, side panels curling in at the jaw, widest at the jaw line; a volume bell, not a helmet: uneven hem and a parted flip at the outer tip"""
    p = ctx["part"]; lg = ctx["length"]; hl = hairline_fn(centre=-.4, peak=.0, part=p, temple=-.18)
    cap = _mass("cap", "cap", kind="cap", hairline=hl, flow=cap_flow(p))
    # blunt bangs: locks cut straight (T11 'blunt': short slits); side panels are drawn past them
    tips = [(-70, -.12), (-48, -.1), (-27, -.09), (-8, -.09), (13, -.09), (34, -.09), (54, -.11), (73, -.14)]; fr = []
    for i, (t, y) in enumerate(tips):
        a = p + t * .35
        fr.append(_lock(f"fringe_c_{i}", [(a, -.5, .012), (p + t * .72, -.36, .018), (p + t, -.2, .012), (p + t * 1.03, y, .006)], w=.135, root=.5, belly=.52, tip=.42, end_w=.82, bias=.0, thick=.45, tier="primary" if i % 3 == 0 else "secondary"))
    masses = []
    for sg, lbl in ((1, "r"), (-1, "l")):
        near = sg == ctx["near"]
        locks = [_lock(f"side_{lbl}_a", [(sg * 62, -.3, .01), (sg * 84, -.12, .05), (sg * 93, .1, .1), (sg * 86, .3, .12), (sg * 72, .44, .06)], w=.22, root=.2, belly=.52, tip=.6, end_w=.3, bias=-.2 * sg, curl=-.45 * sg, tier="primary"),
                 _lock(f"side_{lbl}_b", [(sg * 78, -.26, .02), (sg * 104, -.05, .08), (sg * 110, .16, .13), (sg * 100, .4, .13), (sg * 88, .5, .06)], w=.24, root=.2, belly=.55, tip=.55, end_w=.3, bias=-.1 * sg, curl=-.4 * sg, tier="primary"),
                 _lock(f"side_{lbl}_c", [(sg * 60, -.26, .004), (sg * 72, -.08, .03), (sg * 76, .14, .05), (sg * 68, .28, .03)], w=.1, root=.5, belly=.42, tip=1.0, bias=-.1 * sg, curl=-.3 * sg, tier="secondary", tone="hair_mid")]
        m = _mass(f"side_{lbl}", "side", locks, layer="far" if (not near and FR.ay > 16) else "front", tone="hair", sg=sg)
        masses.append(m)
    back = []
    for i, (sg, lon_) in enumerate([(1, 118), (-1, 118), (1, 146), (-1, 146), (1, 172), (-1, 172)]):
        back.append(_lock(f"back_{i}", [(sg * (lon_ - 8), -.2, .01), (sg * lon_, .1, .09), (sg * (lon_ + 4), .38, .13), (sg * (lon_ + 8), .46, .06)], w=.3, root=.35, belly=.6, tip=.7, curl=.3 * sg, thick=.5))
    masses.insert(0, _mass("back_m", "back", back, layer="back", tone="hair_dk", merge_shell=.3, shade_d=.03, n_sheen=1, line_w=1.7, sheen_tone="hair_mid"))
    masses += [cap, _mass("fringe_c", "fringe", fr, clamp=True, n_sheen=2, melt_root=True)]
    return dict(masses=masses, hairline=hl, ear_hidden=True, ring=True)


def s_short(FR, ctx):
    """a short masculine cut: a soft raised top that sweeps away from a side part, a low swept fringe that crosses the forehead as a few big flat locks, tight sides above the ear, a small nape. Silhouette: one unbroken arc over the crown and one soft break at the sweep (no ring of bumps, the v1 fault)"""
    p = ctx["part"]; hl = hairline_fn(centre=-.41, peak=.0, temple=-.17, pre_ear=-.03, behind=.14, nape=.24, part=p)
    cap = _mass("cap", "cap", kind="cap", hairline=hl, flow=cap_flow(p))
    sw = 1 if p >= 0 else -1
    # the sweep: from the part across the forehead to the far temple; widest locks first, short layered ones on top
    fr = []
    t_ = [(92, -.1, .2, .5), (66, -.17, .19, .36), (40, -.25, .15, .2), (14, -.28, .12, .1), (-30, -.28, .15, .34), (-58, -.2, .14, .5)]
    for i, (dl, y, w_, cu) in enumerate(t_):
        sg2 = 1 if dl > 0 else -1
        ctrl = [(p + sw * sg2 * 3, -.5, .018), (p + sw * dl * .42, -.47, .024), (p + sw * dl * .82, -.36, .016), (p + sw * dl * 1.05, y, .004)]
        fr.append(_lock(f"fringe_c_{i}", ctrl, w=w_, root=.4, belly=.36, tip=.95, bias=.28 * sg2 * sw, bend=.12 * sg2 * sw, curl=cu * sg2 * sw, tier="primary" if i in (0, 1, 4) else "secondary"))
    masses = []
    for sg, lbl in ((1, "r"), (-1, "l")):
        near = sg == ctx["near"]
        locks = [_lock(f"side_{lbl}_a", [(sg * 72, -.3, .004), (sg * 84, -.14, .012), (sg * 90, .02, .002)], w=.12, root=.2, belly=.42, tip=.85, bias=-.14 * sg, tier="primary", tone="hair")]
        masses.append(_mass(f"side_{lbl}", "side", locks, layer="far" if (not near and FR.ay > 16) else "front", tone="hair", sg=sg, n_sheen=0, form_shade=False))
    back = [_lock(f"back_{i}", [(s_ * lon_, -.3, .02), (s_ * (lon_ + 6), -.05, .03), (s_ * (lon_ + 8), .16, .02), (s_ * (lon_ + 9), .27, .002)], w=.22, root=.2, belly=.5, tip=.85, thick=.5) for i, (s_, lon_) in enumerate([(1, 118), (-1, 118), (1, 148), (-1, 148), (1, 178)])]
    masses.insert(0, _mass("back_m", "back", back, layer="back", tone="hair_dk", merge_shell=.04, shade_d=.03, n_sheen=0, line_w=1.6))
    masses += [cap, _mass("fringe_c", "fringe", fr, clamp=True, n_sheen=2, melt_root=True)]
    return dict(masses=masses, hairline=hl, ear_hidden=False, ring=True)


def s_pixie(FR, ctx):
    """a feminine crop: layered and soft, a long swept fringe to one side, wispy nape, ear shown"""
    p = ctx["part"]; hl = hairline_fn(centre=-.43, peak=.0, temple=-.2, pre_ear=.04, behind=.2, nape=.27, part=p)
    cap = _mass("cap", "cap", kind="cap", hairline=hl, flow=cap_flow(p))
    sw = 1 if p > -90 else -1
    fr = []
    t = [(74, -.1, .2), (50, -.16, .17), (24, -.24, .14), (-26, -.27, .13)]
    for i, (dl, y, w_) in enumerate(t):
        fr.append(_lock(f"fringe_c_{i}", [(p + dl * .1, -.5, .014), (p + dl * .5, -.47, .02), (p + dl * .86, -.34, .014), (p + dl * 1.05, y, .002)], w=w_, root=.44, belly=.38, tip=1.05, bias=.26, bend=.1, curl=.5, tier="primary" if i < 2 else "secondary"))
    masses = []
    for sg, lbl in ((1, "r"), (-1, "l")):
        near = sg == ctx["near"]
        locks = [_lock(f"side_{lbl}_a", [(sg * 72, -.28, .008), (sg * 88, -.1, .02), (sg * 92, .06, .02), (sg * 94, .18, .004)], w=.14, root=.46, belly=.42, tip=.85, bias=-.16 * sg, curl=-.6 * sg, tier="primary", tone="hair_mid"),
                 _lock(f"side_{lbl}_b", [(sg * 102, -.14, .006), (sg * 122, .02, .03), (sg * 126, .18, .03), (sg * 130, .27, .004)], w=.17, root=.2, belly=.44, tip=.9, bias=-.1 * sg, curl=.5 * sg, tier="primary")]
        masses.append(_mass(f"side_{lbl}", "side", locks, layer="far" if (not near and FR.ay > 16) else "front", tone="hair", sg=sg, n_sheen=1))
    back = [_lock(f"back_{i}", [(s_ * lon_, -.3, .04), (s_ * (lon_ + 8), -.02, .05), (s_ * (lon_ + 12), .22, .03), (s_ * (lon_ + 12), .33, .004)], w=.26, root=.4, belly=.5, tip=.9, thick=.5, curl=.5 * s_) for i, (s_, lon_) in enumerate([(1, 144), (-1, 144), (1, 172), (-1, 168)])]
    masses.insert(0, _mass("back_m", "back", back, layer="back", tone="hair_dk", merge_shell=.0, shade_d=.03, n_sheen=0, line_w=1.6))
    masses += [cap, _mass("fringe_c", "fringe", fr, clamp=True, n_sheen=2, melt_root=True)]
    return dict(masses=masses, hairline=hl, ear_hidden=False, ring=True)


def s_spiky(FR, ctx):
    """a spiky hero: a crown of wide wedges rising behind the cap (roots hidden, so they cannot read as attached ribbons), uneven in length and spacing, all leaning off the part; a jagged fringe. Even spikes read as a saw: checks HAIR_REPEATED_SPIKES"""
    p = ctx["part"]; hl = hairline_fn(centre=-.41, temple=-.18, pre_ear=-.02, behind=.16, nape=.24, part=p)
    cap = _mass("cap", "cap", kind="cap", hairline=hl, flow=cap_flow(p))
    sp = []
    table = [(-110, -.18, .13, -.9, .2), (-76, -.38, .2, -.8, .24), (-48, -.47, .17, -.7, .2), (-22, -.51, .3, -.45, .26), (6, -.53, .21, .15, .22), (32, -.51, .34, .55, .28), (62, -.42, .18, .75, .2), (92, -.28, .22, .9, .24), (118, -.16, .12, 1.0, .18)]
    for i, (lon_, y, ln, sx, w_) in enumerate(table):
        P0 = FR.surf(lon_, y, -.06); W0 = FR.to_world(P0); Wn = FR.normal(P0) @ FR.R.T; d = unit(Wn * .45 + np.array([sx * .1, -.9 if abs(lon_) < 62 else -.3, 0]))   # the top ones rise, the side ones lie along the head and lean out
        d2 = unit(d + np.array([sx * .55, .1, 0])); L0 = W0 + d * ln * .5
        sp.append(_lock(f"top_{i}", None, world=np.array([W0, L0, L0 + d2 * ln * .55]), w=w_, root=.95, belly=.25, tip=.95, bias=.12 * (1 if sx > 0 else -1), bend=.1 * sx, curl=.25 * (1 if sx > 0 else -1), tier="primary", thick=.5))
    tips = [(-60, -.13, .13), (-37, -.2, .12), (-14, -.1, .15), (9, -.18, .12), (31, -.09, .15), (54, -.17, .13), (70, -.11, .12)]; fr = []
    for i, (t_, y, w_) in enumerate(tips):
        sg = 1 if i % 2 else -1
        fr.append(_lock(f"fringe_c_{i}", [(p + t_ * .25, -.5, .018), (p + t_ * .78, -.42, .024), (p + t_ * 1.1, y, .004)], w=w_, root=.55, belly=.36, tip=.8, bias=.12 * sg, curl=.2 * sg, tier="primary" if i % 2 else "secondary"))
    masses = []
    for sg, lbl in ((1, "r"), (-1, "l")):
        near = sg == ctx["near"]
        locks = [_lock(f"side_{lbl}_a", [(sg * 74, -.3, .004), (sg * 88, -.12, .018), (sg * 92, .06, .012)], w=.13, root=.2, belly=.38, tip=.9, bias=-.14 * sg, curl=.5 * sg, tier="primary")]
        masses.append(_mass(f"side_{lbl}", "side", locks, layer="far" if (not near and FR.ay > 16) else "front", tone="hair", sg=sg, n_sheen=0, form_shade=False))
    back = [_lock(f"back_{i}", [(s_ * lon_, -.3, .03), (s_ * (lon_ + 6), -.05, .05), (s_ * (lon_ + 8), .2, .03), (s_ * (lon_ + 9), .32, .004)], w=.24, root=.2, belly=.5, tip=.9, thick=.5) for i, (s_, lon_) in enumerate([(1, 150), (-1, 150), (1, 178)])]
    masses = [_mass("top", "top", sp, layer="back", tone="hair", n_sheen=2, corner_deg=46.0), _mass("back_m", "back", back, layer="back", tone="hair_dk", merge_shell=.02, shade_d=.03, n_sheen=0, line_w=1.6)] + masses + [cap, _mass("fringe_c", "fringe", fr, clamp=True, n_sheen=1, melt_root=True)]
    return dict(masses=masses, hairline=hl, ear_hidden=False, ring=False)


def s_bun(FR, ctx):
    """drawn back from a soft part into a knot: flow lines carry the eye to the tie; a pair of face-framing tendrils; high or low knot"""
    p = ctx["part"]; hl = hairline_fn(centre=-.41, peak=.012, temple=-.15, pre_ear=-.01, behind=.2, nape=.36, part=p)
    pos = FR.hair.get("bun", "low"); yb, zb, r = (-.34, -.24, .2) if pos == "high" else (-.06, -.54, .19)
    cap = _mass("cap", "cap", kind="cap", hairline=hl, flow=[[(p + sg * a0, -.52, .012), (p + sg * a1, -.32, .018), (p + sg * a2, yb, .02)] for sg in (1, -1) for a0, a1, a2 in ((4, 72, 160), (12, 96, 172), (24, 118, 178), (40, 134, 180))])
    Cw = FR.to_world(np.array([0.0, yb, zb])); knot = []
    # the wraps of the knot: crescent ribbons in the plane facing the viewer; a spiral, each wrap over the one before
    for i, (a0, a1, rr, w_) in enumerate([(-30, 250, 1.0, .19), (30, 280, .92, .17), (110, 340, .86, .15), (190, 400, .7, .13)]):
        pts = np.array([Cw + np.array([r * rr * math.cos(t * DEG), r * rr * math.sin(t * DEG), 0]) for t in np.linspace(a0, a1, 7)])
        knot.append(_lock(f"bun_{i}", None, world=pts, w=w_, root=.5, belly=.5, tip=.8, bias=.15, thick=.6, tier="primary" if i < 2 else "secondary"))
    tend = []
    for sg, lbl in ((1, "r"), (-1, "l")):
        near = sg == ctx["near"]
        locks = [_lock(f"side_{lbl}_a", [(sg * 74, -.24, .002), (sg * 88, -.08, .01), (sg * 96, .08, .014), (sg * 92, .18, .004)], w=.055, root=.6, belly=.34, tip=1.0, curl=-.3 * sg, tier="secondary", tone="hair_mid")]
        tend.append(_mass(f"side_{lbl}", "side", locks, layer="far" if (not near and FR.ay > 16) else "front", tone="hair_mid", sg=sg, n_sheen=0, form_shade=False))
    fr = [_lock("fringe_c_0", [(p + 2, -.5, .012), (p + 34, -.42, .016), (p + 70, -.22, .01), (p + 84, -.1, .002)], w=.13, root=.4, belly=.42, tip=1.0, bias=.25, curl=.3, tier="secondary"), _lock("fringe_c_1", [(p - 2, -.5, .012), (p - 34, -.42, .016), (p - 70, -.22, .01), (p - 84, -.1, .002)], w=.13, root=.4, belly=.42, tip=1.0, bias=-.25, curl=-.3, tier="secondary")]
    masses = [_mass("back_fill", "back", [], kind="shell", y_max=.2, layer="back", tone="hair_dk"), _mass("bun", "bun", knot, layer="back" if abs(FR.yaw) < 165 else "front", tone="hair", shade_d=.03, n_sheen=2, keep_holes=False, corner_deg=60.0)] + tend + [cap, _mass("fringe_c", "fringe", fr, n_sheen=0)]
    return dict(masses=masses, hairline=hl, ear_hidden=False, ring=True)


def s_ponytail(FR, ctx):
    """pulled to a tie high on the back (T11: gather point, every lock converging): a tail that falls in an S and answers the wind; layered bangs (jagged:true is Kai's zigzag fringe), a lock left free at each temple. twin:true ties two"""
    p = ctx["part"]; lg = ctx["length"]; twin = bool(FR.hair.get("twin")); jag = bool(FR.hair.get("jagged")); hl = hairline_fn(centre=-.42, peak=.012, temple=-.2, pre_ear=-.02, behind=.12, nape=.3, part=p)
    tie = (-.22, -.42) if not twin else None
    cap = _mass("cap", "cap", kind="cap", hairline=hl, flow=[[(p + sg * a0, -.52, .012), (p + sg * a1, -.34, .02), (p + sg * a2, -.2, .03)] for sg in (1, -1) for a0, a1, a2 in ((6, 90, 165), (16, 112, 172), (32, 128, 178))])
    masses = [_mass("back_fill", "back", [], kind="shell", y_max=.16, layer="back", tone="hair_dk")]
    tails = [(0.0, "m")] if not twin else [(112.0, "l"), (-112.0, "r")]
    for lon_t, lbl in tails:
        lv2 = int(FR.hair.get("_level", 1)) >= 2 and not twin        # level 2: the tail is tied high and stays on its own side of the head whichever way the head turns; before, the sign of the near side moved it and it read as a side lock
        sg = (1 if lon_t >= 0 else -1) if twin else ((int(FR.hair.get("tail_side", 1)) or 1) if lv2 else (-ctx["near"] or 1))
        if twin: yt, zt = -.3, .0; root3 = np.array([sg * .36, yt, -.1])
        elif lv2: root3 = np.array([sg * .07, float(FR.hair.get("tie_y", -.4)), -.42])
        else: root3 = np.array([0.0, tie[0], -.5])
        Wr = FR.to_world(root3); wind_sign = 1 if FR.wind[0] >= 0 else -1
        L = []
        for i, (dx, wd, ln, ph) in enumerate([(-.05, .3, 1.0, 0), (.06, .28, .9, 1.5), (0, .26, 1.08, 3.0)] if not lv2 else [(-.11, .44, 1.0, 0), (.13, .4, .92, 1.5), (.01, .46, 1.08, 3.0)]):
            start = Wr + np.array([dx, 0.0, .02 * i])
            f = dict(len=ln * lg * (1.3 if not twin else 1.15), stiff=.25, phase=ph * 2.2, flow=[(.32 * (sg if (twin or lv2) else 1)) + (.5 * wind_sign if abs(FR.wind[0]) > .1 else 0), -.28, -.15], grav=.9)
            stem = [start, start + np.array([.05, -.05, -.03]), start + np.array([.09 * sg, .02, -.08])] if not lv2 else [start, start + np.array([.12 * sg, .1, -.06]), start + np.array([.3 * sg, .14 + .02 * i, -.1])]       # level 2: up and out from the tie, the sweep of a high tail
            L.append(_lock(f"tail_{lbl}_{i}", None, world=np.array(stem), free=f, w=wd, root=.3, belly=.34, tip=1.05, bias=.12 * (1 if i % 2 else -1), wave=.022, wave_n=1.3 + .4 * i, wave_ph=ph, curl=.55 * sg, thick=.5, tier="primary" if i == 0 else "secondary"))
        masses.append(_mass(f"tail_{lbl}", "tail", L, layer="back", tone="hair_dk", shade_d=.03, n_sheen=2, sheen_tone="hair_mid", line_w=1.65))
        # the tie: a small band over the gathered root
        masses.append(_mass(f"tie_{lbl}", "tie", [_lock(f"tie_{lbl}_k", None, world=np.array([Wr + np.array([-.06, -.01, .02]), Wr + np.array([0, -.035, .03]), Wr + np.array([.06, -.01, .02])]), w=.085, root=.8, belly=.5, tip=.4, thick=.9, tier="accent", tone="dress")], layer="back", tone="dress", no_divisions=True, form_shade=False, n_sheen=0, line_w=1.2))
    for sg, lbl in ((1, "r"), (-1, "l")):
        near = sg == ctx["near"]
        locks = [_lock(f"side_{lbl}_a", [(sg * 70, -.26, .004), (sg * 86, -.1, .016), (sg * 92, .06, .02), (sg * 90, .22, .012)], w=.1, root=.2, belly=.4, tip=.95, bias=-.14 * sg, curl=.35 * sg, wave=.012, wave_n=1.0, tier="primary", tone="hair_mid")]
        masses.append(_mass(f"side_{lbl}", "side", locks, layer="far" if (not near and FR.ay > 16) else "front", tone="hair_mid", sg=sg, n_sheen=1))
    if jag:
        t = [(-56, -.14, .16), (-34, -.2, .13), (-14, -.12, .16), (6, -.18, .13), (26, -.1, .16), (46, -.17, .13), (62, -.11, .13)]; fr = []
        for i, (a, y, w_) in enumerate(t):
            fr.append(_lock(f"fringe_c_{i}", [(p + a * .22, -.5, .014), (p + a * .7, -.42, .02), (p + a * 1.1, y, .004)], w=w_, root=.55, belly=.36, tip=.8, bias=.14 * (1 if i % 2 else -1), curl=.2 * (1 if i % 2 else -1), tier="primary" if i % 2 else "secondary"))
    else:
        t = [(62, -.12, .21), (32, -.2, .16), (-30, -.24, .16), (-58, -.15, .19)]; fr = []
        for i, (a, y, w_) in enumerate(t):
            sg = 1 if a > 0 else -1
            fr.append(_lock(f"fringe_c_{i}", [(p + sg * 3, -.5, .012), (p + a * .4, -.47, .018), (p + a * .85, -.33, .014), (p + a * 1.05, y, .002)], w=w_, root=.44, belly=.38, tip=1.05, bias=.3 * sg, bend=.14 * sg, curl=.3 * sg, tier="primary"))
    masses += [cap, _mass("fringe_c", "fringe", fr, clamp=True, n_sheen=2, melt_root=True)]
    return dict(masses=masses, hairline=hl, ear_hidden=False, ring=True)


def s_braids(FR, ctx):
    """twin plaits from a centre part: the hair is drawn down behind each ear to a plait, and each plait falls over the shoulder, sectioned as a chain of alternating lobes"""
    p = ctx["part"]; lg = ctx["length"]; hl = hairline_fn(centre=-.41, peak=.02, temple=-.14, pre_ear=.0, behind=.22, nape=.3, part=p)
    cap = _mass("cap", "cap", kind="cap", hairline=hl, flow=[[(p + sg * a0, -.52, .01), (p + sg * a1, -.3, .016), (p + sg * a2, .05, .012)] for sg in (1, -1) for a0, a1, a2 in ((4, 66, 104), (10, 84, 112), (22, 104, 128))])
    masses = [_mass("back_fill", "back", [], kind="shell", y_max=.18, layer="back", tone="hair_dk")]
    for sg, lbl in ((1, "r"), (-1, "l")):
        near = sg == ctx["near"]; root3 = np.array([sg * (FR.hw + FR.vs + .02), .1, -.05]); Wr = FR.to_world(root3)
        f = dict(len=1.05 * lg, stiff=.4, phase=sg, flow=[sg * .05, 0, .2], front=True, grav=1.0)
        lk = _lock(f"braid_{lbl}", None, world=np.array([Wr, Wr + np.array([sg * .012, .05, .02]), Wr + np.array([sg * .02, .12, .05])]), free=f, w=.17, belly=.2, tip=.3, root=.9, thick=1.0, tier="primary", pitch=.058)
        m_br = _mass(f"braid_{lbl}", "braid", [lk], layer="far" if (not near and FR.ay > 24) else "front", kind="braid", tone="hair", sheen_tone="hair_lit")
        # the plaited side: a band of hair from the temple down behind the ear to the plait's top (where the fall is gathered)
        side = [_lock(f"side_{lbl}_a", [(sg * 70, -.22, .01), (sg * 88, -.08, .02), (sg * 98, .04, .02), (sg * 102, .14, .01)], w=.13, root=.2, belly=.45, tip=.9, bias=-.1 * sg, tier="primary", tone="hair")]
        masses.append(_mass(f"side_{lbl}", "side", side, layer="far" if (not near and FR.ay > 24) else "front", tone="hair", sg=sg, n_sheen=0, form_shade=False))
        masses.append(m_br)
    R = [_lock("fringe_c_0", [(p + 3, -.5, .01), (p + 26, -.48, .016), (p + 56, -.36, .016), (p + 74, -.2, .006), (p + 82, -.06, .001)], w=.16, root=.1, belly=.4, tip=1.05, bias=.3, bend=.18, curl=.3, tier="primary"),
         _lock("fringe_c_1", [(p - 3, -.5, .01), (p - 26, -.48, .016), (p - 56, -.36, .016), (p - 74, -.2, .006), (p - 82, -.06, .001)], w=.16, root=.1, belly=.4, tip=1.05, bias=-.3, bend=-.18, curl=-.3, tier="primary")]
    masses += [cap, _mass("fringe_c", "fringe", R, clamp=True, n_sheen=1)]
    return dict(masses=masses, hairline=hl, ear_hidden=True, ring=True)


def s_curly(FR, ctx):
    """soft long curls: everything is lobes, grouped in ringlet chains that run down the fall (a chain swings side to side as it descends, so the outline is lobed in a rhythm of bigger shapes, not an even row of bumps). Fringe curls are the smaller lobes"""
    p = ctx["part"]; lg = ctx["length"]; hl = hairline_fn(centre=-.42, peak=.0, temple=-.18, part=p); rng = seeded("curly", ctx["seed"])
    def chain(lon0, swing, y0, y1, r0, r1, ph=0.0, kind_r=1.0):
        out = []; n = int(max(4, (y1 - y0) / .1))
        for i, y in enumerate(np.linspace(y0, y1, n)):
            u = i / (n - 1); lon = lon0 + swing * math.sin(u * 6.4 + ph); out.append((lon + float(rng.uniform(-4, 4)), float(y) + float(rng.uniform(-.015, .015)), .03 + .06 * u, float(np.interp(u, [0, .8, 1], [r0, r0 * .95, r1])) * float(rng.uniform(.85, 1.2)) * kind_r))
        return out
    back = []
    for lon0, ph in [(100, 1.0), (-100, 2.2), (132, 3.0), (-132, .4), (160, 1.7), (-160, 2.6), (178, .8)]:
        back += chain(lon0, 12, -.1, 1.05 * lg if abs(lon0) > 150 else .95 * lg, .13, .08, ph)
    masses = [_mass("back_m", "back", [], kind="puff", lobes=back, on_shell=True, layer="back", tone="hair_dk", mark_p=.0, form_k=2.0)]
    for sg, lbl in ((1, "r"), (-1, "l")):
        near = sg == ctx["near"]
        if not near and FR.ay > 44: continue          # past this turn the far ringlets have gone behind the face; drawn, they float in front of the profile
        side = chain(sg * (88 + (24 * _tk(FR) if near else 0)), 9, -.1, .75 * lg, .1, .07, sg * 2.0) + chain(sg * (72 + (28 * _tk(FR) if near else 0)), 7, -.06, .4 * lg, .08, .065, sg * 2.4)
        masses.append(_mass(f"side_{lbl}", "side", [], kind="puff", lobes=side, on_shell=True, layer="far" if (not near and FR.ay > 16) else "front", tone="hair", mark_p=.5, arc_w=1.05, form_k=1.3, sg=sg))
    crown = []
    vis_c = -FR.yaw
    for lon_ in np.arange(-180, 180, 14.0):
        if abs((lon_ - vis_c + 180) % 360 - 180) > 112: continue
        for f_ in (.0, .2, .42, .66, .88):
            y0 = hl(lon_) - .012; y = FR.top_y() + (y0 - FR.top_y()) * (1 - f_) + float(rng.uniform(-.018, .018))
            crown.append((lon_ + float(rng.uniform(-5, 5)), y, .04 + float(rng.uniform(-.015, .015)), float(rng.uniform(.06, .095)) * (.82 if f_ < .1 else 1.05)))
    masses += [_mass("fringe_c", "fringe", [], kind="puff", lobes=crown, on_shell=True, layer="front", tone="hair", mark_p=.5, arc_w=1.1, form_k=1.1)]
    return dict(masses=masses, hairline=hl, ear_hidden=True, ring=False)


def s_coily(FR, ctx):
    """tightly coiled hair: a big rounded mass with a lobed edge (clustered lobes of varied size), the lobes run all over the visible head so there is no smooth cap, texture marks gathered toward edges and lit face; no strands, no locks"""
    p = ctx["part"]; hl = hairline_fn(centre=-.38, temple=-.2, pre_ear=-.02, behind=.1, nape=.22, part=p); rng = seeded("coily", ctx["seed"])
    # the outer cloud sits on the big clearance shell (T11.1 curly vol .18; coily is bigger, estimated)
    lobes = []
    for lon_ in np.arange(-180, 180, 13.0):
        for y_, kk in ((-.46, .9), (-.36, 1.05), (-.24, 1.05), (-.1, 1.0), (.04, .92), (.16, .8), (.26, .62)):
            jit = float(rng.uniform(-.02, .02)); r = float(rng.uniform(.062, .1)) * kk
            lobes.append((lon_ + float(rng.uniform(-5, 5)), y_ + jit, .02 + jit * .6, r * (1 if rng.rand() > .12 else 1.45)))
    back = _mass("back_m", "back", [], kind="puff", lobes=lobes, on_shell=True, layer="back", tone="hair_dk", arc_w=1.0, mark_p=.0, form_k=2.2, shade=False)
    fr_l = []
    vis_c = -FR.yaw
    for lon_ in np.arange(-180, 180, 8.0):
        d = abs((lon_ - vis_c + 180) % 360 - 180)
        if d > 104: continue
        for f_ in (0.0, .14, .3, .46, .6, .76, .9):
            y0 = hl(lon_) - .004; y = FR.top_y() + (y0 - FR.top_y()) * (1 - f_) + float(rng.uniform(-.015, .015))
            fr_l.append((lon_ + float(rng.uniform(-4, 4)), y, .03 + float(rng.uniform(-.012, .012)), float(rng.uniform(.042, .068)) * (1.05 if f_ < .1 else 1)))
    for lon_ in np.arange(-180, 180, 24.0):
        for f_ in (.04, .13):
            fr_l.append((lon_ + float(rng.uniform(-6, 6)), FR.top_y() + f_ * .9, .03, float(rng.uniform(.045, .07))))
    for lon_ in (-48, -28, -8, 12, 32, 52):             # the crown centre, where the rows thin out
        for y_ in (-.62, -.52, -.46):
            fr_l.append((lon_ + float(rng.uniform(-4, 4)), y_ + float(rng.uniform(-.015, .015)), .05, float(rng.uniform(.06, .085))))
    front = _mass("fringe_c", "fringe", [], kind="puff", lobes=fr_l, on_shell=True, layer="front", tone="hair", arc_w=.95, mark_p=.72, form_k=1.15)
    return dict(masses=[back, front], hairline=hl, ear_hidden=True, ring=False)


def s_locs(FR, ctx):
    """locs: sectioned roots on the cap, heavy rope locks that hang and sit on the shoulders, each its own form; a few short ones frame the face"""
    p = ctx["part"]; lg = ctx["length"]; hl = hairline_fn(centre=-.41, peak=.0, temple=-.2, pre_ear=.0, behind=.12, nape=.24, part=p); near = ctx["near"]; rng = seeded("locs", ctx["seed"])
    cap = _mass("cap", "cap", kind="cap", hairline=hl, flow=[[(p + a, -.52, .01), (p + a * 1.0 + sg * 40, -.34, .012), (p + a + sg * 74, -.12, .012)] for sg, a in ((1, 8), (1, 30), (1, 54), (-1, -8), (-1, -30), (-1, -54))])
    back = []
    for i, lon_ in enumerate(np.arange(-168, 168.1, 29.0)):
        if abs(lon_) < 86: continue
        back.append(_lock(f"back_{i}", [(lon_, -.22, .03), (lon_ + 4, -.06, .06), (lon_ + 6, .1, .08)], w=.11, root=.3, belly=.4, tip=.5, thick=.9, tick=.05, free=dict(len=float(rng.uniform(.75, 1.15)) * lg, stiff=.5, phase=i), wave=.008, wave_n=2.0, wave_ph=i * 1.1, tier="primary" if i % 2 else "secondary"))
    masses = [_mass("back_m", "back", back, layer="back", tone="hair_dk", kind="rope", no_outline=True)]
    for sg, lbl in ((1, "r"), (-1, "l")):
        near_s = sg == near; dl = 30 * _tk(FR) * (1 if near_s else 0); lon = lambda v: sg * (v + dl); L = []
        for i, l0 in enumerate((56, 70, 85)):
            ln = float(rng.uniform(.45, .85)) * lg * (1.0 if i else .6)
            L.append(_lock(f"side_{lbl}_{i}", [(lon(l0), -.28, .01), (lon(l0 + 6), -.08, .03), (lon(l0 + 8), .1, .04)], w=.105, root=.3, belly=.35, tip=.55, thick=.9, tick=.05, free=dict(len=ln, stiff=.45, front=True, phase=i + sg), tier="primary", tone="hair_mid" if i == 1 else "hair"))
        masses.append(_mass(f"side_{lbl}", "side", L, layer="far" if (not near_s and FR.ay > 16) else "front", kind="rope", tone="hair", sg=sg, no_outline=True))
    masses += [cap]
    fr = []
    for i, (a, y, w_) in enumerate([(66, -.07, .09), (34, -.3, .08), (-30, -.31, .08), (-66, -.07, .09)]):
        sg = 1 if a > 0 else -1
        fr.append(_lock(f"fringe_c_{i}", [(p + sg * 4, -.5, .014), (p + a * .45, -.46, .018), (p + a * .9, -.32, .018), (p + a * 1.03, y, .006)], w=w_, root=.6, belly=.4, tip=.45, thick=.9, tick=.05, bend=.15 * sg, tier="secondary"))
    masses += [_mass("fringe_c", "fringe", fr, clamp=True, kind="rope", no_outline=True)]
    return dict(masses=masses, hairline=hl, ear_hidden=False, ring=False)


# ---- style table and painting entry points
STYLES = {"long_swept": s_long_swept, "curtain": s_curtain, "bob": s_bob, "short": s_short, "pixie": s_pixie, "spiky": s_spiky, "bun": s_bun, "ponytail": s_ponytail, "braids": s_braids, "curly": s_curly, "coily": s_coily, "locs": s_locs}
DEFAULT_PART = {"long_swept": -8.0, "curtain": 0.0, "short": 16.0, "pixie": -22.0, "ponytail": -6.0, "braids": 0.0, "bob": 0.0, "spiky": 0.0, "curly": -6.0, "coily": 0.0, "locs": 6.0, "bun": 0.0}
VOLUME_ONLY = set(STYLES) - {"long_swept", "short", "bun"}


def canon(style): return CANON_STYLE.get(style, style or "long_swept")


def volume_of(style, hair):
    v = VOLUME.get(style, (.08, .05, .06)); k = float(hair.get("volume", 1.0))
    return tuple(a * k for a in v)


def lock_of_part(part): return part


def paint_back(P, FR, model, lw, light):
    for m in model["masses"]:
        if m["layer"] in ("back", "far"):
            paint_mass(P, FR, m, lw, light, model); outline(P, m, lw)


def hl_ring_fn(FR, model):
    """the angel ring's height at each longitude (head frame)"""
    T = FR.top_y(); yr = T + RING_V * (.5 - T); c_ = -FR.yaw - 20.0; hl = model.get("hairline")
    # the band dips toward the sides: it runs over the crest of the hair, which falls away from the crown as it goes round the head; on an open forehead it rides the curtain, kept above the hairline
    part = float(FR.hair.get("part", 0.0))
    def y_(lon):
        base = yr + .11 * (((lon - c_ + 180) % 360 - 180) / 70.0) ** 2
        if hl is None: return base
        h_ = float(hl(lon))
        if h_ >= base: return base                      # bangs or a low hairline: the book's height
        if abs((lon - part + 180) % 360 - 180) < 24: return 9.0          # an open centre part has no band to carry the ring: off the hair, so nothing is drawn
        return h_ - .1 if h_ - .1 > -.47 else 9.0        # an open forehead: the ring rides the curtain above the hairline, but not up at the crown where there is no band to carry it
    return y_


def paint_front(P, FR, model, lw, light, face_id):
    fr = [m for m in model["masses"] if m["layer"] == "front"]
    cast_on_face(P, FR, model, light, face_id, lw)
    cap = next((m for m in fr if m.get("kind") == "cap"), None)
    for m in fr:
        if m.get("kind") == "cap":
            paint_mass(P, FR, m, lw, light, model); paint_cap(P, FR, m, lw, light); outline(P, m, lw, model)
        else:
            paint_mass(P, FR, m, lw, light, model); outline(P, m, lw, model)
    if model.get("ring") and cap is not None: angel_ring(P, FR, model, hl_ring_fn(FR, model), lw, light)
    paint_flyaways(P, FR, model, lw)


def cap_flow(p, sides=(1, -1)):
    """growth lines over the crown: from the parting back and down, over the side of the skull toward the ear and nape. They are what shows the hair's direction on a turned head; the crown's clumps, drawn as division lines on the cap"""
    out = []
    for sg in sides:
        for a0, a1, a2, y1, y2 in ((8, 70, 118, -.34, -.04), (14, 100, 150, -.36, -.0), (30, 125, 172, -.42, .08)):
            out.append([(p + sg * a0, -.52, .01), (p + sg * a1, y1, .012), (p + sg * a2, y2, .012)])
    return out


def paint_cap(P, FR, m, lw, light):
    """the crown: a plane of shade on the side away from the light, a soft band above the fringe (Vesna's crown_light)"""
    H = FR.H; g = m["poly"]; Ls = np.array(light)
    sh = g.difference(affinity.translate(g, Ls[0] * .09 * H, Ls[1] * .1 * H))
    if not sh.is_empty: P.S("hsf_cap", P_clip(sh, "hm_cap", P), "hair_deep", o=.55)
    # the lit plane of the crown (Vesna's and Mira's crown_light): a patch of shell, so it turns with the head and sits on the skull
    c_ = -FR.yaw + (-1 if light[0] < 0 else 1) * 22.0
    lons_a = np.linspace(c_ - 72, c_ + 72, 22); up = [FR.surf(float(l_), -.545 + .03 * (((l_ - c_) / 72) ** 2), .01) for l_ in lons_a]; dn = [FR.surf(float(l_), -.47 - .03 * math.cos(((l_ - c_) / 72) * math.pi / 2) + .06 * ((l_ - c_) / 72) ** 2, .01) for l_ in lons_a[::-1]]
    W_ = FR.to_world(np.array(up + dn)); N_ = np.array([FR.normal(p_) for p_ in (np.array(up + dn))]) @ FR.R.T
    if (N_[:, 2] > -.12).sum() > 20:
        band = Polygon(FR.scr(W_[N_[:, 2] > -.12])).buffer(0).buffer(.6)
        band = band.intersection(g.buffer(-.008 * H))
        if not band.is_empty and band.area > 10: P.S("hsf_cap_light", P_clip(band, "hm_cap", P), "hair_mid", o=.48)
    # growth lines
    inner = g.buffer(-.016 * H)
    for i, c in enumerate(m.get("flow") or []):
        W = FR.to_world(np.array([FR.surf(*q) for q in c])); W2 = catmull(W, 14)
        vis = np.array([float((FR.normal(FR.to_head(p_)) @ FR.R.T)[2]) for p_ in W2]) > .04
        if vis.sum() < 8: continue
        S = FR.scr(W2[vis]); ln = LineString(S).intersection(inner)
        segs = [q for q in lines(ln) if q.length > .08 * H]
        if not segs: continue
        q = max(segs, key=lambda x: x.length); C = np.array(q.coords)
        if len(C) < 3: C = resample(C, 4)
        C = resample(C, max(6, min(12, int(q.length / (.05 * H))))); wd = lw(1.15)
        if np.linalg.norm(C[0] - FR.scr(W2[vis][0])) > np.linalg.norm(C[-1] - FR.scr(W2[vis][0])): C = C[::-1]
        stroke_path(P, f"hd_cap_{i}", open_path(C, np.linspace(0, 1, 6)), "hair_deep", [[0, wd * .2], [.45, wd * .9], [1, wd * .55]], .9)
