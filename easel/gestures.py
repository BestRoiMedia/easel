"""Strokes without a hand: Claude states INTENT (a gesture), the engine produces believable pen data.

A gesture -> one or more strokes {"points": [[x,y],...], "pressure": [...], "tilt": [...]}. Points are spaced by a
synthetic SPEED profile (slow ends, fast middle, or an accelerating flick), so pen's velocity effectors see a real
hand; pressure follows a named profile; a little seeded tremor keeps lines from looking plotted.

GESTURE = {"g": KIND, ...common}
  points    {"points": [[x,y] | "@anchor", ...], "smooth": true}               explicit path (spline through them)
  line      {"from": P, "to": P, "bow": 0.0}                                   bow = sideways bulge, fraction of length
  persp     {"from": P, "vp": "persp.vp0" | [x,y], "length": L | "to_x": X | "to_y": Y}   ruler line toward a VP
  arc       {"c": P, "r": R | [rx, ry], "a0": deg, "a1": deg, "rotate": 0, "bias": 0, "flat": 0}  y down; the default is a true circular
            arc (old documents replay unchanged); pass "bias": 0.35, "flat": 0.15 for a hand arc (not a compass arc)
  ellipse   {"c": P, "r": [rx, ry], "rotate": 0, "start": 200, "overlap": 14}   closed loop drawn past its start
  c_curve   {"from": P, "to": P, "bulge": 0.25}                                one-sided curve (signed bulge)
  s_curve   {"from": P, "to": P, "bulge": 0.2}                                 S: bulges one way then the other
  flick     {"from": P, "to": P, "bulge": 0.08}                                fast accelerating stroke, tapers to nothing
  follow    {"target": ITEM_ID, "t0": 0, "t1": 1, "offset": 3}                follow / offset / parallel an existing line
  hatch     {"region": REGION, "angle": 45, "spacing": 4, "bend": 0, "inset": 0.2}         flick field clipped to region
            "value": 0..0.85 (ladder: 1-3 layers, cross layers 40/85 deg off, never 90; spacing in stroke widths),
            "preset": soft|hard|knit|loose_cloth|ruled, "direction": auto|down|up (auto = heavy end in the dark)
  build     {"points": [...], "count": 4}   a long contour built from overlapping short tapered strokes
  contour_hatch {"region": REGION, "spacing": 3, "count": 4, "amount": 0.35, "light": [x,y]}  form-following arcs
                                                                               on the region's shadow side
  scribble  {"region": REGION, "angle": 30, "spacing": 3}                      one continuous zig-zag fill stroke
  mark      {"knots"|"points", "family": "broad|structural|tentative|accent|contour", ...}   expressive intent: knots carry width/opacity/tilt/rotation (see MARK below); a knot edit changes only its spans
  path      {"path": PATH | "M 0 0 C ...", "width": PROFILE}                  a native Bezier centreline (curves.py PATH or SVG path data). The curve is
            flattened at a fixed tolerance, never resampled or tremored by default, so the line lies on its nodes. PROFILE = [[u, full_width], ...] stations along
            normalized arc length (monotone cubic between them) or one number; with no width the op's weight and brush apply as for any stroke.
            Edit nodes by id with the op's "nodes" key (see `easel.py ops`).
common: "pressure": "ease"|"flick"|"press"|"even"|"swell"|"fade"|[..], "speed": "natural"|"flick"|"even"|[..],
        "tilt": 0.5 | [..], "tremor": 0.12 (units), "stabilize": 0.0..1, "n": points per stroke, "seed": int
REGION = "r3" | region name (flats) | item id | {"shape": PEN_SHAPE} | {"poly": [[x,y],...]}
"""
import math, random
import numpy as np
from shapely.geometry import LineString, Point, Polygon
import curves as CV
from core import pen, BadOp

PATH_TOL = 0.05    # curves.FLATTEN_TOL: drawing units, independent of ppu; results rounded to 1e-3 by curves.flatten
PATH_STEP = 1.5    # estimated: spacing of the extra samples on straight runs so pressure still varies along a long chord; vertices are never moved
PROFILES = ("ease", "flick", "press", "even", "swell", "fade")
# hatch value ladder (value, layers, spacing in stroke widths). CALIBRATED on our renders (2026-11-08): a flicked
# hatch stroke covers ~0.43 of its nominal width, so one layer at spacing s gives value ~0.43/s and n crossed layers
# give 1-(1-0.43/s)^n. The book's spacings (6, 3.5, 4, 3, 2.5) rendered at about HALF the asked value; these hit it.
HATCH_EFF = 0.43
HATCH_LADDER = [(v, n, round(HATCH_EFF / (1 - (1 - v) ** (1.0 / n)), 2)) for v, n in ((0.15, 1), (0.3, 1), (0.45, 2), (0.6, 2), (0.75, 3))]
HATCH_PRESETS = {"soft": {"angle": 50, "jitter": 0.3, "inset": 0.25, "bend": 0.15},
                 "hard": {"angle": 35, "jitter": 0.12, "inset": 0.08, "cross_offset": 55},
                 "knit": {"angle": 60, "jitter": 0.2, "inset": 0.05},
                 "loose_cloth": {"angle": 70, "jitter": 0.35, "inset": 0.3, "bend": 0.25},
                 "ruled": {"angle": 90, "jitter": 0.0, "inset": 0.0, "pressure": "even", "speed": "even", "tremor": 0.0}}


def unit_light(l, st):
    if l is None: return np.asarray(pen.unit(st.light)) if st is not None else None
    return np.asarray(pen.unit(l))


# ===================================================================== points / anchors
def pt(p, st):
    if isinstance(p, str):
        k = p[1:] if p.startswith("@") else p
        if k not in st.anchors:
            raise BadOp(f"unknown anchor '{p}'", f"anchors: {', '.join(sorted(st.anchors))[:400] or '(none)'}; add one with "
                        "{\"op\": \"anchor\", \"name\": ..., \"at\": [x, y]}")
        return tuple(map(float, st.anchors[k]))
    if isinstance(p, dict) and "head" in p:   # a point on a constructed head's surface (unit coords: x -1..1, y crown -1..chin 1)
        import construct as CN
        return tuple(map(float, CN.head_point(st, p["head"], p["uv"])))
    if isinstance(p, dict):
        b = pt(p["at"], st); return (b[0] + p.get("dx", 0.0), b[1] + p.get("dy", 0.0))
    if not isinstance(p, (list, tuple)) or len(p) < 2: raise BadOp(f"bad point {p!r}", "use [x, y] or \"@anchor\"")
    return (float(p[0]), float(p[1]))


# ===================================================================== profiles
def pressure_profile(kind, u):
    u = np.asarray(u, float)
    if isinstance(kind, (list, tuple)): return np.interp(u, np.linspace(0, 1, len(kind)), kind)
    if isinstance(kind, (int, float)): return np.full_like(u, float(kind))
    if kind == "ease":   # press in, hold, lift off: the default hand
        return 0.45 + 0.55 * pen.smoothstep(0, 0.2, u) * (1 - 0.55 * pen.smoothstep(0.72, 1, u))
    if kind == "flick": return 1.0 - 0.92 * pen.smoothstep(0.08, 1.0, u) ** 0.8
    if kind == "press": return 0.35 + 0.65 * pen.smoothstep(0.2, 1, u)
    if kind == "even": return np.full_like(u, 0.85)
    if kind == "swell": return 0.25 + 0.75 * np.sin(np.pi * np.clip(u, 0, 1)) ** 0.8
    if kind == "fade": return 0.95 - 0.75 * u
    raise BadOp(f"unknown pressure profile '{kind}'", f"one of {', '.join(PROFILES)} or a list of 0..1 values")


def speed_profile(kind, u):
    u = np.asarray(u, float)
    if isinstance(kind, (list, tuple)): return np.maximum(0.05, np.interp(u, np.linspace(0, 1, len(kind)), kind))
    if kind in (None, "natural"): return 0.25 + 0.75 * np.sin(np.pi * np.clip(u, 0.02, 0.98)) ** 0.7   # slow-fast-slow
    if kind == "flick": return 0.3 + 0.7 * u ** 0.6                                                       # accelerating
    if kind == "even": return np.ones_like(u)
    raise BadOp(f"unknown speed profile '{kind}'", "natural | flick | even | list")


def time_sample(dense, n, speed, closed=False):
    """resample a dense polyline at equal TIME steps: spacing grows where the hand is fast"""
    P = np.asarray(dense, float)
    seg = np.hypot(*np.diff(P, axis=0).T); s = np.concatenate([[0], np.cumsum(seg)]); L = s[-1]
    if L < 1e-6: return P[:1].repeat(2, 0), np.array([0.0, 1.0]), np.array([0.5, 0.5])
    u = s / L; v = speed_profile(speed, u)
    dt = np.concatenate([[0], np.diff(s) / ((v[1:] + v[:-1]) / 2)]); T = np.cumsum(dt); T /= T[-1]
    tt = np.linspace(0, 1, n)
    out = np.stack([np.interp(tt, T, P[:, 0]), np.interp(tt, T, P[:, 1])], 1)
    uu = np.interp(tt, T, u)
    return out, uu, speed_profile(speed, uu)


def tremor(P, amp, seed, closed=False):
    if amp <= 0 or len(P) < 3: return P
    N = pen.normals(P, closed); nz = pen.Noise1(seed, n=11)
    L = float(np.hypot(*np.diff(P, axis=0).T).sum())
    d = np.array([nz(i / len(P) * max(2.0, L / 9)) for i in range(len(P))]) * amp
    if not closed: d[0] *= 0.3; d[-1] *= 0.3
    return P + N * d[:, None]


def finish(dense, g, seed, closed=False, default_pressure="ease", default_speed="natural", n=None, thin_by_speed=0.22,
           corners=None):
    """dense centreline -> stroke dict with synthetic pressure/velocity/tilt. corners = points that must survive the
    time sampling exactly (a hand slows down INTO a corner: it is always a sample)."""
    L = float(np.hypot(*np.diff(np.asarray(dense, float), axis=0).T).sum()) if len(dense) > 1 else 0.0
    n = int(g.get("n") or max(8, min(60, L / 3.5)))
    P, u, v = time_sample(dense, n, g.get("speed", default_speed), closed)
    if corners:
        D = np.asarray(dense, float); s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(D, axis=0).T))]); s /= (s[-1] or 1)
        for c in corners:
            uc = float(s[int(np.argmin(np.hypot(*(D - c).T)))])
            j = int(np.searchsorted(u, uc))
            if 0 < j < len(u):
                P = np.insert(P, j, c, axis=0); v = np.insert(v, j, min(v[j - 1], v[j]) * 0.5); u = np.insert(u, j, uc)
    P = tremor(P, g.get("tremor", 0.12), seed, closed)
    if g.get("stabilize"):
        import brushes
        P = brushes.stabilize(P, float(g["stabilize"]), 0.0, np.zeros(len(P)))
    pr = pressure_profile(g.get("pressure", default_pressure), u)
    vn = (v - v.min()) / (np.ptp(v) + 1e-6) if np.ptp(v) > 1e-6 else np.zeros_like(v)
    pr = np.clip(pr * (1 - thin_by_speed * vn), 0.02, 1)   # speed-thinned lines (fast = thinner)
    tilt = g.get("tilt", 0.5)
    tl = np.interp(u, np.linspace(0, 1, len(tilt)), tilt) if isinstance(tilt, (list, tuple)) else np.full(len(u), float(tilt))
    return {"points": np.round(P, 3).tolist(), "pressure": np.round(pr, 3).tolist(), "tilt": np.round(tl, 3).tolist(),
            "closed": closed, "length": round(L, 2), "speed_mean": round(float(np.mean(v)), 3)}


# ===================================================================== native curves
def read_path(src, fill_rule=None):
    """PATH dict | SVG path data | {"type": "path", "d": "M..."} -> a normalized, validated PATH"""
    try:
        if isinstance(src, str): p = CV.parse_svg(src)
        elif isinstance(src, dict) and "d" in src: p = CV.parse_svg(src["d"])
        elif isinstance(src, dict): p = CV.normalize(src)
        else: raise CV.CurveError(f"a path is a PATH dict or SVG path data, got {type(src).__name__}")
        if isinstance(src, dict) and src.get("fill_rule"): p["fill_rule"] = src["fill_rule"]
        if fill_rule: p["fill_rule"] = fill_rule
        bad = CV.validate(p)
    except CV.CurveError as e:
        raise BadOp(f"bad path: {e}", 'a PATH {"subpaths": [{"closed": true, "nodes": [{"id": "n1", "p": [x, y], "in": null, "out": null, "join": "corner"}]}]} or {"d": "M 0 0 C 1 1 2 2 3 3"}')
    if bad: raise BadOp(f"bad path: {bad[0]}", "see the PATH format in curves.py")
    return p


def edit_nodes(p, edits):
    """apply an op's "nodes" edits: {NODE_ID: {"p": [x, y], "dp": [dx, dy], "in": [dx, dy]|null, "out": [dx, dy]|null, "q": [dx, dy], "join": ...}}, in the
    path's own node order. Values are absolute against the authored path, so re-applying the same edit changes nothing."""
    if not edits: return p
    known = CV.node_ids(p)
    unknown = sorted(set(edits) - set(known))
    if unknown: raise BadOp(f"no node {unknown[0]!r} in this path", f"node ids: {', '.join(known)[:400]}")
    try:
        for nid in known:
            e = edits.get(nid)
            if not e: continue
            if "dp" in e: p = CV.move_node(p, nid, e["dp"])
            if "p" in e: p = CV.set_point(p, nid, e["p"])
            for side in ("in", "out"):
                if side in e: p = CV.set_handle(p, nid, side, e[side])
            if "q" in e:
                q = CV.normalize(p); nd = CV.find_node(q, nid)[2]
                if nd.get("seg") != "quad": raise BadOp(f"node {nid} does not start a quadratic", "\"q\" edits the control point of a quadratic segment; use \"out\" on a cubic")
                nd["q"] = [float(e["q"][0]), float(e["q"][1])]; p = CV.normalize(q)
            if "join" in e: p = CV.set_join(p, nid, e["join"])
    except CV.CurveError as e:
        raise BadOp(f"bad node edit: {e}", "see the node keys in `easel.py ops`")
    return p


def resolve_path(src, nodes=None):
    """-> (authored PATH, PATH with the op's node edits applied)"""
    base = read_path(src)
    return base, edit_nodes(base, nodes)


def flat_shape(cur):
    """a resolved PATH -> a pen SHAPE (the only place a curve becomes polygons for a fill)"""
    shp = CV.to_pen_shape(cur, PATH_TOL)
    if shp is None: raise BadOp("this path encloses no area", "a fill needs a closed outline; draw an open line with {\"g\": \"path\"}")
    return shp


def flatten_shape(s):
    """replace every {"type": "path"} inside a pen SHAPE (union, difference, ...) with polygons; everything else is untouched"""
    if isinstance(s, dict):
        if s.get("type") == "path": return flat_shape(read_path(s))
        return {k: (v if k == "points" else flatten_shape(v)) for k, v in s.items()}
    if isinstance(s, list): return [flatten_shape(v) for v in s]
    return s


def stations(width):
    """PROFILE -> [[u, full_width], ...]"""
    try: return CV._norm_stations(None if isinstance(width, (int, float)) else width, width if isinstance(width, (int, float)) else None)
    except (CV.CurveError, TypeError) as e: raise BadOp(f"bad width profile: {e}", "a number or [[u, width], ...] with u in 0..1")


def station_widths(points, st_):
    P = np.asarray(points, float)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
    return [round(CV.width_at(st_, float(u)), 3) for u in s / (s[-1] or 1)]


def _subdivide(P, step):
    """more samples on long chords; every input vertex stays exactly where it is"""
    out = [list(P[0])]
    for a, b in zip(P[:-1], P[1:]):
        n = int(math.hypot(b[0] - a[0], b[1] - a[1]) // step) + 1
        for i in range(1, n + 1): out.append([a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n])
    return out


def path_strokes(cur, g, seed):
    """one stroke per subpath. Point density comes from curve flatness, not from a time sample: the curve is the intent"""
    prof = stations(g["width"]) if g.get("width") is not None else None
    out = []
    for sp in CV.flatten(cur, PATH_TOL):
        P = sp["points"]
        if len(P) < 2: continue
        if sp["closed"]: P = P + [P[0]]
        D = np.asarray(_subdivide(P, float(g.get("step", PATH_STEP))), float)
        arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(D, axis=0).T))]); L = float(arc[-1]); u = arc / (L or 1)
        pr = np.clip(pressure_profile(g.get("pressure", "even"), u), 0.02, 1)
        tilt = g.get("tilt", 0.5)
        tl = np.interp(u, np.linspace(0, 1, len(tilt)), tilt) if isinstance(tilt, (list, tuple)) else np.full(len(u), float(tilt))
        if g.get("tremor"): D = tremor(D, float(g["tremor"]), seed, False)
        s = {"points": np.round(D, 3).tolist(), "pressure": np.round(pr, 3).tolist(), "tilt": np.round(tl, 3).tolist(), "closed": sp["closed"], "length": round(L, 2), "speed_mean": 0.5}
        if prof is not None: s["stations"] = prof
        out.append(s)
    return out


# ===================================================================== primitive curves (dense)
def _bez(a, c, b, k=48):
    t = np.linspace(0, 1, k)[:, None]; a, c, b = map(np.asarray, (a, c, b))
    return (1 - t) ** 2 * a + 2 * (1 - t) * t * c + t * t * b


def _cubic(a, c1, c2, b, k=60):
    t = np.linspace(0, 1, k)[:, None]; a, c1, c2, b = map(np.asarray, (a, c1, c2, b))
    return (1 - t) ** 3 * a + 3 * (1 - t) ** 2 * t * c1 + 3 * (1 - t) * t * t * c2 + t ** 3 * b


def _side(a, b):
    a, b = np.asarray(a), np.asarray(b); d = b - a; L = np.hypot(*d) or 1.0
    return d / L, np.array([-d[1], d[0]]) / L, L


def dense_line(a, b, bow=0.0):
    _, n, L = _side(a, b); m = (np.asarray(a) + np.asarray(b)) / 2 + n * bow * L
    return _bez(a, m, b, 24) if bow else np.linspace(a, b, 24)


def dense_arc(c, r, a0, a1, rot=0.0, k=None, bias=0.35, flat=0.15):
    """an arc that is NOT a compass arc (Speed: flats in curves): the tightest curvature sits at `bias` along it and a
    `flat` fraction runs almost straight. bias/flat 0 = a true circular arc (tag such items geometric)."""
    rx, ry = (r, r) if not isinstance(r, (list, tuple)) else r
    k = k or max(16, int(abs(a1 - a0) / 4))
    u = np.linspace(0, 1, k); t = np.radians(a0 + (a1 - a0) * u)
    if bias or flat:   # radius swells away from the tight spot and opens toward a flat
        tight = np.exp(-((u - bias) / 0.22) ** 2); far = np.exp(-((u - min(1.0, bias + 0.55)) / 0.18) ** 2) if flat else 0
        scale = 1 + 0.22 * (1 - tight) - 0.12 * tight + 0.9 * flat * far
        x = rx * np.cos(t) * scale; y = ry * np.sin(t) * scale
    else: x = rx * np.cos(t); y = ry * np.sin(t)
    cr, sr = math.cos(math.radians(rot)), math.sin(math.radians(rot))
    return np.stack([c[0] + x * cr - y * sr, c[1] + x * sr + y * cr], 1)


# ===================================================================== rulers (constraint helpers)
def ruler_vps(st, ruler):
    R = st.rulers.get(ruler)
    if not R or R.get("kind") != "perspective":
        raise BadOp(f"no perspective ruler '{ruler}'", "add {\"op\": \"ruler\", \"name\": \"persp\", \"kind\": \"perspective\", \"vps\": [[x,y],...]}")
    return R


def snap_direction(st, a, b, ruler):
    """snap segment a->b to the nearest ruler direction: toward/away from a VP, or vertical/horizontal as the
    ruler allows (1-point: VP + horizontal + vertical; 2-point: 2 VPs + vertical; 3-point: 3 VPs)"""
    R = ruler_vps(st, ruler); a = np.asarray(a, float); b = np.asarray(b, float)
    d = b - a; L = np.hypot(*d)
    if L < 1e-6: return tuple(b)
    cands = []
    for vp in R["vps"]:
        v = np.asarray(vp, float) - a; nv = np.hypot(*v)
        if nv > 1e-6: cands += [v / nv, -v / nv]
    nvp = len(R["vps"])
    if nvp <= 2: cands += [np.array([0, 1.0]), np.array([0, -1.0])]
    if nvp == 1: cands += [np.array([1.0, 0]), np.array([-1.0, 0])]
    best = max(cands, key=lambda c: float(c @ d))
    return tuple(a + best * float(best @ d))


def snap_poly(st, pts, ruler):
    out = [tuple(pts[0])]
    for q in pts[1:]: out.append(snap_direction(st, out[-1], q, ruler))
    return out


# ===================================================================== gestures
def build(g, st, region_of, item_line, seed=0):
    """GESTURE -> list of stroke dicts"""
    if not isinstance(g, dict) or "g" not in g:
        raise BadOp("gesture needs {\"g\": kind, ...}", "kinds: points line persp arc ellipse c_curve s_curve flick follow "
                    "hatch contour_hatch scribble path mark")
    k = g["g"]; snap = g.get("snap")
    if k == "path":
        cur = g.get("_curve")
        if cur is None: cur = read_path(g.get("path", g.get("d")))
        return path_strokes(cur, g, seed)
    if k == "mark":   # expressive intent (see MARK): one stroke per visible run, with the pressure the mark's channels give
        sm = synth_mark({a: b for a, b in g.items() if a != "g"}, seed); out = []
        for c in mark_centrelines(sm):
            pts = c["points"]; base = max(max(c["widths"]), 1e-6); out.append({"points": pts, "pressure": np.round(np.clip(np.asarray(c["widths"]) / base, 0.02, 1), 3).tolist(),
                       "tilt": np.interp(np.linspace(0, 1, len(pts)), np.linspace(0, 1, len(sm["tilt"])), sm["tilt"]).round(3).tolist(), "closed": False, "length": sm["length"], "speed_mean": round(float(np.mean(sm["speed"])), 3)})
        return out
    if k == "points":
        P = [pt(p, st) for p in g["points"]]
        if snap: P = snap_poly(st, P, snap)
        closed = bool(g.get("closed"))
        dense = pen.catmull_rom(P, closed=closed, samples=12, tension=g.get("tension", 0.4)) if g.get("smooth", True) and len(P) > 2 else P
        if closed and not g.get("smooth", True): dense = list(P) + [P[0]]
        corners = [tuple(p) for p in P[1:-1]] if not g.get("smooth", True) else None
        dense = _densify(dense)
        if closed:   # a hand closes a loop by drawing PAST its start, so the tapered tips overlap (no gap)
            ov = float(g.get("overlap", 0.07)); k = max(3, int(len(dense) * ov))
            dense = np.vstack([dense, dense[1:k]])
        return [finish(dense, g, seed, closed=False, corners=corners)]
    if k == "line":
        a, b = pt(g["from"], st), pt(g["to"], st)
        if snap: b = snap_direction(st, a, b, snap)
        return [finish(dense_line(a, b, g.get("bow", 0.0)), g, seed)]
    if k == "persp":
        a = np.asarray(pt(g["from"], st)); vp = g.get("vp", "persp.vp0")
        if isinstance(vp, str):
            rn, _, idx = vp.partition(".vp"); R = ruler_vps(st, rn); vp = R["vps"][int(idx or 0)]
        v = np.asarray(vp, float) - a; v /= (np.hypot(*v) or 1)
        if "to_x" in g: t = (g["to_x"] - a[0]) / (v[0] if abs(v[0]) > 1e-6 else 1e-6)
        elif "to_y" in g: t = (g["to_y"] - a[1]) / (v[1] if abs(v[1]) > 1e-6 else 1e-6)
        else: t = g.get("length", 20.0)
        return [finish(np.linspace(a, a + v * t, 24), g, seed)]
    if k == "arc":
        return [finish(dense_arc(pt(g["c"], st), g["r"], g.get("a0", 0), g.get("a1", 90), g.get("rotate", 0), None,
                               g.get("bias", 0), g.get("flat", 0)), g, seed)]   # exact by default (old documents replay unchanged); Speed arc: bias 0.35, flat 0.15
    if k == "ellipse":
        s0 = g.get("start", 200); ov = g.get("overlap", 14)
        return [finish(dense_arc(pt(g["c"], st), g["r"], s0, s0 + 360 + ov, g.get("rotate", 0), 90, g.get("bias", 0), g.get("flat", 0)), g, seed,   # closed: exact unless asked
                       default_pressure="swell")]
    if k in ("c_curve", "flick"):
        a, b = pt(g["from"], st), pt(g["to"], st); _, n, L = _side(a, b)
        m = (np.asarray(a) + np.asarray(b)) / 2 + n * g.get("bulge", 0.25 if k == "c_curve" else 0.06) * L
        dp, ds = ("flick", "flick") if k == "flick" else ("ease", "natural")
        return [finish(_bez(a, m, b), g, seed, default_pressure=dp, default_speed=ds, thin_by_speed=0.3 if k == "flick" else 0.22)]
    if k == "s_curve":
        a, b = pt(g["from"], st), pt(g["to"], st); dvec, n, L = _side(a, b); bl = g.get("bulge", 0.2)
        A = np.asarray(a); c1 = A + dvec * L / 3 + n * bl * L; c2 = A + dvec * 2 * L / 3 - n * bl * L
        return [finish(_cubic(a, c1, c2, b), g, seed)]
    if k == "follow":
        line = LineString(item_line(g["target"]))
        t0, t1 = g.get("t0", 0.0), g.get("t1", 1.0)
        from shapely.ops import substring
        sub = substring(line, min(t0, t1), max(t0, t1), normalized=True)
        if g.get("offset"): sub = sub.offset_curve(float(g["offset"]), quad_segs=8)
        P = np.asarray(sub.coords)
        if t1 < t0: P = P[::-1]
        return [finish(_densify(P), g, seed)]
    if k == "build":   # 3-5 overlapping short tapered strokes along one path (a long contour built up by hand)
        P = [pt(p, st) for p in g["points"]]
        dense = _densify(pen.catmull_rom(P, samples=12, tension=g.get("tension", 0.4)) if len(P) > 2 else P)
        n = int(g.get("count", 4)); D = np.asarray(dense); s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(D, axis=0).T))]); L = s[-1]
        rng = random.Random(seed); out = []; seg = L / n
        for i in range(n):
            a = max(0.0, i * seg - seg * rng.uniform(0.15, 0.35)); b = min(L, (i + 1) * seg + seg * rng.uniform(0.15, 0.35))
            m = (s >= a) & (s <= b)
            if m.sum() < 3: continue
            gg = dict(g); gg.setdefault("pressure", "swell"); gg.setdefault("tremor", 0.1)
            out.append(finish(D[m], gg, seed + i))
        return out
    if k in ("hatch", "contour_hatch", "scribble"):
        reg = region_of(g["region"])
        if reg is None or reg.is_empty: raise BadOp(f"empty region {g['region']!r}", "point the gesture at a filled region or a shape")
        return build_field(k, g, reg, st, seed)
    raise BadOp(f"unknown gesture '{k}'", "kinds: points line persp arc ellipse c_curve s_curve flick follow hatch contour_hatch scribble path")


def _densify(P, step=1.0):
    P = np.asarray(P, float)
    if len(P) < 2: return P
    Q, _ = pen.resample([tuple(p) for p in P], step)
    return Q if len(Q) >= 2 else P


def build_field(k, g, reg, st, seed):
    rnd = random.Random(seed)
    if k == "hatch":
        pr = HATCH_PRESETS.get(g.get("preset"), {})
        g = dict(pr, **g)
        w = float(g.get("_w", 0.8))
        layers = [(g.get("angle", 45), g.get("spacing", 4.0))]
        if g.get("value") is not None:   # value ladder: value -> layers, spacing (in stroke widths)
            v = float(g["value"]); a0 = g.get("angle", 45); off = g.get("cross_offset", 40)
            if v > 0.85: raise BadOp(f"hatch value {v} is past the ladder (> 0.85)", "spot it black instead (spot_blacks)")
            rung = min(HATCH_LADDER, key=lambda r: abs(r[0] - v))
            _, nl, sp = rung
            layers = [(a0 + [0, off, 85][i], sp * w) for i in range(nl)]
        out = []; Ld = unit_light(g.get("light"), st)
        for li, (ang, spc) in enumerate(layers):
            lines = pen.hatch_lines(reg, ang + (li * 3 if li else 0), spc, seed + 17 * li, g.get("jitter", 0.25),
                                    g.get("inset", 0.2), g.get("bend", 0.0), g.get("limit"))
            for i, ln in enumerate(lines):
                if g.get("alternate") and i % 2: ln = ln[::-1]
                dirn = g.get("direction", "auto" if g.get("value") is not None else None)
                if dirn == "auto" and Ld is not None:   # heavy end in the dark: the flick travels toward the light
                    if float(np.dot(np.subtract(ln[-1], ln[0]), Ld)) < 0: ln = ln[::-1]
                elif dirn == "down" and ln[-1][1] < ln[0][1]: ln = ln[::-1]
                elif dirn == "up" and ln[-1][1] > ln[0][1]: ln = ln[::-1]
                gg = dict(g); gg.setdefault("pressure", "flick"); gg.setdefault("speed", "flick"); gg.setdefault("tremor", 0.06)
                gg.pop("value", None)
                out.append(finish(_densify(ln), gg, seed + i + 101 * li, thin_by_speed=0.3))
        return out
    if k == "contour_hatch":
        L = pen.unit(g.get("light", st.light)); sp = g.get("spacing", 3.0); cnt = g.get("count", 4)
        shadow = pen.cel_shadow(reg, L, g.get("amount", 0.35)).buffer(sp * 0.6)
        out = []
        for i in range(1, cnt + 1):
            ring = reg.buffer(-sp * i * (1 + 0.06 * rnd.uniform(-1, 1)), quad_segs=12)
            if ring.is_empty: break
            for poly in pen._polys(ring):
                arcs = poly.exterior.intersection(shadow)
                for seg in (getattr(arcs, "geoms", None) or [arcs]):
                    if seg.geom_type != "LineString" or seg.length < sp * 2.5: continue
                    keep = 1 - 0.18 * i      # inner arcs shorter: the hatch fades toward the light
                    from shapely.ops import substring
                    a = (1 - keep) / 2; seg = substring(seg, a, 1 - a, normalized=True)
                    gg = dict(g); gg.setdefault("pressure", "swell"); gg.setdefault("tremor", 0.05)
                    out.append(finish(_densify(list(seg.coords)), gg, seed + 31 * i + len(out)))
        return out
    # scribble: hatch lines joined end to end, alternating direction (one continuous stroke)
    lines = pen.hatch_lines(reg, g.get("angle", 30), g.get("spacing", 3.0), seed, 0.1, 0.05, 0.0)
    if not lines: return []
    path = []
    for i, ln in enumerate(lines):
        path += (ln if i % 2 == 0 else ln[::-1])
    gg = dict(g); gg.setdefault("pressure", "even"); gg.setdefault("speed", "even"); gg.setdefault("n", min(400, len(path) * 3))
    return [finish(_densify(path), gg, seed)]


# ===================================================================== end snapping
def snap_ends(points, lines, dist, overshoot=0.4):
    """move free stroke ends that stop within `dist` of an existing line onto it (+ a little overshoot into the
    line) -> no near-misses. lines: list of LineString centrelines."""
    P = [list(p) for p in points]; moved = []
    if not lines: return P, moved
    for end in (0, -1):
        q = Point(P[end]); best = None
        for ln in lines:
            d = ln.distance(q)
            if d <= dist and (best is None or d < best[0]): best = (d, ln)
        if best and best[0] > 1e-3:
            tgt = best[1].interpolate(best[1].project(q)); v = np.array([tgt.x - q.x, tgt.y - q.y]); nv = np.hypot(*v)
            new = np.array([tgt.x, tgt.y]) + (v / nv * overshoot if nv > 1e-6 else 0)
            P[end] = new.tolist(); moved.append({"end": "start" if end == 0 else "end", "moved": round(float(best[0]), 2)})
    return P, moved


# ===================================================================== expressive marks (phase 27)
# A MARK is stroke INTENT in drawing units: knots (centreline control points with ids) plus channels stored on the knots.
# Nothing is keyed to normalized length or sample index, so a knot edit changes only the spans it touches:
#   width/opacity/tilt/rotation = knot values interpolated per span; end shape = distance in units from each end;
#   speed = local curvature + distance ramps; irregularity = value noise hashed from (seed, knot id, sub-knot).
# Synthesis never reads ppu: the same mark is the same geometry at any resolution.
#
# MARK = {"knots": [{"id": "k0", "p": [x, y], "w": 1.0, "o": 1.0, "t": 0.5, "r": 0.0, "corner": false, "in": [dx, dy], "out": [dx, dy]}, ...] | "points": [[x, y], ...],
#         "family": "broad|structural|tentative|accent|contour", "weight": full width, "start"/"end": "taper|blunt|fade|broken|none", "taper": [len0, len1],
#         "accel": 0..1, "decel": 0..1, "overshoot": [u0, u1] | u, "follow": {"len": u, "turn": deg}, "tilt": 0.5, "rotation": deg, "nib": 0..1, "opacity": 1.0,
#         "irregular": 0..1, "bow": fraction, "speed_thin": 0.22, "seed": int}
import zlib as _zlib

MARK_STEP = 0.75        # estimated: sample spacing in drawing units; sub-pixel at every ppu in use (vectors re-render at any size)
WAVELENGTH = 14.0       # estimated: units between weight-drift sub-knots; shorter reads as tremor, longer as no variation at all
TIP_TAPER = 0.08        # free-end rule already in ink.taper_free_ends
TIP_BLUNT = 0.68        # DATA/ink_fx_horror/lines.json auto_figures.manga2.silhouette.tip_over_median median 0.679
# taper lengths in units follow the median per-mille of figure height in lines.json (silhouette 16.5, interior 19.9, detail 7.35) at a 300-unit figure
FAMILIES = {            # weights and shapes for hand-chosen mark types (estimated from the drill plates); only the tip/taper numbers above are measured
    "broad":      {"weight": 2.6, "start": "taper", "end": "taper", "taper": [16.0, 26.0], "accel": 0.5, "decel": 0.35, "irregular": 0.12, "bow": 0.012, "opacity": 0.92, "speed_thin": 0.3},
    "structural": {"weight": 1.15, "start": "blunt", "end": "blunt", "taper": [3.0, 3.0], "accel": 0.15, "decel": 0.2, "irregular": 0.05, "bow": 0.004, "opacity": 1.0, "speed_thin": 0.15},
    "tentative":  {"weight": 0.62, "start": "fade", "end": "fade", "taper": [8.0, 14.0], "accel": 0.35, "decel": 0.35, "irregular": 0.3, "bow": 0.02, "opacity": 0.5, "speed_thin": 0.2},
    "accent":     {"weight": 0.45, "start": "taper", "end": "taper", "taper": [3.5, 6.0], "accel": 0.6, "decel": 0.1, "irregular": 0.06, "bow": 0.006, "opacity": 1.0, "speed_thin": 0.3},
    "contour":    {"weight": 1.2, "start": "blunt", "end": "blunt", "taper": [5.0, 5.0], "accel": 0.2, "decel": 0.2, "irregular": 0.1, "bow": 0.0, "opacity": 1.0, "speed_thin": 0.22},
}
END_KINDS = ("taper", "blunt", "fade", "broken", "tuck", "hairline", "none")
# peak_position_along_stroke in lines.json (silhouette, n=2080): p10 0.062, median 0.368, p90 0.845
PEAK_QUANTILES = ([0.0, 0.1, 0.5, 0.9, 1.0], [0.02, 0.062, 0.368, 0.845, 0.97])
TAPER_SHARE = 0.38      # lines.json: 30-45% of free ends taper (share_tips_below_0.55 0.299 silhouette, 0.447 detail; SUMMARY.md)


def _h01(*key):
    """deterministic 0..1 from a key (never Python's salted hash)"""
    return (_zlib.crc32(":".join(map(str, key)).encode()) & 0xffffffff) / 0xffffffff


def _sstep(x): x = np.clip(x, 0.0, 1.0); return x * x * (3 - 2 * x)


def mark_resolve(mark):
    """family defaults under the mark's own keys; knots normalized (ids k0.. when absent). Pure."""
    if not isinstance(mark, dict): raise BadOp("a mark is a JSON object", 'e.g. {"points": [[0,0],[9,3],[20,0]], "family": "structural"}')
    fam = mark.get("family", "contour")
    if fam not in FAMILIES: raise BadOp(f"unknown mark family '{fam}'", f"one of {', '.join(FAMILIES)}")
    m = dict(FAMILIES[fam]); m.update({k: v for k, v in mark.items() if v is not None})
    src = m.get("knots")
    if src is None:
        if "points" not in m: raise BadOp("a mark needs knots or points", '{"points": [[x, y], ...]}')
        src = [{"p": p} for p in m["points"]]
    if len(src) < 2: raise BadOp("a mark needs at least 2 knots", "add another point")
    K = []; seen = set()
    for i, k in enumerate(src):
        k = dict(k) if isinstance(k, dict) else {"p": k}
        k.setdefault("id", f"k{i}")
        if k["id"] in seen: raise BadOp(f"duplicate knot id {k['id']!r}", "knot ids must be unique within a mark")
        seen.add(k["id"]); k["p"] = [float(k["p"][0]), float(k["p"][1])]; K.append(k)
    m["knots"] = K
    for e in ("start", "end"):
        if m[e] not in END_KINDS: raise BadOp(f"unknown end '{m[e]}'", f"one of {', '.join(END_KINDS)}")
    return m


def _tangents(K, closed=False):
    """(in, out) tangent per knot: chord-scaled Catmull-Rom; a corner or an end is one-sided; explicit handles win. Depends only on the neighbours."""
    n = len(K); P = np.array([k["p"] for k in K], float); Tin = np.zeros((n, 2)); Tout = np.zeros((n, 2))
    wrap = closed and n > 3 and float(np.hypot(*(P[0] - P[-1]))) < 1e-3
    for i in range(n):
        d0 = P[i] - P[i - 1] if i > 0 else (P[0] - P[-2] if wrap else None); d1 = P[i + 1] - P[i] if i < n - 1 else (P[1] - P[-1] if wrap else None)
        if d0 is None or d1 is None or K[i].get("corner"):
            a = d0 if d0 is not None else d1; b = d1 if d1 is not None else d0
            Tin[i], Tout[i] = a, b
        else:
            l0, l1 = np.hypot(*d0) or 1e-6, np.hypot(*d1) or 1e-6
            t = (d0 / l0 * l1 + d1 / l1 * l0) / (l0 + l1)   # weighted toward the SHORTER chord so a long neighbour does not overshoot this span
            Tin[i], Tout[i] = t * l0, t * l1
        if K[i].get("in") is not None: Tin[i] = -3.0 * np.asarray(K[i]["in"], float)
        if K[i].get("out") is not None: Tout[i] = 3.0 * np.asarray(K[i]["out"], float)
    return Tin, Tout


def _span_points(K, Tin, Tout, step):
    """[(samples incl. start and end, t)] per span with a sample count fixed by that span's own control polygon"""
    out = []
    for j in range(len(K) - 1):
        a, b = np.asarray(K[j]["p"], float), np.asarray(K[j + 1]["p"], float)
        c1, c2 = a + Tout[j] / 3.0, b - Tin[j + 1] / 3.0
        L = np.hypot(*(c1 - a)) + np.hypot(*(c2 - c1)) + np.hypot(*(b - c2))
        n = max(2, min(400, int(math.ceil(L / step)) + 1))
        t = np.linspace(0, 1, n)[:, None]
        out.append(((1 - t) ** 3 * a + 3 * (1 - t) ** 2 * t * c1 + 3 * (1 - t) * t * t * c2 + t ** 3 * b, t[:, 0]))
    return out


def _extend_knots(m):
    """overshoot (straight, on the end tangent) and follow-through (continues the end's turn) become ordinary extra knots; a knot edit far from an end moves neither"""
    K = list(m["knots"]); ov = m.get("overshoot", 0) or 0
    ov0, ov1 = (float(ov[0]), float(ov[1])) if isinstance(ov, (list, tuple)) else (0.0, float(ov))
    fol = m.get("follow") or {}
    def tip(a, b):
        d = np.asarray(b, float) - np.asarray(a, float); return d / (np.hypot(*d) or 1.0)
    if ov0 > 0:
        d = tip(K[1]["p"], K[0]["p"]); K = [{"id": "_ov0", "p": (np.asarray(K[0]["p"]) + d * ov0).tolist(), "w": K[0].get("w", 1.0)}] + K
    if ov1 > 0 or fol.get("len"):
        d = tip(K[-2]["p"], K[-1]["p"]); q = np.asarray(K[-1]["p"], float); base = K[-1].get("w", 1.0)
        if ov1 > 0: q = q + d * ov1; K = K + [{"id": "_ov1", "p": q.tolist(), "w": base}]
        if fol.get("len"):
            L = float(fol["len"]); turn = math.radians(float(fol.get("turn", 25.0))); n = 3
            for i in range(1, n + 1):
                ang = turn * i / n; c, s = math.cos(ang), math.sin(ang)
                d2 = np.array([d[0] * c - d[1] * s, d[0] * s + d[1] * c]); q = q + d2 * (L / n)
                K = K + [{"id": f"_ft{i}", "p": q.tolist(), "w": base}]
    return K


def _knot_channel(K, key, default, spans):
    """knot values eased along each span -> one list per span"""
    vals = [float(k.get(key, default)) for k in K]
    return [vals[j] + (vals[j + 1] - vals[j]) * _sstep(t) for j, (_, t) in enumerate(spans)]


def _drift(K, spans, seed, amount):
    """weight drift: value noise on sub-knots hashed from the knot id, so it never moves when a neighbouring span is edited"""
    out = []
    for j, (P, t) in enumerate(spans):
        L = float(np.hypot(*np.diff(P, axis=0).T).sum()); m = max(1, int(round(L / WAVELENGTH)))
        v = [2 * _h01(seed, "w", K[j]["id"], 0) - 1] + [2 * _h01(seed, "w", K[j]["id"], q) - 1 for q in range(1, m)] + [2 * _h01(seed, "w", K[j + 1]["id"], 0) - 1]
        xs = t * m; i = np.minimum(xs.astype(int), m - 1); f = _sstep(xs - i); v = np.asarray(v)
        out.append(1.0 + amount * (v[i] + (v[i + 1] - v[i]) * f))
    return out


def synth_mark(mark, seed=0):
    """MARK -> dict of per-sample channels: points, widths, pressure, speed, tilt, rotation, opacity, on, span, length, knots. Deterministic."""
    m = mark_resolve(mark); seed = int(m.get("seed", seed)); step = float(m.get("step", MARK_STEP))
    K = _extend_knots(m); Tin, Tout = _tangents(K, bool(m.get("closed"))); spans = _span_points(K, Tin, Tout, step)
    bow = float(m.get("bow", 0.0)) * float(m.get("bow_scale", 1.0))
    if bow:   # the hand's arc: a one-sided sideways bulge per span, largest on long nearly-straight runs and absent in tight curves (Speed: flats in curves)
        bent = []
        for j, (P, t) in enumerate(spans):
            d = P[-1] - P[0]; chord = np.hypot(*d)
            if chord < 1e-6: bent.append((P, t)); continue
            arc = float(np.hypot(*np.diff(P, axis=0).T).sum()); straight = _sstep((chord / (arc or 1) - 0.9) / 0.09)
            n = np.array([-d[1], d[0]]) / chord; sgn = 2 * _h01(seed, "bow", K[j]["id"]) - 1
            bent.append((P + n[None] * (np.sin(np.pi * t) * bow * chord * sgn * straight)[:, None], t))
        spans = bent
    w_k = _knot_channel(K, "w", 1.0, spans); o_k = _knot_channel(K, "o", 1.0, spans)
    t_k = _knot_channel(K, "t", float(m.get("tilt", 0.5)), spans); r_k = _knot_channel(K, "r", float(m.get("rotation", 0.0)), spans)
    amt = float(m.get("irregular", 0.0)) * 0.45   # estimated: at irregular 1 the weight drifts +-45%, the upper end of the sd_profile spread in lines.json (0.14-0.22 at 0.3)
    dr = _drift(K, spans, seed, amt) if amt > 0 else [np.ones(len(t)) for _, t in spans]
    def join(arrs): return np.concatenate([a[:-1] for a in arrs] + [arrs[-1][-1:]])
    P = np.vstack([p[:-1] for p, _ in spans] + [spans[-1][0][-1:]])
    span_ix = np.concatenate([np.full(len(p) - 1, j) for j, (p, _) in enumerate(spans)] + [[len(spans) - 1]])
    wk, ok, tk, rk, drift = (join(x) for x in (w_k, o_k, t_k, r_k, dr))
    ds = np.hypot(*np.diff(P, axis=0).T); s = np.concatenate([[0.0], np.cumsum(ds)]); L = float(s[-1]); sr = L - s
    # speed: slower in tight turns, ramps up from the start and down to the end, all in units so a far edit cannot reach them
    if len(P) >= 3:
        d = P[2:] - P[:-2]; th = np.unwrap(np.arctan2(d[:, 1], d[:, 0])); kap = np.abs(np.gradient(th, s[1:-1])) if len(th) > 1 else np.zeros(len(th))
        kap = np.concatenate([kap[:1], kap, kap[-1:]])
        kap = np.convolve(kap, np.ones(5) / 5, "same")
    else: kap = np.zeros(len(P))
    v = 1.0 / (1.0 + 6.0 * kap)
    a, b = float(m.get("accel", 0.0)), float(m.get("decel", 0.0))
    Lr0, Lr1 = float(m.get("accel_len", 22.0)), float(m.get("decel_len", 22.0))
    v = v * (1 - a * 0.75 * (1 - _sstep(s / max(Lr0, 1e-6)))) * (1 - b * 0.75 * (1 - _sstep(sr / max(Lr1, 1e-6))))
    thin = float(m.get("speed_thin", 0.22))
    width = float(m["weight"]) * wk * drift * (1.0 - thin * (2 * v - 1.0))   # fast = thinner, around the authored weight
    opa = float(m.get("opacity", 1.0)) * ok
    tl = np.clip(tk, 0.0, 1.0); width = width * (1.0 + 0.6 * (tl - 0.5)); opa = opa * (1.0 - 0.5 * np.maximum(tl - 0.5, 0.0))   # a laid-over nib: wider and paler
    nib = float(m.get("nib", 0.0))
    if nib:
        dd = np.gradient(P, axis=0); ang = np.arctan2(dd[:, 1], dd[:, 0]) - np.radians(rk)
        width = width * (1.0 + nib * (np.abs(np.sin(ang)) - 0.5))
    on = np.ones(len(P), bool); ta0, ta1 = m.get("taper", [5.0, 5.0]) if isinstance(m.get("taper", 0), (list, tuple)) else (float(m["taper"]), float(m["taper"]))
    for kind, dist, tl_ in ((m["start"], s, float(ta0)), (m["end"], sr, float(ta1))):
        tl_ = min(max(tl_, 1e-6), L * 0.48 if L > 0 else 1e-6); u = dist / tl_
        if kind == "taper":
            width = width * (TIP_TAPER + (1 - TIP_TAPER) * np.sqrt(_sstep(u)))
        elif kind == "blunt":
            lb = min(max(float(m["weight"]) * 1.5, 1.5), L * 0.25)
            width = width * (TIP_BLUNT + (1 - TIP_BLUNT) * _sstep(dist / lb))
        elif kind == "fade":
            opa = opa * _sstep(u) ** 0.7; width = width * (0.6 + 0.4 * _sstep(u))
        elif kind == "broken":   # a line that breaks up as it lifts: gaps inside the taper zone, placed from the end in units (positions vary per mark so two broken ends never match)
            width = width * (TIP_TAPER + (1 - TIP_TAPER) * np.sqrt(_sstep(u)))
            j0 = _h01(seed, "gap", dist is s, K[0]["id"]) * 0.22; j1 = _h01(seed, "gap2", dist is s, K[-1]["id"]) * 0.2
            for g0, g1 in ((0.14 + j0, 0.26 + j0), (0.46 + j1, 0.55 + j1)):
                on &= ~((u >= g0) & (u < g1))
        elif kind == "tuck":     # a line that dives under the line it meets: narrows into the join so the contact reads as one line, not a knob on it
            lb = min(max(float(m["weight"]) * 2.0, 1.5), L * 0.25)
            width = width * (0.42 + 0.58 * _sstep(dist / lb))
        elif kind == "hairline":  # ink cannot go grey: a fade in ink is a long taper to a hair, width only
            tl2 = min(tl_ * 1.6, L * 0.48 if L > 0 else 1e-6) or 1e-6
            width = width * (0.05 + 0.95 * _sstep(dist / tl2) ** 1.3)
    width = np.maximum(width, 0.02)
    return {"points": np.round(P, 3).tolist(), "widths": np.round(width, 4).tolist(), "pressure": np.round(np.clip(width / max(float(m["weight"]), 1e-6), 0.02, 1.5), 3).tolist(),
            "speed": np.round(v, 3).tolist(), "tilt": np.round(tl, 3).tolist(), "rotation": np.round(rk, 2).tolist(), "opacity": np.round(np.clip(opa, 0, 1), 3).tolist(),
            "on": on.tolist(), "span": span_ix.tolist(), "length": round(L, 3), "knots": [k["id"] for k in K], "closed": False}


def mark_centrelines(s):
    """synth_mark output -> centreline dicts for gen_stroke, one per visible run (a broken end is several runs)"""
    P, W, O, on = s["points"], s["widths"], s["opacity"], s["on"]; out = []; a = None
    for i, f in enumerate(list(on) + [False]):
        if f and a is None: a = i
        if not f and a is not None:
            if i - a >= 2: out.append({"points": P[a:i], "widths": W[a:i], "opacity": O[a:i]})
            a = None
    return out


def span_range(mark, u0, u1):
    """knot indices [i, j] covering normalized positions u0..u1 by knot arc position"""
    m = mark_resolve(mark); P = np.array([k["p"] for k in m["knots"]], float)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))]); s = s / (s[-1] or 1)
    return int(np.searchsorted(s, u0, side="left")), int(min(len(s) - 1, np.searchsorted(s, u1, side="right") - 1))


def correct_mark(mark, knots=None, span=None, points=None):
    """local correction -> (new mark, spans that may change). knots = {KNOT_ID: {"p"|"dp"|"w"|"o"|"t"|"r"|"corner"|"in"|"out"}};
    span=[u0, u1] with points=[[x,y],...] replaces just the knots inside that stretch. Every untouched span stays byte-identical."""
    m = mark_resolve(mark); K = [dict(k) for k in m["knots"]]; ids = [k["id"] for k in K]; touched = set()
    for kid, e in (knots or {}).items():
        if kid not in ids: raise BadOp(f"no knot {kid!r} in this mark", f"knots: {', '.join(ids)[:300]}")
        k = K[ids.index(kid)]
        if "dp" in e: k["p"] = [k["p"][0] + float(e["dp"][0]), k["p"][1] + float(e["dp"][1])]
        for key in ("p", "w", "o", "t", "r", "corner", "in", "out"):
            if key in e: k[key] = e[key]
        touched.add(ids.index(kid))
    if span is not None:
        a, b = span_range(m, span[0], span[1])
        if a <= 0 or b >= len(K) - 1 or a > b:
            a = max(1, a); b = min(len(K) - 2, b)
        if a > b: raise BadOp("that span holds no interior knot", "a replaced span keeps the end knots; pick a longer span")
        if points:
            base = K[a]; new = [dict(base, id=f"{base['id']}_{i}", p=[float(p[0]), float(p[1])]) for i, p in enumerate(points)]
            K = K[:a] + new + K[b + 1:]; touched |= set(range(a, a + len(new)))
    n = len(K); changed = set()
    for i in touched:   # a moved knot changes its own tangent and both neighbours', so the spans from i-2 to i+1
        for j in range(i - 2, i + 2):
            if 0 <= j < n - 1: changed.add(j)
    return dict(m, knots=K), sorted(changed)


def stabilize_gesture(P, amount=0.5, corner_deg=48.0, iterations=None):
    """stabilisation that keeps the gesture (CSP FlickerReduction/BrushRevision as concepts): Taubin lambda|mu smoothing removes the shake without the
    shrink of plain smoothing (the bow and overall length survive), corners and both ends are pinned. amount 0..1."""
    P = np.asarray(P, float).copy()
    if len(P) < 5 or amount <= 0: return P
    n = len(P); it = int(iterations or max(1, round(4 + 24 * float(amount))))
    d = np.diff(P, axis=0); th = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    w = max(1, int(round(3.0 / (float(np.mean(np.hypot(*d.T))) or 1.0))))
    turn = np.zeros(n)
    for i in range(w, n - w): turn[i] = abs(th[min(i + w - 1, n - 2)] - th[i - w])
    pin = turn > math.radians(corner_deg); pin[0] = pin[-1] = True
    lam, mu = 0.5, -0.53    # Taubin 1995 passband values
    for _ in range(it):
        for f in (lam, mu):
            L = np.zeros_like(P); L[1:-1] = (P[:-2] + P[2:]) / 2 - P[1:-1]
            L[pin] = 0.0; P = P + f * L
    return P


def gesture_signature(P, n=80):
    """arc-resampled tangent-angle profile plus sag and turning: the part of a line that reads as gesture"""
    P = np.asarray(P, float); seg = np.hypot(*np.diff(P, axis=0).T); s = np.concatenate([[0.0], np.cumsum(seg)]); L = float(s[-1])
    if L < 1e-6: return {"theta": np.zeros(n - 1), "turning": 0.0, "sag": 0.0, "length": 0.0, "pts": np.repeat(P[:1], n, 0), "chord": 0.0}
    uu = np.linspace(0, L, n); Q = np.stack([np.interp(uu, s, P[:, 0]), np.interp(uu, s, P[:, 1])], 1)
    Qs = np.stack([np.convolve(np.pad(Q[:, i], 3, mode="edge"), np.ones(7) / 7, "valid") for i in (0, 1)], 1)
    d = np.diff(Qs, axis=0); th = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    chord = Qs[-1] - Qs[0]; c = np.hypot(*chord) or 1.0; nor = np.array([-chord[1], chord[0]]) / c
    off = (Qs - Qs[0]) @ nor; ext = int(np.argmax(np.abs(off)))
    return {"theta": th, "turning": float(np.abs(np.diff(th)).sum()), "sag": float(off[ext] / L), "length": L, "pts": Qs, "chord": c}


def gesture_compare(rough, clean):
    """-> {sim, turning_ratio, sag_ratio, rms}. sim 1 = same gesture. Orientation-free. Not a beauty score: it says what was lost, not what is good."""
    A = gesture_signature(rough); B = gesture_signature(clean)
    if A["length"] < 1e-6 or B["length"] < 1e-6: return {"sim": 0.0, "turning_ratio": 0.0, "sag_ratio": 0.0, "rms": 1.0}
    if float(np.hypot(*(A["pts"][0] - B["pts"][0]))) + float(np.hypot(*(A["pts"][-1] - B["pts"][-1]))) > float(np.hypot(*(A["pts"][0] - B["pts"][-1]))) + float(np.hypot(*(A["pts"][-1] - B["pts"][0]))):
        B = gesture_signature(np.asarray(clean, float)[::-1])
    ta = A["theta"] - A["theta"].mean(); tb = B["theta"] - B["theta"].mean()
    denom = float(np.sqrt((ta ** 2).sum() * (tb ** 2).sum()))
    corr = float((ta * tb).sum() / denom) if denom > 1e-6 else (1.0 if abs(float(np.abs(ta).max()) - float(np.abs(tb).max())) < 0.05 else 0.0)
    if A["turning"] < 0.35 and B["turning"] < 0.35: corr = 1.0   # two nearly straight lines: the tangent profile is only noise, there is no gesture to correlate
    rms = float(np.sqrt(np.mean(np.sum((A["pts"] - B["pts"]) ** 2, axis=1))) / max(A["length"], 1e-6))
    tr = (B["turning"] + 0.04) / (A["turning"] + 0.04)
    sr = (abs(B["sag"]) + 0.004) / (abs(A["sag"]) + 0.004)
    sim = max(0.0, corr) * float(np.exp(-rms * 12)) * float(min(tr, 1 / tr) ** 0.5) * float(min(sr, 1 / sr) ** 0.5)
    return {"sim": round(sim, 3), "corr": round(corr, 3), "turning_ratio": round(tr, 3), "sag_ratio": round(sr, 3), "rms": round(rms, 4)}


def family_variant(family, index, seed=0, spread=1.0):
    """per-stroke overrides of a family so a run of marks never repeats mechanically. Golden-ratio low-discrepancy steps, not random: the spread is guaranteed even on short runs,
    and the taper/blunt mix lands on the measured share. index = the stroke's number within the run."""
    if family not in FAMILIES: raise BadOp(f"unknown mark family '{family}'", f"one of {', '.join(FAMILIES)}")
    F = FAMILIES[family]; PHI = 0.6180339887
    def q(name): return (_h01(seed, family, name) + index * PHI) % 1.0
    tp = F["taper"]; sp = float(spread)
    def scale(name, amt): return 1.0 + amt * sp * (2 * q(name) - 1)
    peak = float(np.interp(q("peak"), *PEAK_QUANTILES))
    v = {"weight": round(F["weight"] * scale("weight", 0.22), 3), "taper": [round(tp[0] * scale("t0", 0.4), 2), round(tp[1] * scale("t1", 0.4), 2)],
         "accel": round(float(np.clip(F["accel"] * scale("accel", 0.5), 0, 1)), 3), "decel": round(float(np.clip(F["decel"] * scale("decel", 0.5), 0, 1)), 3),
         "irregular": round(F["irregular"] * scale("irr", 0.35), 3), "peak": round(peak, 3), "overshoot": [0.0, round(2.4 * sp * q("ov") ** 2, 2)],
         "seed": int(_h01(seed, family, "seed", index) * 2147483647)}
    if F["end"] == "taper" or F["end"] == "blunt":   # the end mix follows the book: only about 38% of free ends actually taper
        v["end"] = "taper" if q("end") < TAPER_SHARE else "blunt"
    return v


def apply_peak(mark, peak=None, strength=0.25):
    """freeze a weight peak into the knots (by knot index, not by arc length, so a later edit does not slide it)"""
    if peak is None: return dict(mark)
    m = mark_resolve(mark); K = [dict(k) for k in m["knots"]]; n = len(K) - 1
    for i, k in enumerate(K):
        u = i / (n or 1); fall = math.exp(-((u - float(peak)) / 0.32) ** 2)
        k["w"] = round(float(k.get("w", 1.0)) * (1 - strength + 2 * strength * fall), 4)
    return dict(m, knots=K)


def family_marks(strokes, family="structural", seed=0, spread=1.0):
    """[{"points"|"knots", ...}] -> marks with varied family parameters. Each stroke's explicit keys still win."""
    out = []
    for i, st_ in enumerate(strokes):
        v = family_variant(st_.get("family", family), i, seed, float(st_.get("spread", spread)))
        pk = v.pop("peak"); m = dict(v, **st_); m.setdefault("family", family)
        out.append(apply_peak(m, m.pop("peak", pk)))
    return out
