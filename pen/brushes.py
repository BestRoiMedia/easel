"""pen brush presets: a parametric brush engine whose concepts follow Clip Studio Paint's published brush settings
(see _research/clip_studio/FINDINGS.md). Our own implementation (no Celsys code); output stays pure VECTOR
(filled polygons), so drawings remain Illustrator/onion-friendly. Presets are plain JSON (PRESET_DOC) so a separate
csp/ importer can write them from .sut/.bfps brush databases.

    import brushes
    pre = brushes.load("g_pen")                       # built-in (pen/brushes/*.json) or a path to a preset JSON
    pieces = brushes.paint(pre, points, pressure=[...], tilt=[...], seed=3, color="#1d1520")
    -> [(shapely geometry, "#rrggbb", opacity), ...]

Vector cleanup on centreline strokes (toonz/keylib-style {"points": [[x,y],..], "widths": [..]}):
    simplify_keep_corners, connect_ends, remove_dust, line_width, pinch   (cleanup(strokes, ops))
"""
import colorsys, json, math, os, random
import numpy as np
from shapely import affinity
from shapely.geometry import Point, Polygon, LineString
from shapely.ops import unary_union
import pen

HERE = os.path.dirname(os.path.abspath(__file__))
PRESET_DIR = os.path.join(HERE, "brushes")

PRESET_DOC = r"""
pen brush preset JSON (version 1). Every numeric parameter may have an EFFECTOR (CSP Dynamics): value = base x
(min + (1 - min) x product of the enabled input curves). `min` is a FLOOR the curve is rescaled onto (the curve keeps
its shape over the whole range); "min_mode": "clamp" restores the old clip-at-min plateau. Curves are [[x, y], ...]
on 0..1 (x = input, y = multiplier), linearly interpolated; an input given as a number instead of a curve means
"linear from that value at x=0 to 1 at x=1" (random: a number r means multiplier uniform in [1-r, 1]).
{
  "pen_brush": 1, "name": "G-pen",
  "mode": "ribbon" | "stamp",              # ribbon = one continuous variable-width outline (a vector analogue of a
                                           # round tip; NOT CSP's "Ribbon", which bends a tip image along the path);
                                           # stamp = tip shapes along the path
  "size": 6.0,                             # nominal width (drawing units)
  "size_effector":    {"min": 0.15, "pressure": [[0,0],[0.5,0.62],[1,1]], "velocity": null, "tilt": null, "random": null},
  "opacity": 1.0, "opacity_effector": {"min": 0.3, "pressure": [[0,0.3],[1,1]]},
  "taper": {"in": 6, "out": 10,            # CSP Starting and ending (start/end taper)
            "unit": "units" | "percent" | "fade",   # fade: targets fall toward their minimum over `out` and HOLD there
            "targets": ["size", "opacity"],
            "min": {"size": 0.05, "opacity": 0.3},  # per-target minimum at the tips (legacy in_min/out_min still work)
            "by_speed": 0.0,               # > 0: faster strokes taper LONGER (slow strokes taper less)
            "shape": "nib" | "linear" | "brush"},
  "follow_through": {"length": 6, "window": 0.25},   # CSP Correction > Taper: when pressure FALLS at release the line
                                           # keeps travelling (curvature continued) and thinning. Not start/end taper.
  "post_correct": {"amount": 0.5, "sharp": 35},      # CSP Post correction: spline refit after the stroke; corners
                                           # turning >= sharp degrees stay exact; arcs keep their size
  "sharp_corners": 35,                     # corners kept fixed by the stabiliser
  "stabilize": {"amount": 0.3, "by_speed": 0.5},     # volume-preserving (Taubin) smoothing; by_speed = more when fast
  "nib": {"thickness": 1.0, "angle": 0, "follow": false},     # flat nib: minor/major axis ratio + angle (deg);
                                                              # follow=true rotates with the stroke direction
  "tips": [{"type": "ellipse"} | {"type": "rect", "round": 0.2} | {"type": "polygon", "points": [[x,y],..]}],
                                                              # polygon tips in a unit box [-0.5..0.5]
  "tip_order": "sequence" | "random",
  "interval": 0.25,                         # stamp spacing as a fraction of size
  "rotation": {"follow": true, "jitter": 0},                  # degrees of random rotation per stamp
  "scatter": 0.0,                           # stamp offset across the stroke, fraction of size
  "texture": {"density": 0.0, "scale": 1.2,
              "stress": 0.6,                # = CSP "Emphasize density" (alias "emphasize"): pressure pushes into grain
              "space": "paper" | "stroke" | "stamp",  # paper (default) = grain fixed on the canvas, shared by every
                                            # stroke; stroke = random per stroke (old); stamp = grain moves with each
                                            # stamp (overlapping stamps fill each other: per-plot build-up)
              "mode": "all" | "edge", "edge_band": units,     # edge (CSP Height/Outline): grain only near the edge
              "angle": 0, "density_effector": {...}, "paper_seed": 7},
  "jitter": {"hue": 0.0, "sat": 0.0, "val": 0.0},             # per-stamp HSV jitter (+/- fraction); palette-locked
                                                              # drawings snap the result to the nearest locked colour
  "dual": {"preset": {...another preset...} | "name", "mode": "intersect" | "subtract" | "union"},
  "watercolor": {"edge": 0.0, "edge_opacity": 0.85, "fill_opacity": 0.45, "edge_tone": 0.82},  # pooled edge
  "hardness": 1.0                           # < 1: adds a translucent halo ring (soft edge) around the stroke
}
Inputs per stroke point: pressure (0..1, default 1), tilt (0..1, default 0.5), velocity (derived from point spacing,
normalised to the stroke), random (seeded per stamp). paint(..., speed=) takes an absolute stroke speed (easel passes
its gesture speed profile) for speed-dependent taper length.
"""


# ===================================================================== presets
def load(spec):
    if isinstance(spec, dict): return spec
    p = spec if os.path.exists(str(spec)) else os.path.join(PRESET_DIR, f"{spec}.json")
    if not os.path.exists(p): raise ValueError(f"no brush preset '{spec}' (built-ins: {', '.join(builtins())})")
    return json.load(open(p))


def builtins():
    return sorted(f[:-5] for f in os.listdir(PRESET_DIR) if f.endswith(".json")) if os.path.isdir(PRESET_DIR) else []


def validate(pre):
    probs = []
    if pre.get("mode", "ribbon") not in ("ribbon", "stamp"):
        probs.append({"code": "BRUSH_MODE", "where": pre.get("name"), "detail": f"mode {pre.get('mode')}", "fix": "ribbon or stamp", "severity": "FAIL"})
    for k, v in pre.items():
        if k.endswith("_effector") and isinstance(v, dict):
            for inp, c in v.items():
                if inp == "min": continue
                if inp not in ("pressure", "tilt", "velocity", "random"):
                    probs.append({"code": "EFFECTOR_INPUT", "where": f"{k}.{inp}", "detail": "unknown input", "fix": "pressure|tilt|velocity|random", "severity": "FAIL"})
                elif isinstance(c, list) and (len(c) < 2 or any(len(p) != 2 for p in c)):
                    probs.append({"code": "EFFECTOR_CURVE", "where": f"{k}.{inp}", "detail": "curve needs >= 2 [x, y] points", "fix": "[[0,0],[1,1]]", "severity": "FAIL"})
    return probs


def curve(c, x):
    if c is None: return np.ones_like(x)
    if isinstance(c, (int, float)): return c + (1 - c) * x
    c = sorted(c); xs = [p[0] for p in c]; ys = [p[1] for p in c]
    return np.interp(x, xs, ys)


def effector(eff, inputs, rnd):
    """multiplier per sample from an effector dict {min, pressure, tilt, velocity, random, min_mode}.
    min is a FLOOR (CSP Dynamics minimum): m = min + (1 - min) * product(curves), so the curve keeps its shape over the
    whole range instead of flattening into a plateau. min_mode: "clamp" = the old behaviour (clip at min)."""
    n = len(inputs["pressure"]); m = np.ones(n)
    if not eff: return m
    for k in ("pressure", "tilt", "velocity"):
        if eff.get(k) is not None: m *= curve(eff[k], inputs[k])
    r = eff.get("random")
    if r is not None:
        u = np.array([rnd.random() for _ in range(n)])
        m *= (1 - r * u) if isinstance(r, (int, float)) else curve(r, u)
    mn = float(eff.get("min", 0.0))
    if eff.get("min_mode", "floor") == "clamp": return np.clip(m, mn, None)
    return mn + (1 - mn) * np.clip(m, 0, None)


# ===================================================================== stroke preparation
def corner_indices(P, deg):
    """indices of corners whose turn angle >= deg (endpoints always included)"""
    P = np.asarray(P, float); idx = [0]
    if deg is None or deg <= 0 or len(P) < 3: return [0, len(P) - 1]
    for i in range(1, len(P) - 1):
        a, b = P[i] - P[i - 1], P[i + 1] - P[i]
        na, nb = np.hypot(*a), np.hypot(*b)
        if na > 1e-9 and nb > 1e-9:
            if math.degrees(math.acos(max(-1, min(1, float(a @ b) / (na * nb))))) >= deg: idx.append(i)
    return sorted(set(idx + [len(P) - 1]))


def stabilize(P, amount, by_speed, vel, sharp=None):
    """volume-preserving (Taubin lambda/mu) smoothing: removes jitter WITHOUT shrinking curves (the old Laplacian pass
    pulled arcs inward and rounded corners). Ends and corners >= `sharp` degrees stay fixed. by_speed adds smoothing
    on fast segments (CSP FlickerReductionBySpeed)."""
    P = np.asarray(P, float)
    if (amount <= 0 and by_speed <= 0) or len(P) < 3: return P
    Q = P.copy(); fixed = np.zeros(len(P), bool); fixed[[0, -1]] = True
    if sharp: fixed[corner_indices(P, sharp)] = True
    k = np.clip(amount + by_speed * np.asarray(vel, float), 0, 0.9)[1:-1, None] * 0.6
    lam, mu = k, -k * 1.06
    for _ in range(int(2 + 10 * max(amount, by_speed))):
        for f in (lam, mu):
            mid = (Q[:-2] + Q[2:]) / 2
            step = (mid - Q[1:-1]) * f
            step[fixed[1:-1]] = 0
            Q[1:-1] = Q[1:-1] + step
    return Q


def post_correct(points, amount=0.5, sharp=35.0, spacing=None):
    """CSP Post correction: refit the finished stroke as a smoothing spline (scipy splprep) per run between sharp
    corners, so corners stay exactly where they were drawn and arcs keep their size. amount 0..1 = smoothing."""
    from scipy.interpolate import splprep, splev
    P = np.asarray(points, float)
    if len(P) < 4 or amount <= 0: return P
    keep = np.concatenate([[True], np.hypot(*np.diff(P, axis=0).T) > 1e-6]); P = P[keep]
    cs = corner_indices(P, sharp); out = []
    for a, b in zip(cs[:-1], cs[1:]):
        seg = P[a:b + 1]
        if len(seg) < 4:
            part = seg
        else:
            L = float(np.hypot(*np.diff(seg, axis=0).T).sum())
            tol = amount * 0.6                                 # mean deviation allowed (drawing units)
            try:
                tck, u = splprep([seg[:, 0], seg[:, 1]], s=len(seg) * tol * tol, k=3)
                n = max(len(seg), int(L / (spacing or 1.0)))
                x, y = splev(np.linspace(0, 1, n), tck); part = np.stack([x, y], 1)
                part[0], part[-1] = seg[0], seg[-1]            # ends/corners exact
            except Exception:
                part = seg
        out.append(part if not out else part[1:])
    return np.vstack(out)


def follow_through(points, pressure, ft):
    """CSP Correction > Taper: if pressure is FALLING at release, the line keeps travelling along its end tangent
    (curvature continued) and thinning, as if drawn with a long-tipped brush. ft = {"length": units, "window": 0.15}.
    Returns (points, pressure) extended; unchanged when pressure is not falling."""
    P = np.asarray(points, float)
    if not ft or len(P) < 4 or pressure is None or len(pressure) < 2: return P, pressure
    pr = np.interp(np.linspace(0, 1, len(P)), np.linspace(0, 1, len(pressure)), pressure)
    w = max(2, int(len(P) * ft.get("window", 0.25)))
    drop = float(pr[-w:].max() - pr[-1])
    if drop <= 0.05: return P, pressure
    L = float(ft.get("length", 6.0)) * min(1.0, drop / 0.4)
    t1 = P[-1] - P[-2]; t0 = P[-2] - P[-3]
    t1n = t1 / (np.hypot(*t1) or 1)
    turn = math.atan2(t1[1], t1[0]) - math.atan2(t0[1], t0[0]); turn = (turn + math.pi) % (2 * math.pi) - math.pi
    step = max(0.5, float(np.hypot(*t1))); n = max(2, int(L / step)); ext = []; d = t1n.copy(); q = P[-1].copy()
    for i in range(n):
        ang = turn * 0.6
        d = np.array([d[0] * math.cos(ang) - d[1] * math.sin(ang), d[0] * math.sin(ang) + d[1] * math.cos(ang)])
        q = q + d * (L / n); ext.append(q.copy())
    end = float(pr[-1]); tail = [end * (1 - (i + 1) / n) ** 1.3 for i in range(n)]
    return np.vstack([P, ext]), list(pr) + tail


def prepare(points, pressure=None, tilt=None, spacing=1.0, closed=False):
    """resample the stroke and carry pressure/tilt; velocity = input point spacing (fast hand = wide gaps)"""
    pts = np.asarray(points, float); n = len(pts)
    seg = np.hypot(*np.diff(pts, axis=0).T) if n > 1 else np.zeros(0)
    vin = np.concatenate([[seg[0] if len(seg) else 0], seg]) if n > 1 else np.zeros(1)
    P, t = pen.resample(pen.catmull_rom(points, closed=closed, samples=10, tension=0.35) if n > 2 else points, spacing, closed)
    u_in = np.linspace(0, 1, n)
    def carry(v, d):
        if v is None: return np.full(len(t), d)
        return np.interp(t, np.linspace(0, 1, len(v)), v)
    vel = np.interp(t, u_in, vin / (vin.max() or 1))
    return P, t, {"pressure": carry(pressure, 1.0), "tilt": carry(tilt, 0.5), "velocity": vel}


def taper_mults(t, L, tp, speed):
    """CSP Starting and ending -> {target: multiplier per sample}. tp: {"in", "out", "unit": units|percent|fade,
    "targets": [...], "min": {"size": .05, "opacity": .3} (per-target minimum; legacy in_min/out_min still work),
    "by_speed": k (faster strokes taper LONGER, slow strokes less), "shape": nib|linear|brush}.
    fade: from the start every target falls toward its minimum over `out` and HOLDS there (no starting taper)."""
    targets = tp.get("targets", ["size"]); mins = tp.get("min") or {}
    unit = tp.get("unit", "units")
    def ln(v): return v / 100.0 if unit == "percent" else v / max(L, 1e-6)
    grow = 1 + tp.get("by_speed", 0.0) * speed
    a = ln(tp.get("in", 0)) * grow; b = ln(tp.get("out", 0)) * grow
    shape = tp.get("shape", "nib")
    def sh(x):
        x = np.clip(x, 0, 1)
        return np.sqrt(pen.smoothstep(0, 1, x)) if shape == "nib" else x if shape == "linear" else 1 - (1 - x) ** 2
    out = {}
    for tg in targets:
        mi = float(mins.get(tg, tp.get("in_min", 0.05))); mo = float(mins.get(tg, tp.get("out_min", 0.05)))
        if unit == "fade":
            span = (tp.get("out", 0) or 100) / (100.0 if tp.get("fade_unit", "percent") == "percent" else max(L, 1e-6)) * grow
            m = mo + (1 - mo) * (1 - sh(t / max(span, 1e-6)))
        else:
            m = np.ones_like(t)
            if a > 0: m = m * (mi + (1 - mi) * sh(t / a))
            if b > 0: m = m * (mo + (1 - mo) * sh((1 - t) / b))
        out[tg] = m
    return out


def taper_mult(t, L, tp, speed):
    """size multiplier (legacy API): the first target of taper_mults"""
    if not tp: return np.ones_like(t)
    m = taper_mults(t, L, tp, speed)
    return m.get("size", next(iter(m.values())) if m else np.ones_like(t))


def tip_shape(tip, w, h, ang):
    t = tip.get("type", "ellipse")
    if t == "ellipse": g = Point(0, 0).buffer(0.5, quad_segs=6)
    elif t == "rect": g = Polygon([(-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5)]); g = g.buffer(-tip.get("round", 0) * .5).buffer(tip.get("round", 0) * .5) if tip.get("round") else g
    elif t == "polygon": g = Polygon(tip["points"]).buffer(0)
    else: raise ValueError(f"unknown tip type {t}")
    g = affinity.scale(g, w, h, origin=(0, 0))
    return affinity.rotate(g, ang, origin=(0, 0))


def _hash01(i, j, seed, salt):
    x = (i.astype(np.uint64) * np.uint64(0x9E3779B1) + j.astype(np.uint64) * np.uint64(0x85EBCA77)
         + np.uint64((seed * 0xC2B2AE3D + salt * 0x27D4EB2F) & 0xFFFFFFFF)) & np.uint64(0xFFFFFFFF)
    x ^= x >> np.uint64(15); x = (x * np.uint64(0x2C1B3C6D)) & np.uint64(0xFFFFFFFF)
    x ^= x >> np.uint64(12); x = (x * np.uint64(0x297A2D39)) & np.uint64(0xFFFFFFFF); x ^= x >> np.uint64(15)
    return x.astype(np.float64) / 4294967296.0


def paper_holes(region, density, scale, seed, mode="all", edge_band=1.5, angle=0.0):
    """paper grain in CANVAS space (CSP texture applied per stroke on a fixed sheet): every stroke that crosses the
    same spot of 'paper' gets the same hole, so neighbouring strokes share one grain. mode "edge" (CSP Height/Outline):
    hole probability falls from `density` at the stroke edge to 0 at `edge_band` inside -> solid core, broken edge.
    angle rotates the grain lattice (wood/fabric grain following the form)."""
    import shapely
    if density <= 0 or region.is_empty: return None
    c = max(0.3, 0.9 * scale); x0, y0, x1, y1 = region.bounds
    ca, sa = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    # lattice in the rotated grain frame covering the region's bounds
    corners = np.array([[x0, y0], [x1, y0], [x0, y1], [x1, y1]])
    U = corners @ np.array([[ca, -sa], [sa, ca]])
    i0, j0 = np.floor(U.min(0) / c).astype(int) - 1; i1, j1 = np.ceil(U.max(0) / c).astype(int) + 1
    if (i1 - i0) * (j1 - j0) > 400000: return None
    I, J = np.meshgrid(np.arange(i0, i1), np.arange(j0, j1), indexing="ij"); I = I.ravel(); J = J.ravel()
    Ii, Jj = I.astype(np.int64) & 0xFFFFFFFF, J.astype(np.int64) & 0xFFFFFFFF
    u = (I + _hash01(Ii, Jj, seed, 1)) * c; v = (J + _hash01(Ii, Jj, seed, 2)) * c
    X = u * ca + v * sa; Y = -u * sa + v * ca
    pick = _hash01(Ii, Jj, seed, 3); rad = (0.17 + 0.28 * _hash01(Ii, Jj, seed, 4)) * scale
    inside = shapely.contains_xy(region, X, Y)
    p = np.full(len(X), float(density))
    if mode == "edge":
        d = shapely.distance(region.boundary, shapely.points(X, Y))
        p = density * np.clip(1 - d / max(edge_band, 1e-6), 0, 1) * 1.6
    keep = inside & (pick < p)
    if not keep.any(): return None
    return unary_union(shapely.buffer(shapely.points(X[keep], Y[keep]), rad[keep], quad_segs=2))


def grain_holes(region, density, scale, seed):
    """paper texture as vector: small irregular holes covering ~density of the region"""
    if density <= 0 or region.is_empty: return None
    rnd = random.Random(seed); x0, y0, x1, y1 = region.bounds
    n = int(region.area * density / (math.pi * (0.35 * scale) ** 2 + 1e-6))
    holes = [Point(rnd.uniform(x0, x1), rnd.uniform(y0, y1)).buffer(rnd.uniform(0.15, 0.45) * scale, quad_segs=2) for _ in range(min(n, 4000))]
    return unary_union(holes) if holes else None


def jitter_color(hexc, j, rnd):
    if not j or not any(j.get(k, 0) for k in ("hue", "sat", "val")): return hexc
    h, s, v = colorsys.rgb_to_hsv(*pen._hex(hexc))
    h = (h + rnd.uniform(-1, 1) * j.get("hue", 0)) % 1; s = min(1, max(0, s + rnd.uniform(-1, 1) * j.get("sat", 0)))
    v = min(1, max(0, v + rnd.uniform(-1, 1) * j.get("val", 0)))
    return pen.to_hex(colorsys.hsv_to_rgb(h, s, v))


# ===================================================================== paint
def paint(pre, points, pressure=None, tilt=None, seed=0, color="#000000", size=None, closed=False, speed=None):
    """one stroke with a preset -> [(geometry, hex colour, opacity)].
    speed = absolute stroke speed 0..1 (easel gestures pass it; drives speed-dependent taper length); default =
    mean point-spacing velocity (relative). Order: follow-through -> post-correction -> resample -> stabilise ->
    effectors x per-target taper -> ribbon/stamps -> paper grain -> dual -> watercolour -> hardness."""
    pre = load(pre); rnd = random.Random(seed)
    S = float(size if size is not None else pre.get("size", 4.0))
    if pre.get("follow_through") and not closed and pressure is not None:
        points, pressure = follow_through(points, pressure, pre["follow_through"])
    pc = pre.get("post_correct")
    if pc and len(points) >= 4:
        n0 = len(points); points = post_correct(points, pc.get("amount", 0.5), pc.get("sharp", pre.get("sharp_corners", 35)))
        if pressure is not None: pressure = np.interp(np.linspace(0, 1, len(points)), np.linspace(0, 1, len(pressure)), pressure)
        if tilt is not None and not isinstance(tilt, (int, float)): tilt = np.interp(np.linspace(0, 1, len(points)), np.linspace(0, 1, len(tilt)), tilt)
    P, t, inp = prepare(points, pressure, tilt, max(0.5, min(1.5, S * 0.3)), closed)
    if len(P) < 2: return [(Point(P[0]).buffer(S / 2), color, 1.0)]
    L = float(np.hypot(*np.diff(P, axis=0).T).sum())
    st = pre.get("stabilize") or {}
    P = stabilize(P, st.get("amount", 0.0), st.get("by_speed", 0.0), inp["velocity"], pre.get("sharp_corners"))
    speed = float(np.mean(inp["velocity"])) if speed is None else float(speed)
    w = S * effector(pre.get("size_effector"), inp, rnd)
    op = pre.get("opacity", 1.0) * effector(pre.get("opacity_effector"), inp, rnd)
    tp = pre.get("taper")
    tms = taper_mults(t, L, tp, speed) if (tp and not closed) else {}
    if "size" in tms: w = w * tms["size"]
    if "opacity" in tms: op = op * tms["opacity"]
    nib = pre.get("nib") or {}; thick = nib.get("thickness", 1.0)
    pressure_mean = float(np.mean(inp["pressure"]))
    out = []
    if pre.get("mode", "ribbon") == "ribbon" and thick >= 0.999:
        g = pen.variable_outline(P, w)
        out.append([g, color, float(np.mean(op))])
    else:
        tips = pre.get("tips") or [{"type": "ellipse"}]; order = pre.get("tip_order", "sequence")
        rot = pre.get("rotation") or {}; interval = pre.get("interval", 0.25 if pre.get("mode") == "stamp" else 0.12)
        scatter = pre.get("scatter", 0.0); jit = pre.get("jitter")
        d = np.gradient(P, axis=0); ang_dir = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
        cum = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
        s = 0.0; k = 0; stamps = []
        txs = pre.get("texture") or {}; unit_holes = None
        if txs.get("space") == "stamp" and txs.get("density", 0) > 0:   # grain that MOVES with each stamp (bristles)
            dn = txs["density"] * (1 - txs.get("stress", txs.get("emphasize", 0.0)) * float(np.mean(inp["pressure"])))
            unit_holes = grain_holes(Point(0, 0).buffer(0.5), dn, txs.get("scale", 1.2) * 0.08, seed + 13)
        while s <= cum[-1]:
            i = int(np.searchsorted(cum, s)); i = min(i, len(P) - 1)
            wi = max(w[i], 0.05); tip = tips[k % len(tips)] if order == "sequence" else tips[rnd.randrange(len(tips))]
            a = nib.get("angle", 0) + (ang_dir[i] if (nib.get("follow") or rot.get("follow")) else 0) + rnd.uniform(-1, 1) * rot.get("jitter", 0)
            g = tip_shape(tip, wi, wi * thick, a)
            if unit_holes is not None:
                g = g.difference(affinity.rotate(affinity.scale(unit_holes, wi, wi * thick, origin=(0, 0)), a, origin=(0, 0)))
            off = rnd.uniform(-1, 1) * scatter * wi; nrm = np.radians(ang_dir[i] + 90)
            g = affinity.translate(g, P[i, 0] + math.cos(nrm) * off, P[i, 1] + math.sin(nrm) * off)
            stamps.append((g, jitter_color(color, jit, rnd), float(op[i])))
            s += max(0.3, interval * wi); k += 1
        if jit and any(jit.get(x, 0) for x in ("hue", "sat", "val")):
            out += [list(x) for x in stamps]
        else:   # same colour: merge into one clean polygon (ribbon-like, fewer paths)
            out.append([unary_union([g for g, _, _ in stamps]), color, float(np.mean(op))])
    tx = pre.get("texture") or {}
    if tx.get("density", 0) > 0 and not (tx.get("space") == "stamp" and pre.get("mode") == "stamp"):
        stress = tx.get("stress", tx.get("emphasize", 0.0))          # CSP "Emphasize density"
        dens = tx["density"] * (1 - stress * pressure_mean)
        if tx.get("density_effector"): dens *= float(np.mean(effector(tx["density_effector"], inp, rnd)))
        space = tx.get("space", "paper"); sc = tx.get("scale", 1.2) * max(1.0, S / 8)
        for o in out:
            if space == "stroke": holes = grain_holes(o[0], dens, sc, seed + 7)
            else: holes = paper_holes(o[0], dens, sc, tx.get("paper_seed", 7) if space == "paper" else seed + 7,
                                      tx.get("mode", "all"), tx.get("edge_band", 0.35 * S), tx.get("angle", 0.0))
            if holes is not None: o[0] = o[0].difference(holes)
    if pre.get("dual"):
        du = pre["dual"]; dp = load(du["preset"]); mode = du.get("mode", "intersect")
        second = unary_union([g for g, _, _ in paint(dp, points, pressure, tilt, seed + 101, color, size, closed)])
        for o in out:
            o[0] = o[0].intersection(second) if mode == "intersect" else o[0].difference(second) if mode == "subtract" else o[0].union(second)
    wc = pre.get("watercolor") or {}
    if wc.get("edge", 0) > 0:
        res = []
        for g, c, o in out:
            e = wc["edge"] * S
            rim = g.difference(g.buffer(-e))
            edge_c = pen.to_hex(np.array(pen._hex(c)) * wc.get("edge_tone", 0.82))
            res += [[g, c, o * wc.get("fill_opacity", 0.45)], [rim, edge_c, o * wc.get("edge_opacity", 0.85)]]
        out = res
    if pre.get("hardness", 1.0) < 1.0:
        halo = unary_union([g for g, _, _ in out]); soft = (1 - pre["hardness"]) * S
        out.insert(0, [halo.buffer(soft * 0.6).difference(halo), color, 0.25 * float(np.mean(op))])
        out.insert(0, [halo.buffer(soft).difference(halo.buffer(soft * 0.6)), color, 0.12 * float(np.mean(op))])
    return [(g, c, max(0.0, min(1.0, o))) for g, c, o in out if not g.is_empty]


# ===================================================================== vector cleanup (centreline strokes)
def _corners(P, deg):
    idx = [0]
    for i in range(1, len(P) - 1):
        a, b = P[i] - P[i - 1], P[i + 1] - P[i]
        na, nb = np.hypot(*a), np.hypot(*b)
        if na and nb and math.degrees(math.acos(max(-1, min(1, float(a @ b) / (na * nb))))) >= deg: idx.append(i)
    return idx + [len(P) - 1]


def simplify_keep_corners(stroke, tol=0.6, corner_deg=35):
    """RDP simplify each run between corners (corners stay exact); widths follow the kept points"""
    P = np.asarray(stroke["points"], float); W = stroke.get("widths")
    keep = set()
    cs = _corners(P, corner_deg)
    for a, b in zip(cs[:-1], cs[1:]):
        seg = LineString(P[a:b + 1]).simplify(tol, preserve_topology=False) if b > a else None
        keep.update([a, b])
        if seg is not None:
            for q in seg.coords:
                j = a + int(np.argmin(np.hypot(*(P[a:b + 1] - np.array(q)).T))); keep.add(j)
    ks = sorted(keep); out = dict(stroke, points=P[ks].tolist())
    if W is not None: out["widths"] = [W[i] for i in ks]
    return out


def _arc(P):
    P = np.asarray(P, float); c = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
    return c / (c[-1] or 1), c[-1]


def _per_point(stroke, key, default):
    n = len(stroke["points"]); v = stroke.get(key)
    if v is None: return np.full(n, float(default))
    v = np.asarray(v, float)
    return v if len(v) == n else np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(v)), v)


def _join(a, b, a_end, b_start):
    """concatenate stroke a (at its end a_end) with b (at b_start) into ONE stroke; widths/opacity carried, the
    join blended so no taper appears mid-line"""
    Pa = np.asarray(a["points"], float); Pb = np.asarray(b["points"], float)
    Wa = _per_point(a, "widths", 1.0); Wb = _per_point(b, "widths", 1.0)
    Oa = _per_point(a, "opacity", 1.0); Ob = _per_point(b, "opacity", 1.0)
    if a_end == 0: Pa, Wa, Oa = Pa[::-1], Wa[::-1], Oa[::-1]
    if b_start == -1: Pb, Wb, Ob = Pb[::-1], Wb[::-1], Ob[::-1]
    jw = max(Wa[-min(4, len(Wa))], Wb[min(3, len(Wb) - 1)])
    Wa = Wa.copy(); Wb = Wb.copy(); Wa[-2:] = np.maximum(Wa[-2:], jw); Wb[:2] = np.maximum(Wb[:2], jw)
    longer = a if len(Pa) >= len(Pb) else b
    out = dict(longer, points=np.vstack([Pa, Pb[1:] if np.hypot(*(Pb[0] - Pa[-1])) < 1e-6 else Pb]).tolist())
    out["widths"] = np.concatenate([Wa, Wb[1:] if len(out["points"]) == len(Pa) + len(Pb) - 1 else Wb]).tolist()
    out["opacity"] = np.concatenate([Oa, Ob[1:] if len(out["points"]) == len(Pa) + len(Pb) - 1 else Ob]).tolist()
    out["merged"] = sorted(set([str(a.get("id", "a")), str(b.get("id", "b"))] + a.get("merged", []) + b.get("merged", [])))
    return out


def connect_ends(strokes, dist=2.0, merge=False, max_turn=50.0):
    """CSP Connect vector line. Snap free ends that stop within `dist` of another stroke's end/body onto it; with
    merge=True two strokes whose ENDS meet (and whose directions continue within max_turn degrees) become ONE stroke
    (the longer line's properties win), so no taper/gap appears at the join."""
    out = [dict(s, points=[list(p) for p in s["points"]]) for s in strokes]
    if merge:
        changed = True
        while changed:
            changed = False
            for i in range(len(out)):
                for j in range(len(out)):
                    if i == j or i >= len(out) or j >= len(out): continue
                    A, B = out[i], out[j]
                    for ae in (0, -1):
                        for be in (0, -1):
                            pa, pb = np.asarray(A["points"][ae], float), np.asarray(B["points"][be], float)
                            if np.hypot(*(pa - pb)) > dist: continue
                            da = pa - np.asarray(A["points"][1 if ae == 0 else -2], float)
                            db = np.asarray(B["points"][1 if be == 0 else -2], float) - pb
                            na, nb = np.hypot(*da), np.hypot(*db)
                            if na < 1e-9 or nb < 1e-9: continue
                            turn = math.degrees(math.acos(max(-1, min(1, float(da @ db) / (na * nb)))))
                            if turn > max_turn: continue
                            m = _join(A, B, ae, be)
                            out = [x for k, x in enumerate(out) if k not in (i, j)] + [m]; changed = True; break
                        if changed: break
                    if changed: break
                if changed: break
    lines = [LineString(s["points"]) for s in out if len(s["points"]) > 1]
    for i, s in enumerate(out):
        for end in (0, -1):
            p = Point(s["points"][end]); best = None
            for j, ln in enumerate(lines):
                if j == i: continue
                d = ln.distance(p)
                if 0 < d <= dist and (best is None or d < best[0]): best = (d, ln.interpolate(ln.project(p)))
            if best: s["points"][end] = [best[1].x, best[1].y]
    return out


def magnet(points, others, strength=2.5, overshoot=0.3):
    """draw-time vector magnet (CSP Correction > Vector magnet): a NEW stroke's ends within `strength` of an existing
    line are moved onto it (an existing END wins over a body point, so corners close exactly). others: list of point
    lists. Returns (points, [{"end", "to": "end"|"line", "moved"}])."""
    P = [list(p) for p in points]; info = []
    if not others: return P, info
    lines = [LineString(o) for o in others if len(o) > 1]
    ends = [Point(o[k]) for o in others if len(o) > 1 for k in (0, -1)]
    for end in (0, -1):
        q = Point(P[end]); best = None
        for e in ends:
            d = e.distance(q)
            if d <= strength and (best is None or d < best[0]): best = (d, e, "end")
        if best is None:
            for ln in lines:
                d = ln.distance(q)
                if d <= strength and (best is None or d < best[0]): best = (d, ln.interpolate(ln.project(q)), "line")
        if best and best[0] > 1e-6:
            tgt = np.array([best[1].x, best[1].y]); v = tgt - np.array(P[end]); nv = np.hypot(*v)
            P[end] = (tgt + (v / nv * overshoot if best[2] == "line" and nv > 1e-9 else 0)).tolist()
            info.append({"end": "start" if end == 0 else "end", "to": best[2], "moved": round(float(best[0]), 2)})
    return P, info


def trim(strokes, overshoot=None, at=None, refer=None):
    """CSP Erase up to intersection on centreline strokes.
    overshoot=k: every dangling end that runs past its last crossing with another line by <= k units is cut back to
    the crossing (classic inking cleanup). at=[x,y]: remove the segment of the nearest stroke between the crossings
    on either side of that point (the stroke may split in two). refer: extra lines (point lists) that count as
    crossings (lines on other layers)."""
    from shapely.ops import split as _split
    out = []; others_all = [LineString(s["points"]) for s in strokes if len(s["points"]) > 1] + [LineString(r) for r in (refer or []) if len(r) > 1]
    target = None
    if at is not None:
        q = Point(at); target = min(range(len(strokes)), key=lambda i: LineString(strokes[i]["points"]).distance(q) if len(strokes[i]["points"]) > 1 else 1e9)
    for i, s in enumerate(strokes):
        P = np.asarray(s["points"], float)
        if len(P) < 2: out.append(s); continue
        ln = LineString(P); others = [o for k, o in enumerate(others_all) if k != i]
        xs = []
        for o in others:
            x = ln.intersection(o)
            for g in (getattr(x, "geoms", None) or [x]):
                if g.is_empty: continue
                if g.geom_type == "Point": xs.append(ln.project(g))
                elif g.geom_type in ("LineString", "MultiPoint"): xs += [ln.project(Point(c)) for c in g.coords]
        xs = sorted(set(round(v, 6) for v in xs if 1e-6 < v < ln.length - 1e-6))
        u, L = _arc(P); W = _per_point(s, "widths", 1.0); O = _per_point(s, "opacity", 1.0)
        def piece(a, b):
            from shapely.ops import substring
            sub = substring(ln, a, b); C = np.asarray(sub.coords)
            ua = np.array([ln.project(Point(c)) for c in C]) / (L or 1)
            return dict(s, points=C.tolist(), widths=np.interp(ua, u, W).tolist(), opacity=np.interp(ua, u, O).tolist())
        if at is not None:
            if i != target: out.append(s); continue
            p = ln.project(Point(at)); lo = max([x for x in xs if x < p], default=0.0); hi = min([x for x in xs if x > p], default=ln.length)
            if lo > 1e-6: out.append(piece(0, lo))
            if hi < ln.length - 1e-6: out.append(piece(hi, ln.length))
            continue
        a, b = 0.0, ln.length
        if overshoot is not None and xs:
            if xs[0] <= overshoot: a = xs[0]
            if ln.length - xs[-1] <= overshoot: b = xs[-1]
        out.append(s if (a, b) == (0.0, ln.length) else piece(a, b))
    return out


def remove_dust(strokes, min_length=3.0):
    return [s for s in strokes if len(s["points"]) > 1 and LineString(s["points"]).length >= min_length]


def _span_window(u, span, soft=0.08):
    if not span: return np.ones_like(u)
    a, b = span
    left = np.ones_like(u) if a <= 0 else pen.smoothstep(a - soft, a + soft, u)
    right = np.ones_like(u) if b >= 1 else 1 - pen.smoothstep(b - soft, b + soft, u)
    return left * right


def line_width(stroke, mode="scale", amount=1.2, core=0.6, span=None):
    """CSP Adjust line width. mode "scale" multiplies (tapered tips stay POINTED), "add" adds width (tips become
    ROUNDED; negative = narrow), "constant" sets one width. span=[u0, u1] (arc-length fraction) limits the change with
    a smooth falloff (thicken one side of a contour only). core keeps a minimum core line."""
    W = _per_point(stroke, "widths", 1.0); u, _ = _arc(stroke["points"]); win = _span_window(u, span)
    if mode == "constant": new = np.full_like(W, amount)
    elif mode == "add": new = W + amount
    else: new = W * amount
    return dict(stroke, widths=np.maximum(W + (new - W) * win, core).tolist())


def set_opacity(stroke, profile):
    """per-control-point opacity from a profile [[u, opacity], ...] (u = arc-length fraction): lost edges, hair tips"""
    u, _ = _arc(stroke["points"]); pr = np.asarray(sorted(profile), float)
    return dict(stroke, opacity=np.interp(u, pr[:, 0], pr[:, 1]).tolist())


def pinch(stroke, target=None, strength=0.5, radius=10.0, grab=None, to=None, level=0.3, fix="both"):
    """CSP Pinch vector line = GRAB AND DRAG: the stroke point nearest `grab` moves by (to - grab); neighbours follow
    with a smooth bump over `level` x stroke length; fix: "both" (ends stay put), "far" (the end farther from the grab
    stays), "none". Legacy call pinch(stroke, target, strength, radius) still pulls toward a point."""
    P = np.asarray(stroke["points"], float)
    if grab is None:   # legacy semantics
        T = np.asarray(target, float); d = np.hypot(*(P - T).T); f = strength * np.exp(-(d / radius) ** 2)
        return dict(stroke, points=(P + (T - P) * f[:, None]).tolist())
    ln = LineString(P); u, L = _arc(P); s0 = ln.project(Point(grab)) / (L or 1)
    D = np.asarray(to, float) - np.asarray(grab, float)
    w = np.exp(-((u - s0) / max(level, 1e-3)) ** 2 * 2.5)
    if fix == "both": w = w * np.sin(np.pi * np.clip(u, 0, 1)) ** 0.5 / max(np.sin(np.pi * np.clip(s0, 0.02, 0.98)) ** 0.5, 1e-3)
    elif fix == "far":
        far = 0.0 if s0 > 0.5 else 1.0; w = w * np.clip(np.abs(u - far) / max(abs(s0 - far), 1e-3), 0, 1)
    w = np.clip(w, 0, 1)
    if fix == "both": w[0] = w[-1] = 0.0
    return dict(stroke, points=(P + D[None, :] * w[:, None]).tolist())


def render_centreline(stroke, color="#1d1520", bands=6, round_caps=True):
    """centreline stroke {"points", "widths", "opacity"?} -> [(geometry, colour, opacity)]. Per-point opacity is
    quantised into `bands` (pure vector: no gradients), so a line can fade out (lost edge) without blur."""
    P = np.asarray(stroke["points"], float)
    if len(P) < 2: return []
    W = _per_point(stroke, "widths", 1.0); O = _per_point(stroke, "opacity", 1.0)
    if np.allclose(O, O[0]): return [(pen.variable_outline(P, W), color, float(O[0]))]
    q = np.round(O * bands) / bands; out = []; a = 0
    for i in range(1, len(P) + 1):
        if i == len(P) or q[i] != q[a]:
            b = min(i, len(P) - 1); seg = P[a:b + 1]
            if len(seg) >= 2 and q[a] > 0: out.append((pen.variable_outline(seg, W[a:b + 1]), color, float(q[a])))
            a = i
    return out


def cleanup(strokes, ops):
    """apply [{"op": "dust"|"simplify"|"connect"|"width"|"pinch"|"trim"|"opacity"|"post_correct", ...}] in order.
    connect {"dist", "merge"}; width {"mode": scale|add|constant, "amount", "span"}; pinch {"grab", "to", "level", "fix"}
    (or legacy {"target", "strength", "radius"}); trim {"overshoot": k} | {"at": [x, y]}; opacity {"profile": [[u, o]..]}"""
    for o in ops:
        k = o["op"]
        if k == "dust": strokes = remove_dust(strokes, o.get("min_length", 3.0))
        elif k == "simplify": strokes = [simplify_keep_corners(s, o.get("tol", 0.6), o.get("corner_deg", 35)) for s in strokes]
        elif k == "connect": strokes = connect_ends(strokes, o.get("dist", 2.0), o.get("merge", False), o.get("max_turn", 50.0))
        elif k == "width": strokes = [line_width(s, o.get("mode", "scale"), o.get("amount", 1.2), o.get("core", 0.6), o.get("span")) for s in strokes]
        elif k == "pinch":
            if "grab" in o:
                q = Point(o["grab"]); i = min(range(len(strokes)), key=lambda j: LineString(strokes[j]["points"]).distance(q))
                strokes = [pinch(s, grab=o["grab"], to=o["to"], level=o.get("level", 0.3), fix=o.get("fix", "both")) if j == i else s
                           for j, s in enumerate(strokes)]
            else: strokes = [pinch(s, o["target"], o.get("strength", 0.5), o.get("radius", 10.0)) for s in strokes]
        elif k == "trim": strokes = trim(strokes, o.get("overshoot"), o.get("at"), o.get("refer"))
        elif k == "opacity": strokes = [set_opacity(s, o["profile"]) for s in strokes]
        elif k == "post_correct": strokes = [dict(s, points=post_correct(s["points"], o.get("amount", 0.5), o.get("sharp", 35)).tolist()) for s in strokes]
        else: raise ValueError(f"unknown cleanup op {k}")
    return strokes
