#!/usr/bin/env python3
"""pixelcheck: paint measured from pixels against its construction. Clean painted figures pass; every code fires on a planted defect; held-out figures that took no part in the
calibration pass; results do not depend on ppu; documents with no painted character layers are untouched.
--calibrate prints the sweep the tolerances in pixelcheck.py were taken from; --plants and --ppu print the planted-defect and resolution readings beside it."""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _harness import Cases, EASEL, scratch, run_json  # noqa: E402
import numpy as np  # noqa: E402
import core, ops as OPS  # noqa: E402
import pixelcheck as PX  # noqa: E402

PAL = {"skin": {"base": "#e9c4a8", "shadow": "#c48f78", "light": "#fbe6d4"}, "cloth": {"base": "#3d6fb0", "shadow": "#274b80", "light": "#7fa8d8"},
       "hair": {"base": "#7a4326", "shadow": "#4f2a15", "light": "#b07a4f"}, "ink": "#201a30", "pale": "#fff6e0", "grey": "#808080"}


# ===================================================================== curves
def _ring(kind, cx, cy, r, seed, n=240):
    rng = np.random.default_rng(seed); th = np.linspace(0, 2 * math.pi, n, endpoint=False)
    p = rng.uniform(0, 6.28, 3)
    if kind == "blob": rr = r * (1 + 0.12 * np.sin(2 * th + p[0]) + 0.07 * np.sin(3 * th + p[1]) + 0.04 * np.sin(5 * th + p[2]))
    elif kind == "egg": rr = r * (1 + 0.22 * np.cos(th + p[0]) + 0.05 * np.sin(4 * th + p[1]))
    elif kind == "kidney": rr = r * (1 + 0.28 * np.cos(2 * th + p[0]) - 0.18 * np.cos(3 * th + p[1]))
    elif kind == "lobes": rr = r * (1 + 0.16 * np.cos(5 * th + p[0]))
    else: raise ValueError(kind)
    return np.column_stack([cx + rr * np.cos(th), cy + rr * np.sin(th)])


def _limb(cx, cy, length, half, bend, ang, n=120):
    """a bent capsule outline"""
    t = np.linspace(-0.5, 0.5, n); ca, sa = math.cos(ang), math.sin(ang)
    px = t * length; py = bend * (t * t * 4 - 1)
    C_ = np.column_stack([cx + px * ca - py * sa, cy + px * sa + py * ca])
    d = np.gradient(C_, axis=0); d /= np.maximum(np.hypot(*d.T)[:, None], 1e-6); nn = np.column_stack([-d[:, 1], d[:, 0]])
    a = C_ + nn * half; b = C_[::-1] - nn[::-1] * half
    e = lambda c, dd, f: [c + np.array([dd[0] * math.cos(u) - dd[1] * math.sin(u), dd[0] * math.sin(u) + dd[1] * math.cos(u)]) * half for u in f]
    cap1 = e(C_[-1], nn[-1], np.linspace(0, -math.pi, 16)[1:-1]); cap2 = e(C_[0], -nn[0], np.linspace(0, -math.pi, 16)[1:-1])
    return np.vstack([a, np.array(cap1), b, np.array(cap2)])


def _bump(R, f0, f1, amount):
    """the ring pushed off its curve by `amount` over the stretch f0..f1, easing in and out: a line that leaves the edge for part of its length"""
    R = np.asarray(R, float); n = len(R); out = R.copy(); from shapely.geometry import Polygon
    d = np.roll(R, -1, axis=0) - np.roll(R, 1, axis=0); d /= np.maximum(np.hypot(*d.T)[:, None], 1e-6); nn = np.column_stack([d[:, 1], -d[:, 0]])
    from shapely.geometry import Point
    if Polygon(R).contains(Point(*(R[0] + nn[0] * 0.5))): nn = -nn      # outward
    u = np.clip((np.arange(n) / n - f0) / (f1 - f0), 0, 1)
    env = np.sin(np.pi * u) ** 0.5
    return out + nn * (amount * env)[:, None]


def offset_ring(R, dist):
    """R moved outward along its normal, for planted drift and inset paint"""
    from shapely.geometry import Polygon
    base = Polygon(R); g = base.buffer(dist, join_style=1)
    while g.is_empty and abs(dist) > 0.5: dist *= 0.6; g = base.buffer(dist, join_style=1)     # an inset wider than the shape shrinks to one that fits
    g = max(g.geoms, key=lambda q: q.area) if g.geom_type == "MultiPolygon" else g
    return np.asarray(g.exterior.coords)[:-1]


def to_path(R, closed=True, nodes=20):
    """Hermite nodes through a dense polyline: a real few-point Bezier path"""
    R = np.asarray(R, float)
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(np.vstack([R, R[:1]]) if closed else R, axis=0).T))]); L = s[-1]
    t = np.linspace(0, L, nodes, endpoint=not closed)
    src = np.vstack([R, R[:1]]) if closed else R
    P = np.column_stack([np.interp(t, s, src[:, 0]), np.interp(t, s, src[:, 1])])
    n = len(P); nd = []
    for i in range(n):
        if closed: dv = (P[(i + 1) % n] - P[(i - 1) % n]) / 6
        else: dv = (P[min(i + 1, n - 1)] - P[max(i - 1, 0)]) / 6
        nd.append({"id": f"n{i}", "p": [round(float(P[i, 0]), 2), round(float(P[i, 1]), 2)], "in": [round(float(-dv[0]), 3), round(float(-dv[1]), 3)], "out": [round(float(dv[0]), 3), round(float(dv[1]), 3)], "join": "smooth"})
    return {"type": "path", "fill_rule": "evenodd", "subpaths": [{"closed": bool(closed), "nodes": nd}]}


def _pressure(seed, n=24, lift=0.0):
    """a hand: slow swell with lift at the ends"""
    rng = np.random.default_rng(seed); t = np.linspace(0, 1, n)
    v = 0.62 + 0.26 * np.sin(2 * math.pi * (t * rng.uniform(0.7, 1.6) + rng.random())) + 0.08 * np.sin(2 * math.pi * (t * rng.uniform(3, 5) + rng.random()))
    if lift: v = v * np.minimum(1.0, np.minimum(t, 1 - t) / lift + 0.08)
    return np.round(np.clip(v, 0.08, 1.0), 3).tolist()


def _wobble_pressure(seed, n=260):
    """a hand shaking at a wavelength of a few line widths"""
    rng = np.random.default_rng(seed); t = np.linspace(0, 1, n)
    v = 0.55 + 0.42 * np.sin(2 * math.pi * t * rng.uniform(26, 36) + rng.random()) + 0.1 * rng.standard_normal(n)
    return np.round(np.clip(v, 0.1, 1.0), 3).tolist()


def ink_brush(kind, size):
    if kind == "pen": return {"base": "round", "size": size, "hardness": 0.74, "spacing": 0.06, "flow": 1.0, "taper": None, "size_effector": {"min": 0.08, "pressure": [[0, 0.08], [1, 1]]}}
    if kind == "round": return {"base": "round", "size": size, "taper": {"in": 3, "out": 4}, "size_effector": {"min": 0.3, "pressure": [[0, 0.3], [1, 1]]}}
    if kind == "nib": return {"medium": "ink.nib", "size": size}
    if kind == "brushpen": return {"medium": "ink.brush", "size": size}
    if kind == "pencil": return {"base": "pencil", "size": size}
    raise ValueError(kind)


def _strokes_inside(R, width, seed):
    """free interior fold lines, as open polylines"""
    from shapely.geometry import Polygon, LineString
    rng = np.random.default_rng(seed); pg = Polygon(R).buffer(-width * 3); out = []
    if pg.is_empty: return out
    mnx, mny, mxx, mxy = pg.bounds
    tries = 0
    while len(out) < 9 and tries < 400:
        tries += 1
        a = rng.uniform([mnx, mny], [mxx, mxy]); ang = rng.uniform(0, 6.28); ln = rng.uniform(30, 60)
        b = a + ln * np.array([math.cos(ang), math.sin(ang)]); c = (a + b) / 2 + rng.uniform(-8, 8, 2)
        q = np.array([a + (c - a) * u for u in np.linspace(0, 1, 15)] + [c + (b - c) * u for u in np.linspace(0, 1, 15)[1:]])
        ls = LineString(q)
        if pg.contains(ls) and not any(ls.distance(o) < width * 3 for o in map(LineString, out)): out.append(q)
    return out


# ===================================================================== a painted figure of two overlapping parts
def figure(p):
    ops = [{"op": "palette", "colors": PAL, "lock": False}, {"op": "layer", "name": "construction", "kind": "guide", "export": False}]
    d = p.get("defect"); seed = p["seed"]
    parts = [dict(name="torso", ring=_ring(p["shapes"][0], 100, 110, p["r"], seed), col="cloth"),
             dict(name="arm", ring=_limb(135, 95, p["r"] * 1.5, p["r"] * 0.34, p["r"] * 0.25, 0.5 + seed * 0.1) if p["shapes"][1] == "limb" else _ring(p["shapes"][1], 142, 96, p["r"] * 0.55, seed + 3), col="skin")]
    for part in parts:
        n, R_, col = part["name"], part["ring"], part["col"]
        cid = f"{n}_c"; ops.append({"op": "shape", "layer": "construction", "id": cid, "shape": to_path(R_), "fill": None, "line": 0.6, "line_color": "ink"})
        F, S_, H, L = f"{n}_flat", f"{n}_shade", f"{n}_light", f"{n}_line"
        ops += [{"op": "layer", "name": F, "kind": "raster"}, {"op": "layer", "name": S_, "kind": "raster", "clip": True}, {"op": "layer", "name": H, "kind": "raster", "clip": True}, {"op": "layer", "name": L, "kind": "raster"}]
        lnc = cid
        interior = _strokes_inside(R_, p["ink"], seed + 11 + len(n))
        ink_ref = None
        if p.get("stroke_ref") or d in ("ink_break_stroke",):
            ink_ref = f"{n}_inkguide"; lnc = ink_ref       # a guide layer of stroke items: every ink path is declared, so a missing stretch is a break for certain
            ops.append({"op": "layer", "name": ink_ref, "kind": "guide", "export": False})
            ops.append({"op": "stroke", "layer": ink_ref, "id": f"{ink_ref}_o", "gesture": {"g": "path", "path": to_path(R_)}, "weight": 0.6, "color": "ink"})
            for j, q in enumerate(interior): ops.append({"op": "stroke", "layer": ink_ref, "id": f"{ink_ref}_{j}", "gesture": {"g": "path", "path": to_path(q, closed=False, nodes=8)}, "weight": 0.6, "color": "ink"})
        for lay, role, c in ((F, "flat", cid), (S_, "shade", cid), (H, "light", cid), (L, "line", lnc)):
            ops.append({"op": "copypaper_layer", "layer": lay, "part": n, "paint_role": role, "construction": c})
        # ---- flat: a filled curve, or real brush strokes filling it
        fr = R_
        if d == "ink_detached" and n == "arm":
            fr = offset_ring(R_, -p["ink"] * 2.4)
        if p["flat"] == "fill": ops.append({"op": "copypaper_fill", "layer": F, "path": to_path(fr), "color": col, **({"soft": p["flat_soft"]} if p.get("flat_soft") else {})})
        else: ops += brush_flat(F, fr, col, p["flat"], seed)
        # ---- shade and light
        ops += shade_ops(S_, H, R_, col, p, seed)
        # ---- ink
        w = p["ink"]; ik = p["ink_kind"]; br = ink_brush(ik, w)
        ring_for_ink = R_ if d != "ink_drift" or n != "arm" else offset_ring(R_, p["ink"] * 1.6)
        if d == "ink_leaves" and n == "arm": ring_for_ink = _bump(R_, 0.25, 0.42, p["ink"] * 2.8)
        pr_opts = _pressure(seed + 5, 32, lift=0.0)
        tr = p.get("tremor", 0.0)
        outline_brush = br
        if d == "wobble": pr_opts = _wobble_pressure(seed + 5)
        if d == "uniform": outline_brush = {"base": "round", "size": w, "hardness": 0.95, "spacing": 0.05, "taper": None, "size_effector": None}; pr_opts = "even"; tr = 0.0
        if d == "dab": outline_brush = {"base": "round", "size": 7.0, "hardness": 0.98, "spacing": 0.85, "taper": None, "size_effector": None}; pr_opts = "even"
        ops.append({"op": "paint", "layer": L, "gesture": {"g": "path", "path": to_path(ring_for_ink), "pressure": pr_opts, "tremor": tr}, "brush": outline_brush, "color": "ink"})
        for j, q in enumerate(interior):
            bru = dict(br); pr = _pressure(seed + j * 7, 18, lift=0.12 if j % 5 in (0, 2) else 0.0)
            iw = w * 0.73 if d != "hierarchy" else w * 1.8
            if j % 3 != 0 and d != "blunt": pass
            if d == "blunt": bru = {"base": "round", "size": iw, "hardness": 0.95, "spacing": 0.06, "taper": None, "size_effector": None}; pr = "even"
            if d == "uniform": bru = {"base": "round", "size": iw, "hardness": 0.95, "spacing": 0.05, "taper": None, "size_effector": None}; pr = "even"
            if d == "dab": bru = {"base": "round", "size": 6.0, "hardness": 0.98, "spacing": 0.85, "taper": None, "size_effector": None}; pr = "even"
            if d == "wobble": pr = _wobble_pressure(seed + j)
            if "base" in bru: bru["size"] = iw
            else: bru = dict(bru, size=iw)
            ops.append({"op": "paint", "layer": L, "gesture": {"g": "path", "path": to_path(q, closed=False, nodes=8), "pressure": pr, "tremor": tr}, "brush": bru, "color": "ink"})
        # ---- planted defects on the finished part
        if n == "arm":
            ops += plant(d, F, S_, H, L, R_, col, p, parts)
    return ops


def brush_flat(F, R_, col, kind, seed):
    """fill a shape through strokes: boustrophedon interior with a wide brush, then a contour pass along the inset edge. All real paint ops"""
    from shapely.geometry import Polygon, LineString
    size = 14.0
    bru = {"base": "round", "size": size, "hardness": 0.9, "spacing": 0.08, "taper": None, "size_effector": None} if kind == "brush" else {"base": "oil", "size": size, "size_effector": None, "bristles": 0.2, "texture": None} if kind == "oil" else {"medium": "gouache", "size": size, "size_effector": None, "fill": 1.0} if kind == "gouache" else None
    pg = Polygon(R_); inner = pg.buffer(-size / 2 + 0.2, join_style=1)
    ops = []
    def stroke(q): return {"op": "paint", "layer": F, "gesture": {"g": "points", "points": [[round(float(x), 2), round(float(y), 2)] for x, y in q], "smooth": False, "pressure": "even", "speed": "even", "tremor": 0.0}, "brush": bru, "color": col, "seed": seed}
    if inner.is_empty: inner = pg.buffer(-1.0)
    mnx, mny, mxx, mxy = pg.bounds
    y = mny + size * 0.3
    while y < mxy:
        cut = inner.intersection(LineString([(mnx - 5, y), (mxx + 5, y)]))
        for piece in getattr(cut, "geoms", [cut]):
            if not piece.is_empty and piece.length > 1: ops.append(stroke(list(piece.coords)))
        y += size * 0.5
    ext = inner.exterior.coords if inner.geom_type == "Polygon" else max(inner.geoms, key=lambda q: q.area).exterior.coords
    ops.append(stroke(list(ext)))
    return ops


def shade_ops(S_, H, R_, col, p, seed):
    d = p.get("defect"); ops = []
    from shapely.geometry import Polygon, box as sbox
    pg = Polygon(R_); mnx, mny, mxx, mxy = pg.bounds; w, h = mxx - mnx, mxy - mny
    half = np.asarray(pg.intersection(sbox(mnx - 1, mny + h * 0.6, mxx + 1, mxy + 1)).exterior.coords)[:-1] if not pg.intersection(sbox(mnx - 1, mny + h * 0.6, mxx + 1, mxy + 1)).is_empty else None
    kind = p.get("shade", "cel")
    if half is not None and len(half) >= 4:
        if d == "softness_shade": ops.append({"op": "paint", "layer": S_, "gesture": {"g": "line", "from": [mnx, mny + h * 0.75], "to": [mxx, mny + h * 0.75], "pressure": "even"}, "brush": {"base": "soft", "size": max(30.0, h * 0.6), "opacity": 0.9, "flow": 0.5, "spacing": 0.08}, "color": f"{col}.shadow"})
        elif kind == "cel": ops.append({"op": "copypaper_fill", "layer": S_, "path": to_path(half, nodes=24), "color": f"{col}.shadow", "soft": 0.4})
        else: ops += brush_flat_gesture(S_, half, f"{col}.shadow", seed, hardness=0.85 if kind == "round" else 0.6, opacity=0.85)
    if d == "softness_light":
        ops.append({"op": "copypaper_fill", "layer": H, "path": to_path(offset_ring(pg.exterior.coords[:-1], -min(w, h) * 0.3), nodes=20), "color": f"{col}.light"})
    elif p.get("light", "air") == "air":
        ops.append({"op": "paint", "layer": H, "gesture": {"g": "line", "from": [mnx + w * 0.25, mny + h * 0.3], "to": [mxx - w * 0.3, mny + h * 0.35], "pressure": "even"}, "brush": {"base": "soft", "size": max(20.0, h * 0.35), "opacity": 0.75, "flow": 0.5, "spacing": 0.08}, "color": f"{col}.light"})
    else:
        ops.append({"op": "copypaper_fill", "layer": H, "path": to_path(offset_ring(pg.exterior.coords[:-1], -min(w, h) * 0.3), nodes=20), "color": f"{col}.light", "soft": 1.5, "opacity": 0.7})
    return ops


def brush_flat_gesture(L, Q, col, seed, hardness, opacity):
    from shapely.geometry import Polygon, LineString
    size = 9.0; bru = {"base": "round", "size": size, "hardness": hardness, "spacing": 0.08, "taper": None, "size_effector": None, "opacity": opacity}
    pg = Polygon(Q).buffer(-size * 0.45); ops = []
    if pg.is_empty: return ops
    mnx, mny, mxx, mxy = pg.bounds; y = mny
    while y < mxy:
        cut = pg.intersection(LineString([(mnx - 5, y), (mxx + 5, y)]))
        for piece in getattr(cut, "geoms", [cut]):
            if not piece.is_empty and piece.length > 1: ops.append({"op": "paint", "layer": L, "gesture": {"g": "points", "points": [[round(float(x), 2), round(float(y_), 2)] for x, y_ in piece.coords], "smooth": False, "pressure": "even", "speed": "even", "tremor": 0.0}, "brush": bru, "color": col, "seed": seed})
        y += size * 0.5
    ext = pg.exterior.coords if pg.geom_type == "Polygon" else max(pg.geoms, key=lambda q: q.area).exterior.coords
    ops.append({"op": "paint", "layer": L, "gesture": {"g": "points", "points": [[round(float(x), 2), round(float(y_), 2)] for x, y_ in ext], "smooth": False, "pressure": "even", "speed": "even", "tremor": 0.0}, "brush": bru, "color": col, "seed": seed})
    return ops


def plant(d, F, S_, H, L, R_, col, p, parts):
    """the arm is the part that gets hurt; the torso stays clean"""
    if not d: return []
    from shapely.geometry import Polygon
    pg = Polygon(R_); cx, cy = pg.centroid.x, pg.centroid.y; mnx, mny, mxx, mxy = pg.bounds; w = p["ink"]
    q = lambda a, b: [[round(float(x), 2), round(float(y), 2)] for x, y in (a, b)]
    even = {"pressure": "even", "speed": "even", "tremor": 0.0}
    round_big = {"base": "round", "size": 9.0, "hardness": 0.95, "spacing": 0.08, "taper": None, "size_effector": None}
    ring = np.asarray(R_); idx = lambda f: ring[int(f * (len(ring) - 1))]
    if d == "paint_outside":
        o = np.array(parts[0]["ring"]).mean(0) * 0 + np.array([cx, mny]); a = np.array([mxx + 14, mxy + 2]); return [{"op": "paint", "layer": F, "gesture": {"g": "points", "points": q(a, a + [10, 8]), "smooth": False, **even}, "brush": round_big, "color": col}]
    if d == "gap":
        return [{"op": "paint", "layer": F, "gesture": {"g": "line", "from": [cx - 10, cy], "to": [cx + 8, cy + 3], **even}, "brush": {"base": "eraser", "size": 8.0, "hardness": 0.95, "taper": None}, "color": col}]
    if d == "ink_break" or d == "ink_break_stroke":
        a = idx(0.13); b = idx(0.2)
        return [{"op": "paint", "layer": L, "gesture": {"g": "line", "from": a.tolist(), "to": b.tolist(), **even}, "brush": {"base": "eraser", "size": w * 3.2, "hardness": 0.95, "taper": None}, "color": "ink"}]
    if d == "bleed":
        tr = np.asarray(parts[0]["ring"]); from shapely.geometry import Polygon as Pg
        c = Pg(tr).centroid; tgt = np.array([c.x - 20, c.y + 4]); return [{"op": "paint", "layer": F, "gesture": {"g": "line", "from": tgt.tolist(), "to": (tgt + [-10, 6]).tolist(), **even}, "brush": round_big, "color": col}]
    if d == "banding":
        ops = []; from shapely.geometry import box as sbox
        for i in range(8):
            cut = pg.intersection(sbox(mnx - 2, mny + (mxy - mny) * (0.2 + 0.08 * i), mxx + 2, mxy + 2))
            if cut.is_empty or cut.geom_type != "Polygon": continue
            ops.append({"op": "copypaper_fill", "layer": S_, "path": to_path(np.asarray(cut.exterior.coords)[:-1], nodes=24), "color": f"{col}.shadow", "opacity": 0.14})
        return ops
    if d == "halo":
        return [{"op": "paint", "layer": F, "gesture": {"g": "path", "path": to_path(offset_ring(R_, -0.55)), **even}, "brush": {"base": "round", "size": 1.6, "hardness": 0.9, "spacing": 0.08, "taper": None, "size_effector": None}, "color": "pale"}]
    if d == "palette":
        return [{"op": "paint", "layer": F, "gesture": {"g": "line", "from": [cx - 12, cy], "to": [cx + 12, cy], **even}, "brush": dict(round_big, size=8.0), "color": "#22dd88"}]
    if d == "mud":
        return [{"op": "paint", "layer": S_, "gesture": {"g": "line", "from": [mnx, cy], "to": [mxx, cy], **even}, "brush": dict(round_big, size=(mxy - mny) * 0.85), "color": "#808080"}]
    if d == "speckle":
        rng = np.random.default_rng(9); ops = []
        for a in rng.uniform([mnx + 4, mny + 4], [mxx - 4, mxy - 4], (22, 2)): ops.append({"op": "paint", "layer": L, "gesture": {"g": "line", "from": a.tolist(), "to": (a + [0.4, 0.1]).tolist(), **even}, "brush": {"base": "round", "size": 1.1, "hardness": 0.9, "taper": None, "size_effector": None}, "color": "ink"})
        return ops
    if d == "pinhole":
        rng = np.random.default_rng(3); ops = []
        for a in rng.uniform([cx - 18, cy - 12], [cx + 18, cy + 12], (6, 2)): ops.append({"op": "paint", "layer": F, "gesture": {"g": "line", "from": a.tolist(), "to": (a + [0.3, 0.1]).tolist(), **even}, "brush": {"base": "eraser", "size": 2.0, "hardness": 0.95, "taper": None}, "color": col})
        return ops
    return []


def state_of(ops, w=240, h=240, ppu=2, seed=3):
    st = core.State({"w": w, "h": h, "ppu": ppu, "seed": seed, "engine_level": core.ENGINE_LEVEL, "easel": 1})
    for i, op in enumerate(ops): OPS.apply(st, op, f"o{i:04d}")
    return st


# ===================================================================== sweeps
def P_(**kw): return dict(dict(seed=4, r=52.0, ink=2.2, ink_kind="pen", shapes=("blob", "limb"), flat="fill", tremor=0.0, shade="cel", light="air"), **kw)


CLEAN = [P_(seed=s, r=r, ink=i, ink_kind=k, flat=fl, tremor=tr, shape_sets=None) for s, r, i, k, fl, tr in (
    (4, 52, 2.2, "pen", "fill", 0.0), (5, 60, 1.6, "pen", "fill", 0.14), (6, 48, 3.0, "pen", "brush", 0.14), (7, 56, 2.2, "round", "fill", 0.1),
    (8, 52, 2.6, "round", "brush", 0.2), (9, 58, 1.8, "nib", "fill", 0.1), (10, 50, 3.4, "brushpen", "fill", 0.14), (11, 54, 2.0, "pencil", "fill", 0.1),
    (12, 62, 2.4, "pen", "oil", 0.14), (13, 46, 2.8, "pen", "gouache", 0.12))]
CLEAN += [P_(seed=19, r=56, ink=2.2, stroke_ref=True), P_(seed=20, r=54, ink=2.4, shade="round"), P_(seed=21, r=50, ink=2.0, shade="round", light="fill"), P_(seed=22, r=52, ink=2.6, shapes=("egg", "limb"), light="fill", tremor=0.14)]
# the same figure at three densities: pixel-scale results must not move
PPUS = [(1, P_(seed=30)), (2, P_(seed=30)), (3, P_(seed=30))]
# the sweep also runs at other resolutions and densities
CLEAN += [P_(seed=31, r=52, ink=2.2, ppu=1), P_(seed=32, r=56, ink=1.8, ppu=3), P_(seed=33, r=46, ink=3.2, ppu=3, tremor=0.1), P_(seed=34, r=60, ink=2.6, ppu=1, flat="brush", tremor=0.14), P_(seed=35, r=70, ink=2.0, flat="gouache", ppu=1)]
# held out: never part of the sweep above. Other shape families, seeds, radii and brushes
HELD = [P_(seed=45, r=60, ink=2.0, shapes=("egg", "kidney"), stroke_ref=True, tremor=0.1), P_(seed=41, r=58, ink=2.3, shapes=("kidney", "egg"), ink_kind="pen", tremor=0.14), P_(seed=43, r=64, ink=1.9, shapes=("lobes", "limb"), ink_kind="round", tremor=0.1),
        P_(seed=47, r=46, ink=3.1, shapes=("kidney", "limb"), ink_kind="nib", flat="brush", shade="round", tremor=0.14)]


def measure(p, ppu=None):
    ppu = ppu or p.get("ppu", 2); st = state_of(figure(p), ppu=ppu); apply_edge(st, p.get("defect")); r = PX.analyse(st, want_heat=False); return st, r


def flatten(rep):
    """every measured number, one entry per part/layer: a sweep's table is over parts, not over the first part of each figure"""
    out = []
    def put(k, v):
        if isinstance(v, (int, float)) and not isinstance(v, bool): out.append((k, float(v)))
    for name, row in rep["parts"].items():
        for k, v in (row.get("coverage") or {}).items(): put(f"coverage.{k}", v)
        for k, v in (row.get("colour") or {}).items(): put(f"colour.{k}", v)
        for ln, lm in row["layer_measurements"].items():
            role = lm["role"]
            for k, v in (lm.get("edge") or {}).items(): put(f"{role}.edge.{k}", v)
            for k, v in lm.items(): put(f"{role}.{k}", v)
            for k, v in (lm.get("lines") or {}).items(): put(f"line.{k}", v)
            ink = lm.get("ink") or {}
            for k, v in (ink.get("deviation") or {}).items(): put(f"ink.dev.{k}", v)
            for k in ("worst_break_u", "worst_detach_u", "uninked_len_u"): put(f"ink.{k}", ink.get(k))
    for k, v in rep["composite"].items(): put(f"composite.{k}", v)
    return out


def table_of(values):
    t = {}
    for k in sorted(values):
        v = np.asarray(values[k], float)
        t[k] = {"n": len(v), "min": round(float(v.min()), 4), "median": round(float(np.median(v)), 4), "max": round(float(v.max()), 4)}
    return t


def calibrate():
    values = {}; probs = {}
    for i, p in enumerate(CLEAN):
        st, r = measure(p); probs[str(i)] = [q["code"] for q in r["problems"]]
        for k, v in flatten(r): values.setdefault(k, []).append(v)
    print(json.dumps({"fixtures": len(CLEAN), "table": table_of(values), "problems": probs}, indent=0))


DEFECTS = {"PX_PAINT_OUTSIDE": "paint_outside", "PX_GAP": "gap", "PX_INK_DRIFT": "ink_drift", "PX_INK_BREAK": "ink_break_stroke", "PX_INK_DETACHED": "ink_detached", "PX_INK_DETACHED(partial)": "ink_leaves", "PX_BLEED": "bleed", "PX_LINE_UNIFORM": "uniform",
           "PX_TIP_BLUNT": "blunt", "PX_DAB_STAMPING": "dab", "PX_BANDING": "banding", "PX_HALO": "halo", "PX_SOFTNESS_WRONG": "softness_shade", "PX_PALETTE_DRIFT": "palette", "PX_LINE_WOBBLE": "wobble", "PX_WEIGHT_HIERARCHY": "hierarchy", "PX_MUD": "mud", "PX_SPECKLE": "speckle", "PX_ALPHA_HOLE": "pinhole"}


def ppu_table():
    keys = ["coverage.iou_core", "coverage.iou", "ink.dev.mean", "ink.dev.p95", "ink.dev.max", "line.outline_width", "line.interior_width", "line.var_cv_median", "line.rough_median", "line.taper_share", "flat.edge.rise_median", "flat.edge.rise_p90", "shade.edge.rise_median", "light.edge.rise_median", "line.edge.rise_median"]
    out = {}
    for ppu, p in PPUS:
        st, r = measure(p, ppu=ppu); vals = {}
        for k, v in flatten(r): vals.setdefault(k, []).append(v)
        out[ppu] = {k: round(float(np.mean(vals[k])), 3) for k in keys if k in vals}; out[f"problems@{ppu}"] = [q["code"] for q in r["problems"]]
    print(json.dumps(out, indent=0))


PLANT_PARAMS = {"ink_drift": {"stroke_ref": True}}


def apply_edge(st, d):
    """a planted softness defect means the layer declares its edge"""
    if d == "softness_shade": st.layer("arm_shade").meta["edge"] = "crisp"; st.layer("torso_shade").meta["edge"] = "crisp"
    if d == "softness_light": st.layer("arm_light").meta["edge"] = "soft"; st.layer("torso_light").meta["edge"] = "soft"


def run_plants(params=None):
    out = {}
    for code, d in DEFECTS.items():
        st, r = measure(P_(defect=d, seed=4, r=56, ink=2.4, ink_kind="pen", **dict(PLANT_PARAMS.get(d, {}), **(params or {}))))
        out[code] = {"problems": [(q["code"], q["severity"]) for q in r["problems"]], "metrics": {k: v for k, v in flatten(r)}}
    st, r = measure(P_(defect="softness_light", seed=4, r=56, ink=2.4)); out["PX_SOFTNESS_WRONG(light)"] = {"problems": [(q["code"], q["severity"]) for q in r["problems"]], "metrics": {k: v for k, v in flatten(r)}}
    return out


# ===================================================================== tests
def main():
    if "--calibrate" in sys.argv: calibrate(); return
    if "--ppu" in sys.argv: ppu_table(); return
    if "--plants" in sys.argv:
        pl = run_plants(); keys = ["coverage.outside_worst_area", "coverage.gap_worst_area", "coverage.bleed_worst_area", "coverage.iou_core", "ink.dev.p95", "ink.dev.max", "ink.worst_break_u", "ink.worst_detach_u", "line.uniform_share", "line.taper_share", "line.dab_amp_max", "line.dab_prom_max", "line.dab_share", "line.rough_max", "line.rough_median", "line.interior_over_outline", "colour.mud_share", "line.orphans_per_1000u2", "line.porosity","line.var_cv_median","line.rough_median"]
        for c, v in pl.items():
            print(c, v["problems"])
            print("   ", {k: round(float(x), 3) for k in keys for kk, x in v["metrics"].items() if kk == k})
        return
    C = Cases("easel.test_pixelcheck")
    TD = scratch("easel_pixelcheck_")
    report = {}

    def codes(r): return [q["code"] for q in r["problems"]]
    def fails(r): return [q["code"] for q in r["problems"] if q["severity"] == "FAIL"]

    def clean_set():
        bad = {}
        for i, p in enumerate(CLEAN):
            st, r = measure(p)
            if fails(r) or r["problems"]: bad[i] = codes(r)
        C.case("calibration_fixtures_clean", not bad, bad)

    def held_out():
        # never in the sweep: other shape families, seeds, radii and brushes
        bad = {}; results = {}
        for i, p in enumerate(HELD):
            st, r = measure(p); results[i] = r["result"]
            if r["problems"]: bad[i] = codes(r)
        C.case("held_out_fixtures_pass", not bad, f"results {results}; problems {bad}")

    FAIL_TIER = ("PX_PAINT_OUTSIDE", "PX_GAP", "PX_INK_DRIFT", "PX_INK_BREAK", "PX_INK_DETACHED", "PX_BLEED", "PX_LINE_UNIFORM", "PX_DAB_STAMPING", "PX_BANDING", "PX_HALO", "PX_SOFTNESS_WRONG", "PX_PALETTE_DRIFT", "PX_LINE_WOBBLE", "PX_SPECKLE", "PX_ALPHA_HOLE")
    WARN_TIER = ("PX_TIP_BLUNT", "PX_WEIGHT_HIERARCHY", "PX_MUD")

    def planted(fixture, tag):
        for code, d in DEFECTS.items():
            real = code.split("(")[0]
            def go():
                st, r = measure(P_(defect=d, **dict(PLANT_PARAMS.get(d, {}), **fixture)))
                hit = [q for q in r["problems"] if q["code"] == real]
                C.case(f"{tag}:{code}_found", bool(hit), f"{d}: found {codes(r)}", code="TEST_PLANT")
                if real in FAIL_TIER and hit: C.case(f"{tag}:{code}_is_fail", any(q["severity"] == "FAIL" for q in hit), f"severities {[q['severity'] for q in hit]}")
                if real in WARN_TIER and hit: C.case(f"{tag}:{code}_warns", all(q["severity"] == "WARN" for q in hit), f"severities {[q['severity'] for q in hit]}")
            C.guard(f"{tag}:{code}", go)

    def planted_softness():
        for d, fixture in (("softness_shade", P_(seed=4, r=56, ink=2.4)), ("softness_light", P_(seed=4, r=56, ink=2.4)), ("softness_light", P_(seed=47, r=58, ink=2.2, shapes=("kidney", "limb")))):
            st, r = measure(dict(fixture, defect=d)); hit = [q for q in r["problems"] if q["code"] == "PX_SOFTNESS_WRONG"]
            layer = "light" if d == "softness_light" else "shade"
            C.case(f"softness_flags_{d}_{fixture['seed']}", any(layer in q["where"] for q in hit), [q["where"] for q in r["problems"]])

    def locates():
        # "where" and "at" name the part and the drawing coordinates of the plant
        st, r = measure(P_(defect="gap", seed=4, r=56, ink=2.4))
        q = [x for x in r["problems"] if x["code"] == "PX_GAP"][0]
        from shapely.geometry import Polygon
        arm = _limb(135, 95, 56 * 1.5, 56 * 0.34, 56 * 0.25, 0.5 + 4 * 0.1); pg = Polygon(arm)
        cx, cy = pg.centroid.x, pg.centroid.y
        C.case("gap_located_at_the_plant", math.hypot(q["at"][0] - (cx - 1), q["at"][1] - (cy + 1.5)) < 8 and "arm" in q["where"], f"{q['where']} plant near {cx:.0f},{cy:.0f}")

    def numbers_per_part():
        st, r = measure(P_(seed=4, r=52, ink=2.2))
        arm = r["parts"]["arm"]; lm = [v for v in arm["layer_measurements"].values() if v["role"] == "line"][0]
        ok = all(k in arm["coverage"] for k in ("iou", "iou_core", "outside_area", "gap_area", "bleed_area")) and all(k in lm["ink"]["deviation"] for k in ("mean", "p95", "max")) and "uninked_len_u" in lm["ink"] and "worst_break_u" in lm["ink"] and "lines" in lm and "outline_width" in lm["lines"] and "edge" in [v for v in arm["layer_measurements"].values() if v["role"] == "shade"][0]
        C.case("measurements_per_part", ok, list(arm), code="TEST")

    def ppu_independent():
        # the same drawing at three densities: units stay units
        vals = {}
        for ppu, p in PPUS:
            st, r = measure(p, ppu=ppu); C.case(f"ppu{ppu}_clean", not fails(r), codes(r))
            v = {}
            for k_, x in flatten(r): v.setdefault(k_, []).append(x)
            vals[ppu] = {k_: float(np.mean(x)) for k_, x in v.items()}
        for k_, tol_ in (("coverage.iou_core", 0.01), ("ink.dev.p95", 0.25), ("line.outline_width", 0.25)):
            spread = max(abs(vals[a][k_] - vals[b][k_]) for a, b in ((1, 2), (2, 3), (1, 3)))
            C.case(f"ppu_invariant_{k_}", spread <= tol_, f"spread {spread:.3f} (limit {tol_}) {[round(vals[q][k_], 3) for q in (1, 2, 3)]}")
        # a planted hole measures the same area in square units at each density
        areas = {}
        for ppu in (1, 2, 3):
            st, r = measure(P_(seed=4, r=56, ink=2.4, defect="gap"), ppu=ppu); areas[ppu] = r["parts"]["arm"]["coverage"]["gap_area"]
        C.case("gap_area_in_square_units_not_pixels", max(areas.values()) / max(min(areas.values()), 1) < 1.2, areas)

    def trap_not_a_defect():
        # paint running under a nearer part is the usual trap; a clipped shade past the flat edge is clipped away. Neither is stray paint
        ops = figure(P_(seed=4, r=56, ink=2.4)); k = 0
        for j, o in enumerate(ops):
            if o.get("op") == "copypaper_fill" and o.get("layer") == "torso_flat": k = j
        o = dict(ops[k]); from shapely.geometry import Polygon
        arm = _limb(135, 95, 56 * 1.5, 56 * 0.34, 56 * 0.25, 0.5 + 4 * 0.1)
        ops[k + 1:k + 1] = [{"op": "paint", "layer": "torso_flat", "gesture": {"g": "line", "from": [Polygon(arm).centroid.x, Polygon(arm).centroid.y], "to": [Polygon(arm).centroid.x + 10, Polygon(arm).centroid.y + 6]}, "brush": {"base": "round", "size": 10, "hardness": 0.9, "taper": None, "size_effector": None}, "color": "cloth"},
                            {"op": "paint", "layer": "arm_shade", "gesture": {"g": "line", "from": [205, 60], "to": [215, 70]}, "brush": {"base": "round", "size": 16, "hardness": 0.9, "taper": None, "size_effector": None}, "color": "skin.shadow"}]
        st = state_of(ops); r = PX.analyse(st, want_heat=False)
        C.case("hidden_trap_and_clip_excess_are_fine", not ({"PX_PAINT_OUTSIDE", "PX_BLEED"} & set(codes(r))), codes(r))

    def blind_modes():
        # construction removed: blind mode says what it skipped, and what needs no construction still works
        ops = figure(P_(seed=4, r=56, ink=2.4, defect="uniform"))
        for o in ops:
            if o.get("op") == "copypaper_layer": o.pop("construction", None)
        st = state_of(ops); r = PX.analyse(st, want_heat=False)
        C.case("blind_mode_keeps_line_quality", "PX_LINE_UNIFORM" in codes(r) and not {"PX_INK_DRIFT", "PX_INK_BREAK", "PX_GAP", "PX_PAINT_OUTSIDE"} & set(codes(r)), codes(r))
        C.case("blind_mode_says_what_it_skipped", any("no construction" in s for s in r["skipped"]), r["skipped"][:3])
        # no labels at all: roles guessed from names and pixels, marked as guessed
        ops2 = [o for o in figure(P_(seed=4, r=56, ink=2.4)) if o.get("op") != "copypaper_layer"]
        st = state_of(ops2); r = PX.analyse(st, want_heat=False)
        C.case("no_meta_runs_blind", r["mode"] == "blind" and any("no layer declares" in s for s in r["skipped"]) and not fails(r), (r["mode"], codes(r), r["skipped"][:2]))
        # a construction id that names nothing is reported, not ignored
        ops3 = figure(P_(seed=4, r=56, ink=2.4))
        for o in ops3:
            if o.get("op") == "copypaper_layer" and o["layer"] == "arm_line": o["construction"] = "no_such_guide"
        st = state_of(ops3); r = PX.analyse(st, want_heat=False)
        C.case("missing_construction_reported", "PX_CONSTRUCTION_MISSING" in codes(r), codes(r))

    def determinism():
        p = P_(seed=4, r=56, ink=2.4)
        a, b = state_of(figure(p)), state_of(figure(p))
        ha, hb = PX.pixel_hash(a), PX.pixel_hash(b)
        C.case("same_ops_same_pixels", ha == hb, (ha[:12], hb[:12]))
        c = state_of(figure(p)); L = c.layer("arm_flat"); L.px[40, 40, 3] = min(1.0, float(L.px[40, 40, 3]) + 0.3); L.touch()
        hc = PX.pixel_hash(c); pr = PX.determinism_problems(ha, hc, a, c)
        C.case("changed_pixel_is_nondeterministic", bool(pr) and pr[0]["code"] == "PX_NONDETERMINISTIC" and "arm_flat" in pr[0]["detail"], pr)
        C.case("identical_hashes_no_problem", PX.determinism_problems(ha, hb) == [], "")

    def noop_and_plugin():
        st = state_of([{"op": "palette", "colors": PAL}, {"op": "layer", "name": "ink", "kind": "vector"}, {"op": "shape", "layer": "ink", "id": "s", "shape": to_path(_ring("blob", 100, 100, 40, 2)), "fill": "cloth"}])
        r = PX.analyse(st, want_heat=False)
        C.case("no_raster_layers_is_a_noop", r.get("no_op") and r["result"] == "PASS" and not r["problems"], r["result"])
        plugin = next(t for k, _m, t in OPS.load_plugins("checks", "CHECKS") if k == "checks/pixels")["pixels"]
        C.case("check_plugin_silent_on_vector_doc", plugin(st, {}) == ([], {}), "")
        # a raster layer that declares no part is the old world: `check` must not change its verdict
        old = state_of([{"op": "palette", "colors": PAL}, {"op": "layer", "name": "p", "kind": "raster"}, {"op": "paint", "layer": "p", "brush": "round", "size": 12, "color": "cloth", "gesture": {"g": "line", "from": [40, 40], "to": [180, 170]}}])
        C.case("check_plugin_silent_without_meta_part", plugin(old, {}) == ([], {}), "")
        lab = state_of(figure(P_(seed=4, r=56, ink=2.4, defect="gap")))
        probs, stats = plugin(lab, {})
        C.case("check_plugin_reports_labelled_layers", any(q["code"] == "PX_GAP" for q in probs) and "pixelcheck" in stats, stats)

    def cli():
        easel = os.path.join(EASEL, "easel.py")
        def build(name, ops, ppu=2):
            d = core.Doc.create(os.path.join(TD, name), 240, 240, ppu, 3); [d.append(o) for o in ops]; return d
        # a clean painted document: PASS, the determinism proof, no heatmaps of defects
        d = build("clean", figure(P_(seed=4, r=56, ink=2.4)))
        rc, v, _ = run_json(easel, "pixelcheck", d.path, "--out", os.path.join(TD, "clean_out"))
        C.case("cli_clean_passes", rc == 0 and v["result"] == "PASS" and not v["problems"], (rc, v["result"], v["problems"][:2]))
        C.case("cli_determinism_identical", v.get("determinism") == "identical" and len(v.get("pixel_hash", "")) == 64, v.get("determinism"))
        C.case("cli_reports_mode_and_parts", v["mode"] == "declared" and "arm" in v["parts"] and "composite" in v, (v["mode"], list(v["parts"])))
        # a defect: exit 1, located, with a heatmap you can read
        d = build("gap", figure(P_(seed=4, r=56, ink=2.4, defect="gap")))
        out = os.path.join(TD, "gap_out"); rc, v, _ = run_json(easel, "pixelcheck", d.path, "--out", out, "--no-replay")
        hit = [q for q in v["problems"] if q["code"] == "PX_GAP"]
        C.case("cli_fail_exit_1", rc == 1 and v["result"] == "FAIL" and hit, (rc, v["result"]))
        C.case("cli_where_and_at", hit and "arm" in hit[0]["where"] and len(hit[0].get("at", [])) == 2, hit[:1])
        png = v.get("heatmaps", {}).get("PX_GAP")
        C.case("cli_heatmap_written", bool(png) and os.path.exists(png) and os.path.getsize(png) > 1000, png)
        report["heatmap"] = png; report["heatmap_gap_dir"] = out
        # no raster layers: a no-op
        d = build("vec", [{"op": "palette", "colors": PAL}, {"op": "layer", "name": "ink", "kind": "vector"}, {"op": "shape", "layer": "ink", "id": "s", "shape": to_path(_ring("blob", 100, 100, 40, 2)), "fill": "cloth"}])
        rc, v, _ = run_json(easel, "pixelcheck", d.path, "--no-replay")
        C.case("cli_noop", rc == 0 and v["result"] == "PASS" and v.get("no_op") is True, (rc, v.get("no_op")))
        rc, v, _ = run_json(easel, "pixelcheck", os.path.join(TD, "nothing_here"))
        C.case("cli_bad_input_exit_2", rc == 2 and v["result"] == "FAIL", (rc, v.get("result")))
        # the check command carries the same codes
        d = build("gap2", figure(P_(seed=4, r=56, ink=2.4, defect="halo")))
        rc, v, _ = run_json(easel, "check", d.path, "--target-px", "64")
        C.case("check_command_includes_pixelcheck", any(q["code"] == "PX_HALO" for q in v["problems"]) and "pixelcheck" in v.get("stats", {}), [q["code"] for q in v["problems"]][:8])

    def speed():
        # a figure the size of a real character sheet must stay a seconds-long check, not a minutes-long one
        import time
        st = state_of(figure(P_(seed=4, r=56, ink=2.4)), ppu=3)
        t0 = time.time(); r = PX.analyse(st, want_heat=False); dt = time.time() - t0
        C.case("analysis_seconds", dt < 30, round(dt, 2))

    for name, fn in (("clean_set", clean_set), ("held_out", held_out), ("locates", locates), ("numbers_per_part", numbers_per_part), ("ppu_independent", ppu_independent),
                     ("trap_not_a_defect", trap_not_a_defect), ("blind_modes", blind_modes), ("determinism", determinism), ("noop_and_plugin", noop_and_plugin), ("planted_softness", planted_softness), ("cli", cli), ("speed", speed)):
        C.guard(name, fn)
    planted(dict(seed=4, r=56, ink=2.4, ink_kind="pen"), "calibration_figure")
    planted(dict(seed=43, r=58, ink=2.3, shapes=("lobes", "egg"), ink_kind="pen", tremor=0.1), "held_out_figure")
    C.finish(**report)


if __name__ == "__main__":
    main()
