"""Inking from forms (own code; rules from NOTES_inking_effects_horror.md 1.3 and NOTES_characters.md 3.5/7).

regions_from_items: shape items painted in depth order -> a fill layer whose regions are the VISIBLE part of each form
                    (so shade/rim/spot_blacks/anti_overflow work on a constructed figure exactly like on flats).
ink_forms:          contour lines from the same forms. The nearer form's contour runs on over the farther form; the
                    farther contour STOPS where it passes behind (a T-junction) and gets an occlusion KICK (wider,
                    blunt) there instead of a taper. Silhouette runs use the outer weight, interior overlaps inner;
                    every run is heavier on the side facing away from the light. depth z and 'behind' (seen through a
                    veil/ghost) thin the line.
"""
import math, zlib
import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union
from core import pen, BadOp


def items_in_order(st, layers):
    out = []
    for name in layers:
        L = st.layer(name)
        for it in L.items:
            if it.get("geom") is not None and not it["geom"].is_empty and it["spec"].get("form", True) is not False:
                out.append((L, it))
    return out


def regions_from_items(st, layers):
    """[(region dict)] from shape items (painter's order: later occludes earlier)"""
    items = items_in_order(st, layers); regs = []
    for i, (L, it) in enumerate(items):
        later = [x["geom"] for _, x in items[i + 1:]]
        vis = it["geom"].difference(unary_union(later)) if later else it["geom"]
        vis = vis.buffer(0.15).buffer(-0.15) if not vis.is_empty else vis
        if vis.is_empty or vis.area < 0.5: continue
        c = vis.representative_point(); b = vis.bounds
        regs.append({"id": it["id"], "name": it["id"], "color": it["spec"].get("fill"), "geom": vis.buffer(0.35).intersection(it["geom"].buffer(0.35)),
                     "area": round(vis.area, 1), "centroid": [round(c.x, 1), round(c.y, 1)], "bbox": [round(v, 1) for v in b],
                     "gap_closed": False, "full": it["geom"]})
    return regs


def _ring_u(ring):
    """normalized arc position of each ring vertex (without the repeated last vertex)"""
    C = np.asarray(ring.coords, float); s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(C, axis=0).T))])
    return (s / (s[-1] or 1))[:-1]


def _runs(mask):
    runs, a = [], None
    for i, m in enumerate(mask):
        if m and a is None: a = i
        if not m and a is not None: runs.append((a, i)); a = None
    if a is not None: runs.append((a, len(mask)))
    return runs


def ink_forms(st, layers, outer=None, inner=None, light=None, kick=0.5, kick_len=6.0, step=0.8, taper_len=5.0):
    """-> list of (stroke dict {points, widths, closed, kind}, item id). See module doc."""
    W = st.weights; outer = outer or W["outer"]; inner = inner or W["inner"]
    Ld = pen.unit(light if light is not None else st.light)
    depth = dict(W.get("depth_table", [])) if isinstance(W.get("depth_table"), list) else {}
    items = items_in_order(st, layers); geoms = [it["geom"] for _, it in items]
    strokes = []
    for i, (Lr, it) in enumerate(items):
        sp = it["spec"]; ink = sp.get("ink", True)
        if ink is False: continue
        later = unary_union(geoms[i + 1:]) if i + 1 < len(geoms) else None
        others = unary_union(geoms[:i] + geoms[i + 1:]) if len(geoms) > 1 else None
        later_s = later.buffer(-0.25) if later is not None and not later.is_empty else None
        mult = float(sp.get("ink_mult", 1.0)) * (0.6 if sp.get("behind") else 1.0)
        z = sp.get("depth")
        if z is not None: mult *= float(np.interp(z, [0, 1, 2], [1.0, 0.7, 0.5]))
        for poly in pen._polys(it["geom"]):
            for ring in [poly.exterior] + list(poly.interiors):
                P, _ = pen.resample(list(ring.coords), step, closed=True)
                if len(P) < 4: continue
                vis = ~shapely.contains_xy(later_s, P[:, 0], P[:, 1]) if later_s is not None and not later_s.is_empty else np.ones(len(P), bool)
                sil = (~shapely.contains_xy(others.buffer(0.6), P[:, 0], P[:, 1])) if others is not None and not others.is_empty else np.ones(len(P), bool)
                # outward normal + light facing (heavier on the shadow side)
                Pc = np.vstack([P[-1:], P, P[:1]]); tng = Pc[2:] - Pc[:-2]
                nrm = np.stack([tng[:, 1], -tng[:, 0]], 1); nrm /= (np.hypot(*nrm.T)[:, None] + 1e-9)
                probe = P + nrm * 0.8
                inside = shapely.contains_xy(it["geom"], probe[:, 0], probe[:, 1]); nrm[inside] *= -1
                facing = nrm @ Ld
                base = np.where(sil, outer, inner) * (1.0 - 0.3 * facing) * mult
                if vis.all():
                    pts_ = np.vstack([P, P[:1]]).tolist(); w_ = np.concatenate([base, base[:1]]).tolist()
                    if st.engine_level >= 2:   # level 2: a closed contour is built per span, so a change at one node leaves the rest of the ring alone (facing and sil are re-read from the original samples)
                        r_ = contour_spans_local(np.asarray(ring.coords[:-1], float), np.interp(_ring_u(ring), np.linspace(0, 1, len(P) + 1), np.concatenate([base, base[:1]])), Ld, zlib.crc32(str(it["id"]).encode()) % 99991)
                        pts_, w_ = r_["points"], r_["widths"]
                        fi = np.interp(np.linspace(0, 1, len(pts_)), np.linspace(0, 1, len(P) + 1), np.concatenate([facing, facing[:1]])); si = np.interp(np.linspace(0, 1, len(pts_)), np.linspace(0, 1, len(P) + 1), np.concatenate([sil, sil[:1]])) > 0.5
                        strokes.append(({"points": pts_, "widths": w_, "closed": True, "kind": "contour", "facing": fi.tolist(), "sil": si.tolist()}, it["id"]))
                        continue
                    strokes.append(({"points": pts_, "widths": w_,
                                     "closed": True, "kind": "contour", "facing": np.concatenate([facing, facing[:1]]).tolist(),
                                     "sil": np.concatenate([sil, sil[:1]]).tolist()}, it["id"]))
                    continue
                # rotate so a hidden point is first, then split visible runs
                k = int(np.argmin(vis)); P2 = np.roll(P, -k, 0); v2 = np.roll(vis, -k); b2 = np.roll(base, -k)
                f2 = np.roll(facing, -k); s2 = np.roll(sil, -k)
                for a, b in _runs(v2):
                    if b - a < 3: continue
                    a = max(0, a - 1); b = min(len(P2), b + 1)   # tuck one sample under the occluder: a T-junction JOINS
                    pts = P2[a:b]; w = b2[a:b].copy(); s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
                    Ls = s[-1]
                    # both run ends are occlusion points (the contour passes behind a nearer form): KICK, not taper
                    kick_w = 1 + kick * (1 - pen.smoothstep(0, kick_len, np.minimum(s, Ls - s)))
                    w = w * kick_w
                    strokes.append(({"points": pts.tolist(), "widths": w.tolist(), "closed": False, "kind": "occluded_run",
                                     "facing": f2[a:b].tolist(), "sil": s2[a:b].tolist()}, it["id"]))
    return strokes


def taper_free_ends(stroke, length=5.0, tip=0.08):
    """free (unjoined) ends come to a point (fresh-nib rule)"""
    P = np.asarray(stroke["points"], float); s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
    m = tip + (1 - tip) * np.sqrt(pen.smoothstep(0, length, s)) * np.sqrt(pen.smoothstep(0, length, s[-1] - s))
    return dict(stroke, widths=(np.asarray(stroke["widths"]) * m).tolist())


# ===================================================================== per-span contours (phase 27)
# pen.ink_outline resamples a ring from its first vertex with noise indexed by sample number, so moving one node changes every sample and
# every width around the ring. Here a ring is cut at anchors defined by CONTENT: the places it crosses a fixed grid in drawing units. An edit only
# moves anchors where the ring itself changed, so spans elsewhere have the same vertices and build the same geometry (reused from a cache).
ANCHOR_GRID = 20.0      # estimated: units between contour anchors; long enough that a span holds a whole curve and its width swell
SPAN_MIN = 7.0          # estimated: anchors closer than this merge into one span
_SPAN_CACHE = {}
_SPAN_CACHE_MAX = 20000


def _ring_key(pts):
    return zlib.crc32(np.round(np.asarray(pts, float), 2).tobytes())


def ring_anchors(P, grid=ANCHOR_GRID, min_len=SPAN_MIN):
    """indices of content-defined anchor vertices of a closed ring. No grid crossing -> one span from the vertex nearest a fixed point."""
    P = np.asarray(P, float); n = len(P)
    if n < 4: return [0]
    cx = np.floor(P[:, 0] / grid).astype(int); cy = np.floor(P[:, 1] / grid).astype(int)
    a = [i for i in range(n) if cx[i] != cx[i - 1] or cy[i] != cy[i - 1]]
    if not a: return [int(np.argmin(P[:, 0] * 1000.0 + P[:, 1]))]
    seg = np.hypot(*(P - np.roll(P, 1, 0)).T); s = np.cumsum(seg)
    # start from the anchor with the lowest content hash so the first vertex of the ring cannot matter, then enforce the minimum span length walking forward
    start = min(a, key=lambda i: zlib.crc32(np.round(P[i], 2).tobytes())); order = a[a.index(start):] + a[:a.index(start)]
    keep = [order[0]]; L = float(s[-1])
    for i in order[1:]:
        if (s[i] - s[keep[-1]]) % L >= min_len: keep.append(i)
    return keep


def _chunks(P, A):
    n = len(P)
    for u, v in zip(A, A[1:] + [A[0]]):
        idx = [(u + k) % n for k in range(((v - u) % n or n) + 1)]
        yield P[np.asarray(idx)]


def _span_stroke(ch, weight, light, ccw_out, lift, seed, swell):
    """(resampled points, widths) of one span. Depends only on the span's own vertices, plus the ring's winding and the light."""
    step = max(0.7, min(1.6, weight * 0.45))
    Q, _ = pen.resample([tuple(p) for p in ch], step)
    Q = np.asarray(Q, float); Q[0], Q[-1] = ch[0], ch[-1]
    if len(Q) < 2: Q = np.asarray(ch, float)
    N = pen.normals(Q, closed=False) * ccw_out
    facing = N @ np.asarray(pen.unit(light))
    w = weight * (1.0 - 0.32 * facing)                # the same light bias as pen.outline_widths
    if lift > 0: w *= 1 - lift * pen.smoothstep(0.55, 0.95, facing)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(Q, axis=0).T))]); u = s / (s[-1] or 1)
    nz = pen.Noise1((seed + _ring_key(ch)) % 2147483647, n=max(3, int(s[-1] / 9)))
    drift = np.array([nz(float(x) * max(3, int(s[-1] / 9))) for x in u])
    w *= 1 + swell * np.sin(np.pi * u) * drift        # the swell dies out at the anchors, so spans meet at equal width whatever each span does
    return Q, np.maximum(w, weight * 0.12)


def ink_outline_local(g, weight, light, lift=0.0, seed=0, min_ring=6.0, swell=0.14, grid=ANCHOR_GRID):
    """pen.ink_outline, per span. -> (geometry, report {spans, rebuilt, reused}). Unchanged spans come from the cache and are geometrically identical."""
    parts = []; rep = {"spans": 0, "rebuilt": 0, "reused": 0}
    for ring in pen._rings(g):
        if LineString(ring + ring[:1]).length < min_ring: continue
        P = np.asarray(ring, float)
        if len(P) < 4: continue
        x, y = P[:, 0], P[:, 1]; area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)); wind = 1 if area < 0 else -1
        for ch in _chunks(P, ring_anchors(P, grid)):
            rep["spans"] += 1
            key = (_ring_key(ch), round(float(weight), 4), tuple(np.round(pen.unit(light), 3)), round(float(lift), 3), int(seed), wind, round(float(swell), 3))
            piece = _SPAN_CACHE.get(key)
            if piece is None:
                Q, w = _span_stroke(ch, weight, light, wind, lift, seed, swell); piece = pen.variable_outline(Q, w); rep["rebuilt"] += 1
                if len(_SPAN_CACHE) > _SPAN_CACHE_MAX: _SPAN_CACHE.clear()
                _SPAN_CACHE[key] = piece
            else: rep["reused"] += 1
            parts.append(piece)
    return (unary_union(parts) if parts else Polygon()), rep


def contour_spans_local(P, base, light, seed=0, swell=0.14, grid=ANCHOR_GRID):
    """a closed ring and per-vertex base widths -> {"points", "widths"} resampled span by span: the level-2 replacement for ink_forms' whole-ring resample"""
    P = np.asarray(P, float); base = np.asarray(base, float); pts = []; wid = []; n = len(P)
    A = ring_anchors(P, grid)
    for u, v in zip(A, A[1:] + [A[0]]):
        ix = [(u + k) % n for k in range(((v - u) % n or n) + 1)]; ch = P[np.asarray(ix)]; bw = base[np.asarray(ix)]
        s0 = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(ch, axis=0).T))]); L = s0[-1]
        if L < 1e-6: continue
        k = max(2, int(round(L / 0.8)) + 1); uu = np.linspace(0, L, k)
        Q = np.stack([np.interp(uu, s0, ch[:, 0]), np.interp(uu, s0, ch[:, 1])], 1); wb = np.interp(uu, s0, bw)
        nz = pen.Noise1((seed + _ring_key(ch)) % 2147483647, n=max(3, int(L / 9)))
        drift = np.array([nz(float(x) / L * max(3, int(L / 9))) for x in uu])
        w = wb * (1 + swell * np.sin(np.pi * uu / L) * drift)
        pts.append(Q[:-1]); wid.append(w[:-1])
    if not pts: return {"points": np.vstack([P, P[:1]]).tolist(), "widths": np.concatenate([base, base[:1]]).tolist()}
    pp = np.vstack(pts); ww = np.concatenate(wid)
    return {"points": np.vstack([pp, pp[:1]]).tolist(), "widths": np.concatenate([ww, ww[:1]]).tolist()}
