"""Inking effects and horror ops (own code; rules from NOTES_inking_effects_horror.md, thresholds calibrated on our
own renders and planted fixtures in selftest.py).

spot_blacks  big solid black shapes where a form's shading is deepest (shadow side), with a thin reflected-light gap
             (rim_gap) against the edge so the form still reads; line detail inside the blacks is dropped.
ghost        a see-through figure: low-alpha body, lighter core, broken outline (random white breaks) that fades out
             toward the feet, and the space around it darkened so it glows.
anomaly      something small and wrong (eyes, a pale face, a hand, a silhouette) that may ONLY be placed in a dark
             anchor (window, doorway, under furniture): a face on a bright wall is a sticker, not a scare.
fog          quantised fog bands from seeded noise (hand-drawn value steps, not airbrush).
speedlines / focuslines / burst   effect-line generators with bundles + gaps + uneven lengths (no stamped comb).
"""
import math
import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union
from core import pen, BadOp


# ===================================================================== spot blacks
def spot_blacks(forms, light_at, amount=0.24, rim_gap=0.8, min_area=6.0):
    """forms: [(geom, regions)] -> black geometry per region list [(region, geom)]"""
    out = []
    for G, rs in forms:
        L = light_at(G)
        deep = pen.cel_shadow(G, L, amount)
        if rim_gap > 0: deep = deep.intersection(G.buffer(-rim_gap))   # reflected-light sliver keeps the form readable
        for r in rs:
            g = deep.intersection(r["geom"])
            if not g.is_empty and g.area >= min_area: out.append((r, g))
    return out


# ===================================================================== ghost
def ghost(G, color, ink, alpha=0.45, breaks=0.3, fade_feet=True, core=0.5, halo=6.0, halo_color=None, seed=3, weight=1.2):
    """-> pieces [(geom, hex, opacity)] and the outline centreline strokes (with per-point opacity)"""
    import brushes
    rng = np.random.default_rng(seed); pieces = []
    x0, y0, x1, y1 = G.bounds; H = max(y1 - y0, 1e-6)
    if halo > 0 and halo_color:   # darken the space around the ghost so it glows
        for k in range(5, 0, -1):
            ring = G.buffer(halo * k / 5 * 2.2).difference(G.buffer(halo * (k - 1) / 5 * 2.2))
            pieces.append((ring, halo_color, 0.1 * (1 - (k - 1) / 5)))
    # body: low alpha, lighter towards the core, feet fade away
    bands = 5
    for k in range(bands):
        g = G.buffer(-k * 0.08 * math.sqrt(G.area) / bands * 1.5)
        if g.is_empty: break
        if fade_feet:   # remove the bottom part progressively (the figure dissolves downward)
            cut = Polygon([(x0 - 10, y0 - 10), (x1 + 10, y0 - 10), (x1 + 10, y1 - H * (0.06 + 0.07 * (bands - k))), (x0 - 10, y1 - H * (0.06 + 0.07 * (bands - k)))])
            g = g.intersection(cut) if k < bands - 1 else g
        pieces.append((g, color, alpha / bands * (1 + core * k / bands) * 1.4))
    strokes = []
    for poly in pen._polys(G):
        P, _ = pen.resample(list(poly.exterior.coords), 1.0, closed=True)
        n = len(P); op = np.ones(n)
        # broken outline: random white breaks covering `breaks` of the length
        i = 0
        while i < n:
            if rng.random() < breaks * 0.12:
                L = int(rng.integers(4, 14)); op[i:i + L] = 0.0; i += L
            i += 1
        if fade_feet:
            y = P[:, 1]; op *= np.clip((y1 - y) / (H * 0.35), 0, 1)
        strokes.append({"points": P.tolist(), "widths": [weight] * n, "opacity": op.tolist()})
    for s in strokes:
        pieces += brushes.render_centreline(s, ink)
    return pieces, strokes


# ===================================================================== anomaly
def anomaly_shapes(kind, at, size, rng):
    x, y = at; s = size
    if kind == "eyes":
        return [pen.ellipse(x - s * 0.35, y, s * 0.11, s * 0.07, rotate=-12), pen.ellipse(x + s * 0.35, y + s * 0.02, s * 0.1, s * 0.06, rotate=10)], []
    if kind == "face":
        f = pen.ellipse(x, y, s * 0.42, s * 0.55, wobble=s * 0.03, seed=int(rng.integers(0, 99)))
        holes = [pen.ellipse(x - s * 0.15, y - s * 0.08, s * 0.08, s * 0.1), pen.ellipse(x + s * 0.16, y - s * 0.06, s * 0.07, s * 0.11),
                 pen.ellipse(x, y + s * 0.25, s * 0.07, s * 0.12)]
        return [f.difference(unary_union(holes))], holes
    if kind == "hand":
        palm = pen.ellipse(x, y, s * 0.22, s * 0.26)
        fingers = [pen.tube([(x + dx * s, y - s * 0.15), (x + dx * s * 1.4, y - s * 0.62)], [s * 0.08, s * 0.05])[0] for dx in (-0.16, -0.05, 0.06, 0.17)]
        return [unary_union([palm] + fingers)], []
    if kind == "silhouette":
        head = pen.ellipse(x, y - s * 0.35, s * 0.17, s * 0.2)
        body = Polygon([(x - s * 0.32, y + s * 0.6), (x - s * 0.22, y - s * 0.12), (x + s * 0.2, y - s * 0.14), (x + s * 0.34, y + s * 0.6)])
        return [unary_union([head, body])], []
    raise BadOp(f"unknown anomaly kind '{kind}'", "eyes | face | hand | silhouette")


# ===================================================================== fog
def fog_bands(region, levels, density, scale, seed, ppu=1.0):
    """quantised noise fog inside region -> [(geom, level 1..levels)]"""
    from scipy import ndimage as ndi
    x0, y0, x1, y1 = region.bounds; k = 1.0
    W, H = int(math.ceil((x1 - x0) / k)) + 2, int(math.ceil((y1 - y0) / k)) + 2
    rng = np.random.default_rng(seed)
    f = ndi.gaussian_filter(rng.standard_normal((H, W)), scale) * 0.7 + ndi.gaussian_filter(rng.standard_normal((H, W)), scale * 2.5) * 0.6
    f = (f - f.min()) / (np.ptp(f) + 1e-9)
    out = []
    import colour as C
    for lv in range(1, levels + 1):
        th = 1 - density * lv / levels
        m = f >= th
        if not m.any(): continue
        g = C.mask_to_geom(m, 1.0 / k, smooth=1.2, grow_px=0)
        g = shapely.affinity.translate(g, x0 - 1, y0 - 1).intersection(region)
        if not g.is_empty: out.append((g, lv))
    return out


# ===================================================================== effect lines
def _groups(n, size, gap, rng):
    """track indices with bundles and gaps (hand-made effect lines come in groups)"""
    tracks = []; t = 0.0
    while len(tracks) < n:
        g = int(rng.integers(size[0], size[1] + 1))
        for _ in range(g):
            if len(tracks) >= n: break
            tracks.append(t + rng.uniform(-0.25, 0.25)); t += 1
        t += rng.uniform(gap[0], gap[1])
    return np.asarray(tracks), t


def speedlines(region, angle, count, rng, length=(0.25, 0.8), groups=((3, 8), (1.5, 3.0)), weight=(0.6, 2.2), keep_out=None, margin=6.0):
    a = math.radians(angle); d = np.array([math.cos(a), math.sin(a)]); nrm = np.array([-d[1], d[0]])
    c = np.asarray(region.centroid.coords[0]); x0, y0, x1, y1 = region.bounds; R = math.hypot(x1 - x0, y1 - y0) / 2
    tracks, span = _groups(count, *groups, rng)
    offs = (tracks / max(span, 1) - 0.5) * 2 * R
    ko = keep_out.buffer(margin) if keep_out is not None else None
    lines = []
    for o in offs:
        L = rng.uniform(*length) * 2 * R; st = rng.uniform(-R, R - L * 0.3)
        p0 = c + nrm * o + d * st; p1 = p0 + d * L
        seg = LineString([tuple(p0), tuple(p1)]).intersection(region)
        if ko is not None: seg = seg.difference(ko)
        for s in (getattr(seg, "geoms", None) or [seg]):
            if s.geom_type == "LineString" and s.length > 3: lines.append((list(s.coords), rng.uniform(*weight)))
    return lines


def focuslines(center, r_inner, r_outer, count, rng, jitter=0.25, spikes=0, spike_h=0.3, groups=((2, 6), (1.0, 2.5)),
               weight=(0.5, 3.5), wedge=0.0):
    cx, cy = center; tracks, span = _groups(count, *groups, rng)
    angs = tracks / span * 2 * math.pi
    out = []
    for a in angs:
        ri = r_inner * (1 + rng.uniform(-jitter, jitter))
        if spikes: ri *= 1 - spike_h * max(0.0, math.cos(a * spikes)) ** 6
        w = rng.uniform(*weight)
        p0 = (cx + math.cos(a) * ri, cy + math.sin(a) * ri); p1 = (cx + math.cos(a) * r_outer, cy + math.sin(a) * r_outer)
        out.append(([p1, ((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2), p0], w, a))
    return out


def burst(center, r, spikes, rng, jitter=0.35):
    cx, cy = center; ri, ro = r; pts = []; prev = None
    for k in range(spikes * 2):
        a = k / (spikes * 2) * 2 * math.pi + rng.uniform(-0.12, 0.12)
        if k % 2 == 0:
            L = ro * (1 - rng.uniform(0, jitter))
            if prev is not None and abs(L - prev) < ro * 0.06: L *= 0.85        # no two adjacent spikes the same length
            prev = L
        else: L = ri * (1 + rng.uniform(-0.1, 0.1))
        pts.append((cx + math.cos(a) * L, cy + math.sin(a) * L))
    return Polygon(pts).buffer(0)
