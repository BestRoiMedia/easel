"""Colour and fill tools: close-gap flats from line art (every region in one op), fill-leftover, palette lock/snap,
auto shading from a light direction (cel / two-tone / soft), rim light, highlights, AO, gradient maps, textures,
silhouette outline. Region shapes are vector polygons, so fills stay editable and export as clean SVG paths."""
import math
import numpy as np
from scipy import ndimage as ndi
from shapely.geometry import Polygon, Point, GeometryCollection
from shapely.ops import unary_union
from core import pen, BadOp
import render as R


# ===================================================================== mask <-> polygons
def mask_to_geom(mask, ppu, smooth=0.6, grow_px=0.35):
    """bool HxW -> shapely (even-odd assembly of sub-pixel contours of a lightly smoothed mask), drawing units"""
    from skimage.measure import find_contours
    if not mask.any(): return GeometryCollection()
    ys, xs = np.nonzero(mask); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    m = np.pad(mask[y0:y1, x0:x1].astype(np.float32), 2)
    if smooth: m = ndi.gaussian_filter(m, smooth)
    polys = []
    for c in find_contours(m, 0.5):
        if len(c) < 4: continue
        pts = [((x - 2 + x0 + 0.5) / ppu, (y - 2 + y0 + 0.5) / ppu) for y, x in c]
        p = Polygon(pts).buffer(0)
        if p.area > 0.02: polys.append(p)
    g = GeometryCollection()
    for p in sorted(polys, key=lambda q: -q.area): g = g.symmetric_difference(p)
    if grow_px: g = g.buffer(grow_px / ppu, quad_segs=2)
    return g.simplify(0.25 / ppu, preserve_topology=True)


def ink_mask(st, layers, frame=None, thresh=0.4, with_alpha=False):
    names = set(layers)
    pm = R.composite(st, frame, include=lambda L: L.name in names)
    return (pm[..., 3] > thresh, pm[..., 3]) if with_alpha else pm[..., 3] > thresh


# ===================================================================== close-gap flats
def flats(st, ink, close_gap=2.0, seeds=(), default=None, min_region=4.0, outside=False, alpha=None, fill_narrow=0.0,
          grow="darkest", grow_px=0.35):
    """ink: bool mask. Returns (regions list, report). Each region: id, name, color, geom, area, centroid, bbox.
    fill_narrow (units): areas swallowed by gap closing but genuinely closed in the line art and no wider than this
    (hair tips, finger gaps, belt loops) come back as their own regions (CSP Fill narrow areas).
    grow: "darkest" = fills grow under the line up to its darkest (most opaque) ridge (watershed on the ink alpha,
    CSP Area scaling > To darkest pixel); "nearest" = up to the nearest label."""
    H, W = ink.shape; k = st.ppu
    r = close_gap * k / 2.0
    if r >= 0.5:
        yy, xx = np.mgrid[-int(r) - 1:int(r) + 2, -int(r) - 1:int(r) + 2]; disk = (xx * xx + yy * yy) <= r * r
        closed = ndi.binary_dilation(ink, disk)
    else: closed = ink
    lab, n = ndi.label(~closed)
    border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    lab0, n0 = ndi.label(~ndi.binary_dilation(ink, iterations=1))   # sub-pixel gaps at tapered tips are not gaps
    border0 = set(np.unique(np.concatenate([lab0[0], lab0[-1], lab0[:, 0], lab0[:, -1]]))) - {0}
    restored = 0
    if fill_narrow and fill_narrow > 0:
        for c in range(1, n0 + 1):
            if c in border0: continue
            m = lab0 == c
            if (lab[m] > 0).any(): continue                       # survived the closing: not swallowed
            if m.sum() < max(4, min_region * k * k * 0.25): continue
            width = 2 * float(ndi.distance_transform_edt(np.pad(m, 1)).max()) / k
            if width <= fill_narrow:
                n += 1; lab[m] = n; restored += 1
    # grow every label into the line/band pixels (fill under the ink: no halo, no leftover)
    if grow == "darkest" and alpha is not None:
        from skimage.segmentation import watershed
        full = watershed(alpha.astype(np.float32), markers=lab, connectivity=1)
    else:
        _, (iy, ix) = ndi.distance_transform_edt(lab == 0, return_indices=True)
        full = lab[iy, ix]
    OUT = -1
    if not outside:
        for b in border: full[full == b] = OUT
    areas = ndi.sum(np.ones_like(full), full, index=np.arange(1, n + 1)) if n else np.zeros(0)
    # specks below min_region (units^2): merge into the neighbour sharing the longest border (CSP "fill leftover")
    min_px = min_region * k * k; merged = 0
    for l in np.argsort(areas):
        l = int(l) + 1
        if l in border and not outside: continue
        a = areas[l - 1]
        if a == 0 or a >= min_px: continue
        m = full == l
        ring = ndi.binary_dilation(m, iterations=1) & ~m
        nb = full[ring]; nb = nb[(nb != l)]
        if len(nb) == 0: continue
        vals, cnt = np.unique(nb, return_counts=True)
        pref = [(c, v) for v, c in zip(vals, cnt) if v != OUT] or [(c, v) for v, c in zip(vals, cnt)]
        tgt = max(pref)[1]; full[m] = tgt; merged += 1
        if tgt > 0: areas[tgt - 1] += a
        areas[l - 1] = 0
    labels = [l for l in range(1, n + 1) if areas[l - 1] > 0 and (outside or l not in border)]
    cents = ndi.center_of_mass(np.ones_like(full), full, labels) if labels else []
    order = sorted(range(len(labels)), key=lambda i: (round(cents[i][0] / (8 * k)), cents[i][1]))
    regions = []; idmap = {}
    for j, i in enumerate(order):
        l = labels[i]; m = full == l
        g = mask_to_geom(m, k, grow_px=grow_px)
        ys, xs = np.nonzero(m)
        reg = {"id": f"r{j}", "label": int(l), "name": None, "color": default, "geom": g,
               "area": round(float(m.sum()) / (k * k), 1),
               "centroid": [round(float(xs.mean() + 0.5) / k, 1), round(float(ys.mean() + 0.5) / k, 1)],
               "bbox": [round(float(xs.min()) / k, 1), round(float(ys.min()) / k, 1), round(float(xs.max() + 1) / k, 1), round(float(ys.max() + 1) / k, 1)]}
        # leak: without gap closing this region would have run into the outside
        core = (lab == l)
        reg["gap_closed"] = bool(np.isin(np.unique(lab0[core & (lab0 > 0)]), list(border0)).any()) if not outside else False
        if reg["gap_closed"]:
            band = closed & ~ink
            near_r = ndi.binary_dilation(core, iterations=int(r) + 2)
            out_core = np.isin(lab, list(border))
            near_o = ndi.binary_dilation(out_core, iterations=int(r) + 2)
            gp = band & near_r & near_o
            if gp.any():
                gl, gn = ndi.label(gp)
                big = 1 + int(np.argmax(ndi.sum(gp, gl, index=np.arange(1, gn + 1))))
                cy, cx = ndi.center_of_mass(gl == big)
                reg["gap_at"] = [round(float(cx + 0.5) / k, 1), round(float(cy + 0.5) / k, 1)]
        regions.append(reg); idmap[l] = reg
    unseeded_hits = []
    for s in seeds or []:
        x, y = float(s[0]), float(s[1]); px, py = int(x * k), int(y * k)
        if not (0 <= px < W and 0 <= py < H): raise BadOp(f"seed {s} is off the canvas")
        l = int(full[py, px])
        if l not in idmap:
            unseeded_hits.append(s); hint = leak_hint(ink, lab, border, px, py, r, k)
            st.problem("SEED_OUTSIDE", f"({x}, {y})", "seed point lands outside every closed region (the shape leaks)"
                       + (f"; it closes at close_gap {hint['closes_at']}, gap near {hint['gap_at']}" if hint else ""),
                       "close the line there (extend/snap_ends the stroke, or overlap the loop) or raise close_gap", "FAIL",
                       at=hint["gap_at"] if hint else [x, y]); continue
        c = s[2] if len(s) > 2 else default
        if c in ("none", "hole", None) and len(s) > 2: idmap[l]["hole"] = True; c = None   # deliberately transparent
        idmap[l]["color"] = c
        if len(s) > 3: idmap[l]["name"] = s[3]
    rep = {"regions": len(regions), "specks_merged": merged, "gaps_closed": sum(r["gap_closed"] for r in regions),
           "close_gap": close_gap, "narrow_restored": restored, "grow": grow}
    return regions, rep, full


def flats_vector(st, lines, close_gap=2.0, seeds=(), default=None, min_region=4.0, half_width=1.2):
    """CSP 'Fill up to vector path': regions are the faces of the planar arrangement of the line art CENTRELINES
    (exact, resolution-free, no raster leakage). Open ends are extended by close_gap along their tangent so small gaps
    close; dangles are ignored. Faces grow by half the line width so fills tuck under the ink."""
    from shapely.geometry import LineString
    from shapely.ops import polygonize, unary_union as uu
    segs = []
    for P in lines:
        P = np.asarray(P, float)
        if len(P) < 2: continue
        closed = np.hypot(*(P[0] - P[-1])) < 1e-6
        if not closed and close_gap > 0:
            d0 = P[0] - P[min(2, len(P) - 1)]; d1 = P[-1] - P[max(-3, -len(P))]
            d0 = d0 / (np.hypot(*d0) or 1); d1 = d1 / (np.hypot(*d1) or 1)
            P = np.vstack([P[0] + d0 * close_gap, P, P[-1] + d1 * close_gap])
        segs.append(LineString(P))
    faces = [f for f in polygonize(uu(segs)) if f.area >= min_region]
    regions = []
    for j, f in enumerate(sorted(faces, key=lambda q: (round(q.centroid.y / 8), q.centroid.x))):
        g = f.buffer(half_width, quad_segs=4).difference(uu([x for x in faces if x is not f and x.within(f)]) if any(x.within(f) for x in faces if x is not f) else GeometryCollection())
        c = f.representative_point(); b = f.bounds
        regions.append({"id": f"r{j}", "label": j + 1, "name": None, "color": default, "geom": g, "face": f,
                        "area": round(f.area, 1), "centroid": [round(c.x, 1), round(c.y, 1)],
                        "bbox": [round(v, 1) for v in b], "gap_closed": False})
    for s in seeds or []:
        p = Point(float(s[0]), float(s[1])); hit = [r for r in regions if r["face"].contains(p)]
        if not hit:
            st.problem("SEED_OUTSIDE", f"({s[0]}, {s[1]})", "seed point lands outside every closed centreline face",
                       "close the line there or raise close_gap", "FAIL", at=[s[0], s[1]]); continue
        r = min(hit, key=lambda q: q["face"].area)        # innermost face
        c = s[2] if len(s) > 2 else default
        if c in ("none", "hole", None) and len(s) > 2: r["hole"] = True; c = None
        r["color"] = c
        if len(s) > 3: r["name"] = s[3]
    return regions, {"regions": len(regions), "boundary": "centreline", "close_gap": close_gap}


def enclose(regions, polygon, color):
    """CSP Enclose and fill: every closed region mostly inside the lasso polygon (and not already coloured) gets color"""
    poly = Polygon(polygon).buffer(0); hit = []
    for r in regions:
        if r.get("color") or r.get("hole"): continue
        g = r.get("face", r["geom"])
        if g.area > 0 and g.intersection(poly).area >= 0.5 * g.area: r["color"] = color; hit.append(r["id"])
    return hit


def leak_hint(ink, lab, border, px, py, r, k):
    """a seed leaked: find the smallest larger close_gap that encloses it and where the newly blocked gap is"""
    for f in (1.5, 2, 3, 4, 6):
        rr = max(1.0, r * f)
        yy, xx = np.mgrid[-int(rr) - 1:int(rr) + 2, -int(rr) - 1:int(rr) + 2]; disk = (xx * xx + yy * yy) <= rr * rr
        cl = ndi.binary_dilation(ink, disk); lb, _ = ndi.label(~cl)
        bd = set(np.unique(np.concatenate([lb[0], lb[-1], lb[:, 0], lb[:, -1]]))) - {0}
        l = lb[py, px]
        if l and l not in bd:
            reg = ndi.binary_dilation(lb == l, iterations=int(rr) + 2)
            out = ndi.binary_dilation(np.isin(lb, list(bd)), iterations=int(rr) + 2)
            gp = reg & out & cl & ~ink
            if not gp.any(): return {"closes_at": round(2 * rr / k, 1), "gap_at": None}
            gl, gn = ndi.label(gp); sz = ndi.sum(gp, gl, index=np.arange(1, gn + 1))
            # the gap is the SMALLEST blocked passage (big blobs are just line sides)
            i = 1 + int(np.argmin(sz)); cy, cx = ndi.center_of_mass(gl == i)
            return {"closes_at": round(2 * rr / k, 1), "gap_at": [round(float(cx + 0.5) / k, 1), round(float(cy + 0.5) / k, 1)]}
    return None


def leftover(st, regions, ink, full):
    """fill-leftover check: unfilled regions + pixels inside the drawing covered by neither fill nor ink"""
    out = []
    for r in regions:
        if not r.get("color") and not r.get("hole"):
            out.append({"region": r["id"], "at": r["centroid"], "area": r["area"]})
    return out


# ===================================================================== regions as objects (phase 18): ids, shared boundaries, audit, repair
# All numbers below are estimated, tuned on Kai, Vesna and a Mira-style test figure at ppu 2; none is a measured standard.
SLIVER_WIDTH = 2.5        # estimated: units; a visible fragment thinner than this reads as a mistake, not as a form (about one inner line weight)
FORM_WIDTH = 7.5          # estimated: units; only forms at least this wide (3 sliver widths) can leave a sliver, so straps and lashes are never slivers
SLIVER_AREA = 1.0         # estimated: sq units; smaller specks vanish at target size
SHADE_AREA = 1.5          # estimated: sq units
SHADE_HIDDEN = .85        # estimated: a shadow this much under nearer forms cannot be seen, so it is not a visible defect
SHADE_OFF = .4            # estimated: share of a shade piece off its owner above which it no longer rides on that form
ISLAND_SHARE = .08        # estimated: an island is under 8% of its item's main shade piece
ISLAND_GAP = 4.0          # estimated: units clear of every other shade piece of the item
PINHOLE_WIDTH = 3.0       # estimated: units; an enclosed gap wider than this is negative space (between fingers, arm and torso), not an uncovered pixel
PINHOLE_AREA = .6         # estimated: sq units (the same bar check.py uses for FILL_LEFTOVER specks)
SLIVER_CONTRAST = .1      # estimated: largest channel difference (0..1) below which a strip reads as the surface beside it (hair on hair, skin on skin shadow)
SEAM_ALPHA = .96          # estimated: fill alpha below this on an interior boundary lets the backdrop through
GROW_TRAP = .4            # estimated: units each region grows under its neighbour (and under the line), about one pixel per side at ppu 2; covers contour smoothing of 0.3 px
LEAK_SHARE = .1           # estimated: share of a region outside its declared `within` form that counts as a leak
BACKDROP = ("bg", "background", "sky", "backdrop", "paper")


def _slug(s):
    import re
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(s)).strip("_")


def reference_mask(st, layers):
    """alpha of layers used only as boundaries (CSP 'refer to other layers'): hidden and guide layers count, nothing is exported"""
    a = np.zeros((st.H, st.W), np.float32)
    for n in layers or ():
        L = st.layer(n); buf = R.layer_buffer(st, L)
        if L.mask is not None: buf = buf * L.mask[..., None]
        a = np.maximum(a, buf[..., 3])
    return a


def line_half_width(st, lineart, frame=None):
    """how far a fill may grow under these lines: a low percentile of the half width along their ridges, less 0.2 units so it never shows past the far edge of the stroke"""
    ink = ink_mask(st, list(lineart), frame)
    if not ink.any(): return None
    d = ndi.distance_transform_edt(ink); ridge = (d == ndi.maximum_filter(d, 3)) & ink
    return max(.2, float(np.percentile(d[ridge], 15)) / st.ppu - .2)   # the thin end of the range: strokes swell and thin along their length


def norm_seeds(st, seeds):
    """seeds as dicts. [x, y, colour, name] still works; {"item": ID} seeds on a form's own interior, so it follows that form through an edit"""
    import gestures as GS
    out = []
    for i, s in enumerate(seeds or []):
        if isinstance(s, (list, tuple)):
            d = {"at": [s[0], s[1]]}
            if len(s) > 2: d["color"] = s[2]
            if len(s) > 3 and s[3] is not None: d["name"] = s[3]
            s = d
        d = dict(s)
        if "item" in d:
            _, it = st.find_item(d["item"])
            g = it.get("full") if it.get("full") is not None else it.get("geom")
            if g is None or g.is_empty: raise BadOp(f"seed item '{d['item']}' has no area", "seed on a shape or a region")
            p = g.representative_point(); d["xy"] = (p.x, p.y); d.setdefault("name", d["item"])
        elif "at" in d: d["xy"] = tuple(map(float, GS.pt(d["at"], st)))
        else: raise BadOp(f"seed {s} has no position", '{"at": [x, y] | "@anchor"} or {"item": ID}')
        d["hole"] = bool(d.get("hole")) or d.get("color") in ("none", "hole")
        d["index"] = i
        if d["hole"]: d["color"] = None
        out.append(d)
    return out


def _gap_labels(ink, close_gap, k):
    r = close_gap * k / 2.0
    if r >= .5:
        yy, xx = np.mgrid[-int(r) - 1:int(r) + 2, -int(r) - 1:int(r) + 2]
        closed = ndi.binary_dilation(ink, (xx * xx + yy * yy) <= r * r)
    else: closed = ink
    lab, _ = ndi.label(~closed)
    return lab, set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}, r


def _split_leak(ink, M, points, close_gap, auto_gap, k):
    """A leak joins two things that were meant to be apart. Widen the line closing inside this one region until the points separate;
    returns (bridge pixels to add to the line art, gap width, where) or None. Only the bridge is added, so the rest of the drawing is untouched."""
    r0 = close_gap * k / 2.0
    for rr in np.arange(max(1.0, r0 + 1), auto_gap * k / 2.0 + .01, 1.0):
        gap = 2 * rr / k
        yy, xx = np.mgrid[-int(rr) - 1:int(rr) + 2, -int(rr) - 1:int(rr) + 2]
        dil = ndi.binary_dilation(ink, (xx * xx + yy * yy) <= rr * rr)
        lb, _ = ndi.label(M & ~dil)
        ids = []
        for x, y in points:
            px, py = int(x * k), int(y * k); l = int(lb[py, px])
            if not l:   # the widened line ran over the point; take the nearest part still open
                y0, x0 = max(0, py - int(rr) - 2), max(0, px - int(rr) - 2)
                win = lb[y0:py + int(rr) + 3, x0:px + int(rr) + 3]
                l = int(win[win > 0][0]) if (win > 0).any() else 0
            ids.append(l)
        if 0 in ids or len(set(ids)) < len(ids): continue
        it = int(rr) + 2
        near = [ndi.binary_dilation(lb == l, iterations=it) for l in ids]
        bridge = np.zeros_like(M)
        for i in range(len(near)):
            for j in range(i + 1, len(near)): bridge |= near[i] & near[j] & dil & ~ink & M
        if not bridge.any(): continue
        ys, xs = np.nonzero(bridge)
        return bridge, round(gap, 1), [round(float(xs.mean() + .5) / k, 1), round(float(ys.mean() + .5) / k, 1)]
    return None


def stable_ids(regs, placed, prior, grid=8.0):
    """id = the seed's id or name, so a region keeps its id however the regions around it are numbered. An unseeded region takes the id of
    the region it overlaps in `prior` (IoU above 0.5), else a coarse position id, which is the only kind a large edit can change."""
    used = set(); pr = [p for p in prior or [] if p.get("geom") is not None and not p["geom"].is_empty]
    def claim(r, want):
        i, n = want, 2
        while i in used: i = f"{want}_{n}"; n += 1
        used.add(i); r["id"] = i
    for r in regs:
        ss = placed.get(id(r))
        if ss and (ss[0].get("id") or ss[0].get("name")): claim(r, _slug(ss[0].get("id") or ss[0]["name"])); r["id_kind"] = "semantic"
    for r in sorted((r for r in regs if "id_kind" not in r), key=lambda q: -q["area"]):
        g = r.get("face", r["geom"]); best, bv = None, .5
        for p in pr:
            if p["id"] in used or not g.intersects(p["geom"]): continue
            v = g.intersection(p["geom"]).area / max(g.union(p["geom"]).area, 1e-6)
            if v > bv: best, bv = p, v
        if best is not None: claim(r, best["id"]); r["id_kind"] = "matched"
        else: claim(r, f"rgn_{int(r['centroid'][0] // grid)}_{int(r['centroid'][1] // grid)}"); r["id_kind"] = "positional"


def fill_regions(st, lineart, seeds=(), reference=(), boundary="auto", close_gap=2.5, auto_gap=8.0, default=None, min_region=4.0, half_width=1.2,
                 trap=GROW_TRAP, fill_narrow=0.0, grow="darkest", outside=False, frame=None, prior=None, color_from=None):
    """flats as objects. boundary: "centreline" (exact faces of the line art and reference paths), "raster" (close-gap on ink and reference alpha),
    "auto" (centreline first, raster when a seed cannot be placed there). -> (regions, report). Each region carries id, id_kind and seeds;
    the report carries `boundaries`, the shared edges between regions."""
    import ops as OPS
    sd = norm_seeds(st, seeds); k = st.ppu
    rep = None
    for attempt_vector in ([True, False] if boundary == "auto" else [boundary == "centreline"]):
        if attempt_vector:
            regs, rep = flats_vector(st, OPS._other_lines(st, list(lineart) + list(reference or ()), None), close_gap, (), default, min_region, half_width)
            where = {}
            for s in sd:
                hit = [r for r in regs if r["face"].contains(Point(*s["xy"]))]
                if hit: where.setdefault(id(min(hit, key=lambda q: q["face"].area)), []).append(s)
                else: where.setdefault(None, []).append(s)
            conflicts = [ss for key, ss in where.items() if key is not None and len({(x.get("color"), x.get("name")) for x in ss}) > 1]
            if boundary == "auto" and (None in where or conflicts): continue   # raster closes what the centrelines cannot
            placed = {key: ss for key, ss in where.items() if key is not None}
            for s in where.get(None, []):
                st.problem("SEED_OUTSIDE", f"({s['xy'][0]:.1f}, {s['xy'][1]:.1f})", "seed is outside every closed centreline face", "close the line there, raise close_gap or use boundary raster", "FAIL", at=list(s["xy"]))
            rep["boundary"] = "centreline"; rep["fallback"] = False; ink = None
            for ss in conflicts:
                st.problem("FILL_LEAK", ss[0].get("name") or str(ss[0]["xy"]), "seeds meant for different regions share one face: the line art between them is open",
                           "close the line or use boundary raster, which can bridge the gap", "FAIL", at=list(ss[0]["xy"]))
            rep["leaks_closed"] = []
            break
        ink, alpha = ink_mask(st, list(lineart), frame, with_alpha=True) if lineart else (np.zeros((st.H, st.W), bool), np.zeros((st.H, st.W), np.float32))
        ref = reference_mask(st, reference)
        ink = ink | (ref > .4); alpha = np.maximum(alpha, ref)
        closed_leaks = []
        for _ in range(6):
            regs, rep, full = flats(st, ink, close_gap, (), default, min_region, outside, alpha, fill_narrow, grow, grow_px=trap * k)
            idmap = {r["label"]: r for r in regs}; where = {}; placed = {}; outside_seeds = []
            for s in sd:
                px, py = int(s["xy"][0] * k), int(s["xy"][1] * k)
                if not (0 <= px < st.W and 0 <= py < st.H): raise BadOp(f"seed {s['xy']} is off the canvas")
                l = int(full[py, px])
                if l in idmap: placed.setdefault(id(idmap[l]), []).append(s); where.setdefault(l, []).append(s)
                else: outside_seeds.append(s)
            target = None
            for l, ss in where.items():
                if len({(x.get("color"), x.get("name"), x["hole"]) for x in ss}) > 1: target = (l, [x["xy"] for x in ss]); break
                w = ss[0].get("within")
                if w is not None:
                    g = OPS.region_of(st, w); m = full == l; yy, xx = np.nonzero(m)
                    limit = mask_inside(g.buffer(1.0), m.shape, k)
                    out = m & ~limit
                    if out.sum() > LEAK_SHARE * m.sum():
                        ol, on = ndi.label(out); big = 1 + int(np.argmax(ndi.sum(out, ol, index=np.arange(1, on + 1))))
                        cy, cx = ndi.center_of_mass(ol == big); idmap[l]["leak_at"] = [round((cx + .5) / k, 1), round((cy + .5) / k, 1)]
                        target = (l, [ss[0]["xy"], (float((cx + .5) / k), float((cy + .5) / k))]); break
            if target is None: break
            cut = _split_leak(ink, full == target[0], target[1], close_gap, auto_gap, k)
            if cut is None:
                r = idmap[target[0]]; r["leak"] = True
                st.problem("FILL_LEAK", r.get("name") or r["id"], f"region at {r['centroid']} joins areas meant to stay apart; no gap up to {auto_gap} units separates them",
                           "close the line art here, or give a seed its own closed shape", "FAIL", at=r.get("leak_at", r["centroid"]))
                break
            bridge, gap, at = cut
            ink = ink | bridge; alpha = np.maximum(alpha, bridge.astype(np.float32)); closed_leaks.append({"at": at, "gap": gap})
            st.problem("FILL_LEAK_CLOSED", f"at {at}", f"an open gap of about {gap} units let two regions join; it was closed for the fill only", "close the line in the ink too if the gap shows at full size", "WARN", at=at)
        else:
            st.problem("FILL_LEAK", "fill_regions", "more than six leaks in one fill; stopped closing", "fix the line art", "FAIL")
        lab, border, r_px = _gap_labels(ink, close_gap, k)
        for s in outside_seeds:
            hint = leak_hint(ink, lab, border, int(s["xy"][0] * k), int(s["xy"][1] * k), r_px, k)
            st.problem("SEED_OUTSIDE", f"({s['xy'][0]:.1f}, {s['xy'][1]:.1f})", "seed lands outside every closed region (the shape leaks to the canvas)"
                       + (f"; it closes at close_gap {hint['closes_at']}, gap near {hint['gap_at']}" if hint else ""), "close the line there or raise close_gap", "FAIL",
                       at=hint["gap_at"] if hint and hint["gap_at"] else list(s["xy"]))
        rep["boundary"] = "raster"; rep["fallback"] = boundary == "auto"; rep["leaks_closed"] = closed_leaks
        rep["_full"] = full
        break
    for r in regs:
        ss = placed.get(id(r))
        if not ss: continue
        s = ss[0]; r["seeds"] = [x["index"] for x in ss]
        if s["hole"]: r["hole"] = True; r["color"] = None
        elif "color" in s: r["color"] = s["color"]
        if s.get("name") is not None: r["name"] = s["name"]
    if color_from:   # colours picked from a reference layer, sampled at each unseeded region's interior
        buf = R.layer_buffer(st, st.layer(color_from)); y_max, x_max = buf.shape[0] - 1, buf.shape[1] - 1
        for r in regs:
            if r.get("color") or r.get("hole"): continue
            p = r.get("face", r["geom"]).representative_point(); px = buf[min(y_max, int(p.y * k)), min(x_max, int(p.x * k))]
            if px[3] > .5: r["color"] = "#%02x%02x%02x" % tuple(int(np.clip(v / px[3], 0, 1) * 255 + .5) for v in px[:3])
    if rep.get("boundary") == "centreline":   # a region tucks under the line on the outside, but crosses into a neighbour only by the trap: a thinner line than half_width then shows no fringe of the neighbour
        for r in regs:
            others = [q["face"] for q in regs if q is not r]
            if others: r["geom"] = r["geom"].difference(unary_union(others).buffer(-trap, quad_segs=2))
    stable_ids(regs, placed, prior)
    rep["boundaries"] = shared_boundaries(regs, rep.get("_full"), k)
    return regs, rep


def mask_inside(g, shape, k):
    """geometry -> bool mask at raster size (no anti-aliasing)"""
    from PIL import Image as _I, ImageDraw as _D
    import core
    H, W = shape; im = _I.new("L", (W, H), 0); dr = _D.Draw(im)
    for p in core.pen._polys(g):
        dr.polygon([(x * k, y * k) for x, y in p.exterior.coords], fill=255)
        for rg in p.interiors: dr.polygon([(x * k, y * k) for x, y in rg.coords], fill=0)
    return np.asarray(im) > 127


def shared_boundaries(regs, full, k):
    """the edges regions have in common. Centreline regions get the exact arc; raster regions get a length and a place."""
    out = []
    if full is None:   # vector faces
        from shapely.strtree import STRtree
        from shapely.ops import linemerge
        faces = [r["face"] for r in regs]
        if not faces: return out
        tree = STRtree(faces)
        for i, r in enumerate(regs):
            for j in tree.query(faces[i].buffer(1e-6)):
                j = int(j)
                if j <= i: continue
                c = faces[i].boundary.intersection(faces[j].boundary)
                if c.is_empty or c.length < .5: continue
                ln = linemerge(c) if c.geom_type == "MultiLineString" else c
                arcs = [g for g in getattr(ln, "geoms", [ln]) if g.geom_type == "LineString" and g.length >= .5]
                out.append({"a": r["id"], "b": regs[j]["id"], "length": round(c.length, 1), "kind": "exact",
                            "arcs": [[[round(x, 3), round(y, 3)] for x, y in g.coords] for g in arcs]})
        return out
    by = {r["label"]: r for r in regs}
    def scan(a, b):
        d = (a != b) & (a > 0) & (b > 0)
        return np.stack([a[d], b[d]], 1) if d.any() else np.zeros((0, 2), int)
    pairs = np.concatenate([scan(full[:, :-1], full[:, 1:]), scan(full[:-1], full[1:])])
    if not len(pairs): return out
    pairs.sort(axis=1)
    vals, cnt = np.unique(pairs, axis=0, return_counts=True)
    for (a, b), n in zip(vals, cnt):
        if int(a) in by and int(b) in by: out.append({"a": by[int(a)]["id"], "b": by[int(b)]["id"], "length": round(float(n) / k, 1), "kind": "raster"})
    return out


def clip_stack(base, clips):
    """Correct antialiased clipping: the stack is painted on the base as if the base were opaque, then the base's coverage is applied once.
    Layer clipping (buffer * base alpha, painted over the base) spends the coverage twice, so a half-covered edge pixel comes out 75% covered
    and the base colour rings the silhouette. clips: [(premultiplied HxWx4, blend, opacity)], bottom to top. -> premultiplied HxWx4"""
    a = base[..., 3:4]
    g = np.concatenate([np.where(a > 1e-6, base[..., :3] / np.maximum(a, 1e-6), 0), np.ones_like(a)], -1)
    for buf, blend, opacity in clips: g = R.blend_over(g, buf, blend, opacity)
    return np.concatenate([g[..., :3] * a, a], -1)


def overlap_order(st, a, b):
    """which of two items is painted on top, and how much they overlap"""
    import scene as SC
    idx = SC._index(st); out = {"a": a, "b": b}
    for x in (a, b):
        if x not in idx: raise BadOp(f"no item '{x}'", "ids are listed by `easel.py layers DOC`")
    (La, ia, za), (Lb, ib, zb) = idx[a][0], idx[b][0]
    ga, gb = ia.get("full", ia.get("geom")) if ia.get("full") is not None else ia.get("geom"), ib.get("full") if ib.get("full") is not None else ib.get("geom")
    if ga is None: ga = SC.item_geom(ia)
    if gb is None: gb = SC.item_geom(ib)
    out.update(z_a=list(za), z_b=list(zb), top=a if za > zb else b, overlap=round(ga.intersection(gb).area, 1) if ga is not None and gb is not None else 0, same_layer=La is Lb)
    return out


def revisible(L):
    """regions built from forms: visible parts recomputed from the complete forms in painter's order (the same recipe as forms_to_flats)"""
    from core import raw_items
    items = list(raw_items(L))
    for i, it in enumerate(items):
        if it.get("full") is None: continue
        later = [x["full"] for x in items[i + 1:] if x.get("full") is not None]
        vis = it["full"].difference(unary_union(later)) if later else it["full"]
        vis = vis.buffer(.15).buffer(-.15) if not vis.is_empty else vis
        g = vis.buffer(.35).intersection(it["full"].buffer(.35)) if not vis.is_empty else vis
        new = dict(it); new.pop("_mark", None); new["geom"] = g; new["area"] = round(vis.area, 1)
        new["pieces"] = [(g, c, o) for _, c, o in it["pieces"][:1]] if it.get("pieces") else []
        list.__setitem__(L.items, i, new)
    L.touch()


# ---- what is painted where
def _role(st, iid):
    links = st.links.get(iid, [])
    return links[0]["role"] if links else None


FEATURE_WORDS = ("eye", "iris", "pupil", "lash", "brow", "lip", "mouth", "tooth", "teeth", "spark", "pendant", "ring", "glint", "nail")   # estimated list: small forms whose thin visible parts are drawn on purpose


def _rgb(st, name):
    try: c = st.color(name)
    except Exception: return None
    return tuple(int(c[i:i + 2], 16) / 255.0 for i in (1, 3, 5)) if isinstance(c, str) and c.startswith("#") and len(c) == 7 else None


def _family(name):
    """colour name without its tone: hair_dk, hair.deep and hair are one family, as are skin, skin_shade and skinlight"""
    import re
    m = re.match(r"[a-z]+", str(name).lower())
    return m.group(0).replace("shade", "").replace("shadow", "").replace("light", "").replace("deep", "") if m else None


def contrast(st, a, b):
    """how different two fill colours look: 0 means the eye cannot tell them apart"""
    x, y = _rgb(st, a), _rgb(st, b)
    if x is None or y is None: return 1.0
    return max(abs(p - q) for p, q in zip(x, y))


def surfaces(st, frame=None, backdrop=BACKDROP):
    """every opaque painted surface bottom to top, excluding ink, shading, clipped overlays and the backdrop"""
    import scene as SC
    from core import raw_items
    out = []; cw = st.w * st.h
    for zl, L in enumerate(st.layers):
        if not R.visible_on(L, frame) or not L.export or L.kind not in ("fill", "vector") or L.clip or L.blend != "normal" or L.opacity < .9: continue
        if L.name.lower().startswith(backdrop): continue
        for zi, it in enumerate(raw_items(L)):
            if it.get("kind") not in ("region", "shape") or not it.get("pieces") or it.get("hole"): continue
            if _role(st, it["id"]) in SC.SHADE_ROLES or _role(st, it["id"]) in ("highlight", "detail", "line", "trim"): continue
            ps = [g for g, _, o in it["pieces"] if g is not None and not g.is_empty and o >= .9]
            if not ps: continue
            g = unary_union(ps); b = g.bounds
            if (b[2] - b[0]) * (b[3] - b[1]) > .85 * cw: continue
            color = it.get("color") or it["spec"].get("fill") or ""
            out.append({"z": (zl, zi), "layer": L, "item": it, "id": it["id"], "geom": g, "color": color,
                        "full": it.get("full") if it.get("full") is not None else g,
                        "skin": str(color).startswith("skin") and "line" not in str(color),
                        "feature": any(w in (it["id"] + " " + str(color)).lower() for w in FEATURE_WORDS)})
    return out


def _burn(arr, g, v, k):
    """paint geometry into an integer array, touching only its bounding box (even-odd: holes stay out)"""
    from PIL import Image as _I, ImageDraw as _D
    import core
    H, W = arr.shape; b = g.bounds
    x0, y0, x1, y1 = max(0, int(b[0] * k) - 1), max(0, int(b[1] * k) - 1), min(W, int(b[2] * k) + 2), min(H, int(b[3] * k) + 2)
    if x1 <= x0 or y1 <= y0: return
    im = _I.new("L", (x1 - x0, y1 - y0), 0); dr = _D.Draw(im)
    for p in core.pen._polys(g):
        dr.polygon([((x * k) - x0, (y * k) - y0) for x, y in p.exterior.coords], fill=255)
        for rg in p.interiors: dr.polygon([((x * k) - x0, (y * k) - y0) for x, y in rg.coords], fill=0)
    m = np.asarray(im) > 127
    arr[y0:y1, x0:x1][m] = v


def owner_map(st, surfs):
    """HxW array: index in surfs of the surface painted on top at each pixel, -1 where none is. Drawn by resvg with antialiasing off, each surface a flat
    colour holding its index, so it agrees with what the page actually paints (a polygon filler also claims the edge pixels it merely touches)."""
    import os, tempfile
    from PIL import Image as _I
    import core
    own = np.full((st.H, st.W), -1, np.int32)
    if not surfs: return own
    body = []
    for i, s in enumerate(surfs):
        d = core.pen.path_d(s["geom"], simplify=0.0)
        if d: body.append(f'<path d="{d}" fill="#{(i + 1) & 0xffffff:06x}" shape-rendering="crispEdges"/>')
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {st.w:g} {st.h:g}" width="{st.w:g}" height="{st.h:g}">' + "".join(body) + "</svg>"
    with tempfile.TemporaryDirectory() as td:
        a, b = os.path.join(td, "o.svg"), os.path.join(td, "o.png")
        open(a, "w").write(svg)
        r = __import__("subprocess").run([R.RESVG, "--zoom", f"{st.ppu:g}", a, b], capture_output=True, text=True)
        if r.returncode != 0: raise RuntimeError("resvg failed: " + r.stderr.strip()[:300])
        px = np.asarray(_I.open(b).convert("RGBA"), np.int32)
    H, W = min(px.shape[0], st.H), min(px.shape[1], st.W)
    v = (px[:H, :W, 0] << 16) + (px[:H, :W, 1] << 8) + px[:H, :W, 2]
    own[:H, :W] = np.where(px[:H, :W, 3] > 127, v - 1, -1)
    return own


def ink_alpha(st, frame=None):
    from core import raw_items
    its = [it for L in st.layers if R.visible_on(L, frame) and L.export and L.kind == "vector" for it in raw_items(L) if it.get("kind") in ("stroke", "outline") and it.get("pieces")]
    if not its: return np.zeros((st.H, st.W), np.float32)
    return R.svg_to_premult(R.items_svg(st, its), st.W, st.H, st.ppu)[..., 3]


def figure_mask(own, ink): return (own >= 0) | (ink > .5)


def outline_mask(own, ink):
    """the figure's silhouette: interior gaps closed, so repairing an interior gap does not count as moving the outline"""
    return ndi.binary_fill_holes(ndi.binary_closing(figure_mask(own, ink), iterations=2))


def _xy(ys, xs, k, ox=0, oy=0): return [round(float(xs.mean() + .5 + ox) / k, 1), round(float(ys.mean() + .5 + oy) / k, 1)]


def find_slivers(st, surfs, own, ink, width=SLIVER_WIDTH, area=SLIVER_AREA):
    """A sliver is a visible fragment thin relative to the form it belongs to: skin peeking past a garment edge, a garment's strip beside an arm.
    Width comes from the visible pixels, so thin forms (straps, lashes) never count: only wide forms can leave one."""
    k = st.ppu; out = []; thin = width * k; ma = area * k * k
    for i, s in enumerate(surfs):
        if s["feature"] or s["full"].buffer(-FORM_WIDTH / 2.0, quad_segs=2).is_empty: continue   # thin by design
        b = s["geom"].bounds; x0, y0 = max(0, int(b[0] * k) - 2), max(0, int(b[1] * k) - 2); x1, y1 = min(st.W, int(b[2] * k) + 3), min(st.H, int(b[3] * k) + 3)
        hidden = ink[y0:y1, x0:x1] > .5
        m = (own[y0:y1, x0:x1] == i) & ~hidden         # only what the eye gets: a strip the line covers is not a mistake
        if not m.any(): continue
        lab, n = ndi.label(m, structure=np.ones((3, 3)))
        dist = ndi.distance_transform_edt(m)
        widths = ndi.maximum(dist, lab, index=np.arange(1, n + 1)) * 2
        sizes = ndi.sum(m, lab, index=np.arange(1, n + 1))
        main = np.argmax(sizes)
        for c in range(n):
            if widths[c] >= thin or sizes[c] < ma: continue
            comp = lab == c + 1
            ys, xs = np.nonzero(comp)
            ring = ndi.binary_dilation(comp, iterations=1) & ~comp
            nbr = own[y0:y1, x0:x1][ring]; nbr = nbr[(nbr != i) & (nbr >= 0)]
            top = None
            if len(nbr):
                cnt = np.bincount(nbr)   # the surface painted over this one wins: that is what the strip is peeking out from behind
                over = [v for v in np.nonzero(cnt)[0] if surfs[int(v)]["z"] > s["z"]]
                top = int(over[int(np.argmax([cnt[v] for v in over]))]) if over else int(cnt.argmax())
            if top is not None and (_family(s["color"]) == _family(surfs[top]["color"]) or contrast(st, s["color"], surfs[top]["color"]) < SLIVER_CONTRAST): continue   # hair on hair, skin on skin shadow: not visible as a mistake
            out.append({"surface": i, "id": s["id"], "layer": s["layer"].name, "skin": s["skin"], "area": round(float(sizes[c]) / (k * k), 1), "width": round(float(widths[c]) / k, 2),
                        "at": _xy(ys, xs, k, x0, y0), "neighbour": top, "neighbour_id": surfs[top]["id"] if top is not None else None, "is_main": bool(c == main),
                        "_box": (x0, y0, x1, y1), "_mask": comp})
    return out


def _shade_items(st, frame=None):
    import scene as SC
    from core import raw_items
    for zl, L in enumerate(st.layers):
        if not R.visible_on(L, frame) or not L.export: continue
        for zi, it in enumerate(raw_items(L)):
            if not it.get("pieces") or it.get("kind") in ("stroke", "guide"): continue
            role = _role(st, it["id"])
            if role in SC.SHADE_ROLES or (L.kind == "shading" and it.get("kind") in ("shade", "shape")) or (it.get("kind") == "shade"):
                ps = [g for g, _, o in it["pieces"] if g is not None and not g.is_empty and o >= .25]
                if ps: yield L, it, unary_union(ps), (zl, zi)


def _owner_geom(st, it):
    import scene as SC
    oo = SC.owner_of(st, it["id"])
    if not oo: return None
    g = None
    if oo.get("item"):
        try: g = SC.item_geom(st.find_item(oo["item"])[1])
        except BadOp: g = None
    elif oo.get("entity") and oo["entity"] in st.entities:
        g = SC.geometry_of(st, oo["entity"], role=SC.BASE_ROLES, deep=False) or SC.geometry_of(st, oo["entity"], role=SC.BASE_ROLES)
    return g if g is not None and not g.is_empty else None


def find_detached_shading(st, surfs, own, frame=None):
    """Shadow that no longer rides on its form. off_surface: a shade with a declared owner lying mostly off that owner. island: a small piece broken
    away from its item's main shadow and floating inside a surface, touching no contour and no other shade piece."""
    import core
    k = st.ppu; out = []
    def hidden_share(p, above):
        t = np.zeros_like(own, np.int8); _burn(t, p, 1, k); m = t.astype(bool)
        return float(above[own[m]].mean()) if m.any() else 1.0
    for L, it, g, z in _shade_items(st, frame):
        comps = sorted(core.pen._polys(g), key=lambda p: -p.area)
        if not comps: continue
        main = comps[0]
        above = np.array([s["z"] > z for s in surfs] + [False])   # own == -1 indexes the final False
        owner = None if L.clip else _owner_geom(st, it)
        if owner is not None:
            for ci, p in enumerate(comps[:200]):
                if p.area < SHADE_AREA: continue
                off = p.difference(owner.buffer(.5)).area / p.area
                if off > SHADE_OFF and hidden_share(p, above) < SHADE_HIDDEN:
                    c = p.representative_point()
                    out.append({"item": it["id"], "layer": L.name, "kind": "off_surface", "area": round(p.area, 1), "off": round(off, 2), "at": [round(c.x, 1), round(c.y, 1)], "comp": ci, "owner": owner})
        if len(comps) < 2: continue
        rest = comps[:40]
        from shapely.strtree import STRtree
        tree = STRtree(rest)
        for ci, p in enumerate(comps[1:80], 1):
            if p.area < SHADE_AREA or p.area > ISLAND_SHARE * main.area: continue
            near = [j for j in tree.query(p.buffer(ISLAND_GAP)) if rest[int(j)] is not p]
            if near: continue
            x0, y0, x1, y1 = [int(v * k) for v in p.bounds]
            box = own[max(0, y0 - 3):y1 + 4, max(0, x0 - 3):x1 + 4]
            vals = box[box >= 0]
            if not len(vals): continue
            top = int(np.bincount(vals).argmax())
            if not (box == top).all() or hidden_share(p, above) >= SHADE_HIDDEN: continue   # touches a contour or another surface (it reads as attached), or a nearer form hides it
            c = p.representative_point()
            out.append({"item": it["id"], "layer": L.name, "kind": "island", "area": round(p.area, 1), "at": [round(c.x, 1), round(c.y, 1)], "comp": ci, "on": surfs[top]["id"]})
    return out


def find_uncovered(st, own, ink, declared=None, width=PINHOLE_WIDTH, area=PINHOLE_AREA):
    """pixels enclosed by the figure with neither fill nor line, too narrow to be negative space. Regions declared as holes are excluded."""
    k = st.ppu; fig = figure_mask(own, ink); holes = ndi.binary_fill_holes(fig) & ~fig
    if declared is not None and declared.any(): holes &= ~declared
    lab, n = ndi.label(holes); out = []
    if not n: return out
    idx = np.arange(1, n + 1); sizes = ndi.sum(holes, lab, index=idx); dist = ndi.distance_transform_edt(holes); ws = ndi.maximum(dist, lab, index=idx) * 2
    for i in np.argsort(-sizes):
        if sizes[i] < area * k * k or ws[i] >= width * k: continue
        comp = lab == i + 1; ys, xs = np.nonzero(comp)
        ring = ndi.binary_dilation(comp, iterations=1) & ~comp
        nbr = own[ring]; nbr = nbr[nbr >= 0]
        out.append({"area": round(float(sizes[i]) / (k * k), 1), "width": round(float(ws[i]) / k, 2), "at": _xy(ys, xs, k), "neighbour": int(np.bincount(nbr).argmax()) if len(nbr) else None, "_mask": comp})
    return out


def find_seams(st, surfs, own, ink, frame=None):
    """an interior boundary where the fills do not reach each other: the backdrop shows along the seam"""
    if not surfs: return []
    layers = {s["layer"].name for s in surfs}; k = st.ppu
    a = R.composite(st, frame, include=lambda L: L.name in layers)[..., 3]
    big = np.int32(1 << 30)
    two = ndi.maximum_filter(own, 5) != ndi.minimum_filter(np.where(own < 0, big, own), 5)   # two different surfaces within 2 pixels, touching or not
    two &= ndi.minimum_filter(np.where(own < 0, big, own), 5) < big
    inside = ndi.binary_erosion(ndi.binary_closing(own >= 0, iterations=2), iterations=2)     # the silhouette's own edge is antialiased, not a seam
    bad = two & inside & (a < SEAM_ALPHA) & (ink < .5)
    lab, n = ndi.label(bad, structure=np.ones((3, 3))); out = []
    if not n: return out
    sizes = ndi.sum(bad, lab, index=np.arange(1, n + 1))
    for i in np.argsort(-sizes)[:12]:
        if sizes[i] < 4: continue
        ys, xs = np.nonzero(lab == i + 1)
        out.append({"px": int(sizes[i]), "alpha": round(float(a[ys, xs].min()), 2), "at": _xy(ys, xs, k), "_mask": lab == i + 1})
    return out


def find_double_outlines(st, surfs, own, ink, min_samples=10, share=.3, reach=3.0):
    """two lines where one was meant: across a shared edge the ink profile has two separate ridges. Sampled on boundaries, so hatching inside a form cannot trigger it."""
    k = st.ppu; R_px = reach * k; out = []
    ts = np.arange(-R_px, R_px + .01, .5)
    d = (own[:, :-1] != own[:, 1:]); ys, xs = np.nonzero(d); pts = np.stack([ys, xs + .5], 1)
    d2 = (own[:-1] != own[1:]); ys2, xs2 = np.nonzero(d2); pts = np.concatenate([pts, np.stack([ys2 + .5, xs2], 1)]) if len(ys2) else pts
    if not len(pts): return out
    pts = pts[::3]
    smooth = ndi.gaussian_filter((own >= 0).astype(np.float32), 1.0)
    # the normal of each edge sample, from the owner labels on either side
    keys = {}
    for y, x in pts:
        yi, xi = int(y), int(x)
        a, b = int(own[yi, xi]), int(own[min(st.H - 1, yi + (y % 1 > 0)), min(st.W - 1, xi + (x % 1 > 0))])
        keys.setdefault((min(a, b), max(a, b)), []).append((y, x))
    for (a, b), P in keys.items():
        if a < -1 or len(P) < min_samples: continue
        if (a >= 0 and surfs[a]["skin"] and b >= 0 and surfs[b]["skin"]): continue
        P = np.asarray(P)
        g = (own == b).astype(np.float32); g = ndi.gaussian_filter(g, 2.0)
        ny = ndi.sobel(g, axis=0)[P[:, 0].astype(int), P[:, 1].astype(int)]; nx = ndi.sobel(g, axis=1)[P[:, 0].astype(int), P[:, 1].astype(int)]
        mag = np.maximum(np.hypot(nx, ny), 1e-6); ny /= mag; nx /= mag
        doubles = []
        for (py, px), uy, ux in zip(P, ny, nx):
            coords = np.array([py + ts * uy, px + ts * ux])
            v = ndi.map_coordinates(ink, coords, order=1)
            on = v > .55
            if not on.any(): continue
            lb, n = ndi.label(on)
            if n < 2: continue
            cents = ndi.center_of_mass(on, lb, index=np.arange(1, n + 1))
            ok = False
            for i in range(n - 1):
                gap = ts[int(cents[i + 1][0])] - ts[int(cents[i][0])]
                between = v[int(cents[i][0]):int(cents[i + 1][0]) + 1]
                if between.min() < .3 and gap > .9 * k and gap < R_px * 1.8: ok = True
            if ok: doubles.append((py, px))
        if len(doubles) >= min_samples and len(doubles) >= share * len(P):
            D = np.asarray(doubles); out.append({"a": surfs[a]["id"] if a >= 0 else None, "b": surfs[b]["id"], "samples": len(doubles), "of": len(P), "at": [round(float(D[:, 1].mean()) / k, 1), round(float(D[:, 0].mean()) / k, 1)]})
    return sorted(out, key=lambda q: -q["samples"])


def clip_fringe(st, frame=None):
    """pixels where a clipped layer has pushed coverage past its base's coverage (the fringe clip_stack avoids). -> (px on visible edges, excess alpha)"""
    if st.engine_level >= 2: return 0, 0.0   # render._composite_v2 composites clip runs as a group, so no such fringe exists at level 2
    from core import raw_items
    n = 0; worst = 0.0
    ink = ink_alpha(st, frame)
    ls = [L for L in st.layers if R.visible_on(L, frame) and L.export]
    for i, L in enumerate(ls):
        if not L.clip or i == 0: continue
        j = i
        while j > 0 and ls[j].clip: j -= 1
        base = R.layer_buffer(st, ls[j])[..., 3]
        c = R.layer_buffer(st, L)[..., 3] * base
        out = base + c * (1 - base)
        edge = (base > .1) & (base < .9) & (ink < .5)
        ex = (out - base) * edge
        if ex.any(): n = max(n, int((ex > .08).sum())); worst = max(worst, float(ex.max()))
    return n, round(worst, 3)


def fill_audit(st, frame=None):
    """everything the fills check reports, computed once so `check` and `fill_repair` agree"""
    surfs = surfaces(st, frame); own = owner_map(st, surfs); ink = ink_alpha(st, frame); k = st.ppu
    decl = np.zeros_like(own, bool)
    from core import raw_items
    for L in st.layers:
        if not R.visible_on(L, frame) or L.kind != "fill": continue
        for it in raw_items(L):
            if it.get("hole") and it.get("geom") is not None: _burn_d(decl, it["geom"], k)
    return {"surfaces": surfs, "own": own, "ink": ink, "declared": decl,
            "slivers": find_slivers(st, surfs, own, ink), "detached": find_detached_shading(st, surfs, own, frame),
            "uncovered": find_uncovered(st, own, ink, decl), "seams": find_seams(st, surfs, own, ink, frame),
            "doubles": find_double_outlines(st, surfs, own, ink), "fringe": clip_fringe(st, frame)}


def _burn_d(a, g, k):
    t = np.zeros_like(a, np.int8); _burn(t, g, 1, k); a |= t.astype(bool)


# ---- repair: paint moves between neighbours; the outline of the figure does not move
def _edit(work, st, it):
    """a working copy of an item (a new dict, so scene provenance records the change)"""
    n = work.get(it["id"])
    if n is None:
        L = st.find_item(it["id"])[0]
        n = dict(it); n.pop("_mark", None); n["pieces"] = list(it["pieces"]); work[it["id"]] = n; n["_layer"] = L
    return n


def _take(n, S):
    n["pieces"] = [(g.difference(S) if g is not None else g, c, o) for g, c, o in n["pieces"]]
    if n.get("geom") is not None: n["geom"] = n["geom"].difference(S)


def _give(n, S):
    for i, (g, c, o) in enumerate(n["pieces"]):
        if g is not None and o >= .9:
            n["pieces"][i] = (g.union(S), c, o); break
    if n.get("geom") is not None: n["geom"] = n["geom"].union(S)


def fill_repair(st, fix=("slivers", "uncovered", "detached", "seams"), targets=None, min_iou=.995, frame=None):
    """Move paint from a defect to the surface beside it, or drop a shadow that floats. The figure's outline is compared before and after; if the IoU
    falls under min_iou nothing is changed and the op says so. -> report"""
    import ops as OPS
    from core import raw_items
    A = fill_audit(st, frame); surfs, own, k = A["surfaces"], A["own"], st.ppu
    want = set(targets) if targets else None
    fig0 = outline_mask(own, A["ink"]); work = {}; rep = {"slivers": 0, "uncovered": 0, "detached": 0, "seams": 0, "skipped": []}
    if "slivers" in fix:
        for s in A["slivers"]:
            if want and s["id"] not in want: continue
            if s["neighbour"] is None: rep["skipped"].append({"sliver": s["at"], "why": "no neighbouring surface"}); continue
            x0, y0, x1, y1 = s["_box"]; m = np.zeros_like(own, bool); m[y0:y1, x0:x1] = s["_mask"]
            S = mask_to_geom(m, k, smooth=0, grow_px=.6)
            a, n = surfs[s["surface"]], surfs[s["neighbour"]]
            S = S.intersection(a["geom"].union(n["geom"]).buffer(.05)).buffer(0)
            ea, en = _edit(work, st, a["item"]), _edit(work, st, n["item"])
            _take(ea, S); _give(en, S); rep["slivers"] += 1
    if "uncovered" in fix:
        for u in A["uncovered"]:
            if u["neighbour"] is None: rep["skipped"].append({"uncovered": u["at"], "why": "no neighbouring surface"}); continue
            S = mask_to_geom(u["_mask"], k, smooth=0, grow_px=.8)
            _give(_edit(work, st, surfs[u["neighbour"]]["item"]), S); rep["uncovered"] += 1
    if "seams" in fix:
        for u in A["seams"]:
            nb = own[ndi.binary_dilation(u["_mask"], iterations=1)]; nb = nb[nb >= 0]
            if not len(nb): continue
            top = int(np.bincount(nb).argmax())
            _give(_edit(work, st, surfs[top]["item"]), mask_to_geom(u["_mask"], k, smooth=0, grow_px=.8)); rep["seams"] += 1
    if "detached" in fix:
        by = {}
        for d in A["detached"]:
            if want and d["item"] not in want: continue
            by.setdefault(d["item"], []).append(d)
        for iid, ds in by.items():
            L, it = st.find_item(iid); n = _edit(work, st, it)
            comps = sorted(pen._polys(unary_union([g for g, _, o in it["pieces"] if g is not None and not g.is_empty and o >= .25])), key=lambda p: -p.area)
            for d in ds:
                p = comps[d["comp"]]
                if d["kind"] == "off_surface":
                    S = p.difference(d["owner"].buffer(.3))
                    n["pieces"] = [(g.difference(S) if g is not None else g, c, o) for g, c, o in n["pieces"]]
                else:
                    n["pieces"] = [(g.difference(p.buffer(.05)) if g is not None else g, c, o) for g, c, o in n["pieces"]]
                rep["detached"] += 1
    if not work: rep.update(changed=[], iou=1.0); return rep
    # write, verify the outline, roll back if it moved
    saved = [(L, list(raw_items(L)), L.version) for L in st.layers if any(n["_layer"] is L for n in work.values())]
    for n in work.values():
        L = n.pop("_layer"); OPS.put_item(st, L, n)
    own2 = owner_map(st, surfaces(st, frame)); fig1 = outline_mask(own2, ink_alpha(st, frame))
    iou = float((fig0 & fig1).sum()) / max(1, int((fig0 | fig1).sum()))
    rep.update(iou=round(iou, 5), changed=sorted(work))
    if iou < min_iou:
        for L, items, v in saved:
            L.items = items; L.version = v
        rep.update(rolled_back=True, changed=[], slivers=0, uncovered=0, detached=0, seams=0)
    return rep


# ===================================================================== region lookup
def regions_of(st, src):
    L = st.layer(src)
    if L.kind != "fill": raise BadOp(f"layer '{src}' is not a fill layer", "make flats first: {\"op\": \"flats\", ...}")
    return [it for it in L.items if it["kind"] == "region"]


def pick(st, src, ids):
    regs = regions_of(st, src)
    if not ids: return regs
    out = []
    for i in ids:
        hit = [r for r in regs if r["id"] == i or r.get("name") == i or r["spec"].get("name") == i]
        if not hit: raise BadOp(f"no region '{i}' in '{src}'", f"regions: {', '.join((r.get('name') or r['id']) for r in regs)[:300]}")
        out += hit
    return out


def _lenient(st, src, ids):
    """regions that exist; a form fully hidden by nearer forms has no region (warn, don't fail)"""
    if not ids: return pick(st, src, ids)
    have = {r["id"] for r in regions_of(st, src)} | {r.get("name") for r in regions_of(st, src)}
    miss = [i for i in ids if i not in have]
    if miss: st.problem("REGION_HIDDEN", ", ".join(miss[:6]), f"{len(miss)} region(s) not in '{src}' (fully occluded or unknown); skipped",
                        "check the names with `easel.py layers`", "WARN")
    return pick(st, src, [i for i in ids if i in have])


def forms_of(st, src, ids, forms):
    """-> list of (form geometry, [region items]). forms: {name: [region ids]} shaded as ONE volume."""
    regs = _lenient(st, src, ids); used = set(); out = []
    for name, members in (forms or {}).items():
        rs = [r for r in _lenient(st, src, members) if r in regs]
        if not rs: continue
        out.append((unary_union([r.get("full", r["geom"]) for r in rs]), rs)); used.update(id(r) for r in rs)
    for r in regs:   # a constructed form shades as its FULL volume (occlusion by nearer forms is not a new edge)
        if id(r) not in used: out.append((r.get("full", r["geom"]), [r]))
    return out


def tone(st, r, t):
    c = r.get("color")
    if not c or c.startswith("#"): return st.color(c or "ink")
    return st.color(f"{c.split('.')[0]}.{t}")


# ===================================================================== shading
LIGHT_PRESETS = {   # mood presets (CSP Shading Assist presets, our numbers): direction/point, cel levels, rim strength
    "standard": {"dir": [-0.6, -0.8], "levels": [0.3, 0.13], "rim": 0.0},
    "morning": {"dir": [-0.95, -0.3], "levels": [0.36, 0.15], "rim": 0.03},
    "evening": {"dir": [0.95, -0.25], "levels": [0.42, 0.22, 0.09], "rim": 0.04},
    "night": {"dir": [0.0, -1.0], "levels": [0.5, 0.32, 0.17, 0.07], "rim": 0.0},
    "backlight": {"dir": [0.15, -1.0], "levels": [0.72, 0.45], "rim": 0.07, "flip": True},
    "stage": {"point": "above", "levels": [0.34, 0.15], "rim": 0.0},
    "high_contrast": {"dir": [-0.6, -0.8], "levels": [0.45, 0.25], "rim": 0.0},
    "simple": {"dir": [-0.6, -0.8], "levels": [0.3], "rim": 0.0},
    "horror_under": {"point": "below", "levels": [0.55, 0.25], "rim": 0.03},   # under-lighting: shadows run UP the form
}
LEVEL_TONES = ("shadow", "deep", "deep2", "deep3")


def light_at(st, light, G):
    """light spec -> direction TOWARD the light for form G: [x, y] (directional) or {"type": "point", "pos": [x, y]}
    (a lamp/candle: the direction is taken from the form's centroid, so forms around a lantern shade toward it)"""
    if light is None: return pen.unit(st.light)
    if isinstance(light, dict) and light.get("type") == "point":
        c = G.centroid; p = light["pos"]
        return pen.unit((p[0] - c.x, p[1] - c.y))
    if isinstance(light, dict): return pen.unit(light["dir"])
    return pen.unit(light)


def shade_pieces(st, src, mode="cel", ids=None, forms=None, amount=0.3, deep=0.12, light=None, color=None, opacity=1.0,
                 levels=None, respect_lines=0.0, core=False):
    """cel shading (CSP Shading Assist, Cel): `levels` = up to 4 nested shadow amounts (largest first), each level
    one ramp step darker (shadow, deep, deep2, deep3). light: directional or point. respect_lines 0..1: the interior
    line art (region borders inside a form) bends the terminator: each region also gets its own crescent."""
    if levels is None: levels = [amount, deep] if mode == "two_tone" else [amount]
    levels = sorted([float(x) for x in levels if x > 0], reverse=True)[:4]
    pieces = []
    for G, rs in forms_of(st, src, ids, forms):
        L = light_at(st, light, G); prev = None
        for li, amt in enumerate(levels):
            sh = pen.cel_shadow(G, L, amt)
            if prev is not None:
                if core:   # Speed's cone: the deepest tone is the core shadow hugging the TERMINATOR, not the far edge
                    sh = pen._clean(prev.difference(pen.cel_shadow(G, L, max(0.01, levels[0] - amt * 0.9))), 0.4)
                else: sh = pen._clean(sh.intersection(prev), 0.4)
            for r in rs:
                a = sh.intersection(r["geom"])
                if respect_lines > 0 and len(rs) > 1:
                    own = pen.cel_shadow(r["geom"], light_at(st, light, r["geom"]), amt * respect_lines)
                    if prev is not None: own = own.intersection(prev.buffer(0.5))
                    a = a.union(own.intersection(r["geom"]))
                if not a.is_empty: pieces.append((a, st.color(color) if color else tone(st, r, LEVEL_TONES[li]), opacity))
            prev = sh if prev is None or not core else prev
    return pieces


def soft_shade(st, src, ids=None, forms=None, amount=0.5, light=None, color=None, opacity=1.0, z=0.55):
    """raster soft shading: a pillow height field from the distance transform of each form -> normals -> Lambert.
    engine_level >= 2: the height comes from a Poisson solve (light.inflate), so the terminator has no crease along the medial axis, and point lights work."""
    gated = st.engine_level >= 2
    if not gated:
        Ld = pen.unit(light) if light is not None else pen.unit(st.light)
        l3 = np.array([Ld[0], Ld[1], z]); l3 /= np.linalg.norm(l3)
    H, W = st.H, st.W; out = np.zeros((H, W, 4), np.float32)
    for G, rs in forms_of(st, src, ids, forms):
        m = R.geom_mask(G, st) > 0.5
        if not m.any(): continue
        if gated:
            import light as LT
            Ld = light_at(st, light, G); l3 = np.array([Ld[0], Ld[1], z]); l3 /= np.linalg.norm(l3)
            h = ndi.gaussian_filter(LT.inflate(m, 1.0) * 0.9, 1.5)
        else:
            d = ndi.distance_transform_edt(m); dm = d.max() or 1
            h = np.sqrt(np.clip(1 - (1 - d / dm) ** 2, 0, 1)) * dm * 0.9
            h = ndi.gaussian_filter(h, 1.2)
        gy, gx = np.gradient(h)
        n = np.stack([-gx, -gy, np.ones_like(h)], -1); n /= np.linalg.norm(n, axis=-1, keepdims=True)
        lam = np.clip(n @ l3, 0, 1)
        a = pen.smoothstep(1 - amount - 0.25, 1 - amount + 0.35, 1 - lam) * m * opacity
        for r in rs:
            rm = R.geom_mask(r["geom"], st)
            c = np.asarray(pen._hex(st.color(color) if color else tone(st, r, "shadow")), np.float32)
            aa = (a * rm)[..., None]
            out = R.blend_over(out, np.concatenate([c * aa, aa], -1))
    return out.astype(np.float32)


def rim_pieces(st, src, ids=None, forms=None, width=0.04, light=None, color=None, opacity=0.95, silhouette_only=False):
    out = []
    sil_band = None
    if silhouette_only:   # a back/rim light only reaches the OUTER silhouette of the whole figure
        allg = unary_union([r.get("full", r["geom"]) for r in regions_of(st, src)])
        sil_band = allg.difference(allg.buffer(-max(1.5, width * math.sqrt(allg.area) * 0.6)))
    for G, rs in forms_of(st, src, ids, forms):
        rim = pen.rim_light(G, light_at(st, light, G), width)
        if sil_band is not None: rim = rim.intersection(sil_band)
        for r in rs:
            a = rim.intersection(r["geom"])
            if not a.is_empty: out.append((a, st.color(color) if color else tone(st, r, "rim"), opacity))
    return out


def highlight_pieces(st, src, ids=None, forms=None, kind="spec", size=0.2, light=None, color=None, opacity=1.0):
    out = []
    for G, rs in forms_of(st, src, ids, forms):
        L = light_at(st, light, G)
        hl = pen.highlight_spot(G, L, size) if kind == "spec" else pen.highlight_band(G, L, size)
        for r in rs:
            a = hl.intersection(r["geom"])
            if not a.is_empty: out.append((a, st.color(color) if color else tone(st, r, "highlight" if kind == "spec" else "light"), opacity))
    return out


def ao_pieces(st, src, pairs=(), fronts=(), radius=4.0, color="ink", strength=1.0):
    regs = regions_of(st, src); out = []
    todo = [(pick(st, src, [b])[0], pick(st, src, [f])[0]) for b, f in pairs]
    for f in fronts:
        fr = pick(st, src, [f])[0]
        for r in regs:
            if r is not fr and r["geom"].distance(fr["geom"]) < 1.0: todo.append((r, fr))
    for b, f in todo:
        for g, op in pen.contact_occlusion(b["geom"], f["geom"], radius):
            out.append((g, st.color(color), min(1.0, op * strength)))
    return out


# ===================================================================== gradient map / palette snap / textures
def gradient_map(st, pm, ramp, opacity=1.0):
    cols = np.array([pen._hex(st.color(c)) for c in ramp], np.float32)
    s = R.to_straight(pm); lum = s[..., 0] * 0.2126 + s[..., 1] * 0.7152 + s[..., 2] * 0.0722
    x = np.linspace(0, 1, len(cols))
    rgb = np.stack([np.interp(lum, x, cols[:, i]) for i in range(3)], -1)
    a = pm[..., 3:4] * opacity
    return np.concatenate([rgb * a, a], -1).astype(np.float32)


def snap_px(st, px):
    cols = st.pal.colors(); C = np.array([pen._hex(c) for c in cols], np.float32); CL = pen.lab(C)
    s = R.to_straight(px); a = px[..., 3]; m = a > 0.02
    if not m.any(): return px, 0
    lab = pen.lab(s[m][:, :3])
    d = ((lab[:, None, :] - CL[None, :, :]) ** 2).sum(-1); idx = d.argmin(1)
    out = s.copy(); out[m, :3] = C[idx]
    return np.concatenate([out[..., :3] * a[..., None], a[..., None]], -1).astype(np.float32), int(m.sum())


def texture_px(st, kind, strength=0.35, scale=1.0, clip_geom=None, seed=None):
    """greyscale paper/canvas grain as a raster layer (use blend multiply/overlay/soft_light)"""
    import rbrush
    T = rbrush.paper(st.H, st.W, (seed if seed is not None else st.seed) + 101, kind, scale)
    v = 1 - strength * (1 - T) ** 2.2      # mostly near-white tooth with sparse darker pits (not blotchy noise)
    a = np.ones_like(T) if clip_geom is None else R.geom_mask(clip_geom, st)
    return np.stack([v * a, v * a, v * a, a], -1).astype(np.float32)


def silhouette(st, src_layers, items=None):
    gs = []
    for n in src_layers:
        L = st.layer(n)
        for it in L.items:
            if items and it["id"] not in items: continue
            if it["kind"] == "region" and not it.get("pieces"): continue   # holes / unfilled regions are not the shape
            g = it.get("geom")
            if g is None: g = unary_union([p[0] for p in it["pieces"]])
            gs.append(g)
    if not gs: raise BadOp("nothing to outline", "give a fill layer (after flats) or vector items")
    u = unary_union(gs).buffer(0.4).buffer(-0.4)
    polys = [p for p in pen._polys(u) if p.area > 4]
    return unary_union([Polygon(p.exterior) for p in polys]) if polys else u
