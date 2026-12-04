#!/usr/bin/env python3
"""pixelcheck: measure raster-painted character art pixel by pixel.

Vector checks read vector items, so a picture finished on raster layers passes them by being invisible. This reads the rendered pixels of each painted layer and of
the composite, at full working resolution, and (where the layer says what it was meant to be) compares paint against its hidden construction.

  easel.py pixelcheck DOC [--out DIR] [--frame K] [--no-replay] [--max-side 2000]

Layer contract (written by `copypaper_layer`, or anything else that sets L.meta): meta.part ("hair"), meta.role ("flat"|"line"|"shade"|"light") and meta.construction
(id of a hidden vector layer or item: shapes define the region, strokes define ink paths). Optional meta.edge ("crisp"|"soft"|"any") overrides what the role calls for.
A layer with no construction runs in blind mode: everything that needs no construction, and the `skipped` list says what was not measured. A document where no layer declares
a part is audited blind on its painted raster layers, with roles guessed. A document with no painted raster layers is a no-op (result PASS, no_op true).

Output: the house verdict {tool, result, problems[{code, where, detail, fix, severity, at}], next_actions} plus measurements per part and on the composite, a pixel hash, and one
heatmap PNG per failing code. Exit 0 PASS/WARN, 1 FAIL, 2 bad input. Lengths are drawing units and areas square units, so results do not depend on ppu. `at` is in drawing units.

Thresholds: see CALIBRATION below. A measured tolerance carries its table entry; anything still a judgement says `estimated` and can only WARN.
Sources: outline : interior : detail = 1 : 0.73 : 0.44, 30-45% of free ends taper, TIP_BLUNT_RATIO 0.55: _research/How-to-draw-books/DATA/ink_fx_horror/SUMMARY.md (measured).
"""
import argparse, hashlib, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
import numpy as np
import cv2
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
import core
from core import pen, raw_items, BadOp
import render as R

# ===================================================================== CALIBRATION
# Measured 2026-11-08 by `tests/test_pixelcheck.py --calibrate`: 19 correct painted figures (38 parts) made through real `paint` and `copypaper_fill` ops along curves, ink
# brushes pen, round, ink.nib, ink.brush and pencil, flats filled, brushed, oil and gouache, sizes 1.6-3.4 units, ppu 1, 2 and 3 (some at more than one). "clean" is the range over
# those parts; "plant" is what the same number reads on its planted defect (tests/test_pixelcheck.py DEFECTS). Held-out figures (other shape families, seeds, radii and brushes)
# took no part in this table and pass it. A constant marked `estimated` is a judgement, and can only WARN.
# --- construction (units and square units; all ppu independent)
EDGE_TOL_U = 1.0            # the band around a shape's edge that does not count. Clean: the only paint past 1 unit is antialiasing; outside area 0, gap worst 0.5 sq units
EDGE_TOL_PX = 2.0           # at low ppu a brushed edge is only pixel-accurate (a 1-px floor gave false strays of 7 sq units at ppu 1)
AREA_MIN_U2 = 3.0           # the smallest stray/gap/bleed patch reported. Clean worst: 0.5. Plants: outside 174, gap 145, bleed 162
IOU_MIN = 0.97              # coverage IoU with the edge band excluded (so it does not depend on the shape's size). Clean 0.999-1.0, plants 0.96 and lower. Raw IoU is reported too
DRIFT_P95_U = 1.0           # ink centre to construction curve, p95 of smoothed skeleton points. Clean 0.17-0.50, plant 4.1
DRIFT_MAX_U = 3.0           # clean max 0.91, plant 4.5
BAND_MIN_U = 6.0            # estimated: ink this close to a shape-only construction is that shape's outline; further in is interior line work
BREAK_MIN_U = 2.0           # a run of construction with no ink. Clean: never (worst break 0.0, at most 4 units of unlined path in total); plant 10.5
BREAK_ALLOW_U = 1.0         # how far ink may sit from the path and still count as covering it
DETACH_TOL_U = 0.9          # ink centre to colour edge beyond half the line width; clean detached runs 0.0 units, plants 19 and 298
DETACH_RUN_U = 5.0          # the shortest run that counts as a line leaving its colour; estimated, a judgement about how short a separation still reads
# --- line quality
TIP_BLUNT_RATIO = 0.55      # measured: DATA/ink_fx_horror/SUMMARY.md: a free end keeps more than 55% of the stroke's median width over its last 8%
WEIGHT_INTERIOR = 0.73      # measured: DATA/ink_fx_horror/SUMMARY.md, finished figures, interior / outline. Clean: 0.60-0.95, median 0.76
WEIGHT_DETAIL = 0.44        # measured: same table, detail / outline
WEIGHT_BAND = (0.45, 1.05)  # estimated: the books give a mean, not a spread (plant 1.69)
TAPER_MIN_SHARE = 0.30      # measured lower bound of 30-45% of free ends tapered (same summary); below it the ends read as blunt
MIN_FREE_ENDS = 10          # estimated: a share over fewer free ends is noise
UNIFORM_CV = 0.035          # width variation along a long stroke below this reads as mechanical. Clean non-grainy lines 0.12-0.28; plant 0.02-0.05 on its long strokes
ROUGH_MAX = 0.18            # width wobble at wavelengths of 1-6 line widths, relative to the width. Clean p100 of parts 0.146 (0.23 only at ppu 1, thin lines), plant 0.24; the code needs 60% of the length past this
LINE_ALPHA = 0.3            # ink threshold: a hairline thinner than a pixel never reaches alpha 0.5 and would read as dashes
POROSITY_MAX = 0.06         # share of the closed line that is paper showing through: pens 0.00-0.003, nib/brush/pencil media 0.11-0.27. Above it the line is treated as grain: speckle, wobble, tips, dabs and uniformity are not judged
DAB_MIN_W_PX = 3.0          # thinner than this a dab ripple cannot be resolved or seen
LONG_BRANCH_U = 25.0        # estimated: the shortest branch that supports width statistics
LINE_SHARE = 0.6            # estimated: share of long-branch length that must agree before a line-quality code is raised
# --- artifacts
RISE_AA_PX = 2.0            # how wide a perfectly antialiased edge reads through the Sobel slope; subtracted so the rest is real softness in units
CRISP_MAX_U = 3.0           # clean: flats (rise median 0.16-0.57) and cel shades (0.59-2.8) sit below it. An airbrushed light reads 3-9.5
SOFT_MIN_U = 1.0            # clean: airbrushed lights' median 3.0-9.5, soft share 1.0. Painted cel shades sit below this, on purpose
SOFT_SHARE = 0.7            # estimated: share of a layer's edge length that must be on the wrong side
DAB_PROMINENCE = 6.0        # spectral peak over the median of the band. Clean max 5.0, plant 17
DAB_AMP = 0.10              # peak amplitude as a fraction of line width. Clean max 0.095, plant 0.135: amplitude alone is thin, prominence is what separates them
DAB_SHARE = 0.25            # estimated
HALO_DE = 14.0              # Lab distance of an edge ring from the paint just inside it. Clean ring delta E p95 0-2.6 (all clean flats); plant fires
HALO_SHARE = 0.2            # estimated: share of the edge ring that must differ
HALO_MIN_RUN_U = 6.0        # estimated: the fringe must run this long to be a fringe
COMPOSITE_HOLE_U2 = 2.0     # estimated: the largest clean composite pinhole is 3 at ppu 1 (about 3 pixels) and under 1 otherwise; the floor is 4 pixels
HOLE_MAX_U2 = 12.0          # estimated: a transparent hole this small inside paint is a pinhole; larger is a real opening or a gap
SPECKLE_MAX_U2 = 3.0        # estimated: a fragment this small
SPECKLE_PER_1000 = 3.0      # orphans per 1000 sq units of paint. Clean non-grainy pens at most 1 in 400 sq units; plant 31
STAIR_MIN_STEPS = 4         # estimated: a shade with one or two cel bands is not a staircase
STAIR_MIN_RUN_PX = 3        # flat plateau between jumps. Clean: band staircase 0 of 19 figures
STAIR_J = (3, 48)           # jump size in 8-bit levels: 1-2 is quantisation; beyond 48 it is an edge between flats, not a gradient step
STAIR_MIN_PX = 60
PALETTE_DE = 8.0            # delta E from the nearest allowed colour (palette tones, plus same-family blends and blends to ink on shade and light). Clean max 4.6 (p95 3.6), plant fires
PALETTE_SHARE = 0.04        # estimated: the share of a layer's paint that must be off palette
PALETTE_MIN_U2 = 8.0        # estimated
MUD_RATIO = 0.45            # estimated (WARN only): chroma under this share of what the value allows
MUD_MIN_SHARE = 0.1         # estimated. Clean 0.000-0.002, plant 0.69
MUD_MIN_CHROMA = 18.0       # estimated: below this a part has no colour to lose
CAP = 8                     # problems per code

BACKGROUND_NAMES = ("background", "bg", "paper", "backdrop")
NOT_CHARACTER = ("gradient_map", "texture", "shade_soft", "copypaper_underlay")
ROLES = ("flat", "line", "shade", "light")
EDGE_DEFAULT = {"flat": "crisp", "line": "crisp", "shade": "any", "light": "soft"}    # a shade can be either (cel or airbrushed): only meta.edge says which; undeclared roles can only WARN
_NEEDS_CONSTRUCTION = ["paint outside shape", "gaps inside shape", "bleed into other parts", "coverage IoU", "ink deviation from curve", "ink continuity", "ink detached from colour"]

# ===================================================================== small helpers
def P(code, where, detail, fix, sev="FAIL", **kw): return dict(code=code, where=where, detail=detail, fix=fix, severity=sev, **kw)


def _r(v, n=3):
    if v is None: return None
    return round(float(v), n)


def _bbox(mask, margin=0):
    ys = np.flatnonzero(mask.any(1)); xs = np.flatnonzero(mask.any(0))
    if not len(ys): return None
    H, W = mask.shape
    return max(int(xs[0]) - margin, 0), max(int(ys[0]) - margin, 0), min(int(xs[-1]) + 1 + margin, W), min(int(ys[-1]) + 1 + margin, H)


def _union(a, b):
    if a is None: return b
    if b is None: return a
    return min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])


def _paste(arr, src_box, dst_box, fill=0.0):
    """arr (window src_box of the canvas) moved into window dst_box"""
    out = np.full((dst_box[3] - dst_box[1], dst_box[2] - dst_box[0]) + arr.shape[2:], fill, arr.dtype)
    x0, y0, x1, y1 = max(src_box[0], dst_box[0]), max(src_box[1], dst_box[1]), min(src_box[2], dst_box[2]), min(src_box[3], dst_box[3])
    if x1 > x0 and y1 > y0:
        out[y0 - dst_box[1]:y1 - dst_box[1], x0 - dst_box[0]:x1 - dst_box[0]] = arr[y0 - src_box[1]:y1 - src_box[1], x0 - src_box[0]:x1 - src_box[0]]
    return out


S8 = np.ones((3, 3), bool)


def _components(mask):
    """-> labels, [(area_px, slice)] for the 8-connected components"""
    lab, n = ndi.label(mask, structure=S8)
    if not n: return lab, []
    return lab, list(zip(np.bincount(lab.ravel(), minlength=n + 1)[1:].tolist(), ndi.find_objects(lab)))


def _worst(mask, depth=None):
    """the largest component of mask -> (area_px, (cx, cy) in the array's pixels, n_components)"""
    lab, comps = _components(mask)
    if not comps: return 0, None, 0
    i = int(np.argmax([c[0] for c in comps]))
    sl = comps[i][1]; ys, xs = np.nonzero(lab[sl] == i + 1)
    return comps[i][0], (float(xs.mean() + sl[1].start), float(ys.mean() + sl[0].start)), len(comps)


def _lab(rgb): return cv2.cvtColor(np.clip(rgb, 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)


def _norm_alpha(a):
    """alpha rescaled so the layer's own full strength is 1: a 30% glaze has edges at its own half strength"""
    v = a[a > 0.02]
    if v.size < 4: return a
    top = float(np.percentile(v, 99))
    return np.clip(a / max(top, 1e-3), 0, 1) if top < 0.98 else a


class Ctx:
    def __init__(self, st, frame, want_heat):
        self.st, self.frame, self.want_heat = st, frame, want_heat; self.k = float(st.ppu); self.H, self.W = st.H, st.W
        self.heat = {}; self.problems = []; self.skipped = []; self.counts = {}; self.rcache = {}; self.tip_pool = []

    def add_heat(self, code, mask, box, value=None):
        if not self.want_heat or not np.any(mask): return
        h = self.heat.get(code)
        if h is None: h = self.heat[code] = np.zeros((self.H, self.W), np.float32)
        x0, y0, x1, y1 = box; v = mask.astype(np.float32) if value is None else np.where(mask, value, 0).astype(np.float32)
        h[y0:y1, x0:x1] = np.maximum(h[y0:y1, x0:x1], v)

    def problem(self, code, where, detail, fix, sev="FAIL", at=None, size=None):
        n = self.counts.get(code, 0); self.counts[code] = n + 1
        if n >= CAP: return
        kw = {}
        if at is not None: kw["at"] = [round(float(at[0]), 1), round(float(at[1]), 1)]
        self.problems.append(P(code, where, detail, fix, sev, **kw))

    def units(self, pt, box): return (pt[0] + box[0] + 0.5) / self.k, (pt[1] + box[1] + 0.5) / self.k

    def tol(self, u, floor_px=1.0): return max(u * self.k, floor_px)

    def resolved(self, cid):
        if cid not in self.rcache: self.rcache[cid] = _resolve(self.st, cid)
        return self.rcache[cid]


# ===================================================================== which layers, which parts
class Lay:
    __slots__ = ("L", "name", "z", "part", "role", "cid", "edge", "declared", "box", "a", "rgb", "base", "clip_a", "edge_declared")


def _layer_window(L):
    a = np.asarray(L.px[..., 3], np.float32)
    if L.mask is not None: a = a * np.asarray(L.mask, np.float32)
    return a


def _guess_role(name, a, k):
    n = name.lower()
    if n.endswith("_line") or "ink" in n or "line" in n: return "line"
    if "shade" in n or "shadow" in n: return "shade"
    if "light" in n or "highlight" in n or "sheen" in n: return "light"
    ink = a > 0.5
    if ink.sum() < 16: return "flat"
    dt = ndi.distance_transform_edt(ink)
    return "line" if float(np.percentile(dt[ink], 95)) / k < 4.0 else "flat"    # estimated: paint nowhere deeper than 8 units across is line work


def _guess_part(name):
    n = name
    for suf in ("_line", "_lines", "_ink", "_shade", "_shadow", "_light", "_highlight", "_paint", "_flat", "_flats"):
        if n.endswith(suf): return n[:-len(suf)]
    return n


def collect(st, frame):
    """-> (painted layers as Lay, mode, list of layer names with no part)"""
    rasters = [(z, L) for z, L in enumerate(st.layers) if L.kind == "raster" and L.export and not L.draft and R.visible_on(L, frame) and L.has_px() and L.name not in NOT_CHARACTER]
    declared = any((L.meta or {}).get("part") for _, L in rasters)
    out = []; unlabeled = []
    for z, L in rasters:
        meta = L.meta or {}
        if declared and not meta.get("part"):
            unlabeled.append(L.name); continue
        a = _layer_window(L); box = _bbox(a > 0.004)
        if box is None: continue
        if not meta.get("part") and float((a > 0.5).sum()) > 0.85 * a.size: continue   # a full-canvas wash in a document that declares nothing is not character art
        x0, y0, x1, y1 = box
        lay = Lay(); lay.L = L; lay.name = L.name; lay.z = z; lay.box = box; lay.a = a[y0:y1, x0:x1].copy(); lay.declared = bool(meta.get("part"))
        lay.rgb = np.asarray(R.to_straight(np.asarray(L.px[y0:y1, x0:x1], np.float32))[..., :3], np.float32)
        lay.role = meta.get("role") if meta.get("role") in ROLES else _guess_role(L.name, lay.a, st.ppu)
        lay.part = meta.get("part") or _guess_part(L.name); lay.cid = meta.get("construction"); lay.edge = meta.get("edge") or EDGE_DEFAULT[lay.role]; lay.edge_declared = bool(meta.get("edge"))
        lay.base = None; lay.clip_a = None
        if L.clip:
            j = z - 1
            while j >= 0 and st.layers[j].clip: j -= 1
            lay.base = st.layers[j].name if j >= 0 else None
        out.append(lay)
    for lay in out:
        if lay.base is not None:
            B = st.layer(lay.base, required=False)
            if B is not None and B.has_px():
                x0, y0, x1, y1 = lay.box; lay.clip_a = _layer_window(B)[y0:y1, x0:x1].copy()
    return out, ("declared" if declared else "blind"), unlabeled


class Part:
    __slots__ = ("name", "layers", "z", "geom", "strokes", "box", "shape", "is_bg", "index", "missing", "has_construction")


def _resolve(st, cid):
    """construction id -> (geoms, strokes as Nx2 arrays in units) or None when the id names nothing"""
    from shapely.ops import unary_union
    def from_item(it, geoms, strokes):
        g = it.get("geom")
        if g is not None and not g.is_empty: geoms.append(g)
        elif it.get("pieces") and not it.get("centre"):
            gs = [p[0] for p in it["pieces"] if p[0] is not None and not p[0].is_empty]
            if gs: geoms.append(unary_union(gs))
        for c in it.get("centre") or []:
            c = np.asarray(c, float)
            if len(c) >= 2: strokes.append(c)
    geoms, strokes = [], []
    L = st.layer(cid, required=False)
    if L is not None:
        for it in raw_items(L): from_item(it, geoms, strokes)
        return geoms, strokes
    for L in st.layers:
        for it in raw_items(L):
            if it.get("id") == cid:
                from_item(it, geoms, strokes); return geoms, strokes
    return None


def build_parts(C, lays):
    from shapely.ops import unary_union
    parts = {}
    for lay in lays:
        p = parts.get(lay.part)
        if p is None:
            p = parts[lay.part] = Part(); p.name = lay.part; p.layers = []; p.z = lay.z; p.geom = None; p.strokes = []; p.box = None; p.shape = None
            p.is_bg = lay.part.lower() in BACKGROUND_NAMES; p.missing = []; p.has_construction = False
        p.layers.append(lay); p.z = min(p.z, lay.z); p.box = _union(p.box, lay.box)
    k = C.k; H, W = C.H, C.W
    for p in parts.values():
        geoms = []
        for lay in p.layers:
            if not lay.cid: continue
            r = C.resolved(lay.cid)
            if r is None or not (r[0] or r[1]): p.missing.append(lay.cid); continue
            p.has_construction = True
            geoms += r[0]
        if geoms:
            p.geom = unary_union(geoms)
            bx = p.geom.bounds
            b = (max(int(bx[0] * k) - 2, 0), max(int(bx[1] * k) - 2, 0), min(int(bx[2] * k) + 3, W), min(int(bx[3] * k) + 3, H))
            p.box = _union(p.box, b)
            if (bx[2] - bx[0]) * (bx[3] - bx[1]) > 0.9 * C.st.w * C.st.h: p.is_bg = True
        m = int(round(max(8 * k, 8)))
        p.box = (max(p.box[0] - m, 0), max(p.box[1] - m, 0), min(p.box[2] + m, W), min(p.box[3] + m, H))
        if p.geom is not None: p.shape = raster_geom(p.geom, p.box, k)
    ordered = sorted(parts.values(), key=lambda q: q.z)
    for i, p in enumerate(ordered): p.index = i
    return ordered


def raster_geom(g, box, k):
    x0, y0, x1, y1 = box; m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    for p in pen._polys(g):
        pts = lambda c: np.round((np.asarray(c, float)[:, :2] * k - 0.5 - (x0, y0)) * 16).astype(np.int32)[:, None, :]
        cv2.fillPoly(m, [pts(p.exterior.coords)], 255, lineType=cv2.LINE_AA, shift=4)
        for r in p.interiors: cv2.fillPoly(m, [pts(r.coords)], 0, lineType=cv2.LINE_AA, shift=4)
    return m > 127


def geom_rings(g):
    """shape boundaries as closed Nx2 unit polylines"""
    out = []
    for p in pen._polys(g):
        out.append(np.asarray(p.exterior.coords, float)[:, :2])
        out += [np.asarray(r.coords, float)[:, :2] for r in p.interiors]
    return out


def resample(poly, step):
    d = np.hypot(*np.diff(poly, axis=0).T); s = np.concatenate([[0], np.cumsum(d)]); L = s[-1]
    if L < 1e-6: return poly[:1], 0.0
    n = max(int(L / step) + 1, 2); t = np.linspace(0, L, n)
    return np.column_stack([np.interp(t, s, poly[:, 0]), np.interp(t, s, poly[:, 1])]), L


# ===================================================================== skeleton: branches, widths, tips
_K8 = np.array([[1, 2, 4], [128, 0, 8], [64, 32, 16]], np.uint8)
_CN = np.array([sum(((i >> b) & 1) != ((i >> ((b + 1) % 8)) & 1) for b in range(8)) // 2 for i in range(256)], np.uint8)     # crossing number around the 8-ring


def trace_branches(sk):
    """a thin skeleton -> [{"pts": Nx2 (x, y) ordered, "free": (bool, bool), "ends": (junction id or None, ...)}]. Junctions by crossing number, so a staircase corner is not a fork"""
    u = sk.astype(np.uint8)
    code = ndi.convolve(u, _K8.astype(np.int32), mode="constant", output=np.int32).astype(np.int32) & 255
    cn = _CN[code]
    jun = sk & (cn >= 3); end = sk & (cn == 1)
    jlab, _ = ndi.label(ndi.binary_dilation(jun, structure=S8), structure=S8)
    body = sk & (jlab == 0)
    lab, n = ndi.label(body, structure=S8)
    out = []
    for i, sl in enumerate(ndi.find_objects(lab)):
        if sl is None: continue
        ys, xs = np.nonzero(lab[sl] == i + 1)
        ys = ys + sl[0].start; xs = xs + sl[1].start
        pts = set(zip(xs.tolist(), ys.tolist()))
        def nb(p):
            x, y = p
            return [q for q in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1), (x + 1, y + 1), (x - 1, y - 1), (x + 1, y - 1), (x - 1, y + 1)) if q in pts]
        starts = [p for p in pts if len(nb(p)) == 1]
        cur = min(starts) if starts else min(pts)
        path = [cur]; seen = {cur}
        while True:
            nx = [q for q in nb(path[-1]) if q not in seen]
            if not nx: break
            cur = min(nx, key=lambda q: (abs(q[0] - path[-1][0]) + abs(q[1] - path[-1][1]), q)); path.append(cur); seen.add(cur)
        arr = np.asarray(path, float)
        def touches(p):
            x, y = int(p[0]), int(p[1]); win = jlab[max(y - 2, 0):y + 3, max(x - 2, 0):x + 3]
            ids = win[win > 0]
            return int(ids[0]) if ids.size else None
        e0, e1 = touches(arr[0]), touches(arr[-1])
        fr0 = bool(end[int(arr[0][1]), int(arr[0][0])]) and e0 is None
        fr1 = bool(end[int(arr[-1][1]), int(arr[-1][0])]) and e1 is None
        out.append({"pts": arr, "free": [fr0, fr1], "ends": [e0, e1]})
    return out


def prune_spurs(brs, dt, H, W):
    """a short branch with one free end is a skeleton hair; when a junction is left with one real branch, that branch's end there is free again"""
    def px_len(b): return float(np.hypot(*np.diff(b["pts"], axis=0).T).sum()) if len(b["pts"]) > 1 else 0.0
    keep = []
    for b in brs:
        p = b["pts"]; w = 2.0 * float(np.median(dt[p[:, 1].astype(int), p[:, 0].astype(int)]))
        if (b["free"][0] != b["free"][1]) and px_len(b) < 1.2 * max(w, 2.0): continue
        keep.append(b)
    count = {}
    for b in keep:
        for e in b["ends"]:
            if e is not None: count[e] = count.get(e, 0) + 1
    for b in keep:
        for i, e in enumerate(b["ends"]):
            if e is not None and count.get(e, 0) == 1: b["free"][i] = True
    return keep


def section_widths(a, pts, dt_here):
    """full width (px) at each skeleton point: alpha integrated along the normal, each side stopping where the profile rises again, so a neighbouring stroke is not counted.
    The skeleton is integer pixels; it is smoothed first, or its staircase reads as width noise. -> widths, centre alpha, smoothed centres"""
    n = len(pts)
    sm = ndi.gaussian_filter1d(pts, max(1.5, 0.5 * float(np.median(dt_here))), axis=0, mode="nearest")
    t = np.gradient(sm, axis=0); pts = sm
    t /= np.maximum(np.hypot(t[:, 0], t[:, 1])[:, None], 1e-6)
    nn = np.column_stack([-t[:, 1], t[:, 0]])
    R_ = int(np.ceil(float(dt_here.max()))) + 3
    s = np.arange(0, R_ + 0.01, 0.5)
    prof = []
    for sgn in (1, -1):
        xs = pts[:, 0, None] + sgn * s * nn[:, 0, None]; ys = pts[:, 1, None] + sgn * s * nn[:, 1, None]
        v = ndi.map_coordinates(a, [ys, xs], order=1, mode="nearest").reshape(n, len(s))
        prof.append(np.minimum.accumulate(v, axis=1))
    centre = np.maximum(prof[0][:, 0], 1e-3)
    return ((prof[0].sum(1) + prof[1].sum(1) - prof[0][:, 0]) * 0.5) / np.minimum(centre, 1.0), centre, sm


def line_stats(a, k, visible, edge_dist):
    """line-layer measurements from the pixels. a: alpha normalised to the layer's strength; visible: not hidden by a nearer part; edge_dist: px to the part's shape or colour edge.
    Mass ink (spot blacks) is excluded so the line statistics describe lines."""
    ink = a > LINE_ALPHA
    if int(ink.sum()) < 8: return None
    grain = int(np.ceil(1.2 * k))
    closed = ndi.binary_closing(ink, structure=cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grain + 1, 2 * grain + 1)).astype(bool))
    porosity = float((closed & ~ink).sum()) / max(float(closed.sum()), 1.0)
    if porosity > POROSITY_MAX:      # a grainy dry line: measure the stroke, not the paper tooth
        a = cv2.GaussianBlur(a, (0, 0), max(0.6 * k, 0.8)); ink = a > LINE_ALPHA * 0.8
    dt = ndi.distance_transform_edt(ink)
    sk0 = skeletonize(ink)
    if not sk0.any(): return None
    hw = float(np.median(dt[sk0]))
    sk = sk0 & (dt <= max(2.4 * hw, hw + 1.5))
    H, W = a.shape
    brs = prune_spurs(trace_branches(sk), dt, H, W)
    res = {"skeleton": sk, "dt": dt, "hw": hw, "branches": brs, "ink": ink, "porosity": porosity, "grainy": porosity > POROSITY_MAX}
    rows = []
    for b in brs:
        p = b["pts"]
        if len(p) < 3: continue
        xi, yi = p[:, 0].astype(int), p[:, 1].astype(int)
        w_px, centre, sm = section_widths(a, p, dt[yi, xi]); b["c"] = sm
        s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))]); Lp = float(s[-1])
        b["w"] = w_px; b["s"] = s; b["len_px"] = Lp
        med = float(np.median(w_px))
        cut = max(1.5 * med, 2.0)
        mid = (s > (0.1 * Lp if b["free"][0] else cut)) & (s < Lp - (0.1 * Lp if b["free"][1] else cut))
        body = w_px[mid] if mid.sum() >= 8 else w_px
        bmed = float(np.median(body)) or 1e-6
        b["med_u"] = bmed / k; b["len_u"] = Lp / k
        cb = centre[mid] if mid.sum() >= 8 else centre
        b["var_cv"] = float(np.std(ndi.gaussian_filter1d(body, max(1.0, 0.5 * bmed), mode="nearest"))) / bmed      # all variation along the stroke
        # width wobble: variation at wavelengths of a few line widths; slower is the hand's pressure, faster is resolution
        low = ndi.gaussian_filter1d(body, max(1.0, 0.75 * bmed), mode="nearest"); band = low - ndi.gaussian_filter1d(body, max(1.5, 4.0 * bmed), mode="nearest")
        b["rough"] = float(np.std(band)) / bmed
        fine = body - low
        b["dab"], b["dab_amp"], b["dab_prom"] = _dab_peak(fine, cb, bmed) if bmed >= DAB_MIN_W_PX else (False, 0.0, 0.0)
        ed = edge_dist[yi, xi]
        b["outline"] = float(np.mean(ed <= max(2.0 * hw, 1.5))) >= 0.6
        tips = []
        for side in (0, 1):
            if not b["free"][side]: tips.append(None); continue
            x, y = int(p[0 if side == 0 else -1][0]), int(p[0 if side == 0 else -1][1])
            if not visible[y, x] or x < 3 or y < 3 or x >= W - 3 or y >= H - 3: tips.append(None); continue
            if b["len_u"] < max(8.0, 6.0 * bmed / k): tips.append(None); continue     # a fragment has no meaningful end
            sel = s <= 0.08 * Lp if side == 0 else s >= 0.92 * Lp
            tip_px = float(w_px[sel].min() if sel.any() else w_px[0 if side == 0 else -1])
            tips.append(min(tip_px / bmed, 0.0 if tip_px <= 1.5 else 1e9))    # at a pixel or two wide the width floor is the antialiasing: that end has tapered as far as this resolution can show
        b["tips"] = tips
        rows.append(b)
    res["rows"] = rows
    return res


def _dab_peak(fine, centre, bmed):
    """dabs show as a periodic ripple along the stroke: the width (and the alpha on the centre line) at one wavelength between about a quarter and one and a half line widths"""
    best = (False, 0.0, 0.0)
    if len(fine) < 16: return best
    for sig, scale in ((fine, bmed), (centre - ndi.gaussian_filter1d(centre, max(1.0, 0.75 * bmed), mode="nearest"), 1.0)):
        win = np.hanning(len(sig)); X = np.abs(np.fft.rfft(sig * win)); f = np.fft.rfftfreq(len(sig))
        lo, hi = 1.0 / max(1.5 * bmed, 6.0), 1.0 / max(0.25 * bmed, 4.0)
        band = (f >= lo) & (f <= hi)
        if band.sum() < 4: continue
        i = int(np.argmax(X[band])); Xb = X[band]
        amp = 2.0 * float(Xb[i]) / float(win.sum()) / scale
        prom = float(Xb[i]) / max(float(np.median(Xb)), 1e-9)
        if amp * prom > best[1] * best[2]: best = (amp >= DAB_AMP and prom >= DAB_PROMINENCE, amp, prom)
    return best


# ===================================================================== per-part measurements with construction
def part_masks(C, parts):
    """canvas maps: the topmost part whose construction includes each pixel (owner) and the topmost part with paint there (top); background parts own nothing"""
    owner = np.full((C.H, C.W), -1, np.int32); top = owner.copy()
    for p in parts:
        if p.is_bg: continue
        if p.shape is not None:
            x0, y0, x1, y1 = p.box; owner[y0:y1, x0:x1] = np.where(p.shape, p.index, owner[y0:y1, x0:x1])
        for lay in p.layers:
            x0, y0, x1, y1 = lay.box; a = lay.a if lay.clip_a is None else lay.a * lay.clip_a
            top[y0:y1, x0:x1] = np.where(a > 0.5, p.index, top[y0:y1, x0:x1])
    return owner, top


def _lay_alpha(lay, box):
    a = lay.a if lay.clip_a is None else lay.a * lay.clip_a
    return _paste(a, lay.box, box)


def coverage(C, p, owner, top):
    """paint against the part's shape. Only what can be seen counts: paint hidden under a nearer part is the usual trap, not a defect"""
    k = C.k; box = p.box; x0, y0, x1, y1 = box; M = p.shape
    tol = C.tol(EDGE_TOL_U, EDGE_TOL_PX)
    flats = [l for l in p.layers if l.role == "flat"]
    if not flats: return None
    F = np.zeros(M.shape, np.float32)
    for l in flats: F = np.maximum(F, _lay_alpha(l, box))
    oth = np.zeros(M.shape, np.float32); ink = np.zeros(M.shape, np.float32)
    for l in p.layers:
        if l.role in ("shade", "light"): oth = np.maximum(oth, _lay_alpha(l, box))
        if l.role == "line": ink = np.maximum(ink, _lay_alpha(l, box))
    above = (top[y0:y1, x0:x1] > p.index)
    Dout = ndi.distance_transform_edt(~M); Din = ndi.distance_transform_edt(M)
    paint = (F > 0.5) | (oth > 0.12)
    ownr = owner[y0:y1, x0:x1]
    far = (Dout > tol) & ~above
    outside = paint & far & ((ownr == -1) | (ownr == p.index))
    bleed = paint & far & (ownr != -1) & (ownr != p.index)
    gap = M & (Din > tol) & (F < 0.5) & (ink < 0.3) & ~above
    A = lambda m: float(m.sum()) / (k * k)
    vis = ~above
    Pf = (F > 0.5)
    iou = float((Pf & M & vis).sum()) / max(float(((Pf | M) & vis).sum()), 1.0)
    band = (Dout <= tol) & (Din <= tol)         # the edge band is antialiasing, so the IoU that decides does not depend on the shape's size
    iou_core = float((Pf & M & vis & ~band).sum()) / max(float(((Pf | M) & vis & ~band).sum()), 1.0)
    out_px, out_at, out_n = _worst(outside); gap_px, gap_at, gap_n = _worst(gap); ble_px, ble_at, ble_n = _worst(bleed)
    gdepth = float(Din[gap].max()) / k if gap.any() else 0.0
    odepth = float(Dout[outside].max()) / k if outside.any() else 0.0
    res = {"iou": _r(iou), "iou_core": _r(iou_core), "outside_area": _r(A(outside), 1), "outside_worst_area": _r(out_px / (k * k), 1), "outside_max_dist": _r(odepth, 2),
           "gap_area": _r(A(gap), 1), "gap_worst_area": _r(gap_px / (k * k), 1), "gap_max_depth": _r(gdepth, 2), "gap_regions": gap_n,
           "bleed_area": _r(A(bleed), 1), "bleed_worst_area": _r(ble_px / (k * k), 1)}
    amin = max(AREA_MIN_U2 * k * k, 4)
    lname = flats[0].name
    if out_px >= amin:
        at = C.units(out_at, box); C.add_heat("PX_PAINT_OUTSIDE", outside, box, 1)
        C.problem("PX_PAINT_OUTSIDE", f"{p.name}/{lname} at {at[0]:.0f},{at[1]:.0f}", f"{res['outside_area']} sq units of paint outside the shape ({out_n} patches, largest {res['outside_worst_area']}, up to {res['outside_max_dist']} units off)",
                  "erase the stray paint, or clip the layer to its flat", at=at)
    if gap_px >= amin:
        at = C.units(gap_at, box); C.add_heat("PX_GAP", gap, box, 1)
        C.problem("PX_GAP", f"{p.name}/{lname} at {at[0]:.0f},{at[1]:.0f}", f"{res['gap_area']} sq units inside the shape not painted ({gap_n} regions, largest {res['gap_worst_area']}, up to {res['gap_max_depth']} units deep)", "paint the flat to the construction edge", at=at)
    if ble_px >= amin:
        at = C.units(ble_at, box); C.add_heat("PX_BLEED", bleed, box, 1)
        who = p.name
        C.problem("PX_BLEED", f"{p.name}/{lname} at {at[0]:.0f},{at[1]:.0f}", f"{res['bleed_area']} sq units of {who}'s paint lies in another part's region and is visible", "erase the overrun, or reorder the parts", at=at)
    if iou_core < IOU_MIN and (gap_px >= amin or out_px >= amin or ble_px >= amin or float(M.sum()) / (k * k) >= 40):
        where = f"{p.name}/{lname}"
        C.problem("PX_COVERAGE_LOW", where, f"coverage IoU {iou_core:.3f} (edge band excluded) against the construction, under {IOU_MIN} (see the outside and gap numbers)", "repaint the flat against its construction")
    return res


def ink_vs_construction(C, p, lay, ls, F):
    """line layer against its construction. `F` is the part's flat alpha in the part box"""
    k = C.k; box = p.box; x0, y0, x1, y1 = box
    r = None if not lay.cid else C.resolved(lay.cid)
    if r is None or not (r[0] or r[1]): return None
    geoms, strokes = r
    has_strokes = bool(strokes)
    rings = list(strokes) if has_strokes else []
    closed = [False] * len(rings)
    if not has_strokes:
        for g in geoms:
            for ring in geom_rings(g): rings.append(ring); closed.append(True)
    if not rings: return None
    px = lambda q: q * k - 0.5 - (x0, y0)
    H, W = F.shape
    rmask = np.zeros((H, W), np.uint8)
    sampled = []
    for poly, cl in zip(rings, closed):
        q, Lp = resample(poly, 0.5)
        if len(q) < 2: continue
        sampled.append((q, Lp, cl))
        cv2.polylines(rmask, [np.round(px(q) * 16).astype(np.int32)[:, None, :]], cl, 255, 1, lineType=cv2.LINE_8, shift=4)
    if not sampled or not rmask.any(): return None
    D_ref = ndi.distance_transform_edt(rmask == 0)
    sk = ls["skeleton"]; hw = ls["hw"]; w_u = 2.0 * hw / k
    above = (C.top_map[y0:y1, x0:x1] > p.index)
    vis = ~above
    band = max(BAND_MIN_U * k, 2.0 * (2.0 * hw))
    from scipy.spatial import cKDTree
    tree = cKDTree(np.vstack([resample(poly, 0.25)[0] for poly in rings]))
    sel = sk & vis
    cpts = []                      # centre of each measured branch, in units, with its visibility and pixel
    keep = np.zeros(sk.shape, bool)
    for b in ls["rows"]:
        pp = b["pts"].astype(int); xs, ys = pp[:, 0], pp[:, 1]
        if not has_strokes and not (float(np.mean(D_ref[ys, xs] <= band)) >= 0.7 and b["len_u"] >= 8.0): continue    # with a shape-only construction, a fold line that wanders near the edge is not a drifted outline
        v = vis[ys, xs]
        if v.any(): cpts.append((np.column_stack([xs[v], ys[v]]), (b["c"][v] + 0.5 + (x0, y0)) / k)); keep[ys[v], xs[v]] = True
    sel = keep
    interior_px = int((sk & vis & (D_ref > band)).sum()) if not has_strokes else 0
    if not sel.any() and not cpts: return {"deviation": None, "note": "no visible ink near the construction curve"}
    d = tree.query(np.vstack([c[1] for c in cpts]))[0] if cpts else np.zeros(0)
    if not len(d): return {"deviation": None, "note": "no visible ink branch follows the construction"}
    d_arr = np.zeros(sk.shape, np.float32); i0 = 0
    for ij, _c in cpts:
        d_arr[ij[:, 1], ij[:, 0]] = d[i0:i0 + len(ij)]; i0 += len(ij)
    res = {"has_strokes": has_strokes, "deviation": {"mean": _r(d.mean()), "p95": _r(np.percentile(d, 95)), "max": _r(d.max())}, "interior_ink_u": _r(interior_px / k, 1), "line_width_u": _r(w_u)}
    # continuity: walk the construction, in order, asking where the ink is
    ink = ls["ink"]; Dink = ndi.distance_transform_edt(~ink)
    allow = C.tol(BREAK_ALLOW_U)
    pf = F > 0.5
    edge = pf & ~ndi.binary_erosion(pf, structure=S8)
    Dedge = ndi.distance_transform_edt(~edge) if edge.any() else None
    Dshape = None
    if p.shape is not None:
        se = p.shape & ~ndi.binary_erosion(p.shape, structure=S8); Dshape = ndi.distance_transform_edt(~se)
    skd, sk_idx = ndi.distance_transform_edt(~sk, return_indices=True)
    all_breaks = []; all_det = []; uninked = 0.0; total = 0.0
    step = 0.5
    for q, Lp, cl in sampled:
        qx = np.clip(np.round(px(q)).astype(int), [0, 0], [W - 1, H - 1])
        ix, iy = qx[:, 0], qx[:, 1]
        visS = vis[iy, ix]
        ok = Dink[iy, ix] <= allow
        # free ends of an open path may taper off before the curve ends
        if not cl:
            n = len(q); skipn = int(max(0.08 * Lp, 1.5 * w_u) / step)
            visS = visS.copy(); visS[:skipn] = False; visS[n - skipn:] = False
        total += float(visS.sum()) * step
        runs = _bad_runs(~ok & visS, cl, gap_ok=~visS)
        L_all = Lp * (float(visS.sum()) / max(len(visS), 1))
        min_break = max(BREAK_MIN_U, 1.5 * w_u) * (3.0 if ls["grainy"] else 1.0)     # a dry line's tooth opens short gaps that are not breaks
        for s0, s1, ln in runs:
            uninked += ln * step
            if (ln * step) < min_break: continue
            if not has_strokes and ln * step > 0.45 * max(L_all, 1): continue   # a long uninked stretch of a shape outline is a lost edge, not a break
            mid = (s0 + (ln // 2)) % len(q)
            all_breaks.append((ln * step, q[mid]))
        # detachment: where ink lies near this stretch of the curve, is that ink on the colour edge?
        if Dedge is None: continue
        if not cl and p.shape is not None and float(np.median(Dshape[iy, ix])) / k > w_u / 2.0 + DETACH_TOL_U: continue          # this stroke runs inside the shape: an interior line, not the colour's edge
        if not cl and p.shape is None and float(np.median(Dedge[iy, ix])) / k > w_u / 2.0 + DETACH_TOL_U: continue
        near = skd[iy, ix] <= band
        qi_y, qi_x = sk_idx[0][iy, ix], sk_idx[1][iy, ix]
        off = Dedge[qi_y, qi_x] / k
        ed_s = Dedge[iy, ix] / k
        allow_det = w_u / 2.0 + DETACH_TOL_U
        cand = near & (off > allow_det) & visS & (ed_s <= band / k * 1.5)
        for s0, s1, ln in _bad_runs(cand, cl, gap_ok=np.zeros_like(cand)):
            if ln * step < max(DETACH_RUN_U, 2.5 * w_u): continue
            mid = (s0 + (ln // 2)) % len(q)
            idx = np.arange(s0, s0 + ln) % len(q)
            all_det.append((ln * step, float(off[idx].max()), q[mid]))
    res["uninked_len_u"] = _r(uninked, 1); res["path_len_u"] = _r(total, 1)
    res["breaks"] = [{"len": _r(b[0], 1), "at": [_r(b[1][0], 1), _r(b[1][1], 1)]} for b in sorted(all_breaks, key=lambda v: -v[0])[:8]]
    res["detached"] = [{"len": _r(b[0], 1), "max_off": _r(b[1], 2), "at": [_r(b[2][0], 1), _r(b[2][1], 1)]} for b in sorted(all_det, key=lambda v: -v[0])[:8]]
    res["worst_break_u"] = _r(max((b[0] for b in all_breaks), default=0.0), 1); res["worst_detach_u"] = _r(max((b[0] for b in all_det), default=0.0), 1)
    # problems
    dev = res["deviation"]
    if dev["p95"] > DRIFT_P95_U or dev["max"] > DRIFT_MAX_U:
        bad = sel & (d_arr > max(DRIFT_P95_U, 0.5))
        at = _worst(bad)[1]; at = C.units(at, box) if at else None
        C.add_heat("PX_INK_DRIFT", ndi.binary_dilation(bad, iterations=2), box, 1)
        C.problem("PX_INK_DRIFT", f"{p.name}/{lay.name}" + (f" at {at[0]:.0f},{at[1]:.0f}" if at else ""), ("" if has_strokes else "ink is off its shape outline (a shape-only construction does not declare the ink path, so WARN): ") + f"ink is off its construction curve: mean {dev['mean']}, p95 {dev['p95']}, max {dev['max']} units (limits p95 {DRIFT_P95_U}, max {DRIFT_MAX_U})", "redraw the stroke on the curve; the line is the curve, not near it", "FAIL" if has_strokes else "WARN", at=at)
    if all_breaks:
        b = max(all_breaks, key=lambda v: v[0]); at = (float(b[1][0]), float(b[1][1])); sev = "FAIL" if has_strokes else "WARN"
        _heat_at(C, "PX_INK_BREAK", box, at, b[0])
        note = "" if has_strokes else " (construction is a shape outline, so a break cannot be told from a deliberate lost edge: WARN)"
        C.problem("PX_INK_BREAK", f"{p.name}/{lay.name} at {at[0]:.0f},{at[1]:.0f}", f"{len(all_breaks)} breaks along the line, the longest {b[0]:.1f} units with no ink on the path{note}", "continue the stroke across the gap", sev, at=at)
    if all_det:
        b = max(all_det, key=lambda v: v[0]); at = (float(b[2][0]), float(b[2][1]))
        _heat_at(C, "PX_INK_DETACHED", box, at, b[0])
        C.problem("PX_INK_DETACHED", f"{p.name}/{lay.name} at {at[0]:.0f},{at[1]:.0f}", f"ink leaves the colour edge for {b[0]:.1f} units, up to {b[1]:.2f} units off it (allowance {w_u / 2 + DETACH_TOL_U:.2f}): the line and the colour no longer agree", "move the line back onto the colour edge, or repaint the colour to the line", at=at)
    return res


def _heat_at(C, code, box, at, r_u):
    """a disc on the heatmap where a path-based defect is, radius from its length"""
    if not C.want_heat: return
    k = C.k; r = int(max(6, min(120, r_u * k * 0.6)))
    cx, cy = int(at[0] * k), int(at[1] * k)
    x0, y0, x1, y1 = max(cx - r, 0), max(cy - r, 0), min(cx + r + 1, C.W), min(cy + r + 1, C.H)
    if x1 <= x0 or y1 <= y0: return
    yy, xx = np.ogrid[y0 - cy:y1 - cy, x0 - cx:x1 - cx]; m = xx * xx + yy * yy <= r * r
    C.add_heat(code, m, (x0, y0, x1, y1), 1)


def _bad_runs(bad, cyclic, gap_ok):
    """runs of True, in order, as (start, end_exclusive, length). A run keeps going across samples that do not count (gap_ok). Cyclic runs wrap"""
    n = len(bad)
    if n == 0 or not bad.any(): return []
    state = bad | gap_ok
    runs = []
    i = 0; start_at = 0
    if cyclic and state.all(): return [(0, n, int(bad.sum()))]
    if cyclic and state[0]:      # rotate so a run does not straddle the seam
        start_at = int(np.argmin(state))
        state = np.roll(state, -start_at); bad = np.roll(bad, -start_at)
    while i < n:
        if not state[i]: i += 1; continue
        j = i
        while j < n and state[j]: j += 1
        c = int(bad[i:j].sum())
        if c:
            first = i + int(np.argmax(bad[i:j])); last = j - int(np.argmax(bad[i:j][::-1]))
            runs.append(((first + start_at) % n, (last + start_at) % n, int(last - first)))
        i = j
    return runs


# ===================================================================== no-construction measurements
def judge_lines(C, p, lay, ls):
    rows = ls["rows"]; k = C.k; box = p.box
    if not rows: return None
    long_ = [b for b in rows if b["len_u"] >= max(LONG_BRANCH_U, 12 * b["med_u"])]
    L_long = sum(b["len_u"] for b in long_)
    def wmed(bs):
        if not bs: return None
        v = np.asarray([[b["med_u"], b["len_u"]] for b in bs]); o = np.argsort(v[:, 0]); c = np.cumsum(v[o, 1])
        return float(v[o, 0][np.searchsorted(c, c[-1] / 2)])
    outline = [b for b in rows if b["outline"]]; interior = [b for b in rows if not b["outline"]]
    w_o = wmed(outline); w_i = wmed(interior)
    detail = [b for b in interior if w_o and b["len_u"] < 15 * w_o]; proper = [b for b in interior if not (w_o and b["len_u"] < 15 * w_o)]
    w_d = wmed(detail); w_ip = wmed(proper)
    tips = [t for b in rows for t in b["tips"] if t is not None]
    blunt = [t for t in tips if t > TIP_BLUNT_RATIO]
    res = {"grainy": ls["grainy"], "porosity": _r(ls["porosity"], 3), "branches": len(rows), "length_u": _r(sum(b["len_u"] for b in rows), 1), "outline_width": _r(w_o, 2), "interior_width": _r(w_ip if w_ip is not None else w_i, 2), "detail_width": _r(w_d, 2),
           "interior_over_outline": _r((w_ip or w_i) / w_o, 3) if w_o and (w_ip or w_i) else None, "detail_over_outline": _r(w_d / w_o, 3) if w_o and w_d else None,
           "free_ends": len(tips), "tapered_free_ends": len(tips) - len(blunt), "taper_share": _r((len(tips) - len(blunt)) / len(tips), 3) if tips else None}
    if long_:
        uni = [b for b in long_ if b["var_cv"] < UNIFORM_CV]
        wob = [b for b in long_ if b["rough"] > ROUGH_MAX]
        dab = [b for b in long_ if b["dab"]]
        share = lambda bs: sum(b["len_u"] for b in bs) / max(L_long, 1e-6)
        res.update({"long_branches": len(long_), "long_length_u": _r(L_long, 1), "uniform_share": _r(share(uni), 3), "wobble_share": _r(share(wob), 3), "dab_share": _r(share(dab), 3),
                    "var_cv_median": _r(np.median([b["var_cv"] for b in long_]), 4), "rough_median": _r(np.median([b["rough"] for b in long_]), 4), "rough_max": _r(max(b["rough"] for b in long_), 4),
                    "dab_amp_max": _r(max(b["dab_amp"] for b in long_), 4), "dab_prom_max": _r(max(b["dab_prom"] for b in long_), 2)})
        def mark(code, bs):
            for b in bs:
                ctx = np.zeros((box[3] - box[1], box[2] - box[0]), bool); pts = b["pts"].astype(int); ctx[pts[:, 1], pts[:, 0]] = True
                C.add_heat(code, ndi.binary_dilation(ctx, iterations=3), box, 1)
        def first_at(bs): q = bs[0]["pts"][len(bs[0]["pts"]) // 2]; return C.units(q, box)
        grainy = ls["grainy"]
        if not grainy and L_long >= 2 * LONG_BRANCH_U and share(uni) >= LINE_SHARE:
            at = first_at(uni); mark("PX_LINE_UNIFORM", uni)
            C.problem("PX_LINE_UNIFORM", f"{p.name}/{lay.name} at {at[0]:.0f},{at[1]:.0f}", f"{share(uni) * 100:.0f}% of long line length has mechanically even width (variation under {UNIFORM_CV})", "vary the pressure along the stroke", at=at)
        if not grainy and share(wob) >= LINE_SHARE and L_long >= LONG_BRANCH_U:
            at = first_at(wob); mark("PX_LINE_WOBBLE", wob)
            C.problem("PX_LINE_WOBBLE", f"{p.name}/{lay.name} at {at[0]:.0f},{at[1]:.0f}", f"{share(wob) * 100:.0f}% of long line length wobbles in width (high-frequency variation above {ROUGH_MAX} of the width)", "steady the hand: stabilise the stroke or drop its size jitter", at=at)
        if not grainy and share(dab) >= DAB_SHARE and L_long >= LONG_BRANCH_U:
            at = first_at(dab); mark("PX_DAB_STAMPING", dab)
            C.problem("PX_DAB_STAMPING", f"{p.name}/{lay.name} at {at[0]:.0f},{at[1]:.0f}", f"{share(dab) * 100:.0f}% of long line length shows a periodic ripple from individual dabs", "reduce the brush's spacing (0.1 or less) or soften the dab", at=at)
    if not ls["grainy"]: C.tip_pool += [(p.name, lay.name, t, C.units(b["pts"][0 if i == 0 else -1], box), box, b["pts"][0 if i == 0 else -1]) for b in rows for i, t in enumerate(b["tips"]) if t is not None]
    r_ = res["interior_over_outline"]
    if r_ is not None and sum(b["len_u"] for b in outline) >= 40 and sum(b["len_u"] for b in proper or interior) >= 40 and not (WEIGHT_BAND[0] <= r_ <= WEIGHT_BAND[1]):
        C.problem("PX_WEIGHT_HIERARCHY", f"{p.name}/{lay.name}", f"interior line is {r_:.2f} of the outline's width; finished figures run {WEIGHT_INTERIOR} (band {WEIGHT_BAND[0]}-{WEIGHT_BAND[1]} is estimated)", "reweight: outline heaviest, interior lighter, detail lightest", "WARN")
    return res


def edge_softness(C, p, lay, box):
    """rise distance of every edge pixel of this layer, in units, antialiasing removed. A clipped layer's clip edge is not its own edge. A line a few pixels wide has no measurable edge profile"""
    k = C.k; a = _paste(lay.a, lay.box, box); ax = _norm_alpha(a)
    inside = ax > 0.5
    if inside.sum() < 16: return None
    if lay.role == "line":
        dti = ndi.distance_transform_edt(inside)
        if 2.0 * float(np.median(dti[inside])) < 4.0: return None
    edge = inside & ~ndi.binary_erosion(inside, structure=S8)
    if lay.clip_a is not None:
        base = _paste(lay.clip_a, lay.box, box) > 0.5
        edge &= ndi.binary_erosion(base, iterations=max(2, int(round(1.5 * k))))
    H, W = ax.shape
    edge[:2, :] = False; edge[-2:, :] = False; edge[:, :2] = False; edge[:, -2:] = False
    n = int(edge.sum())
    if n < 12: return None
    a8 = ax.astype(np.float32)
    gx = cv2.Sobel(a8, cv2.CV_32F, 1, 0, ksize=3) / 8.0; gy = cv2.Sobel(a8, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    g = np.hypot(gx, gy)
    r_ = max(4, int(6 * k)); ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_ + 1, 2 * r_ + 1))
    contrast = cv2.dilate(a8, ker) - cv2.erode(a8, ker)     # the edge's own height, so a 15% step in a glaze reads as a crisp step, not a soft ramp
    v = np.maximum(contrast[edge] / np.maximum(g[edge], 1e-3) - RISE_AA_PX, 0.0) / k
    res = {"edge_len_u": _r(n / k, 1), "rise_median": _r(np.median(v), 3), "rise_p90": _r(np.percentile(v, 90), 3), "soft_share": _r(float((v >= SOFT_MIN_U).mean()), 3), "crisp_share": _r(float((v <= CRISP_MAX_U).mean()), 3)}
    want = lay.edge
    if C.want_heat:
        rmap = np.zeros(edge.shape, np.float32); rmap[edge] = np.clip(v / (2 * max(CRISP_MAX_U, SOFT_MIN_U)), 0.02, 1)
        C.add_heat("SOFTNESS_MAP", ndi.binary_dilation(edge, iterations=1), box, ndi.maximum_filter(rmap, 3))
    wrong = None; msg = ""
    if want == "crisp":
        wr = v > CRISP_MAX_U; share = float(wr.mean())
        if share >= SOFT_SHARE: wrong = wr; msg = f"{share * 100:.0f}% of its edge length is soft (median rise {res['rise_median']:.2f} units, crisp is under {CRISP_MAX_U}); a {lay.role} meant to be crisp reads as mush"
    elif want == "soft":
        wr = v < SOFT_MIN_U; share = float(wr.mean())
        if share >= SOFT_SHARE: wrong = wr; msg = f"{share * 100:.0f}% of its edge length is hard (median rise {res['rise_median']:.2f} units, soft is over {SOFT_MIN_U}); an airbrushed {lay.role} should not have a stamped edge"
    if wrong is not None:
        pts = np.zeros(edge.shape, bool); pts[np.nonzero(edge)[0][wrong], np.nonzero(edge)[1][wrong]] = True
        at = _worst(pts)[1]; at = C.units(at, box)
        C.add_heat("PX_SOFTNESS_WRONG", ndi.binary_dilation(pts, iterations=2), box, 1)
        C.problem("PX_SOFTNESS_WRONG", f"{p.name}/{lay.name} at {at[0]:.0f},{at[1]:.0f}", msg + ("" if lay.edge_declared else f" ('{want}' is the {lay.role} role's default: set meta.edge to state the intent; undeclared roles only WARN)"), f"repaint with the brush the role calls for, or set meta.edge if '{want}' is wrong", "FAIL" if lay.edge_declared else "WARN", at=at)
    return res


def layer_artifacts(C, p, lay, box):
    k = C.k; a = _paste(lay.a, lay.box, box); rgb = _paste(lay.rgb, lay.box, box)
    ax = _norm_alpha(a); paint = ax > (LINE_ALPHA if lay.role == "line" else 0.5); res = {}
    area = float(paint.sum()) / (k * k)
    if area <= 0: return res
    # orphan specks
    lab, comps = _components(paint)
    small = S = max(SPECKLE_MAX_U2 * k * k, 4)
    sizes = [c[0] for c in comps]
    if sizes:
        big = lab > 0
        body = np.isin(lab, [i + 1 for i, s in enumerate(sizes) if s > small]) if any(s > small for s in sizes) else np.zeros(paint.shape, bool)
        orphans = big & ~body
        if body.any():
            dist = ndi.distance_transform_edt(~body)
            orphans &= dist > max(3.0 * k, 3.0)      # dust within 3 units of a stroke is its own broken-up taper, not an orphan
        n_orph = _components(orphans)[1]
        res["orphans"] = len(n_orph); res["orphan_area_u2"] = _r(float(orphans.sum()) / (k * k), 1)
        den = len(n_orph) / max(area / 1000.0, 0.05)
        res["orphans_per_1000u2"] = _r(den, 2)
        grain = False
        if lay.role == "line":
            dti = ndi.distance_transform_edt(paint)
            if 2.0 * float(np.percentile(dti[paint], 95)) < 3.0: grain = True      # a line a pixel or two wide breaks into dashes at any resolution; that is not orphaned paint
            r = int(np.ceil(1.2 * k)); closed = ndi.binary_closing(paint, structure=cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)).astype(bool))
            grain = grain or float((closed & ~paint).sum()) / max(float(closed.sum()), 1.0) > POROSITY_MAX
        if not grain and len(n_orph) >= 3 and den > SPECKLE_PER_1000:
            at = C.units(_worst(orphans)[1], box); C.add_heat("PX_SPECKLE", ndi.binary_dilation(orphans, iterations=2), box, 1)
            C.problem("PX_SPECKLE", f"{p.name}/{lay.name} at {at[0]:.0f},{at[1]:.0f}", f"{len(n_orph)} orphan fragments ({den:.1f} per 1000 sq units of paint)", "erase the fragments or connect them to the stroke", at=at)
    # pinholes in a flat
    if lay.role == "flat":
        filled = ndi.binary_fill_holes(paint); holes = filled & ~paint
        _, hc = _components(holes)
        tiny = [c for c in hc if c[0] <= max(HOLE_MAX_U2 * k * k, 6)]
        res["pinholes"] = len(tiny); res["pinhole_area_u2"] = _r(sum(c[0] for c in tiny) / (k * k), 1)
        if tiny:
            lab2 = ndi.label(holes, structure=S8)[0]
            tm = np.isin(lab2, [i + 1 for i, c in enumerate(hc) if c[0] <= max(HOLE_MAX_U2 * k * k, 6)])
            at = C.units(_worst(tm)[1], box); C.add_heat("PX_ALPHA_HOLE", ndi.binary_dilation(tm, iterations=2), box, 1)
            C.problem("PX_ALPHA_HOLE", f"{p.name}/{lay.name} at {at[0]:.0f},{at[1]:.0f}", f"{len(tiny)} pinholes in the flat ({res['pinhole_area_u2']} sq units)", "fill them; the backdrop shows through", at=at)
        # halo
        hal = halo_ring(C, a, rgb, None)
        if hal:
            res["halo_share"] = hal["share"]; res["halo_de_p95"] = hal["de_p95"]; res["halo_run_u"] = hal["run"]
            _report_halo(C, p, lay, hal, box)
    # banding, only where a gradient is meant to be
    if lay.role in ("shade", "light"):
        ban = stair_bands(np.round(a * 255).astype(np.int16), a > 0.02)          # raw alpha: a step that is invisible because the layer is faint is not banding
        res["band_steps_px"] = ban["px"]; res["band_max_steps"] = ban["max_steps"]
        if ban["hit"] is not None and ban["px"] >= STAIR_MIN_PX and ban["max_steps"] >= STAIR_MIN_STEPS:
            at = C.units(_worst(ban["hit"])[1], box); C.add_heat("PX_BANDING", ndi.binary_dilation(ban["hit"], iterations=2), box, 1)
            C.problem("PX_BANDING", f"{p.name}/{lay.name} at {at[0]:.0f},{at[1]:.0f}", f"gradient breaks into bands: staircase of {ban['max_steps']} steps, {ban['px']} step pixels", "blend with a softer brush or more flow steps; never stack flat bands", at=at)
    return res


def _report_halo(C, p, lay, hal, box):
    if hal["share"] >= HALO_SHARE and hal["run"] >= HALO_MIN_RUN_U:
        at = C.units(hal["at"], box); C.add_heat("PX_HALO", ndi.binary_dilation(hal["mask"], iterations=2), box, 1)
        C.problem("PX_HALO", f"{p.name}/{lay.name} at {at[0]:.0f},{at[1]:.0f}", f"{hal['share'] * 100:.0f}% of the edge carries a fringe (delta E p95 {hal['de_p95']:.1f} against the paint inside it, longest run {hal['run']:.1f} units)", "the edge colour differs from the paint: repaint the fringe or fix the clip", at=at)


def halo_ring(C, a, rgb, exclude):
    """an edge ring whose colour is not the colour just inside it: a pale or dark fringe at a clip or matte edge"""
    k = C.k; solid = a > 0.5
    if solid.sum() < 32: return None
    d_in = ndi.distance_transform_edt(solid)
    R1 = max(1.5, 0.8 * k); R2 = R1 + max(4.0, 4.0 * k)
    ring = (a > 0.05) & (d_in <= R1); core = solid & (d_in > R1 + 1) & (d_in <= R2)
    if exclude is not None: ring &= ~exclude; core &= ~exclude
    if ring.sum() < 8 or core.sum() < 8: return None
    L = _lab(rgb)
    win = int(R2 * 2) | 1
    wgt = cv2.blur(core.astype(np.float32), (win, win))
    means = np.dstack([cv2.blur(L[..., c] * core, (win, win)) for c in range(3)]) / np.maximum(wgt[..., None], 1e-5)
    usable = ring & (wgt > 1e-3)
    if usable.sum() < 8: return None
    de = np.linalg.norm((L - means)[usable], axis=1)
    hit = np.zeros(ring.shape, bool); hit[np.nonzero(usable)] = de >= HALO_DE
    px, at, _ = _worst(hit)
    return {"share": _r(float((de >= HALO_DE).mean()), 3), "de_p95": _r(np.percentile(de, 95), 2), "run": _r(px / k, 1), "mask": hit, "at": at}


def stair_bands(v, zone):
    """posterised gradient: runs of same-direction steps of a few 8-bit levels separated by flat plateaus; a smooth 8-bit gradient only ever steps by 1-2 levels"""
    H, W = v.shape; hit = np.zeros((H, W), bool); best = 0
    for axis in (0, 1):
        arr = v if axis == 0 else v.T
        for i in range(arr.shape[0]):
            line = arr[i]; d = np.diff(line.astype(int)); nz = np.flatnonzero(d)
            if len(nz) < STAIR_MIN_STEPS: continue
            steps = []           # (pos, jump): an antialiased jump spread over 1-2 pixels counts once
            j = 0
            while j < len(nz):
                pos = nz[j]; jump = int(d[pos]); m = j + 1
                while m < len(nz) and nz[m] - nz[m - 1] == 1 and np.sign(d[nz[m]]) == np.sign(jump): jump += int(d[nz[m]]); m += 1
                steps.append((int(nz[m - 1]), jump, int(pos))); j = m
            s = 0
            while s < len(steps):
                e = s + 1
                while e < len(steps) and np.sign(steps[e][1]) == np.sign(steps[s][1]) and STAIR_J[0] <= abs(steps[e][1]) <= STAIR_J[1] and STAIR_J[0] <= abs(steps[e - 1][1]) <= STAIR_J[1] and steps[e][2] - steps[e - 1][0] > STAIR_MIN_RUN_PX: e += 1
                n_ = e - s
                if n_ >= STAIR_MIN_STEPS and STAIR_J[0] <= abs(steps[s][1]) <= STAIR_J[1]:
                    best = max(best, n_)
                    for q in range(s, e):
                        pos = steps[q][0]
                        if zone is None or (zone[i, pos] if axis == 0 else zone[pos, i]):
                            if axis == 0: hit[i, pos] = True
                            else: hit[pos, i] = True
                s = e
    px = int(hit.sum())
    return {"px": px, "max_steps": best, "hit": hit if px else None}


# ===================================================================== palette and colour
def _palette_lab(st):
    """-> ([lab...] all tones, [(lab_a, lab_b)] allowed blends, ink lab)"""
    tones = []; fam = {}
    for name, ramp in st.pal.c.items():
        labs = []
        for t, hx in ramp.items():
            if isinstance(hx, str) and hx.startswith("#"):
                labs.append(_lab(np.asarray(pen._hex(hx), np.float32).reshape(1, 1, 3))[0, 0])
        fam[name] = labs; tones += labs
    ink = fam.get("ink", [])
    pairs = []
    for name, labs in fam.items():
        for i in range(len(labs)):
            for j in range(i + 1, len(labs)): pairs.append((labs[i], labs[j]))
            for q in ink:
                if name != "ink": pairs.append((labs[i], q))
    return tones, pairs


def palette_drift(C, p, lay, box, tones, pairs):
    if not tones: return None
    k = C.k; a = _paste(lay.a, lay.box, box); rgb = _paste(lay.rgb, lay.box, box)
    use = a >= 0.6
    if use.sum() < 16: return None
    q = np.clip(rgb[use] * 255 + 0.5, 0, 255).astype(np.uint32)
    code = (q[:, 0] << 16) | (q[:, 1] << 8) | q[:, 2]
    uniq, inv, cnt = np.unique(code, return_inverse=True, return_counts=True)
    urgb = np.column_stack([(uniq >> 16) & 255, (uniq >> 8) & 255, uniq & 255]).astype(np.float32).reshape(-1, 1, 3) / 255.0
    ulab = _lab(urgb).reshape(-1, 3)
    T = np.asarray(tones, np.float32)
    d = np.min(np.linalg.norm(ulab[:, None, :] - T[None, :, :], axis=2), axis=1)
    if lay.role in ("shade", "light") and pairs:
        a_, b_ = np.asarray([x[0] for x in pairs], np.float32), np.asarray([x[1] for x in pairs], np.float32)
        ab = b_ - a_; denom = np.maximum((ab * ab).sum(1), 1e-6)
        chunk = 512
        dseg = []
        for s in range(0, len(ulab), chunk):
            pt = ulab[s:s + chunk]
            t = np.clip(((pt[:, None, :] - a_[None, ...]) * ab[None, ...]).sum(2) / denom[None, ...], 0, 1)
            near = a_[None, ...] + t[..., None] * ab[None, ...]
            dseg.append(np.linalg.norm(pt[:, None, :] - near, axis=2).min(1))
        d = np.minimum(d, np.concatenate(dseg))
    dpx = d[inv]; bad = dpx > PALETTE_DE; share = float(bad.mean()); area = float(bad.sum()) / (k * k)
    res = {"palette_off_share": _r(share, 4), "palette_de_p95": _r(np.percentile(dpx, 95), 2), "palette_de_max": _r(dpx.max(), 2), "palette_off_area_u2": _r(area, 1)}
    if share >= PALETTE_SHARE and area >= PALETTE_MIN_U2:
        m = np.zeros(a.shape, bool); idx = np.nonzero(use); m[idx] = bad
        at = C.units(_worst(m)[1], box); C.add_heat("PX_PALETTE_DRIFT", ndi.binary_dilation(m, iterations=1), box, 1)
        C.problem("PX_PALETTE_DRIFT", f"{p.name}/{lay.name} at {at[0]:.0f},{at[1]:.0f}", f"{share * 100:.0f}% of the paint ({area:.0f} sq units) is more than delta E {PALETTE_DE} from the intended palette (p95 {res['palette_de_p95']})", "repaint in a palette colour, or palette_snap the layer", at=at)
    return res


def mud_check(C, p, comp_rgb, comp_a, owner, top):
    """muddy, over-blended areas: chroma lost beyond what the value change explains, against the part's own dominant flat colour (estimated: WARN)"""
    flats = [l for l in p.layers if l.role == "flat"]
    if not flats or p.is_bg: return None
    box = p.box; x0, y0, x1, y1 = box; k = C.k
    F = np.zeros((y1 - y0, x1 - x0), np.float32)
    for l in flats: F = np.maximum(F, _paste(l.a, l.box, box))
    vis = (F > 0.5) & (top[y0:y1, x0:x1] == p.index)
    if vis.sum() < 64: return None
    fl = flats[0]; sel = fl.a > 0.9
    if sel.sum() < 32: return None
    base = np.median(_lab(fl.rgb[sel].reshape(-1, 1, 3)).reshape(-1, 3), axis=0); Cb = float(np.hypot(base[1], base[2])); Lb = float(base[0])
    res = {"flat_chroma": _r(Cb, 1)}
    if Cb < MUD_MIN_CHROMA: return res
    ink = np.zeros(F.shape, np.float32)
    for l in p.layers:
        if l.role == "line": ink = np.maximum(ink, _lay_alpha(l, box))
    lab = _lab(comp_rgb[y0:y1, x0:x1])
    Cc = np.hypot(lab[..., 1], lab[..., 2]); Lc = lab[..., 0]
    expected = Cb * np.minimum(1.0, Lc / max(Lb, 1.0))
    mud = vis & (ink < 0.3) & (Cc < MUD_RATIO * expected) & (Lc > 18) & (Lc < 85) & (comp_a[y0:y1, x0:x1] > 0.9)
    frac = float(mud.sum()) / max(float(vis.sum()), 1.0)
    res["mud_share"] = _r(frac, 4)
    if frac >= MUD_MIN_SHARE and mud.any():
        at = C.units(_worst(mud)[1], box); C.add_heat("PX_MUD", ndi.binary_dilation(mud, iterations=1), box, 1)
        C.problem("PX_MUD", f"{p.name} at {at[0]:.0f},{at[1]:.0f}", f"{frac * 100:.0f}% of the part is grey mud: chroma under {MUD_RATIO} of what its value allows (estimated)", "stop over-blending: fewer strokes, or mix through a neighbouring hue", "WARN", at=at)
    return res


# ===================================================================== composite
def composite_checks(C, pm, parts, lays):
    k = C.k; straight = R.to_straight(pm); rgb = straight[..., :3]; a = pm[..., 3]
    res = {}
    fg = a > 0.5
    if not fg.any(): return res, rgb, a
    box = _bbox(fg, int(max(8, 8 * k)))
    x0, y0, x1, y1 = box; crop_a = a[y0:y1, x0:x1]; crop_rgb = rgb[y0:y1, x0:x1]
    solid = crop_a > 0.5
    ink = np.zeros(solid.shape, bool)
    for l in lays:
        if l.role == "line": ink |= _paste((l.a > 0.2).astype(np.uint8), l.box, box, 0).astype(bool)
    # pinholes in the silhouette
    holes = ndi.binary_fill_holes(solid) & ~solid
    _, hc = _components(holes)
    tiny_lim = max(HOLE_MAX_U2 * k * k, 6)
    tiny = [c for c in hc if c[0] <= tiny_lim]
    worst_hole = max((c[0] for c in tiny), default=0) / (k * k)
    res["silhouette_pinholes"] = len(tiny); res["silhouette_pinhole_area_u2"] = _r(sum(c[0] for c in tiny) / (k * k), 1); res["silhouette_pinhole_worst_u2"] = _r(worst_hole, 2)
    if worst_hole >= max(COMPOSITE_HOLE_U2, 4.0 / (k * k)):
        tl = ndi.label(holes, structure=S8)[0]; tm = np.isin(tl, [i + 1 for i, c in enumerate(hc) if c[0] <= tiny_lim]); at = C.units(_worst(tm)[1], box)
        C.add_heat("PX_ALPHA_HOLE", ndi.binary_dilation(tm, iterations=2), box, 1)
        C.problem("PX_ALPHA_HOLE", f"composite at {at[0]:.0f},{at[1]:.0f}", f"{len(tiny)} pinholes show through the figure ({res['silhouette_pinhole_area_u2']} sq units, the worst {worst_hole:.1f}); limit is estimated", "paint them shut on the layer that should cover them", "WARN", at=at)
    # orphans outside the silhouette body
    lab, comps = _components(solid)
    sizes = [c[0] for c in comps]
    if sizes and max(sizes) > max(SPECKLE_MAX_U2 * k * k, 4):
        big = np.isin(lab, [i + 1 for i, s in enumerate(sizes) if s > max(SPECKLE_MAX_U2 * k * k, 4)])
        orph = solid & ~big
        if big.any():
            dist = ndi.distance_transform_edt(~big)
            orph &= dist > max(2.0 * k, 2.0)
        res["silhouette_orphans"] = len(_components(orph)[1])
    hal = halo_ring(C, crop_a, crop_rgb, ndi.binary_dilation(ink, iterations=int(max(3, 2 * k))))
    if hal: res["halo_share"] = hal["share"]; res["halo_de_p95"] = hal["de_p95"]; res["halo_run_u"] = hal["run"]
    if hal and hal["share"] >= HALO_SHARE and hal["run"] >= HALO_MIN_RUN_U:
        at = C.units(hal["at"], box); C.add_heat("PX_HALO", ndi.binary_dilation(hal["mask"], iterations=2), box, 1)
        C.problem("PX_HALO", f"composite at {at[0]:.0f},{at[1]:.0f}", f"{hal['share'] * 100:.0f}% of the silhouette edge carries a fringe (delta E p95 {hal['de_p95']:.1f})", "repaint the fringe, or fix the clip", at=at)
    L8 = np.round(_lab(crop_rgb)[..., 0] * 2.55).astype(np.int16)
    ban = stair_bands(L8, solid)
    res["band_steps_px"] = ban["px"]; res["band_max_steps"] = ban["max_steps"]
    if ban["hit"] is not None and ban["px"] >= STAIR_MIN_PX * 2 and ban["max_steps"] >= STAIR_MIN_STEPS:
        at = C.units(_worst(ban["hit"])[1], box); C.add_heat("PX_BANDING", ndi.binary_dilation(ban["hit"], iterations=2), box, 1)
        C.problem("PX_BANDING", f"composite at {at[0]:.0f},{at[1]:.0f}", f"gradient breaks into bands on the composite: staircase of {ban['max_steps']} steps, {ban['px']} step pixels", "blend with a softer brush, more flow steps, never stacked flat bands", at=at)
    return res, rgb, a


# ===================================================================== the run
def pixel_hash(st, frame=None):
    pm = R.composite(st, frame)
    return hashlib.sha256(np.round(pm * 255).astype(np.uint8).tobytes()).hexdigest()


def analyse(st, frame=None, want_heat=True):
    """-> report dict with problems, measurements and (when want_heat) the heat arrays. Reads pixels only; nothing is written"""
    C = Ctx(st, frame, want_heat)
    lays, mode, unlabeled = collect(st, frame)
    if not lays:
        return {"result": "PASS", "no_op": True, "mode": "none", "problems": [], "parts": {}, "composite": {}, "skipped": [], "heat": {}, "ctx": C}
    parts = build_parts(C, lays)
    any_shape = any(p.shape is not None for p in parts)
    owner, top = part_masks(C, parts); C.top_map = top
    if unlabeled: C.skipped.append(f"{len(unlabeled)} raster layers declare no part and were not measured: {', '.join(unlabeled[:12])}")
    if mode == "blind": C.skipped.append("no layer declares meta.part: roles were guessed from names and pixels; " + ", ".join(_NEEDS_CONSTRUCTION) + " were not measured")
    tones, pairs = _palette_lab(st)
    if not tones: C.skipped.append("no palette: palette drift not measured")
    pm = R.composite(st, frame)
    comp, comp_rgb, comp_a = composite_checks(C, pm, parts, lays)
    out = {}
    for p in parts:
        if p.is_bg: C.skipped.append(f"{p.name}: treated as the background, not measured"); continue
        row = {"mode": "construction" if p.has_construction else "blind", "layers": {l.name: l.role for l in p.layers}}
        k = C.k; box = p.box; x0, y0, x1, y1 = box
        for cid in sorted(set(p.missing)):
            C.problem("PX_CONSTRUCTION_MISSING", f"{p.name}", f"meta.construction '{cid}' names no layer or item", "fix the id, or draw the hidden construction", "WARN")
        if p.shape is None and row["mode"] != "construction": C.skipped.append(f"{p.name}: no construction: " + ", ".join(_NEEDS_CONSTRUCTION))
        F = np.zeros((y1 - y0, x1 - x0), np.float32)
        for l in p.layers:
            if l.role == "flat": F = np.maximum(F, _lay_alpha(l, box))
        vis = top[y0:y1, x0:x1] <= p.index
        # colour edge used to tell outline ink from interior ink: the flat's edge, then the shape's, then the ink's own envelope
        if F.max() > 0.5: mask_e = F > 0.5
        elif p.shape is not None: mask_e = p.shape
        else: mask_e = None
        if p.shape is not None:
            row["coverage"] = coverage(C, p, owner, top)
        row["layer_measurements"] = {}
        for lay in p.layers:
            lm = {"role": lay.role}
            edge = edge_softness(C, p, lay, box)
            if edge: lm["edge"] = edge
            lm.update(layer_artifacts(C, p, lay, box))
            pdr = palette_drift(C, p, lay, box, tones, pairs)
            if pdr: lm.update(pdr)
            if lay.role == "line":
                a = _norm_alpha(_paste(lay.a, lay.box, box))
                if mask_e is not None: me = mask_e
                else:
                    me = ndi.binary_fill_holes(ndi.binary_closing(a > 0.5, structure=S8, iterations=int(max(2, 3 * k))))
                edge_m = me & ~ndi.binary_erosion(me, structure=S8)
                ed = ndi.distance_transform_edt(~edge_m) if edge_m.any() else np.full(me.shape, 1e6, np.float32)
                ls = line_stats(a, k, vis, ed)
                if ls:
                    lm["lines"] = judge_lines(C, p, lay, ls)
                    if lay.cid:
                        iv = ink_vs_construction(C, p, lay, ls, F)
                        if iv: lm["ink"] = iv
            if lay.role in ("shade", "light") and not p.is_bg:
                a2 = _norm_alpha(_paste(lay.a, lay.box, box))
                lsd = line_stats(a2, k, np.ones(a2.shape, bool), np.full(a2.shape, 1e6, np.float32))
                if lsd and not lsd["grainy"]:
                    longb = [b for b in lsd["rows"] if b["len_u"] >= max(LONG_BRANCH_U, 12 * b["med_u"])]
                    L_lb = sum(b["len_u"] for b in longb)
                    if longb:
                        ds = [b for b in longb if b["dab"]]; sh = sum(b["len_u"] for b in ds) / max(L_lb, 1e-6)
                        lm["dab_share"] = _r(sh, 3); lm["dab_amp_max"] = _r(max(b["dab_amp"] for b in longb), 4); lm["dab_prom_max"] = _r(max(b["dab_prom"] for b in longb), 2)
                        if sh >= DAB_SHARE:
                            q = ds[0]["pts"][len(ds[0]["pts"]) // 2]; at = C.units(q, box)
                            ctx = np.zeros(a2.shape, bool)
                            for b in ds:
                                pp = b["pts"].astype(int); ctx[pp[:, 1], pp[:, 0]] = True
                            C.add_heat("PX_DAB_STAMPING", ndi.binary_dilation(ctx, iterations=int(max(3, 2 * k))), box, 1)
                            C.problem("PX_DAB_STAMPING", f"{p.name}/{lay.name} at {at[0]:.0f},{at[1]:.0f}", f"{sh * 100:.0f}% of the stroke length of this {lay.role} layer shows a periodic ripple from individual dabs", "reduce the brush's spacing (0.1 or less)", at=at)
            row["layer_measurements"][lay.name] = lm
        mud = mud_check(C, p, comp_rgb, comp_a, owner, top)
        if mud: row["colour"] = mud
        out[p.name] = row
    # taper share is a statistic over the whole picture: per part there are too few free ends to mean anything (the books' 30-45% is per figure)
    tips = C.tip_pool; blunt_t = [q for q in tips if q[2] > TIP_BLUNT_RATIO]
    comp["free_ends"] = len(tips); comp["blunt_free_ends"] = len(blunt_t); comp["taper_share"] = _r((len(tips) - len(blunt_t)) / len(tips), 3) if tips else None
    if len(tips) >= MIN_FREE_ENDS and (len(tips) - len(blunt_t)) / len(tips) < TAPER_MIN_SHARE:
        first = blunt_t[0]; at = first[3]
        if C.want_heat:
            for q in blunt_t:
                cx, cy = int(q[3][0] * C.k), int(q[3][1] * C.k); r = int(max(3, 3 * C.k)); y0, x0 = max(cy - r, 0), max(cx - r, 0)
                C.add_heat("PX_TIP_BLUNT", np.ones((min(cy + r, C.H) - y0, min(cx + r, C.W) - x0), bool), (x0, y0, x0 + min(cx + r, C.W) - x0, y0 + min(cy + r, C.H) - y0), 1)
        C.problem("PX_TIP_BLUNT", f"{first[0]}/{first[1]} at {at[0]:.0f},{at[1]:.0f}", f"{len(blunt_t)} of {len(tips)} free ends in the picture are blunt (keep over {TIP_BLUNT_RATIO:.0%} of the line's median width); the books taper 30-45% of them", "taper free ends: fade the pressure or add a flick", "WARN", at=at)
    sev = [q["severity"] for q in C.problems]
    return {"result": "FAIL" if "FAIL" in sev else "WARN" if sev else "PASS", "no_op": False, "mode": mode if any_shape or mode == "blind" else "blind", "problems": C.problems,
            "problem_counts": dict(C.counts), "parts": out, "composite": comp, "skipped": C.skipped, "heat": C.heat, "ctx": C}


# ===================================================================== heatmaps
def write_heatmaps(st, rep, out_dir, frame=None, max_side=2000):
    from PIL import Image, ImageDraw
    heat = rep.get("heat") or {}
    written = {}
    if not heat: return written
    os.makedirs(out_dir, exist_ok=True)
    pm = R.composite(st, frame); rgb = R.flat_rgb(pm, np.asarray(pen._hex("#ffffff"), np.float32))
    grey = np.clip(rgb.mean(2), 0, 1); base = 0.25 + 0.6 * np.dstack([grey, grey, grey])
    s = 1.0
    H, W = st.H, st.W
    if max(H, W) > max_side: s = max_side / max(H, W)
    size = (max(1, round(W * s)), max(1, round(H * s)))
    bases = cv2.resize(base.astype(np.float32), size, interpolation=cv2.INTER_AREA) if s < 1 else base.astype(np.float32)
    for code, h in sorted(heat.items()):
        v = h
        if s < 1:
            r = int(np.ceil(1 / s))
            v = cv2.resize(cv2.dilate(h, np.ones((r, r), np.uint8)), size, interpolation=cv2.INTER_AREA)
        col = np.asarray((1.0, 0.1, 0.1) if code != "SOFTNESS_MAP" else (0.1, 0.5, 1.0), np.float32)
        al = np.clip(v * 0.85, 0, 0.9)[..., None]
        img = (bases * (1 - al) + col * al)
        im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8), "RGB"); dr = ImageDraw.Draw(im)
        for q in rep["problems"]:
            if q["code"] == code and q.get("at"):
                x = q["at"][0] * st.ppu * s; y = q["at"][1] * st.ppu * s; r = 14
                dr.ellipse([x - r, y - r, x + r, y + r], outline=(255, 220, 0), width=2)
                dr.text((x + r + 3, y - r), q["where"].split(" at ")[0][:48], fill=(255, 220, 0))
        dr.rectangle([0, 0, min(size[0], 8 * len(code) + 16), 16], fill=(0, 0, 0)); dr.text((6, 2), code, fill=(255, 255, 255))
        p = os.path.join(out_dir, code.lower() + ".png"); im.save(p); written[code] = p
    return written


# ===================================================================== determinism: replay from the log with no snapshot
def fresh_state(doc, frame=None):
    """a full re-render from the op log, ignoring every snapshot, on a throwaway State"""
    import ops as OPS
    st = core.State(doc.meta); st.op_problems = []; st.replayed = []; st.raster_store = None; st.replaying = True
    eff, _ = doc.effective()
    for i, r in enumerate(eff):
        OPS.apply(st, r["op"], r["id"]); st.applied += 1
        if i % 16 == 0: core.park_rasters(st)
    st.replaying = False
    return st


def determinism_problems(h_a, h_b, st_a=None, st_b=None):
    if h_a == h_b: return []
    detail = f"composite hash {h_a[:12]} on the first render, {h_b[:12]} on a fresh replay"
    if st_a is not None and st_b is not None:
        diffs = []
        for L in st_a.layers:
            Lb = st_b.layer(L.name, required=False)
            if Lb is None or not L.has_px() or not Lb.has_px(): continue
            if not np.array_equal(L.px, Lb.px): diffs.append(L.name)
        if diffs: detail += f"; layers that differ: {', '.join(diffs[:8])}"
    return [P("PX_NONDETERMINISTIC", "composite", detail, "every stroke must be seeded; find the op that reads unseeded state or wall time", "FAIL")]


# ===================================================================== CLI
def emit(obj, code=None):
    print(json.dumps(obj, indent=1, default=str))
    return (1 if obj.get("result") == "FAIL" else 0) if code is None else code


def main(argv=None):
    ap = argparse.ArgumentParser(prog="easel.py pixelcheck", description=__doc__.split("\n\n")[0])
    ap.add_argument("doc"); ap.add_argument("--out"); ap.add_argument("--frame", type=int); ap.add_argument("--no-replay", action="store_true", help="skip the full re-render that proves the pixel hash is deterministic"); ap.add_argument("--max-side", type=int, default=2000)
    a = ap.parse_args(argv)
    path = a.doc if a.doc.endswith(".easel") else a.doc + ".easel"
    if not os.path.isdir(path):
        return emit({"tool": "easel.pixelcheck", "result": "FAIL", "problems": [P("BAD_INPUT", a.doc, "no such document", "pass an .easel folder")], "next_actions": []}, 2)
    t0 = time.time()
    try:
        doc = core.Doc(path); st = doc.state()
    except BadOp as e:
        return emit({"tool": "easel.pixelcheck", "result": "FAIL", "problems": [P("BAD_INPUT", a.doc, str(e), e.fix or "")], "next_actions": []}, 2)
    rep = analyse(st, a.frame)
    out_dir = a.out or doc.p("pixelcheck")
    verdict = {"tool": "easel.pixelcheck", "doc": doc.path, "head": doc.head, "result": rep["result"], "no_op": rep.get("no_op", False), "mode": rep["mode"], "skipped": rep["skipped"],
               "problems": list(rep["problems"]), "next_actions": [], "parts": rep["parts"], "composite": rep["composite"], "problem_counts": rep.get("problem_counts", {})}
    if rep.get("no_op"):
        verdict["reason"] = "no painted raster layers"; verdict["seconds"] = round(time.time() - t0, 2); return emit(verdict)
    h1 = pixel_hash(st, a.frame); verdict["pixel_hash"] = h1
    if a.no_replay: verdict["determinism"] = "skipped (--no-replay)"; verdict["skipped"].append("--no-replay: determinism not re-measured")
    else:
        st2 = fresh_state(doc); h2 = pixel_hash(st2, a.frame)
        verdict["determinism"] = "identical" if h1 == h2 else "DIFFERENT"
        verdict["problems"] += determinism_problems(h1, h2, st, st2)
    written = write_heatmaps(st, {**rep, "problems": verdict["problems"]}, out_dir, a.frame, a.max_side)
    verdict["heatmaps"] = written
    sev = [q["severity"] for q in verdict["problems"]]
    verdict["result"] = "FAIL" if "FAIL" in sev else "WARN" if sev else "PASS"
    nx = [f"Read {p}   # {c}" for c, p in sorted(written.items()) if c != "SOFTNESS_MAP"]
    if not verdict["problems"]: nx.append(f"easel.py look {doc.path} sheet   # final read by eye; pixelcheck does not judge beauty")
    verdict["next_actions"] = nx; verdict["seconds"] = round(time.time() - t0, 2)
    return emit(verdict)


if __name__ == "__main__":
    sys.exit(main())
