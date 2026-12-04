"""pen critique / lint: draw-over feedback on a vector drawing, optionally against a reference image.

lint(svg, palette)            -> no-reference checks: Illustrator/onion compatibility, palette lock, line-weight
                                 hierarchy + uniformity, near-misses (a line ending just short of another line),
                                 tangents (two separate shapes that just kiss).
critique(svg, ref_png, out)   -> lint + align the drawing to the reference silhouette, silhouette IoU, proportion
                                 differences per band/region, palette deviation per colour region, line weights vs the
                                 reference, overlay PNG (reference faded + drawing + red = missing, blue = extra).
Every problem has code/where/detail/fix/severity. Measurements are reported in DRAWING units (SVG viewBox units).
"""
import io, math, os, re, subprocess, sys, tempfile
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "anim"))
import pen  # noqa: E402

RESVG = "/opt/homebrew/bin/resvg" if os.path.exists("/opt/homebrew/bin/resvg") else "resvg"
SVGNS = "{http://www.w3.org/2000/svg}"
BANNED = {"clipPath": "clip paths", "mask": "masks", "filter": "filters", "linearGradient": "gradients",
          "radialGradient": "gradients", "text": "live text", "use": "<use> references", "image": "embedded images",
          "pattern": "patterns", "foreignObject": "foreign objects"}


def P(code, where, detail, fix, sev="WARN", **kw):
    d = {"code": code, "where": where, "detail": detail, "fix": fix, "severity": sev}; d.update(kw); return d


# ===================================================================== rendering helpers
def svg_size(text):
    root = ET.fromstring(text); vb = root.get("viewBox")
    if vb:
        v = [float(x) for x in re.split(r"[\s,]+", vb.strip())]; return v[2], v[3]
    num = lambda s: float(re.match(r"[\d.]+", s).group(0))
    return num(root.get("width", "100")), num(root.get("height", "100"))


def rasterize(svg_text, zoom):
    with tempfile.TemporaryDirectory() as td:
        s = os.path.join(td, "a.svg"); o = os.path.join(td, "a.png"); open(s, "w").write(svg_text)
        r = subprocess.run([RESVG, "--zoom", f"{zoom:.5f}", s, o], capture_output=True, text=True)
        if r.returncode != 0: raise RuntimeError("resvg: " + r.stderr[:300])
        return np.array(Image.open(o).convert("RGBA")).astype(np.float32) / 255


def _fill_of(el):
    st = dict(kv.split(":", 1) for kv in (el.get("style") or "").split(";") if ":" in kv)
    return (st.get("fill") or el.get("fill") or "").strip().lower(), (st.get("stroke") or el.get("stroke") or "").strip().lower()


def colour_usage(text):
    """fill colour -> number of painted elements"""
    use = {}
    for el in ET.fromstring(text).iter():
        f, s = _fill_of(el)
        for c in (f, s):
            if c.startswith("#"):
                c = pen.to_hex(pen._hex(c)); use[c] = use.get(c, 0) + 1
    return use


def ink_colour(use):
    dark = [(n, c) for c, n in use.items() if 0.2126*pen._hex(c)[0] + 0.7152*pen._hex(c)[1] + 0.0722*pen._hex(c)[2] < 0.2]
    return max(dark)[1] if dark else None


def only_colour(text, col):
    """SVG with every paint except `col` removed (and `col` made opaque): an exact ink-only layer"""
    root = ET.fromstring(text)
    for el in root.iter():
        f, s = _fill_of(el)
        if el.tag.endswith("path") or el.tag.split("}")[-1] in ("rect", "circle", "ellipse", "polygon", "polyline", "line"):
            st = dict(kv.split(":", 1) for kv in (el.get("style") or "").split(";") if ":" in kv)
            op = lambda k: float(st.get(k, el.get(k, 1))) * float(st.get("opacity", el.get("opacity", 1)))
            el.attrib.pop("style", None)   # translucent ink (glazes, AO, cast shadows) is not line work
            el.set("fill", col if f.startswith("#") and pen.to_hex(pen._hex(f)) == col and op("fill-opacity") >= 0.6 else "none")
            el.set("stroke", col if s.startswith("#") and pen.to_hex(pen._hex(s)) == col and op("stroke-opacity") >= 0.6 else "none")
            for k in ("fill-opacity", "stroke-opacity", "opacity"): el.attrib.pop(k, None)
    return ET.tostring(root, encoding="unicode")


# ===================================================================== line analysis
def line_stats(ink, alpha, scale):
    """ink: bool mask of line pixels; alpha: bool silhouette mask. Widths in drawing units."""
    from skimage.morphology import skeletonize
    if ink.sum() < 20: return None
    sk = skeletonize(ink); dt = ndi.distance_transform_edt(ink); dto = ndi.distance_transform_edt(alpha)
    ys, xs = np.nonzero(sk)
    w = (2 * dt[ys, xs] - 1) / scale; w = np.maximum(w, 0.5 / scale)
    # ignore the thin tapered tips: keep pixels at >= 35 % of their neighbourhood max width
    loc = ndi.maximum_filter(dt, size=9)[ys, xs]
    keep = dt[ys, xs] >= 0.35 * loc
    outer = (dto[ys, xs] <= dt[ys, xs] + 1.5) & keep
    inner_all = (~outer) & keep
    # inner CONTOUR lines: hatching/grain/hair detail (< 45 % of the outer weight) is not part of the hierarchy test
    ow = np.median(w[outer]) if outer.sum() > 10 else np.median(w[keep])
    # ...and not ink merged into the silhouette (hatching packed against the contour reads as a fat 'inner' line)
    inner = inner_all & (w >= 0.45 * ow) & (dto[ys, xs] > dt[ys, xs] + 1.2 * ow * scale)
    out = {"samples": int(keep.sum()), "outer_n": int(outer.sum()), "inner_n": int(inner.sum())}
    if inner_all.sum() > 10: out["inner_all_median"] = round(float(np.median(w[inner_all])), 2)
    allw = w[keep]
    out["median"] = round(float(np.median(allw)), 2)
    out["cv"] = round(float(np.std(allw) / (np.mean(allw) + 1e-6)), 3)
    if outer.sum() > 10: out["outer_median"] = round(float(np.median(w[outer])), 2)
    if inner.sum() > 10:
        out["inner_median"] = round(float(np.median(w[inner])), 2)
        out["inner_p90"] = round(float(np.percentile(w[inner], 90)), 2)
    if "outer_median" in out and "inner_median" in out:
        out["hierarchy_ratio"] = round(out["outer_median"] / max(out["inner_median"], 1e-3), 2)
    return out


def endpoints(sk):
    k = np.ones((3, 3)); k[1, 1] = 0
    nb = ndi.convolve(sk.astype(np.uint8), k.astype(np.uint8), mode="constant")
    return np.argwhere(sk & (nb == 1))


def near_misses(ink, scale, tol_units=1.6, min_units=0.35, max_report=12):
    """line tips that stop just short of another, separate line (gap in drawing units)"""
    from skimage.morphology import skeletonize
    lab, n = ndi.label(ink, structure=np.ones((3, 3)))
    if n < 2: return []
    sk = skeletonize(ink); dt = ndi.distance_transform_edt(ink)
    sizes = ndi.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
    skl = ndi.sum(sk, lab, index=np.arange(1, n + 1))
    wmax = 2 * ndi.maximum(dt, lab, index=np.arange(1, n + 1)) / scale   # widest point of each line, units
    tol = tol_units * scale; R = int(tol + 3)
    found = []
    H, W = ink.shape
    for y, x in endpoints(sk):
        c = lab[y, x]
        if sizes[c - 1] < 12 or skl[c - 1] < max(6, 3 * dt[y, x]): continue   # dots, rivets, specks: not line tips
        if wmax[c - 1] < 1.1: continue          # hair-weight hatching / grain may stop short of a contour
        r6 = int(max(3, 1.0 * scale))
        loc = (lab[max(0, y-r6):y+r6+1, max(0, x-r6):x+r6+1] == c) * dt[max(0, y-r6):y+r6+1, max(0, x-r6):x+r6+1]
        if 2 * loc.max() / scale < 1.1: continue   # the tip belongs to a hair line (hatch) merged into a contour
        y0, y1, x0, x1 = max(0, y-R-2), min(H, y+R+3), max(0, x-R-2), min(W, x+R+3)
        win = lab[y0:y1, x0:x1]; other = (win > 0) & (win != c)
        if not other.any(): continue
        oy, ox = np.nonzero(other); d = np.hypot(oy + y0 - y, ox + x0 - x)
        i = int(np.argmin(d)); gap = (d[i] - dt[y, x]) / scale
        if max(min_units, 1.6 / scale) <= gap <= tol_units:   # < ~1.5 px is anti-aliasing: the lines touch
            # skip near-parallel neighbours (hatching): the other line must lie roughly AHEAD of the tip
            # direction of the tip = from the skeleton interior toward the endpoint
            yy, xx = np.nonzero(sk[max(0, y-4):y+5, max(0, x-4):x+5] & (lab[max(0, y-4):y+5, max(0, x-4):x+5] == c))
            if len(yy) >= 2:
                cy, cx = yy.mean() + max(0, y-4), xx.mean() + max(0, x-4)
                tdir = np.array([x - cx, y - cy], float); tdir /= (np.hypot(*tdir) + 1e-6)
                odir = np.array([ox[i] + x0 - x, oy[i] + y0 - y], float); odir /= (np.hypot(*odir) + 1e-6)
                if float(tdir @ odir) < 0.35: continue
            # the other line must be a real contour/detail line, not hair hatching
            py, px = oy[i] + y0, ox[i] + x0; c2 = lab[py, px]
            wl = (lab[max(0, py-r6):py+r6+1, max(0, px-r6):px+r6+1] == c2) * dt[max(0, py-r6):py+r6+1, max(0, px-r6):px+r6+1]
            if 2 * wl.max() / scale < 1.1: continue
            found.append((gap, x / scale, y / scale, int(c), int(c2)))
    found.sort()
    seen, out = set(), []
    for gap, x, y, a, b in found:
        k = (min(a, b), max(a, b))
        if k in seen: continue
        seen.add(k); out.append({"x": round(x, 1), "y": round(y, 1), "gap": round(gap, 2)})
        if len(out) >= max_report: break
    return out


# ===================================================================== tangents (shape level)
def group_polys(text):
    """union of the opaque, non-ink fills of each top-level group -> {id: shapely geometry}"""
    import vector
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    root = ET.fromstring(text); use = colour_usage(text); ink = ink_colour(use)
    out = {}
    with tempfile.TemporaryDirectory() as td:
        for i, child in enumerate(list(root)):
            tag = child.tag.split("}")[-1]
            if tag in ("defs", "style", "title", "desc", "metadata"): continue
            gid = child.get("id") or f"{tag}{i}"
            if gid.startswith("silhouette"): continue
            r2 = ET.Element(root.tag, root.attrib); r2.append(child)
            p = os.path.join(td, f"{i}.svg"); ET.ElementTree(r2).write(p)
            try: doc = vector.parse_svg(p)
            except Exception: continue
            polys = []
            for s in doc.shapes:
                f = s["fill"]
                if not isinstance(f, tuple) or s["fill_op"] < 0.95: continue
                if ink and pen.to_hex(f) == ink: continue
                for start, segs, closed in s["subs"]:
                    pts = [start]
                    for c1, c2, q in segs:
                        p0 = pts[-1]
                        for t in (0.25, 0.5, 0.75, 1.0):
                            u = 1 - t
                            pts.append((u**3*p0[0] + 3*u*u*t*c1[0] + 3*u*t*t*c2[0] + t**3*q[0],
                                        u**3*p0[1] + 3*u*u*t*c1[1] + 3*u*t*t*c2[1] + t**3*q[1]))
                    if len(pts) >= 3:
                        g = Polygon(pts).buffer(0)
                        if g.area > 1: polys.append(g)
            if polys: out[gid] = unary_union(polys)
    return out


def tangents(text, tol=1.2, max_report=10):
    from shapely.ops import nearest_points
    G = group_polys(text); ids = list(G); out = []
    from shapely.geometry import Point
    from shapely.ops import unary_union
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = G[ids[i]], G[ids[j]]
            if min(a.area, b.area) < 30: continue
            if a.buffer(0.5).contains(b) or b.buffer(0.5).contains(a): continue
            if not a.buffer(tol).intersects(b): continue
            inter = a.intersection(b).area
            if inter > 0.015 * min(a.area, b.area): continue
            # how long is the kiss? short contact = tangent; long shared edge = intentional seam
            contact = a.boundary.intersection(b.buffer(tol)).length
            if contact > 0.25 * min(a.length, b.length) or contact > 14: continue
            p, q = nearest_points(a, b); m = Point((p.x + q.x) / 2, (p.y + q.y) / 2)
            front = [G[k] for k in ids[i + 1:] if k != ids[j]]   # painted over `a` there: the kiss is hidden
            if front and unary_union(front).buffer(1.0).contains(m): continue
            out.append({"a": ids[i], "b": ids[j], "x": round(m.x, 1), "y": round(m.y, 1),
                        "gap": round(p.distance(q), 2), "contact": round(contact, 1)})
    return out[:max_report]


# ===================================================================== lint (no reference)
def lint(svg_path, palette=None, zoom=None):
    text = open(svg_path).read(); probs = []; stats = {}
    for el in ET.fromstring(text).iter():
        tag = el.tag.split("}")[-1]
        if tag in BANNED:
            probs.append(P("COMPAT", tag, f"<{tag}> ({BANNED[tag]}) does not survive onion.py / clean Illustrator import",
                           "bake it into plain filled paths (pen does clipping in geometry)", "FAIL"))
    probs = list({p["where"]: p for p in probs}.values())
    use = colour_usage(text); stats["colours"] = len(use)
    if palette:
        pal = {pen.to_hex(pen._hex(c)) for c in palette}
        for c, n in sorted(use.items(), key=lambda kv: -kv[1]):
            if c not in pal:
                near = min(pal, key=lambda q: float(np.linalg.norm(pen.lab(pen._hex(q)) - pen.lab(pen._hex(c)))))
                de = float(np.linalg.norm(pen.lab(pen._hex(near)) - pen.lab(pen._hex(c))))
                probs.append(P("PALETTE_OFF", c, f"{n} element(s) use {c}, not in the locked palette (nearest {near}, dE {de:.1f})",
                               f"recolour to {near} or add it to the palette", "FAIL"))
    w, h = svg_size(text); z = zoom or max(1.0, min(4.0, 900 / max(w, h)))
    full = rasterize(text, z); alpha = full[..., 3] > 0.5
    ink = ink_colour(use); stats["ink"] = ink; stats["zoom"] = round(z, 3)
    if ink:
        inkm = rasterize(only_colour(text, ink), z)[..., 3] > 0.5
        # keep only VISIBLE ink: what later fills paint over (lettering cores, overlapping parts) is not line work
        # (judged by darkness, so translucent AO/glaze over a line still counts as the line)
        vis = pen.lab(full[..., :3])[..., 0] < float(pen.lab(np.array(pen._hex(ink)))[0]) + 24
        inkm = inkm & ndi.binary_dilation(vis & (full[..., 3] > 0.5), iterations=1)
        ls = line_stats(inkm, alpha, z); stats["lines"] = ls
        if ls:
            r = ls.get("hierarchy_ratio")
            if r is not None and r < 1.25:
                probs.append(P("LINE_NO_HIERARCHY", "outline", f"outer silhouette line {ls['outer_median']} vs inner lines "
                               f"{ls['inner_median']} (ratio {r}): no line-weight hierarchy, reads flat/clip-art",
                               "ink the outer silhouette ~1.6-2x heavier than interior lines (weights.outer vs inner)", "FAIL"))
            elif r is not None and r < 1.3:   # finished book figures run 1 : 0.73 (ratio 1.37)
                probs.append(P("LINE_WEAK_HIERARCHY", "outline", f"outer/inner line ratio {r}", "push the outer weight up ~30 %"))
            if ls["cv"] < 0.16:
                probs.append(P("LINE_UNIFORM", "all lines", f"line width varies only {ls['cv']*100:.0f} % (CV): mechanical, "
                               "monoline look", "use the ink brush with pressure/taper; heavier on the shadow side", "WARN"))
        nm = near_misses(inkm, z); stats["near_misses"] = len(nm)
        for m in nm[:6]:
            probs.append(P("NEAR_MISS", f"({m['x']}, {m['y']})", f"a line ends {m['gap']} units short of another line",
                           "either join it (extend the stroke into the other line) or pull it clearly away (>= 3 units)",
                           "FAIL", at=[m["x"], m["y"]]))
    tg = tangents(text); stats["tangents"] = len(tg)
    for t in tg[:6]:
        probs.append(P("TANGENT", f"{t['a']} / {t['b']} at ({t['x']}, {t['y']})",
                       f"shapes '{t['a']}' and '{t['b']}' just touch (gap {t['gap']}, contact {t['contact']} units): "
                       "a tangent flattens depth and makes the eye stick there",
                       f"overlap '{t['b']}' clearly over '{t['a']}' or move it >= 4 units away", "FAIL", at=[t["x"], t["y"]]))
    return {"problems": probs, "stats": stats}


# ===================================================================== critique (with reference)
def ref_mask(rgba):
    a = rgba[..., 3]
    if a.min() < 0.9 and (a < 0.5).mean() > 0.02: return a > 0.5
    rgb = rgba[..., :3]; border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    bg = np.median(border, 0)
    m = np.linalg.norm(pen.lab(rgb) - pen.lab(bg), axis=-1) > 14
    m = ndi.binary_closing(m, iterations=2); m = ndi.binary_fill_holes(m)
    lab, n = ndi.label(m)
    if n > 1:
        sizes = ndi.sum(m, lab, range(1, n + 1)); keep = np.isin(lab, 1 + np.nonzero(sizes >= 0.02 * sizes.max())[0]); m = keep
    return m


def warp(img, s, dx, dy, shape):
    import cv2
    M = np.float32([[s, 0, dx], [0, s, dy]])
    return cv2.warpAffine(img.astype(np.float32), M, (shape[1], shape[0]), flags=cv2.INTER_LINEAR, borderValue=0)


def iou(a, b):
    u = (a | b).sum(); return float((a & b).sum() / u) if u else 0.0


def align(D, R):
    """similarity (scale + shift) that best lays drawing mask D onto reference mask R"""
    ys, xs = np.nonzero(R); yd, xd = np.nonzero(D)
    if len(ys) == 0 or len(yd) == 0: return 1.0, 0.0, 0.0, 0.0
    s = math.sqrt(len(ys) / len(yd)); dx = xs.mean() - s * xd.mean(); dy = ys.mean() - s * yd.mean()
    best = (iou(warp(D, s, dx, dy, R.shape) > 0.5, R), s, dx, dy)
    for step_s, step_t in ((0.04, 4.0), (0.015, 1.5), (0.006, 0.6)):
        improved = True
        while improved:
            improved = False
            _, s0, dx0, dy0 = best
            for ds, ddx, ddy in ((step_s, 0, 0), (-step_s, 0, 0), (0, step_t, 0), (0, -step_t, 0), (0, 0, step_t), (0, 0, -step_t)):
                s1 = s0 * (1 + ds)
                # scale about the drawing's centroid so a scale step does not also shift it
                cx, cy = xd.mean(), yd.mean()
                dx1 = dx0 + ddx - (s1 - s0) * cx; dy1 = dy0 + ddy - (s1 - s0) * cy
                v = iou(warp(D, s1, dx1, dy1, R.shape) > 0.5, R)
                if v > best[0] + 1e-4: best = (v, s1, dx1, dy1); improved = True
    return best[1], best[2], best[3], best[0]


def bands(R, D, n=8, axis=0):
    """per-band extent of ref vs drawing (axis 0 = horizontal bands -> widths)"""
    ys, xs = np.nonzero(R); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    out = []
    lo, hi = (y0, y1) if axis == 0 else (x0, x1)
    edges = np.linspace(lo, hi, n + 1).astype(int)
    for i in range(n):
        a, b = edges[i], max(edges[i] + 1, edges[i + 1])
        r = R[a:b] if axis == 0 else R[:, a:b]; d = D[a:b] if axis == 0 else D[:, a:b]
        def ext(m):
            prof = m.any(axis=0) if axis == 0 else m.any(axis=1)
            idx = np.nonzero(prof)[0]
            return (int(idx.min()), int(idx.max()) + 1) if len(idx) else None
        er, ed = ext(r), ext(d)
        out.append((i, a, b, er, ed))
    return out, (y0, y1, x0, x1)


def critique(svg_path, ref_path, out_png, align=True, work=512):
    text = open(svg_path).read(); w, h = svg_size(text)
    ref = np.array(Image.open(ref_path).convert("RGBA")).astype(np.float32) / 255
    k = work / max(ref.shape[:2]); ref_s = np.array(Image.fromarray((ref * 255).astype(np.uint8)).resize(
        (max(1, round(ref.shape[1] * k)), max(1, round(ref.shape[0] * k))), Image.LANCZOS)).astype(np.float32) / 255
    R = ref_mask(ref_s)
    if R.sum() < 50:
        return {"result": "FAIL", "problems": [P("REF_EMPTY", ref_path, "could not find a subject in the reference",
                "give a reference with transparency or a plain background", "FAIL")], "next_actions": []}
    z0 = work / max(w, h) if align else ref_s.shape[1] / w
    drw = rasterize(text, z0); Dm = drw[..., 3] > 0.5
    if align: s, dx, dy, _ = globals()["align"](Dm, R)
    else: s, dx, dy = 1.0, 0.0, 0.0
    Dw = np.stack([warp(drw[..., c], s, dx, dy, R.shape) for c in range(4)], -1)
    D = Dw[..., 3] > 0.5
    unit = 1.0 / (z0 * s)           # one work pixel in drawing units
    probs = []
    v = iou(D, R)
    sev = "FAIL" if v < 0.8 else "WARN" if v < 0.9 else None
    if sev:
        probs.append(P("SILHOUETTE_IOU", "silhouette", f"silhouette IoU {v:.3f} after alignment (PASS >= 0.90)",
                       "fix the PROPORTION/REGION problems below first; they say where the shape differs", sev))
    res = {"tool": "pen.critique", "drawing": svg_path, "ref": ref_path, "iou": round(v, 4),
           "alignment": {"scale": round(s * z0 / (ref_s.shape[1] / w), 4) if align else 1.0, "applied": align,
                         "offset_units": [round(dx * unit, 1), round(dy * unit, 1)],
                         "note": "drawing was scaled/shifted onto the reference before comparing" if align else "compared in place"}}
    # proportions per band
    worst = []
    for axis, name, dim in ((0, "rows", "width"), (1, "columns", "height")):
        bl, (y0, y1, x0, x1) = bands(R, D, 8, axis)
        span = (y1 - y0) if axis == 0 else (x1 - x0)
        for i, a, b, er, ed in bl:
            lo = (a - (y0 if axis == 0 else x0)) / span * 100; hi = (b - (y0 if axis == 0 else x0)) / span * 100
            where = f"{name} {lo:.0f}-{hi:.0f}% ({'top->bottom' if axis == 0 else 'left->right'})"
            if er is None and ed is None: continue
            if er is None or ed is None:
                worst.append((1.0, P("PROPORTION", where, f"{'drawing has shape where the reference has none' if er is None else 'drawing is missing this band entirely'}",
                                     "extend/trim the silhouette here", "FAIL")))
                continue
            lr, ld = er[1] - er[0], ed[1] - ed[0]; rel = (ld - lr) / max(lr, 1)
            cr, cd = (er[0] + er[1]) / 2, (ed[0] + ed[1]) / 2
            if abs(rel) >= 0.10:
                side = []
                if abs(ed[0] - er[0]) * unit > 1: side.append(f"{'left' if axis == 0 else 'top'} edge {(er[0]-ed[0])*unit:+.1f}")
                if abs(ed[1] - er[1]) * unit > 1: side.append(f"{'right' if axis == 0 else 'bottom'} edge {(er[1]-ed[1])*unit:+.1f}")
                worst.append((abs(rel), P("PROPORTION", where,
                    f"drawing is {abs(rel)*100:.0f}% {'wider' if rel > 0 and axis == 0 else 'narrower' if axis == 0 else 'taller' if rel > 0 else 'shorter'} "
                    f"than the reference here ({ld*unit:.1f} vs {lr*unit:.1f} units {dim})",
                    "move " + (", ".join(side) if side else "the edges") + " units (drawing coords, +=right/down)",
                    "FAIL" if abs(rel) >= 0.25 else "WARN")))
            elif abs(cd - cr) * unit > 0.08 * lr * unit:
                worst.append((abs(cd - cr) / max(lr, 1), P("PROPORTION_SHIFT", where,
                    f"this band is shifted {(cd-cr)*unit:+.1f} units vs the reference", f"move it {(cr-cd)*unit:+.1f} units", "WARN")))
    worst.sort(key=lambda t: -t[0]); probs += [p for _, p in worst[:8]]
    # region mass (3x3)
    ys, xs = np.nonzero(R); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    names = [["top-left", "top", "top-right"], ["left", "middle", "right"], ["bottom-left", "bottom", "bottom-right"]]
    regions = []
    for r in range(3):
        for c in range(3):
            sl = (slice(y0 + (y1 - y0) * r // 3, y0 + (y1 - y0) * (r + 1) // 3), slice(x0 + (x1 - x0) * c // 3, x0 + (x1 - x0) * (c + 1) // 3))
            miss = float((R[sl] & ~D[sl]).sum()); extra = float((D[sl] & ~R[sl]).sum()); tot = float(R[sl].sum()) + 1
            regions.append({"region": names[r][c], "missing_pct": round(100 * miss / tot, 1), "extra_pct": round(100 * extra / tot, 1)})
            if max(miss, extra) / tot > 0.15 and max(miss, extra) * unit * unit > 20:
                probs.append(P("REGION_MASS", names[r][c], f"{'missing' if miss > extra else 'extra'} {100*max(miss, extra)/tot:.0f}% of the "
                               f"reference's mass here (~{max(miss, extra)*unit*unit:.0f} sq units)",
                               ("grow/add the form here (red in the overlay)" if miss > extra else "trim the form here (blue in the overlay)"),
                               "FAIL" if max(miss, extra) / tot > 0.35 else "WARN"))
    res["regions"] = regions
    # palette deviation per colour region (same pixels, ink excluded on both)
    pal = palette_compare(ref_s, Dw, R & D)
    res["palette"] = pal
    for c in pal:
        if c["dE"] >= 15:
            probs.append(P("PALETTE_DEVIATION", f"ref colour {c['ref']} ({c['share']}% of the overlap)",
                           f"drawing paints {c['drawing']} where the reference has {c['ref']} (dE {c['dE']})",
                           f"shift that fill toward {c['ref']}", "FAIL" if c["dE"] >= 30 else "WARN"))
    # line weights: drawing (exact, from its ink layer) vs reference (dark-line estimate)
    lt = lint(svg_path); probs += lt["problems"]; res["lint"] = lt["stats"]
    try:
        refl = pen.lab(ref_s[..., :3])[..., 0]; rink = (refl < 28) & R
        rs = line_stats(rink, R, 1.0 / unit) if rink.sum() > 40 else None
        res["ref_lines"] = rs
        dl = lt["stats"].get("lines") or {}
        if rs and dl.get("median") and rs.get("median"):
            ratio = dl["median"] / rs["median"]
            if ratio > 1.6 or ratio < 0.6:
                probs.append(P("LINE_WEIGHT_VS_REF", "all lines", f"drawing lines median {dl['median']} vs reference ~{rs['median']} units",
                               f"scale weights by ~{1/ratio:.2f}", "WARN"))
    except Exception as e:
        res["ref_lines"] = {"error": str(e)}
    # overlay
    overlay(ref_s, Dw, R, D, out_png, [p for p in probs if "at" in p], 1.0 / unit, s, dx, dy, z0)
    res["overlay"] = out_png
    res["legend"] = "overlay: faded reference + drawing at 70%; RED = reference shape the drawing misses, BLUE = drawing outside the reference, yellow rings = near-miss/tangent"
    res["problems"] = probs
    sevs = [p["severity"] for p in probs]
    res["result"] = "FAIL" if "FAIL" in sevs else "WARN" if sevs else "PASS"
    res["next_actions"] = [f"Read {out_png} (red = add, blue = trim)",
                           "fix FAIL problems in the scene/SVG, redraw, rerun critique until PASS/WARN"]
    return res


def palette_compare(ref, drw, M, k=6):
    import cv2
    if M.sum() < 50: return []
    rl = pen.lab(ref[..., :3]); dl = pen.lab(drw[..., :3] / np.maximum(drw[..., 3:4], 1e-3))
    M = M & (rl[..., 0] > 28) & (dl[..., 0] > 22)          # skip ink in both
    if M.sum() < 50: return []
    X = rl[M].astype(np.float32)
    K = min(k, max(1, len(X) // 50))
    _, lab_, cent = cv2.kmeans(X, K, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5), 3, cv2.KMEANS_PP_CENTERS)
    lab_ = lab_.ravel(); out = []
    Rr = ref[..., :3][M]; Dd = (drw[..., :3] / np.maximum(drw[..., 3:4], 1e-3))[M]; Dl = dl[M]
    for i in range(K):
        sel = lab_ == i; share = sel.mean()
        if share < 0.05: continue
        de = float(np.linalg.norm(np.median(Dl[sel], 0) - cent[i]))
        out.append({"ref": pen.to_hex(np.median(Rr[sel], 0)), "drawing": pen.to_hex(np.clip(np.median(Dd[sel], 0), 0, 1)),
                    "share": round(100 * float(share), 1), "dE": round(de, 1)})
    return sorted(out, key=lambda c: -c["dE"])


def overlay(ref, drw, R, D, out_png, marks, zoom, s, dx, dy, z0):
    base = ref[..., :3] * ref[..., 3:4] + (1 - ref[..., 3:4])
    base = base * 0.45 + 0.55
    a = drw[..., 3:4] * 0.7; rgb = drw[..., :3] / np.maximum(drw[..., 3:4], 1e-3)
    img = base * (1 - a) + rgb * a
    miss = R & ~D; extra = D & ~R
    img[miss] = img[miss] * 0.35 + np.array([0.95, 0.1, 0.1]) * 0.65
    img[extra] = img[extra] * 0.35 + np.array([0.1, 0.35, 0.95]) * 0.65
    im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)); dr = ImageDraw.Draw(im)
    for p in marks:
        # mark coords are drawing units -> work px through the alignment
        x = p["at"][0] * z0 * s + dx; y = p["at"][1] * z0 * s + dy; r = 9
        dr.ellipse([x - r, y - r, x + r, y + r], outline=(255, 200, 0), width=2)
    scale = max(1, int(round(900 / max(im.size))))
    if scale > 1: im = im.resize((im.width * scale, im.height * scale), Image.NEAREST)
    im.save(out_png)
