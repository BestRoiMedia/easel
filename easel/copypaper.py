#!/usr/bin/env python3
"""copypaper: redraw a finished picture as real strokes, using it as locked tracing paper.

ONLY for images we generated or Mitch owns. Never run it on book pages or anyone else's art. Easel never calls an image model: the picture
comes in as a path to a finished file, it sits under the drawing as a locked non-exporting guide, and every visible mark of the result is an
ordinary explicit `shape` or `stroke` op holding few-point Bezier curves. Replay needs no source image. No pixel of the source reaches the art;
colour is read only down to a small named palette (a few entries per material).

  easel.py copypaper ingest IMAGE DOC (--generated | --owned) [--prompt TEXT | --prompt-file F] [--ppu 2]
  easel.py copypaper plan DOC                                        numbered candidate pages, each with a code printed in its pixels
  easel.py copypaper redraw DOC PARTS.json                           fit the named parts; refused unless the page codes come back
  easel.py copypaper recolor DOC [--palette F.json] [--set '{"top": "#7a3b7e"}'] [--book KIND:NAME] [--harmonise 0.6] [--background "#hex"] [--pass-file OPS.json]
  easel.py copypaper rework DOC ACTIONS.json                         recolor/replace a part, or run update/semantic/ops edits
  easel.py copypaper status DOC

PARTS.json: {"reviewer": "who looked", "looked": [{"page": PNG, "code": "XXXX", "saw": "a sentence"}...], "ignore": [region...],
             "parts": [{"name": "top", "material": "top", "regions": [12, 13], "treat": "trace|easel",        back to front
                        "poly": [[x, y], ...] (keep only inside), "add_poly": [...], "cut_poly": [...] (remove inside), "blush": [[x, y, r]...], "budget": 300, "lines": 24, "line": 1.0, "tuck": 6 (units a part continues under the parts in front of it),
                        "shadow": "source|form|none", "light": "source|none", "soft": 1.2 (contour fairing, units; lower for a small sharp feature),
                        "line_gain": 1.0 (raise where grain reads as line, lower where quiet lines are lost), "ink_ceiling": 0.74 (how light a mark on a pale material may be and still count as drawn line), "min_line": 4 (shortest interior line kept, units),
                        "levels": 4 (value clusters), "shadow_min": 18 (smallest shadow shape, sq units), "light_bias": 0.5 (higher keeps only the brightest of the light level, for a sheen), "accent": 0.1 (soft airbrush along cel edges, 0 = none), "straighten": 1.2 (a rigid object's edge tolerance, units),
                        "feature": "eye", "box": [x, y, w, h]}, ...]}
ACTIONS.json: {"actions": [{"kind": "recolor", "part": "top", "color": "#7a3b7e"}, {"kind": "replace", "part": "hand_l", "with": [OP...]},
                           {"kind": "update", "target": ID, "set": {...}}, {"kind": "semantic", "command": {...}}, {"kind": "ops", "ops": [OP...]}]}

Numbers: line weights outline : interior : detail = 1 : 0.73 : 0.44 and 30-45% of free line ends taper come from
_research/How-to-draw-books/DATA/ink_fx_horror/SUMMARY.md (measured). Everything else here is `estimated` (tuned by eye on the proof picture).
"""
import argparse, hashlib, json, math, os, re, secrets, sys
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
import numpy as np
import cv2
from scipy import ndimage as ndi
from core import Doc, BadOp, Layer, raw_items
import curves as CV

UNDERLAY = "copypaper_underlay"
LIMIT_TEXT = "only for images we generated or Mitch owns; never book pages or anyone else's art"
# measured: ink_fx_horror/SUMMARY.md, finished figures outline : interior : detail
WEIGHT_RATIO = {"outline": 1.0, "interior": 0.73, "detail": 0.44}
OUTLINE_W = 2.2          # estimated: the outer line in drawing units on a 1024-wide figure; Vesna's outer line is 2.0 on a 720-wide figure
TAPER_FREE_ENDS = 0.38   # measured range 30-45% of free ends taper (ink_fx_horror/SUMMARY.md); the middle
TAPER_LEN = 22.0         # estimated
BLUNT_RATIO = 0.55       # measured TIP_BLUNT_RATIO in the same summary
SPOT_RADIUS = 3.6        # estimated: ink wider than about 7 units is a spot black, painted as a shape instead of a stroke
EXT_UNDER = 6            # estimated: a fill runs this far under the part in front, so no seam shows
PART_RE = re.compile(r"^[a-z][a-z0-9_]{0,40}$")


class UnderlayLayer(Layer):
    """the tracing paper: a reference layer whose `export` cannot be turned on, by any op, in any state"""
    @property
    def export(self): return False
    @export.setter
    def export(self, v): pass


def problem(code, where, detail, fix, severity="FAIL", **kw): return dict(code=code, where=where, detail=detail, fix=fix, severity=severity, **kw)


def verdict(tool, problems=(), next_actions=(), code=None, **kw):
    problems = list(problems)
    sev = [p.get("severity", "WARN") for p in problems]
    result = "FAIL" if "FAIL" in sev else "WARN" if sev else "PASS"
    out = {"tool": f"easel.copypaper.{tool}", "result": result, "problems": problems, "next_actions": list(next_actions), **kw}
    print(json.dumps(out, indent=1, default=str))
    return code if code is not None else (1 if result == "FAIL" else 0)


def _sidecar(doc, *a):
    d = doc.p("copypaper"); os.makedirs(d, exist_ok=True)
    return os.path.join(d, *a)


def _info(doc):
    p = _sidecar(doc, "info.json")
    return json.load(open(p)) if os.path.exists(p) else None


def _save_info(doc, info):
    from core import atomic_json
    atomic_json(_sidecar(doc, "info.json"), info, indent=1)


# ============================================================================================ ingest: candidates
def analyse(rgb):
    """-> full (region label per pixel, background 0, ink pixels given to the nearest region), ink, clean L, region table"""
    H, W = rgb.shape[:2]
    lab = cv2.cvtColor((rgb / 255.0).astype(np.float32), cv2.COLOR_RGB2LAB); L = lab[..., 0]
    edge = np.concatenate([lab[:6].reshape(-1, 3), lab[-6:].reshape(-1, 3), lab[:, :6].reshape(-1, 3), lab[:, -6:].reshape(-1, 3)])
    bg = np.median(edge, axis=0); fg = np.linalg.norm(lab - bg, axis=2) > 7.0
    fg = ndi.binary_fill_holes(ndi.binary_closing(ndi.binary_opening(fg, iterations=1), iterations=2))
    lb, n = ndi.label(fg)
    if n:
        sz = ndi.sum(fg, lb, range(1, n + 1)); fg = np.isin(lb, 1 + np.where(sz > 300)[0])
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    closed = cv2.morphologyEx(L, cv2.MORPH_CLOSE, k)
    ink = ((closed - L > 7.0) | (L < 10.0)) & fg
    clean = cv2.medianBlur(closed.astype(np.float32), 5)
    bgr = rgb[..., ::-1].astype(np.uint8).copy()
    flat = cv2.inpaint(cv2.pyrMeanShiftFiltering(bgr, 10, 16), ink.astype(np.uint8) * 255, 3, cv2.INPAINT_TELEA)
    labf = cv2.cvtColor((flat[..., ::-1] / 255.0).astype(np.float32), cv2.COLOR_RGB2LAB)
    X = labf[fg & ~ink].copy(); X[:, 0] *= 0.55
    cv2.setRNGSeed(1); K = 14
    _, lab_k, _ = cv2.kmeans(X.astype(np.float32), K, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.2), 3, cv2.KMEANS_PP_CENTERS)
    cls = np.full((H, W), -1, int); cls[fg & ~ink] = lab_k[:, 0]
    regs = np.zeros((H, W), np.int32); t = 0
    for c in range(K):
        m = cv2.morphologyEx((cls == c).astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0
        l, n = ndi.label(m); regs[l > 0] = l[l > 0] + t; t += n
    sz = np.bincount(regs.ravel(), minlength=t + 1); regs[np.isin(regs, np.where(sz < 50)[0])] = 0
    idx = ndi.distance_transform_edt(regs == 0, return_distances=False, return_indices=True)
    full = regs[tuple(idx)]; full[~fg] = 0
    _, full = np.unique(full, return_inverse=True); full = full.reshape(H, W).astype(np.int32)   # id 0 stays background because 0 sorts first
    table = []
    for r in ndi.find_objects(full):
        pass
    ids = np.arange(1, full.max() + 1)
    objs = ndi.find_objects(full)
    for i, sl in zip(ids, objs):
        if sl is None: continue
        m = full[sl] == i
        d = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 3)
        yy, xx = np.unravel_index(int(np.argmax(d)), d.shape)
        c = lab[sl][m & ~ink[sl]] if (m & ~ink[sl]).any() else lab[sl][m]
        table.append({"id": int(i), "area": int(m.sum()), "box": [int(sl[1].start), int(sl[0].start), int(sl[1].stop - sl[1].start), int(sl[0].stop - sl[0].start)],
                      "at": [int(sl[1].start + xx), int(sl[0].start + yy)], "lab": [round(float(v), 1) for v in np.median(c, axis=0)]})
    return {"full": full, "ink": ink, "clean": clean, "fg": fg, "lab": lab}, table, [round(float(v), 1) for v in bg]


def _source_rgb(path):
    from PIL import Image
    return np.asarray(Image.open(path).convert("RGB"))


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()


def cmd_ingest(a):
    src = os.path.abspath(a.image)
    if not os.path.isfile(src): return verdict("ingest", [problem("BAD_INPUT", "image", f"no file {src}", "give a finished image file")], code=2)
    if not (a.generated or a.owned):
        return verdict("ingest", [problem("PROVENANCE_REQUIRED", "args", f"say where the picture came from; copypaper is {LIMIT_TEXT}", "--generated (made by an image model for us) or --owned (Mitch owns it)")], code=2)
    prompt = a.prompt or (open(a.prompt_file).read().strip() if a.prompt_file else None)
    rgb = _source_rgb(src); H, W = rgb.shape[:2]
    doc = Doc(a.doc) if os.path.isdir(a.doc if a.doc.endswith(".easel") else a.doc + ".easel") else Doc.create(a.doc, W, H, a.ppu, 1, "copypaper redraw")
    if abs(doc.meta["w"] - W) > .5 or abs(doc.meta["h"] - H) > .5:
        return verdict("ingest", [problem("BAD_INPUT", "doc", f"document is {doc.meta['w']}x{doc.meta['h']}, picture is {W}x{H}", "a new document, sized from the picture")], code=2)
    from easel import apply_ops
    sha = sha256_of(src)
    rel = os.path.relpath(src, os.path.dirname(os.path.dirname(HERE)))
    op = {"op": "copypaper_underlay", "path": rel, "sha256": sha, "generated": bool(a.generated), "owned": bool(a.owned), "w": W, "h": H, "scale": 1.0}
    if prompt: op["prompt"] = prompt
    r = apply_ops(doc, [op], False, "easel.copypaper.ingest")
    A, table, bg = analyse(rgb)
    np.savez_compressed(_sidecar(doc, "analysis.npz"), full=A["full"].astype(np.uint16), ink=A["ink"], clean=A["clean"].astype(np.float32))
    _save_info(doc, {"image": src, "sha256": sha, "size": [W, H], "regions": table, "background_lab": bg, "op": r.get("committed", [{}])[0].get("id") if isinstance(r, dict) else None})
    return verdict("ingest", [], [f"easel.py copypaper plan {doc.path}"], doc=doc.path, sha256=sha, regions=len(table), canvas=[W, H])


def load_analysis(doc):
    p = _sidecar(doc, "analysis.npz")
    if not os.path.exists(p): raise BadOp("no candidates yet", "run `easel.py copypaper ingest IMAGE DOC` first")
    z = np.load(p); return {"full": z["full"].astype(np.int32), "ink": z["ink"], "clean": z["clean"]}


# ============================================================================================ plan: pages to look at
def _plan_tiles(fg_box):
    x0, y0, x1, y1 = fg_box; tiles = []; ch = 300; cw = 300
    y = y0
    while y < y1:
        x = x0
        while x < x1:
            tiles.append((max(0, x - 12), max(0, y - 12), min(x + cw + 12, x1 + 12), min(y + ch + 12, y1 + 12))); x += cw
        y += ch
    return tiles


def render_plan_page(rgb, full, table, box, scale, path):
    from PIL import Image, ImageDraw, ImageFont
    import look as LK
    x0, y0, x1, y1 = box
    crop = rgb[y0:y1, x0:x1].astype(np.float32) * 0.55 + 255 * 0.45
    crop = cv2.resize(crop.astype(np.uint8), None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    lab = cv2.resize(full[y0:y1, x0:x1].astype(np.float32), None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST).astype(np.int32)
    edge = (lab != np.roll(lab, 1, 0)) | (lab != np.roll(lab, 1, 1))
    crop[edge] = (20, 110, 220)
    img = Image.fromarray(crop); d = ImageDraw.Draw(img); f = LK._font(max(12, int(scale * 5)))
    for t in table:
        ax, ay = t["at"]
        if not (x0 <= ax < x1 and y0 <= ay < y1): continue
        px, py = (ax - x0) * scale, (ay - y0) * scale; s = str(t["id"])
        w, h = (d.textlength(s, font=f), max(10, f.size))
        d.rectangle([px - w / 2 - 2, py - h / 2 - 1, px + w / 2 + 2, py + h / 2 + 1], fill=(255, 255, 255), outline=(20, 20, 20))
        d.text((px - w / 2, py - h / 2 - 1), s, fill=(0, 0, 0), font=f)
    img.save(path)


def cmd_plan(a):
    import controller as CT
    doc = Doc(a.doc); info = _info(doc)
    if info is None: return verdict("plan", [problem("NOT_INGESTED", doc.path, "no ingest yet", f"easel.py copypaper ingest IMAGE {doc.path}")], code=2)
    A = load_analysis(doc)
    if not os.path.isfile(info["image"]): return verdict("plan", [problem("SOURCE_MISSING", info["image"], "plan pages need the source picture; replay does not", "restore the file or re-ingest")], code=2)
    rgb = _source_rgb(info["image"]); table = info["regions"]
    full = A["full"]; ys, xs = np.nonzero(full)
    fg_box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    d = _sidecar(doc, "plan"); os.makedirs(d, exist_ok=True)
    pages = []
    ov = os.path.join(d, "overview.png"); render_plan_page(rgb, full, table, (0, 0, full.shape[1], full.shape[0]), 1.0, ov)
    pages.append((ov, "the whole picture: every candidate region is numbered", "which numbers belong to one named part; what is unusable and must be drawn by easel, especially hands, feet and props"))
    for i, b in enumerate(_plan_tiles(fg_box)):
        if sum(1 for t in table if b[0] <= t["at"][0] < b[2] and b[1] <= t["at"][1] < b[3]) < 4: continue      # the overview reads fine there: only dense tiles earn a page
        p = os.path.join(d, f"tile_{i:02d}.png"); render_plan_page(rgb, full, table, b, 3.0, p)
        pages.append((p, f"close-up of x {b[0]}-{b[2]}, y {b[1]}-{b[3]}: read the numbers of small regions here", "small regions: eyes, fingers, hair strands, trims"))
    step_id = "copypaper_plan_" + secrets.token_hex(3)
    stamped, salt = CT._pages_from({"doc": doc.path}, step_id, pages)
    info["plan"] = {"step": step_id, "salt": salt, "pages": stamped}
    _save_info(doc, info)
    example = {"reviewer": "the model that read the pages", "looked": [{"page": p["page"], "code": "the 4-character code printed on the page", "saw": "what you saw there, in a sentence"} for p in stamped[:1]],
               "parts": [{"name": "top", "material": "top", "regions": [1, 2], "treat": "trace", "shadow": "source", "light": "none"}]}
    return verdict("plan", [], [f"Read {p['page']}" for p in stamped] + [f"write PARTS.json (back to front), then: easel.py copypaper redraw {doc.path} PARTS.json"],
                   doc=doc.path, regions=len(table), pages=[p["page"] for p in stamped], parts_example=example)


# ============================================================================================ curve fitting: few points, no wobble
def _resample(P, closed, step=1.0):
    P = np.asarray(P, float)
    if closed: P = np.vstack([P, P[:1]])
    seg = np.hypot(*np.diff(P, axis=0).T); keep = np.r_[True, seg > 1e-6]; P = P[keep]
    if len(P) < 3: return P
    u = np.r_[0.0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]; n = max(4, int(round(u[-1] / step)))
    t = np.linspace(0, u[-1], n, endpoint=not closed)
    return np.column_stack([np.interp(t, u, P[:, 0]), np.interp(t, u, P[:, 1])])


def _corners(P, closed, s=5, deg=50.0, gap=7):
    """indices of real corners: a hard turn at a scale of `s` units"""
    n = len(P)
    if n < 2 * s + 2: return []
    if closed:
        a, b = np.roll(P, s, 0), np.roll(P, -s, 0); idx = np.arange(n)
    else:
        idx = np.arange(s, n - s); a, b = P[idx - s], P[idx + s]
    u = P[idx] - a; v = b - P[idx]
    ang = np.degrees(np.abs(np.arctan2(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0], (u * v).sum(1))))
    order = [int(k) for k in np.argsort(-ang) if ang[k] >= deg]
    picked = []
    for k in order:
        i = int(idx[k])
        if all(min(abs(i - j), n - abs(i - j)) >= gap for j in picked): picked.append(i)
    return sorted(picked)


def _gauss_pinned(P, sigma):
    """smooth an open run, ends fixed: the fairing that takes the wobble out without moving a corner"""
    if sigma <= 0 or len(P) < 5: return P
    Q = ndi.gaussian_filter1d(P, sigma, axis=0, mode="nearest")
    t = np.linspace(0, 1, len(P))[:, None]
    return Q + (P[0] - Q[0]) * (1 - t) + (P[-1] - Q[-1]) * t


def _fit_run(P, tol):
    if len(P) < 2: return [], []
    p = CV.fit_points(P.tolist(), closed=False, tol=tol, corner_deg=179.0)
    if not p["subpaths"]: return [], []
    n = p["subpaths"][0]["nodes"]
    return n, None


def _span_nodes(P, tol, sigma):
    Q = _gauss_pinned(P, sigma) if len(P) > 12 else P
    return _fit_run(Q, tol)[0]


def fit_contour(P, hidden=None, budget=24, sigma=1.6, corner_deg=50.0, closed=True, step=0.5):
    """closed or open polyline -> nodes (cubic, G1 inside each corner-to-corner span). The node budget is met by raising the tolerance; hidden runs (under a part in front) go straight.
    sigma is in drawing units; step is the sample spacing the fit works on (finer for small features)"""
    P = _resample(P, closed, step)
    if len(P) < 6: return None, 0.0
    H = np.zeros(len(P), bool) if hidden is None else hidden(P)
    corners = _corners(P, closed, s=max(4, int(round(2.5 / step))), deg=corner_deg, gap=max(5, int(round(3.5 / step))))
    n = len(P)
    cuts = set(corners)
    if H.any():    # a corner at both ends of every hidden run
        dH = np.nonzero(H != np.roll(H, 1))[0]
        cuts |= {int(i) for i in dH}
    if closed and not cuts: cuts = {int(np.lexsort((P[:, 1], P[:, 0]))[0])}
    if closed: cuts = sorted(cuts)
    else: cuts = sorted(cuts | {0, n - 1})
    if closed and len(cuts) < 2: cuts = sorted({cuts[0], (cuts[0] + n // 2) % n})
    runs = []
    if closed:
        for a, b in zip(cuts, cuts[1:] + [cuts[0] + n]):
            idx = np.arange(a, b + 1) % n
            runs.append((P[idx], bool(H[idx[len(idx) // 2]])))
    else:
        for a, b in zip(cuts[:-1], cuts[1:]):
            runs.append((P[a:b + 1], bool(H[(a + b) // 2])))
    def build(tol):
        out = []
        for R, hid in runs:
            if len(R) < 2: continue
            if hid: nds = _line_nodes(R)
            else: nds = _span_nodes(R, tol, sigma / step)
            if nds: out.append(nds)
        return out
    tol = TOL_START
    best = build(tol); count = sum(len(x) - 1 for x in best)
    while count > budget and tol < TOL_MAX:      # never buy the budget by deforming the form: past this the part reports CP_OVER_BUDGET instead
        tol *= 1.45; best = build(tol); count = sum(len(x) - 1 for x in best)
    return _stitch(best, closed), tol


def _line_nodes(R):
    keep = cv2.approxPolyDP(R.astype(np.float32)[:, None, :], 3.0, False)[:, 0, :]
    return [{"id": "x", "p": [float(p[0]), float(p[1])], "in": None, "out": None, "join": "corner"} for p in keep]


def _stitch(spans, closed):
    if not spans: return []
    nodes = []
    for s in spans:
        for i, nd in enumerate(s):
            nd = dict(nd)
            if nodes and i == 0:
                prev = nodes[-1]
                prev["out"] = nd.get("out"); prev["join"] = "corner"
                continue
            nodes.append(nd)
    if closed and len(nodes) >= 2:
        last = nodes.pop(); nodes[0]["in"] = last.get("in"); nodes[0]["join"] = "corner"
    for i, nd in enumerate(nodes): nd["id"] = f"n{i + 1}"
    return nodes


def _round_nodes(nodes):
    out = []
    for nd in nodes:
        q = {"id": nd["id"], "p": [round(nd["p"][0], 2), round(nd["p"][1], 2)], "in": None if nd.get("in") is None else [round(nd["in"][0], 2), round(nd["in"][1], 2)],
             "out": None if nd.get("out") is None else [round(nd["out"][0], 2), round(nd["out"][1], 2)], "join": nd.get("join", "smooth")}
        out.append(q)
    return out


def path_from(subs):
    k = 0; out = []
    for n, c in subs:
        nodes = _round_nodes(n)
        for nd in nodes:
            k += 1; nd["id"] = f"n{k}"
        out.append({"closed": c, "nodes": nodes})
    return {"type": "path", "fill_rule": "evenodd", "subpaths": out}


def nodes_of(path): return sum(len(s["nodes"]) for s in path["subpaths"])


def mask_contours(m, sigma=1.2, min_area=30):
    """a binary mask -> subpixel closed contours (outers and holes), blurred a little so the edge is a curve, not stairs"""
    from skimage.measure import find_contours
    f = cv2.GaussianBlur(m.astype(np.float32), (0, 0), sigma)
    f = cv2.copyMakeBorder(f, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=0)
    out = []
    for c in find_contours(f, 0.5):
        if len(c) < 8 or not np.allclose(c[0], c[-1]): continue
        P = c[:, ::-1] - 2
        x, y = P[:, 0], P[:, 1]
        if abs(0.5 * np.sum(x[:-1] * y[1:] - x[1:] * y[:-1])) < min_area: continue
        out.append(P[:-1])
    return sorted(out, key=lambda q: -len(q))


def _hidden_tester(H, k=1.0, ox=0.0, oy=0.0):
    def f(P):
        xi = np.clip(np.round((P[:, 0] - ox) * k).astype(int), 0, H.shape[1] - 1); yi = np.clip(np.round((P[:, 1] - oy) * k).astype(int), 0, H.shape[0] - 1)
        return H[yi, xi]
    return f


# ------------------------------------------------------------------------------- value bands
def _form_shadow(mask, light=(-0.6, -0.8), amt=None, k=1):
    """a crescent on the side away from the light: the painted-form shadow for parts whose source values are muddy"""
    h = int(cv2.boundingRect(mask.astype(np.uint8))[3])
    amt = amt or max(6, min(26, h / k * 0.12))
    amt = amt * k
    M = np.float32([[1, 0, light[0] * amt], [0, 1, light[1] * amt]])
    moved = cv2.warpAffine(mask.astype(np.uint8), M, (mask.shape[1], mask.shape[0])) > 0
    return mask & ~moved


# ============================================================================================ line map -> strokes
def _skeleton_graph(thin, centroids=True):
    """skeleton -> edges [{pts:[[x,y]..], a:junction|None, b:junction|None}] and junction centroids"""
    from skimage.morphology import skeletonize
    sk = skeletonize(thin)
    # crossing number: counts real branches. A neighbour count would call every staircase step of a line a junction and chop the line to bits
    ring = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]
    n8 = [np.roll(np.roll(sk.astype(np.int8), -dy, 0), -dx, 1) for dy, dx in ring]
    cn = sum(np.abs(n8[i] - n8[(i + 1) % 8]) for i in range(8)) // 2
    junc = sk & (cn >= 3)
    jlab, jn = ndi.label(junc, np.ones((3, 3)))
    jc = {i: tuple(np.mean(np.argwhere(jlab == i), axis=0)[::-1]) for i in range(1, jn + 1)} if centroids and jn < 6000 else {}
    rest = sk & ~junc
    elab, en = ndi.label(rest, np.ones((3, 3)))
    edges = []
    if not en: return edges, jc
    objs = ndi.find_objects(elab)
    for i, sl in enumerate(objs, 1):
        sub = elab[sl] == i; pts = np.argwhere(sub) + [sl[0].start, sl[1].start]
        if len(pts) < 2: continue
        s = {tuple(p): 1 for p in pts.tolist()}
        def nbrs(p):
            return [(p[0] + dy, p[1] + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy or dx) and (p[0] + dy, p[1] + dx) in s]
        ends = [p for p in s if len(nbrs(p)) == 1]; start = ends[0] if ends else next(iter(s))
        order = [start]; seen = {start}
        while True:
            nx = [q for q in nbrs(order[-1]) if q not in seen]
            if not nx: break
            nx.sort(key=lambda q: abs(q[0] - order[-1][0]) + abs(q[1] - order[-1][1])); order.append(nx[0]); seen.add(nx[0])
        def jn_at(p):
            ids = {int(jlab[p[0] + dy, p[1] + dx]) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                   if 0 <= p[0] + dy < jlab.shape[0] and 0 <= p[1] + dx < jlab.shape[1] and jlab[p[0] + dy, p[1] + dx] > 0}
            return min(ids) if ids else None
        P = np.array(order, float)[:, ::-1]
        edges.append({"P": P, "a": jn_at(order[0]), "b": jn_at(order[-1])})
    return edges, jc


def _tan(P, end):
    n = min(8, len(P) - 1)
    v = P[-1] - P[-1 - n] if end else P[0] - P[n]
    return v / (np.hypot(*v) + 1e-6)


def merge_edges(edges, jc, min_spur=8.0, tangent_deg=145.0):
    """prune short spurs and merge edges through junctions where they run straight on: long confident strokes, not fragments"""
    keep = []
    for e in edges:
        L = np.hypot(*np.diff(e["P"], axis=0).T).sum()
        free = (e["a"] is None) or (e["b"] is None)
        if free and L < min_spur: continue
        keep.append(e)
    edges = keep; n = len(edges)
    at = {}
    for i, e in enumerate(edges):
        for end, j in ((False, e["a"]), (True, e["b"])):
            if j is not None: at.setdefault(j, []).append((i, end))
    parent = list(range(n))
    def find(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    links = {}
    for j, members in at.items():
        cand = []
        for k in range(len(members)):
            for m in range(k + 1, len(members)):
                (i1, e1), (i2, e2) = members[k], members[m]
                if i1 == i2: continue
                t1, t2 = _tan(edges[i1]["P"], e1), _tan(edges[i2]["P"], e2)
                ang = math.degrees(math.acos(max(-1, min(1, float(-(t1 @ t2))))))   # out of the junction along opposite directions = continuing
                if ang > 180 - tangent_deg:      # ang is 0 for two edges that run straight through the junction
                    continue
                cand.append((ang, members[k], members[m]))
        cand.sort(key=lambda c: c[0])
        used = set()
        for ang, m1, m2 in cand:
            if m1 in used or m2 in used: continue
            used.add(m1); used.add(m2)
            links.setdefault(m1, m2); links.setdefault(m2, m1)
    chains = []; visited = set()
    for i in range(n):
        for start_end in (False, True):
            if (i, start_end) in visited or (i, not start_end) in visited and False: continue
    # walk chains
    done = [False] * n
    for i in range(n):
        if done[i]: continue
        if (i, False) in links and (i, True) in links: continue
        chains += _walk(i, edges, links, done)
    for i in range(n):
        if not done[i]: chains += _walk(i, edges, links, done)
    return chains


def _walk(i, edges, links, done):
    # start at an end without a link if there is one
    cur, enter = i, False
    if (i, False) in links and (i, True) not in links: enter = True
    elif (i, True) in links and (i, False) not in links: enter = False
    seq = []; seen = set()
    while True:
        if cur in seen or done[cur]: break
        seen.add(cur); done[cur] = True
        P = edges[cur]["P"] if not enter else edges[cur]["P"][::-1]
        seq.append((P, edges[cur]))
        next_ = links.get((cur, not enter))
        if next_ is None: break
        cur, enter = next_[0], next_[1]
    first = seq[0]; last = seq[-1]
    P = np.vstack([s[0] for s in seq])
    def end_junction(item, at_start):
        P_, e = item; return e["a"] if (P_ is e["P"]) == at_start else e["b"]
    return [{"P": P, "free_a": end_junction(first, True) is None, "free_b": end_junction(last, False) is None}]


def _split_at_corners(chain, deg=62.0, resampled=False):
    P = chain["P"] if resampled else _resample(chain["P"], False, 1.0)
    if len(P) < 6: return []
    cs = _corners(P, False, s=6 if resampled else 5, deg=deg, gap=8 if resampled else 6)
    cuts = [0] + cs + [len(P) - 1]; out = []
    for i, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
        out.append({"P": P[a:b + 1], "free_a": chain["free_a"] if i == 0 else False, "free_b": chain["free_b"] if i == len(cuts) - 2 else False})
    return out


def contour_runs(P, hidden):
    """the visible spans of a closed contour, each corner-to-corner run a stroke to draw. -> [(points, free_a, free_b)]; a run's end is free where it dives under a part in front"""
    P = _resample(P, True, 1.0)
    if len(P) < 12: return []
    H = np.zeros(len(P), bool) if hidden is None else hidden(P)
    n = len(P); corners = _corners(P, True, deg=48.0)
    trans = {int(i) for i in np.nonzero(H != np.roll(H, 1))[0]}
    cuts = sorted(set(corners) | trans)
    if not cuts: cuts = [int(np.lexsort((P[:, 1], P[:, 0]))[0])]
    if len(cuts) == 1: cuts = sorted({cuts[0], (cuts[0] + n // 2) % n})
    out = []
    for a, b in zip(cuts, cuts[1:] + [cuts[0] + n]):
        idx = np.arange(a, b + 1) % n
        if H[idx[len(idx) // 2]]: continue
        out.append((P[idx], a in trans, (b % n) in trans))
    return out


def _stable(tag):
    return int(hashlib.sha1(tag.encode()).hexdigest()[:8], 16) / 0xffffffff


def width_profile(P, W, base, median, free_a, free_b, tag, cap=2.6):
    """stroke width along a line, from the widths the source line actually has: thick and thin stay thick and thin"""
    m = float(median) or 1.0; L = float(np.hypot(*np.diff(P, axis=0).T).sum())
    g = ndi.gaussian_filter1d(np.clip(np.asarray(W, float) / m, FINE_FLOOR, cap), max(1.0, len(P) / 28.0), mode="nearest")
    u = np.linspace(0, 1, len(P)); nk = int(np.clip(L / 5.0 + 2, 5, 40)); knots = np.linspace(0, 1, nk)
    w = np.interp(knots, u, g) * base
    pts = [[float(t), round(float(v), 3)] for t, v in zip(knots, w)]
    tap = min(0.45, TAPER_LEN / max(L, 1.0))
    if free_a:
        if pts[0][1] >= base * 0.55:                 # a free end the source thins itself keeps the source's own taper; otherwise the measured share of ends taper, the rest stay blunt
            if _stable(tag + "a") < TAPER_FREE_ENDS: pts = [[0.0, round(base * .12, 3)], [tap, pts[1][1]]] + [q for q in pts[2:]]
            else: pts[0][1] = round(pts[0][1] * BLUNT_RATIO, 3)
    if free_b:
        if pts[-1][1] >= base * 0.55:
            if _stable(tag + "b") < TAPER_FREE_ENDS: pts = [q for q in pts[:-2]] + [[1.0 - tap, pts[-2][1]], [1.0, round(base * .12, 3)]]
            else: pts[-1][1] = round(pts[-1][1] * BLUNT_RATIO, 3)
    out = sorted({round(q[0], 4): q[1] for q in pts}.items())
    return [[k, (v if k in (0.0, 1.0) else max(v, LINE_FLOOR))] for k, v in out]      # no stretch of a stroke may fade below what the raster can hold as a continuous line


# ============================================================================================ palette reduced from the picture
def rgb_hex(c): return "#%02x%02x%02x" % tuple(int(round(max(0, min(255, v)))) for v in c)


def sample_material(rgb, mask):
    """a material's few colours, by clustering; a pixel value never reaches the art directly"""
    core = cv2.erode(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0     # away from the edge, so a line's antialiasing and the neighbouring colour stay out
    X = rgb[core if core.sum() > 300 else mask].astype(np.float32)
    if len(X) < 30: return None
    Lab = cv2.cvtColor((X[None] / 255.0).astype(np.float32), cv2.COLOR_RGB2LAB)[0]
    cv2.setRNGSeed(5); K = min(4, len(X))
    _, lb, cen = cv2.kmeans(Lab, K, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.2), 3, cv2.KMEANS_PP_CENTERS)
    idx = np.argsort(cen[:, 0]); sizes = np.bincount(lb.ravel(), minlength=K)
    base_i = idx[int(np.argmax(sizes[idx]))]
    base = cen[base_i]
    def hexof(lab):
        rgb_v = cv2.cvtColor(np.array(lab, np.float32)[None, None], cv2.COLOR_LAB2RGB)[0, 0]
        return rgb_hex(rgb_v * 255)
    darks = [cen[j] for j in idx if cen[j][0] < base[0] - 3]
    dark = darks[-1] if darks else None
    deep = darks[0] if len(darks) > 1 else None
    light = cen[idx[-1]] if cen[idx[-1]][0] > base[0] + 3 else None
    import colourmgmt as CM
    b = hexof(base); _, Cb, hb = CM.oklch(b)
    def same_family(hx):
        if hx is None: return None
        _, c, h = CM.oklch(hx); dh = abs((h - hb + 180) % 360 - 180)
        return hx if dh < 35 or min(c, Cb) < 0.025 else None      # a cluster off in another hue is contamination, not this material's shadow; the ramp fills it in
    return {"base": b, "shadow": same_family(hexof(dark)) if dark is not None else None, "deep": same_family(hexof(deep)) if deep is not None else None, "light": same_family(hexof(light)) if light is not None else None}


def tones_entry(base, shadow=None, light=None, deep=None):
    """a palette_set entry as explicit tones (a per-entry "light" key is read as the ramp direction, so hand-picked tones go in "tones")"""
    import colourmgmt as CM
    L, C, h = CM.oklch(base)
    shadow = shadow or CM.from_oklch(L * 0.78, C * 1.05, h - 8)[0]
    light = light or CM.from_oklch(min(0.96, L * 1.12), C * 0.95, h + 4)[0]
    Ls, Cs, hs = CM.oklch(shadow); Ll, Cl, hl = CM.oklch(light)
    return {"tones": {"base": base, "shadow": shadow, "deep": deep or CM.from_oklch(Ls * 0.8, Cs, hs)[0], "light": light, "highlight": CM.from_oklch(min(0.98, Ll * 1.08), Cl * 0.7, hl)[0], "half_light": CM.from_oklch((L + Ll) / 2, (C + Cl) / 2, h)[0]}}


def ramp_entry(sw, material):
    return tones_entry(sw["base"], sw.get("shadow"), sw.get("light"), sw.get("deep"))


# ============================================================================================ redraw
def _mask_of(spec, full, shape):
    m = np.isin(full, spec.get("regions") or [])
    for k, on in (("poly", 1), ("add_poly", 2), ("cut_poly", 3)):
        if spec.get(k):
            poly = np.round(np.array(spec[k], float)).astype(np.int32)
            pm = np.zeros(shape, np.uint8); cv2.fillPoly(pm, [poly], 1)
            m = (m & (pm > 0)) if on == 1 else (m | (pm > 0)) if on == 2 else (m & ~(pm > 0))
    if m.any():
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 0
    return m


def _budget(spec, mask):
    if spec.get("budget"): return int(spec["budget"])
    perim = float(cv2.arcLength(cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0][0], True)) if mask.any() else 80
    return int(max(10, min(320, perim / 8.0)))


def validate_parts(spec, info, full):
    """-> problems; the whole list is checked before anything is drawn"""
    probs = []; names = set(); seen = {}
    ignore = set(spec.get("ignore", []))
    table = {r["id"]: r for r in info["regions"]}
    for i, p in enumerate(spec.get("parts") or []):
        n = p.get("name", "")
        if not PART_RE.match(str(n)): probs.append(problem("CP_BAD_NAME", f"part {i}", f"bad part name {n!r}", "lowercase letters, digits, underscore"))
        if n in names: probs.append(problem("CP_BAD_NAME", n, "duplicate part name", "name each part once"))
        names.add(n)
        if not PART_RE.match(str(p.get("material", ""))): probs.append(problem("CP_BAD_MATERIAL", n, f"material {p.get('material')!r}", "a palette name such as top, skin, hair"))
        if p.get("treat", "trace") not in ("trace", "easel"): probs.append(problem("CP_BAD_TREAT", n, p.get("treat"), "trace or easel"))
        if p.get("feature") not in (None, "eye"): probs.append(problem("CP_BAD_FEATURE", n, p.get("feature"), "eye"))
        if p.get("feature") == "eye" and not p.get("box"): probs.append(problem("CP_BAD_FEATURE", n, "an eye feature needs box [x,y,w,h]", "read the close-up page"))
        for r in p.get("regions") or []:
            if r not in table: probs.append(problem("CP_BAD_REGION", n, f"no region {r}", "use a number printed on the plan pages")); continue
            if r in seen and not (p.get("poly") or p.get("cut_poly")): probs.append(problem("CP_REGION_TWICE", n, f"region {r} is also in {seen[r]}", "cut with poly, or give it to one part", "WARN"))
            seen[r] = n
        if not (p.get("regions") or p.get("add_poly") or p.get("feature")): probs.append(problem("CP_EMPTY_PART", n, "no regions", "list regions from the plan"))
    fg_area = sum(r["area"] for r in table.values()) or 1
    missed = [r for rid, r in table.items() if rid not in seen and rid not in ignore]
    big = sorted(missed, key=lambda r: -r["area"])
    if big and sum(r["area"] for r in big) > fg_area * 0.04:
        probs.append(problem("CP_UNCOVERED", ",".join(str(r["id"]) for r in big[:20]), f"{len(big)} regions covering {100 * sum(r['area'] for r in big) / fg_area:.1f}% of the figure are in no part", "assign them or add them to \"ignore\" after looking"))
    return probs


def check_stamps(info, spec):
    import controller as CT
    plan = info.get("plan")
    if not plan: return ["no plan pages; run `copypaper plan`"]
    pl = {"pages": spec.get("looked", []), "reviewer": spec.get("reviewer")}
    return CT.check_stamps({"pages": plan["pages"], "salt": plan["salt"]}, pl) + ([] if str(spec.get("reviewer", "")).strip() else ["say who looked: reviewer"])


# ============================================================================================ the fine pass: the drawing's own line art, at several times the working size
SS = 3                 # estimated: analysis at 3x: enough to follow a 2-unit line to a third of a unit, cheap enough for a modest CPU
RIDGE_SIGMAS = (0.8, 1.3, 2.0)     # estimated: units; a drawn line from 1.5 to 5 units wide peaks at one of these
LINE_FRAC = 0.06       # estimated: a line's Hessian response against the part's base lightness; dark materials (hair) need the low end, skin the high end
LINE_MIN, LINE_MAX = 1.8, 4.5      # estimated: measured on the Kai proof at 1024: below 1.8 the grain reads as lines; above 4.5 the nose and eyelid lines are lost
LINE_FLOOR = 0.62      # estimated: 1.2 pixels at ppu 2, the thinnest a brushed line holds its alpha and stays continuous (pixelcheck LINE_ALPHA reads thinner marks as breaks)
MIN_LINE_W = 0.8       # estimated: the thinnest stroke that stays continuous at ppu 2
FINE_FLOOR = 0.3       # estimated: how far a stroke may thin from its median where the source thins (tips, lash ends)
TOL_START = 0.32        # estimated: units: the fit tolerance a contour starts at; the budget can only raise it to TOL_MAX
TOL_MAX = 1.6          # estimated: past this a fit deforms the form, so it reports CP_OVER_BUDGET instead
NEAR_LINE = 1.5        # estimated: how close a contour must be to drawn line art, units, to count as inked
LOST_EDGE = 6.0        # estimated: a stretch of a contour this long with no drawn line under it is not a line in the drawing


def _ridge(L):
    """largest Hessian eigenvalue of the lightness, sigma-normalised: high on a thin dark line, low on a shadow's soft step"""
    out = np.zeros_like(L)
    for s in RIDGE_SIGMAS:
        G = cv2.GaussianBlur(L, (0, 0), s)
        xx = cv2.Sobel(G, cv2.CV_32F, 2, 0, ksize=3) / 4; yy = cv2.Sobel(G, cv2.CV_32F, 0, 2, ksize=3) / 4; xy = cv2.Sobel(G, cv2.CV_32F, 1, 1, ksize=3) / 4
        tr = (xx + yy) / 2; d = np.sqrt(((xx - yy) / 2) ** 2 + xy ** 2)
        out = np.maximum(out, np.maximum(tr + d, 0) * s * s)
    return out


def _ell(r):
    r = max(1, int(round(r)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def fine_analysis(rgb, masks, parts, ss=SS, full=None):
    """the drawing's own line art and the parts bounded by it, all at ss times the working size, inside the figure's box.
    -> {box, ss, line (bool), hw (half width, units), label (part id per pixel, 0 = ground, higher = in front), flat (lightness with the lines taken out), near (dilated line)}"""
    H, W = rgb.shape[:2]
    any_ = np.zeros((H, W), bool)
    for m in masks: any_ |= m
    ys, xs = np.nonzero(any_)
    if not len(ys): raise BadOp("no part has any pixels", "check the regions in PARTS.json")
    x0, y0, x1, y1 = max(int(xs.min()) - 10, 0), max(int(ys.min()) - 10, 0), min(int(xs.max()) + 11, W), min(int(ys.max()) + 11, H)
    crop = rgb[y0:y1, x0:x1]; hh, ww = crop.shape[:2]
    lab = cv2.cvtColor((crop / 255.0).astype(np.float32), cv2.COLOR_RGB2LAB); L = lab[..., 0]
    ridge = _ridge(L)
    closed = cv2.morphologyEx(L, cv2.MORPH_CLOSE, _ell(4)); dk = closed - L
    pm = np.zeros((hh, ww), np.int32)
    for i, m in enumerate(masks, 1): pm[m[y0:y1, x0:x1]] = i
    near_idx = ndi.distance_transform_edt(pm == 0, return_distances=False, return_indices=True)
    pm_full = pm[tuple(near_idx)]
    thr = np.full(len(masks) + 1, LINE_MIN, np.float32); max_L = np.full(len(masks) + 1, 200.0, np.float32)
    for i, (p, m) in enumerate(zip(parts, masks), 1):
        mm = m[y0:y1, x0:x1]
        base = float(np.median(L[mm])) if mm.any() else 50.0
        thr[i] = float(np.clip(LINE_FRAC * base, LINE_MIN, LINE_MAX)) * float(p.get("line_gain", 1.0))     # line_gain: lower it for a part whose quiet lines are getting lost, raise it where grain reads as lines
        if base > 55: max_L[i] = base * float(p.get("ink_ceiling", 0.74))                                   # estimated: on a light material a mark darker than this is drawn line; a brown fold edge above it is shading (ink_ceiling: raise it for a part drawn in pale lines)
    hi = thr[pm_full]
    S = (ww * ss, hh * ss)
    def up(a, inter=cv2.INTER_CUBIC): return cv2.resize(a.astype(np.float32), S, interpolation=inter)
    ridge_u, dk_u = up(ridge), up(dk); hi_u = up(hi, cv2.INTER_NEAREST)
    L_u = up(L); maxl_u = up(max_L[pm_full], cv2.INTER_NEAREST)
    strong = (ridge_u > hi_u) & (dk_u > 2.2) & (L_u < maxl_u); weak = (ridge_u > hi_u * 0.6) & (dk_u > 1.5) & (L_u < maxl_u * 1.2)     # a line fades lighter toward its ends: only its seed need clear the ink ceiling
    lb, nl = ndi.label(weak, np.ones((3, 3)))
    line = np.isin(lb, np.unique(lb[strong])) if strong.any() else np.zeros_like(strong)
    line[lb == 0] = False
    if line.any():
        ln, nn = ndi.label(line, np.ones((3, 3)))     # specks of grain: gone before they make a skeleton
        sz = np.bincount(ln.ravel()); line = (sz[ln] >= 6 * ss * ss) & (ln > 0)
    peak = cv2.dilate(dk_u, _ell(ss * 3)); ink_w = dk_u > np.maximum(2.0, 0.55 * peak)
    dist = cv2.distanceTransform(ink_w.astype(np.uint8), cv2.DIST_L2, 3) / ss
    line_1x = cv2.resize(line.astype(np.uint8), (ww, hh), interpolation=cv2.INTER_AREA) > 0
    mark = np.zeros((hh, ww), np.int32)
    k = _ell(2)
    for i, m in enumerate(masks, 1):
        mm = m[y0:y1, x0:x1]
        if not mm.any(): continue
        from skimage.morphology import skeletonize
        other = (pm_full != i) | ~any_[y0:y1, x0:x1]
        far = cv2.distanceTransform((~other).astype(np.uint8), cv2.DIST_L2, 3) > 3.0   # a line inside a part, away from every neighbour, is this part's own fold or strand: it must stay in the part
        e = (cv2.erode(mm.astype(np.uint8), k) > 0) & (~line_1x | far)
        opened = cv2.morphologyEx(mm.astype(np.uint8), cv2.MORPH_OPEN, _ell(2)) > 0
        rest = mm & ~opened                # thin pieces: a long one is a real thin lock (dark everywhere, so it reads as line art; its medial line keeps it in the flood as this part), a short stub is a region's stray edge pixels
        if rest.any():
            rl, rn = ndi.label(rest, np.ones((3, 3))); sk_all = skeletonize(rest)
            lens = np.bincount(rl[sk_all], minlength=rn + 1); e |= sk_all & (lens[rl] >= 10)
        e |= skeletonize(opened)
        mark[e] = i
    ground = ~ndi.binary_dilation(any_[y0:y1, x0:x1], iterations=2) & ~line_1x
    mark[ground] = len(masks) + 1
    if full is not None:                      # the drawn line art inside a region nobody claimed (a thin lock arcing round a gap the plan calls "ignore") belongs to the part beside it, not to the ground
        unclaimed = (full[y0:y1, x0:x1] > 0) & ~any_[y0:y1, x0:x1] & line_1x
        mark[unclaimed] = pm_full[unclaimed]
    from skimage.segmentation import watershed
    cost = dk + 0.4 * np.hypot(cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)) / 8
    lab_1 = watershed(cost, mark)
    lab_1[lab_1 == len(masks) + 1] = 0
    # the part edges at ss: upsample the flooded map through a soft membership so boundaries land between pixels of the working grid
    S_arr = np.zeros((S[1], S[0]), np.int32); ids = [i for i in range(1, len(masks) + 1) if (lab_1 == i).any()]
    best = np.full(S_arr.shape, -1.0, np.float32)
    for i in ids:
        sl = ndi.find_objects((lab_1 == i).astype(np.int32))[0]
        y00, y11, x00, x11 = max(sl[0].start - 2, 0), min(sl[0].stop + 2, hh), max(sl[1].start - 2, 0), min(sl[1].stop + 2, ww)
        a = cv2.GaussianBlur((lab_1[y00:y11, x00:x11] == i).astype(np.float32), (0, 0), 0.7)
        up_a = cv2.resize(a, ((x11 - x00) * ss, (y11 - y00) * ss), interpolation=cv2.INTER_CUBIC)
        Y, X = y00 * ss, x00 * ss
        win = best[Y:Y + up_a.shape[0], X:X + up_a.shape[1]]
        better = up_a > win
        win[better] = up_a[better]
        S_arr[Y:Y + up_a.shape[0], X:X + up_a.shape[1]][better] = i
    ground_s = cv2.resize(cv2.GaussianBlur((lab_1 == 0).astype(np.float32), (0, 0), 0.7), S, interpolation=cv2.INTER_CUBIC)
    S_arr[ground_s > np.maximum(best, 0.5)] = 0
    # lightness with the lines inpainted out: where the source's shadow shapes are read from
    ink1 = (cv2.dilate(line_1x.astype(np.uint8), _ell(1)) > 0).astype(np.uint8) * 255
    L8 = np.clip(L * 2.5, 0, 255).astype(np.uint8)
    flat = cv2.inpaint(L8, ink1, 3, cv2.INPAINT_TELEA).astype(np.float32) / 2.5
    flat = cv2.medianBlur(flat, 5)
    flat_u = cv2.resize(flat, S, interpolation=cv2.INTER_CUBIC)
    near = cv2.dilate(line.astype(np.uint8), _ell(NEAR_LINE * ss)) > 0
    return {"box": (x0, y0, x1, y1), "ss": ss, "line": line, "hw": dist, "label": S_arr, "flat": flat_u, "near": near, "L1": L}


def _at(field, P, FA):
    x0, y0 = FA["box"][:2]; ss = FA["ss"]
    return field[np.clip(np.round((P[:, 1] - y0) * ss).astype(int), 0, field.shape[0] - 1), np.clip(np.round((P[:, 0] - x0) * ss).astype(int), 0, field.shape[1] - 1)]


def trace_fine(FA, exclude=None):
    """the line art -> chains in drawing units, each with a part and a class, from a skeleton at ss"""
    x0, y0 = FA["box"][:2]; ss = FA["ss"]
    thin = FA["line"].copy()
    if exclude is not None and exclude.any():
        ey0 = y0 * ss; ex0 = x0 * ss
        crop_ex = cv2.resize(exclude[y0:FA["box"][3], x0:FA["box"][2]].astype(np.uint8), (thin.shape[1], thin.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        thin &= ~crop_ex
    edges, jc = _skeleton_graph(thin, centroids=False)
    if not edges: return []
    for e in edges: e["P"] = e["P"] / ss + (x0, y0)
    chains = merge_edges(edges, jc, min_spur=3.0, tangent_deg=150.0)
    out = []
    lab = FA["label"]
    def side(Q):
        d = np.diff(Q, axis=0); d = np.vstack([d, d[-1:]]); n = np.column_stack([-d[:, 1], d[:, 0]]) / (np.hypot(*d.T)[:, None] + 1e-6)
        return _at(lab, Q + n * 2.0, FA), _at(lab, Q - n * 2.0, FA)
    for ch in chains:
        P = _resample(ch["P"], False, 0.5)
        if len(P) < 6: continue
        P = ndi.gaussian_filter1d(P, 3.0 if len(P) > 44 else 1.2, axis=0, mode="nearest")     # 1.5 units of fairing on a long line takes out the skeleton's stair-step wobble; a short mark keeps its shape
        for s in _split_at_corners({"P": P, "free_a": ch["free_a"], "free_b": ch["free_b"]}, deg=66.0, resampled=True):
            Q = s["P"]
            if len(Q) < 6: continue
            la, lb = side(Q); t = np.where(la != lb, np.maximum(la, lb), la)
            tm = ndi.median_filter(t, size=9, mode="nearest")
            cuts = [0] + [i for i in range(1, len(tm)) if tm[i] != tm[i - 1]] + [len(tm)]
            runs = []
            for a, b in zip(cuts[:-1], cuts[1:]):
                if b - a < 6 and runs: runs[-1][1] = b
                else: runs.append([a, b])
            for ri, (a, b) in enumerate(runs):
                R = Q[a:min(b + 1, len(Q))]
                pid = int(np.bincount(np.clip(tm[a:b], 0, None)).argmax())
                if pid == 0 or len(R) < 6: continue
                Ln = float(np.hypot(*np.diff(R, axis=0).T).sum())
                boundary = float(np.mean(la[a:b] != lb[a:b]))
                sil = float(np.mean((la[a:b] == 0) | (lb[a:b] == 0)))
                cls = "outline" if boundary > 0.5 else ("interior" if Ln > 10 else "detail")
                out.append({"P": R, "free_a": s["free_a"] and ri == 0, "free_b": s["free_b"] and ri == len(runs) - 1, "part": pid, "class": cls, "sil": sil > 0.5, "len": Ln})
    return out


def fine_contours(mask, ss, ox, oy, soft, min_area):
    """a mask at ss -> closed subpixel contours in drawing units (outers and holes)"""
    from skimage.measure import find_contours
    f = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), max(0.3, soft * ss))
    f = cv2.copyMakeBorder(f, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=0)
    out = []
    for c in find_contours(f, 0.5):
        if len(c) < 8 or not np.allclose(c[0], c[-1]): continue
        P = (c[:, ::-1] - 2) / ss + (ox, oy)
        x, y = P[:, 0], P[:, 1]
        if abs(0.5 * np.sum(x[:-1] * y[1:] - x[1:] * y[:-1])) < min_area: continue
        out.append(P[:-1])
    return sorted(out, key=lambda q: -len(q))


def path_of(conts, hidden, budget, sigma, step=0.5, corner_deg=52.0):
    """closed contours -> one path and its node count; the budget is shared by length and met by raising the tolerance, never past TOL_MAX"""
    if not conts: return None, 0
    total = sum(len(c) for c in conts); subs = []; used = 0
    scale = 1.0
    for _ in range(5):
        subs = []; used = 0
        for c in conts:
            b = max(4, int(round(budget * scale * len(c) / total)))
            nodes, _t = fit_contour(c, hidden, b, sigma, corner_deg, True, step=step)
            if nodes and len(nodes) >= 3: subs.append((nodes, True)); used += len(nodes)
        if used <= budget: break
        scale *= 0.82
    return (path_from(subs) if subs else None), used


def value_levels(v, K=3, base_L=None, light_bias=0.5):
    """a part's lightness (lines out) -> (deep_threshold, shadow_threshold, light_threshold, base); any is None when the source has no real step there"""
    if len(v) < 40: return None, None, None, float(np.median(v) if len(v) else 50.0)
    cv2.setRNGSeed(7)
    _, lb, cen = cv2.kmeans(v.astype(np.float32)[:, None], K, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.1), 3, cv2.KMEANS_PP_CENTERS)
    order = np.argsort(cen[:, 0]); cen = cen[order, 0]; sizes = np.bincount(lb.ravel(), minlength=K)[order].astype(float)
    base = int(np.argmin(np.abs(cen - base_L))) if base_L is not None else int(np.argmax(sizes))     # a part in deep shade (a neck under a chin) is still that material: its base is the material's, not its own commonest value
    below = [j for j in range(base - 1, -1, -1) if cen[base] - cen[j] > 3.0]          # walk down from the commonest value: the first level clearly below it is the shadow, the next the deep shadow; a split of the base value into two near clusters counts as one
    sh = float((cen[below[0]] + cen[base]) / 2) if below else None
    deep = float((cen[below[0]] + cen[below[1]]) / 2) if len(below) > 1 and cen[below[0]] - cen[below[1]] > 3.5 else None
    above = [j for j in range(base + 1, K) if cen[j] - cen[base] > 4.0]
    li = float(cen[base] + light_bias * (cen[above[0]] - cen[base])) if above else None         # light_bias 0.5 is the midpoint; higher keeps only the brightest of the light level, for a sheen that is rarer than its cluster
    if li is None:                             # a sheen is too small to win a cluster: its top percentile, when that really is lighter than the base
        near_b = v[np.abs(v - cen[base]) < 18.0]                 # hair over skin or ground would otherwise read as sheen
        p97 = float(np.percentile(near_b, 97)) if len(near_b) else 0.0
        if p97 - cen[base] > 5.0: li = (p97 + cen[base]) / 2
    return deep, sh, li, float(cen[base])


def _clean_fine(b, mask, soft_px, min_px):
    b = cv2.GaussianBlur((b & mask).astype(np.float32), (0, 0), soft_px) > 0.5
    b = cv2.morphologyEx(b.astype(np.uint8), cv2.MORPH_OPEN, _ell(1)) > 0
    l, n = ndi.label(b)
    if not n: return b
    sz = ndi.sum(b, l, range(1, n + 1))
    return np.isin(l, 1 + np.where(sz >= min_px)[0])


def stroke_widths(R, field, FA): return 2.0 * _at(field, R, FA)


def line_entry(R, W, free_a, free_b, tag, cls, kscale):
    L_ = float(np.hypot(*np.diff(R, axis=0).T).sum())
    m = float(np.median(W[W > 0])) if (W > 0).any() else 1.2
    base = max(MIN_LINE_W, m * kscale)
    tol = 0.22; nds = _fit_run(R, tol)[0]
    while nds and len(nds) > max(2, int(3 + L_ / 16.0)) and tol < 1.0:
        tol *= 1.3; nds = _fit_run(R, tol)[0]
    if not nds or len(nds) < 2: return None
    for k, nd in enumerate(nds): nd["id"] = f"n{k + 1}"
    return {"path": path_from([(nds, False)]), "prof": width_profile(R, W, base, m, free_a, free_b, tag), "class": cls, "len": L_}


def _hex_L(hx):
    h = hx.lstrip("#"); rgb_v = np.array([[[int(h[i:i + 2], 16) for i in (0, 2, 4)]]], np.float32) / 255.0
    return float(cv2.cvtColor(rgb_v, cv2.COLOR_RGB2LAB)[0, 0, 0])


def fit_part_set(parts, masks, full, ink, clean, rgb, probs, ss=SS, mat_base=None):
    """every part -> its fitted construction: fills, shadow shapes read from the source's own values, and strokes laid down the source's own drawn lines. Nothing is drawn here; the finish is a separate choice"""
    n = len(parts)
    eye_boxes = np.zeros(full.shape, bool)
    for p in parts:
        if p.get("feature") == "eye" and p.get("box"):
            x, y, w_, h_ = [int(v) for v in p["box"]]; eye_boxes[y:y + h_, x:x + w_] = True
    FA = fine_analysis(rgb, masks, parts, ss, full)
    label = FA["label"]; x0, y0 = FA["box"][:2]
    strokes = trace_fine(FA, eye_boxes)
    for p in parts: p["_strokes"] = []
    for s in strokes: parts[s["part"] - 1]["_strokes"].append(s)
    fits = []; report = []; budgets = {}; shapes_px = {}
    rgb_u = cv2.resize(rgb[FA["box"][1]:FA["box"][3], FA["box"][0]:FA["box"][2]], (label.shape[1], label.shape[0]), interpolation=cv2.INTER_CUBIC)
    for i, (p, m1) in enumerate(zip(parts, masks)):
        name, mat = p["name"], p["material"]
        f = {"name": name, "mat": mat, "state": "drawn", "treat": p.get("treat", "trace"), "feature": p.get("feature"), "spec": p, "shadow": None, "deep": None, "light": None, "spots": [], "lines": [], "shadow_polys": [], "light_polys": [], "fill": None}
        fits.append(f)
        if f["treat"] == "easel":
            f["state"] = "pending"; report.append({"part": name, "nodes": 0, "state": "pending"}); continue
        if p.get("feature") == "eye":
            f["eye"], f["lines"], f["eye_pal"] = fit_eye(p, rgb); report.append({"part": name, "state": "feature", "lines": len(f["lines"])}); f["budget"] = int(p.get("budget") or 0); continue
        m = label == i + 1
        if not m.any():
            f["state"] = "empty"; report.append({"part": name, "nodes": 0, "state": "empty"}); probs.append(problem("CP_EMPTY_PART", name, "this part's mask is empty", "fix its regions or poly")); continue
        tuck = int(p.get("tuck", EXT_UNDER))
        ys, xs = np.nonzero(m); pad = (max(tuck, EXT_UNDER) + 8) * ss
        sy0, sy1 = max(int(ys.min()) - pad, 0), min(int(ys.max()) + pad + 1, label.shape[0]); sx0, sx1 = max(int(xs.min()) - pad, 0), min(int(xs.max()) + pad + 1, label.shape[1])
        msub = m[sy0:sy1, sx0:sx1]; abv = label[sy0:sy1, sx0:sx1] > i + 1
        ox, oy = x0 + sx0 / ss, y0 + sy0 / ss
        ext = msub | ((cv2.dilate(msub.astype(np.uint8), _ell(EXT_UNDER * ss)) > 0) & abv)
        if tuck > EXT_UNDER and abv.any():
            hh1, ww1 = msub.shape[0] // ss, msub.shape[1] // ss
            m_low = cv2.resize(msub.astype(np.uint8), (ww1, hh1), interpolation=cv2.INTER_AREA)
            cl = cv2.morphologyEx(m_low, cv2.MORPH_CLOSE, _ell(tuck))
            ext |= (cv2.resize(cl, (msub.shape[1], msub.shape[0]), interpolation=cv2.INTER_NEAREST) > 0) & abv
        hid = cv2.erode(abv.astype(np.uint8), _ell(ss)) > 0
        h_test = _hidden_tester(hid, ss, ox, oy) if hid.any() else None
        budget = _budget(p, m1); budgets[name] = budget; f["budget"] = budget
        soft = float(p.get("soft", 1.2))
        conts_ = fine_contours(ext, ss, ox, oy, 0.45, 18.0)
        if p.get("straighten"):                   # a rigid object (staff, blade, rail): its edges are straight runs, however the flood wandered along a dark neighbour (the part's setting, in units of tolerance)
            eps = float(p["straighten"]); conts_ = [_resample(np.asarray(cv2.approxPolyDP(c.astype(np.float32)[:, None, :], eps, True))[:, 0, :].astype(float), True, 1.0) for c in conts_]
        path, used = path_of(conts_, h_test, budget, soft)
        if path is None:
            f["state"] = "empty"; report.append({"part": name, "nodes": 0, "state": "empty"}); continue
        f["fill"] = path; f["used"] = used
        ys1, xs1 = np.nonzero(m1); f["box"] = [int(xs1.min()), int(ys1.min()), int(xs1.max() - xs1.min() + 1), int(ys1.max() - ys1.min() + 1)] if len(ys1) else [int(ox), int(oy), 1, 1]
        # the source's shadow shapes, read from its lightness with the lines inpainted out
        sh_mode, li_mode = p.get("shadow", "source"), p.get("light", "none")
        flat_sub = FA["flat"][sy0:sy1, sx0:sx1]; line_sub = FA["line"][sy0:sy1, sx0:sx1]
        core = cv2.erode(msub.astype(np.uint8), _ell(1.5 * ss)) > 0; core &= ~line_sub
        if not core.any(): core = msub
        deep_t, sh_t, li_t, _b = value_levels(flat_sub[core], int(p.get("levels", 4)), (_hex_L(mat_base[mat]) if mat_base and mat in mat_base else None), float(p.get("light_bias", 0.5))) if (sh_mode == "source" or li_mode == "source") else (None, None, None, 0.0)
        min_px = max(float(p.get("shadow_min", 18.0)), float(msub.sum()) / (ss * ss) * 0.004) * ss * ss; band = float(p.get("band_soft", 0.45)) * ss
        cover = msub | (cv2.dilate(msub.astype(np.uint8), _ell(2 * ss)) > 0) & ext
        bud_s = max(10, min(60, int(math.sqrt(float(msub.sum()) / (ss * ss)) / 3.0)))
        def shape(b, budget_, soft_=0.7, min_scale=1.0, tone=None):
            mm = _clean_fine(b, cover, band, min_px * min_scale)
            if not mm.any(): return None, []
            if tone:
                px = rgb_u[sy0:sy1, sx0:sx1][cv2.erode(mm.astype(np.uint8), _ell(ss)) > 0]
                if len(px) > 20: shapes_px.setdefault(mat, {}).setdefault(tone, []).append(px[:: max(1, len(px) // 4000)])
            conts = fine_contours(mm, ss, ox, oy, 0.25, min_px * min_scale / (ss * ss) * 0.5)
            pth, _u = path_of(conts, None, budget_, soft_, corner_deg=62.0)
            return pth, conts
        if sh_mode == "form":
            sm = _form_shadow(ext, tuple(p.get("light_dir", (-0.6, -0.8))), None, ss)
            sm = _clean_fine(sm, ext, band * 2, min_px)
            if sm.any():
                f["shadow"], f["shadow_polys"] = (lambda c: (path_of(c, None, bud_s, 1.2)[0], c))(fine_contours(sm, ss, ox, oy, 0.3, min_px / (ss * ss) * 0.5))
        elif sh_mode == "source" and sh_t is not None:
            f["shadow"], f["shadow_polys"] = shape(flat_sub < sh_t, bud_s, tone="shadow")
            if deep_t is not None:
                f["deep"], _pp = shape(flat_sub < deep_t, max(8, bud_s // 2), tone="deep")
        if li_mode == "source" and li_t is not None:
            f["light"], f["light_polys"] = shape(flat_sub > li_t, max(8, bud_s // 2), min_scale=0.3, tone="light")
        # the outline: the fitted contour itself (so colour and ink agree) wherever the drawing really has a line along it
        k_scale = float(p.get("line", 1.0))
        hw_near = cv2.dilate(FA["hw"], _ell(ss))
        fill_rings = [np.asarray(sp_["points"], float) for sp_ in CV.flatten(path, 0.2)]
        cj = 0
        for c in fill_rings:
            for R, fa, fb in contour_runs(c, h_test):
                if len(R) < 8: continue
                d_ = np.diff(R, axis=0); d_ = np.vstack([d_, d_[-1:]]); nrm = np.column_stack([-d_[:, 1], d_[:, 0]]) / (np.hypot(*d_.T)[:, None] + 1e-6)
                sa = _at(label, R + nrm * 3.0, FA); sb = _at(label, R - nrm * 3.0, FA)
                sil = float(np.mean((sa == 0) | (sb == 0))) > 0.5
                nb = np.concatenate([sa, sb]); nb = nb[(nb > 0) & (nb != i + 1)]
                same_mat = len(nb) > 0 and parts[int(np.bincount(nb).argmax()) - 1]["material"] == mat
                inked = _at(FA["near"], R, FA)
                if same_mat and float(np.mean(inked)) < 0.9: continue         # a cut made for naming (hand from arm), not a line in the drawing
                for a, b, fa2, fb2 in _inked_spans(inked, fa, fb):
                    Q = R[a:b + 1]
                    if len(Q) < 8: continue
                    W = np.minimum(2.0 * _at(hw_near, Q, FA), OUTLINE_W * 1.5 * k_scale)    # where a line runs into dark hair the half-maximum width takes the hair as line: the cap keeps the outline a line (estimated)
                    e = line_entry(Q, W, fa2, fb2, f"{name}c{cj}", "outline", k_scale * (1.0 if sil else 0.9))
                    if e: f["lines"].append(e); cj += 1
        # interior lines: the drawn lines inside the part
        fm = np.zeros(msub.shape, np.uint8)
        cv2.fillPoly(fm, [np.round((c - (ox, oy)) * ss).astype(np.int32) for c in fill_rings if len(c) >= 3], 1)
        fm_near = cv2.dilate(fm, _ell(ss)) > 0
        inset = cv2.distanceTransform(fm, cv2.DIST_L2, 3) / ss
        def lookup(fld, Q): return fld[np.clip(np.round((Q[:, 1] - oy) * ss).astype(int), 0, fld.shape[0] - 1), np.clip(np.round((Q[:, 0] - ox) * ss).astype(int), 0, fld.shape[1] - 1)]
        edge_b = (fm > 0) & (inset < 1.6)
        kept = []; min_len = float(p.get("min_line", 4.0))
        for s in sorted(p["_strokes"], key=lambda s: -s["len"]):
            Q = s["P"]; ins = lookup(fm_near, Q)
            lb_, nb_ = ndi.label(ins)
            if not nb_: continue
            run = int(np.argmax(np.bincount(lb_)[1:])) + 1; idx = np.nonzero(lb_ == run)[0]; a_, b_ = int(idx[0]), int(idx[-1])
            if b_ - a_ < 5: continue
            if not (a_ == 0 and b_ == len(Q) - 1): s = dict(s, P=Q[a_:b_ + 1], free_a=s["free_a"] if a_ == 0 else False, free_b=s["free_b"] if b_ == len(Q) - 1 else False, len=float(np.hypot(*np.diff(Q[a_:b_ + 1], axis=0).T).sum())); Q = s["P"]
            if s["len"] < min_len: continue
            if s["class"] == "outline" and float(np.mean(lookup(edge_b, Q))) > 0.65: continue      # the contour owns that line
            away = lookup(inset, Q) >= 2.6                                                        # the stretch of a stroke riding along the outline only doubles it, and the contour already owns that line: the interior stroke is the part that leaves it
            lb2, nb2 = ndi.label(away)
            for r2 in range(1, nb2 + 1):
                idx2 = np.nonzero(lb2 == r2)[0]; a2, b2 = int(idx2[0]), int(idx2[-1])
                if b2 - a2 < 3: continue
                Q2 = Q[a2:b2 + 1]; L2 = float(np.hypot(*np.diff(Q2, axis=0).T).sum())
                if L2 < min_len: continue
                kept.append(dict(s, P=Q2, free_a=s["free_a"] if a2 == 0 else False, free_b=s["free_b"] if b2 == len(Q) - 1 else False, len=L2))
        kept.sort(key=lambda t: -t["len"])
        limit = int(p.get("lines", max(16, int(math.sqrt(float(msub.sum()) / (ss * ss)) / 1.5))))
        kept_ = kept[:limit]
        for j, s in enumerate(kept_):
            Q = s["P"]; W = stroke_widths(Q, FA["hw"], FA)
            e = line_entry(Q, W, s["free_a"], s["free_b"], f"{name}{j}", s["class"], k_scale)
            if e: f["lines"].append(e)
        report.append({"part": name, "nodes": used, "budget": budget, "lines": len(f["lines"]), "lines_dropped": len(kept) - len(kept_), "shadow_shapes": sum(1 for x in (f["shadow"], f["deep"], f["light"]) if x)})
    tones = {}
    for mat, d in shapes_px.items():               # the palette's shadow and light tones are the source's own values in those shapes, reduced to one colour each (a named palette, not sampling)
        for tone, chunks in d.items():
            pxs = np.vstack(chunks)
            lab_ = cv2.cvtColor((pxs[None] / 255.0).astype(np.float32), cv2.COLOR_RGB2LAB)[0]
            ord_ = np.argsort(lab_[:, 0]); q = 0.5 if tone != "light" else 0.8
            tones.setdefault(mat, {})[tone] = rgb_hex(pxs[ord_[int(q * (len(pxs) - 1))]].astype(float))
    return fits, report, budgets, tones


def _inked_spans(inked, fa, fb):
    """indices of the stretches of a run that have a drawn line under them; a gap shorter than LOST_EDGE is kept, the line closes over it"""
    n = len(inked); idx = np.arange(n); ok = inked.astype(bool)
    bad, nb = ndi.label(~ok)
    if nb:
        keep = np.ones(n, bool)
        for lab_i in range(1, nb + 1):
            run = idx[bad == lab_i]
            if run[-1] - run[0] + 1 >= LOST_EDGE and 0 < run[0] and run[-1] < n - 1: keep[run] = False
            elif run[-1] - run[0] + 1 >= LOST_EDGE: keep[run] = False
        ok = keep
    lb, nr = ndi.label(ok)
    out = []
    for r in range(1, nr + 1):
        run = idx[lb == r]
        a, b = int(run[0]), int(run[-1])
        out.append((a, b, fa if a == 0 else False, fb if b == n - 1 else False))
    return out



def cmd_redraw(a):
    doc = Doc(a.doc); info = _info(doc)
    if info is None: return verdict("redraw", [problem("NOT_INGESTED", doc.path, "no ingest yet", "copypaper ingest")], code=2)
    spec = json.load(open(a.parts)); A = load_analysis(doc)
    bad = check_stamps(info, spec)
    if bad and not a.skip_looking_for_tests:
        return verdict("redraw", [problem("CP_NOT_LOOKED", p, "the page's printed code must come back", "Read every plan page and report its code and what you saw") for p in bad[:8]], code=1)
    probs = validate_parts(spec, info, A["full"])
    if any(p["severity"] == "FAIL" for p in probs): return verdict("redraw", probs, code=1)
    rgb = _source_rgb(info["image"])
    full, ink, clean = A["full"], A["ink"], A["clean"]; H, W = full.shape
    parts = spec["parts"]
    masks = [_mask_of(p, full, full.shape) for p in parts]
    mat_masks = {}
    for p, m in zip(parts, masks):
        if p.get("feature") == "eye": continue
        mat_masks.setdefault(p["material"], np.zeros(full.shape, bool)); mat_masks[p["material"]] |= m
    colors = {}; palette = {}
    for mat, m in sorted(mat_masks.items()):
        sw = sample_material(rgb, m & ~ink) or {"base": "#888888", "shadow": None, "light": None}
        colors[mat] = ramp_entry(sw, mat); palette[mat] = sw
    colors.setdefault("white", {"local": "#fff9f2"}); colors.setdefault("blush", {"local": "#e68778"})
    for p in parts:
        if p.get("feature") == "eye" and p.get("box"):
            x, y, w_, h_ = [int(v) for v in p["box"]]; bx = rgb[y:y + h_, x:x + w_]; lab = cv2.cvtColor((bx / 255.0).astype(np.float32), cv2.COLOR_RGB2LAB)
            c = np.hypot(lab[..., 1], lab[..., 2]); hx = rgb_hex(np.median(bx[c > np.percentile(c, 90)], axis=0))
            colors.setdefault(p["material"], tones_entry(hx)); palette.setdefault(p["material"], {"base": hx})
    fits, report, budgets, tones = fit_part_set(parts, masks, full, ink, clean, rgb, probs, int(spec.get("ss", SS)), {m: sw["base"] for m, sw in palette.items()})
    for mat, t in tones.items():
        if mat in colors and "tones" in colors[mat]:
            colors[mat] = tones_entry(palette[mat]["base"], t.get("shadow") or palette[mat].get("shadow"), t.get("light") or palette[mat].get("light"), t.get("deep") or palette[mat].get("deep"))
    for f in fits: colors.update(f.get("eye_pal") or {})
    ink_entries = {_ink_name(mat): {"local": _ink_hex(sw["base"]), "role": "accent"} for mat, sw in palette.items()}
    bg_hex = rgb_hex(np.median(rgb[full == 0], axis=0))
    pal_ops = [{"op": "palette_set", "id": "cp_palette", "name": "copypaper", "colors": colors},
               {"op": "palette_set", "id": "cp_inks", "name": "inks", "colors": ink_entries},
               {"op": "palette_set", "id": "cp_paper", "name": "paper", "colors": {"paper": {"local": bg_hex}}}]
    from easel import apply_ops
    finish = a.finish
    if getattr(doc.state(), "copypaper", {}).get("parts"):      # a redraw starts from the underlay on a new branch; the earlier attempt stays in history
        base = next(r["id"] for r in doc.effective()[0] if r["op"].get("op") == "copypaper_underlay")
        nm = f"redraw_{1 + sum(1 for b in doc.refs['branches'] if b.startswith('redraw_'))}"
        doc.refs["branches"][nm] = base; doc.refs["head"] = nm; doc.save_refs()
    ops = pal_ops + (emit_raster(fits, W, H) if finish == "raster" else emit_vector(fits, W, H))
    apply_ops(doc, ops, False, "easel.copypaper.redraw")
    twin = None
    if a.vector_twin:
        tw = Doc.create(a.vector_twin, W, H, doc.meta["ppu"], 1, "copypaper vector finish, comparison only")
        st = doc.state(); cp = st.copypaper
        apply_ops(tw, [{"op": "copypaper_underlay", "path": cp["path"], "sha256": cp["sha256"], "generated": cp.get("generated"), "owned": cp.get("owned"), "w": W, "h": H, "scale": 1.0, "finish": "vector"}] + pal_ops + emit_vector(fits, W, H), False, "easel.copypaper.redraw")
        twin = tw.path
    info["parts"] = [{k: v for k, v in p.items() if not k.startswith("_")} for p in parts]; info["budgets"] = budgets
    _save_info(doc, info)
    probs += _budget_problems(report)
    return verdict("redraw", probs, ["easel.py copypaper recolor " + doc.path, f"easel.py look {doc.path} full"], doc=doc.path, parts=report, ops=len(ops), finish=finish, vector_twin=twin)


# ============================================================================================ the two finishes, from the same fitted curves
def emit_vector(fits, W, H):
    """comparison finish: the fitted curves as filled shapes and strokes on vector layers. Final art is raster; this exists so the difference can be seen"""
    ops = [{"op": "layer", "name": "cp_background", "kind": "vector"}, {"op": "shape", "layer": "cp_background", "id": "cp_background_fill", "shape": {"type": "rect", "xywh": [0, 0, W, H]}, "fill": "paper", "line": None}]
    for f in fits:
        L = f"cp_{f['name']}"; name, mat = f["name"], f["mat"]; items = []
        ops.append({"op": "layer", "name": L, "kind": "vector"})
        if f["feature"] == "eye":
            for k, d in enumerate(f["eye"]):
                iid = f"{name}_e{k}"; items.append(iid)
                ops.append({"op": "shape", "layer": L, "id": iid, "shape": d["path"], "fill": d["fill"], "line": None, **({"opacity": d["opacity"]} if d.get("opacity", 1) != 1 else {})})
            for j, l in enumerate(f["lines"]):
                iid = f"{name}_l{j}"; items.append(iid); ops.append({"op": "stroke", "layer": L, "id": iid, "gesture": {"g": "path", "path": l["path"], "width": l["prof"]}, "color": _ink_name(mat), "taper": [0, 0]})
            ops.append(_part_op(f, [L], items)); continue
        if f["fill"] is not None:
            fid = f"{name}_fill"; items.append(fid)
            ops.append({"op": "shape", "layer": L, "id": fid, "shape": f["fill"], "fill": mat, "line": None})
            for tag, tone in (("shadow", "shadow"), ("deep", "deep"), ("light", "light")):
                if f.get(tag):
                    iid = f"{name}_{tag}"; items.append(iid); ops.append({"op": "shape", "layer": L, "id": iid, "shape": f[tag], "fill": f"{mat}.{tone}", "line": None, "clip": fid})
            for j, sp in enumerate(f["spots"]):
                iid = f"{name}_spot{j}"; items.append(iid); ops.append({"op": "shape", "layer": L, "id": iid, "shape": sp, "fill": _ink_name(mat), "line": None})
            for j, l in enumerate(f["lines"]):
                iid = f"{name}_l{j}"; items.append(iid); ops.append({"op": "stroke", "layer": L, "id": iid, "gesture": {"g": "path", "path": l["path"], "width": l["prof"]}, "color": _ink_name(mat), "taper": [0, 0]})
        ops.append(_part_op(f, [L], items))
    return ops


def _brush_ink(size):
    """the line brush: a firm round pen whose width follows pressure (estimated: G-pen-like, like round but harder to the tip)"""
    return {"base": "round", "size": round(size, 3), "hardness": 0.74, "spacing": 0.06, "flow": 1.0, "taper": None,
            "size_effector": {"min": 0.08, "pressure": [[0, 0.08], [1, 1]]}}


def _pressure_from(prof, n=16):
    """stroke width profile -> brush size and a pressure array; long strokes get more samples so the source's thick and thin survive (estimated: 1 sample per 2-3 units, capped)"""
    n = int(np.clip(max(n, len(prof) * 2), 16, 80))
    us = np.array([q[0] for q in prof], float); ws = np.array([q[1] for q in prof], float); top = max(float(ws.max()), 1e-3)
    return top, [round(float(v), 3) for v in np.clip(np.interp(np.linspace(0, 1, n), us, ws) / top, 0.04, 1.0)]


def _soft(size, opacity, flow=0.3, hard=0.0):
    return {"base": "soft", "size": round(float(size), 2), "opacity": round(float(opacity), 3), "flow": flow, "hardness": hard, "spacing": 0.08, "buildup": True}


def _poly_gesture(P, step=9.0):
    Q = _resample(np.asarray(P, float), False, step)
    return {"g": "points", "points": np.round(Q, 2).tolist(), "smooth": True, "pressure": "even", "speed": "even", "tremor": 0.3}


def _part_kind(p):
    m = p.get("kind") or p["material"]
    for k in ("hair", "skin", "wood"):
        if k in m: return k
    return "cloth"


def paint_recipe(f, Ls, Ll):
    """colour on a part's clipped layers: the source's own value shapes as crisp cel fills (shadow, deep, light), then soft airbrush only as a small accent along the shadow and sheen edges. `accent` (0 turns it off, default per kind) is the part's setting"""
    ops = []; name, mat = f["name"], f["mat"]; spec = f["spec"]; kind = _part_kind(spec); x, y, w, h = f["box"]; q = min(w, h)
    def airbrush(layer, gest, size, op_, col, flow=0.3, hard=0.0):
        ops.append({"op": "paint", "layer": layer, "gesture": gest, "brush": _soft(size, op_, flow, hard), "color": col})
    def line(a, b): return {"g": "line", "from": [round(a[0], 1), round(a[1], 1)], "to": [round(b[0], 1), round(b[1], 1)], "pressure": "even", "speed": "even", "tremor": 0.4}
    edge = max(3.0, min(10.0, q * 0.05))
    accent = float(spec.get("accent", {"skin": 0.1, "hair": 0.12}.get(kind, 0.08)))
    if f.get("shadow") is not None:
        ops.append({"op": "copypaper_fill", "layer": Ls, "path": f["shadow"], "color": f"{mat}.shadow", "soft": 0.25})
        if accent > 0:
            for P in f["shadow_polys"][:4]:
                airbrush(Ls, _poly_gesture(P), edge, accent, f"{mat}.shadow")
    if f.get("deep") is not None:
        ops.append({"op": "copypaper_fill", "layer": Ls, "path": f["deep"], "color": f"{mat}.deep", "soft": 0.2})
    if kind == "hair":
        if accent > 0:
            for P in f["light_polys"][:6]:
                airbrush(Ll, _poly_gesture(P), max(3.0, q * 0.02), accent, f"{mat}.light", 0.25)
    elif kind == "wood" and f.get("shadow") is None and f.get("light") is None:         # a long round shaft with no value shapes of its own: a soft shadow down one side, a thin painted light down the other
        off = float(spec.get("shaft_offset", 3.5)); (a0, b0), (a1, b1) = ((x, y), (x + w, y + h))
        airbrush(Ls, line((a0 + off, b0 + off * .9), (a1 + off, b1 + off * .9)), 9.0, 0.42, f"{mat}.shadow", 0.3)
        airbrush(Ll, line((a0 - off * .7, b0 - off * .7), (a1 - off * .7, b1 - off * .7)), 3.5, 0.55, f"{mat}.light", 0.4, 0.4)
    if f.get("light") is not None:
        ops.append({"op": "copypaper_fill", "layer": Ll, "path": f["light"], "color": f"{mat}.light", "opacity": float(spec.get("light_opacity", 0.75 if kind == "hair" else 0.9)), "soft": 0.5 if kind == "hair" else 0.25})
    for b in spec.get("blush", []):
        cx, cy, r = b
        for s_, o_ in ((r * 2.6, 0.22), (r * 1.4, 0.26)):
            airbrush(Ls, {"g": "line", "from": [cx - r, cy], "to": [cx + r, cy], "pressure": "even", "speed": "even"}, s_, o_, "blush", 0.28)
    return ops


def _guide_ops(guide, name, shapes, lines):
    """the part's hidden construction, on its own non-exporting guide layer: shapes define the region, strokes define the ink paths. Paint is compared against this (pixelcheck)"""
    why = "copypaper construction: the fitted curve of this part, on a non-exporting guide layer"
    ops = [{"op": "layer", "name": guide, "kind": "guide", "export": False}]
    for k, sh in enumerate(shapes):
        ops.append({"op": "shape", "layer": guide, "id": f"{name}_construction" + (str(k) if k else ""), "shape": sh, "fill": None, "line": 0.6, "line_color": "ink", "cause": why})
    for j, l in enumerate(lines):
        ops.append({"op": "stroke", "layer": guide, "id": f"{name}_g{j}", "gesture": {"g": "path", "path": l["path"]}, "color": "ink", "weight": 0.6, "cause": why})
    return ops


EDGES = {"flat": "crisp", "line": "crisp", "shade": "any", "light": "soft"}


def _meta_op(layer, part, role, cid, edge=None):
    return {"op": "copypaper_layer", "layer": layer, "part": part, "paint_role": role, "construction": cid, "edge": edge or EDGES[role]}


def _rect_path(W, H):
    return {"type": "path", "fill_rule": "evenodd", "subpaths": [{"closed": True, "nodes": [{"id": f"n{i}", "p": p, "in": None, "out": None, "join": "corner"} for i, p in enumerate(([0, 0], [W, 0], [W, H], [0, H]))]}]}


def emit_raster(fits, W, H):
    """the finish: raster flats, clipped raster shade and light, brush lines with pressure and hand wobble. Each named part keeps its own raster layers; each carries meta.part, meta.role, meta.edge and meta.construction, and its fitted curves stay on its own non-exporting guide layer"""
    bg = _rect_path(W, H)
    ops = [{"op": "layer", "name": "cp_background", "kind": "raster"}, {"op": "copypaper_fill", "layer": "cp_background", "path": bg, "color": "paper"}]
    ops += _guide_ops("cp_background_guide", "background", [bg], []) + [_meta_op("cp_background", "background", "flat", "cp_background_guide")]
    for f in fits:
        name, mat = f["name"], f["mat"]; Lf, Ls, Lh, Ll = f"cp_{name}", f"cp_{name}_shade", f"cp_{name}_light", f"cp_{name}_line"; guide = f"cp_{name}_guide"
        ops += [{"op": "layer", "name": Lf, "kind": "raster"}, {"op": "layer", "name": Ls, "kind": "raster", "clip": True}, {"op": "layer", "name": Lh, "kind": "raster", "clip": True}, {"op": "layer", "name": Ll, "kind": "raster"}]
        layers = [Lf, Ls, Lh, Ll]
        shapes = [d["path"] for d in (f.get("eye") or []) if d["on"] == "flat"] if f["feature"] == "eye" else ([f["fill"]] if f["fill"] is not None else [])
        ops += _guide_ops(guide, name, shapes, f["lines"])
        light_edge = "any" if f["feature"] != "eye" and (f.get("light") is not None or _part_kind(f["spec"]) == "wood") else None     # a light read from the source's own value shape is a crisp cel shape, like a thin painted highlight down a staff
        ops += [_meta_op(Lf, name, "flat", guide), _meta_op(Ls, name, "shade", guide), _meta_op(Lh, name, "light", guide, light_edge), _meta_op(Ll, name, "line", guide)]
        if f["feature"] == "eye":
            for d in f["eye"]:
                L_ = {"flat": Lf, "paint": Ls, "line": Ll}[d["on"]]
                ops.append({"op": "copypaper_fill", "layer": L_, "path": d["path"], "color": d["fill"], **({"opacity": d["opacity"]} if d.get("opacity", 1) != 1 else {})})
            for l in f["lines"]:
                size, pr = _pressure_from(l["prof"])
                ops.append({"op": "paint", "layer": Ll, "gesture": {"g": "path", "path": l["path"], "pressure": pr, "tremor": 0}, "brush": _brush_ink(size), "color": _ink_name(mat)})
            ops.append(_part_op(f, layers, [])); continue
        if f["fill"] is not None:
            ops.append({"op": "copypaper_fill", "layer": Lf, "path": f["fill"], "color": mat})
            ops += paint_recipe(f, Ls, Lh)
            for sp in f["spots"]:
                ops.append({"op": "copypaper_fill", "layer": Ll, "path": sp, "color": _ink_name(mat), "soft": 0.3})
            for l in f["lines"]:
                size, pr = _pressure_from(l["prof"])
                ops.append({"op": "paint", "layer": Ll, "gesture": {"g": "path", "path": l["path"], "pressure": pr, "tremor": 0}, "brush": _brush_ink(size), "color": _ink_name(mat)})
        ops.append(_part_op(f, layers, []))
    return ops


def _budget_problems(report):
    return [problem("CP_OVER_BUDGET", r["part"], f"{r['nodes']} points against a budget of {r['budget']}", "give it a budget it can meet, or split the part") for r in report if r.get("nodes", 0) and r.get("budget") and r["nodes"] > r["budget"]]


def _ink_name(mat): return f"ink_{mat}"


def _ink_hex(h):
    """the line colour of a material: its own hue, very dark (estimated, the usual coloured-line recipe)"""
    import colourmgmt as CM
    L, C, hue = CM.oklch(h)
    return CM.from_oklch(min(L, 0.34) * 0.62, min(C, 0.09), hue)[0]


def _part_op(f, layers, items):
    return {"op": "copypaper_part", "name": f["name"], "layer": layers[0], "layers": list(layers), "material": f["mat"], "budget": int(f.get("budget") or 0), "items": list(items), "state": f["state"],
            **({"nodes": f["used"], "path": f["fill"]} if f.get("fill") is not None else {})}


# ============================================================================================ eye feature: fitted, not traced pixel by pixel
def _ellipse_path(c, rx, ry):
    k = 0.5522847; cx, cy = c
    pts = [(cx + rx, cy), (cx, cy + ry), (cx - rx, cy), (cx, cy - ry)]
    def nd(i, p, a, b): return {"id": f"n{i}", "p": [round(p[0], 2), round(p[1], 2)], "in": [round(a[0], 2), round(a[1], 2)], "out": [round(b[0], 2), round(b[1], 2)], "join": "smooth"}
    return {"type": "path", "fill_rule": "evenodd", "subpaths": [{"closed": True, "nodes": [nd(1, pts[0], (0, -k * ry), (0, k * ry)), nd(2, pts[1], (k * rx, 0), (-k * rx, 0)), nd(3, pts[2], (0, k * ry), (0, -k * ry)), nd(4, pts[3], (-k * rx, 0), (k * rx, 0))]}]}


def fit_eye(spec, rgb):
    """an eye from the source eye, at 8x: sclera, sclera shadow, iris, its shadow and light, pupil, catchlights as closed shapes; lashes and crease as real brush strokes down the dark marks with the widths the marks have, so a heavy wedge lash is a thick stroke that tapers. -> (fills, lines, extra palette)"""
    x, y, w, h = [int(v) for v in spec["box"]]
    up = 8; crop = rgb[y:y + h, x:x + w]
    big = cv2.resize(crop, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255.0
    lab = cv2.cvtColor(np.clip(big, 0, 1), cv2.COLOR_RGB2LAB); L = lab[..., 0]; C = np.hypot(lab[..., 1], lab[..., 2])
    skin_L = float(np.median(np.concatenate([L[:up, :].ravel(), L[-up:, :].ravel()])))
    dark = L < min(32.0, skin_L * 0.5)
    skin_C = float(np.median(np.concatenate([C[:up, :].ravel(), C[-up:, :].ravel()])))
    white = (L > max(58.0, skin_L * 0.9)) & (C < min(20.0, skin_C * 0.72))          # sclera is paler than the skin around it, and less coloured
    iris = (C > max(26.0, skin_C + 8.0)) & (L < skin_L * 0.92) & ~dark              # the iris is more colourful than the skin around it; plain darker skin near the lashes is not iris
    if iris.sum() < 16 * up or white.sum() < 8: return [], [], {}
    li, ni = ndi.label(iris)
    iris = li == (1 + int(np.argmax(ndi.sum(iris, li, range(1, ni + 1)))))     # the iris is one blob; skin-coloured specks elsewhere in the box are not
    lw, nw = ndi.label(white)
    near = ndi.binary_dilation(iris, iterations=up * 3)
    white = np.isin(lw, [i for i in range(1, nw + 1) if (near & (lw == i)).any()])    # background showing through a gap in the hair is white too: only the white touching the iris is the eye
    if not white.any(): return [], [], {}
    ys, xs = np.nonzero(iris); ix0, ix1 = int(xs.min()), int(xs.max()); iy1 = int(ys.max())
    # the iris is cut by the upper lid and its dark top reads as ink, so the circle comes from the lower outer edge of the coloured crescent (least-squares circle through the lowest point of each column)
    colpts = np.array([[xc, int(ys[xs == xc].max())] for xc in np.unique(xs)], float)
    A_ = np.column_stack([2 * colpts[:, 0], 2 * colpts[:, 1], np.ones(len(colpts))]); b_ = (colpts ** 2).sum(1)
    sol = np.linalg.lstsq(A_, b_, rcond=None)[0]; cx_px, cy_px = float(sol[0]), float(sol[1]); r_px = float(math.sqrt(max(1.0, sol[2] + cx_px ** 2 + cy_px ** 2)))
    rx_px = r_px; ry_px = r_px * 1.1
    crescent_w = float(ix1 - ix0 + 1)
    r_px = float(np.clip(r_px, crescent_w * 0.6, crescent_w * 0.82))           # the crescent spans most of the iris: its width bounds the circle, however few points the fit had
    if abs(cx_px - (ix0 + ix1) / 2.0) > r_px: cx_px = (ix0 + ix1) / 2.0
    rx_px = r_px; ry_px = r_px * 1.1; cy_px = iy1 - ry_px if not (iy1 - cy_px < r_px * 1.6 and iy1 - cy_px > 0) else cy_px
    cxd, cyd = cx_px / up + x, cy_px / up + y; rx, ry = max(2.6, rx_px / up), max(3.0, ry_px / up)
    yy, xx = np.indices(L.shape); E = ((xx - cx_px) / rx_px) ** 2 + ((yy - cy_px) / ry_px) ** 2 <= 1.0
    mat = spec["material"]; out = []
    def closed_of(mask, budget, min_area_px=40, sigma=0.25):
        conts = mask_contours(mask, up * 0.55, min_area_px)
        if not conts: return None
        nodes, _ = fit_contour(conts[0] / up + (x, y), None, budget, sigma, 55.0, True, step=0.25)
        return path_from([(nodes, True)]) if nodes else None
    lash = ndi.binary_fill_holes(dark) & ~(E & (yy > cy_px - ry_px * 0.15))
    lash = cv2.GaussianBlur(lash.astype(np.float32), (0, 0), up * 0.22) > 0.5
    lab_l, n = ndi.label(lash)
    if n:
        ring = ndi.binary_dilation(E, iterations=up * 5)                  # a dark mark in the box that does not reach the eye is hair or shadow, not lash
        sz = ndi.sum(lash, lab_l, range(1, n + 1)); touch = ndi.maximum(ring.astype(np.uint8), lab_l, range(1, n + 1))
        lash = np.isin(lab_l, 1 + np.where((sz >= (1.5 * up) ** 2) & (np.asarray(touch) > 0))[0])
    under = lash & ndi.binary_dilation(white | E, iterations=int(up * 1.5))          # only a thin band of the lash overlies the eye's flat, so the white cannot peek past the lash stroke
    open_m = cv2.morphologyEx((white | E | under).astype(np.uint8), cv2.MORPH_CLOSE, _ell(up // 2)) > 0
    white_path = closed_of(open_m, 16, sigma=0.5)
    if white_path is None: return [], [], {}
    out.append({"path": white_path, "fill": "white", "on": "flat"})
    pal = {}
    grey = open_m & (C < 20.0) & (L < max(66.0, skin_L * 0.93)) & (L > 38.0) & ~E
    if int(grey.sum()) > (1.5 * up) ** 2:
        hx = rgb_hex(np.median(big[grey], axis=0) * 255); pal_name = f"sclera_{spec['name']}"; pal[pal_name] = {"local": hx}
        p3 = closed_of(_keep_large(grey, up * up * 2), 14)
        if p3: out.append({"path": p3, "fill": pal_name, "on": "paint"})
    # iris body, darker top, lighter bottom, pupil
    out += [{"path": _ellipse_path((cxd, cyd), rx, ry), "fill": mat, "on": "paint"},
            {"path": _ellipse_path((cxd, cyd - ry * .45), rx * 1.03, ry * .72), "fill": f"{mat}.shadow", "on": "paint"},
            {"path": _ellipse_path((cxd + rx * .05, cyd + ry * .55), rx * .62, ry * .34), "fill": f"{mat}.light", "on": "paint", "opacity": .9},
            {"path": _ellipse_path((cxd, cyd - ry * .08), rx * .38, ry * .5), "fill": "ink", "on": "paint"}]
    bright = E & (L > max(82.0, skin_L * 1.02))
    lb_b, nb_b = ndi.label(bright); catch = 0
    for j in (np.argsort(-ndi.sum(bright, lb_b, range(1, nb_b + 1)))[:2] if nb_b else []):
        mb = lb_b == j + 1
        if int(mb.sum()) < (up * 0.6) ** 2: continue
        pb = closed_of(mb, 8, 8, 0.12)
        if pb: out.append({"path": pb, "fill": "white", "on": "paint"}); catch += 1
    if not catch:
        out += [{"path": _ellipse_path((cxd - rx * .34, cyd - ry * .38), rx * .34, rx * .4), "fill": "white", "on": "paint"}]
    # lashes and crease as brush strokes
    lines = []
    if lash.any():
        dist = cv2.distanceTransform(lash.astype(np.uint8), cv2.DIST_L2, 5) / up
        edges, jc = _skeleton_graph(lash, centroids=False)
        for e in edges: e["P"] = e["P"] / up + (x, y)
        for ci, ch in enumerate(merge_edges(edges, jc, min_spur=2.5, tangent_deg=150.0)):
            P = _resample(ch["P"], False, 0.3)
            if len(P) < 6: continue
            P = ndi.gaussian_filter1d(P, 3.0, axis=0, mode="nearest")
            L_ = float(np.hypot(*np.diff(P, axis=0).T).sum())
            if L_ < 3.0: continue
            xi = np.clip(np.round((P[:, 0] - x) * up).astype(int), 0, dist.shape[1] - 1); yi = np.clip(np.round((P[:, 1] - y) * up).astype(int), 0, dist.shape[0] - 1)
            W = 2.0 * dist[yi, xi]
            e = line_entry(P, W, ch["free_a"], ch["free_b"], f"{spec['name']}_lash{ci}", "outline", 1.0)
            if e: lines.append(e)
    lid = (L < min(52.0, skin_L * 0.68)) & ~ndi.binary_dilation(dark, iterations=up) & ndi.binary_dilation(E, iterations=int(up * 2.5)) & (yy > cy_px)        # the lower lid: a thin brown line under the iris, too light for the dark mask
    if lid.sum() > (up * 1.2) ** 2:
        dist_l = cv2.distanceTransform(lid.astype(np.uint8), cv2.DIST_L2, 5) / up
        edges, jc = _skeleton_graph(lid, centroids=False)
        for e_ in edges: e_["P"] = e_["P"] / up + (x, y)
        for ci, ch in enumerate(merge_edges(edges, jc, min_spur=2.0, tangent_deg=145.0)):
            P = _resample(ch["P"], False, 0.3)
            if len(P) < 10: continue
            P = ndi.gaussian_filter1d(P, 1.2, axis=0, mode="nearest")
            xi = np.clip(np.round((P[:, 0] - x) * up).astype(int), 0, dist_l.shape[1] - 1); yi = np.clip(np.round((P[:, 1] - y) * up).astype(int), 0, dist_l.shape[0] - 1)
            e = line_entry(P, np.maximum(2.0 * dist_l[yi, xi], 0.5), ch["free_a"], ch["free_b"], f"{spec['name']}_lid{ci}", "detail", 0.85)
            if e: lines.append(e)
    return out, lines, pal


def _keep_large(m, min_px):
    l, n = ndi.label(m)
    if not n: return m
    sz = ndi.sum(m, l, range(1, n + 1))
    return np.isin(l, 1 + np.where(sz >= min_px)[0])


# ============================================================================================ recolor
def cmd_recolor(a):
    import colourmgmt as CM
    doc = Doc(a.doc); info = _info(doc)
    st = doc.state(); cp = getattr(st, "copypaper", None)
    if cp is None: return verdict("recolor", [problem("NOT_INGESTED", doc.path, "not a copypaper document", "copypaper ingest")], code=2)
    if not cp.get("parts"): return verdict("recolor", [problem("CP_NOT_DRAWN", doc.path, "nothing is redrawn yet", "copypaper redraw")], code=2)
    from easel import apply_ops
    target = {}; pal = st.pal.c; mats = sorted({p["material"] for p in cp["parts"].values()})
    if a.palette:
        src = json.load(open(a.palette)); target.update(src.get("colors", src))
    if a.set: target.update(json.loads(a.set))
    if a.book:
        kind, name = a.book.split(":", 1); import colorbook as CB
        target["__book__"] = {"kind": kind, "name": name}
    h = float(a.harmonise or 0)
    colors = {}
    if target.pop("__book__", None) is not None:
        kind, name = a.book.split(":", 1)
        return_book = CM.book_pool({"kind": kind, "name": name})
        base = return_book[0]
        for m, c in zip(mats, base + return_book[1]):
            target.setdefault(m, c)
    for m in mats:
        tones = pal.get(m)
        if tones is None: continue
        new = target.get(m)
        def adj(hx, tone):
            """re-worked colour: a little more chroma, shadows moved toward a cool hue and away from grey (estimated, the usual cel recipe)"""
            L, C, hu = CM.oklch(hx)
            if tone == "base": C = min(.28, C * (1 + .22 * h))
            elif tone == "shadow": L *= 1 - .05 * h; C = min(.24, C * (1 + .3 * h)); hu = hu - 14 * h
            elif tone == "light": L = min(.96, L + .03 * h); C *= (1 + .08 * h)
            return CM.from_oklch(L, C, hu)[0]
        base = adj(new if new else tones["base"], "base") if (h or new) else tones["base"]
        if new:
            L0, C0, h0 = CM.oklch(tones["base"]); L1, C1, h1 = CM.oklch(base)
            def shifted(hx):
                L, C, hu = CM.oklch(hx); return CM.from_oklch(L + (L1 - L0), C * (C1 / max(C0, .005)), hu + (h1 - h0))[0]
            shadow, light = shifted(tones["shadow"]), shifted(tones["light"])
        else:
            shadow = adj(tones["shadow"], "shadow") if h else tones["shadow"]
            light = adj(tones["light"], "light") if h else tones["light"]
        colors[m] = tones_entry(base, shadow, light)
    ops = [{"op": "update", "target": "cp_palette", "set": {"colors": colors}}]
    if a.background: ops.append({"op": "update", "target": "cp_paper", "set": {"colors": {"paper": {"local": a.background}}}})
    if a.pass_file: ops += json.load(open(a.pass_file))
    r = apply_ops(doc, ops, False, "easel.copypaper.recolor")
    pal2 = doc.state().pal.c
    return verdict("recolor", [], [f"easel.py copypaper rework {doc.path} ACTIONS.json", f"easel.py check {doc.path}", f"easel.py look {doc.path} full"], doc=doc.path, palette={m: pal2[m]["base"] for m in mats if m in pal2})


# ============================================================================================ rework
def raster_from_items(st, layer):
    """a built vector layer -> ops that paint the same forms on the part's raster layer: same fills and the same line brush as every traced part"""
    ops = []
    for it in raw_items(st.layer(layer)):
        sp = it.get("spec") or {}
        shp = sp.get("shape")
        if isinstance(shp, dict) and shp.get("type") == "path" and sp.get("fill"):
            ops.append({"op": "copypaper_fill", "path": shp, "color": sp["fill"], **({"opacity": sp["opacity"]} if sp.get("opacity", 1) != 1 else {})})
        g = sp.get("gesture") or {}
        if g.get("g") == "path" and g.get("path"):
            prof = g.get("width")
            if isinstance(prof, (int, float)) or prof is None: prof = [[0, float(prof or 1.2)], [1, float(prof or 1.2)]]
            size, pr = _pressure_from(prof)
            ops.append({"op": "paint", "gesture": {"g": "path", "path": g["path"], "pressure": pr, "tremor": 0.14}, "brush": _brush_ink(size), "color": sp.get("color", "ink")})
        elif it.get("geom") is not None and sp.get("fill") and not isinstance(shp, dict):
            raise BadOp(f"item {it['id']} is a '{it.get('kind')}' with no path", "raster_from_items handles path shapes and path strokes (hand, foot3d, held_prop all make these)")
    return ops


def cmd_rework(a):
    doc = Doc(a.doc); st = doc.state(); cp = getattr(st, "copypaper", None)
    if cp is None: return verdict("rework", [problem("NOT_INGESTED", doc.path, "not a copypaper document", "copypaper ingest")], code=2)
    actions = json.load(open(a.actions)).get("actions", [])
    from easel import apply_ops
    done = []
    for i, act in enumerate(actions):
        k = act.get("kind")
        st = doc.state(); parts = st.copypaper["parts"]
        if k in ("recolor", "replace") and act.get("part") not in parts:
            return verdict("rework", [problem("CP_NO_PART", act.get("part"), "no such part", f"parts: {sorted(parts)}")], code=2)
        if k == "recolor":
            part = parts[act["part"]]; mat = part["material"]
            users = [n for n, p in parts.items() if p["material"] == mat]
            if users != [act["part"]]:
                return verdict("rework", [problem("CP_SHARED_MATERIAL", act["part"], f"material {mat} is also used by {users}", "change the material for all of them with `recolor --set`, or give this part its own material in PARTS.json")], code=1)
            import colourmgmt as CM
            pal = st.pal.c[mat]; L0, C0, h0 = CM.oklch(pal["base"]); L1, C1, h1 = CM.oklch(act["color"])
            def shifted(hx):
                L, C, hu = CM.oklch(hx); return CM.from_oklch(L + (L1 - L0), C * (C1 / max(C0, .005)), hu + (h1 - h0))[0]
            colors = {mat: tones_entry(act["color"], shifted(pal["shadow"]), shifted(pal["light"]))}
            apply_ops(doc, [{"op": "update", "target": "cp_palette", "set": {"colors": colors}}], False, "easel.copypaper.rework")
            done.append({"action": "recolor", "part": act["part"], "color": act["color"]})
        elif k == "replace":
            part = parts[act["part"]]; layers = part.get("layers") or [part["layer"]]; base = layers[0]
            build = f"{base}_build"
            ops = [{"op": "copypaper_clear", "layer": L} for L in layers if st.layer(L, required=False) is not None]
            ops.append({"op": "layer", "name": build, "kind": "vector", "visible": False, "export": False})
            for o in act.get("with", []):
                o = dict(o); o["layer"] = build; ops.append(o)
            apply_ops(doc, ops, False, "easel.copypaper.rework")
            st = doc.state(); painted = []
            built = sorted((L.name for L in st.layers if L.name == build or L.name.startswith(build + "_")), key=lambda n: (not n.endswith("_back"), n))     # hand.py draws the fingers behind a shaft on a sibling _back layer: paint it first, and hide every build layer
            for n in built:
                for o in raster_from_items(st, n):
                    o["layer"] = layers[0]; painted.append(o)
                painted.append({"op": "layer", "name": n, "visible": False, "export": False})
            roles = ("flat", "shade", "light", "line")
            painted += [_meta_op(L_, act["part"], r_, build) for L_, r_ in zip(layers, roles)]
            painted.append({"op": "copypaper_part", "name": act["part"], "layer": base, "layers": layers, "material": part["material"], "budget": 0, "items": [], "state": "reworked"})
            apply_ops(doc, painted, False, "easel.copypaper.rework")
            done.append({"action": "replace", "part": act["part"], "ops": len(painted) - 1})
        elif k == "update":
            apply_ops(doc, [{"op": "update", "target": act["target"], "set": act.get("set", {})}], False, "easel.copypaper.rework")
            done.append({"action": "update", "target": act["target"]})
        elif k == "semantic":
            import semantic as SM
            r = SM.run(doc, act["command"]) if hasattr(SM, "run") else None
            done.append({"action": "semantic", "result": (r or {}).get("result")})
        elif k == "ops":
            apply_ops(doc, list(act.get("ops", [])), False, "easel.copypaper.rework")
            done.append({"action": "ops", "n": len(act.get("ops", []))})
        else:
            return verdict("rework", [problem("BAD_INPUT", f"action {i}", f"unknown kind {k!r}", "recolor, replace, update, semantic or ops")], code=2)
    return verdict("rework", [], [f"easel.py check {doc.path}", f"easel.py look {doc.path} full"], doc=doc.path, done=done)


def cmd_status(a):
    doc = Doc(a.doc); st = doc.state(); cp = getattr(st, "copypaper", None)
    if cp is None: return verdict("status", [problem("NOT_INGESTED", doc.path, "not a copypaper document", "copypaper ingest")], code=2)
    return verdict("status", [], [], doc=doc.path, provenance={k: cp.get(k) for k in ("path", "sha256", "generated", "owned", "prompt")}, parts={n: {k: v for k, v in p.items() if k != "items"} for n, p in cp.get("parts", {}).items()})


def main(argv=None):
    ap = argparse.ArgumentParser(prog="copypaper", description=f"Redraw a finished picture as real strokes ({LIMIT_TEXT}).", epilog=LIMIT_TEXT + ". Easel never calls an image model; the picture comes in as a path to a finished file.", formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("ingest", help=f"place the locked underlay and compute the candidates ({LIMIT_TEXT})", description=f"Place a finished picture as locked tracing paper and compute candidates. copypaper is {LIMIT_TEXT}."); p.add_argument("image"); p.add_argument("doc"); p.add_argument("--generated", action="store_true"); p.add_argument("--owned", action="store_true"); p.add_argument("--prompt"); p.add_argument("--prompt-file"); p.add_argument("--ppu", type=float, default=2.0)
    p = sp.add_parser("plan", help="numbered candidate pages with a code printed on each"); p.add_argument("doc")
    p = sp.add_parser("redraw", help="fit each named part"); p.add_argument("doc"); p.add_argument("parts"); p.add_argument("--finish", choices=["raster", "vector"], default="raster"); p.add_argument("--vector-twin", help="also write a vector-finish copy of the same fitted curves, for comparison"); p.add_argument("--skip-looking-for-tests", action="store_true", help=argparse.SUPPRESS)
    p = sp.add_parser("recolor", help="palette from the picture, a colorbook, a file or direct values"); p.add_argument("doc"); p.add_argument("--palette"); p.add_argument("--set"); p.add_argument("--book"); p.add_argument("--harmonise", type=float, default=0.0); p.add_argument("--background"); p.add_argument("--pass-file")
    p = sp.add_parser("rework", help="replace or recolour parts, or run update/semantic/ops edits"); p.add_argument("doc"); p.add_argument("actions")
    p = sp.add_parser("status", help="provenance and parts"); p.add_argument("doc")
    a = ap.parse_args(argv)
    return {"ingest": cmd_ingest, "plan": cmd_plan, "redraw": cmd_redraw, "recolor": cmd_recolor, "rework": cmd_rework, "status": cmd_status}[a.cmd](a)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except BadOp as e:
        print(json.dumps({"tool": "easel.copypaper", "result": "FAIL", "problems": [{"code": "BAD_INPUT", "where": "args", "detail": str(e), "fix": e.fix, "severity": "FAIL"}], "next_actions": [e.fix] if e.fix else []}))
        sys.exit(2)
