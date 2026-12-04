#!/usr/bin/env python3
"""inspection: packages that make an AI look in the right places (spec section 33, phase 11).

Named inspection.py, not inspect.py: easel puts its own folder first on sys.path, so a file called inspect.py would replace
the standard library module and stop numpy, scipy and shapely from importing.

A package is a folder holding manifest.json plus a budgeted set of PNG pages, each page with its own instructions:
  overview      the drawing with every crop outlined and numbered, so a crop can be placed
  crops         automatic crops from the semantic scene: suspects, face, eyes, hands, contacts, overlaps, clothing, structure,
                re-rendered from the vector layers at a magnification where the line and fill registration can be seen
  sizes         actual size and thumbnails
  values        grayscale, three value groups, silhouette, mirrored
  passes        contour only, fill only, lighting only
  construction  construction guides and cross-sections derived from each form's own geometry
  alpha         transparent edges on several backgrounds at the worst spots
  change        before and after, a change mask, and which entities and ops changed

Suspects are places worth looking at, not verdicts. A suspect can be intended, and a clean package proves nothing about
quality: these detectors know only about ink registration, loose fragments, holes and alpha fringes. The look_for text in the
manifest says what a reader has to judge. Thresholds below are estimated on the portrait and Kai documents, not measured.

Used through `easel.py look DOC inspect|crops|ids|actual|contour|fill|lighting|alpha|change|why|cross`, or directly:
  inspection.py DOC --out DIR [--budget 16] [--vs REF] [--ids] [--case R03] [--frame K] [--target-px 96]
  inspection.py DOC --why x,y [--edge]   which op made this pixel or edge
"""
import argparse, fnmatch, glob, json, math, os, re, sys, textwrap
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from shapely.geometry import LineString, Point, box as sbox
from shapely.ops import unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
from core import pen, BadOp, VECTOR_KINDS  # noqa: E402
import render as R, scene as SC, look as LK  # noqa: E402

SCHEMA = "easel.inspect/1"
LOOK_VIEWS = ("inspect", "crops", "ids", "actual", "contour", "fill", "lighting", "alpha", "change", "why", "cross")
PAPER = "#f3ead8"
MAX_PAGE = 1500           # longest page side; larger images get downscaled on the way into a model, which is how defects hide
CROP_SIDE = 1300          # target longest side of a one-panel crop in display pixels
PANEL_W = 720             # the widest crop panel when a registration panel sits beside it, so the page never gets downscaled
MIN_LINE_PX = 6.0         # estimated: a line must span about this many display pixels before fill-to-line registration can be judged
MIN_MAG, MAX_MAG = 4.0, 24.0
DEFAULT_BUDGET = 16
MAX_FINDING_CROPS = 6
MAX_TILES = 3

# what makes a part a face, hand, garment or prop when a document has no entities (Kai's ops predate them)
RX_HAND = re.compile(r"(^|[._])(hand|fist|palm|thumb|index|middle|ring|pinky|finger)s?(_|\.|$|\d)", re.I)
RX_FACE = re.compile(r"(^|[._])(face|head|eye|iris|mouth|nose|brow|lash|lip)s?(_|\.|$|\d)", re.I)
RX_EYE = re.compile(r"(^|[._])(eye|iris|lash)s?(_|\.|$|\d)", re.I)
RX_CLOTH = re.compile(r"(^|[._])(dress|shirt|vest|sash|strap|wrap|cuff|sleeve|collar|hem|skirt|coat|cloak|scarf|glove|sock|shoe|boot|pants|trouser|belt|bodice|neckline|tunic|robe|gown)s?(_|\.|$|\d)", re.I)
RX_PROP = re.compile(r"(^|[._])(staff|sword|spear|bow|axe|weapon|bag|satchel|cup|book|lantern|wand|shield|stick|pole|rod|bottle)s?(_|\.|$|\d)", re.I)
RX_HAIR = re.compile(r"(^|[._])(hair|fringe|bang|lock)s?(_|\.|$|\d)", re.I)
RX_SIDE = re.compile(r"[._](l|r|n|f|near|far|left|right)$", re.I)
RX_BG = re.compile(r"^(bg|background|backdrop|sky|room|paper|wall)(_|$)", re.I)
RX_LINE_LAYER = re.compile(r"(^|_)(ink|line|lines|outline|contour)s?(_|$)", re.I)
RX_LIGHT_LAYER = re.compile(r"(^|_)(shade|shadow|shading|light|lighting|rim|glow|highlight)s?(_|$)", re.I)
LIGHT_ROLES = ("shade", "cast", "highlight")
LINE_ROLES = ("line", "trim")
DARK_ROLES = ("shade", "cast")

LOOK_FOR = {
    "suspect": "Is this a real defect or intended? Does ink sit on the edge of its fill, is any paint loose, is any edge raw? If it is wrong, the ops named here made it.",
    "required": "The benchmark names this crop because a human caught a defect here that automatic checks passed. Judge it by eye against the case's expected state.",
    "face": "Do the features sit on one curved plane at one angle? Does each lid, lash and lip line stay on its shape? Do the eyes agree in size, level and gaze?",
    "eyes": "Compare the two eyes: same height, same gaze direction, iris cut by the lid, highlights on the same side. Check each lash line against its fill.",
    "hand": "Count the fingers. Is the thumb on the correct side? Do the fingers wrap what they hold, or does it pass through or over them? Can you tell knuckle from fingertip?",
    "contact": "Do the two forms really touch, with weight where they meet? Look for a gap, a form passing through the other, and which one should be in front.",
    "overlap": "Where one edge crosses another: is the right form on top, does the line break properly, is there a sliver of the wrong colour or a tangent?",
    "clothing": "Does the garment follow the body under it? Do hems and necklines curve around the form, and is the same edge consistent where it passes behind something?",
    "structure": "Does this region read as the intended view of the body? Front or back, near and far sides, and how the masses connect.",
}


# ===================================================================== session and rendering
class Session:
    """one document state plus caches, so a package can re-render many crops cheaply"""
    def __init__(self, doc, st, frame=None, bg=None, guides=False):
        self.doc, self.st, self.frame = doc, st, frame
        self.bg = bg or PAPER; self.guides = guides
        self.paths = {}; self._parts = None; self._masks = None; self._ink = None; self._hu = None

    def include(self, L): return L.export or (self.guides and L.kind in ("guide", "reference"))

    def visible_layers(self):
        return [L for L in self.st.layers if R.visible_on(L, self.frame) and self.include(L)]


def path_of(S, g):
    k = id(g); d = S.paths.get(k)
    if d is None: d = S.paths[k] = pen.path_d(g, simplify=0.03) or ""
    return d


def pieces_of(it): return [p for p in (it.get("pieces") or []) if p[0] is not None and not p[0].is_empty]


def role_of(it): return (it.get("_mark") or {}).get("role")


def is_bg_layer(st, L):
    if RX_BG.match(L.name): return True
    return L is next((x for x in st.layers if x.items or x.px is not None), None) and any((it.get("geom") is not None and it["geom"].area >= 0.85 * st.w * st.h) for it in L.items)


def _thin(g):
    """an outline ring, as opposed to a filled area: its mean thickness is small next to its span"""
    if g.length <= 0: return False
    return 2 * g.area / g.length < 10.0


def classify(L, it, idx, piece):
    """'line', 'fill' or 'light'. Roles decide when the scene model has them; otherwise item kind, then layer name."""
    role = role_of(it); kind = it.get("kind"); spec = it.get("spec") if isinstance(it.get("spec"), dict) else {}
    if L.kind == "shading" or L.blend in ("multiply", "screen", "overlay", "add", "soft_light") or kind in ("shade", "rim", "glow", "cast"): return "light"
    if role in LIGHT_ROLES: return "light"
    if role in LINE_ROLES: return "line"
    if kind == "stroke": return "line"
    if RX_LIGHT_LAYER.search(L.name) and L.px is not None: return "light"
    if kind == "shape" and idx > 0:
        ps = pieces_of(it)
        if idx == len(ps) - 1 and spec.get("line", "inner") and _thin(piece[0]): return "line"
        if spec.get("shade"): return "light"
    if RX_LINE_LAYER.search(L.name): return "line"
    if RX_LIGHT_LAYER.search(L.name): return "light"
    return "fill"


def snap(S, box):
    """(x, y, w, h) in drawing units -> a box on whole document pixels, clamped to the canvas"""
    st = S.st; k = st.ppu; x, y, w, h = box
    x0 = max(0, int(math.floor(x * k))); y0 = max(0, int(math.floor(y * k)))
    x1 = min(st.W, int(math.ceil((x + w) * k))); y1 = min(st.H, int(math.ceil((y + h) * k)))
    if x1 - x0 < 2 or y1 - y0 < 2: raise BadOp(f"box {box} is empty or off the canvas", f"the canvas is {st.w:g} x {st.h:g}")
    return x0, y0, x1, y1


def _scaled(arr, W, H):
    """nearest neighbour on purpose: a raster layer is shown as the pixels it really has"""
    if arr.shape[0] == H and arr.shape[1] == W: return arr
    ys = np.minimum((np.arange(H) + 0.5) * arr.shape[0] / H, arr.shape[0] - 1).astype(int)
    xs = np.minimum((np.arange(W) + 0.5) * arr.shape[1] / W, arr.shape[1] - 1).astype(int)
    return arr[ys][:, xs]


def _vector_buffer(S, L, box_u, mag, W, H, keep, recolor):
    bx, by, bw, bh = box_u; body = []
    for it in L.items:
        for idx, p in enumerate(pieces_of(it)):
            g = p[0]; b = g.bounds
            if b[2] < bx or b[0] > bx + bw or b[3] < by or b[1] > by + bh: continue
            if keep is not None and not keep(L, it, idx, p): continue
            d = path_of(S, g)
            if not d: continue
            col = recolor(L, it, idx, p) if recolor else p[1]; o = p[2] if len(p) > 2 else 1.0
            body.append(f'<path d="{d}" fill="{col}"' + (f' fill-opacity="{o:.3f}"' if o < 0.999 else "") + "/>")
    if not body: return np.zeros((H, W, 4), np.float32)
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{bx:g} {by:g} {bw:g} {bh:g}" width="{bw:g}" height="{bh:g}">' + "".join(body) + "</svg>\n"
    return R.svg_to_premult(svg, W, H, mag)


def _stack(S, parent, px_box, box_u, mag, W, H, keep, recolor, include):
    x0, y0, x1, y1 = px_box
    out = np.zeros((H, W, 4), np.float32); base_alpha = None
    rows = [L for L in S.st.layers if L.parent == parent and R.visible_on(L, S.frame) and include(L)]
    def own(L, k, rc):
        if L.kind == "group": return _stack(S, L.name, px_box, box_u, mag, W, H, k, rc, include)
        if L.kind in VECTOR_KINDS: return _vector_buffer(S, L, box_u, mag, W, H, k, rc)
        if L.px is not None:
            if k is not None and not k(L, {"kind": "raster"}, 0, (None, None, 1.0)): return np.zeros((H, W, 4), np.float32)
            return _scaled(L.px[y0:y1, x0:x1], W, H)
        return np.zeros((H, W, 4), np.float32)
    for i, L in enumerate(rows):
        buf = own(L, keep, recolor)
        if L.mask is not None: buf = buf * _scaled(L.mask[y0:y1, x0:x1], W, H)[..., None]
        if L.clip and base_alpha is not None:
            buf = buf * base_alpha[..., None]
        elif not L.clip:
            next_clips = i + 1 < len(rows) and rows[i + 1].clip
            base_alpha = (own(L, None, None) if keep is not None and next_clips else buf)[..., 3]   # a clip always follows the real shape below it
            if L.mask is not None and keep is not None and next_clips: base_alpha = base_alpha * _scaled(L.mask[y0:y1, x0:x1], W, H)
        out = R.blend_over(out, buf, L.blend, L.opacity)
    return out


def render(S, box=None, mag=None, keep=None, recolor=None, include=None):
    """premultiplied HxWx4 of a canvas region at `mag` display pixels per drawing unit. Vector layers are re-rendered at that
    size, so a zoomed crop shows the true edge of every line; raster layers show their actual pixels. Same stacking as R.composite."""
    st = S.st; box = box or (0, 0, st.w, st.h); mag = mag or st.ppu
    x0, y0, x1, y1 = snap(S, box); k = st.ppu
    box_u = (x0 / k, y0 / k, (x1 - x0) / k, (y1 - y0) / k)
    W = int(round((x1 - x0) * mag / k)); H = int(round((y1 - y0) * mag / k))
    return _stack(S, None, (x0, y0, x1, y1), box_u, mag, W, H, keep, recolor, include or S.include), box_u


def on_bg(pm, bg=PAPER): return R.to_image(pm, bg).convert("RGB")


def subject_keep(S):
    st = S.st; memo = {}
    def keep(L, it, idx, p):
        b = memo.get(L.name)
        if b is None: b = memo[L.name] = is_bg_layer(st, L)
        return not b
    return keep


def only(S, *classes):
    sk = subject_keep(S)
    return lambda L, it, idx, p: sk(L, it, idx, p) and classify(L, it, idx, p) in classes


def units_px(S): return S.st.ppu


# ===================================================================== page plumbing
def text_strip(lines, width, sz=13, bg=(24, 22, 28), fg=(236, 232, 224)):
    f = LK._font(sz); wrapped = []
    chars = max(20, int(width / (sz * 0.56)))
    for ln in lines:
        wrapped += textwrap.wrap(ln, chars) or [""]
    h = (sz + 5) * len(wrapped) + 10
    im = Image.new("RGB", (width, h), bg); d = ImageDraw.Draw(im); y = 5
    for ln in wrapped:
        d.text((8, y), ln, fill=fg, font=f); y += sz + 5
    return im


def stack_v(ims, bg=(24, 22, 28)):
    w = max(i.width for i in ims); out = Image.new("RGB", (w, sum(i.height for i in ims)), bg); y = 0
    for i in ims: out.paste(i.convert("RGB"), (0, y)); y += i.height
    return out


def side_by_side(ims, pad=6, bg=(24, 22, 28)):
    h = max(i.height for i in ims); out = Image.new("RGB", (sum(i.width for i in ims) + pad * (len(ims) - 1), h), bg); x = 0
    for i in ims: out.paste(i.convert("RGB"), (x, 0)); x += i.width + pad
    return out


def fit_page(im):
    if max(im.size) <= MAX_PAGE: return im
    s = MAX_PAGE / max(im.size)
    return im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)


def corner_ticks(d, xy, col=(255, 40, 160), n=12, w=2):
    x0, y0, x1, y1 = xy
    for (x, y, sx, sy) in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
        d.line([(x, y), (x + sx * n, y)], fill=col, width=w); d.line([(x, y), (x, y + sy * n)], fill=col, width=w)


# ===================================================================== scale of the drawing
def head_unit(S):
    if S._hu: return S._hu
    st = S.st; hu = None
    for F in (getattr(st, "figures", {}) or {}).values():
        hu = (F.get("meta") or {}).get("hu") or hu
    if hu is None:
        for P_ in (getattr(st, "portraits", {}) or {}).values():
            hu = (P_.get("spec") or {}).get("h", 0) / 3.2 or None    # the portrait op's h spans head to chest, about 3.2 head units (estimated)
    if hu is None:
        g = [p["geom"] for p in parts(S) if p["tag"] == "face"]
        if g: b = unary_union(g).bounds; hu = max(b[3] - b[1], 1.0)
    S._hu = float(hu or max(st.w, st.h) / 7.5)
    return S._hu


def anchors_like(S, pat):
    return [v for k, v in S.st.anchors.items() if fnmatch.fnmatch(k, pat)]


# ===================================================================== what is in the drawing
def _tag(name, kind=None):
    if kind == "hair_mass" or RX_HAIR.search(name): return "hair"
    if RX_HAND.search(name): return "hand"
    if RX_FACE.search(name): return "face"
    if kind in ("garment", "garment_part") or RX_CLOTH.search(name): return "clothing"
    if kind == "prop" or RX_PROP.search(name): return "prop"
    if kind in ("body_part", "feature"): return "body"
    return "other"


def parts(S):
    """the depicted things: entities when the document has them, otherwise named items on the exported layers"""
    if S._parts is not None: return S._parts
    st = S.st; out = []
    if st.entities:
        for eid, e in st.entities.items():
            if e["kind"] == "character": continue
            g = SC.geometry_of(st, eid, role=SC.BASE_ROLES, deep=True) or SC.geometry_of(st, eid, deep=True)
            if g is None or g.is_empty: continue
            tag = "prop" if e["kind"] == "prop" or (e["kind"] == "object" and not (e.get("attrs") or {}).get("auto")) else _tag(e.get("name") or eid.rpartition(".")[2], e["kind"])     # a bottle's lip or a lantern's strap is the prop, whatever its part is called
            out.append({"id": eid, "tag": tag, "kind": e["kind"], "geom": g, "source": "entity", "parent": e["parent"]})
    if not out:
        seen = {}
        for L in S.visible_layers():
            if is_bg_layer(st, L): continue
            for it in L.items:
                nm = it.get("name") or it["id"]
                if classify(L, it, 0, pieces_of(it)[0] if pieces_of(it) else (None, None, 1)) != "fill": continue
                ps = pieces_of(it)
                if not ps or re.match(r"^(ink|sh|st|hl|rg)_[0-9a-f]{4,}", nm): continue
                g = unary_union([p[0] for p in ps]) if it.get("geom") is None else it["geom"]
                t = "prop" if RX_PROP.search(L.name) or L.name.lower() in ("prop", "props") or (it.get("spec") or {}).get("p3d") else _tag(nm)
                seen.setdefault(nm, {"id": nm, "tag": t, "kind": t, "geom": g, "source": "name", "parent": None})
        out = list(seen.values())
    S._parts = out
    return out


def _side(pid):
    m = RX_SIDE.search(pid)
    return m.group(1).lower() if m else None


# ===================================================================== candidate crops
def bbox_box(geom, pad): x0, y0, x1, y1 = geom.bounds; return (x0 - pad, y0 - pad, x1 - x0 + 2 * pad, y1 - y0 + 2 * pad)


def _centre_box(c, w, h): return (c[0] - w / 2, c[1] - h / 2, w, h)


def _contain(a, b):
    """share of box b that lies inside box a"""
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])); iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    return ix * iy / max(1e-6, b[2] * b[3])


def _clusters(pts, gap):
    """single-link clusters of (x, y) points"""
    groups = []
    for p in pts:
        hit = [g for g in groups if any(math.hypot(p[0] - q[0], p[1] - q[1]) <= gap for q in g)]
        for g in hit: groups.remove(g)
        groups.append(sum(hit, []) + [p])
    return sorted(groups, key=lambda g: -len(g))


def _points_of(g):
    if g.is_empty: return []
    if g.geom_type == "Point": return [(g.x, g.y)]
    if g.geom_type in ("MultiPoint", "GeometryCollection", "MultiLineString"):
        out = []
        for x in g.geoms: out += _points_of(x)
        return out
    if g.geom_type == "LineString": return [g.coords[0], g.coords[-1]]
    if g.geom_type in ("Polygon", "MultiPolygon"): c = g.representative_point(); return [(c.x, c.y)]
    return []


def junction(S, a, b):
    """the box where two forms meet: their outlines' crossing points when those exist, so a large overlap yields a local crop"""
    hu = head_unit(S); pad = max(0.28 * hu, 8.0)
    try: cross = a.boundary.intersection(b.boundary)
    except Exception: cross = None
    if cross is not None and not cross.is_empty:
        pts = _points_of(cross); cl = _clusters(pts[:200], 0.5 * hu)
        if cl:
            xs = [p[0] for p in cl[0]]; ys = [p[1] for p in cl[0]]; cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
            w = max(xs) - min(xs) + 2 * pad; h = max(ys) - min(ys) + 2 * pad
            return (cx - w / 2, cy - h / 2, w, h)
    ov = a.intersection(b)
    if not ov.is_empty: return bbox_box(ov, pad)
    from shapely.ops import nearest_points
    p, q = nearest_points(a, b); c = ((p.x + q.x) / 2, (p.y + q.y) / 2)
    return _centre_box(c, 2 * pad + math.hypot(p.x - q.x, p.y - q.y), 2 * pad)


def _hand_clusters(hands, hu):
    """one group per hand, by distance: names can repeat across both hands, positions cannot"""
    groups = []
    for p in hands:
        c = p["geom"].centroid; hit = [g for g in groups if any(math.hypot(c.x - q["geom"].centroid.x, c.y - q["geom"].centroid.y) <= 0.9 * hu for q in g)]
        for g in hit: groups.remove(g)
        groups.append(sum(hit, []) + [p])
    return sorted(groups, key=lambda g: min(p["geom"].centroid.x for p in g))


def candidates(S, findings, case=None, limit=MAX_FINDING_CROPS):
    st = S.st; hu = head_unit(S); P_ = parts(S); out = []
    def add(tier, kind, name, box, why, ents=(), f=None): out.append({"tier": tier, "kind": kind, "name": name, "box": tuple(box), "why": why, "entities": list(ents), "findings": list(f or [])})
    for i, fd in enumerate(findings[:limit]):
        add(0.0 + i * 0.01, "suspect", f"{fd['code'].lower()}_{i + 1}", fd["box"], fd["detail"], fd.get("entities", []), [fd])
    if case:
        for cr in case.get("required_crops", []):
            pt = next((anchors_like(S, a)[0] for a in cr.get("anchors", []) if anchors_like(S, a)), None)
            if pt is None or not cr.get("box_heads"): continue
            bw, bh = cr["box_heads"]; dx, dy = cr.get("offset_heads", (0, 0))
            add(0.5, "required", f"{case['id']}_{cr['name']}", (pt[0] + dx * hu - bw * hu / 2, pt[1] + dy * hu - bh * hu / 2, bw * hu, bh * hu), f"{case['id']}: {cr['why']}")
    # face and eyes
    faces = [p for p in P_ if p["tag"] == "face"]
    if faces:
        whole = next((p for p in faces if p["id"].rpartition(".")[2] == "face" or p["id"].endswith("_face")), max(faces, key=lambda p: p["geom"].area))
        add(1.0, "face", "face", bbox_box(whole["geom"], 0.1 * hu), "the face, where any error is read first", [whole["id"]])
        eyes = [p for p in faces if RX_EYE.search(p["id"])]
        if eyes: add(1.1, "eyes", "eyes", bbox_box(unary_union([p["geom"] for p in eyes]), 0.14 * hu), "both eyes together, so they can be compared", [p["id"] for p in eyes])
    else:
        c = next((anchors_like(S, a)[0] for a in ("fig.*.head_c", "head.*.centre", "body.*.head_c", "face.*.nose") if anchors_like(S, a)), None)
        if c: add(1.0, "face", "face", _centre_box(c, 2.2 * hu, 2.4 * hu), "the face, located from the figure anchors", [])
    # hands: per side, from named parts; anchors otherwise
    hands = [p for p in P_ if p["tag"] == "hand"]
    hand_groups = _hand_clusters(hands, hu)
    for i, ps in enumerate(hand_groups, 1):
        g = unary_union([p["geom"] for p in ps]).buffer(0)
        add(1.5, "hand", f"hand_{i}", bbox_box(g, 0.3 * hu), f"hand {i}: {len(ps)} parts", [p["id"] for p in ps][:12])
    hand_boxes = [bbox_box(unary_union([p["geom"] for p in ps]), 0.3 * hu) for ps in hand_groups]
    for pat, name in (("fig.*.hd_n", "hand_near"), ("fig.*.hd_f", "hand_far")):
        for c in anchors_like(S, pat)[:1]:
            if not any(b[0] <= c[0] <= b[0] + b[2] and b[1] <= c[1] <= b[1] + b[3] for b in hand_boxes):
                add(1.5, "hand", name, _centre_box(c, 1.7 * hu, 1.7 * hu), f"hand from anchor {pat}")
    # relations in the scene model
    geo = {p["id"]: p for p in P_}
    for r in st.relations:
        a, b = geo.get(r["a"]), geo.get(r["b"])
        if a is None or b is None or r["rel"] in ("casts_on", "follows"): continue
        tier = 2.0 if r["rel"] in SC.ATTACHMENT_RELS else 3.0
        kind = "contact" if r["rel"] in SC.ATTACHMENT_RELS else "overlap"
        add(tier, kind, f"{kind}_{r['a'].rpartition('.')[2]}_{r['rel']}_{r['b'].rpartition('.')[2]}", junction(S, a["geom"], b["geom"]), f"{r['a']} {r['rel']} {r['b']}", [r["a"], r["b"]])
    # no relations stated: hands on props, then the biggest crossings between parts
    if not st.relations:
        props = [p for p in P_ if p["tag"] == "prop"]
        gp = unary_union([p["geom"] for p in props]) if props else None
        if gp is not None:
            for i, ps in enumerate(hand_groups, 1):
                near_prop = [p for p in ps if p["geom"].distance(gp) <= 2]
                if near_prop:
                    g = unary_union([p["geom"] for p in near_prop])
                    add(2.0, "contact", f"grip_{i}", junction(S, g, gp), f"hand {i} meets the held prop", [p["id"] for p in near_prop][:8])
        pairs = []
        solid = [p for p in P_ if p["tag"] in ("body", "clothing", "prop", "hand", "other") and p["geom"].area > 0.3 * hu * hu]
        for i, a in enumerate(solid):
            for b in solid[i + 1:]:
                if a["geom"].distance(b["geom"]) > 0.5: continue
                try: cross = a["geom"].boundary.intersection(b["geom"].boundary)
                except Exception: continue
                if not cross.is_empty and not (a["tag"] == b["tag"] == "other"): pairs.append((len(_points_of(cross)), a, b))
        for n, a, b in sorted(pairs, key=lambda t: -t[0])[:3]:
            add(3.0, "overlap", f"overlap_{a['id']}_{b['id']}", junction(S, a["geom"], b["geom"]), f"{a['id']} crosses {b['id']} at {n} points", [a["id"], b["id"]])
    # clothing, biggest first
    for p in sorted([p for p in P_ if p["tag"] == "clothing"], key=lambda q: -q["geom"].area)[:4]:
        add(4.0, "clothing", f"clothing_{p['id'].rpartition('.')[2]}", bbox_box(p["geom"], 0.2 * hu), f"garment edge and how it follows the body: {p['id']}", [p["id"]])
    # body structure from figure anchors
    for pat, name, bw, bh, dy, why in (("fig.*.pelvis", "hips", 3.2, 2.6, 0.1, "front or rear of the pelvis is decided here (Mitch's hips note)"),
                                       ("fig.*.neck", "neck_shoulders", 3.4, 1.8, 0.4, "head to torso connection"),):
        for c in anchors_like(S, pat)[:1]:
            add(2.5, "structure", name, _centre_box((c[0], c[1] + dy * hu), bw * hu, bh * hu), why)
    return out


def _clamp(S, b):
    x, y, w, h = b; st = S.st
    x2 = min(st.w, x + w); y2 = min(st.h, y + h); x = max(0, x); y = max(0, y)
    return (x, y, max(0.5, x2 - x), max(0.5, y2 - y))


TWO_PANEL = ("suspect", "hand", "contact")
CONTEXT_KINDS = ("face", "clothing", "structure", "required")   # wide views: the close work is done by the eyes, hand and suspect crops
FLOOR_CONTEXT = 0.6       # estimated: a face or a garment read as a whole may sit at a lower floor than a defect close-up


def floor_of(kind, floor): return floor * FLOOR_CONTEXT if kind in CONTEXT_KINDS else floor


def magnification(S, box, floor, kind):
    wide = PANEL_W if kind in TWO_PANEL else CROP_SIDE
    return min(MAX_MAG, max(floor_of(kind, floor), min(wide / max(box[2], 1e-6), CROP_SIDE / max(box[3], 1e-6))))


def tiles_needed(box, floor, kind):
    wide = PANEL_W if kind in TWO_PANEL else CROP_SIDE; f = floor_of(kind, floor)
    return max(int(math.ceil(box[2] * f / wide)), int(math.ceil(box[3] * f / CROP_SIDE)), 1)


def tile(box, n):
    x, y, w, h = box; horiz = w >= h; out = []; overlap = 0.1
    step = (w if horiz else h) * (1 - overlap) / n
    size = step + (w if horiz else h) * overlap / n * 2
    for i in range(n):
        o = i * step
        if horiz: out.append((x + o, y, min(size, x + w - (x + o)), h))
        else: out.append((x, y + o, w, min(size, y + h - (y + o))))
    return out


def plan(S, cands, floor, budget):
    """choose and order crops within the budget: drop near-duplicates, tile what cannot reach magnification. Dropped crops are reported."""
    chosen, dropped = [], []
    for c in sorted(cands, key=lambda c: c["tier"]):
        b = _clamp(S, c["box"])
        if b[2] < 1 or b[3] < 1: dropped.append({"name": c["name"], "reason": "off canvas"}); continue
        dup = next((x for x in chosen if _contain(x["box"], b) >= 0.7 and b[2] * b[3] >= 0.4 * x["box"][2] * x["box"][3] and c["kind"] != "suspect"), None)   # a close-up inside a wide view is a different look, so it stays
        if dup is not None:
            dup["why"] = (dup["why"] + "; also " + c["why"])[:260]; dup["entities"] = sorted(set(dup["entities"]) | set(c["entities"])); dup["also"] = dup.get("also", []) + [c["name"]]
            continue
        chosen.append(dict(c, box=b))
    expanded = []
    for c in chosen:
        need = tiles_needed(c["box"], floor, c["kind"])
        if need <= 1 or c["kind"] == "suspect": expanded.append(c); continue
        n = min(need, MAX_TILES)
        for i, tb in enumerate(tile(c["box"], n)):
            expanded.append(dict(c, box=_clamp(S, tb), name=f"{c['name']}_t{i + 1}of{n}", tile=[i + 1, n], tile_of=c["name"]))
    expanded.sort(key=lambda c: c["tier"])
    seen_kind = {}
    for c in expanded:   # every kind gets its first crop before any kind gets its second; suspects go first
        k = seen_kind.get(c["kind"], 0); seen_kind[c["kind"]] = k + 1
        c["_round"] = 0 if c["kind"] in ("suspect", "required", "face", "eyes", "hand") else k   # the failures Mitch caught live in these
    expanded.sort(key=lambda c: (c["_round"], c["tier"]))
    if len(expanded) > budget:
        dropped += [{"name": c["name"], "kind": c["kind"], "box": [round(v, 1) for v in c["box"]], "reason": "over budget"} for c in expanded[budget:]]
        expanded = expanded[:budget]
    expanded.sort(key=lambda c: c["tier"])
    return expanded, dropped


# ===================================================================== suspects: where to point the reader
def _ink_width(S, ia, dm):
    from skimage.morphology import skeletonize
    if ia.sum() < 20: return float((S.st.weights or {}).get("inner", 1.5)) if hasattr(S.st, "weights") else 1.5
    dt = ndi.distance_transform_edt(ia); sk = skeletonize(ia)
    vals = 2 * dt[sk] / dm
    return max(0.4, float(np.median(vals)))


def masks(S):
    """fill, ink and silhouette masks at no less than 2 pixels per unit"""
    if S._masks is not None: return S._masks
    st = S.st; dm = max(2.0, st.ppu)
    fill, _ = render(S, None, dm, keep=only(S, "fill", "light")); ink, _ = render(S, None, dm, keep=only(S, "line"))
    fa = fill[..., 3] > 0.5; ia = ink[..., 3] > 0.5
    S._masks = {"dm": dm, "fill": fa, "ink": ia, "sil": fa | ia, "fill_soft": fill[..., 3], "ink_soft": ink[..., 3]}
    S._ink = _ink_width(S, ia, dm)
    return S._masks


def ink_width(S):
    masks(S); return S._ink


def _finding(S, code, cx, cy, w, h, score, detail, trace_at=None, **kw):
    hu = head_unit(S); pad = max(0.45 * hu, 14.0); cx, cy, w, h = float(cx), float(cy), float(w), float(h)
    side = min(max(w, h) + 2 * pad, max(1.6 * hu, 2 * pad)); bx = _centre_box((cx, cy), side, side)   # a long defect gets one crop on its middle, never a run of tiles
    return dict(code=code, at=[round(cx, 1), round(cy, 1)], extent=[round(min(w, side), 1), round(min(h, side), 1)], box=[round(float(v), 1) for v in bx], score=round(float(score), 2), detail=detail, **kw)


def _components(mask, dm, dil=2):
    lab, n = ndi.label(ndi.binary_dilation(mask, iterations=dil), structure=np.ones((3, 3)))
    if not n: return []
    out = []
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        m = (lab[sl] == i) & mask[sl]; c = int(m.sum())
        if c:
            ys, xs = np.nonzero(m); j = int(np.argmin((xs - xs.mean()) ** 2 + (ys - ys.mean()) ** 2))   # a pixel of the mark itself, so a trace hits the mark and not the gap beside it
            out.append({"n": c, "cx": (xs[j] + sl[1].start + 0.5) / dm, "cy": (ys[j] + sl[0].start + 0.5) / dm, "w": (xs.max() - xs.min() + 1) / dm, "h": (ys.max() - ys.min() + 1) / dm})
    return out


def _named_base(S, name):
    """the fill an outline stroke belongs to, by its name: ink_arm_n -> arm_n, vesna_x_e2 -> vesna_x"""
    if not hasattr(S, "_by_name"):
        S._by_name = {}
        for L in S.visible_layers():
            if is_bg_layer(S.st, L): continue
            for it in L.items:
                ps = pieces_of(it)
                if ps and classify(L, it, 0, ps[0]) == "fill":
                    g = unary_union([p[0] for p in ps]) if it.get("geom") is None else it["geom"]
                    S._by_name.setdefault(it.get("name") or it["id"], g)
    for nm in (name[4:] if name.startswith("ink_") else None, re.sub(r"_e\d?$", "", name) if re.search(r"_e\d?$", name) else None, re.sub(r"_(ink|line|outline)$", "", name)):
        if nm and nm != name and nm in S._by_name: return S._by_name[nm]
    return None


def _fill_edge_distance(S):
    """distance in units to the nearest edge of any fill: an ink line lying on some form's edge is registered to something"""
    st = S.st; dm = masks(S)["dm"]; im = Image.new("L", (int(round(st.w * dm)), int(round(st.h * dm))), 0); d = ImageDraw.Draw(im)
    for L in S.visible_layers():
        if is_bg_layer(st, L): continue
        for it in L.items:
            for i, p in enumerate(pieces_of(it)):
                if classify(L, it, i, p) != "fill": continue
                for poly in pen._polys(p[0]):
                    d.line([(x * dm, y * dm) for x, y in poly.exterior.coords], fill=255, width=1)
    return ndi.distance_transform_edt(np.asarray(im) == 0) / dm, dm


def _peeled_strokes(S, w):
    """strokes that follow a form's edge and drift off it, and are on no other form's edge either. The outline is matched by name, or to its entity's own base shape."""
    st = S.st; out = []; tol = max(1.2, 0.9 * w); any_edge, dm = _fill_edge_distance(S)
    for L in S.visible_layers():
        if is_bg_layer(st, L): continue
        for it in L.items:
            ps = pieces_of(it)
            if it.get("kind") != "stroke" or not ps or classify(L, it, 0, ps[0]) != "line" or not it.get("centre"): continue
            base = _named_base(S, it["id"]); how = "name"
            if base is None:
                links = st.links.get(it["id"], [])
                if links and links[0]["role"] in ("line",) and links[0]["entity"] in st.entities:
                    base = SC.geometry_of(st, links[0]["entity"], role=SC.BASE_ROLES, deep=False); how = "entity"
            if base is None or base.is_empty: continue
            bnd = base.boundary; pts = []
            for c in it["centre"]:
                arr = np.asarray(c, float)
                if arr.ndim == 2 and arr.shape[0] > 1: pts += [tuple(p[:2]) for p in arr[:: max(1, len(arr) // 60)]]
            if len(pts) < 4: continue
            d = np.array([bnd.distance(Point(p)) for p in pts]); pts = np.array(pts)
            near = float((d <= tol).mean())
            if how == "entity" and near < 0.6: continue   # an interior mark (a crease, a clavicle), not an outline
            py = np.clip((pts[:, 1] * dm).astype(int), 0, any_edge.shape[0] - 1); px = np.clip((pts[:, 0] * dm).astype(int), 0, any_edge.shape[1] - 1)
            off = (d > tol) & (any_edge[py, px] > tol)
            i = 0
            while i < len(d):
                if not off[i]: i += 1; continue
                j = i
                while j + 1 < len(d) and off[j + 1]: j += 1
                length = float(np.hypot(*np.diff(pts[i:j + 1], axis=0).T).sum()) if j > i else 0.0
                if length >= max(5.0, 3 * w):
                    seg = pts[i:j + 1]; x0, y0 = seg.min(0); x1, y1 = seg.max(0); worst = seg[int(np.argmax(d[i:j + 1]))]
                    out.append(_finding(S, "INK_PEEL", worst[0], worst[1], x1 - x0, y1 - y0, length * float(d[i:j + 1].mean()),
                                        f"stroke {it['id']} leaves its shape's edge by {float(d[i:j + 1].max()):.1f} units for {length:.0f} units (line width {w:.1f})", item=it["id"], method=how))
                i = j + 1
    return out


def _shade_escapes(S):
    st = S.st; out = []
    for L in S.visible_layers():
        for it in L.items:
            m = it.get("_mark") or {}; own = m.get("owner")
            ps = pieces_of(it)
            if m.get("role") not in SC.SHADE_ROLES or not own or not ps: continue
            base = None
            if own in st.entities: base = SC.geometry_of(st, own, role=SC.BASE_ROLES, deep=False)
            else:
                for L2 in st.layers:
                    for it2 in L2.items:
                        if it2["id"] == own: base = it2.get("geom"); break
            if base is None or base.is_empty: continue
            spill = unary_union([p[0] for p in ps]).difference(base.buffer(0.6))
            if spill.is_empty or spill.area < 6: continue
            b = spill.bounds
            out.append(_finding(S, "SHADE_ESCAPE", (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[2] - b[0], b[3] - b[1], spill.area,
                                f"shade {it['id']} spills {spill.area:.0f} sq units past its owner {own}", item=it["id"]))
    return out


def suspects(S):
    """pixel and geometry detectors, each aimed at a failure a human actually caught: torn limbs and raw edges, ink drifting off paint, loose strips"""
    st = S.st; M = masks(S); dm = M["dm"]; fa, ia, sil = M["fill"], M["ink"], M["sil"]; notes = []; out = []
    if sil.sum() < 20: return [], ["no subject found (everything is background or empty)"]
    w = ink_width(S)
    # loose fragments and tiny holes
    lab, n = ndi.label(sil, structure=np.ones((3, 3)))
    if n:
        sizes = ndi.sum(sil, lab, index=np.arange(1, n + 1)) / dm ** 2; main = int(np.argmax(sizes))
        for i, (area, sl) in enumerate(zip(sizes, ndi.find_objects(lab))):
            if i == main or area < 3.0 or area > 0.15 * sizes[main]: continue
            y0, x0 = sl[0].start, sl[1].start; y1, x1 = sl[0].stop, sl[1].stop
            ys, xs = np.nonzero(lab[sl] == i + 1); j = int(np.argmin((xs - xs.mean()) ** 2 + (ys - ys.mean()) ** 2))
            out.append(_finding(S, "ORPHAN_FRAGMENT", (xs[j] + x0 + 0.5) / dm, (ys[j] + y0 + 0.5) / dm, (x1 - x0) / dm, (y1 - y0) / dm, max(area, 30.0) * 4,   # a loose piece is the failure a human caught; small ones still outrank long soft-edge runs
                                f"a loose piece of {area:.0f} sq units, not connected to the main figure"))
    holes = ndi.binary_fill_holes(sil) & ~sil
    for c in _components(holes, dm, dil=0):
        area = c["n"] / dm ** 2
        if 1.5 <= area <= 60: out.append(_finding(S, "PINHOLE", c["cx"], c["cy"], c["w"], c["h"], area, f"a {area:.1f} sq unit hole in the figure: background showing through"))
    # the silhouette's edge against the ink
    bnd = sil & ~ndi.binary_erosion(sil, structure=np.ones((3, 3)), border_value=1)   # a figure cropped by the canvas has no edge there
    d_ink = ndi.distance_transform_edt(~ia) / dm
    near = d_ink <= 0.75 * w + 0.4
    covered = float((bnd & near).sum()) / max(1, int(bnd.sum()))
    if ia.sum() < 20 or covered < 0.5:
        notes.append(f"only {covered * 100:.0f}% of the outer edge has ink on it, so this reads as a lineless style; the raw-edge and peel tests were skipped")
    else:
        off = bnd & ~near; min_len = max(6.0, 3 * w)
        far = off & (d_ink > 6 * w)
        for code, m, msg in (("RAW_EDGE", far, "edge with no line near it: {:.0f} units long"), ("FILL_PAST_INK", off & ~far, "paint runs past its line for {:.0f} units")):
            for c in _components(m, dm, dil=2):
                length = c["n"] / dm
                if length >= min_len:
                    mean_d = float(d_ink[int(min(c["cy"] * dm, d_ink.shape[0] - 1)), int(min(c["cx"] * dm, d_ink.shape[1] - 1))])
                    out.append(_finding(S, code, c["cx"], c["cy"], c["w"], c["h"], length * (1 + mean_d), msg.format(length)))
        # ink hanging clear of any paint
        d_fill = ndi.distance_transform_edt(~fa) / dm
        hang = ia & (d_fill > max(2.0, 1.6 * w))
        for c in _components(hang, dm, dil=1):
            length = c["n"] / dm / max(w, 0.5)
            if length >= max(5.0, 3 * w): out.append(_finding(S, "HANGING_INK", c["cx"], c["cy"], c["w"], c["h"], length, f"ink {length:.0f} units long hanging clear of any paint"))
    out += _peeled_strokes(S, w)
    out += _shade_escapes(S)
    out.sort(key=lambda f: -f["score"])
    # one report per place
    kept = []
    for f in sorted(out, key=lambda x: 0 if x["code"] == "ORPHAN_FRAGMENT" else 1):   # a loose piece also has raw edges; it should be reported as what it is
        if any(math.hypot(f["at"][0] - g["at"][0], f["at"][1] - g["at"][1]) < 12 or (f.get("item") and f.get("item") == g.get("item")) for g in kept): continue
        kept.append(f)
    kept.sort(key=lambda f: -f["score"])
    for f in kept:
        f["trace"] = brief_trace(S, f["at"]); f["entities"] = sorted({t for t in [f["trace"].get("entity")] if t})
        if not f.get("item") and f["trace"].get("item"): f["item"] = f["trace"]["item"]
    return kept, notes


def brief_trace(S, at):
    """the top mark at a point, in the fewest fields that let a reader act on it"""
    r = SC.explain(S.st, at=list(at), frame=S.frame); t = r.get("top") or {}
    if t.get("raster"):
        return {"layer": t.get("layer"), "raster": True, "produced_by": [o.get("op") for o in t.get("produced_by", [])][-3:]}
    pb = t.get("produced_by") or {}
    return {k: v for k, v in (("item", t.get("item")), ("layer", t.get("layer")), ("entity", t.get("entity")), ("role", t.get("role")), ("op", pb.get("op")), ("op_kind", pb.get("kind")), ("label", pb.get("label"))) if v is not None}


# ===================================================================== which op made this?
def trace(S, at=None, px=None, box=None, edge=True):
    """which ops produced a pixel, an edge or an area. `at` is in drawing units, `px` in document pixels.
    With edge=True a point query also finds the nearest strong edge and names the marks on each side of it."""
    st = S.st
    if px is not None: at = [px[0] / st.ppu, px[1] / st.ppu]
    if box is not None:
        r = SC.explain(st, box=list(box), frame=S.frame)
        return {"query": {"box": list(box)}, "top": _slim(r.get("top")), "hits": [_slim(h) for h in r["hits"][:12]], "n_hits": r["n_hits"]}
    if at is None: raise BadOp("trace needs at, px or box", "e.g. trace(S, at=[120, 88])")
    if not (0 <= at[0] <= st.w and 0 <= at[1] <= st.h): raise BadOp(f"point {at} is off the canvas", f"the canvas is {st.w:g} x {st.h:g}")
    r = SC.explain(st, at=list(at), frame=S.frame)
    out = {"query": {"at": [round(float(v), 2) for v in at]}, "top": _slim(r.get("top")), "stack": [_slim(h) for h in r["hits"][:8]], "n_hits": r["n_hits"]}
    pm, b = render(S, (at[0] - 0.5, at[1] - 0.5, 1, 1), st.ppu)
    a = float(pm[..., 3].mean()); rgb = R.to_straight(pm)[..., :3].mean((0, 1))
    out["pixel"] = {"rgb": [int(round(float(v) * 255)) for v in rgb], "alpha": round(a, 3)}
    if edge:
        out["edge"] = edge_at(S, at)
    return out


def _slim(h):
    if not h: return h
    if h.get("raster"):
        return {"layer": h.get("layer"), "raster": True, "alpha": h.get("alpha"), "visible": h.get("visible"), "ops": h.get("produced_by", [])[-4:]}
    pb = h.get("produced_by") or {}
    return {k: v for k, v in (("item", h.get("item")), ("layer", h.get("layer")), ("entity", h.get("entity")), ("role", h.get("role")), ("visible", h.get("visible")), ("op", pb.get("op")), ("op_kind", pb.get("kind")), ("label", pb.get("label")), ("via", pb.get("via")), ("changed_by", [c["op"] for c in pb.get("changed", [])][-3:] if pb.get("changed") else None), ("possibly_changed_by", [c["op"] for c in pb.get("possibly_changed_by", [])] or None)) if v is not None}


def edge_at(S, at, r=8.0):
    """find the strongest edge within r units of a point; explain both sides. The higher mark drew that edge."""
    st = S.st; mag = max(st.ppu, 4.0)
    b = _clamp(S, (at[0] - r, at[1] - r, 2 * r, 2 * r))
    pm, bu = render(S, b, mag)
    rgb = R.flat_rgb(pm, (1, 1, 1)); L = LK.lstar(rgb)
    gy, gx = np.gradient(ndi.gaussian_filter(L, 1.0))
    g = np.hypot(gx, gy)
    if g.max() < 1.0: return {"found": False, "note": "no edge within reach of this point"}
    ys, xs = np.mgrid[0:g.shape[0], 0:g.shape[1]]
    px_at = ((at[0] - bu[0]) * mag, (at[1] - bu[1]) * mag)
    dist = np.hypot(xs - px_at[0], ys - px_at[1]) / mag
    score = g * np.exp(-(dist / (0.55 * r)) ** 2)
    iy, ix = np.unravel_index(np.argmax(score), score.shape)
    n = np.array([gx[iy, ix], gy[iy, ix]], float); n /= (np.hypot(*n) + 1e-9)
    e = (bu[0] + (ix + 0.5) / mag, bu[1] + (iy + 0.5) / mag)
    step = max(1.0, ink_width(S) * 0.75)
    sides = []
    for sg in (-1, 1):
        p = (e[0] + sg * n[0] * step, e[1] + sg * n[1] * step)
        if not (0 <= p[0] <= st.w and 0 <= p[1] <= st.h): sides.append(None); continue
        h = SC.explain(st, at=list(p), frame=S.frame).get("top")
        sides.append({"at": [round(p[0], 2), round(p[1], 2)], "top": _slim(h)})
    a, b_ = sides[0], sides[1]
    def z_key(s): return s and s["top"] and (s["top"].get("layer"), s["top"].get("item"))
    owner = None
    if a and b_ and a["top"] and b_["top"]:
        la = [l.name for l in st.layers]
        za = la.index(a["top"]["layer"]) if a["top"].get("layer") in la else -1
        zb = la.index(b_["top"]["layer"]) if b_["top"].get("layer") in la else -1
        owner = a["top"] if za >= zb else b_["top"]
    else:
        owner = (a or b_ or {}).get("top") if (a or b_) else None
    return {"found": True, "at": [round(e[0], 2), round(e[1], 2)], "strength": round(float(g[iy, ix]), 1), "normal": [round(float(n[0]), 3), round(float(n[1]), 3)],
            "side_a": a, "side_b": b_, "edge_drawn_by": owner}


# ===================================================================== pages
def draw_ids(S, im, box_u, mag, want=None):
    """overlay entity ids (or named regions) inside a rendered box, labels pushed apart so they stay readable"""
    d = ImageDraw.Draw(im); f = LK._font(13); placed = []
    bb = sbox(box_u[0], box_u[1], box_u[0] + box_u[2], box_u[1] + box_u[3]); shown = []
    ps = sorted(parts(S), key=lambda p: -p["geom"].area)
    for p in ps:
        if want and p["id"] not in want: continue
        try: g = p["geom"].intersection(bb)
        except Exception: continue
        if g.is_empty or g.area < 2: continue
        q = g.representative_point(); x = (q.x - box_u[0]) * mag; y = (q.y - box_u[1]) * mag
        name = p["id"]; tw = d.textlength(name, font=f) + 8
        lx, ly = x + 8, y - 8
        for _ in range(40):
            if not any(lx < rx1 and lx + tw > rx0 and ly < ry1 and ly + 18 > ry0 for rx0, ry0, rx1, ry1 in placed): break
            ly += 19
            if ly > im.height - 20: ly = max(2, y - 200); lx += 60
        d.line([(x, y), (lx, ly + 9)], fill=(255, 255, 255), width=1); d.ellipse([x - 3, y - 3, x + 3, y + 3], fill=(255, 40, 160), outline=(255, 255, 255))
        d.rectangle([lx, ly, lx + tw, ly + 17], fill=(16, 14, 20)); d.text((lx + 4, ly + 1), name, fill=(255, 240, 150), font=f)
        placed.append((lx, ly, lx + tw, ly + 18)); shown.append(name)
    return shown


def registration_panel(S, box_u, mag):
    """fill outlines in cyan and ink coverage in translucent magenta over a pale copy: a fill edge that has left its line shows at once"""
    faint = lambda L, it, idx, p: "#d7d3cc"
    fill_pm, _ = render(S, box_u, mag, keep=only(S, "fill"), recolor=faint)
    im = R.to_image(fill_pm, "#ffffff").convert("RGB")
    ink_pm, _ = render(S, box_u, mag, keep=only(S, "line"))
    a = ink_pm[..., 3:4]; arr = np.asarray(im, np.float32) / 255
    arr = arr * (1 - a * 0.6) + np.array([0.88, 0.1, 0.55]) * a * 0.6
    im = Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8)); d = ImageDraw.Draw(im)
    x0, y0, bw, bh = box_u
    def pt(c): return ((c[0] - x0) * mag, (c[1] - y0) * mag)
    frame_box = sbox(x0, y0, x0 + bw, y0 + bh); frame_line = frame_box.boundary.buffer(0.02); cover = None
    fills = [p for L in S.visible_layers() if not is_bg_layer(S.st, L) for it in L.items for idx, p in enumerate(pieces_of(it)) if classify(L, it, idx, p) == "fill"]
    for p in reversed(fills):   # top to bottom: an edge hidden under a later fill is not one the eye can see, so it is not drawn
        b = p[0].bounds
        if b[2] < x0 or b[0] > x0 + bw or b[3] < y0 or b[1] > y0 + bh: continue
        g = p[0].intersection(frame_box)
        if g.is_empty: continue
        vis = g if cover is None else g.difference(cover)
        if not vis.is_empty:
            edge = vis.boundary.difference(frame_line)
            for ln in (edge.geoms if hasattr(edge, "geoms") else [edge]):
                if ln.geom_type == "LineString" and ln.length > 0: d.line([pt(c) for c in ln.coords], fill=(0, 170, 210), width=1)
        if (p[2] if len(p) > 2 else 1.0) >= 0.99: cover = g if cover is None else cover.union(g)
    return im


def crop_page(S, c, idx, pages_dir, floor, ids):
    box = c["box"]; mag = magnification(S, box, floor, c["kind"])
    pm, bu = render(S, box, mag)
    W_full = pm.shape[1]
    im = on_bg(pm, S.bg); shown = []
    d = ImageDraw.Draw(im); pts = []
    for fd in c.get("findings", []):
        x, y = fd["at"]; ew, eh = fd.get("extent", [10, 10]); X = (x - bu[0]) * mag; Y = (y - bu[1]) * mag
        corner_ticks(d, (X - ew / 2 * mag - 6, Y - eh / 2 * mag - 6, X + ew / 2 * mag + 6, Y + eh / 2 * mag + 6)); pts.append(fd)
    if ids: shown = draw_ids(S, im, bu, mag)
    panels = [im]
    if c["kind"] in TWO_PANEL:
        reg = registration_panel(S, bu, mag)
        panels.append(reg)
    composed = side_by_side(panels) if len(panels) > 1 else im
    wi = c["why"]
    lines = [f"[{idx:02d}] {c['kind'].upper()}: {c['name']}  box {bu[0]:.0f},{bu[1]:.0f} {bu[2]:.0f}x{bu[3]:.0f}  {mag:.1f} px/unit  (ink line about {ink_width(S) * mag:.0f} px wide)",
             f"why: {wi}", f"look for: {LOOK_FOR[c['kind']]}"]
    if len(panels) > 1: lines.append("right: registration view. Fill edges cyan, ink magenta over pale grey. The cyan line should run inside the magenta line.")
    for fd in c.get("findings", []):
        t = fd.get("trace", {}); lines.append(f"suspect at {fd['at']}: {fd['detail']}  top mark {t.get('item') or t.get('layer')} made by op {t.get('op')} ({t.get('op_kind')})")
    full = stack_v([composed, text_strip(lines, composed.width)]); page = fit_page(full); shrink = page.width / full.width
    rel = f"pages/{idx:02d}_{re.sub(r'[^A-Za-z0-9_]+', '_', c['name'])[:56]}.png"
    R.save_png(page, os.path.join(pages_dir, rel[len("pages/"):]))
    ops = ops_in(S, bu, 6)
    return {"file": rel, "type": "crop", "kind": c["kind"], "name": c["name"], "box": [round(v, 1) for v in bu], "px_per_unit": round(float(mag * shrink), 2), "over_ppu": round(float(mag * shrink / S.st.ppu), 2),
            "ink_line_px": round(float(ink_width(S) * mag * shrink), 1), "why": c["why"], "look_for": LOOK_FOR[c["kind"]], "entities": c["entities"][:12], "ops_here": ops,
            "findings": [dict(f, box=None) for f in c.get("findings", [])], "ids_shown": shown[:30] if ids else None, "panels": ["clean", "registration"] if len(panels) > 1 else ["clean"], "next": f"easel.py explain {S.doc.path} --box {bu[0]:g},{bu[1]:g},{bu[2]:g},{bu[3]:g}", **({"tile": c["tile"], "tile_of": c["tile_of"]} if c.get("tile") else {})}


def ops_in(S, box_u, limit):
    r = SC.explain(S.st, box=list(box_u), frame=S.frame); seen = {}; out = []
    hits = sorted([h for h in r["hits"] if not h.get("raster")], key=lambda h: -h.get("visible_area", 0))
    for h in hits:
        pb = h.get("produced_by") or {}
        if pb.get("op") is None or pb["op"] in seen: continue
        seen[pb["op"]] = 1
        out.append({"op": pb["op"], "kind": pb.get("kind"), "label": pb.get("label"), "item": h.get("item"), "visible_area": h.get("visible_area")})
        if len(out) >= limit: break
    return out


def overview_page(S, crops, findings, ids, drop_notes):
    st = S.st; side = 1300; mag = min(side / max(st.w, st.h), max(st.ppu, 4)); pm, bu = render(S, None, mag)
    im = on_bg(pm, S.bg); d = ImageDraw.Draw(im); f = LK._font(13); shown = []
    if ids: shown = draw_ids(S, im, bu, mag)
    tints = {"suspect": (255, 40, 160), "required": (255, 150, 0), "face": (60, 200, 255), "eyes": (60, 200, 255), "hand": (120, 255, 120), "contact": (255, 230, 60), "overlap": (200, 150, 255), "clothing": (100, 230, 200), "structure": (255, 180, 120)}
    for c in crops:
        x, y, w, h = c["box"]; col = tints.get(c["kind"], (240, 240, 240))
        d.rectangle([x * mag, y * mag, (x + w) * mag, (y + h) * mag], outline=col, width=2)
        d.rectangle([x * mag, y * mag, x * mag + 34, y * mag + 17], fill=col); d.text((x * mag + 4, y * mag + 1), f"{c['_index']:02d}", fill=(10, 10, 14), font=f)
    txt = [f"OVERVIEW: {st.w:g}x{st.h:g} units, {st.ppu:g} px per unit. Numbered boxes are the crop pages. Magenta = suspect, cyan = face, green = hand, yellow = contact, purple = overlap, teal = clothing, orange = structure or required.",
           "A numbered box is a place to look. Nothing here is a verdict.", "Findings: " + (", ".join(sorted({x["code"] for x in findings})) if findings else "none (the detectors looked for few things; keep reading the crops)")]
    if drop_notes: txt.append("Not shown, over budget: " + ", ".join(drop_notes[:10]))
    return fit_page(stack_v([im, text_strip(txt, im.width)])), shown


def size_page(S, target_px):
    st = S.st
    pm, _ = render(S, None, st.ppu); base = on_bg(pm, S.bg)
    sub = subject_box(S); crop = base.crop(sub) if sub else base
    sizes = sorted({int(target_px), 64, 48, 32}, reverse=True)[:4]
    panels = []
    for s in sizes:
        k = s / max(crop.size); small = crop.resize((max(1, round(crop.width * k)), max(1, round(crop.height * k))), Image.LANCZOS)
        panels.append(LK.label(small.resize((small.width * max(1, 256 // s), small.height * max(1, 256 // s)), Image.NEAREST), f"{s}px, shown x{max(1, 256 // s)}", 11))
    ms = 620
    act = crop if max(crop.size) <= ms else crop.crop((0, 0, min(crop.width, ms), min(crop.height, ms)))
    clipped = act.size != crop.size
    return fit_page(stack_v([side_by_side([LK.label(act, f"actual size{' (top-left part only)' if clipped else ''}: {act.width}x{act.height} document pixels (ppu {st.ppu:g})", 12)] + [stack_v(panels[:2]), stack_v(panels[2:])] if len(panels) > 2 else [LK.label(act, "actual size", 12)] + panels),
                             text_strip(["SIZES: is it readable small? At the left the drawing is 1:1 with its document pixels; the rest are the in-game and thumbnail sizes."], 1000)]))


def subject_box(S):
    m = masks(S)["sil"]; dm = masks(S)["dm"]
    if not m.any(): return None
    ys, xs = np.nonzero(m); k = S.st.ppu / dm
    return (int(xs.min() * k), int(ys.min() * k), int((xs.max() + 1) * k), int((ys.max() + 1) * k))


def value_page(S, side=620):
    st = S.st; mag = min(side / max(st.w, st.h), st.ppu * 2); pm, bu = render(S, None, mag)
    base = on_bg(pm, S.bg); L = LK.lstar(R.flat_rgb(pm, np.asarray(pen._hex(S.bg))))
    gray = Image.fromarray((np.clip(L / 100, 0, 1) * 255).astype(np.uint8)).convert("RGB")
    q = np.digitize(L, [35, 68]); post = Image.fromarray(np.array([[40, 40, 40], [128, 128, 128], [222, 222, 222]], np.uint8)[q])
    sp, _ = render(S, None, mag, keep=subject_keep(S)); m = sp[..., 3] > 0.5
    sil = Image.fromarray(np.where(m, 25, 235).astype(np.uint8)).convert("RGB"); flip = base.transpose(Image.FLIP_LEFT_RIGHT)
    grid = LK.grid([LK.label(gray, "grayscale"), LK.label(post, "3 value groups"), LK.label(sil, "silhouette (subject only)"), LK.label(flip, "mirrored: fresh eyes")], 2)
    return fit_page(stack_v([grid, text_strip(["VALUES: does the figure read as clear masses? Is the silhouette recognisable with no interior? Mirrored: which errors now jump out?"], grid.width)]))


def contour_view(S, mag):
    pm, _ = render(S, None, mag, keep=only(S, "line"), recolor=lambda L, it, idx, p: "#15131a")
    return on_bg(pm, "#ffffff")


def fill_view(S, mag):
    pm, _ = render(S, None, mag, keep=only(S, "fill"))
    return on_bg(pm, "#ffffff")


def light_view(S, mag):
    """lighting alone: the subject as flat mid grey, shadow marks dark, lit marks pale, each at its own opacity"""
    def recol(L, it, idx, p):
        role = role_of(it)
        if role in DARK_ROLES or it.get("kind") in ("shade", "cast") or (L.kind == "shading" and it.get("kind") != "rim") or L.blend == "multiply": return "#23304a"
        return "#fff4d0"
    base, _ = render(S, None, mag, keep=subject_keep(S))
    a = base[..., 3:4]; out = np.concatenate([np.full(a.shape, 0.62, np.float32) * np.ones((1, 1, 3), np.float32) * a, a], -1)
    li, _ = render(S, None, mag, keep=only(S, "light"), recolor=recol)
    return on_bg(R.blend_over(out, li), "#ffffff")


def pass_views(S, side=660):
    st = S.st; mag = min(side / max(st.w, st.h), st.ppu * 2)
    return mag, [("contour only", contour_view(S, mag)), ("fill only", fill_view(S, mag)), ("lighting only", light_view(S, mag))]


def pass_page(S):
    mag, vs = pass_views(S)
    counts = classification_counts(S)
    grid = LK.grid([LK.label(im, name) for name, im in vs], 3)
    txt = ["PASSES: contour: are the lines continuous, do they vary in weight and describe form? fill: are the flat shapes coherent with no line to carry them? lighting: one believable light source?",
           f"marks by class: {counts}. Classification comes from roles where the scene model has them, otherwise item kind and layer name, so the split can be approximate."]
    return fit_page(stack_v([grid, text_strip(txt, grid.width)]))


def classification_counts(S):
    c = {"line": 0, "fill": 0, "light": 0}
    for L in S.visible_layers():
        for it in L.items:
            for i, p in enumerate(pieces_of(it)):
                c[classify(L, it, i, p)] += 1
    return c


def cross_sections(S, im, mag):
    """chord and half-ellipse at stations along each form's long axis, from its own geometry: derived, not the construction"""
    d = ImageDraw.Draw(im); n_forms = 0
    for p in parts(S):
        if p["tag"] not in ("body", "clothing", "hand") or p["geom"].area < 40: continue
        g = max(pen._polys(p["geom"]), key=lambda q: q.area)
        xy = np.array(g.exterior.coords, float); c = xy.mean(0); u, s, vt = np.linalg.svd(xy - c, full_matrices=False)
        ax, perp = vt[0], vt[1]
        if ax[1] < 0 or (ax[1] == 0 and ax[0] < 0): ax = -ax   # singular vectors have no sign of their own; every arc bows down the page
        span = np.dot(xy - c, ax); lo, hi = span.min(), span.max()
        n_forms += 1
        for t in np.linspace(0.14, 0.86, 5):
            q0 = c + ax * (lo + (hi - lo) * t); far = 2 * max(hi - lo, 1)
            chord = LineString([tuple(q0 - perp * far), tuple(q0 + perp * far)]).intersection(g)
            if chord.is_empty: continue
            segs = chord.geoms if hasattr(chord, "geoms") else [chord]
            seg = max([s for s in segs if s.geom_type == "LineString"] or [None], key=lambda s: s.length if s else 0)
            if seg is None: continue
            a0, b0 = np.array(seg.coords[0]), np.array(seg.coords[-1]); mid = (a0 + b0) / 2; half = (b0 - a0) / 2; minor = 0.26 * np.hypot(*half)
            arc = [tuple(mag * (mid + half * math.cos(th) + ax * minor * math.sin(th))) for th in np.linspace(0, math.pi, 16)]
            d.line(arc, fill=(20, 120, 220), width=2); d.line([tuple(a0 * mag), tuple(b0 * mag)], fill=(240, 90, 40), width=1)
    return n_forms


def cross_view(S, side=760):
    st = S.st; mag = min(side / max(st.w, st.h), st.ppu * 2); pm, _ = render(S, None, mag)
    im = Image.blend(on_bg(pm, S.bg), Image.new("RGB", (pm.shape[1], pm.shape[0]), (255, 255, 255)), 0.55)
    n = cross_sections(S, im, mag); return im, n


def construction_page(S, side=760):
    st = S.st; mag = min(side / max(st.w, st.h), st.ppu * 2); pm, _ = render(S, None, mag)
    faded = Image.blend(on_bg(pm, S.bg), Image.new("RGB", (pm.shape[1], pm.shape[0]), (255, 255, 255)), 0.62)
    cl = [L for L in st.layers if L.kind == "guide" and L.name.startswith("construct_") and R.visible_on(L, S.frame)]
    panels = []
    if cl:
        g, _ = render(S, None, mag, include=lambda L: L in cl)
        im = faded.copy().convert("RGBA"); im.alpha_composite(R.to_image(g)); panels.append(LK.label(im.convert("RGB"), "construction guides (all)"))
    cr, n = cross_view(S, side); panels.append(LK.label(cr, f"cross-sections on {n} forms (derived from outlines)"))
    composed = side_by_side(panels)
    return fit_page(stack_v([composed, text_strip(["CONSTRUCTION: do the masses agree with the final shapes? Cross-sections are derived from each form's outline along its long axis and all bow down the page. They show width and taper station by station; they do not know which way the form really faces."], composed.width)])), bool(cl), n


# ---------------------------------------------------------------- transparent edges
def alpha_spots(S, n=2):
    """where edge alpha looks wrong: a soft edge whose colour disagrees with the opaque paint beside it (fringe or halo). Falls back to extremes of the silhouette."""
    st = S.st; dm = max(2.0, st.ppu)
    pm, _ = render(S, None, dm, keep=subject_keep(S))
    a = pm[..., 3]; rgb = R.to_straight(pm)[..., :3]
    opaque = a > 0.98; semi = (a > 0.08) & (a < 0.92)
    info = {"semi_px": int(semi.sum()), "opaque_px": int(opaque.sum()), "transparent_share": round(float((a < 0.02).mean()), 3), "fringe_px": 0, "worst": []}
    if opaque.sum() < 20: return [], info
    ix = ndi.distance_transform_edt(~opaque, return_indices=True)[1]
    L = LK.lstar(rgb); Lop = L[ix[0], ix[1]]
    fringe = semi & (np.abs(L - Lop) > 22)   # estimated: L* differences below this were anti-aliasing against the neighbouring ink on our drawings
    info["fringe_px"] = int(fringe.sum())
    spots = []
    if fringe.any():
        lab, nn = ndi.label(ndi.binary_dilation(fringe, iterations=2), structure=np.ones((3, 3)))
        for i, sl in enumerate(ndi.find_objects(lab), 1):
            m = (lab[sl] == i) & fringe[sl]; c = int(m.sum())
            if c >= 8:
                ys, xs = np.nonzero(m)
                spots.append({"at": [round(float(xs.mean() + sl[1].start + 0.5) / dm, 1), round(float(ys.mean() + sl[0].start + 0.5) / dm, 1)], "px": c, "code": "ALPHA_FRINGE"})
        spots.sort(key=lambda s: -s["px"])
    info["worst"] = spots[:4]
    picks = spots[:n]
    m = a > 0.5
    if len(picks) < n and m.any():
        ys, xs = np.nonzero(m); t, l, r = int(np.argmin(ys)), int(np.argmin(xs)), int(np.argmax(xs))
        extras = [(xs[t], ys[t]), (xs[l], ys[l]), (xs[r], ys[r])]
        for x, y in extras:
            if len(picks) >= n: break
            picks.append({"at": [round(float(x) / dm, 1), round(float(y) / dm, 1)], "px": 0, "code": "EXTREME"})
    return picks, info


def checker(w, h, s=8):
    yy, xx = np.mgrid[0:h, 0:w]; c = ((xx // s + yy // s) % 2)[..., None]
    return np.concatenate([0.72 + 0.16 * c] * 3, -1).astype(np.float32)


def alpha_page(S, box=None, spots=None):
    st = S.st; hu = head_unit(S)
    picks, info = (spots, {}) if spots else alpha_spots(S)
    if box is not None: picks = [{"at": [box[0] + box[2] / 2, box[1] + box[3] / 2], "px": 0, "code": "REQUESTED"}]
    if not picks: return None, info
    rows = []; side = 340; backs = [("white", (1, 1, 1)), ("black", (0, 0, 0)), ("magenta", (1, 0, 1)), ("mid grey", (0.5, 0.5, 0.5)), ("checker", None)]
    for sp in picks[:3]:
        if box is not None: b = _clamp(S, box)
        else: size = max(30.0, 0.7 * hu); b = _clamp(S, _centre_box(sp["at"], size, size))
        mag = min(MAX_MAG, max(side / max(b[2], b[3]), st.ppu)); pm, bu = render(S, b, mag, keep=subject_keep(S))
        cells = []
        for nm, col in backs:
            arr = R.flat_rgb(pm, np.asarray(col, np.float32)) if col is not None else pm[..., :3] + checker(pm.shape[1], pm.shape[0]) * (1 - pm[..., 3:4])
            cells.append(LK.label(Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8)), f"{nm} ({sp['code'].lower()})", 11))
        rows.append(side_by_side(cells))
    page = stack_v(rows)
    txt = [f"ALPHA EDGES against five backgrounds. {info.get('semi_px', '?')} partly transparent pixels on the subject, {info.get('fringe_px', '?')} whose colour disagrees with the paint beside them.", "A pale or dark rim on black or magenta is a matte fringe. Compare each edge across the row."]
    return fit_page(stack_v([page, text_strip(txt, page.width)])), info


# ---------------------------------------------------------------- comparing revisions
def _item_sig(st):
    """id -> a signature of what the item paints, per layer"""
    out = {}
    for L in st.layers:
        for it in L.items:
            sig = []
            for p in pieces_of(it):
                sig.append((round(p[0].area, 3), tuple(round(float(v), 2) for v in p[0].bounds), p[1], round(p[2] if len(p) > 2 else 1.0, 3)))
            out[it["id"]] = (L.name, sig)
    return out


def _item_entities(st, iid): return [l["entity"] for l in st.links.get(iid, [])]


def changes(S0, S1):
    """(mask at document pixels, attribution). S0 is the earlier state. Item differences are read from the marks, not guessed from pixels."""
    a, b = S0.st, S1.st
    if (a.W, a.H) != (b.W, b.H): raise BadOp("the revisions have different canvas sizes", "compare documents of the same canvas")
    pm0 = R.composite(a, S0.frame, include=S0.include); pm1 = R.composite(b, S1.frame, include=S1.include)
    A = R.flat_rgb(pm0, (1, 1, 1)); B = R.flat_rgb(pm1, (1, 1, 1))
    dd = np.abs(A - B).max(-1); mask = dd > 0.04   # same threshold as look diff
    sa, sb = _item_sig(a), _item_sig(b)
    new = sorted(k for k in sb if k not in sa); gone = sorted(k for k in sa if k not in sb)
    edited = sorted(k for k in sb if k in sa and sa[k] != sb[k])
    ents = sorted({e for i in new + edited for e in _item_entities(b, i)} | {e for i in gone for e in _item_entities(a, i)})
    ops = []
    seen = set()
    for iid in new + edited:
        for L in b.layers:
            for it in L.items:
                if it["id"] == iid:
                    m = it.get("_mark") or {}
                    for o in [m.get("op")] + [c["op"] for c in m.get("changed", [])]:
                        if o and o not in seen: seen.add(o)
    rec = b.scene_state["ops"]
    for o in seen: ops.append({"op": o, "kind": (rec.get(o) or {}).get("op"), "label": (rec.get(o) or {}).get("label")})
    regions = []
    lab, n = ndi.label(ndi.binary_dilation(mask, iterations=3), structure=np.ones((3, 3)))
    k = b.ppu; sizes = []
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        m = (lab[sl] == i) & mask[sl]; c = int(m.sum())
        if c: sizes.append((c, sl))
    for c, sl in sorted(sizes, key=lambda t: -t[0])[:6]:
        bx = [sl[1].start / k, sl[0].start / k, (sl[1].stop - sl[1].start) / k, (sl[0].stop - sl[0].start) / k]
        r = SC.explain(b, box=bx, frame=S1.frame)
        rents = sorted({e for h in r["hits"] if h.get("entity") for e in [h["entity"]]})[:8]
        regions.append({"box": [round(v, 1) for v in bx], "px": c, "entities_here": rents, "top_ops": [(h.get("produced_by") or {}).get("op") for h in r["hits"] if h.get("produced_by") and not h.get("raster")][:4]})
    return mask, {"changed_px": int(mask.sum()), "items_new": new[:60], "items_gone": gone[:60], "items_edited": edited[:60], "entities_changed": ents, "ops": ops[:40], "regions": regions, "pixel_threshold": 0.04}


def change_page(S0, S1, vs_name, side=640):
    st = S1.st; mask, attr = changes(S0, S1)
    mag = st.ppu; pm0 = R.composite(S0.st, S0.frame, include=S0.include); pm1 = R.composite(st, S1.frame, include=S1.include)
    before = R.to_image(pm0, S1.bg).convert("RGB"); after = R.to_image(pm1, S1.bg).convert("RGB")
    hm = np.asarray(after, np.float32) / 255 * 0.35 + 0.6; hm[mask] = [1, 0.1, 0.3]
    maskim = Image.fromarray((np.clip(hm, 0, 1) * 255).astype(np.uint8))
    trio = LK.grid([LK.label(LK.fit(before, side), f"before ({vs_name})"), LK.label(LK.fit(after, side), "after"), LK.label(LK.fit(maskim, side), "changed pixels in red")], 3)
    rows = [trio]
    for rg in attr["regions"][:2]:   # the changed region at magnification, before against after
        x, y, w, h = rg["box"]; pad = max(8, 0.25 * max(w, h)); b = _clamp(S1, (x - pad, y - pad, w + 2 * pad, h + 2 * pad))
        m = min(MAX_MAG, max(4.0, 520 / max(b[2], b[3])))
        rows.append(side_by_side([LK.label(on_bg(render(S0, b, m)[0], S1.bg), f"before, {b[0]:.0f},{b[1]:.0f}"), LK.label(on_bg(render(S1, b, m)[0], S1.bg), "after")]))
    txt = [f"CHANGE from {vs_name}: {attr['changed_px']} pixels changed. Entities: {', '.join(attr['entities_changed'][:12]) or '(none linked)'}.", f"Items new {len(attr['items_new'])}, edited {len(attr['items_edited'])}, gone {len(attr['items_gone'])}. Check that only what you meant to change moved."]
    return fit_page(stack_v(rows + [text_strip(txt, max(r.width for r in rows))])), attr


# ===================================================================== the package
def _load_case(case):
    if not case: return None
    for f in glob.glob(os.path.join(HERE, "benchmark", "cases", "*.json")):
        if os.path.basename(f).startswith(case):
            d = json.load(open(f))
            if isinstance(d, dict) and d.get("id", "").startswith(case): return d
    raise BadOp(f"no benchmark case '{case}'", "see benchmark/run.py list")


def build_package(doc, st, out_dir, budget=DEFAULT_BUDGET, vs=None, ids=False, case=None, frame=None, target_px=96, bg=None, guides=False, findings_override=None):
    """render an inspection package into out_dir. Returns the manifest (already written as manifest.json)."""
    os.makedirs(os.path.join(out_dir, "pages"), exist_ok=True)
    for old in glob.glob(os.path.join(out_dir, "pages", "*.png")): os.remove(old)
    S = Session(doc, st, frame, bg, guides); case_d = _load_case(case) if isinstance(case, str) else case
    budget = max(2, int(budget))
    findings, notes = suspects(S) if findings_override is None else (findings_override, ["findings supplied by the caller"])
    w = ink_width(S)
    floor = max(MIN_MAG, MIN_LINE_PX / max(w, 0.5))
    pages = []; pages_dir = os.path.join(out_dir, "pages")
    def page(im, name, ptype, **kw):
        rel = f"pages/{name}.png"; R.save_png(im, os.path.join(out_dir, rel)); pages.append(dict(file=rel, type=ptype, **kw)); return rel
    view_pages = 3 + (1 if any(L.kind == "guide" and L.name.startswith("construct_") for L in st.layers) else 0) + (1 if vs else 0) + 1   # sizes, values, passes, [construction], [change], alpha
    crop_budget = max(1, budget - 1 - view_pages)   # one for the overview
    crops, dropped = plan(S, candidates(S, findings, case_d, min(MAX_FINDING_CROPS, max(2, crop_budget // 3))), floor, crop_budget)
    for i, c in enumerate(crops): c["_index"] = i + 1
    ov, shown = overview_page(S, crops, findings, ids, [d["name"] for d in dropped])
    page(ov, "00_overview", "overview", why="every crop page, located", look_for="Read this first, then the numbered pages in order.", ids_shown=shown[:40] if ids else None)
    crop_rows = []
    for c in crops:
        crop_rows.append(crop_page(S, c, c["_index"], pages_dir, floor, ids))
    pages.extend(crop_rows)
    n = len(crops)
    def nxt():
        nonlocal n
        n += 1; return n
    page(size_page(S, target_px), f"{nxt():02d}_sizes", "sizes", target_px=target_px, why="readability at output sizes", look_for="Does it hold up small? Is the actual-size view crisp?")
    page(value_page(S), f"{nxt():02d}_values", "values", why="value and silhouette", look_for="Clear value groups? Readable silhouette?")
    page(pass_page(S), f"{nxt():02d}_passes", "passes", why="contour, fill and lighting apart", look_for="See each pass panel's question in the caption.", classes=classification_counts(S))
    if view_pages >= 4 and any(L.kind == "guide" and L.name.startswith("construct_") for L in st.layers):
        cp, has, cnt = construction_page(S); page(cp, f"{nxt():02d}_construction", "construction", forms_with_sections=cnt, why="construction under the drawing", look_for="Do the marks follow the construction?")
    ap, ainfo = alpha_page(S)
    if ap is not None: page(ap, f"{nxt():02d}_alpha", "alpha", info=ainfo, why="transparent edge fringe on several backgrounds", look_for="A coloured rim on black or magenta is a matte fringe.")
    change = None
    if vs:
        S0 = Session(doc, doc.state(doc.resolve(vs)), frame, bg, guides)
        cp2, change = change_page(S0, S, vs); page(cp2, f"{nxt():02d}_change", "change", why=f"revision change from {vs}", look_for="Only the intended change?", attribution=change)
    findings_out = []
    idx_of = {}
    for c in crops:
        for fd in c.get("findings", []): idx_of[id(fd)] = c["_index"]
    for fd in findings:
        f = dict(fd); f["crop_index"] = idx_of.get(id(fd)); findings_out.append(f)
    manifest = {"schema": SCHEMA, "doc": os.path.abspath(doc.path), "head": doc.head, "canvas": [st.w, st.h], "ppu": st.ppu, "frame": frame,
                "subject": {"ink_line_width_units": round(float(w), 2), "head_unit": round(float(head_unit(S)), 1), "semantics": "entities" if st.entities else "named items and anchors", "parts": len(parts(S))},
                "budget": {"max_pages": budget, "pages_used": len(pages), "crops_chosen": len(crops), "crops_dropped": dropped},
                "reading_order": [p["file"] for p in pages],
                "pages": pages, "findings": findings_out, "notes": notes,
                "change": change,
                "limits": "Suspects are places to look, not verdicts, and an empty list is not approval. The detectors cover ink registration, loose fragments, holes, shade spill and alpha fringes only. Anatomy, appeal, likeness and finish need looking."}
    json.dump(manifest, open(os.path.join(out_dir, "manifest.json"), "w"), indent=1, default=str)
    return manifest


def manifest_stats(m):
    return {"manifest": None, "pages": len(m["pages"]), "budget": m["budget"]["max_pages"], "dropped": len(m["budget"]["crops_dropped"]), "findings": [{"code": f["code"], "at": f["at"]} for f in m["findings"][:12]], "reading_order": m["reading_order"], "notes": m["notes"], "limits": m["limits"]}


# ===================================================================== look.py dispatch
def look_view(doc, st, view, out, crop=None, zoom=None, frame=None, target_px=96, bg=None, vs=None, side=640, guides=False):
    S = Session(doc, st, frame, bg, guides); stats = {}
    if view == "inspect":
        d = os.path.splitext(out)[0]
        m = build_package(doc, st, d, vs=vs, frame=frame, target_px=target_px, bg=bg, guides=guides)
        stats = manifest_stats(m); stats["manifest"] = os.path.join(d, "manifest.json")
        return {"view": view, "png": os.path.join(d, m["reading_order"][0]), "stats": stats}
    if view == "crops":   # the plan alone, without rendering every page
        fs, notes = suspects(S); floor = max(MIN_MAG, MIN_LINE_PX / max(ink_width(S), 0.5))
        cs, dropped = plan(S, candidates(S, fs), floor, 99)
        for i, c in enumerate(cs): c["_index"] = i + 1
        ov, _ = overview_page(S, cs, fs, False, [])
        R.save_png(ov, out)
        return {"view": view, "png": out, "stats": {"crops": [{"n": c["_index"], "kind": c["kind"], "name": c["name"], "box": [round(v, 1) for v in c["box"]], "why": c["why"]} for c in cs], "findings": len(fs), "notes": notes}}
    if view in ("contour", "fill", "lighting"):
        fn = {"contour": contour_view, "fill": fill_view, "lighting": light_view}[view]; mag = zoom or min(side / max(st.w, st.h), st.ppu * 2)
        if crop:
            k = {"contour": only(S, "line"), "fill": only(S, "fill")}.get(view)
            if k is None: raise BadOp("the lighting view does not take --crop", "use lighting on the whole drawing and contour or fill for a region")
            pm, _ = render(S, crop, zoom or side / max(crop[2], crop[3]), keep=k)
            im = on_bg(pm, "#ffffff")
        else: im = fn(S, mag)
        R.save_png(LK.label(im, f"{view} only", 13), out); stats["classes"] = classification_counts(S)
        return {"view": view, "png": out, "stats": stats}
    if view == "ids":
        b = tuple(crop) if crop else (0, 0, st.w, st.h); mag = zoom or min(MAX_MAG, max(side / max(b[2], b[3]), 1.0))
        pm, bu = render(S, b, mag); im = on_bg(pm, S.bg); shown = draw_ids(S, im, bu, mag)
        R.save_png(fit_page(im), out); stats["ids"] = shown; stats["semantics"] = "entities" if st.entities else "named items"
        return {"view": view, "png": out, "stats": stats}
    if view == "actual":
        R.save_png(size_page(S, target_px), out); stats["target_px"] = target_px
        return {"view": view, "png": out, "stats": stats}
    if view == "alpha":
        im, info = alpha_page(S, box=tuple(crop) if crop else None)
        if im is None: raise BadOp("no opaque subject to inspect", "draw something first; alpha inspection excludes background layers")
        R.save_png(im, out); stats.update(info)
        return {"view": view, "png": out, "stats": stats}
    if view == "change":
        if vs is None: raise BadOp("change needs --vs REF (op id, HEAD~1, or a branch)")
        S0 = Session(doc, doc.state(doc.resolve(vs)), frame, bg, guides)
        im, attr = change_page(S0, S, vs); R.save_png(im, out)
        return {"view": view, "png": out, "stats": attr}
    if view == "why":
        if not crop or len(crop) not in (2, 4): raise BadOp("why needs --crop x,y for a point or --crop x,y,w,h for an area", "drawing units; what made this pixel or edge")
        if len(crop) == 2:
            r = trace(S, at=crop); c = crop; size = zoom or max(32.0, 0.5 * head_unit(S))
            bb = _clamp(S, _centre_box(c, size, size)); mag = min(MAX_MAG, 900 / size); pm, bu = render(S, bb, mag); im = on_bg(pm, S.bg); d = ImageDraw.Draw(im)
            X = (c[0] - bu[0]) * mag; Y = (c[1] - bu[1]) * mag; d.line([(X - 14, Y), (X - 4, Y)], fill=(255, 40, 160), width=2); d.line([(X + 4, Y), (X + 14, Y)], fill=(255, 40, 160), width=2)
            d.line([(X, Y - 14), (X, Y - 4)], fill=(255, 40, 160), width=2); d.line([(X, Y + 4), (X, Y + 14)], fill=(255, 40, 160), width=2)
            e = r.get("edge") or {}
            if e.get("found"): d.ellipse([(e["at"][0] - bu[0]) * mag - 6, (e["at"][1] - bu[1]) * mag - 6, (e["at"][0] - bu[0]) * mag + 6, (e["at"][1] - bu[1]) * mag + 6], outline=(60, 255, 120), width=2)
            lines = [f"WHY at {c}: top mark {(r.get('top') or {}).get('item')} on layer {(r.get('top') or {}).get('layer')}, op {(r.get('top') or {}).get('op')}", f"pixel {r['pixel']}"]
            if e.get("found"): lines.append(f"edge (green ring) drawn by {(e['edge_drawn_by'] or {}).get('item')} op {(e['edge_drawn_by'] or {}).get('op')}")
            im = stack_v([im, text_strip(lines, im.width)])
        else:
            r = trace(S, box=crop); mag = min(MAX_MAG, 900 / max(crop[2], crop[3])); pm, bu = render(S, tuple(crop), mag); im = on_bg(pm, S.bg)
        R.save_png(fit_page(im), out)
        return {"view": view, "png": out, "stats": r}
    if view == "cross":
        im, n = cross_view(S, side); R.save_png(LK.label(im, f"cross-sections on {n} forms"), out); stats["forms"] = n
        return {"view": view, "png": out, "stats": stats}
    raise BadOp(f"unknown inspection view '{view}'", f"views: {', '.join(LOOK_VIEWS)}")


# ===================================================================== CLI (works without easel.py wiring)
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("doc"); p.add_argument("--out"); p.add_argument("--budget", type=int, default=DEFAULT_BUDGET); p.add_argument("--vs"); p.add_argument("--ids", action="store_true")
    p.add_argument("--case"); p.add_argument("--frame", type=int); p.add_argument("--target-px", type=int, default=96); p.add_argument("--bg"); p.add_argument("--guides", action="store_true")
    p.add_argument("--why", help="x,y or x,y,w,h: which op made this pixel, edge or area"); p.add_argument("--edge", action="store_true")
    a = p.parse_args(argv)
    from core import Doc
    def say(obj, code=0): print(json.dumps(obj, indent=1, default=str)); sys.exit(code)
    try:
        doc = Doc(a.doc); st = doc.state()
        if a.why:
            v = [float(x) for x in a.why.split(",")]; S = Session(doc, st, a.frame, a.bg, a.guides)
            r = trace(S, at=v if len(v) == 2 else None, box=v if len(v) == 4 else None, edge=a.edge)
            say({"tool": "easel.inspect", "result": "PASS", "trace": r, "problems": [], "next_actions": []})
        out = a.out or doc.p("looks", f"inspect_{(doc.head or 'root')[:8]}")
        m = build_package(doc, st, out, a.budget, a.vs, a.ids, a.case, a.frame, a.target_px, a.bg, a.guides)
        say({"tool": "easel.inspect", "result": "PASS", "package": out, "manifest": os.path.join(out, "manifest.json"), **{k: v for k, v in manifest_stats(m).items() if k != "manifest"}, "problems": [], "next_actions": [f"Read {os.path.join(out, f)}" for f in m["reading_order"][:3]]})
    except BadOp as e:
        say({"tool": "easel.inspect", "result": "FAIL", "problems": [{"code": "BAD_INPUT", "where": "args", "detail": str(e), "fix": e.fix, "severity": "FAIL"}], "next_actions": []}, 2)


if __name__ == "__main__":
    main()
