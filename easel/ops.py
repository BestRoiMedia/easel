"""easel ops: every edit is one JSON op; apply(state, op) is deterministic (seeds come from ids, never from Python's
randomised hash), so replaying the log always gives the same canvas. OP_DOC documents the vocabulary."""
import copy, importlib, importlib.util, json, math, os, sys, zlib
import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Polygon, Point
from shapely.ops import unary_union
from core import pen, BadOp, Layer, VECTOR_KINDS, GAMES, raw_items, trace_read, untraced
import core
import curves as CV
import depend
import gestures as GS
import render as R

OP_DOC = r"""
easel ops (one JSON object each; `easel.py op DOC '{...}'` or many lines with `easel.py batch DOC ops.jsonl`).
Points are drawing units (y down) or "@anchor". Colours are palette refs: "brass", "brass.shadow|deep|light|highlight|rim".
Every op may carry "label" (a name for the op in the log) and the semantic annotations "entity": ID, "role": "base|shade|...", "owner": ITEM|ENTITY,
"depends": [ID, ...], "cause": "...". Annotations never reach the op and never seed randomness, so annotating a drawing cannot change its pixels.

NATIVE CURVES (any shape op: "shape": {"type": "path", ...}; any stroke op: "gesture": {"g": "path", "path": ..., "width": PROFILE})
 PATH      {"type": "path", "fill_rule": "evenodd", "subpaths": [{"closed": bool, "nodes": [{"id": "n1", "p": [x, y], "in": [dx, dy]|null, "out": [dx, dy]|null, "join": "smooth|corner|cusp|symmetric"}]}]}
           or {"type": "path", "d": "M 10 10 C 20 0 30 0 40 10 Q 45 20 50 10 Z"}; quadratics keep "seg": "quad", "q": [dx, dy]; S/T/H/V and relative commands are read.
 edit      shape or stroke ops take "nodes": {NODE_ID: {"p": [x, y], "dp": [dx, dy], "in": [dx, dy]|null, "out": [dx, dy]|null, "q": [dx, dy], "join": "..."}}, in authored coordinates, absolute
           against the authored path. Through `easel.py update DOC ITEM '{"nodes": {"n3": {"p": [x, y]}}}'` it propagates to everything that read the item. Width: '{"gesture": {"width": [[0, 1], [.5, 6], [1, .5]]}}'
 relate    "rel": "shares_boundary", "a": ITEM, "b": ITEM, "params": {"a_nodes": [..], "b_nodes": [..]} | {"auto": true} (coincident authored nodes; `a` wins when both moved)
           "rel": "shares_node", "params": {"a_node": ID, "b_node": ID}
           "rel": "constraint", "a": ITEM, "params": {"kind": "tangent", "node": ID, "dir": [dx, dy], "side": "both"} | {"kind": "curvature", "node": ID, "k": v} | {"kind": "g2", "node": ID}
           The relate re-runs whenever either item changes and copies curves through curves.propagate, so the two outlines stay one line. Put it right after the items it binds.

SETUP
 palette   {"colors": {"ink": "#1d1520", "brass": "#c8963c", "glass": {"base": "#ffd97a", "shadow": "#e8a23c"}},
            "lock": true, "from_bible": "Grimwood Manors/art/characters/x/bible.json", "replace": false}
 scheme    {"name": "moss", "base": "#51800e", "type": "analogous|monochromatic|complementary|split|triadic|tetradic", "light": "warm|cool",
            "stops": [5,20,35,50,65,80,95], "hue_step": 10, "loud": "main|all|none", "partner_sat": 0.32, "value": null}
            builds a full named ramp from one halftone colour (7 value steps; hue shifts 10 deg per step, lights and shadows in
            opposite directions, saturation peaks at the halftone) + partners on the measured RYB wheel ("moss_comp", "moss_tri1"...).
            Tones: base, shadow, deep, deep2, deep3, half_light, light, highlight, rim (loud partners muted to S 0.32 unless loud:"all")
 light     {"dir": [-0.6, -0.8]}                         toward the light (upper left)
 weights   {"outer": 5, "inner": 2.6, "detail": 1.4, "hair": 0.8}    line-weight hierarchy
 layer     {"name": "ink", "kind": "raster|vector|fill|shading|guide|reference|group", "blend": "normal|multiply|screen|
            overlay|add|soft_light|darken|lighten|color|erase", "opacity": 1, "clip": false, "lock_alpha": false,
            "parent": GROUP, "visible": true, "export": true, "frame": null, "draft": false, "above": NAME | "below": NAME}
            (draft = construction layer: visible, never exported, never a fill/check reference; blend "behind" =
            paint only where the layers below are transparent)
            (creates, or updates an existing layer; becomes the active layer)
 layer_delete {"name"}   layer_move {"name", "above"|"below": NAME | "top"|"bottom": true}
 mask      {"layer", "shape": SHAPE | "region": [FILL_LAYER, [ids]] | "from_layer": NAME, "invert": false, "feather": 0, "clear": false}
 anchor    {"name": "wick", "at": [x, y]}    |  anchors {"points": {"a": [x,y], ...}}
 ruler     {"name": "persp", "kind": "perspective", "vps": [[x,y], ...]}   1-3 VPs; strokes "snap": "persp"
           {"name": "sym", "kind": "symmetry", "x": 128, "layers": ["ink"]}  strokes on those layers are mirrored
 guide     {"layer": "guides", "shapes": [SHAPE...], "lines": [[P, P], ...], "weight": 0.7, "color": "guide"}
 doll      {"name", "layer", "root", "height", "heads": 6, "angles": {bone: deg}, "mirror": false, "view": "front|side"}
 reference {"layer": "ref", "path": "Game/art/ref.png", "at": [x, y], "width": units, "opacity": 0.5}
DRAW (vector layers)
 stroke    {"layer", "id": "rim_l", "gesture": GESTURE (see `easel.py gestures`), "brush": "ink|marker|dry|pencil|<pen preset>",
            "weight": "outer|inner|detail|hair"|units|null, "color": "ink", "taper": [0.12, 0.2], "opacity": 1,
            "snap_ends": 2.5 (join ends onto lines within N units; joined ends are inked blunt), "snap_layers": [..],
            "clip": REGION, "symmetry": "sym"}
 shape     {"layer", "id", "shape": PEN_SHAPE, "fill": "brass", "shade": {...}, "hatch": {...}, "texture": {...}, "line": "inner",
            "line_color", "lift", "opacity", "marks": [...], "clip": REGION}   (a full pen part: see `pen/cli.py schema`)
            stroke extras (CSP behaviour): "post_correct": 0.5 | {"amount", "sharp": 35} (spline refit, corners kept),
            "follow_through": {"length": 6} (line keeps travelling/thinning when pressure falls at release),
            "magnet": 2.5 (= snap_ends; an existing END wins over a line body), "anti_overflow": "flats" (the stroke
            only paints the flats region under its centreline), "outline": {"color": "ink", "width": 0.9} (cased line)
 trim      {"layer", "overshoot": 3} | {"layer", "at": P}   erase up to intersection (overshoots / touched segment)
 connect   {"layer", "dist": 2, "merge": true}            join meeting strokes into ONE stroke (no mid-line taper)
 pinch     {"target", "grab": P, "to": P, "level": 0.3, "fix": "both|far|none"}   grab-and-drag a line
 rewidth   {"target", "mode": "scale|add|constant", "amount", "span": [u0, u1]} | {"target", "profile": [[u, w], ..]}
           scale keeps tips pointed, add rounds them; span limits the change (arc-length fraction)
 fade      {"target", "profile": [[u, opacity], ...]}     per-control-point opacity (lost edges, hair tips)
 edit      {"target": ITEM_ID, "set": {...}}    re-generate an item with changed params (deep merge into its op); dependents are NOT re-run
 update    {"target": ITEM_ID|OP, "set": {...}, "force": false}   the propagating edit: changes the op that drew the item (or the op itself), re-runs
            what depends on it on a temporary branch, verifies, then moves the branch; on any failure the document stays exactly as it was.
            `easel.py update DOC TARGET '{...}' --dry-run` and `easel.py preview` report the impact without changing anything.
            An item a recipe drew (portrait, hair) is changed through the recipe op's "overrides": {ITEM_ID: {...}}, merged into that sub-op
 delete    {"target": ITEM_ID}
 transform {"target": ITEM_ID | "layer": NAME, "translate": [dx, dy], "rotate": deg, "scale": s|[sx,sy], "origin": [x, y]}
 stabilize {"target": ITEM_ID, "amount": 0.5}
 cleanup   {"layer", "ops": [{"op": "dust"}, {"op": "simplify"}, {"op": "connect", "dist": 2}]}   (pen vector cleanup)
 glow      {"layer", "id", "at": P, "r": 30, "color": "flame.highlight", "rings": 6, "opacity": 0.5, "squash": 0.98,
            "clip": REGION | [REGION, ...]}        (light needs a source: put it on the flame/candle/window it comes from)
PAINT (raster layers)
 paint     {"layer", "gesture": GESTURE, "brush": "round|soft|oil|watercolor|dry|smudge|eraser|pencil|chalk" | {...},
            "color": "brass", "size": units, "opacity": 0.8, "anti_overflow": "flats"}
 bucket    {"layer", "at": P, "color", "lineart": [layers], "close_gap": 2}
COLOUR
 flats     {"layer": "flats", "lineart": ["ink"], "close_gap": 2.5, "seeds": [[x, y, "brass", "name"?], ...],
            "default": null, "min_region": 4, "below": "ink"}   one op flats every closed region (gap closing,
            colour "none" = a deliberate hole (e.g. inside a handle), not a leftover;
            "fill_narrow": 3 (restore closed areas narrower than 3 units that gap closing swallowed),
            "grow": "darkest"|"nearest" (fills tuck under the line up to its darkest ridge),
            "enclose": [{"polygon": [P...], "color"}] (fill every unseeded region inside the lasso),
            "boundary": "ink"|"centreline" (centreline = exact faces of the vector line art; draft/guide layers
            never count);
            fill under the lines, speck merge); unseeded regions are reported as FILL_LEFTOVER
 recolor   {"layer": FILL, "region": ID|name, "color"}  |  {"target": ITEM_ID, "color"}
 outline   {"layer": "ink", "source": ["flats"], "weight": "outer", "lift": 0.3, "id": "silhouette"}  heavy silhouette line
 shade     {"layer": "shade", "source": "flats", "mode": "cel|two_tone|soft", "amount": 0.3, "deep": 0.12, "regions": [..],
            "levels": [0.4, 0.22, 0.1, 0.04] (up to 4 cel levels), "light": [x,y] | {"type": "point", "pos": [x,y]},
            "respect_lines": 0..1 (interior line art bends the terminator), "preset": standard|morning|evening|night|
            backlight|stage|high_contrast|simple,
            "forms": {"body": ["r1", "r2"]}, "light": [x,y], "color": null (=each region's own .shadow tone), "blend", "opacity"}
 rim       {"layer", "source", "width": 0.04, "regions", "forms", "color", "silhouette_only": false}
           (silhouette_only: a back light reaches only the figure's outer edge, never interior overlaps)
 highlight {"layer", "source", "kind": "spec|band", "size": 0.2, "regions", "forms", "color"}
 ao        {"layer", "source", "pairs": [["behind", "front"]], "fronts": [ids], "radius": 4, "color": "ink", "strength": 1}
 gradient_map {"layer", "source": LAYER|"composite", "ramp": ["ink", "brass.deep", "brass", "brass.highlight"], "opacity", "blend"}
 texture   {"layer", "kind": "paper|canvas|rough|fibre", "strength": 0.3, "scale": 1, "source": FILL, "regions": [..], "blend": "multiply"}
           {"layer", "kind": "wood|stone|speckle|cloth", "source": FILL, "regions": [..], ...pen texture params}  (vector)
 palette_snap {"layer"}    snap a raster layer's colours to the locked palette
TIME
 timeline  {"frames": 4, "fps": 12, "xsheet": {...xsheet.py sheet...}}
 frame     {"index": 2}               default frame for layers created next
 cel       {"from": "flame@0", "to": "flame@1", "frame": 1, "transform": {...}, "edits": [{"target", "set"}]}
 note      {"text": "..."}            a note for the next session
 move_items {"targets": [ITEM_ID, ...], "to": LAYER}   move vector items to another layer (keeps order, ids)
"""


SECRET_RE = __import__("re").compile(r"(^api\.env$|\.env$|^\.env|\.p8$|^play-service-account.*\.json$|\.jks$|\.keystore$|"
                                     r"^keystore\.properties$)", 2)


def safe_path(p):
    """op file paths: relative = Games root; key/secret files are refused (never opened)"""
    full = os.path.realpath(p if os.path.isabs(p) else os.path.join(GAMES, p))
    for part in full.split(os.sep):
        if part and SECRET_RE.search(part): raise BadOp(f"refusing {p!r}: key/secret files are never read", "use an image or bible JSON")
    return full


def _seed(st, key): return st.seed * 1000 + zlib.crc32(str(key).encode()) % 99991


def merge(a, b):
    out = copy.deepcopy(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict): out[k] = merge(out[k], v)
        else: out[k] = copy.deepcopy(v)
    return out


# ===================================================================== lookups
def region_of(st, ref):
    if isinstance(ref, dict):
        if "shape" in ref: return pen.build_shape(GS.flatten_shape(copy.deepcopy(ref["shape"])), shape_parts(st), st.seed)
        if "poly" in ref: return Polygon([GS.pt(p, st) for p in ref["poly"]]).buffer(0)
        if "region" in ref: ref = ref["region"]
    if isinstance(ref, str):
        src, _, rid = ref.rpartition(":")
        for L in st.layers:
            if L.kind != "fill" or (src and L.name != src): continue
            for it in raw_items(L):
                if it["kind"] == "region" and (it["id"] == rid or it.get("name") == rid): trace_read(f"item:{it['id']}"); return it["geom"]
        for L in st.layers:
            for it in raw_items(L):
                if it["id"] == ref:
                    trace_read(f"item:{ref}")
                    return it.get("geom") if it.get("geom") is not None else unary_union([p[0] for p in it["pieces"]])
    raise BadOp(f"unknown region {ref!r}", "a flats region id/name ('r3', 'glass', 'flats:r3'), an item id, {\"shape\": SHAPE} or {\"poly\": [...]}")


def item_line(st, ref):
    _, it = st.find_item(ref)
    if it.get("centre"): return it["centre"][0]
    g = it.get("geom")
    if g is not None: return list(pen._polys(g)[0].exterior.coords)
    raise BadOp(f"item '{ref}' has no centreline", "follow a stroke or shape item")


class _Parts(dict):
    """shape parts by id; pen resolves {"type": "ref"} through this, so each ref read is a dependency on that item"""
    def __getitem__(self, k): trace_read(f"item:{k}"); return dict.__getitem__(self, k)
    def get(self, k, d=None): trace_read(f"item:{k}"); return dict.get(self, k, d)
    def __contains__(self, k): trace_read(f"item:{k}"); return dict.__contains__(self, k)


def shape_parts(st):
    parts = {it["id"]: it["geom"] for L in st.layers for it in raw_items(L) if it.get("geom") is not None}
    for iid in getattr(st, "_empty_items", ()): parts.setdefault(iid, Polygon())     # a recipe's dropped empty shape stays resolvable: a clip to nothing is nothing
    return _Parts(parts)


def vlayer(st, name, kinds=VECTOR_KINDS):
    L = st.layer(name or st.active or "")
    if L.kind not in kinds: raise BadOp(f"layer '{L.name}' is {L.kind}; this op needs {'/'.join(kinds)}", "pick or create a suitable layer")
    return L


def xf_geom(g, xf):
    org = tuple(xf["origin"]) if xf.get("origin") else "centroid"
    if "scale" in xf:
        s = xf["scale"]; sx, sy = (s, s) if not isinstance(s, (list, tuple)) else s; g = affinity.scale(g, sx, sy, origin=org)
    if "rotate" in xf: g = affinity.rotate(g, xf["rotate"], origin=org)
    if "translate" in xf: g = affinity.translate(g, *xf["translate"])
    return g


def xf_curve(p, xf, org):
    """the same scale, rotate, translate as xf_geom, on a PATH's control points"""
    ox, oy = org
    if "scale" in xf:
        s = xf["scale"]; sx, sy = (s, s) if not isinstance(s, (list, tuple)) else s
        p = CV.transform(p, (sx, 0, 0, sy, ox - sx * ox, oy - sy * oy))
    if "rotate" in xf:
        r = math.radians(xf["rotate"]); c, n = math.cos(r), math.sin(r)
        p = CV.transform(p, (c, n, -n, c, ox - ox * c + oy * n, oy - ox * n - oy * c))
    if "translate" in xf: p = CV.translate(p, *xf["translate"])
    return p


def xf_points(P, xf, ref_geom):
    if not P: return P
    ln = LineString(P) if len(P) > 1 else Point(P[0])
    org = tuple(xf["origin"]) if xf.get("origin") else ref_geom.centroid
    xf2 = dict(xf, origin=(org.x, org.y) if hasattr(org, "x") else org)
    g = xf_geom(ln, xf2)
    return [list(c) for c in g.coords]


# ===================================================================== item generators
def _other_lines(st, layers, iid):
    lines = []
    for n in layers:
        for it in st.layer(n).items:
            if it["id"] == iid: continue
            for c in it.get("centre") or []:
                if len(c) > 1: lines.append([list(p) for p in c])
            if it.get("geom") is not None and it["kind"] in ("shape", "outline"):
                lines += [list(p.exterior.coords) for p in pen._polys(it["geom"])]
    return lines


def overflow_region(st, src, pts, grow):
    """anti-overflow (CSP 'do not cross lines of reference layer'): the flats region holding the MAJORITY of the
    stroke's centreline samples, grown by half the line width so paint tucks under the ink but never spills over"""
    import shapely
    regs = [it for it in st.layer(src).items if it["kind"] == "region"]
    if not regs: raise BadOp(f"anti_overflow: '{src}' has no regions", "run flats first")
    P = np.asarray(pts, float); votes = [int(shapely.contains_xy(r["geom"], P[:, 0], P[:, 1]).sum()) for r in regs]
    if max(votes) == 0: return None
    return regs[int(np.argmax(votes))]["geom"].buffer(grow)


def gen_stroke(st, spec, L, iid):
    import brushes
    seed = _seed(st, iid)
    brush = spec.get("brush", "ink"); col = st.color(spec.get("color", "ink")); op = spec.get("opacity", 1.0)
    wspec = spec.get("weight", "inner")
    if wspec is None and brush in pen.LEGACY_BRUSHES: wspec = "inner"
    wt = None if wspec is None else (float(wspec) if isinstance(wspec, (int, float)) else st.weights.get(wspec))
    if wspec is not None and wt is None: raise BadOp(f"unknown weight '{wspec}'", f"one of {', '.join(st.weights)} or a number")
    # explicit centreline mode (after trim / pinch / rewidth / fade): per-control-point width + opacity
    if spec.get("centreline"):
        pieces = []; cs = spec["centreline"]
        for c in cs:
            if spec.get("outline"):
                o = spec["outline"]; cw = dict(c, widths=[w + 2 * o.get("width", 1.0) for w in c["widths"]], opacity=None)
                pieces += brushes.render_centreline(cw, st.color(o.get("color", "ink")))
            pieces += [(g, col, a * op) for g, _, a in brushes.render_centreline(c, col)]
        it = {"id": iid, "kind": "stroke", "spec": spec, "pieces": pieces, "centre": [c["points"] for c in cs],
              "widths": [c["widths"] for c in cs], "opacity": [c.get("opacity") for c in cs], "geom": None,
              "color": spec.get("color", "ink"), "closed": [False] * len(cs)}
        for xf in spec.get("_xf", []): apply_xf(it, xf)
        return it
    g = spec.get("gesture") or ({"g": "points", "points": spec["points"]} if "points" in spec else None)
    if g is None: raise BadOp("stroke needs a gesture or points", "e.g. {\"gesture\": {\"g\": \"line\", \"from\": [0,0], \"to\": [9,9]}}")
    fam = spec.get("family")
    if fam == "taper": g = dict({"pressure": "swell"}, **g); spec = dict({"taper": [0.15, 0.25]}, **spec)
    elif fam == "even": g = dict({"pressure": "even", "speed": "even"}, **g); spec = dict({"taper": [0, 0]}, **spec)
    elif fam is not None: raise BadOp(f"unknown stroke family '{fam}'", "taper | even")
    if g.get("g") == "hatch": g = dict(g, _w=float(wt or 1.0))
    curve = authored = None
    if g.get("g") == "path":
        authored, curve = GS.resolve_path(g.get("path", g.get("d")), spec.get("nodes"))
        if spec.get("_curve"): curve = spec["_curve"]   # set by a relate: this item's curve as the link left it
        g = dict(g, _curve=curve)
    elif spec.get("nodes"): raise BadOp("\"nodes\" edits need a path gesture", "use {\"g\": \"path\"}")
    strokes = GS.build(g, st, lambda r: region_of(st, r), lambda r: item_line(st, r), seed)
    if not strokes: st.problem("EMPTY_STROKE", iid, "gesture produced no strokes", "check the region/spacing", "WARN")
    sym = spec.get("symmetry") or next((n for n, r in st.rulers.items() if r.get("kind") == "symmetry"
                                         and L.name in r.get("layers", [])), None)
    if sym:
        ax = float(st.rulers[sym]["x"])
        strokes = strokes + [dict(s, points=[[2 * ax - x, y] for x, y in s["points"]]) for s in strokes]
    # post-correction (spline refit, sharp corners kept) and follow-through (pen keeps travelling as pressure drops)
    for s in strokes:
        if spec.get("post_correct"):
            pc = spec["post_correct"] if isinstance(spec["post_correct"], dict) else {"amount": float(spec["post_correct"])}
            n0 = len(s["points"]); P2 = brushes.post_correct(s["points"], pc.get("amount", 0.5), pc.get("sharp", 35))
            s["pressure"] = np.interp(np.linspace(0, 1, len(P2)), np.linspace(0, 1, n0), s["pressure"]).tolist()
            s["tilt"] = np.interp(np.linspace(0, 1, len(P2)), np.linspace(0, 1, n0), s["tilt"]).tolist(); s["points"] = P2.tolist()
        if spec.get("follow_through"):
            P2, pr2 = brushes.follow_through(s["points"], s["pressure"], spec["follow_through"])
            if len(P2) > len(s["points"]):
                s["tilt"] = list(s["tilt"]) + [s["tilt"][-1]] * (len(P2) - len(s["points"]))
                s["points"] = np.asarray(P2).tolist(); s["pressure"] = list(pr2)
    moved = []
    snap = spec.get("magnet", spec.get("snap_ends"))
    if snap:   # draw-time vector magnet: an existing END wins over a body point (corners close exactly)
        lines = _other_lines(st, spec.get("snap_layers", [L.name]), iid)
        for s in strokes:
            s["points"], mv = brushes.magnet(s["points"], lines, float(snap), overshoot=0.4)
            moved += mv
            for m in mv:   # an inker presses at a join: snapped ends are blunt, not tapered
                s["blunt_" + m["end"]] = True
    taper0 = tuple(spec.get("taper", (0.06, 0.16)))
    pieces, centres, widths = [], [], []
    for k, s in enumerate(strokes):
        if len(s["points"]) < 2: continue
        sp = []
        if s.get("stations") is not None:   # a width profile is exact: the stations are the widths, not a suggestion to the brush
            W = GS.station_widths(s["points"], s["stations"])
            if spec.get("outline"):
                o = spec["outline"]; sp += brushes.render_centreline({"points": s["points"], "widths": [w + 2 * o.get("width", 1.0) for w in W]}, st.color(o.get("color", "ink")))
            sp += [(gg, col, a * op) for gg, _, a in brushes.render_centreline({"points": s["points"], "widths": W}, col)]
            if spec.get("anti_overflow"):
                reg = overflow_region(st, spec["anti_overflow"], s["points"], max(W) / 2)
                if reg is not None: sp = [(gg.intersection(reg), c, o) for gg, c, o in sp]
            pieces += sp; centres.append(s["points"]); widths.append(W)
            continue
        taper = (0.0 if s.get("blunt_start") else taper0[0], 0.0 if s.get("blunt_end") else taper0[1])
        if s.get("blunt_start") or s.get("blunt_end"):
            pr = np.asarray(s["pressure"], float); n3 = max(2, len(pr) // 8)
            if s.get("blunt_start"): pr[:n3] = np.maximum(pr[:n3], 0.85)
            if s.get("blunt_end"): pr[-n3:] = np.maximum(pr[-n3:], 0.85)
            s["pressure"] = pr.tolist()
        if spec.get("outline"):   # a cased line: wider ink stroke behind (wire, piped edge) - same hand data
            o = spec["outline"]
            for gg, oo in pen.brush_stroke(s["points"], (wt or 2.0) + 2 * o.get("width", 1.0), "ink", (taper[0] * 0.5, taper[1] * 0.5),
                                           s["pressure"], seed + k, smooth=True):
                sp.append((gg, st.color(o.get("color", "ink")), oo))
        if brush in pen.LEGACY_BRUSHES:
            for gg, o in pen.brush_stroke(s["points"], wt, brush, taper, s["pressure"], seed + k, smooth=True):
                sp.append((gg, col, o * op))
            base = wt
        else:
            pre = brushes.load(brush)
            for gg, c, o in brushes.paint(pre, s["points"], s["pressure"], s.get("tilt"), seed + k, col, wt, speed=s.get("speed_mean")):
                sp.append((gg, st.pal.snap(c), o * op))
            base = wt or float(pre.get("size", 4.0))
        if spec.get("anti_overflow"):
            reg = overflow_region(st, spec["anti_overflow"], s["points"], (base or 2.0) / 2)
            if reg is not None: sp = [(gg.intersection(reg), c, o) for gg, c, o in sp]
        pieces += sp
        tp = pen.taper_profile(np.linspace(0, 1, len(s["points"])), taper, s["pressure"])
        centres.append(s["points"]); widths.append(np.round(base * tp, 3).tolist())
    if spec.get("clip") is not None:
        cg = region_of(st, spec["clip"]); pieces = [(gg.intersection(cg), c, o) for gg, c, o in pieces]
    it = {"id": iid, "kind": "stroke", "spec": spec, "pieces": pieces, "centre": centres, "widths": widths,
          "geom": None, "color": spec.get("color", "ink"), "closed": [bool(s.get("closed")) for s in strokes]}
    if curve is not None:
        it["curve"] = curve; it["curve_base"] = authored
        if g.get("width") is not None: it["curve_width"] = GS.stations(g["width"])
    for xf in spec.get("_xf", []): apply_xf(it, xf)
    st.op_info.update({"strokes": len(centres), "snapped_ends": moved,
                       "length": round(sum(s.get("length", 0) for s in strokes), 1)})
    return it


def gen_shape(st, spec, L, iid, kind="shape"):
    d = st.pen_drawing(); d._rng = lambda k: _seed(st, k)
    d.parts = shape_parts(st)
    shp = copy.deepcopy(spec["shape"]); curve = base = None
    if isinstance(shp, dict) and shp.get("type") == "path":
        base, curve = GS.resolve_path(shp, spec.get("nodes"))
        if spec.get("_curve"): curve = spec["_curve"]   # set by a relate: this item's curve as the link left it
        shp = GS.flat_shape(curve)
    else:
        if spec.get("nodes"): raise BadOp("\"nodes\" edits need a path shape", "use {\"type\": \"path\", ...}")
        shp = GS.flatten_shape(shp)
    try: g = pen.build_shape(shp, d.parts, _seed(st, iid) % 9973)
    except (KeyError, ValueError, TypeError) as e: raise BadOp(f"bad shape: {type(e).__name__}: {e}", "see `pen/cli.py schema` SHAPE")
    folds = shp.get("_info", {}).get("bends") if spec.get("folds") else None
    line = spec.get("line", "inner")
    d.part(iid, g, spec.get("fill"), spec.get("shade"), spec.get("hatch"), spec.get("stipple"), spec.get("texture"),
           line, "main", False, spec.get("opacity", 1.0), spec.get("light"), spec.get("lift", 0.0), spec.get("marks"),
           folds=folds, line_color=spec.get("line_color"))
    for p in d.problems: st.problem(p["code"], p.get("where", iid), p.get("detail", ""), p.get("fix", ""), "FAIL" if p["code"].startswith("PALETTE") else "WARN")
    pieces = d.layers[-1][1] if d.layers and d.layers[-1][0] == iid else []
    if spec.get("clip") is not None:
        cg = region_of(st, spec["clip"]) if not isinstance(spec["clip"], list) else unary_union([region_of(st, c) for c in spec["clip"]])
        pieces = [(gg.intersection(cg), c, o) for gg, c, o in pieces]
    it = {"id": iid, "kind": kind, "spec": spec, "pieces": list(pieces), "centre": None, "widths": None, "geom": g,
          "color": spec.get("fill")}
    if curve is not None: it["curve"] = curve; it["curve_base"] = base
    for xf in spec.get("_xf", []): apply_xf(it, xf)
    return it


def apply_xf(it, xf):
    ref = it["geom"] if it.get("geom") is not None else unary_union([p[0] for p in it["pieces"]] or [Point(0, 0)])
    org = tuple(xf["origin"]) if xf.get("origin") else (ref.centroid.x, ref.centroid.y)
    x2 = dict(xf, origin=org)
    it["pieces"] = [(xf_geom(g, x2), c, o) for g, c, o in it["pieces"]]
    if it.get("geom") is not None: it["geom"] = xf_geom(it["geom"], x2)
    if it.get("centre"): it["centre"] = [xf_points(c, x2, ref) for c in it["centre"]]
    for key in ("curve", "curve_base"):
        if it.get(key): it[key] = xf_curve(it[key], x2, (org.x, org.y) if hasattr(org, "x") else org)


def regen(st, L, it):
    if it["kind"] == "stroke": return gen_stroke(st, it["spec"], L, it["id"])
    if it["kind"] in ("shape",): return gen_shape(st, it["spec"], L, it["id"])
    if it["kind"] == "glow": return gen_glow(st, it["spec"], it["id"])
    if it["kind"] == "outline": return gen_outline(st, it["spec"], it["id"])
    raise BadOp(f"item '{it['id']}' ({it['kind']}) is generated by a colour op", f"use `update` instead of `edit`: `easel.py update DOC {it['id']} '{{\"opacity\": 0.4}}'` re-runs the pass that made it" if it["kind"] == "material" else "undo that op and redo it with new params")


def put_item(st, L, it):
    for i, x in enumerate(raw_items(L)):
        if x["id"] == it["id"]: list.__setitem__(L.items, i, it); L.touch(); return
    L.items.append(it); L.touch()


# ===================================================================== layers
def place(st, L, op):
    if op.get("above"): st.layers.insert(st.index(op["above"]) + 1, L)
    elif op.get("below"): st.layers.insert(st.index(op["below"]), L)
    elif "index" in op: st.layers.insert(int(op["index"]), L)
    else: st.layers.append(L)


def ensure_layer(st, name, kind, **kw):
    L = st.layer(name, required=False)
    if L is None:
        L = Layer(name, kind, **{k: v for k, v in kw.items() if k not in ("above", "below")})
        if L.frame is None and st.frame is not None and kw.get("frame", "unset") == "unset": L.frame = st.frame
        place(st, L, kw)
    return L


LAYER_PROPS = ("blend", "opacity", "visible", "clip", "lock_alpha", "parent", "frame", "export", "palette_locked", "draft")


def op_layer(st, op, oid=None):
    L = st.layer(op["name"], required=False)
    if L is None:
        kw = {k: op[k] for k in LAYER_PROPS if k in op}
        L = Layer(op["name"], op.get("kind", "vector"), **kw)
        if "frame" not in op and st.frame is not None: L.frame = st.frame
        place(st, L, op)
        if L.parent and st.layer(L.parent).kind != "group": raise BadOp(f"parent '{L.parent}' is not a group layer")
        st.op_info["created"] = L.name
    else:
        if op.get("kind") and op["kind"] != L.kind: raise BadOp(f"layer '{L.name}' already exists as {L.kind}", "use another name")
        for k in LAYER_PROPS:
            if k in op: setattr(L, k, op[k])
        if L.draft: L.export = False
        if op.get("above") or op.get("below"):
            st.layers.remove(L); place(st, L, op)
        L.touch(); st.op_info["updated"] = L.name
    st.active = L.name


def op_mask(st, op, oid=None):
    L = st.layer(op["layer"])
    if op.get("clear"): L.mask = None; L.touch(); return
    if "shape" in op: m = R.geom_mask(region_of(st, {"shape": op["shape"]}), st)
    elif "region" in op:
        import colour as C
        src, ids = op["region"]; m = R.geom_mask(unary_union([r["geom"] for r in C.pick(st, src, ids)]), st)
    elif "from_layer" in op: m = R.layer_buffer(st, st.layer(op["from_layer"]))[..., 3].copy()
    else: raise BadOp("mask needs shape, region or from_layer")
    if op.get("feather"):
        from scipy import ndimage as ndi
        m = ndi.gaussian_filter(m, op["feather"] * st.ppu)
    if op.get("invert"): m = 1 - m
    L.mask = m.astype(np.float32); L.touch()


# ===================================================================== dispatch
LOAD_ERRORS = {}   # optional handler module -> why it would not import; reported by every easel.py command
_registered = False
SCENE = None       # the scene module, when it imports; ops work without it
ANNOTATION_KEYS = ("entity", "role", "owner", "depends", "cause")   # semantic keys: never passed to a handler, never in the seed hash
_KEEP_ANNOTATIONS = ("link",)    # `link` uses entity/role/owner as its own fields
COMPOSITE_READERS = ("gradient_map", "anomaly", "thumb")   # read the whole picture through the render cache, which the layer trace cannot see
_PLUGIN_DOCS = []
_PLUGINS = {}


def _describe_import_error(e):
    if isinstance(e, SyntaxError):
        return f"{type(e).__name__} at {os.path.basename(e.filename or '?')}:{e.lineno}: {e.msg}"
    return f"{type(e).__name__}: {e}"


def load_plugins(folder, attr):
    """Extension point: every handlers/*.py exports HANDLERS = {op: fn(st, op, oid)} (optional OP_DOC text); every checks/*.py
    exports CHECKS = {name: fn(st, ctx) -> (problems, stats)}. Files starting with _ are skipped. Each file is loaded on its own
    under a private module name (benchmark/ has its own `checks` module), so a broken one costs only itself and is reported in
    LOAD_ERRORS as "folder/name". Returns [(key, module, table)], sorted by file name."""
    if (folder, attr) in _PLUGINS: return _PLUGINS[folder, attr]
    out = []; base = os.path.join(os.path.dirname(os.path.abspath(__file__)), folder)
    for f in sorted(os.listdir(base)) if os.path.isdir(base) else []:
        if not f.endswith(".py") or f.startswith("_"): continue
        key = f"{folder}/{f[:-3]}"; mname = f"easel_{folder}_{f[:-3]}"
        try:
            spec = importlib.util.spec_from_file_location(mname, os.path.join(base, f))
            m = importlib.util.module_from_spec(spec); sys.modules[mname] = m
            spec.loader.exec_module(m)
            table = getattr(m, attr)
            if not isinstance(table, dict): raise TypeError(f"{attr} is not a dict")
            out.append((key, m, table))
        except Exception as e:
            sys.modules.pop(mname, None); LOAD_ERRORS[key] = _describe_import_error(e)
    _PLUGINS[folder, attr] = out
    return out


def _register_fig():
    """pull the optional handler modules into HANDLERS. A module that will not import costs only its own ops; the rest of
    the op vocabulary keeps working and the error stays visible in LOAD_ERRORS."""
    global _registered
    _registered = True
    def install_fig(m):
        for k, v in m.HANDLERS_FIG.items(): HANDLERS.setdefault(k, v)
    def install_portrait(m): HANDLERS.setdefault("portrait", m.h_portrait)
    for mod, install in (("ops_fig", install_fig), ("portrait", install_portrait)):
        try: install(importlib.import_module(mod))
        except Exception as e: LOAD_ERRORS[mod] = _describe_import_error(e)   # includes SyntaxError from a half-saved file
    global SCENE
    try: SCENE = importlib.import_module("scene")
    except Exception as e: LOAD_ERRORS["scene"] = _describe_import_error(e)
    for key, m, table in load_plugins("handlers", "HANDLERS"):
        for k, fn in table.items():
            if k in HANDLERS: LOAD_ERRORS[key] = f"op '{k}' is already defined; the existing handler was kept"
            else: HANDLERS[k] = fn
        if getattr(m, "OP_DOC", None): _PLUGIN_DOCS.append(m.OP_DOC)
    scene_relate = HANDLERS.get("relate")
    def relate(st, op, oid):   # curve relations are between items; every other relation stays the scene's, between entities
        if op.get("rel") in CURVE_RELS: return h_curve_relate(st, op, oid)
        if scene_relate is None: raise BadOp("relate needs the scene module, which did not load", "see the LOAD_ERRORS in `easel.py doctor`")
        return scene_relate(st, op, oid)
    HANDLERS["relate"] = relate


def op_docs():
    """the op vocabulary text, with a line for any module that would not import"""
    if not _registered: _register_fig()
    text = OP_DOC
    for mod, attr in (("ops_fig", "OP_DOC_FIG"), ("portrait", "OP_DOC")):
        if mod in LOAD_ERRORS: text += f"\n# OPS FROM {mod} UNAVAILABLE: {LOAD_ERRORS[mod]}\n"
        else: text += getattr(importlib.import_module(mod), attr)
    text += "".join(_PLUGIN_DOCS)
    for key, err in LOAD_ERRORS.items():
        if key.startswith("handlers/"): text += f"\n# OPS FROM {key} UNAVAILABLE: {err}\n"
    return text


def apply(st, op, oid):
    if not isinstance(op, dict) or "op" not in op: raise BadOp("an op is a JSON object with an \"op\" key", "see `easel.py ops`")
    st.op_info = {}
    if not _registered: _register_fig()
    k = op["op"]; rid = oid
    root = core.TRACE is None   # sub-ops of a recipe belong to the root op's observation (and take its "overrides")
    if root: st._overrides = op.get("overrides") or {}
    elif isinstance(op.get("id"), str) and op["id"] in getattr(st, "_overrides", {}):
        op = merge(op, st._overrides[op["id"]])   # `update` of one item a recipe drew: the recipe re-runs with this sub-op changed
    anno = {a: op[a] for a in ANNOTATION_KEYS if a in op} if k not in _KEEP_ANNOTATIONS else {}
    body = {n: v for n, v in op.items() if n not in ANNOTATION_KEYS and n != "overrides"} if (anno or "overrides" in op) else op
    # randomness is keyed by the op's CONTENT (not its log position), so an amended history keeps its textures;
    # annotations are not content: annotating a drawing cannot change its seeds
    oid = "c" + format(zlib.crc32(json.dumps({n: v for n, v in body.items() if n != "label"}, sort_keys=True).encode()), "08x")
    fn = HANDLERS.get(k)
    if fn is None:
        if LOAD_ERRORS:   # do not call it unknown when the real cause is a module that failed to load
            why = "; ".join(f"{m}: {e}" for m, e in LOAD_ERRORS.items())
            raise BadOp(f"op '{k}' is unavailable: optional module(s) failed to import ({why})", "fix the module named above and rerun")
        raise BadOp(f"unknown op '{k}'", f"ops: {', '.join(sorted(HANDLERS))}")
    obs = depend.obs_begin(st) if root else None
    with untraced(): frame = SCENE.enter(st, rid, k, body.get("label"), anno) if SCENE else None
    ok = False
    was_in = getattr(st, "_in_recipe", False); st._in_recipe = not root
    try:
        with untraced():
            if SCENE: SCENE.guard(st, body, frame)
        if k in COMPOSITE_READERS and (k != "gradient_map" or body.get("source", "composite") == "composite"): trace_read("content:*")
        fn(st, body, oid)
        ok = True
    except BadOp: raise
    except (SyntaxError, ImportError) as e:   # a lazily imported module is broken: this op fails, clearly, and nothing else does
        raise BadOp(f"op '{k}' needs a module that will not import: {_describe_import_error(e)}", "fix that module and rerun")
    except (KeyError, TypeError, ValueError, IndexError) as e:
        raise BadOp(f"op '{k}': {type(e).__name__}: {e}", "check the op's fields (`easel.py ops`)")
    except OSError as e:     # a missing or unreadable input file is the op's error, named, not a crash
        raise core._file_error(e, {"id": rid, "op": op}, "") from e
    finally:
        with untraced():
            if SCENE: SCENE.leave(st, frame, ok, body)
        st._in_recipe = was_in
        if root: depend.obs_end(st, obs, rid, k, ok)


# ===================================================================== curve relations
CURVE_RELS = ("shares_boundary", "shares_node", "constraint")
CURVE_META = ("curve_base", "curve_links", "curve_constraints", "curve_width")


def _curve_item(st, iid, rel):
    if not isinstance(iid, str): raise BadOp(f"relate {rel}: a and b are item ids", '{"op": "relate", "a": "gown", "rel": "shares_boundary", "b": "skin", "params": {"auto": true}}')
    L, it = st.find_item(iid)
    if not it.get("curve"): raise BadOp(f"relate {rel}: item '{iid}' has no native curve", "draw it with {\"type\": \"path\"} or {\"g\": \"path\"}")
    return L, it


def _node_key(n):
    return (tuple(round(c, 9) for c in n["p"]), tuple(round(c, 9) for c in n["in"] or ()), tuple(round(c, 9) for c in n["out"] or ()), tuple(round(c, 9) for c in n.get("q") or ()), n.get("join"))


def changed_nodes(it):
    """node ids that no longer match the authored path (a node edit, a constraint, or an earlier link)"""
    base = {n["id"]: _node_key(n) for sp in it["curve_base"]["subpaths"] for n in sp["nodes"]}
    return {n["id"] for sp in it["curve"]["subpaths"] for n in sp["nodes"] if base.get(n["id"]) != _node_key(n)}


def regen_curve(st, L, it, cur):
    """the item redrawn on curve `cur`; _xf is dropped because `cur` already includes it"""
    spec = {k: v for k, v in it["spec"].items() if k != "_xf"}; spec["_curve"] = cur
    new = (gen_stroke if it["kind"] == "stroke" else gen_shape)(st, spec, L, it["id"])
    for k in CURVE_META:
        if k in it: new[k] = it[k]
    return new


def _guard_protected(st, iid):
    """a link must not move a protected item. Live: refused. On replay inside `update`: a FAIL problem, which makes the update refuse the edit."""
    for l in st.links.get(iid, []):
        on, by = SCENE.is_protected(st, l["entity"]) if SCENE else (False, None)
        if not on: continue
        msg = f"a curve link would move item '{iid}' of protected entity '{by}'"; fix = f"lift the protection first: {{\"op\": \"entity\", \"id\": \"{by}\", \"protected\": false}}"
        if not getattr(st, "replaying", False): raise BadOp(msg, fix)
        st.problem("PROTECTED_EDIT", iid, msg, fix, "FAIL"); return True
    return False


def _link_list(rel, a, b, pr, ia, ib):
    try:
        if rel == "shares_node":
            if "a_node" in pr: return [CV.link_nodes(a, pr["a_node"], b, pr["b_node"])]
        elif "a_nodes" in pr: return [CV.link_boundary(a, pr["a_nodes"], b, pr["b_nodes"])]
        found = CV.find_links({a: ia["curve_base"], b: ib["curve_base"]}, tol=float(pr.get("tol", 1e-3)))   # authored curves: an edit must not change what is linked
    except KeyError as e: raise BadOp(f"relate {rel}: params needs {e}", "see relate in `easel.py ops`")
    except CV.CurveError as e: raise BadOp(f"relate {rel}: {e}", "see relate in `easel.py ops`")
    if rel == "shares_node": found = [l for l in found if l["kind"] == "node"]
    if not found: raise BadOp(f"relate {rel}: '{a}' and '{b}' have no coincident authored nodes", "give explicit a_nodes/b_nodes, or draw the two curves through the same points")
    return found


def _sides(lk, a, b):
    ids = {lk["a"][0]: lk["a"][1], lk["b"][0]: lk["b"][1]}
    wrap = lambda v: v if isinstance(v, list) else [v]
    return wrap(ids[a]), wrap(ids[b])


def h_curve_relate(st, op, oid):
    rel = op["rel"]; a = op.get("a"); b = op.get("b", a); pr = op.get("params") or {}
    if op.get("remove"): raise BadOp(f"relate {rel}: a curve link is removed by undoing its op", "easel.py undo DOC OP")
    La, ia = _curve_item(st, a, rel)
    if rel == "constraint":
        cs = pr["constraints"] if "constraints" in pr else [pr]
        if not all(isinstance(c, dict) and c.get("kind") in ("tangent", "curvature", "g2") for c in cs):
            raise BadOp("relate constraint: params needs kind tangent|curvature|g2", '{"kind": "tangent", "node": "n2", "dir": [1, 0]}')
        cur = CV.apply_constraints(ia["curve"], cs)
        res = CV.check_constraints(cur, cs)
        for r in res:
            if not r["ok"]: st.problem("CURVE_CONSTRAINT", a, f"constraint {r['constraint']} is off by {r['error']:.4g}", "the node may have no handle on that side; give it one", "WARN")
        new = regen_curve(st, La, ia, cur) if cur != ia["curve"] else dict(ia)
        new["curve_constraints"] = list(ia.get("curve_constraints") or []) + cs
        put_item(st, La, new); st.op_info.update(item=a, constraints=len(cs), worst=round(max(r["error"] for r in res), 6))
        return
    if a == b: raise BadOp(f"relate {rel}: an item cannot share with itself", "name two items")
    Lb, ib = _curve_item(st, b, rel)
    links = _link_list(rel, a, b, pr, ia, ib)
    # the connected group of items: links already recorded by earlier relates, plus this one
    group = {a: (La, ia), b: (Lb, ib)}; all_links = list(links); work = [a, b]
    while work:
        for lk in group[work.pop()][1].get("curve_links") or ():
            if lk not in all_links: all_links.append(lk)
            for nm in (lk["a"][0], lk["b"][0]):
                if nm not in group: group[nm] = st.find_item(nm); work.append(nm)
    P = {n: g[1]["curve"] for n, g in group.items()}
    ta, tb = changed_nodes(ia), changed_nodes(ib); src = a; lost = []; hit_a = hit_b = False
    for lk in links:
        ids_a, ids_b = _sides(lk, a, b)
        hit_a = hit_a or any(i in ta for i in ids_a); hit_b = hit_b or any(i in tb for i in ids_b)
    if hit_b and not hit_a: src = b   # the edit was made on b's side of the line: carry it to a
    elif hit_b:   # both sides were edited: every point edit survives, a wins where the same node moved on both
        for lk in links:
            for x, y in zip(*_sides(lk, a, b)):
                if y not in tb: continue
                if x in ta: lost.append(y)
                else: P[a] = CV.set_point(P[a], x, CV.find_node(P[b], y)[2]["p"])
        if lost: st.problem("CURVE_LINK_CONFLICT", b, f"nodes {lost} of '{b}' were edited, but so were their partners on '{a}'; '{a}' wins", f"edit the shared line on '{a}' only", "WARN")
    try: P = _spread(P, all_links, src)
    except CV.CurveError as e: raise BadOp(f"relate {rel}: {e}", "the listed nodes must be consecutive on both paths")
    worst = max(g["gap"] for g in CV.link_gaps(P, all_links))
    if worst > 1e-6: st.problem("CURVE_LINK_GAP", f"{a}/{b}", f"the shared line separates by {worst:.4g} units after propagation", "report this: propagate should close it", "WARN")
    changed = []; made = {}
    for name, (L, it) in group.items():
        new = dict(it)
        if P[name] != it["curve"] and not _guard_protected(st, name):
            new = regen_curve(st, L, it, P[name]); changed.append(name)
        if name in (a, b): new["curve_links"] = list(it.get("curve_links") or []) + links
        made[name] = new
    trap = float(pr.get("trap", TRAP))
    if trap > 0:
        for lk in all_links:
            if lk["kind"] == "boundary" and (lk in links or changed): _trap_seam(st, group, made, P, lk, trap, changed if lk not in links else None)
    for name, (L, _) in group.items(): put_item(st, L, made[name])
    st.op_info.update(a=a, b=b, links=len(links), gap=round(worst, 6), moved=sorted(changed))


TRAP = 1.0    # estimated: drawing units of overlap under the upper shape. Two abutting antialiased fills leave a seam of whatever lies beneath (read on a close-up); 1 unit covers ppu 1 and up


def _zorder(st, name, group):
    L, it = group[name]
    return st.layers.index(L), next(i for i, x in enumerate(raw_items(L)) if x["id"] == name)


def _link_line(P, lk):
    name, ids = lk["a"]; cur = P[name]
    locs = [CV.find_node(cur, i) for i in ids]
    segs = [CV._span_seg(cur, locs[k][0], locs[k][1], locs[k + 1][1]) for k in range(len(ids) - 1)]
    return CV.flatten(CV.from_segments(segs))[0]["points"]


def _trap_seam(st, group, made, P, lk, w, only_if_changed):
    """the lower of two abutting fills reaches under the upper one along the shared line, so no seam shows. The strip is an extra piece of the lower item's
    fill; item["geom"] stays exact, so clips, queries and the exported curve are untouched"""
    x, y = lk["a"][0], lk["b"][0]
    if made[x]["kind"] != "shape" or made[y]["kind"] != "shape": return
    under, over = (x, y) if _zorder(st, x, group) < _zorder(st, y, group) else (y, x)
    if only_if_changed is not None and under not in only_if_changed: return
    u, o = made[under], made[over]
    if not u["spec"].get("fill") or u.get("geom") is None or o.get("geom") is None: return
    if u["spec"].get("opacity", 1) < 0.999 or o["spec"].get("opacity", 1) < 0.999: return   # a see-through upper shape would show the strip
    strip = LineString(_link_line(P, lk)).buffer(w, cap_style="flat").intersection(unary_union([u["geom"], o["geom"]]))
    if strip.is_empty or not u["pieces"]: return
    p0 = u["pieces"][0]
    u["pieces"] = [p0, (strip, p0[1], p0[2])] + list(u["pieces"][1:])


def _spread(P, links, src):
    """breadth first from src. curves.propagate visits each pair once, so it is called per link: two paths can share several separate stretches."""
    done, queue = {src}, [src]
    while queue:
        name = queue.pop(0)
        others = []
        for lk in links:
            for mine, other in ((lk["a"], lk["b"]), (lk["b"], lk["a"])):
                if mine[0] == name and other[0] not in done and other[0] not in others: others.append(other[0])
        for other in others:
            for lk in links:
                if {lk["a"][0], lk["b"][0]} == {name, other}: P = CV.propagate(P, [lk], name)
            done.add(other); queue.append(other)
    return P


def h_update(st, op, oid):
    raise BadOp("update is a transaction, not a replayable op", "send it with `easel.py op`, `easel.py update` or in a batch; it rewrites the op it targets")


def h_scheme(st, op, oid):
    import harmony as HM
    if "name" not in op or "base" not in op: raise BadOp("scheme needs name and base", '{"op": "scheme", "name": "moss", "base": "#51800e"}')
    cols, info = HM.build_scheme(op["name"], op["base"], op.get("type", "analogous"), op.get("light", "warm"), op.get("stops"),
                                 op.get("hue_step"), op.get("partner_sat"), op.get("loud", "main"), op.get("value"))
    h_palette(st, {"colors": cols}, oid)
    st.op_info["scheme"] = dict(info, ramps={k: [v[t] for t in ("deep3", "deep", "shadow", "base", "half_light", "light", "highlight")] for k, v in cols.items()})


def h_palette(st, op, oid):
    cols = dict(op.get("colors", {}))
    if op.get("from_bible"):
        p = safe_path(op["from_bible"])
        b = json.load(open(p)); pal = b.get("palette", [])
        for i, c in enumerate(pal):
            h = c["hex"] if isinstance(c, dict) else c
            cols.setdefault((c.get("name") if isinstance(c, dict) and c.get("name") else f"bible{i}"), h)
    old = {}
    for name, ramp in st.pal.c.items():
        for t, hx in ramp.items(): old.setdefault(hx, f"{name}.{t}" if t != "base" else name)
    st.palette = cols if op.get("replace") else dict(st.palette, **cols)
    st.palette.setdefault("ink", pen.DEFAULT_INK)
    st.lock = op.get("lock", st.lock); st.op_info["palette"] = list(st.palette)
    # palette edits propagate: every vector piece painted with an old palette tone takes the new tone (like a colour set)
    remap = {}
    for hx, ref in old.items():
        if ref.split(".")[0] in st.palette:
            new = st.pal.get(ref) if "." not in ref else st.pal.get(ref)
            if new != hx: remap[hx] = new
    n = 0
    for L in st.layers:
        for it in raw_items(L):
            if any(c in remap for _, c, _ in it["pieces"]):
                it["pieces"] = [(g, remap.get(c, c), o) for g, c, o in it["pieces"]]; n += 1
        L.touch()
    st.op_info["recoloured_items"] = n


def h_light(st, op, oid): st.light = tuple(pen.unit(op["dir"]))
def h_weights(st, op, oid): st.weights.update({k: float(v) for k, v in op.items() if k not in ("op", "label")})
def h_layer_delete(st, op, oid): st.layers.remove(st.layer(op["name"])); st.active = st.layers[-1].name if st.layers else None


def h_layer_move(st, op, oid):
    L = st.layer(op["name"]); st.layers.remove(L)
    if op.get("top"): st.layers.append(L)
    elif op.get("bottom"): st.layers.insert(0, L)
    else: place(st, L, op)


def h_anchor(st, op, oid):
    pts = op.get("points") or {op["name"]: op["at"]}
    for n, p in pts.items(): st.anchors[n] = GS.pt(p, st)


def h_ruler(st, op, oid):
    kind = op.get("kind", "perspective"); r = {"kind": kind}
    if kind == "perspective":
        vps = [GS.pt(p, st) for p in op["vps"]]
        if not 1 <= len(vps) <= 3: raise BadOp("perspective needs 1-3 vanishing points")
        r["vps"] = vps
        for i, v in enumerate(vps): st.anchors[f"{op['name']}.vp{i}"] = v
    elif kind == "symmetry": r["x"] = float(op["x"]); r["layers"] = op.get("layers", [])
    else: raise BadOp(f"unknown ruler kind '{kind}'", "perspective | symmetry")
    st.rulers[op["name"]] = r


def h_guide(st, op, oid):
    L = ensure_layer(st, op.get("layer", "guides"), "guide"); col = op.get("color")
    if col and col not in st.palette and not col.startswith("#"): raise BadOp(f"guide colour '{col}' not in palette")
    hexc = st.color(col) if col else "#3d8fd6"
    w = float(op.get("weight", 0.6)); pieces = []
    for i, s in enumerate(op.get("shapes", [])):
        g = pen.build_shape(copy.deepcopy(s), shape_parts(st), st.seed + i)
        for p in pen._polys(g):
            for ring in [p.exterior] + list(p.interiors): pieces.append((ring.buffer(w / 2), hexc, 0.85))
    for a, b in op.get("lines", []):
        pieces.append((LineString([GS.pt(a, st), GS.pt(b, st)]).buffer(w / 2), hexc, 0.85))
    for rn, r in st.rulers.items():
        if r["kind"] == "perspective" and op.get("show_rulers"):
            for v in r["vps"]:
                for ang in np.linspace(0, 360, 25)[:-1]:
                    e = (v[0] + math.cos(math.radians(ang)) * 2 * max(st.w, st.h), v[1] + math.sin(math.radians(ang)) * 2 * max(st.w, st.h))
                    pieces.append((LineString([v, e]).buffer(w * 0.3), hexc, 0.35))
    iid = st.new_item_id(op.get("id", "guide"))
    put_item(st, L, {"id": iid, "kind": "guide", "spec": op, "pieces": pieces, "centre": None, "geom": None})
    st.op_info["item"] = iid


def h_doll(st, op, oid):
    import doll
    L = ensure_layer(st, op.get("layer", "pose"), "guide")
    J, bones, hu = doll.pose(GS.pt(op["root"], st), float(op["height"]), op.get("heads", 6), op.get("angles"),
                             op.get("world", False), op.get("mirror", False), op.get("view", "front"))
    pieces = []
    for g, t in doll.guide_shapes(J, bones, hu):
        c = {"near": "#d9534f", "far": "#e8a09c", "joint": "#7a1f1b"}[t]
        pieces.append((g, c, 0.35 if t != "joint" else 0.9))
        if t != "joint": pieces.append((pen.ink_outline(g, 0.5, st.light), c, 0.9))
    name = op.get("name", "doll"); iid = st.new_item_id(f"doll_{name}")
    put_item(st, L, {"id": iid, "kind": "guide", "spec": op, "pieces": pieces, "centre": None, "geom": None})
    st.dolls[name] = J
    for j, p in J.items(): st.anchors[f"doll.{name}.{j}"] = p
    st.op_info.update({"item": iid, "joints": {k: [round(v[0], 1), round(v[1], 1)] for k, v in J.items()}, "head_unit": round(hu, 2)})


def h_reference(st, op, oid):
    from PIL import Image
    p = safe_path(op["path"])
    im = Image.open(p).convert("RGBA")
    x, y = op.get("at", [0, 0]); wu = float(op.get("width", st.w)); hu = wu * im.height / im.width
    im = im.resize((max(1, round(wu * st.ppu)), max(1, round(hu * st.ppu))), Image.LANCZOS)
    canvas = Image.new("RGBA", (st.W, st.H)); canvas.paste(im, (round(x * st.ppu), round(y * st.ppu)))
    L = ensure_layer(st, op.get("layer", "reference"), "reference", opacity=op.get("opacity", 0.5))
    L.px = R.to_premult(np.asarray(canvas, np.float32) / 255.0); L.opacity = op.get("opacity", L.opacity); L.touch()
    st.op_info["reference"] = p


def h_stroke(st, op, oid):
    L = vlayer(st, op.get("layer"))
    iid = op.get("id") or st.new_item_id(f"s_{oid[:6]}")
    spec = {k: v for k, v in op.items() if k not in ("op", "label", "layer", "id")}
    it = gen_stroke(st, spec, L, iid); put_item(st, L, it); st.op_info["item"] = iid


def h_shape(st, op, oid):
    L = vlayer(st, op.get("layer"))
    iid = op.get("id") or st.new_item_id(f"sh_{oid[:6]}")
    spec = {k: v for k, v in op.items() if k not in ("op", "label", "layer", "id")}
    it = gen_shape(st, spec, L, iid)
    if st.engine_level >= 2 and getattr(st, "_in_recipe", False) and (it.get("geom") is None or it["geom"].is_empty) and not it.get("pieces"):
        st.__dict__.setdefault("_empty_items", set()).add(iid); st.op_info["skipped_empty"] = iid; return      # a recipe's shade that clipped away to nothing is no item at all (speed.repeat_family crashed on these; tool_findings 2)
    put_item(st, L, it); st.op_info["item"] = iid


def h_edit(st, op, oid):
    L, it = st.find_item(op["target"])
    old = it["spec"]; it2 = dict(it, spec=merge(old, op.get("set", {})))
    new = regen(st, L, it2); put_item(st, L, new); st.op_info["item"] = new["id"]


def h_delete(st, op, oid):
    L, it = st.find_item(op["target"]); L.items.remove(it); L.touch()


def h_transform(st, op, oid):
    xf = {k: op[k] for k in ("translate", "rotate", "scale", "origin") if k in op}
    targets = [st.find_item(op["target"])] if op.get("target") else [(st.layer(op["layer"]), it) for it in st.layer(op["layer"]).items]
    if op.get("layer") and not op.get("origin") and not op.get("target"):
        allg = unary_union([p[0] for _, it in targets for p in it["pieces"]] or [Point(0, 0)])
        xf["origin"] = [allg.centroid.x, allg.centroid.y]
    for L, it in targets:
        if L.kind == "raster" or L.px is not None and not L.items:
            raise BadOp("transform works on vector items", "paint raster layers again instead")
        it["spec"].setdefault("_xf", []).append(xf) if it["kind"] in ("stroke", "shape") else None
        apply_xf(it, xf); L.touch()


def h_stabilize(st, op, oid):
    L, it = st.find_item(op["target"])
    if it["kind"] != "stroke": raise BadOp("stabilize works on strokes")
    sp = merge(it["spec"], {"gesture": {"stabilize": float(op.get("amount", 0.5))}})
    put_item(st, L, gen_stroke(st, sp, L, it["id"]))


def h_cleanup(st, op, oid):
    import brushes
    L = vlayer(st, op.get("layer"))
    strokes = []
    for it in L.items:
        if it["kind"] == "stroke" and it["centre"] and len(it["centre"]) == 1:
            strokes.append({"points": it["centre"][0], "widths": it["widths"][0], "id": it["id"]})
    out = brushes.cleanup(strokes, op.get("ops", []))
    keep = {s["id"]: s for s in out}; removed = []
    for it in list(L.items):
        if it["kind"] != "stroke" or it["id"] not in {s["id"] for s in strokes}: continue
        if it["id"] not in keep: L.items.remove(it); removed.append(it["id"]); continue
        s = keep[it["id"]]; g0 = it["spec"].get("gesture", {})
        pr = it["spec"].get("_pressure") or None
        new_g = {"g": "points", "points": s["points"], "smooth": False, "tremor": 0, "speed": "even",
                 "pressure": list(np.interp(np.linspace(0, 1, len(s["points"])), np.linspace(0, 1, len(it["widths"][0])),
                                            np.asarray(it["widths"][0]) / (max(it["widths"][0]) or 1)))}
        sp = dict(it["spec"], gesture=new_g); sp.pop("_xf", None)
        put_item(st, L, gen_stroke(st, sp, L, it["id"]))
    L.touch(); st.op_info.update({"strokes": len(strokes), "removed": removed})


def gen_glow(st, op, iid):
    c = GS.pt(op["at"], st); r = float(op["r"]); n = op.get("rings", 8); col = st.color(op["color"]); pieces = []
    cg = None
    if op.get("clip") is not None:
        cg = region_of(st, op["clip"]) if not isinstance(op["clip"], list) else unary_union([region_of(st, x) for x in op["clip"]])
    for i in range(n):   # nested rings, eased so the falloff has no visible steps
        kk = 1 - (i / n) ** 0.85
        e = pen.ellipse(c[0], c[1], r * kk, r * kk * op.get("squash", 0.98))
        pieces.append((e if cg is None else e.intersection(cg), col, op.get("opacity", 0.5) / n * 1.6))
    return {"id": iid, "kind": "glow", "spec": op, "pieces": pieces, "centre": None, "geom": None}


def h_glow(st, op, oid):
    L = vlayer(st, op.get("layer")); iid = op.get("id") or st.new_item_id("glow")
    spec = {k: v for k, v in op.items() if k not in ("op", "label", "layer", "id")}
    put_item(st, L, gen_glow(st, spec, iid)); st.op_info["item"] = iid


def h_paint(st, op, oid):
    import rbrush
    L = ensure_layer(st, op.get("layer") or st.active, "raster")
    if L.kind != "raster": raise BadOp(f"paint needs a raster layer ('{L.name}' is {L.kind})")
    seed = _seed(st, oid)
    strokes = GS.build(op["gesture"], st, lambda r: region_of(st, r), lambda r: item_line(st, r), seed)
    col = st.color(op.get("color", "ink")) if not (isinstance(op.get("brush"), str) and op.get("brush") in ("smudge", "eraser")) else "#000000"
    stats = []
    for i, s in enumerate(strokes):
        before = L.px.copy() if (op.get("anti_overflow") and L.px is not None) else None
        stats.append(rbrush.paint(st, L, s, op.get("brush", "round"), col, seed + i, op.get("size"), op.get("opacity")))
        if op.get("anti_overflow"):   # the dab may only change pixels of the region under the stroke's centre
            reg = overflow_region(st, op["anti_overflow"], s["points"], 0.5)
            if reg is not None:
                m = R.geom_mask(reg, st)[..., None]
                if before is None: before = np.zeros_like(L.px)
                L.px = (before + (L.px - before) * m).astype(np.float32); L.touch()
    st.op_info.update({"strokes": len(stats), "dabs": sum(s["dabs"] for s in stats)})


def h_bucket(st, op, oid):
    import colour as C
    L = ensure_layer(st, op.get("layer") or st.active, "raster")
    ink = C.ink_mask(st, op.get("lineart") or [x.name for x in st.layers if x.kind == "vector" and x.export])
    regs, rep, full = C.flats(st, ink, op.get("close_gap", 2.0), [list(op["at"]) + [op["color"]]], None, outside=True)
    hit = [r for r in regs if r.get("color")]
    if not hit: return
    m = R.geom_mask(hit[0]["geom"], st); c = np.asarray(pen._hex(st.color(op["color"])), np.float32)
    if L.px is None: L.px = np.zeros((st.H, st.W, 4), np.float32)
    L.px = R.blend_over(L.px, np.concatenate([c * m[..., None], m[..., None]], -1).astype(np.float32)); L.touch()
    st.op_info["area"] = hit[0]["area"]


def h_flats(st, op, oid):
    import colour as C
    lineart = op.get("lineart") or [x.name for x in st.layers if x.kind == "vector" and x.export and not x.draft]
    excl = [n for n in lineart if st.layer(n).kind in ("guide", "reference") or st.layer(n).draft]
    for n in excl:   # construction lines never make regions (CSP: draft layers are excluded from fill reference)
        st.problem("DRAFT_EXCLUDED", n, f"layer '{n}' is a draft/guide layer and was left out of the flats reference",
                   "drop it from lineart (or clear its draft flag if it really is line art)", "WARN")
    lineart = [n for n in lineart if n not in excl]
    if not lineart: raise BadOp("flats needs at least one line-art layer that is not draft/guide")
    gap = float(op.get("close_gap", 2.5))
    if op.get("boundary", "ink") == "centreline":
        lines = _other_lines(st, lineart, None)
        hw = op.get("half_width") or (st.weights.get("inner", 2.4) / 2)
        regs, rep = C.flats_vector(st, lines, gap, op.get("seeds", []), op.get("default"), float(op.get("min_region", 4.0)), hw)
    else:
        ink, alpha = C.ink_mask(st, lineart, op.get("frame", st.frame), with_alpha=True)
        regs, rep, full = C.flats(st, ink, gap, op.get("seeds", []), op.get("default"), float(op.get("min_region", 4.0)),
                                  op.get("outside", False), alpha, float(op.get("fill_narrow", 0.0)), op.get("grow", "darkest"))
    for enc in op.get("enclose", []):
        rep.setdefault("enclosed", []).extend(C.enclose(regs, [GS.pt(p, st) for p in enc["polygon"]], enc["color"]))
    name = op.get("layer", "flats")
    L = st.layer(name, required=False)
    if L is None:
        L = Layer(name, "fill"); L.frame = op.get("frame", st.frame)
        if op.get("below") or not op.get("above"): st.layers.insert(st.index(op.get("below", lineart[0])), L)
        else: st.layers.insert(st.index(op["above"]) + 1, L)
    L.items = []
    for r in regs:
        pieces = [(r["geom"], st.color(r["color"]), 1.0)] if r.get("color") else []
        L.items.append({"id": r["id"], "kind": "region", "name": r.get("name"), "spec": {"name": r.get("name")}, "pieces": pieces,
                        "geom": r["geom"], "color": r.get("color"), "centre": None, "area": r["area"], "centroid": r["centroid"],
                        "bbox": r["bbox"], "gap_closed": r["gap_closed"], "gap_at": r.get("gap_at"), "hole": r.get("hole", False),
                        "face": r.get("face")})
    L.meta = {"lineart": lineart, "report": rep}; L.touch()
    left = [r for r in regs if not r.get("color") and not r.get("hole")]
    for r in left:
        st.problem("FILL_LEFTOVER", f"{r['id']} at {r['centroid']}", f"region {r['id']} ({r['area']} sq units, bbox {r['bbox']}) has no colour",
                   f"add a seed [{r['centroid'][0]}, {r['centroid'][1]}, COLOUR] or a default colour", "FAIL", at=r["centroid"])
    for r in regs:
        if r["gap_closed"]:
            st.problem("LINE_GAP", f"{r['id']} near {r.get('gap_at', r['centroid'])}",
                       f"region {r['id']} only closes because of gap closing ({op.get('close_gap', 2.5)} units)",
                       "fine for flats; close the line there if the gap is visible at full size", "WARN", at=r.get("gap_at", r["centroid"]))
    st.op_info.update({"layer": L.name, **rep, "table": [{k: r.get(k) for k in ("id", "name", "color", "area", "centroid", "hole")} for r in regs]})
    st.active = L.name


def h_recolor(st, op, oid):
    if op.get("target"):
        L, it = st.find_item(op["target"]); col = st.color(op["color"])
        it["pieces"] = [(g, col, o) for g, c, o in it["pieces"]]; it["color"] = op["color"]; L.touch(); return
    import colour as C
    L = st.layer(op["layer"])
    for r in C.pick(st, L.name, [op["region"]]):
        r["color"] = op["color"]; r["pieces"] = [(r["geom"], st.color(op["color"]), 1.0)]
    L.touch()


def _clip_layer(st, op, default, src):
    """shading-type layer clipped to the fill layer: created right above the source (and above earlier clip layers)"""
    name = op.get("layer", default); L = st.layer(name, required=False)
    if L is None:
        L = Layer(name, op.get("layer_kind", "shading"), blend=op.get("blend", "normal"), opacity=op.get("opacity_layer", 1.0), clip=True)
        L.frame = st.layer(src).frame
        i = st.index(src) + 1
        while i < len(st.layers) and st.layers[i].clip: i += 1
        st.layers.insert(i, L)
    elif "blend" in op: L.blend = op["blend"]
    return L


def _add_pieces(st, L, iid, pieces, op, kind):
    iid = st.new_item_id(iid)
    put_item(st, L, {"id": iid, "kind": kind, "spec": op, "pieces": pieces, "centre": None, "geom": None})
    st.op_info.update({"item": iid, "pieces": len(pieces), "layer": L.name})


def gen_outline(st, op, iid):
    import colour as C
    sil = C.silhouette(st, op.get("source", ["flats"]), op.get("items"))
    w = st.weights[op["weight"]] if isinstance(op.get("weight", "outer"), str) else float(op["weight"])
    if st.engine_level >= 2:     # level 2: per-span outline, so a local change leaves the rest of the contour alone
        import ink as IN
        g, _ = IN.ink_outline_local(sil, w, st.light, op.get("lift", 0.0), _seed(st, iid) % 9973)
    else:
        g = pen.ink_outline(sil, w, st.light, op.get("lift", 0.0), _seed(st, iid) % 9973)
    st.op_info.update({"item": iid, "weight": w})
    return {"id": iid, "kind": "outline", "spec": op, "pieces": [(g, st.color(op.get("color", "ink")), 1.0)],
            "centre": [list(p.exterior.coords) for p in pen._polys(sil)], "widths": None, "geom": sil}


def h_outline(st, op, oid):
    L = vlayer(st, op.get("layer"), ("vector",))
    iid = st.new_item_id(op.get("id", "silhouette")) if not op.get("id") or not any(it["id"] == op["id"] for it in L.items) else op["id"]
    spec = {k: v for k, v in op.items() if k not in ("op", "label", "layer", "id")}
    put_item(st, L, gen_outline(st, spec, iid))


def h_shade(st, op, oid):
    import colour as C
    src = op.get("source", "flats"); mode = op.get("mode", "cel")
    if mode == "soft":
        L = _clip_layer(st, dict(op, layer_kind="raster", blend=op.get("blend", "normal")), "shade_soft", src)
        px = C.soft_shade(st, src, op.get("regions"), op.get("forms"), op.get("amount", 0.5), op.get("light"), op.get("color"), op.get("opacity", 1.0))
        L.px = px if L.px is None else R.blend_over(L.px, px); L.touch(); st.op_info["layer"] = L.name; return
    if mode not in ("cel", "two_tone"): raise BadOp(f"unknown shade mode '{mode}'", "cel | two_tone | soft")
    L = _clip_layer(st, op, "shade", src)
    light = op.get("light"); levels = op.get("levels"); rim = 0.0
    if op.get("preset"):
        pr = C.LIGHT_PRESETS.get(op["preset"])
        if pr is None: raise BadOp(f"unknown light preset '{op['preset']}'", f"one of {', '.join(C.LIGHT_PRESETS)}")
        if light is None:
            if pr.get("point") in ("above", "below"):
                regs = C.regions_of(st, src); b = unary_union([r["geom"] for r in regs]).bounds
                y = b[1] - (b[3] - b[1]) * 0.6 if pr["point"] == "above" else b[3] + (b[3] - b[1]) * 0.35
                light = {"type": "point", "pos": [(b[0] + b[2]) / 2, y]}
            else: light = pr["dir"]
        levels = levels or pr["levels"]; rim = pr.get("rim", 0.0)
    if isinstance(light, dict) and light.get("type") == "point":   # remembered for HORROR_LIGHT_SOURCE
        if not hasattr(st, "lights"): st.lights = []
        st.lights.append({"pos": list(light["pos"]), "op": "shade", "source": op.get("light_source")})
    if levels is not None and len(levels) > 4: raise BadOp("at most 4 cel levels", "e.g. \"levels\": [0.4, 0.22, 0.1, 0.04]")
    p = C.shade_pieces(st, src, mode, op.get("regions"), op.get("forms"), op.get("amount", 0.3), op.get("deep", 0.12),
                       light, op.get("color"), op.get("opacity", 1.0), levels, float(op.get("respect_lines", 0.0)), op.get("core", False))
    _add_pieces(st, L, op.get("id", "shade"), p, op, "shade")
    if rim > 0:
        _add_pieces(st, L, op.get("id", "shade") + "_rim", C.rim_pieces(st, src, op.get("regions"), op.get("forms"), rim, light), op, "rim")
    st.op_info.update({"levels": levels or ([op.get("amount", 0.3), op.get("deep", 0.12)] if mode == "two_tone" else [op.get("amount", 0.3)]),
                       "light": light if light is not None else list(st.light)})


def h_rim(st, op, oid):
    import colour as C
    src = op.get("source", "flats"); L = _clip_layer(st, op, "light", src)
    _add_pieces(st, L, op.get("id", "rim"), C.rim_pieces(st, src, op.get("regions"), op.get("forms"), op.get("width", 0.04),
                                                          op.get("light"), op.get("color"), op.get("opacity", 0.95),
                                                          op.get("silhouette_only", False)), op, "rim")


def h_highlight(st, op, oid):
    import colour as C
    src = op.get("source", "flats"); L = _clip_layer(st, op, "light", src)
    _add_pieces(st, L, op.get("id", "highlight"), C.highlight_pieces(st, src, op.get("regions"), op.get("forms"), op.get("kind", "spec"),
                op.get("size", 0.2), op.get("light"), op.get("color"), op.get("opacity", 1.0)), op, "highlight")


def h_ao(st, op, oid):
    import colour as C
    src = op.get("source", "flats"); L = _clip_layer(st, op, "shade", src)
    _add_pieces(st, L, op.get("id", "ao"), C.ao_pieces(st, src, op.get("pairs", []), op.get("fronts", []), op.get("radius", 4.0),
                                                        op.get("color", "ink"), op.get("strength", 1.0)), op, "ao")


def h_gradient_map(st, op, oid):
    import colour as C
    s = op.get("source", "composite")
    pm = R.composite(st, st.frame) if s == "composite" else R.layer_buffer(st, st.layer(s))
    L = ensure_layer(st, op.get("layer", "gradient_map"), "raster", blend=op.get("blend", "normal"), opacity=op.get("layer_opacity", 1.0))
    L.px = C.gradient_map(st, pm, op["ramp"], op.get("opacity", 1.0)); L.blend = op.get("blend", L.blend); L.touch()


def h_texture(st, op, oid):
    import colour as C
    kind = op.get("kind", "paper")
    clip = None
    if op.get("source"):
        clip = unary_union([r["geom"] for r in C.pick(st, op["source"], op.get("regions"))])
    if kind in ("paper", "canvas", "rough", "fibre"):
        if op.get("source"): L = _clip_layer(st, dict(op, layer_kind="raster", blend=op.get("blend", "multiply")), op.get("layer", "texture"), op["source"])
        else: L = ensure_layer(st, op.get("layer", "texture"), "raster", blend=op.get("blend", "multiply"))
        L.palette_locked = False
        px = C.texture_px(st, kind, op.get("strength", 0.3), op.get("scale", 1.0), clip, op.get("seed"))
        L.px = px if L.px is None else R.blend_over(L.px, px); L.blend = op.get("blend", L.blend)
        L.opacity = op.get("opacity", L.opacity); L.touch(); st.op_info["layer"] = L.name; return
    if kind not in ("wood", "stone", "speckle", "cloth"): raise BadOp(f"unknown texture '{kind}'", "paper canvas rough fibre | wood stone speckle cloth")
    if not op.get("source"): raise BadOp("vector textures need a source fill layer (+ regions)")
    L = _clip_layer(st, op, op.get("layer", "texture"), op["source"])
    d = st.pen_drawing(); d._rng = lambda k: _seed(st, k); pieces = []
    for r in C.pick(st, op["source"], op.get("regions")):
        tx = {k: v for k, v in op.items() if k not in ("op", "layer", "source", "regions", "label", "blend", "kind", "id")}
        tx["type"] = kind
        tonef = (lambda t, r=r: C.tone(st, r, t))
        pieces += d._texture(r["geom"], tx, tonef, _seed(st, oid + r["id"]))
    _add_pieces(st, L, op.get("id", kind), pieces, op, "texture")


def h_palette_snap(st, op, oid):
    import colour as C
    L = st.layer(op["layer"])
    if L.px is None: raise BadOp("palette_snap works on raster layers")
    L.px, n = C.snap_px(st, L.px); L.palette_locked = True; L.touch(); st.op_info["pixels"] = n


def h_timeline(st, op, oid):
    tl = {"frames": int(op.get("frames", 1)), "fps": float(op.get("fps", 12))}
    if op.get("xsheet"): tl["xsheet"] = op["xsheet"]
    st.timeline = tl


def h_frame(st, op, oid):
    st.frame = op.get("index")
    if st.frame is not None and st.timeline and not 0 <= st.frame < st.timeline["frames"]:
        raise BadOp(f"frame {st.frame} outside the timeline (0..{st.timeline['frames'] - 1})")


def h_cel(st, op, oid):
    src = st.layer(op["from"])
    if st.layer(op["to"], required=False): raise BadOp(f"layer '{op['to']}' exists", "pick a new cel name")
    L = copy.deepcopy(src); L.name = op["to"]; L.frame = op.get("frame"); L.touch()
    st.layers.insert(st.index(src.name) + 1, L)
    ren = {}
    for it in L.items:
        new = st.new_item_id(it["id"].split("@")[0] + f"@{L.frame}"); ren[it["id"]] = new; it["id"] = new
    if op.get("transform"):
        for it in L.items:
            if it["kind"] in ("stroke", "shape"): it["spec"].setdefault("_xf", []).append(op["transform"])
            apply_xf(it, op["transform"])
    for e in op.get("edits", []):
        tgt = ren.get(e["target"], e["target"])
        L2, it = st.find_item(tgt)
        if L2 is not L: raise BadOp(f"edit target {e['target']} is not in cel {L.name}")
        put_item(st, L, regen(st, L, dict(it, spec=merge(it["spec"], e.get("set", {})))))
    L.touch(); st.op_info.update({"layer": L.name, "items": [it["id"] for it in L.items]})


def h_note(st, op, oid): st.notes.append(op.get("text", ""))


def h_move_items(st, op, oid):
    dst = st.layer(op["to"]); moved = []
    for t in op["targets"]:
        L, it = st.find_item(t)
        if (L.kind in VECTOR_KINDS) != (dst.kind in VECTOR_KINDS): raise BadOp(f"cannot move {t} from {L.kind} to {dst.kind}")
        L.items.remove(it); dst.items.append(it); L.touch(); moved.append(t)
    dst.touch(); st.op_info["moved"] = moved


# ===================================================================== vector line editing (CSP control-point tools)
CL_KEEP = ("brush", "color", "weight", "opacity", "outline", "_xf_none")


def item_centrelines(it):
    if it["kind"] != "stroke" or not it.get("centre"):
        raise BadOp(f"item '{it['id']}' has no centreline", "line editing works on stroke items")
    ops_ = it.get("opacity") or [None] * len(it["centre"])
    return [{"id": f"{it['id']}#{k}", "points": [list(p) for p in c], "widths": list(it["widths"][k]),
             "opacity": (list(ops_[k]) if ops_[k] is not None else None)} for k, c in enumerate(it["centre"])]


def put_centrelines(st, L, it, cls):
    if not cls: L.items.remove(it); L.touch(); return None
    spec = {k: v for k, v in it["spec"].items() if k in CL_KEEP}
    spec["centreline"] = [{"points": c["points"], "widths": c["widths"], **({"opacity": c["opacity"]} if c.get("opacity") else {})} for c in cls]
    new = gen_stroke(st, spec, L, it["id"]); put_item(st, L, new); return new


def h_trim(st, op, oid):
    """erase up to intersection: {"layer", "overshoot": k} trims every dangling end that runs <= k past its last
    crossing; {"layer", "at": [x, y]} removes the touched segment between crossings. refer: other layers' lines count"""
    import brushes
    L = vlayer(st, op.get("layer"))
    items = [it for it in L.items if it["kind"] == "stroke" and it.get("centre")]
    cls = [c for it in items for c in item_centrelines(it)]
    refer = _other_lines(st, op.get("refer", []), None) if op.get("refer") else None
    out = brushes.trim(cls, op.get("overshoot"), GS.pt(op["at"], st) if op.get("at") is not None else None, refer)
    by = {}
    for c in out: by.setdefault(c["id"].split("#")[0], []).append(c)
    changed = []
    for it in items:
        old = item_centrelines(it); new = by.get(it["id"], [])
        if [c["points"] for c in old] != [c["points"] for c in new]:
            put_centrelines(st, L, it, new); changed.append(it["id"])
    st.op_info.update({"trimmed": changed})


def h_connect(st, op, oid):
    """connect vector lines: snap ends within dist; merge=true joins meeting strokes into ONE (longer line wins)"""
    import brushes
    L = vlayer(st, op.get("layer"))
    items = [it for it in L.items if it["kind"] == "stroke" and it.get("centre")]
    cls = [c for it in items for c in item_centrelines(it)]
    out = brushes.connect_ends(cls, float(op.get("dist", 2.0)), op.get("merge", False), op.get("max_turn", 50.0))
    by = {}
    for c in out:
        owner = c["id"].split("#")[0]
        if c.get("merged"):   # the merged stroke goes to the item of its longest member
            owner = max((m.split("#")[0] for m in c["merged"]), key=lambda i: sum(len(x["points"]) for x in cls if x["id"].startswith(i + "#")))
        by.setdefault(owner, []).append(c)
    merged = []
    for it in items:
        new = by.get(it["id"], [])
        if not new: merged.append(it["id"])
        put_centrelines(st, L, it, new)
    st.op_info.update({"merged_away": merged, "strokes": len(out)})


def _edit_cl(st, op, fn):
    L, it = st.find_item(op["target"]); cls = item_centrelines(it)
    put_centrelines(st, L, it, [fn(c) for c in cls]); st.op_info["item"] = it["id"]


def h_pinch(st, op, oid):
    import brushes
    grab, to = GS.pt(op["grab"], st), GS.pt(op["to"], st)
    L, it = st.find_item(op["target"]); cls = item_centrelines(it)
    i = min(range(len(cls)), key=lambda k: LineString(cls[k]["points"]).distance(Point(grab)))
    cls[i] = brushes.pinch(cls[i], grab=grab, to=to, level=op.get("level", 0.3), fix=op.get("fix", "both"))
    put_centrelines(st, L, it, cls); st.op_info["item"] = it["id"]


def h_rewidth(st, op, oid):
    import brushes
    if op.get("profile"):   # absolute width profile [[u, width], ...] = the AI version of retracing with pressure
        pr = np.asarray(sorted(op["profile"]), float)
        def f(c):
            u, _ = brushes._arc(c["points"]); return dict(c, widths=np.interp(u, pr[:, 0], pr[:, 1]).tolist())
        return _edit_cl(st, op, f)
    _edit_cl(st, op, lambda c: brushes.line_width(c, op.get("mode", "scale"), float(op.get("amount", 1.2)), op.get("core", 0.3), op.get("span")))


def h_fade(st, op, oid):
    import brushes
    _edit_cl(st, op, lambda c: brushes.set_opacity(c, op["profile"]))


HANDLERS = {"palette": h_palette, "scheme": h_scheme, "light": h_light, "weights": h_weights, "layer": op_layer, "layer_delete": h_layer_delete,
            "layer_move": h_layer_move, "mask": op_mask, "anchor": h_anchor, "anchors": h_anchor, "ruler": h_ruler,
            "guide": h_guide, "doll": h_doll, "reference": h_reference, "stroke": h_stroke, "shape": h_shape, "edit": h_edit,
            "delete": h_delete, "transform": h_transform, "stabilize": h_stabilize, "cleanup": h_cleanup, "glow": h_glow,
            "paint": h_paint, "bucket": h_bucket, "flats": h_flats, "recolor": h_recolor, "outline": h_outline,
            "shade": h_shade, "rim": h_rim, "highlight": h_highlight, "ao": h_ao, "gradient_map": h_gradient_map,
            "texture": h_texture, "palette_snap": h_palette_snap, "timeline": h_timeline, "frame": h_frame, "cel": h_cel,
            "note": h_note, "move_items": h_move_items, "trim": h_trim, "connect": h_connect, "pinch": h_pinch,
            "rewidth": h_rewidth, "fade": h_fade, "update": h_update}
