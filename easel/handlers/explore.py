"""composition thumbnails (Phase 26): thumb_figure draws a posed figure as a few editable masses; comp_plan records a staging in the document.

A thumbnail figure is ordinary `shape` items (each one editable, recolourable and readable by `explain`) built from the joints of a
`figure` op, so `easel.py update DOC FIGURE_OP '{"root": [...]}'` moves the masses with it through the dependency graph. See explore.py."""
import numpy as np
from shapely import affinity
from shapely.geometry import Polygon, LineString, box as _box
from shapely.ops import unary_union
from core import BadOp, pen

OP_DOC = r"""
COMPOSITION THUMBNAILS (explore.py generates these; every mark is an ordinary shape item)
 thumb_figure  {"figure": NAME, "layer": VECTOR_LAYER, "prefix": "el.vesna", "tone": "t_subj", "shade": "t_shade", "look": -1..1, "light": [dx, dy] (toward the light) | null, "rim": TONE | null, "rim_width": 0.12,
                "spirit": false (no legs: the body thins and fades downward), "hair": {"kind": "long|ponytail|short|none", "wind": -1..1, "tone": T}, "weapon": {"kind": "staff", "tone": T, "length": hu},
                "pendant": {"tone": T}, "sash": {"tone": T}, "shawl": {"tone": T}, "face": {"eyes": T, "mouth": T, "expression": "calm|wistful|determined|empty"}, "head_scale": 1.0}
                -> items PREFIX.body, .head, .shade, .rim, .hair, .eyes, .mouth, .pendant, .weapon, .sash, .shawl
 comp_plan     {"staging": {...}, "layer": "comp_guides", "horizon": 0.59, "eye": [x, y]}  records the chosen staging in the document (st.comp_plan) and draws thirds, horizon and eye-point guides (never exported)
"""

BONES_FAR = (("sh_f", "el_f", 0.34, 0.25), ("el_f", "wr_f", 0.25, 0.16), ("hip_f", "kn_f", 0.5, 0.33), ("kn_f", "an_f", 0.33, 0.2))   # limb widths in head units, estimated for thumbnail masses
BONES_NEAR = (("hip_n", "kn_n", 0.54, 0.35), ("kn_n", "an_n", 0.35, 0.2), ("sh_n", "el_n", 0.36, 0.26), ("el_n", "wr_n", 0.26, 0.17))


def _tube(a, b, wa, wb):
    return pen.tube([tuple(a), tuple(b)], [wa, wb], round=0.4)[0]


def _shape_of(g):
    """a shapely area as a pen SHAPE (poly, or a union of polys), holes kept through a difference"""
    def one(p):
        out = {"type": "poly", "points": [[round(float(x), 2), round(float(y), 2)] for x, y in list(p.exterior.coords)[:-1]]}
        if p.interiors:
            out = {"type": "difference", "of": [out] + [{"type": "poly", "points": [[round(float(x), 2), round(float(y), 2)] for x, y in list(i.coords)[:-1]]} for i in p.interiors]}
        return out
    ps = [p for p in (g.geoms if hasattr(g, "geoms") else [g]) if p.geom_type == "Polygon" and p.area > 0.5]
    if not ps: return None
    return one(ps[0]) if len(ps) == 1 else {"type": "union", "of": [one(p) for p in ps]}


def h_thumb_figure(st, op, oid):
    import ops as OPS, figure as FG
    figs = getattr(st, "figures", {})
    name = op["figure"]
    if name not in figs: raise BadOp(f"thumb_figure: no figure '{name}'", 'draw it first: {"op": "figure", "name": ..., "rig": {...}}')
    F = figs[name]; J = {k: np.asarray(v[:2], float) for k, v in F["joints"].items()}; meta = F["meta"]; hu = float(meta["hu"])
    L = OPS.vlayer(st, op.get("layer")); pfx = op.get("prefix", f"el.{name}")
    tone, shade = op.get("tone", "t_subj"), op.get("shade", op.get("tone", "t_subj")); look = float(op.get("look", 0.0))
    spirit = bool(op.get("spirit")); head_k = float(op.get("head_scale", 1.0)); parts = []
    made = []; backmass = None

    def emit(part, g, col, opacity=1.0):
        s = _shape_of(g)
        if s is None: return
        iid = f"{pfx}.{part}"
        OPS.put_item(st, L, OPS.gen_shape(st, {"shape": s, "fill": col, "opacity": opacity, "line": None}, L, iid)); made.append(iid)

    bd = FG.BUILDS[meta["build"]]
    torso = FG.torso_polygon(J, meta, bd)
    neck = _tube(J["neck"], J["chin"], 0.34 * hu, 0.3 * hu)
    bones = BONES_FAR[:2] + BONES_NEAR[2:] if spirit else BONES_FAR + BONES_NEAR
    limbs = [_tube(J[a], J[b], wa * hu, wb * hu) for a, b, wa, wb in bones]
    hands = [_tube(J[f"wr_{s_}"], J[f"hd_{s_}"], 0.18 * hu, 0.2 * hu) for s_ in "nf" if f"hd_{s_}" in J]   # a stub from the wrist: a separate blob floats free when the arm foreshortens
    feet = [] if spirit else [_tube(J[f"heel_{s}"], J[f"ball_{s}"], 0.22 * hu, 0.16 * hu) for s in "nf" if f"ball_{s}" in J]
    body = unary_union([torso, neck] + limbs + hands + feet).buffer(0)
    if spirit: body = body.buffer(0.24 * hu).buffer(-0.24 * hu)      # one closed form: the arms melt into the body and no anatomy shows (brief: a form that dissolves, shoulders still legible)
    hc = J["head_c"]; ax = J["crown"] - J["chin"]; ang = float(np.degrees(np.arctan2(ax[1], ax[0]))) + 90
    head = affinity.rotate(pen.ellipse(float(hc[0]), float(hc[1]), 0.39 * hu * head_k, 0.5 * hu * head_k), ang, origin=(float(hc[0]), float(hc[1])))
    hair_spec = op.get("hair") or {}
    wind = float(hair_spec.get("wind", 0.0)); kind = hair_spec.get("kind", "none")
    up = ax / (np.hypot(*ax) or 1)
    side = np.array([-up[1], up[0]])     # the head's own sideways axis
    if kind in ("long", "ponytail"):     # the mass behind the head; it runs where the wind takes it, so its shape belongs to the composition
        base = hc + up * 0.18 * hu - side * look * 0.22 * hu
        tip = base + np.array([wind * (4.2 if kind == "ponytail" else 2.0) * hu, (1.2 if kind == "ponytail" else 2.6) * hu - abs(wind) * 0.9 * hu])
        mid = (base + tip) / 2 + np.array([wind * 0.4, -0.5 * abs(wind)]) * hu
        w0 = (0.42 if kind == "ponytail" else 0.8) * hu
        pts = [base, mid, tip]
        back = pen.tube([tuple(p) for p in pts], [w0, w0 * 0.72, 0.1 * hu], round=0.5)[0]
        cap = pen.ellipse(float(hc[0]), float(hc[1] - 0.12 * hu), 0.5 * hu * head_k, 0.5 * hu * head_k)
        backmass = unary_union([back, cap]).buffer(0); emit("hair", backmass, hair_spec.get("tone", tone))
    elif kind == "short":
        emit("hair", pen.ellipse(float(hc[0]), float(hc[1] - 0.14 * hu), 0.46 * hu * head_k, 0.42 * hu * head_k), hair_spec.get("tone", tone))
    if spirit:     # the lower body thins and fades: the pieces are not outlined (brief: no closed outline, a form that dissolves)
        pelvis = J["pelvis"]; low = np.array([pelvis[0] + float(op.get("drift", 0.0)) * hu, max(J["an_n"][1], J["an_f"][1]) if "an_n" in J else pelvis[1] + 4 * hu])
        tail = pen.tube([tuple(pelvis), tuple(low)], [1.25 * hu, 0.08 * hu], round=0.2)[0]
        y0, y1 = float(pelvis[1]), float(low[1]); n = 5
        for i in range(n):     # bands that meet edge to edge, so nothing doubles up where they join
            a0, a1 = y0 + (y1 - y0) * i / n, y0 + (y1 - y0) * (i + 1) / n
            emit(f"tail{i}", tail.intersection(_box(-1e5, a0, 1e5, a1)), tone, 1.0 - 0.8 * i / (n - 1))
    emit("body", body, tone)
    if op.get("light") and not spirit:     # a spirit carries its own light: no cast form shadow
        d = np.asarray(op["light"], float); d = d / (np.hypot(*d) or 1)
        lit = affinity.translate(body, float(d[0] * 0.42 * hu), float(d[1] * 0.42 * hu))
        emit("shade", body.difference(lit).buffer(-0.02 * hu), shade, 0.9)
    emit("head", head, tone)
    if op.get("light") and not spirit and d[1] > -0.95:   # a light straight overhead (or behind) would mask the face with a lower-half shadow
        emit("head_shade", head.difference(affinity.translate(head, float(d[0] * 0.3 * hu), float(d[1] * 0.3 * hu))), shade, 0.9)
    if op.get("rim"):
        d = np.asarray(op.get("light") or [0, -1], float); d = d / (np.hypot(*d) or 1); wrim = float(op.get("rim_width", 0.12)) * hu
        whole = unary_union([body, head] + ([backmass] if backmass is not None else []))
        emit("rim", whole.difference(affinity.translate(whole, float(-d[0] * wrim), float(-d[1] * wrim))), op["rim"])
    if kind == "short" or kind in ("long", "ponytail"):   # the hair sits over the top of the head, leaving the face
        fringe = head.difference(affinity.translate(head, float(-up[0] * 0.42 * hu), float(-up[1] * 0.42 * hu))).intersection(head)
        emit("fringe", fringe, hair_spec.get("tone", tone))
    if op.get("shawl"):
        sh = J["sh_f"] if look >= 0 else J["sh_n"]; el = J["el_f"] if look >= 0 else J["el_n"]; end = el + np.array([-look * 0.9, 2.2]) * hu
        emit("shawl", pen.tube([tuple(sh), tuple(el), tuple(end)], [0.42 * hu, 0.5 * hu, 0.2 * hu], round=0.4)[0], op["shawl"]["tone"])
    if op.get("sash"):
        p = J["waist"] + (J["pelvis"] - J["waist"]) * 0.5; end = p + np.array([-look * 1.0 - 0.5 * wind, 1.9]) * hu
        emit("sash", pen.tube([tuple(p), tuple((p + end) / 2 + np.array([0.2 * hu, 0])), tuple(end)], [0.3 * hu, 0.24 * hu, 0.08 * hu], round=0.4)[0], op["sash"]["tone"])
    if op.get("pendant"):
        c = J["neck"] + (J["waist"] - J["neck"]) * 0.34; t = op["pendant"]["tone"]
        chain = unary_union([LineString([tuple(J["sh_n"] * 0.7 + J["neck"] * 0.3), tuple(c)]).buffer(0.018 * hu), LineString([tuple(J["sh_f"] * 0.7 + J["neck"] * 0.3), tuple(c)]).buffer(0.018 * hu)])
        emit("chain", chain, t)
        emit("pendant", pen.ellipse(float(c[0]), float(c[1] + 0.04 * hu), 0.05 * hu, 0.08 * hu), t)
    if op.get("weapon", {}).get("kind") == "staff":
        w = op["weapon"]; a, b = J["wr_n"], J["wr_f"]; v = b - a; n = np.hypot(*v)
        v = (v / n) if n > 0.5 * hu else np.array([0.74, -0.67])
        c = (a + b) / 2; hl = float(w.get("length", 8.0)) * hu / 2
        emit("weapon", _tube(c - v * hl, c + v * hl, 0.17 * hu, 0.17 * hu), w.get("tone", tone))
    if op.get("face"):
        fc = op["face"]; down = float(fc.get("down", 0.0)); ec = hc + up * (0.02 - 0.2 * down) * hu + side * look * 0.16 * hu
        gap = 0.36 * hu * (1 - 0.35 * abs(look)); expr = fc.get("expression", "calm")
        if fc.get("eyes"):
            ry = {"empty": 0.12, "wistful": 0.04, "determined": 0.04}.get(expr, 0.05) * hu; rx = 0.09 * hu if expr == "empty" else 0.06 * hu
            eyes = [pen.ellipse(float(p[0]), float(p[1]), rx, ry) for p in (ec + side * gap / 2, ec - side * gap / 2)]
            emit("eyes", unary_union(eyes), fc["eyes"])
        if fc.get("mouth"):
            m = hc - up * (0.27 + 0.16 * down) * hu + side * look * 0.14 * hu
            r = (0.05, 0.1) if expr == "empty" else (0.09, 0.022)
            emit("mouth", pen.ellipse(float(m[0]), float(m[1]), r[0] * hu, r[1] * hu), fc["mouth"])
    st.op_info.update({"items": made, "hu": round(hu, 2)})


def h_comp_plan(st, op, oid):
    import ops as OPS
    from core import Layer
    st.comp_plan = {k: v for k, v in op.items() if k not in ("op", "label")}
    name = op.get("layer", "comp_guides")
    L = st.layer(name, required=False)
    if L is None:
        L = Layer(name, "guide"); L.frame = None; st.layers.append(L)
    pieces = []
    for f in (1 / 3, 2 / 3):
        pieces.append((LineString([(st.w * f, 0), (st.w * f, st.h)]).buffer(0.4), "#d9534f", 0.6))
        pieces.append((LineString([(0, st.h * f), (st.w, st.h * f)]).buffer(0.4), "#d9534f", 0.6))
    if op.get("horizon") is not None:
        y = float(op["horizon"]) * st.h; pieces.append((LineString([(0, y), (st.w, y)]).buffer(0.6), "#3d8fd6", 0.8))
    if op.get("eye"):
        x, y = op["eye"]; pieces.append((pen.ellipse(float(x) * st.w, float(y) * st.h, 6, 6), "#2a9d55", 0.9))
    OPS.put_item(st, L, {"id": "comp_plan", "kind": "guide", "spec": {k: v for k, v in op.items() if k != "op"}, "pieces": pieces, "centre": None, "geom": None})
    st.op_info["staging"] = (op.get("staging") or {}).get("id")


HANDLERS = {"thumb_figure": h_thumb_figure, "comp_plan": h_comp_plan}
