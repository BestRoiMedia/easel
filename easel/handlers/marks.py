"""expressive marks and rough-to-clean inking as ops (phase 27). The engine lives in gestures.py (marks), ink.py (local contours) and cleanup.py."""
import numpy as np
from core import BadOp, raw_items
import gestures as GS

OP_DOC = r"""
MARKS (hand-like line intent in drawing units; knots hold width/opacity/tilt/rotation; a knot edit changes only that part of the line)
 mark          {"id": "m1", "layer": "ink", "knots": [{"id": "k0", "p": [x, y], "w": 1.0, "o": 1.0, "t": 0.5, "r": 0, "corner": false, "in": [dx, dy], "out": [dx, dy]}, ...] | "points": [[x, y], ...],
                "family": "broad|structural|tentative|accent|contour", "weight": units, "start"/"end": "taper|blunt|fade|broken|none", "taper": [len0, len1], "accel": 0..1, "decel": 0..1, "overshoot": u | [u0, u1], "follow": {"len": u, "turn": deg},
                "tilt": 0..1, "rotation": deg, "nib": 0..1, "opacity": 0..1, "irregular": 0..1, "bow": fraction, "speed_thin": 0.22, "peak": 0..1, "seed": int, "color": "ink", "stabilize": 0..1}
 mark_family   {"id": "mf", "layer": "ink", "family": "structural", "seed": 3, "spread": 1.0, "strokes": [{"points": [...]}, ...], "color": "ink"}   one item per stroke; weight, taper, end mix and peak vary by a low-discrepancy run, never repeating
 mark_fix      {"target": "m1", "knots": {"k3": {"dp": [1, -2], "w": 1.3}}} | {"target": "m1", "span": [0.4, 0.6], "points": [[x, y], ...]} | {"target": "m1", "span": [0.4, 0.6], "smooth": 0.6}   local correction; every span it does not touch keeps its geometry byte for byte
 ink_clean     {"id": "clean", "rough": LAYER | [LAYER | ITEM, ...], "layer": "ink", "H": figure_height, "light": [x, y], "forms": [{"id", "poly"|ITEM, "z", "material"}], "focal": [x, y], "radius": u, "join": u, "weight": u, "materials": {FORM: MATERIAL},
                "depths": {FORM|LINE: 0..1}, "colors": {CLASS|FORM|MATERIAL|"*": COLOR}, "omissions": true, "hide_rough": true, "output_scale": 0.5}   rough strokes -> clean editable marks, one item per line (spec.clean: class, why, rough strokes, weight factors); rough items may carry "hint": "silhouette|overlap|structural|fold|decorative", "rough_role": "guide", "over": true, "material": "metal"
 ink_contour   {"id": "c", "source": ITEM | [ITEM, ...] | {"layer": NAME}, "layer": "ink", "weight": "outer"|u, "light": [x, y], "swell": 0.14, "color": "ink"}   a closed variable-width outline built per span: a change at one node regenerates only its spans
"""


def _lay(st, op):
    import ops as OPS
    return OPS.vlayer(st, op.get("layer"), ("vector",))


def _gen(st, L, iid, m, color, extra=None):
    """one mark item; spec["mark"] is its editable form"""
    import ops as OPS
    sm = GS.synth_mark(m, OPS._seed(st, iid) % 100000)
    cls = GS.mark_centrelines(sm)
    if not cls: raise BadOp(f"mark '{iid}' has no visible run", "lengthen it or relax the broken end")
    sp = {"centreline": cls, "color": color, "mark": m, "mark_report": {"length": sm["length"], "knots": sm["knots"]}, **(extra or {})}
    return OPS.gen_stroke(st, sp, L, iid)


def _mark_of(op):
    keys = ("knots", "points", "family", "weight", "start", "end", "taper", "accel", "decel", "accel_len", "decel_len", "overshoot", "follow", "tilt", "rotation", "nib", "opacity", "irregular", "bow", "bow_scale", "speed_thin", "seed", "step")
    m = {k: op[k] for k in keys if k in op}
    if op.get("peak") is not None: m = GS.apply_peak(m, float(op["peak"]))
    if op.get("stabilize"):
        res = GS.mark_resolve(m); P = np.array([k["p"] for k in res["knots"]], float)
        if len(P) >= 5:
            Q = GS.stabilize_gesture(P, float(op["stabilize"]))
            for k, q in zip(res["knots"], Q): k["p"] = np.round(q, 3).tolist()
            m = res
    return m


def h_mark(st, op, oid):
    import ops as OPS
    L = _lay(st, op); iid = op.get("id") or st.new_item_id(f"m_{oid[:6]}")
    extra = {a: op[a] for a in ("hint", "rough_role", "over", "material", "keep") if a in op}
    it = _gen(st, L, iid, _mark_of(op), op.get("color", "ink"), extra); OPS.put_item(st, L, it)
    st.op_info.update({"item": iid, "length": it["spec"]["mark_report"]["length"], "runs": len(it["spec"]["centreline"])})


def h_mark_family(st, op, oid):
    import ops as OPS
    L = _lay(st, op); ms = GS.family_marks(op["strokes"], op.get("family", "structural"), int(op.get("seed", 0)), float(op.get("spread", 1.0))); made = []
    base = op.get("id", f"mf_{oid[:6]}")
    for i, m in enumerate(ms):
        iid = st.new_item_id(f"{base}_{i}"); OPS.put_item(st, L, _gen(st, L, iid, m, m.pop("color", op.get("color", "ink")))); made.append(iid)
    st.op_info.update({"items": len(made), "first": made[0] if made else None})


def h_mark_fix(st, op, oid):
    import ops as OPS
    L, it = st.find_item(op["target"])
    m = it["spec"].get("mark")
    if m is None: raise BadOp(f"item '{op['target']}' is not a mark", "mark_fix edits items drawn by mark, mark_family or ink_clean; use trim/pinch/edges on other strokes")
    new, changed = GS.correct_mark(m, knots=op.get("knots"), span=op.get("span"), points=op.get("points"))
    if op.get("smooth") and op.get("span"):   # local smoothing: only the knots inside the span move
        res = GS.mark_resolve(new); a, b = GS.span_range(res, *op["span"]); K = res["knots"]
        if b - a >= 2:
            P = np.array([k["p"] for k in K[a - 1 if a else a:b + 2]], float); Q = GS.stabilize_gesture(P, float(op["smooth"]))
            for k, q in zip(K[a - 1 if a else a:b + 2], Q): k["p"] = np.round(q, 3).tolist()
        new = res; changed = sorted(set(changed) | set(range(max(0, a - 2), min(len(K) - 1, b + 2))))
    keep = {k: v for k, v in it["spec"].items() if k not in ("centreline", "mark", "mark_report")}
    OPS.put_item(st, L, _gen(st, L, it["id"], new, it["spec"].get("color", "ink"), keep))
    st.op_info.update({"item": it["id"], "spans_changed": changed})


def _rough_from(st, src):
    names = [src] if isinstance(src, str) else list(src); out = []
    layer_names = {L.name for L in st.layers}
    for n in names:
        items = list(raw_items(st.layer(n))) if n in layer_names else [st.find_item(n)[1]]
        for it in items:
            if it["kind"] != "stroke" or not it.get("centre"): continue
            sp = it["spec"]
            for k, c in enumerate(it["centre"]):
                if len(c) < 2: continue
                out.append({"id": f"{it['id']}#{k}" if len(it["centre"]) > 1 else it["id"], "points": c, "widths": (it.get("widths") or [None] * (k + 1))[k],
                            "role": sp.get("rough_role"), **{a: sp[a] for a in ("hint", "over", "material", "keep") if a in sp}})
    return out


def _forms(st, forms):
    out = []
    for f in forms or []:
        f = dict(f)
        if "item" in f:
            g = st.find_item(f["item"])[1].get("geom")
            if g is None: raise BadOp(f"form item {f['item']!r} has no geometry", "use a shape item")
            f["geom"] = g; f.setdefault("id", f["item"])
        elif "poly" not in f: raise BadOp("a form needs \"item\" or \"poly\"", '{"item": "body", "z": 1}')
        out.append(f)
    return out


def h_ink_clean(st, op, oid):
    import cleanup as CL, ops as OPS
    rough = _rough_from(st, op["rough"])
    if len(rough) < 1: raise BadOp("ink_clean found no rough strokes", "point \"rough\" at a sketch layer or stroke items")
    res = CL.clean(rough, H=op.get("H"), light=op.get("light", tuple(st.light[:2])), forms=_forms(st, op.get("forms")), focal=op.get("focal"), radius=op.get("radius"), join_dist=op.get("join"), materials=op.get("materials"), depths=op.get("depths"),
                   colors=op.get("colors"), weight=op.get("weight"), omissions=op.get("omissions", True), seed=int(op.get("seed", 0)), interior_budget=float(op.get("interior_budget", CL.INTERIOR_BUDGET)), output_scale=op.get("output_scale"))
    L = _lay(st, dict(op, layer=op.get("layer", "ink"))); made = []; base = op.get("id", f"clean_{oid[:6]}")
    for m in res["marks"]:
        c = m.pop("clean"); iid = st.new_item_id(f"{base}_{c['id']}"); mid = m.pop("id", None); col = c.get("color") or op.get("color", "ink")
        OPS.put_item(st, L, _gen(st, L, iid, m, col, {"clean": c, "line_class": c["class"]})); made.append(iid); m["clean"] = c; m["id"] = mid
    if op.get("hide_rough", False):
        for n in ([op["rough"]] if isinstance(op["rough"], str) else op["rough"]):
            try: st.layer(n).visible = False
            except Exception: pass
    for p in res["issues"]: st.problem(p["code"], base, p["detail"], p.get("fix", ""), "WARN")
    st.op_info.update({"items": len(made), "lines": [{k: l.get(k) for k in ("id", "class", "why", "rough", "ends")} for l in res["lines"]], "dropped": res["dropped"], "omissions": res["omissions"], "lost": {k: v for k, v in res["lost"].items() if k != "lines"},
                       "radius": res["radius"], "inspect": res.get("inspect"), "correspondence": res["correspondence"]})


def h_ink_contour(st, op, oid):
    import ops as OPS, ink as INK
    from shapely.ops import unary_union
    src = op["source"]; names = [src] if isinstance(src, str) else src
    if isinstance(src, dict): geoms = [it["geom"] for it in raw_items(st.layer(src["layer"])) if it.get("geom") is not None]
    else: geoms = [st.find_item(n)[1]["geom"] for n in names]
    g = unary_union([x for x in geoms if x is not None and not x.is_empty])
    if g.is_empty: raise BadOp("ink_contour source has no shape geometry", "point it at shape items")
    w = st.weights[op["weight"]] if isinstance(op.get("weight", "outer"), str) else float(op["weight"])
    L = _lay(st, op); iid = op.get("id") or st.new_item_id(f"contour_{oid[:6]}")
    geom, rep = INK.ink_outline_local(g, w, op.get("light", st.light), float(op.get("lift", 0.0)), OPS._seed(st, iid) % 9973, swell=float(op.get("swell", 0.14)))
    OPS.put_item(st, L, {"id": iid, "kind": "outline", "spec": dict(op), "pieces": [(geom, st.color(op.get("color", "ink")), 1.0)], "centre": None, "widths": None, "geom": g})
    st.op_info.update({"item": iid, "spans": rep["spans"], "rebuilt": rep["rebuilt"], "reused": rep["reused"]})


HANDLERS = {"mark": h_mark, "mark_family": h_mark_family, "mark_fix": h_mark_fix, "ink_clean": h_ink_clean, "ink_contour": h_ink_contour}
