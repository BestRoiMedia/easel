"""fills, masks and occlusion: flats as objects with stable ids and shared boundaries, a repair that moves paint between neighbours, clipping without
fringes, overlap order, and a single line per shared edge. New op kinds only, so old documents are untouched and no pixel of theirs changes."""
import numpy as np
from core import BadOp, Layer, raw_items
import colour as C

OP_DOC = r"""
FILLS (reliable flats; `check` runs FILLS_* audits)
 fill_regions {"layer": "flats", "lineart": [layers], "reference": [layers (hidden or guide layers count as boundaries, nothing exported)], "boundary": "auto|centreline|raster",
           "seeds": [[x, y, COLOUR, NAME] | {"at": [x, y] | "@anchor", "item": FORM_ID, "color": COLOUR | "none", "name": "skin.face", "id": ID, "hole": true,
           "within": REGION_REF}], "close_gap": 2.5, "auto_gap": 8, "default": null, "min_region": 4, "trap": 0.4, "color_from": LAYER, "below": LAYER}
           region id = seed id or name, kept through contour edits; unseeded regions keep ids by overlap, else a coarse position id. Two seeds in one region or a
           region escaping `within` is a leak: the gap is bridged for the fill only (FILL_LEAK_CLOSED) or FILL_LEAK is a FAIL. Hole seeds stay transparent.
           op info and layer meta carry `boundaries`, every edge two regions share.
 fill_repair {"fix": ["slivers", "uncovered", "detached", "seams"], "targets": [ids], "min_iou": 0.995}
           moves paint from a defect to the surface beside it and removes floating shadow; rolled back if the figure's outline changes more than min_iou allows
 clip_group {"base": "flats", "clips": ["shade", "light"], "layer": "painted"}   bakes base and clipped layers to one raster layer with correct edge coverage (no fringe); sources hidden
 overlap  {"a": ITEM, "over": ITEM}   puts a directly over b in their layer; flats built from forms recompute their visible parts ({"query": true} reports the order and changes nothing)
 boundary_ink {"source": "flats", "layer": "ink", "weight": 2.0, "color": "ink"}   one line per shared edge plus the silhouette (centreline flats), so no edge is drawn twice
"""


def _items(L): return list(raw_items(L))


def h_fill_regions(st, op, oid):
    from gestures import pt as _pt  # noqa: F401  (anchors in seeds resolve through colour.norm_seeds)
    lineart = op.get("lineart") or [x.name for x in st.layers if x.kind == "vector" and x.export and not x.draft]
    for n in list(lineart) + list(op.get("reference") or ()): st.layer(n)
    lineart = [n for n in lineart if st.layer(n).kind not in ("guide", "reference") and not st.layer(n).draft]
    if not lineart and not op.get("reference"): raise BadOp("fill_regions needs lineart or reference", '{"op": "fill_regions", "lineart": ["ink"]}')
    name = op.get("layer", "flats"); L = st.layer(name, required=False)
    prior = [dict(id=it["id"], geom=it.get("geom")) for it in raw_items(L)] if L is not None else []
    hw = op.get("half_width") or (C.line_half_width(st, lineart, op.get("frame", st.frame)) if lineart else None) or (st.weights.get("inner", 2.4) / 2)   # the actual line, not the nominal weight, or fills peek past thin strokes
    regs, rep = C.fill_regions(st, lineart, op.get("seeds", ()), op.get("reference", ()), op.get("boundary", "auto"), float(op.get("close_gap", 2.5)), float(op.get("auto_gap", 8.0)),
                               op.get("default"), float(op.get("min_region", 4.0)), hw, float(op.get("trap", C.GROW_TRAP)), float(op.get("fill_narrow", 0.0)), op.get("grow", "darkest"),
                               op.get("outside", False), op.get("frame", st.frame), prior, op.get("color_from"))
    rep.pop("_full", None)
    if L is None:
        L = Layer(name, "fill"); L.frame = op.get("frame", st.frame)
        if lineart and not op.get("above"): st.layers.insert(st.index(op.get("below", lineart[0])), L)
        elif op.get("above"): st.layers.insert(st.index(op["above"]) + 1, L)
        else: st.layers.append(L)
    L.items = []
    for r in regs:
        pieces = [(r["geom"], st.color(r["color"]), 1.0)] if r.get("color") else []
        L.items.append({"id": r["id"], "kind": "region", "name": r.get("name"), "spec": {"name": r.get("name")}, "pieces": pieces, "geom": r["geom"], "color": r.get("color"),
                        "centre": None, "area": r["area"], "centroid": r["centroid"], "bbox": r["bbox"], "gap_closed": r.get("gap_closed", False), "gap_at": r.get("gap_at"),
                        "hole": r.get("hole", False), "face": r.get("face"), "id_kind": r["id_kind"], "seeds": r.get("seeds", [])})
    L.meta = {"lineart": lineart, "reference": op.get("reference", []), "report": rep, "boundaries": rep["boundaries"]}; L.touch()
    for r in regs:
        if not r.get("color") and not r.get("hole"):
            st.problem("FILL_LEFTOVER", f"{r['id']} at {r['centroid']}", f"region {r['id']} ({r['area']} sq units) has no colour", f"add a seed at [{r['centroid'][0]}, {r['centroid'][1]}]", "FAIL", at=r["centroid"])
    st.op_info.update({"layer": name, **{k: v for k, v in rep.items() if k != "boundaries"}, "boundary_pairs": len(rep["boundaries"]),
                       "table": [{k: r.get(k) for k in ("id", "id_kind", "name", "color", "area", "centroid", "hole", "seeds")} for r in regs]})
    st.active = name


def h_fill_repair(st, op, oid):
    rep = C.fill_repair(st, op.get("fix", ("slivers", "uncovered", "detached", "seams")), op.get("targets"), float(op.get("min_iou", .995)), st.frame)
    if rep.get("rolled_back"): st.problem("FILL_REPAIR_ROLLED_BACK", "fill_repair", f"the repair would have moved the figure's outline (IoU {rep['iou']})", "repair targets one by one or lower min_iou", "WARN")
    st.op_info.update(rep)


def h_clip_group(st, op, oid):
    import render as R
    base = st.layer(op["base"]); i0 = st.index(op["base"])
    clips = [st.layer(n) for n in op["clips"]] if op.get("clips") else []
    if not clips:
        i = i0 + 1
        while i < len(st.layers) and st.layers[i].clip: clips.append(st.layers[i]); i += 1
    if not clips: raise BadOp(f"no clipped layers above '{op['base']}'", "give clips or make a clipped layer first")
    pm = C.clip_stack(R.layer_buffer(st, base), [(R.layer_buffer(st, c) * (c.mask[..., None] if c.mask is not None else 1.0), c.blend, c.opacity) for c in clips])
    name = op.get("layer", f"{base.name}_painted")
    L = st.layer(name, required=False)
    if L is None:
        L = Layer(name, "raster"); L.frame = base.frame; st.layers.insert(i0 + 1 + len(clips), L)
    L.px = pm.astype(np.float32); L.meta = {"clip_group": [base.name] + [c.name for c in clips]}; L.touch()
    for x in [base] + clips: x.visible = False; x.export = False; x.touch()
    st.op_info.update(layer=name, sources=L.meta["clip_group"])


def h_overlap(st, op, oid):
    a, b = op.get("a"), op.get("over")
    if not a or not b: raise BadOp("overlap needs a and over", '{"op": "overlap", "a": "sleeve", "over": "torso"}')
    if op.get("query"):
        st.op_info.update(C.overlap_order(st, a, b)); return
    La, ia = st.find_item(a); Lb, ib = st.find_item(b)
    if La is not Lb: raise BadOp(f"'{a}' and '{b}' are on different layers ({La.name}, {Lb.name})", "move a layer with layer_move, or redraw the item on the layer you want")
    items = _items(La); ids = [x["id"] for x in items]; i, j = ids.index(a), ids.index(b)
    if i > j: st.op_info.update(moved=False, order=[b, a]); return
    items.insert(j + 1, items.pop(i)); La.items = items; La.touch()
    if La.kind == "fill": C.revisible(La)
    st.op_info.update(moved=True, order=[b, a])


def h_boundary_ink(st, op, oid):
    import ops as OPS
    from shapely.geometry import LineString
    from shapely.ops import unary_union, linemerge
    src = st.layer(op.get("source", "flats")); bs = src.meta.get("boundaries") or []
    if any(b["kind"] != "exact" for b in bs): raise BadOp("boundary_ink needs centreline flats (exact shared edges)", 'run fill_regions with "boundary": "centreline"')
    faces = {it["id"]: it["face"] for it in raw_items(src) if it.get("face") is not None and it.get("pieces")}
    if not faces: raise BadOp(f"'{src.name}' has no centreline regions", "run fill_regions first")
    w = float(op.get("weight", 2.0)); col = op.get("color", "ink"); made = []
    L = st.layer(op.get("layer", "ink"), required=False)
    if L is None:
        L = Layer(op.get("layer", "ink"), "vector"); st.layers.append(L)
    lines = [LineString(a) for b in bs if b["a"] in faces and b["b"] in faces for a in b["arcs"] if len(a) > 1]
    shared = unary_union(lines) if lines else None
    outer = unary_union([f.boundary for f in faces.values()])
    if shared is not None: outer = outer.difference(shared.buffer(.02))
    outer = linemerge(outer) if outer.geom_type == "MultiLineString" else outer
    for kind, geom, wt in (("sil", outer, w * 1.3), ("edge", linemerge(shared) if shared is not None and shared.geom_type == "MultiLineString" else shared, w)):
        if geom is None or geom.is_empty: continue
        for i, g in enumerate(getattr(geom, "geoms", [geom])):
            if g.geom_type != "LineString" or g.length < .5: continue
            P = [list(p) for p in g.simplify(.1).coords]
            it = OPS.gen_stroke(st, {"centreline": [{"points": P, "widths": [wt] * len(P)}], "color": col}, L, f"{op.get('id', 'bink')}_{kind}{i}")
            OPS.put_item(st, L, it); made.append(it["id"])
    st.op_info.update(items=len(made), layer=L.name)


HANDLERS = {"fill_regions": h_fill_regions, "fill_repair": h_fill_repair, "clip_group": h_clip_group, "overlap": h_overlap, "boundary_ink": h_boundary_ink}
