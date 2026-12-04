"""colour design and management ops: linked palettes, gradient paint, relighting, working and output spaces. See colourmgmt.py for the model and its sources."""
import numpy as np
from shapely.ops import unary_union
from core import BadOp, Layer, raw_items, pen
import colourmgmt as CM

OP_DOC = r"""
COLOUR MANAGEMENT
 palette_set   {"id": "pal", "name": "story", "colors": {"coat": {"local": "#35679c", "material": "cloth", "role": "main|subordinate|accent|background", "shadow": H, "light": H, "accent": "complement"|ENTRY|H},
                "trim": {"of": "coat", "hue": 180, "sat": 0.6, "value": 1.1} (linked: recomputed from its parent), "skin": "#e8b894", "gem": {"p3": [1,0,0.2]}|{"oklch": [L,C,h]}},
                "light": "warm|cool", "ramp": "scheme|pen", "scheme": {"base": H, "type": "split", ...} (harmony.build_scheme, roles filled in), "book": {"kind": "emotion|world|manga_big", "name": "fear", "case": 1}, "seed": ARTDIRECTION_SEED, "names": [ENTRY...] (book order: large areas first), "roles": {ENTRY: ROLE}}
                palette entries stay ordinary refs (coat, coat.shadow, coat.accent). Change colours later with `update` on this op: dependents re-render
 palette_edit  {"names": [...]|"material": "cloth"|omit (all but protected), "hue": deg, "sat": k, "value": k, "protect": ["skin"], "keep_materials": true}  recolours by identity; pieces of two palette names that share a hex do not cross-link; a colliding edit is softened (op_info.nudged)
 gradient_fill {"id": "sky", "layer": L, "region": {"poly": [...]}|REGION, "gradient": {"type": "linear|radial", "angle": 90 | "from": [x,y], "to": [x,y] | "center": [x,y], "r": R, "sky": "evening" (book-palette preset),
                "stops": [[0, "dusk.deep"], [0.6, "#d68a6a"], [1, "dusk.light", 0.8]], "interp": "oklab|linear|srgb", "steps": 16, "smooth": bool}, "opacity": 1.0, "cut": REGION}
                one item, one gradient element in SVG; no palette registration
 illumination  {"id": "illum", "base": SURFACE_LAYER, "sources": [SHADE_LAYER...], "add_sources": [RIM_LAYER...], "key": {"color": "#fff1dc", "level": 1.0}, "ambient": {"color": "#a3acc9", "level": 0.7},
                "layer": "illum", "hide_sources": true, "space": "srgb|linear"}   surface layers keep their local colour; a clipped multiply layer carries the light. Relight with `update` on this op; the surfaces do not change
 colour_space  {"working": "srgb|linear", "output": "srgb|display-p3|cmyk"}   working linear needs engine_level >= 2 (else a WARN and no change); output is recorded for export_check
 light_layer   {"layer": L, "space": "linear", "blend": "add|screen|multiply|..."}   composite one light layer in linear light (engine_level >= 2 only)
"""


def h_palette_set(st, op, oid):
    cols, entries, probs = CM.compile_palette_set(st, op)
    if not cols: raise BadOp("palette_set has no colours", '{"colors": {"coat": {"local": "#35679c"}}} or a scheme, book or seed')
    for p in probs:
        st.problem(p["code"], p["where"], p["detail"], p["fix"], p["severity"])
        CM.model(st)["notes"].append(p)
    CM.apply_palette(st, cols, entries)
    M = CM.model(st); name = op.get("name", "main")
    M["sets"][name] = {"names": sorted(cols), "source": ("scheme" if op.get("scheme") else "book" if op.get("book") else "seed" if op.get("seed") else "manual")}
    st.op_info.update(palette=list(cols), set=name, roles={k: v["role"] for k, v in entries.items()})


def h_palette_edit(st, op, oid):
    newr, info = CM.edit_entries(st, op)
    raster = CM.rasters_with_paint(st)
    CM.apply_palette(st, newr, {})
    if raster: st.problem("COLOUR_RASTER_NOT_RECOLOURED", ", ".join(raster), "this edit recoloured vector pieces only; painted raster layers keep their old colours", "edit the palette through `update` on the palette op (colourmgmt.edit_update_set); raster paint then re-renders", "WARN")
    for c in info["conflicts"]:
        st.problem("COLOUR_MATERIALS_MERGED", c["name"], f"'{c['name']}' would be dE {c['de']} from '{c['too_close_to']}', a different material, even with the edit fully softened", "move one of the two colours by hand")
    st.op_info.update(info)


def h_gradient_fill(st, op, oid):
    import ops as OPS
    from core import VECTOR_KINDS
    if not isinstance(op.get("id"), str) or not op["id"]: raise BadOp("gradient_fill needs an id", '{"op": "gradient_fill", "id": "sky", "layer": "bg", "region": {"poly": [[0,0],[400,0],[400,300],[0,300]]}, "gradient": {...}}')
    L = OPS.vlayer(st, op.get("layer"), VECTOR_KINDS)
    if "region" not in op: raise BadOp("gradient_fill needs a region", '{"poly": [...]}, {"shape": SHAPE}, an item id or a flats region')
    g = OPS.region_of(st, op["region"])
    if op.get("cut") is not None: g = g.difference(OPS.region_of(st, op["cut"]))
    if g is None or g.is_empty: raise BadOp("gradient_fill: the region is empty", "check the region and the cut")
    paint, mid = CM.resolve_gradient(st, op.get("gradient"))
    it = {"id": op["id"], "kind": "paint", "spec": {"gradient": op["gradient"]}, "pieces": [(g, mid, float(op.get("opacity", 1.0)))], "centre": None, "geom": g, "color": mid, "paint": paint}
    OPS.put_item(st, L, it)
    M = CM.model(st); M.setdefault("gradients", {})[op["id"]] = {"keys": paint["keys"], "stops": len(paint["stops"]), "interp": paint["interp"]}
    st.op_info.update(item=op["id"], keys=paint["keys"], stops=len(paint["stops"]), palette_entries_added=0)


def _source_items(st, names):
    out = []
    for nm in names:
        L = st.layer(nm)
        if L.kind not in ("vector", "fill", "shading"): raise BadOp(f"illumination source '{nm}' is {L.kind}", "name a vector shading layer")
        out.append((L, list(raw_items(L))))
    return out


def h_illumination(st, op, oid):
    import ops as OPS
    if "base" not in op: raise BadOp("illumination needs a base (the surface layer)", '{"op": "illumination", "id": "illum", "base": "flats", "sources": ["shade"]}')
    base = st.layer(op["base"])
    iid = op.get("id") or "illum"
    key, amb = CM.compile_illumination(st, op)
    name = op.get("layer", "illum")
    L = st.layer(name, required=False)
    if L is None:
        L = Layer(name, "shading", blend="multiply", clip=True); L.frame = base.frame; st.layers.insert(st.index(base.name) + 1, L)
    L.meta["illumination"] = {"base": base.name, "key": key, "ambient": amb, "id": iid}
    L.items = []
    full = unary_union([pen._poly([(0, 0), (st.w, 0), (st.w, st.h), (0, st.h)])])
    def add(layer, item_id, geom, col, op_):
        layer.items.append({"id": item_id, "kind": "paint", "spec": {"illumination": iid}, "pieces": [(geom, col, op_)], "centre": None, "geom": geom, "color": None})
    add(L, f"{iid}_key", full, key, 1.0)
    src = _source_items(st, op.get("sources", []))
    for SL, its in src:
        for it in its:
            for j, (g, _, o) in enumerate(it["pieces"]):
                if g is not None and not g.is_empty: add(L, f"{iid}_{it['id']}_{j}", g, amb, float(o))
    addS = _source_items(st, op.get("add_sources", []))
    if addS:
        an = name + "_add"; La = st.layer(an, required=False)
        if La is None:
            La = Layer(an, "shading", blend="add", clip=True); La.frame = base.frame; st.layers.insert(st.index(name) + 1, La)
        La.items = []
        for SL, its in addS:
            for it in its:
                for j, (g, c, o) in enumerate(it["pieces"]):
                    if g is not None and not g.is_empty: add(La, f"{iid}_{it['id']}_{j}_add", g, key, float(o))
        La.touch()
    L.touch()
    if op.get("hide_sources", True):
        for SL, _ in src + addS: SL.visible = False; SL.export = False; SL.touch()
    if op.get("space", "srgb") == "linear":
        if st.engine_level >= 2:
            L.meta["composite_space"] = "linear"
            if addS: La.meta["composite_space"] = "linear"
        else:
            st.problem("COLOUR_LINEAR_NEEDS_LEVEL", iid, "linear light needs engine_level 2; this document composites in its sRGB encoding", "new documents get it when the engine level is raised", "WARN")
    M = CM.model(st); M.setdefault("illumination", {})[iid] = {"key": key, "ambient": amb, "base": base.name, "layer": name}
    st.op_info.update(layer=name, key=key, ambient=amb, sources=[S.name for S, _ in src])


def h_colour_space(st, op, oid):
    M = CM.model(st); sp = dict(M["space"])
    if "working" in op:
        if op["working"] not in ("srgb", "linear"): raise BadOp("working must be srgb or linear", '{"op": "colour_space", "working": "linear"}')
        if op["working"] == "linear" and st.engine_level < 2:
            st.problem("COLOUR_LINEAR_NEEDS_LEVEL", "colour_space", "linear working space needs engine_level 2; this document keeps sRGB", "new documents get it when the engine level is raised", "WARN")
        else: sp["working"] = op["working"]
    if "output" in op:
        if op["output"] not in ("srgb", "display-p3", "cmyk"): raise BadOp("output must be srgb, display-p3 or cmyk", '{"op": "colour_space", "output": "display-p3"}')
        sp["output"] = op["output"]
    M["space"] = sp
    st.op_info.update(space=sp)


def h_light_layer(st, op, oid):
    from core import BLENDS
    L = st.layer(op["layer"])
    if op.get("blend"):
        if op["blend"] not in BLENDS: raise BadOp(f"unknown blend '{op['blend']}'", f"one of {', '.join(BLENDS)}")
        L.blend = op["blend"]
    if op.get("space", "linear") == "linear":
        if st.engine_level >= 2: L.meta["composite_space"] = "linear"
        else: st.problem("COLOUR_LINEAR_NEEDS_LEVEL", L.name, "linear light needs engine_level 2; this layer composites in sRGB encoding", "new documents get it when the engine level is raised", "WARN")
    L.touch()
    st.op_info.update(layer=L.name, blend=L.blend, space=L.meta.get("composite_space", "srgb"))


HANDLERS = {"palette_set": h_palette_set, "palette_edit": h_palette_edit, "gradient_fill": h_gradient_fill, "illumination": h_illumination, "colour_space": h_colour_space, "light_layer": h_light_layer}
