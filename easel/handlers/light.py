"""lighting attached to forms: light_guide, light_pass, light_override. See light.py for the model."""
from shapely import affinity
from shapely.ops import unary_union
from core import BadOp, Layer, raw_items, pen
import light as LT
import scene as SC

OP_DOC = r"""
LIGHT (lighting owned by surfaces; `update` on a guide moves every affected shadow)
 light_guide   {"id": "key", "type": "directional|point|area|environment", "as": "key|fill|rim|bounce|practical|ambient", "dir": [x, y, z] (toward the light; 2 values = z 0.55) | "pos": [x, y, z],
                "intensity": 1.0, "color": "brass", "size": units (source radius: penumbra), "w": W, "h": H (area), "radius": falloff, "sky": "dusk", "ground": "moss" (environment),
                "affects": [ENTITY|ITEM|"prefix.*"], "excludes": [...], "casts": bool (default: key, practical), "source": ITEM, "layer": "light_guides"}  a guide item, drawn on a guide layer, never exported
 light_pass    {"id": "lp", "source": FILL_LAYER | "root": ENTITY_ROOT | "items": [ID] | "layers": [NAME], "treatment": "cel|soft|painterly|mixed", "mixed": {"skin": "soft", "*": "cel"},
                "lights": [GUIDE] (default all), "surfaces": {ITEM|ENTITY: {"z": depth, "thickness": t, "form": "pillow|cylinder", "plane": {"type": "wall", "z": Z}|{"type": "floor", "y": Y, "z": Z, "slope": 0.35}|{"point": [x,y,z], "normal": [x,y,z]},
                  "stand_on": PLANE_SURFACE, "material": "skin", "cast": bool, "receive": bool, "treatment": T, "inflate": 1.0, "skip": bool}},
                "replace": ["shade", "cast"] (roles of earlier shading on these surfaces to drop) | true | false, "replace_items": [ID], "skip": [REGEX], "min_area": 12,
                "terminator": 0.22, "core": 0.07, "depth_step": UNITS, "depth_scale": 0.45, "shadow_opacity": 0.9, "contact": true | {"pairs": [[A, B]]} | false, "contact_radius": u, "contact_strength": 1.0,
                "rim": true, "rim_width": u, "rim_color": "tone|guide", "bounce": true, "translucency": true, "highlight": false, "cast": true, "smooth_stacks": true (soft/painterly: merge leftover ring stacks such as a blush into one soft item), "layer": "lighting" (fill-layer mode)}
                makes editable items {id}_{surface}_form | _cast_{caster} | _contact_{caster} | _bounce_{guide} | _scatter | _transmit | _rim_{guide} | _highlight, roles shade|cast|ao|bounce|translucency|rim|highlight,
                each owned by its surface and clipped to it. Move light with {"op": "update", "target": "key", "set": {"dir": [...]}}; the pass re-runs through dependencies.
 light_override {"target": ITEM, "opacity": k (multiplies), "color": C, "cut": REGION, "add": REGION, "offset": [dx, dy], "remove": true, "id": "note"}
                an artistic change kept as an op after the pass, so it is reapplied whenever the light moves. REGION as in `recolor`/`shape` refs: an item id, {"poly": [...]}, {"shape": SHAPE}
"""


def h_light_guide(st, op, oid):
    if not isinstance(op.get("id"), str) or not op["id"]: raise BadOp("light_guide needs an id", '{"op": "light_guide", "id": "key", "as": "key", "dir": [-0.6, -0.8, 0.55]}')
    g = LT.make_guide(st, op)
    name = op.get("layer", LT.GUIDE_LAYER)
    L = st.layer(name, required=False)
    if L is None:
        L = Layer(name, "guide", **({"visible": False, "export": False} if st.engine_level >= 2 else {})); L.frame = None; st.layers.append(L)    # level 2: the marker is bookkeeping, never art (the rig reads it either way; tool_findings 5)
    elif L.kind != "guide": raise BadOp(f"light_guide: layer '{name}' is {L.kind}", "guides belong on a guide layer")
    m = LT.guide_marker(st, g)
    col = st.color(g["color"]) if g.get("color") else "#ffcc33"
    it = {"id": g["id"], "kind": "guide", "spec": {k: v for k, v in op.items() if k != "op"}, "pieces": [(m, col, 0.85)], "centre": None, "geom": None, "light_guide": g, "color": "light:" + g["sig"]}
    for i, x in enumerate(raw_items(L)):
        if x["id"] == g["id"]: list.__setitem__(L.items, i, it); break
    else: L.items.append(it)
    L.touch()
    if g["type"] in ("point", "area") and g["role"] == "practical":   # remembered for HORROR_LIGHT_SOURCE
        if not hasattr(st, "lights"): st.lights = []
        st.lights.append({"pos": g["pos"][:2], "op": "light_guide", "source": g.get("source")})
    st.op_info.update({"guide": g["id"], "role": g["role"], "type": g["type"], "sig": g["sig"]})


def _drop_old(st, surfaces, op):
    """remove earlier shading on the surfaces being relit, and any item named by replace_items. A protected entity keeps its marks."""
    roles = op.get("replace", ["shade", "cast"]); dropped = []
    if roles is True: roles = ["shade", "cast", "highlight", "rim", "ao"]
    owners = {s["id"]: s for s in surfaces}
    explicit = set(op.get("replace_items") or [])
    by_item = {}
    if roles:
        for iid, links in st.links.items():
            for l in links:
                if l["role"] in roles and l["owner"] in owners: by_item[iid] = l
    for L in st.layers:
        keep = []; changed = False
        for it in raw_items(L):
            iid = it["id"]; l = by_item.get(iid)
            if (iid in explicit or l is not None) and "light_guide" not in it:
                if l is not None and SC.is_protected(st, l["entity"])[0]:
                    st.problem("LIGHT_PROTECTED_SKIP", iid, f"'{iid}' belongs to protected entity '{l['entity']}'; left in place", "lift the protection, or add it to the pass by hand", "WARN"); keep.append(it); continue
                dropped.append(iid); changed = True; continue
            keep.append(it)
        if changed: L.items = keep; L.touch()
    for iid in dropped: st.links.pop(iid, None)
    return dropped


def h_light_pass(st, op, oid):
    import ops as OPS
    pid = op.get("id") or "light"
    op = dict(op, id=pid)
    cfg, rig, surfaces, results = LT.run_pass(st, op)
    dropped = _drop_old(st, surfaces, op)
    rid = SC.current_op(st)
    if op.get("source"):
        Lc = OPS._clip_layer(st, op, "lighting", op["source"])
    else: Lc = None
    keys = {}
    for s, items in results:
        if s["eid"] is None:
            eid = f"surface.{s['id']}"
            if eid not in st.entities: SC.define(st, eid, {"kind": "object", "name": s["id"], "attrs": {"auto": "light"}}, rid)
            s["eid"] = eid
            SC.add_link(st, eid, s["id"], "base", None, rid)
        inserted = 0
        for rec in items:
            iid = f"{pid}_{s['id']}_{rec['suffix']}"
            meta = dict(rec["meta"], **{"pass": pid, "role": rec["role"], "owner": s["id"], "surface_entity": s["eid"], "z": s["z"]})
            it = {"id": iid, "kind": _kind(rec["role"]), "spec": {"light_pass": pid, "role": rec["role"]}, "pieces": rec["pieces"], "centre": None, "geom": None, "light": meta}
            if Lc is not None: target = Lc; after = None
            else: target = s["L"]; after = s["id"]
            st._light_stash = getattr(st, "_light_stash", {})
            st._light_stash[iid] = (it, target, after, inserted)
            keys[iid] = 1; inserted += 1
            OPS.apply(st, {"op": "_light_item", "key": iid, "entity": s["eid"], "role": rec["role"], "owner": s["id"], "depends": [g["id"] for g in rig], "cause": f"light_pass:{pid}"}, f"{oid}.{iid}")
    smoothed = _smooth_stacks(st, surfaces, op, cfg, pid, oid, rig) if op.get("smooth_stacks", cfg["treatment"] != "cel") else []
    st.op_info.update({"surfaces": len(surfaces), "items": list(keys), "smoothed": smoothed, "lights": [g["id"] for g in rig], "dropped": dropped[:30], "dropped_n": len(dropped)})
    if not keys: st.problem("LIGHT_NOTHING_MADE", pid, "the pass made no items", "check the guides' affects lists and that the surfaces are large enough", "WARN")


def _smooth_stacks(st, surfaces, op, cfg, pid, oid, rig):
    """replace stacks of rings left on these surfaces (blush, satin) with one soft item each; the shading the pass already replaced is not touched"""
    import ops as OPS
    done = []
    for s in surfaces:
        for group in LT.stacked_rings(st, s):
            if s.get("treatment") == "cel" or (cfg["treatment"] == "mixed" and LT.resolve_treatment(cfg, s) == "cel"): continue
            pieces = LT.smooth_stack(st, s, group, cfg)
            if not pieces: continue
            first = group["members"][0]; L = s["L"]
            for it, _ in group["members"]:
                for x in st.layers:
                    if any(y is it for y in raw_items(x)):
                        x.items = [y for y in raw_items(x) if y is not it]; x.touch()
                st.links.pop(it["id"], None)
            iid = f"{pid}_{s['id']}_smooth_{group['name']}"
            meta = {"pass": pid, "role": group["role"], "owner": s["id"], "surface_entity": s["eid"], "z": s["z"], "smoothed_from": group["ids"]}
            it = {"id": iid, "kind": "shade", "spec": {"light_pass": pid, "role": group["role"], "stack_of": len(group["ids"])}, "pieces": pieces, "centre": None, "geom": None, "light": meta}
            st._light_stash = getattr(st, "_light_stash", {})
            st._light_stash[iid] = (it, L if not op.get("source") else s["L"], None if op.get("source") else s["id"], 0)
            OPS.apply(st, {"op": "_light_item", "key": iid, "entity": group["entity"], "role": group["role"], "owner": s["id"], "cause": f"light_pass:{pid}"}, f"{oid}.{iid}")
            done.append({"item": iid, "from": group["ids"]})
    return done


def _kind(role): return {"shade": "shade", "cast": "cast", "ao": "ao", "rim": "rim", "highlight": "highlight", "bounce": "shade", "translucency": "shade"}.get(role, "shade")


def h_light_item(st, op, oid):
    """internal: one item of a pass, in its own frame so the scene records its owner and role per item"""
    it, L, after, nth = st._light_stash.pop(op["key"])
    rows = list(raw_items(L))
    for i, x in enumerate(rows):
        if x["id"] == it["id"]: list.__setitem__(L.items, i, it); L.touch(); return
    at = len(rows)
    if after:
        for i, x in enumerate(rows):
            if x["id"] == after: at = i + 1 + nth; break
    list.insert(L.items, min(at, len(rows)), it); L.touch()


def _owner_geom(st, it):
    m = it["light"]; own = m["owner"]
    L, x = st.find_item(own)
    return SC.item_geom(x) if x.get("kind") != "region" else x["geom"]


def h_light_override(st, op, oid):
    import ops as OPS
    t = op.get("target")
    if not isinstance(t, str): raise BadOp("light_override needs target", '{"op": "light_override", "target": "lp_v_face_form", "opacity": 0.7}')
    hit = None
    for L in st.layers:
        for x in L.items:
            if x["id"] == t: hit = (L, x)
    if hit is None:   # the shadow no longer exists under this light (a cast can vanish): the override waits, it is not an error
        st.problem("LIGHT_OVERRIDE_ORPHAN", t, f"override target '{t}' does not exist under the current light", "delete this override, or move the light so the shadow exists", "WARN"); return
    L, it = hit
    if "light" not in it: raise BadOp(f"light_override: '{t}' is not a light item", "use light_pass items; shapes are edited with edit")
    ps = list(it["pieces"]); clip = _owner_geom(st, it)
    if op.get("remove"): ps = []
    if "cut" in op:
        cut = OPS.region_of(st, op["cut"]); ps = [(g.difference(cut), c, o) for g, c, o in ps]
    if "offset" in op:
        dx, dy = float(op["offset"][0]), float(op["offset"][1]); ps = [(affinity.translate(g, dx, dy).intersection(clip), c, o) for g, c, o in ps]
    if "opacity" in op: ps = [(g, c, max(0.0, min(1.0, o * float(op["opacity"])))) for g, c, o in ps]
    if "color" in op:
        col = st.color(op["color"]); ps = [(g, col, o) for g, c, o in ps]
    if "add" in op:
        extra = OPS.region_of(st, op["add"]).intersection(clip)
        if not extra.is_empty and ps: ps.append((extra, ps[-1][1], ps[-1][2]))
        elif not extra.is_empty: ps.append((extra, st.color(op.get("color", "ink")), float(op.get("opacity", 1.0))))
    ps = [p for p in ps if not p[0].is_empty]
    it["pieces"] = ps
    it["light_overrides"] = list(it.get("light_overrides") or []) + [{k: v for k, v in op.items() if k != "op"}]
    L.touch()


HANDLERS = {"light_guide": h_light_guide, "light_pass": h_light_pass, "_light_item": h_light_item, "light_override": h_light_override}
