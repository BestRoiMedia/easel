"""creature ops (Phase 31): a species-aware animal drawn as ordinary vector items on the entity and dependency systems. Construction and sources: creature.py."""
import numpy as np
from core import BadOp, raw_items
import creature as CR
import scene as SC

OP_DOC = r"""
CREATURE (animals and invented creatures; see creature.py. One entity per part (name.trunk, name.head, name.leg_fl, ...), one item per part, posed from a species skeleton; `easel.py update DOC OP_ID '{"gait": "walk"}'` re-solves everything (address the creature op by id; its items refuse a direct update))
 creature  {"name": "rex", "species": "wolf|dog|cat|horse|eagle|pigeon|lizard|snake|trout|ant|beetle|griffin|drake", "at": [x, y] ground point under the body, "scale": px per body length, "yaw": deg (0 = side), "pitch": deg, "facing": "right|left", "lens": 3.0,
            "gait": "stand|walk|trot|gallop|bound|stalk|crouch|sit|rear" (quadrupeds), "pose": "perch|flight|glide" (birds), "expression": "neutral|alert|calm|happy|fear|aggression|sleepy", "turn": head turn deg, "tilt": deg, "head_pitch": deg, "body_pitch": deg, "arch": bow,
            "style": {"head": 1.3, "legs": .8, "bulk": 1.1, "simplify": .5}, "graft": {"wings": "eagle"}, "colours": {"base": "#hex"}, "omit": ["leg_hr"], "exceptions": ["CREATURE_LEG_COUNT"] (a declared deformity or injury), "shadow": true, "line": 1.6, "seed": 3, "layer": "creatures", "guide": false}
 creature_contact {"name": "feed1", "a": "cr.horse.nose" or [x, y], "b": "fig.mira.hand_r" or [x, y], "tol": px, "relation": "feeds|rides|holds|bites|stands_on"}     records an interaction between a creature anchor and a person, prop or environment point; the check flags a gap wider than tol
 creature_query   {"name": "rex"}  -> op_info: anchors, parts, support margin
Anchors: cr.NAME.nose|eye|head_c|neck|withers|pelvis|tail_base|tail_tip|fl.tip ... (canvas points, usable wherever an anchor name is accepted).
"""


def _layer(st, op):
    import ops as OPS
    return OPS.ensure_layer(st, op.get("layer", "creatures"), "vector")


def h_creature(st, op, oid):
    name = op.get("name")
    if not name: raise BadOp("creature needs a name", '{"op": "creature", "name": "rex", "species": "wolf", "at": [300, 400], "scale": 240}')
    if not isinstance(op.get("at"), (list, tuple)) or len(op["at"]) != 2: raise BadOp("creature needs \"at\": [x, y], the ground point under the body")
    S = {k: v for k, v in op.items() if k not in ("op", "id", "cause", "entity", "role", "depends", "label", "layer", "guide")}
    try: R = CR.build(S, light=tuple(st.light), st_col=st.color)
    except ValueError as e: raise BadOp(str(e))
    L = _layer(st, op); L.palette_locked = False; rid = SC.current_op(st); import ops as OPS   # species colours and tints are derived in code, like the portrait recipes
    SC.define(st, name, {"kind": "creature", "name": name, "attrs": {"species": S["species"], "plan": R["record"]["plan"]}}, rid)
    for it in list(raw_items(L)):
        if it["id"].startswith(f"{name}.") and isinstance(it.get("spec"), dict) and it["spec"].get("creature") == name: L.items.remove(it)
    ground_c = st.color(op["ground_shadow"]) if op.get("ground_shadow") else "#2a2540"
    if R["shadow"] is not None:
        iid = f"{name}.shadow"; OPS.put_item(st, L, _item(iid, [(R["shadow"], ground_c, .24)], name, "shadow"))
    for it in R["items"]:
        iid = f"{name}.{it['part']}"; ent = iid
        OPS.put_item(st, L, _item(iid, it["pieces"], name, it["kind"], geom=it.get("sil"), part=it["part"]))
        SC.define(st, ent, {"kind": "body_part", "name": it["part"], "parent": name, "attrs": {"form": it["kind"], "side": it.get("side")}}, rid)
        SC.add_link(st, ent, iid, "base", None, rid)
    st.rulers[f"creature:{name}"] = R["record"]
    for k, xy in R["anchors"].items(): st.anchors[f"cr.{name}.{k}"] = list(xy)
    if op.get("guide"):
        g = OPS.ensure_layer(st, f"{op.get('layer', 'creatures')}_guides", "vector"); g.palette_locked = False; gi = _guide_pieces(R)
        OPS.put_item(st, g, {"id": f"{name}.skeleton", "kind": "guide", "spec": {"creature": name}, "pieces": gi, "centre": None, "geom": None})
    st.op_info.update({"creature": name, "species": S["species"], "plan": R["record"]["plan"], "parts": R["record"]["parts"], "support_margin": R["record"]["support_margin"], "items": len(R["items"])})


def _item(iid, pieces, creature, kind, geom=None, part=None):
    return {"id": iid, "kind": "material", "spec": {"creature": creature, "part": part, "form": kind}, "pieces": pieces, "centre": None, "geom": geom, "color": None}


def _guide_pieces(R):
    from shapely.geometry import LineString, Point
    out = []; V = R["V"]; J = R["skeleton"]["joints"]; col = "#d4406a"
    for k, jj in R["skeleton"]["legs"].items():
        xy = [V.pt(p) for p in jj]; out.append((LineString(xy).buffer(1.1), col, .9))
        for p in xy: out.append((Point(*p).buffer(2.4), "#7a1f1b", .9))
    line = [k for k in ("pelvis", "thorax", "neck", "occiput", "nose") if k in J]
    if len(line) > 1: out.append((LineString([V.pt(J[k]) for k in line]).buffer(1.4), "#3d8fd6", .9))
    return out


def _resolve(st, ref):
    if isinstance(ref, (list, tuple)): return np.asarray(ref, float)
    if ref in st.anchors: return np.asarray(st.anchors[ref], float)
    raise BadOp(f"no anchor '{ref}'", "give a canvas point or an existing anchor name (cr.NAME.nose, fig.NAME.wr_r, ...)")


def h_creature_contact(st, op, oid):
    name = op.get("name") or oid; a, b = _resolve(st, op["a"]), _resolve(st, op["b"]); tol = float(op.get("tol", 12.0)); d = float(np.linalg.norm(a - b))
    st.rulers[f"creature_contact:{name}"] = {"kind": "creature_contact", "name": name, "a": [float(a[0]), float(a[1])], "b": [float(b[0]), float(b[1])], "tol": tol, "relation": op.get("relation", "touches"), "dist": d}
    st.op_info.update({"contact": name, "dist": round(d, 2), "tol": tol})


def h_creature_query(st, op, oid):
    name = op.get("name"); r = st.rulers.get(f"creature:{name}")
    if r is None: raise BadOp(f"no creature '{name}'")
    st.op_info.update({"name": name, "species": r["species"], "parts": r["parts"], "anchors": {k: st.anchors[f"cr.{name}.{k}"] for k in r["skeleton"]["joints"]}, "support_margin": r["support_margin"], "com": r["com"]})


HANDLERS = {"creature": h_creature, "creature_contact": h_creature_contact, "creature_query": h_creature_query}
