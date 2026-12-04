"""the semantic ops: entity, link, relate. These ops write no marks, so they cannot change a pixel."""
from core import BadOp
import scene as SC

OP_DOC = r"""
SCENE (semantic model, no pixels; `easel.py scene DOC`, `easel.py explain DOC`)
 entity   {"id": "kai.arm_l", "kind": "character|creature|body_part|feature|garment|garment_part|hair_mass|prop|environment|group|object", "parent": ID, "name": "...",
           "attrs": {...}, "material": "satin", "protected": true|false, "landmarks": {"elbow": [x, y] | "@anchor"} | "fig.kai" (anchor prefix)}
           creates or updates; only the fields given change. protected is inherited by parts until a part says otherwise
 link     {"entity": ID, "items": [ITEM_ID, ...], "role": "base|shade|cast|highlight|line|detail|trim|...", "owner": ITEM_ID|ENTITY_ID, "remove": false}
 relate   {"a": ID, "rel": "attached_to|supported_by|contacts|covers|overlaps|occludes|follows|holds|worn_by|casts_on", "b": ID, "params": {...}, "remove": false}
"""


def h_entity(st, op, oid):
    eid = op.get("id")
    if not isinstance(eid, str) or not eid.strip(): raise BadOp("entity needs a non-empty string id", '{"op": "entity", "id": "kai.head", "kind": "body_part"}')
    SC.define(st, eid, op, SC.current_op(st))
    st.op_info["entity"] = eid


def h_link(st, op, oid):
    eid = op.get("entity"); items = op.get("items")
    items = [items] if isinstance(items, str) else items
    if not isinstance(eid, str) or not items: raise BadOp("link needs entity and items", '{"op": "link", "entity": "kai.head", "items": ["face"], "role": "base"}')
    rid = SC.current_op(st)
    if op.get("remove"):
        for iid in items: SC.remove_link(st, eid, iid)
        return
    if eid not in st.entities:
        SC.refuse(st, "SCENE_UNKNOWN_ENTITY", f"link: no entity '{eid}'", f"declare it: {{\"op\": \"entity\", \"id\": \"{eid}\", ...}}")
        SC.ensure(st, eid, rid)
    known = {it["id"] for L in st.layers for it in L.items}
    for iid in items:
        if iid not in known:
            SC.refuse(st, "SCENE_UNKNOWN_ITEM", f"link: no item '{iid}'", "use an id from `easel.py layers DOC`")
            continue
        SC.add_link(st, eid, iid, op.get("role"), op.get("owner"), rid)
    st.op_info["linked"] = len(items)


def h_relate(st, op, oid):
    a, rel, b = op.get("a"), op.get("rel"), op.get("b")
    if not (isinstance(a, str) and isinstance(b, str) and isinstance(rel, str)):
        raise BadOp("relate needs a, rel and b", '{"op": "relate", "a": "ring", "rel": "attached_to", "b": "hand"}')
    if rel not in SC.RELATIONS:   # a misspelt relation would silently match no query, so it is always refused, even in replay
        if getattr(st, "replaying", False):
            st.problem("SCENE_UNKNOWN_RELATION", a, f"relation '{rel}' is unknown; skipped", f"one of: {', '.join(sorted(SC.RELATIONS))}"); return
        raise BadOp(f"unknown relation '{rel}'", f"one of: {', '.join(sorted(SC.RELATIONS))}")
    rid = SC.current_op(st)
    for x in (a, b):
        if x not in st.entities:
            SC.refuse(st, "SCENE_UNKNOWN_ENTITY", f"relate: no entity '{x}'", f"declare it: {{\"op\": \"entity\", \"id\": \"{x}\", ...}}")
            SC.ensure(st, x, rid)
    SC.relate(st, a, rel, b, op.get("params"), rid, bool(op.get("remove")))


HANDLERS = {"entity": h_entity, "link": h_link, "relate": h_relate}
