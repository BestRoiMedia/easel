"""the semantic layer's one ordinary op: prop_follow. Everything else a semantic command does is an `update` of existing ops, so replay never imports semantic.py; this file is what a log needs if a command bound a prop to a hand."""
import math
from core import BadOp, raw_items

OP_DOC = r"""
SEMANTIC (`easel.py semantic DOC '{"command": ...}'`: meaningful edits that compile to explicit, inspectable updates; every command reports its assumptions, affected entities and alternatives, and fails leaving the document intact)
 thicken_arm {"figure", "side": "l|r|both", "amount": 1.2} | turn_head {"head", "yaw"|"by"|"to"} | gaze {"head", "at": [x,y]|"@anchor"|ENTITY|"viewer"} | fit_sleeve {"garment", "side"} | reshape_neckline {"garment", "shape", "depth", "width"} | rebuild_grip {"hand", "handle"} | bind_prop {"prop", "hand"}
 simplify_foliage {"target"} | change_material {"target", "material"} | move_light {"light", "dir"|"to"|"pos"} | increase_depth {"amount", "far", "near"} | preserve {"region", "edit": COMMAND} (or "preserve": REGION on any command: canvas diff zero outside the region or the edit is refused)
 prop_follow {"target": ITEM|[ITEM, ...], "hand": HAND_ID, "rest": {"c": [x, y], "ax": [x, y]}}   rigidly carries drawn items from the grip they were drawn at (rest: the hand's grip centre and axis point when bound) to where hand HAND_ID's grip is now. Reads the hand's anchors, so `update` of the hand or its figure moves the prop too.
"""


def h_prop_follow(st, op, oid):
    import ops as OPS
    hid = op.get("hand"); targets = op.get("target")
    if isinstance(targets, str): targets = [targets]
    if not hid or not targets: raise BadOp('prop_follow needs "hand" and "target"', '{"op": "prop_follow", "target": "sword", "hand": "h1", "rest": {"c": [10, 20], "ax": [10, 80]}}')
    c = st.anchors.get(f"hand.{hid}.c"); ax = st.anchors.get(f"hand.{hid}.ax")
    if c is None or ax is None: raise BadOp(f"prop_follow: hand '{hid}' has no grip anchors", "draw the hand op first, with pose grip")
    rest = op.get("rest") or {}
    if "c" not in rest or "ax" not in rest: raise BadOp('prop_follow needs "rest": {"c": [x, y], "ax": [x, y]}', "the hand's grip centre and axis point when the prop was bound")
    a0 = math.atan2(rest["ax"][1] - rest["c"][1], rest["ax"][0] - rest["c"][0]); a1 = math.atan2(ax[1] - c[1], ax[0] - c[0])
    xf = {"rotate": math.degrees(a1 - a0), "translate": [float(c[0]) - float(rest["c"][0]), float(c[1]) - float(rest["c"][1])], "origin": [float(rest["c"][0]), float(rest["c"][1])]}
    for iid in targets:
        L, it = st.find_item(iid)
        if L.kind in ("raster", "fill"): raise BadOp(f"prop_follow: '{iid}' is not a vector item", "only drawn items can be carried")
        OPS.apply_xf(it, xf); L.touch()
    st.op_info.update({"prop_follow": hid, "items": list(targets), "moved": [round(xf["translate"][0], 2), round(xf["translate"][1], 2)], "turned": round(xf["rotate"], 2)})


HANDLERS = {"prop_follow": h_prop_follow}
