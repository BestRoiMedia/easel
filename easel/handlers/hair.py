"""hair as constructed volume (Phase 14): edit and query ops; the head op builds it (hair.engine = "volume" or a style only that engine knows)."""
OP_DOC = r"""
HAIR (hair.py: built by the head op. "hair": {"engine": "volume", "style": "long_swept|curtain|bob|short|pixie|spiky|bun|ponytail|braids|curly|coily|locs", ...})
 level 2: no "engine" key means volume hair; "engine": "legacy" keeps the old head. ponytail: "tail_side": 1|-1 (fixed, not swung by yaw), "tie_y": -.4
 style params "part": lon deg, "length": 1, "volume": 1 (clearance multiplier), "lock_w": 1, "wind": [x, y, z] (world, head units; tips catch more), "contact": true, "flyaways": n | {"n": 3, "seed": 1, "zones": ["crown", "tips"]}, "bun": "high|low", "twin": bool, "jagged": bool (ponytail), "seed": n,
              "locks": {LOCK_ID: {"w": .2, "thick": .3, "twist": .5, "bend": .1, "curl": .3, "wave": .03, "wave_n": 2, "root": .4, "belly": .4, "tip": 1.1, "end_w": 0, "bias": .2, "tier": "primary"}}, "masses": {MASS_ID: {"tone": "hair_mid", "layer": "front", "n_sheen": 1, ...}}, "overlap": [[A, "over", B], ...] (locks or masses)
 Masses are outlined as one contour; locks are curves PATH items named {name}_lk_{lock}; {name}_hm_ mass base, _hs_/_hsf_ shade, _hd_ division line, _ho_ outline, _hl_ highlight, _hf_ flyaway. `easel.py update DOC {name}_lk_{lock} '{"w": 0.24}'` changes a lock and rebuilds its mass, divisions, shades and highlights.
 hair_query {"head": NAME, "lock": ID, "a": ID, "b": ID}  -> op_info: tiers, overlaps, masses, roots; with a/b the relation between them ("a_over_b" | "b_over_a" | "none")
 hair_edit {"head": NAME, "set": {...hair params...}, "min_iou": .6} rebuild the hair in place, keeping attachment and identity: warns HAIR_EDIT_ROOT_MOVED / HAIR_EDIT_IDENTITY when the edit tears a root off the scalp or changes the silhouette past min_iou
"""
import copy
from shapely.geometry import Polygon
from shapely.ops import unary_union


def _portrait(st, op):
    from core import BadOp
    name = op.get("head")
    if not name: raise BadOp("hair ops need \"head\"", '{"op": "hair_query", "head": "mira"}')
    p = getattr(st, "portraits", {}).get(name)
    if not p or "hair" not in (p.get("forms") or {}):
        raise BadOp(f"head '{name}' has no volume hair", "build it with \"hair\": {\"engine\": \"volume\", ...}")
    return name, p, p["forms"]["hair"]


def h_hair_query(st, op, oid):
    name, p, h = _portrait(st, op)
    info = {"head": name, "style": h.get("style"), "tiers": h.get("tiers"), "n_overlaps": len(h.get("overlaps", [])), "contacts": h.get("contacts"), "masses": [dict(id=m["id"], region=m["region"], layer=m["layer"], n_locks=m["n_locks"]) for m in h.get("masses", [])]}
    if op.get("lock"):
        info["lock"] = next((k for m in h["masses"] for k in m["locks"] if k["id"] == op["lock"]), None); info["root"] = h["roots"].get(op["lock"])
    if op.get("a") and op.get("b"):
        rel = "none"; a, b = op["a"], op["b"]
        for r in h.get("overlaps", []):
            if r["upper"] == a and r["lower"] == b: rel = "a_over_b"
            elif r["upper"] == b and r["lower"] == a: rel = "b_over_a"
        info.update(a=a, b=b, relation=rel)
    st.op_info = info


def h_hair_edit(st, op, oid):
    """rebuild the hair from an edited spec, in place: only the head's hair layers change, and the edit is verified against the hair it replaces"""
    import ops as OPS, portrait as PT
    from core import BadOp
    name, p, h = _portrait(st, op)
    setp = op.get("set")
    if not isinstance(setp, dict) or not setp: raise BadOp("hair_edit needs \"set\": the hair parameters to change", '{"op": "hair_edit", "head": "mira", "set": {"wind": [.4, 0]}}')
    spec = copy.deepcopy(p["spec"]); spec["hair"] = OPS.merge(spec.get("hair") or {}, setp)
    spec.setdefault("_engine_level", st.engine_level)
    ops, meta = PT.build_head2(spec)
    px = spec.get("layer_prefix", ""); layers = (px + "hair_back", px + "hair_front")
    h2 = meta["forms"]["hair"]
    keep = [o for o in ops if o.get("op") in ("shape", "stroke") and o.get("layer") in layers]
    keep = [dict(o, op=o["op"]) for o in keep]
    decl, keep_a, _unk = PT.announce(spec, keep, PT._announce_forms(meta["forms"], spec)) if "entity" in OPS.HANDLERS else ([], keep, [])
    for ln in layers:
        L = st.layer(ln, required=False)
        if L is None: raise BadOp(f"hair_edit: layer {ln} is gone", "the head's hair layers must exist")
        L.items.clear(); L.touch()
    for sub in keep_a: OPS.apply(st, sub, oid)
    # ---- the edit keeps attachment (a root that moved is a detached lock) and identity (the silhouette)
    moved = []
    tol = .03 * float(h2.get("head_h", spec["h"]))
    for lid, r0 in h.get("roots", {}).items():
        r1 = h2.get("roots", {}).get(lid)
        if r1 and sum((r0["root"][i] - r1["root"][i]) ** 2 for i in (0, 1)) ** .5 > tol and not op.get("allow_root_move") and lid not in (setp.get("locks") or {}): moved.append(lid)
    if moved: st.problem("HAIR_EDIT_ROOT_MOVED", name, f"locks moved off their roots: {moved[:8]}", "rebuild from their roots, or pass allow_root_move for a deliberate re-part", "WARN")
    a, b = _sil(h), _sil(h2)
    iou = a.intersection(b).area / a.union(b).area if not a.is_empty and not b.is_empty else 0.0
    min_iou = float(op.get("min_iou", .6))
    if iou < min_iou and not op.get("restyle"): st.problem("HAIR_EDIT_IDENTITY", name, f"silhouette overlap with the design is {iou:.2f}, under {min_iou:.2f}", "this reads as a different hairstyle: change it deliberately with restyle:true, or keep the edit within the design", "WARN")
    p["forms"]["hair"] = h2; p["spec"] = spec; p["items"] = meta["items"]
    st.op_info = {"hair_edit": name, "iou": round(iou, 3), "roots_moved": moved, "items": sum(1 for _ in keep_a), "n_overlaps": len(h2.get("overlaps", []))}


def _sil(h):
    gs = []
    for r in h.get("silhouette", []):
        if len(r) > 3: gs.append(Polygon(r).buffer(0))
    return unary_union(gs) if gs else Polygon()


HANDLERS = {"hair_query": h_hair_query, "hair_edit": h_hair_edit}
