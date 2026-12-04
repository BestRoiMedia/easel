"""scene checks: links that point at nothing, entities that were never declared, and shadows that leave their owner.
All WARN. Nothing runs on a drawing without entities, so unannotated drawings are unaffected. These check bookkeeping and
containment only and say nothing about whether a drawing is good."""
from shapely.ops import unary_union
import scene as SC

ESCAPE_SHARE = .02   # estimated: above simplification noise of clipped polygons, below a visible spill


def P(code, where, detail, fix, sev="WARN", **kw): return dict(code=code, where=where, detail=detail, fix=fix, severity=sev, **kw)


def _owner_geom(st, idx, link):
    own = link["owner"]
    if own in st.entities or own is None:
        return SC.geometry_of(st, own or link["entity"], role=SC.BASE_ROLES, deep=False)
    gs = [SC.item_geom(it) for _, it, _ in idx.get(own, [])]
    gs = [g for g in gs if g is not None and not g.is_empty]
    return unary_union(gs) if gs else None


def check(st, ctx):
    if not st.entities: return [], {}
    probs = []
    for l in SC.dangling_links(st):
        probs.append(P("SCENE_DANGLING_LINK", l["item"], f"entity '{l['entity']}' links item '{l['item']}', which no longer exists",
                       f"{{\"op\": \"link\", \"entity\": \"{l['entity']}\", \"items\": [\"{l['item']}\"], \"remove\": true}}, or restore the item"))
    for e in st.entities.values():
        if e["stub"]:
            probs.append(P("SCENE_STUB_ENTITY", e["id"], f"entity '{e['id']}' is named by annotations but never declared", f"add {{\"op\": \"entity\", \"id\": \"{e['id']}\", \"kind\": ...}}"))
    idx = SC._index(st); checked = escaped = 0
    for iid, links in st.links.items():
        for l in links:
            if l["role"] not in SC.SHADE_ROLES: continue
            for L, it, _ in idx.get(iid, []):
                g = SC.item_geom(it); owner = _owner_geom(st, idx, l)
                if g is None or g.is_empty or owner is None: continue
                checked += 1
                out = g.difference(owner.buffer(.3)).area / max(g.area, 1e-6)
                if out > ESCAPE_SHARE:
                    escaped += 1
                    probs.append(P("SCENE_SHADE_ESCAPE", iid, f"{out * 100:.0f}% of shadow '{iid}' lies outside its owner ({l['owner'] or l['entity']})",
                                   "clip the shadow to its owner: {\"clip\": OWNER_ITEM}, or fix the owner annotation"))
    return probs, {"scene": dict(SC.summary(st), shades_checked=checked, shades_escaping=escaped)}


CHECKS = {"scene_integrity": check}
