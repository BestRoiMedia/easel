"""scene: the semantic model of a drawing. What the marks represent, who owns them, and which op made them.

Everything here is derived from ops in the log, so entity ids persist through amend, undo and branch switches and replay
never depends on anything but the log. Annotating cannot change pixels: ops.apply strips the annotation keys before the
handler runs and leaves them out of the seed hash.

  st.entities   {id: {id, kind, parent, name, attrs, material, protected, landmarks, stub, op}}
  st.links      {item id: [{entity, item, role, owner, op}]}   the item id is the join key, so a flats region that shares its
                source form's id depicts the same entity
  st.relations  [{a, rel, b, params, op}]
  it["_mark"]   on each vector item: {op, kind, via, sub, seq, changed, role, owner, depends, cause}, its provenance

Provenance is observed, not declared: after every op the layers whose version changed are scanned, and an item without a
mark is one this op just made or regenerated. In-place edits are picked up from the op's target/targets. Layer-wide
in-place ops (trim, connect, a layer transform) are listed as possibly_changed_by, because per-item writes are not
observed for them. Raster layers have no items, so raster hits are attributed to the ops on that layer, not per pixel.

For phase 5: st.scene_state["ops"][op id]["writes"] already records what each op wrote. Reads are not recorded yet; the
state accessors can append them to the same frame.

Failure isolation: enter/leave never raise, so a bug here cannot stop a stroke. Only guard() raises, and only to refuse
an edit of a protected entity while authoring. During replay refusals become WARNs, so an amended history stays replayable.
"""
from shapely.geometry import Point, box as _box
from shapely.ops import unary_union
from core import BadOp

KNOWN_KINDS = {"character", "creature", "body_part", "feature", "garment", "garment_part", "hair_mass", "prop", "environment",
               "group", "object", "unknown"}
RELATIONS = {"attached_to", "supported_by", "contacts", "covers", "overlaps", "occludes", "follows", "holds", "worn_by", "casts_on"}
ATTACHMENT_RELS = ("attached_to", "supported_by", "contacts", "holds", "worn_by")
BASE_ROLES = ("base", None)
SHADE_ROLES = ("shade", "cast")
LAYER_WIDE = {"transform": "layer", "layer_delete": "name", "trim": "layer", "connect": "layer", "cleanup": "layer"}
LIMIT = 40


# ===================================================================== refusal policy
def refuse(st, code, msg, fix):
    """authoring: the op is refused and never reaches the log. replay: only a WARN, an old log must stay replayable."""
    if getattr(st, "replaying", False): st.problem(code, "scene", msg, fix, "WARN"); return
    raise BadOp(msg, fix)


# ===================================================================== per-op frames (called by ops.apply)
def enter(st, rid, kind, label, anno):
    try:
        stack = st.scene_stack; root = stack[0] if stack else None
        if root is None: st.scene_state["seq"] += 1
        else: root["subs"] += 1
        frame = {"rid": root["rid"] if root else rid, "root_kind": root["root_kind"] if root else kind, "kind": kind, "label": label if root is None else root["label"],
                 "anno": anno or {}, "sub": root["subs"] if root else None, "subs": 0, "pending": [], "writes": [], "gone": [], "layers": []}
        stack.append(frame)
        return frame
    except Exception as e:
        st.problem("SCENE_ERROR", kind, f"{type(e).__name__}: {e}", "bug in scene.py; drawing is unaffected", "WARN"); return None


def leave(st, frame, ok, op):
    if frame is None: return
    try:
        stack = st.scene_stack
        while stack and stack[-1] is not frame: stack.pop()
        if stack: stack.pop()
        if not ok: return
        _scan(st, frame); _targets(st, frame, op); _annotate(st, frame, stack[-1] if stack else None)
        if stack:
            parent = stack[-1]
            parent["writes"] += frame["writes"]; parent["gone"] += frame["gone"]; parent["layers"] += frame["layers"]
        else:
            ss = st.scene_state
            ss["ops"][frame["rid"]] = dict(frame["anno"], op=frame["kind"], label=frame["label"], seq=ss["seq"],
                                           writes=sorted(set(frame["writes"])), gone=sorted(set(frame["gone"])), layers=sorted(set(frame["layers"])))
    except Exception as e:
        st.problem("SCENE_ERROR", frame.get("kind", "?"), f"{type(e).__name__}: {e}", "bug in scene.py; drawing is unaffected", "WARN")


def current_op(st): return st.scene_stack[0]["rid"] if st.scene_stack else None


def _new_mark(st, frame):
    return {"op": frame["rid"], "kind": frame["root_kind"], "via": frame["kind"] if frame["sub"] is not None else None, "sub": frame["sub"],
            "seq": st.scene_state["seq"], "changed": []}


def _scan(st, frame):
    ss = st.scene_state; seen = ss["seen"]; rid = frame["rid"]
    before = set(); after = set()
    for L in st.layers:
        rec = seen.get(L.name)
        if rec and rec["v"] == L.version: continue
        prev = rec["ids"] if rec else {}
        before |= set(prev); ids = {}
        for it in L.items:
            iid = it["id"]; mark = it.get("_mark")
            if mark is None:   # made or regenerated by this op: regeneration builds a new dict, so history comes from prev
                old = prev.get(iid)
                if old is None: mark = _new_mark(st, frame)
                elif old["op"] == rid: mark = old
                else: mark = dict(old, changed=old["changed"] + [{"op": rid, "kind": frame["root_kind"]}])
                it["_mark"] = mark; frame["writes"].append(iid); frame["pending"].append((iid, mark))
            ids[iid] = mark; after.add(iid)
        seen[L.name] = {"v": L.version, "ids": ids}
        frame["layers"].append(L.name)
        if frame["kind"] != "layer":
            lo = ss["layer_ops"].setdefault(L.name, [])
            if not lo or lo[-1]["op"] != rid: lo.append({"op": rid, "kind": frame["root_kind"], "seq": ss["seq"]})
    live = {L.name for L in st.layers}
    for n in [n for n in seen if n not in live]:
        before |= set(seen[n]["ids"]); del seen[n]
    if before - after:
        everywhere = {it["id"] for L in st.layers for it in L.items}
        frame["gone"] += sorted(before - everywhere)


def _op_targets(op):
    ids = []
    if isinstance(op.get("target"), str): ids.append(op["target"])
    if isinstance(op.get("targets"), list): ids += [t for t in op["targets"] if isinstance(t, str)]
    return ids


def _targets(st, frame, op):
    """ops that change an item in place (transform, pinch, rewidth, fade, recolor) keep its dict, so the scan cannot see them"""
    ids = _op_targets(op)
    if not ids: return
    want = set(ids); rid = frame["rid"]
    for L in st.layers:
        for it in L.items:
            mark = it.get("_mark")
            if it["id"] not in want or mark is None or mark["op"] == rid: continue
            if not any(c["op"] == rid for c in mark["changed"]):
                mark["changed"].append({"op": rid, "kind": frame["root_kind"]}); frame["writes"].append(it["id"])


def _annotate(st, frame, parent):
    anno = frame["anno"]; pending = frame["pending"]
    if not anno:   # an outer op's annotation (a recipe op) covers what its sub-ops made without their own
        if parent is not None: parent["pending"] += pending
        return
    if anno.get("entity"): ensure(st, anno["entity"], frame["rid"])   # also when the op made no item (a raster paint)
    for iid, mark in pending:
        for k in ("role", "owner", "depends", "cause"):
            if k in anno: mark[k] = anno[k]
        if anno.get("entity"): add_link(st, anno["entity"], iid, anno.get("role"), anno.get("owner"), frame["rid"])


# ===================================================================== writing the model (handlers/scene_ops.py, annotations)
def ensure(st, eid, rid):
    """an annotation naming an undeclared entity must not change the drawing: it makes a stub and a WARN"""
    if eid in st.entities: return
    st.entities[eid] = _blank(eid, rid, kind="unknown", stub=True)
    st.problem("SCENE_STUB_ENTITY", eid, f"entity '{eid}' was named by an annotation before it was declared",
               f"add {{\"op\": \"entity\", \"id\": \"{eid}\", \"kind\": ...}} before this op")


def _blank(eid, rid, kind=None, stub=False):
    return {"id": eid, "kind": kind, "parent": None, "name": eid, "attrs": {}, "material": None, "protected": None, "landmarks": None, "stub": stub, "op": rid}


def define(st, eid, spec, rid):
    """create or update an entity; only the fields present in spec change"""
    e = st.entities.get(eid) or _blank(eid, rid)
    if "parent" in spec:
        p = spec["parent"]
        if p is not None and p not in st.entities:
            refuse(st, "SCENE_UNKNOWN_PARENT", f"entity '{eid}': no parent entity '{p}'", f"declare '{p}' first")
            ensure(st, p, rid)
        q = p; cycle = False
        while q is not None and q in st.entities:
            if q == eid: cycle = True; break
            q = st.entities[q]["parent"]
        if cycle: refuse(st, "SCENE_PARENT_CYCLE", f"entity '{eid}': parent '{p}' would make a cycle", "pick a parent that is not its own descendant")
        else: e["parent"] = p
    for f in ("kind", "name", "material", "protected", "landmarks"):
        if f in spec: e[f] = spec[f]
    if isinstance(spec.get("attrs"), dict): e["attrs"] = dict(e["attrs"], **spec["attrs"])
    if e["kind"] is None: e["kind"] = "object"
    if e["kind"] not in KNOWN_KINDS:
        st.problem("SCENE_KIND_UNKNOWN", eid, f"kind '{e['kind']}' is not one of the known kinds", f"known: {', '.join(sorted(KNOWN_KINDS))}")
    e["stub"] = False
    st.entities[eid] = e
    return e


def add_link(st, eid, item, role, owner, rid):
    lst = st.links.setdefault(item, [])
    for l in lst:
        if l["entity"] == eid:
            l.update(role=role, owner=owner, op=rid); return l
    l = {"entity": eid, "item": item, "role": role, "owner": owner, "op": rid}
    lst.append(l)
    return l


def remove_link(st, eid, item):
    lst = [l for l in st.links.get(item, []) if l["entity"] != eid]
    if lst: st.links[item] = lst
    else: st.links.pop(item, None)


def relate(st, a, rel, b, params, rid, remove=False):
    rows = [r for r in st.relations if not (r["a"] == a and r["rel"] == rel and r["b"] == b)]
    if not remove: rows.append({"a": a, "rel": rel, "b": b, "params": params or {}, "op": rid})
    st.relations[:] = rows


# ===================================================================== protected features
def is_protected(st, eid):
    """the nearest explicit flag on the way up the parent chain wins, so a part of a protected entity is protected"""
    while eid is not None and eid in st.entities:
        e = st.entities[eid]
        if e.get("protected") is not None: return bool(e["protected"]), eid
        eid = e["parent"]
    return False, None


def guard(st, op, frame):
    """refuse an edit that touches a protected entity's items. Only root ops: a recipe's own sub-ops are not edits."""
    if frame is None or frame["sub"] is not None: return
    if not any(e.get("protected") for e in st.entities.values()): return
    ids = _op_targets(op); k = op.get("op")
    if k in LAYER_WIDE and not op.get("target"):
        L = st.layer(op.get(LAYER_WIDE[k]) or "", required=False)
        if L is not None: ids += [it["id"] for it in L.items]
    for iid in ids:
        for l in st.links.get(iid, []):
            on, by = is_protected(st, l["entity"])
            if on:
                refuse(st, "PROTECTED_EDIT", f"op '{k}' touches item '{iid}' of protected entity '{l['entity']}'" + (f" (protected through '{by}')" if by != l["entity"] else ""),
                       f"leave it alone, or lift the protection first: {{\"op\": \"entity\", \"id\": \"{by}\", \"protected\": false}}")
                return


# ===================================================================== queries
def need(st, eid):
    if eid not in st.entities:
        raise BadOp(f"no entity '{eid}'", f"entities: {', '.join(sorted(st.entities)[:LIMIT]) or '(none)'}")
    return st.entities[eid]


def children(st, eid): return [x["id"] for x in st.entities.values() if x["parent"] == eid]


def ancestors(st, eid):
    out = []; p = need(st, eid)["parent"]
    while p is not None and p in st.entities and p not in out:
        out.append(p); p = st.entities[p]["parent"]
    return out


def descendants(st, eid):
    need(st, eid); out = []; todo = children(st, eid)
    while todo:
        x = todo.pop(0); out.append(x); todo = children(st, x) + todo
    return out


def parts(st, eid, kind=None):
    return [x for x in descendants(st, eid) if kind is None or st.entities[x]["kind"] == kind]


def walk(st, *path):
    """check a chain of entities is a real parent-to-descendant path; returns the path or raises"""
    for a, b in zip(path, path[1:]):
        if a not in ancestors(st, b): raise BadOp(f"'{b}' is not a part of '{a}'", f"parts of {a}: {', '.join(parts(st, a))}")
    return list(path)


def tree(st, root=None):
    def node(i):
        e = st.entities[i]; n = sum(len(v) > 0 and any(l["entity"] == i for l in v) for v in st.links.values())
        return {"id": i, "kind": e["kind"], "items": n, "material": e["material"], "children": [node(c) for c in children(st, i)]}
    if root is not None: need(st, root); return node(root)
    return [node(i) for i, e in st.entities.items() if e["parent"] is None or e["parent"] not in st.entities]


def _index(st):
    idx = {}
    for zl, L in enumerate(st.layers):
        for zi, it in enumerate(L.items): idx.setdefault(it["id"], []).append((L, it, (zl, zi)))
    return idx


def _entry(L, it, z, link=None):
    return {"item": it["id"], "layer": L.name, "item_kind": it.get("kind"), "entity": link["entity"] if link else None, "role": link["role"] if link else None,
            "owner": link["owner"] if link else None, "z": list(z)}


def items_of(st, eid, role=None, deep=True):
    """the marks depicting an entity (and its parts when deep), bottom to top. role: one name or a list"""
    need(st, eid)
    want = {eid} | (set(descendants(st, eid)) if deep else set())
    roles = None if role is None else ({role} if isinstance(role, str) else set(role))
    idx = _index(st); out = []
    for iid, links in st.links.items():
        for l in links:
            if l["entity"] in want and (roles is None or l["role"] in roles):
                out += [_entry(L, it, z, l) for L, it, z in idx.get(iid, [])]
    return sorted(out, key=lambda x: x["z"])


def dangling_links(st):
    idx = _index(st)
    return [l for iid, links in st.links.items() if iid not in idx for l in links]


def entity_of(st, item):
    """every entity an item depicts"""
    return [dict(l) for l in st.links.get(item, [])]


def owner_of(st, item):
    """whose surface a mark lies on: {item, entity, role}. A shade clipped to an arm reports that arm."""
    links = st.links.get(item, [])
    if not links:
        for L in st.layers:
            for it in L.items:
                m = it.get("_mark") or {}
                if it["id"] == item and m.get("owner"): return {"item": m["owner"], "entity": _item_entity(st, m["owner"]), "role": m.get("role")}
        return None
    l = links[0]; own = l["owner"]
    if own is None: return {"item": None, "entity": l["entity"], "role": l["role"]}
    if own in st.entities: return {"item": None, "entity": own, "role": l["role"]}
    return {"item": own, "entity": _item_entity(st, own) or l["entity"], "role": l["role"]}


def _item_entity(st, item):
    links = st.links.get(item, [])
    return links[0]["entity"] if links else None


def shades_of(st, ref):
    """the shadow marks owned by an entity (deep) or lying on one item"""
    if ref in st.entities: return items_of(st, ref, SHADE_ROLES)
    idx = _index(st); out = []
    for iid, links in st.links.items():
        for l in links:
            if l["owner"] == ref and l["role"] in SHADE_ROLES: out += [_entry(L, it, z, l) for L, it, z in idx.get(iid, [])]
    return sorted(out, key=lambda x: x["z"])


def relations(st, a=None, rel=None, b=None):
    return [dict(r) for r in st.relations if (a is None or r["a"] == a) and (rel is None or r["rel"] == rel) and (b is None or r["b"] == b)]


def attachments(st, eid):
    """attachment, support, contact: what this entity hangs on (out) and what hangs on it (in)"""
    need(st, eid); out = []
    for r in st.relations:
        if r["rel"] not in ATTACHMENT_RELS: continue
        if r["a"] == eid: out.append({"dir": "out", "rel": r["rel"], "other": r["b"], "params": r["params"]})
        elif r["b"] == eid: out.append({"dir": "in", "rel": r["rel"], "other": r["a"], "params": r["params"]})
    return out


def material_of(st, eid):
    """inherited down the parent chain: a sleeve with no material of its own is its garment's"""
    e = need(st, eid)
    if e["material"] is not None: return e["material"]
    for p in ancestors(st, eid):
        if st.entities[p]["material"] is not None: return st.entities[p]["material"]
    return None


def landmarks(st, eid, deep=False):
    """named structural points, resolved now, so anchors moved by an amended op are current. An entity's `landmarks` is
    {name: [x, y] | "@anchor"} or an anchor prefix "fig.kai" (every anchor under it). A missing anchor reads as null."""
    def own(e):
        lm = e.get("landmarks")
        if isinstance(lm, str):
            pre = lm.lstrip("@").rstrip(".") + "."
            return {k[len(pre):]: [round(v[0], 2), round(v[1], 2)] for k, v in st.anchors.items() if k.startswith(pre)}
        out = {}
        for k, v in (lm or {}).items():
            if isinstance(v, str):
                p = st.anchors.get(v.lstrip("@")); out[k] = [round(p[0], 2), round(p[1], 2)] if p is not None else None
            else: out[k] = list(v)
        return out
    out = own(need(st, eid))
    if deep:
        for d in descendants(st, eid):
            out.update({f"{d}:{k}": v for k, v in own(st.entities[d]).items()})
    return out


# ---- geometry
def _pieces(it):
    return [(p[0], p[2] if len(p) > 2 else 1.0) for p in (it.get("pieces") or []) if p[0] is not None and not p[0].is_empty]


def item_geom(it):
    """what the item paints, or the geometry it holds when it paints nothing"""
    ps = _pieces(it)
    if ps: return unary_union([g for g, _ in ps])
    return it.get("geom")


def geometry_of(st, eid, role=None, deep=True):
    idx = _index(st); gs = []
    for e in items_of(st, eid, role, deep):
        for L, it, _ in idx.get(e["item"], []):
            if L.name == e["layer"]:
                g = item_geom(it)
                if g is not None and not g.is_empty: gs.append(g)
    return unary_union(gs) if gs else None


def _surface(st, eid):
    return geometry_of(st, eid, role=BASE_ROLES, deep=False) or geometry_of(st, eid, deep=False) or geometry_of(st, eid)


def occluders(st, eid, frame=None):
    """which entities are painted over this entity's own surface (per item z order, opaque pieces only), biggest first"""
    import render as R
    need(st, eid); s = _surface(st, eid)
    if s is None or s.is_empty: return {"entity": eid, "surface_area": 0, "visible_share": None, "occluders": []}
    own = {eid} | set(descendants(st, eid)) | set(ancestors(st, eid))
    mine = items_of(st, eid, deep=False); z0 = min(e["z"] for e in mine) if mine else [0, 0]
    tally = {}; cover = []
    for zl, L in enumerate(st.layers):
        if not R.visible_on(L, frame) or L.opacity < .99 or L.blend != "normal": continue
        for zi, it in enumerate(L.items):
            if [zl, zi] <= z0 or not _pieces(it): continue
            links = st.links.get(it["id"], [])
            if links and links[0]["entity"] in own: continue
            if links and links[0]["role"] not in BASE_ROLES: continue     # shading rides on a form; it does not hide one
            g = unary_union([g for g, o in _pieces(it) if o >= .99] or [Point(0, 0).buffer(0)])
            hit = g.intersection(s)
            if hit.is_empty or hit.area < .01: continue
            key = links[0]["entity"] if links else None
            t = tally.setdefault(key, {"entity": key, "items": [], "area": 0.0})
            t["items"].append(it["id"]); t["area"] += hit.area; cover.append(hit)
    vis = s.difference(unary_union(cover)).area / s.area if cover else 1.0
    rows = sorted(tally.values(), key=lambda t: -t["area"])
    for t in rows: t["area"] = round(t["area"], 1); t["items"] = t["items"][:LIMIT]
    return {"entity": eid, "surface_area": round(s.area, 1), "visible_share": round(vis, 3), "occluders": rows}


# ===================================================================== what made this?
def provenance(st, L, it):
    m = it.get("_mark")
    if not m: return None
    ops = st.scene_state["ops"]
    out = {"op": m["op"], "kind": m["kind"], "label": (ops.get(m["op"]) or {}).get("label"), "via": m["via"], "sub_index": m["sub"], "changed": m["changed"]}
    for k in ("depends", "cause"):
        if m.get(k) is not None: out[k] = m[k]
    done = {c["op"] for c in m["changed"]} | {m["op"]}
    maybe = [o for o in st.scene_state["layer_ops"].get(L.name, []) if o["seq"] > m["seq"] and o["op"] not in done and not (ops.get(o["op"]) or {}).get("writes")]
    if maybe: out["possibly_changed_by"] = [{"op": o["op"], "kind": o["kind"]} for o in maybe[-8:]]
    return out


def _describe(st, L, it, z):
    links = st.links.get(it["id"], [])
    d = _entry(L, it, z, links[0] if links else None)
    if len(links) > 1: d["also"] = [l["entity"] for l in links[1:]]
    if it.get("name"): d["region_name"] = it["name"]
    d["produced_by"] = provenance(st, L, it)
    return d


def _mask_on(L, st, x, y):
    if L.mask is None: return True
    px, py = int(x * st.ppu), int(y * st.ppu)
    if 0 <= py < L.mask.shape[0] and 0 <= px < L.mask.shape[1]: return bool(L.mask[py, px] >= .5)
    return False


def explain(st, at=None, box=None, region=None, item=None, op=None, frame=None, include_hidden=False, limit=LIMIT):
    """What produced this? One of: at=[x, y], box=[x, y, w, h], region=REF (anything ops.region_of takes), item=ID, op=OP_ID.
    Hits run top to bottom. At a point `visible` is false below the first opaque mark; for an area each hit gets area and
    visible_area. Layer masks are honoured at a point only. Raster hits name the ops on that layer."""
    import render as R
    if op is not None:
        rec = st.scene_state["ops"].get(op)
        if rec is None: raise BadOp(f"no applied op '{op}'", "use a full id from `easel.py log DOC`")
        idx = _index(st)
        return {"query": {"op": op}, "op": rec, "items": [_describe(st, L, it, z) for iid in rec["writes"] for L, it, z in idx.get(iid, [])][:limit]}
    if item is not None:
        hits = _index(st).get(item)
        if not hits: raise BadOp(f"no item '{item}'", "ids are listed by `easel.py layers DOC`")
        return {"query": {"item": item}, "items": [_describe(st, L, it, z) for L, it, z in hits]}
    subject = None; q = None
    if at is not None: q = Point(float(at[0]), float(at[1]))
    elif box is not None: x, y, w, h = [float(v) for v in box]; q = _box(x, y, x + w, y + h)
    elif region is not None:
        import ops as OPS
        q = OPS.region_of(st, region)
        name = region.rpartition(":")[2] if isinstance(region, str) else None
        if name: subject = [_describe(st, L, it, (zl, zi)) for zl, L in enumerate(st.layers) for zi, it in enumerate(L.items) if it["id"] == name or it.get("name") == name]
    if q is None: raise BadOp("explain needs at, box, region, item or op", "e.g. explain(st, at=[120, 88])")
    point = q.geom_type == "Point"; qb = q.bounds
    hits = []; blocked = False; covered = None
    for zl in range(len(st.layers) - 1, -1, -1):
        L = st.layers[zl]
        if not include_hidden and not R.visible_on(L, frame): continue
        solid_layer = L.opacity >= .99 and L.blend == "normal" and not L.clip
        if L.px is not None and (not point or _mask_on(L, st, q.x, q.y)):
            x0, y0, x1, y1 = [int(v * st.ppu) for v in qb]
            a = L.px[max(0, y0):max(y0 + 1, y1 + 1), max(0, x0):max(x0 + 1, x1 + 1), 3]
            if a.size and float(a.max()) > .02:
                opaque = float(a.min()) >= .99 and solid_layer
                ops = st.scene_state["ops"]
                h = {"layer": L.name, "raster": True, "attribution": "layer", "alpha": round(float(a.mean()), 3), "visible": not blocked,
                     "produced_by": [dict(o, entity=(ops.get(o["op"]) or {}).get("entity")) for o in st.scene_state["layer_ops"].get(L.name, [])[-8:]]}
                hits.append(h); blocked = blocked or (point and opaque)
        if point and not _mask_on(L, st, q.x, q.y): continue
        for zi in range(len(L.items) - 1, -1, -1):
            it = L.items[zi]; ps = _pieces(it)
            if not ps: continue
            if point:
                inside = [o for g, o in ps if g.bounds[0] <= q.x <= g.bounds[2] and g.bounds[1] <= q.y <= g.bounds[3] and g.covers(q)]
                if not inside: continue
                d = _describe(st, L, it, (zl, zi)); d["visible"] = not blocked; hits.append(d)
                if solid_layer and max(inside) >= .99: blocked = True
            else:
                bs = unary_union([g for g, _ in ps]); b = bs.bounds
                if b[2] < qb[0] or b[0] > qb[2] or b[3] < qb[1] or b[1] > qb[3]: continue
                g = bs.intersection(q)
                if g.is_empty or g.area < .01: continue
                d = _describe(st, L, it, (zl, zi)); d["area"] = round(g.area, 1)
                seen_part = g if covered is None else g.difference(covered)
                d["visible_area"] = round(seen_part.area, 1); d["visible"] = seen_part.area >= .01; hits.append(d)
                opq = [x for x, o in ps if o >= .99]
                if solid_layer and opq:
                    c = unary_union(opq).intersection(q); covered = c if covered is None else covered.union(c)
    out = {"query": {k: v for k, v in (("at", at), ("box", box), ("region", region)) if v is not None}, "top": next((h for h in hits if h["visible"]), None),
           "n_hits": len(hits), "hits": hits[:limit]}
    if subject is not None: out["subject"] = subject
    return out


def summary(st):
    kinds = {}
    for e in st.entities.values(): kinds[e["kind"]] = kinds.get(e["kind"], 0) + 1
    return {"entities": len(st.entities), "kinds": kinds, "linked_items": len(st.links), "relations": len(st.relations),
            "stubs": [e["id"] for e in st.entities.values() if e["stub"]], "dangling_links": len(dangling_links(st))}


QUERIES = {"tree": lambda st, e: tree(st, e), "parts": lambda st, e: parts(st, e), "items": lambda st, e: items_of(st, e), "shades": shades_of,
           "landmarks": lambda st, e: landmarks(st, e, deep=True), "attachments": attachments, "relations": lambda st, e: relations(st, a=e) + relations(st, b=e),
           "material": material_of, "occluders": lambda st, e: occluders(st, e), "protected": lambda st, e: is_protected(st, e)[0], "ancestors": ancestors}


def query(st, name, ref):
    """one read for the CLI and MCP: `tree` with no ref lists the forest; `owner` and `entity_of` take an item id"""
    if name == "owner": return owner_of(st, ref)
    if name == "entity_of": return entity_of(st, ref)
    if name not in QUERIES: raise BadOp(f"unknown scene query '{name}'", f"one of: {', '.join(sorted(QUERIES))}, owner, entity_of")
    if ref is None and name != "tree": raise BadOp(f"scene query '{name}' needs --entity", "see `easel.py scene DOC` for the entity tree")
    return QUERIES[name](st, ref)
