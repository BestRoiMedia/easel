"""depend: what each op read and wrote, and what that means when an earlier op changes.

Observation (every replay, every root op; recipes count as one op):
  reads   recorded by the state accessors while the op runs (core.TRACE):
          item:ID (find_item, region_of, shape refs) | content:LAYER (iterating a layer's items or reading its pixels; content:* = the
          whole picture) | pal:NAME | anchor:NAME | ruler:NAME | doll:NAME | light | weights | active | frame
  writes  found by comparing before and after the op, so a handler cannot forget to declare one:
          item:ID (made, regenerated or changed in place) | content:LAYER | pal:NAME | anchor:NAME | ruler:NAME | doll:NAME | light | weights
          | active | frame | lock | timeline | layer:NAME (created or deleted) | fig:NAME
  Stored per op in st.scene_state["ops"][op id]["res"] = {"r": [...], "w": [...], "gone": [...]}; the scene's "writes"/"gone" are left as they were.

Propagation (`update`): only ops downstream of the changed op are re-executed; unaffected ops are copied from the old final state ("grafted"),
in log order, so the result is what a full replay gives. It runs on a transaction branch (core.Doc.begin); a full replay then verifies it, and only
a passing update moves the branch pointer. On failure nothing has reached the disk. Honest limits: reads made through a module that bypasses
these accessors are not seen, and a reader of a whole layer re-runs when anything in that layer changes, even if the pixels it used did not.
`affected` is therefore an upper bound on what MAY change; the impact report (items, pixels) measures what DID.
"""
import copy, hashlib, json, os, time
import numpy as np
import core
from core import BadOp

SCALARS = ("light", "lock", "active", "frame", "timeline")
NAMED = ("palette", "anchors", "rulers", "dolls")
PREFIX = {"palette": "pal", "anchors": "anchor", "rulers": "ruler", "dolls": "doll"}
LEAK_MIN_AREA = 1.5     # estimated: drawing units squared; below this a clip difference is antialias-scale noise
LEAK_REL = 0.02         # estimated: fraction of the item's own area that may newly fall outside its owner
BODY_PART_FORM = ("scale", "muscle", "fat", "flex")   # a body_part's own form numbers: these go to the body op's "parts" table (handlers/anatomy.py)


# ===================================================================== observation
def _fp(L):
    """identity of each item's generated parts: identity, not value, so this costs nothing and sees in-place replacement"""
    return {it["id"]: (it, it.get("geom"), it.get("pieces"), it.get("centre"), it.get("color"), it.get("curve")) for it in core.raw_items(L)}


def _scalars(st):
    d = st.__dict__
    out = {k: d.get("_" + k, d.get(k)) for k in SCALARS}
    out["weights"] = dict(d["_weights"])
    for k in NAMED: out[k] = dict(dict.items(d[k]))
    for k in ("figures", "portraits"): out[k] = dict(d.get(k) or {})
    return out


def obs_begin(st):
    cache = st.__dict__.setdefault("_obs_fp", {})
    before = {}
    for L in st.layers:
        c = cache.get(L.name)
        if c is None or c[0] != L.version: cache[L.name] = c = (L.version, _fp(L))
        before[L.name] = c
    token = (core.TRACE, before, _scalars(st), set())
    core.TRACE = token[3]
    return token


def obs_end(st, token, rid, kind, ok):
    prev, before, sc0, reads = token
    core.TRACE = prev
    if not ok: return
    writes = set(); items = set(); gone = set()
    cache = st.__dict__.setdefault("_obs_fp", {})
    live = set()
    for L in st.layers:
        live.add(L.name)
        c = before.get(L.name)
        if c is not None and c[0] == L.version: continue
        new = _fp(L); old = c[1] if c else {}
        cache[L.name] = (L.version, new)
        if c is None: writes.add("layer:" + L.name)
        if c is not None or new or L._px is not None: writes.add("content:" + L.name)
        for iid, f in new.items():
            o = old.get(iid)
            if o is None or any(a is not b for a, b in zip(f, o)): items.add(iid)
        gone |= set(old) - set(new)
    for name, c in before.items():
        if name not in live:
            writes.add("layer:" + name); writes.add("content:" + name); gone |= set(c[1]); cache.pop(name, None)
    everywhere = {it["id"] for L in st.layers for it in core.raw_items(L)}
    gone -= everywhere
    sc1 = _scalars(st)
    for k in SCALARS:
        if sc0[k] != sc1[k]: writes.add(k)
    if sc0["weights"] != sc1["weights"]: writes.add("weights")
    for k in NAMED:
        a, b = sc0[k], sc1[k]
        writes |= {f"{PREFIX[k]}:{n}" for n in set(a) | set(b) if a.get(n) != b.get(n) or (n in a) != (n in b)}
    for k in ("figures", "portraits"):
        writes |= {f"fig:{n}" for n, v in sc1[k].items() if sc0[k].get(n) is not v}
    writes |= {"item:" + i for i in items} | {"item:" + i for i in gone}
    ss = st.scene_state
    rec = ss["ops"].setdefault(rid, {"op": kind, "writes": [], "gone": [], "layers": []})
    rec["res"] = {"r": sorted(reads), "w": sorted(writes), "gone": sorted(gone)}   # scene's own writes/gone keep their meaning


def res_of(st, rid):
    """(reads, writes) of an op from the last observation, or None when it was not observed"""
    rec = st.scene_state["ops"].get(rid)
    if not rec or "res" not in rec: return None
    return set(rec["res"]["r"]), set(rec["res"]["w"])


# ===================================================================== the closure
def _conflict(r, dirty):
    """does reading `r` see something in `dirty`?"""
    return r in dirty or (r == "content:*" and any(d.startswith("content:") for d in dirty))


def _edges(reads, dirty):
    return any(_conflict(r, dirty) for r in reads)


def plan(st, window, target_rw=None):
    """window = effective records from the target on (old ids). -> dict(affected=set of ids downstream of the target, run=set
    of ids to execute, reason)."""
    if not window: return {"affected": set(), "run": set(), "mode": "partial"}
    rw = {}
    for r in window:
        x = res_of(st, r["id"])
        if x is None: return {"affected": {r["id"] for r in window}, "run": {r["id"] for r in window}, "mode": "full", "reason": f"op {r['id']} was never observed"}
        rw[r["id"]] = x
    tid = window[0]["id"]
    if target_rw is not None:     # the changed op may read/write other things now
        rw[tid] = (rw[tid][0] | target_rw[0], rw[tid][1] | target_rw[1])
    affected = {tid}; dirty = set(rw[tid][1]); parents = {tid: None}; why = {}
    for r in window[1:]:
        i = r["id"]; reads, writes = rw[i]
        hit = next((res for res in sorted(reads) if _conflict(res, dirty)), None)
        if hit is None:   # a later writer of the same item/scalar must re-run too (its input changed under it)
            hit = next((w for w in sorted(writes) if w in dirty and not w.startswith("content:") and not w.startswith("layer:")), None)
        if hit is not None:
            affected.add(i); why[i] = hit; dirty |= writes
            parents[i] = next((p for p in reversed(list(parents)) if hit in rw[p][1]), tid)
    # execution set: affected ops plus any earlier op whose result cannot be grafted because several ops write the same thing
    run = set(affected); order = [r["id"] for r in window]
    writers = {}
    for i in order:
        for w in rw[i][1]:
            if not w.startswith("content:") or _is_raster(w, st): writers.setdefault(w, []).append(i)
    # a graft copies an item's FINAL value, so an item written twice must be really executed for anyone who reads the layer between the two writes
    multi = {w for w, ws in writers.items() if w.startswith("item:") and len(ws) >= 2}
    rewritten = {i for i in order if rw[i][1] & multi}
    changed = True
    while changed:
        changed = False
        for pos, i in enumerate(order):
            if i not in run: continue
            for res in rw[i][0] | rw[i][1]:
                ws = writers.get(res) or []
                if len(ws) < 2: continue
                for a in ws:
                    if a != i and order.index(a) < pos and a not in run: run.add(a); changed = True
            whole = [r_ for r_ in rw[i][0] if r_.startswith("content:")]
            if whole:
                for a in order[:pos]:
                    if a in rewritten and a not in run and ("content:*" in whole or any(r_ in rw[a][1] for r_ in whole)): run.add(a); changed = True
    return {"affected": affected, "run": run, "mode": "partial", "dirty": dirty, "why": why, "parents": parents, "rw": rw}


def _is_raster(res, st):
    L = st.layer(res.split(":", 1)[1], required=False)
    return L is not None and L.kind == "raster"


def path_to(p, rid):
    """the dependency chain from the changed op down to rid, for error messages"""
    if not p or rid not in p.get("parents", {}): return [rid]
    out = [rid]
    while p["parents"].get(out[-1]) is not None: out.append(p["parents"][out[-1]])
    return out[::-1]


def describe(rec, why=None):
    o = rec["op"]
    d = {"id": rec["id"], "op": o.get("op")}
    for k in ("label", "id", "name", "layer"):
        if k in o: d[{"id": "item"}.get(k, k)] = o[k]
    if why: d["because"] = why
    return d


# ===================================================================== partial replay
def graft(st, old, writes, gone):
    """copy into `st` what an unaffected op made, from the old final state, in log order"""
    for w in sorted(writes):
        kind, _, name = w.partition(":")
        if kind == "item":
            try:
                with core.untraced(): Ls, it = old.find_item(name)
            except BadOp: continue   # a later op removed it; it is in that op's gone list
            L = st.layer(Ls.name, required=False)
            if L is None: raise _Fallback(f"layer {Ls.name} missing")
            _put(L, it)
        elif kind == "content":
            L = st.layer(name, required=False); Lo = old.layer(name, required=False)
            if L is None or Lo is None: continue
            if Lo.kind not in core.VECTOR_KINDS:
                L._px = Lo._px; L.mask = Lo.mask; L.meta = Lo.meta; L.touch()
    for iid in gone:
        for L in st.layers:
            for it in list(core.raw_items(L)):
                if it["id"] == iid: list.remove(L.items, it); L.touch()


def _put(L, it):
    for i, x in enumerate(core.raw_items(L)):
        if x["id"] == it["id"]:
            if x is not it: list.__setitem__(L.items, i, it); L.touch()
            return
    L.items.append(it); L.touch()


class _Fallback(Exception): pass


def partial_replay(doc, base, old_st, pairs, plan_):
    """pairs = [(old record, new record)] of the window. Returns the new state, per-op problems and counts; a BadOp names the op that broke."""
    import ops as OPS
    st = base; problems = []; ran = grafted = 0
    st.replaying = True
    try:
        for old, new in pairs:
            i = old["id"]
            if i in plan_["run"] or not _graftable(plan_["rw"].get(i), old_st):
                st.op_problems = []
                try: OPS.apply(st, new["op"], new["id"])
                except BadOp as e:
                    raise _Broken(i, new, e) from None
                problems += [dict(p, op=new["id"]) for p in st.op_problems]; ran += 1
            else:
                r = old_st.scene_state["ops"].get(i, {}).get("res", {})
                graft(st, old_st, plan_["rw"][i][1], r.get("gone", [])); grafted += 1
    finally:
        st.replaying = False
    return st, problems, ran, grafted


def _graftable(rw, old_st):
    """only ops whose whole output is drawn content are grafted; layer creation/deletion and settings (layer, light, note...) just run"""
    if rw is None or any(w.startswith("layer:") for w in rw[1]): return False
    return any(w.startswith("item:") or (w.startswith("content:") and _is_raster(w, old_st)) for w in rw[1])


class _Broken(Exception):
    def __init__(self, oldid, rec, err): self.oldid = oldid; self.rec = rec; self.err = err


# ===================================================================== comparing states: fingerprints and impact
def _g(g):
    if g is None: return ""
    try: return hashlib.sha1(g.wkb).hexdigest()[:16]
    except Exception: return str(g)[:64]


def item_hash(it):
    h = hashlib.sha1()
    h.update(_g(it.get("geom")).encode())
    for p in it.get("pieces") or []: h.update(_g(p[0]).encode() + str(p[1:]).encode())
    for c in it.get("centre") or []: h.update(str(c).encode())
    h.update(str(it.get("color")).encode())
    return h.hexdigest()[:16]


def fingerprint(st):
    """content of a state, comparable across replays: layers, item hashes (in z-order), raster pixels, palette, light"""
    out = {"layers": [L.name for L in st.layers], "items": {}, "px": {}, "pal": json.dumps(st.palette, sort_keys=True), "light": list(st.__dict__["_light"])}
    with core.untraced():
        for L in st.layers:
            out["items"][L.name] = [(it["id"], item_hash(it)) for it in core.raw_items(L)]
            if L.kind not in core.VECTOR_KINDS and L._px is not None:
                out["px"][L.name] = hashlib.sha1(np.ascontiguousarray(L._px).tobytes()).hexdigest()[:16]
    return out


def fp_diff(a, b):
    """the layers where two fingerprints differ"""
    out = [] if a["layers"] == b["layers"] else ["(layer list)"]
    for n in sorted(set(a["items"]) | set(b["items"])):
        if a["items"].get(n) != b["items"].get(n) or a["px"].get(n) != b["px"].get(n): out.append(n)
    if a["pal"] != b["pal"]: out.append("(palette)")
    if a["light"] != b["light"]: out.append("(light)")
    return out


def _render(st):
    import render as R
    return R.composite(st)


def pixel_impact(old, new, out_png=None):
    """the actual change on the canvas: changed pixel count, bounding box in drawing units, and a mask image when asked"""
    a = _render(old); b = _render(new)
    if a.shape != b.shape: return {"pixels": -1, "bbox": None}, None
    m = (np.abs(a - b).max(axis=2) > (1.5 / 255.0))
    n = int(m.sum()); box = None
    if n:
        ys, xs = np.where(m); p = float(new.ppu)
        box = [round(float(xs.min()) / p, 1), round(float(ys.min()) / p, 1), round(float(xs.max() - xs.min() + 1) / p, 1), round(float(ys.max() - ys.min() + 1) / p, 1)]
    if out_png:
        from PIL import Image
        os.makedirs(os.path.dirname(out_png), exist_ok=True)
        Image.fromarray((m * 255).astype(np.uint8)).save(out_png)
    return {"pixels": n, "bbox": box, "fraction": round(n / float(m.size), 5)}, m


def impact(old, new, plan_=None, pixels=True, out_png=None):
    """what actually changed between two states: items by layer, entities, pixels"""
    fa, fb = fingerprint(old), fingerprint(new)
    changed = []; added = []; removed = []; layers = set()
    for n in sorted(set(fa["items"]) | set(fb["items"])):
        ia, ib = dict(fa["items"].get(n, [])), dict(fb["items"].get(n, []))
        if ia != ib or fa["px"].get(n) != fb["px"].get(n): layers.add(n)
        changed += [i for i in ia if i in ib and ia[i] != ib[i]]
        added += [i for i in ib if i not in ia]; removed += [i for i in ia if i not in ib]
    ent = set()
    for iid in changed + added + removed:
        for l in new.links.get(iid, []) or old.links.get(iid, []): ent.add(l["entity"])
    r = {"items_changed": changed, "items_added": added, "items_removed": removed, "layers": sorted(layers), "entities": sorted(ent)}
    if plan_ is not None:
        r["counts"] = {"changed": len(changed), "added": len(added), "removed": len(removed), "ops_affected": len(plan_["affected"]), "ops_rerun": len(plan_["run"])}
    if pixels: r["pixels"], r["mask"] = pixel_impact(old, new, out_png)
    return r


# ===================================================================== graphs, cycles, broken references
def declared_edges(st):
    """edges declared by annotations and relations: item -> what it says it depends on; entity -> what it follows/attaches to"""
    edges = {}
    for L in st.layers:
        for it in core.raw_items(L):
            m = it.get("_mark") or {}
            deps = list(m.get("depends") or [])
            if m.get("owner"): deps.append(m["owner"])
            if deps: edges.setdefault(it["id"], []).extend(deps)
    for r in st.relations:
        if r.get("rel") in ("attached_to", "supported_by", "follows", "holds", "worn_by"):
            edges.setdefault(r["a"], []).append(r["b"])
    return edges


def find_cycle(edges):
    """first cycle in a {node: [deps]} graph, as a node path that starts and ends on the same node, or None"""
    WHITE, GREY, BLACK = 0, 1, 2
    colour = {}
    for start in list(edges):
        if colour.get(start): continue
        stack = [(start, iter(edges.get(start, [])))]; path = [start]; colour[start] = GREY
        while stack:
            node, it = stack[-1]
            for nxt in it:
                c = colour.get(nxt, WHITE)
                if c == GREY: return path[path.index(nxt):] + [nxt]
                if c == WHITE:
                    colour[nxt] = GREY; path.append(nxt); stack.append((nxt, iter(edges.get(nxt, [])))); break
            else:
                colour[node] = BLACK; stack.pop(); path.pop()
    return None


def graph_report(st):
    """every cycle and broken reference in a document's dependency graph, each with its path"""
    edges = declared_edges(st)
    known = {it["id"] for L in st.layers for it in core.raw_items(L)} | set(st.entities)
    problems = []
    cyc = find_cycle(edges)
    if cyc: problems.append({"code": "DEP_CYCLE", "where": cyc[0], "detail": "dependency cycle: " + " -> ".join(cyc), "fix": "remove one of these dependencies", "severity": "FAIL", "path": cyc})
    for node, deps in sorted(edges.items()):
        for d in deps:
            if d not in known:
                problems.append({"code": "DEP_BROKEN_REF", "where": node, "detail": f"{node} depends on '{d}', which does not exist", "fix": f"re-create '{d}' or remove the dependency from {node}", "severity": "WARN", "path": [node, d]})
    return problems


def op_graph(st, recs):
    """op -> ops it read from (the nearest earlier writer of each resource)"""
    last = {}; g = {}
    for r in recs:
        rw = res_of(st, r["id"])
        if rw is None: continue
        reads, writes = rw
        g[r["id"]] = sorted({last[x] for x in reads if x in last})
        for w in writes: last[w] = r["id"]
    return g


def verify_relationships(old, new):
    """after an update, every item with an owner must still sit on that owner: a shade that leaks past its owner or has pieces floating away from it is a failed edit"""
    problems = []
    def own(st):
        out = {}
        for L in st.layers:
            for it in core.raw_items(L):
                o = (it.get("_mark") or {}).get("owner")
                if o and it.get("pieces"): out[it["id"]] = (it, o)
        return out
    a = own(old); b = own(new)
    from shapely.ops import unary_union
    def geom(st, iid):
        try: L, x = st.find_item(iid)
        except BadOp: return None
        return x.get("geom") if x.get("geom") is not None else unary_union([p[0] for p in x["pieces"]])
    for iid, (it, owner) in b.items():
        g = geom(new, owner)
        if g is None:
            problems.append({"code": "DEP_BROKEN_REF", "where": iid, "detail": f"owner '{owner}' of {iid} no longer exists", "fix": "update the owner or drop its dependents", "severity": "FAIL", "path": [iid, owner]}); continue
        mine = unary_union([p[0] for p in it["pieces"] if p[2] > 0.02]) if any(p[2] > 0.02 for p in it["pieces"]) else None
        if mine is None or mine.is_empty: continue
        try:
            leak = mine.difference(g.buffer(0.6)).area
        except Exception:
            continue
        leak0 = 0.0
        if iid in a:
            g0 = geom(old, a[iid][1])
            m0 = unary_union([p[0] for p in a[iid][0]["pieces"] if p[2] > 0.02]) if a[iid][0].get("pieces") else None
            if g0 is not None and m0 is not None and not m0.is_empty:
                try: leak0 = m0.difference(g0.buffer(0.6)).area
                except Exception: leak0 = 0.0
        if leak > max(LEAK_MIN_AREA, leak0 + LEAK_REL * mine.area):
            problems.append({"code": "DEP_LEAK", "where": iid, "detail": f"{iid} now spills {leak:.1f} sq units past its owner {owner} (was {leak0:.1f})", "fix": "the owner moved further than the dependent can follow; change them together", "severity": "FAIL", "path": [owner, iid]})
        if hasattr(mine, "geoms") and it.get("kind") != "region":
            far = [p for p in mine.geoms if p.area > LEAK_MIN_AREA and p.distance(g) > 2.0]
            if far:
                problems.append({"code": "DEP_DETACHED", "where": iid, "detail": f"{len(far)} piece(s) of {iid} float away from owner {owner}", "fix": "regenerate the dependent", "severity": "FAIL", "path": [owner, iid]})
    return problems


# ===================================================================== target resolution
def resolve_target(doc, st, spec):
    """-> (op record id to rewrite, new op, how the target was addressed)"""
    target = spec.get("target"); setp = spec.get("set")
    if not isinstance(target, str) or not target: raise BadOp("update needs \"target\": an item id or an op id", '{"op": "update", "target": "arm_shade", "set": {...}}')
    if not isinstance(setp, dict) or not setp: raise BadOp("update needs \"set\": the parameters to change", '{"op": "update", "target": "...", "set": {"fill": "brass"}}')
    import ops as OPS
    item = None
    with core.untraced():
        for L in st.layers:
            for it in core.raw_items(L):
                if it["id"] == target: item = it
    if item is None:   # an op id, a unique prefix, or a label
        by_id = [r["id"] for r in doc.chain() if r["op"].get("id") == target and r["op"].get("op") != "update"]     # an op's own "id" (a material_pass, a light_pass) names it without a label (tool_findings 7)
        if by_id: return by_id[-1], OPS.merge(doc.records[by_id[-1]]["op"], setp), "op_id"
        try: rid = doc.resolve(target)
        except BadOp:
            raise BadOp(f"update: no item or op '{target}'", "use an item id from `easel.py layers DOC` or an op id from `easel.py log DOC`")
        if rid is None: raise BadOp("update: the branch is empty", "draw something first")
        return rid, OPS.merge(doc.records[rid]["op"], setp), "op"
    m = item.get("_mark")
    if not m: raise BadOp(f"update: item '{target}' has no provenance", "update its op by id instead (`easel.py log DOC`)")
    rid = m["op"]; rec = doc.records.get(rid)
    if rec is None: raise BadOp(f"update: op {rid} that drew '{target}' is not on this branch")
    if m.get("via") is None:   # drawn directly by this op
        if rec["op"].get("op") not in ("stroke", "shape", "glow", "outline", "guide") and rec["op"].get("id") != target:
            raise BadOp(f"update: item '{target}' was generated by a {rec['op'].get('op')} op", f"update op {rid} and change its parameters")
        return rid, OPS.merge(rec["op"], setp), "item"
    # drawn by a body_part sub-op of `body`: the body op's "parts" table is the place for a form's own numbers, so body_lines and garments follow; anything else is a sub-op override
    if m.get("via") == "body_part":
        spec_ = item.get("spec") or {}
        part = spec_.get("part")
        if part is None and spec_.get("owner"):       # a shade: its owner names the part
            try:
                with core.untraced(): part = (st.find_item(spec_["owner"])[1].get("spec") or {}).get("part")
            except BadOp: part = None
        form = {k: v for k, v in setp.items() if k in BODY_PART_FORM}; rest = {k: v for k, v in setp.items() if k not in BODY_PART_FORM}
        if part is None or (form and rec["op"].get("op") != "body"):
            raise BadOp(f"update: item '{target}' was drawn by a body_part inside a {rec['op'].get('op')} recipe and names no part", f"update op {rid} and change its parameters")
        op = OPS.merge(rec["op"], {"parts": {part: form}}) if form else copy.deepcopy(rec["op"])
        if rest: op = OPS.merge(op, {"overrides": {target: rest}})
        return rid, op, "body_part"
    # a generated material mark: the pass that made it re-runs. opacity/color/hide are this mark's own numbers and go in the pass's "tweaks"; anything else is a parameter of the pass
    if isinstance(item.get("material"), dict) and rec["op"].get("op") == "material_pass":
        own = {k: v for k, v in setp.items() if k in ("opacity", "color", "hide")}; rest = {k: v for k, v in setp.items() if k not in own}
        return rid, OPS.merge(OPS.merge(rec["op"], {"tweaks": {target: own}}) if own else copy.deepcopy(rec["op"]), rest), "material_pass"
    # drawn by a sub-op of a recipe (portrait): the recipe keeps the change in its overrides
    if m.get("via") not in ("stroke", "shape"):
        raise BadOp(f"update: item '{target}' was drawn by a '{m.get('via')}' inside a {rec['op'].get('op')} recipe", f"update op {rid} and change its parameters")
    op = OPS.merge(rec["op"], {"overrides": {target: setp}})
    return rid, op, "override"


def new_refs(op):
    """item names the op will look up: shape refs, clips, targets, regions"""
    out = set()
    def walk(x):
        if isinstance(x, dict):
            if x.get("type") == "ref" and isinstance(x.get("id"), str): out.add(x["id"])
            if isinstance(x.get("region"), str): out.add(x["region"].rpartition(":")[2])
            for k in ("clip", "target"):
                if isinstance(x.get(k), str): out.add(x[k])
            for v in x.values(): walk(v)
        elif isinstance(x, list):
            for v in x: walk(v)
    walk(op)
    return out


# ===================================================================== the transaction
def _detail_problem(code, where, detail, fix, path, sev="FAIL"):
    return {"code": code, "where": where, "detail": detail, "fix": fix, "severity": sev, "path": path}


def update(doc, spec, dry=False, out_png=None):
    """the propagating edit. -> a result dict (result PASS/WARN/FAIL). Runs in the document's current transaction when there is one (a batch owns its own commit)."""
    t0 = time.time()
    import brief as BR_
    refused = BR_.guard_op(doc, spec, getattr(doc.state(), "entities", None))
    if refused:
        return {"tool": "easel.update", "result": "FAIL", "doc_changed": False, "problems": [{"code": "BRIEF_PROHIBITED", "where": str(spec.get("target")), "detail": refused["detail"], "fix": refused["fix"], "severity": "FAIL"}], "refused_by": refused["refused_by"]}
    own = doc.txn is None
    old_head, old_branch = doc.head, doc.branch
    if own: doc.begin()
    ok = False
    try:
        res = _update(doc, spec, dry, out_png, own)
        ok = res["result"] != "FAIL" and not dry
        return res
    finally:
        res = locals().get("res") or {}
        if own:
            if ok: doc.commit()
            else: doc.rollback()
        elif not ok:   # inside a batch: the batch rolls everything back
            pass
        res.setdefault("seconds", round(time.time() - t0, 2))


def _fail(spec, code, where, detail, fix, path, doc, seconds_from=None):
    return {"tool": "easel.update", "result": "FAIL", "target": spec.get("target"), "head": doc.head, "doc_changed": False,
            "problems": [_detail_problem(code, where, detail, fix, path)], "next_actions": ["the document is unchanged; fix the op and try again"]}


def _update(doc, spec, dry, out_png, own):
    import ops as OPS
    old_st = doc.state()
    rid, new_op, how = resolve_target(doc, old_st, spec)
    old_op = doc.records[rid]["op"]
    if new_op == old_op:
        return {"tool": "easel.update", "result": "PASS", "target": spec["target"], "head": doc.head, "doc_changed": False, "impact": {}, "problems": [],
                "next_actions": ["nothing to do: the op already has these values"]}
    if not spec.get("force"):
        prot = _protected(old_st, spec["target"], rid)
        if prot: return _fail(spec, "PROTECTED_EDIT", spec["target"], f"this update would change '{prot[0]}' of protected entity '{prot[1]}'", "lift the protection first, or send \"force\": true", [rid], doc)
    eff, undone = doc.effective()
    if rid in undone: raise BadOp(f"update: op {rid} is undone", f"redo it first: easel.py redo {doc.path} {rid}")
    ids = [r["id"] for r in eff]
    if rid not in ids: raise BadOp(f"update: op {rid} is not on branch {doc.branch}")
    w0 = ids.index(rid)
    window_old = eff[w0:]
    # 1 static checks before anything runs: a reference to something the op cannot see yet is a cycle or a forward reference
    head0 = doc.head
    base = _base(doc, rid, eff, w0, head0)
    known_before = {it["id"] for L in base.layers for it in core.raw_items(L)}
    known_after = {it["id"] for L in old_st.layers for it in core.raw_items(L)}
    plan0 = plan(old_st, window_old)
    for ref in sorted(new_refs(new_op) - new_refs(old_op)):
        if ref in known_after and ref not in known_before:
            writer = next((r for r in window_old if ("item:" + ref) in (res_of(old_st, r["id"]) or (set(), set()))[1]), None)
            chain = path_to(plan0, writer["id"]) if writer else [rid]
            if writer and writer["id"] in plan0["affected"]:
                names = [rid] + chain[1:] + [rid]
                return _fail(spec, "DEP_CYCLE", spec["target"], f"this edit would make op {rid} read '{ref}', drawn by op {writer['id']} which itself depends on {rid}: cycle " + " -> ".join(names),
                             f"drop the reference to '{ref}' from the edit", names, doc)
            return _fail(spec, "DEP_FORWARD_REF", spec["target"], f"op {rid} would read '{ref}', which is only drawn later by op {writer['id'] if writer else '?'}", "reorder the ops or edit the later op", [rid, writer["id"] if writer else ref], doc)
    # 2 the temporary branch (buffered by the transaction: nothing reaches the disk until commit)
    tmp_old = doc.head
    backup, recs = doc.rewrite(rid, new_op)
    eff_new, _ = doc.effective()
    window_new = eff_new[w0:]
    if len(window_new) != len(window_old):
        return _fail(spec, "DEP_INTERNAL", spec["target"], "the rewritten window has a different length", "report this; the document is unchanged", [rid], doc)
    pairs = list(zip(window_old, window_new))
    # 3 run the changed op once to see what it now reads and writes, then the closure with that added
    plan_ = plan0
    if plan_["mode"] == "partial":
        probe = _base(doc, rid, eff, w0, head0); probe.replaying = True
        try:
            OPS.apply(probe, window_new[0]["op"], window_new[0]["id"])
        except BadOp as e:
            return _broken(spec, doc, window_new[0], rid, plan_, e)
        rw2 = res_of(probe, window_new[0]["id"])
        plan_ = plan(old_st, window_old, rw2)
    # 4 partial replay: execute only what is needed; everything else is carried over
    for attempt in range(3):
        base2 = _base(doc, rid, eff, w0, head0)
        try:
            st, problems, ran, grafted = partial_replay(doc, base2, old_st, pairs, plan_)
        except _Broken as b:
            if plan_["mode"] == "full": return _broken(spec, doc, b.rec, b.oldid, plan_, b.err)
            plan_ = dict(plan_, run={r["id"] for r in window_old}, mode="full"); continue   # a refusal must never rest on a shortcut: confirm with every op really run
        except _Fallback:
            plan_ = dict(plan_, run={r["id"] for r in window_old}, mode="full"); continue
        # the re-run ops may touch more than they used to: widen the closure and go round again
        grown = _grow(plan_, st, old_st, pairs)
        if not grown: break
        plan_ = dict(plan_, run=plan_["run"] | grown, affected=plan_["affected"] | grown)
    png = out_png
    imp = impact(old_st, st, plan_, pixels=True, out_png=png)
    mask = imp.pop("mask")
    probs = [p for p in problems if p.get("severity") == "FAIL"]
    if probs and not spec.get("force"):
        return _fail(spec, probs[0]["code"], probs[0].get("where", spec["target"]), "the edit made an op report a problem: " + probs[0].get("detail", ""), probs[0].get("fix", ""), path_to(plan_, rid), doc)
    rel = verify_relationships(old_st, st)
    bad = [p for p in rel if p["severity"] == "FAIL"]
    if bad and not spec.get("force"):
        return {"tool": "easel.update", "result": "FAIL", "target": spec["target"], "head": tmp_old, "doc_changed": False, "impact": _trim(imp), "problems": rel, "next_actions": ["the document is unchanged; adjust the edit, or send \"force\": true"]}
    ran_info = {"mode": plan_["mode"], "ops_in_window": len(window_old), "ran": ran, "carried_over": grafted}
    affected = [describe(r, plan_.get("why", {}).get(_oldid(pairs, r["id"]))) for r in window_new if _oldid(pairs, r["id"]) in plan_["affected"]]
    res = {"tool": "easel.update", "result": "PASS", "target": spec["target"], "addressed_as": how, "op": rid, "doc": doc.path, "head": old_head_of(doc, dry, tmp_old),
           "dry_run": dry, "replay": ran_info, "affected_ops": [describe(doc.records[window_new[0]["id"]], "changed")] + [a for a in affected if a["id"] != window_new[0]["id"]],
           "impact": _trim(imp), "problems": rel + problems}
    if dry:
        res["doc_changed"] = False
        res["next_actions"] = [f"easel.py update {doc.path} {spec['target']} '{json.dumps(spec['set'], separators=(',', ':'))}'   # apply it"]
        return res
    # 5 verify with a full replay of the temporary branch, then the branch pointer moves on commit
    full = doc.state()
    dv = fp_diff(fingerprint(st), fingerprint(full))
    if dv:
        res["problems"].append(dict(_detail_problem("DEP_PARTIAL_DIVERGED", dv[0], f"the partial replay and the full replay differ on {', '.join(dv[:6])}", "the full replay is the truth and was kept; report this as an easel bug", [rid], "WARN")))
        imp = impact(old_st, full, plan_, pixels=True, out_png=png); imp.pop("mask")
        res["impact"] = _trim(imp)
    rel2 = verify_relationships(old_st, full)
    if any(p["severity"] == "FAIL" for p in rel2) and not spec.get("force"):
        return {"tool": "easel.update", "result": "FAIL", "target": spec["target"], "head": tmp_old, "doc_changed": False, "impact": _trim(imp), "problems": rel2,
                "next_actions": ["the document is unchanged; adjust the edit, or send \"force\": true"]}
    if how == "override":
        res["problems"].append(_detail_problem("DEP_OVERRIDE_PARTIAL", spec["target"], "this changed one item inside a recipe: items clipped to it follow, but lines and shading the recipe computed from its own numbers (body contours, cast shadows) stay where they were",
                                               f"look at the result; to move the whole form, update op {rid} with a recipe parameter", [rid, spec["target"]], "WARN"))
        res["result"] = "WARN"
    res.update(doc_changed=True, head=doc.head, backup_branch=backup, replay=dict(ran_info, verified="full replay matched" if not dv else "differed: see problems"))
    res["next_actions"] = [f"compare: easel.py look {doc.path} diff --vs {backup}"]
    return res


def old_head_of(doc, dry, tmp_old): return tmp_old if dry else doc.head
def _oldid(pairs, new_id): return next(o["id"] for o, n in pairs if n["id"] == new_id)


def _empty(doc): return core.State(doc.meta)


def _protected(st, target, rid):
    """(item, entity) when the target item, or anything the target op wrote, belongs to a protected entity"""
    try: import scene as SC
    except Exception: return None
    res = (st.scene_state["ops"].get(rid) or {}).get("res", {})
    for iid in [target] + [w[5:] for w in res.get("w", []) if w.startswith("item:")]:
        for l in st.links.get(iid, []):
            on, _ = SC.is_protected(st, l["entity"])
            if on: return iid, l["entity"]
    return None


def _base(doc, rid, eff, w0, head):
    """the state just before the changed op. The snapshot cache knows prefixes of the log, which is only the effective prefix when no
    later undo/redo reaches back before the op; otherwise replay the effective prefix here."""
    import ops as OPS
    if not w0: return _empty(doc)
    ch = doc.chain(head); k = next(i for i, r in enumerate(ch) if r["id"] == rid)
    before = {r["id"] for r in ch[:k]}
    if not any(r["op"].get("op") in ("undo", "redo") and r["op"].get("target") in before for r in ch[k:]):
        return doc.state(ch[k]["parent"])
    st = core.State(doc.meta); st.replaying = True
    for r in eff[:w0]: st.op_problems = []; OPS.apply(st, r["op"], r["id"])
    st.replaying = False
    return st


def _trim(imp, n=40):
    out = dict(imp)
    for k in ("items_changed", "items_added", "items_removed"):
        if len(out.get(k, [])) > n:
            out[k + "_total"] = len(out[k]); out[k] = out[k][:n]
    return out


def _grow(plan_, st, old_st, pairs):
    """ops the new run reads from or writes to that the old observation said were independent"""
    extra = set()
    run = plan_["run"]
    dirty = set()
    for old, new in pairs:
        if old["id"] in run:
            rw = res_of(st, new["id"])
            if rw: dirty |= rw[1]
        elif old["id"] not in run and dirty:
            rw = plan_["rw"].get(old["id"]) if plan_.get("rw") else None
            if rw and (_edges(rw[0], dirty) or (rw[1] & {d for d in dirty if not d.startswith("content:")})):
                extra.add(old["id"])
    return extra


def _broken(spec, doc, rec, old_id, plan_, err):
    chain = path_to(plan_, old_id) if plan_ else [old_id]
    o = rec["op"]
    who = o.get("id") or o.get("name") or o.get("layer") or o.get("op")
    return _fail(spec, "DEP_BROKEN_REF", who, f"this edit breaks op {rec['id']} ({o.get('op')} {who}): {err} (chain: {' -> '.join(chain)})",
                 getattr(err, "fix", "") or "adjust the edit so later ops still find what they read", chain, doc)


def preview(doc, ops_list, out_png=None):
    """dry run of a batch of ordinary ops (and updates): nothing is written, every result is reported"""
    import ops as OPS
    old_st = doc.state()
    updates = [o for o in ops_list if isinstance(o, dict) and o.get("op") == "update"]
    if len(updates) == len(ops_list) == 1:
        return update(doc, updates[0], dry=True, out_png=out_png)
    if updates: raise BadOp("preview takes one update, or ordinary ops without updates", "preview the update on its own")
    st = doc.state(keep=False)
    done = []
    try:
        for i, op in enumerate(ops_list):
            st.op_problems = []
            OPS.apply(st, op, doc.next_id(op) + str(i))
            done.append({"op": op.get("op"), "problems": st.op_problems})
    except BadOp as e:
        return {"tool": "easel.preview", "result": "FAIL", "doc_changed": False, "problems": [_detail_problem("BAD_OP", f"op {len(done)}: {op.get('op')}", str(e), e.fix, [])], "next_actions": ["nothing was applied"]}
    imp = impact(old_st, st, None, pixels=True, out_png=out_png); imp.pop("mask")
    return {"tool": "easel.preview", "result": "PASS", "doc_changed": False, "impact": _trim(imp), "ops": len(done),
            "problems": [dict(p, op=d["op"]) for d in done for p in d["problems"]], "next_actions": []}
