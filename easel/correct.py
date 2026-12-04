#!/usr/bin/env python3
"""correct: from a ranked finding to a verified repair, or to an honest "this needs rebuilding" (spec section 35, phase 12).

The loop:
  diagnose   name the cause, not the symptom: the parameter, override, missing relationship or construction that makes the finding true
  plan       candidates, smallest first (one parameter before two, a removed override before a rebuild)
  guard      refuse a patch: a new polygon painted over a garment, or a free clip region, is hiding the symptom (section 35's masking polygons)
  apply      one transaction through depend.update: nothing reaches the disk until every check passes
  verify     render the affected crop and the whole picture, recheck the finding, look for new definite findings, refuse collateral damage
  decide     commit, or roll back; a partial improvement is kept on a branch, every candidate stays in the record
  escalate   when local patches stop working, or patches have piled up, propose the rebuild (and do it only when asked)

A correction edits an existing op. It never adds a mark to cover another mark.

What the planner can diagnose is limited to what the critique can name. Planted parameter and override faults it finds; a hand that is simply drawn badly,
a face that lacks appeal or a body built from blobs it cannot, and it says so by escalating or reporting NO_PLAN rather than inventing a fix.

  easel.py correct DOC [--finding F1|top] [--dry-run] [--max-attempts 4] [--fix FIX.json] [--reconstruct] [--out DIR]
  easel.py corrections DOC       the stored corrections and whether each still holds
Python: run(doc, ...) -> report; plan(doc, ...) -> the plan without touching anything.
"""
import copy, json, math, os, re, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
import critique as CR  # noqa: E402
import core, depend  # noqa: E402
from core import BadOp  # noqa: E402

SCHEMA = "easel.correct/1"
MAX_ATTEMPTS = 4
PATCH_PILE = 3        # estimated: this many item overrides on one recipe means it is being patched, not designed
REPEATS = 2           # estimated: the same problem corrected this many times means the local fix does not hold
COLLATERAL_PIXELS = .002   # estimated: share of the changed pixels allowed to fall outside what the closure says it touched (antialias at the edge of a dilation)
IMPROVED = .75        # a finding counts as improved when its magnitude falls below this share of what it was

# The defaults a portrait op compares against. Read from portrait.py at use, so an edit there is not mirrored here by hand.
SCALAR_DEFAULTS = {"neck_len": .42, "arm_out_near": 5.5, "arm_out_far": 6.5, "arm_bow": .02, "shade_thr": -.09, "shade_deep": -.3, "look_at_viewer": .55, "eye_tilt": 6.0, "shoulder_tilt": -1.2}


def _defaults():
    import portrait as PT
    return {"garment": dict(PT.GARMENT), "hair": dict(PT.HAIR), "expression": dict(PT.EXPRESSION), "palette": dict(PT.PALETTE)}


# which parameters can cause which finding, narrowest first. `garment.side` moves a neckline; it does not move an eye, so a neckline fix cannot touch the face.
PARAM_CAUSES = {
    "PORTRAIT_NECKLINE_STERNUM": ("garment.side", "garment.dip", "garment.neckline"), "PORTRAIT_TORSO_EXPOSED": ("garment.ease", "garment.neckline", "garment.dip"),
    "GARMENT_CLIP": ("garment.ease", "garment.side"), "GARMENT_UNDER_BODY": ("garment.ease",), "PORTRAIT_BROW_HIDDEN": ("hair.part", "hair.volume", "hair.length"), "PORTRAIT_STRAND_ACROSS": ("hair.volume", "hair.part"),
    "PORTRAIT_ARM_WIDTH": ("arm_out_near", "arm_out_far", "body_yaw", "arm_bow"), "PORTRAIT_NECK_WIDTH": ("neck_len",),
}
MODEL_PART_PARAMS = (("neck", ("neck_len",)), ("arm_near", ("arm_out_near", "body_yaw")), ("arm_far", ("arm_out_far", "body_yaw")), ("torso", ("neck_len", "body_yaw")), ("dress", ("garment.ease", "garment.side", "garment.dip", "garment.neckline")),
                     ("hair", ("hair.volume", "hair.part", "hair.length")), ("eye", ("eye_tilt",)), ("iris", ("expression.gaze",)), ("pendant", ("neck_len",)), ("necklace", ("neck_len",)))
PALETTE_KEYS = {"iris": "iris", "hair": "hair", "dress": "dress", "skin": "skin", "brow": "brow", "lip": "lip", "torso": "skin", "neck": "skin", "head": "skin", "face": "skin", "arm": "skin"}
NON_MASKING_FAMILIES = ("garment_fit", "shade_bind", "contact", "colour", "model", "recipe_param", "override", "facing", "light", "brief")


# ===================================================================== finding the op
def _record(doc, kind, name=None):
    """the op of a kind and name on this branch, newest first: recipes keep their name, op ids do not survive a rewrite"""
    for r in reversed(doc.effective()[0]):
        if r["op"].get("op") == kind and (name is None or r["op"].get("name") == name): return r
    return None


def _recipe_of(doc, st, f):
    """the portrait op this finding belongs to, as (name, record) or None"""
    ports = getattr(st, "portraits", {}) or {}
    if not ports: return None
    eid = f.get("entity") or ""
    for n in ports:
        if eid == n or eid.startswith(n + ".") or str(f.get("item") or "").startswith(n + "_") or str(f.get("where")).startswith(n): return n, _record(doc, "portrait", n)
    n = next(iter(ports)); return n, _record(doc, "portrait", n)


def _dig(d, path):
    for p in path.split("."):
        if not isinstance(d, dict) or p not in d: return None
        d = d[p]
    return d


def _nest(path, value):
    out = {}; cur = out; parts = path.split(".")
    for p in parts[:-1]: cur[p] = {}; cur = cur[p]
    cur[parts[-1]] = value
    return out


def _default_of(path, spec):
    D = _defaults()
    if path == "body_yaw": return .35 * float(spec.get("yaw", 0.0))
    if "." in path: return _dig(D, path)
    return SCALAR_DEFAULTS.get(path)


def _deviation(path, spec):
    """(current, default, relative size of the deviation), or None when the op leaves this parameter alone"""
    cur = _dig(spec, path)
    if cur is None: return None
    dflt = _default_of(path, spec)
    if dflt is None or cur == dflt: return None
    if isinstance(cur, (int, float)) and isinstance(dflt, (int, float)):
        scale = max(abs(dflt), .1); return cur, dflt, abs(float(cur) - float(dflt)) / scale
    return cur, dflt, 1.0


def _relevant_params(f, spec):
    code = f["code"]
    if code in PARAM_CAUSES: return PARAM_CAUSES[code]
    if code.startswith("CASE_") and "neck" in code.lower(): return PARAM_CAUSES["PORTRAIT_NECKLINE_STERNUM"]
    if code in ("MODEL_PART_MOVED", "MODEL_PART_SIZE", "MODEL_PART_MISSING"):
        name = (f.get("entity") or f.get("where") or "").split(".")[-1]
        for k, params in MODEL_PART_PARAMS:
            if name.startswith(k): return params
    return ()


def _override_items(sem, st, f):
    """the items a finding implicates: its own, and for a relation or an owner both sides"""
    want = set()
    if f.get("item"): want.add(f["item"])
    ev = f.get("evidence") or {}
    if ev.get("reference_item"): want.add(ev["reference_item"])
    eids = [e for e in (f.get("entity"), ev.get("other")) if e]
    for e in eids:
        if e in st.entities:
            for row in sem.SC.items_of(st, e): want.add(row["item"])
    return want


# ===================================================================== diagnosis -> (cause, candidates)
def _cand(cid, kind, label, updates, size, scope=None, ops=None):
    """a candidate correction. `size` orders them: fewer and narrower edits first. Updates target a live recipe by {"recipe": kind, "name": n}."""
    return {"id": cid, "kind": kind, "label": label, "updates": updates, "size": size, "scope": scope or {}, "ops": ops or []}


def _drop_override(name, rec, item):
    overrides = dict(rec["op"].get("overrides") or {}); overrides.pop(item, None)
    ups = [{"recipe": "portrait", "name": name, "set": {"overrides": None}}]
    if overrides: ups.append({"recipe": "portrait", "name": name, "set": {"overrides": overrides}})
    return ups


def _diag_override(doc, st, sem, f):
    r = _recipe_of(doc, st, f)
    if not r or not r[1]: return None
    name, rec = r; ov = rec["op"].get("overrides") or {}
    hit = [i for i in _override_items(sem, st, f) if i in ov]
    if not hit: return None
    cands = [_cand(f"drop_override:{i}", "drop_override", f"remove the override on {i} so the recipe draws it again", _drop_override(name, rec, i), 1 + k * .1, scope={"allow_face": sem.tier_of_entity(sem.entity_of(i) or "") == "face"}) for k, i in enumerate(hit)]
    return {"code": "RECIPE_OVERRIDE", "summary": f"item(s) {', '.join(hit)} carry a per-item override on recipe '{name}': the visible problem is a local edit fighting the construction", "symptom": f["where"], "root": f"overrides[{hit[0]}] on op {rec['id']}", "op": rec["id"]}, cands


def _diag_param(doc, st, sem, f):
    r = _recipe_of(doc, st, f)
    if not r or not r[1]: return None
    name, rec = r; spec = rec["op"]; rel = _relevant_params(f, spec)
    devs = [(p, _deviation(p, spec)) for p in rel]
    devs = [(p, d) for p, d in devs if d is not None]
    if not devs: return None
    devs.sort(key=lambda t: -t[1][2])
    cands = []
    for k, (p, d) in enumerate(devs):
        cands.append(_cand(f"restore:{p}", "restore_param", f"restore {p} from {d[0]} to the recipe's {d[1]}", [{"recipe": "portrait", "name": name, "set": _nest(p, d[1])}], 1 + k * .1, scope={"allow_face": False}))
    if len(devs) > 1:
        ups = [{"recipe": "portrait", "name": name, "set": _nest(p, d[1])} for p, d in devs]
        cands.append(_cand("restore:" + "+".join(p for p, _ in devs), "restore_params", "restore all the implicated parameters together", ups, 2.0, scope={"allow_face": False}))
    return {"code": "RECIPE_PARAM", "summary": f"the construction parameter {devs[0][0]} = {devs[0][1][0]} (recipe default {devs[0][1][1]}) produces this; the marks are only following it", "symptom": f["where"], "root": f"{devs[0][0]} on op {rec['id']}", "op": rec["id"], "other_deviations": [p for p, _ in devs[1:]]}, cands


def _item_op(doc, st, sem, iid):
    h = sem.idx.get(iid)
    if not h: return None, None
    m = h[0][1].get("_mark") or {}
    return m, doc.records.get(m.get("op")) if m.get("op") else None


def _diag_colour(doc, st, sem, f):
    ev = f.get("evidence") or {}; want = ev.get("model_colour") or ev.get("reference_colour")
    r = _recipe_of(doc, st, f)
    if r and r[1]:
        name, rec = r; pal = rec["op"].get("palette") or {}
        tail = (f.get("entity") or "").split(".")[-1].split("_")[0]
        key = PALETTE_KEYS.get(tail)
        if key and key in pal:
            import portrait as PT
            dflt = PT.PALETTE.get(key)
            if pal[key] != dflt:
                return {"code": "RECIPE_PALETTE", "summary": f"the recipe's palette entry '{key}' was changed to {pal[key]}; every {key} mark follows it", "symptom": f["where"], "root": f"palette.{key} on op {rec['id']}", "op": rec["id"]}, [_cand(f"palette:{key}", "restore_param", f"restore palette {key} to {dflt}", [{"recipe": "portrait", "name": name, "set": {"palette": {key: dflt}}}], 1, scope={"allow_face": key in ("iris", "skin", "brow", "lip")})]
    if want and f.get("item"):
        m, rec = _item_op(doc, st, sem, f["item"])
        if rec and m.get("via") is None:
            return {"code": "ITEM_FILL", "summary": f"item {f['item']} was painted with its own fill", "symptom": f["where"], "root": f"fill of op {rec['id']}", "op": rec["id"]}, [_cand("fill", "set_fill", f"set the fill of {f['item']} to {want}", [{"target": f["item"], "set": {"fill": want}}], 1, scope={"allow_face": False})]
    return None


def _shape_translate(shape, dx, dy):
    t = shape.get("type")
    out = copy.deepcopy(shape)
    if t in ("poly", "polygon") and "points" in out: out["points"] = [[round(x + dx, 2), round(y + dy, 2)] for x, y in out["points"]]
    elif t == "ellipse" and "c" in out: out["c"] = [round(out["c"][0] + dx, 2), round(out["c"][1] + dy, 2)]
    elif t == "rect" and "xywh" in out: out["xywh"] = [round(out["xywh"][0] + dx, 2), round(out["xywh"][1] + dy, 2), out["xywh"][2], out["xywh"][3]]
    else: return None
    return out


def _diag_contact(doc, st, sem, f):
    a = f.get("entity"); ev = f.get("evidence") or {}; b = ev.get("other")
    if not a or not b or a not in st.entities or b not in st.entities: return None
    SC = sem.SC; ga, gb = SC.geometry_of(st, a), SC.geometry_of(st, b)
    if ga is None or gb is None: return None
    from shapely.ops import nearest_points
    pa, pb = nearest_points(ga, gb); dx, dy = pb.x - pa.x, pb.y - pa.y
    n = float(np.hypot(dx, dy))
    if n < 1e-6: return None
    k = (n + .3) / n; dx *= k; dy *= k     # just across the contact, so the two forms overlap rather than just touch
    updates = []; opsw = []
    for row in SC.items_of(st, a, role=SC.BASE_ROLES, deep=False):
        m, rec = _item_op(doc, st, sem, row["item"])
        if rec is None or m.get("via") is not None or rec["op"].get("op") != "shape": return None
        ns = _shape_translate(rec["op"]["shape"], dx, dy)
        if ns is None: return None
        updates.append({"target": row["item"], "set": {"shape": ns}}); opsw.append(rec["id"])
    if not updates: return None
    return {"code": "PLACEMENT", "summary": f"'{a}' was placed {n:.1f} units off '{b}'; the placement is what is wrong, the visible gap is its result", "symptom": f["where"], "root": f"placement of {a} (ops {', '.join(opsw)})", "op": opsw[0]}, [_cand("translate", "translate", f"move {a} by ({dx:.1f}, {dy:.1f}) onto {b}", updates, 1, scope={"allow_face": False})]


def _diag_shade(doc, st, sem, f):
    iid = f.get("item")
    if not iid or iid not in sem.idx: return None
    m, rec = _item_op(doc, st, sem, iid)
    if rec is None or m.get("via") is not None or rec["op"].get("clip") is not None: return None
    owner = next((l["owner"] for l in st.links.get(iid, []) if l.get("owner")), None)
    if owner in st.entities:
        base = sem.SC.items_of(st, owner, role=sem.SC.BASE_ROLES, deep=False); owner = base[0]["item"] if base else None
    if not owner:
        tail = re.sub(r"_(shade|cast|shadow)\w*$", "", iid); owner = tail if tail in sem.idx and tail != iid else None
    if not owner: return None
    return {"code": "SHADE_UNBOUND", "summary": f"shade {iid} has no relationship to the form it shades, so it does not follow it", "symptom": f["where"], "root": f"clip missing on op {rec['id']}", "op": rec["id"]}, [_cand("bind_clip", "bind_clip", f"clip {iid} to its owner {owner}", [{"target": iid, "set": {"clip": owner}}], 1, scope={"allow_face": False})]


def _diag_facing(doc, st, sem, f):
    figs = getattr(st, "figures", {}) or {}
    name = (f.get("where") or "").split(":")[0].strip() or next(iter(figs), "")
    if name not in figs: name = next(iter(figs), None)
    if not name: return None
    rec = _record(doc, "figure", name)
    if rec is None: return None
    if rec["op"].get("yaw") is not None or rec["op"].get("body_yaw") is not None: return None
    cues = figs[name].get("cues", [])
    fronts = sorted({c["cue"] for c in cues if c["side"] == "front"}); backs = sorted({c["cue"] for c in cues if c["side"] == "back"})
    # keep the feet pointing where they already point: without this a declared yaw swings them to follow the pelvis (seen on Kai v3, the toes turned to the viewer)
    feet = {}
    for side, key in (("n", "foot_near"), ("f", "foot_far")):
        ang = (rec["op"].get("angles") or {}).get(key)
        if ang is not None: feet[f"foot_{side}"] = round(math.degrees(math.asin(max(-1.0, min(1.0, math.cos(math.radians(float(ang))))))), 1)   # figure.py draws a foot with yaw y along sin(y)
    def yaw_set(p, c, h): return {"yaw": dict({"pelvis": p, "chest": c, "head": h}, **feet)}
    cands = [_cand("declare_yaw:0", "set_param", "declare the figure's facing: front on, feet as they are", [{"recipe": "figure", "name": name, "set": yaw_set(0.0, 0.0, 0.0)}], 1, scope={"allow_face": True}),
             _cand("declare_yaw:3q", "set_param", "declare a three-quarter facing, feet as they are", [{"recipe": "figure", "name": name, "set": yaw_set(-25.0, -15.0, -22.0)}], 1.5, scope={"allow_face": True})]   # three-quarter angles are the ones R01's fixed Kai v4 declares
    return {"code": "FACING_UNDECLARED", "summary": f"figure '{name}' never declares which way each segment faces, so the construction draws front cues ({', '.join(fronts) or 'none'}) and rear cues ({', '.join(backs) or 'none'}) together", "symptom": f["where"], "root": f"no yaw on figure op {rec['id']}", "op": rec["id"]}, cands


DIAGNOSERS = {"override": (_diag_override,), "recipe_param": (_diag_override, _diag_param), "garment_fit": (_diag_override, _diag_param), "model": (_diag_override, _diag_param), "colour": (_diag_override, _diag_colour),
              "brief": (_diag_override, _diag_colour), "contact": (_diag_override, _diag_param, _diag_contact), "shade_bind": (_diag_override, _diag_shade), "facing": (_diag_facing,), "light": (_diag_override, _diag_param), "stray": (_diag_override,), None: (_diag_override,)}


def plan(doc, finding, sem=None, st=None, preview=True):
    """cause and candidates for one finding, without changing anything"""
    st = st or doc.state(); sem = sem or CR.Sem(doc, st)
    for fn in DIAGNOSERS.get(finding.get("cause_family"), (_diag_override,)):
        out = fn(doc, st, sem, finding)
        if out:
            cause, cands = out
            cands = sorted(cands, key=lambda c: c["size"])
            pv = None
            if preview and cands and cands[0]["updates"]:
                u = _resolve(doc, cands[0]["updates"][0])
                if u:
                    try: pv = depend.update(doc, dict(u, op="update"), dry=True)
                    except BadOp as e: pv = {"result": "FAIL", "detail": str(e)}
                    pv = _preview_summary(pv) if pv else None
            return {"schema": SCHEMA, "finding": finding["id"] if "id" in finding else finding.get("code"), "root_cause": cause, "candidates": cands, "preview": pv, "escalate": None}
    return {"schema": SCHEMA, "finding": finding.get("id"), "root_cause": None, "candidates": [], "preview": None, "escalate": "no local correction is known for this finding"}


def _preview_summary(p):
    imp = p.get("impact") or {}
    return {"result": p.get("result"), "affected_ops": [a.get("id") for a in (p.get("affected_ops") or [])], "items_changed": len(imp.get("items_changed") or []), "pixels": (imp.get("pixels") or {}).get("pixels") if isinstance(imp.get("pixels"), dict) else None, "replay": p.get("replay")}


def _resolve(doc, u):
    """a live update spec: recipe references become the current op id, because a rewrite gives ops new ids"""
    u = dict(u)
    if "recipe" in u:
        rec = _record(doc, u.pop("recipe"), u.pop("name", None))
        if rec is None: return None
        u["target"] = rec["id"]
    return u


# ===================================================================== the masking guard
def mask_violation(st, finding, fix, sem=None):
    """why this fix is covering a problem up instead of fixing it, or None. Section 35: "repeatedly fixing clothing with arbitrary masking polygons"."""
    region = finding.get("region"); fam = finding.get("cause_family")
    covering = fam in NON_MASKING_FAMILIES or region in ("garment", "body", "face", "hand")
    if not covering: return None
    for op in fix.get("ops") or []:
        if not isinstance(op, dict): continue
        k = op.get("op")
        if k in ("shape", "stroke", "fill", "outline", "flood"):
            target = op.get("target") or (op.get("shape") or {}).get("type") or k
            return f"new {k} op ({target}) would paint over the problem. A correction edits the op that caused it, it does not add a mark to hide it"
    for u in fix.get("updates") or []:
        s = u.get("set") or {}
        for key in ("clip", "mask"):
            v = s.get(key)
            if isinstance(v, dict) and ("poly" in v or v.get("type") in ("poly", "polygon")):
                return f"a free {key} polygon on {u.get('target')} hides what lies outside it. Bind to the form instead (clip to the owner item), or fix the construction"
            if isinstance(v, list) and v and isinstance(v[0], (list, tuple)):
                return f"a free {key} point list on {u.get('target')} hides what lies outside it"
    return None


# ===================================================================== verification of one attempt
def _changed_items(st0, st1):
    fa, fb = depend.fingerprint(st0), depend.fingerprint(st1); changed = set(); added = set(); removed = set()
    for n in set(fa["items"]) | set(fb["items"]):
        ia, ib = dict(fa["items"].get(n, [])), dict(fb["items"].get(n, []))
        changed |= {i for i in ia if i in ib and ia[i] != ib[i]}; added |= {i for i in ib if i not in ia}; removed |= {i for i in ia if i not in ib}
    return changed, added, removed


def _pixel_containment(st0, st1, frame=None):
    """do the changed pixels stay inside what the closure reports? -> numbers, and the rects of the changed items (the affected box)"""
    import render as R
    from scipy import ndimage as ndi
    a = R.composite(st0, frame); b = R.composite(st1, frame)
    if a.shape != b.shape: return {"changed_px": -1, "outside_px": 0, "box": None}, None
    m = np.abs(a - b).max(-1) > (1.5 / 255)
    changed, added, removed = _changed_items(st0, st1)
    allow = np.zeros(m.shape, bool); ppu = float(st1.ppu); boxes = []
    import scene as SC
    for st in (st0, st1):
        idx = SC._index(st)
        for iid in changed | added | removed:
            for L, it, _ in idx.get(iid, []):
                g = SC.item_geom(it)
                if g is None or g.is_empty: continue
                x0, y0, x1, y1 = g.bounds; boxes.append((x0, y0, x1, y1))
                allow[max(0, int(y0 * ppu) - 3):int(y1 * ppu) + 4, max(0, int(x0 * ppu) - 3):int(x1 * ppu) + 4] = True
    n = int(m.sum()); out = int((m & ~allow).sum())
    box = None
    if boxes:
        B = np.array(boxes); box = [float(B[:, 0].min()), float(B[:, 1].min()), float(B[:, 2].max() - B[:, 0].min()), float(B[:, 3].max() - B[:, 1].min())]
    return {"changed_px": n, "outside_px": out, "changed_items": len(changed), "added": len(added), "removed": len(removed), "box": box}, sorted(changed | added | removed)


def _tier_changed(sem, ids):
    out = {}
    for iid in ids:
        t = sem.tier_of_name(iid, sem.item_layer(iid))
        e = sem.entity_of(iid)
        if e: t = sem.tier_of_entity(e) or t
        out.setdefault(t or "unknown", []).append(iid)
    return out


def _attempt_images(sem0, sem1, f, out_dir, name):
    """before and after at the affected crop and for the whole picture, kept for the reviewer"""
    IN = sem0.IN; os.makedirs(out_dir, exist_ok=True)
    box = CR.crop_box(sem0, f) if (f.get("box") or f.get("at") or f.get("item") or f.get("entity")) else (0, 0, sem0.st.w, sem0.st.h)
    pairs = {}
    try:
        a, _, _ = CR.render_crop(sem0, box, 620); b, _, _ = CR.render_crop(sem1, box, 620)
        page = IN.stack_v([IN.side_by_side([IN.LK.label(IN.LK.fit(a, 620), "before"), IN.LK.label(IN.LK.fit(b, 620), "after")]), IN.text_strip([f"{f['code']}: {f['detail'][:120]}"], 1252)])
        p = os.path.join(out_dir, f"{name}_crop.png"); IN.fit_page(page).save(p); pairs["crop"] = p
    except Exception as e: pairs["crop_error"] = f"{type(e).__name__}: {e}"
    try:
        full0 = IN.on_bg(IN.render(sem0.S)[0], sem0.S.bg); full1 = IN.on_bg(IN.render(sem1.S)[0], sem1.S.bg)
        page = IN.side_by_side([IN.LK.label(IN.LK.fit(full0, 640), "before"), IN.LK.label(IN.LK.fit(full1, 640), "after")])
        p = os.path.join(out_dir, f"{name}_full.png"); IN.fit_page(page).save(p); pairs["full"] = p
    except Exception as e: pairs["full_error"] = f"{type(e).__name__}: {e}"
    return pairs


def _findings_map(findings): return {f["signature"]: f for f in findings}


def _verdict(f, before, after, cand, containment, tiers):
    """what happened to the original finding, what is new, what got damaged -> (decision, reasons)"""
    bm, am = _findings_map(before), _findings_map(after); now = am.get(f["signature"]); reasons = []
    new_def = [g for s, g in am.items() if s not in bm and g["class"] == CR.DEFINITE and g["confidence"] >= .5 and g["code"] not in ("TANGENT",)]
    new_tasteful = [g for s, g in am.items() if s not in bm and g["class"] == CR.AESTHETIC and g["region"] == "face" and g["confidence"] >= .6]
    state = "gone" if now is None else "improved" if now["magnitude"] < f["magnitude"] * IMPROVED else "unchanged"
    if state == "unchanged": reasons.append(f"{f['code']} is still there (magnitude {now['magnitude']})")
    if state == "improved": reasons.append(f"{f['code']} improved but is still present (magnitude {now['magnitude']} from {f['magnitude']})")
    if new_def: reasons.append("new definite problems: " + "; ".join(f"{g['code']} on {g['where']}" for g in new_def[:5]))
    if new_tasteful: reasons.append("a new concern on the face: " + "; ".join(g["code"] for g in new_tasteful[:3]))
    if containment.get("changed_px", 0) > 0 and containment.get("outside_px", 0) > max(30, COLLATERAL_PIXELS * containment["changed_px"]):
        reasons.append(f"{containment['outside_px']} changed pixels fall outside the items the update reports")
    if not cand.get("scope", {}).get("allow_face") and f.get("region") != "face":
        hit = [i for t, ids in tiers.items() if t == "face" for i in ids]
        if hit: reasons.append(f"collateral damage: face marks changed ({', '.join(hit[:5])})")
    if not reasons: return "commit", state, ["the finding is gone, nothing new, and the changes stay inside what was edited"], new_def
    return ("partial" if state == "improved" else "rollback"), state, reasons, new_def


# ===================================================================== escalation
def _escalation(doc, st, sem, f, cause, attempts, why):
    """which entity to rebuild and how. Executable only when a recipe can rebuild it from the construction."""
    r = _recipe_of(doc, st, f); rec = r[1] if r else None
    ent = f.get("entity"); tier = f.get("region")
    ops_here = []
    if f.get("item"):
        m, rc = _item_op(doc, st, sem, f["item"])
        if rc: ops_here.append(rc["id"])
    if not ent and not f.get("item"):   # a garment finding with no named part (a benchmark check reads the picture): name the marks that make the garment
        import inspection as IN
        cloth = [it["id"] for L in st.layers for it in core.raw_items(L) if IN.RX_CLOTH.search(it["id"]) or IN.RX_CLOTH.search(L.name)] if f.get("region") == "garment" else []
        if cloth:
            ops_here = sorted({(sem.idx[i][0][1].get("_mark") or {}).get("op") for i in cloth if i in sem.idx and (sem.idx[i][0][1].get("_mark") or {}).get("op")}); f = dict(f, where=f"garment marks {', '.join(cloth[:8])}")
    keep = sorted({l["entity"] for L in st.layers for it in L.items for l in st.links.get(it["id"], []) if l["entity"] != ent and not (ent and l["entity"].startswith(ent))}) if st.entities else []
    prop = {"action": "reconstruct", "why": why, "finding": {"code": f["code"], "where": f["where"], "region": tier}, "entity": ent, "ops_involved": ops_here, "keep": keep[:30], "root_cause": cause,
            "steps": ["rebuild the entity from its body/construction rather than editing more marks", "re-derive its shading, trim and details from the new form (update propagates them)", "check again against this finding and the character model"],
            "executable": False}
    if rec is not None:
        spec = rec["op"]; updates = []
        if spec.get("overrides"): updates.append({"recipe": "portrait", "name": r[0], "set": {"overrides": None}})
        fam = (f.get("cause_family") or "")
        groups = [g for g in ("garment", "hair", "expression", "palette") if isinstance(spec.get(g), dict)]
        if fam == "garment_fit" or f["code"].startswith("PORTRAIT_"):
            for g in groups:
                D = _defaults()[g]; reset = {k: D.get(k) for k in spec[g]}
                if reset: updates.append({"recipe": "portrait", "name": r[0], "set": {g: reset}})
        prop["executable"] = bool(updates); prop["reconstruct_updates"] = updates
        prop["steps"] = [f"rebuild portrait '{r[0]}' from its recipe: clear overrides, reset the implicated parameter groups to the recipe's values", "keep the name, position and camera; the rest of the picture stays (its ops are not re-run)"] if updates else prop["steps"]
    else:
        prop["steps"] = [f"{f['where']}: hand-placed marks with no body or recipe parameter under them, so nothing can be adjusted that would correct this", "construct the form first (figure/portrait recipe or entity relations), then draw the garment or shape from that construction", "bind it with entity/relate so `update` can propagate from then on"]
    return prop


# ===================================================================== the run
def _apply_candidate(doc, cand):
    """the candidate's updates, in the open transaction -> (results, error)"""
    results = []
    for u in cand["updates"]:
        spec = _resolve(doc, u)
        if spec is None: return results, f"could not find the op for {u}"
        try:
            r = depend.update(doc, dict(spec, op="update"))
        except BadOp as e:
            return results, f"{e}"
        results.append({k: r.get(k) for k in ("result", "target", "problems") if k in r})
        if r["result"] == "FAIL": return results, f"{r['problems'][0]['code'] if r['problems'] else 'FAIL'}: {r['problems'][0].get('detail','') if r['problems'] else ''}"
    return results, None


def _keep_branch(doc, name, cand):
    """retain a useful alternative: its updates on a branch of their own, the working branch untouched"""
    doc.begin(); head = doc.refs["head"]; base = doc.head
    try:
        doc.refs["branches"][name] = base; doc.refs["head"] = name
        results, err = _apply_candidate(doc, cand)
        doc.refs["head"] = head
        if err: doc.rollback(); return None
        for b in [b for b in doc.refs["branches"] if b.startswith(name + "@")]: doc.refs["branches"].pop(b)
        doc.commit(); return name
    except Exception:
        doc.rollback(); return None


def run(doc, finding_id="top", out_dir=None, max_attempts=MAX_ATTEMPTS, fix=None, dry_run=False, reconstruct=False, ctx=None, report=None):
    """pick a finding, diagnose it, try the candidates smallest first in transactions, verify, commit or roll back, escalate when that stops working"""
    t0 = time.time()
    ctx = ctx if ctx is not None else CR.resolve_inputs(doc, {})
    out_dir = out_dir or doc.p("critique", "corrections")
    os.makedirs(out_dir, exist_ok=True)
    head0 = doc.head; st0 = doc.state(); before, cov, sem0, ctx = CR.evaluate(doc, st0, ctx, sources=CR.FAST)
    if report is None:
        rp = doc.p("critique", "report.json")
        report = json.load(open(rp)) if os.path.exists(rp) else None
        if report is not None and report.get("head") != doc.head: report = None   # a stale ranking must not choose the work
    candidates_from = report["findings"] if report else before
    target = _select(candidates_from, finding_id, before)
    if target is None:
        return {"tool": "easel.correct", "result": "FAIL", "outcome": "no_such_finding", "problems": [{"code": "NO_FINDING", "where": finding_id, "detail": f"no finding {finding_id}", "fix": "run easel.py critique first", "severity": "FAIL"}], "doc_changed": False}
    res = {"tool": "easel.correct", "schema": SCHEMA, "doc": doc.path, "head_before": head0, "finding": _rowf(target), "attempts": [], "doc_changed": False, "out_dir": out_dir}
    pl = plan(doc, target, sem0, st0)
    res["root_cause"] = pl["root_cause"]; res["candidates"] = [{k: c[k] for k in ("id", "kind", "label", "size")} for c in pl["candidates"]]
    res["preview"] = pl["preview"]
    res["affected_dependencies"] = pl["preview"]
    if fix is not None:
        v = mask_violation(st0, target, fix, sem0)
        if v:
            res.update(result="FAIL", outcome="refused", problems=[{"code": "CORRECTION_MASK_REFUSED", "where": target["code"], "detail": v, "fix": "edit the op that causes this (an update of the garment or its construction)", "severity": "FAIL"}], doc_changed=False, next_actions=["nothing was applied"])
            return _finish(doc, res, t0)
        pl["candidates"] = [_cand("supplied", "supplied", fix.get("label", "supplied correction"), fix.get("updates") or [], 0, scope=fix.get("scope") or {})] + pl["candidates"]
        if fix.get("ops"):
            res.update(result="FAIL", outcome="refused", problems=[{"code": "CORRECTION_OPS_UNSUPPORTED", "where": "fix.ops", "detail": "a supplied correction is a list of updates to existing ops", "fix": "use updates", "severity": "FAIL"}], doc_changed=False)
            return _finish(doc, res, t0)
    if dry_run:
        res.update(result="PASS", outcome="planned", next_actions=[f"easel.py correct {doc.path} --finding {target.get('id', 'top')}   # run it"])
        return _finish(doc, res, t0)
    # patches that have piled up are the signal to stop patching, before spending more of them
    pile = _patch_pile(doc, st0, sem0, target)
    prior = [row for row in CR.load_ledger(doc) if row["signature"] == target["signature"]]
    if pile and not fix:
        return _escalate(doc, st0, sem0, target, pl, res, t0, f"{pile} per-item overrides already sit on this recipe: patching has stopped being the right tool", reconstruct, ctx, out_dir, before)
    if len(prior) >= REPEATS and not fix:
        return _escalate(doc, st0, sem0, target, pl, res, t0, f"this problem has been corrected {len(prior)} times already and came back", reconstruct, ctx, out_dir, before)
    tried = 0; committed = None
    for cand in pl["candidates"]:
        if tried >= max_attempts: break
        tried += 1; name = f"a{tried}_{re.sub(r'[^a-zA-Z0-9]+', '_', cand['id'])[:40]}"
        attempt = {"candidate": cand["id"], "kind": cand["kind"], "label": cand["label"], "size": cand["size"]}
        doc.begin(); ok = False
        try:
            results, err = _apply_candidate(doc, cand)
            attempt["updates"] = results
            if err:
                attempt.update(decision="rollback", finding_state="not reached", reasons=[f"the edit itself was refused: {err}"]); doc.rollback(); ok = True
                res["attempts"].append(attempt); continue
            st1 = doc.state(); after, cov1, sem1, _ = CR.evaluate(doc, st1, ctx, sources=CR.FAST)
            containment, ids = _pixel_containment(st0, st1)
            tiers = _tier_changed(sem1, ids or [])
            attempt["images"] = _attempt_images(sem0, sem1, target, out_dir, name)
            decision, state, reasons, new_def = _verdict(target, before, after, cand, containment, tiers)
            attempt.update(decision=decision, finding_state=state, reasons=reasons, containment=containment, changed_by_tier={k: len(v) for k, v in tiers.items()}, new_findings=[_rowf(g) for g in new_def], resolved_also=[s for s in _findings_map(before) if s not in _findings_map(after)])
            if decision == "commit":
                doc.commit(); committed = attempt; ok = True
                res["attempts"].append(attempt)
                break
            doc.rollback(); ok = True
            if decision == "partial":
                branch = f"alt/{target['code'].lower()}/{tried}"
                if _keep_branch(doc, branch, cand): attempt["kept_on_branch"] = branch
            res["attempts"].append(attempt)
        finally:
            if not ok and doc.txn is not None: doc.rollback()
    if committed:
        ledger = CR.load_ledger(doc)
        ledger.append({"signature": target["signature"], "code": target["code"], "where": target["where"], "root_cause": pl["root_cause"], "candidate": committed["candidate"], "updates": next(c["updates"] for c in pl["candidates"] if c["id"] == committed["candidate"]), "head_before": head0, "head_after": doc.head, "at": time.strftime("%Y-%m-%d %H:%M:%S")})
        CR.save_ledger(doc, ledger)
        res.update(result="PASS", outcome="repaired", doc_changed=True, head_after=doc.head, applied=committed["candidate"], alternatives=[{k: c[k] for k in ("id", "label", "size")} for c in pl["candidates"] if c["id"] != committed["candidate"]], problems=[],
                   next_actions=[f"Read the before/after crop: {committed.get('images', {}).get('crop')}"])
        return _finish(doc, res, t0)
    assert doc.head == head0, "the working branch must be back where it started"
    if res["attempts"]:
        n = len(res["attempts"])
        kept = [a.get("kept_on_branch") for a in res["attempts"] if a.get("kept_on_branch")]
        return _escalate(doc, st0, sem0, target, pl, res, t0, f"{n} local correction(s) did not resolve this without new problems", reconstruct, ctx, out_dir, before, rolled_back=True, kept=kept)
    return _escalate(doc, st0, sem0, target, pl, res, t0, "no local correction is known for this finding: it may need a rebuild, or it may need looking at first", reconstruct, ctx, out_dir, before, no_plan=True)


def _select(pool, fid, before):
    """a finding from a report, re-matched to the live evaluation so its measurements are current"""
    if fid in (None, "top"):
        defs = [f for f in pool if f.get("class") == CR.DEFINITE]
        chosen = (defs or pool or [None])[0]
    else:
        chosen = next((f for f in pool if f.get("id") == fid or f.get("code") == fid), None)
    if chosen is None: return None
    live = next((g for g in before if g["signature"] == chosen["signature"]), None)
    return live or chosen


def _rowf(f): return {k: f.get(k) for k in ("id", "code", "class", "region", "where", "consequence", "confidence", "magnitude", "detail", "signature")}


def _patch_pile(doc, st, sem, f):
    r = _recipe_of(doc, st, f)
    if not r or not r[1]: return 0
    ov = r[1]["op"].get("overrides") or {}
    return len(ov) if len(ov) >= PATCH_PILE else 0


def _escalate(doc, st0, sem0, f, pl, res, t0, why, reconstruct, ctx, out_dir, before, rolled_back=False, kept=None, no_plan=False):
    if no_plan and f.get("class") != CR.DEFINITE:   # a matter of taste or a suspect: nothing mechanical to do, and no case for a rebuild
        res.update(result="WARN", outcome="no_plan", doc_changed=False, escalation=None, problems=[{"code": "CORRECTION_NO_PLAN", "where": f["code"], "detail": "no mechanical correction for this: it is a suspect or a matter of taste", "fix": "look at the crop and decide; if you decide to change it, say how with --fix", "severity": "WARN"}], next_actions=["look at the crop"])
        return _finish(doc, res, t0)
    prop = _escalation(doc, st0, sem0, f, pl["root_cause"], res["attempts"], why)
    res["escalation"] = prop
    if kept: res["kept_on_branches"] = kept
    if reconstruct and prop.get("executable"):
        cand = _cand("reconstruct", "reconstruct", "rebuild from the recipe", prop["reconstruct_updates"], 10, scope={"allow_face": True})
        doc.begin(); ok = False
        try:
            results, err = _apply_candidate(doc, cand)
            attempt = {"candidate": "reconstruct", "kind": "reconstruct", "updates": results}
            if err:
                attempt.update(decision="rollback", reasons=[err]); doc.rollback(); ok = True
            else:
                st1 = doc.state(); after, _, sem1, _ = CR.evaluate(doc, st1, ctx, sources=CR.FAST)
                containment, ids = _pixel_containment(st0, st1); tiers = _tier_changed(sem1, ids or [])
                attempt["images"] = _attempt_images(sem0, sem1, f, out_dir, "reconstruct")
                decision, state, reasons, new_def = _verdict(f, before, after, cand, containment, tiers)
                attempt.update(decision=decision, finding_state=state, reasons=reasons, containment=containment, new_findings=[_rowf(g) for g in new_def])
                if decision == "commit":
                    doc.commit(); ok = True
                    res.update(result="PASS", outcome="reconstructed", doc_changed=True, head_after=doc.head, applied="reconstruct", problems=[], next_actions=[f"Read the before/after: {attempt.get('images', {}).get('crop')}"])
                    res["attempts"].append(attempt)
                    return _finish(doc, res, t0)
                doc.rollback(); ok = True
            res["attempts"].append(attempt)
        finally:
            if not ok and doc.txn is not None: doc.rollback()
    res.update(result="WARN", outcome="no_plan" if no_plan else "escalated", doc_changed=False, head_after=doc.head,
               problems=[{"code": "CORRECTION_ESCALATED" if not no_plan else "CORRECTION_NO_PLAN", "where": f["code"], "detail": why, "fix": "see escalation.steps; " + ("--reconstruct will run the rebuild" if prop.get("executable") else "the rebuild is not automatic"), "severity": "WARN"}],
               next_actions=([f"easel.py correct {doc.path} --finding {f.get('id', 'top')} --reconstruct   # rebuild from the recipe"] if prop.get("executable") else []) + ["look at the crop: a finding without a mechanical fix may need a person's judgement"])
    return _finish(doc, res, t0)


def _finish(doc, res, t0):
    res["seconds"] = round(time.time() - t0, 2); res.setdefault("problems", [])
    res["head_after"] = doc.head
    os.makedirs(res.get("out_dir") or doc.p("critique", "corrections"), exist_ok=True)
    try: json.dump(res, open(os.path.join(res.get("out_dir") or doc.p("critique", "corrections"), "correct.json"), "w"), indent=1, default=str)
    except Exception: pass
    return res


def status(doc):
    """the stored corrections, each checked again now"""
    st = doc.state(); ctx = CR.resolve_inputs(doc, {}); findings, _, sem, _ = CR.evaluate(doc, st, ctx, sources=CR.FAST)
    rows, lost = CR.verify_ledger(doc, findings)
    return {"tool": "easel.corrections", "result": "FAIL" if lost else ("PASS" if rows else "WARN"), "corrections": rows, "lost": [_rowf(f) for f in lost], "problems": [], "next_actions": [] if rows else ["no corrections are stored yet"]}
