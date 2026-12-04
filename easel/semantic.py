"""semantic: meaningful edits that resolve to explicit, inspectable ops (SPEC section 31).

A command is a small JSON intent ("thicken this arm", "move the key light"). compile() turns it into ordinary ops: `update`s of existing ops, and at most a few appended ordinary ops
(drapery, material_pass, layer + fog, prop_follow). Nothing about the command reaches the log except a "cause" annotation, which never reaches a handler or a seed, so replay does not
import this module. Each command reports its assumptions, the entities it touches, what it did not decide (ambiguities) and what else could have been meant (alternatives),
and every alternative is a complete command you can send. Execution happens in one transaction: a dry run is the same work rolled back, so a preview cannot disagree with its commit.

Numbers without a citation are `estimated` defaults, named as such in the code and repeated in the command's assumptions so the calling AI can overrule them.
No image generation; every mark is still an op. Plain English goes through parse_text, a short rule table: a caller normally sends a structured command.
"""
import copy, hashlib, json, math, os, re, time
import numpy as np
import core, depend as DEP, ops as OPS, scene as SC
from core import BadOp, raw_items

# estimated: limits a drawing tool can honour; each is reported when it decides a refusal
ARM_LIMIT = (.55, 2.2)               # a multiplier on an arm's volume; beyond these it stops being the same arm
YAW_LIMIT = 90.0                     # the head and portrait ops construct from the front round to profile; past that the back of a head is not modelled
GRIP_R_LIMIT = (.035, .24)           # shaft radius in hand lengths (hands.py solve_grip behaves across this band; test_hands exercises .06-.13)
SLEEVE_STRAIGHT = 160.0              # degrees at the elbow: garment.py adds no elbow creases above this (DATA/costumes/folds: creases appear below 160)
BODY_RECIPES = ("hand", "body", "garment", "head", "portrait", "foot3d", "hair")     # what a hand does not grip when asked to pick a handle
HANDLE_ASPECT = 1.6                  # estimated: how long a part must be to read as a handle
ELBOW_EASE = .05                     # estimated: extra sleeve ease (hu) a right-angle bend needs; the sleeve is what moves, the arm does not
MATERIAL_TINT = {"gold": "#c9a23c", "metal": "#9aa4ae", "steel": "#9aa4ae", "leather": "#6a4a32", "wood": "#8a6642", "stone": "#8d8a82"}   # estimated flat colours, used only when a change of material asks to recolour too
DEPTH_MIN_GAIN = .02                 # estimated: fractional gain below which "more separation" is not visible at drawing size


AUTHOR_NOISE = ("PORTRAIT_UNCLASSIFIED", "EMPTY_SHAPE", "SCENE_UNKNOWN_PARENT", "SCENE_STUB_ENTITY", "SCENE_KIND_UNKNOWN", "SCENE_DANGLING")    # the document's own old notes, not consequences of this edit


class _Ask(Exception): pass


class Plan:
    """what a compile produced: explicit steps, plus everything the caller must be told"""
    def __init__(self, cmd):
        self.cmd = cmd; self.preserve = None; self.pad = 2.0; self.steps = []; self.assumptions = []; self.entities = []; self.ambiguities = []; self.alternatives = []; self.refused = None; self.verify = None; self.note = ""

    def assume(self, text): self.assumptions.append(text)

    def alt(self, label, why, **change):
        self.alternatives.append({"label": label, "why": why, "command": dict(copy.deepcopy(self.cmd), **change)})

    def ask(self, question, key, options, why="a choice this command will not make for you"):
        self.ambiguities.append({"question": question, "key": key, "options": [o if isinstance(o, str) else json.dumps(o) for o in options]})
        for o in options: self.alternatives.append({"label": f"{key} = {o}", "why": why, "command": dict(copy.deepcopy(self.cmd), **{key: o})})
        raise _Ask()

    def refuse(self, code, detail, fix, alternatives=()):
        self.refused = {"code": code, "detail": detail, "fix": fix}
        for a in alternatives: self.alternatives.append(a)
        raise _Ask()

    def update(self, target, set_, match=None):
        s = {"op": "update", "target": target, "set": dict(set_, cause=f"semantic:{self.cmd['command']}")}
        if match: s["_match"] = match
        self.steps.append(s)
        return s

    def op(self, op): self.steps.append(dict(op, cause=f"semantic:{self.cmd['command']}"))

    def entity(self, *eids):
        for e in eids:
            if e and e not in self.entities: self.entities.append(e)


def _P(code, where, detail, fix, sev="FAIL", **kw): return dict(code=code, where=where, detail=detail, fix=fix, severity=sev, **kw)


# ===================================================================== lookups
def _recs(doc, kinds):
    return [r for r in doc.effective()[0] if r["op"].get("op") in kinds]


def _item(st, iid):
    try:
        with core.untraced(): return st.find_item(iid)[1]
    except BadOp: return None


def _names(st, ids, n=8): return ", ".join(sorted(ids)[:n]) or "(none)"


def _area(st, iid):
    it = _item(st, iid); g = SC.item_geom(it) if it else None
    return float(g.area) if g is not None else 0.0


def _hash(st, iid):
    it = _item(st, iid); return DEP.item_hash(it) if it else None


def _codes(probs): return [p.get("code") for p in probs]


def _changed_outside(imp, keep):
    """the items an edit touched that are not on the allowed list"""
    return [i for i in imp["items_changed"] + imp["items_added"] + imp["items_removed"] if not keep(i)]


def _choose(p, key, names, label):
    """the one named, the only candidate, or a question"""
    given = p.cmd.get(key)
    names = list(names)
    if not names: p.refuse("NOTHING_TO_EDIT", f"this document has no {label}", f"draw {label} first")
    if given is not None:
        if given not in names: p.refuse("UNKNOWN_TARGET", f"no {label} '{given}' here", f"one of: {', '.join(map(str, names))}")
        return given
    if len(names) > 1: p.ask(f"which {label}?", key, names)
    p.assume(f"the only {label} in the document, '{names[0]}'")
    return names[0]


def _anchor_or_point(st, spec):
    if isinstance(spec, (list, tuple)) and len(spec) >= 2: return [float(spec[0]), float(spec[1])]
    if isinstance(spec, str) and spec.startswith("@"):
        a = st.anchors.get(spec[1:])
        if a is None: return None
        return [float(a[0]), float(a[1])]
    return None


def _named_point(st, ref):
    """a point from an anchor, an entity or an item: where a 'look at X' lands"""
    pt = _anchor_or_point(st, ref)
    if pt is not None: return pt
    if isinstance(ref, str):
        if ref in st.entities:
            g = SC.geometry_of(st, ref)
            if g is not None and not g.is_empty: c = g.centroid; return [round(c.x, 2), round(c.y, 2)]
        it = _item(st, ref)
        if it is not None:
            g = SC.item_geom(it)
            if g is not None and not g.is_empty: c = g.centroid; return [round(c.x, 2), round(c.y, 2)]
    return None


# ===================================================================== thicken an arm
def c_thicken_arm(doc, st, p):
    c = p.cmd
    rigged = {n for n, F in getattr(st, "figures", {}).items() if F.get("meta", {}).get("rig") is not None and F.get("body_id")}
    limbs = {}
    for r in _recs(doc, ("limb",)):
        o = r["op"]
        if o.get("bone", "").rsplit("_", 1)[0] in ("upper_arm", "forearm"): limbs.setdefault(o["figure"], []).append(o)
    fig = _choose(p, "figure", sorted(rigged | set(limbs)), "figure with drawn arms")
    amount = float(c.get("amount", 1.2))
    if "amount" not in c: p.assume("amount: +20% volume (estimated default); send \"amount\" to change it")
    if not (ARM_LIMIT[0] <= amount <= ARM_LIMIT[1]) or abs(amount - 1) < .01:
        p.refuse("BAD_AMOUNT", f"arm scale {amount} is outside {ARM_LIMIT[0]}-{ARM_LIMIT[1]} or does nothing (estimated limits: beyond them it is not the same arm)", "ask for a smaller change, or redraw the figure's build")
    how = c.get("how", "scale")
    if how not in ("scale", "muscle", "fat"): p.refuse("BAD_PARAM", f"unknown how '{how}'", "scale|muscle|fat")
    legacy = fig not in rigged
    sides = ("n", "f") if legacy else ("r", "l")
    side = c.get("side")
    if side is None: p.ask("which arm?", "side", list(sides) + ["both"], "the document has two arms and this request does not say which")
    if side not in sides + ("both",): p.refuse("BAD_PARAM", f"unknown side '{side}'", f"{'|'.join(sides)}|both")
    which = list(sides) if side == "both" else [side]
    if how != "scale": p.assume(f"thicken by adding {how} rather than scaling the whole form")
    p.alt("muscle instead", "the arm as bulkier muscle rather than a scaled whole", how="muscle", value=.8)
    p.alt("fat instead", "a softer, heavier arm rather than a scaled whole", how="fat", value=.6)
    if side != "both": p.alt("both arms", "a one-sided change reads as a mistake unless deliberate", side="both")
    items = []
    if not legacy:
        F = st.figures[fig]; base = F["body_id"]
        for s in which:
            iid = f"{base}_arm_{s}"; it = _item(st, iid)
            if it is None: p.refuse("NOTHING_TO_EDIT", f"no arm item {iid}", "the figure has no body op")
            sp = it.get("spec") or {}
            if how == "scale": set_ = {"scale": round(float(sp.get("scale", 1.0)) * amount, 3)}
            else: set_ = {how: float(c.get("value", .8))}
            p.update(iid, set_); items.append(iid); p.entity(f"{fig}.arm_{s}")
    else:
        for o in limbs[fig]:
            bone = o["bone"]; s = bone.rsplit("_", 1)[1]
            if s not in which: continue
            iid = o.get("id")
            if not iid: p.refuse("NOTHING_TO_EDIT", f"a limb on figure {fig} has no id", "give limb ops an id so they can be addressed")
            p.update(iid, {"scale": round(float(o.get("scale", 1.0)) * amount, 3)}); items.append(iid); p.entity(iid)
        if not items: p.refuse("NOTHING_TO_EDIT", f"no drawn arm on side {side}", "this figure's arms are not limb ops")
    def verify(old, new, imp):
        F0 = old.figures[fig]; F1 = new.figures[fig]; mv = 0.0
        for n, a in F0["joints"].items(): mv = max(mv, float(np.abs(np.asarray(a, float) - np.asarray(F1["joints"][n], float)).max()))
        rig0, rig1 = F0["meta"].get("rig"), F1["meta"].get("rig")
        if rig0:
            for n in rig0["joints3d"]: mv = max(mv, float(np.abs(np.asarray(rig0["joints3d"][n], float) - np.asarray(rig1["joints3d"][n], float)).max()))
        ratios = {i: round(_area(new, i) / max(_area(old, i), 1e-6), 3) for i in items}
        out = []
        if mv > 1e-6: out.append(_P("JOINT_MOVED", fig, f"a joint moved by {mv:.4f} units", "this edit must not change the skeleton"))
        if how == "scale" and any((amount > 1) != (v > 1) or abs(v - 1) < .005 for v in ratios.values()): out.append(_P("ARM_UNCHANGED", ",".join(items), f"the arm's area did not change as asked: {ratios}", "the arm is drawn by something this command cannot reach"))
        return out, {"max_joint_move": round(mv, 6), "arm_area_ratio": ratios}
    p.verify = verify
    p.note = f"thicken arm {','.join(which)} of {fig}"


# ===================================================================== heads
def _heads(doc):
    return {r["op"]["name"]: r for r in _recs(doc, ("head", "portrait"))}


def _head_of(doc, st, p):
    heads = _heads(doc)
    name = _choose(p, "head", sorted(heads), "head")
    return name, heads[name]


TURN_WORDS = {"left": -30.0, "right": 30.0, "front": 0.0, "profile_left": -80.0, "profile_right": 80.0, "three_quarter_left": -35.0, "three_quarter_right": 35.0}


def c_turn_head(doc, st, p):
    c = p.cmd; name, rec = _head_of(doc, st, p); o = rec["op"]; y0 = float(o.get("yaw", 0.0))
    if "yaw" in c: y1 = float(c["yaw"])
    elif "by" in c: y1 = y0 + float(c["by"])
    elif c.get("to") in TURN_WORDS:
        y1 = TURN_WORDS[c["to"]]
        p.assume(f"turn '{c['to']}' means image-{c['to'].split('_')[-1]} (the viewer's side), yaw {y1:g}; send \"frame\": \"character\" for the character's own {c['to']}")
        if c.get("frame") == "character" and c["to"] not in ("front",): y1 = -y1
        elif c.get("frame") is None and c["to"] != "front": p.alt("character's side", "'left' can mean the viewer's left or the character's own left", frame="character")
    elif "to" in c: p.refuse("BAD_PARAM", f"unknown direction '{c['to']}'", ", ".join(TURN_WORDS))
    else: p.ask("how far should the head turn?", "to", [w for w, v in TURN_WORDS.items() if abs(v - y0) >= .5])
    if abs(y1) > YAW_LIMIT: p.refuse("OUT_OF_RANGE", f"yaw {y1:g} is past {YAW_LIMIT:g}: these ops construct a head from the front round to profile, and the back of a head is not modelled", "ask for a yaw within 90 degrees of the front, or draw a back view with a separate op")
    if abs(y1 - y0) < .5: p.refuse("NOTHING_TO_EDIT", f"the head already faces yaw {y0:g}", "ask for a different angle")
    set_ = {"yaw": y1}
    if o["op"] == "portrait":
        by0 = float(o.get("body_yaw", .35 * y0))     # pinned, or the portrait's default .35*yaw would turn the shoulders with the head
        set_["body_yaw"] = by0
        p.assume(f"only the head turns: body_yaw is held at {by0:g}, otherwise the shoulders would rotate with it")
    else:
        p.assume("the head op draws its own neck and plain bust, and these re-fit under the turned head")
    p.update(rec["id"], set_, match=(o["op"], "name", name)); p.entity(name)
    p.assume("identity: character, hair, palette and expression are unchanged in the op; only the pose keys differ")
    allowed = {"yaw", "body_yaw", "cause"}
    def verify(old, new, imp):
        import portrait as PT
        out = []; meas = {"yaw": [y0, y1]}
        o1 = next(r["op"] for r in new_doc_recs(doc, o["op"]) if r["op"].get("name") == name)
        diff = {k for k in set(o) | set(o1) if o.get(k) != o1.get(k)} - allowed
        if diff: out.append(_P("IDENTITY_OP_CHANGED", name, f"the edit changed {sorted(diff)}", "a head turn may only change pose"))
        F0, F1 = old.portraits[name]["forms"], new.portraits[name]["forms"]
        meas["identity_pose_keys_changed"] = sorted({k for k in set(o) | set(o1) if o.get(k) != o1.get(k)} - {"cause"})
        if "q" in F0: meas["identity_q_equal"] = F0["q"] == F1["q"]
        if F0.get("identity") and F1.get("identity"):
            v0, v1 = F0["identity"]["view"], F1["identity"]["view"]; spread = max(abs(v0[k] - v1[k]) / max(1e-6, abs(v0[k])) for k in v0)
            meas["identity_ratio_change"] = round(spread, 4)
            if spread > .12: out.append(_P("HEAD_IDENTITY", name, f"proportions changed by {spread * 100:.0f}% with the turn", "the head op changed the character", "FAIL"))     # .12: portrait.py HEAD_IDENTITY threshold
        heads = [q for q in PT.check(new)[0] if q.get("code") == "HEAD_FAR_EYE_OUTSIDE" and q.get("where") == name]
        out += [dict(q, severity="WARN") for q in heads]
        return out, meas
    p.verify = verify
    p.note = f"turn head {name} to yaw {y1:g}"


def new_doc_recs(doc, kind): return [r for r in doc.effective()[0] if r["op"].get("op") == kind]


EYE_RE = re.compile(r"(eye|iris|pupil|lash|crease|spark|lid)", re.I)


def c_gaze(doc, st, p):
    c = p.cmd; name, rec = _head_of(doc, st, p); o = rec["op"]
    if "at" not in c:
        at_viewer = o.get("gaze_at") is None and not (o.get("expression") or {}).get("gaze") if isinstance(o.get("expression", {}), dict) else False
        opts = ["@" + a for a in sorted(st.anchors) if not a.startswith(("fig.", "hand.", "head.", "body."))][:5] + [e for e in sorted(st.entities) if e.split(".")[0] != name][:4]
        if not (at_viewer and abs(float(o.get("yaw", 0))) < 1): opts.append("viewer")
        if not opts: p.refuse("NO_TARGET", "nothing in this document to look at, and the eyes already meet the viewer", "give \"at\": [x, y]")
        p.ask("what should the eyes look at?", "at", opts, "the target decides everything about a gaze")
    tgt = c["at"]
    if tgt == "viewer":
        set_ = {"gaze_at": None, "look_at_viewer": 1.0} if o["op"] == "head" else {"expression": {"gaze": [0.0, 0.0]}, "look_at_viewer": 1.0}
        p.assume("'viewer' means the eyes meet the camera: look_at_viewer 1, no target point")
    else:
        pt = _named_point(st, tgt)
        if pt is None: p.refuse("UNKNOWN_TARGET", f"cannot resolve gaze target '{tgt}'", "a [x, y] point, \"@anchor\", or an entity or item name")
        if o["op"] == "head":
            set_ = {"gaze_at": [round(pt[0], 2), round(pt[1], 2), 1.1]}
            p.assume("a canvas point is looked at from the head's depth, with the eyeballs rotating in their sockets (expression.gaze_angles)")
        else:
            cx, cy = o["at"]; H = float(o["h"]); gx = float(np.clip((pt[0] - cx) / (1.2 * H), -1, 1)); gy = float(np.clip((pt[1] - cy) / (1.2 * H), -1, 1))
            set_ = {"expression": {"gaze": [round(gx, 3), round(gy, 3)]}}
            p.assume(f"a portrait stores gaze in head space: target {pt} maps to gaze {[round(gx, 2), round(gy, 2)]} (estimated: 1.2 heads of offset is the full turn)")
        p.alt("meet the viewer", "if the eyes should hold the camera instead of the object", at="viewer")
    p.update(rec["id"], set_, match=(o["op"], "name", name)); p.entity(f"{name}.iris_l", f"{name}.iris_r")
    def verify(old, new, imp):
        out = []
        extra = _changed_outside(imp, lambda i: EYE_RE.search(i) is not None)
        if extra: out.append(_P("GAZE_TOUCHED_FACE", extra[0], f"a gaze change altered {len(extra)} non-eye item(s): {extra[:5]}", "the op that draws the head changed more than the eyes"))
        if not (imp["items_changed"]): out.append(_P("GAZE_UNCHANGED", name, "nothing about the eyes changed", "the head may already look there"))
        return out, {"eye_items_changed": len(imp["items_changed"]), "gaze_deg": new.portraits[name]["forms"].get("gaze"), "pixels_changed": imp["pixels"]["pixels"]}
    p.verify = verify
    p.note = f"gaze of {name}"


# ===================================================================== garments
def _garment_check(st):
    table = next(t for k, _m, t in OPS.load_plugins("checks", "CHECKS") if k == "checks/garment")
    probs, stats = table["garment"](st, {})
    return probs


def _garments(doc): return {r["op"].get("id"): r for r in _recs(doc, ("garment",))}


def c_fit_sleeve(doc, st, p):
    c = p.cmd; gs = _garments(doc); gid = _choose(p, "garment", sorted(gs), "garment")
    rec = gs[gid]; o = rec["op"]; it = _item(st, gid); meta = it.get("garment") if it else None
    if meta is None: p.refuse("NOTHING_TO_EDIT", f"garment {gid} has no contract", "redraw it with the current garment op")
    if not o.get("sleeves") or o["sleeves"] == "none":
        p.refuse("NO_SLEEVE", f"garment '{gid}' has no sleeves to fit", "add sleeves first, or pick another garment",
                 [{"label": "add long sleeves", "why": "there is no sleeve yet to fit; an explicit update, not a guess", "ops": [{"op": "update", "target": gid, "set": {"sleeves": "long"}}]}])
    F = st.figures[o["figure"]]; rig = F["meta"]["rig"]; j3 = {k: np.asarray(v, float) for k, v in rig["joints3d"].items()}
    def elbow(s):
        a = j3[f"sh_{s}"] - j3[f"el_{s}"]; b = j3[f"wr_{s}"] - j3[f"el_{s}"]
        return float(np.degrees(np.arccos(np.clip((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1))))
    bent = {s: elbow(s) for s in ("l", "r") if elbow(s) < SLEEVE_STRAIGHT}
    side = c.get("side")
    if side is None:
        if not bent: p.refuse("NO_BENT_ELBOW", f"neither elbow is bent below {SLEEVE_STRAIGHT:g} degrees on figure {o['figure']}: {[round(elbow(s)) for s in ('l', 'r')]}", "bend the elbow first (update the figure's rig), then fit the sleeve")
        if len(bent) > 1: p.ask("which sleeve?", "side", ["r", "l", "both"], "both elbows are bent; which sleeve should be refit is a design choice")
        side = next(iter(bent)); p.assume(f"the only bent elbow, the {side} (at {bent[side]:.0f} degrees)")
    elif side not in ("r", "l", "both"): p.refuse("BAD_PARAM", f"unknown side '{side}'", "r|l|both")
    elif side != "both" and side not in bent: p.refuse("NO_BENT_ELBOW", f"the {side} elbow is at {elbow(side):.0f} degrees, not bent", "name a bent elbow, or bend it first")
    bs = [s for s in ("l", "r") if s in bent] if side == "both" else [side]
    worst = min(bent[s] for s in bs)
    frac = float(np.clip((SLEEVE_STRAIGHT - worst) / 100.0, 0, 1))
    report_ease = float(meta["report"]["ease"]); cur = float(o.get("sleeve_ease", report_ease))
    new_e = round(max(cur, report_ease) + ELBOW_EASE * frac, 3)
    set_ = {}
    if new_e > cur + 5e-4: set_["sleeve_ease"] = new_e; p.assume(f"sleeve ease {cur:.3f} -> {new_e:.3f} hu (estimated: {ELBOW_EASE} hu more at a right angle, because a bent elbow needs slack on its outer side)")
    has_drape = bool(o.get("drape"))
    want_drape = bool(c.get("drape"))
    if want_drape and not has_drape: set_["drape"] = True
    if not want_drape and not has_drape: p.alt("with drapery folds", "draw the elbow compression folds through the drapery engine too: this re-derives every fold on the garment, not only the sleeve", drape=True)
    if not set_: p.refuse("NOTHING_TO_EDIT", f"sleeve already eased to {cur:.3f} and draped for this bend", "ask for something more specific (e.g. more ease)")
    p.assume("sleeve ease is one value for both sleeves of a garment: the unbent sleeve loosens by the same amount")
    p.update(gid, set_)
    if want_drape and not has_drape and not _recs_drapery(doc, gid): p.op({"op": "drapery", "garment": gid, "layer": o.get("layer", "costume")}); p.assume("drape: the whole garment's folds are re-derived, including the bodice")
    p.entity(f"{o['figure']}.{gid}", *[f"{o['figure']}.arm_{s}" for s in bs])
    armbase = F.get("body_id")
    def cover(st_):
        out = {}
        for s in bs:
            arm = SC.item_geom(_item(st_, f"{armbase}_arm_{s}")) if armbase and _item(st_, f"{armbase}_arm_{s}") else None
            sl = SC.item_geom(_item(st_, f"{gid}_sleeve_{s}")) if _item(st_, f"{gid}_sleeve_{s}") else None
            if arm is None or sl is None: continue
            out[s] = round(float(arm.difference(sl).area) / max(arm.area, 1e-6), 4)
        return out
    def verify(old, new, imp):
        p0 = [q for q in _garment_check(new) if q.get("severity") == "FAIL"]; meas = {"elbow_deg": {s: round(elbow(s), 1) for s in bs}, "arm_uncovered_frac": cover(new), "arm_uncovered_frac_before": cover(old), "sleeve_ease": [cur, new_e]}
        out = []
        for q in p0: out.append(_P(q["code"], q["where"], q["detail"], q.get("fix", ""), "FAIL"))
        for s, v in cover(new).items():
            v0 = cover(old).get(s, 0.0)
            if v > v0 + .05 + 1e-6: out.append(_P("SLEEVE_UNCOVERED", f"{gid}_sleeve_{s}", f"the arm shows through the sleeve: {v * 100:.0f}% uncovered, was {v0 * 100:.0f}%", "the bend is too deep for this sleeve"))
        return out, meas
    p.verify = verify
    p.note = f"fit sleeve of {gid} to the bent elbow(s) {bs}"


def _recs_drapery(doc, gid): return [r for r in _recs(doc, ("drapery",)) if r["op"].get("garment") == gid]


NECK_SHAPES = ("crew", "scoop", "v", "square", "boat", "halter", "sweetheart")


def c_reshape_neckline(doc, st, p):
    c = p.cmd; gs = _garments(doc); ports = {r["op"]["name"]: r for r in _recs(doc, ("portrait",))}
    names = sorted(gs) + [n for n in sorted(ports) if n not in gs]
    gid = _choose(p, "garment", names, "garment or portrait dress")
    keys = {k: c[k] for k in ("shape", "depth", "width", "back") if k in c}
    if not keys: p.ask("what should change: the shape or the depth?", "shape", list(NECK_SHAPES), "a neckline is a shape and a depth; neither was given")
    if gid in ports and gid not in gs:
        o = ports[gid]["op"]; gar = dict(o.get("garment") or {})
        if "depth" not in keys or set(keys) - {"depth"}:
            p.refuse("UNSUPPORTED", "a portrait dress can only change the neckline's depth: it has no neckline shape or width", "send {\"depth\": y} in heads below the sternal notch, or redraw with a garment op")
        d = float(keys["depth"])
        if not (.15 <= d <= 1.2): p.refuse("OUT_OF_RANGE", f"a portrait neckline depth of {d} heads leaves the torso surface the dress is built on (estimated range .15-1.2)", "ask for a depth between .15 and 1.2")
        cur = float(gar.get("neckline", .52)); dip = float(gar.get("dip", .66))
        set_ = {"garment": {"neckline": round(d, 3), "dip": round(d + (dip - cur), 3)}}
        p.assume("the dip of the neckline moves with it, keeping its depth below the edge")
        p.update(ports[gid]["id"], set_, match=("portrait", "name", gid)); p.entity(f"{gid}.dress", f"{gid}.dress.neckline")
        def verify(old, new, imp):
            import portrait as PT
            probs = [q for q in PT.check(new)[0] if "TORSO_EXPOSED" in q.get("code", "") or "NECKLINE" in q.get("code", "")]
            out = [dict(q, severity=q.get("severity", "WARN")) for q in probs]
            return out, {"neckline": [cur, d]}
        p.verify = verify
        p.note = f"move the portrait neckline of {gid}"
        return
    rec = gs[gid]; o = rec["op"]; nl = dict(o.get("neckline") or {})
    if "shape" in keys and keys["shape"] not in NECK_SHAPES: p.refuse("BAD_PARAM", f"unknown neckline shape '{keys['shape']}'", ", ".join(NECK_SHAPES))
    new = dict(nl, **keys)
    if "depth" in keys: p.alt("as deep as coverage allows", "if the exact depth is impossible, take the deepest the garment can reach", accept_clamp=True)
    p.update(gid, {"neckline": new}); p.entity(f"{o['figure']}.{gid}")
    accept = bool(c.get("accept_clamp"))
    def verify(old, new_st, imp):
        it = _item(new_st, gid); clamped = (it.get("garment") or {}).get("clamped") or {}
        probs = _garment_check(new_st); bad = [q for q in probs if q.get("severity") == "FAIL" and q.get("where", "").startswith(gid) or q.get("code") in ("GARMENT_CONTRADICTION",)]
        out = [_P(q["code"], q["where"], q["detail"], q.get("fix", ""), "FAIL") for q in bad]
        if clamped and not accept:
            k = next(iter(clamped)); v = clamped[k]
            out.append(_P("COVERAGE_LIMIT", gid, f"{k}: asked for {v.get('asked')}, the garment can only reach {v.get('used')}: {v.get('why')}", "accept the limit with \"accept_clamp\": true, or choose a different design"))
        elif clamped: out.append(_P("COVERAGE_LIMIT_TAKEN", gid, f"neckline clamped to keep coverage: {clamped}", "as asked", "WARN"))
        cov_codes = sorted({q["code"] for q in probs if "EXPOSED" in q["code"] or "NECKLINE" in q["code"] or "CONTRADICTION" in q["code"]})
        return out, {"coverage_problems": cov_codes, "clamped": bool(clamped)}
    p.verify = verify
    p.note = f"reshape neckline of {gid}: {keys}"


# ===================================================================== hands and props
def _hands(doc): return {r["op"]["id"]: r for r in _recs(doc, ("hand",))}


def _long_axis(g):
    """(unit-less long edge vector, long side, short side) of a geometry's minimum rotated rectangle"""
    xs = list(g.minimum_rotated_rectangle.exterior.coords)[:4]
    e0 = np.array(xs[1]) - np.array(xs[0]); e1 = np.array(xs[2]) - np.array(xs[1]); L0, L1 = float(np.linalg.norm(e0)), float(np.linalg.norm(e1))
    return (e0, L0, L1) if L0 >= L1 else (e1, L1, L0)


def _handle_candidates(st):
    """drawn props a hand could really close on: long enough, the right thickness for some hand here, and not part of a body or a hand"""
    out = []
    Ls = [float(h["L"]) * float(h.get("px_per_L", 1.0)) for k, h in (getattr(st, "hand_reports", {}) or {}).items() if k != "_held"]
    for L in st.layers:
        for it in raw_items(L):
            g = SC.item_geom(it) if it.get("kind") == "shape" else None
            if g is None or g.is_empty or (it.get("_mark") or {}).get("kind") in BODY_RECIPES: continue
            _, a, b = _long_axis(g)
            if a >= HANDLE_ASPECT * b and any(GRIP_R_LIMIT[0] <= b / 2 / hl <= GRIP_R_LIMIT[1] for hl in Ls): out.append(it["id"])
    return out


def _handle_of(st, spec, p):
    """-> {at, dir, r, axis} of a handle from an item or a held prop, or the given numbers. `dir` as the hand op wants it: degrees, canvas, y up."""
    held = (getattr(st, "hand_reports", {}) or {}).get("_held", {})
    if isinstance(spec, dict):
        for k in ("at", "dir", "radius"):
            if k not in spec: p.refuse("BAD_PARAM", f"a handle needs {k}", 'an item id, a held prop id, or {"at": [x, y], "dir": deg, "radius": units}')
        return {"at": [float(spec["at"][0]), float(spec["at"][1])], "dir": float(spec["dir"]), "r": float(spec["radius"]), "item": None}
    if spec in held:
        h = held[spec]; a, b = np.asarray(h["axis"][0], float), np.asarray(h["axis"][1], float); d = b - a; return {"at": ((a + b) / 2).tolist(), "dir": math.degrees(math.atan2(-d[1], d[0])), "r": float(h["r0"]), "item": spec, "axis": [a, b], "held_by": h["hands"]}
    it = _item(st, spec) if isinstance(spec, str) else None
    g = SC.item_geom(it) if it else None
    if g is None or g.is_empty: p.refuse("UNKNOWN_TARGET", f"no handle '{spec}'", "name a drawn item, a held_prop, or give {\"at\", \"dir\", \"radius\"}")
    lv, Ll, Ls = _long_axis(g)
    if Ll < HANDLE_ASPECT * Ls: p.refuse("NOT_A_HANDLE", f"'{spec}' is {Ll:.0f} by {Ls:.0f} units: not long enough to read as a handle (estimated: at least {HANDLE_ASPECT}:1)", "name a long thin part, or give the shaft directly")
    c = np.array([g.centroid.x, g.centroid.y]); u = lv / Ll
    return {"at": c.tolist(), "dir": math.degrees(math.atan2(-u[1], u[0])), "r": Ls / 2.0, "item": spec, "axis": [c - u * Ll / 2, c + u * Ll / 2]}


def c_rebuild_grip(doc, st, p):
    c = p.cmd; hands = _hands(doc)
    if "handle" not in c:
        cands = _handle_candidates(st)
        held = list((getattr(st, "hand_reports", {}) or {}).get("_held", {}))
        opts = held + cands
        if not opts: p.refuse("NOTHING_TO_EDIT", "no handle to grip in this document", "draw the handle first, or give {\"at\", \"dir\", \"radius\"}")
        p.ask("which handle?", "handle", opts[:8], "the hand can only be closed around one thing")
    hd = _handle_of(st, c["handle"], p)
    # a held prop names the hands that hold it
    hid = c.get("hand")
    if hid is None and hd.get("held_by"):
        hs = hd["held_by"]; p.assume(f"the hands already holding '{c['handle']}': {hs}")
    else:
        hs = [_choose(p, "hand", sorted(hands), "hand")]
    for h in hs:
        if h not in hands: p.refuse("UNKNOWN_TARGET", f"no hand '{h}'", f"hands: {_names(st, hands)}")
    rep0 = getattr(st, "hand_reports", {})
    pos = {}
    for h in hs:
        o = hands[h]["op"]; L = float(rep0[h]["L"]) * float(rep0[h].get("px_per_L", 1.0)); wr = np.asarray(st.anchors[f"hand.{h}.wr"], float)
        r = hd["r"] / L
        if not (GRIP_R_LIMIT[0] <= r <= GRIP_R_LIMIT[1]):
            p.refuse("GRIP_WONT_CLOSE", f"a handle of radius {hd['r']:.1f} units is {r:.3f} hand lengths: outside what a hand of length {L:.0f} can close on ({GRIP_R_LIMIT[0]}-{GRIP_R_LIMIT[1]}, estimated)", "scale the handle or the hand")
        # the point on the handle nearest the wrist, so a straight drawn hand ends up where it can
        if hd.get("axis"):
            a, b = [np.asarray(q, float) for q in hd["axis"]]; u = (b - a) / max(np.linalg.norm(b - a), 1e-6)
            t = float(np.clip((wr - a) @ u, 0, np.linalg.norm(b - a))); pt = (a + u * t).tolist()
        else: pt = hd["at"]
        grip = {"at": [round(pt[0], 2), round(pt[1], 2)], "dir": round(hd["dir"], 2), "radius": round(r, 4)}
        set_ = {"pose": "grip", "grip": grip}
        if not o.get("figure"): set_["at"] = [round(pt[0], 2), round(pt[1], 2)]
        else: p.assume(f"hand {h} is on a rigged figure, so its wrist stays with the arm; the grip's axis and radius change, and the result is checked for reach")
        pos[h] = {"pt": pt, "L": L, "r": r}
        p.update(hands[h]["id"], set_, match=("hand", "id", h))
        p.entity(f"hand.{h}")
    # a held prop's own handle is built from these hands, so it follows them; a drawn handle stays where it was drawn
    if hd.get("item"): p.entity(hd["item"])
    if hd.get("held_by"): p.assume("the held prop re-derives from these grips, so it follows")
    def verify(old, new, imp):
        out = []; meas = {"radius_hl": {}, "fingers_in_contact": {}, "grip_centre_gap": {}}
        for h in hs:
            rep = new.hand_reports[h]; g = rep.get("grip")
            if not g: out.append(_P("GRIP_MISSING", h, "the hand did not solve a grip", "see the hand op")); continue
            fingers = g["fingers"]; meas["fingers_in_contact"][h] = sum(1 for v in fingers.values() if v.get("contact"))
            if meas["fingers_in_contact"][h] < 4: out.append(_P("GRIP_OPEN", h, f"only {meas['fingers_in_contact'][h]} of 4 fingers reach the handle", "the handle is too thick for this hand"))
            meas["radius_hl"][h] = round(float(g["shaft"]["R"]), 4)
            c1 = new.anchors.get(f"hand.{h}.c")
            axis = hd.get("axis")
            if hd.get("held_by"): axis = new.hand_reports["_held"][hd["item"]]["axis"]      # the prop is rebuilt through these grips, so its old axis no longer exists
            if axis and c1 is not None:
                a, b = [np.asarray(q, float) for q in axis]; u = (b - a) / max(np.linalg.norm(b - a), 1e-6); d = np.asarray(c1, float) - a; off = float(np.linalg.norm(d - u * (d @ u)))
                t = float(d @ u); meas["grip_centre_gap"][h] = round(off, 2)
                tol = hd["r"] * 1.5 + 2.0   # estimated: a grip centre within about 1.5 shaft radii of the axis still reads as on the handle
                if off > tol or t < -hd["r"] or t > np.linalg.norm(b - a) + hd["r"]:
                    out.append(_P("GRIP_OFF_HANDLE", h, f"the hand's grip centre is {off:.1f} units from the handle axis (t={t:.0f}): the wrist cannot reach it", "move the wrist through the figure's rig ik, or use a nearer handle"))
        return out, meas
    p.verify = verify
    p.note = f"rebuild grip of {hs} around {c['handle'] if isinstance(c['handle'], str) else 'the given shaft'}"


def c_bind_prop(doc, st, p):
    c = p.cmd; hands = _hands(doc); hid = _choose(p, "hand", sorted(hands), "hand")
    if f"hand.{hid}.c" not in st.anchors: p.refuse("NOT_GRIPPING", f"hand '{hid}' has no grip", "close it around something first (rebuild_grip)")
    prop = c.get("prop")
    if prop is None: p.ask("which drawn prop should follow the hand?", "prop", [it["id"] for L in st.layers for it in raw_items(L) if it.get("kind") in ("shape", "stroke", "material")][:8])
    targets = _expand_targets(st, prop, p)
    an = st.anchors; rest = {"c": [float(an[f"hand.{hid}.c"][0]), float(an[f"hand.{hid}.c"][1])], "ax": [float(an[f"hand.{hid}.ax"][0]), float(an[f"hand.{hid}.ax"][1])]}     # exact: a rounded rest pose would nudge the prop when it is bound
    p.op({"op": "prop_follow", "target": targets, "hand": hid, "rest": rest})
    p.assume("the prop is carried rigidly: it does not bend to the hand, only moves and turns with its grip")
    p.entity(f"hand.{hid}", *[e for t in targets for e in [SC.entity_of(st, t)] if e])
    def verify(old, new, imp):
        out = []
        for t in targets:
            g0, g1 = SC.item_geom(_item(old, t)), SC.item_geom(_item(new, t))
            if g0 is None or g1 is None or g0.is_empty or g1.is_empty or g0.centroid.distance(g1.centroid) > 1e-3 or abs(g0.area - g1.area) > 1e-3:
                out.append(_P("PROP_MOVED_ON_BIND", t, "binding should not move the prop", "the hand moved since rest was read")); break
        return out, {"bound_items": len(targets)}
    p.verify = verify
    p.note = f"bind {targets} to hand {hid}"


def _expand_targets(st, ref, p):
    if isinstance(ref, list): return ref
    if ref in st.entities: return [e["item"] for e in SC.items_of(st, ref)]
    w = getattr(st, "weapons", {}) or {}
    if ref in w:
        with core.untraced(): return [it["id"] for L in st.layers for it in raw_items(L) if (it.get("spec") or {}).get("weapon") == ref]
    it = _item(st, ref)
    if it is None: p.refuse("UNKNOWN_TARGET", f"no prop '{ref}'", "name an item, an entity or a weapon id")
    return [ref]


# ===================================================================== foliage
def _trees(doc, st):
    out = {}
    for r in _recs(doc, ("tree3d", "scatter3d")):
        o = r["op"]; name = o.get("name")
        if o["op"] == "scatter3d" and o.get("kind", "tree") != "tree": continue
        out[name] = r
    return out


def c_simplify_foliage(doc, st, p):
    c = p.cmd; trees = _trees(doc, st); tgt = c.get("target")
    if not trees: p.refuse("NOTHING_TO_EDIT", "this document has no foliage drawn by tree3d or scatter3d", "this command simplifies drawn trees; hand-drawn foliage has no masses to fall back to")
    if tgt is None:
        if len(trees) > 1: p.ask("which foliage?", "target", sorted(trees) + ["all"], "simplify the whole landscape, or keep the near tree detailed?")
        tgt = next(iter(trees)); p.assume(f"the only tree, '{tgt}'")
    which = sorted(trees) if tgt == "all" else [tgt]
    if tgt != "all" and tgt not in trees:
        ent = {t for t in trees if t == tgt or (tgt.startswith(t + "."))}
        if not ent: p.refuse("UNKNOWN_TARGET", f"no tree '{tgt}'", f"trees: {_names(st, trees)}")
        which = sorted(ent)
    want = c.get("level")
    if want is not None and int(want) not in (1, 2, 3): p.refuse("BAD_PARAM", f"level {want}", "1 clusters, 2 crown masses, 3 flat silhouette")
    plan = []
    for n in which:
        o = trees[n]["op"]; rec = st.rulers.get(f"land:{o.get('camera', 'cam')}:{n}") or {}
        cur = int(o["lod"]) if str(o.get("lod", "auto")).isdigit() else None
        if o["op"] == "tree3d": cur_eff = cur if cur is not None else int(rec.get("lod", 0))
        else: cur_eff = cur if cur is not None else min((rec.get("lods") or {0: 0}), default=0)
        new_lod = int(want) if want is not None else min(int(cur_eff) + 1, 2)      # masses: level 2 (landscape.py lod table); 3 is a flat silhouette, asked for explicitly
        if new_lod <= int(cur_eff):
            if len(which) == 1: p.refuse("NOTHING_TO_EDIT", f"'{n}' is already at level {cur_eff}, as simple as this level or simpler", "ask for level 3 (silhouette), or simplify something else")
            continue
        plan.append((n, trees[n], new_lod, cur_eff))
    if not plan: p.refuse("NOTHING_TO_EDIT", "nothing is above the asked level of simplification", "ask for a higher level")
    p.assume("readable masses means the tree's own level-of-detail ladder (landscape.py draw_tree): branches and leaf clusters collapse into crown masses, position and height stay")
    for n, r, new_lod, cur_eff in plan:
        p.update(r["id"], {"lod": new_lod}, match=(r["op"]["op"], "name", n)); p.entity(n)
    if len(which) == 1 and len(trees) > 1: p.alt("all foliage", "simplify every tree so the picture keeps one level of detail", target="all")
    def verify(old, new, imp):
        out = []; meas = {}
        for n, r, new_lod, cur_eff in plan:
            items = [i for i in imp["items_changed"] + imp["items_removed"] if i == n or i.startswith(n + ".")]
            n0 = sum(len(_item(old, i).get("pieces") or []) for i in items if _item(old, i))
            n1 = sum(len(_item(new, i).get("pieces") or []) for i in items if _item(new, i))
            meas[n] = {"pieces": [n0, n1], "lod": [cur_eff, new_lod]}
            if n1 >= n0: out.append(_P("NOT_SIMPLER", n, f"foliage did not get simpler: {n0} pieces -> {n1}", "this tree may already be at that level"))
        return out, meas
    p.verify = verify
    p.note = f"simplify foliage {[x[0] for x in plan]}"


# ===================================================================== materials
def _passes(doc, kind): return _recs(doc, (kind,))


def _pass_covers(st, op, item):
    """does this material or light pass read this surface? by items, root (an entity tree), or layer"""
    if item in (op.get("surfaces") or {}): return True
    if item in (op.get("items") or []): return True
    it = _item(st, item)
    if it is None: return False
    if op.get("root") and any(e == op["root"] or e.startswith(op["root"] + ".") for e in [l["entity"] for l in st.links.get(item, [])]): return True
    if op.get("layers"):
        for L in st.layers:
            if L.name in op["layers"] and any(x["id"] == item for x in raw_items(L)): return True
    return False


def _recolor(st, doc, p, items, mat):
    for i in items:
        if _item(st, i).get("kind") != "shape": p.refuse("NOT_RECOLOURABLE", f"item '{i}' is not a filled shape", "recolour its owner op directly")
    ref = _tint_palette(doc, p, mat)
    for i in items: p.update(i, {"fill": ref})


def _tint_palette(doc, p, mat):
    """a named palette colour for a material's flat tint. A name, not a hex, because shading passes and garments derive .shadow, .deep and .lining from the fill's name"""
    if mat not in MATERIAL_TINT: p.refuse("NO_TINT", f"no estimated flat colour for material '{mat}'", f"set \"fill\" yourself, or use one of {sorted(MATERIAL_TINT)}")
    pals = _recs(doc, ("palette",))
    if not pals: p.refuse("NO_PALETTE", "this document has no palette op to add the colour to", "add a palette first")
    ref = f"mat_{mat}"; rgb = np.array([int(MATERIAL_TINT[mat][i:i + 2], 16) for i in (1, 3, 5)], float)
    tone = lambda k: "#" + "".join(f"{int(v * k):02x}" for v in rgb)       # estimated value steps
    p.update(pals[-1]["id"], {"colors": {ref: {"base": MATERIAL_TINT[mat], "shadow": tone(.72), "deep": tone(.52), "lining": tone(.42)}}}, match=("palette", None, None))
    p.assume(f"recolour: new palette colour '{ref}' {MATERIAL_TINT[mat]} with darker tones (estimated); send your own colour with an update of \"fill\" instead")
    return ref


def c_change_material(doc, st, p):
    import materials as MT, garment as GM
    c = p.cmd; tgt = c.get("target"); mat = c.get("material")
    if tgt is None: p.ask("which surface?", "target", sorted(st.entities)[:8] or [it["id"] for L in st.layers for it in raw_items(L)][:8])
    if mat is None: p.ask("which material?", "material", sorted(MT.MATERIALS)[:12])
    if mat not in MT.MATERIALS and mat not in MT._ALIAS: p.refuse("UNKNOWN_MATERIAL", f"no material '{mat}'", ", ".join(sorted(MT.MATERIALS)))
    # the items behind the name
    base = []
    if tgt in st.entities:
        base = [e["item"] for e in SC.items_of(st, tgt, role=("base", None))] or [e["item"] for e in SC.items_of(st, tgt)]
        if not base: p.refuse("NOTHING_TO_EDIT", f"entity '{tgt}' has no drawn items", "name a drawn entity")
    elif _item(st, tgt) is not None: base = [tgt]
    else: p.refuse("UNKNOWN_TARGET", f"no entity or item '{tgt}'", f"entities: {_names(st, st.entities)}")
    ents = [l["entity"] for i in base for l in st.links.get(i, [])]
    # 1 a material_pass already reads this surface: swap the material in the pass; construction and light are untouched
    for r in reversed(_passes(doc, "material_pass")):
        if any(_pass_covers(st, r["op"], i) for i in base):
            keys = [i for i in base if _pass_covers(st, r["op"], i)]
            set_ = {"surfaces": {k: {"material": mat} for k in keys}}
            p.update(r["id"], set_, match=("material_pass", "id", r["op"].get("id"))); p.entity(tgt, *ents)
            p.assume(f"swapped in the existing material pass '{r['op'].get('id')}', so only material marks change; construction and light items keep their pixels")
            if c.get("recolor"): _recolor(st, doc, p, keys, mat)
            elif mat in MATERIAL_TINT: p.alt("also recolour", "changing the material leaves the flat colour as drawn; a gold ring on a blue fill still looks blue", recolor=True)
            def verify(old, new, imp):
                bad = [i for i in imp["items_changed"] if i in base and not c.get("recolor")]
                out = [_P("CONSTRUCTION_CHANGED", bad[0], f"construction item {bad[0]} changed", "a material swap must not edit the surface")] if bad else []
                marks = [i for i in imp["items_changed"] + imp["items_added"] if i.startswith(r["op"].get("id", "") + "_")]
                if not marks: out.append(_P("MATERIAL_UNCHANGED", tgt, "no material marks changed", "this surface may already have the material"))
                return out, {"construction_items_changed": bad, "material_marks_changed": len(marks)}
            p.verify = verify; p.note = f"change material of {tgt} to {mat}"
            return
    # 2 a garment: its op owns the material and fold character
    gs = _garments(doc)
    gid = next((g for g in gs if g == tgt or f".{g}" in f".{tgt}" or any(i == g for i in base)), None)
    if gid:
        o = gs[gid]["op"]
        known = set(GM.cons()["materials"]);
        try:
            import drapery as DR
            extra = DR.extra_material(mat) is not None
        except Exception: extra = False
        if mat not in known and not extra: p.refuse("UNKNOWN_MATERIAL", f"a garment cannot be '{mat}': garment materials are {sorted(known)}", "pick one of those")
        set_ = {"material": mat}
        if c.get("recolor"):
            set_["fill"] = _tint_palette(doc, p, mat)
        p.update(gid, set_); p.entity(f"{o['figure']}.{gid}", *ents)
        if not c.get("recolor"):
            p.assume("a garment's material changes its stiffness and fold character; the fill colour is left as drawn")
            if mat in MATERIAL_TINT: p.alt("recolour too", "the cloth colour stays as it is unless a fill is set", recolor=True)
        construction = {"tubes": _item(st, gid)["garment"]["tubes"]}
        def verify(old, new, imp):
            it = _item(new, gid); t1 = it["garment"]["tubes"]; rep = it["garment"].get("report") or {}
            out = []
            if t1 != construction["tubes"]: out.append(_P("CONSTRUCTION_CHANGED", gid, f"tubes changed: {construction['tubes']} -> {t1}", "report this as an easel bug"))
            if rep.get("material") != mat: out.append(_P("MATERIAL_UNCHANGED", gid, f"garment material is {rep.get('material')}", "the op did not take"))
            a0 = _area(old, gid); a1 = _area(new, gid)
            return out, {"tubes_kept": t1 == construction["tubes"], "body_area_ratio": round(a1 / max(a0, 1e-6), 3), "material": rep.get("material")}
        p.verify = verify; p.note = f"change garment {gid} to {mat}"
        return
    # 3 no pass reads it yet: add one, on this surface only; ordinary op, removable
    target_items = [i for i in base if _item(st, i).get("kind") in ("shape", "material", "fill")] or base
    pid = f"mp_{re.sub(r'[^A-Za-z0-9_]', '_', str(tgt))}"
    p.op({"op": "material_pass", "id": pid, "items": target_items, "treatment": c.get("treatment", "cel"), "surfaces": {i: {"material": mat} for i in target_items}})
    p.entity(tgt, *ents)
    p.assume("no pass read this surface yet: one material_pass is added for it, under the current lights")
    def verify(old, new, imp):
        marks = [i for i in imp["items_added"] if i.startswith(pid)]
        out = [] if marks else [_P("MATERIAL_UNCHANGED", tgt, "the added pass produced no marks on this surface", "add a light guide, or a material with a stronger look")]
        return out, {"marks_added": len(marks)}
    p.verify = verify; p.note = f"add material {mat} to {tgt}"


# ===================================================================== light
LIGHT_WORDS = {"left": [-1, 0, .3], "right": [1, 0, .3], "above": [0, -1, .3], "top": [0, -1, .3], "upper left": [-.7, -.7, .3], "upper right": [.7, -.7, .3], "lower left": [-.7, .7, .3], "lower right": [.7, .7, .3], "front": [0, -.3, 1.0], "behind": [0, -.3, -.8], "back": [0, -.3, -.8]}


def _unit(v): v = np.asarray(v, float); return (v / max(float(np.linalg.norm(v)), 1e-9)).round(3).tolist()


def _shadow_items(st):
    out = {}
    for L in st.layers:
        for it in raw_items(L):
            i = it["id"]; m = it.get("light")
            if (m and m.get("role") in ("shade", "cast")) or i.endswith("_shade") or "_cast" in i or i.endswith("_form"): out[i] = it
    return out


def c_move_light(doc, st, p):
    c = p.cmd
    guides = [r for r in _recs(doc, ("light_guide",)) if r["op"].get("type", "directional") in ("directional", "point", "area")]
    globals_ = _recs(doc, ("light",))
    if not guides and not globals_: p.refuse("NO_LIGHT", "this document has no light op or light guide to move", "add a {\"op\": \"light\"} or light_guide first; shadows read one of those")
    # target
    if guides:
        lid = c.get("light")
        if lid is None:
            keys = [r for r in guides if r["op"].get("as", "key") == "key"]
            if len(keys) == 1:
                lid = keys[0]["op"]["id"]; p.assume(f"the key light '{lid}'")
            else: p.ask("which light?", "light", [r["op"]["id"] for r in guides], "several guides could carry the shadow side")
        if lid not in {r["op"]["id"] for r in guides}: p.refuse("UNKNOWN_TARGET", f"no light guide '{lid}'", f"guides: {_names(st, [r['op']['id'] for r in guides])}")
        rec = next(r for r in guides if r["op"]["id"] == lid); o = rec["op"]
    else:
        rec = globals_[-1]; o = rec["op"]; lid = "light"
        p.assume("the document has one global light; all shading follows it")
    is_point = o.get("type") in ("point", "area") or "pos" in o
    set_ = {}
    if is_point:
        if "pos" not in c and "to" not in c: p.ask("where should the point light go?", "pos", [[st.w * .25, st.h * .2, 200], [st.w * .75, st.h * .2, 200]], "a point light has a position, not a direction")
        if "pos" in c: set_["pos"] = [float(x) for x in c["pos"]]
        else: p.refuse("BAD_PARAM", "a point light needs \"pos\"", "give \"pos\": [x, y, z]")
    else:
        if "dir" in c:
            d = list(c["dir"]); set_["dir"] = [float(x) for x in d] if o["op"] == "light" else _unit(d if len(d) == 3 else d + [.3])
        elif "to" in c:
            w = str(c["to"]).replace("_", " ")
            if w not in LIGHT_WORDS: p.refuse("BAD_PARAM", f"unknown direction '{c['to']}'", ", ".join(LIGHT_WORDS))
            d = LIGHT_WORDS[w]; set_["dir"] = _unit(d) if o["op"] == "light_guide" else [float(x) for x in d[:2]]
            p.assume(f"'{w}' is on the image: the light now comes from there")
        else: p.ask("where should the light come from?", "to", list(LIGHT_WORDS))
    if not (o["op"] == "light_guide" and is_point) and "dir" not in set_ and "pos" not in set_: p.refuse("BAD_PARAM", "nothing to change", "give dir or to")
    p.update(lid if o["op"] == "light_guide" else rec["id"], set_, match=(o["op"], "id", o.get("id")) if o["op"] == "light_guide" else ("light", None, None))
    p.entity(lid)
    for other in guides:
        if other["op"]["id"] != lid: p.alt(f"move {other['op']['id']} instead", "another guide could carry the shadow side", light=other["op"]["id"])
    s0 = _shadow_items(st)
    if not s0: p.refuse("NO_SHADOWS", "no shading in this document reads a light; moving it would change nothing", "add shading (light_pass, a shaded body) before moving the light")
    def verify(old, new, imp):
        changed = [i for i in imp["items_changed"] + imp["items_added"] + imp["items_removed"] if i in _shadow_items(old) or i in _shadow_items(new)]
        out = []
        if not changed: out.append(_P("SHADOWS_UNCHANGED", lid, "the light moved but no shadow changed", "nothing depends on this light"))
        shift = {}
        for i in changed[:12]:
            a, b = _item(old, i), _item(new, i)
            if not a or not b: continue
            ga, gb = SC.item_geom(a), SC.item_geom(b)
            if ga is None or gb is None or ga.is_empty or gb.is_empty: continue
            shift[i] = round(math.hypot(gb.centroid.x - ga.centroid.x, gb.centroid.y - ga.centroid.y), 2)
        return out, {"shadow_items_changed": len(changed), "shadow_centroid_shift": shift, "light": set_}
    p.verify = verify
    p.note = f"move light {lid}"


# ===================================================================== depth separation
def _srgb_lum(rgb): return np.tensordot(rgb, [.2126, .7152, .0722], axes=([-1], [0]))


def _layer_stats(a, mask):
    """mean colour and contrast of the picture under a mask"""
    if not mask.any(): return None
    al = np.clip(a[..., 3], 1e-4, 1)[..., None]; rgb = np.clip(a[..., :3] / al, 0, 1)[mask]
    return rgb.mean(axis=0), float(_srgb_lum(rgb).std())


def _mask_of(st, geom):
    from PIL import Image, ImageDraw
    W, H = st.W, st.H; p = float(st.ppu)
    img = Image.new("L", (W, H), 0); dr = ImageDraw.Draw(img)
    gs = list(geom.geoms) if hasattr(geom, "geoms") else [geom]
    for g in gs:
        if g.geom_type != "Polygon" or g.is_empty: continue
        dr.polygon([(x * p, y * p) for x, y in g.exterior.coords], fill=255)
        for r in g.interiors: dr.polygon([(x * p, y * p) for x, y in r.coords], fill=0)
    return np.asarray(img) > 127


def _sep_metrics(st, far_geom, near_geom, haze=None):
    import render as R
    a = R.composite(st); mf = _mask_of(st, far_geom); mn = _mask_of(st, near_geom)
    sf, sn = _layer_stats(a, mf), _layer_stats(a, mn)
    if sf is None or sn is None: return None
    out = {"far_near_colour_distance": round(float(np.linalg.norm(sf[0] - sn[0])), 4), "far_contrast": round(sf[1], 4), "near_contrast": round(sn[1], 4), "separation": round(float(np.linalg.norm(sf[0] - sn[0])) + sn[1] - sf[1], 4)}
    if haze is not None: out["far_to_haze"] = round(float(np.linalg.norm(sf[0] - haze)), 4)
    return out


def _depth_edge(p, r, amount):
    o = r["op"]; a0 = dict(o["atmosphere"]); s0 = float(a0.get("strength", 1.0)); st_ = float(a0.get("start", .3))
    set_ = {"atmosphere": dict(a0, strength=round(min(s0 * amount, 4), 3), start=round(max(st_ * .8, 0.0), 3))}
    p.update(r["id"], set_, match=("edge_pass", "id", o.get("id"))); p.assume("edge pass: stronger atmospheric edge softening with depth, starting nearer"); p.entity("atmosphere")
    def verify(old, new, imp):
        out = []
        if not imp["items_changed"]: out.append(_P("DEPTH_NOT_INCREASED", "edge_pass", "no edges changed", "this pass may have nothing at depth"))
        return out, {"edges_changed": len(imp["items_changed"]), "atmosphere": set_["atmosphere"]}
    p.verify = verify; p.note = "increase depth separation: edge atmosphere"


def _layer_geom(st, names):
    from shapely.ops import unary_union
    gs = []
    for n in names:
        L = st.layer(n, required=False)
        if L is None: continue
        for it in raw_items(L):
            g = SC.item_geom(it)
            if g is not None and not g.is_empty: gs.append(g.buffer(0))
    return unary_union(gs) if gs else None


def c_increase_depth(doc, st, p):
    c = p.cmd; amount = float(c.get("amount", 1.5))
    if "amount" not in c: p.assume("amount: 1.5x the existing atmosphere (estimated default)")
    if amount <= 1.05 or amount > 6: p.refuse("BAD_AMOUNT", f"amount {amount} does not increase separation visibly (estimated range 1.05-6)", "send an amount above 1.05 and at most 6")
    envs = _recs(doc, ("land_env",)); edge = [r for r in _recs(doc, ("edge_pass",)) if r["op"].get("atmosphere")]
    if edge and (c.get("use_edge") or not envs):
        return _depth_edge(p, edge[-1], amount)
    if envs:
        r = envs[-1]; o = r["op"]; e_ = _env_of(o); vis0 = float(o.get("haze_m", e_.vis))
        keys = [float(it["spec"]["land"]["key"]) for L in st.layers for it in raw_items(L) if isinstance(it.get("spec"), dict) and "land" in it["spec"]]
        far_d = float(np.percentile(keys, 75)) if keys else 300.0      # the far quarter of the scene sets how much haze a noticeable change needs
        mix0 = 1 - math.exp(-far_d / vis0); mix1 = float(np.clip(mix0 * amount + .12 * (amount - 1), mix0 + .05, .85))      # estimated: how strongly the far band is pulled toward the haze; capped so it stays readable
        vis = round(-far_d / math.log(1 - mix1), 1)
        haze = LS_rgb(e_.T["haze"])
        p.update(r["id"], {"haze_m": vis}, match=("land_env", "camera", o.get("camera", "cam")))
        p.assume(f"landscape: the haze distance falls from {vis0:g} to {vis:g} metres so the far band ({far_d:.0f} m) goes from {mix0 * 100:.0f}% to {mix1 * 100:.0f}% haze (landscape.Env.aerial; the amounts are estimated)")
        p.entity(o.get("camera", "cam"))
        def verify(old, new, imp):
            keyed = lambda s, k, comp: [it for L in s.layers for it in raw_items(L) if isinstance(it.get("spec"), dict) and it["spec"].get("land", {}).get("kind") == "terrain" and comp(float(it["spec"]["land"].get("key", 0)), k)]
            all_keys = [float(it["spec"]["land"]["key"]) for L in new.layers for it in raw_items(L) if isinstance(it.get("spec"), dict) and "land" in it["spec"]]
            if len(all_keys) < 4: return [_P("NO_DEPTH_BANDS", "land", "the landscape has too few depth bands to measure", "add terrain")], {}
            lo, hi = np.percentile(all_keys, 25), np.percentile(all_keys, 75)
            from shapely.ops import unary_union
            def geom(s, comp):
                gs = [SC.item_geom(it) for it in keyed(s, 0, lambda v, k: comp(v))]; gs = [g for g in gs if g is not None and not g.is_empty]
                return unary_union(gs) if gs else None
            fa, na = geom(old, lambda v: v >= hi), geom(old, lambda v: v <= lo); fb, nb = geom(new, lambda v: v >= hi), geom(new, lambda v: v <= lo)
            if fa is None or na is None: return [_P("NO_DEPTH_BANDS", "land", "the terrain has no far and near bands", "add terrain")], {}
            m0, m1 = _sep_metrics(old, fa, na, haze), _sep_metrics(new, fb, nb, haze)
            out = []
            if m0 is None or m1 is None: out.append(_P("NO_DEPTH_BANDS", "land", "the terrain has no far and near bands under the camera", "add terrain"))
            elif m1["far_to_haze"] > m0["far_to_haze"] - DEPTH_MIN_GAIN * max(m0["far_to_haze"], .01) or m1["far_contrast"] > m0["far_contrast"] * 1.02:
                out.append(_P("DEPTH_NOT_INCREASED", "land", f"the far band did not move toward the haze: {m0} -> {m1}", "use a stronger amount, or more distant terrain", "FAIL"))
            return out, {"before": m0, "after": m1}
        p.verify = verify; p.note = "increase depth separation: more aerial perspective"
        return
    # a layered drawing: a veil above the far layers. The veil colour is the missing decision unless named or derivable
    layers = [L.name for L in st.layers if L.export and L.kind in ("vector", "fill", "shading", "raster") and any(True for _ in raw_items(L))]
    far = c.get("far"); near = c.get("near")
    if isinstance(far, str): far = [far]
    if isinstance(near, str): near = [near]
    if len(layers) < 2:
        p.refuse("NO_DEPTH", "a single-layer drawing has no far and near to separate", "separate the drawing into layers or draw a background first")
    if far is None and near is None:
        p.ambiguities.append({"question": "which layers are far and which are near?", "key": "far", "options": [" | ".join(layers[:k]) for k in range(1, len(layers))]})
        for k in range(1, len(layers)):
            p.alternatives.append({"label": f"far: {', '.join(layers[:k])}; near: {', '.join(layers[k:])}", "why": "layer order alone does not say where far ends", "command": dict(copy.deepcopy(c), far=layers[:k], near=layers[k:])})
        raise _Ask()
    if near is None:
        top = max(st.index(n) for n in far if st.layer(n, required=False) is not None) if any(st.layer(n, required=False) is not None for n in far) else -1
        near = [n for n in layers if st.index(n) > top]; p.assume(f"near: every layer above the far ones, {near}")
    if far is None:
        bot = min((st.index(n) for n in near if st.layer(n, required=False) is not None), default=len(st.layers))
        far = [n for n in layers if st.index(n) < bot]; p.assume(f"far: every layer below the near ones, {far}")
    if not far or not near: p.refuse("BAD_ORDER", f"far {far} and near {near}: one side is empty", "name layers on both sides")
    for n in (far or []) + (near or []):
        if st.layer(n, required=False) is None: p.refuse("UNKNOWN_TARGET", f"no layer '{n}'", f"layers: {', '.join(layers)}")
    far_i = max(st.index(n) for n in far); near_i = min(st.index(n) for n in near)
    if far_i >= near_i: p.refuse("BAD_ORDER", f"far layers {far} are not below near layers {near}", "name far layers that sit under the near ones")
    from shapely.geometry import box as _box
    color = c.get("color")
    if color is None:
        import render as R
        a = R.composite(st); fg0 = _layer_geom(st, far)
        mf = _mask_of(st, fg0) if fg0 is not None else None
        stats = _layer_stats(a, mf) if mf is not None else None
        base = stats[0] if stats else np.array([.6, .6, .65])
        c_ = (base + .6 * (np.array([.85, .87, .92]) - base)).clip(0, 1)      # estimated: a veil 60% of the way to a cool light, so far forms lift toward it without losing their hue
        color = "#" + "".join(f"{int(round(v * 255)):02x}" for v in c_)
        p.assume(f"the veil colour is {color}, derived from the far layers lifted toward a cool light (estimated); send \"color\" to set it")
    alpha = min(.6, .22 * amount)        # estimated: how much a veil can lift the far layers before they stop reading as the same drawing
    fid = "depth_veil"; layer = "depth_veil"
    if st.layer(layer, required=False) is not None:
        p.refuse("ALREADY_APPLIED", "a depth veil exists; update its opacity rather than adding a second", "update layer depth_veil's opacity")
    p.op({"op": "layer", "name": layer, "kind": "vector", "above": far[-1], "opacity": 1.0})
    p.op({"op": "shape", "layer": layer, "id": fid, "shape": {"type": "rect", "xywh": [0, 0, st.w, st.h]}, "fill": color, "opacity": alpha})
    p.assume(f"a flat {alpha:.2f}-opacity veil above the far layers lifts them toward the veil colour; near layers are not touched")
    p.entity(layer)
    def verify(old, new, imp):
        fg0, ng0 = _layer_geom(old, far), _layer_geom(old, near)
        if fg0 is None or ng0 is None: return [_P("NO_DEPTH", "layers", "far or near layer has no vector items to measure", "name layers with drawn items")], {}
        m0, m1 = _sep_metrics(old, fg0, ng0), _sep_metrics(new, fg0, ng0)
        out = []
        if m1["separation"] < m0["separation"] + DEPTH_MIN_GAIN * max(abs(m0["separation"]), .01): out.append(_P("DEPTH_NOT_INCREASED", "layers", f"separation {m0} -> {m1}", "use a stronger amount"))
        return out, {"before": m0, "after": m1}
    p.verify = verify; p.note = "increase depth separation: veil above the far layers"


def _env_of(op):
    import landscape as LS
    return LS.Env({k: v for k, v in op.items() if k not in ("op", "camera", "id", "cause", "entity", "role", "depends")})


def LS_rgb(h):
    import landscape as LS
    return LS._rgb(h)


# ===================================================================== preserve outside a region
def _region_geom(st, spec):
    from shapely.geometry import box as _box
    from shapely.ops import unary_union
    if isinstance(spec, (list, tuple)) and len(spec) == 4: return _box(spec[0], spec[1], spec[0] + spec[2], spec[1] + spec[3])
    if isinstance(spec, dict) and "box" in spec:
        b = spec["box"]; return _box(b[0], b[1], b[0] + b[2], b[1] + b[3])
    if isinstance(spec, dict) and "shape" in spec: return OPS.region_of(st, spec)
    if isinstance(spec, str):
        if spec in st.entities: return SC.geometry_of(st, spec)
        it = _item(st, spec)
        if it is not None: return SC.item_geom(it)
    return None


def preserve_check(old, new, region, pad):
    """the canvas diff, in 8-bit, outside a named region. -> (problems, measure)"""
    import render as R
    from shapely.ops import unary_union
    g0, g1 = _region_geom(old, region), _region_geom(new, region)
    gs = [g for g in (g0, g1) if g is not None and not g.is_empty]
    if not gs: return [_P("UNKNOWN_REGION", str(region), f"region '{region}' is not an entity, item or box", "name an entity, an item, or give [x, y, w, h]")], {}
    g = unary_union(gs).buffer(pad)
    a = (R.composite(old) * 255).round().astype(np.int32); b = (R.composite(new) * 255).round().astype(np.int32)
    if a.shape != b.shape: return [_P("CANVAS_CHANGED", "doc", "the canvas size changed", "report this")], {}
    diff = np.abs(a - b).max(axis=2) > 0
    m = _mask_of(new, g)
    outside = diff & ~m
    n = int(outside.sum())
    meas = {"changed_pixels": int(diff.sum()), "outside_pixels": n, "region_area": round(float(g.area), 1)}
    if n:
        ys, xs = np.where(outside); p = float(new.ppu)
        box = [round(float(xs.min()) / p, 1), round(float(ys.min()) / p, 1), round(float(xs.max() - xs.min() + 1) / p, 1), round(float(ys.max() - ys.min() + 1) / p, 1)]
        meas["outside_box"] = box
        return [_P("OUTSIDE_REGION_CHANGED", str(region), f"{n} pixels changed outside region {region} (box {box}): the edit is not contained", "widen the region (include what it moves, e.g. the sleeve on the arm), or change what the edit touches", leak=True)], meas
    return [], meas


# ===================================================================== compile and run
COMPILERS = {"thicken_arm": c_thicken_arm, "turn_head": c_turn_head, "gaze": c_gaze, "fit_sleeve": c_fit_sleeve, "reshape_neckline": c_reshape_neckline, "rebuild_grip": c_rebuild_grip, "bind_prop": c_bind_prop,
             "simplify_foliage": c_simplify_foliage, "change_material": c_change_material, "move_light": c_move_light, "increase_depth": c_increase_depth}


def compile_command(doc, st, cmd):
    p = Plan(cmd)
    name = cmd.get("command")
    if name == "preserve":
        inner = cmd.get("edit")
        if not isinstance(inner, dict): p.refused = {"code": "BAD_PARAM", "detail": "preserve needs \"edit\": a command", "fix": '{"command": "preserve", "region": "kai.arm_r", "edit": {"command": "thicken_arm", ...}}'}; return p
        if "region" not in cmd: p.refused = {"code": "BAD_PARAM", "detail": "preserve needs \"region\"", "fix": "an entity, an item, or [x, y, w, h]"}; return p
        q = compile_command(doc, st, inner)
        q.cmd = cmd; q.preserve = cmd["region"]; q.pad = float(cmd.get("pad", 2.0))
        return q
    fn = COMPILERS.get(name)
    if fn is None:
        p.refused = {"code": "UNKNOWN_COMMAND", "detail": f"no semantic command '{name}'", "fix": f"one of: {', '.join(sorted(COMPILERS))}, preserve"}
        return p
    p.preserve = cmd.get("preserve"); p.pad = float(cmd.get("pad", 2.0))
    try:
        fn(doc, st, p)
    except _Ask:
        pass
    return p


def _public(step): return {k: v for k, v in step.items() if not k.startswith("_")}


def _retarget(doc, step):
    """earlier steps may have rewritten the log: find the op again by what it is"""
    m = step.get("_match")
    if not m or step["target"] in doc.records and _still(doc, step, m): return step["target"]
    kind, key, val = m
    for r in doc.effective()[0]:
        if r["op"].get("op") == kind and (key is None or r["op"].get(key) == val): return r["id"]
    return step["target"]


def _still(doc, step, m):
    rec = doc.records.get(step["target"])
    if rec is None: return False
    return rec["op"].get("op") == m[0] and (m[1] is None or rec["op"].get(m[1]) == m[2]) and step["target"] in {r["id"] for r in doc.effective()[0]}


def digest(st):
    """one short hash for "is this the same picture": item geometry and pixels"""
    import render as R
    fp = DEP.fingerprint(st); a = np.round(R.composite(st) * 255).astype(np.uint8)
    return hashlib.sha1((json.dumps(fp, sort_keys=True) + hashlib.sha1(a.tobytes()).hexdigest()).encode()).hexdigest()[:16]


def _images(out, st0, st1, imp, focus_pad=24):
    """before, after, diff and a close crop around what changed, on white, so they can be Read"""
    import render as R
    from PIL import Image
    os.makedirs(out, exist_ok=True)
    def flat(st):
        a = R.composite(st); al = a[..., 3:4]; rgb = np.clip(a[..., :3] + (1 - al), 0, 1)
        return (rgb * 255).round().astype(np.uint8)
    a, b = flat(st0), flat(st1); d = np.abs(a.astype(np.int32) - b.astype(np.int32)).max(axis=2).astype(np.uint8)
    d8 = np.clip(d.astype(np.int32) * 4 + (d > 0) * 40, 0, 255).astype(np.uint8)
    paths = {}
    for n, arr in (("before", a), ("after", b), ("diff", d8)):
        f = os.path.join(out, f"{n}.png"); Image.fromarray(arr).save(f); paths[n] = f
    box = (imp.get("pixels") or {}).get("bbox")
    if box:
        p = float(st0.ppu); x0 = max(0, int((box[0] - focus_pad) * p)); y0 = max(0, int((box[1] - focus_pad) * p)); x1 = min(a.shape[1], int((box[0] + box[2] + focus_pad) * p)); y1 = min(a.shape[0], int((box[1] + box[3] + focus_pad) * p))
        scale = max(1, min(4, int(900 / max(x1 - x0, y1 - y0, 1))))
        for n, arr in (("crop_before", a), ("crop_after", b)):
            f = os.path.join(out, f"{n}.png"); Image.fromarray(arr[y0:y1, x0:x1]).resize(((x1 - x0) * scale, (y1 - y0) * scale), Image.LANCZOS).save(f); paths[n] = f
    return paths


def run(doc, cmd, dry=False, out=None, in_txn=False):
    """compile, execute, verify; on any failure the document is exactly as it was. -> a report dict"""
    t0 = time.time()
    if not isinstance(cmd, dict): cmd = {"command": cmd}
    head0 = doc.head; branches0 = copy.deepcopy(doc.refs["branches"])
    st0 = doc.state()
    plan = compile_command(doc, st0, cmd)
    rep = {"tool": "easel.semantic", "command": cmd.get("command"), "doc": doc.path, "request": cmd, "note": plan.note, "dry_run": dry, "doc_changed": False, "head": head0,
           "compiled": [_public(s) for s in plan.steps], "assumptions": plan.assumptions, "affected_entities": plan.entities, "ambiguities": plan.ambiguities, "alternatives": plan.alternatives, "problems": [], "impact": {}, "measures": {}}
    def finish(status, result, codes=()):
        rep.update(status=status, result=result, seconds=round(time.time() - t0, 2))
        return rep
    if plan.refused:
        rep["problems"] = [_P(plan.refused["code"], cmd.get("command", "?"), plan.refused["detail"], plan.refused["fix"])]
        rep["next_actions"] = ["the document is unchanged"] + ([f"or send one of the alternatives"] if plan.alternatives else [])
        return finish("refused", "FAIL")
    if plan.ambiguities:
        rep["next_actions"] = ["the document is unchanged: pick a decision: resend with one of the alternatives' commands"]
        return finish("ambiguous", "WARN")
    if not plan.steps:
        rep["problems"] = [_P("NOTHING_TO_EDIT", cmd.get("command", "?"), "the command compiled to no ops", "ask for a change this document can make")]
        return finish("refused", "FAIL")
    own = not in_txn and doc.txn is None
    if own: doc.begin()
    fail = None; committed = False
    try:
        for s in plan.steps:
            if s["op"] == "update":
                target = _retarget(doc, s)
                r = DEP.update(doc, {"op": "update", "target": target, "set": s["set"], "force": bool(s.get("force"))})
                if r["result"] == "FAIL":
                    fail = r["problems"]; rep["next_actions"] = ["the document is unchanged"]
                    break
                rep["problems"] += [p for p in r.get("problems", []) if p.get("severity") == "WARN" and p.get("code") not in AUTHOR_NOISE and p not in rep["problems"]][:6]
            else:
                doc.append(_public(s))
                try: doc.state()
                except BadOp as e:
                    fail = [_P("BAD_OP", s["op"], str(e), e.fix)]
                    break
        if fail is None:
            st1 = doc.state()
            imp = DEP.impact(st0, st1, None, pixels=True); imp.pop("mask", None)
            rep["impact"] = {k: imp[k] for k in ("items_changed", "items_added", "items_removed", "layers", "entities", "pixels")}
            rep["impact"]["counts"] = {k: len(imp[k2]) for k, k2 in (("changed", "items_changed"), ("added", "items_added"), ("removed", "items_removed"))}
            for k in ("items_changed", "items_added", "items_removed"):
                if len(rep["impact"][k]) > 60: rep["impact"][k] = rep["impact"][k][:60]
            for e in imp["entities"]:
                if e not in plan.entities: plan.entities.append(e)
            rep["affected_entities"] = plan.entities
            if plan.verify:
                vp, meas = plan.verify(st0, st1, imp)
                rep["measures"] = meas
                f = [p for p in vp if p.get("severity") == "FAIL"]
                rep["problems"] += [p for p in vp if p.get("severity") != "FAIL"]
                if f: fail = f
            if fail is None and plan.preserve is not None:
                pv, pm = preserve_check(st0, st1, plan.preserve, plan.pad)
                rep["measures"]["preserve"] = pm
                rep["problems"] += [p for p in pv if p.get("severity") != "FAIL"]
                bad = [p for p in pv if p.get("severity") == "FAIL"]
                if bad: fail = bad
                else: rep["assumptions"].append(f"verified: no canvas pixel differs outside '{plan.preserve}' (+{plan.pad:g} units)")
            if fail is None:
                rep["digest"] = digest(st1)
                if out: rep["images"] = _images(out, st0, st1, imp)
        if fail is not None:
            rep["problems"] = list(fail) + rep["problems"]
            rep["next_actions"] = rep.get("next_actions") or ["the document is unchanged"]
        if own:
            if fail is None and not dry: doc.commit(); committed = True; rep["doc_changed"] = True; rep["head"] = doc.head
            else:
                doc.rollback(); rep["head"] = doc.head
    except BaseException as e:
        if own:
            doc.rollback()
        if isinstance(e, BadOp):
            rep["problems"].append(_P("BAD_OP", cmd.get("command"), str(e), e.fix)); fail = rep["problems"]
        elif isinstance(e, Exception):
            rep["problems"].append(_P("EDIT_FAILED", cmd.get("command"), f"{type(e).__name__}: {e}", "the document is unchanged; report this as a semantic bug")); fail = rep["problems"]
        else: raise
    if fail is not None:
        if doc.head != head0 or doc.refs["branches"] != branches0: rep["problems"].append(_P("DOC_DAMAGED", doc.path, "the document moved during a failed command", "report this", "FAIL"))
        return finish("refused", "FAIL")
    rep["next_actions"] = [f"easel.py look {doc.path} diff --vs {doc.branch}"] if committed else ["dry run: nothing was written; resend without --dry-run to apply exactly this"]
    return finish("applied" if committed else "preview", "WARN" if any(p.get("severity") == "WARN" for p in rep["problems"]) else "PASS")


# ===================================================================== plain words (small, rule-based; a calling AI should send a structured command instead)
RULES = [
    (r"\bthick(?:en)?\b(?:.*?\b(right|left|both))?.*?\barms?\b(?:.*?\bof\s+(\w+))?(?:.*?(\d+)\s*%)?", lambda m: {"command": "thicken_arm", "side": {"right": "r", "left": "l", "both": "both"}.get(m.group(1)), "figure": m.group(2), "amount": 1 + float(m.group(3)) / 100 if m.group(3) else None}),
    (r"\bturn\b.*\bhead\b(?:.*\b(left|right|front|profile)\b)?(?:.*?(-?\d+)\s*deg)?", lambda m: {"command": "turn_head", "to": m.group(1) if m.group(1) else None, "by": float(m.group(2)) if m.group(2) else None}),
    (r"\b(?:look|gaze)\s+at\s+(@?[\w.]+)", lambda m: {"command": "gaze", "at": ("viewer" if m.group(1) in ("viewer", "me", "camera") else m.group(1))}),
    (r"\bfit\b.*\bsleeve\b", lambda m: {"command": "fit_sleeve"}),
    (r"\bneckline\b.*\b(crew|scoop|v|square|boat|halter|sweetheart)\b", lambda m: {"command": "reshape_neckline", "shape": m.group(1)}),
    (r"\bneckline\b.*\bdepth\s+([\d.]+)", lambda m: {"command": "reshape_neckline", "depth": float(m.group(1))}),
    (r"\bgrip\b.*\baround\s+@?([\w.]+)", lambda m: {"command": "rebuild_grip", "handle": m.group(1)}),
    (r"\bsimplif\w*\b.*\bfoliage\b", lambda m: {"command": "simplify_foliage"}),
    (r"\b(?:change|make)\b(.+?)\b(?:to|into)\s+(\w+)\s*$", lambda m: {"command": "change_material", "target": m.group(1).strip().split()[-1], "material": m.group(2)}),
    (r"\bmove\b.*\blight\b.*\bto\s+(?:the\s+)?([\w ]+?)\s*$", lambda m: {"command": "move_light", "to": m.group(1)}),
    (r"\b(?:increase|more)\b.*\bdepth\b", lambda m: {"command": "increase_depth"}),
]


def parse_text(text):
    """-> (command or None, notes). Rule table only; an unmatched sentence is refused with the structured form to send instead."""
    t = str(text).lower().strip().rstrip(".")
    for pat, fn in RULES:
        m = re.search(pat, t)
        if m:
            cmd = {k: v for k, v in fn(m).items() if v is not None}
            return cmd, [f"parsed from words by rule: {cmd}"]
    return None, ["no rule matched these words"]
