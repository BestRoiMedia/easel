#!/usr/bin/env python3
"""critique: ranked findings about a drawing, for an AI deciding what to fix next (spec sections 34 and 44, phase 12).

easel puts its own folder first on sys.path, so this file also answers `import critique` for check.py. `lint` and `critique` below
forward to _tools/pen/critique.py, which check.py has always called by that name; the pen module is loaded by file path.

Complementary evaluators, each reporting whether it could run (`coverage`; a skipped evaluator is not a pass):
  engine      check.py: lint, fills, composition, figure and portrait relationship checks
  suspects    inspection.suspects: raw edges, loose fragments, ink off paint
  geometry    declared relations: attachment gaps, garment painted under its body, garment far outside its body
  lighting    shade directions against the picture's own consensus; one material painted in two colours
  model       character model comparison against a stored model.json (identity and proportions)
  brief       requirements and prohibitions, item by item; art direction limits
  previous    against an earlier version: what is new, what got resolved, whether it got worse
  refs        refs.py against a reference set
  case        a benchmark case's automatic checks
  review      structured findings an AI recorded after looking (see review_request / accept_review)

Ranking is by visual consequence, not count: consequence = region tier x magnitude x confidence x class. Tiers and floors are set so that no
background or leaf finding can outrank a face finding whatever its contrast, and repeats of one problem collapse into one finding, so a
hundred leaves weigh what one leaf weighs. All weights and tolerances here are `estimated`: chosen on the portrait and Kai documents plus the
planted cases in tests/test_correct.py, not measured statistics. The order "face over hands over body over props over background" follows the
spec's own example and the focal-point material in _research/How-to-draw-books/DATA/speed/rules.json.

What this cannot see, stated plainly: appeal, likeness to a person, whether an expression is convincing, whether anatomy is believable where
nothing measurable is broken, whether hair and fabric describe volume, and most hand drawing errors. Benchmark notes say so for R01-R06.
Those go to review_request, which names the pages to Read; the tool cannot look, and an empty finding list is not approval.

  easel.py critique DOC [--out DIR] [--brief F] [--direction F] [--model F] [--vs REF] [--refs SET] [--case R06] [--focal x,y] [--mood M] [--target-px N]
  easel.py critique DOC --save-model F
  easel.py review DOC --findings F.json
"""
import importlib.util, json, math, os, re, sys, time
import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
from core import pen, BadOp  # noqa: E402

SCHEMA = "easel.critique/1"
MODEL_SCHEMA = "easel.critique.model/1"
REQUEST_SCHEMA = "easel.critique.review_request/1"
REVIEW_SCHEMA = "easel.critique.review/1"

_PEN = None


def _pen_critique():
    """pen's critique module under another name: its name is taken here, and it edits sys.path as it loads"""
    global _PEN
    if _PEN is None:
        path = os.path.join(os.path.dirname(HERE), "pen", "critique.py"); saved = list(sys.path)
        spec = importlib.util.spec_from_file_location("pen_critique", path); m = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(m)
        finally:
            sys.path[:] = saved + [p for p in sys.path if p not in saved]   # keep anything it added, after easel's own folder
        _PEN = m
    return _PEN


def lint(*a, **k): return _pen_critique().lint(*a, **k)
def critique(*a, **k): return _pen_critique().critique(*a, **k)


# ===================================================================== consequence model (all estimated, see the module docstring)
TIERS = {"face": 1.0, "hand": .85, "head": .8, "body": .65, "garment": .65, "character": .55, "picture": .5, "prop": .4, "background": .12, "detail": .1}
CLASS_WEIGHT = {"definite": 1.0, "suspect": .65, "aesthetic": .5}   # a suspect is a pixel detector asking to be looked at: neither a proven error nor a matter of taste
MAG_FLOOR = .55   # a small face problem still matters; magnitude only moves a finding within its tier's range
CONF_FLOOR = .6   # these floors keep every face finding (1.0 x .55 x .6 x .5 = .165) above the highest background finding (.12)
DEFINITE, SUSPECT, AESTHETIC = "definite", "suspect", "aesthetic"
FAILING_CONFIDENCE = .6

# code -> (class, default region, base confidence, cause family). Tool severity does not decide class: LINE_NO_HIERARCHY is a FAIL and still a matter of taste.
KNOWN = {
    "PORTRAIT_TORSO_EXPOSED": (DEFINITE, "garment", .9, "garment_fit"), "PORTRAIT_NECKLINE_STERNUM": (DEFINITE, "garment", .8, "garment_fit"),
    "PORTRAIT_SHADE_ESCAPE": (DEFINITE, "body", .9, "shade_bind"), "PORTRAIT_ARM_WIDTH": (DEFINITE, "body", .7, "recipe_param"), "PORTRAIT_BROW_HIDDEN": (DEFINITE, "face", .75, "recipe_param"),
    "PORTRAIT_IRIS_OUTSIDE": (DEFINITE, "face", .9, "override"), "PORTRAIT_STRAND_ACROSS": (AESTHETIC, "face", .6, "recipe_param"), "PORTRAIT_NECK_WIDTH": (DEFINITE, "body", .6, "recipe_param"),
    "FACING_MISMATCH": (DEFINITE, "body", .85, "facing"), "SEGMENT_TWIST": (AESTHETIC, "body", .5, None), "PROPORTION": (DEFINITE, "body", .55, None), "LANDMARK": (DEFINITE, "body", .6, None),
    "LIMB_SYMMETRIC": (AESTHETIC, "body", .4, None), "GRIP_THROUGH": (DEFINITE, "hand", .8, None), "GRIP_SEAT": (DEFINITE, "hand", .65, None), "GRIP_DIAMETER": (DEFINITE, "hand", .6, None), "GRIP_LENGTH": (DEFINITE, "hand", .6, None),
    "CONTACT": (DEFINITE, "body", .7, "contact"), "FILL_LEFTOVER": (DEFINITE, "picture", .9, None), "CAMERA_HORIZON": (DEFINITE, "picture", .7, None), "PALETTE_OFF": (DEFINITE, "picture", .8, None), "BIBLE_PALETTE": (DEFINITE, "character", .6, None),
    "SCENE_SHADE_ESCAPE": (DEFINITE, "body", .8, "shade_bind"), "SCENE_DANGLING_LINK": (DEFINITE, "character", .9, None),
    "ORPHAN_FRAGMENT": (SUSPECT, "character", .5, "stray"), "RAW_EDGE": (SUSPECT, "character", .55, None), "FILL_PAST_INK": (SUSPECT, "character", .5, None), "HANGING_INK": (SUSPECT, "character", .45, None), "PINHOLE": (SUSPECT, "character", .5, None), "INK_PEEL": (SUSPECT, "character", .55, None), "SHADE_ESCAPE": (DEFINITE, "character", .7, "shade_bind"),
    "CONTACT_GAP": (DEFINITE, "body", .85, "contact"), "GARMENT_UNDER_BODY": (DEFINITE, "garment", .8, "garment_fit"), "GARMENT_CLIP": (DEFINITE, "garment", .7, "garment_fit"),
    "LIGHT_CONTRADICTION": (DEFINITE, "body", .6, "light"), "MATERIAL_MISMATCH": (DEFINITE, "body", .7, "colour"),
    "MODEL_PART_MISSING": (DEFINITE, "character", .8, "model"), "MODEL_PART_MOVED": (DEFINITE, "character", .75, "model"), "MODEL_PART_SIZE": (DEFINITE, "character", .7, "model"), "MODEL_COLOUR": (DEFINITE, "character", .8, "colour"),
    "BRIEF_UNMET": (DEFINITE, "picture", .7, "brief"), "BRIEF_PROHIBITED": (DEFINITE, "character", .8, "colour"), "BRIEF_COLOUR": (DEFINITE, "character", .75, "colour"),
    "REGRESSION_NEW": (DEFINITE, "picture", .8, None), "CORRECTION_LOST": (DEFINITE, "picture", .85, None), "REF_ERROR": (DEFINITE, "picture", .5, None),
    "FOCAL_OFF_SUBJECT": (AESTHETIC, "picture", .55, None), "LIGHT_CROSS_FORM": (AESTHETIC, "body", .3, None),
}
DEFAULT_KNOWN = (AESTHETIC, "picture", .4, None)
NOT_JUDGEABLE_CONTACT = "the figure's ground line is off the canvas, so its feet are not in this picture and cannot be judged"
LEAF_RX = re.compile(r"(^|[._])(leaf|leaves|foliage|grass|bush|shrub|tree|twig|vine|ivy|moss|petal|flower|fern|weed)s?(_|\.|$|\d)", re.I)
BODY_RX = re.compile(r"(^|[._])(arm|forearm|uarm|farm|leg|calf|thigh|knee|foot|ankle|elbow|shoulder|torso|chest|waist|pelvis|hip|belly|neck|clav|body)s?(_|\.|$|\d)", re.I)
HEAD_RX = re.compile(r"(^|[._])(neck|ear|jaw|chin)s?(_|\.|$|\d)", re.I)


# ===================================================================== semantics: what a mark depicts and how much it matters
class Sem:
    """one state plus lookups. Every finding asks this where it is and how much that place matters."""
    def __init__(self, doc, st, frame=None):
        import inspection as IN, scene as SC
        self.IN, self.SC = IN, SC
        self.doc, self.st, self.frame = doc, st, frame
        self.S = IN.Session(doc, st, frame); self.H = float(IN.head_unit(self.S)) or 60.0
        self.idx = SC._index(st)

    def bg_layer(self, name): return bool(self.IN.RX_BG.match(name or ""))

    def item_layer(self, iid):
        h = self.idx.get(iid)
        return h[0][0].name if h else None

    def tier_of_entity(self, eid):
        e = self.st.entities.get(eid)
        if e is None: return None
        low = eid.lower(); kind = e.get("kind")
        if kind == "environment": return "background"
        if kind in ("feature",) or re.search(r"(^|\.)(face|eye|iris|mouth|nose|brow|lash|lip)", low): return "face"
        if re.search(r"(^|\.)(hand|finger|thumb|palm|fist)", low): return "hand"
        if kind == "hair_mass" or re.search(r"(^|\.)(hair|ear|head|neck)(\.|_|$)", low): return "head"
        if kind in ("garment", "garment_part"): return "garment"
        if kind in ("prop", "object", "group"): return "prop"
        if kind in ("body_part",): return "body"
        if kind in ("character", "creature"): return "character"
        return "character"

    def tier_of_name(self, name, layer=None):
        n = name or ""; IN = self.IN
        if LEAF_RX.search(n): return "detail"
        if self.bg_layer(layer) or IN.RX_BG.match(n): return "background"
        if IN.RX_EYE.search(n) or IN.RX_FACE.search(n): return "face"
        if IN.RX_HAND.search(n): return "hand"
        if IN.RX_HAIR.search(n) or HEAD_RX.search(n): return "head"
        if IN.RX_CLOTH.search(n): return "garment"
        if IN.RX_PROP.search(n): return "prop"
        if BODY_RX.search(n): return "body"
        return None

    def entity_of(self, iid):
        links = self.st.links.get(iid) or []
        return links[0]["entity"] if links else None

    def at_info(self, at):
        try: r = self.SC.explain(self.st, at=[float(at[0]), float(at[1])], frame=self.frame)
        except Exception: return {}
        t = r.get("top") or {}
        return {k: t.get(k) for k in ("item", "layer", "entity", "role") if t.get(k) is not None}

    def locate(self, entity=None, item=None, at=None, where=None):
        """-> (tier or None, entity, item, layer): resolves what the mark is first, then decides how much it matters"""
        layer = self.item_layer(item) if item else None
        if at is not None and not item:
            i = self.at_info(at); item = i.get("item"); layer = i.get("layer"); entity = entity or i.get("entity")
        if item and not entity: entity = self.entity_of(item)
        if item and layer is None: layer = self.item_layer(item)
        tier = None
        if entity: tier = self.tier_of_entity(entity)
        if tier is None and item: tier = self.tier_of_name(item, layer)
        if tier is None and where: tier = self.tier_of_name(where)
        if tier is None and at is not None and self.bg_layer(layer): tier = "background"
        return tier, entity, item, layer

    def item_in_text(self, text):
        for tok in re.findall(r"[A-Za-z_][\w.]*", text or ""):
            if tok in self.idx: return tok
        return None

    def bounds_of(self, item=None, entity=None):
        g = None
        if item and self.idx.get(item): g = self.SC.item_geom(self.idx[item][0][1])
        if (g is None or g.is_empty) and entity and entity in self.st.entities: g = self.SC.geometry_of(self.st, entity)
        return None if g is None or g.is_empty else g.bounds


def finding(code, source, detail, *, sem=None, at=None, box=None, item=None, entity=None, where=None, region=None, cls=None, confidence=None, magnitude=.5, evidence=None, basis="", suggested=None, severity="WARN", instances=1, cause_family=None):
    """one finding, with its place resolved and everything the ranker needs (see consequence)"""
    k = KNOWN.get(code, DEFAULT_KNOWN)
    tier = None
    if sem is not None:
        tier, entity, item, layer = sem.locate(entity, item, at, where)
    else: layer = None
    region = region or tier or k[1]
    f = {"code": code, "source": source, "class": cls or k[0], "region": region, "severity": severity, "detail": detail, "where": where or item or entity or (f"({at[0]:.0f}, {at[1]:.0f})" if at is not None else "picture"),
         "at": [round(float(v), 1) for v in at] if at is not None else None, "box": [round(float(v), 1) for v in box] if box is not None else None,
         "item": item, "entity": entity, "layer": layer, "evidence": evidence or {}, "instances": int(instances),
         "confidence": round(float(k[2] if confidence is None else confidence), 2), "confidence_basis": basis or ("code table (estimated)" if confidence is None else "measured against this document"),
         "magnitude": round(float(min(1.0, max(0.0, magnitude))), 3), "suggested_correction": suggested or "", "cause_family": cause_family or k[3]}
    f["consequence"] = consequence(f); f["signature"] = signature(f)
    return f


def consequence(f):
    return round(TIERS.get(f["region"], TIERS["picture"]) * (MAG_FLOOR + (1 - MAG_FLOOR) * f["magnitude"]) * (CONF_FLOOR + (1 - CONF_FLOOR) * f["confidence"]) * CLASS_WEIGHT.get(f["class"], .5), 4)


def signature(f):
    """what makes two findings the same problem across versions: position may move a little, the code and the part do not"""
    return f"{f['code']}|{f.get('entity') or f.get('item') or re.sub(r'[0-9.,()+ -]+', '', str(f.get('where')))[:40]}"


def rank(findings):
    """one finding per problem (repeats only add to `instances`, never to rank), then highest consequence first"""
    merged = {}
    for f in findings:
        s = f["signature"]; g = merged.get(s)
        if g is None: merged[s] = dict(f)
        else:
            g["instances"] += f["instances"]
            if f["consequence"] > g["consequence"]: g.update({k: v for k, v in f.items() if k != "instances"})
    out = sorted(merged.values(), key=lambda f: (-f["consequence"], f["signature"]))
    for i, f in enumerate(out, 1): f["id"] = f"F{i}"
    return out


# ===================================================================== evaluators: (findings, coverage note)
def _pct(detail):
    m = re.search(r"(\d+(?:\.\d+)?)\s*%", detail or "")
    return float(m.group(1)) / 100 if m else None


def eval_engine(sem, ctx):
    import check as CK
    doc, st = sem.doc, sem.st
    probs, stats = CK.run(doc, st, target_px=ctx.get("target_px", 96), room=ctx.get("room"), focal=ctx.get("focal"), mood=ctx.get("mood"), ignore=ctx.get("ignore") or ())
    ctx["stats"] = stats; out = []; dismissed = []
    figures = getattr(st, "figures", {}) or {}
    for p in probs:
        code = p["code"]
        if code == "CONTACT" and figures and all(float(F["spec"].get("ground_y", 0)) >= st.h for F in figures.values()):
            dismissed.append({"code": code, "where": p.get("where"), "why": NOT_JUDGEABLE_CONTACT}); continue
        at = p.get("at"); item = sem.item_in_text(p.get("where"))
        m = _pct(p.get("detail")); mag = m if m is not None else (.8 if p.get("severity") == "FAIL" else .4)
        out.append(finding(code, p.get("source") or "engine", p.get("detail", ""), sem=sem, at=at, item=item, where=p.get("where"), severity=p.get("severity", "WARN"), magnitude=mag, evidence={k: p[k] for k in ("parts", "at") if p.get(k)}, suggested=p.get("fix", "")))
    ctx["dismissed"] = dismissed
    return out, f"{len(probs)} engine problems, {len(dismissed)} dismissed as not judgeable"


def eval_suspects(sem, ctx):
    fnd, notes = sem.IN.suspects(sem.S); out = []
    for s in fnd:
        length = float(s.get("score", 0)); mag = min(1.0, length / max(sem.H * 2, 1))
        ext = s.get("extent", [10, 10]); box = [s["at"][0] - ext[0] / 2, s["at"][1] - ext[1] / 2, ext[0], ext[1]]
        out.append(finding(s["code"], "suspects", s["detail"], sem=sem, at=s["at"], item=s.get("item"), box=box, magnitude=mag, evidence={"trace": s.get("trace"), "score": round(length, 1)}, basis="pixel suspect: a place to look, not a verdict; reported as low confidence until seen",
                           suggested="look at the crop first; " + str(s.get("trace", {}).get("item") or "")))
    return out, "; ".join(notes) or f"{len(fnd)} suspects"


def eval_geometry(sem, ctx):
    """relations the drawing itself declares. A document with no entities has no declared relations to test."""
    st, SC, H = sem.st, sem.SC, sem.H
    if not st.entities: return [], "UNMEASURED: no entities in this document, so no attachments or garment relations are declared"
    out = []; tested = 0
    tol = max(1.5, .02 * H)   # estimated: below this an attachment gap is antialias and construction noise
    for r in st.relations:
        a, b, rel = r["a"], r["b"], r["rel"]
        if a not in st.entities or b not in st.entities: continue
        if rel in ("attached_to", "supported_by", "contacts"):
            ga, gb = SC.geometry_of(st, a, role=SC.BASE_ROLES), SC.geometry_of(st, b, role=SC.BASE_ROLES)   # forms, not their shading: a shadow touching the torso does not attach an arm
            if ga is None or gb is None or ga.is_empty or gb.is_empty: continue
            tested += 1; gap = float(ga.distance(gb))
            if gap > tol:
                nr = ga.envelope.centroid
                out.append(finding("CONTACT_GAP", "geometry", f"'{a}' is {gap:.1f} units clear of '{b}', which it is declared {rel}", sem=sem, entity=a, at=[nr.x, nr.y], magnitude=min(1.0, gap / (.5 * H)), confidence=min(.95, .6 + gap / (2 * H)),
                                   evidence={"gap_units": round(gap, 1), "gap_heads": round(gap / H, 3), "relation": rel, "other": b, "tolerance": round(tol, 1)}, suggested=f"bring '{a}' back onto '{b}': fix whatever moved it, not the visible gap"))
        elif rel in ("covers", "worn_by") and st.entities[a].get("kind") in ("garment", "garment_part"):
            if rel == "worn_by": continue
            body = SC.geometry_of(st, b, role=SC.BASE_ROLES, deep=False); gar = SC.geometry_of(st, a, role=SC.BASE_ROLES, deep=False)
            if body is None or gar is None or gar.is_empty or body.is_empty: continue
            tested += 1
            occ = SC.occluders(st, a); own = {b} | set(SC.descendants(st, b))
            hit = [o for o in occ["occluders"] if o["entity"] in own and o["area"] > max(4.0, .02 * gar.area)]   # estimated: a sliver at an armhole is construction, 2% of the garment is a stacking error
            if hit:
                out.append(finding("GARMENT_UNDER_BODY", "geometry", f"body '{b}' is painted over garment '{a}' ({hit[0]['area']:.0f} sq units): it should be under it", sem=sem, entity=a, magnitude=min(1.0, hit[0]["area"] / (H * H)), evidence={"occluded_by": hit[0]}, suggested="change the stacking order of the marks, not cover them over"))
            allowance = .12 * H   # estimated: fitted clothing sits close to the body; a flowing garment needs fit "loose" on its entity
            if st.entities[a].get("attrs", {}).get("fit") != "loose":
                over = gar.difference(body.buffer(allowance)).area / max(gar.area, 1e-6)
                if over > .02:
                    out.append(finding("GARMENT_CLIP", "geometry", f"{over * 100:.0f}% of garment '{a}' sits further than {allowance:.0f} units outside its body", sem=sem, entity=a, magnitude=min(1.0, over * 3), confidence=min(.9, .5 + over), evidence={"outside_share": round(over, 3), "allowance_units": round(allowance, 1), "body": b}, suggested="the garment follows the body: fix the construction that sets its width"))
    return out, f"{tested} relations tested"


def eval_lighting(sem, ctx):
    """shade directions against the consensus of the picture's own forms, and one material painted two ways.
    Consensus rather than st.light: a recipe may paint with its own light. Forms shaded symmetrically are skipped."""
    st, SC, H = sem.st, sem.SC, sem.H
    if not st.entities: return [], "UNMEASURED: no entities, so shading has no known owner"
    rows = []
    for eid, e in st.entities.items():
        if e.get("kind") not in ("body_part", "garment"): continue
        base = SC.geometry_of(st, eid, role=SC.BASE_ROLES, deep=False); shade = SC.geometry_of(st, eid, role=("shade",), deep=False)
        if base is None or shade is None or base.is_empty or shade.is_empty or shade.area < .02 * H * H: continue
        a, b = base.centroid, shade.centroid; v = np.array([b.x - a.x, b.y - a.y]); n = float(np.hypot(*v))
        if n < .04 * H: continue
        rows.append((eid, v / n, n, shade.area))
    out = []
    if len(rows) >= 4:   # fewer forms than this cannot outvote one another
        for eid, v, n, area in rows:
            others = [(u, w) for e2, u, _, w in rows if e2 != eid]
            cons = sum(u * w for u, w in others); cn = float(np.hypot(*cons))
            if cn < 1e-6 or cn / sum(w for _, w in others) < .5: continue   # the others do not agree enough to be a consensus
            d = float(np.dot(v, cons / cn))
            if d < -.6:
                out.append(finding("LIGHT_CONTRADICTION", "lighting", f"'{eid}' is shaded on the opposite side from the other forms (shade offset {n:.0f} units, cosine {d:.2f} against their consensus)", sem=sem, entity=eid, magnitude=min(1.0, abs(d)), confidence=.5,
                                   evidence={"cosine_with_consensus": round(d, 2), "forms_in_consensus": len(others)}, basis="estimated: consensus of this picture's shaded forms", suggested="repaint this form's shade from the shared light, or say why it differs"))
    # one material, one colour: skin on the head must be the skin on the arm
    colours = {}
    for eid, e in st.entities.items():
        if e.get("kind") not in ("body_part", "garment") or not SC.material_of(st, eid): continue
        for row in SC.items_of(st, eid, role=SC.BASE_ROLES, deep=False):
            for L, it, _ in sem.idx.get(row["item"], []):
                c = _colour(st, it)
                if c is None: continue
                g = SC.item_geom(it); colours.setdefault(SC.material_of(st, eid), []).append((eid, row["item"], c, g.area if g is not None else 0.0))
    for mat, group in colours.items():
        if len(group) < 2: continue
        ref = max(group, key=lambda t: t[3]); L0 = pen.lab(np.array(pen._hex(ref[2])))
        for eid, item, c, _ in group:
            if eid == ref[0]: continue
            d = float(np.linalg.norm(pen.lab(np.array(pen._hex(c))) - L0))
            if d > 12:   # estimated: dE 12 is plainly a different paint, not a tint
                out.append(finding("MATERIAL_MISMATCH", "lighting", f"'{eid}' is {mat} but painted {c}, dE {d:.0f} from the {mat} on '{ref[0]}' ({ref[2]})", sem=sem, entity=eid, item=item, magnitude=min(1.0, d / 40), confidence=min(.9, .5 + d / 80), evidence={"deltaE": round(d, 1), "material": mat, "reference_item": ref[1], "reference_colour": ref[2], "colour": c, "item": item}, suggested=f"paint it the same {mat}"))
    return out, f"{len(rows)} shaded forms, {sum(len(v) for v in colours.values())} material fills"


def _colour(st, it):
    c = it.get("color")
    if not c: return None
    try: h = c if isinstance(c, str) and c.startswith("#") else st.color(c)
    except Exception: return None
    return h if isinstance(h, str) and h.startswith("#") else None


def eval_composition(sem, ctx):
    """does the strongest local contrast fall on the subject the brief calls focal? A suggestion, never a defect."""
    import look as LK, render as R
    st = sem.st; pm = R.composite(st, sem.frame, include=sem.S.include)
    f, peaks = LK.focal_map(pm, st.ppu)
    if not peaks: return [], "no focal peaks"
    target = ctx.get("focal")
    name = "face"
    if target is None:
        for wanted in ("face", "head", "eye_l"):
            for e in st.entities:
                if e.endswith("." + wanted) or e == wanted:
                    b = sem.bounds_of(entity=e)
                    if b: target = [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]; name = e; break
            if target: break
    if target is None:
        faces = [p for p in sem.IN.parts(sem.S) if p.get("tag") == "face"] if not st.entities else []
        if faces:
            c = faces[0].get("c"); target = c
    if target is None: return [], "UNMEASURED: no focal target (no brief focal, no face)"
    d = float(np.hypot(peaks[0][0] - target[0], peaks[0][1] - target[1])); diag = float(np.hypot(st.w, st.h))
    if d > .22 * diag:
        i = sem.at_info(peaks[0][:2]); what = i.get("item") or i.get("layer") or "the background"
        return [finding("FOCAL_OFF_SUBJECT", "composition", f"the strongest contrast is at ({peaks[0][0]:.0f}, {peaks[0][1]:.0f}) on {what}, {d:.0f} units from {name}", sem=sem, at=peaks[0][:2], region="picture", magnitude=min(1.0, d / (.5 * diag)), evidence={"peak": peaks[0], "focal_target": target},
                        suggested="calm the competing area or raise the contrast at the focal point; this is one measure of hierarchy, not a verdict on it")], f"peak {d:.0f} units from focal"
    return [], f"peak {d:.0f} units from focal"


# ---------------------------------------------------------------------- character model
def model_parts(sem):
    """{part: {c, size, area, colour}} normalised to the head so a model survives a re-framed canvas"""
    st, SC, H = sem.st, sem.SC, sem.H; out = {}
    if st.entities:
        roots = [e for e in st.entities.values() if e.get("kind") in ("character", "creature")]
        name = roots[0]["id"] if roots else None
        face = None
        for e in ("face", "head"):
            k = f"{name}.{e}" if name else e
            if k in st.entities:
                g = SC.geometry_of(st, k)
                if g is not None and not g.is_empty: face = g; break
        origin = np.array([face.centroid.x, face.centroid.y]) if face is not None else np.array([st.w / 2, st.h / 2])
        for eid, e in st.entities.items():
            if e.get("kind") not in ("body_part", "feature", "hair_mass", "garment", "garment_part", "prop"): continue
            g = SC.geometry_of(st, eid, role=SC.BASE_ROLES, deep=False)
            if g is None or g.is_empty: continue
            key = eid.split(".", 1)[1] if name and eid.startswith(name + ".") else eid
            col = None
            for row in SC.items_of(st, eid, role=SC.BASE_ROLES, deep=False):
                for L, it, _ in sem.idx.get(row["item"], []):
                    col = col or _colour(st, it)
            x0, y0, x1, y1 = g.bounds
            out[key] = {"c": [round(float(g.centroid.x - origin[0]) / H, 4), round(float(g.centroid.y - origin[1]) / H, 4)], "size": [round((x1 - x0) / H, 4), round((y1 - y0) / H, 4)], "area": round(g.area / H ** 2, 4), "colour": col}
        return out, name
    return {}, None


def build_model(doc, st, name=None):
    sem = Sem(doc, st); parts, nm = model_parts(sem)
    if not parts: raise BadOp("this drawing has no entities to build a character model from", "annotate with entity/link ops, or draw with the portrait recipe")
    return {"schema": MODEL_SCHEMA, "name": name or nm, "head_unit": round(sem.H, 2), "doc_head": doc.head, "parts": parts}


def eval_model(sem, ctx):
    m = ctx.get("model")
    if not m: return [], "UNMEASURED: no character model given (critique --save-model makes one from an approved drawing)"
    cur, _ = model_parts(sem); out = []
    if not cur: return [], "UNMEASURED: no entities to compare against the model"
    drift_c, drift_s, de = .035, .18, 10.0   # estimated: position 3.5% of a head, size 18%, dE 10; a same-view model, a real turn of the head reads as drift
    name = m.get("name") or ""
    for key, want in m["parts"].items():
        eid = f"{name}.{key}" if name else key
        have = cur.get(key)
        if have is None:
            out.append(finding("MODEL_PART_MISSING", "model", f"the model has '{key}' but this drawing does not", sem=sem, entity=eid if eid in sem.st.entities else None, where=key, magnitude=.7, evidence={"model": want}, suggested=f"draw '{key}' or update the model if it was removed on purpose")); continue
        dc = float(np.hypot(have["c"][0] - want["c"][0], have["c"][1] - want["c"][1]))
        if dc > drift_c:
            out.append(finding("MODEL_PART_MOVED", "model", f"'{key}' sits {dc:.3f} heads from the model's position", sem=sem, entity=eid if eid in sem.st.entities else None, where=key, magnitude=min(1.0, dc / .25), evidence={"model_c": want["c"], "now_c": have["c"], "drift_heads": round(dc, 3)}, suggested="restore its position from the model, or fix the shared construction it depends on"))
        rs = max(max(have["size"][i], 1e-3) / max(want["size"][i], 1e-3) for i in (0, 1)); rsm = min(max(have["size"][i], 1e-3) / max(want["size"][i], 1e-3) for i in (0, 1))
        if max(rs, 1 / rsm) > 1 + drift_s:
            out.append(finding("MODEL_PART_SIZE", "model", f"'{key}' is {max(rs, 1 / rsm):.2f}x the model's size", sem=sem, entity=eid if eid in sem.st.entities else None, where=key, magnitude=min(1.0, max(rs, 1 / rsm) - 1), evidence={"model_size": want["size"], "now_size": have["size"]}, suggested="match the model's proportions"))
        if want.get("colour") and have.get("colour"):
            d = float(np.linalg.norm(pen.lab(np.array(pen._hex(have["colour"]))) - pen.lab(np.array(pen._hex(want["colour"])))))
            if d > de:
                out.append(finding("MODEL_COLOUR", "model", f"'{key}' is {have['colour']}; the model has {want['colour']} (dE {d:.0f})", sem=sem, entity=eid if eid in sem.st.entities else None, where=key, magnitude=min(1.0, d / 40), evidence={"deltaE": round(d, 1), "model_colour": want["colour"], "colour": have["colour"]}, suggested=f"restore {want['colour']}"))
    return out, f"{len(m['parts'])} model parts compared"


# ---------------------------------------------------------------------- brief and art direction
HUE_WORDS = {"red": (345, 15), "pink": (325, 350), "magenta": (295, 345), "orange": (15, 40), "gold": (35, 55), "golden": (35, 55), "yellow": (45, 65), "green": (80, 170), "emerald": (140, 175), "teal": (165, 195), "blue": (195, 255), "navy": (210, 270), "purple": (255, 300), "violet": (255, 300), "brown": (15, 40)}
PART_WORDS = {"eyes": "iris", "eye": "iris", "iris": "iris", "irises": "iris", "hair": "hair", "dress": "dress", "gown": "dress", "pendant": "pendant"}
COLOUR_SLOT = {"iris": "iris_l", "hair": "hair.cap"}


def _hsv(hexc):
    r, g, b = pen._hex(hexc)[:3]; mx, mn = max(r, g, b), min(r, g, b); d = mx - mn
    h = 0.0 if d == 0 else (60 * ((g - b) / d % 6) if mx == r else 60 * ((b - r) / d + 2) if mx == g else 60 * ((r - g) / d + 4))
    return h, (d / mx if mx else 0.0), mx


def _hue_in(h, rng): return rng[0] <= h <= rng[1] if rng[0] <= rng[1] else h >= rng[0] or h <= rng[1]


def _resolve_entity(st, name):
    """a brief names entities by its own id; accept that, the portrait's own character name, or a last-segment match"""
    if not name: return None
    if name in st.entities: return name
    tail = name.split(".", 1)[1] if "." in name else None
    chars = [e["id"] for e in st.entities.values() if e.get("kind") in ("character", "creature")]
    if tail:
        for c in chars:
            if f"{c}.{tail}" in st.entities: return f"{c}.{tail}"
        hits = [e for e in st.entities if e.endswith("." + tail) or e == tail]
        if len(hits) == 1: return hits[0]
    elif len(chars) == 1: return chars[0]
    return None


def _entity_colour(sem, eid):
    st, SC = sem.st, sem.SC
    if eid not in st.entities: return None
    best = None
    for row in SC.items_of(st, eid, role=SC.BASE_ROLES):
        for L, it, _ in sem.idx.get(row["item"], []):
            c = _colour(st, it); g = SC.item_geom(it)
            if c and g is not None and (best is None or g.area > best[1]): best = (c, g.area)
    return best[0] if best else None


def _visible_share(sem, eid):
    try: return sem.SC.occluders(sem.st, eid)["visible_share"]
    except Exception: return None


def _colour_claim(sem, text):
    """(part entity, words) when the requirement names a part and a colour this table can check"""
    tw = re.findall(r"[a-z]+", text.lower()); part = next((PART_WORDS[w] for w in tw if w in PART_WORDS), None)
    words = [w for w in tw if w in HUE_WORDS]
    if not part or not words: return None
    slot = COLOUR_SLOT.get(part, part)
    chars = [e["id"] for e in sem.st.entities.values() if e.get("kind") in ("character", "creature")]
    for c in chars or [""]:
        eid = f"{c}.{slot}" if c else slot
        if eid in sem.st.entities: return eid, words, ("bright" in tw)
    return None


def eval_brief(sem, ctx):
    b = ctx.get("brief"); rows = []; out = []
    if not b: ctx["brief_table"] = []; return [], "UNMEASURED: no brief given"
    st = sem.st
    for r in b.get("requirements", []):
        row = {"id": r.get("id"), "text": r["text"], "status": "unverified", "why": "no automatic test for this wording; see the review request"}
        eid = _resolve_entity(st, r.get("entity"))
        if r.get("entity") and st.entities and not eid:
            row.update(status="unmet", why=f"entity {r['entity']} is not in this drawing")
            out.append(finding("BRIEF_UNMET", "brief", f"required by the brief but absent: {r['text']}", sem=sem, where=r.get("entity"), magnitude=.8, evidence={"requirement": r["text"], "source": r.get("source")}, suggested=f"draw it; the brief requires it ({r.get('source')})"))
        elif eid:
            share = _visible_share(sem, eid)
            if share is not None and share < .1:
                row.update(status="unmet", why=f"{eid} is {share * 100:.0f}% visible")
                out.append(finding("BRIEF_UNMET", "brief", f"required by the brief but hidden: {r['text']} ({share * 100:.0f}% visible)", sem=sem, entity=eid, magnitude=.7, evidence={"visible_share": share}))
            else:
                row.update(status="present", why=f"{eid} is drawn and {('%.0f%%' % (share * 100)) if share is not None else 'some'} visible; whether it reads as asked needs looking")
        rows.append(row)
    subjects = b.get("subjects") or []
    for s in subjects:
        feats = s.get("identifying_features") or []
        if isinstance(feats, dict): feats = feats.get("value", [])
        for t in feats:
            if not isinstance(t, str): continue
            row = {"text": t, "status": "unverified", "why": "no automatic test for this wording; see the review request"}
            cl = _colour_claim(sem, t)
            if cl:
                eid, words, bright = cl; col = _entity_colour(sem, eid)
                if col:
                    h, s_, v = _hsv(col); ok = any(_hue_in(h, HUE_WORDS[w]) for w in words)
                    row.update(status="met" if ok else "unmet", why=f"{eid} is {col} (hue {h:.0f})")
                    if not ok: out.append(finding("BRIEF_COLOUR", "brief", f"the brief says '{t}' but {eid} is {col}", sem=sem, entity=eid, magnitude=.7, evidence={"hue": round(h, 1), "words": words, "colour": col}, suggested=f"the brief's words: {t}"))
            rows.append(row)
    for p in b.get("prohibitions", []):
        row = {"id": p.get("id"), "text": p["text"], "status": "unverified", "why": "no automatic test for this wording"}
        cl = _colour_claim(sem, p["text"])
        if cl:
            eid, words, bright = cl; col = _entity_colour(sem, eid)
            if col:
                h, s_, v = _hsv(col); hit = any(_hue_in(h, HUE_WORDS[w]) for w in words) and (not bright or (v > .7 and s_ > .35))   # estimated: "bright" means light and saturated
                row.update(status="violated" if hit else "clear", why=f"{eid} is {col} (hue {h:.0f}, value {v:.2f})")
                if hit: out.append(finding("BRIEF_PROHIBITED", "brief", f"the brief prohibits this: {p['text']} ({eid} is {col})", sem=sem, entity=eid, magnitude=.8, evidence={"colour": col, "hue": round(h, 1), "value": round(v, 2)}, suggested=f"respect the prohibition ({p.get('source')})"))
        rows.append(row)
    ctx["brief_table"] = rows
    ad = ctx.get("direction")
    if ad:
        import artdirection as AD, render as R
        pm = R.composite(st, sem.frame, include=sem.S.include); rgb = R.flat_rgb(pm, np.array(pen._hex(sem.S.bg)))
        pic = AD.check_picture(ad, rgb)
        for p in pic["problems"]:
            out.append(finding(p["code"], "artdirection", p["detail"], sem=sem, region="picture", cls=AESTHETIC, confidence=.5, severity=p.get("severity", "WARN"), where=p.get("where"), suggested=p.get("fix", "")))
    n_un = sum(1 for r in rows if r["status"] == "unverified")
    return out, f"{len(rows)} brief items: {len(rows) - n_un} tested, {n_un} left for review"


# ---------------------------------------------------------------------- references and benchmark cases
def eval_refs(sem, ctx):
    setp = ctx.get("refs")
    if not setp: return [], "UNMEASURED: no reference set given"
    import refs as RF, render as R, tempfile
    png = os.path.join(tempfile.gettempdir(), f"easel_crit_{os.getpid()}.png")
    R.save_png(R.to_image(R.composite(sem.st, sem.frame, include=sem.S.include), sem.S.bg), png)
    try:
        rep = RF.compare_all(RF.drawing_pic(png, canvas=[sem.st.w, sem.st.h]), RF.RefSet.load(setp))
    finally:
        if os.path.exists(png): os.remove(png)
    out = []
    for p in rep.get("problems", []):
        out.append(finding("REF_ERROR", "refs", p.get("detail", ""), sem=sem, where=p.get("where"), severity=p.get("severity", "WARN"), cls=DEFINITE if p.get("severity") == "FAIL" else AESTHETIC, confidence=.5, magnitude=.6, evidence={"code": p.get("code")}, suggested=p.get("fix", "")))
    return out, f"{len(rep.get('refs', []))} references compared"


def eval_case(sem, ctx):
    cid = ctx.get("case")
    if not cid: return [], "UNMEASURED: no benchmark case given"
    import glob as _g
    sys.path.insert(0, os.path.join(HERE, "benchmark"))
    import checks as BC
    files = _g.glob(os.path.join(HERE, "benchmark", "cases", cid + "*.json"))
    if not files: raise BadOp(f"no benchmark case {cid}", "see benchmark/cases/")
    case = json.load(open(files[0]))
    engine = ctx.get("engine_probs")
    cx = BC.Ctx.from_state(sem.st, engine=engine); out = []; rows = []
    for spec in case.get("automatic", []):
        fn = BC.KINDS.get(spec.get("kind"))
        if fn is None: continue
        r = fn(cx, spec); rows.append({"id": spec.get("id"), "status": r.get("status"), "detail": r.get("detail")})
        if r.get("status") in ("WARN", "FAIL") and spec.get("kind") != "engine_codes":   # engine codes are already findings from the engine evaluator
            conf = {"high": .8, "medium": .6, "low": .4}.get(spec.get("confidence"), .4)
            out.append(finding(f"CASE_{case['id']}_{spec['id'].upper()}", f"benchmark:{case['id']}", r.get("detail", ""), sem=sem, region="garment" if "neck" in spec["id"] or "bodice" in case.get("title", "").lower() else "character", cls=DEFINITE, confidence=conf, magnitude=.6, evidence={"limits": spec.get("limits"), "calibration_n": spec.get("calibration_n")}, basis=f"benchmark calibration n={spec.get('calibration_n')}", suggested=r.get("fix", ""), cause_family="garment_fit" if "neck" in spec["id"] else None))
    ctx["case_rows"] = rows
    return out, f"benchmark {case['id']}: {[r['status'] for r in rows]}"


EVALUATORS = (("engine", eval_engine), ("suspects", eval_suspects), ("geometry", eval_geometry), ("lighting", eval_lighting), ("composition", eval_composition), ("model", eval_model), ("brief", eval_brief), ("refs", eval_refs), ("case", eval_case))
FAST = ("engine", "suspects", "geometry", "lighting", "model", "brief")   # what a correction recheck runs


def evaluate(doc, st, ctx=None, sources=None, frame=None):
    """run the evaluators -> (ranked findings, coverage, sem). An evaluator that crashes costs only itself, and says so in coverage."""
    ctx = dict(ctx or {}); sem = Sem(doc, st, frame); all_f = []; cov = {}
    for name, fn in EVALUATORS:
        if sources and name not in sources: cov[name] = {"status": "not run", "note": "not selected"}; continue
        try:
            fs, note = fn(sem, ctx)
            cov[name] = {"status": "UNMEASURED" if str(note).startswith("UNMEASURED") else "ran", "note": note, "findings": len(fs)}
            all_f += fs
        except Exception as e:
            cov[name] = {"status": "ERROR", "note": f"{type(e).__name__}: {e}"}
        if name == "engine": ctx["engine_probs"] = [{"code": f["code"], "severity": f["severity"], "where": f["where"], "detail": f["detail"]} for f in all_f if f["source"] != "suspects"]
    return rank(all_f), cov, sem, ctx


# ---------------------------------------------------------------------- previous version
def compare_previous(doc, ctx, findings, vs, frame=None):
    """findings on the earlier version, what is new now and what it resolved, and whether the picture got worse"""
    import inspection as IN
    head = doc.resolve(vs)
    st0 = doc.state(head); old, _, sem0, _ = evaluate(doc, st0, ctx, sources=FAST, frame=frame)
    sig0 = {f["signature"]: f for f in old}; sig1 = {f["signature"]: f for f in findings}
    new = [f for s, f in sig1.items() if s not in sig0]; gone = [f for s, f in sig0.items() if s not in sig1]
    new_def = [f for f in new if f["class"] == DEFINITE and f["confidence"] >= .5]
    gone_def = [f for f in gone if f["class"] == DEFINITE and f["confidence"] >= .5]
    S0 = IN.Session(doc, st0, frame); S1 = IN.Session(doc, doc.state(), frame)
    try: mask, attr = IN.changes(S0, S1)
    except BadOp as e: mask, attr = None, {"error": str(e)}
    extra = []
    for f in new_def:
        extra.append(finding("REGRESSION_NEW", "previous", f"new since {vs}: {f['code']} on {f['where']}: {f['detail']}", region=f["region"], entity=f.get("entity"), item=f.get("item"), at=f.get("at"), box=f.get("box"), confidence=min(.9, f["confidence"] + .05), magnitude=f["magnitude"], evidence={"introduced": f["code"], "vs": head}, suggested=f.get("suggested_correction", "")))
    return {"vs": vs, "vs_head": head, "new": [_brief(f) for f in new], "resolved": [_brief(f) for f in gone], "new_definite": len(new_def), "resolved_definite": len(gone_def),
            "worse_than_before": len(new_def) > len(gone_def) or (bool(new_def) and max(f["consequence"] for f in new_def) > max([g["consequence"] for g in gone_def] or [0])),
            "change": attr}, extra


def _brief(f): return {k: f[k] for k in ("id", "code", "class", "region", "where", "consequence", "confidence") if k in f}


# ---------------------------------------------------------------------- the persisted correction ledger (section 44: have later edits preserved earlier corrections?)
def ledger_path(doc): return doc.p("critique", "corrections.json")


def load_ledger(doc):
    p = ledger_path(doc)
    if not os.path.exists(p): return []
    try: return json.load(open(p))
    except Exception: return []


def save_ledger(doc, rows):
    os.makedirs(doc.p("critique"), exist_ok=True)
    tmp = ledger_path(doc) + ".tmp"
    json.dump(rows, open(tmp, "w"), indent=1, default=str); os.replace(tmp, ledger_path(doc))


def verify_ledger(doc, findings):
    """a correction is lost when the problem it fixed is back, on a later head"""
    sig = {f["signature"]: f for f in findings}; rows = []; out = []
    for row in load_ledger(doc):
        back = sig.get(row["signature"]); rows.append({"signature": row["signature"], "applied_at": row.get("head_after"), "holds": back is None})
        if back is not None and doc.head != row.get("head_after"):
            out.append(finding("CORRECTION_LOST", "ledger", f"a correction applied at {row.get('head_after')} is undone: {row['signature']} is back", region=back["region"], entity=back.get("entity"), item=back.get("item"), at=back.get("at"), box=back.get("box"), magnitude=back["magnitude"], evidence={"correction": row}, suggested="find the later edit that undid it, and fix that"))
    return rows, out


# ---------------------------------------------------------------------- review hooks
QUESTIONS = (("request", "Does it satisfy the request?", ("overview", "sizes")), ("reads", "Does the character read clearly?", ("sizes", "values", "overview")), ("pose_expression", "Are the pose and expression convincing?", ("face", "eyes", "structure", "overview")),
             ("anatomy", "Are anatomy and perspective coherent?", ("structure", "construction", "overview")), ("clothing", "Are clothing fit and coverage correct?", ("clothing", "overlap")), ("hands", "Are hands and contacts believable?", ("hand", "contact")),
             ("volume", "Do hair and fabric describe volume?", ("face", "clothing", "passes")), ("light", "Are light, shadow, and materials consistent?", ("passes", "values")), ("hierarchy", "Does the scene have a clear hierarchy?", ("overview", "values")),
             ("gaps", "Are unintended gaps, tangencies, or clipping errors visible?", ("suspect", "overlap", "contact")), ("size", "Does it work at the intended viewing size?", ("sizes",)))
ANSWERS = ("yes", "no", "unclear")


def _review_pages(manifest, kinds):
    out = []
    for p in manifest["pages"]:
        if p.get("type") in kinds or p.get("kind") in kinds: out.append(p["file"])
    return out[:6]


def review_request(doc, st, report, out_dir, budget=14, target_px=96):
    """builds an inspection package plus a concise request: the pages to Read and the questions, in reading order. The tool cannot look."""
    import inspection as IN
    pdir = os.path.join(out_dir, "inspect"); man = IN.build_package(doc, st, pdir, budget=budget, target_px=target_px)
    qs = []
    for qid, text, kinds in QUESTIONS:
        pages = [os.path.join("inspect", f) for f in _review_pages(man, kinds)] or [os.path.join("inspect", man["pages"][0]["file"])]
        qs.append({"id": qid, "question": text, "pages": pages})
    confirm = [dict(_brief(f), detail=f["detail"], crop=f.get("crop")) for f in report["findings"] if f["class"] in (DEFINITE, SUSPECT)][:6]
    unverified = [r["text"] for r in report.get("brief", []) if r.get("status") == "unverified"]
    req = {"schema": REQUEST_SCHEMA, "doc": os.path.abspath(doc.path), "head": doc.head, "created": time.strftime("%Y-%m-%d %H:%M"), "base": out_dir,
           "read_order": [os.path.join("inspect", f) for f in man["reading_order"]] + ([os.path.relpath(report["next_correction"]["sheet"], out_dir)] if report.get("next_correction", {}).get("sheet") else []),
           "questions": qs, "confirm_or_reject": confirm, "brief_items_to_judge": unverified, "limits": "Read each page. A software check is one input; this review is where appeal, likeness, anatomy and expression get judged.",
           "answer_format": {"reviewer": "who looked", "head": doc.head, "answers": [{"question": "one id from questions", "answer": list(ANSWERS), "pages": ["paths you actually read"], "note": "what you saw"}],
                             "findings": [{"code": "SHORT_NAME", "class": "definite|aesthetic", "region": "|".join(TIERS), "detail": "what is wrong", "at": "[x, y] in drawing units, or box [x,y,w,h]", "confidence": "0..1", "evidence": "what is visible and where", "page": "the page that shows it", "suggested_correction": "what to change", "item": "item id if known", "entity": "entity id if known"}]},
           "next": f"easel.py review {doc.path} --findings REVIEW.json"}
    lines = [f"REVIEW {doc.path} at {doc.head}", "Read, in order:"] + [f"  {os.path.join(out_dir, p)}" for p in req["read_order"]] + ["Questions:"] + [f"  [{q['id']}] {q['question']}  (pages: {', '.join(os.path.basename(p) for p in q['pages'])})" for q in qs]
    if confirm: lines += ["Confirm or reject:"] + [f"  {c['id']} {c['code']} on {c['where']}: {c['detail']}" for c in confirm]
    if unverified: lines += ["Brief items no check could test:"] + [f"  {t}" for t in unverified]
    lines += [f"Then record it: easel.py review {doc.path} --findings REVIEW.json (format in review_request.json)"]
    req["prompt"] = "\n".join(lines)
    json.dump(req, open(os.path.join(out_dir, "review_request.json"), "w"), indent=1, default=str)
    with open(os.path.join(out_dir, "review_request.txt"), "w") as f: f.write(req["prompt"] + "\n")
    return req


def accept_review(doc, payload, request=None):
    """validate structured findings from whoever looked and store them with the head they judge. -> verdict dict. A score field is refused: judgement here is words and findings."""
    probs = []
    def bad(code, where, detail): probs.append({"code": code, "where": where, "detail": detail, "fix": "see answer_format in review_request.json", "severity": "FAIL"})
    if not isinstance(payload, dict): raise BadOp("a review is a JSON object", "see answer_format in review_request.json")
    req = request
    if req is None:
        rp = doc.p("critique", "review_request.json")
        if os.path.exists(rp): req = json.load(open(rp))
    pages = set((req or {}).get("read_order", [])) | {p for q in (req or {}).get("questions", []) for p in q["pages"]}
    base = (req or {}).get("base") or doc.p("critique")
    ids = {q[0] for q in QUESTIONS}
    def scan(o, path=""):
        if isinstance(o, dict):
            for k, v in o.items():
                if re.search(r"(^|_)score$", str(k)): bad("REVIEW_SCORE", path + "." + str(k), "numeric scores are refused; say what is wrong and where")
                scan(v, path + "." + str(k))
        elif isinstance(o, list):
            for i, v in enumerate(o): scan(v, f"{path}[{i}]")
    scan(payload)
    if payload.get("head") and payload["head"] != doc.head: probs.append({"code": "REVIEW_STALE", "where": "head", "detail": f"this review judged {payload['head']}, the document is at {doc.head}", "fix": "re-run critique and look again", "severity": "WARN"})
    if not payload.get("reviewer"): bad("REVIEW_FIELD", "reviewer", "say who looked")
    for i, a in enumerate(payload.get("answers", [])):
        w = f"answers[{i}]"
        if a.get("question") not in ids: bad("REVIEW_FIELD", w, f"unknown question '{a.get('question')}'")
        if a.get("answer") not in ANSWERS: bad("REVIEW_FIELD", w, f"answer must be one of {ANSWERS}")
        if not a.get("note"): bad("REVIEW_FIELD", w, "each answer says what was seen")
        for p in a.get("pages") or []:
            if pages and p not in pages: bad("REVIEW_PAGE", w, f"page {p} is not in this review request")
        if not a.get("pages"): bad("REVIEW_FIELD", w, "name the pages you read")
    stored = []
    for i, f in enumerate(payload.get("findings", [])):
        w = f"findings[{i}]"
        for k in ("code", "class", "region", "detail", "confidence", "evidence", "page"):
            if f.get(k) in (None, ""): bad("REVIEW_FIELD", w, f"needs {k}")
        if f.get("class") not in (DEFINITE, AESTHETIC): bad("REVIEW_FIELD", w, "class is definite or aesthetic")
        if f.get("region") not in TIERS: bad("REVIEW_FIELD", w, f"region must be one of {list(TIERS)}")
        c = f.get("confidence")
        if not isinstance(c, (int, float)) or not 0 <= c <= 1: bad("REVIEW_FIELD", w, "confidence is 0..1")
        pg = f.get("page")
        if pg and pages and pg not in pages and not os.path.exists(os.path.join(base, pg)): bad("REVIEW_PAGE", w, f"page {pg} is not part of this review")
        stored.append(f)
    if any(p["severity"] == "FAIL" for p in probs):
        return {"tool": "easel.review", "result": "FAIL", "problems": probs, "stored": False, "next_actions": ["fix the listed fields; nothing was stored"]}
    rd = doc.p("critique", "reviews"); os.makedirs(rd, exist_ok=True)
    rec = {"schema": REVIEW_SCHEMA, "head": doc.head, "reviewed_head": payload.get("head"), "reviewer": payload["reviewer"], "created": time.strftime("%Y-%m-%d %H:%M:%S"), "answers": payload.get("answers", []), "findings": stored, "unanswered": sorted(ids - {a.get("question") for a in payload.get("answers", [])})}
    path = os.path.join(rd, f"{doc.head}_{len(os.listdir(rd))}.json")
    json.dump(rec, open(path, "w"), indent=1)
    return {"tool": "easel.review", "result": "WARN" if probs or rec["unanswered"] else "PASS", "stored": path, "head": doc.head, "findings": len(stored), "answers": len(rec["answers"]), "unanswered": rec["unanswered"], "problems": probs,
            "next_actions": [f"easel.py critique {doc.path}   # the visual findings join the ranking"]}


def load_reviews(doc):
    rd = doc.p("critique", "reviews")
    if not os.path.isdir(rd): return []
    out = []
    for n in sorted(os.listdir(rd)):
        try: out.append(json.load(open(os.path.join(rd, n))))
        except Exception: pass
    return out


def review_findings(doc, sem):
    out = []
    for r in load_reviews(doc):
        stale = r["head"] != doc.head
        for f in r["findings"]:
            g = finding(f["code"], "visual_review", f["detail"], sem=None, at=f.get("at") if isinstance(f.get("at"), list) else None, box=f.get("box"), item=f.get("item"), entity=f.get("entity"), region=f["region"], cls=f["class"], confidence=f["confidence"] * (.7 if stale else 1.0), magnitude=float(f.get("magnitude", .7)),
                        evidence={"seen": f["evidence"], "page": f.get("page"), "reviewer": r["reviewer"], "reviewed_head": r["head"], "stale": stale}, basis="looked at by " + str(r["reviewer"]) + (" on an earlier head" if stale else ""), suggested=f.get("suggested_correction", ""))
            out.append(g)
    return out


# ---------------------------------------------------------------------- crops and the next-correction report
def crop_box(sem, f):
    H = sem.H; st = sem.st; b = None
    if f.get("box"): x, y, w, h = f["box"]; b = (x, y, x + w, y + h)
    elif f.get("item") or f.get("entity"): b = sem.bounds_of(f.get("item"), f.get("entity"))
    if b is None and f.get("at"): x, y = f["at"]; b = (x - .5 * H, y - .5 * H, x + .5 * H, y + .5 * H)
    if b is None: return (0, 0, st.w, st.h)
    pad = max(.35 * H, .25 * max(b[2] - b[0], b[3] - b[1]))
    x0, y0 = max(0, b[0] - pad), max(0, b[1] - pad); x1, y1 = min(st.w, b[2] + pad), min(st.h, b[3] + pad)
    return (x0, y0, max(1.0, x1 - x0), max(1.0, y1 - y0))


def render_crop(sem, box, side=620):
    """crop of the drawing at a magnification that keeps ink and registration readable -> (PIL image, mag, snapped box)"""
    S = sem.S; mag = max(2.0, min(14.0, side / max(box[2], box[3])))
    pm, bu = sem.IN.render(S, tuple(box), mag)
    return sem.IN.on_bg(pm, S.bg), mag, bu


def annotated_crop(sem, f, side=620):
    im, mag, bu = render_crop(sem, crop_box(sem, f), side); d = ImageDraw.Draw(im)
    tb = f.get("box"); boxes = []
    if tb: boxes.append((tb[0], tb[1], tb[0] + tb[2], tb[1] + tb[3]))
    elif f.get("item") or f.get("entity"):
        b = sem.bounds_of(f.get("item"), f.get("entity")); boxes.append(b) if b else None
    elif f.get("at"): x, y = f["at"]; boxes.append((x - 6, y - 6, x + 6, y + 6))
    for b in boxes:
        sem.IN.corner_ticks(d, ((b[0] - bu[0]) * mag - 4, (b[1] - bu[1]) * mag - 4, (b[2] - bu[0]) * mag + 4, (b[3] - bu[1]) * mag + 4))
    return im


def next_correction(report_f, sem, out_dir, top=3):
    """the compact report: the top findings, each with an annotated crop. Definite errors first: this is what to fix next, not a tally."""
    IN = sem.IN; chosen = [f for f in report_f if f["class"] == DEFINITE][:top]
    if len(chosen) < top: chosen += [f for f in report_f if f["class"] == SUSPECT][:top - len(chosen)]
    if len(chosen) < top: chosen += [f for f in report_f if f["class"] == AESTHETIC][:top - len(chosen)]
    os.makedirs(os.path.join(out_dir, "next_correction"), exist_ok=True); rows = []; panels = []
    for i, f in enumerate(chosen, 1):
        try:
            im = annotated_crop(sem, f)
            rel = os.path.join("next_correction", f"{i}_{f['code'].lower()}.png"); im.save(os.path.join(out_dir, rel)); f["crop"] = rel
        except Exception as e:
            im = None; rel = None; f["crop_error"] = f"{type(e).__name__}: {e}"
        rows.append({"rank": i, "id": f["id"], "code": f["code"], "class": f["class"], "region": f["region"], "where": f["where"], "consequence": f["consequence"], "confidence": f["confidence"], "confidence_basis": f["confidence_basis"], "detail": f["detail"], "evidence": f["evidence"], "suggested_correction": f["suggested_correction"], "crop": rel, "instances": f["instances"]})
        if im is not None:
            caption = [f"#{i} {f['id']} {f['code']} [{f['class']}, {f['region']}] consequence {f['consequence']}, confidence {f['confidence']}", f"{f['detail'][:150]}", f"fix: {str(f['suggested_correction'])[:150]}"]
            panels.append(IN.stack_v([IN.LK.fit(im, 620), IN.text_strip(caption, max(620, im.width))]))
    sheet = None
    if panels:
        comp = panels[0] if len(panels) == 1 else IN.side_by_side(panels); page = IN.fit_page(comp)
        sheet = os.path.join(out_dir, "next_correction.png"); page.save(sheet)
    out = {"sheet": sheet, "top": rows, "note": "Definite errors outrank taste. This ranks by where the problem is and how much it shows, not by how many warnings exist."}
    json.dump(out, open(os.path.join(out_dir, "next_correction.json"), "w"), indent=1, default=str)
    return out


# ---------------------------------------------------------------------- the report
def resolve_inputs(doc, a):
    """the optional things a critique compares against, found in the document when not given"""
    import brief as BR, artdirection as AD
    ctx = {"target_px": a.get("target_px", 96), "room": a.get("room"), "mood": a.get("mood"), "focal": a.get("focal"), "case": a.get("case"), "refs": a.get("refs"), "ignore": a.get("ignore") or ()}
    def load_json(p): return json.load(open(p))
    b = a.get("brief"); ad = a.get("direction"); m = a.get("model")
    try: ctx["brief"] = (load_json(b) if isinstance(b, str) else b) if b else (BR.load(doc) if os.path.exists(doc.p("brief.json")) else None)
    except Exception as e: ctx["brief"] = None; ctx["input_error"] = f"brief: {e}"
    try: ctx["direction"] = (load_json(ad) if isinstance(ad, str) else ad) if ad else (AD.load(doc) if os.path.exists(doc.p("artdirection.json")) else None)
    except Exception as e: ctx["direction"] = None; ctx["input_error"] = f"direction: {e}"
    mp = m if isinstance(m, str) else None
    if m is None and os.path.exists(doc.p("critique", "model.json")): mp = doc.p("critique", "model.json")
    ctx["model"] = load_json(mp) if mp else (m if isinstance(m, dict) else None)
    return ctx


def run(doc, out_dir=None, **a):
    """the whole critique: evaluators, previous-version comparison, ledger, visual findings, ranking, next-correction report, review request"""
    st = doc.state(); ctx = resolve_inputs(doc, a); frame = a.get("frame")
    out_dir = os.path.abspath(out_dir or doc.p("critique", "latest"))
    os.makedirs(out_dir, exist_ok=True)
    findings, cov, sem, ctx = evaluate(doc, st, ctx, sources=a.get("sources"), frame=frame)
    extra = []
    vs_block = None
    if a.get("vs"):
        vs_block, ex = compare_previous(doc, ctx, findings, a["vs"], frame); extra += ex; cov["previous"] = {"status": "ran", "note": f"against {a['vs']}", "findings": len(ex)}
    else: cov["previous"] = {"status": "UNMEASURED", "note": "no earlier version named (--vs)"}
    ledger, lost = verify_ledger(doc, findings); extra += lost
    cov["ledger"] = {"status": "ran" if ledger else "UNMEASURED", "note": f"{len(ledger)} stored corrections checked" if ledger else "no stored corrections", "findings": len(lost)}
    vr = review_findings(doc, sem); extra += vr
    cov["review"] = {"status": "ran" if load_reviews(doc) else "UNMEASURED", "note": f"{len(vr)} findings recorded by looking" if vr else "nobody has recorded a look at this document", "findings": len(vr)}
    if extra:
        findings = rank(findings + extra)
    defs = [f for f in findings if f["class"] == DEFINITE]; aes = [f for f in findings if f["class"] == AESTHETIC]; sus = [f for f in findings if f["class"] == SUSPECT]
    report = {"schema": SCHEMA, "tool": "easel.critique", "doc": doc.path, "head": doc.head, "canvas": [st.w, st.h], "findings": findings,
              "definite": [f["id"] for f in defs], "suspect": [f["id"] for f in sus], "aesthetic": [f["id"] for f in aes], "counts": {"definite": len(defs), "suspect": len(sus), "aesthetic": len(aes)},
              "coverage": cov, "brief": ctx.get("brief_table", []), "case": ctx.get("case_rows"), "dismissed": ctx.get("dismissed", []), "previous": vs_block, "ledger": ledger,
              "limits": "Findings cover what these evaluators measure. Appeal, likeness, expression, anatomy beyond the measured relations, and most hand drawing are not measured: see the review request, and do not read an empty list as approval."}
    report["next_correction"] = next_correction(findings, sem, out_dir)
    report["review_request"] = None
    if a.get("request_review", True):
        req = review_request(doc, st, report, out_dir, budget=a.get("budget", 14), target_px=ctx.get("target_px", 96))
        report["review_request"] = {"file": os.path.join(out_dir, "review_request.json"), "prompt_file": os.path.join(out_dir, "review_request.txt"), "pages": len(req["read_order"]), "questions": len(req["questions"]), "prompt": req["prompt"]}
        os.makedirs(doc.p("critique"), exist_ok=True); rp = doc.p("critique", "review_request.json")
        if os.path.abspath(rp) != os.path.abspath(os.path.join(out_dir, "review_request.json")): json.dump(req, open(rp, "w"), indent=1, default=str)
    json.dump(report, open(os.path.join(out_dir, "critique.json"), "w"), indent=1, default=str)
    if a.get("save_as_latest", True):
        os.makedirs(doc.p("critique"), exist_ok=True); json.dump(report, open(doc.p("critique", "report.json"), "w"), indent=1, default=str)
    report["out_dir"] = out_dir
    confident_def = [f for f in defs if f["confidence"] >= FAILING_CONFIDENCE]
    report["result"] = "FAIL" if confident_def else "WARN" if findings else "PASS"
    return report


def compact(report, n=12):
    """what the terminal needs: the ranked list and what to read"""
    def row(f): return {k: f.get(k) for k in ("id", "code", "class", "region", "consequence", "confidence", "where", "detail", "suggested_correction", "instances")}
    out = {k: report[k] for k in ("tool", "doc", "head", "result", "counts", "coverage", "out_dir", "limits") if k in report}
    out["findings"] = [row(f) for f in report["findings"][:n]]
    out["findings_total"] = len(report["findings"])
    out["next_correction"] = {k: report["next_correction"][k] for k in ("sheet",)} | {"top": [{k: r[k] for k in ("id", "code", "region", "where", "crop")} for r in report["next_correction"]["top"]]}
    if report.get("review_request"): out["review_request"] = report["review_request"]["prompt_file"]
    if report.get("brief"): out["brief"] = report["brief"]
    if report.get("previous"): out["previous"] = {k: report["previous"][k] for k in ("vs", "new_definite", "resolved_definite", "worse_than_before")}
    out["next_actions"] = [f"easel.py correct {report['doc']} --finding {report['findings'][0]['id']}"] if report["findings"] else [f"Read the pages in {report.get('out_dir')}: an empty list is not approval"]
    return out
