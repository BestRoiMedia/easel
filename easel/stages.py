#!/usr/bin/env python3
"""The drawing stages and the recipes that fill them (phase 17, SPEC sections 1 and 5).

A stage is data: what it must output, which checks apply, which render tier it earns and which earlier stages a problem can send
the job back to. A recipe turns the brief into the ops of each stage. Every number here that is not a measured template value is
marked `estimated`. Nothing in this file looks at a picture: the deterministic gates are necessary, never sufficient, and the visual
judgement belongs to whoever answers the controller's review steps (controller.py records it, it does not simulate it)."""
import math, re
import numpy as np
import brief as BR
import artdirection as ADR
from core import BadOp

# =============================================================== the stage graph
# tier: coarse = small overview pages, no critique; medium = medium pages and the document checks; full = critique, inspection crops
# structural: part of the construction the finish depends on. finishing: expensive work that waits for the construction.
STAGES = (
    {"id": "composition", "name": "Composition", "loop": "Explore", "tier": "coarse", "structural": True, "finishing": False, "returns": [],
     "output": "one composition chosen from several materially different thumbnails, recorded as a value plan, a focal point and guides",
     "questions": [("reads", "Do the masses read as the intended subject at thumbnail size?"), ("focal", "Is the focal point where the brief needs it?"), ("frame", "Does the framing leave the subject room to breathe (nothing cut awkwardly)?")]},
    {"id": "gesture", "name": "Gesture", "loop": "Construct", "tier": "coarse", "structural": True, "finishing": False, "returns": ["composition"],
     "output": "a line of action (figure) or design axis (object, place) as a guide, carrying the pose or thrust",
     "questions": [("pose_expression", "Does the line of action carry the intended action and attitude, rather than sitting stiff?")]},
    {"id": "construction", "name": "Structural construction", "loop": "Construct", "tier": "medium", "structural": True, "finishing": False, "returns": ["gesture", "composition"],
     "output": "forms built from the construction recipes: head landmarks or solids in a camera, in a guide or low-detail layer",
     "questions": [("anatomy", "Are the forms, proportions and perspective coherent?"), ("structure", "Would you build the finished picture on this? Say what is wrong if not.")]},
    {"id": "rough", "name": "Rough drawing", "loop": "Design", "tier": "medium", "structural": True, "finishing": False, "returns": ["construction", "gesture"],
     "output": "the drawing in greys on layers marked draft: visible, never exported, tied to the construction",
     "questions": [("reads", "Does the rough read as the subject, on the construction?"), ("pose_expression", "Is the expression or attitude right, before any colour?")]},
    {"id": "design", "name": "Design refinement", "loop": "Design", "tier": "medium", "structural": True, "finishing": False, "returns": ["rough", "construction"],
     "output": "hair, costume, expression or part detail resolved from the brief without touching the construction",
     "questions": [("clothing", "Are costume or part details what the brief asks for, and correctly fitted?"), ("request", "Does the design carry the brief's identifying features?")]},
    {"id": "cleanup", "name": "Cleanup", "loop": "Refine", "tier": "medium", "structural": True, "finishing": False, "returns": ["design", "rough"],
     "output": "clean, editable contours on export layers, construction and rough no longer exported, line hierarchy applied",
     "questions": [("gaps", "Are contours clean: no unintended gaps, tangents or clipping at this size?"), ("anatomy", "Did the construction survive cleanup?")]},
    {"id": "flat", "name": "Flat colour", "loop": "Paint", "tier": "medium", "structural": False, "finishing": True, "returns": ["cleanup", "design", "construction"],
     "output": "local colour on every region from the art direction's palette, no leftovers",
     "questions": [("reads", "With flat colour, do the shapes separate and the palette match the brief?")]},
    {"id": "lighting", "name": "Lighting and materials", "loop": "Paint", "tier": "full", "structural": False, "finishing": True, "returns": ["flat", "construction"],
     "output": "light guides and passes that belong to the forms, materials read as materials",
     "questions": [("light", "Are light, shadow and materials consistent with one source?"), ("volume", "Do the forms turn in the light?")]},
    {"id": "atmosphere", "name": "Atmospheric integration", "loop": "Paint", "tier": "full", "structural": False, "finishing": True, "returns": ["lighting", "composition"],
     "output": "subject integrated into its setting: backdrop, haze, glow or vignette tied to the light",
     "questions": [("hierarchy", "Does the scene hold together with a clear hierarchy, and does the subject belong in it?"), ("size", "Does it work at the intended viewing size?")]},
    {"id": "polish", "name": "Final polish and export", "loop": "Finish", "tier": "full", "structural": False, "finishing": True, "returns": ["atmosphere", "lighting", "flat", "construction"],
     "output": "edge and accent pass, inspected at output size, ready to export and package",
     "questions": [("request", "Does the finished picture satisfy the request?"), ("hierarchy", "Is the focal point the strongest thing in the picture?"), ("gaps", "Any leftover defects at output size?")]},
)
ORDER = [s["id"] for s in STAGES]
STAGE = {s["id"]: s for s in STAGES}
FINISHING = [s["id"] for s in STAGES if s["finishing"]]
CHECK_STAGES = ("cleanup", "flat", "lighting", "atmosphere", "polish")   # the document's own checks run at each of these


def index(sid): return ORDER.index(sid)


# =============================================================== issue classes
# a finding on the bones of the picture blocks finishing; a finding in the finish does not stop the construction from being sound
_CONSTRUCTION_RE = re.compile(r"^(CONSTRUCTION|HEAD_|FACE_|PORTRAIT_(TORSO|NECK|ARM)|BODY|ANATOMY|GARMENT|PROPORTION|PROP_|PERSP|HAND_|FOOT_|FIGURE|GESTURE|COMPOSITION|NEAR_PLANE|PROP3D)")
_CONSTRUCTION_REGIONS = {"face", "head", "body", "hand", "garment", "character"}
_FINISH_FAMILIES = {"shade_bind", "light", "colour", "ink"}


def classify(code, cls=None, region=None, cause_family=None, kind=None):
    """-> 'construction' | 'finish'. An explicit reviewer `kind` wins; otherwise the code and where it lives decide."""
    if kind in ("construction", "finish"): return kind
    if code and _CONSTRUCTION_RE.match(code): return "construction"
    if cause_family in _FINISH_FAMILIES: return "finish"
    if cls == "definite" and region in _CONSTRUCTION_REGIONS and not (code or "").startswith(("SCENE_SHADE", "INK", "LINE_", "EDGE_", "FILL_")): return "construction"
    return "finish"


# =============================================================== understanding the brief
_CONFIDENCE = {"given": 0.9, "correction": 0.9, "inferred": 0.6, "ai": 0.6, "default": 0.3}


def _f(b, path):
    f = BR.get(b, path); return f if isinstance(f, dict) and "value" in f else None


def extract(b):
    """subject, action, emotion, setting and treatment, each with where it came from and a confidence, on briefs naming anything (DATA/writing_animation/story_template.json fields)"""
    c = BR.central(b) or (b["subjects"][0] if b.get("subjects") else None); sid = c["id"] if c else "subject"
    rows = {}
    def row(k, path, default=None):
        f = _f(b, path)
        rows[k] = {"value": f["value"] if f else default, "origin": f["origin"] if f else "missing", "confidence": _CONFIDENCE.get(f["origin"], 0.5) if f else 0.0, "path": path}
    row("subject", f"subjects.{sid}.description"); row("kind", f"subjects.{sid}.kind"); row("action", f"subjects.{sid}.action")
    row("emotion", f"subjects.{sid}.expression"); row("mood", "mood"); row("setting", "environment.place"); row("time", "environment.time_of_day"); row("treatment", "treatment.idiom")
    return rows


def _request_low(b): return (b.get("request") or "").lower() + " " + " ".join(str(r.get("text", "")) for r in b.get("requirements", [])).lower()


def _kind(b):
    c = BR.central(b); sid = c["id"] if c else (b["subjects"][0]["id"] if b.get("subjects") else "subject")
    return BR.value(b, f"subjects.{sid}.kind"), sid


_PROP_TYPES = ("lantern", "chair", "stool", "table", "chest", "cabinet", "bookshelf", "mug", "vase", "hammer", "sword", "axe", "cart", "car")
_LANDSCAPE_WORDS = ("landscape", "vista", "hillside", "mountain", "valley", "shore", "seascape", "forest", "meadow", "moor", "cliff", "riverbank")


def select_recipe(b, ad, override=None):
    """which construction method and drawing recipe, and why; the rejected ones say why not. Different subjects pick different recipes (DATA/writing_animation/rules.json on staging by subject)."""
    low = _request_low(b); kind, sid = _kind(b); idiom = ad.get("idiom"); shot = BR.output_spec(b).get("shot")
    cands = []
    head_words = any(w in low for w in ("portrait", "bust", "head study", "headshot", "face"))
    many = len(b.get("subjects") or []) > 1 or bool(re.search(r"\b(two|three|four|duel\w*|fight\w*|battle|crowd|group of)\b", low))
    close = (shot in ("CU", "ECU", "MCU") or head_words) and not (many and not head_words)     # a duel at medium distance is not a head study
    is_char = kind in ("character", "creature", None) and not any(w in low for w in _PROP_TYPES if w not in ("table", "car"))
    if idiom == "chibi" and is_char and close:
        cands.append(("chibi_head", 1.0, "idiom is chibi and the subject is framed as a head: a chibi head recipe with the chibi construction system"))
    if kind in ("character", None) and any(w in low for w in ("dress", "gown", "bare shoulder", "neckline", "décolleté")) and close:
        cands.append(("portrait", 0.8, "a character framed head and shoulders, with a neckline the portrait recipe models"))
    if is_char and close and idiom != "chibi":
        cands.append(("head", 0.9, f"a {kind or 'character'} framed {shot or 'close'}: the head recipe has per-character features, expression and hair styles"))
    prop = next((p for p in _PROP_TYPES if re.search(rf"\b{p}\b", low)), None)
    if kind == "object" and prop:
        cands.append(("prop_scene", 0.9, f"an object ({prop}) that a 3D prop recipe builds in a camera, so construction is real perspective"))
    elif kind == "object":
        cands.append(("prop_scene", 0.4, f"an object with no matching prop template; solid forms will stand in (limitation reported)"))
    if kind == "environment" or any(w in low for w in _LANDSCAPE_WORDS):
        cands.append(("landscape", 0.9 if any(w in low for w in _LANDSCAPE_WORDS) else 0.5, "a place, built through a camera and terrain ops"))
    if override:
        rid = override
        why = next((c[2] for c in cands if c[0] == rid), "chosen by the caller against the automatic ranking")
        if rid not in RECIPES: raise BadOp(f"unknown recipe '{rid}'", f"recipes: {', '.join(RECIPES)}")
        return {"recipe": rid, "why": why, "alternatives": [{"recipe": r, "why": w} for r, s, w in cands if r != rid], "confidence": next((c[1] for c in cands if c[0] == rid), 0.5), "note": "override"}
    if not cands:
        return {"recipe": None, "why": f"no recipe fits a subject of kind {kind!r}: this build has head, portrait, chibi_head, prop_scene and landscape recipes only (no full-figure or multi-figure recipe)", "alternatives": [], "confidence": 0.0}
    cands.sort(key=lambda c: -c[1])
    return {"recipe": cands[0][0], "why": cands[0][2], "alternatives": [{"recipe": r, "why": w, "confidence": s} for r, s, w in cands[1:]], "confidence": cands[0][1]}


# =============================================================== small helpers for recipes
_HAIR_WORDS = {"auburn": "#7a3b22", "chestnut": "#6a3f26", "red": "#a33a22", "ginger": "#b65a24", "blonde": "#d8b56a", "blond": "#d8b56a", "golden": "#c9a24a", "brown": "#5b3f2c", "brunette": "#4c3322",
               "black": "#23202a", "raven": "#23202a", "dark": "#2e2730", "grey": "#9a9ba2", "gray": "#9a9ba2", "silver": "#bfc2c9", "white": "#e0ded8", "blue": "#3d5c8a", "green": "#3f6b4a", "pink": "#c87a96", "purple": "#6d4580"}
_MATERIAL_WORDS = {"brass": "#b8903c", "copper": "#a8623a", "gold": "#c9a53f", "golden": "#c9a53f", "bronze": "#8f6a3a", "silver": "#b6b8bd", "steel": "#8a9098", "iron": "#57565f", "tin": "#9a9aa2", "wood": "#7d5230", "wooden": "#7d5230", "oak": "#8a6236", "pine": "#a97a48", "green": "#4a6a48", "red": "#8a3b32", "blue": "#3f5a80", "black": "#2c2a30"}
_EMOTION_TO_EXPR = {"love": "content", "affection": "content", "fun": "joy", "joy": "joy", "surprise": "surprise", "anger": "anger", "sadness": "sad", "fear": "fear", "worry": "sad", "fatigue": "tired", "calm": "neutral"}   # expression.py EMOTIONS; mapping estimated
_VIEW_YAW = {"three_quarter": 28.0, "profile": 72.0, "frontal": 0.0, "back": 150.0, "three_quarter_back": 130.0}     # estimated yaw for each named view
_IDIOM_LIGHT = {"anime": "cel", "manga": "cel", "comic": "cel", "cartoon": "cel", "chibi": "cel", "horror_ink": "cel", "realistic": "soft", "painterly": "painterly", "storybook": "soft"}
_IDIOM_EDGE = {"anime": "cel", "manga": "cel", "comic": "cel", "cartoon": "cel", "chibi": "cel", "horror_ink": "ink", "realistic": "soft", "painterly": "painterly", "storybook": "soft"}
_TIME_LIGHT = {"dawn": ("#ffd8b4", [-0.7, -0.35, 0.5]), "morning": ("#fff0d6", [-0.65, -0.55, 0.55]), "day": ("#ffffff", [-0.5, -0.8, 0.5]), "afternoon": ("#fff0d0", [0.55, -0.6, 0.55]),
               "golden_hour": ("#ffc488", [-0.75, -0.3, 0.55]), "dusk": ("#e8b49a", [0.7, -0.3, 0.55]), "evening": ("#c6b4d8", [0.6, -0.5, 0.5]), "night": ("#9fb0d8", [-0.5, -0.7, 0.45])}   # hue chosen to read as the time of day; values estimated
_MOOD_BG = {"fear": ("#3a4256", "#1f2533"), "sadness": ("#8a98a8", "#566274"), "worry": ("#8e96a2", "#5c6470"), "joy": ("#e8d4a8", "#c49a6c"), "anger": ("#6a3a34", "#3c2424"), "calm": ("#a8b4ac", "#7c8a84"), "love": ("#d8b4a8", "#a87a74"), "fatigue": ("#8a8478", "#5a564e")}   # estimated, from harmony by emotion (DATA/master_color/harmony.json)


def _word_colour(low, table, default):
    for w, c in table.items():
        if re.search(rf"\b{w}\b", low): return c
    return default


def _ramp(hex_col):
    """dark, deep, mid, light ramp from one colour, for hair and metals (estimated value steps)"""
    c = np.array([int(hex_col[i:i + 2], 16) for i in (1, 3, 5)], float)
    def mk(k): return "#%02x%02x%02x" % tuple(int(max(0, min(255, v))) for v in c * k)
    return {"base": hex_col, "dk": mk(0.62), "deep": mk(0.42), "mid": mk(1.18), "lit": mk(1.45)}


def _low_of(b): return _request_low(b)


def _lighting(b, ad, low):
    """(key colour, toward-light direction, treatment) from the brief, falling back to the time of day"""
    time = BR.value(b, "environment.time_of_day") or "day"
    col, d = _TIME_LIGHT.get(time, _TIME_LIGHT["day"])
    key = BR.value(b, "lighting.key"); direction = BR.value(b, "lighting.direction"); treat = _IDIOM_LIGHT.get(ad.get("idiom"), "soft")
    if isinstance(key, (list, tuple)): key = " ".join(map(str, key))
    if "candle" in low or "firelight" in low or key in ("candle", "fire", "torch"): col = "#ffc880"
    if "window" in low: d = [-0.7, -0.35, 0.55]; col = "#f4ecdc" if time == "day" else col
    if isinstance(direction, str):
        d = {"left": [-0.8, -0.3, 0.5], "right": [0.8, -0.3, 0.5], "top": [0, -0.9, 0.4], "above": [0, -0.9, 0.4], "below": [0, 0.8, 0.5], "behind": [0, -0.2, -0.8]}.get(direction.split()[0], d)
    return col, d, treat


def _gesture_line(pts, name="line_of_action"):
    return {"op": "guide", "layer": "gesture", "lines": [[list(map(float, pts[i])), list(map(float, pts[i + 1]))] for i in range(len(pts) - 1)], "label": name}


def line_deviation(pts):
    """max distance of the polyline from its chord, as a share of the chord: 0 = dead straight"""
    p = np.asarray(pts, float); a, b = p[0], p[-1]; d = b - a; L = float(np.hypot(*d)) or 1.0
    return float(max(abs(d[0] * (x[1] - a[1]) - d[1] * (x[0] - a[0])) for x in p) / L / L) if len(p) > 2 else 0.0


def line_points(guide_op):
    """the polyline a gesture guide was drawn with"""
    if not guide_op or not guide_op.get("lines"): return []
    pts = [guide_op["lines"][0][0]] + [l[1] for l in guide_op["lines"]]
    return pts


# =============================================================== recipes
class Recipe:
    """params(b, ad, canvas) -> dict of drawing decisions; candidates(p) -> composition options; compile(stage, p, ctx) -> ops;
    owners: decision -> the stage that owns it (the stage a change returns to); limits(b, p): honest statements for the report."""
    id = ""; owners = {}
    def limits(self, b, p): return []
    def gesture_required(self): return True
    def thumb(self, p): raise NotImplementedError


def _portrait_like_params(b, ad, canvas, low):
    W, H = canvas["w"], canvas["h"]
    st = ad["staging"]; fr = st.get("framing") or {}
    frac = fr.get("head_h_frac", {}).get("value", 0.42); crown = fr.get("crown_y", {}).get("value", 0.1)
    view = BR.value(b, "camera.viewpoint") or "three_quarter"; yaw = _VIEW_YAW.get(view, 28.0)
    if "right" in low and "facing right" in low: yaw = abs(yaw)
    if "facing left" in low: yaw = -abs(yaw)
    hh = min(0.55, frac) * H; cy = crown * H + hh / 2
    cx = W * (0.46 if yaw > 8 else 0.54 if yaw < -8 else 0.5)    # lead room: DATA/camera/shot_types.json lead_room_measurements
    age = BR.value(b, "subjects." + _kind(b)[1] + ".age"); sex = BR.value(b, "subjects." + _kind(b)[1] + ".sex")
    char = "mrs_hale" if age in ("elder", "middle_aged") and sex != "m" else "teo" if sex == "m" or any(w in low for w in ("man", "boy", "fisherman", "king")) and not any(w in low for w in ("woman", "girl", "lady")) else "vesna"
    emo = _f(b, "subjects." + _kind(b)[1] + ".expression"); mood = BR.value(b, "mood"); ev = emo["value"] if emo else None
    expr = {"emotion": _EMOTION_TO_EXPR.get(ev, ev if ev in ("neutral", "content", "joy", "sad", "anger", "fear", "surprise", "tired", "determined", "shy", "smug") else _EMOTION_TO_EXPR.get(mood, "neutral")), "intensity": 0.45}
    if any(w in low for w in ("wistful", "gentle", "quiet", "subtle")): expr["intensity"] = 0.3
    hair_style = "short" if any(w in low for w in ("short hair", "cropped", "short auburn", "short dark", "short brown", "short black")) else "bun" if any(w in low for w in (" bun", "updo", "chignon")) else "long_swept"
    bg_a, bg_b = _MOOD_BG.get(mood, ("#a0a8b0", "#6c7680")); key, ldir, treat = _lighting(b, ad, low)
    hair_col = _word_colour(low, _HAIR_WORDS, "#4c3322")
    r = _ramp(hair_col)
    skin = "#e9c6a6" if "dark skin" not in low else "#8a5a3c"
    # every colour the rough greys replace must come back here, or the grey shows through at the flat stage
    shade = "#d3a88a" if skin == "#e9c6a6" else "#6e4630"; deep = "#b98a6e" if skin == "#e9c6a6" else "#54341f"
    palette = {"skin": skin, "skin_shade": shade, "skin_deep": deep, "hair": r["base"], "hair_dk": r["dk"], "hair_deep": r["deep"], "hair_mid": r["mid"], "hair_lit": r["lit"], "brow": r["deep"],
               "dress": "#4f5a68", "dress_lit": "#6b7584", "dress_deep": "#38414c"}          # a muted garment under the face: estimated, keeps the costume subordinate
    if treat == "painterly": treat = "soft"       # the painterly light treatment mottles skin at this scale; soft keeps the forms
    edge = _IDIOM_EDGE.get(ad.get("idiom"), "soft")
    if edge in ("painterly", "soft"): edge = "clean"      # seen in review: these styles feather the plain bust's fills into pale ghost edges
    return {"name": "sitter", "cx": round(cx, 1), "cy": round(cy, 1), "h": round(hh, 1), "yaw": yaw, "pitch": 2.0, "roll": -4.0 if yaw >= 0 else 4.0, "neck_lean": [0.03, 0.0],
            "character": char, "hair": {"style": hair_style, "volume": 1.0}, "expression": expr, "gaze": [0.2 if yaw > 0 else -0.2, 0.0], "palette": palette,
            "key_colour": key, "light_dir": ldir, "treatment": treat, "edge_style": edge, "bg_top": bg_a, "bg_bottom": bg_b, "mood": mood, "canvas": [W, H],
            "ink_weights": ADR.weights_op(ad, figure_h=hh * 3.4)}


_HEAD_T = {}


def _character(name, palette):
    """the named character system with the job's colours over it. A named character's own palette otherwise beats the op's (portrait.build_head2); inline keeps the choice with the brief.
    neck_len 0.28 head units below the chin is estimated (the head template's own default reads long on a bust)."""
    if not _HEAD_T:
        import json, os
        _HEAD_T.update(json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates", "head.json")))["characters"])
    q = dict(_HEAD_T[name]); q["palette"] = dict(q.get("palette") or {}, **palette); q.setdefault("neck_len", 0.28); q.pop("note", None); return q


def _head_guides(p):
    cx, cy, h = p["cx"], p["cy"], p["h"]; r = math.radians(p["roll"]); nx = math.sin(r); ny = math.cos(r)
    crown = [cx - nx * h * 0.55, cy - ny * h * 0.55]; chin = [cx + nx * h * 0.5, cy + ny * h * 0.5]
    neck = [cx + nx * h * 0.72 + p["neck_lean"][0] * h, cy + ny * h * 0.72]; sternum = [cx + p["neck_lean"][0] * h * 2.2, cy + ny * h * 1.05]
    return [crown, chin, neck, sternum], [[cx - h * 0.85, sternum[1] + math.tan(r) * -h * 0.85], [cx + h * 0.85, sternum[1] + math.tan(r) * h * 0.85]]


class HeadRecipe(Recipe):
    id = "head"
    owners = {"cx": "composition", "cy": "composition", "h": "composition", "yaw": "construction", "pitch": "construction", "roll": "gesture", "neck_lean": "gesture",
              "character": "construction", "hair": "design", "expression": "design", "gaze": "design", "palette": "flat", "key_colour": "lighting", "light_dir": "lighting", "treatment": "lighting", "bg_top": "atmosphere", "bg_bottom": "atmosphere", "edge_style": "polish"}
    head_op = "head"
    def params(self, b, ad, canvas): return _portrait_like_params(b, ad, canvas, _low_of(b))
    def limits(self, b, p):
        low = _low_of(b); out = ["Head recipe: bust only, no hands, arms or background figures."]
        if "beard" in low or "moustache" in low or "mustache" in low: out.append("The head recipe has no facial hair: the brief's beard or moustache is not drawn.")
        if "hat" in low or "hood" in low: out.append("The head recipe has no headwear model.")
        if p.get("character") == "mrs_hale": out.append("The elder character template carries a hair pin as part of its design; it is not requested by the brief.")
        return out
    def candidates(self, p):
        W, H = p["canvas"]; s = 1 if p["yaw"] >= 0 else -1
        return [{"id": "c1", "label": "as staged: head toward the lead-room side", "delta": {}},
                {"id": "c2", "label": "tight crop, head larger, eye line higher", "delta": {"h": round(p["h"] * 1.24, 1), "cy": round(p["cy"] * 0.9, 1)}},
                {"id": "c3", "label": "pulled back, more shoulder and space", "delta": {"h": round(p["h"] * 0.74, 1), "cy": round(p["cy"] * 1.1, 1), "cx": round(W * (0.5 - 0.08 * s), 1)}},
                {"id": "c4", "label": "off-centre to the far third, stronger roll", "delta": {"cx": round(W * (0.5 + 0.17 * s), 1), "roll": p["roll"] * 2.0}}]
    def thumb(self, p):
        W, H = p["canvas"]; hu = p["h"]; cx, cy = p["cx"], p["cy"]; r = p["roll"]
        return [{"op": "palette", "colors": {"th_bg": "#b8b4ac", "th_skin": "#e6e1d6", "th_hair": "#4a4650", "th_body": "#7a7680"}},
                {"op": "layer", "name": "m", "kind": "vector"},
                {"op": "shape", "layer": "m", "id": "bg", "shape": {"type": "rect", "xywh": [0, 0, W, H]}, "fill": "th_bg", "line": None},
                {"op": "shape", "layer": "m", "id": "body", "shape": {"type": "poly", "points": [[cx - hu * 1.15, H + 6], [cx - hu * 1.0, cy + hu * 1.05], [cx - hu * 0.28, cy + hu * 0.72], [cx + hu * 0.28, cy + hu * 0.72], [cx + hu * 1.0, cy + hu * 1.05], [cx + hu * 1.15, H + 6]]}, "fill": "th_body", "line": None},
                {"op": "shape", "layer": "m", "id": "hair", "shape": {"type": "ellipse", "c": [cx, cy - hu * 0.09], "r": [hu * 0.5, hu * 0.56]}, "fill": "th_hair", "line": None},
                {"op": "shape", "layer": "m", "id": "head", "shape": {"type": "ellipse", "c": [cx + hu * 0.04, cy + hu * 0.03], "r": [hu * 0.37, hu * 0.48]}, "fill": "th_skin", "line": None},
                {"op": "shape", "layer": "m", "id": "eye", "shape": {"type": "rect", "xywh": [cx - hu * 0.3, cy - hu * 0.05, hu * 0.66, hu * 0.035]}, "fill": "th_hair", "line": None}]
    def compile(self, stage, p, ctx):
        nm, W, H = p["name"], p["canvas"][0], p["canvas"][1]
        if stage == "composition":
            eye = [p["cx"], p["cy"]]
            return [{"op": "palette", "colors": {"ink": "#1d1520", "bg_base": "#9a9a98", "key_light": p["key_colour"], "bg_top": "#9a9a98", "bg_bottom": "#7c7c7a"}},
                    {"op": "layer", "name": "bg", "kind": "vector"},
                    {"op": "shape", "layer": "bg", "id": "bg_flat", "shape": {"type": "rect", "xywh": [-20, -20, W + 40, H + 40]}, "fill": "bg_base", "line": None, "label": "bg_flat"},
                    {"op": "plan", "values": {"light": 0.8, "half": 0.5, "dark": 0.22}, "focal": eye, "notes": f"focal on the eyes; chosen framing {ctx.get('chosen', 'c1')}"},
                    {"op": "comp_plan", "staging": {"chosen": ctx.get("chosen", "c1"), "shot": "head_bust"}, "horizon": round(min(0.99, p["cy"] / H), 3), "eye": [round(p["cx"] / W, 3), round(p["cy"] / H, 3)]}]
        if stage == "gesture":
            pts, shoulders = _head_guides(p)
            return [{"op": "layer", "name": "gesture", "kind": "guide"}, _gesture_line(pts), {"op": "guide", "layer": "gesture", "lines": [shoulders], "label": "shoulder_line"}]
        if stage == "construction":
            view = "3q" if 10 < abs(p["yaw"]) < 60 else "profile" if abs(p["yaw"]) >= 60 else "front"
            return [{"op": "construct_head", "name": nm, "at": [p["cx"], p["cy"]], "h": p["h"], "view": view, "turn": p["yaw"], "tilt": p["pitch"], "roll": p["roll"], "style": ctx.get("style", "realistic"), "type": "elder" if p["character"] == "mrs_hale" else "hero" if p["character"] == "teo" else "heroine", "label": "construct_head"}]
        rough_palette = {"skin": "#d8d8d8", "skin_shade": "#b8b8b8", "hair": "#6a6a6a", "hair_dk": "#505050", "hair_deep": "#404040", "hair_mid": "#808080", "hair_lit": "#9a9a9a", "dress": "#8a8a8a", "dress_lit": "#a4a4a4", "dress_deep": "#666666"}
        if stage == "rough":
            rp = dict(p, expression={"emotion": "neutral", "intensity": 0.2}, gaze=[0.0, 0.0])    # the rough is deliberately plain: design refinement adds the brief's hair and expression
            ops = [dict(self._head(rp, rough_palette, {"style": "long_swept", "volume": 1.0}), label="drawing")]
            ops += [{"op": "layer", "name": L, "draft": True} for L in ("hair_back", "body", "head", "features", "hair_front")]
            return ops
        if stage == "design":
            return [{"op": "update", "target": "drawing", "set": {"hair": p["hair"], "expression": p["expression"], "gaze": p["gaze"]}}]
        if stage == "cleanup":
            return [{"op": "layer", "name": L, "draft": False, "export": True} for L in ("hair_back", "body", "head", "features", "hair_front")] + [dict(p["ink_weights"], label="line_weights")]
        if stage == "flat":
            return [{"op": "update", "target": "drawing", "set": {"palette": p["palette"], "character": _character(p["character"], p["palette"])}}, {"op": "palette", "colors": {"bg_base": p["bg_top"]}}]
        if stage == "lighting":
            return [{"op": "light_guide", "id": "key", "as": "key", "dir": p["light_dir"], "color": "key_light", "label": "key_light"},
                    {"op": "light_pass", "id": "lp", "root": nm, "treatment": p["treatment"], "label": "light_pass"}]
        if stage == "atmosphere":
            return [{"op": "palette", "colors": {"bg_top": p["bg_top"], "bg_bottom": p["bg_bottom"]}},
                    {"op": "gradient_fill", "id": "bg_grad", "layer": "bg", "region": {"poly": [[-20, -20], [W + 20, -20], [W + 20, H + 20], [-20, H + 20]]}, "gradient": {"type": "linear", "angle": 90, "stops": [[0, "bg_top"], [1, "bg_bottom"]]}, "label": "bg_gradient"},
                    {"op": "layer", "name": "fx", "kind": "vector"}, {"op": "vignette", "layer": "fx", "center": [p["cx"], p["cy"]], "r": round(max(W, H) * 0.75, 1), "strength": 0.28, "steps": 4, "color": "ink", "label": "vignette"}]
        if stage == "polish":
            return [{"op": "edge_pass", "id": "ep", "root": nm, "style": p["edge_style"], "focal": [p["cx"], p["cy"] - p["h"] * 0.05], "focal_r": round(p["h"] * 0.5, 1), "label": "edge_pass"}]
        return []
    def _head(self, p, palette, hair):
        return {"op": "head", "name": p["name"], "at": [p["cx"], p["cy"]], "h": p["h"], "yaw": p["yaw"], "pitch": p["pitch"], "roll": p["roll"], "character": _character(p["character"], palette),
                "expression": p["expression"], "gaze": p["gaze"], "hair": hair, "palette": palette, "neck_lean": p["neck_lean"]}


class ChibiHeadRecipe(HeadRecipe):
    id = "chibi_head"
    def params(self, b, ad, canvas):
        p = super().params(b, ad, canvas); p["h"] = round(p["h"] * 1.15, 1); return p
    def compile(self, stage, p, ctx):
        return super().compile(stage, p, dict(ctx, style="chibi"))
    def limits(self, b, p): return ["Chibi recipe: the head op has no chibi proportion system; only the construction guides and the head scale are chibi."] + super().limits(b, p)


class PortraitRecipe(HeadRecipe):
    id = "portrait"; head_op = "portrait"
    owners = dict(HeadRecipe.owners, garment="design")
    def _head(self, p, palette, hair):
        return {"op": "portrait", "name": p["name"], "at": [p["cx"], p["cy"]], "h": p["h"], "yaw": p["yaw"], "pitch": p["pitch"], "roll": p["roll"], "palette": palette, "expression": {"smile": 0.2, "brow": 0.0}, "neck_lean": p["neck_lean"], "hair": {"part": 20, "volume": hair.get("volume", 1.0)}}
    def compile(self, stage, p, ctx):
        if stage == "design": return [{"op": "update", "target": "drawing", "set": {"look_at_viewer": 0.55, "hair": {"part": 20, "volume": p["hair"].get("volume", 1.0)}}}]
        return super().compile(stage, p, ctx)
    def limits(self, b, p): return ["Portrait recipe: head and shoulders; a dress and long hair are built in, so short hair or other costumes are not available."]


class PropScene(Recipe):
    id = "prop_scene"
    owners = {"yaw": "composition", "cam_height": "composition", "fov": "composition", "distance": "composition", "room": "construction", "has_table": "construction",
              "prop_type": "construction", "colors": "flat", "wear": "design", "key_colour": "lighting", "key_pos": "lighting", "treatment": "lighting", "glow": "atmosphere", "edge_style": "polish"}
    def gesture_required(self): return False
    def params(self, b, ad, canvas):
        low = _low_of(b); W, H = canvas["w"], canvas["h"]
        prop = next((q for q in _PROP_TYPES if re.search(rf"\b{q}\b", low)), "lantern")
        indoors = not any(w in low for w in ("outdoors", "outside", "street", "field", "garden", "forest"))
        has_table = any(w in low for w in ("table", "desk", "bench", "counter")) and prop not in ("table",)
        main = _word_colour(low, _MATERIAL_WORDS, "#7a6a50")
        key, ldir, treat = _lighting(b, ad, low)
        mood = BR.value(b, "mood")
        return {"name": "subject_prop", "prop_type": prop, "room": bool(indoors), "has_table": has_table, "wear": 0.3, "yaw": 3.0, "cam_height": 0.98 if has_table else 0.9, "fov": 38.0, "distance": 1.75 if has_table else 3.6, "pitch": 0.0,
                "colors": {"main": main, "wood": "#7a5230" if "dark" not in low else "#4a3020", "plaster": "#9a8f7c" if "dark" not in low else "#4e4840"},
                "key_colour": key, "key_pos": None, "light_dir": ldir, "treatment": treat, "edge_style": _IDIOM_EDGE.get(ad.get("idiom"), "soft"), "glow": prop == "lantern" or "candle" in low or "lamp" in low, "mood": mood, "canvas": [W, H],
                "ink_weights": ADR.weights_op(ad, figure_h=H * 0.5)}
    def limits(self, b, p):
        out = ["Prop recipe: built from the prop3d template; the object's shape is the template's, not a designed one-off."]
        if p["prop_type"] not in ("lantern", "chair", "stool", "table", "chest", "cabinet", "bookshelf", "mug", "vase", "hammer", "sword", "axe", "cart", "car"): out.append("No template for this object; a generic solid was drawn.")
        return out
    def candidates(self, p):
        return [{"id": "c1", "label": "eye level, slight turn, close", "delta": {}},
                {"id": "c2", "label": "low camera, subject looms", "delta": {"cam_height": round(p["cam_height"] * 0.84, 3), "pitch": 3.0, "distance": round(p["distance"] * 0.82, 3)}},
                {"id": "c3", "label": "high three-quarter, turned", "delta": {"cam_height": round(p["cam_height"] * 1.35, 3), "pitch": -9.0, "yaw": -14.0, "distance": round(p["distance"] * 1.2, 3)}},
                {"id": "c4", "label": "wide: more room, subject smaller", "delta": {"distance": round(p["distance"] * 1.7, 3), "fov": 50.0}}]
    def _cam(self, p): return {"op": "camera3d", "name": "cam", "eye": [0.0, p["cam_height"], 1.1 - p["distance"]], "height": p["cam_height"], "yaw": p["yaw"], "pitch": p["pitch"], "fov": p["fov"], "horizon_frac": 0.5, "label": "camera"}   # 1.1 = the table's z, so `distance` frames the subject
    def _construction(self, p, grey=False, lod=1):
        ops = []; col = (lambda c: "#a0a0a0" if grey else c)
        c = p["colors"]
        if p["room"]:
            ops.append({"op": "room3d", "camera": "cam", "name": "room", "w": 4.0, "d": 4.2, "h": 2.5, "at": [0, 0, 0], "wear": p["wear"], "colors": {"plaster": col(c["plaster"]), "wood": col(c["wood"])}, "label": "room"})
        if p["has_table"]:
            ops.append({"op": "prop3d", "camera": "cam", "name": "table_under", "type": "table", "at": [0, 0, 1.1], "wear": p["wear"], "colors": {"wood": col(c["wood"])}, "label": "table_under"})
        subj = {"op": "prop3d", "camera": "cam", "name": p["name"], "type": p["prop_type"], "wear": p["wear"], "lod": lod, "colors": {"iron": col(c["main"]), "brass": col(c["main"]), "wood": col(c["main"]), "steel": col(c["main"])}, "label": "subject"}
        if p["has_table"]: subj.update(on="table_under.top", at_on=[0.0, 0.0])
        else: subj["at"] = [0, 0, 1.3]
        ops.append(subj)
        return ops
    def thumb(self, p): return [{"op": "palette", "colors": {"plaster": "#b0a898", "wood": "#7a6a50", "iron": "#4a4650"}}, self._cam(p)] + self._construction(p, lod=2)
    def compile(self, stage, p, ctx):
        W, H = p["canvas"]
        if stage == "composition":
            return [{"op": "palette", "colors": {"ink": "#1d1520", "key_light": p["key_colour"], "glow_warm": "#ffd080", "bg_base": "#2a2a30"}},
                    {"op": "layer", "name": "bg", "kind": "vector"}, {"op": "shape", "layer": "bg", "id": "bg_flat", "shape": {"type": "rect", "xywh": [-20, -20, W + 40, H + 40]}, "fill": "bg_base", "line": None, "label": "bg_flat"},
                    self._cam(p), {"op": "plan", "values": {"light": 0.8, "half": 0.45, "dark": 0.18}, "focal": ctx["focal"], "notes": f"chosen {ctx.get('chosen', 'c1')}"},
                    {"op": "comp_plan", "staging": {"chosen": ctx.get("chosen", "c1")}, "horizon": 0.5, "eye": [round(ctx["focal"][0] / W, 3), round(ctx["focal"][1] / H, 3)]}]
        if stage == "gesture":
            cx = ctx["focal"][0]; pts = [[cx + 4, 0.18 * H], [cx, 0.5 * H], [cx - 4, 0.86 * H]]
            return [{"op": "layer", "name": "gesture", "kind": "guide"}, _gesture_line(pts, "design_axis")]
        if stage == "construction": return [{"op": "persp_guides", "camera": "cam", "layer": "persp_guides", "horizon": True, "vp_lines": 10, "label": "persp_guides"}] + self._construction(p, grey=True, lod=2)
        if stage == "rough": return [{"op": "layer", "name": "scene3d", "draft": True}]
        if stage == "design": return [{"op": "update", "target": "subject", "set": {"lod": 1, "wear": max(0.0, p["wear"] - 0.1)}}]
        if stage == "cleanup": return [{"op": "layer", "name": "scene3d", "draft": False, "export": True}, {"op": "update", "target": "subject", "set": {"lod": 0}}, dict(p["ink_weights"], label="line_weights")]
        if stage == "flat":
            c = p["colors"]; ops = [{"op": "update", "target": "subject", "set": {"colors": {"iron": c["main"], "brass": c["main"], "wood": c["main"], "steel": c["main"], "glass": "#f4d890" if p["glow"] else "#b8c4c8"}}}]
            if p["has_table"]: ops.append({"op": "update", "target": "table_under", "set": {"colors": {"wood": c["wood"]}}})
            if p["room"]: ops.append({"op": "update", "target": "room", "set": {"colors": {"plaster": c["plaster"], "wood": c["wood"]}}})
            return ops
        if stage == "lighting":
            f = ctx["focal"]; pos = p.get("key_pos") or [f[0], f[1], 0.5]
            return [{"op": "light_guide", "id": "key", "as": "practical" if p["glow"] else "key", "type": "point" if p["glow"] else "directional", **({"pos": pos} if p["glow"] else {"dir": p["light_dir"]}), "color": "key_light", "label": "key_light"},
                    {"op": "light_pass", "id": "lp", "layers": ["scene3d"], "treatment": p["treatment"], "label": "light_pass"}]
        if stage == "atmosphere":
            ops = [{"op": "layer", "name": "fx", "kind": "vector"}, {"op": "vignette", "layer": "fx", "center": ctx["focal"], "r": round(max(W, H) * 0.7, 1), "strength": 0.34, "steps": 4, "color": "ink", "label": "vignette"}]
            if p["glow"]: ops.insert(1, {"op": "glow", "layer": "fx", "id": "lamp_glow", "at": ctx["focal"], "r": round(min(W, H) * 0.3, 1), "color": "glow_warm", "rings": 14, "opacity": 0.09, "label": "lamp_glow"})
            return ops
        if stage == "polish": return [{"op": "edge_pass", "id": "ep", "layers": ["scene3d"], "style": p["edge_style"], "focal": ctx["focal"], "focal_r": round(min(W, H) * 0.25, 1), "label": "edge_pass"}]
        return []


class Landscape(Recipe):
    id = "landscape"
    owners = {"yaw": "composition", "horizon_frac": "composition", "hills": "construction", "tower": "construction", "time": "lighting", "season": "lighting", "fog": "atmosphere", "edge_style": "polish"}
    def gesture_required(self): return False
    def params(self, b, ad, canvas):
        low = _low_of(b); W, H = canvas["w"], canvas["h"]; time = BR.value(b, "environment.time_of_day") or "morning"
        tod = {"golden_hour": "evening", "dusk": "evening", "dawn": "morning", "night": "evening", "afternoon": "day"}.get(time, time)
        return {"canvas": [W, H], "time": tod if tod in ("morning", "day", "evening") else "morning", "season": BR.value(b, "environment.season") or "summer", "yaw": 4.0, "horizon_frac": 0.5, "eye": [0, 2.2, -14], "fov": 55.0,
                "tower": any(w in low for w in ("tower", "castle", "keep", "lighthouse", "ruin")), "fog": any(w in low for w in ("fog", "mist", "haze")) or BR.value(b, "environment.weather") == "fog",
                "hills": [{"at": [-22, 60], "h": 8, "r": [28, 70]}, {"at": [26, 80], "h": 13, "r": [40, 80]}, {"at": [2, 34], "h": 3.5, "r": [14, 20]}], "edge_style": _IDIOM_EDGE.get(ad.get("idiom"), "painterly"), "ink_weights": ADR.weights_op(ad, figure_h=H * 0.3)}
    def limits(self, b, p): return ["Landscape recipe: terrain ops only; no figures or foreground story beats beyond the placed structure."]
    def candidates(self, p):
        return [{"id": "c1", "label": "low horizon, big sky", "delta": {"horizon_frac": 0.62}},
                {"id": "c2", "label": "high horizon, land dominates", "delta": {"horizon_frac": 0.34, "yaw": -8.0}},
                {"id": "c3", "label": "turned toward the far hill", "delta": {"yaw": 22.0, "horizon_frac": 0.5}}]
    def _cam(self, p): return {"op": "camera3d", "name": "cam", "eye": p["eye"], "yaw": p["yaw"], "fov": p["fov"], "horizon_frac": p["horizon_frac"], "horizon_locked": True, "label": "camera"}
    def thumb(self, p): return [{"op": "palette", "colors": {"ink": "#222"}}, self._cam(p), {"op": "land_env", "camera": "cam", "time": p["time"], "season": p["season"]}, {"op": "sky3d", "camera": "cam"}, self._terrain(p)]
    def _terrain(self, p): return {"op": "terrain3d", "camera": "cam", "name": "land", "seed": 11, "base": 0, "eye_clear": 2.0, "hills": p["hills"], "noise": [{"amp": 0.6, "wl": 14}], "tuft_spacing": 60, "label": "terrain"}
    def compile(self, stage, p, ctx):
        W, H = p["canvas"]
        if stage == "composition": return [{"op": "palette", "colors": {"ink": "#1d1520"}}, self._cam(p), {"op": "land_env", "camera": "cam", "time": p["time"], "season": p["season"], "label": "land_env"}, {"op": "plan", "values": {"light": 0.75, "half": 0.5, "dark": 0.25}, "focal": ctx["focal"], "notes": "landscape focal"}]
        if stage == "gesture":
            y = p["horizon_frac"] * H; return [{"op": "layer", "name": "gesture", "kind": "guide"}, _gesture_line([[0, y + 30], [W * 0.5, y], [W, y + 30]], "land_rhythm")]
        if stage == "construction": return [{"op": "sky3d", "camera": "cam", "label": "sky"}, self._terrain(p)] + ([{"op": "building3d", "camera": "cam", "name": "tower", "w": 3.6, "d": 3.6, "h": 14, "at": [3.2, 0, 34], "label": "tower"}] if p["tower"] else [])
        if stage == "design": return [{"op": "rock3d", "camera": "cam", "name": "rock_a", "at": [-6, 8], "size": [2.4, 1.2, 2], "seed": 3, "moss": 0.5, "label": "rock_a"}]
        if stage == "cleanup": return [dict(p["ink_weights"], label="line_weights")]
        if stage == "atmosphere" and p["fog"]: return [{"op": "layer", "name": "fx", "kind": "vector"}, {"op": "fog", "layer": "fx", "region": {"shape": {"type": "rect", "xywh": [0, H * p["horizon_frac"] - 40, W, H * 0.3]}}, "levels": 3, "density": 0.55, "scale": 6, "color": "ink", "opacity": 0.2, "label": "fog"}]
        if stage == "polish": return [{"op": "vignette", "layer": "fx", "center": ctx["focal"], "r": round(max(W, H) * 0.75, 1), "strength": 0.22, "steps": 4, "color": "ink", "label": "vignette"}] if p["fog"] else [{"op": "layer", "name": "fx", "kind": "vector"}, {"op": "vignette", "layer": "fx", "center": ctx["focal"], "r": round(max(W, H) * 0.75, 1), "strength": 0.22, "steps": 4, "color": "ink", "label": "vignette"}]
        return []


RECIPES = {r.id: r for r in (HeadRecipe(), ChibiHeadRecipe(), PortraitRecipe(), PropScene(), Landscape())}


def focal_of(recipe_id, p):
    """where the picture's focal point is expected to land, in drawing units (recipe geometry, not a measurement)"""
    W, H = p["canvas"]
    if recipe_id in ("head", "chibi_head", "portrait"): return [p["cx"], p["cy"]]
    if recipe_id == "prop_scene": return [round(W * 0.5, 1), round(H * 0.5, 1)]    # before the subject exists; once built, controller._ctx reads its real position
    return [round(W * 0.56, 1), round(H * p["horizon_frac"] - H * 0.06, 1)]


# =============================================================== deterministic stage gates
def P(code, where, detail, fix, severity="FAIL", cls=None): return {"code": code, "where": where, "detail": detail, "fix": fix, "severity": severity, "cls": cls}


def _layer(st, name): return next((L for L in st.layers if L.name == name), None)


def gate(stage, doc, st, job, check_fn):
    """deterministic checks for a stage. check_fn(construction=bool) -> the document's check.run problems. These are necessary, never sufficient."""
    probs = []; rid = job["recipe"]["recipe"]; p = job["params"]; W, H = p["canvas"]; chain = doc.chain(); label_ops = {r["op"].get("label"): r["op"] for r in chain if r["op"].get("label")}
    if stage == "composition":
        if not getattr(st, "plan", None) or not (st.plan or {}).get("focal"): probs.append(P("PLAN_MISSING", "composition", "no value plan with a focal point was recorded", "the composition stage must run its plan op", cls="construction"))
        else:
            f = st.plan["focal"]
            if not (0 <= f[0] <= W and 0 <= f[1] <= H): probs.append(P("FOCAL_OUTSIDE", "composition", f"focal point {f} is off the canvas {W}x{H}", "return to composition and pick a framing that keeps the subject in", cls="construction"))
        comp = job.get("composition") or {}
        if len(comp.get("options") or []) < 3: probs.append(P("COMPOSITION_FEW", "composition", f"only {len(comp.get('options') or [])} thumbnails were compared; the loop asks for several materially different ones", "regenerate options", severity="WARN", cls="construction"))
    elif stage == "gesture":
        g = label_ops.get("line_of_action") or label_ops.get("design_axis") or label_ops.get("land_rhythm")
        if not g: probs.append(P("GESTURE_MISSING", "gesture", "no line of action or design axis was drawn", "run the gesture stage ops", cls="construction"))
        elif RECIPES[rid].gesture_required():
            dev = line_deviation(line_points(g))
            job.setdefault("measures", {})["gesture_deviation"] = round(dev, 4)
            if dev < 0.02: probs.append(P("GESTURE_STRAIGHT", "gesture", f"the line of action deviates only {dev:.3f} of its length from a straight chord: a stiff pose (threshold 0.02 estimated)", "add roll or neck lean: return to gesture with changes {\"roll\": ..} or {\"neck_lean\": [..]}", cls="construction"))
    elif stage == "construction":
        probs += [dict(q, cls="construction") for q in check_fn(True) if q["severity"] == "FAIL" and _CONSTRUCTION_RE.match(q.get("code", ""))]
        if rid in ("head", "chibi_head", "portrait"):
            cx, cy, h = p["cx"], p["cy"], p["h"]
            if cy - h * 0.55 < 0 or cy + h * 0.55 > H or cx - h * 0.45 < 0 or cx + h * 0.45 > W:
                probs.append(P("HEAD_OUT_OF_FRAME", "construction", f"the head (at {cx:.0f},{cy:.0f}, h {h:.0f}) leaves the {W:.0f}x{H:.0f} frame", "return to composition with a smaller h or a centred cx, cy", cls="construction"))
    elif stage == "rough":
        if rid in ("head", "chibi_head", "portrait"):
            body = _layer(st, "body"); bottoms = [it["geom"].bounds[3] for it in (body.items if body else []) if it.get("geom") is not None and not it["geom"].is_empty]
            if bottoms and max(bottoms) < H - 2: probs.append(P("BUST_SHORT", "rough", f"the bust ends at y {max(bottoms):.0f}, above the bottom of the {H:.0f} frame: its cut edge shows", "return to composition with a larger h or a lower cy so the bust runs off the frame", cls="construction"))
        drafts = [L for L in st.layers if getattr(L, "draft", False)]
        if not drafts: probs.append(P("ROUGH_NOT_DRAFT", "rough", "the rough drawing is not on a draft layer, so it would export", "mark the rough layers draft", cls="construction"))
        for L in drafts:
            if L.export: probs.append(P("ROUGH_EXPORTS", L.name, "a draft layer is marked for export", "draft layers must not export", cls="construction"))
    elif stage == "design":
        fp0 = (job.get("fingerprints") or {}).get("construction")
        fp1 = construction_fingerprint(st)
        if fp0 and fp0 != fp1: probs.append(P("DESIGN_TOUCHED_CONSTRUCTION", "design", "the construction guides changed during design refinement", "design refinement must not change construction; return to construction instead", cls="construction"))
    elif stage == "cleanup":
        probs += [dict(q, cls=classify(q.get("code"))) for q in check_fn(False) if q["severity"] == "FAIL" and not q.get("code", "").startswith("VALUE_")]    # still grey at this stage: value is judged from the flat stage on
        for L in st.layers:
            if getattr(L, "draft", False) and L.items and not L.name.startswith(("construct", "gesture", "comp_", "persp", "light_guides")): probs.append(P("CLEANUP_ROUGH_LEFT", L.name, "a rough draft layer still holds drawing at cleanup", "cleanup must turn rough layers into export layers or remove them", cls="construction"))
    elif stage == "flat":
        probs += [dict(q, cls=classify(q.get("code"))) for q in check_fn(False) if q["severity"] == "FAIL"]
    elif stage == "lighting":
        probs += [dict(q, cls=classify(q.get("code"))) for q in check_fn(False) if q["severity"] == "FAIL"]
        if not any((r["op"].get("op") in ("light_pass", "light_guide")) for r in chain): probs.append(P("LIGHT_MISSING", "lighting", "no light guide or light pass in the document", "run the lighting stage ops", cls="finish"))
    elif stage in ("atmosphere", "polish"):
        probs += [dict(q, cls=classify(q.get("code"))) for q in check_fn(False) if q["severity"] == "FAIL"]
    return probs


def construction_fingerprint(st):
    """a hash of the construction and gesture guide geometry only; design work must leave it alone"""
    import hashlib, json
    rows = []
    for L in st.layers:
        if L.kind == "guide" and (L.name.startswith("construct_") or L.name == "gesture"):
            for it in L.items: rows.append((L.name, it.get("id"), json.dumps({k: v for k, v in (it.get("spec") or {}).items()}, sort_keys=True, default=str)))
    return hashlib.sha1(json.dumps(sorted(rows), default=str).encode()).hexdigest()[:16]
