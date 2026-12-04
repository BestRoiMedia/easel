#!/usr/bin/env python3
"""easel explore: composition exploration and alternative search (SPEC sections 4 and 36, Phase 26).

From one brief it stages several materially different thumbnails, each a branch of explicit ops in a small sidecar document, measures them,
puts them on equal-scale sheets for the calling AI to look at, and only after a recorded look promotes the chosen one into the drawing.

  python3 explore.py run BRIEF.json --doc DRAWING.easel [--direction AD.json] [--n 6] [--out DIR] [--loosen camera.shot,camera.angle]
  python3 explore.py study DOC --base C --knob subject_x --values 0.3,0.5,0.7     one-variable study (nothing else may change)
  python3 explore.py branch DOC --base C --domain framing|pose|expression|lighting|palette|design --value V
  python3 explore.py sheet DOC [--ids c1,c2]                                       equal-scale sheet; `looked` records that you read it
  python3 explore.py looked DOC --sheet PNG --saw "what you actually saw" [--ids ...]
  python3 explore.py select DOC CID --rationale "..."                              needs a recorded look; promotes onto branch composition/CID
  python3 explore.py reconsider DOC CID --rationale "..."                          re-adopt a rejected alternative, unchanged
  python3 explore.py rollback DOC | list DOC | show DOC CID

Every mark in a thumbnail is a `shape` op or a `figure` + `thumb_figure` op. The staging is data (knobs); explore compiles it to ops and never paints.
Numbers rank candidates against stated criteria and find defects. They do not judge beauty: a person or the calling model must look at the sheet.
Sources: _research/How-to-draw-books/DATA/camera/shot_types.json (framing bands, lead room), camera/rules.json, layout/layout_rules.json, composition/rules.json,
speed/rules.json, ink_fx_horror/composition.json, manga_big/composition.json. A number without a source is marked estimated."""
import copy, hashlib, json, math, os, shutil, sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
import numpy as np                     # noqa: E402
from PIL import Image, ImageDraw       # noqa: E402
from scipy import ndimage as ndi       # noqa: E402
from shapely.geometry import box as sbox  # noqa: E402
from shapely.ops import unary_union    # noqa: E402
from skimage import color as skc       # noqa: E402
from core import BadOp, Doc, pen       # noqa: E402
import brief as BR, artdirection as ADR, figure as FG, render as R, look as LK, speed as SP, composition as CP   # noqa: E402

SCHEMA = 1
THUMB_LONG = 320          # thumbnail long side, px. brief.output_spec gives 240; 320 keeps a head legible on the sheet
READ_PX = 96              # the squint read (matches look.py's default game-size view)

# ---- framing bands: head_h = head height / frame height, eye = eye line y, body_h = body height / frame height, feet = feet y
# measured: DATA/camera/shot_types.json canonical_framing_for_shot_spec (body_h ES is a 3-head monster: 0.15-0.35 for a tall figure, estimated)
SHOTS = {"ES": {"body_h": 0.25, "feet": 0.83}, "LS": {"body_h": 0.68, "feet": 0.88}, "WS": {"body_h": 0.78, "feet": 0.93},
         "MS": {"head_h": 0.24, "eye": 0.30},    # estimated head_h: the frame ends hip to mid thigh on a 7-head figure; the book's crown 0.08 belongs to a monster
         "MCU": {"head_h": 0.46, "eye": 0.32}, "CU": {"head_h": 0.65, "eye": 0.33}, "ECU": {"head_h": 1.0, "eye": 0.40}}
ORDER = ["ES", "LS", "WS", "MS", "MCU", "CU", "ECU"]     # DATA/camera/shot_types.json shot_type_scale_order
HORIZON = {"eye_level": 0.591, "low": 0.822, "high": 0.171, "birds_eye": 0.08, "canted": 0.591}    # DATA/layout/layout_rules.json horizon_fractions; birds_eye estimated
PITCH = {"eye_level": 0.0, "low": -18.0, "high": 24.0, "birds_eye": 45.0, "canted": 0.0}             # estimated; rig pitch + = camera above
YAW = {"frontal": 0.0, "three_quarter": 32.0, "profile": 78.0, "three_quarter_back": 140.0, "back": 170.0}   # estimated (rig yaw + turns the front toward image right)
CANT_ROLL = 9.0           # DATA/ink_fx_horror/composition.json tilt, tilted panels: median 4.65-7.4, p90 11.7-24.7
LEAD_MIN = 1.5            # DATA/camera/rules.json LEAD_ROOM (between the two measured groups)
DEAD_ZONE = 0.10          # DATA/camera/rules.json DEAD_ZONE
EYE_BAND = (0.27, 0.40)   # DATA/camera/rules.json EYE_LINE_THIRD
EQUAL_AIR = 0.08          # DATA/camera/rules.json CENTRED_AIR (estimated by that file)
HORIZON_CENTRE = 0.03     # DATA/layout/layout_rules.json HL_NOT_CENTRE
TANGENT_EPS = 0.007       # estimated: a kiss is closer than 0.7% of the frame diagonal (TANGENT_GROWTH states the rule, no number)
EDGE_EPS = 0.012          # estimated: an outline this close to a frame edge reads as resting on it
SLIVER = 0.12             # estimated: under this visible share a shape at the frame edge reads as a mistake
JOINT_BAND = 0.14         # estimated: a frame edge within 14% of a bone's end cuts at the joint. The books give crop names, not this number
MERGE_DL = 11.0           # estimated: L* step across a shared edge below which two overlapping shapes merge; look.py 3-value bands are 33 apart
SALIENCE_RIVAL = 0.9      # estimated
# near-identical test, calibrated on planted pairs in tests/test_explore.py
SAME_RMS = 0.06; SAME_IOU = 0.92; MATERIAL_RMS = 0.08; MATERIAL_IOU = 0.55; MATERIAL_FOCAL = 0.18   # rms is measured after the best overall slide: moving a picture sideways is not recomposing it
MOOD_ANGLE = {"fear": {"low", "high", "canted"}, "anger": {"low", "canted"}, "sadness": {"high", "eye_level"}, "affection": {"eye_level"}, "calm": {"eye_level"}, "joy": {"eye_level", "low"}}   # estimated from DATA/camera/shot_types.json angles conveys

CRITERIA = ("framing", "focal_hierarchy", "silhouette", "value_structure", "negative_space", "overlap_clarity", "crops", "narrative", "depth")
GOAL_WEIGHTS = {"readability": {"silhouette": 1.4, "focal_hierarchy": 1.2, "overlap_clarity": 1.2}, "mood": {"narrative": 1.4, "value_structure": 1.2, "depth": 1.1},
                "detail": {"crops": 1.1}, "likeness": {"focal_hierarchy": 1.2, "framing": 1.1}, "motion": {"silhouette": 1.2, "narrative": 1.1}}      # estimated

VALUE_PLANS = {   # value family (L*) per role. Plans follow DATA/speed/rules.json: choose light on dark or dark on light by mood, big simple masses
    "dark_on_light": {"sky": 88, "glow": 94, "far": 62, "ground": 72, "wall": 60, "subj": 24, "shade": 16, "near": 34, "fg": 18, "bars": 18},
    "light_on_dark": {"sky": 18, "glow": 34, "far": 26, "ground": 22, "wall": 14, "subj": 84, "shade": 62, "near": 12, "fg": 8, "bars": 8},
    "mid_on_dark": {"sky": 20, "glow": 62, "far": 30, "ground": 26, "wall": 16, "subj": 58, "shade": 36, "near": 14, "fg": 9, "bars": 8},
    "dark_on_mid": {"sky": 58, "glow": 82, "far": 40, "ground": 46, "wall": 44, "subj": 18, "shade": 12, "near": 30, "fg": 14, "bars": 14},
    "backlit": {"sky": 80, "glow": 96, "far": 52, "ground": 40, "wall": 44, "subj": 13, "shade": 10, "near": 22, "fg": 10, "bars": 10},
}

COLOUR_WORDS = {"magenta": "#8e2a6b", "navy": "#1f2a52", "emerald": "#1e8f62", "gold": "#c79a35", "indigo": "#3a3488", "red": "#b23a2e", "teal": "#1f8a8a", "slate": "#5b6b7c", "bone": "#e8e0cf", "orange": "#e0762a", "blue": "#3f6db0", "violet": "#5b3a7c", "amber": "#d99a2b", "white": "#e9e4d8"}   # estimated working table: colour names in briefs to a hue


def _dark_hex(hexv, L):
    """the same hue at another L* (thumbnail tones)"""
    lab = skc.rgb2lab(np.asarray(pen._hex(hexv), float).reshape(1, 1, 3))[0, 0]; ch = float(np.hypot(lab[1], lab[2]))
    k = min(1.0, (34.0 if L < 30 or L > 80 else 48.0) / max(ch, 1e-3))
    rgb = np.clip(skc.lab2rgb(np.array([[[float(L), lab[1] * k, lab[2] * k]]])), 0, 1)[0, 0]
    return "#%02x%02x%02x" % tuple(int(round(float(c) * 255)) for c in rgb)


def _word_colour(words, fallback):
    for w in words:
        for k, v in COLOUR_WORDS.items():
            if k in str(w).lower(): return v
    return fallback


# ===================================================================== reading the brief
def _v(b, path, default=None): return BR.value(b, path, default)


def _bound(b, path):
    f = BR.get(b, path)
    return isinstance(f, dict) and f.get("binding") == "required"


def _has(text, *words): return any(w in (text or "").lower() for w in words)


def read_scene(b, ad):
    """the brief as things that must be in the picture, things that may vary and things that are bound"""
    text = " ".join(str(x) for x in (_v(b, "environment.place", ""), _v(b, "camera.framing", ""), b.get("request", "")))
    kit = "window" if _has(text, "window") and _has(text, "ghost", "arch", "pane") else "rooftop" if _has(text, "rooftop", "roof ", "skyline", "city") else "ground"
    cc = BR.central(b); subjects = []; mandatory = []
    reqs_text = " ".join(r["text"] for r in b["requirements"])
    for s in b["subjects"]:
        sid = s["id"]; kind = _v(b, f"subjects.{sid}.kind", "character")
        fs = " ".join([str(_v(b, f"subjects.{sid}.description", ""))] + [str(x) for x in _v(b, f"subjects.{sid}.identifying_features", []) or []] + [str(x) for x in _v(b, f"subjects.{sid}.costume", []) or []] + [reqs_text if sid == (cc or {}).get("id") else ""])
        hair = "ponytail" if _has(fs, "ponytail") else "long" if _has(fs, "long dark", "long hair") or _has(fs, "hair") and _has(fs, "long") else "short" if _has(fs, "hair", "fringe") else "none"
        hair_colour = _word_colour([x for x in (_v(b, f"subjects.{sid}.identifying_features", []) or []) if "hair" in str(x) or "ponytail" in str(x)], "#6a5a70")
        ent = {"id": sid, "kind": kind, "name": _v(b, f"subjects.{sid}.name", sid), "central": bool(cc and sid == cc["id"]), "focal": list(_v(b, f"subjects.{sid}.focal", []) or []),
               "action": _v(b, f"subjects.{sid}.action", ""), "action_bound": _bound(b, f"subjects.{sid}.action"), "gaze": _v(b, f"subjects.{sid}.gaze", ""),
               "expression": _v(b, f"subjects.{sid}.expression", ""), "expression_bound": _bound(b, f"subjects.{sid}.expression"), "hair": hair, "hair_colour": hair_colour,
               "staff": _has(fs + str(_v(b, f"subjects.{sid}.action", "")), "staff"), "pendant": _has(fs, "pendant"), "sash": _has(fs, "sash"), "shawl": _has(fs, "shawl"),
               "figure": ADR.figure_spec(ad, sid) if kind in ("character", "creature", "spirit") and sid in ad["subjects"] else None,
               "explore_action": (BR.get(b, f"subjects.{sid}.action") or {}).get("explore", []) if isinstance(BR.get(b, f"subjects.{sid}.action"), dict) else []}
        subjects.append(ent); mandatory.append({"element": sid, "text": f"subject {sid}", "part": None})
    mapping = [("pendant", "pendant"), ("chain", "pendant"), ("sash", "sash"), ("staff", "weapon"), ("hair", "hair"), ("ponytail", "hair"), ("dress", "body"), ("bars", "bars"), ("flame", "flame"), ("candle", "candle")]
    relations = []
    for r in b["requirements"]:
        low = r["text"].lower(); part = next((v for k, v in mapping if k in low), None)
        owner = (r.get("entity") or "").split(".")[0]
        owner = next((s["id"] for s in subjects if owner and (s["id"] == owner or s.get("id")[0] == owner or (_v(b, f"subjects.{s['id']}.kind") and BR.get(b, f"subjects.{s['id']}.kind") and s["id"].startswith(owner)))), None) or (subjects[0]["id"] if subjects and part not in ("bars", "flame", "candle") else None)
        el = {"bars": "bars", "flame": "candle", "candle": "candle"}.get(part, owner)
        mandatory.append({"element": el, "part": part if part not in ("bars", "candle") else None, "text": r["text"], "req": r.get("id")})
        if "in front of" in low and part == "bars": relations.append({"rel": "in_front_of", "a": "bars", "b": owner or subjects[0]["id"], "text": r["text"]})
    return {"kit": kit, "subjects": subjects, "mandatory": mandatory, "relations": relations, "central": (cc or {}).get("id"), "mood": _v(b, "mood"),
            "centred_on_purpose": _has(str(_v(b, "camera.framing", "")), "centred", "centered"), "story": _v(b, "story.moment", ""), "viewpoint_bound": _bound(b, "camera.viewpoint")}


# ===================================================================== staging: the knobs of one composition
KNOBS = ("shot", "angle", "viewpoint", "roll", "subject_x", "eye_y", "scale", "look", "gesture", "fg", "horizon", "value_plan", "light", "expression", "palette", "wind", "window_x", "window_w", "ghost_depth", "candle_scale", "crown_y", "feet_y")
GESTURES = {   # name -> (rig builder, family, what it reads as). Rig sign conventions: figure.py RIG_DOC
    "stand_quiet": (lambda s: {"stance": {"type": "contrapposto", "weight": "l"}}, "still", "standing, weight on one leg"),
    "turned_back": (lambda s: {"stance": {"type": "contrapposto", "weight": "l"}, "spine": {"twist": -24 * s}, "neck": {"turn": -18 * s}, "head": {"turn": -38 * s}}, "still", "body going away, head turned back"),
    "hand_at_chest": (lambda s: {"stance": {"type": "contrapposto", "weight": "l"}, "head": {"bend": 8}, "reach": {"hand_r": {"to": [0.05, 1.35, 0.75]}}}, "still", "one hand at the chest"),
    "head_bowed": (lambda s: {"stance": {"type": "contrapposto", "weight": "r"}, "spine": {"bend": 8}, "neck": {"bend": 18}, "head": {"bend": 24}}, "still", "head bowed"),
    "wrapped_arms": (lambda s: {"stance": {"type": "contrapposto", "weight": "l"}, "reach": {"hand_r": {"to": [0.45, 1.05, 0.7]}, "hand_l": {"to": [-0.45, 1.2, 0.72]}}}, "still", "arms held close, closed shape"),
    "braced_lunge": (lambda s: {"stance": {"type": "lunge", "lead": "l", "amount": 1.0}, "spine": {"bend": 12}}, "braced", "wide low lunge"),
    "braced_crouch": (lambda s: {"stance": {"type": "crouch", "amount": 0.9}, "spine": {"bend": 8}}, "braced", "coiled crouch"),
    "braced_turn": (lambda s: {"stance": {"type": "lunge", "lead": "r", "amount": 0.8}, "spine": {"twist": 20 * s, "bend": 6}, "head": {"turn": 20 * s}}, "braced", "lunge with the body wound"),
    "hang_still": (lambda s: {"stance": {"type": "contrapposto", "weight": "l", "amount": 0.3}}, "spirit_still", "hanging motionless"),
    "tilted_watch": (lambda s: {"stance": {"type": "contrapposto", "weight": "l", "amount": 0.3}, "neck": {"side": 8 * s}, "head": {"side": 14 * s}}, "spirit_still", "head tilted, watching"),
    "reach_glass": (lambda s: {"stance": {"type": "contrapposto", "weight": "l", "amount": 0.3}, "reach": {"hand_r": {"to": [-0.9, 2.7, 1.1]}}}, "spirit_reach", "one hand up against the glass"),
}
FAMILY_BY_ACTION = (("brac", "braced"), ("low", "braced"), ("staff", "braced"), ("motionless", "spirit_still"), ("standing still", "still"), ("standing", "still"), ("still", "still"))


def _family(action, kind):
    if kind == "spirit" and _has(action, "motionless", "standing"): return "spirit_still"
    for w, fam in FAMILY_BY_ACTION:
        if w in (action or "").lower(): return fam
    return "still"


def base_staging(b, ad, scene):
    """what the brief says, as knobs; anything it does not say gets the research default"""
    c = next(s for s in scene["subjects"] if s["central"] or s is scene["subjects"][0])
    shot = _v(b, "camera.shot", "MS"); shot = shot if shot in SHOTS else "MS"
    frm = str(_v(b, "camera.framing", "")).lower(); gaze = str(c["gaze"]).lower()
    look = 1 if "frame right" in gaze or "right" in gaze else -1 if "left" in gaze else 0
    side = "right" if "off-centre right" in frm or "off-center right" in frm else "left" if "off-centre left" in frm else None
    if side == "right": look = -1 if look == 0 else look
    if side is None and look == 0 and _v(b, "camera.viewpoint") not in ("frontal", None): look = 1
    x = None
    if side == "right": x = 0.62
    elif side == "left": x = 0.38
    fam = _family(c["action"], c["kind"]); gesture = next(g for g, v in GESTURES.items() if v[1] == fam)
    if _has(c["action"], "turned back", "over one shoulder") and "turned_back" in GESTURES: gesture = "turned_back"
    if _has(c["action"], "hand at"): gesture = "hand_at_chest"
    key = ad["value"]["key"]; ld = str(_v(b, "lighting.direction", "")).lower(); kt = str(_v(b, "lighting.key", "")).lower()
    plan = "light_on_dark" if c["kind"] == "spirit" else "dark_on_light" if key in ("high", "mid_high") else "dark_on_mid" if key in ("mid", "mid_low") else "mid_on_dark"
    wind = (-look or -1) if _v(b, "environment.weather") == "wind" else 0
    light = "behind" if "behind" in ld or "behind" in kt else "left" if "left" in ld else "right" if "right" in ld or "right" in kt else "top"
    return {"id": "as_briefed", "name": "As briefed", "idea": "what the brief literally asks for", "shot": shot, "angle": _v(b, "camera.angle", "eye_level"), "viewpoint": _v(b, "camera.viewpoint", "three_quarter"),
            "roll": 0.0, "subject_x": x, "eye_y": None, "scale": 1.0, "look": look, "gesture": gesture, "fg": "none", "horizon": None, "value_plan": plan, "light": light,
            "expression": c["expression"] or "calm", "palette": 0, "wind": wind, "window_x": 0.5, "window_w": 0.5, "ghost_depth": "mid", "candle_scale": 1.0, "crown_y": None, "feet_y": None}


# name, idea, kits or None, knobs (a callable gets the base staging)
STRATEGIES = [
    ("mirror_lead", "same shot, the subject moved to the other third with the air in front of the face", None, lambda s: {"subject_x": 1 - (s["subject_x"] if s["subject_x"] is not None else (0.4 if s["look"] >= 0 else 0.6)), "look": -s["look"] or 1, "wind": -s["wind"]}),
    ("low_horizon_sky", "low horizon, a tall dark or light field above the head", ("rooftop", "ground"), {"horizon": 0.8, "value_plan": "dark_on_light", "subject_x": 0.36, "look": 1}),
    ("small_in_world", "the figure small in a large place; the empty space carries the mood", ("rooftop", "ground"), {"shot": "ES", "horizon": 0.72, "subject_x": 0.33, "value_plan": "dark_on_mid", "look": 1}),
    ("looming_low", "low camera, the figure towers, horizon near the feet", ("rooftop", "ground"), {"shot": "WS", "angle": "low", "subject_x": 0.42}),
    ("seen_from_above", "high camera, the figure small on its plane, no sky", ("rooftop", "ground"), {"shot": "WS", "angle": "high", "subject_x": 0.62, "look": -1}),
    ("canted_diagonal", "tilted camera, unstable; the frame edges cut against everything", ("rooftop", "ground"), {"angle": "canted", "roll": CANT_ROLL, "shot": "MS", "subject_x": 0.42}),
    ("close_off_centre", "tight on the face, pushed to one side", ("rooftop", "ground"), {"shot": "CU", "subject_x": 0.63, "look": -1}),
    ("framed_in_dark", "a dark near shape across one side, partly off frame, the figure in the light beyond", ("rooftop", "ground"), {"fg": "edge_l", "value_plan": "light_on_dark", "shot": "MS", "subject_x": 0.6, "look": -1}),
    ("backlit_shape", "the whole figure one dark shape against the brightest area", ("rooftop", "ground"), {"value_plan": "backlit", "light": "behind", "horizon": 0.7}),
    ("hand_gesture", "the alternative gesture from the brief, same camera", ("rooftop", "ground"), lambda s: {"gesture": "hand_at_chest"}),
    ("high_skyline", "the place rises behind her, a near wall of far things", ("rooftop", "ground"), {"horizon": 0.34, "value_plan": "mid_on_dark", "subject_x": 0.38, "look": 1}),
    ("hair_falls", "no wind: the hair hangs and closes the silhouette, the sky stays empty on both sides", ("rooftop", "ground"), {"wind": 0, "subject_x": 0.34, "look": 1}),
    ("closed_gesture", "arms held close; a compact, turned-in shape", ("rooftop", "ground"), {"gesture": "wrapped_arms", "subject_x": 0.64, "look": -1, "value_plan": "dark_on_light"}),
    ("head_bowed", "the head dropped, the eye line falls, the sky presses down", ("rooftop", "ground"), {"gesture": "head_bowed", "horizon": 0.86, "subject_x": 0.4, "value_plan": "backlit"}),
    ("coiled_crouch", "the same intent gathered low and tight, the staff the longest line in the picture", ("rooftop", "ground"), {"gesture": "braced_crouch", "subject_x": 0.56, "look": -1}),
    ("wound_turn", "the body wound against the weapon, the weight on the other leg", ("rooftop", "ground"), {"gesture": "braced_turn", "subject_x": 0.36, "look": 1, "horizon": 0.72}),
    ("ghost_at_glass", "it has come right up to the glass, the head fills the pane", ("window",), {"ghost_depth": "near", "window_x": 0.5, "window_w": 0.56, "gesture": "tilted_watch", "value_plan": "light_on_dark"}),
    ("far_in_fog", "small and far back in the garden; you have to look for it", ("window",), {"ghost_depth": "far", "window_x": 0.46, "window_w": 0.62, "gesture": "hang_still"}),
    ("off_centre_room", "the window pushed left, a mass of dark wall, the candle owns the right", ("window",), {"window_x": 0.33, "window_w": 0.44, "candle_scale": 1.5, "ghost_depth": "mid"}),
    ("hand_on_glass", "one hand up against the glass, the only gesture in the picture", ("window",), {"gesture": "reach_glass", "ghost_depth": "near", "window_x": 0.54, "value_plan": "mid_on_dark"}),
    ("curtain_frame", "a dark curtain mass close on the left, the window beyond it", ("window",), {"fg": "edge_l", "window_x": 0.6, "window_w": 0.46, "ghost_depth": "mid", "gesture": "tilted_watch"}),
    ("candle_foreground", "the candle huge and near, the ghost behind it reduced by contrast", ("window",), {"candle_scale": 2.6, "window_x": 0.42, "ghost_depth": "far", "value_plan": "mid_on_dark"}),
]
WINDOW_DEPTH = {"near": 0.98, "mid": 0.72, "far": 0.34}   # figure height as a share of the window opening: estimated


def hold(stg, b, scene, loosen=()):
    """force everything the person bound; returns the staging and the list of what was held back"""
    out = dict(stg); notes = []
    for path, knob in (("camera.shot", "shot"), ("camera.angle", "angle"), ("camera.viewpoint", "viewpoint")):
        if path in loosen or not _bound(b, path): continue
        v = _v(b, path)
        if v is not None and out[knob] != v: notes.append(f"{knob} held at {v}"); out[knob] = v
    if "camera.angle" not in loosen and _bound(b, "camera.angle") and out["roll"]: notes.append("roll held at 0"); out["roll"] = 0.0
    c = next((s for s in scene["subjects"] if s["central"]), scene["subjects"][0])
    if c["action_bound"] and "subject.action" not in loosen:
        fam = _family(c["action"], c["kind"])
        if GESTURES[out["gesture"]][1] != fam:
            notes.append(f"gesture held to the {fam} family"); out["gesture"] = next(g for g, v in GESTURES.items() if v[1] == fam)
    if c["expression_bound"] and "subject.expression" not in loosen and c["expression"] and out["expression"] != c["expression"]:
        notes.append("expression held"); out["expression"] = c["expression"]
    out["held"] = notes
    return out


def signature(s): return tuple(str(s.get(k)) for k in KNOBS)


def knob_diff(a, b): return [k for k in KNOBS if a.get(k) != b.get(k)]


def propose(b, ad, scene, n=6, loosen=()):
    """the briefed picture first, then distinct strategies chosen farthest-first, so the set covers the most ground"""
    base = hold(base_staging(b, ad, scene), b, scene, loosen); out = [base]; cand = []; blocked = []
    for name, idea, kits, knobs in STRATEGIES:
        if kits and scene["kit"] not in kits: continue
        k = dict(knobs(base) if callable(knobs) else knobs)
        h = hold(dict(base, id=name, name=name, idea=idea, **k), b, scene, loosen)
        lost = [x for x in ("shot", "angle", "viewpoint", "gesture", "expression") if x in k and h[x] != k[x]]
        if "gesture" in k and "subject.action" not in loosen and GESTURES[k["gesture"]][1] != GESTURES[base["gesture"]][1] and "gesture" not in lost: lost.append("gesture")   # even an unbound action keeps its kind: a quiet portrait is not offered a lunge
        if lost:   # a strategy that needs something the person bound is not this strategy any more: report it, do not relabel it
            blocked.append({"strategy": name, "needs": lost, "held": h["held"], "fix": "loosen=" + ",".join({"shot": "camera.shot", "angle": "camera.angle", "viewpoint": "camera.viewpoint", "gesture": "subject.action", "expression": "subject.expression"}[x] for x in lost) + " to explore it"}); continue
        cand.append(h)
    seen = {signature(base)}; cand = [c for c in cand if not (signature(c) in seen or seen.add(signature(c)))]
    while cand and len(out) < n:
        best = max(cand, key=lambda c: (min(len(knob_diff(c, o)) for o in out), c["id"]))
        out.append(best); cand.remove(best)
    return out, blocked


# ===================================================================== compiling a staging to explicit ops
class Build:
    def __init__(self, W, H, roll):
        self.W, self.H, self.r = W, H, math.radians(roll); self.ops = []

    def pt(self, x, y):
        c, s = math.cos(self.r), math.sin(self.r); dx, dy = x - self.W / 2, y - self.H / 2
        return [round(self.W / 2 + c * dx + s * dy, 2), round(self.H / 2 - s * dx + c * dy, 2)]

    def poly(self, layer, iid, pts, tone, opacity=1.0, extra=None):
        spec = {"type": "poly", "points": [self.pt(*p) for p in pts]}
        if extra: spec = extra(spec)
        self.ops.append({"op": "shape", "layer": layer, "id": iid, "shape": spec, "fill": tone, "opacity": opacity, "line": None})

    def rect(self, layer, iid, x, y, w, h, tone, opacity=1.0):
        self.poly(layer, iid, [(x, y), (x + w, y), (x + w, y + h), (x, y + h)], tone, opacity)

    def ell(self, layer, iid, x, y, rx, ry, tone, opacity=1.0):
        p = self.pt(x, y)
        self.ops.append({"op": "shape", "layer": layer, "id": iid, "shape": {"type": "ellipse", "c": p, "r": [rx, ry]}, "fill": tone, "opacity": opacity, "line": None})


def tones(b, ad, scene, stg):
    plan = VALUE_PLANS[stg["value_plan"]]; seeds = ad["colour"]["palette_seeds"]; cols = []
    for s in seeds:
        cols += list(s.get("colors") or []) + list(s.get("base") or [])
    cols = [c for c in cols if isinstance(c, str) and c.startswith("#")] or ["#6a6f7a", "#887a70"]
    idx = int(stg.get("palette") or 0) % len(cols)
    env = cols[idx]; c = next(s for s in scene["subjects"] if s["central"] or s is scene["subjects"][0])
    key = _word_colour(_v(b, "colour.key_colours", []) or [], cols[(idx + 1) % len(cols)])
    if int(stg.get("palette") or 0): key = cols[(idx + 3) % len(cols)]
    accent = _word_colour(reversed(list(_v(b, "colour.key_colours", []) or [])), "#e0a040"); hair = c["hair_colour"]
    pal = {f"t_{r}": _dark_hex(env if r in ("sky", "glow", "far", "ground", "wall", "near", "fg", "bars") else key, L) for r, L in plan.items()}
    if scene["kit"] == "window":   # the opening has to read against the room: a colder hue and a step lighter than the wall (brief colour intent; DATA/layout BLOCK_SHAPES)
        out_hue = cols[(idx + 1) % len(cols)]
        for r, lift in (("sky", 16), ("glow", 22), ("far", 12)): pal[f"t_{r}"] = _dark_hex(out_hue, min(92, plan[r] + lift))
    pal["t_hair"] = _dark_hex(hair, min(plan["subj"] + 8, 88) if plan["subj"] > 50 else plan["subj"] + 10)
    pal["t_accent"] = _dark_hex(accent, 74 if plan["subj"] < 50 else 42)
    pal["t_face"] = _dark_hex(key, plan["subj"] - 40 if plan["subj"] > 50 else min(92, plan["subj"] + 62))
    pal["t_flame"] = "#f0a040"; pal["t_flame_core"] = "#ffe3a0"; pal["t_lit"] = _dark_hex(accent, 82)
    return pal


LAYERS = ["comp_bg", "comp_far", "comp_subject", "comp_near", "comp_fg"]
PLANE = {"comp_bg": "bg", "comp_far": "far", "comp_subject": "subject", "comp_near": "near", "comp_fg": "fg"}


def _light_dir(light):
    return {"left": [-0.8, -0.5], "right": [0.8, -0.5], "behind": [0, -1.0], "top": [0, -1.0], "low_right": [0.8, 0.6], "low_left": [-0.8, 0.6]}.get(light, [0, -1.0])


def _place_figure(subj, stg, W, H, fixed_h=None, anchor=None):
    """shot band -> figure size and root (returns the figure op, the joints and the height fraction reached)"""
    fs = dict(subj["figure"] or {"style": "anime", "build": "anime_heroine", "heads": 6.5})
    heads = float(fs.get("heads", 7.0)); shot = SHOTS.get(stg["shot"], SHOTS["MS"])
    pitch = PITCH.get(stg["angle"], 0.0)
    look = stg["look"] or 0
    yaw = YAW.get(stg["viewpoint"], 30.0) * (look or 1)
    if stg["viewpoint"] == "frontal": yaw = 0.0
    if stg["angle"] in ("low", "high"): yaw = yaw or 12.0
    rig = copy.deepcopy(GESTURES[stg["gesture"]][0](look or 1)); rig["yaw"] = yaw; rig["pitch"] = pitch
    if look < 0 and isinstance(rig.get("stance"), dict):      # a figure facing the other way leads with the other leg, so the pose is a true mirror rather than a different pose
        for key in ("lead", "weight"):
            if key in rig["stance"]: rig["stance"][key] = {"l": "r", "r": "l"}[rig["stance"][key]]
    if stg["roll"]: rig["roll"] = float(stg["roll"])
    if stg["angle"] in ("low", "high"): rig["lens"] = 8.0        # estimated: a shorter lens pushes the foreshortening (FORESHORTEN_PUSH)
    spec = {"style": fs.get("style", "anime"), "build": fs.get("build", "anime_heroine"), "heads": heads, "rig": rig}
    for k in ("crotch_frac",):
        if k in fs: spec[k] = fs[k]
    k = float(stg["scale"] or 1.0)
    if fixed_h is not None: height = fixed_h * k
    elif "head_h" in shot: height = shot["head_h"] * k * H * heads
    else: height = shot["body_h"] * k * H
    probe = FG.pose(dict(spec, name="p", height=height, root=[0.0, 0.0]))["joints"]
    head = np.asarray(probe["head_c"][:2], float); feet = max(probe[j][1] for j in ("an_n", "an_f"))
    x = stg["subject_x"]
    if x is None: x = 0.5 if (not look and stg["viewpoint"] == "frontal") else (0.4 if look >= 0 else 0.6)
    tx = x * W - head[0]
    if anchor is not None: tx = anchor[0] - head[0]; ty = anchor[1] - feet
    elif stg["eye_y"] is not None: ty = stg["eye_y"] * H - head[1]
    elif stg["crown_y"] is not None: ty = stg["crown_y"] * H - probe["crown"][1]
    elif stg["feet_y"] is not None: ty = stg["feet_y"] * H - feet
    elif "eye" in shot: ty = shot["eye"] * H - head[1]
    else: ty = shot["feet"] * H - feet
    if stg["angle"] == "low" and "feet" in shot and fixed_h is None: ty = 0.97 * H - feet      # DATA/ink_fx_horror/composition.json manual p31: subject towers, head high in the panel
    spec.update(name=subj["id"], height=round(height, 2), root=[round(tx, 2), round(ty, 2)], layer="comp_pose")
    return spec, FG.pose(dict(spec))["joints"]


def compile_staging(b, ad, scene, stg, W, H):
    """staging -> (ops, info). The ops are the only thing that draws."""
    B = Build(W, H, stg["roll"]); pal = tones(b, ad, scene, stg); B.ops.append({"op": "palette", "colors": pal})
    for L in LAYERS: B.ops.append({"op": "layer", "name": L, "kind": "vector"})
    info = {"elements": {}, "figures": {}, "kit": scene["kit"]}
    def el(name, plane, kind, focal=False): info["elements"].setdefault(name, {"plane": plane, "kind": kind, "focal": focal})
    hz = stg["horizon"] if stg["horizon"] is not None else HORIZON.get(stg["angle"], 0.591)
    info["horizon"] = hz; y_h = hz * H; kit = scene["kit"]; subject_anchor = {}; subj_h = {}
    margin = 0.25 * max(W, H)     # world shapes run past the frame so a canted camera shows no gaps
    def backdrop():
        B.rect("comp_bg", "el.sky.base", -margin, -margin, W + 2 * margin, H + 2 * margin, "t_sky")
        el("sky", "bg", "env")
    if kit == "rooftop":
        backdrop()
        B.rect("comp_bg", "el.sky.glow", -margin, y_h - 0.09 * H, W + 2 * margin, 0.1 * H, "t_glow"); el("sky", "bg", "env")
        rng = np.random.default_rng(17); xs = np.linspace(-margin, W + margin, 26); pts = [(-margin, y_h + 0.5 * H)]
        for i in range(len(xs) - 1):
            top = y_h - (rng.uniform(0.02, 0.1) if i % 3 else rng.uniform(0.09, 0.15)) * H
            pts += [(xs[i], top), (xs[i + 1], top)]
        pts += [(W + margin, y_h + 0.5 * H)]
        B.poly("comp_far", "el.skyline.mass", pts, "t_far"); el("skyline", "far", "env")
        for i, (x, y) in enumerate(zip(rng.uniform(0, W, 22), rng.uniform(y_h + 0.005 * H, y_h + 0.15 * H, 22))):
            B.rect("comp_far", f"el.windows.{i}", float(x), float(y), 0.009 * W, 0.012 * H, "t_lit")
        el("windows", "far", "env")
        roof_y = max(y_h + 0.15 * H, 0.82 * H) if SHOTS.get(stg["shot"], {}).get("feet") else 1.2 * H
        if SHOTS.get(stg["shot"], {}).get("feet"):
            B.poly("comp_near", "el.roof.plane", [(-margin, roof_y), (W + margin, roof_y - 0.02 * H), (W + margin, H + margin), (-margin, H + margin)], "t_near"); el("roof", "near", "env")
    elif kit == "ground":
        backdrop()
        B.rect("comp_bg", "el.sky.band", -margin, y_h - 0.06 * H, W + 2 * margin, 0.07 * H, "t_glow")
        B.poly("comp_far", "el.wall.mass", [(-margin, y_h), (W * 0.2, y_h - 0.12 * H), (W * 0.62, y_h - 0.12 * H), (W + margin, y_h - 0.02 * H), (W + margin, y_h + 0.08 * H), (-margin, y_h + 0.08 * H)], "t_far"); el("wall", "far", "env")
        B.rect("comp_far", "el.ground.plane", -margin, y_h + 0.02 * H, W + 2 * margin, H + margin, "t_ground"); el("ground", "far", "env")
    else:     # window: the room is the near plane; everything else is seen through its opening
        backdrop()
        wx, ww = stg["window_x"] * W, stg["window_w"] * W; wh = 0.78 * H; sill = 0.84 * H; top = sill - wh; r = ww / 2
        arch = [(wx - r, sill), (wx - r, top + r)] + [(wx + r * math.cos(t), top + r - r * math.sin(t)) for t in np.linspace(math.pi, 0, 22)] + [(wx + r, top + r), (wx + r, sill)]
        B.rect("comp_far", "el.garden.haze", -margin, y_h - 0.02 * H, W + 2 * margin, 0.08 * H, "t_glow", 0.8); el("garden", "far", "env")
        B.rect("comp_far", "el.garden.ground", -margin, y_h + 0.05 * H, W + 2 * margin, H, "t_far")
        B.poly("comp_near", "el.wall.mass", [(-margin, -margin), (W + margin, -margin), (W + margin, H + margin), (-margin, H + margin)], "t_wall", extra=lambda s: {"type": "difference", "of": [s, {"type": "poly", "points": [B.pt(*p) for p in arch]}]}); el("wall", "near", "env", False)
        cs = stg["candle_scale"] * H; cx = wx + r * 0.62 if stg["window_x"] >= 0.45 else wx + r * 0.72
        if stg["window_x"] < 0.45 or stg["candle_scale"] > 1.2: cx = min(W * 0.86, wx + r + (W - (wx + r)) * 0.45)
        x0_s, x1_s = min(wx - r * 1.15, cx - 0.06 * cs), max(wx + r * 1.15, cx + 0.06 * cs)      # the ledge runs on under the candle wherever the candle stands
        B.rect("comp_near", "el.sill.top", x0_s, sill - 0.012 * H, x1_s - x0_s, 0.05 * H, "t_near"); el("sill", "near", "env")
        for i, f in enumerate((-0.4, 0.0, 0.4)):
            B.rect("comp_near", f"el.bars.v{i}", wx + f * ww - 0.006 * W, top - 0.02 * H, 0.012 * W, wh + 0.04 * H, "t_bars")
        B.rect("comp_near", "el.bars.h0", wx - r, sill - wh * 0.42, ww, 0.012 * H, "t_bars"); el("bars", "near", "env")
        ctop = sill - 0.012 * H; ch = 0.085 * cs
        B.rect("comp_near", "el.candle.stick", cx - 0.012 * cs, ctop - ch, 0.024 * cs, ch, "t_lit")
        B.ops.append({"op": "glow", "layer": "comp_near", "id": "el.candle.glow", "at": B.pt(cx, ctop - ch * 1.25), "r": round(0.13 * cs, 2), "color": "t_flame", "rings": 6, "opacity": 0.22})
        B.ell("comp_near", "el.candle.flame", cx, ctop - ch - 0.018 * cs, 0.009 * cs, 0.024 * cs, "t_flame_core"); el("candle", "near", "prop", True)
        depth = WINDOW_DEPTH[stg["ghost_depth"]]
        subj_h["ghost"] = depth * wh
        fx = wx + (0.14 * ww if stg["window_x"] >= 0.5 else -0.12 * ww) * (1 if stg["ghost_depth"] == "near" else 0.4)
        if stg["subject_x"] is not None: fx = stg["subject_x"] * W
        subject_anchor["ghost"] = [fx, min(sill + 0.05 * H, y_h + (0.32 if stg["ghost_depth"] != "far" else 0.14) * H)]
    # the figures
    for s in scene["subjects"]:
        if s["kind"] not in ("character", "creature", "spirit") or s["figure"] is None and s["kind"] != "spirit": continue
        spec, J = _place_figure(s, stg, W, H, fixed_h=subj_h.get(s["id"]), anchor=subject_anchor.get(s["id"]))
        B.ops.append(dict(op="figure", **spec))
        plan = VALUE_PLANS[stg["value_plan"]]; lt = _light_dir(stg["light"]) if stg["value_plan"] not in ("backlit",) else None
        look = float(stg["look"] or 0)
        tf = {"op": "thumb_figure", "figure": s["id"], "layer": "comp_subject", "prefix": f"el.{s['id']}", "tone": "t_subj", "shade": "t_shade", "look": look, "light": lt,
              "hair": {"kind": s["hair"], "wind": float(stg["wind"] or 0), "tone": "t_hair"} if s["hair"] != "none" else None,
              "spirit": s["kind"] == "spirit", "face": {"eyes": "t_face" if s["kind"] != "spirit" else "t_shade", "mouth": "t_face" if s["kind"] != "spirit" else "t_shade", "expression": str(stg["expression"] or "calm").split(",")[0].split()[0].lower(), "down": 0.8 if stg["gesture"] == "head_bowed" else 0.0}}
        if stg["value_plan"] == "backlit": tf["rim"] = "t_lit"; tf["light"] = [0, -1]; tf["rim_width"] = 0.06
        if s["staff"]: tf["weapon"] = {"kind": "staff", "tone": "t_accent", "length": 8.4}
        if s["pendant"]: tf["pendant"] = {"tone": "t_accent"}
        if s["sash"]: tf["sash"] = {"tone": "t_accent"}
        if s["shawl"]: tf["shawl"] = {"tone": "t_shade"}
        B.ops.append({k: v for k, v in tf.items() if v is not None})
        el(s["id"], "subject", "subject", s["central"])
        info["figures"][s["id"]] = {"joints": {k: [round(float(v[0]), 2), round(float(v[1]), 2)] for k, v in J.items()}, "hu": spec["height"] / spec["heads"], "look": look}
    if stg["fg"] != "none":
        if stg["fg"] in ("edge_l", "frame"):
            B.poly("comp_fg", "el.fg_edge.left", [(-margin, -margin), (W * 0.2, -margin), (W * 0.24, H * 0.3), (W * 0.14, H * 0.65), (W * 0.2, H + margin), (-margin, H + margin)], "t_fg")
        if stg["fg"] in ("edge_r", "frame"):
            B.poly("comp_fg", "el.fg_edge.right", [(W + margin, -margin), (W * 0.84, -margin), (W * 0.8, H * 0.4), (W * 0.88, H + margin), (W + margin, H + margin)], "t_fg")
        el("fg_edge", "fg", "fg")
    eye = None
    cj = info["figures"].get(scene["central"]) or (next(iter(info["figures"].values())) if info["figures"] else None)
    if cj: eye = [round(cj["joints"]["head_c"][0] / W, 3), round(cj["joints"]["head_c"][1] / H, 3)]
    B.ops.append({"op": "comp_plan", "staging": {k: v for k, v in stg.items() if k != "held"}, "horizon": round(hz, 3), **({"eye": eye} if eye else {})})
    return B.ops, info


# ===================================================================== the sidecar thumbnail document
def _apply(doc, name, ops, from_op=None):
    """write `ops` as branch `name` starting at `from_op` (None = an empty document); returns the state. One transaction."""
    import ops as OPS, core
    doc.refs["branches"][name] = from_op; doc.refs["head"] = name; doc.save_refs()
    doc.begin()
    try:
        st = doc.state()
        for op in ops:
            rid = doc.next_id(op)
            OPS.apply(st, op, rid)
            doc.append(op, rid); st.key = core._h(st.key + rid)[:16]; st.applied += 1
        doc.commit()
    except BaseException:
        doc.rollback(); raise
    return st


def _thumb_doc(path, W, H):
    p = os.path.join(path, "explore_thumbs.easel")
    if os.path.isdir(p): return Doc(p)
    return Doc.create(p, W, H, ppu=THUMB_LONG / max(W, H), seed=1, note="composition thumbnails (explore.py); branches cand/*")


def _render(st, bg=None):
    pm = R.composite(st); return pm, R.to_image(pm, bg or LK.PAPER).convert("RGB")


# ===================================================================== measuring what was actually drawn
def _items(st):
    """(element, part, item, layer) for every thumbnail mass, in paint order"""
    out = []
    for L in st.layers:
        if L.kind not in ("vector", "fill", "shading"): continue
        for it in L.items:
            i = it["id"]
            if isinstance(i, str) and i.startswith("el."):
                bits = i.split("."); out.append((bits[1], ".".join(bits[2:]), it, L))
    return out


def _raster(g, W, H, k, iw, ih):
    im = Image.new("L", (iw, ih), 0); d = ImageDraw.Draw(im)
    for p in (g.geoms if hasattr(g, "geoms") else [g]):
        if p.geom_type != "Polygon" or p.is_empty: continue
        d.polygon([(x * k, y * k) for x, y in p.exterior.coords], fill=255)
        for r in p.interiors: d.polygon([(x * k, y * k) for x, y in r.coords], fill=0)
    return np.asarray(im) > 127


def id_map(st, W, H, long_px=240):
    """which element owns each pixel (opaque masses only, in paint order); the masks and geometry of every element"""
    k = long_px / max(W, H); iw, ih = max(2, round(W * k)), max(2, round(H * k)); ids = np.zeros((ih, iw), np.int32)
    names = [None]; geoms = {}; parts = {}
    for el, part, it, L in _items(st):
        gs = [p[0] for p in it.get("pieces") or [] if p[0] is not None and not p[0].is_empty and p[2] >= 0.5]
        if not gs: continue
        g = unary_union(gs); geoms.setdefault(el, []).append(g); parts[f"{el}.{part}"] = g
        if el not in names: names.append(el)
        ids[_raster(g, W, H, k, iw, ih)] = names.index(el)
    return ids, names, {e: unary_union(v) for e, v in geoms.items()}, parts, k, (iw, ih)


def _L(st, size):
    return LK.lstar(np.asarray(Image.fromarray((np.clip(R.flat_rgb(R.composite(st), np.asarray(pen._hex(LK.PAPER))), 0, 1) * 255).astype(np.uint8)).resize(size, Image.BILINEAR), float) / 255.0)


def _problem(code, where, detail, fix, severity="WARN", **kw): return dict(code=code, where=where, detail=detail, fix=fix, severity=severity, **kw)


def measure(st, scene, info, stg, W, H):
    """everything a comparison needs, from the marks that were actually drawn: geometry from the items, value from the render"""
    ids, names, geoms, parts, k, size = id_map(st, W, H)
    L = _L(st, size); frame = sbox(0, 0, W, H); N = ids.size; probs = []; m = {"staging": stg["id"]}
    elements = info["elements"]; subjects = [s["id"] for s in scene["subjects"] if s["id"] in geoms]
    central = scene["central"] if scene["central"] in geoms else (subjects[0] if subjects else None)
    vis = {}
    for name, g in geoms.items():
        i = names.index(name); mask = ids == i; area = float(g.area); ga = g.intersection(frame).area
        vis[name] = {"px": int(mask.sum()), "share_of_frame": round(float(mask.mean()), 4), "visible_of_own": round(float(mask.sum() / max(k * k * area, 1)), 3), "inframe_of_own": round(float(ga / max(area, 1e-6)), 3), "L": round(float(L[mask].mean()), 1) if mask.any() else None}
    m["visible"] = vis
    # framing (the central figure's joints, from the document, not from the staging)
    figs = getattr(st, "figures", {}); F = figs.get(central) if central else None; fr = {}
    if F is not None:
        J = {k_: np.asarray(v[:2], float) for k_, v in F["joints"].items()}; hu = float(F["meta"]["hu"])
        head = parts.get(f"{central}.head"); hb = head.bounds if head is not None else (J["head_c"][0] - hu * 0.4, J["crown"][1], J["head_c"][0] + hu * 0.4, J["chin"][1])
        fr = {"head_x": round(float(J["head_c"][0] / W), 3), "eye_y": round(float(J["head_c"][1] / H), 3), "crown_y": round(float(J["crown"][1] / H), 3), "chin_y": round(float(J["chin"][1] / H), 3),
              "feet_y": round(float(max(J["an_n"][1], J["an_f"][1]) / H), 3), "head_h_frac": round(float(hu / H), 3), "body_h_frac": round(float((max(J["an_n"][1], J["an_f"][1]) - J["crown"][1]) / H), 3)}
        look = float(info["figures"][central]["look"])
        if look:
            hx0, hx1 = hb[0] / W, hb[2] / W; ahead = 1 - hx1 if look > 0 else hx0; behind = hx0 if look > 0 else 1 - hx1
            fr["lead_ahead"] = round(float(ahead), 3); fr["lead_behind"] = round(float(behind), 3); fr["lead_ratio"] = round(float(ahead / max(behind, 0.02)), 2)
            if ahead / max(behind, 0.02) < LEAD_MIN: probs.append(_problem("LEAD_ROOM", central, f"room ahead of the face {ahead:.2f}, behind {behind:.2f}; ratio {ahead / max(behind, 0.02):.2f} (want {LEAD_MIN}+)", "move the subject away from the side it faces"))
        if not scene["centred_on_purpose"] and abs(fr["head_x"] - 0.5) < DEAD_ZONE and look: probs.append(_problem("DEAD_ZONE", central, f"head at x={fr['head_x']:.2f}, inside the centre band ({DEAD_ZONE})", "push it to a third unless the centring is the idea"))
        if stg["shot"] in ("MS", "MCU", "CU") and not (EYE_BAND[0] <= fr["eye_y"] <= EYE_BAND[1]): probs.append(_problem("EYE_LINE", central, f"eye line at y={fr['eye_y']:.2f}, outside {EYE_BAND}", "bring the eye line to about one third from the top"))
    m["framing"] = fr
    # horizon
    hz = info["horizon"]; m["horizon_y"] = round(hz, 3)
    if hz is not None and abs(hz - 0.5) < HORIZON_CENTRE: probs.append(_problem("HORIZON_CENTRE", "horizon", f"horizon at {hz:.3f}, within {HORIZON_CENTRE} of the middle", "move it up or down; the middle splits the picture in two equal halves"))
    # mandatory content
    missing = []; audit = []
    for r in scene["mandatory"]:
        el_ = r["element"]; part = r["part"]; key = f"{el_}.{part}" if part else None
        if part == "weapon": pass
        ok = bool(el_ in vis and vis[el_]["px"] > 0)
        if part and el_ in vis: ok = any(p == key or p.startswith(key + ".") for p in parts) and (any(_visible_part(parts[p], frame) for p in parts if p == key or p.startswith(key + ".")))
        audit.append({"element": el_, "part": part, "text": r["text"], "present": bool(ok)})
        if not ok: missing.append(r["text"])
    m["mandatory"] = {"missing": missing, "present": len(audit) - len(missing), "total": len(audit), "audit": audit}
    for t in missing: probs.append(_problem("MANDATORY_MISSING", "content", f"required content is not in the frame: {t}", "reframe, or drop this alternative", "FAIL"))
    for rel in scene["relations"]:
        ok_rel = rel["a"] in geoms and rel["b"] in geoms and geoms[rel["a"]].intersection(geoms[rel["b"]].intersection(frame)).area > 0
        m.setdefault("relations", []).append(dict(rel, holds=bool(ok_rel)))
        if not ok_rel: probs.append(_problem("RELATION_LOST", rel["a"], f"required relation lost: {rel['text']}", "stage them so the relation shows", "FAIL"))
    # focal hierarchy: salience of each element against what surrounds it
    sal = {}
    for name in names[1:]:
        mask = ids == names.index(name)
        if mask.sum() < 4: continue
        ring = ndi.binary_dilation(mask, iterations=max(2, int(0.012 * max(size)))) & ~mask
        contrast = abs(float(L[mask].mean()) - float(L[ring].mean())) if ring.any() else 0.0
        sal[name] = round(contrast * math.sqrt(float(mask.mean())) * (1.35 if elements.get(name, {}).get("focal") or name in subjects else 1.0), 3)  # estimated weight
    hier = sorted(sal.items(), key=lambda kv: -kv[1]); m["salience"] = dict(hier)
    PLANES = ("sky", "ground", "wall", "garden", "roof", "skyline")     # the ground the figure stands on; a shape competes, a plane does not
    others = [(n, v) for n, v in hier if n != central and n not in PLANES]
    top_s = sal.get(central, 0.0); rival = next((n for n, v in others if elements.get(n, {}).get("kind") != "subject" and v >= SALIENCE_RIVAL * top_s), None)
    hierarchy = min(9.99, top_s / (max([v for n, v in others] or [1e-6]) + 1e-6)) if central else 0.0
    m["focal_hierarchy"] = {"central": central, "central_salience": top_s, "rival": rival, "ratio_to_next": round(hierarchy, 3), "top": hier[:3]}
    if rival and top_s < sal.get(rival, 0) * 1.0: probs.append(_problem("COMPETING_SHAPE", rival, f"{rival} pulls harder than the subject (salience {sal[rival]} vs {top_s})", "reduce its contrast or size"))
    elif rival: probs.append(_problem("COMPETING_SHAPE", rival, f"{rival} nearly matches the subject (salience {sal[rival]} vs {top_s})", "reduce its contrast or size", "WARN"))
    # the focal point against the aids (DATA/speed plates_analysis: masters sit near but not on the lines)
    if fr:
        rep = CP.focal_report((fr["head_x"] * W, fr["eye_y"] * H), W, H, ["thirds", "phi"]); m["focal_aid"] = rep
    # silhouette: the subject alone, and its read at the small viewing size
    sub_mask = np.isin(ids, [names.index(s) for s in subjects]) if subjects else np.zeros_like(ids, bool)
    m["subject_share"] = round(float(sub_mask.mean()), 4)
    m["silhouette_read"] = _silhouette_read(sub_mask)
    subject_L = float(L[sub_mask].mean()) if sub_mask.any() else 0.0; ring = ndi.binary_dilation(sub_mask, iterations=4) & ~sub_mask
    m["subject_vs_ground_dL"] = round(abs(subject_L - float(L[ring].mean())) if ring.any() else 0.0, 1)
    # three-value structure, from the render
    Ls, ms, _ = SP.small_L(R.composite(st), LK.PAPER, 120)
    q, comps, th = SP.masses(Ls, ms, 3) if Ls is not None else (None, [], [])
    sig = [c for c in comps if c["share"] >= 0.015]    # speed.py SPEED_CAL mass_min
    groups = [float(sum(c["share"] for c in comps if c["group"] == g)) for g in (1, 2, 3)]
    m["values"] = {"groups": [round(g, 3) for g in groups], "significant_masses": len(sig), "dominant": round(max(groups), 3), "range": round(float(np.percentile(L, 95) - np.percentile(L, 5)), 1)}
    # negative space: what is left of the frame around the figure (DATA/ink_fx_horror/composition.json dark and focal placement; DATA/camera/rules.json CENTRED_AIR)
    neg = ~sub_mask; lab, nlab = ndi.label(neg); areas = ndi.sum(neg, lab, range(1, nlab + 1)) if nlab else []
    big = sorted((float(a) / N for a in np.atleast_1d(areas) if a / N >= 0.01), reverse=True)
    left = float(np.argmax(sub_mask.any(0)) / sub_mask.shape[1]) if sub_mask.any() else 1.0; right = float(np.argmax(sub_mask.any(0)[::-1]) / sub_mask.shape[1]) if sub_mask.any() else 1.0
    top = float(np.argmax(sub_mask.any(1)) / sub_mask.shape[0]) if sub_mask.any() else 1.0
    m["negative"] = {"share": round(float(neg.mean()), 3), "pieces": len(big), "largest": round(big[0] if big else 0.0, 3), "air_left": round(left, 3), "air_right": round(right, 3), "air_top": round(top, 3)}
    if sub_mask.any() and abs(left - right) < EQUAL_AIR and not scene["centred_on_purpose"]: probs.append(_problem("EQUAL_AIR", "negative space", f"equal air either side ({left:.2f} / {right:.2f})", "shift the subject so the two spaces differ"))
    # overlap clarity: the step in value across every shared edge the subject has
    pairs = []
    for name in names[1:]:
        if name == central or central is None or names.index(name) == 0: continue
        a = ids == names.index(central); b_ = ids == names.index(name)
        if not a.any() or not b_.any(): continue
        grow_a = ndi.binary_dilation(a, iterations=1); grow_b = ndi.binary_dilation(b_, iterations=1); edge = grow_a & grow_b
        if edge.sum() < max(6, 0.01 * size[0]): continue
        dl = abs(float(L[grow_a & ~a & b_].mean() if (grow_a & ~a & b_).any() else 0) - float(L[grow_b & ~b_ & a].mean() if (grow_b & ~b_ & a).any() else 0))
        pairs.append({"with": name, "dL": round(dl, 1), "edge_px": int(edge.sum()), "merge": bool(dl < MERGE_DL)})
    m["overlaps"] = sorted(pairs, key=lambda p: p["dL"])
    for p in m["overlaps"]:
        if p["merge"]: probs.append(_problem("OVERLAP_MERGE", f"{central}/{p['with']}", f"{central} and {p['with']} share an edge with only dL {p['dL']} between them, they read as one shape", "separate them by value or move one"))
    # crops and tangencies
    probs += _crop_checks(st, scene, info, stg, W, H, geoms, parts, J if F is not None else None, F is not None and central, frame, vis, elements, m, hz)
    # depth
    planes = {e.get("plane") for n, e in elements.items() if n in vis and vis[n]["px"] / N >= 0.002}
    occ = 0
    for a_, b_ in ((n1, n2) for n1 in names[1:] for n2 in names[1:] if n1 < n2):
        if elements.get(a_, {}).get("plane") != elements.get(b_, {}).get("plane") and geoms[a_].intersection(geoms[b_]).area > 0.001 * W * H: occ += 1
    m["depth"] = {"planes": sorted(p for p in planes if p), "n_planes": len([p for p in planes if p]), "overlapping_pairs": occ}
    # narrative readability: named questions with their evidence, so a reviewer can disagree
    m["narrative"] = _narrative(scene, stg, m, vis, central)
    m["problems"] = probs
    m["hash"] = hashlib.sha1(np.asarray(_L(st, (64, int(64 * H / W))) // 8, np.uint8).tobytes()).hexdigest()[:12]
    return m


def _visible_part(g, frame):
    x = g.intersection(frame)
    return not x.is_empty and x.area > 0


def _silhouette_read(mask):
    """IoU of the silhouette after a round trip through 48 px (same idea as look.silhouette_read); thin parts that vanish lower it"""
    if mask.sum() < 20: return 0.0
    ys, xs = np.nonzero(mask); c = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]; s = 48 / max(c.shape)
    im = Image.fromarray((c * 255).astype(np.uint8)); small = im.resize((max(1, round(c.shape[1] * s)), max(1, round(c.shape[0] * s))), Image.BOX)
    back = np.asarray(small.point(lambda v: 255 if v >= 128 else 0).resize(im.size, Image.NEAREST)) > 127
    return round(float((back & c).sum() / max(1, (back | c).sum())), 3)


JOINT_BONES = (("neck", "chin", "neck"), ("sh_n", "el_n", "upper arm"), ("el_n", "wr_n", "forearm"), ("sh_f", "el_f", "upper arm"), ("el_f", "wr_f", "forearm"), ("hip_n", "kn_n", "thigh"), ("kn_n", "an_n", "shin"), ("hip_f", "kn_f", "thigh"), ("kn_f", "an_f", "shin"))


def _crop_checks(st, scene, info, stg, W, H, geoms, parts, J, central, frame, vis, elements, m, hz):
    probs = []; diag = math.hypot(W, H); eps = TANGENT_EPS * diag; edge = EDGE_EPS * min(W, H)
    # frame edges cutting a figure at a joint
    if J is not None:
        for a, b, nm in JOINT_BONES:
            A, B = J[a], J[b]
            for axis, lim, label_ in ((0, 0.0, "left"), (0, W, "right"), (1, 0.0, "top"), (1, H, "bottom")):
                if (A[axis] - lim) * (B[axis] - lim) >= 0: continue
                t = (lim - A[axis]) / (B[axis] - A[axis])
                # a crop is awkward where the frame edge lands within JOINT_BAND of either end of the bone (estimated: the books name crops, they give no band)
                if t < JOINT_BAND or t > 1 - JOINT_BAND:
                    joint = "elbow/wrist" if "arm" in nm else "knee/ankle" if nm in ("thigh", "shin") else nm
                    probs.append(_problem("CROP_AT_JOINT", label_, f"the {label_} frame edge cuts the {nm} {min(t, 1 - t):.2f} of its length from a joint ({joint})", "cut clearly between joints, or show the joint", code2=nm))
        # head just nicked by the frame
        head = parts.get(f"{central}.head")
        if head is not None:
            x0, y0, x1, y1 = head.bounds
            cut_top = -y0 / max(y1 - y0, 1)
            if 0 < cut_top < 0.2: probs.append(_problem("CROP_SLIVER", "top", f"the frame nicks the crown ({cut_top:.2f} of the head cut off)", "either clear the head or crop into it decisively"))
    for name, g in geoms.items():
        v = vis[name]
        if elements.get(name, {}).get("kind") in ("subject", "prop") and 0 < v["inframe_of_own"] < SLIVER and v["px"] > 0:
            probs.append(_problem("CROP_SLIVER", name, f"only {v['inframe_of_own']:.2f} of {name} is in the frame", "bring more in or take it out"))
    # outlines resting on the frame edges (a kiss with the border)
    for name, g in list(parts.items()):
        el_ = name.split(".")[0]
        if elements.get(el_, {}).get("kind") not in ("subject", "prop"): continue
        x0, y0, x1, y1 = g.bounds
        for label_, gap in (("left", x0), ("right", W - x1), ("top", y0), ("bottom", H - y1)):
            if -0.2 * edge < gap < edge and name.endswith(("head", "body", "hair", "weapon", "stick", "flame", "glow")):
                probs.append(_problem("TANGENT_FRAME", label_, f"{name} rests on the {label_} frame edge (gap {gap:.1f} units)", "overlap the edge decisively or leave clear air"))
    # shapes kissing each other: close without overlapping, or a sliver of overlap along a long edge
    names = [n for n in geoms if elements.get(n, {}).get("kind") in ("subject", "prop", "fg")]
    envs = [n for n in geoms if elements.get(n, {}).get("kind") == "env"]
    for i, a in enumerate(names):
        ga = geoms[a].intersection(frame)
        for b in names[i + 1:] + envs:
            if a == b: continue
            gb = geoms[b].intersection(frame)
            if ga.is_empty or gb.is_empty: continue
            d = ga.distance(gb)
            if 0 < d < eps:
                probs.append(_problem("TANGENT", f"{a}/{b}", f"{a} and {b} almost touch (gap {d:.1f} units, {d / diag * 100:.2f}% of the diagonal)", "overlap them clearly or open a gap"))
    # horizon against the head: a skewer through the eyes, or kissing the crown or chin
    if J is not None and hz is not None:
        y = hz * H; head = parts.get(f"{central}.head")
        if head is not None:
            top, bot = head.bounds[1], head.bounds[3]; h = bot - top
            for label_, yy in (("crown", top), ("chin", bot)):
                if abs(y - yy) < 0.08 * h: probs.append(_problem("TANGENT", "horizon", f"the horizon kisses the {label_}", "raise or lower it by a good margin"))
            if top + 0.3 * h < y < top + 0.6 * h: probs.append(_problem("SKEWER", "horizon", "the horizon runs through the eyes", "move it off the eye line"))
    # an outer edge of the figure lying exactly behind a thin occluder: the form looks sliced off along the bar, and its far side vanishes
    fig = parts.get(f"{central}.body") if central else None
    if fig is not None:
        x0, _, x1, _ = fig.bounds; margin_ = 0.004 * W
        for pname, g in parts.items():
            if not pname.startswith("bars.v"): continue
            bx0, _, bx1, _ = g.bounds
            for label_, edge_x in (("left", x0), ("right", x1)):
                if bx0 - margin_ <= edge_x <= bx1 + margin_:
                    probs.append(_problem("HIDDEN_EDGE", f"{central}/{pname}", f"the {label_} edge of {central} ends behind {pname}, so that side of the form disappears", "slide the figure so the bar crosses it clearly, or clear the bar"))
    stick = parts.get("candle.stick"); sill = parts.get("sill.top")
    if stick is not None and (sill is None or stick.distance(sill) > 0.01 * min(W, H)):
        probs.append(_problem("FLOATING_PROP", "candle", "the candle does not stand on the sill or any ledge", "stand it on a real surface (CLAUDE.md lighting placement rule)"))
    return probs


def _narrative(scene, stg, m, vis, central):
    """the questions a viewer should be able to answer, with the evidence; a low score here means look harder, not that the story fails"""
    q = []; fr = m["framing"]
    q.append({"q": "who: is the central subject legible at the viewing size", "ok": central is not None and m["subject_share"] >= 0.006, "evidence": f"subject share of frame {m['subject_share']}"})
    env = [n for n, e in m_elements(scene, vis).items() if e]
    q.append({"q": "where: does the place read", "ok": bool(env), "evidence": f"environment elements visible: {env}"})
    q.append({"q": "doing what: does the gesture show in the silhouette", "ok": m["silhouette_read"] >= 0.6 and m["negative"]["pieces"] >= 1, "evidence": f"silhouette round trip {m['silhouette_read']}"})
    mood = scene["mood"]; ok_m = stg["angle"] in MOOD_ANGLE.get(mood, {stg["angle"]})
    q.append({"q": f"mood: does the camera angle carry '{mood}'", "ok": ok_m, "evidence": f"angle {stg['angle']} (DATA/camera/shot_types.json angles conveys; mapping estimated)"})
    if "relations" in m: q.append({"q": "story relation", "ok": all(r["holds"] for r in m["relations"]), "evidence": [r["text"] for r in m["relations"]]})
    if fr.get("lead_ratio") is not None: q.append({"q": "is there room for the look to go", "ok": fr["lead_ratio"] >= LEAD_MIN, "evidence": f"lead ratio {fr['lead_ratio']}"})
    return {"questions": q, "score": round(sum(1 for x in q if x["ok"]) / max(1, len(q)), 3)}


def m_elements(scene, vis):
    env_names = ("sky", "skyline", "windows", "wall", "ground", "garden", "sill", "roof")
    return {n: (v["px"] > 0) for n, v in vis.items() if n in env_names}


# ===================================================================== comparison and ranking
def score(m, goals):
    """criterion by criterion, so a ranking can be argued with. Weights: goal_weights(), the brief's goals."""
    p = m["problems"]; cnt = lambda *c: sum(1 for x in p if x["code"] in c)
    f = m["framing"]; hi = m["focal_hierarchy"]; v = m["values"]
    s = {}
    s["framing"] = 1.0 - min(1.0, 0.28 * cnt("LEAD_ROOM", "DEAD_ZONE", "EYE_LINE", "HORIZON_CENTRE"))
    s["focal_hierarchy"] = min(1.0, hi["ratio_to_next"] / 2.0) * (0.6 if hi["rival"] else 1.0)      # estimated: the subject should pull about twice as hard as the next shape
    s["silhouette"] = 0.5 * min(1.0, m["silhouette_read"] / 0.9) + 0.5 * min(1.0, m["subject_vs_ground_dL"] / 40)
    s["value_structure"] = max(0.0, 1.0 - abs(v["significant_masses"] - 5) * 0.12) * (1.0 if 0.35 <= v["dominant"] <= 0.75 else 0.6) * min(1.0, v["range"] / 45)        # DATA/speed plates: dominance 0.35-0.75, masses median 5, range median 52
    n = m["negative"]; s["negative_space"] = (1.0 if n["share"] > 0.3 else 0.5) * (1.0 - min(0.5, 0.25 * cnt("EQUAL_AIR"))) * min(1.0, n["largest"] / 0.4)
    s["overlap_clarity"] = 1.0 - min(1.0, 0.45 * cnt("OVERLAP_MERGE"))
    s["crops"] = 1.0 - min(1.0, 0.22 * cnt("CROP_AT_JOINT", "CROP_SLIVER", "TANGENT", "TANGENT_FRAME", "SKEWER", "HIDDEN_EDGE"))
    s["narrative"] = m["narrative"]["score"]
    s["depth"] = min(1.0, m["depth"]["n_planes"] / 3.5) * (1.0 if m["depth"]["overlapping_pairs"] else 0.7)
    w = weights(goals); total = sum(s[c] * w[c] for c in CRITERIA) / sum(w.values())
    return {"criteria": {c: round(s[c], 3) for c in CRITERIA}, "total": round(float(total), 3), "weights": {c: round(w[c], 2) for c in CRITERIA}}


def weights(goals):
    w = {c: 1.0 for c in CRITERIA}
    for g, wt in (goals or {}).items():
        for c, k in GOAL_WEIGHTS.get(g, {}).items(): w[c] *= 1 + (k - 1) * min(5, float(wt)) / 3
    return w


def distance(cand_a, cand_b):
    a, b = cand_a["measure"], cand_b["measure"]; la, lb = np.asarray(cand_a["_small"]), np.asarray(cand_b["_small"])
    rms = _rms_registered(la, lb)
    ma, mb = cand_a["_sub"], cand_b["_sub"]; iou = _iou_aligned(ma, mb)
    fa, fb = a["framing"], b["framing"]
    focal = math.hypot((fa.get("head_x") or 0) - (fb.get("head_x") or 0), (fa.get("eye_y") or 0) - (fb.get("eye_y") or 0)) if fa and fb else 0.0
    knobs = knob_diff(cand_a["staging"], cand_b["staging"])
    identical = rms < SAME_RMS and iou > SAME_IOU
    flip_iou = _iou_aligned(ma, mb[:, ::-1])
    mirrored = (not identical) and flip_iou > 0.8 and focal > 0.06          # the same picture flipped: a real choice, not a new composition
    value_only = (not identical) and iou > 0.85 and focal < 0.06 and rms >= MATERIAL_RMS   # same drawing, a different value plan
    material = (not identical) and (not mirrored) and (rms >= MATERIAL_RMS or iou <= MATERIAL_IOU or focal >= MATERIAL_FOCAL)
    kind = "identical" if identical else "mirror" if mirrored else "value_only" if value_only else "composition" if material else "minor"
    return {"a": cand_a["id"], "b": cand_b["id"], "rms_registered": round(rms, 3), "iou": round(iou, 3), "flip_iou": round(flip_iou, 3), "focal_shift": round(focal, 3), "knobs": knobs, "identical": identical, "material": material, "kind": kind}


def _rms_registered(a, b, reach=0.2, step=2):
    """L* difference after the best whole-picture slide (up to `reach` of the width and height): what remains is recomposition, not repositioning"""
    h, w = a.shape; best = None; da = int(w * reach); dy = int(h * reach)
    for sx in range(-da, da + 1, step):
        for sy in range(-dy, dy + 1, step):
            x0, x1 = max(0, sx), min(w, w + sx); y0, y1 = max(0, sy), min(h, h + sy)
            if x1 - x0 < w // 2 or y1 - y0 < h // 2: continue
            v = np.mean(((a[y0:y1, x0:x1] - b[y0 - sy:y1 - sy, x0 - sx:x1 - sx]) / 100.0) ** 2)
            if best is None or v < best: best = v
    return float(np.sqrt(best)) if best is not None else float(np.sqrt(np.mean(((a - b) / 100.0) ** 2)))


def _iou_aligned(a, b):
    """IoU of two masks after moving b's centre of mass onto a's (whole pixels)"""
    if not a.any() or not b.any(): return 1.0 if not a.any() and not b.any() else 0.0
    ca, cb = ndi.center_of_mass(a), ndi.center_of_mass(b); shift = (int(round(ca[0] - cb[0])), int(round(ca[1] - cb[1])))
    moved = np.roll(b, shift, axis=(0, 1))
    return float((a & moved).sum() / max(1, (a | moved).sum()))


def distinct_set(cands, pairs):
    """the largest group found greedily in which every pair is a different composition (mirrors, value-only and minor variants do not count)"""
    ok = {frozenset((p["a"], p["b"])) for p in pairs if p["kind"] == "composition"}; best = []
    ids = [c["id"] for c in cands]
    for seed in ids:
        grp = [seed]
        for i in ids:
            if i not in grp and all(frozenset((i, g)) in ok for g in grp): grp.append(i)
        if len(grp) > len(best): best = grp
    return best


def rank(cands, goals):
    """FAILs never win; among the rest the highest total first. Returned with the reasons a candidate lost, so the choice can be reviewed."""
    rows = []
    for c in cands:
        sc = c["score"]; fails = [p for p in c["measure"]["problems"] if p["severity"] == "FAIL"]
        rows.append({"id": c["id"], "total": sc["total"], "disqualified": bool(fails), "fails": [p["code"] for p in fails], "warn": sorted({p["code"] for p in c["measure"]["problems"] if p["severity"] == "WARN"}), "criteria": sc["criteria"]})
    rows.sort(key=lambda r: (r["disqualified"], -r["total"], r["id"]))
    return rows


# ===================================================================== the sidecar store (versioned JSON beside the log)
def _validate(d):
    p = []
    for k in ("candidates", "decisions", "looks"):
        if not isinstance(d.get(k), (list, dict)): p.append({"code": "EXPLORE_BAD", "where": k, "detail": "missing", "fix": "rebuild", "severity": "FAIL"})
    return p


def store(doc): return BR.Store(doc, "explore", "easel_explore", SCHEMA, _validate)


def _blank(doc, b, ad, W, H, out):
    return {"easel_explore": SCHEMA, "revision": 0, "brief_title": b.get("title"), "W": W, "H": H, "out": out, "base_head": Doc(doc).head, "base_branch": Doc(doc).branch, "goals": b.get("goals") or {}, "candidates": [], "decisions": [], "looks": [], "studies": [], "scene": None, "loosen": []}


def _load_brief(path_or_doc):
    if os.path.isdir(path_or_doc): return BR.load(path_or_doc)
    return BR.normalize(json.load(open(path_or_doc)))


def _load_ad(direction, b, doc=None):
    if direction: return ADR._load_any(direction, ADR.load) if hasattr(ADR, "_load_any") else json.load(open(direction))
    return ADR.derive(b)


def _cand_record(c):
    return {k: c[k] for k in ("id", "branch", "staging", "ops", "info", "measure", "score", "origin", "pngs") if k in c}


def build_candidate(tdoc, b, ad, scene, stg, W, H, origin, keep_arrays=True):
    """staging -> ops -> branch -> measurements. Everything visible came through OPS.apply."""
    ops, info = compile_staging(b, ad, scene, stg, W, H)
    branch = f"cand/{stg['id']}"
    if branch in tdoc.refs["branches"]: raise BadOp(f"candidate '{stg['id']}' already exists", "pick another id")
    st = _apply(tdoc, branch, ops)
    m = measure(st, scene, info, stg, W, H)
    c = {"id": stg["id"], "branch": branch, "staging": stg, "ops": ops, "info": info, "measure": m, "origin": origin}
    if keep_arrays:
        ids, names, geoms, parts, k, size = id_map(st, W, H)
        subj = [names.index(s["id"]) for s in scene["subjects"] if s["id"] in names]
        c["_sub"] = np.isin(ids, subj) if subj else np.zeros_like(ids, bool)
        c["_small"] = _L(st, (96, max(2, round(96 * H / W))))
    return c, st


def run(doc_path, brief_src, direction=None, n=6, out=None, loosen=(), goals=None):
    """the first exploration of a drawing: N alternatives from one brief. Returns the verdict with the sheets to read."""
    b = _load_brief(brief_src); ad = _load_ad(direction, b)
    if not os.path.isdir(doc_path):
        os_ = BR.output_spec(b); doc_path = Doc.create(doc_path, os_["w"], os_["h"], ppu=os_["ppu"], seed=1, note=b.get("title", "")).path
    spec = BR.output_spec(b); W, H = spec["w"], spec["h"]; loosen = tuple(loosen or ())
    scene = read_scene(b, ad); out = out or os.path.join(doc_path, "explore"); os.makedirs(out, exist_ok=True)
    tdoc = _thumb_doc(doc_path, W, H)
    S = {"doc": doc_path, "b": b, "ad": ad, "scene": scene, "tdoc": tdoc, "W": W, "H": H, "out": out, "goals": goals or b.get("goals") or {}}
    cands = []; rejected = []
    proposals, blocked = propose(b, ad, scene, n=n + 2, loosen=loosen)
    for stg in proposals:
        if f"cand/{stg['id']}" in tdoc.refs["branches"]: raise BadOp(f"candidate '{stg['id']}' already exists in this document", "this document already has an exploration; use study or branch, or start a new document")
        c, st = build_candidate(tdoc, b, ad, scene, stg, W, H, origin="propose")
        c["score"] = score(c["measure"], S["goals"])
        same = next((o for o in cands if distance(c, o)["identical"]), None)
        if same is not None:
            rejected.append({"id": c["id"], "why": f"effectively identical to {same['id']}", "distance": distance(c, same)}); continue
        cands.append(c)
    cands = cands[:max(n, 4)]
    S["cands"] = cands
    pair = [distance(a, c) for i, a in enumerate(cands) for c in cands[i + 1:]]
    ranking = rank(cands, S["goals"])
    material = sum(1 for p in pair if p["kind"] == "composition"); identical = [p for p in pair if p["identical"]]
    kinds = {k: sum(1 for p in pair if p["kind"] == k) for k in ("composition", "value_only", "mirror", "minor", "identical")}
    distinct = distinct_set(cands, pair)
    write_sheets(S, cands, ranking, "alternatives")
    _write_session_files(doc_path, b, ad)
    data = _blank(doc_path, b, ad, W, H, out); data.update(scene={k: v for k, v in scene.items()}, loosen=list(loosen), candidates=[_cand_record(c) for c in cands], dropped=rejected, blocked=blocked, comparison={"pairs": pair, "kinds": kinds, "distinct": distinct, "material_pairs": material, "pairs_total": len(pair), "identical": identical}, ranking=ranking, sheets=S.get("sheets"), direction=direction, goals=S["goals"])
    stored = store(doc_path).save(data, note=f"explored {len(cands)} alternatives")
    probs = [dict(p, where=f"{c['id']}: {p['where']}") for c in cands for p in c["measure"]["problems"] if p["severity"] == "FAIL"]
    if len(distinct) < 4: probs.append(_problem("FEW_DISTINCT", "alternatives", f"only {len(distinct)} genuinely different compositions ({distinct}); the rest are mirrors, value changes or small moves. {len(blocked)} strategies are blocked by what the brief binds", "loosen a bound field (--loosen camera.shot) or accept a narrower exploration"))
    return {"tool": "easel.explore", "result": "FAIL" if len(cands) < 2 or not material else "WARN" if len(distinct) < 4 else "PASS", "doc": doc_path, "alternatives": [c["id"] for c in cands], "dropped_identical": rejected, "blocked_by_brief": blocked, "ranking": ranking,
            "material_pairs": f"{material}/{len(pair)}", "pair_kinds": kinds, "distinct_compositions": distinct, "sheets": S["sheets"], "problems": probs, "revision": stored["revision"], "next_actions": [f"Read {S['sheets']['alternatives']}", f"explore.py looked {doc_path} --sheet {S['sheets']['alternatives']} --saw 'what you saw'", f"explore.py select {doc_path} {ranking[0]['id']} --rationale '...'"]}


# ===================================================================== sheets (equal scale: the same pixels per drawing unit, always)
def _render_cand(c, W, H):
    tdoc = c["_tdoc"]; st = tdoc.state(tdoc.resolve(c["branch"])); return st


def _bg(st): return LK.PAPER


def _panels(st, W, H, read=READ_PX):
    pm = R.composite(st); img = R.to_image(pm, LK.PAPER).convert("RGB")
    ids, names, _, _, k, size = id_map(st, W, H)
    sub = [names.index(n) for n in names[1:] if n not in ("sky", "skyline", "windows", "wall", "ground", "garden", "sill", "roof", "fg_edge", "bars")]
    m = np.isin(ids, sub) if sub else np.zeros_like(ids, bool)
    sil = Image.fromarray(np.where(m, 28, 232).astype(np.uint8)).convert("RGB")
    L = LK.lstar(R.flat_rgb(pm, np.asarray(pen._hex(LK.PAPER))))
    q = np.digitize(L, [35, 68]); pal = np.array([[34, 34, 40], [128, 128, 132], [224, 224, 216]], np.uint8); value = Image.fromarray(pal[q])     # the same bands as `look value`
    s = read / max(img.size); small = img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))), Image.LANCZOS)
    return img, sil, value, small


def write_sheets(S, cands, ranking, name):
    """cards side by side; every card the same size and every drawing at the same scale"""
    W, H = S["W"], S["H"]; tdoc = S["tdoc"]; out = S["out"]; cols = 3 if len(cands) >= 3 else len(cands)
    rows = {r["id"]: r for r in ranking}
    tw = THUMB_LONG if W >= H else int(THUMB_LONG * W / H); th = round(tw * H / W); side = tw // 2
    cards = []; thumbs = []
    for c in cands:
        st = tdoc.state(tdoc.resolve(c["branch"])); img, sil, value, small = _panels(st, W, H)
        r = rows[c["id"]]; pngs = {}
        for tag, im in (("thumb", img), ("silhouette", sil), ("value", value), ("read", small)):
            p = os.path.join(out, f"{c['id']}_{tag}.png"); R.save_png(im, p); pngs[tag] = p
        c["pngs"] = pngs
        ct = Image.new("RGB", (tw + round((th - 8) // 3 * W / H) + 18, th + 96), (24, 22, 28))
        ct.paste(img.resize((tw, th), Image.LANCZOS), (6, 6))
        for j, (im, lab) in enumerate(((sil, "silhouette"), (value, "3 values"), (small, f"read at {READ_PX}px"))):
            ph = (th - 8) // 3; pw = round(ph * W / H); yy = 6 + j * (ph + 4); ct.paste(LK.label(im.resize((pw, ph), Image.LANCZOS), lab, 10), (tw + 12, yy))
        d = ImageDraw.Draw(ct); f = LK._font(13)
        d.text((8, th + 12), f"{c['id']}  total {r['total']:.3f}{'  DISQUALIFIED ' + ','.join(r['fails']) if r['disqualified'] else ''}", fill=(240, 236, 228), font=f)
        d.text((8, th + 30), (c["staging"].get("idea") or "")[:58], fill=(190, 186, 178), font=LK._font(11))
        mm = c["measure"]; fr = mm["framing"]
        d.text((8, th + 46), f"{c['staging']['shot']} {c['staging']['angle']} {c['staging']['gesture']} {c['staging']['value_plan']}"[:60], fill=(190, 186, 178), font=LK._font(11))
        d.text((8, th + 62), ("head %.2f,%.2f  hz %.2f  subj %.3f  focal %.2f" % (fr.get("head_x") or 0, fr.get("eye_y") or 0, mm["horizon_y"], mm["subject_share"], mm["focal_hierarchy"]["ratio_to_next"]))[:60], fill=(190, 186, 178), font=LK._font(11))
        d.text((8, th + 78), ("warn: " + ",".join(r["warn"]) if r["warn"] else "no warnings")[:60], fill=(232, 192, 120) if r["warn"] else (150, 200, 150), font=LK._font(11))
        cards.append(ct); thumbs.append(LK.label(img, c["id"], 12))
    sheet = LK.grid(cards, cols=min(cols, 3)); p1 = os.path.join(out, f"{name}.png"); R.save_png(sheet, p1)
    plain = LK.grid([im for im in thumbs], cols=len(thumbs) if len(thumbs) <= 3 else 3); p2 = os.path.join(out, f"{name}_equal_scale.png"); R.save_png(plain, p2)
    at = at_size_sheet(S, cands, name)
    S["sheets"] = {"alternatives": p1, "equal_scale": p2, "at_size": at["png"], "at_size_scale": at["scale"], "at_size_each": at["each"]}
    return S["sheets"]


def at_size_sheet(S, cands, name):
    """replay each alternative's ops at the intended output size (a scratch document at the target's ppu) and put them on one sheet at one scale. Each is also saved alone at true size."""
    W, H = S["W"], S["H"]; target = BR.output_spec(S["b"])["target_px"]; each = []; out = S["out"]
    k = float(target) / max(W, H); imgs = []
    for c in cands:
        d = os.path.join(out, f"_size_{c['id']}.easel")
        if os.path.exists(d): shutil.rmtree(d)
        Doc.create(d, W, H, ppu=k, seed=1)
        dd = Doc(d); st = _apply(dd, "main", c["ops"])
        img = R.to_image(R.composite(st), LK.PAPER).convert("RGB"); p = os.path.join(out, f"{c['id']}_at_size.png"); R.save_png(img, p); each.append(p); imgs.append((c["id"], img))
        shutil.rmtree(d)
    cols = min(3, len(imgs)); w0 = imgs[0][1].width; cap = 640 / w0
    scale = min(1.0, cap); ims = [LK.label(im.resize((round(im.width * scale), round(im.height * scale)), Image.LANCZOS) if scale < 1 else im, f"{cid}  at {scale:.2f}x", 12) for cid, im in imgs]
    png = os.path.join(out, f"{name}_at_size.png"); R.save_png(LK.grid(ims, cols=cols), png)
    return {"png": png, "scale": round(scale, 3), "each": each, "target_px": target}


# ===================================================================== sessions: reopen, study, branch, look, select
def _reopen(doc_path):
    if not store(doc_path).exists(): raise BadOp(f"{doc_path} has no exploration", "run: explore.py run BRIEF.json --doc DOC")
    data = store(doc_path).load(); b = BR.load(doc_path) if BR.store(doc_path).exists() else None
    spec_b = None
    p = data.get("brief_src")
    tdoc = Doc(os.path.join(doc_path, "explore_thumbs.easel"))
    return data, tdoc


def _session(doc_path):
    data, tdoc = _reopen(doc_path)
    b, ad = _scene_b(data, doc_path)
    return {"doc": doc_path, "data": data, "tdoc": tdoc, "b": b, "ad": ad, "scene": data["scene"], "W": data["W"], "H": data["H"], "out": data["out"], "goals": data["goals"]}


def _scene_b(data, doc_path):
    """the brief and art direction that the session was run from (stored beside it: an edited brief must not rewrite old alternatives)"""
    return json.load(open(os.path.join(doc_path, "explore_brief.json"))), json.load(open(os.path.join(doc_path, "explore_direction.json")))


def _save(doc_path, data, note):
    return store(doc_path).save(data, note=note)


def _live(c, S):
    tdoc = S["tdoc"]; st = tdoc.state(tdoc.resolve(c["branch"]))
    ids, names, _, _, _, _ = id_map(st, S["W"], S["H"])
    subj = [names.index(s["id"]) for s in S["scene"]["subjects"] if s["id"] in names]
    c = dict(c); c["_sub"] = np.isin(ids, subj) if subj else np.zeros_like(ids, bool); c["_small"] = _L(st, (96, max(2, round(96 * S["H"] / S["W"])))); return c, st


def _find(data, cid):
    c = next((x for x in data["candidates"] if x["id"] == cid), None)
    if c is None: raise BadOp(f"no candidate '{cid}'", "use `explore.py list DOC`")
    return c


def study(doc_path, base, knob, values, name=None):
    """one-variable study: every value of one knob, everything else copied from `base` (verified); a sheet and the problem codes each value leaves"""
    S = _session(doc_path); data = S["data"]; b0 = _find(data, base)
    if knob not in KNOBS: raise BadOp(f"unknown knob '{knob}'", f"one of {', '.join(KNOBS)}")
    cands = [_live(b0, S)[0]]; cands[0]["score"] = b0["score"]; made = [base]
    for v in values:
        cid = f"{base}__{knob}_{str(v).replace('.', 'p')}"
        if cid in [x["id"] for x in data["candidates"]]: cands.append(_live(_find(data, cid), S)[0]); continue
        s = dict(b0["staging"], id=cid, name=cid, idea=f"{knob} = {v} (one-variable study of {base})"); s[knob] = v
        if set(knob_diff(s, b0["staging"])) - {knob}: raise BadOp("study changed more than one knob", "internal error")
        c, st = build_candidate(S["tdoc"], S["b"], S["ad"], S["scene"], s, S["W"], S["H"], origin=f"study:{knob}")
        c["score"] = score(c["measure"], S["goals"]); data["candidates"].append(_cand_record(c)); cands.append(c); made.append(cid)
    ranking = rank(cands, S["goals"])
    S["out"] = os.path.join(data["out"], f"study_{base}_{knob}"); os.makedirs(S["out"], exist_ok=True)
    sheets = write_sheets(S, cands, ranking, name or "study")
    base_codes = {p["code"] for p in b0["measure"]["problems"]}
    rows = [{"value": c["staging"].get(knob), "id": c["id"], "problems": sorted({p["code"] for p in c["measure"]["problems"]}), "fixed": sorted(base_codes - {p["code"] for p in c["measure"]["problems"]}), "total": c["score"]["total"]} for c in cands]
    identical = [distance(a, c) for i, a in enumerate(cands) for c in cands[i + 1:] if distance(a, c)["identical"]]
    rec = {"base": base, "knob": knob, "values": list(values), "rows": rows, "sheet": sheets["alternatives"], "identical": identical, "only_changed": knob}
    data["studies"].append(rec); stored = _save(doc_path, data, f"study of {knob} on {base}")
    return {"tool": "easel.explore", "result": "PASS", "study": rec, "sheets": sheets, "revision": stored["revision"], "problems": [], "next_actions": [f"Read {sheets['alternatives']}"]}


DOMAINS = {"framing": ("shot", "scale", "subject_x"), "pose": ("gesture",), "expression": ("expression",), "lighting": ("light", "value_plan"), "palette": ("palette",), "design": ("wind", "ghost_depth", "fg")}


def branch_domain(doc_path, base, domain, value):
    """an alternative in one named domain (framing, pose, expression, lighting, palette, design), everything else inherited. The brief's bindings still apply."""
    if domain not in DOMAINS: raise BadOp(f"unknown domain '{domain}'", f"one of {', '.join(DOMAINS)}")
    S = _session(doc_path); data = S["data"]; b0 = _find(data, base); changes = value if isinstance(value, dict) else {DOMAINS[domain][0]: value}
    extra = set(changes) - set(DOMAINS[domain])
    if extra: raise BadOp(f"{sorted(extra)} are not in the {domain} domain", f"{domain} owns {DOMAINS[domain]}")
    text = " ".join(str(v) for v in changes.values())
    for ent in {p.get("entity") for p in S["b"]["prohibitions"]} | {None}:    # each prohibition is scoped to an entity, and the change could touch any of them
        refusal = BR.check_change(S["b"], entity=ent, text=text, attrs=tuple(changes))
        if not refusal["allowed"]: raise BadOp(f"branch refused: {refusal['detail']}", refusal["fix"])
    tag = "_".join(str(v).replace(".", "p").replace(" ", "-") for v in changes.values())[:40]
    cid = f"{domain}__{tag}__{base}"
    if cid in [x["id"] for x in data["candidates"]]: return {"tool": "easel.explore", "result": "PASS", "id": cid, "problems": [], "note": "already exists"}
    s = hold(dict(b0["staging"], id=cid, name=cid, idea=f"{domain}: {changes} (from {base})", **changes), S["b"], S["scene"], data.get("loosen", []))
    c, st = build_candidate(S["tdoc"], S["b"], S["ad"], S["scene"], s, S["W"], S["H"], origin=f"branch:{domain}")
    c["score"] = score(c["measure"], S["goals"]); data["candidates"].append(_cand_record(c)); stored = _save(doc_path, data, f"branch {domain} from {base}")
    d = distance(_live(c, S)[0], _live(b0, S)[0])
    probs = []
    if d["identical"]: probs.append(_problem("IDENTICAL_ALTERNATIVE", cid, f"branch is effectively identical to {base} (registered rms {d['rms_registered']}, IoU {d['iou']})", "the change does not show at this framing; change the shot or drop the branch"))
    for p in c["measure"]["problems"]:
        if p["severity"] == "FAIL": probs.append(p)
    return {"tool": "easel.explore", "result": "FAIL" if any(p["severity"] == "FAIL" for p in probs) else "WARN" if probs else "PASS", "id": cid, "branch": c["branch"], "distance": d, "held": s["held"], "mandatory": c["measure"]["mandatory"], "problems": probs, "revision": stored["revision"]}


def sheet(doc_path, ids=None, name="compare"):
    S = _session(doc_path); data = S["data"]; ids = ids or [c["id"] for c in data["candidates"] if c["origin"] == "propose"]
    cands = [dict(_live(_find(data, i), S)[0]) for i in ids]
    for c in cands: c["score"] = _find(data, c["id"])["score"]
    ranking = rank(cands, S["goals"]); return write_sheets(S, cands, ranking, name)


def looked(doc_path, sheet_png, saw, ids=None):
    """record that a sheet was actually read and what it showed. select refuses without a look at the current thumbnails."""
    if not os.path.isfile(sheet_png): raise BadOp(f"no sheet at {sheet_png}", "write it first: explore.py sheet DOC")
    if not (saw or "").strip() or len(saw.strip()) < 20: raise BadOp("describe what you saw (at least a sentence)", "--saw 'the figure reads, but the horizon cuts the neck'")
    S = _session(doc_path); data = S["data"]; ids = ids or [c["id"] for c in data["candidates"] if c["origin"] == "propose"]
    data["looks"].append({"sheet": os.path.abspath(sheet_png), "sha1": hashlib.sha1(open(sheet_png, "rb").read()).hexdigest()[:16], "saw": saw.strip(), "ids": ids, "heads": {i: S["tdoc"].resolve(_find(data, i)["branch"]) for i in ids}})
    stored = _save(doc_path, data, "recorded a look at a sheet")
    return {"tool": "easel.explore", "result": "PASS", "looks": len(data["looks"]), "revision": stored["revision"], "problems": [], "next_actions": [f"explore.py select {doc_path} CID --rationale '...'"]}


def _has_look(data, cid, tdoc):
    head = tdoc.resolve(_find(data, cid)["branch"])
    return next((l for l in reversed(data["looks"]) if cid in l["ids"] and l["heads"].get(cid) == head and os.path.exists(l["sheet"])), None)


def promote(doc_path, data, c, tdoc):
    """write the chosen thumbnail's own ops into the real drawing, on branch composition/CID from the point the exploration began: an ordinary editable drawing, no raster"""
    d = Doc(doc_path); name = f"composition/{c['id']}"
    if name not in d.refs["branches"]:
        _apply(d, name, c["ops"], from_op=data["base_head"])
    d.refs["head"] = name; d.save_refs()
    return Doc(doc_path)


def _verify(S, c, doc):
    """the promoted drawing, seen at thumbnail scale, must be the thumbnail: the promotion keeps the composition"""
    st = doc.state(); W, H = S["W"], S["H"]; size = (240, max(2, round(240 * H / W)))
    tdoc = S["tdoc"]; sta = tdoc.state(tdoc.resolve(c["branch"]))
    La, Lb = _L(sta, size), _L(st, size); rms = float(np.sqrt(np.mean(((La - Lb) / 100) ** 2)))
    ops_ok = [r["op"] for r in doc.chain()][-len(c["ops"]):] == c["ops"]
    return {"rms_vs_thumbnail": round(rms, 4), "ops_identical": bool(ops_ok), "items": sum(len(L.items) for L in st.layers if L.kind == "vector")}


def select(doc_path, cid, rationale, reconsidered=False):
    """adopt one alternative. Needs a recorded look at its current thumbnail and a rationale; the rest stay as branches, ranked and retrievable."""
    if not (rationale or "").strip(): raise BadOp("select needs a rationale", "--rationale 'why this one'")
    S = _session(doc_path); data = S["data"]; c = _find(data, cid)
    look = _has_look(data, cid, S["tdoc"])
    if look is None: raise BadOp(f"no recorded look at '{cid}' as it is now", "Read a sheet with it, then: explore.py looked DOC --sheet PNG --saw '...'")
    if any(p["severity"] == "FAIL" for p in c["measure"]["problems"]): raise BadOp(f"'{cid}' is missing mandatory content", "; ".join(p["detail"] for p in c["measure"]["problems"] if p["severity"] == "FAIL"))
    d = promote(doc_path, data, c, S["tdoc"]); v = _verify(S, c, d)
    if not v["ops_identical"] or v["rms_vs_thumbnail"] > 0.02: raise BadOp(f"promotion did not reproduce the thumbnail ({v})", "the engine changed since the thumbnail was made: re-run the exploration")
    data["decisions"].append({"chosen": cid, "rationale": rationale.strip(), "reconsidered": reconsidered, "look": look["sheet"], "saw": look["saw"], "branch": d.branch, "head": d.head, "verify": v,
                              "rejected": [{"id": x["id"], "total": x["score"]["total"]} for x in data["candidates"] if x["id"] != cid]})
    stored = _save(doc_path, data, f"selected {cid}")
    return {"tool": "easel.explore", "result": "PASS", "chosen": cid, "branch": d.branch, "doc_head": d.head, "verify": v, "rejected": len(data["decisions"][-1]["rejected"]), "revision": stored["revision"], "problems": []}


def rollback(doc_path):
    """back to where the exploration began, or to the previous decision; only the branch pointer moves"""
    data = store(doc_path).load(); d = Doc(doc_path)
    if len(data["decisions"]) >= 2:
        prev = data["decisions"][-2]; d.refs["head"] = prev["branch"]; d.save_refs(); to = prev["branch"]
    else:
        d.refs["head"] = data["base_branch"]; d.save_refs(); to = data["base_branch"]
    data["decisions"].append({"chosen": None, "rationale": "rolled back", "branch": to, "head": Doc(doc_path).head})
    stored = _save(doc_path, data, "rollback")
    return {"tool": "easel.explore", "result": "PASS", "branch": to, "head": Doc(doc_path).head, "problems": [], "revision": stored["revision"]}


def listing(doc_path):
    data = store(doc_path).load()
    return {"tool": "easel.explore", "result": "PASS", "candidates": [{"id": c["id"], "origin": c["origin"], "total": c["score"]["total"], "warn": sorted({p["code"] for p in c["measure"]["problems"]})} for c in data["candidates"]], "ranking": data.get("ranking"), "decisions": data["decisions"], "looks": len(data["looks"]), "comparison": data.get("comparison", {}).get("material_pairs"), "problems": []}


def show(doc_path, cid):
    c = _find(store(doc_path).load(), cid); m = c["measure"]
    return {"tool": "easel.explore", "result": "PASS", "id": cid, "staging": c["staging"], "framing": m["framing"], "mandatory": m["mandatory"], "focal": m["focal_hierarchy"], "negative": m["negative"], "overlaps": m["overlaps"], "depth": m["depth"], "narrative": m["narrative"], "score": c["score"], "problems": m["problems"], "next_actions": [f"Read {c.get('pngs', {}).get('thumb')}"] if c.get("pngs") else []}


def _write_session_files(doc_path, b, ad):
    json.dump(b, open(os.path.join(doc_path, "explore_brief.json"), "w"), indent=1)
    json.dump(ad, open(os.path.join(doc_path, "explore_direction.json"), "w"), indent=1)


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(prog="explore.py"); sp = p.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run"); r.add_argument("brief"); r.add_argument("--doc", required=True); r.add_argument("--direction"); r.add_argument("--n", type=int, default=6); r.add_argument("--out"); r.add_argument("--loosen", default="")
    r = sp.add_parser("study"); r.add_argument("doc"); r.add_argument("--base", required=True); r.add_argument("--knob", required=True); r.add_argument("--values", required=True)
    r = sp.add_parser("branch"); r.add_argument("doc"); r.add_argument("--base", required=True); r.add_argument("--domain", required=True); r.add_argument("--value", required=True)
    r = sp.add_parser("sheet"); r.add_argument("doc"); r.add_argument("--ids", default="")
    r = sp.add_parser("looked"); r.add_argument("doc"); r.add_argument("--sheet", required=True); r.add_argument("--saw", required=True); r.add_argument("--ids", default="")
    r = sp.add_parser("select"); r.add_argument("doc"); r.add_argument("cid"); r.add_argument("--rationale", required=True)
    r = sp.add_parser("reconsider"); r.add_argument("doc"); r.add_argument("cid"); r.add_argument("--rationale", required=True)
    r = sp.add_parser("rollback"); r.add_argument("doc")
    r = sp.add_parser("list"); r.add_argument("doc")
    r = sp.add_parser("show"); r.add_argument("doc"); r.add_argument("cid")
    a = p.parse_args(argv)
    if getattr(a, "doc", None) and not a.doc.rstrip("/").endswith(".easel"): a.doc = a.doc.rstrip("/") + ".easel"      # `new` accepts NAME or NAME.easel; so does this
    try:
        if a.cmd == "run":
            v = run(a.doc, a.brief, direction=a.direction, n=a.n, out=a.out, loosen=[x for x in a.loosen.split(",") if x])
        elif a.cmd == "study":
            vals = [json.loads(x) if x[0] in "-0123456789tfn\"[{" else x for x in a.values.split(",")]
            v = study(a.doc, a.base, a.knob, vals)
        elif a.cmd == "branch":
            val = a.value
            try: val = json.loads(val)
            except ValueError: pass
            v = branch_domain(a.doc, a.base, a.domain, val)
        elif a.cmd == "sheet": v = {"tool": "easel.explore", "result": "PASS", "sheets": sheet(a.doc, [x for x in a.ids.split(",") if x] or None), "problems": []}
        elif a.cmd == "looked": v = looked(a.doc, a.sheet, a.saw, [x for x in a.ids.split(",") if x] or None)
        elif a.cmd == "select": v = select(a.doc, a.cid, a.rationale)
        elif a.cmd == "reconsider": v = select(a.doc, a.cid, a.rationale, reconsidered=True)
        elif a.cmd == "rollback": v = rollback(a.doc)
        elif a.cmd == "list": v = listing(a.doc)
        elif a.cmd == "show": v = show(a.doc, a.cid)
    except BadOp as e:
        print(json.dumps({"tool": "easel.explore", "result": "FAIL", "problems": [{"code": "EXPLORE", "where": a.cmd, "detail": str(e), "fix": getattr(e, "fix", ""), "severity": "FAIL"}]}, indent=1)); return 2
    print(json.dumps(v, indent=1, default=str)); return 1 if v.get("result") == "FAIL" else 0


if __name__ == "__main__":
    sys.exit(main())
