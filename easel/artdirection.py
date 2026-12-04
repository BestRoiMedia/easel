#!/usr/bin/env python3
"""easel art direction: machine-readable decisions for a brief, as relationships rather than studio names (SPEC section 3).

"Beautiful anime scene" becomes shape families, proportion ranges, feature treatments, line ratios, value limits, colour roles and a
saturation hierarchy, material tables, background and focal rules. Every number is a record {value, range, src, prov, n}, where prov is
measured, book or estimated, so a later phase can tell a book's measurement from our guess. derive() also writes `decisions`, the
chain from the brief to each choice. Replay never reads this file.

  NAME.easel/artdirection.json             the current direction, {"easel_artdirection": 1, "revision": N, ...}
  NAME.easel/artdirection.history.jsonl    every saved revision

Python API:
  derive(brief, previous=None) -> ad     keeps edits and references made on `previous`
  validate(ad) -> [problem]              load(doc) / save(doc, ad) / history(doc)
  edit(ad, path, value, why, source)     an edit is locked: re-deriving keeps it
  annotate_reference(ad, path, purpose, take, ignore=..., region=...)
  query(ad, name, ...)                   figure_spec, weights_op, value_limits, saturation_ceiling, material, detail_budget, omissions, references, rules, features, palette_seed
  check_picture(ad, rgb, masks=None)     declared limits against a picture; verdicts differ between directions
  compare({name: ad}) -> table           the decisions side by side

CLI: python3 artdirection.py derive BRIEF-FILE-or-DOC [--out FILE] | validate FILE-or-DOC | compare BRIEF... | check FILE-or-DOC IMAGE
Sources are paths under _research/How-to-draw-books/ unless they name an easel module. tests/test_brief.py re-reads DATA and
fails if a measured constant here stops matching its file.
"""
import copy, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import brief as BR  # noqa: E402
from core import BadOp  # noqa: E402

SCHEMA = 1
PROVENANCE = ("measured", "book", "estimated")
SECTIONS = ("shape_language", "character_rules", "subjects", "line", "edges", "value", "colour", "materials", "background", "focal", "staging", "references")
VALUE_KEYS = ("low", "mid_low", "mid", "mid_high", "high")
# Art direction describes relationships. A name in a direction carries no decision a builder can apply, so validate refuses it.
NAME_ONLY = ("ghibli", "miyazaki", "disney", "pixar", "dreamworks", "shinkai", "kyoani", "kyoto animation", "ufotable", "toei", "mappa", "cartoon saloon", "moebius", "mignola", "frazetta")


def _n(value, src, prov="measured", n=None, lo=None, hi=None, note=None):
    d = {"value": value, "range": [value if lo is None else lo, value if hi is None else hi], "src": src, "prov": prov}
    if n is not None: d["n"] = n
    if note: d["note"] = note
    return d


def _is_num(x): return isinstance(x, dict) and "value" in x and "range" in x and "prov" in x


def _lerp(a, b, t): return a + (b - a) * max(0.0, min(1.0, t))


def _r(x, k=3): return round(float(x), k)


# ---- proportion families, in head heights. Characters: DATA/characters/bodies.json stats (medians, standing level figures).
_BODY = "DATA/characters/bodies.json stats"
_COMIC = "DATA/comics/proportions.json groups"
_MANGA = "DATA/manga_big/bodies.json"
FAMILIES = {
    "realistic": {"heads": _n(7.83, f"{_BODY} realistic|m|standing", n=5, lo=6.86, hi=9.02), "shoulder": _n(1.47, f"{_BODY} realistic|m|standing", n=5, lo=1.06, hi=1.54),
                  "hip": _n(1.28, f"{_BODY} realistic|m|standing", n=5, lo=1.08, hi=1.54), "leg_fraction": _n(0.52, f"{_BODY} realistic|m|standing", n=5, lo=0.49, hi=0.52), "styles": ("real", "hero"), "ratio": "1:2:3"},
    "comic_heroic": {"heads": _n(8.166, f"{_COMIC} f_ideal_front", n=5, lo=7.625, hi=8.367), "shoulder": _n(1.23, f"{_COMIC} f_ideal_front, m 1.55 in comic_preset_for_easel", n=5, lo=1.194, hi=1.55),
                     "hip": _n(1.596, f"{_COMIC} f_ideal_front", n=3, lo=1.5, hi=1.669), "leg_fraction": _n(0.5, f"{_COMIC} f_ideal_front", n=5, lo=0.492, hi=0.507), "styles": ("real", "hero"), "ratio": "8 heads"},
    "anime_adult": {"heads": _n(7.42, f"{_BODY} anime|f|standing", n=3, lo=6.16, hi=7.75), "shoulder": _n(0.93, f"{_BODY} anime|f|standing", n=5, lo=0.75, hi=1.38),
                    "hip": _n(0.66, f"{_BODY} anime|m|standing", n=4, lo=0.61, hi=0.94), "leg_fraction": _n(0.44, f"{_BODY} anime|m|standing", n=6, lo=0.36, hi=0.54), "styles": ("anime", "hero"), "ratio": "1:2:3"},
    "anime_teen": {"heads": _n(7.39, f"{_BODY} age:teen", n=52, lo=5.43, hi=7.75, note="books disagree: manga_big finished teen girls 5.43 (n=5), characters 7.39 (n=52); unresolved, kept as a range"),
                   "shoulder": _n(1.1, f"{_BODY} age:teen", n=168, lo=0.9, hi=1.31), "hip": _n(1.06, f"{_BODY} age:teen", n=35, lo=0.62, hi=1.3), "leg_fraction": _n(0.49, f"{_BODY} age:teen", n=63, lo=0.39, hi=0.55), "styles": ("anime", "comic"), "ratio": "1:2:2"},
    "child": {"heads": _n(4.0, f"{_MANGA} book_stated child ~4 p122; DATA/comics/proportions.json age_ladder kid 4", prov="book", lo=4.0, hi=5.9), "shoulder": _n(0.79, f"{_BODY} anime|age:child", n=4, lo=0.75, hi=0.92),
              "hip": _n(0.62, f"{_BODY} anime|age:child", n=3, lo=0.61, hi=0.69), "leg_fraction": _n(0.39, f"{_BODY} anime|age:child", n=4, lo=0.37, hi=0.41), "styles": ("chibi", "comic"), "ratio": "1:1:1"},
    "infant": {"heads": _n(3.0, "estimated below the book's ~4-head child (DATA/manga_big/bodies.json p122)", prov="estimated", lo=2.5, hi=4.0), "shoulder": _n(0.7, "estimated", prov="estimated", lo=0.5, hi=0.8), "hip": _n(0.62, "estimated, as child", prov="estimated", lo=0.5, hi=0.7),
               "leg_fraction": _n(0.3, "estimated", prov="estimated", lo=0.25, hi=0.37), "styles": ("chibi", "mascot"), "ratio": "1:1:1"},
    "elder": {"heads": _n(7.0, f"estimated: adult median 7.47 ({_BODY} age:adult, n=25) less settling; the one measured elder reads 7.75 ({_BODY} age:elder, n=1)", prov="estimated", lo=6.5, hi=7.75), "shoulder": _n(0.98, f"{_BODY} age:elder", n=1, lo=0.85, hi=1.2),
              "hip": _n(1.0, "estimated", prov="estimated", lo=0.8, hi=1.2), "leg_fraction": _n(0.51, f"{_BODY} age:elder", n=1, lo=0.45, hi=0.52), "styles": ("real", "hero"), "ratio": "1:2:3"},
    "chibi": {"heads": _n(2.5, f"{_MANGA} book_stated chibi 2-3 p124; finished chibi measure 1.79 +- 0.07 (n=5)", prov="book", lo=1.79, hi=3.0), "shoulder": _n(0.5, f"{_BODY} chibi|f|standing", n=1), "hip": _n(0.42, "estimated", prov="estimated", lo=0.3, hi=0.5),
              "leg_fraction": _n(0.3, "estimated", prov="estimated", lo=0.2, hi=0.36), "styles": ("chibi", "mascot"), "ratio": "1:1:1"},
    "cartoon": {"heads": _n(5.0, "estimated, no measured cartoon set", prov="estimated", lo=3.0, hi=6.5), "shoulder": _n(0.8, f"{_BODY} comical|m|standing", n=1), "hip": _n(0.8, "estimated", prov="estimated", lo=0.6, hi=1.1), "leg_fraction": _n(0.38, "estimated", prov="estimated", lo=0.3, hi=0.48), "styles": ("comic", "chibi"), "ratio": "1:2:2"},
}
_WRAITH = "DATA/ink_fx_horror/horror.json manual ghost_proportions_p50"
BUILD_WIDTH = {"muscular": 1.42 / 1.15, "athletic": 1.08, "slim": 1.09 / 1.15, "petite": 0.82 / 1.15, "heavy": 1.37 / 1.15, "stocky": 1.2, "gaunt": 0.88, "average": 1.0}   # shoulder_width medians over average (1.15, n=38), DATA/characters/bodies.json stats build:*; athletic, stocky and gaunt estimated
AGE_HEAD_SCALE = {"child": _n(0.753, "DATA/comics/heads.json head_sizes_p75 kid_of_adult", n=1), "teen": _n(0.857, "DATA/comics/heads.json head_sizes_p75 teen_of_adult", n=1)}

# ---- feature anchors, in head heights or widths. DATA/characters heads.json / eyes.json stats, front views, medians.
_HEAD = "DATA/characters/heads.json stats"
_EYE = "DATA/characters/eyes.json stats"
FEATURE_ANCHORS = {   # stylisation 0 = realistic adult, 0.5 = anime, 1 = chibi; child and elder replace the realistic end
    "iris_w": ((0.37, _EYE + " realistic", 4), (0.45, _EYE + " anime", 42), (0.57, _EYE + " chibi", 4)),
    "eye_aspect": ((0.466, _HEAD + " age:adult|view:front", 13), (0.626, _HEAD + " anime|view:front", 63), (2.154, _HEAD + " chibi|view:front", 7)),
    "eye_of_head_w": ((0.253, _HEAD + " age:adult|view:front", 12), (0.228, _HEAD + " anime|view:front", 41), (0.208, _HEAD + " chibi|view:front", 6)),
    "head_w_over_h": ((0.614, _HEAD + " age:adult|view:front", 13), (0.714, _HEAD + " anime|view:front", 41), (0.897, _HEAD + " chibi|view:front", 6)),
    "jaw_width": ((0.45, _HEAD + " age:adult|view:front", 13), (0.458, _HEAD + " anime|view:front", 62), (0.64, _HEAD + " chibi|view:front", 3)),
    "mouth_width": ((0.183, _HEAD + " age:adult|view:front", 19), (0.146, _HEAD + " anime|view:front", 56), (0.115, _HEAD + " chibi|view:front", 3)),
    "mouth_between_nose_chin": ((0.401, _HEAD + " age:adult|view:front", 21), (0.313, _HEAD + " anime|view:front", 69), (0.451, _HEAD + " chibi|view:front", 2)),
}
AGE_ANCHOR = {   # DATA/characters/heads.json stats age:child|view:front (n 10-17) and age:elder|view:front (n=1)
    "child": {"eye_aspect": (0.797, 15), "eye_of_head_w": (0.22, 13), "head_w_over_h": (0.857, 13), "jaw_width": (0.593, 10), "mouth_width": (0.187, 12), "mouth_between_nose_chin": (0.404, 11)},
    "elder": {"eye_aspect": (0.36, 1), "eye_of_head_w": (0.212, 1), "head_w_over_h": (0.608, 1), "mouth_width": (0.175, 1), "mouth_between_nose_chin": (0.507, 1)},
}
_EYETYPES = "DATA/manga_big/eyes_expressions.json book_eye_types"
EYE_TYPES = {
    "cute": {"highlights": "large, more than one", "lid": "round and soft", "src": _EYETYPES}, "kind": {"highlights": "one soft", "lid": "relaxed, round pupils", "src": _EYETYPES},
    "mysterious": {"highlights": "few, larger", "lid": "sharp", "iris": "darker", "src": _EYETYPES}, "determined": {"highlights": "small or none", "lid": "small, sharp, partly closed; head down a little, eyes forward", "src": _EYETYPES},
}
TRAIT_SHAPE = {"fierce": "angular", "determined": "angular", "brave": "angular", "proud": "angular", "cunning": "angular", "reckless": "angular", "disciplined": "angular", "kind": "round", "gentle": "round", "shy": "round", "cute": "round", "cheerful": "round", "warm": "round",
               "stoic": "square", "sturdy": "square", "loyal": "square", "patient": "square", "mysterious": "elongated", "melancholy": "elongated", "wistful": "elongated", "elegant": "elongated", "eerie": "elongated", "sorrowful": "elongated", "lost": "elongated", "longing": "elongated", "reserved": "elongated"}
SHAPE_SECOND = {"angular": "long_curve", "round": "small_angular", "square": "round", "elongated": "round"}
SHAPE_EYE = {"angular": "determined", "round": "cute", "square": "kind", "elongated": "mysterious"}
JAW_SHAPE = {"angular": "tapered, a clear corner at the jaw hinge", "round": "soft, no visible corner", "square": "broad, chin blunt", "elongated": "long, chin narrow and quiet"}
_PATTERN = "DATA/layout/layout_rules.json pattern_mood_map"
ACTION_WORDS = ("fight", "strik", "swing", "leap", "jump", "run", "lung", "spin", "brac", "attack", "charg", "dodg", "kick", "slash", "throw")
GRIP_WORDS = ("hold", "wield", "grip", "carry", "clutch", "grasp", "brac")
WEAPON_WORDS = ("staff", "sword", "spear", "bow", "axe", "blade", "pole", "gun", "lance", "knife", "dagger", "club")

# ---- line. DATA/ink_fx_horror/SUMMARY.md, lines.json.
_LINES = "DATA/ink_fx_horror/lines.json silhouette_side_and_height summary"
_INK = "DATA/ink_fx_horror/SUMMARY.md"
LINE_RATIOS = {   # outline : interior : detail
    "book": (1.0, 0.73, 0.44, f"{_INK}: finished figures"),
    "anime": (1.0, 0.605, 0.42, "ops_fig.py STYLE_PRESETS anime 1.9/1.15/0.8, thinner by Mitch's direction"),
}
HORROR_WEIGHT = 0.564 / 0.479    # DATA/ink_fx_horror/lines.json auto_figures silhouette median max width, manga-horror over manga2, mm

# ---- value. Limits per key. dominance: speed.py SPEED_CAL; contrast: DATA/speed/plates_analysis.json aggregates drawing raw_range_p5_p95_Lstar (p10 33.88, median 52, p90 69.5, n=27).
_PLATES = "DATA/speed/plates_analysis.json aggregates drawing"
_KEY_NOTE = "estimated band; only the contrast and dominance limits are calibrated (Speed plates, speed.py)"
VALUE_BANDS = {   # key: (median L* band, contrast p5-p95 band)
    "low": ((8, 34), (34, 70)), "mid_low": ((24, 48), (34, 70)), "mid": ((38, 64), (34, 70)), "mid_high": ((54, 76), (34, 62)), "high": ((68, 94), (20, 52)),
}
TIME_KEY = {"dawn": 3, "morning": 3, "day": 3, "afternoon": 3, "golden_hour": 2, "dusk": 1, "evening": 1, "night": 0}          # estimated order; DATA/master_color/world_palettes.json catalog words (pale, vibrant, warm and deep, dark grayish)
MOOD_KEY = {"fear": -1, "sadness": -1, "worry": -1, "fatigue": -1, "joy": 1, "fun": 1, "love": 0, "affection": 0, "anger": 0, "surprise": 0, "calm": 0}   # DATA/master_color/emotion_palettes.json key_rules: darker = deeper sadness, lower brightness as fatigue deepens, bright clear for joy
WEATHER_KEY = {"storm": -1, "snow": 1}                                                                                          # estimated
TIME_WORLD = {"dawn": "early_morning", "morning": "early_morning", "day": "day", "afternoon": "day", "golden_hour": "evening", "dusk": "evening", "evening": "evening", "night": "night"}   # DATA/master_color/world_palettes.json
BLACK_LIMITS = {   # share of the picture that is solid ink black, DATA/ink_fx_horror/blacks.json groups
    "normal": _n(0.0002, "DATA/ink_fx_horror/blacks.json groups inking_book_figures black_pct median, p90 0.0174", n=953, lo=0.0, hi=0.0174),
    "effects": _n(0.0546, "DATA/ink_fx_horror/blacks.json groups effects_book_comic_panels black_pct median, p90 0.2437", n=273, lo=0.0, hi=0.2437),
    "horror": _n(0.0058, "DATA/ink_fx_horror/blacks.json groups horror_book_panels black_pct median, p90 0.2413", n=112, lo=0.0, hi=0.2413),
    "ghost": _n(0.0, "DATA/ink_fx_horror/blacks.json groups horror_book_ghost black_pct median, p90 0.0277", n=71, lo=0.0, hi=0.0277),
}

# ---- colour. DATA/master_color/harmony.json and rules.json, DATA/color_theory.
_HARM = "DATA/master_color/harmony.json"
_CAL = "DATA/color_theory/calibration.json"
ROLES = {   # base : subordinate : accent; DATA/master_color/harmony.json role_proportions p100
    "restrained": (70, 25, 5), "balanced": (60, 30, 10), "character_led": (50, 30, 20), "accented": (60, 25, 15),
}
EMOTION_COLOUR = {   # (hue relation, tone relation, harmony, loud voices). Ids from harmony.json; the mapping follows each key_rule in emotion_palettes.json
    "love": ("analogous", "contrast_saturation", "natural", 2), "affection": ("analogous", "similar_tone", "natural", 1), "fun": ("medium_complex", "contrast_brightness", "natural", 3), "joy": ("analogous", "similar_tone", "natural", 2),
    "surprise": ("complementary", "contrast_both", "natural", 2), "anger": ("contrast", "contrast_both", "natural", 1), "sadness": ("adjacent", "same_tone", "natural", 0), "fear": ("complementary", "contrast_brightness", "complex", 1),
    "worry": ("adjacent", "same_tone", "complex", 0), "fatigue": ("same", "same_tone", "natural", 0), "calm": ("analogous", "similar_tone", "natural", 1),
}
LOUD_C = 32.0   # harmony.py LOUD_C, calibrated on DATA/color_theory/calibration.json; at or above this a colour is a loud voice
SATURATION_BASE = {"restrained": (46, 32, 22, 12), "balanced": (70, 50, 32, 18), "strong": (92, 66, 42, 26)}   # C* ceilings for accent, subject, midground, background; estimated around LOUD_C so the background stays quiet


# ---- materials. Relations a shader can apply. DATA/weapons/weapon_parts.json material_rendering_rules; DATA/master_color/rules.json; rest estimated.
_WEAP = "DATA/weapons/weapon_parts.json material_rendering_rules"
MATERIALS = {
    "skin": {"steps": 1, "shadow_shift": "toward red and rose, never gray", "highlight": "soft, small, on forehead, nose and cheek only", "edge": "soft inside, firm at the contour", "line": "warm dark brown, not the ink colour", "texture": 0.0, "src": "DATA/master_color/rules.json shadow_not_black p28; ops_fig.py line_colors skin"},
    "hair": {"steps": 2, "shadow_shift": "toward the recipe in colour.hair_recipe", "highlight": "ribbon band following the lock's swing", "edge": "firm", "line": "by lock group, not by strand", "texture": 0.1, "src": "DATA/master_color/harmony.json hair_shadow_highlight_recipes p147; DATA/speed/rules.json SPD-R17"},
    "cloth_matte": {"steps": 1, "shadow_shift": "darker and cooler", "highlight": "none", "edge": "firm at folds, soft along the turn", "line": "fold ends tapered", "texture": 0.05, "src": "DATA/master_color/rules.json build_order_clothing p148 (estimated details)"},
    "cloth_silk": {"steps": 2, "shadow_shift": "darker, slightly more saturated", "highlight": "long and narrow along the fold ridge", "edge": "soft", "line": "thin", "texture": 0.0, "src": "DATA/master_color/rules.json clothing_material p148 (estimated details)"},
    "leather": {"steps": 2, "shadow_shift": "darker and warmer", "highlight": "broad, soft, broken at creases", "edge": "firm", "line": "stitch and crease only where seen", "texture": 0.1, "src": "estimated"},
    "metal_polished": {"steps": 2, "shadow_shift": "reflects its surroundings; dark next to light", "highlight": "a single unbroken streak along the axis, 15-25% of the part width, off-centre toward the light", "edge": "hard", "line": "thin; closed band at each part boundary", "texture": 0.0, "src": _WEAP},
    "metal_gold": {"steps": 2, "shadow_shift": "toward orange-brown, lit side toward yellow", "highlight": "a single streak, small and bright", "edge": "hard", "line": "dark brown", "texture": 0.0, "src": f"{_WEAP}; DATA/master_color/rules.json light_shadow_hue p95"},
    "wood": {"steps": 1, "shadow_shift": "darker and warmer", "highlight": "none", "edge": "firm", "line": "grain as long broken strokes along the axis, plus knots", "texture": 0.25, "src": _WEAP},
    "wrap_grip": {"steps": 1, "shadow_shift": "darker", "highlight": "none", "edge": "firm", "line": "bands at 30-45 degrees to the axis, drawn over the form", "texture": 0.4, "src": _WEAP},
    "stone": {"steps": 1, "shadow_shift": "cooler", "highlight": "none", "edge": "firm, broken", "line": "broken cracks, sparse", "texture": 0.3, "src": "estimated"},
    "glass": {"steps": 1, "shadow_shift": "shows what is behind it", "highlight": "hard small window shape", "edge": "hard", "line": "lead lines only", "texture": 0.0, "src": "estimated"},
    "wax": {"steps": 2, "shadow_shift": "warm, glowing near the flame", "highlight": "soft", "edge": "soft", "line": "dark warm, thin", "texture": 0.0, "src": "estimated"},
    "flame": {"steps": 2, "shadow_shift": "none: a light source", "highlight": "paler core; a glow must fall on nearby forms", "edge": "firm core, soft glow", "line": "none or warm red", "texture": 0.0, "src": "DATA/master_color/rules.json light_shadow_hue p95; CLAUDE.md lighting placement rule"},
    "ectoplasm": {"steps": 3, "shadow_shift": "toward the background hue: it lets the world through", "highlight": "soft glow, centre lightest", "edge": "diffuse band, 5-8% of height, stipple or blot; no closed outline", "line": "broken or none", "texture": 0.15, "src": _WRAITH},
}
MATERIAL_WORDS = {"silk": "cloth_silk", "satin": "cloth_silk", "chiffon": "cloth_silk", "dress": "cloth_matte", "cotton": "cloth_matte", "wool": "cloth_matte", "linen": "cloth_matte", "top": "cloth_matte", "tunic": "cloth_matte", "trousers": "cloth_matte", "leggings": "cloth_matte", "sash": "cloth_matte", "wrap": "wrap_grip", "cloak": "cloth_matte", "leather": "leather", "boots": "leather", "belt": "leather",
                  "steel": "metal_polished", "iron": "metal_polished", "metal": "metal_polished", "blade": "metal_polished", "gold": "metal_gold", "brass": "metal_gold", "pendant": "metal_gold", "wood": "wood", "wooden": "wood", "staff": "wood", "stone": "stone", "glass": "glass", "window": "glass", "candle": "wax", "wax": "wax", "flame": "flame", "fire": "flame", "lantern": "flame"}

_POSE = "DATA/manga_big/pose_rules.json"
_HANDS = "DATA/hands/rules.json"
CHARACTER_RULES = [   # relationships that hold across characters: written once, applied to every figure in the picture
    {"id": "line_of_action", "applies": "figure", "rule": "one gentle curve first, usually the spine; no more than one bend", "src": f"{_POSE} line_of_action p150-151"},
    {"id": "shoulder_hip_tilt", "applies": "figure", "rule": "shoulders and hips tilt in opposite directions; parallel reads stiff", "src": f"{_POSE} foundation, contrapposto p149-151"},
    {"id": "silhouette", "applies": "all", "rule": "the pose must read in silhouette; use negative space, change the angle if unclear", "src": f"{_POSE} silhouette p153"},
    {"id": "head_hair_gap", "applies": "head", "rule": "keep a gap between the skull guide and the hair line, or it reads wet and flat", "src": "DATA/manga_big/hair.json volume p70"},
    {"id": "hair_three_sections", "applies": "head", "rule": "front, side and back sections; ribbons that fall and curl, stray hairs leave and rejoin", "src": "DATA/manga_big/hair.json three_sections, long_hair"},
    {"id": "brows_mouth_carry", "applies": "head", "rule": "brows and mouth alone change the emotion on a neutral face", "src": "DATA/manga_big/eyes_expressions.json expression_rules p95"},
    {"id": "knuckle_arc", "applies": "hand", "rule": "the knuckle row is an arc, not a straight line, and fingers lean toward the centre", "src": f"{_HANDS}; DATA/hands/rules.json disagreements 'draw an arc'"},
    {"id": "hold_contact", "applies": "hand", "rule": "the pole goes through the hands first; pads compress against what they hold", "src": f"DATA/manga_big SUMMARY pole grip; {_HANDS} hands2 p41"},
    {"id": "colour_order", "applies": "figure", "rule": "hair and eyes are chosen first, clothing after", "src": "DATA/master_color/rules.json tone_character_table p31"},
    {"id": "likeness_differences", "applies": "head", "rule": "likeness lives in how this head differs from the type: keep small asymmetries", "src": "DATA/speed/rules.json SPD-R54, SPD-R55"},
    {"id": "dither", "applies": "all", "rule": "slight, felt departures from accuracy give life; too much is caricature", "src": "DATA/speed/rules.json SPD-R09"},
    {"id": "ghost_taper", "applies": "spirit", "rule": "the head stays small; legs merge into one taper; width shrinks as the form gets more ghostly", "src": f"{_WRAITH} trend"},
]


# ---- derivation


class _Ctx:
    """the brief reduced to what the rules read"""
    def __init__(self, b):
        self.b = b; v = lambda p, d=None: BR.value(b, p, d)
        self.idiom = v("treatment.idiom", "anime"); self.realism = v("treatment.realism", 0.3); self.exaggeration = v("treatment.exaggeration", 0.35); self.simplification = v("treatment.simplification", 0.5)
        self.mood = v("mood", "calm"); self.time = v("environment.time_of_day"); self.weather = v("environment.weather", "clear"); self.season = v("environment.season")
        self.shot = v("camera.shot", "MS"); self.angle = v("camera.angle", "eye_level"); self.viewpoint = v("camera.viewpoint", "three_quarter"); self.tags = v("environment.setting_tags", []) or []
        self.saturation = v("colour.saturation"); self.lighting_temp = v("lighting.temperature"); self.goals = BR.goal_weights(b); self.main = BR.central(b)
        self.kind = v(f"subjects.{self.main['id']}.kind", "character") if self.main else "environment"
        self.horror = self.idiom == "horror_ink" or (self.kind == "spirit" and self.mood == "fear")
        act = " ".join(str(BR.value(b, f"subjects.{s['id']}.action", "")) for s in b["subjects"]).lower()
        self.action = act; self.energetic = any(w in act for w in ACTION_WORDS)
        self.stylisation = max(0.0, min(1.0, 0.5 + 0.8 * (0.5 - self.realism) + 0.2 * (self.exaggeration - 0.5)))
        if self.idiom == "chibi": self.stylisation = 1.0
        if self.idiom == "realistic": self.stylisation = min(self.stylisation, 0.1)


def _shape_of(ctx, s):
    sid = s["id"]; kind = BR.value(ctx.b, f"subjects.{sid}.kind", "character")
    if kind == "spirit": return "elongated", ["kind: spirit"]
    votes = {}
    for w in (BR.value(ctx.b, f"subjects.{sid}.personality", []) or []) + [BR.value(ctx.b, f"subjects.{sid}.expression", "")]:
        k = TRAIT_SHAPE.get(str(w).lower())
        if k: votes.setdefault(k, []).append(str(w))
    if votes:
        top = max(votes, key=lambda k: len(votes[k])); return top, [f"personality/expression: {', '.join(votes[top])}"]
    return "round" if ctx.idiom in ("chibi", "cartoon", "storybook") else "angular" if ctx.energetic else "elongated", ["no trait named; from idiom and action"]


def _pattern(ctx):
    if ctx.kind == "spirit" or ctx.mood == "fear": return "vertical_lines", "tension"
    if ctx.energetic: return "zig_zag", "excitement"
    if ctx.mood in ("sadness", "worry", "fatigue"): return "horizontal_lines", "calm"
    if ctx.mood in ("love", "affection"): return "s_curve", "comfort"
    if ctx.mood in ("joy", "fun"): return "curves_and_waves", "energetic"
    return "s_curve", "comfort"


def _family(ctx, s):
    sid = s["id"]; v = lambda k, d=None: BR.value(ctx.b, f"subjects.{sid}.{k}", d); kind = v("kind", "character"); age = v("age")
    if kind == "spirit": return "wraith"
    if kind in ("object", "environment"): return "non_figure"
    if kind == "creature": return "creature"
    if ctx.idiom == "chibi": return "chibi"
    if age in ("child", "infant", "elder"): return age
    if ctx.idiom == "comic": return "comic_heroic"
    if ctx.idiom in ("realistic", "painterly") or ctx.realism >= 0.7: return "realistic"
    if ctx.idiom == "cartoon": return "cartoon"
    return "anime_teen" if age == "teen" else "anime_adult"


def _proportions(ctx, s, shape, tr):
    sid = s["id"]; v = lambda k, d=None: BR.value(ctx.b, f"subjects.{sid}.{k}", d); fam = _family(ctx, s); out = {"family": fam}
    if fam == "wraith":
        ghostly = _lerp(0.33, 0.19, 0.3 + 0.7 * ctx.simplification)
        out.update({"max_w_over_h": _n(_r(ghostly), _WRAITH, lo=0.19, hi=0.33, n=6), "head": "small: do not enlarge", "legs": "merged into one taper, tail narrow"})
        tr("subjects." + sid + ".proportions.family", "wraith", ["kind: spirit"], _WRAITH); return out
    if fam in ("non_figure", "creature"):
        out["note"] = "no human proportion family applies" if fam == "non_figure" else "animal and creature proportions arrive with phase 31; no measured set yet"
        tr("subjects." + sid + ".proportions.family", fam, [f"kind: {v('kind')}"], "no research applies"); return out
    F = FAMILIES[fam]; heads = copy.deepcopy(F["heads"]); lo, hi = heads["range"]; x = ctx.exaggeration; given = v("heads_tall")
    t = -x if shape == "round" or fam in ("child", "infant", "chibi") else x      # exaggeration pushes young and cute figures shorter, the rest taller (estimated direction)
    heads["value"] = _r(given if given is not None else (heads["value"] + (hi - heads["value"]) * t if t >= 0 else heads["value"] + (heads["value"] - lo) * t), 2)
    if given is not None and not lo <= given <= hi: heads["range"] = [min(lo, given), max(hi, given)]
    bw = BUILD_WIDTH.get(v("build", "average"), 1.0)
    sh, hp, leg = copy.deepcopy(F["shoulder"]), copy.deepcopy(F["hip"]), copy.deepcopy(F["leg_fraction"])
    sh["value"] = _r(min(sh["range"][1], max(sh["range"][0], sh["value"] * bw)), 3); hp["value"] = _r(min(hp["range"][1], max(hp["range"][0], hp["value"] * (1 + (bw - 1) * 0.5))), 3)
    out.update({"heads_tall": heads, "shoulder_width": sh, "hip_width": hp, "leg_fraction": leg, "ratio_system": F["ratio"], "build": v("build", "average")})
    if v("age") in AGE_HEAD_SCALE: out["head_size_of_adult"] = AGE_HEAD_SCALE[v("age")]
    if fam == "elder": out["posture"] = {"rule": "shoulders forward of the hips, chest sunken, knees softer; features settle low", "src": "DATA/manga_big/heads.json aging_book stage5_old (posture estimated)"}
    tr(f"subjects.{sid}.proportions.heads_tall", heads["value"], [f"family {fam}", f"exaggeration {x}", f"shape {shape}"], heads["src"])
    out["figure_spec"] = _figure_spec(fam, heads["value"], leg["value"], v("sex"), v("build"))
    out["figure_fit"] = {"leg_fraction_target": leg["value"], "leg_fraction_reached": _r(1 - out["figure_spec"]["crotch_frac"], 3), "note": "figure.py torso tables set the crotch once the head count is fixed; a gap here needs torso overrides in the figure op"}
    return out


def _figure_spec(fam, heads, leg, sex, build):
    """options for the existing figure op that reach the target head count. The family's first style whose torso fits is used, and crotch_frac sets the legs
    (figure.pose: upper body is crown to crotch in head heights, so crotch_frac = upper / heads gives exactly `heads`)."""
    import figure as FG
    want = 1 - leg; picked = None
    for sty in FAMILIES[fam]["styles"]:
        S = FG.STYLES[sty]; upper = 1 + S["neck"] + S["chest"] + S["abdomen"] + 0.3; f = upper / heads
        if picked is None or (abs(picked[1] - want) > 0.12 and abs(f - want) < abs(picked[1] - want)): picked = (sty, f)    # 0.12: estimated; a style torso that far off reads as another body type
    sty, f = picked
    bd = "chibi" if fam == "chibi" else "child" if fam in ("child", "infant") else "hero_m" if sex == "m" or build in ("muscular", "stocky") else "anime_heroine" if sty == "anime" else "heroine"
    return {"style": sty, "build": bd, "heads": _r(heads, 3), "crotch_frac": _r(f, 4)}


def _features(ctx, s, shape, fam, tr):
    sid = s["id"]; v = lambda k, d=None: BR.value(ctx.b, f"subjects.{sid}.{k}", d); age = v("age")
    if fam == "wraith":
        return {"eye": {"type": "void_ovals", "y_from_top_over_h": _n(0.16, f"{_WRAITH} glistening_white_ghost eye_y_from_top_over_h", n=1, lo=0.12, hi=0.2), "gap_over_w": _n(0.12, f"{_WRAITH} glistening_white_ghost eye_gap_over_w", n=1, lo=0.08, hi=0.18), "highlights": "none"},
                "mouth": {"type": "open oval, dark, no lips", "src": "estimated from examples/ghost and the same horror source"}, "jaw": {"shape": "none; the head merges into the shoulders"}, "hand": {"treatment": "none or fading stubs"}, "hair": {"treatment": "none"}}
    if fam in ("non_figure", "creature"): return {}
    st = ctx.stylisation
    if fam == "chibi": st = 1.0
    def feat(name):
        a, b, c = FEATURE_ANCHORS[name]
        if age in AGE_ANCHOR and name in AGE_ANCHOR[age]:
            val, n = AGE_ANCHOR[age][name]; sr = _HEAD + (f" age:{age}|view:front")
            return _n(val, sr, n=n, lo=min(val, b[0]), hi=max(val, b[0]))
        val = _lerp(a[0], b[0], st / 0.5) if st <= 0.5 else _lerp(b[0], c[0], (st - 0.5) / 0.5)
        return _n(_r(val), f"interpolated between {a[1]} (n={a[2]}), {b[1]} (n={b[2]}), {c[1]} (n={c[2]}) at stylisation {_r(st, 2)}", prov="measured", lo=min(a[0], b[0], c[0]), hi=max(a[0], b[0], c[0]))
    typ = SHAPE_EYE[shape]
    if ctx.mood == "fear": typ = "mysterious" if shape == "elongated" else typ
    et = EYE_TYPES[typ]
    eye = {"type": typ, "iris_w_of_eye": feat("iris_w"), "aspect_h_over_w": feat("eye_aspect"), "width_of_head_w": feat("eye_of_head_w"), "highlights": et["highlights"], "lid": et["lid"], "accent": "the eye colour may be the accent hue (DATA/master_color/rules.json eyes_accent p182)", "src": et["src"]}
    gaze = v("gaze")
    if gaze: eye["gaze"] = gaze
    tr(f"subjects.{sid}.eye.type", typ, [f"shape {shape}"], et["src"])
    mouth = {"width_of_head_h": feat("mouth_width"), "placement_between_nose_chin": feat("mouth_between_nose_chin"), "lips": "one line and a shadow under" if st >= 0.35 else "upper lip plane and lower lip light shape", "rule": "the mouth and the brows carry the emotion", "src": "DATA/manga_big/eyes_expressions.json expression_rules p95"}
    jaw = {"width_of_head_h": feat("jaw_width") if not (age == "elder") else _n(0.45, _HEAD + " age:adult|view:front (no elder jaw measured)", n=13, prov="estimated", lo=0.4, hi=0.5), "head_w_over_h": feat("head_w_over_h"), "shape": JAW_SHAPE[shape], "src": "DATA/manga_big/heads.json book_rules construction p67"}
    hand_len = {"realistic": _n(0.75, "DATA/comics/SUMMARY.md: hand 0.75 H, six construction figures", n=6, lo=0.47, hi=0.78), "comic_heroic": _n(0.75, "DATA/comics/SUMMARY.md: hand 0.75 H, six construction figures", n=6, lo=0.47, hi=0.78), "chibi": _n(0.42, "figure.py STYLES chibi hand", prov="estimated", lo=0.38, hi=0.5)}.get(fam, _n(0.62, "figure.py STYLES anime hand", prov="estimated", lo=0.5, hi=0.78))
    holding = any(w in ctx.action for w in GRIP_WORDS) and BR.value(ctx.b, f"subjects.{sid}.action") is not None
    hand = {"length_heads": hand_len, "detail": "mitten, no knuckles" if fam == "chibi" else "knuckle arc, finger groups, nails only near the focus", "grip": "construct around the held axis; closed bands stay on the object" if holding else None, "rules": ["knuckle_arc"] + (["hold_contact"] if holding else []), "src": _HANDS}
    hair = {"sections": ["front", "side", "back"], "treatment": "ribbon locks: masses first, highlight bands follow each swing", "lock_count_large": _n(int(round(_lerp(14, 5, ctx.simplification))), "estimated", prov="estimated", lo=3, hi=20), "volume_gap_of_head": _n(0.12, "ops_fig.py hair volume default", prov="estimated", lo=0.06, hi=0.2),
            "highlight_recipe": "contrast_hue" if ctx.energetic or ctx.mood in ("anger", "surprise") else "similar_hue", "motion": "trails the action" if ctx.energetic else "follows wind" if ctx.weather == "wind" else "falls with gravity", "src": "DATA/manga_big/hair.json; DATA/master_color/harmony.json hair_shadow_highlight_recipes p147"}
    return {"eye": eye, "mouth": mouth, "jaw": jaw, "hand": hand, "hair": hair}


def _line(ctx, tr):
    src = LINE_RATIOS["anime" if ctx.idiom in ("anime", "manga", "chibi", "cartoon") else "book"]
    outer, inner, detail, s = src
    base = _n(2.55, f"{_LINES} silhouette_mean_permille_H_full_figures", n=6, lo=1.67, hi=3.16)
    v = base["value"] * (HORROR_WEIGHT if ctx.horror else 1.0) * (0.9 if ctx.stylisation > 0.3 and not ctx.horror else 1.0) * (1.1 if ctx.energetic else 0.9 if ctx.shot in ("MCU", "CU", "ECU") else 1.0)   # 0.9 and 1.1 estimated: anime runs thinner, action heavier, a close quiet face lighter
    base["value"] = _r(max(base["range"][0], min(v, base["range"][1])), 2)
    near_far = _n(_r(_lerp(1.2, 1.72, 0.5 + ctx.exaggeration * 0.5), 2), f"{_LINES} near_over_far 1.72 at full strength", n=1, lo=1.0, hi=1.72)
    out = {"ratio": {"outer": outer, "interior": inner, "detail": detail, "src": s}, "outer_permille_of_figure_h": base, "shadow_side_over_lit": _n(1.51, f"{_LINES} shadow_over_lit_when_light_rule_applied", n=2, lo=1.38, hi=1.64), "near_over_far": near_far, "taper_share": _n(0.38, _INK + " taper mix 30-45%", lo=0.3, hi=0.45, prov="book"),
           "uniform_line_forbidden": True, "colour": "the darkest accent of the local colour, not pure black (DATA/color_theory/rules.json dark_accent_lineart_highlight_sky p10)", "hierarchy": ["silhouette", "overlaps", "interior forms", "detail"],
           "contour": "broken, lost at the light, picked up again" if ctx.horror or ctx.kind == "spirit" else "closed on the near side, may break on the lit edge", "src": "DATA/speed/rules.json SPD-R05, SPD-R06"}
    if ctx.kind == "spirit": out["outline_rule"] = "the figure's edge is a diffuse band; ink only where it passes in front of something solid"
    tr("line.ratio", f"{outer}:{inner}:{detail}", [f"idiom {ctx.idiom}"], s)
    return out


def _edges(ctx, tr):
    P_ = _PLATES
    base = {"lost": _n(0.207, f"{P_} edge_lost", n=27, lo=0.113, hi=0.403), "soft": _n(0.084, f"{P_} edge_soft", n=27, lo=0.049, hi=0.112), "firm": _n(0.495, f"{P_} edge_firm", n=27, lo=0.328, hi=0.581), "hard": _n(0.212, f"{P_} edge_hard", n=27, lo=0.123, hi=0.401)}
    shift = {"anime": (-0.08, -0.02, 0.0, 0.10), "manga": (-0.08, -0.02, 0.0, 0.10), "chibi": (-0.09, -0.03, 0.0, 0.12), "cartoon": (-0.09, -0.03, 0.0, 0.12), "horror_ink": (0.10, 0.02, -0.08, -0.04), "painterly": (0.05, 0.02, -0.05, -0.02), "storybook": (0.0, 0.02, 0.0, -0.02)}.get(ctx.idiom, (0, 0, 0, 0))   # estimated shifts from the master-drawing medians
    if ctx.weather == "fog": shift = (shift[0] + 0.05, shift[1] + 0.02, shift[2] - 0.04, shift[3] - 0.03)
    for k, d in zip(("lost", "soft", "firm", "hard"), shift):
        base[k]["value"] = _r(max(base[k]["range"][0], min(base[k]["range"][1], base[k]["value"] + d)));
        if d: base[k]["prov"] = "estimated"; base[k]["note"] = f"shifted {d:+.2f} from the master-drawing median for the {ctx.idiom} idiom"
    out = {"mix": base, "hard_near_vs_far": _n(1.02, f"{P_} edge_hard_near_far_ratio; hard edges need not pile up at the focus (DATA/speed/rules.json SPD-R38)", n=27, lo=0.446, hi=3.7), "max_single_class": _n(0.70, "speed.py SPEED_CAL edge_mono", prov="estimated", lo=0.414, hi=0.70), "max_hard_run": _n(0.35, "speed.py SPEED_CAL edge_run", prov="estimated", lo=0.0, hi=0.35)}
    tr("edges.mix", {k: base[k]["value"] for k in base}, [f"idiom {ctx.idiom}", f"weather {ctx.weather}"], _PLATES)
    return out


def _value(ctx, tr):
    score = TIME_KEY.get(ctx.time, 2); why = [f"time {ctx.time}"]
    d = MOOD_KEY.get(ctx.mood, 0)
    if d: score += d; why.append(f"mood {ctx.mood} {d:+d}")
    d = WEATHER_KEY.get(ctx.weather, 0)
    if d: score += d; why.append(f"weather {ctx.weather} {d:+d}")
    if ctx.horror: score -= 1; why.append("horror -1")
    key = VALUE_KEYS[max(0, min(4, score))]; (ml, mh), (rl, rh) = VALUE_BANDS[key]
    if ctx.weather == "fog": rh = min(rh, 52); why.append("fog compresses contrast")     # DATA/speed/plates_analysis.json median range 52; fog as compression is estimated
    if ctx.weather == "storm": rl = max(rl, 50); why.append("storm keeps strong contrast")
    dom = _n(0.586, f"{_PLATES} dominance (median), limits speed.py SPEED_CAL", n=27, lo=0.35, hi=0.88 if key == "low" else 0.75)
    black = copy.deepcopy(BLACK_LIMITS["ghost" if ctx.kind == "spirit" else "horror" if ctx.horror else "effects" if ctx.energetic and ctx.idiom in ("manga", "comic") else "normal"])
    out = {"key": key, "median_L": {"value": _r((ml + mh) / 2, 1), "range": [ml, mh], "src": _KEY_NOTE, "prov": "estimated"}, "contrast_p5_p95": {"value": _r((rl + rh) / 2, 1), "range": [rl, rh], "src": f"{_PLATES} raw_range_p5_p95_Lstar p10 33.88 median 52 p90 69.5; band by key estimated", "prov": "estimated", "n": 27},
           "dominant_family_share": dom, "value_families": _n(3, "DATA/speed/rules.json SPD-R20: light, halftone, shadow", prov="book"), "significant_masses": _n(5, f"{_PLATES} sig_masses_ge1.5pct median", n=27, lo=3, hi=8 if key != "mid" else 7),
           "black_share": black, "pure_extreme_share_max": _n(0.03, "speed.py SPEED_CAL extreme_area; DATA/speed/rules.json SPD-R42", prov="estimated", lo=0.0, hi=0.03), "light_dark_rule": "chosen by mood, not by a fixed split (DATA/speed/rules.json SPD-R45)",
           "contrast_hue_tradeoff": "do not stack strong colour contrast on strong tone contrast in adjacent regions (DATA/speed/rules.json SPD-R43)", "group_rule": "big simple masses; the stronger the contrast, the simpler the masses (DATA/speed/rules.json SPD-R39)"}
    if ctx.horror: out["spot_black"] = {"rule": "at least one black mass over 1% of the area", "min_mass_share": _n(0.01, _INK + " SPOT_BLACKS rule", prov="book"), "src": _INK}
    tr("value.key", key, why, "see value.median_L")
    return out


def _colour(ctx, tr):
    import colorbook as CB
    hue, tone, harmony, loud = EMOTION_COLOUR.get(ctx.mood, EMOTION_COLOUR["calm"]); why = [f"mood {ctx.mood}"]
    sat = ctx.saturation or ("restrained" if ctx.mood in ("sadness", "worry", "fatigue") or ctx.time == "night" else "strong" if ctx.mood in ("fun", "joy", "anger") and ctx.time not in ("night", "dusk") else "balanced")
    if not ctx.saturation: why.append(f"saturation {sat} from mood and time")
    roles_key = "character_led" if ctx.idiom in ("chibi", "cartoon") or ctx.mood == "fun" else "restrained" if sat == "restrained" else "balanced"
    b, s, a = ROLES[roles_key]
    A, Sub, M, B = SATURATION_BASE[sat]
    if ctx.weather == "fog": M, B = int(M * 0.7), int(B * 0.7)
    if ctx.time == "night": B = min(B, 18)
    if ctx.horror: A = max(A, 46)                                 # a horror picture spends its one loud voice on the light or the eyes
    hier = [{"role": "accent", "chroma_max": A, "note": "the loud voice: small area"}, {"role": "subject_local", "chroma_max": Sub}, {"role": "midground", "chroma_max": M}, {"role": "background", "chroma_max": B, "note": f"quiet: at or under LOUD_C {LOUD_C:.0f}"}]
    world = TIME_WORLD.get(ctx.time); seeds = []
    if world: seeds.append({"kind": "world", "name": world, "colors": CB.lookup("world", world)[0]["colors"][:6], "note": CB.lookup("world", world)[0].get("note")})
    if ctx.season: seeds.append({"kind": "world", "name": ctx.season, "colors": CB.lookup("world", ctx.season)[0]["colors"][:6]})
    for tag in ctx.tags:
        if tag in ("urban", "small_town", "japanese", "western"): seeds.append({"kind": "world", "name": tag, "colors": CB.lookup("world", tag)[0]["colors"][:6]})
    if ctx.mood in EMOTION_COLOUR and ctx.mood != "calm":
        emo = CB.lookup("emotion", ctx.mood)[0]; seeds.append({"kind": "emotion", "name": ctx.mood, "key_rule": emo["key_rule"], "base": emo["cases"][0]["base"], "accent": emo["cases"][0]["accent"]})
    temp = ctx.lighting_temp or ("cool" if ctx.time == "night" else "warm" if ctx.time in ("golden_hour", "dusk", "evening", "dawn") else "neutral")
    out = {"hue_relation": hue, "tone_relation": tone, "harmony": harmony, "harmony_rule": {"natural": "hues near yellow lighter, near blue darker", "complex": "hues near yellow darker, near blue lighter: stylish or mysterious"}[harmony],
           "roles": {"base": b, "subordinate": s, "accent": a, "src": f"{_HARM} role_proportions p100"}, "loud_voices_max": _n(max(loud, 1) if roles_key != "restrained" else loud, f"{_CAL} loud_count (p90 2, max 3); DATA/color_theory/rules.json voices_rule", n=28, lo=0, hi=3),
           "main_hue_share": _n(0.664, f"{_CAL} main_hue_share (median)", n=28, lo=0.448, hi=0.919), "saturation": sat, "hierarchy": hier, "hierarchy_src": f"harmony.py LOUD_C {LOUD_C:.0f}, ceilings estimated",
           "subject_vs_background": "separate: main colour about 70%, contrast about 30% (DATA/master_color/rules.json character_background_separate p92)" if ctx.energetic or ctx.horror else "unify by adjacent hues or shared tone (DATA/master_color/rules.json character_background_unify p91)",
           "light": {"temperature": temp, "lit_side": "toward yellow" if temp != "cool" else "toward cool blue-white", "shadow_side": "toward blue and violet, opposite the light" if temp != "cool" else "toward warm violet", "rules": ["value_requires_hue_shift", "opposite_directions", "shadow_not_black"], "src": "DATA/color_theory/rules.json p10, p13; DATA/master_color/rules.json light_shadow_hue p95"},
           "hair_recipe": "contrast_hue" if ctx.energetic or ctx.mood in ("anger", "surprise") else "similar_hue", "hidden_colours": "mix pinks, purples and blues into shadows, never plain darkening" if ctx.time == "night" or ctx.horror else None, "palette_seeds": seeds, "key_colours": BR.value(ctx.b, "colour.key_colours", []) or [], "avoid": BR.value(ctx.b, "colour.avoid", []) or []}
    tr("colour.relations", f"{hue}/{tone}/{harmony}", why, f"{_HARM}; DATA/master_color/emotion_palettes.json")
    tr("colour.roles", f"{b}/{s}/{a}", [f"saturation {sat}", f"idiom {ctx.idiom}"], f"{_HARM} role_proportions p100")
    return out


def _materials(ctx, tr):
    words = " ".join([str(x) for s in ctx.b["subjects"] for k in ("costume", "identifying_features", "description", "action") for x in (BR.value(ctx.b, f"subjects.{s['id']}.{k}", []) or [])] + [str(BR.value(ctx.b, f"subjects.{s['id']}.description", "")) for s in ctx.b["subjects"]] + [str(BR.value(ctx.b, "environment.place", "")), str(BR.value(ctx.b, "lighting.key", ""))]).lower()
    used = {m for w, m in MATERIAL_WORDS.items() if w in words}
    if ctx.kind == "character": used |= {"skin", "hair"}
    if ctx.kind == "spirit": used |= {"ectoplasm"}
    extra = 1 if ctx.realism >= 0.6 else 0
    table = {}
    for m in sorted(used):
        d = copy.deepcopy(MATERIALS[m]); d["steps"] = min(4, d["steps"] + extra); d["texture"] = _r(d["texture"] * (1 - 0.6 * ctx.simplification), 3)
        table[m] = d
    tr("materials", sorted(used), [f"words in the brief: {', '.join(sorted(used))}", f"realism {ctx.realism}"], _WEAP)
    return {"used": sorted(table), "table": table, "library": sorted(MATERIALS), "note": "any name in `library` can be asked for later: query(ad, 'material', name=...)"}


_DETAIL_BY_SHOT = {"ES": 0.8, "LS": 0.6, "WS": 0.4, "MS": 0.32, "MCU": 0.22, "CU": 0.14, "ECU": 0.08, "OTS": 0.3, "POV": 0.5, "TWO_SHOT": 0.35, "INSERT": 0.1, "CUTAWAY": 0.3}   # background detail relative to the subject; estimated; the rule is DATA/layout/layout_rules.json BG_LOW_DETAIL


def _background(ctx, tr):
    base = _DETAIL_BY_SHOT.get(ctx.shot, 0.3)
    ratio = base * (1 - 0.45 * ctx.simplification); why = [f"shot {ctx.shot}", f"simplification {ctx.simplification}"]
    w = ctx.goals.get("readability", 0); d = ctx.goals.get("detail", 0)
    if w > d: ratio *= 0.85; why.append("readability outweighs detail")
    elif d > w: ratio *= 1.2; why.append("detail outweighs readability")
    if ctx.weather == "fog": ratio *= 0.7; why.append("fog hides detail")
    if ctx.kind == "environment": ratio = max(ratio, 0.75); why.append("the environment is the subject")
    tex = _r(max(0.02, 0.4 * ratio), 3)
    out = {"detail_vs_subject": _n(_r(ratio), "estimated: DATA/layout/layout_rules.json BG_LOW_DETAIL states the relation, no number", prov="estimated", lo=0.02, hi=1.0), "texture_density": _n(tex, "estimated: 'texture only to the main item', DATA/layout/layout_rules.json BLOCK_SHAPES", prov="estimated", lo=0.0, hi=0.5), "atmospheric": "far things lighter, bluer and softer (DATA/master_color/rules.json atmospheric_perspective p121)",
           "contrast_vs_subject": _n(0.6, "estimated: background may not outshout the figure, DATA/layout/layout_rules.json FOCAL_AND_FLOW", prov="estimated", lo=0.3, hi=0.8), "planes": "foreground partly cropped, midground is the stage, background only confirms the place (DATA/layout/layout_rules.json FG_PARTIAL, MIDGROUND_STAGE, BG_LOW_DETAIL)",
           "rules": ["ELEMENT_NOT_BLOCKING", "TANGENT_GROWTH", "BLOCK_SHAPES", "GROUND_PLANE"], "simplify": "group windows, leaves and bricks into shapes; no individual repeats outside the focus" if ctx.simplification >= 0.4 else "keep readable individual forms in the midground"}
    tr("background.detail_vs_subject", _r(ratio), why, "DATA/layout/layout_rules.json BG_LOW_DETAIL")
    return out


def _focal(ctx, tr):
    targets = []; why = []
    for s in ctx.b["subjects"]:
        sid = s["id"]; declared = BR.value(ctx.b, f"subjects.{sid}.focal")
        if declared: targets += [f"{sid}.{t}" for t in declared]; why.append(f"{sid}: focal given"); continue
        kind = BR.value(ctx.b, f"subjects.{sid}.kind", "character")
        if kind in ("character", "spirit", "creature"):
            targets.append(f"{sid}.eyes"); why.append("eyes are the focal point in 8 of 11 measured plates (DATA/composition/measurements.json focal_contrast)")
        if any(w in ctx.action for w in WEAPON_WORDS): targets.append(f"{sid}.weapon"); why.append("weapons are the book's other focal point (same source)")
    d, r = ctx.goals.get("detail", 0.2), ctx.goals.get("readability", 0.2)
    sec = _r(0.55 + 0.25 * (d - r), 2); per = _r(max(0.05, 0.3 + 0.2 * (d - r) - 0.25 * ctx.simplification), 2)
    budget = {"focal": 1.0, "secondary": sec, "periphery": per, "src": "estimated: DATA/speed/rules.json SPD-R02, SPD-R08, relative detail"}
    simp = ctx.simplification; omit = []
    if simp >= 0.3: omit += ["pores and skin texture", "individual hair strands inside a mass", "stitching outside the focus"]
    if simp >= 0.5: omit += ["fingernails away from the focus", "fold lines that do not explain the form", "second-order background forms"]
    if ctx.kind == "spirit": omit += ["clothing detail", "anything that closes the outline"]
    if ctx.shot in ("WS", "LS", "ES"): omit.append("eyelashes beyond the upper lid mass")
    out = {"targets": targets, "contrast_percentile_min": _n(0.95, "DATA/composition/measurements.json focal_contrast eyes rows (median of 8)", n=8, lo=0.535, hi=1.0), "placement": "off-centre, upper part, near but not on thirds or phi lines (DATA/speed/rules.json SPD-R53)", "thirds_distance": _n(0.143, f"{_PLATES} focal_d_thirds_point", n=27, lo=0.05, hi=0.224),
           "detail_budget": budget, "omit": omit, "keep_always": ["everything listed as a required detail in the brief"], "counter_accent": "a small secondary accent elsewhere is allowed; hard edges need not pile up at the focus (DATA/speed/rules.json SPD-R38)"}
    conflict = BR.resolve_goals(ctx.b, "detail", "readability")
    out["goal_resolution"] = conflict
    tr("focal.targets", targets, why, "DATA/composition/measurements.json focal_contrast")
    tr("focal.goal_resolution", conflict["winner"], [conflict["how"], str(conflict["weights"])], "brief goals")
    return out


_SHOT_FILE = "DATA/camera/shot_types.json"
SHOT_FRAMING = {   # canonical_framing_for_shot_spec, y as fraction of the frame
    "ES": {"body_h_frac": _n(0.33, f"{_SHOT_FILE} ES", n=2, lo=0.15, hi=0.35)}, "LS": {"crown_y": _n(0.2, f"{_SHOT_FILE} LS", prov="estimated"), "feet_y": _n(0.88, f"{_SHOT_FILE} LS", n=3)},
    "WS": {"crown_y": _n(0.15, f"{_SHOT_FILE} WS", n=3, lo=0.08, hi=0.18), "feet_y": _n(0.93, f"{_SHOT_FILE} WS", n=3, lo=0.925, hi=0.933)}, "MS": {"crown_y": _n(0.08, f"{_SHOT_FILE} MS", n=4, lo=0.04, hi=0.11), "eye_y": _n(0.3, f"{_SHOT_FILE} MS", n=2, lo=0.16, hi=0.3)},
    "MCU": {"crown_y": _n(0.07, f"{_SHOT_FILE} MCU", n=2, lo=0.056, hi=0.073), "eye_y": _n(0.32, f"{_SHOT_FILE} MCU", n=2, lo=0.31, hi=0.33), "head_h_frac": _n(0.46, f"{_SHOT_FILE} MCU", n=2, lo=0.44, hi=0.49)},
    "CU": {"crown_y": _n(0.05, f"{_SHOT_FILE} CU", n=1), "eye_y": _n(0.33, f"{_SHOT_FILE} CU", n=2, lo=0.32, hi=0.34), "chin_y": _n(0.7, f"{_SHOT_FILE} CU", prov="book")}, "ECU": {"eye_y_when_face_fills": _n(0.4, f"{_SHOT_FILE} ECU", n=3, lo=0.34, hi=0.49)},
}
ANGLE_HORIZON = {"eye_level": _n(0.591, f"{_SHOT_FILE} angles eye_level; DATA/layout/layout_rules.json horizon_fractions normal", n=1), "low": _n(0.822, f"{_SHOT_FILE} angles low; DATA/layout/layout_rules.json horizon_fractions low_angle", n=1), "high": _n(0.171, f"{_SHOT_FILE} angles high; DATA/layout/layout_rules.json horizon_fractions high_angle", n=1)}
ANGLE_READS = {"eye_level": "neutral, stable", "low": "subject dominant, viewer small", "high": "subject smaller, vulnerable", "birds_eye": "ant-like figures, abstract place", "canted": "imbalance, instability"}


def _staging(ctx, tr):
    pat, reads = _pattern(ctx)
    out = {"shot": ctx.shot, "framing": copy.deepcopy(SHOT_FRAMING.get(ctx.shot, {})), "angle": ctx.angle, "angle_reads": ANGLE_READS.get(ctx.angle), "viewpoint": ctx.viewpoint, "horizon_y": copy.deepcopy(ANGLE_HORIZON.get(ctx.angle)), "line_pattern": {"pattern": pat, "reads": reads, "src": _PATTERN},
           "rules": ["HL_NOT_CENTRE", "CHARACTER_FIRST_LAYOUT", "FOCAL_AND_FLOW"], "lead_room": "more room in front of the face than behind it (DATA/camera/shot_types.json lead_room_measurements)"}
    if ctx.angle == "eye_level" and ctx.shot in ("WS", "LS"): out["note"] = "avoid the dead centre; lower the horizon on purpose (DATA/layout/layout_rules.json HL_NOT_CENTRE)"
    tr("staging.line_pattern", pat, [f"mood {ctx.mood}", "energetic" if ctx.energetic else "still"], _PATTERN)
    return out


def derive(b, previous=None):
    """-> art direction for a brief. `previous` carries over locked edits and annotated references."""
    b = BR.normalize(b) if b.get("easel_brief") is None else b
    ctx = _Ctx(b); decisions = []
    tr = lambda at, val, because, src: decisions.append({"at": at, "value": val, "because": because, "src": src})
    ad = {"easel_artdirection": SCHEMA, "revision": 0, "title": b.get("title", ""), "brief_revision": b.get("revision", 0), "idiom": ctx.idiom,
          "treatment": {"realism": ctx.realism, "exaggeration": ctx.exaggeration, "simplification": ctx.simplification, "stylisation": _r(ctx.stylisation, 3)}}
    shape, why = _shape_of(ctx, ctx.main) if ctx.main else ("angular", ["no subject"])
    primary = int(round(60 + 20 * ctx.exaggeration))
    ad["shape_language"] = {"primary": shape, "secondary": SHAPE_SECOND[shape], "share": {"primary": primary, "secondary": 100 - primary - 10, "accent": 10, "src": "estimated, one family dominating (DATA/speed/rules.json SPD-R40, SPD-R48)"},
                            "balance": "the richer the curves, the more severe the straights next to them (DATA/speed/rules.json SPD-R48)", "pattern": _staging(ctx, lambda *a: None)["line_pattern"], "silhouette": "must read as a dark shape at thumbnail size"}
    tr("shape_language.primary", shape, why, "DATA/manga_big/eyes_expressions.json book_eye_types; DATA/layout/layout_rules.json pattern_mood_map")
    ad["subjects"] = {}
    for s in b["subjects"]:
        sh, _ = _shape_of(ctx, s)
        P_ = _proportions(ctx, s, sh, tr)
        F = _features(ctx, s, sh, P_["family"], tr)
        ad["subjects"][s["id"]] = dict({"entity": s.get("entity"), "shape": sh, "proportions": P_}, **F)
    applies = {"character": ("figure", "head", "hand", "all"), "spirit": ("spirit", "all"), "creature": ("all",), "object": ("all",), "environment": ("all",)}
    kinds = {BR.value(b, f"subjects.{s['id']}.kind", "character") for s in b["subjects"]}
    wanted = {a for k in kinds for a in applies.get(k, ("all",))}
    ad["character_rules"] = [copy.deepcopy(r) for r in CHARACTER_RULES if r["applies"] in wanted]
    ad["line"] = _line(ctx, tr); ad["edges"] = _edges(ctx, tr); ad["value"] = _value(ctx, tr); ad["colour"] = _colour(ctx, tr); ad["materials"] = _materials(ctx, tr)
    ad["background"] = _background(ctx, tr); ad["focal"] = _focal(ctx, tr); ad["staging"] = _staging(ctx, tr); ad["references"] = []; ad["locked"] = {}; ad["decisions"] = decisions
    if previous:
        ad["references"] = copy.deepcopy(previous.get("references", []))
        for path, rec in (previous.get("locked") or {}).items():
            _write(ad, path, rec["value"]); ad["locked"][path] = copy.deepcopy(rec)
    return ad


# ---- editing


def _step(node, part):
    if isinstance(node, list):
        i = int(part)
        return node[i]
    return node[part]


def get(ad, path):
    node = ad
    for p in path.split("."):
        try: node = _step(node, p)
        except (KeyError, IndexError, ValueError, TypeError): raise BadOp(f"no art direction path '{path}'", "see query(ad, 'paths') or the section list in artdirection.SECTIONS")
    return node


def _write(ad, path, val):
    parts = path.split("."); node = ad
    for p in parts[:-1]:
        try: node = _step(node, p)
        except (KeyError, IndexError, ValueError, TypeError): raise BadOp(f"no art direction path '{path}'", "edit an existing path")
    last = parts[-1]
    if isinstance(node, list): node[int(last)] = val; return
    if last not in node: raise BadOp(f"no art direction path '{path}'", "edit an existing path")
    if _is_num(node[last]) and not _is_num(val): node[last]["value"] = val
    else: node[last] = val


def edit(ad, path, val, why, source="ai"):
    """change a decision and lock it, so re-deriving from the brief keeps it. A number stays a record; its range is widened with a note if needed."""
    if not why: raise BadOp("an art direction edit needs a reason", "pass why=...")
    old = get(ad, path)
    _write(ad, path, val)
    new = get(ad, path)
    if _is_num(new) and isinstance(val, (int, float)):
        lo, hi = new["range"]
        if not lo <= val <= hi:
            new["range"] = [min(lo, val), max(hi, val)]; new["note"] = f"range widened by edit: {why}"
    ad["locked"][path] = {"value": val, "why": why, "source": source}
    ad["decisions"].append({"at": path, "value": val, "because": [why], "src": source, "edit": True, "was": old.get("value") if _is_num(old) else old})
    return new


def annotate_reference(ad, path, purpose, take, ignore=(), region=None, source="ai"):
    """a reference with its specific purpose: what to take from it and what to leave. `purpose` should name a section (colour, hand, staging ...)."""
    if not purpose or not take: raise BadOp("a reference needs a purpose and what to take from it", "say what this picture is for")
    r = {"id": BR._next_id(ad["references"], "ref"), "path": path, "purpose": purpose, "take": take, "ignore": list(ignore), "region": region, "source": source}
    ad["references"].append(r)
    return r


# ---- validation


def _nums(node, path=""):
    if _is_num(node): yield path, node; return
    if isinstance(node, dict):
        for k, v in node.items(): yield from _nums(v, f"{path}.{k}" if path else k)
    elif isinstance(node, list):
        for i, v in enumerate(node): yield from _nums(v, f"{path}.{i}")


def _strings(node, path=""):
    if isinstance(node, str): yield path, node
    elif isinstance(node, dict):
        for k, v in node.items(): yield from _strings(v, f"{path}.{k}" if path else k)
    elif isinstance(node, list):
        for i, v in enumerate(node): yield from _strings(v, f"{path}.{i}")


def validate(ad):
    P = BR.P; probs = []
    if ad.get("easel_artdirection") != SCHEMA: probs.append(P("AD_SCHEMA", "easel_artdirection", f"found {ad.get('easel_artdirection')!r}", f"this engine reads {SCHEMA}"))
    for s in SECTIONS:
        if s not in ad: probs.append(P("AD_MISSING", s, "section missing", "run derive() or add the section"))
        elif isinstance(ad[s], str): probs.append(P("AD_NAME_ONLY", s, f"section is the bare name {ad[s]!r}", "write relationships: numbers, roles, rules"))
    for where, n in _nums(ad):
        v, (lo, hi) = n["value"], n["range"]
        if n.get("prov") not in PROVENANCE: probs.append(P("AD_PROVENANCE", where, f"prov {n.get('prov')!r}", f"one of {', '.join(PROVENANCE)}"))
        if not n.get("src"): probs.append(P("AD_NO_SOURCE", where, "a number with no source", "name the source, or say estimated"))
        if isinstance(v, (int, float)) and not lo <= v <= hi: probs.append(P("AD_RANGE", where, f"{v} outside its range [{lo}, {hi}]", "bring it in or widen the range deliberately through edit()"))
        if lo > hi: probs.append(P("AD_RANGE", where, f"range [{lo}, {hi}] is backwards", "fix the range"))
    banned_ok = {"decisions", "references"}
    for where, text in _strings(ad):
        if where.split(".")[0] in banned_ok: continue
        low = text.lower()
        for name in NAME_ONLY:
            if name in low: probs.append(P("AD_NAME_ONLY", where, f"names '{name}' instead of describing a relationship", "state the shapes, line, value and colour relationships you mean"))
    if isinstance(ad.get("line"), dict) and isinstance(ad["line"].get("ratio"), dict):
        r = ad["line"]["ratio"]
        if not (r["outer"] >= r["interior"] >= r["detail"] > 0): probs.append(P("AD_LINE_ORDER", "line.ratio", f"{r}", "outer >= interior >= detail > 0"))
    if isinstance(ad.get("value"), dict):
        if ad["value"].get("key") not in VALUE_KEYS: probs.append(P("AD_VALUE", "value.key", f"{ad['value'].get('key')!r}", f"one of {', '.join(VALUE_KEYS)}"))
    if isinstance(ad.get("colour"), dict):
        c = ad["colour"]; roles = c.get("roles", {})
        if roles and roles.get("base", 0) + roles.get("subordinate", 0) + roles.get("accent", 0) != 100: probs.append(P("AD_ROLES", "colour.roles", f"{roles}", "base + subordinate + accent = 100"))
        if roles and not roles.get("base", 0) > roles.get("subordinate", 0) >= roles.get("accent", 0): probs.append(P("AD_ROLES", "colour.roles", "the shares should fall base > subordinate >= accent (DATA/color_theory/rules.json hues_not_equal)", "reorder"))
        h = c.get("hierarchy", [])
        ceilings = [x.get("chroma_max", 0) for x in h]
        if ceilings != sorted(ceilings, reverse=True): probs.append(P("AD_SATURATION_ORDER", "colour.hierarchy", f"{ceilings}", "ceilings must fall from accent to background"))
    if isinstance(ad.get("edges"), dict) and isinstance(ad["edges"].get("mix"), dict):
        t = sum(v["value"] for v in ad["edges"]["mix"].values())
        if not 0.85 <= t <= 1.15: probs.append(P("AD_EDGE_MIX", "edges.mix", f"shares sum to {t:.2f}", "about 1.0"))
    for r in ad.get("references", []) if isinstance(ad.get("references"), list) else []:
        if not r.get("purpose") or not r.get("take"): probs.append(P("AD_REFERENCE", f"references.{r.get('id')}", "a reference without its purpose is a mood board", "say what it is for and what to take"))
    return probs


# ---- queries


def _subject(ad, sid=None):
    if sid is None: sid = next(iter(ad["subjects"]), None)
    if sid not in ad["subjects"]: raise BadOp(f"no subject '{sid}' in the art direction", f"one of {list(ad['subjects'])}")
    return ad["subjects"][sid]


def figure_spec(ad, sid=None):
    """keys for the existing figure op; None for a subject that is not a human figure"""
    return copy.deepcopy(_subject(ad, sid)["proportions"].get("figure_spec"))


def weights_op(ad, figure_h=600.0):
    """an ordinary weights op for a figure this tall (drawing units)"""
    L = ad["line"]; outer = L["outer_permille_of_figure_h"]["value"] * figure_h / 1000.0; r = L["ratio"]
    return {"op": "weights", "outer": _r(outer, 2), "inner": _r(outer * r["interior"], 2), "detail": _r(outer * r["detail"], 2)}


def value_limits(ad):
    v = ad["value"]; return {"key": v["key"], "median_L": v["median_L"]["range"], "contrast_p5_p95": v["contrast_p5_p95"]["range"], "dominant_family_share": v["dominant_family_share"]["range"], "black_share_max": v["black_share"]["range"][1], "pure_extreme_share_max": v["pure_extreme_share_max"]["value"], "significant_masses": v["significant_masses"]["range"]}


def saturation_ceiling(ad, role="background"):
    for h in ad["colour"]["hierarchy"]:
        if h["role"] == role: return h["chroma_max"]
    raise BadOp(f"no colour role '{role}'", f"one of {[h['role'] for h in ad['colour']['hierarchy']]}")


def material(ad, name):
    """the treatment for any material, in use or not, so one table can serve unrelated props"""
    t = ad["materials"]["table"].get(name) or MATERIALS.get(name)
    if t is None: raise BadOp(f"no material '{name}'", f"one of {', '.join(sorted(MATERIALS))}")
    return copy.deepcopy(t)


def detail_budget(ad, zone="focal"): return ad["focal"]["detail_budget"][zone]
def omissions(ad): return list(ad["focal"]["omit"])
def references(ad, purpose=None): return [r for r in ad["references"] if purpose is None or purpose.lower() in r["purpose"].lower()]
def rules(ad, applies=None): return [r for r in ad["character_rules"] if applies is None or r["applies"] in (applies, "all")]
def features(ad, sid=None): return {k: v for k, v in _subject(ad, sid).items() if k in ("eye", "mouth", "jaw", "hand", "hair")}
def palette_seed(ad): return copy.deepcopy(ad["colour"]["palette_seeds"])


QUERIES = {"figure_spec": figure_spec, "weights_op": weights_op, "value_limits": value_limits, "saturation_ceiling": saturation_ceiling, "material": material, "detail_budget": detail_budget, "omissions": omissions, "references": references, "rules": rules, "features": features, "palette_seed": palette_seed}


def query(ad, name, **kw):
    if name not in QUERIES: raise BadOp(f"no art direction query '{name}'", f"one of {', '.join(QUERIES)}")
    return QUERIES[name](ad, **kw)


# ---- declared limits against an actual picture


def check_picture(ad, rgb, masks=None):
    """measure a picture against this direction's declared limits. rgb: array H,W,3 in 0..1 or 0..255. masks: optional {role: bool array} for the saturation hierarchy.
    Checks only say whether the picture is inside what was declared; they say nothing about beauty."""
    import numpy as np, pen, harmony as HM
    a = np.asarray(rgb, float)[..., :3]
    if a.max() > 1.5: a = a / 255.0
    lab = pen.lab(a); L = lab[..., 0].ravel(); C = np.hypot(lab[..., 1], lab[..., 2])
    v = value_limits(ad); P = BR.P; probs = []
    med, p5, p95 = float(np.median(L)), float(np.percentile(L, 5)), float(np.percentile(L, 95)); rng = p95 - p5
    black = float((L < 4).mean()); white = float((L > 97).mean())
    stats = {"median_L": _r(med, 1), "contrast_p5_p95": _r(rng, 1), "black_share": _r(black, 4), "white_share": _r(white, 4)}
    lo, hi = v["median_L"]
    if not lo <= med <= hi: probs.append(P("AD_VALUE_KEY", "value", f"median L* {med:.0f} is outside the {v['key']} key [{lo}, {hi}]", "reshape the big value masses toward the declared key, or change the direction", "WARN"))
    lo, hi = v["contrast_p5_p95"]
    if not lo <= rng <= hi: probs.append(P("AD_VALUE_RANGE", "value", f"p5-p95 L* range {rng:.0f} is outside [{lo}, {hi}]", "compress or extend the value range", "WARN"))
    if black > v["black_share_max"] and black > v["pure_extreme_share_max"]: probs.append(P("AD_BLACK_SHARE", "value", f"{black * 100:.1f}% solid black, limit {v['black_share_max'] * 100:.1f}%", "lift the darkest large areas off black", "WARN"))
    if white > v["pure_extreme_share_max"]: probs.append(P("AD_WHITE_SHARE", "value", f"{white * 100:.1f}% near pure white, limit {v['pure_extreme_share_max'] * 100:.0f}%", "keep pure light for small accents", "WARN"))
    cs = HM.colour_stats(a, np.ones(a.shape[:2], bool))
    if cs:
        stats.update({"loud_count": cs["loud_count"], "main_hue_share": cs["main_hue_share"]})
        mx = ad["colour"]["loud_voices_max"]["value"]
        if cs["loud_count"] > mx: probs.append(P("AD_LOUD", "colour", f"{cs['loud_count']} loud hue families, the direction allows {mx}", "mute all but the declared accent", "WARN"))
    if masks:
        seen = []
        for h in ad["colour"]["hierarchy"]:
            m = masks.get(h["role"])
            if m is None or not np.any(m): continue
            p90 = float(np.percentile(C[np.asarray(m, bool)], 90)); stats[f"chroma_p90_{h['role']}"] = _r(p90, 1)
            if p90 > h["chroma_max"]: probs.append(P("AD_SATURATION", h["role"], f"chroma p90 {p90:.0f} over the {h['role']} ceiling {h['chroma_max']}", "lower its saturation or move the loud colour to the accent", "WARN"))
            seen.append((h["role"], p90))
        for (ra, a_), (rb, b_) in zip(seen, seen[1:]):
            if b_ > a_ + 4: probs.append(P("AD_SATURATION_ORDER", f"{ra}>{rb}", f"{rb} ({b_:.0f}) is more saturated than {ra} ({a_:.0f})", "restore the declared hierarchy", "WARN"))
    return {"tool": "easel.artdirection.check_picture", "result": "WARN" if probs else "PASS", "stats": stats, "limits": v, "problems": probs}


COMPARE_PATHS = ["idiom", "shape_language.primary", "line.ratio.interior", "line.outer_permille_of_figure_h.value", "value.key", "value.median_L.range", "value.contrast_p5_p95.range", "value.black_share.range", "colour.hue_relation", "colour.tone_relation", "colour.harmony", "colour.saturation", "colour.roles.base", "colour.roles.accent",
                 "colour.hierarchy.0.chroma_max", "colour.hierarchy.3.chroma_max", "colour.light.temperature", "edges.mix.lost.value", "edges.mix.hard.value", "background.detail_vs_subject.value", "background.texture_density.value", "focal.detail_budget.periphery", "staging.shot", "staging.line_pattern.pattern", "materials.used"]


def compare(ads):
    """{name: ad} -> {"table": {path: {name: value}}, "differs": [paths whose values are not all equal], "subjects": {name: per-subject summary}}"""
    table = {}
    for p in COMPARE_PATHS:
        row = {}
        for n, ad in ads.items():
            try: row[n] = get(ad, p)
            except BadOp: row[n] = None
        table[p] = row
    differs = [p for p, r in table.items() if len({json.dumps(v, sort_keys=True) for v in r.values()}) > 1]
    subj = {}
    for n, ad in ads.items():
        for sid, s in ad["subjects"].items():
            P_ = s["proportions"]
            subj[f"{n}.{sid}"] = {"family": P_["family"], "heads_tall": P_.get("heads_tall", {}).get("value"), "shape": s["shape"], "eye": (s.get("eye") or {}).get("type"), "jaw": (s.get("jaw") or {}).get("shape"), "iris": (s.get("eye") or {}).get("iris_w_of_eye", {}).get("value") if s.get("eye") else None}
    return {"table": table, "differs": differs, "subjects": subj}


# ---- storage


def store(doc): return BR.Store(doc, "artdirection", "easel_artdirection", SCHEMA, validate)
def load(doc): return store(doc).load()
def save(doc, ad, author="ai", note="", expect=None, force=False): return store(doc).save(ad, author, note, expect, force)
def history(doc): return store(doc).history()
def revision(doc, n): return store(doc).revision(n)


def _load_any(p, loader):
    if os.path.isdir(p) or p.endswith(".easel"): return loader(p)
    return json.load(open(p))


def main(argv):
    if not argv or argv[0] not in ("derive", "validate", "compare", "check"):
        print(json.dumps({"tool": "easel.artdirection", "result": "FAIL", "problems": [BR.P("BAD_INPUT", "argv", "usage", "artdirection.py derive BRIEF [--out FILE] | validate AD | compare BRIEF... | check AD IMAGE")]}, indent=1)); return 2
    cmd = argv[0]
    try:
        if cmd == "derive":
            b = BR.normalize(_load_any(argv[1], BR.load)); ad = derive(b)
            if "--out" in argv: json.dump(ad, open(argv[argv.index("--out") + 1], "w"), indent=1)
            out, rc = BR.verdict("easel.artdirection.derive", validate(ad), artdirection=ad)
        elif cmd == "validate":
            out, rc = BR.verdict("easel.artdirection.validate", validate(_load_any(argv[1], load)))
        elif cmd == "compare":
            ads = {os.path.basename(p).split(".")[0]: derive(BR.normalize(_load_any(p, BR.load))) for p in argv[1:]}
            out, rc = BR.verdict("easel.artdirection.compare", [], **compare(ads))
        else:
            from PIL import Image
            import numpy as np
            ad = _load_any(argv[1], load); out = check_picture(ad, np.asarray(Image.open(argv[2]).convert("RGB"), float) / 255.0); rc = 0
    except (BadOp, OSError, ValueError) as e:
        out, rc = BR.verdict("easel.artdirection", [BR.P("BAD_INPUT", cmd, str(e), getattr(e, "fix", "check the arguments"))])
    print(json.dumps(out, indent=1)); return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
