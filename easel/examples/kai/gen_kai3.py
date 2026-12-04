"""Kai v3: built ON the construction templates (book order: plan -> construct head/body -> features on anchors -> ink -> colour).
python gen_kai3.py > k3a.jsonl"""
import json, math, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
import numpy as np
import figure as FG, pen, os
RS = json.loads(os.environ.get("KAI_RS", "{}"))   # ratio-system variant: {"system": "golden", "head_div": [...], "body_div": [...], "crotch_frac": ..}

FIG = {"name": "kai", "layer": "pose", "root": [176, 246], "hu": 44, "style": "anime", "build": "anime_heroine", "facing": 1, "ground_y": 402,
       "gesture": {"pts": [[128, 74], [172, 205], [266, 396]]},
       "yaw": {"pelvis": -25, "chest": -15, "head": -22, "thigh_n": -35, "thigh_f": 10, "foot_n": -80, "foot_f": 50},   # hips face the viewer in a slight 3/4; the twist runs up the chain
       "angles": {"pelvis_tilt": -10, "shoulder_tilt": 30, "head": -104},
       "ik": {"an_n": [86, 394], "bend_an_n": 1, "an_f": [268, 396], "bend_an_f": 1, "wr_n": [96, 240], "bend_wr_n": -1, "wr_f": [168, 208], "bend_wr_f": -1}}
FIG.update({"crotch_frac": RS["crotch_frac"]} if RS.get("crotch_frac") else {})
FIG.update(RS.get("fig", {}))
F = FG.pose(FIG); J = {k: np.asarray(v) for k, v in F["joints"].items()}; hu = F["meta"]["hu"]
ops = []; A = ops.append
def p(v): return [round(float(v[0]), 2), round(float(v[1]), 2)]
def lerp(a, b, t): return a + (b - a) * t

A({"op": "palette", "colors": {"ink": "#1d1830", "skinline": "#6b3a2e", "skin": {"base": "#f6d9c8", "shadow": "#e2a99a"},
                               "hair": {"base": "#4a3fb4", "shadow": "#2a2272", "highlight": "#9b90f0"},
                               "vest": {"base": "#21909a", "shadow": "#145e68"}, "wrap": {"base": "#f1e8dc", "shadow": "#c8b6a6"},
                               "sash": {"base": "#d8304f", "shadow": "#93193a"}, "pants": {"base": "#5a5384", "shadow": "#4a4473"},
                               "iris": {"base": "#f0a52a", "deep": "#9a4a12", "light": "#ffe08a"}, "lip": "#e0707e", "accent": "#e85cbc", "accent2": "#9a72ff",
                               "white": "#fffaf6", "rim": "#b8f0ff", "shoe": {"base": "#5b4f78", "shadow": "#3b3156"}, "strap": "#173f48",
                               "lacquer": {"base": "#d4405a", "shadow": "#a62c44", "highlight": "#ffb0bb"}, "cord": {"base": "#2a9aa4", "shadow": "#16626a"},
                               "brass": "#d4a245"}, "label": "palette"})
A({"op": "style", "name": "anime"})
A({"op": "light", "dir": [-0.55, -0.83]})
A({"op": "plan", "values": {"light": 0.8, "half": 0.5, "dark": 0.22}, "focal": [140, 110], "notes": "face = focal; staff leads the eye in"})
A(dict(FIG, op="figure", label="pose"))
A({"op": "construct_body", "figure": "kai", "style": "anime", "eye_level_y": 120, "ratio_system": RS.get("system", "measured"), "divisions": RS.get("body_div", []), "label": "construct body"})
A({"op": "construct_head", "name": "kai", "figure": "kai", "view": "3q", "turn": -22, "tilt": -4, "style": RS.get("head_style", "exaggerated"), "type": "heroine", "head_scale": RS.get("head_scale", 1.08), "ratio_system": RS.get("system", "measured"), "divisions": RS.get("head_div", []), "label": "construct head"})
hc = J["head_c"]; H = hu                   # the head IS the template head (7 heads)
fc = hc
def U(x, y): return {"head": "kai", "uv": [round(x, 3), round(y, 3)]}                               # on the head surface
def O(a, b): return {"at": "@head.kai.centre", "dx": round(a * H, 2), "dy": round(b * H, 2)}       # off the surface, tied to the head
# ---------------------------------------------------------------- hair stream behind everything (tapered S ribbon)
C = [hc + [hu * 0.35, -hu * 0.2], hc + [hu * 1.45, -hu * 0.3], hc + [hu * 2.5, hu * 0.18], hc + [hu * 2.8, hu * 1.0],
     hc + [hu * 2.3, hu * 1.8], hc + [hu * 2.35, hu * 2.6], hc + [hu * 3.05, hu * 3.1], hc + [hu * 3.85, hu * 3.25]]
Wd = [hu * 1.0, hu * 0.82, hu * 0.64, hu * 0.52, hu * 0.42, hu * 0.33, hu * 0.18, hu * 0.03]
rib, _ = pen.tube([tuple(c) for c in C], Wd, round=0.5); S = [list(map(float, q)) for q in list(rib.exterior.coords)[::3]]
A({"op": "layer", "name": "hair_back", "kind": "vector"})
# ---------------------------------------------------------------- far arm: continuous form, wrap reaching the hand
A({"op": "layer", "name": "far_arm", "kind": "vector"})
A({"op": "limb", "figure": "kai", "bone": "upper_arm_f", "layer": "far_arm", "id": "uarm_f", "fill": "skin", "flex": 0.7, "form": False, "cap": False})
A({"op": "limb", "figure": "kai", "bone": "forearm_f", "layer": "far_arm", "id": "farm_f", "fill": "skin", "flex": 0.4, "form": False})
A({"op": "shape", "layer": "far_arm", "id": "arm_f", "line": None, "fill": "skin", "shape": {"type": "union", "of": [{"type": "ref", "id": "uarm_f"}, {"type": "ref", "id": "farm_f"}]}})
def wrap(el, wr, layer, iid, ref):
    d = (wr - el) / np.hypot(*(wr - el)); n_ = np.array([-d[1], d[0]])
    A({"op": "shape", "layer": layer, "id": iid, "line": None, "fill": "wrap", "shape": {"type": "intersection", "of": [{"type": "offset", "of": {"type": "ref", "id": ref}, "d": 0.6},
       {"type": "poly", "points": [p(lerp(el, wr, 0.42) + n_ * 30), p(lerp(el, wr, 0.42) - n_ * 30), p(wr - n_ * 30 + d * 6), p(wr + n_ * 30 + d * 6)]}]}})
wrap(J["el_f"], J["wr_f"], "far_arm", "wrap_f", "farm_f")
# ---------------------------------------------------------------- far leg + boot
A({"op": "layer", "name": "far_leg", "kind": "vector"})
A({"op": "limb", "figure": "kai", "bone": "thigh_f", "layer": "far_leg", "id": "thigh_f", "fill": "pants", "scale": 1.0, "form": False})
A({"op": "limb", "figure": "kai", "bone": "calf_f", "layer": "far_leg", "id": "calf_f", "fill": "pants", "scale": 1.08, "flex": 0.3, "form": False})
A({"op": "shape", "layer": "far_leg", "id": "leg_f", "line": None, "fill": "pants", "shape": {"type": "union", "of": [{"type": "ref", "id": "thigh_f"}, {"type": "ref", "id": "calf_f"}]}})
def boot(side, layer):
    an, kn = J[f"an_{side}"], J[f"kn_{side}"]; d = (kn - an) / np.hypot(*(kn - an)); n_ = np.array([-d[1], d[0]])
    top = an + d * 0.62 * hu
    A({"op": "foot", "figure": "kai", "side": side, "layer": layer, "id": f"foot_{side}", "fill": "shoe", "scale": 0.86, "wraps": 0})
    A({"op": "shape", "layer": layer, "id": f"boot_{side}", "line": None, "fill": "shoe", "shape": {"type": "intersection", "of": [{"type": "offset", "of": {"type": "ref", "id": f"calf_{side}"}, "d": 0.8},
       {"type": "poly", "points": [p(top + n_ * 30), p(top - n_ * 30), p(an - n_ * 30 - d * 10), p(an + n_ * 30 - d * 10)]}]}})
    A({"op": "shape", "layer": layer, "id": f"cuff_{side}", "line": None, "fill": "wrap", "shape": {"type": "intersection", "of": [{"type": "offset", "of": {"type": "ref", "id": f"calf_{side}"}, "d": 1.4},
       {"type": "poly", "points": [p(top + n_ * 30 + d * 3), p(top - n_ * 30 + d * 3), p(top - n_ * 30 - d * 2.5), p(top + n_ * 30 - d * 2.5)]}]}})
boot("f", "far_leg")
# ---------------------------------------------------------------- body
A({"op": "layer", "name": "body", "kind": "vector"})
A({"op": "torso", "figure": "kai", "layer": "body", "id": "torso", "fill": "skin"})
A({"op": "limb", "figure": "kai", "bone": "neck", "layer": "body", "id": "neck", "fill": "skin", "cap": False, "scale": 0.9})
A({"op": "face", "on": "@head.kai", "name": "kai", "hide": ["brow_l"], "layer": "face", "detail_layer": "face_ink", "head_layer": "body",
   "light_side": -1, "geom": {"tilt": 12}, "colors": {"brow": "hair.deep", "line": "skinline", "lash": "hair.deep3", "nose": "skin.shadow"}})
# ---------------------------------------------------------------- costume
A({"op": "layer", "name": "costume", "kind": "vector"})
nk, wa, sn, sf = J["neck"], J["waist"], J["sh_n"], J["sh_f"]; rib_low = lerp(nk, wa, 0.8)
vest_poly = [p(nk + [-hu * 0.2, -hu * 0.6]), p(nk + [hu * 0.22, -hu * 0.6]), p(lerp(nk, sf, 0.45) + [0, hu * 0.22]), p(sf + [-hu * 0.14, hu * 0.55]),
             p(rib_low + [hu * 0.85, hu * 0.05]), p(rib_low + [hu * 0.4, hu * 0.2]), p(rib_low + [-hu * 0.1, hu * 0.25]), p(rib_low + [-hu * 0.6, hu * 0.22]),
             p(rib_low + [-hu * 0.85, hu * 0.12]), p(sn + [hu * 0.14, hu * 0.55]), p(lerp(nk, sn, 0.45) + [0, hu * 0.22])]
A({"op": "shape", "layer": "costume", "id": "vest", "line": None, "fill": "vest",
   "shape": {"type": "intersection", "of": [{"type": "union", "of": [{"type": "ref", "id": "torso"}, {"type": "ref", "id": "neck"}]}, {"type": "poly", "points": vest_poly}]}})
a0 = lerp(nk, sf, 0.55) + [0, hu * 0.05]; b0 = rib_low + [-hu * 0.7, hu * 0.2]; dd = (b0 - a0) / np.hypot(*(b0 - a0)); nn = np.array([-dd[1], dd[0]]) * hu * 0.1
A({"op": "shape", "layer": "costume", "id": "strap", "line": None, "fill": "strap", "shape": {"type": "intersection", "of": [{"type": "ref", "id": "vest"},
   {"type": "poly", "points": [p(a0 - nn - dd * 20), p(a0 + nn - dd * 20), p(b0 + nn + dd * 20), p(b0 - nn + dd * 20)]}]}})
pel = J["pelvis"]
A({"op": "shape", "layer": "costume", "id": "pants_top", "line": None, "fill": "pants", "shape": {"type": "intersection", "of": [{"type": "ref", "id": "torso"},
   {"type": "poly", "points": [p(wa + [-hu * 1.2, hu * 0.25]), p(wa + [hu * 1.2, hu * 0.2]), p(pel + [hu * 1.3, hu * 1.2]), p(pel + [-hu * 1.3, hu * 1.2])]}]}})
A({"op": "shape", "layer": "costume", "id": "sash", "line": None, "fill": "sash", "shape": {"type": "intersection", "of": [{"type": "offset", "of": {"type": "ref", "id": "torso"}, "d": 1.0},
   {"type": "poly", "points": [p(wa + [-hu * 1.2, hu * 0.20]), p(wa + [-hu * 0.4, hu * 0.28]), p(wa + [hu * 0.4, hu * 0.26]), p(wa + [hu * 1.2, hu * 0.14]),
                               p(wa + [hu * 1.2, hu * 0.46]), p(wa + [hu * 0.4, hu * 0.58]), p(wa + [-hu * 0.4, hu * 0.60]), p(wa + [-hu * 1.2, hu * 0.52])]}]}})
knot = wa + [hu * 0.40, hu * 0.40]                 # tied on the front of the far hip (off the centre line); the belly continues into the hips above it
A({"op": "shape", "layer": "costume", "id": "sash_knot", "line": None, "fill": "sash", "shape": {"type": "blob", "points": [p(knot + [-hu * 0.17, -hu * 0.12]), p(knot + [hu * 0.15, -hu * 0.14]), p(knot + [hu * 0.19, hu * 0.1]), p(knot + [-hu * 0.14, hu * 0.14])], "tension": 0.5}})
A({"op": "shape", "layer": "costume", "id": "sash_tail", "line": None, "fill": "sash", "shape": {"type": "blob", "points": [p(knot + [-5, -4]), p(knot + [6, -3]),
   p(knot + [hu * 0.42, hu * 0.5]), p(knot + [hu * 0.62, hu * 0.88]), p(knot + [hu * 0.4, hu * 0.98]), p(knot + [hu * 0.14, hu * 0.6]), p(knot + [-2, hu * 0.3])], "tension": 0.45}})
# ---------------------------------------------------------------- near leg + boot
A({"op": "layer", "name": "near_leg", "kind": "vector"})
A({"op": "limb", "figure": "kai", "bone": "thigh_n", "layer": "near_leg", "id": "thigh_n", "fill": "pants", "scale": 1.0, "flex": 0.5, "form": False})
A({"op": "limb", "figure": "kai", "bone": "calf_n", "layer": "near_leg", "id": "calf_n", "fill": "pants", "scale": 1.08, "form": False})
A({"op": "shape", "layer": "near_leg", "id": "leg_n", "line": None, "fill": "pants", "shape": {"type": "union", "of": [{"type": "ref", "id": "thigh_n"}, {"type": "ref", "id": "calf_n"}]}})
boot("n", "near_leg")
# ---------------------------------------------------------------- near arm (continuous) + wrap
A({"op": "layer", "name": "near_arm", "kind": "vector"})
A({"op": "limb", "figure": "kai", "bone": "upper_arm_n", "layer": "near_arm", "id": "uarm_n", "fill": "skin", "flex": 0.8, "form": False, "cap_scale": 1.3})
A({"op": "limb", "figure": "kai", "bone": "forearm_n", "layer": "near_arm", "id": "farm_n", "fill": "skin", "flex": 0.5, "form": False})
A({"op": "shape", "layer": "near_arm", "id": "arm_n", "line": None, "fill": "skin", "shape": {"type": "union", "of": [{"type": "ref", "id": "uarm_n"}, {"type": "ref", "id": "farm_n"}]}})
wrap(J["el_n"], J["wr_n"], "near_arm", "wrap_n", "farm_n")
# ---------------------------------------------------------------- the staff (original: crimson lacquer, teal cord grips, brass ferrules)
A({"op": "weapon", "layer": "weapon", "id": "staff", "band_color": "brass", "hand_fill": "skin",
   "attach": {"figure": "kai", "grips": [{"hand": "n", "at": 0.31}, {"hand": "f", "at": 0.71}]},
   "parts": [{"part": "cap", "len": 0.035, "width": 0.019, "material": "brass", "color": "brass"},
             {"part": "shaft", "len": 0.215, "width": 0.0175, "material": "lacquer", "color": "lacquer"},
             {"part": "grip", "len": 0.12, "width": 0.0165, "material": "cord_wrap", "color": "cord", "wrap": "lattice"},
             {"part": "shaft", "id": "shaft_mid", "len": 0.28, "width": 0.0175, "material": "lacquer", "color": "lacquer"},
             {"part": "grip", "id": "grip_low", "len": 0.12, "width": 0.0165, "material": "cord_wrap", "color": "cord", "wrap": "lattice"},
             {"part": "shaft", "id": "shaft_low", "len": 0.195, "width": 0.0175, "material": "lacquer", "color": "lacquer"},
             {"part": "cap", "id": "cap_low", "len": 0.035, "width": 0.019, "material": "brass", "color": "brass"}], "label": "staff"})
# ---------------------------------------------------------------- hair (anime): front mass, layered pointed bangs, side locks, spikes, angel ring
def offs(path, d):   # the stream centreline shifted sideways by d (hu) - one layered clump
    P_ = np.asarray(path, float); tg = np.gradient(P_, axis=0); tg /= np.hypot(tg[:, 0], tg[:, 1])[:, None]
    return P_ + np.c_[-tg[:, 1], tg[:, 0]] * d * hu
CC = np.asarray(C)
clumps = [{"path": [p(q) for q in CC], "w": round(hu * 0.5, 2), "taper": 1.3, "gather": 0.6, "edges": [False, True]},
          {"path": [p(q) for q in offs(CC[1:7], -0.25)], "w": round(hu * 0.3, 2), "taper": 1.5, "kink": 0.4, "gather": 0.8, "edges": [True, False]},
          {"path": [p(q) for q in offs(CC[2:], 0.25)] + [p(CC[-1] + [hu * 0.55, hu * 0.25])], "w": round(hu * 0.28, 2), "taper": 1.4, "gather": 0.8, "edges": [False, True]},
          {"path": [p(q) for q in offs(CC[3:7], 0.05)] + [p(CC[6] + [hu * 0.25, hu * 0.45])], "w": round(hu * 0.22, 2), "taper": 1.6, "kink": -0.5, "gather": 0.8, "edges": [True, False]}]
fly = [[CC[-2] + [hu * 0.1, -hu * 0.2], CC[-2] + [hu * 0.6, -hu * 0.42], CC[-2] + [hu * 1.0, -hu * 0.3]],
       [CC[4] + [hu * 0.3, 0], CC[4] + [hu * 0.75, hu * 0.1], CC[4] + [hu * 0.95, hu * 0.42]],
       [CC[2] + [0, -hu * 0.35], CC[2] + [hu * 0.45, -hu * 0.55], CC[2] + [hu * 0.8, -hu * 0.45]]]
A({"op": "hair", "on": "@head.kai", "layer": "hair_back", "id": "hair_stream", "volume": 0.15, "tufts": 0, "fill": "hair",
   "clumps": clumps, "lock_color": "hair.deep3",
   "strands": [{"points": [p(hc + [hu * 0.8, -hu * 0.33]), p(hc + [hu * 2.0, hu * 0.02]), p(hc + [hu * 2.8, hu * 0.75])], "color": "accent"}]
              + [{"points": [p(q) for q in f], "color": "hair.deep3", "weight": 0.45, "spill": 30} for f in fly]})
# bangs: roots ON the template hairline, tips between the brow and eye lines (two strands cross the eyes)
part_x = 0.25
bangs = []
for x, tip_y, w, dx in ((-0.95, -0.02, 0.085, -0.18), (-0.64, 0.24, 0.1, -0.15), (-0.31, 0.06, 0.095, -0.12), (-0.02, 0.32, 0.08, -0.05),
                        (0.24, 0.0, 0.09, 0.05), (0.49, 0.26, 0.085, 0.12), (0.75, 0.04, 0.075, 0.18)):
    bangs.append({"root": U(x, -0.6 + 0.12 * abs(x - part_x) ** 1.5), "tip": U(x + dx, tip_y), "w": round(w * H, 2),
                  "bend": 0.12 if x < part_x else -0.12, "taper": 1.7, "edges": [x >= part_x, x < part_x]})
side = [{"path": [O(-0.4, -0.3), O(-0.47, 0.15), O(-0.43, 0.55), O(-0.33, 0.78)], "w": round(0.085 * H, 2), "taper": 1.5},
        {"path": [O(0.36, -0.28), O(0.43, 0.1), O(0.4, 0.48), O(0.31, 0.7)], "w": round(0.075 * H, 2), "taper": 1.5}]
face_win = [U(-0.85, -0.42), U(0.8, -0.46), O(0.42, 0.3), O(0.3, 0.8), O(-0.45, 0.8)]
A({"op": "hair", "on": "@head.kai", "layer": "hair_front", "id": "hair_front", "volume": 0.14, "face_window": face_win, "tufts": 0, "fill": "hair",
   "bangs": bangs, "clumps": side, "lock_color": "hair.deep3",
   "angel_ring": {"broken": True, "c": U(-0.05, -0.2), "r": [0.42 * H, 0.43 * H], "w": 0.08 * H, "rotate": -8, "n": 4, "span": [205, 335]},
   "strands": [{"points": [U(-0.15, -0.6), U(-0.25, -0.1), U(-0.33, 0.34)], "color": "hair.deep3", "weight": 0.35, "spill": 12},
               {"points": [U(0.38, -0.6), U(0.44, -0.04), U(0.54, 0.4)], "color": "hair.deep3", "weight": 0.3, "spill": 12}]})
print("\n".join(json.dumps(o) for o in ops))
