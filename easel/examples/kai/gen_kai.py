"""Kai (Mitch's original fighter) as easel ops. Run: python gen_kai.py > kai_ops.jsonl"""
import json, math, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
import numpy as np
import figure as FG

V = dict(arg.split("=") for arg in sys.argv[1:])
FIG = {"name": "kai", "layer": "pose", "root": [168, 244], "hu": 49, "style": "hero", "build": "heroine", "facing": 1, "ground_y": 400,
       "gesture": {"pts": [[150, 62], [180, 196], [228, 392]]}, "foreshorten": {"upper_arm_n": 0.62, "forearm_n": 0.92},
       "angles": {"pelvis_tilt": -6, "shoulder_tilt": 22, "head": -98, "foot_near": 183, "foot_far": 6,
                  "arm_near_upper": 98, "arm_near_lower": -84},
       "ik": {"an_n": [106, 389], "bend_an_n": 1, "an_f": [226, 390], "bend_an_f": 1, "wr_f": [198, 244], "bend_wr_f": -1}}
F = FG.pose(FIG); J = {k: np.asarray(v) for k, v in F["joints"].items()}; hu = F["meta"]["hu"]
ops = []; A = ops.append
def p(v): return [round(float(v[0]), 2), round(float(v[1]), 2)]
def lerp(a, b, t): return a + (b - a) * t

A({"op": "palette", "colors": {"ink": "#1c1326", "skin": {"base": "#f2cdb8", "shadow": "#d39a8e"}, "hair": {"base": "#4b40b4", "shadow": "#2c2470"},
                               "vest": {"base": "#1f838a", "shadow": "#11525c"}, "wrap": {"base": "#ece2d6", "shadow": "#b9a698"},
                               "sash": {"base": "#d3304f", "shadow": "#8a182f"}, "pants": {"base": "#4d4672", "shadow": "#2d2848"},
                               "iris": "#e8a12a", "lip": "#c24a62", "accent": "#e04cb0", "accent2": "#8f62f2", "white": "#fff8f2",
                               "rim": "#a8ecff", "shoe": "#2a2233", "strap": "#14353c"}, "label": "palette"})
A({"op": "light", "dir": [-0.55, -0.83]})
A({"op": "weights", "outer": 3.7, "inner": 1.7, "detail": 1.05, "hair": 0.6})
A(dict(FIG, op="figure", label="pose"))

# ------------------------------------------------------------- hair stream (behind everything): an S that streams back
hc = J["head_c"]; crown = J["crown"]
stream_top = [p(hc + [hu * 0.32, -hu * 0.42]), p(hc + [hu * 0.62, -hu * 0.18])]
# the stream: wide at the root, flows OUT to the right on the wind, swings back down and out again (an S), thin tip
# the stream: a tapered S ribbon (centreline + widths), wide at the root, flowing out on the wind, thin pointed tip
C = [hc + [hu * 0.35, -hu * 0.12], hc + [hu * 1.4, -hu * 0.22], hc + [hu * 2.45, hu * 0.25], hc + [hu * 2.7, hu * 1.05],
     hc + [hu * 2.2, hu * 1.8], hc + [hu * 2.25, hu * 2.55], hc + [hu * 2.95, hu * 3.05], hc + [hu * 3.7, hu * 3.2]]
Wd = [hu * 0.95, hu * 0.8, hu * 0.62, hu * 0.5, hu * 0.42, hu * 0.34, hu * 0.2, hu * 0.04]
import pen as _pen
_rib, _ = _pen.tube([tuple(c) for c in C], Wd, round=0.5)
S = [list(map(float, q)) for q in list(_rib.exterior.coords)[::3]]
A({"op": "layer", "name": "hair_back", "kind": "vector"})
# ------------------------------------------------------------- far arm (chambered at the waist): wrapped forearm + fist
A({"op": "layer", "name": "far_arm", "kind": "vector"})
A({"op": "limb", "figure": "kai", "bone": "upper_arm_f", "layer": "far_arm", "id": "uarm_f", "fill": "skin", "flex": 0.8})
A({"op": "limb", "figure": "kai", "bone": "forearm_f", "layer": "far_arm", "id": "farm_f", "fill": "skin", "flex": 0.4})
el, wr = J["el_f"], J["wr_f"]
A({"op": "shape", "layer": "far_arm", "id": "wrap_f", "line": None, "shape": {"type": "intersection", "of": [{"type": "ref", "id": "farm_f"},
   {"type": "poly", "points": [p(lerp(el, wr, 0.3) + [0, -40]), p(lerp(el, wr, 0.3) + [0, 40]), p(wr + [0, 40]), p(wr + [0, -40])]}]}, "fill": "wrap"})
A({"op": "fist", "figure": "kai", "side": "f", "layer": "far_arm", "id": "fist_f", "fill": "skin", "dir": 180, "thumb_side": -1})
# ------------------------------------------------------------- far leg in trousers
A({"op": "layer", "name": "far_leg", "kind": "vector"})
A({"op": "limb", "figure": "kai", "bone": "thigh_f", "layer": "far_leg", "id": "thigh_f", "fill": "pants", "scale": 1.18, "form": False})
A({"op": "limb", "figure": "kai", "bone": "calf_f", "layer": "far_leg", "id": "calf_f", "fill": "pants", "scale": 1.2, "flex": 0.3, "form": False})
A({"op": "shape", "layer": "far_leg", "id": "leg_f", "line": None, "fill": "pants", "shape": {"type": "offset", "d": 0.0, "of": {"type": "union", "of": [{"type": "ref", "id": "thigh_f"}, {"type": "ref", "id": "calf_f"}]}}})
A({"op": "foot", "figure": "kai", "side": "f", "layer": "far_leg", "id": "foot_f", "fill": "wrap"})
# ------------------------------------------------------------- body: torso, neck, head
A({"op": "layer", "name": "body", "kind": "vector"})
A({"op": "torso", "figure": "kai", "layer": "body", "id": "torso", "fill": "skin"})
A({"op": "limb", "figure": "kai", "bone": "neck", "layer": "body", "id": "neck", "fill": "skin", "cap": False})
A({"op": "face", "figure": "kai", "name": "kai", "layer": "face", "detail_layer": "face_ink", "head_layer": "body", "yaw": -24, "pitch": 6,
   "style": "simple", "type": "fierce", "light_side": -1, "colors": {"brow": "hair"}})
# ------------------------------------------------------------- costume: high-neck halter vest, diagonal strap, trousers top, sash
A({"op": "layer", "name": "costume", "kind": "vector"})
nk, wa, sn, sf = J["neck"], J["waist"], J["sh_n"], J["sh_f"]
rib_low = lerp(nk, wa, 0.78)
vest_poly = [p(nk + [-hu * 0.22, -hu * 0.55]), p(nk + [hu * 0.24, -hu * 0.55]), p(lerp(nk, sf, 0.45) + [0, hu * 0.25]), p(sf + [-hu * 0.12, hu * 0.55]),
             p(rib_low + [hu * 0.9, hu * 0.05]), p(rib_low + [hu * 0.4, hu * 0.2]), p(rib_low + [-hu * 0.1, hu * 0.25]), p(rib_low + [-hu * 0.6, hu * 0.22]),
             p(rib_low + [-hu * 0.9, hu * 0.12]), p(sn + [hu * 0.12, hu * 0.55]), p(lerp(nk, sn, 0.45) + [0, hu * 0.25])]
A({"op": "shape", "layer": "costume", "id": "vest", "line": None, "fill": "vest",
   "shape": {"type": "intersection", "of": [{"type": "union", "of": [{"type": "ref", "id": "torso"}, {"type": "ref", "id": "neck"}]}, {"type": "poly", "points": vest_poly}]}})
a0 = lerp(nk, sf, 0.55) + [0, hu * 0.05]; b0 = rib_low + [-hu * 0.7, hu * 0.2]; dd = (b0 - a0) / np.hypot(*(b0 - a0)); nn = np.array([-dd[1], dd[0]]) * hu * 0.11
A({"op": "shape", "layer": "costume", "id": "strap", "line": None, "fill": "strap",
   "shape": {"type": "intersection", "of": [{"type": "ref", "id": "vest"},
             {"type": "poly", "points": [p(a0 - nn - dd * 20), p(a0 + nn - dd * 20), p(b0 + nn + dd * 20), p(b0 - nn + dd * 20)]}]}})   # diagonal strap
pel = J["pelvis"]
hip_poly = [p(wa + [-hu * 1.2, hu * 0.25]), p(wa + [hu * 1.2, hu * 0.2]), p(pel + [hu * 1.3, hu * 1.2]), p(pel + [-hu * 1.3, hu * 1.2])]
A({"op": "shape", "layer": "costume", "id": "pants_top", "line": None, "fill": "pants",
   "shape": {"type": "intersection", "of": [{"type": "ref", "id": "torso"}, {"type": "poly", "points": hip_poly}]}})
sash_poly = [p(wa + [-hu * 1.2, hu * 0.08]), p(wa + [-hu * 0.4, hu * 0.16]), p(wa + [hu * 0.4, hu * 0.14]), p(wa + [hu * 1.2, hu * 0.02]),
             p(wa + [hu * 1.2, hu * 0.42]), p(wa + [hu * 0.4, hu * 0.56]), p(wa + [-hu * 0.4, hu * 0.58]), p(wa + [-hu * 1.2, hu * 0.48])]   # cross-section curves
A({"op": "shape", "layer": "costume", "id": "sash", "line": None, "fill": "sash",
   "shape": {"type": "intersection", "of": [{"type": "offset", "of": {"type": "ref", "id": "torso"}, "d": 1.2}, {"type": "poly", "points": sash_poly}]}})
knot = wa + [hu * 0.72, hu * 0.3]
A({"op": "shape", "layer": "costume", "id": "sash_tail", "line": None, "fill": "sash",
   "shape": {"type": "blob", "points": [p(knot + [-6, -5]), p(knot + [7, -4]), p(knot + [hu * 0.55, hu * 0.9]), p(knot + [hu * 0.95, hu * 1.6]),
                                        p(knot + [hu * 0.7, hu * 1.75]), p(knot + [hu * 0.35, hu * 1.05]), p(knot + [-2, hu * 0.35])], "tension": 0.45}})
# ------------------------------------------------------------- near leg (lead)
A({"op": "layer", "name": "near_leg", "kind": "vector"})
A({"op": "limb", "figure": "kai", "bone": "thigh_n", "layer": "near_leg", "id": "thigh_n", "fill": "pants", "scale": 1.18, "flex": 0.5, "form": False})
A({"op": "limb", "figure": "kai", "bone": "calf_n", "layer": "near_leg", "id": "calf_n", "fill": "pants", "scale": 1.2, "form": False})
A({"op": "shape", "layer": "near_leg", "id": "leg_n", "line": None, "fill": "pants", "shape": {"type": "union", "of": [{"type": "ref", "id": "thigh_n"}, {"type": "ref", "id": "calf_n"}]}})
A({"op": "foot", "figure": "kai", "side": "n", "layer": "near_leg", "id": "foot_n", "fill": "wrap"})
# ------------------------------------------------------------- near arm (fist by the jaw)
A({"op": "layer", "name": "near_arm", "kind": "vector"})
A({"op": "limb", "figure": "kai", "bone": "upper_arm_n", "layer": "near_arm", "id": "uarm_n", "fill": "skin", "flex": 0.9})
A({"op": "limb", "figure": "kai", "bone": "forearm_n", "layer": "near_arm", "id": "farm_n", "fill": "skin", "flex": 0.5})
el, wr = J["el_n"], J["wr_n"]
d = (wr - el) / np.hypot(*(wr - el)); n_ = np.array([-d[1], d[0]])
A({"op": "shape", "layer": "near_arm", "id": "wrap_n", "line": None, "fill": "wrap", "shape": {"type": "intersection", "of": [{"type": "ref", "id": "farm_n"},
   {"type": "poly", "points": [p(lerp(el, wr, 0.32) + n_ * 30), p(lerp(el, wr, 0.32) - n_ * 30), p(wr - n_ * 30 + d * 4), p(wr + n_ * 30 + d * 4)]}]}})
A({"op": "fist", "figure": "kai", "side": "n", "layer": "near_arm", "id": "fist_n", "fill": "skin", "dir": FG._ang(wr - el) - 15, "thumb_side": 1})
# ------------------------------------------------------------- hair: back stream + front mass (outline first, then tufts)
A({"op": "hair", "layer": "hair_back", "id": "hair_stream", "skull": "kai", "mass": [p(q) for q in S], "volume": 0.14, "tufts": 7, "fill": "hair",
   "tuft_zone": [p(hc + [hu * 1.6, hu * 1.4]), p(hc + [hu * 4.0, hu * 1.4]), p(hc + [hu * 4.0, hu * 3.8]), p(hc + [hu * 1.6, hu * 3.8])], "tension": 0.3,
   "locks": [[p(hc + [hu * 0.6, -hu * 0.45]), p(hc + [hu * 1.5, -hu * 0.45]), p(hc + [hu * 2.55, hu * 0.05]), p(hc + [hu * 2.85, hu * 0.9]), p(hc + [hu * 2.45, hu * 1.6])],
             [p(hc + [hu * 0.7, hu * 0.15]), p(hc + [hu * 1.5, hu * 0.08]), p(hc + [hu * 2.3, hu * 0.5]), p(hc + [hu * 2.45, hu * 1.15]), p(hc + [hu * 2.0, hu * 1.85]), p(hc + [hu * 2.15, hu * 2.65]), p(hc + [hu * 2.9, hu * 3.15])],
             [p(hc + [hu * 2.5, hu * 1.65]), p(hc + [hu * 2.35, hu * 2.35]), p(hc + [hu * 2.95, hu * 2.9]), p(hc + [hu * 3.55, hu * 3.15])]],
   "strands": [{"points": [p(hc + [hu * 0.8, -hu * 0.33]), p(hc + [hu * 2.0, hu * 0.02]), p(hc + [hu * 2.8, hu * 0.75])], "color": "accent"},
               {"points": [p(hc + [hu * 2.45, hu * 1.6]), p(hc + [hu * 2.2, hu * 2.3]), p(hc + [hu * 2.9, hu * 3.05])], "color": "accent2"},
               {"points": [p(hc + [hu * 1.2, hu * 0.12]), p(hc + [hu * 2.1, hu * 0.42]), p(hc + [hu * 2.5, hu * 1.0])], "color": "accent2"}]})
face_win = [p(hc + [-hu * 0.42, -hu * 0.08]), p(hc + [-hu * 0.1, -hu * 0.22]), p(hc + [hu * 0.3, -hu * 0.12]), p(hc + [hu * 0.42, hu * 0.25]),
            p(hc + [hu * 0.3, hu * 0.75]), p(hc + [-hu * 0.45, hu * 0.75])]
A({"op": "hair", "layer": "hair_front", "id": "hair_front", "skull": "kai", "volume": 0.13, "face_window": face_win, "tufts": 6, "fill": "hair",
   "tuft_zone": [p(hc + [-hu * 0.7, -hu * 0.35]), p(hc + [hu * 0.35, -hu * 0.35]), p(hc + [hu * 0.35, hu * 0.9]), p(hc + [-hu * 0.7, hu * 0.9])],
   "locks": [[p(crown + [hu * 0.1, hu * 0.05]), p(hc + [-hu * 0.28, -hu * 0.2]), p(hc + [-hu * 0.42, hu * 0.25])],
             [p(crown + [hu * 0.12, hu * 0.05]), p(hc + [hu * 0.05, -hu * 0.25]), p(hc + [hu * 0.12, -hu * 0.05])]],
   "strands": [{"points": [p(crown + [hu * 0.05, hu * 0.08]), p(hc + [-hu * 0.2, -hu * 0.25]), p(hc + [-hu * 0.36, hu * 0.05])], "color": "accent2", "weight": 0.8}]})
print("\n".join(json.dumps(o) for o in ops))
