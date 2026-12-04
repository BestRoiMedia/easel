"""Vesna: original adult anime heroine, drawn by easel over a refstudio pose. python gen_vesna.py > a.jsonl"""
import json, math, sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
import numpy as np
import figure as FG, pen
HERE = os.path.dirname(os.path.abspath(sys.argv[0])) if sys.argv[0] else "."
er = json.load(open(HERE + "/ref/easel_ref.json"))["front"]; jr = json.load(open(HERE + "/ref/joints.json"))["views"]["front"]
GROUND, CX = 496.0, 160.0
wj = jr["joints"]
def swap(k):       # easel's "n" limbs are image-left (the character's R); the export's n/f mean nearer the camera
    if k[-2:] not in ("_n", "_f"): return k
    near = er["near_leg"] if k[:2] in ("hi", "kn", "an", "to") else er["near_arm"]
    return (k[:-1] + ("f" if k.endswith("n") else "n")) if near == "L" else k
ER = {swap(k): np.asarray(v, float) for k, v in er["doll_joints"].items()}
def w3(n): return np.asarray(wj[n]["head"]["world"], float)
ppm = np.hypot(*(np.asarray(wj["upperleg01.L"]["head"]["xy"]) - wj["upperleg01.R"]["head"]["xy"])) / np.linalg.norm(w3("upperleg01.L") - w3("upperleg01.R"))
BASE = {"name": "vesna", "layer": "pose", "root": [CX, 270], "hu": 50, "style": "anime", "build": "anime_heroine", "facing": 1, "ground_y": GROUND,
        "yaw": {"pelvis": 0, "chest": 0, "head": -18, "thigh_n": -8, "thigh_f": 8, "foot_n": -40, "foot_f": 35},
        "angles": {"pelvis_tilt": 11, "shoulder_tilt": -13, "head": -90}, "gesture": {"pts": [[CX - 14, 120], [CX + 18, 225], [CX + 2, 320]]}}
J0 = {k: np.asarray(v) for k, v in FG.pose(BASE)["joints"].items()}
dist = lambda a, b: float(np.hypot(*(J0[a] - J0[b])))
SL = (dist("hip_n", "kn_n") + dist("kn_n", "an_n")) / ((np.linalg.norm(w3("upperleg01.R") - w3("lowerleg01.R")) + np.linalg.norm(w3("lowerleg01.R") - w3("foot.R"))) * ppm)
SA_ = (dist("sh_n", "el_n") + dist("el_n", "wr_n")) / ((np.linalg.norm(w3("upperarm01.R") - w3("lowerarm01.R")) + np.linalg.norm(w3("lowerarm01.R") - w3("wrist.R"))) * ppm)
foot_h = 0.075 * ppm * SL
BASE["root"] = [CX, round(float(GROUND - foot_h - max(ER["an_n"][1] - ER["hip_n"][1], ER["an_f"][1] - ER["hip_f"][1]) * SL), 2)]
J0 = {k: np.asarray(v) for k, v in FG.pose(BASE)["joints"].items()}
D = {}
for t in "nf":
    D["an_" + t] = J0["hip_" + t] + (ER["an_" + t] - ER["hip_" + t]) * SL; D["an_" + t][1] = GROUND - foot_h + 7.3 - (0 if t == "n" else 5); D["kn_" + t] = J0["hip_" + t] + (ER["kn_" + t] - ER["hip_" + t]) * SL
    D["wr_" + t] = J0["sh_" + t] + (ER["wr_" + t] - ER["sh_" + t]) * SA_; D["wr_" + t] += np.array([(14.0 if t == "n" else -14.0), -14.0]); D["el_" + t] = J0["sh_" + t] + (ER["el_" + t] - ER["sh_" + t]) * SA_
D = {k: [round(float(v[0]), 2), round(float(v[1]), 2)] for k, v in D.items()}
FIG = dict(BASE, ik={"an_n": D["an_n"], "an_f": D["an_f"], "wr_n": D["wr_n"], "wr_f": D["wr_f"]})
best = dict(FIG["ik"])
for tag, jt in (("an_n", "kn_n"), ("an_f", "kn_f"), ("wr_n", "el_n"), ("wr_f", "el_f")):
    sc = {}
    for b in (1, -1): sc[b] = float(np.hypot(*(np.asarray(FG.pose(dict(FIG, ik=dict(best, **{"bend_" + tag: b})))["joints"][jt]) - np.asarray(D[jt]))))
    best["bend_" + tag] = min(sc, key=sc.get)
FIG["ik"] = best
F = FG.pose(FIG); J = {k: np.asarray(v) for k, v in F["joints"].items()}; hu = F["meta"]["hu"]
ops = []; A = ops.append
def p(v): return [round(float(v[0]), 2), round(float(v[1]), 2)]
def lerp(a, b, t): return a + (b - a) * t
def U(x, y): return {"head": "vesna", "uv": [round(x, 3), round(y, 3)]}
def O(a, b): return {"at": "@head.vesna.centre", "dx": round(a * hu, 2), "dy": round(b * hu, 2)}
def band(a, b, half, hi=0.0):     # quad across the limb from point a to point b
    d = (b - a) / np.hypot(*(b - a)); n_ = np.array([-d[1], d[0]]) * half
    return [p(a + n_ - d * hi), p(a - n_ - d * hi), p(b - n_ + d * hi), p(b + n_ + d * hi)]
A({"op": "palette", "colors": {"ink": "#22162a", "skinline": "#7a3f33", "garmentline": "#16121f", "bootline": "#30121f",
    "skin": {"base": "#f8dfcd", "shadow": "#e6ab9c"}, "hair": {"base": "#a83a68", "shadow": "#6e2152", "highlight": "#f09ab8"},
    "top": {"base": "#2a2536", "shadow": "#191522"}, "shorts": {"base": "#2a2536", "shadow": "#191522"}, "boot": {"base": "#7a2240", "shadow": "#4f1230"},
    "gold": {"base": "#e0b24f", "shadow": "#a87a26"}, "iris": {"base": "#2fa37a", "deep": "#0f5a4a", "light": "#a6f0c8"}, "lip": "#d65f76",
    "accent": "#f0a6c4", "accent2": "#b77cf0", "white": "#fffaf6", "rim": "#ffe9d6"}, "label": "palette"})
A({"op": "style", "name": "anime"}); A({"op": "light", "dir": [-0.55, -0.83]})
A({"op": "plan", "values": {"light": 0.8, "half": 0.5, "dark": 0.22}, "focal": [p(J["head_c"])[0], p(J["head_c"])[1]], "notes": "face = focal"})
A(dict(FIG, op="figure", label="pose"))
A({"op": "construct_body", "figure": "vesna", "style": "anime", "eye_level_y": 130, "ratio_system": "measured", "divisions": [], "label": "construct body"})
A({"op": "construct_head", "name": "vesna", "figure": "vesna", "view": "3q", "turn": -18, "tilt": -3, "style": "exaggerated", "type": "heroine", "head_scale": 1.0, "ratio_system": "measured", "divisions": [], "label": "construct head"})
hc = J["head_c"]
A({"op": "layer", "name": "hair_back", "kind": "vector"})
for n, b in (("far_arm", "f"),):
    A({"op": "layer", "name": n, "kind": "vector"})
    A({"op": "limb", "figure": "vesna", "bone": "upper_arm_f", "layer": n, "id": "uarm_f", "fill": "skin", "flex": 0.5, "form": False, "cap": False})
    A({"op": "limb", "figure": "vesna", "bone": "forearm_f", "layer": n, "id": "farm_f", "fill": "skin", "flex": 0.3, "form": False})
    A({"op": "shape", "layer": n, "id": "arm_f", "line": None, "fill": "skin", "shape": {"type": "union", "of": [{"type": "ref", "id": "uarm_f"}, {"type": "ref", "id": "farm_f"}]}})
A({"op": "layer", "name": "far_leg", "kind": "vector"})
A({"op": "limb", "figure": "vesna", "bone": "thigh_f", "layer": "far_leg", "id": "thigh_f", "fill": "skin", "scale": 1.08, "form": False})
A({"op": "limb", "figure": "vesna", "bone": "calf_f", "layer": "far_leg", "id": "calf_f", "fill": "skin", "scale": 1.0, "flex": 0.3, "form": False})
A({"op": "shape", "layer": "far_leg", "id": "leg_f", "line": None, "fill": "skin", "shape": {"type": "union", "of": [{"type": "ref", "id": "thigh_f"}, {"type": "ref", "id": "calf_f"}]}})
A({"op": "layer", "name": "body", "kind": "vector"})
A({"op": "torso", "figure": "vesna", "layer": "body", "id": "torso", "fill": "skin"})
A({"op": "limb", "figure": "vesna", "bone": "neck", "layer": "body", "id": "neck", "fill": "skin", "cap": False, "scale": 0.82})
A({"op": "face", "on": "@head.vesna", "name": "vesna", "hide": [], "layer": "face", "detail_layer": "face_ink", "head_layer": "body", "light_side": -1, "geom": {"tilt": 8},
   "colors": {"brow": "hair.deep", "line": "skinline", "lash": "hair.deep3", "nose": "skin.shadow"}})
A({"op": "layer", "name": "near_leg", "kind": "vector"})
A({"op": "limb", "figure": "vesna", "bone": "thigh_n", "layer": "near_leg", "id": "thigh_n", "fill": "skin", "scale": 1.08, "flex": 0.4, "form": False})
A({"op": "limb", "figure": "vesna", "bone": "calf_n", "layer": "near_leg", "id": "calf_n", "fill": "skin", "scale": 1.0, "form": False})
A({"op": "shape", "layer": "near_leg", "id": "leg_n", "line": None, "fill": "skin", "shape": {"type": "union", "of": [{"type": "ref", "id": "thigh_n"}, {"type": "ref", "id": "calf_n"}]}})
nk, wa, pel, sn, sf = J["neck"], J["waist"], J["pelvis"], J["sh_n"], J["sh_f"]; rib = lerp(nk, wa, 0.72)
# boots over the knee (leg shape below a line across the thigh)
A({"op": "layer", "name": "boots", "kind": "vector"})
for t in "fn":
    h, k, an = J["hip_" + t], J["kn_" + t], J["an_" + t]; top = lerp(h, k, 0.62); d = (k - h) / np.hypot(*(k - h)); nv = np.array([-d[1], d[0]]) * 42
    A({"op": "foot", "figure": "vesna", "side": t, "layer": "boots", "id": "foot_" + t, "fill": "boot", "scale": 0.84, "wraps": 0})
    A({"op": "shape", "layer": "boots", "id": "boot_" + t, "line": None, "fill": "boot", "shape": {"type": "intersection", "of": [{"type": "offset", "of": {"type": "ref", "id": "leg_" + t}, "d": 0.9},
       {"type": "poly", "points": [p(top + nv), p(top - nv), p(an - nv + d * 30), p(an + nv + d * 30)]}]}})
    A({"op": "shape", "layer": "boots", "id": "bootcuff_" + t, "line": None, "fill": "gold", "shape": {"type": "intersection", "of": [{"type": "offset", "of": {"type": "ref", "id": "leg_" + t}, "d": 1.3},
       {"type": "poly", "points": [p(top + nv), p(top - nv), p(top - nv + d * 3.2), p(top + nv + d * 3.2)]}]}})
# costume
A({"op": "layer", "name": "costume", "kind": "vector"})
top_poly = [p(nk + [-hu * 0.26, -hu * 0.3]), p(nk + [hu * 0.26, -hu * 0.3]), p(nk + [hu * 0.62, hu * 0.42]), p(sf + [hu * 0.1, hu * 0.72]), p(rib + [hu * 1.6, hu * 0.0]),
            p(rib + [hu * 0.4, hu * 0.14]), p(rib + [-hu * 0.4, hu * 0.14]), p(rib + [-hu * 1.6, hu * 0.0]), p(sn + [-hu * 0.1, hu * 0.72]), p(nk + [-hu * 0.62, hu * 0.42])]
def oval(c, rx, ry, n=10): return {"type": "poly", "points": [p(c + [rx * math.cos(2 * math.pi * i / n), ry * math.sin(2 * math.pi * i / n)]) for i in range(n)]}
chest = lerp(nk, wa, 0.44)
A({"op": "shape", "layer": "costume", "id": "top", "line": None, "fill": "top", "shape": {"type": "union", "of": [{"type": "intersection", "of": [{"type": "union", "of": [{"type": "ref", "id": "torso"}, {"type": "ref", "id": "neck"}]}, {"type": "poly", "points": top_poly}]},
   oval(chest + [-hu * 0.27, 0], hu * 0.2, hu * 0.24), oval(chest + [hu * 0.27, 0], hu * 0.2, hu * 0.24)]}})
A({"op": "shape", "layer": "costume", "id": "choker", "line": None, "fill": "gold", "shape": {"type": "intersection", "of": [{"type": "offset", "of": {"type": "ref", "id": "neck"}, "d": 0.6},
   {"type": "poly", "points": [p(nk + [-hu * 0.5, -hu * 0.30]), p(nk + [hu * 0.5, -hu * 0.30]), p(nk + [hu * 0.5, -hu * 0.2]), p(nk + [-hu * 0.5, -hu * 0.2])]}]}})
A({"op": "layer", "name": "shorts_src", "kind": "vector", "visible": False, "export": False})
A({"op": "shape", "layer": "shorts_src", "id": "hips_cut", "line": None, "fill": "shorts", "shape": {"type": "intersection", "of": [{"type": "ref", "id": "torso"}, {"type": "poly", "points": [p(wa + [-hu * 1.4, hu * 0.1]), p(wa + [hu * 1.4, hu * 0.1]), p(pel + [hu * 1.5, hu * 1.2]), p(pel + [-hu * 1.5, hu * 1.2])]}]}})
A({"op": "layer", "name": "shorts", "kind": "vector"})
tk = {t: lerp(J["hip_" + t], J["kn_" + t], 0.24) for t in "nf"}
hem = [p(wa + [-hu * 1.5, hu * 0.08]), p(wa + [hu * 1.5, hu * 0.08]), p(tk["f"] + [hu * 1.0, hu * 0.05]), p(tk["f"] + [-hu * 0.45, hu * 0.08]), p(pel + [hu * 0.02, hu * 0.72]), p(tk["n"] + [hu * 0.45, hu * 0.08]), p(tk["n"] + [-hu * 1.0, hu * 0.05])]
A({"op": "shape", "layer": "shorts", "id": "shorts_all", "line": None, "fill": "shorts", "shape": {"type": "intersection", "of": [{"type": "offset", "of": {"type": "union", "of": [{"type": "ref", "id": "hips_cut"}, {"type": "ref", "id": "thigh_n"}, {"type": "ref", "id": "thigh_f"}, oval(pel + [-hu * 0.36, hu * 0.1], hu * 0.24, hu * 0.36), oval(pel + [hu * 0.36, hu * 0.1], hu * 0.24, hu * 0.36)]}, "d": 0.8}, {"type": "poly", "points": hem}]}})
A({"op": "shape", "layer": "shorts", "id": "belt", "line": None, "fill": "gold", "shape": {"type": "intersection", "of": [{"type": "offset", "of": {"type": "ref", "id": "torso"}, "d": 1.0}, {"type": "poly", "points": [p(wa + [-hu * 1.4, hu * 0.1]), p(wa + [hu * 1.4, hu * 0.1]), p(wa + [hu * 1.4, hu * 0.25]), p(wa + [-hu * 1.4, hu * 0.25])]}]}})
A({"op": "layer", "name": "near_arm", "kind": "vector"})
A({"op": "limb", "figure": "vesna", "bone": "upper_arm_n", "layer": "near_arm", "id": "uarm_n", "fill": "skin", "flex": 0.5, "form": False, "cap_scale": 1.25})
A({"op": "limb", "figure": "vesna", "bone": "forearm_n", "layer": "near_arm", "id": "farm_n", "fill": "skin", "flex": 0.3, "form": False})
A({"op": "shape", "layer": "near_arm", "id": "arm_n", "line": None, "fill": "skin", "shape": {"type": "union", "of": [{"type": "ref", "id": "uarm_n"}, {"type": "ref", "id": "farm_n"}]}})
# hands from the 3D joints
from shapely.geometry import MultiPoint, LineString
A({"op": "layer", "name": "hand_front", "kind": "vector"}); HANDS = []
SEG = {"thumb": ["thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip"], "index": ["index_mcp", "index_pip", "index_dip", "index_tip"], "middle": ["middle_mcp", "middle_pip", "middle_dip", "middle_tip"], "ring": ["ring_mcp", "ring_pip", "ring_dip", "ring_tip"], "pinky": ["pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip"]}
fw = {"thumb": 0.2, "index": 0.17, "middle": 0.175, "ring": 0.165, "pinky": 0.14}
for sd, tag in (("L", "f"), ("R", "n")):
    h = er["hands"][sd]; w0 = np.asarray(h["points"]["wrist"], float); P_ = {k: J["wr_" + tag] + (np.asarray(v, float) - w0) * SA_ * 0.82 for k, v in h["points"].items()}
    hl = float(np.hypot(*(P_["middle_mcp"] - P_["wrist"]))) * 1.9
    hull = MultiPoint([tuple(P_[k]) for k in ("wrist", "thumb_cmc", "index_mcp", "middle_mcp", "ring_mcp", "pinky_mcp")]).convex_hull.buffer(hl * 0.055, join_style=1)
    A({"op": "shape", "layer": "hand_front", "id": "palm_" + sd, "line": None, "fill": "skin", "shape": {"type": "poly", "points": [list(map(float, q)) for q in list(hull.exterior.coords)[::2]]}}); HANDS.append("palm_" + sd)
    for f, names in SEG.items():
        g = LineString([tuple(P_[n]) for n in names]).buffer(fw[f] * hl * 0.5, cap_style=1, join_style=1, resolution=8)
        i_ = f"{f}_{sd}"; A({"op": "shape", "layer": "hand_front", "id": i_, "line": None, "fill": "skin", "shape": {"type": "poly", "points": [list(map(float, q)) for q in list(g.exterior.coords)[::2]]}}); HANDS.append(i_)
json.dump(HANDS, open(os.environ.get("KAI_HANDS", "/tmp/_v_hands.json"), "w"))
# hair: long, falling behind the shoulders, side-swept bangs
def C_(pts): return [p(hc + np.array(q) * hu) for q in pts]
clumps = [{"path": C_([[-0.38, -0.2], [-0.55, 0.7], [-0.62, 1.6], [-0.55, 2.4], [-0.32, 3.0]]), "w": round(hu * 0.34, 2), "taper": 1.3, "gather": 0.5},
          {"path": C_([[0.38, -0.2], [0.58, 0.7], [0.68, 1.6], [0.6, 2.4], [0.38, 3.05]]), "w": round(hu * 0.34, 2), "taper": 1.3, "gather": 0.5},
          {"path": C_([[0, -0.2], [0, 1.1], [0.02, 2.2], [0.03, 3.1]]), "w": round(hu * 0.62, 2), "taper": 1.1, "gather": 0.5}]
A({"op": "hair", "on": "@head.vesna", "layer": "hair_back", "detail_layer": "hair_back_ink", "id": "hair_stream", "volume": 0.14, "tufts": 0, "fill": "hair", "clumps": clumps, "lock_color": "hair.deep3", "strands": []})
part = 0.3; bangs = []
for x, tip_y, w, dx in ((-0.92, -0.14, 0.09, -0.2), (-0.62, -0.02, 0.1, -0.18), (-0.3, -0.12, 0.095, -0.16), (0.02, 0.03, 0.085, -0.1), (0.28, -0.2, 0.08, 0.05), (0.54, -0.06, 0.085, 0.13), (0.78, -0.2, 0.075, 0.16)):
    bangs.append({"root": U(x, -0.6 + 0.12 * abs(x - part) ** 1.5), "tip": U(x + dx, tip_y), "w": round(w * hu, 2), "bend": 0.14 if x < part else -0.12, "taper": 1.7, "edges": [x >= part, x < part]})
side = [{"path": [O(-0.42, -0.3), O(-0.52, 0.4), O(-0.5, 0.95)], "w": round(0.1 * hu, 2), "taper": 1.6}, {"path": [O(0.4, -0.28), O(0.5, 0.4), O(0.5, 0.9)], "w": round(0.09 * hu, 2), "taper": 1.6}]
win = [U(-0.85, -0.42), U(0.8, -0.46), O(0.42, 0.3), O(0.3, 0.8), O(-0.45, 0.8)]
A({"op": "hair", "on": "@head.vesna", "layer": "hair_front", "id": "hair_front", "volume": 0.14, "face_window": win, "tufts": 0, "fill": "hair", "bangs": bangs, "clumps": side, "lock_color": "hair.deep3",
   "angel_ring": {"broken": True, "c": U(-0.05, -0.2), "r": [0.42 * hu, 0.43 * hu], "w": 0.045 * hu, "rotate": -8, "n": 3, "span": [205, 335]}, "strands": []})
print("\n".join(json.dumps(o) for o in ops))
