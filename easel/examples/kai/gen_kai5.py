"""Kai v3: built ON the construction templates (book order: plan -> construct head/body -> features on anchors -> ink -> colour).
python gen_kai3.py > k3a.jsonl"""
import json, math, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
import numpy as np
import figure as FG, pen, os
RS = json.loads(os.environ.get("KAI_RS", "{}"))   # ratio-system variant: {"system": "golden", "head_div": [...], "body_div": [...], "crotch_frac": ..}

REF = os.environ.get("KAI_REF", os.path.join(os.path.dirname(__file__), "refstudio_kai_staff"))   # refstudio render: pose and hands come from here
er = json.load(open(REF + "/easel_ref.json"))["front"]; jr = json.load(open(REF + "/joints.json"))["views"]["front"]
GROUND, CX = 436.0, 200.0
wj = jr["joints"]; swap = lambda k: k[:-1] + ("f" if k.endswith("n") else "n") if k[-2:] in ("_n", "_f") else k
ER = {swap(k): np.asarray(v, float) for k, v in er["doll_joints"].items()}          # easel's "n" limbs are image-left = the character's R
def w3(n): return np.asarray(wj[n]["head"]["world"], float)
hipspan = np.hypot(*(np.asarray(wj["upperleg01.L"]["head"]["xy"]) - wj["upperleg01.R"]["head"]["xy"])) / np.linalg.norm(w3("upperleg01.L") - w3("upperleg01.R"))   # pixels per metre
BASE = {"name": "kai", "layer": "pose", "root": [CX, 240], "hu": 44, "style": "anime", "build": "anime_heroine", "facing": 1, "ground_y": GROUND,
        "yaw": {"pelvis": 0, "chest": 0, "head": -22, "thigh_n": -15, "thigh_f": 15, "foot_n": -60, "foot_f": 50},
        "angles": {"pelvis_tilt": 7, "shoulder_tilt": -15, "head": -96},
        "gesture": {"pts": [[CX - 16, 118], [CX + 14, 205], [CX - 2, 300]]}}
J0 = {k: np.asarray(v) for k, v in FG.pose(BASE)["joints"].items()}
dist = lambda a, b: float(np.hypot(*(J0[a] - J0[b])))
leg_f = dist("hip_n", "kn_n") + dist("kn_n", "an_n"); arm_f = dist("sh_n", "el_n") + dist("el_n", "wr_n")
leg_m = np.linalg.norm(w3("upperleg01.R") - w3("lowerleg01.R")) + np.linalg.norm(w3("lowerleg01.R") - w3("foot.R"))
arm_m = np.linalg.norm(w3("upperarm01.R") - w3("lowerarm01.R")) + np.linalg.norm(w3("lowerarm01.R") - w3("wrist.R"))
SL, SA_ = leg_f / (leg_m * hipspan), arm_f / (arm_m * hipspan)      # canvas units per reference pixel, per limb
foot_h = 0.075 * hipspan * SL
root_y = GROUND - foot_h - max(ER["an_n"][1] - ER["hip_n"][1], ER["an_f"][1] - ER["hip_f"][1]) * SL
BASE["root"] = [CX, round(float(root_y), 2)]; J0 = {k: np.asarray(v) for k, v in FG.pose(BASE)["joints"].items()}
D = {}
for t in "nf":
    D["an_" + t] = J0["hip_" + t] + (ER["an_" + t] - ER["hip_" + t]) * SL; D["an_" + t][1] = GROUND - foot_h + 7.3; D["kn_" + t] = J0["hip_" + t] + (ER["kn_" + t] - ER["hip_" + t]) * SL
    D["wr_" + t] = J0["sh_" + t] + (ER["wr_" + t] - ER["sh_" + t]) * SA_ + np.array([0.0, 13.0]); D["el_" + t] = J0["sh_" + t] + (ER["el_" + t] - ER["sh_" + t]) * SA_
D = {k: [round(float(v[0]), 2), round(float(v[1]), 2)] for k, v in D.items()}
FIG = dict(BASE, ik={"an_n": D["an_n"], "an_f": D["an_f"], "wr_n": D["wr_n"], "wr_f": D["wr_f"]})
print("# scale leg", round(SL, 3), "arm", round(SA_, 3), "root", BASE["root"], file=sys.stderr)
def side_bends():                           # choose each limb's bend by which side lands nearest the reference elbow/knee
    best = dict(FIG["ik"])
    for tag, jt, ref in (("an_n", "kn_n", "kn_n"), ("an_f", "kn_f", "kn_f"), ("wr_n", "el_n", "el_n"), ("wr_f", "el_f", "el_f")):
        scores = {}
        for b in (1, -1):
            t = dict(FIG, ik=dict(best, **{"bend_" + tag: b})); scores[b] = float(np.hypot(*(np.asarray(FG.pose(t)["joints"][jt]) - np.asarray(D[ref]))))
        best["bend_" + tag] = min(scores, key=scores.get)
    return best
FIG["ik"] = side_bends()
FIG.update({"crotch_frac": RS["crotch_frac"]} if RS.get("crotch_frac") else {})
FIG.update(RS.get("fig", {}))
F = FG.pose(FIG); J = {k: np.asarray(v) for k, v in F["joints"].items()}; hu = F["meta"]["hu"]
ops = []; A = ops.append
def p(v): return [round(float(v[0]), 2), round(float(v[1]), 2)]
def lerp(a, b, t): return a + (b - a) * t

A({"op": "palette", "colors": {"ink": "#1d1830", "skinline": "#6b3a2e", "pantsline": "#3b3462", "skin": {"base": "#f6d9c8", "shadow": "#e2a99a"},
                               "hair": {"base": "#4a3fb4", "shadow": "#372272", "highlight": "#9b90f0"},
                               "vest": {"base": "#21909a", "shadow": "#145068"}, "wrap": {"base": "#f1e8dc", "shadow": "#c8b6a6"},
                               "sash": {"base": "#d8304f", "shadow": "#93193a"}, "pants": {"base": "#5a5384", "shadow": "#524473"},
                               "iris": {"base": "#f0a52a", "deep": "#9a4a12", "light": "#ffe08a"}, "lip": "#e0707e", "accent": "#e85cbc", "accent2": "#9a72ff",
                               "white": "#fffaf6", "rim": "#b8f0ff", "shoe": {"base": "#5b4f78", "shadow": "#3d3156"}, "strap": "#173f48",
                               "lacquer": {"base": "#d4405a", "shadow": "#a62c58", "highlight": "#ffb0bb"}, "cord": {"base": "#2a9aa4", "shadow": "#16626a"},
                               "brass": "#d4a245"}, "label": "palette"})
A({"op": "style", "name": "anime"})
A({"op": "light", "dir": [-0.55, -0.83]})
A({"op": "plan", "values": {"light": 0.8, "half": 0.5, "dark": 0.22}, "focal": [190, 120], "notes": "face = focal; staff leads the eye in"})
A(dict(FIG, op="figure", label="pose"))
A({"op": "construct_body", "figure": "kai", "style": "anime", "eye_level_y": 130, "ratio_system": RS.get("system", "measured"), "divisions": RS.get("body_div", []), "label": "construct body"})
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
    A({"op": "shape", "layer": layer, "id": iid, "line": None, "fill": "wrap", "shape": {"type": "intersection", "of": [{"type": "offset", "of": {"type": "ref", "id": ref}, "d": 1.3},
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
# ---------------------------------------------------------------- body
A({"op": "layer", "name": "body", "kind": "vector"})
A({"op": "torso", "figure": "kai", "layer": "body", "id": "torso", "fill": "skin"})
A({"op": "limb", "figure": "kai", "bone": "neck", "layer": "body", "id": "neck", "fill": "skin", "cap": False, "scale": 0.9})
A({"op": "face", "on": "@head.kai", "name": "kai", "hide": [], "layer": "face", "detail_layer": "face_ink", "head_layer": "body",
   "light_side": -1, "geom": {"tilt": 12}, "colors": {"brow": "hair.deep", "line": "skinline", "lash": "hair.deep3", "nose": "skin.shadow"}})
# ---------------------------------------------------------------- costume
A({"op": "layer", "name": "costume", "kind": "vector"})
nk, wa, sn, sf = J["neck"], J["waist"], J["sh_n"], J["sh_f"]; rib_low = lerp(nk, wa, 0.8)
vest_poly = [p(nk + [-hu * 0.24, -hu * 0.6]), p(nk + [hu * 0.24, -hu * 0.6]), p(nk + [hu * 0.5, hu * 0.02]), p(sf + [-hu * 0.1, hu * 0.25]), p(sn + [hu * 0.1, hu * 0.25]), p(nk + [-hu * 0.5, hu * 0.02])] if False else [p(nk + [-hu * 0.24, -hu * 0.6]), p(nk + [hu * 0.24, -hu * 0.6]), p(nk + [hu * 2.2, hu * 0.25]), p(rib_low + [hu * 2.2, hu * 0.2]), p(rib_low + [hu * 0.5, hu * 0.3]), p(rib_low + [-hu * 0.5, hu * 0.3]), p(rib_low + [-hu * 2.2, hu * 0.2]), p(nk + [-hu * 2.2, hu * 0.25])]
A({"op": "shape", "layer": "costume", "id": "vest", "line": None, "fill": "vest",
   "shape": {"type": "intersection", "of": [{"type": "union", "of": [{"type": "ref", "id": "torso"}, {"type": "ref", "id": "neck"}]}, {"type": "poly", "points": vest_poly}]}})
a0 = lerp(nk, sf, 0.55) + [0, hu * 0.05]; b0 = rib_low + [-hu * 0.7, hu * 0.2]; dd = (b0 - a0) / np.hypot(*(b0 - a0)); nn = np.array([-dd[1], dd[0]]) * hu * 0.1
A({"op": "shape", "layer": "costume", "id": "strap", "line": None, "fill": "strap", "shape": {"type": "intersection", "of": [{"type": "ref", "id": "vest"},
   {"type": "poly", "points": [p(a0 - nn - dd * 20), p(a0 + nn - dd * 20), p(b0 + nn + dd * 20), p(b0 - nn + dd * 20)]}]}})
pel = J["pelvis"]
A({"op": "layer", "name": "pants_src", "kind": "vector", "visible": False, "export": False})
A({"op": "shape", "layer": "pants_src", "id": "pants_top", "line": None, "fill": "pants", "shape": {"type": "intersection", "of": [{"type": "ref", "id": "torso"},
   {"type": "poly", "points": [p(wa + [-hu * 1.2, hu * 0.25]), p(wa + [hu * 1.2, hu * 0.2]), p(pel + [hu * 1.3, hu * 1.2]), p(pel + [-hu * 1.3, hu * 1.2])]}]}})
A({"op": "layer", "name": "belt", "kind": "vector"})
A({"op": "shape", "layer": "belt", "id": "sash", "line": None, "fill": "sash", "shape": {"type": "intersection", "of": [{"type": "offset", "of": {"type": "ref", "id": "torso"}, "d": 1.0},
   {"type": "poly", "points": [p(wa + [-hu * 1.2, hu * 0.20]), p(wa + [-hu * 0.4, hu * 0.28]), p(wa + [hu * 0.4, hu * 0.26]), p(wa + [hu * 1.2, hu * 0.14]),
                               p(wa + [hu * 1.2, hu * 0.46]), p(wa + [hu * 0.4, hu * 0.58]), p(wa + [-hu * 0.4, hu * 0.60]), p(wa + [-hu * 1.2, hu * 0.52])]}]}})
knot = wa + [hu * 0.55, hu * 0.40]
A({"op": "shape", "layer": "belt", "id": "sash_knot", "line": None, "fill": "sash", "shape": {"type": "blob", "points": [p(knot + [-hu * 0.17, -hu * 0.13]), p(knot + [hu * 0.16, -hu * 0.14]), p(knot + [hu * 0.19, hu * 0.12]), p(knot + [-hu * 0.14, hu * 0.14])], "tension": 0.5}})
A({"op": "shape", "layer": "belt", "id": "sash_tail", "line": None, "fill": "sash", "shape": {"type": "blob", "points": [p(knot + [-hu * 0.1, hu * 0.05]), p(knot + [hu * 0.12, hu * 0.05]),
   p(knot + [hu * 0.42, hu * 0.72]), p(knot + [hu * 0.5, hu * 1.3]), p(knot + [hu * 0.28, hu * 1.38]), p(knot + [hu * 0.04, hu * 0.75])], "tension": 0.45}})
# ---------------------------------------------------------------- near leg + boot
A({"op": "layer", "name": "near_leg", "kind": "vector"})
A({"op": "limb", "figure": "kai", "bone": "thigh_n", "layer": "near_leg", "id": "thigh_n", "fill": "pants", "scale": 1.0, "flex": 0.5, "form": False})
A({"op": "limb", "figure": "kai", "bone": "calf_n", "layer": "near_leg", "id": "calf_n", "fill": "pants", "scale": 1.08, "form": False})
A({"op": "shape", "layer": "near_leg", "id": "leg_n", "line": None, "fill": "pants", "shape": {"type": "union", "of": [{"type": "ref", "id": "thigh_n"}, {"type": "ref", "id": "calf_n"}]}})
A({"op": "shape", "layer": "near_leg", "id": "pants_all", "line": None, "fill": "pants", "shape": {"type": "union", "of": [{"type": "ref", "id": "leg_n"}, {"type": "ref", "id": "leg_f"}, {"type": "ref", "id": "pants_top"}]}})
A({"op": "layer", "name": "boots", "kind": "vector"})
boot("f", "boots"); boot("n", "boots")
A({"op": "layer_move", "name": "belt", "above": "boots"})
# ---------------------------------------------------------------- near arm (continuous) + wrap
A({"op": "layer", "name": "near_arm", "kind": "vector"})
A({"op": "limb", "figure": "kai", "bone": "upper_arm_n", "layer": "near_arm", "id": "uarm_n", "fill": "skin", "flex": 0.8, "form": False, "cap_scale": 1.3})
A({"op": "limb", "figure": "kai", "bone": "forearm_n", "layer": "near_arm", "id": "farm_n", "fill": "skin", "flex": 0.5, "form": False})
A({"op": "shape", "layer": "near_arm", "id": "arm_n", "line": None, "fill": "skin", "shape": {"type": "union", "of": [{"type": "ref", "id": "uarm_n"}, {"type": "ref", "id": "farm_n"}]}})
wrap(J["el_n"], J["wr_n"], "near_arm", "wrap_n", "farm_n")
# ---------------------------------------------------------------- the staff (original: crimson lacquer, teal cord grips, brass ferrules)
pr = jr["props"]["staff"]; pa, pb = np.asarray(pr["a"], float), np.asarray(pr["b"], float)
AT = {"n": 0.352, "f": 0.667}                                    # image-left hand (character's R) sits nearer end a
C_ = {t: J["wr_" + t] + ((pa + (pb - pa) * AT[t]) - ER["wr_" + t]) * SA_ for t in "nf"}
SA = p(C_["n"] + (C_["n"] - C_["f"]) * (AT["n"] / (AT["f"] - AT["n"]))); SB = p(C_["f"] + (C_["f"] - C_["n"]) * ((1 - AT["f"]) / (AT["f"] - AT["n"])))
# hands: drawn finger by finger from the 3D joints. Whatever is nearer the viewer than the staff goes on the layer above it.
A({"op": "layer", "name": "hand_back", "kind": "vector", "below": "weapon"} if False else {"op": "layer", "name": "hand_front", "kind": "vector"})
staff_y = pr["a_world"][1]; HAND_IDS = []; BEHIND = []
def finger_world(sd, bone, end): return jr["joints"][f"{bone}.{sd}"][end]["world"][1]
SEG = {"thumb": [("finger1-1", "thumb_cmc", "thumb_mcp"), ("finger1-2", "thumb_mcp", "thumb_ip"), ("finger1-3", "thumb_ip", "thumb_tip")]}
for fi, nm in ((2, "index"), (3, "middle"), (4, "ring"), (5, "pinky")):
    SEG[nm] = [(f"finger{fi}-1", f"{nm}_mcp", f"{nm}_pip"), (f"finger{fi}-2", f"{nm}_pip", f"{nm}_dip"), (f"finger{fi}-3", f"{nm}_dip", f"{nm}_tip")]
for sd, tag in (("L", "f"), ("R", "n")):
    h = er["hands"][sd]; w0_ = np.asarray(h["points"]["wrist"], float)
    P_ = {k: J["wr_" + tag] + (np.asarray(v, float) - w0_) * SA_ for k, v in h["points"].items()}
    hl = float(np.hypot(*(P_["middle_mcp"] - P_["wrist"]))) * 1.9
    fw = {"thumb": 0.205, "index": 0.178, "middle": 0.185, "ring": 0.175, "pinky": 0.15}
    palm_y = np.mean([finger_world(sd, b, "head") for b in ("wrist", "metacarpal2", "metacarpal4")])
    palm = [P_["wrist"], P_["thumb_cmc"], P_["index_mcp"], P_["middle_mcp"], P_["ring_mcp"], P_["pinky_mcp"]]
    hull = pen.shapely_hull([tuple(q) for q in palm]) if hasattr(pen, "shapely_hull") else None
    from shapely.geometry import MultiPoint, LineString
    hull = MultiPoint([tuple(q) for q in palm]).convex_hull.buffer(hl * 0.055, join_style=1)
    palm_layer = "hand_front" if palm_y < staff_y else "hand_back"
    HAND_PARTS = [(palm_y, palm_layer, f"palm_{sd}", [list(map(float, q)) for q in list(hull.exterior.coords)[::2]])]
    for f, segs in SEG.items():
        run = None; runs = []
        for bone, a_, b_ in segs:                       # consecutive segments on the same side of the staff become one piece
            my = (finger_world(sd, bone, "head") + finger_world(sd, bone, "tail")) / 2; front = my < staff_y
            if run and run["front"] == front: run["pts"].append(P_[b_]); run["y"].append(my)
            else:
                run = {"front": front, "pts": [P_[a_], P_[b_]], "y": [my]}; runs.append(run)
        for i, r in enumerate(runs):
            w0 = fw[f] * hl; n = len(r["pts"])
            ln = LineString([tuple(q) for q in r["pts"]]); gm = ln.buffer(w0 * 0.5, cap_style=1, join_style=1, resolution=8)
            HAND_PARTS.append((float(np.mean(r["y"])), "hand_front" if r["front"] else "hand_back", f"{f}_{i}_{sd}", [list(map(float, q)) for q in list(gm.exterior.coords)[::2]]))
    for y_, ly, iid, poly in sorted(HAND_PARTS, key=lambda t: -t[0]):      # far to near inside each layer
        (BEHIND if ly == "hand_back" else HAND_IDS).append((ly, iid, poly))
A({"op": "weapon", "layer": "weapon", "id": "staff", "band_color": "brass", "axis": [SA, SB], "cover": [q for _, _, q in HAND_IDS],
   "parts": [{"part": "cap", "len": 0.035, "width": 0.0095, "material": "brass", "color": "brass"},
             {"part": "shaft", "len": 0.257, "width": 0.0085, "material": "lacquer", "color": "lacquer"},
             {"part": "grip", "len": 0.12, "width": 0.0082, "material": "cord_wrap", "color": "cord", "wrap": "lattice"},
             {"part": "shaft", "id": "shaft_mid", "len": 0.195, "width": 0.0085, "material": "lacquer", "color": "lacquer"},
             {"part": "grip", "id": "grip_low", "len": 0.12, "width": 0.0082, "material": "cord_wrap", "color": "cord", "wrap": "lattice"},
             {"part": "shaft", "id": "shaft_low", "len": 0.238, "width": 0.0085, "material": "lacquer", "color": "lacquer"},
             {"part": "cap", "id": "cap_low", "len": 0.035, "width": 0.0095, "material": "brass", "color": "brass"}], "label": "staff"})
A({"op": "layer", "name": "hand_back", "kind": "vector"})
A({"op": "layer_move", "name": "hand_back", "below": "weapon"})
for ly, iid, poly in BEHIND + HAND_IDS:
    A({"op": "shape", "layer": ly, "id": iid, "line": None, "fill": "skin", "shape": {"type": "poly", "points": poly}})
A({"op": "layer_move", "name": "hand_front", "top": True})
json.dump([i for _, i, _ in BEHIND + HAND_IDS], open(os.environ.get("KAI_HANDS", "/tmp/_kai_hands.json"), "w"))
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
for x, tip_y, w, dx in ((-0.95, -0.2, 0.085, -0.16), (-0.64, -0.06, 0.1, -0.13), (-0.31, -0.18, 0.095, -0.1), (-0.02, 0.03, 0.08, -0.04),
                        (0.24, -0.18, 0.09, 0.05), (0.49, -0.05, 0.085, 0.11), (0.75, -0.18, 0.075, 0.16)):
    bangs.append({"root": U(x, -0.6 + 0.12 * abs(x - part_x) ** 1.5), "tip": U(x + dx, tip_y), "w": round(w * H, 2),
                  "bend": 0.12 if x < part_x else -0.12, "taper": 1.7, "edges": [x >= part_x, x < part_x]})
side = [{"path": [O(-0.4, -0.3), O(-0.47, 0.15), O(-0.43, 0.55), O(-0.33, 0.78)], "w": round(0.06 * H, 2), "taper": 1.7},
        {"path": [O(0.36, -0.28), O(0.43, 0.1), O(0.4, 0.48), O(0.31, 0.7)], "w": round(0.055 * H, 2), "taper": 1.7}]
face_win = [U(-0.85, -0.42), U(0.8, -0.46), O(0.42, 0.3), O(0.3, 0.8), O(-0.45, 0.8)]
A({"op": "hair", "on": "@head.kai", "layer": "hair_front", "id": "hair_front", "volume": 0.14, "face_window": face_win, "tufts": 0, "fill": "hair",
   "bangs": bangs, "clumps": side, "lock_color": "hair.deep3",
   "angel_ring": {"broken": True, "c": U(-0.05, -0.2), "r": [0.42 * H, 0.43 * H], "w": 0.045 * H, "rotate": -8, "n": 3, "span": [205, 335]},
   "strands": []})
print("\n".join(json.dumps(o) for o in ops))
