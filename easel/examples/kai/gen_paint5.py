import json, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
exec(open("gen_kai5.py").read().split("ops = []")[0])
ops = []; A = ops.append
SRC = ["hair_back", "far_arm", "far_leg", "body", "costume", "near_leg", "boots", "belt", "near_arm", "hand_back", "weapon", "hand_front", "hair_front"]
A({"op": "smooth_forms", "layers": ["far_arm", "near_arm", "far_leg", "near_leg", "boots"], "sigma": 4.0, "label": "flow limbs"})
A({"op": "smooth_forms", "layers": ["hair_back", "hair_front"], "sigma": 2.2, "keep_corner": 55, "label": "flow hair"})
A({"op": "smooth_forms", "layers": ["body", "belt"], "ids": ["torso", "neck", "sash", "sash_tail"], "sigma": 2.5, "label": "flow trunk"})
A({"op": "forms_to_flats", "layer": "flats", "sources": SRC, "label": "flats"})
A({"op": "layer", "name": "weapon_detail", "clip": True, "above": "flats"})   # material shading joins the clip stack on the flats
skin = json.load(open(os.environ.get("KAI_HANDS", "/tmp/_kai_hands.json"))) + ["arm_f", "torso", "neck", "arm_n", ]
cloth = ["sash_knot", "vest", "strap", "wrap_f", "wrap_n", "sash", "sash_tail", "pants_all", "boot_f", "boot_n", "foot_f", "foot_n", "cuff_f", "cuff_n"]
# anime cel: ONE crisp shadow tone, a small deep accent only where forms tuck under
A({"op": "shade", "source": "flats", "levels": [0.3], "regions": skin + cloth, "forms": {"trunk": ["torso", "vest", "strap", "sash"]}, "respect_lines": 0.35, "label": "cel"})
A({"op": "shade", "source": "flats", "levels": [0.3, 0.09], "core": True, "regions": ["hair_stream", "hair_front"], "label": "cel_hair"})
A({"op": "rim", "source": "flats", "width": 0.035, "color": "rim", "opacity": 0.5, "regions": skin + cloth + ["hair_stream", "hair_front"], "silhouette_only": True, "label": "rim"})
A({"op": "folds", "figure": "kai", "garment": "flats:pants_all", "pins": ["kn_n", {"pull": ["hip_n", "kn_n"], "n": 2}], "cloth": "soft", "layer": "folds", "id": "folds_leg_n", "color": "pants.shadow"})
A({"op": "folds", "figure": "kai", "garment": "flats:pants_all", "pins": ["kn_f"], "cloth": "soft", "layer": "folds", "id": "folds_leg_f", "color": "pants.shadow"})
A({"op": "folds", "figure": "kai", "garment": "flats:vest", "pins": [{"pull": ["sh_f", "waist"], "n": 2}], "cloth": "stiff", "layer": "folds", "id": "folds_vest", "color": "vest.shadow"})
wa = J["waist"]
A({"op": "folds", "figure": "kai", "garment": "flats:pants_all", "pins": [{"cinch": [[float(wa[0] - hu), float(wa[1] + hu * 0.5)], [float(wa[0] + hu), float(wa[1] + hu * 0.45)]], "side": 1}], "cloth": "soft", "layer": "folds", "id": "folds_waist", "color": "pants.shadow"})
A({"op": "ink_forms", "layer": "ink", "sources": SRC, "kick": 0.2, "outer": 1.8, "inner": 0.85, "colors": {"hair": "hair.deep3", "skin": "skinline", "pants": "pantsline", "shoe": "#3a3058", "boot": "#3a3058"}, "label": "ink"})
for n in ("face", "face_ink", "hair_ink"): A({"op": "layer_move", "name": n, "top": True})
A({"op": "anatomy", "figure": "kai", "layer": "anatomy", "parts": ["navel", "centre_seam"], "color": "ink", "label": "front cues"})
print("\n".join(json.dumps(o) for o in ops))
