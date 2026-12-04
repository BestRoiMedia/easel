import json, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
import numpy as np, figure as FG
exec(open("gen_kai.py").read().split("ops = []")[0])   # FIG, F, J, hu
ops = []; A = ops.append
SRC = ["hair_back", "far_arm", "far_leg", "body", "costume", "near_leg", "near_arm", "hair_front"]
A({"op": "forms_to_flats", "layer": "flats", "sources": SRC, "label": "flats"})
skin = ["uarm_f", "farm_f", "fist_f", "torso", "neck", "kai_head", "uarm_n", "farm_n", "fist_n"]
A({"op": "shade", "source": "flats", "levels": [0.34, 0.15, 0.05], "regions": skin + ["vest", "wrap_f", "wrap_n", "sash", "sash_tail", "strap", "foot_f", "foot_n"],
   "forms": {"arm_n": ["uarm_n", "farm_n", "wrap_n"], "arm_f": ["uarm_f", "farm_f", "wrap_f"], "trunk": ["torso", "vest", "strap", "sash", "pants_top"]}, "respect_lines": 0.45, "label": "cel3"})
A({"op": "shade", "source": "flats", "levels": [0.32, 0.12], "regions": ["pants_top", "leg_f", "leg_n", "hair_stream", "hair_front"],
   "respect_lines": 0.3, "label": "cel_darks"})
A({"op": "spot_blacks", "source": "flats", "regions": ["hair_stream", "leg_f"],
   "amount": 0.16, "rim_gap": 1.4, "label": "blacks"})
A({"op": "rim", "source": "flats", "width": 0.07, "color": "rim", "regions": skin + ["vest", "leg_f", "leg_n", "foot_f", "foot_n", "sash_tail", "pants_top"],
   "forms": {"arm_f": ["uarm_f", "farm_f"], "trunk": ["torso", "vest", "pants_top"]}, "silhouette_only": True, "label": "rim_cold"})
A({"op": "rim", "source": "flats", "width": 0.05, "color": "rim", "opacity": 0.45, "regions": ["hair_stream", "hair_front"], "silhouette_only": True, "id": "rim_hair"})
A({"op": "highlight", "source": "flats", "kind": "band", "size": 0.05, "regions": ["hair_stream", "hair_front"], "color": "accent2", "opacity": 0.8})
A({"op": "folds", "figure": "kai", "garment": "flats:leg_n", "pins": ["kn_n"], "cloth": "soft", "layer": "folds", "id": "folds_knee_n", "color": "pants.light"})
A({"op": "folds", "figure": "kai", "garment": "flats:leg_f", "pins": ["kn_f"], "cloth": "soft", "layer": "folds", "id": "folds_knee_f", "color": "pants.light"})
A({"op": "folds", "figure": "kai", "garment": "flats:uarm_n", "pins": ["el_n"], "cloth": "stiff", "layer": "folds", "id": "folds_elbow_n", "opacity": 0.7})
wa = J["waist"]
A({"op": "folds", "figure": "kai", "garment": "flats:pants_top", "pins": [{"cinch": [[float(wa[0] - hu), float(wa[1] + hu * 0.5)], [float(wa[0] + hu), float(wa[1] + hu * 0.45)]], "side": 1}], "cloth": "soft", "layer": "folds", "id": "folds_waist", "color": "pants.light"})
for s in ("n", "f"):
    an = J[f"an_{s}"]
    A({"op": "folds", "figure": "kai", "garment": f"flats:leg_{s}", "pins": [{"hem": [[float(an[0] - hu * 0.3), float(an[1] - 4)], [float(an[0] + hu * 0.3), float(an[1] - 4)]]}], "cloth": "soft", "layer": "folds", "id": f"folds_hem_{s}", "color": "pants.light"})
A({"op": "ink_forms", "layer": "ink", "sources": SRC, "kick": 0.45, "label": "ink"})
A({"op": "layer_move", "name": "face", "top": True}); A({"op": "layer_move", "name": "face_ink", "top": True})
A({"op": "layer_move", "name": "hair_ink", "top": True})
print("\n".join(json.dumps(o) for o in ops))
