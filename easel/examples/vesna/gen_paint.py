import json, sys, os
sys.argv = [os.path.abspath("gen_vesna.py")]
exec(open("gen_vesna.py").read().split("ops = []")[0])
ops = []; A = ops.append
SRC = ["hair_back", "far_arm", "far_leg", "body", "near_leg", "boots", "costume", "shorts", "near_arm", "hand_front", "hair_front"]
A({"op": "smooth_forms", "layers": ["far_arm", "near_arm", "far_leg", "near_leg", "boots"], "sigma": 4.0, "label": "flow limbs"})
A({"op": "smooth_forms", "layers": ["hair_back", "hair_front"], "sigma": 2.2, "keep_corner": 55, "label": "flow hair"})
A({"op": "smooth_forms", "layers": ["body", "shorts", "costume"], "ids": ["torso", "neck", "top", "shorts_all"], "sigma": 2.5, "label": "flow trunk"})
A({"op": "forms_to_flats", "layer": "flats", "sources": SRC, "label": "flats"})
skin = json.load(open(os.environ.get("KAI_HANDS", "/tmp/_v_hands.json"))) + ["arm_f", "torso", "neck", "arm_n", "leg_f", "leg_n"]
cloth = ["top", "shorts_all", "boot_f", "boot_n", "foot_f", "foot_n", "bootcuff_f", "bootcuff_n", "belt", "choker"]
A({"op": "shade", "source": "flats", "levels": [0.3], "regions": skin + cloth, "forms": {"trunk": ["torso", "top"]}, "respect_lines": 0.35, "label": "cel"})
A({"op": "shade", "source": "flats", "levels": [0.3, 0.09], "core": True, "regions": ["hair_stream", "hair_front"], "label": "cel_hair"})
A({"op": "rim", "source": "flats", "width": 0.03, "color": "rim", "opacity": 0.45, "regions": skin + cloth + ["hair_stream", "hair_front"], "silhouette_only": True, "label": "rim"})
A({"op": "ink_forms", "layer": "ink", "sources": SRC, "kick": 0.2, "outer": 1.8, "inner": 0.85, "colors": {"hair": "hair.deep3", "skin": "skinline", "shorts": "garmentline", "top": "garmentline", "boot": "bootline"}, "label": "ink"})
A({"op": "layer_delete", "name": "hair_back_ink"})   # the back hair's lock lines would otherwise print over the face and body
for n in ("face", "face_ink", "hair_ink"): A({"op": "layer_move", "name": n, "top": True})
A({"op": "anatomy", "figure": "vesna", "layer": "anatomy", "parts": ["navel"], "color": "skinline", "label": "front cues"})
print("\n".join(json.dumps(o) for o in ops))
