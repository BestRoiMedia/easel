import json
print(json.dumps({"op": "smooth_forms", "layers": ["body"], "ids": ["skin_body"], "sigma": 2.0}))
SRC = ["hair_back", "body", "costume", "jewel", "hair_front"]
ops = [{"op": "forms_to_flats", "layer": "flats", "sources": SRC}]
ids_hair = ["hair_mass"] + [f"back{i}" for i in range(5)] + ["hair_cap"] + [f"front{i}" for i in range(7)]
ops += [{"op": "shade", "source": "flats", "levels": [0.3], "regions": ["skin_body", "dress"], "respect_lines": 0.35},
        {"op": "shade", "source": "flats", "levels": [0.3, 0.09], "core": True, "regions": ids_hair},
        {"op": "rim", "source": "flats", "width": 0.03, "color": "rim", "opacity": 0.55, "regions": ["skin_body", "dress"] + ids_hair, "silhouette_only": True},
        {"op": "ink_forms", "layer": "ink", "sources": SRC, "kick": 0.0, "outer": 1.15, "inner": 0.6, "colors": {"hair": "hair.deep3", "skin": "skinline", "dress": "ink", "gold": "gold.shadow"}}]
ops += [{"op": "layer_move", "name": n, "top": True} for n in ("face", "face_ink")]
print("\n".join(json.dumps(o) for o in ops))
