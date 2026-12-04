#!/usr/bin/env python3
"""Integration test drawing: Kai with every new system together, through ordinary ops only. Reads the pose back to place the head and sash; writes the op list; rebuilds from it.
Numbers are artistic choices for this picture, not measurements."""
import json, math, os, shutil, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); EASEL = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, EASEL)
import numpy as np
from core import Doc
import ops as OPS
NAME = "kai_integrated"; W, H, PPU, SEED = 800, 920, 2, 7
HU = 92

PAL = {"ink": "#1b1730", "white": "#fffaf6", "floor": "#3d4366", "bg1": "#59628c", "bg2": "#b9c2e6",
       "skin": {"base": "#f6d9c8", "shadow": "#e2a99a", "deep": "#c98a80"},
       "top": {"base": "#21909a", "shadow": "#145c6e", "deep": "#0f4655", "lining": "#0f4655", "line": "#0c3a44", "fold": "#145068"},
       "tr": {"base": "#4e4470", "shadow": "#352d4e", "deep": "#292240", "lining": "#241f36", "line": "#221c38", "fold": "#352d4e"},
       "sash": {"base": "#c8283f", "shadow": "#8d1a2f", "deep": "#6c1224"}, "wood": {"base": "#6d4426", "shadow": "#46291a"}, "brass": "#d4a245", "hair": "#3f33a8", "keylight": "#fff0d8", "rimcol": "#b8f0ff"}

RIG = {"yaw": -16, "plant": True, "ground_y": 866, "pelvis": {"twist": -6, "hike": 4}, "spine": {"side": 5, "twist": 14, "bend": 4}, "neck": {"turn": -6, "side": 2}, "head": {"turn": -10, "side": -3},
       "leg_l": {"flex": 16, "abduct": 30, "knee": 34, "rotate": 14}, "leg_r": {"flex": 8, "abduct": 34, "knee": 22, "rotate": 18}, "foot_l": {"out": 34, "flat": True}, "foot_r": {"out": 30, "flat": True},
       "reach": {"hand_r": {"to": [-.95, 1.72, 1.15], "hint": [-2.0, 1.2, .3]}, "hand_l": {"to": [1.05, .15, .95], "hint": [2.1, .9, .2]}}}
FIG = {"op": "figure", "name": "kai", "root": [395, 500], "hu": HU, "style": "anime", "build": "heroine_avg", "layer": "pose", "rig": RIG}


def pose():
    d = Doc.create(os.path.join(HERE, "_pose_tmp"), W, H, PPU, SEED)
    d.append({"op": "palette", "colors": PAL}); d.append({"op": "layer", "name": "pose", "draft": True}); d.append(FIG)
    st = d.state(); F = st.figures["kai"]; J = {k: np.asarray(v, float) for k, v in F["joints"].items()}; meta = F["meta"]
    shutil.rmtree(d.path); return J, meta


def sash_ops(J, hu):
    """a band round the waist-hip line, a knot at the character's right hip and a falling tail, as plain shapes"""
    hipL, hipR, wst, pv = J.get("hip_n"), J.get("hip_f"), J["waist"], J["pelvis"]
    u = (hipL - hipR) / np.hypot(*(hipL - hipR)); n = np.array([-u[1], u[0]]); n = n if n[1] > 0 else -n
    c = wst * .36 + pv * .64; half = np.hypot(*(hipL - hipR)) * .5 + hu * .36
    def pts(a): return [[round(float(x), 2), round(float(y), 2)] for x, y in a]
    band = []
    th = np.linspace(-1, 1, 26)
    bow = hu * .09
    top = [c + u * half * t - n * (hu * .15) + n * bow * (1 - t * t) for t in th]; bot = [c + u * half * t + n * (hu * .15) + n * bow * (1 - t * t) * 1.15 for t in th]
    band = top + bot[::-1]
    knot = c + u * half * .8 + n * hu * .08                         # the hip on the side the staff's lower hand is NOT crossing
    tail_dir = np.array([.22, 1.0]); tail_dir /= np.hypot(*tail_dir); m = np.array([-tail_dir[1], tail_dir[0]])
    L = hu * 2.2; tt = np.linspace(0, 1, 18)
    centre = [knot + tail_dir * L * t + m * math.sin(t * math.pi * 1.5) * hu * .22 for t in tt]
    wid = [hu * (.17 + .06 * math.sin(t * math.pi)) * (1 - max(0, t - .86) / .14 * .55) for t in tt]
    tail = [p + m * w for p, w in zip(centre, wid)] + [p - m * w for p, w in zip(centre[::-1], wid[::-1])]
    fold = [p + m * w * .25 for p, w in zip(centre[1:-2], wid[1:-2])]
    th2 = np.linspace(0, 2 * math.pi, 22)
    kn = [knot + hu * .14 * np.array([math.cos(a), math.sin(a) * .72]) for a in th2[:-1]]
    return [{"op": "shape", "layer": "sash", "id": "sash_tail", "shape": {"type": "poly", "points": pts(tail)}, "fill": "sash"},
            {"op": "stroke", "layer": "sash", "id": "sash_tail_fold", "gesture": {"g": "points", "points": pts(fold), "smooth": True, "tremor": 0, "pressure": "even", "speed": "even"}, "color": "sash.shadow", "weight": 1.2},
            {"op": "shape", "layer": "sash", "id": "sash_band", "shape": {"type": "poly", "points": pts(band)}, "fill": "sash"},
            {"op": "shape", "layer": "sash", "id": "sash_knot", "shape": {"type": "poly", "points": pts(kn)}, "fill": "sash"}]


def build():
    J, meta = pose()
    ops = [{"op": "palette", "colors": PAL}, {"op": "weights", "outer": 2.4, "inner": 1.5, "detail": .85}]
    for n in ("bg", "floor", "h_hair_back", "hands_back_far", "body", "h_body", "feet", "trousers", "top", "sash", "h_head", "h_features", "h_hair_front", "hands_back", "prop", "hands"):
        ops.append({"op": "layer", "name": n, "kind": "vector"})
    ops.insert(2, {"op": "layer", "name": "pose", "kind": "vector", "draft": True})
    ops += [{"op": "gradient_fill", "id": "wall", "layer": "bg", "region": {"poly": [[0, 0], [W, 0], [W, H], [0, H]]}, "gradient": {"type": "radial", "center": [360, 410], "r": 720, "stops": [[0, "#8fa3b8"], [.6, "#6b7498"], [1, "#4f5680"]], "interp": "oklab"}},
            {"op": "shape", "layer": "floor", "id": "shadow_pool", "shape": {"type": "ellipse", "c": [395, 840], "r": [300, 20]}, "fill": "floor", "line": None, "opacity": .75}]
    ops.append(FIG)
    ops.append({"op": "body", "figure": "kai", "layer": "body", "marks": True, "head": False})
    ops += [{"op": "garment", "figure": "kai", "id": "tr", "type": "trousers", "layer": "trousers", "fill": "tr", "fit": "tight", "material": "twill", "drape": {"style": "anime", "density": .5, "seed": 3}},
            {"op": "garment", "figure": "kai", "id": "shirt", "type": "tee", "layer": "top", "fill": "top", "fit": "tight", "material": "knit", "over": ["tr"], "tucked": True, "hem": {"to": "waist"}, "sleeves": "none",
             "neckline": {"shape": "high", "depth": .03, "width": .01}, "drape": {"style": "anime", "density": .4, "seed": 5}}]
    ops += sash_ops(J, HU)
    head_yaw = float(meta["yaw"]["head"]); roll = float(meta["angles"]["head"]) + 90.0
    ops.append({"op": "head", "name": "kai_head", "at": [round(float(J["head_c"][0]), 2), round(float(J["head_c"][1]), 2)], "h": HU, "yaw": head_yaw, "pitch": -2, "roll": roll, "character": {"sex": "f", "age": 26, "eye_w": 0.214, "hw": 0.362, "eye_tilt": 10.5, "brow_thick": 1.12, "mouth_w": 0.088, "chin_w": 0.046, "asym": {"brow_y": -0.005}}, "layer_prefix": "h_", "collar": False,
                "expression": {"emotion": "determined", "intensity": .6}, "light": [-.55, -.75],
                "palette": {"skin": "#f6d9c8", "skin_shade": "#e2a99a", "skin_deep": "#c98a80", "hair": "#3f33a8", "hair_dk": "#2f2486", "hair_deep": "#201767", "hair_mid": "#5145c4", "hair_lit": "#938ce6", "brow": "#2a2076", "iris": "#d9890f", "iris_deep": "#8a4c08", "iris_lit": "#ffd878", "iris_rim": "#5a3006", "ink": "#1b1730"},
                "hair": {"style": "ponytail", "part": 12, "length": 1.3, "tail_side": 1, "wind": [.5, .05, 0], "jagged": True}})
    # both hands on the staff: the wrists are fixed by the reach, the shaft runs between them
    ops += [{"op": "hand", "id": "kai_grip_hi", "figure": "kai", "side": "r", "layer": "hands", "back_layer": "hands_back", "pose": "grip", "grip": {"other": "l", "radius": .1}, "fill": "skin", "shade": "skin.shadow", "line": "ink"},
            {"op": "hand", "id": "kai_grip_lo", "figure": "kai", "side": "l", "layer": "hands", "back_layer": "hands_back", "pose": "grip", "grip": {"other": "r", "radius": .1}, "fill": "skin", "shade": "skin.shadow", "line": "ink"},
            {"op": "held_prop", "id": "staff", "layer": "prop", "hands": ["kai_grip_hi", "kai_grip_lo"], "extend": [3.2, 3.2], "fill": "wood", "shade": "wood.shadow", "line": "ink"}]
    # one light for everything: cel shading, then each material's marks, then edges by role
    surfaces = ["kai_arm_l", "kai_arm_r", "kai_leg_l", "kai_leg_r", "kai_torso", "tr", "shirt"]
    ops += [{"op": "light_guide", "id": "key", "as": "key", "dir": [-.55, -.72, .58], "intensity": 1.0, "color": "keylight"},
            {"op": "light_guide", "id": "rimlight", "as": "rim", "dir": [.8, -.2, -.5], "intensity": .55, "color": "rimcol"},
            {"op": "light_pass", "id": "lp", "items": ["kai_arm_l", "kai_arm_r", "tr", "shirt", "sash_band", "sash_tail"], "treatment": "cel", "replace": ["shade"], "rim": False, "surfaces": {"shirt": {"material": "fabric"}, "tr": {"material": "fabric"}}},
            {"op": "material_pass", "id": "mp", "items": ["tr", "shirt", "sash_band", "sash_tail"], "treatment": "cel", "surfaces": {"shirt": {"material": "fabric"}, "tr": {"material": "fabric"}, "sash_band": {"material": "fabric"}, "sash_tail": {"material": "fabric"}}, "env": False, "reflect": False, "transmit": False},
            {"op": "edge_pass", "id": "ep", "layers": ["body", "trousers", "top", "sash"], "style": "cel", "focal": [J["head_c"][0], J["head_c"][1]], "focal_r": 150}]
    return ops


if __name__ == "__main__":
    ops = build()
    json.dump(ops, open(os.path.join(HERE, NAME + ".ops.json"), "w"), indent=0)
    py = sys.executable; doc = sys.argv[1] if len(sys.argv) > 1 else os.path.join(tempfile.gettempdir(), NAME + ".easel"); shutil.rmtree(doc, ignore_errors=True)   # the working document stays out of the examples tree (test_golden counts every log there)
    subprocess.run([py, os.path.join(EASEL, "easel.py"), "new", doc, "--w", str(W), "--h", str(H), "--ppu", str(PPU), "--seed", str(SEED)], check=True, stdout=subprocess.DEVNULL)
    jl = os.path.join(HERE, NAME + ".ops.jsonl")
    open(jl, "w").write("\n".join(json.dumps(o) for o in ops) + "\n")
    r = subprocess.run([py, os.path.join(EASEL, "easel.py"), "batch", doc, jl, "--no-preview"], capture_output=True, text=True); os.remove(jl)
    print(r.stdout[-1800:] if r.returncode else json.dumps({k: v for k, v in json.loads(r.stdout).items() if k in ("result", "problems", "head")})[:1800]); print(r.stderr[-1500:])
    subprocess.run([py, os.path.join(EASEL, "easel.py"), "export", doc, "png", "--out", os.path.join(HERE, NAME + ".png")], stdout=subprocess.DEVNULL)
