"""Vesna portrait: composed like an illustration. Every hair lock, the neck, shoulders and dress are hand-placed curves; easel supplies the head and eyes."""
import json, math, sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
import numpy as np, figure as FG, pen
W, H_ = 400, 300; hu = 92.0; TARGET = np.array([255.0, 98.0])
FIG = {"name": "v", "layer": "pose", "root": [258, 400], "hu": hu, "style": "anime", "build": "anime_heroine", "facing": 1, "ground_y": 900, "yaw": {"pelvis": 0, "chest": -8, "head": -20}, "angles": {"pelvis_tilt": 0, "shoulder_tilt": -6, "head": -86}}
d = TARGET - np.asarray(FG.pose(FIG)["joints"]["head_c"]); FIG["root"] = [FIG["root"][0] + float(d[0]), FIG["root"][1] + float(d[1])]
hc = np.asarray(FG.pose(FIG)["joints"]["head_c"]); ops = []; A = ops.append
P = lambda x, y: hc + np.array([x, y]) * hu
def bez(a, b, c, n=26):
    t = np.linspace(0, 1, n)[:, None]; return (1 - t) ** 2 * a + 2 * (1 - t) * t * b + t ** 2 * c
def path(pts, n=20):
    """smooth open curve through points (Catmull-Rom)"""
    q = [pts[0]] + list(pts) + [pts[-1]]; out = []
    for i in range(1, len(q) - 2):
        for t in np.linspace(0, 1, n, endpoint=False):
            a, b, c, e = q[i - 1], q[i], q[i + 1], q[i + 2]
            out.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - e) * t * t + (3 * b - a - 3 * c + e) * t ** 3))
    out.append(pts[-1]); return np.array(out)
def poly(iid, layer, pts, fill):
    A({"op": "shape", "layer": layer, "id": iid, "line": None, "fill": fill, "shape": {"type": "poly", "points": [[round(float(x), 2), round(float(y), 2)] for x, y in pts]}})
def closed(iid, layer, spans, fill):
    pts = np.vstack([path([P(*q) for q in s]) for s in spans]); poly(iid, layer, pts, fill)
def lock(iid, layer, root, mid, tip, w, fill="hair", swell=0.34):
    """a leaf-shaped lock: widest early, sharp tip"""
    C = bez(P(*root), P(*mid), P(*tip)); T = np.gradient(C, axis=0); T /= np.hypot(T[:, 0], T[:, 1])[:, None]; N = np.c_[-T[:, 1], T[:, 0]]
    u = np.linspace(0, 1, len(C)); hw = (w * hu / 2) * np.minimum(u / swell, 1) ** 0.6 * (1 - np.maximum(u - swell, 0) / (1 - swell)) ** 0.75 + 0.02
    poly(iid, layer, np.vstack([C + N * hw[:, None], (C - N * hw[:, None])[::-1]]), fill)
A({"op": "palette", "colors": {"ink": "#26192f", "skinline": "#7a3f33", "skin": {"base": "#fae1d0", "shadow": "#e8ac9c"}, "hair": {"base": "#9c2f62", "shadow": "#651c4d", "highlight": "#ef8fb4"},
  "dress": {"base": "#2c2746", "shadow": "#1a1630"}, "gold": {"base": "#e7bb5c", "shadow": "#ad8029"}, "iris": {"base": "#2fa37a", "deep": "#0f5a4a", "light": "#a6f0c8"}, "lip": "#d65f76", "accent": "#f0a6c4", "accent2": "#b77cf0", "white": "#fffaf6", "rim": "#ffd9a8",
  "sky1": "#1b1a3f", "sky2": "#4a2b63", "sky3": "#a0406f", "sky4": "#ef8a62", "city1": "#2a2350", "city2": "#17132f", "win": "#ffd27a", "neon": "#57e6d6"}, "label": "palette"})
A({"op": "style", "name": "anime"}); A({"op": "light", "dir": [-0.7, -0.7]}); A(dict(FIG, op="figure", label="pose"))
A({"op": "construct_head", "name": "v", "figure": "v", "view": "3q", "turn": -20, "tilt": -4, "style": "exaggerated", "type": "heroine", "head_scale": 1.0, "ratio_system": "measured", "divisions": [], "label": "head"})
# background: dusk over a city, no character weak spots to hide behind it
A({"op": "layer", "name": "bg", "kind": "vector"})
STOPS = [(0, (27, 26, 63)), (0.32, (74, 43, 99)), (0.62, (160, 64, 111)), (1.0, (239, 138, 98))]
def sky(t):
    for (t0, c0), (t1, c1) in zip(STOPS, STOPS[1:]):
        if t <= t1:
            u = (t - t0) / (t1 - t0); return "#%02x%02x%02x" % tuple(int(round(a_ + (b_ - a_) * u)) for a_, b_ in zip(c0, c1))
    return "#ef8a62"
N_SKY = 60; A({"op": "palette", "colors": {f"sky_{i}": sky(i / (N_SKY - 1)) for i in range(N_SKY)}})
for i in range(N_SKY): poly(f"sky{i}", "bg", [(0, i * 240 / N_SKY - 0.5), (W, i * 240 / N_SKY - 0.5), (W, (i + 1) * 240 / N_SKY + 0.5), (0, (i + 1) * 240 / N_SKY + 0.5)], f"sky_{i}")
poly("skyfloor", "bg", [(0, 238), (W, 238), (W, 300), (0, 300)], f"sky_{N_SKY - 1}")
A({"op": "glow", "layer": "bg", "id": "dusk", "at": [70, 210], "r": 170, "color": "sky4", "opacity": 0.55, "rings": 40, "squash": 0.7})
rng = np.random.RandomState(7); x = -6
while x < W + 10:
    w_ = rng.randint(22, 46); top = rng.randint(150, 222); poly(f"far{x}", "bg", [(x, top), (x + w_, top), (x + w_, 300), (x, 300)], "city1"); x += w_ + rng.randint(-2, 4)
x = -10; n = 0
while x < W + 10:
    w_ = rng.randint(34, 64); top = rng.randint(208, 262); poly(f"near{n}", "bg", [(x, top), (x + w_, top), (x + w_, 300), (x, 300)], "city2")
    for yy in range(top + 8, 296, 12):
        for xx in range(x + 6, x + w_ - 5, 10):
            if rng.rand() < 0.42: poly(f"w{n}_{yy}_{xx}", "bg", [(xx, yy), (xx + 4, yy), (xx + 4, yy + 6), (xx, yy + 6)], "win")
    x += w_; n += 1
# back hair: flowing locks caught by wind toward the left
A({"op": "layer", "name": "hair_back", "kind": "vector"})
closed("hair_mass", "hair_back", [[(-0.05, -0.56), (0.42, -0.42), (0.58, 0.05), (0.62, 0.7), (0.66, 1.3), (0.52, 1.9), (0.1, 2.0), (-0.32, 1.8), (-0.6, 1.2), (-0.58, 0.45), (-0.5, -0.3), (-0.05, -0.56)]], "hair")
for i, (r, m, t, w) in enumerate((((-0.5, 0.3), (-1.05, 0.9), (-1.55, 0.72), 0.3), ((-0.55, 0.7), (-1.0, 1.45), (-1.75, 1.42), 0.32), ((-0.55, 1.1), (-0.9, 1.8), (-1.55, 2.05), 0.3), ((0.58, 0.8), (0.86, 1.5), (0.78, 2.1), 0.26), ((0.55, 0.3), (0.8, 0.95), (0.92, 1.45), 0.2))):
    lock(f"back{i}", "hair_back", r, m, t, w)
# neck, shoulders and arms as one form
A({"op": "layer", "name": "body", "kind": "vector"})
closed("skin_body", "body", [[(-0.13, 0.3), (-0.14, 0.62), (-0.3, 0.84), (-0.78, 0.98), (-1.05, 1.35), (-1.12, 2.2), (-1.15, 2.6)], [(-1.15, 2.6), (1.15, 2.6)], [(1.15, 2.6), (1.12, 2.2), (1.05, 1.35), (0.78, 0.98), (0.3, 0.84), (0.14, 0.62), (0.13, 0.3)]], "skin")
A({"op": "face", "on": "@head.v", "name": "v", "hide": [], "layer": "face", "detail_layer": "face_ink", "head_layer": "body", "light_side": -1, "geom": {"tilt": 6}, "colors": {"brow": "hair.deep", "line": "skinline", "lash": "hair.deep3", "nose": "skin.shadow"}})
# one-shoulder fitted dress
A({"op": "layer", "name": "costume", "kind": "vector"})
NECK = [(-0.86, 1.62), (-0.45, 1.42), (-0.05, 1.5), (0.4, 1.24), (0.72, 0.98)]
closed("dress", "costume", [NECK, [(0.72, 0.98), (0.92, 1.25), (0.94, 2.0), (0.98, 2.6)], [(0.98, 2.6), (-0.94, 2.6)], [(-0.94, 2.6), (-0.86, 1.62)]], "dress")
trim = path([P(*q) for q in NECK]); T = np.gradient(trim, axis=0); T /= np.hypot(T[:, 0], T[:, 1])[:, None]; N = np.c_[-T[:, 1], T[:, 0]] * 0.025 * hu
poly("trim", "costume", np.vstack([trim + N, (trim - N)[::-1]]), "gold")
# necklace
A({"op": "layer", "name": "jewel", "kind": "vector"})
ch = bez(P(-0.2, 0.78), P(0.0, 1.22), P(0.21, 0.76)); T = np.gradient(ch, axis=0); T /= np.hypot(T[:, 0], T[:, 1])[:, None]; N = np.c_[-T[:, 1], T[:, 0]] * 0.006 * hu
poly("chain", "jewel", np.vstack([ch + N, (ch - N)[::-1]]), "gold")
c0 = P(0.0, 1.03); poly("pendant", "jewel", [c0 + np.array([0, -7]), c0 + np.array([5, 0]), c0 + np.array([0, 9]), c0 + np.array([-5, 0])], "iris")
# front hair: a centre-left part, long framing locks, a few fine strands
A({"op": "layer", "name": "hair_front", "kind": "vector"})
closed("hair_cap", "hair_front", [[(-0.5, 0.05), (-0.52, -0.3), (-0.2, -0.56), (0.15, -0.58), (0.48, -0.36), (0.54, 0.05)], [(0.54, 0.05), (0.32, -0.24), (0.05, -0.36), (-0.25, -0.26), (-0.5, 0.05)]], "hair")
front = (((-0.12, -0.42), (-0.5, -0.3), (-0.56, 0.08), 0.18), ((0.02, -0.42), (-0.16, -0.28), (-0.22, -0.12), 0.13), ((0.06, -0.42), (0.22, -0.28), (0.26, -0.14), 0.13), ((0.18, -0.42), (0.5, -0.18), (0.52, 0.26), 0.16),
         ((-0.48, -0.1), (-0.64, 0.5), (-0.5, 1.22), 0.15), ((0.46, -0.1), (0.62, 0.5), (0.5, 1.15), 0.14), ((-0.34, -0.3), (-0.6, -0.05), (-0.62, 0.55), 0.08))
for i, (r, m, t, w) in enumerate(front): lock(f"front{i}", "hair_front", r, m, t, w)
print("\n".join(json.dumps(o) for o in ops))
