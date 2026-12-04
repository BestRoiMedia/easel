"""Pose doll: a simple 2D/2.5D skeleton (keylib joint names: pelvis, neck, head_c, crown, sh_n/el_n/wr_n/hd_n near arm,
*_f far arm, hip/kn/an/toe legs) posed by joint angles -> capsule guide shapes to draw over, plus named anchors
("@doll.NAME.wr_n") that strokes can use as points.

{"op": "doll", "name": "melody", "layer": "pose", "root": [128, 150], "height": 120, "heads": 6,
 "angles": {"torso": -88, "head": 0, "arm_near_upper": 100, "arm_near_lower": -30, ...},   # degrees, LOCAL to parent
 "world": false, "mirror": false, "view": "front" | "side"}
Angles: y down, 0 = pointing right, 90 = pointing down. Torso is world-space (pelvis->neck, -90 = straight up);
every other bone is relative to its parent (0 = continue the parent's direction).
"""
import math
import numpy as np
from shapely.ops import unary_union
from core import pen, BadOp

# bone: (from, to, parent, length in heads, width in heads, default local angle deg)
BONES = [
    ("torso", "pelvis", "neck", None, 2.0, 0.95, -90),
    ("head", "neck", "crown", "torso", 1.15, 0.0, 0),
    ("arm_near_upper", "sh_n", "el_n", "torso", 1.25, 0.34, -165),
    ("arm_near_lower", "el_n", "wr_n", "arm_near_upper", 1.1, 0.28, 10),
    ("hand_near", "wr_n", "hd_n", "arm_near_lower", 0.5, 0.3, 0),
    ("arm_far_upper", "sh_f", "el_f", "torso", 1.25, 0.34, 165),
    ("arm_far_lower", "el_f", "wr_f", "arm_far_upper", 1.1, 0.28, -10),
    ("hand_far", "wr_f", "hd_f", "arm_far_lower", 0.5, 0.3, 0),
    ("leg_near_upper", "hip_n", "kn_n", "torso", 1.55, 0.5, -175),
    ("leg_near_lower", "kn_n", "an_n", "leg_near_upper", 1.45, 0.38, 0),
    ("shoe_near", "an_n", "toe_n", "leg_near_lower", 0.6, 0.3, 75),
    ("leg_far_upper", "hip_f", "kn_f", "torso", 1.55, 0.5, 175),
    ("leg_far_lower", "kn_f", "an_f", "leg_far_upper", 1.45, 0.38, 0),
    ("shoe_far", "an_f", "toe_f", "leg_far_lower", 0.6, 0.3, -75),
]
# side joints hang off the torso line: offset (along torso from pelvis, across) in heads
OFFSETS = {"sh_n": (1.85, -0.62), "sh_f": (1.85, 0.62), "hip_n": (0.0, -0.36), "hip_f": (0.0, 0.36)}


def pose(root, height, heads=6.0, angles=None, world=False, mirror=False, view="front"):
    """-> joints {name: (x, y)}, bones [(name, a, b, width, far)]"""
    hu = height / float(heads); angles = dict(angles or {})
    known = {b[0] for b in BONES}
    bad = [k for k in angles if k not in known]
    if bad: raise BadOp(f"unknown doll bones {bad}", f"bones: {', '.join(sorted(known))}")
    J = {"pelvis": np.asarray(root, float)}; A = {}; out = []
    side = view == "side"
    for name, a, b, parent, length, width, dflt in BONES:
        if side and "_far" in name and name not in angles:   # side view: far limbs default to the near pose, offset a bit
            near = name.replace("_far", "_near"); nd = next(x[6] for x in BONES if x[0] == near)
            ang = float(angles.get(near, nd)) + (8 if parent == "torso" else 0)
        else:
            ang = float(angles.get(name, dflt))
        if parent is not None and not world: ang = A[parent] + ang
        A[name] = ang
        if a not in J:
            t = np.array([math.cos(math.radians(A["torso"])), math.sin(math.radians(A["torso"]))]); n = np.array([-t[1], t[0]])
            al, ac = OFFSETS[a]
            if side: ac *= 0.25
            J[a] = J["pelvis"] + t * al * hu + n * ac * hu
        d = np.array([math.cos(math.radians(ang)), math.sin(math.radians(ang))])
        J[b] = J[a] + d * length * hu
        out.append((name, a, b, width * hu, name.endswith("_f") or "_far" in name))
    J["head_c"] = (J["neck"] + J["crown"]) / 2
    if mirror:
        cx = float(root[0])
        J = {k: np.array([2 * cx - v[0], v[1]]) for k, v in J.items()}
    return {k: (float(v[0]), float(v[1])) for k, v in J.items()}, out, hu


def guide_shapes(J, bones, hu):
    """capsules per bone (far side thinner), head oval, centre/shoulder/hip lines -> [(geom, tone)]"""
    out = []
    for name, a, b, w, far in bones:
        if name == "head": continue
        if name == "torso":
            g, _ = pen.tube([J["pelvis"], J["neck"]], [w * 0.85, w], round=0.3)
        else:
            g, _ = pen.tube([J[a], J[b]], [w, w * 0.8], round=0.3)
        out.append((g, "far" if far else "near"))
    hc = J["head_c"]; ang = math.degrees(math.atan2(J["crown"][1] - J["neck"][1], J["crown"][0] - J["neck"][0]))
    out.append((pen.ellipse(hc[0], hc[1], hu * 0.62, hu * 0.48, rotate=ang), "near"))
    for k in J: out.append((pen.ellipse(J[k][0], J[k][1], max(0.8, hu * 0.06)), "joint"))
    return out
